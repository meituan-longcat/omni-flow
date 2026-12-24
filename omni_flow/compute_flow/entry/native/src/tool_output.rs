//! Explicit output wire formats, independent of model and tokenizer identity.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
fn invalid(message: &str) -> Error {
    Error::Protocol(message.into())
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToolProtocol {
    JsonArray,
    TaggedJson {
        start: String,
        end: String,
    },
    TaggedParameters {
        start: String,
        end: String,
        key_start: String,
        key_end: String,
        value_start: String,
        value_end: String,
        #[serde(default)]
        parameter_types:
            std::collections::HashMap<String, std::collections::HashMap<String, String>>,
    },
    /// Generic attributed-tag tool protocol (e.g. XML/DSML blocks with
    /// `<block><invoke name="..."><param name="..." string="true|false">...</param></invoke></block>`).
    AttributedTags {
        block_start: String,
        block_end: String,
        invoke_tag: String,
        param_tag: String,
        #[serde(default)]
        block_leading_separator: String,
        #[serde(default = "default_true")]
        strip_string_values: bool,
        #[serde(default = "default_true")]
        allow_bare_invoke: bool,
        #[serde(default = "default_true")]
        allow_json_invoke_body: bool,
    },
}
fn default_true() -> bool {
    true
}

/// Policy controlling how malformed or incomplete tool call output is handled.
/// - `Error` (default): fail-closed with a protocol error (preserves existing behavior).
/// - `FallbackText`: gracefully degrade the unparseable segment into plain text
///   and continue emitting subsequent text without aborting the response.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolParseFailureMode {
    #[default]
    Error,
    FallbackText,
}
impl ToolProtocol {
    pub fn validate(&self) -> Result<()> {
        if let Self::TaggedJson { start, end } | Self::TaggedParameters { start, end, .. } = self {
            if start.is_empty() || end.is_empty() || start == end {
                return Err(invalid("tool delimiters must be nonempty and distinct"));
            }
        }
        if let Self::TaggedParameters {
            key_start,
            key_end,
            value_start,
            value_end,
            ..
        } = self
        {
            let tags = [key_start, key_end, value_start, value_end];
            if tags.iter().any(|tag| tag.is_empty())
                || tags.iter().collect::<std::collections::HashSet<_>>().len() != 4
            {
                return Err(invalid(
                    "parameter delimiters must be nonempty and distinct",
                ));
            }
        }
        if let Self::AttributedTags {
            block_start,
            block_end,
            invoke_tag,
            param_tag,
            ..
        } = self
        {
            if block_start.is_empty()
                || block_end.is_empty()
                || block_start == block_end
                || invoke_tag.is_empty()
                || param_tag.is_empty()
                || invoke_tag == param_tag
            {
                return Err(invalid(
                    "attributed tool tags must be nonempty and distinct",
                ));
            }
        }
        Ok(())
    }

    /// Build a generic SGLang-compatible `structural_tag` constraint for
    /// `AttributedTags` protocols when `tool_choice` is `"required"` or named.
    pub fn structural_tag_constraint(
        &self,
        tools: &[Value],
        selected: Option<&str>,
        parallel: bool,
    ) -> Result<Option<Value>> {
        let Self::AttributedTags {
            block_start,
            block_end,
            invoke_tag,
            block_leading_separator,
            ..
        } = self
        else {
            return Ok(None);
        };
        let mut tags = Vec::new();
        for tool in tools {
            let function = &tool["function"];
            let Some(name) = function.get("name").and_then(Value::as_str) else {
                continue;
            };
            if selected.is_some_and(|target| target != name) {
                continue;
            }
            let schema = function
                .get("parameters")
                .filter(|value| !value.is_null() && **value != json!({}))
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            tags.push(json!({
                "type": "tag",
                "begin": format!("<{invoke_tag} name=\"{name}\">\n"),
                "content": {"type": "json_schema", "json_schema": schema},
                "end": format!("</{invoke_tag}>"),
            }));
        }
        if tags.is_empty() {
            return Err(invalid("structural_tag requires at least one selected tool"));
        }
        let mut body = json!({
            "type": "triggered_tags",
            "triggers": [format!("<{invoke_tag} name=\"")],
            "tags": tags,
            "at_least_one": true,
        });
        if !parallel {
            body["stop_after_first"] = json!(true);
        }
        Ok(Some(json!({
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": format!("{block_leading_separator}{block_start}\n")},
                    body,
                    {"type": "const_string", "value": block_end},
                ]
            }
        })))
    }
    pub fn bind_tools(&mut self, tools: &[Value]) -> Result<()> {
        if let Self::TaggedParameters {
            parameter_types, ..
        } = self
        {
            parameter_types.clear();
            for tool in tools {
                let function = &tool["function"];
                let name = function["name"]
                    .as_str()
                    .ok_or_else(|| invalid("tool name required"))?;
                let properties = function["parameters"]["properties"].as_object();
                parameter_types.insert(
                    name.into(),
                    properties
                        .into_iter()
                        .flatten()
                        .map(|(key, value)| {
                            (key.clone(), value["type"].as_str().unwrap_or("").to_owned())
                        })
                        .collect(),
                );
            }
        }
        Ok(())
    }
}
#[derive(Debug)]
pub enum Event {
    Text(String),
    Call(Value),
}
#[derive(PartialEq)]
enum Phase {
    Start,
    Between,
    Call,
    Parameters,
    AttributedBlock,
    Separator,
    EndTag,
    Done,
}
pub struct ToolStream {
    protocol: ToolProtocol,
    allowed: Vec<String>,
    parallel: bool,
    failure_mode: ToolParseFailureMode,
    pending: String,
    phase: Phase,
    calls: Vec<Value>,
    active_name: Option<String>,
    emitted_args: String,
    /// Raw unemitted prefix of the current in-progress tool tag/block so that
    /// `FallbackText` can degrade back to exact original text on parse failure.
    active_raw: String,
    /// Once a `JsonArray` (or mid-stream emitted call) degrades to plain text,
    /// pass all subsequent chunks through as plain text.
    degraded_to_text: bool,
    id_prefix: String,
}
impl ToolStream {
    pub fn new(
        protocol: ToolProtocol,
        allowed: Vec<String>,
        parallel: bool,
        id_prefix: String,
    ) -> Result<Self> {
        Self::with_failure_mode(
            protocol,
            allowed,
            parallel,
            id_prefix,
            ToolParseFailureMode::Error,
        )
    }
    pub fn with_failure_mode(
        protocol: ToolProtocol,
        allowed: Vec<String>,
        parallel: bool,
        id_prefix: String,
        failure_mode: ToolParseFailureMode,
    ) -> Result<Self> {
        protocol.validate()?;
        if allowed.is_empty() {
            return Err(invalid("tool output protocol requires declared tools"));
        }
        Ok(Self {
            protocol,
            allowed,
            parallel,
            failure_mode,
            pending: String::new(),
            phase: Phase::Start,
            calls: vec![],
            active_name: None,
            emitted_args: String::new(),
            active_raw: String::new(),
            degraded_to_text: false,
            id_prefix,
        })
    }
    pub fn calls(&self) -> &[Value] {
        &self.calls
    }
    fn progress(&mut self, events: &mut Vec<Event>) -> Result<bool> {
        // A complete function object can be published before its array/tag ends.
        let (end, complete) = value_end(&self.pending, 0)?;
        let fields = object_fields(&self.pending[..end])?;
        let name = fields
            .iter()
            .find(|(key, _, _, _)| key == "name")
            .filter(|(_, _, _, complete)| *complete)
            .map(|(_, start, end, _)| serde_json::from_str::<String>(&self.pending[*start..*end]))
            .transpose()
            .map_err(|_| invalid("tool name must be a string"))?;
        if let Some(name) = name {
            if !self.allowed.contains(&name) {
                return Err(invalid("generated tool name is not declared"));
            }
            if self
                .active_name
                .as_ref()
                .is_some_and(|previous| previous != &name)
            {
                return Err(invalid("tool name changed while streaming"));
            }
            if self.active_name.is_none() {
                if !self.parallel && !self.calls.is_empty() {
                    return Err(invalid("parallel tool calls are disabled"));
                }
                self.active_name = Some(name.clone());
                events.push(Event::Call(json!({"index":self.calls.len(),"id":format!("call_{}_{}",self.id_prefix,self.calls.len()),
                    "type":"function","function":{"name":name,"arguments":""}})));
            }
        }
        let arguments = fields
            .iter()
            .filter(|(key, _, _, _)| key == "arguments" || key == "parameters")
            .collect::<Vec<_>>();
        if arguments.len() > 1 {
            return Err(invalid("tool call has duplicate argument fields"));
        }
        if self.active_name.is_some() {
            if let Some((_, start, end, _)) = arguments.first() {
                let args = &self.pending[*start..*end];
                if !args.starts_with('{') {
                    return Err(invalid("tool arguments must be a JSON object"));
                }
                let delta = args
                    .strip_prefix(&self.emitted_args)
                    .ok_or_else(|| invalid("tool arguments changed while streaming"))?;
                if !delta.is_empty() {
                    events.push(Event::Call(
                        json!({"index":self.calls.len(),"function":{"arguments":delta}}),
                    ));
                    self.emitted_args = args.into();
                }
            }
        }
        if !complete {
            return Ok(false);
        }
        let value: Value = serde_json::from_str(&self.pending[..end])
            .map_err(|_| invalid("malformed tool call JSON"))?;
        let name = self
            .active_name
            .take()
            .ok_or_else(|| invalid("tool call has no name"))?;
        let args = value
            .get("arguments")
            .or_else(|| value.get("parameters"))
            .ok_or_else(|| invalid("tool call has no arguments"))?;
        if !args.is_object() {
            return Err(invalid("tool arguments must be a JSON object"));
        }
        self.calls.push(
            json!({"id":format!("call_{}_{}",self.id_prefix,self.calls.len()),"type":"function",
            "function":{"name":name,"arguments":self.emitted_args}}),
        );
        self.emitted_args.clear();
        self.pending.drain(..end);
        Ok(true)
    }
    pub fn feed(&mut self, text: &str, final_chunk: bool) -> Result<Vec<Event>> {
        if self.degraded_to_text {
            let mut events = vec![];
            if !text.is_empty() {
                events.push(Event::Text(text.to_owned()));
            }
            return Ok(events);
        }
        let mut events = vec![];
        match self.feed_strict(text, final_chunk, &mut events) {
            Ok(()) => Ok(events),
            Err(err) if self.failure_mode == ToolParseFailureMode::FallbackText => {
                let mut fallback = String::new();
                if !self.active_raw.is_empty() {
                    fallback.push_str(&self.active_raw);
                    self.active_raw.clear();
                }
                if !self.pending.is_empty() {
                    fallback.push_str(&self.pending);
                    self.pending.clear();
                }
                self.active_name = None;
                self.emitted_args.clear();
                self.phase = Phase::Start;
                self.degraded_to_text = true;
                if !fallback.is_empty() {
                    events.push(Event::Text(fallback));
                }
                let _ = err;
                Ok(events)
            }
            Err(err) => Err(err),
        }
    }

    fn feed_strict(&mut self, text: &str, final_chunk: bool, events: &mut Vec<Event>) -> Result<()> {
        self.pending.push_str(text);
        // Bound retained malformed output, even when the producer lacks a token budget.
        if self.pending.len() > 8 * 1024 * 1024 {
            return Err(invalid("tool output exceeds 8 MiB buffered limit"));
        }
        loop {
            match self.phase {
                Phase::Call => {
                    if !self.progress(events)? {
                        break;
                    }
                    self.phase = match self.protocol {
                        ToolProtocol::JsonArray => Phase::Separator,
                        _ => Phase::EndTag,
                    };
                }
                Phase::Start => match &self.protocol {
                    ToolProtocol::JsonArray => {
                        self.pending = self.pending.trim_start().to_owned();
                        if self.pending.is_empty() {
                            break;
                        }
                        if !self.pending.starts_with('[') {
                            return Err(invalid("expected JSON tool call array"));
                        }
                        self.pending.drain(..1);
                        self.phase = Phase::Between;
                    }
                    ToolProtocol::TaggedJson { start, .. }
                    | ToolProtocol::TaggedParameters { start, .. } => {
                        if let Some(index) = self.pending.find(start) {
                            if index > 0 {
                                events.push(Event::Text(self.pending[..index].into()));
                            }
                            self.active_raw.clear();
                            self.active_raw.push_str(start);
                            self.pending.drain(..index + start.len());
                            self.phase =
                                if matches!(self.protocol, ToolProtocol::TaggedParameters { .. }) {
                                    Phase::Parameters
                                } else {
                                    Phase::Between
                                };
                        } else {
                            let keep = if final_chunk {
                                0
                            } else {
                                partial_suffix(&self.pending, start)
                            };
                            let length = self.pending.len() - keep;
                            if length > 0 {
                                events.push(Event::Text(self.pending[..length].into()));
                                self.pending.drain(..length);
                            }
                            break;
                        }
                    }
                    ToolProtocol::AttributedTags {
                        block_start,
                        invoke_tag,
                        block_leading_separator,
                        allow_bare_invoke,
                        ..
                    } => {
                        let separated_block = if block_leading_separator.is_empty() {
                            None
                        } else {
                            Some(format!("{block_leading_separator}{block_start}"))
                        };
                        let bare_invoke_open = format!("<{invoke_tag} name=\"");
                        let mut earliest: Option<(usize, usize)> = None;
                        if let Some(sep) = &separated_block {
                            if let Some(idx) = self.pending.find(sep.as_str()) {
                                earliest = Some((idx, sep.len()));
                            }
                        }
                        if let Some(idx) = self.pending.find(block_start.as_str()) {
                            if earliest.is_none_or(|(best, _)| idx < best) {
                                earliest = Some((idx, block_start.len()));
                            }
                        }
                        if *allow_bare_invoke {
                            if let Some(idx) = self.pending.find(bare_invoke_open.as_str()) {
                                if earliest.is_none_or(|(best, _)| idx < best) {
                                    earliest = Some((idx, 0));
                                }
                            }
                        }
                        if let Some((index, consume)) = earliest {
                            if index > 0 {
                                events.push(Event::Text(self.pending[..index].into()));
                            }
                            self.active_raw.clear();
                            self.active_raw.push_str(&self.pending[index..index + consume]);
                            self.pending.drain(..index + consume);
                            self.phase = Phase::AttributedBlock;
                        } else {
                            let keep = if final_chunk {
                                0
                            } else {
                                let mut max_keep = partial_suffix(&self.pending, block_start);
                                if let Some(sep) = &separated_block {
                                    max_keep = max_keep.max(partial_suffix(&self.pending, sep));
                                }
                                if *allow_bare_invoke {
                                    max_keep =
                                        max_keep.max(partial_suffix(&self.pending, &bare_invoke_open));
                                }
                                max_keep
                            };
                            let length = self.pending.len() - keep;
                            if length > 0 {
                                events.push(Event::Text(self.pending[..length].into()));
                                self.pending.drain(..length);
                            }
                            break;
                        }
                    }
                },
                Phase::AttributedBlock => {
                    let ToolProtocol::AttributedTags {
                        block_end,
                        invoke_tag,
                        param_tag,
                        strip_string_values,
                        allow_json_invoke_body,
                        ..
                    } = &self.protocol
                    else {
                        unreachable!()
                    };
                    let invoke_open_prefix = format!("<{invoke_tag}");
                    let invoke_close = format!("</{invoke_tag}>");
                    let trimmed_offset = self
                        .pending
                        .find(|ch: char| !ch.is_whitespace())
                        .unwrap_or(self.pending.len());
                    if trimmed_offset == self.pending.len() {
                        if final_chunk {
                            self.pending.clear();
                            self.phase = Phase::Start;
                        }
                        break;
                    }
                    if self.pending[trimmed_offset..].starts_with(block_end.as_str()) {
                        self.pending.drain(..trimmed_offset + block_end.len());
                        self.phase = Phase::Start;
                        continue;
                    }
                    if !self.pending[trimmed_offset..].starts_with(invoke_open_prefix.as_str()) {
                        if !final_chunk
                            && (block_end.starts_with(&self.pending[trimmed_offset..])
                                || invoke_open_prefix.starts_with(&self.pending[trimmed_offset..]))
                        {
                            break;
                        }
                        self.pending.drain(..trimmed_offset);
                        self.phase = Phase::Start;
                        continue;
                    }
                    let after_open = trimmed_offset + invoke_open_prefix.len();
                    let Some(tag_gt_rel) = self.pending[after_open..].find('>') else {
                        if final_chunk {
                            return Err(invalid("incomplete attributed invoke open tag"));
                        }
                        break;
                    };
                    let header_raw = &self.pending[after_open..after_open + tag_gt_rel];
                    let self_closing = header_raw.trim_end().ends_with('/');
                    let header_attrs = if self_closing {
                        header_raw.trim_end().trim_end_matches('/')
                    } else {
                        header_raw
                    };
                    let name = parse_xml_attr(header_attrs, "name")?
                        .ok_or_else(|| invalid("attributed invoke requires name attribute"))?;
                    if !self.allowed.iter().any(|allowed| allowed == &name) {
                        return Err(invalid("generated tool name is not declared"));
                    }
                    if !self.parallel && !self.calls.is_empty() {
                        return Err(invalid("parallel tool calls are disabled"));
                    }
                    let body_start = after_open + tag_gt_rel + 1;
                    let (body, consume_end) = if self_closing {
                        ("", body_start)
                    } else {
                        let Some(close_rel) = self.pending[body_start..].find(invoke_close.as_str())
                        else {
                            if final_chunk {
                                let partial_args = parse_attributed_invoke_body(
                                    &self.pending[body_start..],
                                    param_tag,
                                    *strip_string_values,
                                    *allow_json_invoke_body,
                                    true,
                                )?;
                                let call = json!({
                                    "id": format!("call_{}_{}", self.id_prefix, self.calls.len()),
                                    "type": "function",
                                    "function": {"name": name, "arguments": partial_args},
                                });
                                let mut delta = call.clone();
                                delta["index"] = json!(self.calls.len());
                                events.push(Event::Call(delta));
                                self.calls.push(call);
                                self.pending.clear();
                                self.phase = Phase::Start;
                                break;
                            }
                            break;
                        };
                        (
                            &self.pending[body_start..body_start + close_rel],
                            body_start + close_rel + invoke_close.len(),
                        )
                    };
                    let arguments = parse_attributed_invoke_body(
                        body,
                        param_tag,
                        *strip_string_values,
                        *allow_json_invoke_body,
                        false,
                    )?;
                    let call = json!({
                        "id": format!("call_{}_{}", self.id_prefix, self.calls.len()),
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    });
                    let mut delta = call.clone();
                    delta["index"] = json!(self.calls.len());
                    events.push(Event::Call(delta));
                    self.calls.push(call);
                    self.pending.drain(..consume_end);
                }
                Phase::Between => {
                    self.pending = self.pending.trim_start().to_owned();
                    if self.pending.is_empty() {
                        break;
                    }
                    if matches!(self.protocol, ToolProtocol::JsonArray) {
                        if self.pending.starts_with(']') && self.calls.is_empty() {
                            self.pending.drain(..1);
                            self.phase = Phase::Done;
                            continue;
                        }
                    }
                    if !self.pending.starts_with('{') {
                        return Err(invalid("expected tool call object"));
                    }
                    self.phase = Phase::Call;
                }
                Phase::Parameters => {
                    let ToolProtocol::TaggedParameters {
                        end,
                        key_start,
                        key_end,
                        value_start,
                        value_end,
                        parameter_types,
                        ..
                    } = &self.protocol
                    else {
                        unreachable!()
                    };
                    let Some(length) = self.pending.find(end) else {
                        break;
                    };
                    let body = self.pending[..length].trim();
                    let (name, mut rest) = body
                        .split_once('\n')
                        .ok_or_else(|| invalid("parameter call requires name line"))?;
                    let name = name.trim();
                    if !self.allowed.iter().any(|allowed| allowed == name) {
                        return Err(invalid("generated tool name is not declared"));
                    }
                    if !self.parallel && !self.calls.is_empty() {
                        return Err(invalid("parallel tool calls are disabled"));
                    }
                    let properties = parameter_types
                        .get(name)
                        .ok_or_else(|| invalid("parameter schema is absent"))?;
                    let mut arguments = serde_json::Map::new();
                    while !rest.trim().is_empty() {
                        rest = rest
                            .trim_start()
                            .strip_prefix(key_start)
                            .ok_or_else(|| invalid("expected parameter key delimiter"))?;
                        let (key, tail) = rest
                            .split_once(key_end)
                            .ok_or_else(|| invalid("missing parameter key end"))?;
                        let key = key.trim();
                        if arguments.contains_key(key) {
                            return Err(invalid("duplicate tool parameter"));
                        }
                        let kind = properties
                            .get(key)
                            .ok_or_else(|| invalid("undeclared tool parameter"))?;
                        rest = tail
                            .trim_start()
                            .strip_prefix(value_start)
                            .ok_or_else(|| invalid("expected parameter value delimiter"))?;
                        let (value, tail) = rest
                            .split_once(value_end)
                            .ok_or_else(|| invalid("missing parameter value end"))?;
                        let value = if kind == "string" {
                            json!(value.trim())
                        } else {
                            serde_json::from_str(value.trim())
                                .map_err(|_| invalid("parameter value must be valid JSON"))?
                        };
                        arguments.insert(key.into(), value);
                        rest = tail;
                    }
                    let call = json!({"id":format!("call_{}_{}",self.id_prefix,self.calls.len()),"type":"function",
                        "function":{"name":name,"arguments":serde_json::to_string(&arguments).expect("JSON map serializes")}});
                    let mut delta = call.clone();
                    delta["index"] = json!(self.calls.len());
                    events.push(Event::Call(delta));
                    self.calls.push(call);
                    self.pending.drain(..length + end.len());
                    self.active_raw.clear();
                    self.phase = Phase::Start;
                }
                Phase::Separator => {
                    self.pending = self.pending.trim_start().into();
                    if self.pending.is_empty() {
                        break;
                    }
                    if self.pending.starts_with(',') {
                        self.pending.drain(..1);
                        self.phase = Phase::Between;
                    } else if self.pending.starts_with(']') {
                        self.pending.drain(..1);
                        self.phase = Phase::Done;
                    } else {
                        return Err(invalid("missing tool array separator"));
                    }
                }
                Phase::EndTag => {
                    let ToolProtocol::TaggedJson { end, .. } = &self.protocol else {
                        unreachable!()
                    };
                    if self.pending.starts_with(end) {
                        self.pending.drain(..end.len());
                        self.active_raw.clear();
                        self.phase = Phase::Start;
                    } else if end.starts_with(&self.pending) && !final_chunk {
                        break;
                    } else {
                        return Err(invalid("missing tool call closing delimiter"));
                    }
                }
                Phase::Done => {
                    if !self.pending.trim().is_empty() {
                        return Err(invalid("text after JSON tool array"));
                    }
                    self.pending.clear();
                    break;
                }
            }
        }
        if final_chunk
            && (self.phase == Phase::Call
                || self.phase == Phase::Parameters
                || self.phase == Phase::EndTag
                || self.phase == Phase::Between
                || matches!(self.protocol, ToolProtocol::JsonArray)
                    && (self.phase != Phase::Done || self.calls.is_empty()))
        {
            return Err(invalid("incomplete tool output"));
        }
        Ok(())
    }
}
fn partial_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|n| {
            text.is_char_boundary(text.len().saturating_sub(*n))
                && text.len() >= *n
                && tag.is_char_boundary(*n)
                && text.ends_with(&tag[..*n])
        })
        .unwrap_or(0)
}

fn parse_xml_attr(attrs: &str, key: &str) -> Result<Option<String>> {
    let mut cursor = 0usize;
    let bytes = attrs.as_bytes();
    while cursor < bytes.len() {
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor >= bytes.len() {
            break;
        }
        let start = cursor;
        while cursor < bytes.len()
            && !bytes[cursor].is_ascii_whitespace()
            && bytes[cursor] != b'='
        {
            cursor += 1;
        }
        let attr_name = &attrs[start..cursor];
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor >= bytes.len() || bytes[cursor] != b'=' {
            return Err(invalid("malformed attributed tag attribute"));
        }
        cursor += 1;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor >= bytes.len() || bytes[cursor] != b'"' {
            return Err(invalid("attributed tag value must be double-quoted"));
        }
        cursor += 1;
        let val_start = cursor;
        while cursor < bytes.len() && bytes[cursor] != b'"' {
            cursor += 1;
        }
        if cursor >= bytes.len() {
            return Err(invalid("unterminated attributed tag quote"));
        }
        let value = &attrs[val_start..cursor];
        cursor += 1;
        if attr_name == key {
            return Ok(Some(value.to_owned()));
        }
    }
    Ok(None)
}

fn parse_attributed_invoke_body(
    body: &str,
    param_tag: &str,
    strip_string_values: bool,
    allow_json_invoke_body: bool,
    allow_partial: bool,
) -> Result<String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok("{}".to_owned());
    }
    if allow_json_invoke_body && trimmed.starts_with('{') {
        if let Ok(parsed @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
            return Ok(serde_json::to_string(&parsed).expect("JSON object serializes"));
        }
        if allow_partial {
            return Ok(trimmed.to_owned());
        }
    }
    let param_open = format!("<{param_tag}");
    let param_close = format!("</{param_tag}>");
    let mut arguments = serde_json::Map::new();
    let mut cursor = 0usize;
    while let Some(open_rel) = body[cursor..].find(param_open.as_str()) {
        let attr_start = cursor + open_rel + param_open.len();
        let Some(gt_rel) = body[attr_start..].find('>') else {
            if allow_partial {
                break;
            }
            return Err(invalid("unterminated parameter open tag"));
        };
        let attrs = &body[attr_start..attr_start + gt_rel];
        let name = parse_xml_attr(attrs, "name")?
            .ok_or_else(|| invalid("attributed parameter requires name attribute"))?;
        let is_string = parse_xml_attr(attrs, "string")?
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let val_start = attr_start + gt_rel + 1;
        let Some(close_rel) = body[val_start..].find(param_close.as_str()) else {
            if allow_partial {
                let raw = &body[val_start..];
                let value = if is_string {
                    Value::String(if strip_string_values {
                        raw.trim().to_owned()
                    } else {
                        raw.to_owned()
                    })
                } else {
                    serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_owned()))
                };
                arguments.insert(name, value);
                break;
            }
            return Err(invalid("missing parameter closing tag"));
        };
        let raw = &body[val_start..val_start + close_rel];
        let value = if is_string {
            Value::String(if strip_string_values {
                raw.trim().to_owned()
            } else {
                raw.to_owned()
            })
        } else {
            serde_json::from_str(raw.trim())
                .map_err(|_| invalid("non-string parameter value must be valid JSON"))?
        };
        arguments.insert(name, value);
        cursor = val_start + close_rel + param_close.len();
    }
    Ok(serde_json::to_string(&arguments).expect("JSON map serializes"))
}
// Return the boundary of one JSON value, retaining partial strings/containers.
fn value_end(text: &str, start: usize) -> Result<(usize, bool)> {
    let bytes = text.as_bytes();
    if start >= bytes.len() {
        return Ok((start, false));
    }
    let mut string = false;
    let mut escaped = false;
    let mut depth = 0i64;
    for (offset, &byte) in bytes[start..].iter().enumerate() {
        let index = start + offset;
        if string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                string = false;
                if depth == 0 {
                    return Ok((index + 1, true));
                }
            }
        } else {
            match byte {
                b'"' => string = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok((index + 1, true));
                    }
                    if depth < 0 {
                        return Err(invalid("unbalanced tool JSON"));
                    }
                }
                b',' | b' ' | b'\n' | b'\r' | b'\t' if depth == 0 => return Ok((index, true)),
                _ => {}
            }
        }
    }
    Ok((text.len(), false))
}
fn object_fields(text: &str) -> Result<Vec<(String, usize, usize, bool)>> {
    let mut cursor = 1;
    let mut fields = vec![];
    while cursor < text.len() {
        while cursor < text.len()
            && (text.as_bytes()[cursor].is_ascii_whitespace() || text.as_bytes()[cursor] == b',')
        {
            cursor += 1;
        }
        if cursor == text.len() || text.as_bytes()[cursor] == b'}' {
            break;
        }
        if text.as_bytes()[cursor] != b'"' {
            return Err(invalid("tool JSON field must be quoted"));
        }
        let (end, complete) = value_end(text, cursor)?;
        if !complete {
            break;
        }
        let key: String = serde_json::from_str(&text[cursor..end])
            .map_err(|_| invalid("invalid tool JSON key"))?;
        if fields.iter().any(|(previous, _, _, _)| previous == &key) {
            return Err(invalid("duplicate tool JSON key"));
        }
        cursor = end;
        while cursor < text.len() && text.as_bytes()[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor == text.len() {
            break;
        }
        if text.as_bytes()[cursor] != b':' {
            return Err(invalid("missing tool JSON colon"));
        }
        cursor += 1;
        while cursor < text.len() && text.as_bytes()[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor == text.len() {
            break;
        }
        let (end, complete) = value_end(text, cursor)?;
        fields.push((key, cursor, end, complete));
        cursor = end;
        if !complete {
            break;
        }
    }
    Ok(fields)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_unicode_boundary_preserves_arguments_and_ids() {
        let text =
            "[{\"name\":\"weather\",\"parameters\":{\"city\":\"北京\\\"\",\"nested\":[1,{}]}}]";
        for split in text.char_indices().map(|(i, _)| i).chain([text.len()]) {
            let mut parser = ToolStream::new(
                ToolProtocol::JsonArray,
                vec!["weather".into()],
                true,
                "id".into(),
            )
            .unwrap();
            let mut events = parser.feed(&text[..split], false).unwrap();
            events.extend(parser.feed(&text[split..], true).unwrap());
            let arguments: String = events
                .iter()
                .filter_map(|event| match event {
                    Event::Call(call) => call["function"]["arguments"].as_str(),
                    _ => None,
                })
                .collect();
            assert_eq!(arguments, "{\"city\":\"北京\\\"\",\"nested\":[1,{}]}");
            assert_eq!(parser.calls()[0]["function"]["arguments"], arguments);
        }
    }
    #[test]
    fn tagged_text_and_calls_across_single_character_deltas() {
        let mut parser = ToolStream::new(
            ToolProtocol::TaggedJson {
                start: "<tool_call>\n".into(),
                end: "\n</tool_call>".into(),
            },
            vec!["f".into()],
            true,
            "id".into(),
        )
        .unwrap();
        let mut events = vec![];
        for character in
            "hello<tool_call>\n{\"name\":\"f\",\"arguments\":{\"x\":1}}\n</tool_call>bye".chars()
        {
            events.extend(parser.feed(&character.to_string(), false).unwrap());
        }
        events.extend(parser.feed("", true).unwrap());
        let text: String = events
            .iter()
            .filter_map(|event| match event {
                Event::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "hellobye");
        assert_eq!(parser.calls().len(), 1);
    }
    #[test]
    fn invalid_unknown_truncated_and_parallel_calls_fail() {
        for text in [
            "[{\"name\":\"unknown\",\"arguments\":{}}]",
            "[{\"name\":\"f\",\"arguments\":{",
            "[]",
            "[{\"name\":\"f\",\"arguments\":{}},{\"name\":\"f\",\"arguments\":{}}]",
        ] {
            let mut parser = ToolStream::new(
                ToolProtocol::JsonArray,
                vec!["f".into()],
                false,
                "id".into(),
            )
            .unwrap();
            assert!(parser.feed(text, true).is_err(), "{text}");
        }
    }

    #[test]
    fn fallback_text_mode_degrades_malformed_and_truncated_calls_to_plain_text() {
        // 1. TaggedJson: malformed JSON inside <tool_call> degrades to raw text.
        let mut parser = ToolStream::with_failure_mode(
            ToolProtocol::TaggedJson {
                start: "<tool_call>\n".into(),
                end: "\n</tool_call>".into(),
            },
            vec!["f".into()],
            true,
            "id".into(),
            ToolParseFailureMode::FallbackText,
        )
        .unwrap();
        let mut text = String::new();
        for chunk in [
            "prefix ",
            "<tool_call>\n",
            "{\"name\":\"unknown\",\"arguments\":{}}",
            "\n</tool_call> suffix",
        ] {
            for ev in parser.feed(chunk, false).unwrap() {
                if let Event::Text(t) = ev {
                    text.push_str(&t);
                }
            }
        }
        for ev in parser.feed("", true).unwrap() {
            if let Event::Text(t) = ev {
                text.push_str(&t);
            }
        }
        assert_eq!(
            text,
            "prefix <tool_call>\n{\"name\":\"unknown\",\"arguments\":{}}\n</tool_call> suffix"
        );
        assert!(parser.calls().is_empty());

        // 2. JsonArray: plain text output when tool_choice=required degrades cleanly.
        let mut parser = ToolStream::with_failure_mode(
            ToolProtocol::JsonArray,
            vec!["f".into()],
            true,
            "id".into(),
            ToolParseFailureMode::FallbackText,
        )
        .unwrap();
        let mut out = String::new();
        for ev in parser.feed("Sorry, I cannot call a tool.", true).unwrap() {
            if let Event::Text(t) = ev {
                out.push_str(&t);
            }
        }
        assert_eq!(out, "Sorry, I cannot call a tool.");
        assert!(parser.calls().is_empty());

        // 3. Truncated TaggedJson at EOF degrades to plain text instead of erroring.
        let mut parser = ToolStream::with_failure_mode(
            ToolProtocol::TaggedJson {
                start: "<tool_call>\n".into(),
                end: "\n</tool_call>".into(),
            },
            vec!["f".into()],
            true,
            "id".into(),
            ToolParseFailureMode::FallbackText,
        )
        .unwrap();
        let mut out = String::new();
        for ev in parser
            .feed("hi <tool_call>\n{\"name\":\"f\",\"arguments\":{\"x\":", true)
            .unwrap()
        {
            if let Event::Text(t) = ev {
                out.push_str(&t);
            }
        }
        assert!(out.contains("hi "));
        assert!(out.contains("<tool_call>"));
    }
}
