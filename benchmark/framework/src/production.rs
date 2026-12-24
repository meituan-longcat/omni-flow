//! Wire adapters for real serving endpoints. No request/lifecycle simulation.
use super::{Failure, Value};
use std::collections::HashMap;

pub struct Config {
    pub payloads: Vec<String>,
    pub sessions: Vec<Option<String>>,
    pub path: String,
    pub sse: bool,
    pointer: String,
    cumulative: bool,
    event_name: Option<String>,
    expected_start: Option<i64>,
}
impl Config {
    /// Declare transport framing and terminal matching to the one shared IO owner.
    pub fn declare_wire(&self, request: &mut Value) {
        if self.sse {
            request["framing"] = serde_json::json!("sse");
            request["terminal"] = serde_json::json!("[DONE]");
        } else {
            request["framing"] = serde_json::json!("ndjson");
            request["terminal"] = serde_json::json!("finish");
            request["terminal_json_pointer"] = serde_json::json!("/kind");
            request["terminal_json_equals"] = serde_json::json!({"/data/__system_finish__":[]});
        }
    }
    pub fn parse(args: &HashMap<&str, &str>) -> Result<Option<Self>, Failure> {
        let keys = [
            "--payloads",
            "--path",
            "--protocol",
            "--token-pointer",
            "--token-mode",
        ];
        if keys.iter().all(|key| !args.contains_key(key))
            && !args.contains_key("--token-event")
            && !args.contains_key("--expected-token-start")
        {
            return Ok(None);
        }
        let get = |key| {
            args.get(key)
                .copied()
                .ok_or_else(|| format!("production mode requires {key}"))
        };
        let path = get("--path")?.to_owned();
        if !path.starts_with('/') || path.starts_with("//") {
            return Err("--path must be an absolute HTTP path".into());
        }
        let sse = match get("--protocol")? {
            "sse" => true,
            "ndjson" => false,
            _ => return Err("protocol must be sse or ndjson".into()),
        };
        let pointer = get("--token-pointer")?.to_owned();
        if !pointer.starts_with('/') {
            return Err("token pointer must be a JSON pointer".into());
        }
        let cumulative = match get("--token-mode")? {
            "cumulative" => true,
            "delta" => false,
            _ => return Err("token mode must be cumulative or delta".into()),
        };
        let mut payloads = Vec::new();
        let mut sessions = Vec::new();
        for (index, line) in std::fs::read_to_string(get("--payloads")?)?
            .lines()
            .enumerate()
        {
            let value: Value =
                serde_json::from_str(line).map_err(|e| format!("JSONL line {}: {e}", index + 1))?;
            if !value.is_object() {
                return Err(format!("JSONL line {} is not an object", index + 1).into());
            }
            sessions.push(
                value
                    .get("session_id")
                    .or_else(|| value.pointer("/meta/session_id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            );
            payloads.push(line.to_owned());
        }
        let expected_start = args
            .get("--expected-token-start")
            .map(|s| s.parse::<i64>())
            .transpose()?;
        if expected_start.is_some_and(|start| start < 0) {
            return Err("expected token start must be nonnegative".into());
        }
        Ok(Some(Self {
            payloads,
            sessions,
            path,
            sse,
            pointer,
            cumulative,
            expected_start,
            event_name: args.get("--token-event").map(|s| s.to_string()),
        }))
    }
}

#[derive(Default)]
pub struct State {
    ids: Vec<i64>,
    pub finished: bool,
}
fn ids(value: &Value, out: &mut Vec<i64>) -> Result<(), String> {
    match value {
        Value::Null => Ok(()),
        Value::Array(items) => {
            for item in items {
                if item.is_null() {
                    return Err("token ID array cannot contain null elements".into());
                }
                ids(item, out)?;
            }
            Ok(())
        }
        _ => {
            out.push(
                value
                    .as_i64()
                    .filter(|id| *id >= 0)
                    .ok_or("token IDs must be nonnegative integers")?,
            );
            Ok(())
        }
    }
}
impl State {
    pub fn accept(&mut self, frame: &Value, config: &Config) -> Result<u64, String> {
        if self.finished {
            return Err("frame after terminal".into());
        }
        if !frame.is_object() {
            return Err("stream frame must be an object".into());
        }
        if frame.get("error").is_some_and(|e| !e.is_null()) || frame["kind"] == "error" {
            return Err(format!("server error: {frame}"));
        }
        if frame
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            == Some("error")
        {
            return Err("server finish_reason=error".into());
        }
        if config.sse && frame["__sse_done__"] == true {
            self.finished = true;
            return Ok(0);
        }
        if !config.sse {
            if !matches!(frame["kind"].as_str(), Some("ack" | "wait" | "finish"))
                || !frame["data"].is_object()
            {
                return Err(format!("invalid graph frame: {frame}"));
            }
            if let Some(marker) = frame["data"].get("__system_finish__") {
                if frame["kind"] != "finish" || marker != &serde_json::json!([]) {
                    return Err("invalid physical SYSTEM_FINISH marker".into());
                }
            }
            match frame["kind"].as_str() {
                Some("ack") => return Ok(0),
                Some("finish") => {
                    if frame["data"].get("__system_finish__").is_none() {
                        // BusinessFinish precedes the graph owner's physical
                        // SystemFinish. It may repeat output fields but neither
                        // adds tokens nor proves that the request has drained.
                        return Ok(0);
                    }
                    if let Some(full) = frame["data"].get("full_output_tokens") {
                        let mut final_ids = Vec::new();
                        ids(full, &mut final_ids)?;
                        if final_ids != self.ids {
                            return Err("terminal tokens disagree with observed stream".into());
                        }
                    }
                    self.finished = true;
                    return Ok(0);
                }
                Some("wait") => (),
                _ => return Err(format!("unknown graph frame: {frame}")),
            }
        }
        let Some(value) = frame.pointer(&config.pointer) else {
            return Ok(0);
        };
        let mut incoming = Vec::new();
        if let Some(name) = &config.event_name {
            // Text content may occupy the same pointer; only explicit typed
            // token events participate in token accounting.
            if let Some(events) = value.as_array() {
                for event in events {
                    if event["type"] == "omni_event"
                        && event["name"].as_str() == Some(name.as_str())
                    {
                        ids(
                            event.get("data").ok_or("token event lacks data")?,
                            &mut incoming,
                        )?;
                    }
                }
            }
            if incoming.is_empty() {
                return Ok(0);
            }
        } else {
            ids(value, &mut incoming)?;
        }
        if let Some(start) = config.expected_start {
            let offset = if config.cumulative { 0 } else { self.ids.len() };
            for (index, id) in incoming.iter().enumerate() {
                let expected = start
                    .checked_add((offset + index) as i64)
                    .ok_or("expected token range overflow")?;
                if *id != expected {
                    return Err(format!(
                        "unexpected token at {}: got {id}, expected {expected}",
                        offset + index
                    ));
                }
            }
        }
        if config.cumulative {
            if !incoming.starts_with(&self.ids) {
                return Err("cumulative output tokens changed or regressed".into());
            }
            let count = incoming.len() - self.ids.len();
            self.ids = incoming;
            Ok(count as u64)
        } else {
            let count = incoming.len();
            self.ids.extend(incoming);
            Ok(count as u64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn config(sse: bool, cumulative: bool) -> Config {
        Config {
            payloads: vec![],
            sessions: vec![],
            path: "/generate".into(),
            sse,
            event_name: None,
            expected_start: None,
            pointer: if sse {
                "/output_ids"
            } else {
                "/data/output_tokens"
            }
            .into(),
            cumulative,
        }
    }
    #[test]
    fn malformed_physical_markers_and_data_do_not_finish() {
        let c = config(false, false);
        for frame in [
            json!({"kind":"wait","data":{"__system_finish__":[]}}),
            json!({"kind":"ack","data":{"__system_finish__":[]}}),
            json!({"kind":"finish","data":{"__system_finish__":true}}),
            json!({"kind":"finish","data":{"__system_finish__":["error"]}}),
            json!({"kind":"finish","data":{"__system_finish__":null}}),
            json!({"kind":"finish","data":null}),
            json!({"kind":"error","data":{"__system_finish__":[]}}),
        ] {
            let mut state = State::default();
            assert!(state.accept(&frame, &c).is_err(), "{frame}");
            assert!(!state.finished);
        }
        let mut state = State::default();
        assert!(state
            .accept(
                &json!({"choices":[{"finish_reason":"error"}]}),
                &config(true, false)
            )
            .is_err());
    }
    #[test]
    fn wire_declarations_use_the_shared_owner_and_exact_terminal_value() {
        let mut graph = json!({});
        config(false, false).declare_wire(&mut graph);
        assert_eq!(
            graph,
            json!({"framing":"ndjson","terminal":"finish","terminal_json_pointer":"/kind",
            "terminal_json_equals":{"/data/__system_finish__":[]}})
        );
        let mut sse = json!({});
        config(true, false).declare_wire(&mut sse);
        assert_eq!(sse, json!({"framing":"sse","terminal":"[DONE]"}));
    }
    #[test]
    fn cumulative_tokens_are_not_chunks_and_must_not_change() {
        let c = config(true, true);
        let mut state = State::default();
        assert_eq!(state.accept(&json!({"output_ids":[1,2,3]}), &c).unwrap(), 3);
        assert_eq!(state.accept(&json!({"output_ids":[1,2,3]}), &c).unwrap(), 0);
        assert_eq!(
            state
                .accept(&json!({"output_ids":[1,2,3,4,5]}), &c)
                .unwrap(),
            2
        );
        assert!(state.accept(&json!({"output_ids":[1,9]}), &c).is_err());
        assert!(state.accept(&json!({"error":"bad"}), &c).is_err());
        state.accept(&json!({"__sse_done__":true}), &c).unwrap();
        assert!(state.accept(&json!({"output_ids":[1]}), &c).is_err());
    }
    #[test]
    fn explicit_sequence_rejects_duplicate_and_reordered_deltas() {
        let mut c = config(true, false);
        c.expected_start = Some(1);
        let mut state = State::default();
        state.accept(&json!({"output_ids":[1,2]}), &c).unwrap();
        assert!(state.accept(&json!({"output_ids":[2,3]}), &c).is_err());
        assert!(state.accept(&json!({"output_ids":[4,3]}), &c).is_err());
        assert_eq!(state.accept(&json!({"output_ids":[3,4]}), &c).unwrap(), 2);
    }
    #[test]
    fn token_arrays_reject_null_members_without_losing_empty_field_semantics() {
        for cumulative in [false, true] {
            let mut c = config(true, cumulative);
            c.expected_start = Some(1);
            let mut state = State::default();
            assert_eq!(state.accept(&json!({"output_ids":null}), &c).unwrap(), 0);
            for bad in [
                json!([1, null, 2]),
                json!([[1], [null], [2]]),
                json!([true]),
                json!([1.0]),
            ] {
                assert!(state.accept(&json!({"output_ids":bad}), &c).is_err());
                assert!(state.ids.is_empty());
            }
            assert_eq!(
                state.accept(&json!({"output_ids":[[1],[2]]}), &c).unwrap(),
                2
            );
        }
        let mut c = config(true, false);
        c.pointer = "/choices/0/delta/content".into();
        c.event_name = Some("output_tokens".into());
        let mut state = State::default();
        assert!(state
            .accept(
                &json!({"choices":[{"delta":{"content":[
                    {"type":"omni_event","name":"output_tokens","data":[1,null,2]}
                ]}}]}),
                &c
            )
            .is_err());
        assert!(state.ids.is_empty());
    }
    #[test]
    fn named_events_ignore_text_and_other_payloads() {
        let mut c = config(true, false);
        c.pointer = "/choices/0/delta/content".into();
        c.event_name = Some("output_tokens".into());
        let mut state = State::default();
        assert_eq!(
            state
                .accept(&json!({"choices":[{"delta":{"content":"hello"}}]}), &c)
                .unwrap(),
            0
        );
        assert_eq!(
            state
                .accept(
                    &json!({"choices":[{"delta":{"content":[
                        {"type":"text","text":"hello"},
                        {"type":"omni_event","name":"audio","data":[999]},
                        {"type":"omni_event","name":"output_tokens","data":[1,2]}
                    ]}}]}),
                    &c
                )
                .unwrap(),
            2
        );
    }
    #[test]
    fn graph_delta_and_terminal_consistency() {
        let c = config(false, false);
        let mut state = State::default();
        assert_eq!(
            state
                .accept(
                    &json!({"kind":"wait","data":{"output_tokens":[[1],[2]]}}),
                    &c
                )
                .unwrap(),
            2
        );
        assert!(state.accept(&json!({"kind":"finish","data":{"__system_finish__":[],"full_output_tokens":[1,3]}}), &c).is_err());
        state.accept(&json!({"kind":"finish","data":{"__system_finish__":[],"full_output_tokens":[1,2]}}), &c).unwrap();
        assert!(state.finished);
    }

    #[test]
    fn business_finish_does_not_duplicate_tokens_or_complete_the_graph() {
        let c = config(false, false);
        let mut state = State::default();
        assert_eq!(
            state
                .accept(&json!({"kind":"wait","data":{"output_tokens":[1,2]}}), &c)
                .unwrap(),
            2
        );
        assert_eq!(state.accept(&json!({"kind":"finish","data":{"output_tokens":[1,2],"full_output_tokens":[1,2]}}), &c).unwrap(), 0);
        assert!(!state.finished, "EOF here must remain an incomplete stream");
        assert_eq!(state.ids, [1, 2]);
        assert_eq!(state.accept(&json!({"kind":"finish","data":{"__system_finish__":[],"full_output_tokens":[1,2]}}), &c).unwrap(), 0);
        assert!(state.finished);
        assert!(state
            .accept(&json!({"kind":"finish","data":{}}), &c)
            .is_err());
    }

    #[test]
    fn error_after_business_finish_is_not_success() {
        let c = config(false, false);
        let mut state = State::default();
        state
            .accept(&json!({"kind":"finish","data":{}}), &c)
            .unwrap();
        assert!(state
            .accept(&json!({"kind":"error","error":"physical drain failed"}), &c)
            .is_err());
        assert!(!state.finished);
    }
}
