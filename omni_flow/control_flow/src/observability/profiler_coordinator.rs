//! Native lifecycle decisions for Python-owned Awaitable backend hooks.
//! The boundary executes plans and returns callback results; it owns no policy.
use super::{collector, config, profiler::valid_session};
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct ProfilerControlSession {
    stage: Option<String>,
    context: Value,
    result: Option<Value>,
}
impl ProfilerControlSession {
    pub fn new(context: Value) -> Self {
        Self {
            stage: Some("begin".into()),
            context,
            result: None,
        }
    }
    pub fn step(
        &mut self,
        callbacks: Option<Value>,
        backend_session: Option<Value>,
        external_running: bool,
    ) -> Result<Value, String> {
        if let Some(callbacks) = callbacks {
            self.context["callbacks"] = callbacks;
        }
        if let Some(backend_session) = backend_session {
            self.context["backend_session"] = backend_session;
        }
        self.context["external_running"] = json!(external_running);
        let Some(stage) = self.stage.as_deref() else {
            return Ok(json!({
                "done": true,
                "actions": [],
                "result": self.result.clone().unwrap_or(Value::Null),
                "state": self.state_snapshot(),
            }));
        };
        let plan = advance(stage, self.context.clone())?;
        self.context = plan["context"].clone();
        self.stage = plan["next"].as_str().map(str::to_owned);
        if self.stage.is_none() {
            self.result = Some(plan["result"].clone());
        }
        Ok(json!({
            "done": self.stage.is_none(),
            "actions": plan["actions"],
            "result": self.result.clone().unwrap_or(Value::Null),
            "state": self.state_snapshot(),
        }))
    }
    fn state_snapshot(&self) -> Value {
        json!({
            "deadline_session": self.context.get("deadline_session").cloned().unwrap_or(Value::Null),
            "timeline_sessions": self.context.get("timeline_sessions").cloned().unwrap_or_else(|| json!([])),
            "backend_error": self.context.get("backend_error").cloned().unwrap_or(Value::Null),
        })
    }
}

fn callbacks(c: &Value) -> Vec<Value> {
    c.get("callbacks")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}
fn errors(c: &Value) -> Vec<String> {
    callbacks(c)
        .into_iter()
        .flat_map(|v| {
            let mut errors = v
                .get("errors")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_else(Vec::new);
            if let Some(error) = v.get("error").and_then(Value::as_str) {
                errors.push(error.into());
            }
            errors
        })
        .collect()
}
fn timeline_error(c: &Value, fallback: &str) -> Option<String> {
    let callbacks = callbacks(c);
    let cb = callbacks.last()?;
    if let Some(error) = cb.get("error").and_then(Value::as_str) {
        return Some(error.into());
    }
    let response = cb.get("response").unwrap_or(&Value::Null);
    if !response.get("success").is_some_and(config::value_truthy) {
        return Some(
            response
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or(fallback)
                .into(),
        );
    }
    None
}
fn sessions(c: &Value) -> Vec<String> {
    c.get("timeline_sessions")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}
fn remove_session(c: &mut Value, session: &str) {
    let mut values = sessions(c);
    values.retain(|v| v != session);
    c["timeline_sessions"] = json!(values);
}
fn failed(c: &mut Value, errors: &[String]) {
    if !errors.is_empty() {
        c["result"]["success"] = json!(false);
        c["result"]["error"] = json!(errors.join("; "));
    }
}
fn plan(context: Value, next: &str, actions: Vec<Value>) -> Value {
    json!({"context":context,"next":next,"actions":actions})
}
fn start_failure(mut c: Value, error: String, session: &str) -> Value {
    c["backend_error"] = json!(error);
    c["result"]["success"] = json!(false);
    c["result"]["error"] = c["backend_error"].clone();
    plan(
        c,
        "start_native_rollback_done",
        vec![json!({"op":"native","body":{"action":"stop","session":session}})],
    )
}
pub fn advance(stage: &str, mut c: Value) -> Result<Value, String> {
    let body = c.get("body").cloned().unwrap_or_else(|| json!({}));
    let action = body.get("action").and_then(Value::as_str).unwrap_or("");
    let session = body.get("session").and_then(Value::as_str).unwrap_or("");
    let success = c
        .get("result")
        .and_then(|v| v.get("success"))
        .is_some_and(config::value_truthy);
    match stage {
        "begin" => {
            let mut actions = vec![];
            if action == "start" && success && c.get("deadline_session") != body.get("session") {
                c["deadline_session"] = json!(session);
                actions.push(json!({"op":"arm_timeout","session":session,"duration_s":body.get("duration_s").cloned().unwrap_or(json!(10))}));
            }
            if (action == "start" && success) || (action == "stop" && valid_session(session)) {
                actions.push(json!({"op":"external","body":body}));
            }
            Ok(plan(c, "external_done", actions))
        }
        "external_done" => {
            let errs = errors(&c);
            c["external_errors"] = json!(errs);
            if action == "start" && !errs.is_empty() {
                Ok(plan(
                    c,
                    "external_rollback_done",
                    vec![
                        json!({"op":"external","body":{"action":"stop","session":session}}),
                        json!({"op":"native","body":{"action":"stop","session":session}}),
                    ],
                ))
            } else {
                failed(&mut c, &errs);
                Ok(plan(c, "owned", vec![]))
            }
        }
        "external_rollback_done" => {
            let mut errs = c["external_errors"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect::<Vec<_>>();
            errs.extend(errors(&c));
            if let Some(response) = callbacks(&c)
                .last()
                .and_then(|v| v.get("response"))
                .cloned()
            {
                c["result"] = response;
            }
            failed(&mut c, &errs);
            Ok(plan(c, "owned", vec![]))
        }
        "owned" => {
            let owns = sessions(&c).iter().any(|v| v == session);
            let backend_owned = body.get("session").is_some_and(Value::is_string)
                && c.get("backend_session").and_then(Value::as_str) == Some(session);
            if action == "stop" && (owns || backend_owned) {
                c["cleanup_errors"] = json!([]);
                if owns {
                    Ok(plan(
                        c,
                        "stop_timeline_done",
                        vec![json!({"op":"timeline","body":{"action":"stop","session":session}})],
                    ))
                } else {
                    Ok(plan(
                        c,
                        "stop_backend_done",
                        vec![json!({"op":"backend","body":body})],
                    ))
                }
            } else if action == "start" && success {
                let mut values = sessions(&c);
                if !values.iter().any(|v| v == session) {
                    values.push(session.into());
                }
                c["timeline_sessions"] = json!(values);
                let mut timeline = body.clone();
                timeline["request_timeline"] = json!(true);
                Ok(plan(
                    c,
                    "start_timeline_done",
                    vec![json!({"op":"timeline","body":timeline})],
                ))
            } else {
                Ok(plan(c, "finish", vec![]))
            }
        }
        "stop_timeline_done" => {
            if let Some(error) = timeline_error(&c, "timeline control failed") {
                c["cleanup_errors"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!(error));
            } else {
                remove_session(&mut c, session);
            }
            Ok(plan(
                c,
                "stop_backend_done",
                vec![json!({"op":"backend","body":body})],
            ))
        }
        "stop_backend_done" => {
            let mut errs = c["cleanup_errors"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect::<Vec<_>>();
            errs.extend(errors(&c));
            c["backend_error"] = if errs.is_empty() {
                Value::Null
            } else {
                json!(errs.join("; "))
            };
            failed(&mut c, &errs);
            Ok(plan(c, "finish", vec![]))
        }
        "start_timeline_done" => {
            if let Some(error) = timeline_error(&c, "timeline control failed") {
                Ok(start_failure(c, error, session))
            } else {
                Ok(plan(
                    c,
                    "start_backend_done",
                    vec![json!({"op":"backend","body":body})],
                ))
            }
        }
        "start_backend_done" => {
            let errs = errors(&c);
            if let Some(error) = errs.first() {
                Ok(start_failure(c, error.clone(), session))
            } else {
                if callbacks(&c)
                    .last()
                    .is_some_and(|v| v.get("skipped") != Some(&json!(true)))
                {
                    c["backend_error"] = Value::Null;
                }
                Ok(plan(c, "finish", vec![]))
            }
        }
        "start_native_rollback_done" => {
            c["result"]["running"] = callbacks(&c)
                .last()
                .and_then(|v| v.get("response"))
                .and_then(|v| v.get("running"))
                .cloned()
                .unwrap_or(json!(false));
            Ok(plan(
                c,
                "start_timeline_rollback_done",
                vec![json!({"op":"timeline","body":{"action":"stop","session":session}})],
            ))
        }
        "start_timeline_rollback_done" => {
            if let Some(error) = timeline_error(&c, "timeline rollback failed") {
                let prior = c["result"]["error"].as_str().unwrap_or("");
                c["result"]["error"] = json!(format!("{prior}; timeline rollback: {error}"));
            } else {
                remove_session(&mut c, session);
            }
            Ok(plan(c, "finish", vec![]))
        }
        "finish" => {
            if action == "status" && c.get("backend_error").is_some_and(config::value_truthy) {
                c["result"]["success"] = json!(false);
                c["result"]["error"] = c["backend_error"].clone();
            }
            c["result"]["backend_running"] = json!(
                c.get("backend_session").is_some_and(config::value_truthy)
                    || c.get("external_running").is_some_and(config::value_truthy)
            );
            c["result"]["role"] = c.get("role").cloned().unwrap_or(Value::Null);
            c["result"]["instance_id"] = c.get("instance_id").cloned().unwrap_or(Value::Null);
            c["result"]["process"] = collector::process_identity();
            Ok(json!({"result":c["result"],"context":c,"next":null,"actions":[]}))
        }
        _ => Err(format!("unknown profiler coordinator stage {stage}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stateful_session_drives_start_and_stop_without_caller_stage_tracking() {
        let mut session = ProfilerControlSession::new(json!({
            "body": {"action": "start", "session": "s1", "duration_s": 5},
            "result": {"success": true, "running": true},
            "role": "worker",
            "instance_id": "127.0.0.1:8000",
            "deadline_session": null,
            "timeline_sessions": [],
            "backend_session": null,
            "backend_error": null,
            "external_running": false,
        }));
        let first = session.step(None, None, false).unwrap();
        assert_eq!(first["done"], false);
        assert_eq!(first["actions"].as_array().unwrap().len(), 2);
        assert_eq!(first["state"]["deadline_session"], "s1");

        let after_ext = session
            .step(Some(json!([{"op": "arm_timeout"}, {"op": "external", "errors": []}])), None, false)
            .unwrap();
        assert_eq!(after_ext["done"], false);
        let owned = session.step(Some(json!([])), None, false).unwrap();
        assert_eq!(owned["actions"][0]["op"], "timeline");
        assert_eq!(owned["state"]["timeline_sessions"], json!(["s1"]));
        let after_tl = session
            .step(Some(json!([{"op": "timeline", "response": {"success": true}}])), None, false)
            .unwrap();
        assert_eq!(after_tl["actions"][0]["op"], "backend");
        let after_backend = session
            .step(Some(json!([{"op": "backend", "skipped": true}])), None, false)
            .unwrap();
        assert_eq!(after_backend["done"], false);
        let done = session.step(Some(json!([])), None, false).unwrap();
        assert_eq!(done["done"], true);
        assert_eq!(done["result"]["success"], true);
        assert_eq!(done["result"]["role"], "worker");
    }
}
