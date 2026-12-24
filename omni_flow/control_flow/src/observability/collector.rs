use super::report::GlobalReport;
use super::{config, monotonic_now, wall_now, Aggregator, Span, StatSnapshot, TimelineRecorder};
use crate::{Error, Result};
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::sync::OnceLock;

pub type ParticipantResults = Vec<(String, Option<Value>)>;
/// Bridge capture control through the shared Rust Data Flow SDK. This is not
/// on the inference path and never substitutes the bridge's process identity.
pub fn attach_native_mm(endpoint: &str, mut response: Value, action: &str, body: &Value) -> Value {
    use omni_flow_data_flow_v2::sdk::{RpcClient, RpcLimits};
    let observe=(|| {
        let client=RpcClient::connect(std::path::Path::new(endpoint), RpcLimits {
            data_connections:1, control_connections:1,
            framing_timeout:std::time::Duration::from_secs(5), ..Default::default()
        })?;
        let mut query=json!({"action":if action=="control" {body.get("action").cloned().unwrap_or(Value::Null)} else {json!(action)}});
        for key in ["session","trace_id","include_spans"] {
            if let Some(value)=body.get(key) {query[key]=value.clone();}
        }
        client.call(json!({"method":"observe","query":query}))
    })();
    let participant=observe.unwrap_or_else(|failure|json!({"success":false,"role":"memory_manager","instance_id":endpoint,"error":failure.to_string()}));
    response["native_participants"]=json!([participant]);
    response
}

/// A structured participant rejection is still an acknowledgement. In
/// particular, a stopped recorder reports an unknown/retired profile session
/// with its process identity; dropping it makes a healthy stop look like EOF.
pub fn participant_response(raw: Value, identify_targets: bool) -> Option<Value> {
    if !raw.is_object() {return None;}
    if raw.get("error").is_some_and(config::value_truthy)
        && !raw.get("process").is_some_and(Value::is_object) {
        identify_targets.then(||json!({"success":false,"error":raw["error"]}))
    } else {
        Some(raw.get("result").cloned().unwrap_or(raw))
    }
}

/// Several roles can bridge one daemon. Deduplicate only the same actual
/// process, preserving failed observations and restarts as separate evidence.
pub fn expand_native_participants(responses: ParticipantResults) -> ParticipantResults {
    let mut results=Vec::new();
    let mut seen=std::collections::HashSet::new();
    for (role,mut response) in responses {
        let participants=response.as_mut().and_then(Value::as_object_mut)
            .and_then(|value|value.remove("native_participants")).unwrap_or(Value::Null);
        results.push((role,response));
        for participant in participants.as_array().into_iter().flatten() {
            let identity=json!([participant.get("role"),participant.get("instance_id"),participant.get("process").and_then(|p|p.get("process_id"))]).to_string();
            if seen.insert(identity) {
                results.push((participant.get("role").and_then(Value::as_str).unwrap_or("memory_manager").into(),Some(participant.clone())));
            }
        }
    }
    results
}

pub fn new_session() -> String {
    format!("tl-{}", &super::unique_hex()[..12])
}
pub fn process_identity() -> Value {
    static ID: OnceLock<String> = OnceLock::new();
    let before = (monotonic_now() * 1e9) as u64;
    let wall = (wall_now() * 1e9) as u64;
    let after = (monotonic_now() * 1e9) as u64;
    let pid = std::process::id();
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .unwrap_or_else(|_| std::env::var("HOSTNAME").unwrap_or_default())
        .trim()
        .to_string();
    let process = ID.get_or_init(super::unique_hex);
    json!({"host":host,"pid":pid,"process_id":format!("{process}:{pid}"),"monotonic_ns":(before+after)/2,"wall_ns":wall,"anchor_bracket_ns":after-before})
}
pub fn participant_summary(results: &ParticipantResults) -> Value {
    let participants:Vec<_>=results.iter().map(|(role,response)|{
    let success=response.as_ref().is_some_and(|v|v.get("success").is_some_and(config::value_truthy)&&!v.get("error").is_some_and(config::value_truthy));
    let error=response.as_ref().and_then(|v|v.get("error")).filter(|v|config::value_truthy(v)).cloned().unwrap_or_else(||if response.as_ref().is_none_or(|v|v.as_object().is_some_and(|v|v.is_empty())){json!("no response")}else{Value::Null});
    json!({"role":role,"instance_id":response.as_ref().and_then(|v|v.get("instance_id")),"process":response.as_ref().and_then(|v|v.get("process")),"success":success,"error":error,"diagnostics":response.as_ref().and_then(|v|v.get("diagnostics")).cloned().unwrap_or_else(||json!({}))})
}).collect();
    let acknowledged = participants.iter().filter(|p| p["success"] == true).count();
    json!({"complete":!participants.is_empty()&&acknowledged==participants.len(),"discovered_instances":participants.len(),"acknowledged_instances":acknowledged,"participants":participants})
}
pub fn handle_dump(
    recorder: &TimelineRecorder,
    role: &str,
    instance: Option<&str>,
    body: &Value,
) -> Value {
    json!({"success":true,"role":role,"instance_id":instance,"process":process_identity(),"enabled":config::is_enabled(),"stats":recorder.snapshot(body.get("session").and_then(Value::as_str)),"diagnostics":recorder.diagnostics()})
}
pub fn handle_ctrl(
    recorder: &TimelineRecorder,
    role: &str,
    instance: Option<&str>,
    body: &Value,
) -> Value {
    let action = body.get("action").and_then(Value::as_str).unwrap_or("");
    let session = body.get("session").and_then(Value::as_str).unwrap_or("");
    if action == "start" {
        let session = if session.is_empty() {
            new_session()
        } else {
            session.into()
        };
        let request = body
            .get("request_timeline")
            .map(|v| {
                if let Some(s) = v.as_str() {
                    matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                } else {
                    config::value_truthy(v)
                }
            })
            .unwrap_or(true);
        recorder.begin_profile_session(&session, request);
        return json!({"success":true,"status":"started","role":role,"instance_id":instance,"process":process_identity(),"session":session,"request_timeline":request});
    }
    if action == "status" || action == "stop" {
        let diagnostics = recorder.profile_status(session);
        if diagnostics["known_session"] != true {
            return json!({"success":false,"error":"unknown profile session","role":role,"instance_id":instance,"process":process_identity(),"session":body.get("session"),"diagnostics":diagnostics});
        }
        if action == "status" {
            return json!({"success":true,"role":role,"instance_id":instance,"process":process_identity(),"session":session,"diagnostics":diagnostics});
        }
        let stats = recorder.end_profile_session(Some(session));
        return json!({"success":true,"status":"stopped","role":role,"instance_id":instance,"process":process_identity(),"session":session,"stats":stats,"diagnostics":recorder.diagnostics()});
    }
    json!({"success":false,"error":format!("unknown action: {action:?}")})
}
pub fn handle_request_trace(
    recorder: &TimelineRecorder,
    role: &str,
    instance: Option<&str>,
    body: &Value,
) -> Value {
    let mut result =
        json!({"success":true,"role":role,"instance_id":instance,"process":process_identity()});
    let trace = body.get("trace_id").and_then(Value::as_str).unwrap_or("");
    if !trace.is_empty() {
        result["trace"] = json!(recorder.request_trace(trace));
    } else {
        let summaries = recorder.request_trace_summaries();
        result["traces"] = if body.get("include_spans").is_some_and(config::value_truthy) {
            json!(summaries
                .into_iter()
                .filter_map(|v| recorder.request_trace(v["trace_id"].as_str().unwrap_or("")))
                .collect::<Vec<_>>())
        } else {
            json!(summaries)
        };
    }
    result
}
pub fn merge_results(results: &ParticipantResults) -> Result<GlobalReport> {
    let mut report = GlobalReport::default();
    for (role, response) in results {
        if let Some(response) = response
            .as_ref()
            .filter(|r| r.get("success").is_some_and(config::value_truthy))
        {
            if let Some(stats) = response.get("stats").filter(|v| !v.is_null()) {
                let snapshot: StatSnapshot = serde_json::from_value(stats.clone())
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                report.merge_role(role, snapshot);
            }
        }
    }
    Ok(report)
}
pub fn request_trace_report(holders: &[Value]) -> Result<GlobalReport> {
    let mut by_role = IndexMap::<String, Aggregator>::new();
    for holder in holders {
        let role = holder
            .get("role")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown");
        let agg = by_role
            .entry(role.into())
            .or_insert_with(|| Aggregator::new(3600.0, config::windows_sec(), 10, 4096));
        if let Some(spans) = holder
            .get("trace")
            .and_then(|v| v.get("spans"))
            .and_then(Value::as_array)
        {
            for raw in spans {
                let span: Span = serde_json::from_value(raw.clone())
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                agg.submit(span);
            }
        }
    }
    let mut report = GlobalReport::default();
    for (role, agg) in by_role {
        agg.flush();
        report.merge_role(&role, agg.snapshot());
    }
    Ok(report)
}
pub fn request_trace_payload(id: &str, holders: Vec<Value>) -> Result<Value> {
    let report = request_trace_report(&holders)?;
    Ok(
        json!({"trace_id":id,"traces":holders,"report":report.to_value(),"report_text":report.render_text(&["cum".into()])}),
    )
}
pub fn collect_request_traces(
    results: &ParticipantResults,
    requested: Option<&str>,
) -> Result<Value> {
    let mut traces = IndexMap::<String, Vec<Value>>::new();
    for (role, response) in results {
        let Some(response) = response
            .as_ref()
            .filter(|r| r.get("success").is_some_and(config::value_truthy))
        else {
            continue;
        };
        let values = if requested.is_some() {
            response
                .get("trace")
                .filter(|v| !v.is_null())
                .into_iter()
                .collect::<Vec<_>>()
        } else {
            response
                .get("traces")
                .and_then(Value::as_array)
                .map(|v| v.iter().collect())
                .unwrap_or_default()
        };
        for trace in values {
            let id = trace.get("trace_id").and_then(Value::as_str).unwrap_or("");
            if !id.is_empty() {
                traces.entry(id.into()).or_default().push(
                    json!({"role":role,"instance_id":response.get("instance_id"),"trace":trace}),
                );
            }
        }
    }
    if let Some(id) = requested {
        return request_trace_payload(id, traces.shift_remove(id).unwrap_or_default());
    }
    let mut names: Vec<_> = traces.keys().cloned().collect();
    names.sort_by(|a, b| b.cmp(a));
    Ok(
        json!({"traces":names.into_iter().map(|id|request_trace_payload(&id,traces.shift_remove(&id).unwrap())).collect::<Result<Vec<_>>>()?}),
    )
}
pub fn collect_trace_summaries(results: &ParticipantResults) -> Value {
    let mut traces = IndexMap::<String, Value>::new();
    for (role, response) in results {
        let Some(response) = response
            .as_ref()
            .filter(|r| r.get("success").is_some_and(config::value_truthy))
        else {
            continue;
        };
        for item in response
            .get("traces")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let id = item.get("trace_id").and_then(Value::as_str).unwrap_or("");
            if id.is_empty() {
                continue;
            }
            let merged=traces.entry(id.into()).or_insert_with(||json!({"trace_id":id,"gc_id":item.get("gc_id").cloned().unwrap_or(json!("")),"session_id":item.get("session_id").cloned().unwrap_or(json!("")),"request_id":item.get("request_id").cloned().unwrap_or(json!("")),"span_count":0,"dropped_spans":0,"roles":[]}));
            let count = item.get("span_count").and_then(Value::as_u64).unwrap_or(0);
            merged["span_count"] = json!(merged["span_count"].as_u64().unwrap() + count);
            merged["dropped_spans"] = json!(
                merged["dropped_spans"].as_u64().unwrap()
                    + item
                        .get("dropped_spans")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
            );
            merged["roles"].as_array_mut().unwrap().push(
                json!({"role":role,"instance_id":response.get("instance_id"),"span_count":count}),
            );
        }
    }
    json!({"traces":traces.into_values().collect::<Vec<_>>()})
}

#[cfg(test)]
mod native_participant_tests {
    use super::*;
    #[test]
    fn retired_participant_response_preserves_identity_and_diagnostics() {
        let response=json!({"success":false,"error":"unknown profile session",
            "role":"worker","instance_id":"endpoint","process":{"process_id":"worker:1"},
            "diagnostics":{"known_session":false},"native_participants":[{"role":"memory_manager","success":true}]});
        assert_eq!(participant_response(response.clone(),false),Some(response.clone()));
        assert_eq!(participant_response(response.clone(),true),Some(response));
        let failure=json!({"success":false,"error":"handler failed"});
        assert_eq!(participant_response(failure.clone(),false),None);
        assert_eq!(participant_response(failure,true),Some(json!({"success":false,"error":"handler failed"})));
    }
    #[test]
    fn shared_daemon_is_deduplicated_but_failures_and_restarts_remain_visible() {
        let daemon=json!({"role":"memory_manager","instance_id":"socket","process":{"process_id":"old"},"success":true});
        let mut restarted=daemon.clone();restarted["process"]["process_id"]=json!("new");
        let failed=json!({"role":"memory_manager","instance_id":"socket","success":false,"error":"offline"});
        let rows=expand_native_participants(vec![
            ("a".into(),Some(json!({"success":true,"native_participants":[daemon.clone()]}))),
            ("b".into(),Some(json!({"success":true,"native_participants":[daemon,restarted,failed]}))),
        ]);
        assert_eq!(rows.iter().filter(|(role,_)|role=="memory_manager").count(),3);
        assert_eq!(rows.len(),5);
        assert!(rows[0].1.as_ref().unwrap().get("native_participants").is_none());
        assert_eq!(participant_summary(&rows)["complete"],false);
    }
}
