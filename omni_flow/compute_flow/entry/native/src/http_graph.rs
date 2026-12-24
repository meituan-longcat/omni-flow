//! Model-independent graph HTTP framing. Each request owns its protocol state;
//! socket writes and opaque Python materialization are separate adapters.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashSet;

/// Reserved wire proof, generated only from the typed system result kind.
pub const SYSTEM_FINISH: &str = "__system_finish__";
fn business_payload(mut payload: Value) -> Value {
    if let Some(fields) = payload.as_object_mut() { fields.remove(SYSTEM_FINISH); }
    payload
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TerminalPolicy {
    pub retain_keys: Vec<String>,
    pub required_keys: Vec<String>,
}
impl TerminalPolicy {
    pub fn validate(&self) -> Result<()> {
        for (name, keys) in [("retain_keys", &self.retain_keys), ("required_keys", &self.required_keys)] {
            if keys.is_empty() { return Err(Error::Protocol(format!("terminal payload {name} cannot be empty"))); }
            if keys.iter().any(|key| key == SYSTEM_FINISH) { return Err(Error::Protocol("terminal payload policy cannot select the reserved system marker".into())); }
            if keys.iter().any(String::is_empty) { return Err(Error::Protocol(format!("terminal payload {name} must be non-empty strings"))); }
            if keys.iter().collect::<HashSet<_>>().len() != keys.len() {
                return Err(Error::Protocol(format!("terminal payload {name} cannot contain duplicates")));
            }
        }
        let mut missing: Vec<_> = self.required_keys.iter().filter(|key| !self.retain_keys.contains(key)).cloned().collect();
        if !missing.is_empty() {
            missing.sort();
            return Err(Error::Protocol(format!("terminal payload required_keys must be retained: {}", missing.join(", "))));
        }
        Ok(())
    }
    pub fn select(&self, value: &Value) -> Option<Map<String, Value>> {
        let value = value.as_object()?;
        if !self.required_keys.iter().all(|key| value.contains_key(key)) { return None; }
        Some(self.retain_keys.iter().filter_map(|key| value.get(key).map(|value| (key.clone(), value.clone()))).collect())
    }
    pub fn require_selected(&self, graph: &str, selected: Option<Map<String, Value>>) -> Result<Value> {
        selected.map(Value::Object).ok_or_else(|| Error::Runtime(format!(
            "graph {graph:?} reached SYSTEM_FINISH without a WAIT payload containing required keys: {}",
            self.required_keys.join(", "))))
    }
}

pub struct GraphHttpState {
    graph: String,
    policy: Option<TerminalPolicy>,
    selected: Option<Map<String, Value>>,
    text: String,
    business_finished: bool,
    terminal: bool,
    pending_finish: Option<Value>,
}
impl GraphHttpState {
    pub fn new(graph: String, policy: Option<TerminalPolicy>) -> Result<Self> {
        if let Some(policy) = &policy { policy.validate()?; }
        Ok(Self { graph, policy, selected: None, text: String::new(), business_finished: false, terminal: false, pending_finish: None })
    }
    pub fn business_finished(&self) -> bool { self.business_finished }
    /// Framing is closed; a staged system result still requires owner drain.
    pub fn terminal(&self) -> bool { self.terminal }
    pub fn full_text(&self) -> &str { &self.text }
    pub fn wait(&mut self, payload: Value, text: &str) -> Option<Value> {
        if self.terminal { return None; }
        let payload = business_payload(payload);
        self.text.push_str(text);
        if let Some(selected) = self.policy.as_ref().and_then(|policy| policy.select(&payload)) {
            self.selected = Some(selected);
        }
        Some(json!({"kind":"wait", "data":payload}))
    }
    pub fn finish(&mut self, payload: Value, system_finish: bool) -> Option<Value> {
        if self.terminal { return None; }
        let payload = if system_finish {
            self.terminal = true;
            self.policy.as_ref().map(|policy| policy.require_selected(&self.graph, self.selected.take())).unwrap_or(Ok(payload))
                .and_then(|mut payload| {
                    let fields = payload.as_object_mut().ok_or_else(|| Error::Protocol("system HTTP finish payload must be an object".into()))?;
                    fields.insert(SYSTEM_FINISH.into(), json!([]));
                    Ok(payload)
                })
        } else {
            self.business_finished = true;
            Ok(business_payload(payload))
        };
        let frame = match payload {
            Ok(value) => json!({"kind":"finish", "data":value}),
            Err(error) => json!({"kind":"error", "data":error.to_string()}),
        };
        if system_finish {
            self.pending_finish = Some(frame);
            None
        } else { Some(frame) }
    }
    /// Commit only after the original graph-call owner confirms physical drain.
    pub fn commit_finish(&mut self) -> Option<Value> {
        if !self.terminal {
            return self.fail(format!("graph {:?} drained without a physical SYSTEM_FINISH result", self.graph));
        }
        self.pending_finish.take()
    }
    pub fn reset_for_next_chunk(&mut self) {
        self.terminal = false;
        self.business_finished = false;
        self.pending_finish = None;
    }
    pub fn fail(&mut self, message: String) -> Option<Value> {
        if self.terminal && self.pending_finish.is_none() { return None; }
        self.pending_finish.take();
        self.terminal = true;
        Some(json!({"kind":"error", "data":message}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy() -> TerminalPolicy { TerminalPolicy {retain_keys: vec!["result".into(), "summary".into()], required_keys: vec!["result".into()]} }
    #[test]
    fn policies_reject_invalid_schema() {
        for (retained, required) in [(vec![], vec!["x"]), (vec!["x"], vec![]),
            (vec![""], vec![""]), (vec!["x", "x"], vec!["x"]),
            (vec!["x"], vec!["x", "x"]), (vec!["x"], vec!["y"]), (vec![SYSTEM_FINISH], vec![SYSTEM_FINISH])] {
            assert!(TerminalPolicy {retain_keys:retained.into_iter().map(str::to_owned).collect(),
                required_keys:required.into_iter().map(str::to_owned).collect()}.validate().is_err());
        }
    }
    #[test]
    fn interleaved_requests_retain_only_their_last_matching_allowlisted_payload() {
        let mut first=GraphHttpState::new("generate".into(),Some(policy())).unwrap();
        let mut second=GraphHttpState::new("generate".into(),Some(policy())).unwrap();
        first.wait(json!({"result":1,"private":true}),"one");
        second.wait(json!({"result":2,"summary":"second"}),"two");
        first.wait(json!({"result":3}),"three");
        first.wait(json!({"unrelated":4}),"");
        assert_eq!(first.full_text(),"onethree");
        first.finish(json!({}),true);
        assert_eq!(first.commit_finish(),Some(json!({"kind":"finish","data":{"result":3,"__system_finish__":[]}})));
        second.finish(json!({}),true);
        assert_eq!(second.commit_finish(),Some(json!({"kind":"finish","data":{"result":2,"summary":"second","__system_finish__":[]}})));
    }
    #[test]
    fn missing_required_payload_fails_once_and_cancellation_does_not_replace_error() {
        let mut state=GraphHttpState::new("generate".into(),Some(policy())).unwrap();
        assert!(state.finish(json!({}),true).is_none());
        let error=state.commit_finish().unwrap();
        assert_eq!(error["kind"],"error");
        assert!(error["data"].as_str().unwrap().contains("without a WAIT payload"));
        assert!(state.fail("cancelled".into()).is_none());
        assert!(state.wait(json!({"result":9}),"late").is_none());
    }
    #[test]
    fn business_finish_preserves_later_physical_finish_and_explicit_failure() {
        let mut state=GraphHttpState::new("generate".into(),Some(policy())).unwrap();
        assert_eq!(state.finish(json!({"business":true}),false).unwrap()["kind"],"finish");
        assert!(state.business_finished());
        assert!(!state.terminal());
        assert_eq!(state.fail("late physical error".into()).unwrap()["data"], "late physical error");
        let mut state=GraphHttpState::new("generate".into(),None).unwrap();
        assert_eq!(state.fail("cancelled".into()).unwrap()["data"],"cancelled");
        assert!(state.terminal());
    }
    #[test]
    fn business_marker_cannot_close_or_forge_the_physical_result() {
        let mut state=GraphHttpState::new("generate".into(),None).unwrap();
        let business=state.finish(json!({SYSTEM_FINISH:[],"business":1}),false).unwrap();
        assert_eq!(business,json!({"kind":"finish","data":{"business":1}}));
        assert!(!state.terminal());
        assert_eq!(state.wait(json!({SYSTEM_FINISH:[],"later":2}),"").unwrap(),
            json!({"kind":"wait","data":{"later":2}}));
        assert!(state.finish(json!({"full_output_text":"ok"}),true).is_none());
        let physical=state.commit_finish().unwrap();
        assert_eq!(physical,json!({"kind":"finish","data":{SYSTEM_FINISH:[],"full_output_text":"ok"}}));
        assert!(state.terminal());
        assert!(state.finish(json!({}),true).is_none());
        assert!(state.wait(json!({"late":true}),"").is_none());
    }
    #[test]
    fn policy_selects_business_fields_without_losing_physical_proof() {
        let mut state=GraphHttpState::new("generate".into(),Some(policy())).unwrap();
        state.wait(json!({"result":7,SYSTEM_FINISH:["forged"],"private":8}),"");
        state.finish(json!({"business":true,SYSTEM_FINISH:[]}),false).unwrap();
        assert!(state.finish(json!({}),true).is_none());
        assert_eq!(state.commit_finish().unwrap(),
            json!({"kind":"finish","data":{"result":7,SYSTEM_FINISH:[]}}));
    }

    #[test]
    fn received_system_finish_is_not_committed_before_physical_drain() {
        for failure in ["physical drain failed", "cancelled"] {
            let mut state=GraphHttpState::new("run".into(),None).unwrap();
            assert!(state.finish(json!({}),true).is_none());
            assert!(state.terminal());
            assert_eq!(state.fail(failure.into()).unwrap(),json!({"kind":"error","data":failure}));
            assert!(state.commit_finish().is_none());
        }
    }

    #[test]
    fn business_only_eof_is_a_concrete_error() {
        let mut state=GraphHttpState::new("run".into(),None).unwrap();
        state.finish(json!({"business":true}),false);
        let frame=state.commit_finish().unwrap();
        assert_eq!(frame["kind"],"error");
        assert!(frame["data"].as_str().unwrap().contains("without a physical SYSTEM_FINISH"));
    }

}
