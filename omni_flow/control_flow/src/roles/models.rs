//! Role-facing request/result values and native ownership/terminal gates.
use crate::protocol::events::{ResultEnvelope, ResultKind, SYSTEM_FINISH};
use crate::protocol::ids::RequestKey;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestMeta {
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub dp_room: i64,
    #[serde(default)]
    pub meta: Map<String, Value>,
    #[serde(default)]
    pub user_meta: Map<String, Value>,
    #[serde(default)]
    pub gc_id: Option<String>,
    #[serde(default)]
    pub config_from_graph: Map<String, Value>,
}
impl RequestMeta {
    pub fn request_key(&self) -> Result<Option<RequestKey>> {
        match self.gc_id.as_deref().filter(|value| !value.is_empty()) {
            Some(gc) if !self.session_id.is_empty() => {
                RequestKey::new(&self.session_id, gc).map(Some)
            }
            _ => Ok(None),
        }
    }
}

/// Strip the framework metadata namespace while retaining opaque field handles.
pub fn request_meta_from_invocation(
    request: &RequestKey,
    user_meta: &Map<String, Value>,
    config: &Map<String, Value>,
) -> Result<RequestMeta> {
    let dp_room = match user_meta.get("dp_room") {
        None | Some(Value::Null) => 0,
        Some(Value::Bool(value)) => i64::from(*value),
        Some(Value::Number(value)) => value
            .as_i64()
            .or_else(|| value.as_f64().map(|value| value as i64))
            .ok_or_else(|| Error::Runtime("invalid dp_room".into()))?,
        Some(Value::String(value)) => value
            .parse()
            .map_err(|_| Error::Runtime("invalid dp_room".into()))?,
        _ => return Err(Error::Runtime("invalid dp_room".into())),
    };
    let meta = match user_meta.get("_request_meta") {
        None => Map::new(),
        Some(Value::Object(value)) => value.clone(),
        _ => return Err(Error::Runtime("request metadata must be a mapping".into())),
    };
    Ok(RequestMeta {
        session_id: request.session_id().into(),
        gc_id: Some(request.gc_id().into()),
        dp_room,
        meta,
        user_meta: user_meta
            .iter()
            .filter(|(key, _)| key.as_str() != "_request_meta" && key.as_str() != "dp_room")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
        config_from_graph: config.clone(),
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphCallResult {
    pub kind: ResultKind,
    pub success: bool,
    pub session_id: String,
    pub gc_id: String,
    #[serde(default)]
    pub wait_outputs_or: Map<String, Value>,
    #[serde(default)]
    pub finish_flags_or: Map<String, Value>,
    #[serde(default)]
    pub error: Option<String>,
}
impl GraphCallResult {
    pub fn is_system_finish(&self) -> bool {
        self.kind == ResultKind::SystemFinish
    }
}
pub fn result_from_envelope(envelope: &ResultEnvelope) -> GraphCallResult {
    let mut result = GraphCallResult {
        kind: envelope.kind,
        success: true,
        session_id: envelope.request.session_id().into(),
        gc_id: envelope.request.gc_id().into(),
        wait_outputs_or: Map::new(),
        finish_flags_or: Map::new(),
        error: None,
    };
    match envelope.kind {
        ResultKind::Wait => result.wait_outputs_or = envelope.data.as_ref().clone(),
        ResultKind::BusinessFinish => result.finish_flags_or = envelope.data.as_ref().clone(),
        ResultKind::Error => {
            result.success = false;
            result.error = Some(envelope.error.clone().unwrap_or_else(|| {
                envelope
                    .data
                    .get("error_msg")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .into()
            }));
        }
        ResultKind::SystemFinish => {
            result.success = envelope.success.unwrap_or(false);
            result
                .finish_flags_or
                .insert(SYSTEM_FINISH.into(), Value::Array(vec![]));
            result.error = envelope.error.clone();
        }
    }
    result
}

/// A Python callback may own tensors or media objects. Rust chooses its unique
/// owner; the language boundary executes the callback after this gate returns.
#[derive(Debug, Default)]
pub struct ReleaseGate {
    released: AtomicBool,
}
impl ReleaseGate {
    pub fn claim(&self) -> bool {
        !self.released.swap(true, Ordering::AcqRel)
    }
    pub fn released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }
}

#[derive(Debug, Default)]
pub struct ResultStreamGuard {
    terminal: bool,
}
impl ResultStreamGuard {
    pub fn allow_after_cancel(kind: ResultKind, cancelled: bool) -> bool {
        !cancelled || matches!(kind, ResultKind::Error | ResultKind::SystemFinish)
    }
    pub fn observe(&mut self, kind: ResultKind) -> Result<bool> {
        if self.terminal {
            return Err(Error::Runtime(
                "result received after terminal result".into(),
            ));
        }
        self.terminal = matches!(kind, ResultKind::Error | ResultKind::SystemFinish);
        Ok(self.terminal)
    }
    pub fn finish(&self) -> Result<()> {
        if self.terminal {
            Ok(())
        } else {
            Err(Error::Runtime(
                "graph call ended without a terminal result".into(),
            ))
        }
    }
    pub fn has_terminal(&self) -> bool {
        self.terminal
    }
    pub fn validate_complete(kinds: &[ResultKind]) -> Result<()> {
        let terminals: Vec<_> = kinds
            .iter()
            .enumerate()
            .filter(|(_, kind)| matches!(kind, ResultKind::Error | ResultKind::SystemFinish))
            .map(|(index, _)| index)
            .collect();
        if !kinds.is_empty() && terminals == [kinds.len() - 1] {
            Ok(())
        } else {
            Err(Error::Runtime(
                "result stream must end with exactly one terminal result".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::events::{make_result, make_system_finish, TerminalStatus};
    use serde_json::json;
    use std::sync::Arc;
    #[test]
    fn release_has_one_owner_even_across_threads() {
        let gate = Arc::new(ReleaseGate::default());
        let workers: Vec<_> = (0..64)
            .map(|_| {
                let gate = gate.clone();
                std::thread::spawn(move || gate.claim() as usize)
            })
            .collect();
        assert_eq!(
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .sum::<usize>(),
            1
        );
        assert!(gate.released());
    }
    #[test]
    fn terminal_guard_rejects_early_end_and_duplicate_terminal() {
        let mut guard = ResultStreamGuard::default();
        assert!(guard.finish().is_err());
        assert!(!guard.observe(ResultKind::Wait).unwrap());
        assert!(guard.observe(ResultKind::Error).unwrap());
        assert!(guard.observe(ResultKind::SystemFinish).is_err());
        assert!(guard.finish().is_ok());
        assert!(ResultStreamGuard::validate_complete(&[
            ResultKind::Wait,
            ResultKind::SystemFinish
        ])
        .is_ok());
        assert!(ResultStreamGuard::validate_complete(&[
            ResultKind::Error,
            ResultKind::SystemFinish
        ])
        .is_err());
    }
    #[test]
    fn public_frames_follow_protocol_terminal_kind() {
        let request = RequestKey::new("s", "g").unwrap();
        let wait = make_result(
            request.clone(),
            0,
            ResultKind::Wait,
            json!({"value":1}).as_object().unwrap().clone(),
            None,
        )
        .unwrap();
        assert_eq!(
            result_from_envelope(&wait).wait_outputs_or["value"],
            json!(1)
        );
        let terminal = make_system_finish(request, 1, TerminalStatus::Succeeded, None).unwrap();
        assert!(result_from_envelope(&terminal).is_system_finish());
    }
}
