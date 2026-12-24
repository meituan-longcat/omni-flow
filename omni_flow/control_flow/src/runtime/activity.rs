//! Pure request lifecycle state. The executor owns notification/wakeup; these
//! transitions never block a thread or acquire a process-global lock.
use crate::protocol::*;
use crate::{Error, Result};
use ahash::AHashMap;
use serde_json::{json, Map, Value};
use std::borrow::Cow;

#[derive(Default)]
pub struct ActivityLedger {
    counts: AHashMap<Cow<'static, str>, u64>,
    source_closed: bool,
    terminal: Option<TerminalStatus>,
}
impl ActivityLedger {
    pub fn new() -> Self {
        Self::default()
    }
    #[inline]
    fn key(kind: &str) -> Cow<'static, str> {
        match kind {
            "delivery" => Cow::Borrowed("delivery"),
            "activation" => Cow::Borrowed("activation"),
            "inbound" => Cow::Borrowed("inbound"),
            "remote-fence" => Cow::Borrowed("remote-fence"),
            "fence-admission" => Cow::Borrowed("fence-admission"),
            _ => Cow::Owned(kind.to_owned()),
        }
    }
    pub fn acquire(&mut self, kind: &str, count: u64) -> Result<()> {
        if count == 0 {
            return Err(Error::Runtime("activity count must be positive".into()));
        }
        if let Some(slot) = self.counts.get_mut(kind) {
            *slot = slot
                .checked_add(count)
                .ok_or_else(|| Error::Capacity("activity counter overflow".into()))?;
        } else {
            self.counts.insert(Self::key(kind), count);
        }
        Ok(())
    }
    pub fn release(&mut self, kind: &str, count: u64) -> Result<()> {
        if count == 0 {
            return Err(Error::Runtime(format!(
                "invalid release for activity {kind:?}"
            )));
        }
        let Some(slot) = self.counts.get_mut(kind) else {
            return Err(Error::Runtime(format!(
                "invalid release for activity {kind:?}"
            )));
        };
        if *slot < count {
            return Err(Error::Runtime(format!(
                "invalid release for activity {kind:?}"
            )));
        }
        if *slot == count {
            self.counts.remove(kind);
        } else {
            *slot -= count;
        }
        Ok(())
    }
    pub fn close_source(&mut self) {
        self.source_closed = true;
    }
    pub fn fix_terminal(&mut self, status: TerminalStatus) -> TerminalStatus {
        self.terminal = Some(self.terminal.map_or(status, |old| old.merge_candidate(status)));
        self.terminal.unwrap()
    }
    pub fn terminal(&self) -> Option<TerminalStatus> {
        self.terminal
    }
    pub fn counts(&self) -> &AHashMap<Cow<'static, str>, u64> {
        &self.counts
    }
    pub fn is_sole(&self, kind: &str, expected: u64) -> bool {
        self.counts.len() == 1 && self.counts.get(kind) == Some(&expected)
    }
    pub fn idle(&self) -> bool {
        self.source_closed && self.counts.is_empty()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamState {
    Open,
    Closing,
    Finished,
}
pub struct ResultStream {
    request: RequestKey,
    result_id_prefix: crate::protocol::ids::ResultIdPrefix,
    results: Vec<ResultEnvelope>,
    result_indices: AHashMap<String, usize>,
    sequence: Index,
    state: StreamState,
    accepted_events: AHashMap<String, (ResultEnvelope, ResultEnvelope)>,
    reserved_finish: Option<ResultEnvelope>,
}
impl ResultStream {
    pub fn new(request: RequestKey) -> Self {
        let result_id_prefix = crate::protocol::ids::ResultIdPrefix::new(&request);
        Self {
            request,
            result_id_prefix,
            results: vec![],
            result_indices: AHashMap::new(),
            sequence: Index::ZERO,
            state: StreamState::Open,
            accepted_events: AHashMap::new(),
            reserved_finish: None,
        }
    }
    pub fn emit(
        &mut self,
        kind: ResultKind,
        data: Map<String, Value>,
        error: Option<String>,
    ) -> Result<ResultEnvelope> {
        if self.state != StreamState::Open {
            return Err(Error::Settled);
        }
        self.append(kind, data.into(), error)
    }
    fn append(
        &mut self,
        kind: ResultKind,
        data: std::sync::Arc<Map<String, Value>>,
        error: Option<String>,
    ) -> Result<ResultEnvelope> {
        let result = make_result_with_prefix(
            self.request.clone(),
            self.sequence.clone(),
            kind,
            data,
            error,
            Some(&self.result_id_prefix),
        )?;
        self.sequence.increment();
        let index = self.results.len();
        self.result_indices.insert(result.result_id.clone(), index);
        self.results.push(result.clone());
        Ok(result)
    }
    pub fn accept(&mut self, event: ResultEnvelope, internal: bool) -> Result<ResultEnvelope> {
        if event.request != self.request {
            return Err(Error::Protocol(
                "result request does not match owner".into(),
            ));
        }
        if event.kind == ResultKind::SystemFinish {
            return Err(Error::Protocol("remote SYSTEM_FINISH is forbidden".into()));
        }
        if let Some(public) = self.accepted_result(&event)? { return Ok(public); }
        if self.state != StreamState::Open && !(internal && self.state == StreamState::Closing) {
            return Err(Error::Settled);
        }
        let public = self.append(event.kind, event.data.clone(), event.error.clone())?;
        self.accepted_events
            .insert(event.result_id.clone(), (event, public.clone()));
        Ok(public)
    }
    /// Replayed delivery keeps the original public sequence even after the
    /// request is fenced; a still-active reader retains that exact receipt.
    pub(crate) fn accepted_result(&self, event: &ResultEnvelope) -> Result<Option<ResultEnvelope>> {
        match self.accepted_events.get(&event.result_id) {
            Some((accepted, public)) if accepted == event => Ok(Some(public.clone())),
            Some(_) => Err(Error::Protocol("result id conflicts with accepted event".into())),
            None => Ok(None),
        }
    }
    pub fn begin_closing(&mut self) -> bool {
        if self.state != StreamState::Open {
            return false;
        }
        self.state = StreamState::Closing;
        true
    }
    pub fn reserve_finish(
        &mut self,
        status: TerminalStatus,
        error: Option<String>,
    ) -> Result<ResultEnvelope> {
        if self.state == StreamState::Finished {
            return Ok(self.results.last().unwrap().clone());
        }
        if self.state != StreamState::Closing {
            return Err(Error::Runtime(
                "finish may only freeze while closing".into(),
            ));
        }
        if let Some(finish) = &self.reserved_finish {
            return Ok(finish.clone());
        }
        let result = make_system_finish(self.request.clone(), &self.sequence, status, error)?;
        self.reserved_finish = Some(result.clone());
        Ok(result)
    }
    pub fn commit_finish(&mut self, result: ResultEnvelope) -> Result<ResultEnvelope> {
        if result.request != self.request || result.kind != ResultKind::SystemFinish {
            return Err(Error::Protocol("invalid SYSTEM_FINISH for owner".into()));
        }
        if self.state == StreamState::Finished {
            if self.results.last() != Some(&result) {
                return Err(Error::Protocol("conflicting SYSTEM_FINISH".into()));
            }
            return Ok(result);
        }
        if self.reserved_finish.is_none() {
            return Err(Error::Protocol(
                "SYSTEM_FINISH is not reserved by the owner".into(),
            ));
        }
        if self.state != StreamState::Closing
            || self.reserved_finish.as_ref() != Some(&result)
            || result.sequence != self.sequence
        {
            return Err(Error::Protocol(
                "SYSTEM_FINISH conflicts with owner reservation".into(),
            ));
        }
        self.sequence.increment();
        let index = self.results.len();
        self.result_indices.insert(result.result_id.clone(), index);
        self.results.push(result.clone());
        self.state = StreamState::Finished;
        Ok(result)
    }
    pub fn finish(
        &mut self,
        status: TerminalStatus,
        error: Option<String>,
    ) -> Result<ResultEnvelope> {
        self.begin_closing();
        let result = self.reserve_finish(status, error)?;
        self.commit_finish(result)
    }
    pub fn commit_terminal_error(&mut self, event: ResultEnvelope) -> Result<ResultEnvelope> {
        if event.request != self.request || event.kind != ResultKind::Error {
            return Err(Error::Protocol("invalid terminal ERROR".into()));
        }
        if self.state == StreamState::Finished {
            let result = self.results.last().unwrap();
            if result.kind != ResultKind::Error {
                return Err(Error::Protocol(
                    "terminal ERROR conflicts with SYSTEM_FINISH".into(),
                ));
            }
            return Ok(result.clone());
        }
        if self.state != StreamState::Closing {
            return Err(Error::Protocol(
                "terminal ERROR may only publish while closing".into(),
            ));
        }
        let result = self.accept(event, true)?;
        self.state = StreamState::Finished;
        Ok(result)
    }
    pub fn next_sequence(&self) -> &Index {
        &self.sequence
    }
    pub fn results(&self) -> &[ResultEnvelope] {
        &self.results
    }
    pub fn index_of(&self, result_id: &str) -> Option<usize> {
        self.result_indices.get(result_id).copied()
    }
    pub fn finished(&self) -> bool {
        self.state == StreamState::Finished
    }
    pub fn state(&self) -> StreamState {
        self.state
    }
    pub fn has_error(&self) -> bool {
        self.results.iter().any(|r| r.kind == ResultKind::Error)
    }
}
#[derive(Clone, Debug)]
pub struct GraphSettled {
    pub request: RequestKey,
    pub terminal_status: TerminalStatus,
    pub terminal_result: ResultEnvelope,
}
impl GraphSettled {
    pub fn system_finish(&self) -> Option<&ResultEnvelope> {
        (self.terminal_result.kind == ResultKind::SystemFinish).then_some(&self.terminal_result)
    }
}
pub struct GraphLifecycle {
    pub request: RequestKey,
    pub activity: ActivityLedger,
    pub results: ResultStream,
    terminal_error: Option<String>,
    terminal_error_payload: Option<Map<String, Value>>,
    settled: Option<GraphSettled>,
}
impl GraphLifecycle {
    pub fn new(request: RequestKey) -> Self {
        Self {
            results: ResultStream::new(request.clone()),
            request,
            activity: ActivityLedger::new(),
            terminal_error: None,
            terminal_error_payload: None,
            settled: None,
        }
    }
    pub fn fail(&mut self, error: String, payload: Option<Map<String, Value>>) -> bool {
        if self.settled.is_some()
            || matches!(
                self.activity.terminal(),
                Some(TerminalStatus::Failed | TerminalStatus::Cancelled)
            )
        {
            return false;
        }
        self.activity.fix_terminal(TerminalStatus::Failed);
        self.terminal_error_payload = Some(
            payload
                .filter(|p| !p.is_empty())
                .unwrap_or_else(|| Map::from_iter([("error_msg".into(), error.clone().into())])),
        );
        self.terminal_error = Some(error);
        true
    }
    /// A callback/result may report cancellation because a failure already
    /// fenced its siblings. That observation must not become a new request to
    /// cancel and overwrite the original business error.
    pub fn observe_cancel(&mut self, reason: String) -> bool {
        if self.activity.terminal() == Some(TerminalStatus::Failed) {
            return false;
        }
        self.cancel(reason)
    }
    /// Explicit request cancellation retains priority over a recorded failure.
    pub fn cancel(&mut self, reason: String) -> bool {
        if self.settled.is_some() || self.activity.terminal() == Some(TerminalStatus::Cancelled) {
            return false;
        }
        self.activity.fix_terminal(TerminalStatus::Cancelled);
        self.terminal_error_payload=Some(json!({"error_msg":reason,"exception_type":"CancelledError","message":reason,"traceback":"","cancelled":true}).as_object().unwrap().clone());
        self.terminal_error = Some(reason);
        true
    }
    pub fn close_source(&mut self) {
        self.activity.close_source();
    }
    pub fn terminal_error(&self) -> Option<&str> {
        self.terminal_error.as_deref()
    }
    pub fn terminal_error_payload(&self) -> Option<&Map<String, Value>> {
        self.terminal_error_payload.as_ref()
    }
    pub fn settled(&self) -> Option<&GraphSettled> {
        self.settled.as_ref()
    }
    pub fn fix_terminal(&mut self) -> TerminalStatus {
        self.activity.fix_terminal(
            self.activity
                .terminal()
                .unwrap_or(TerminalStatus::Succeeded),
        )
    }
    pub fn freeze_settled(&mut self) -> Result<GraphSettled> {
        if let Some(settled) = &self.settled {
            return Ok(settled.clone());
        }
        let status = self.fix_terminal();
        let final_result = if status == TerminalStatus::Succeeded {
            self.results.reserve_finish(status, None)?
        } else {
            make_result(
                self.request.clone(),
                self.results.next_sequence(),
                ResultKind::Error,
                self.terminal_error_payload.clone().unwrap_or_default(),
                Some(
                    self.terminal_error
                        .clone()
                        .filter(|e| !e.is_empty())
                        .unwrap_or_else(|| format!("{status:?}").to_lowercase()),
                ),
            )?
        };
        let settled = GraphSettled {
            request: self.request.clone(),
            terminal_status: status,
            terminal_result: final_result,
        };
        self.settled = Some(settled.clone());
        Ok(settled)
    }
    /// Executor calls this only after its separate WorkLedger and resource
    /// handoffs allow completion. Local activity alone is not global idle.
    pub fn settle_if_idle(&mut self) -> Result<Option<GraphSettled>> {
        if !self.activity.idle() {
            return Ok(None);
        }
        self.results.begin_closing();
        let settled = self.freeze_settled()?;
        if settled.terminal_result.kind == ResultKind::SystemFinish {
            self.results
                .commit_finish(settled.terminal_result.clone())?;
        } else {
            self.results
                .commit_terminal_error(settled.terminal_result.clone())?;
        }
        Ok(Some(settled))
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;
    #[test]
    fn result_replay_shares_payload_but_rejects_changed_content() {
        use std::sync::Arc;
        let request = RequestKey::new("session", "result").unwrap();
        let fields = json!({"nested": {"values": [1, 2, 3]}, "text": "answer"})
            .as_object().unwrap().clone();
        let event = make_result(request.clone(), 9, ResultKind::Wait, fields, None).unwrap();
        let mut stream = ResultStream::new(request);
        let public = stream.accept(event.clone(), false).unwrap();
        let replay = stream.accept(event.clone(), false).unwrap();
        assert_eq!(public, replay);
        assert!(Arc::ptr_eq(&event.data, &public.data));
        assert!(Arc::ptr_eq(&public.data, &replay.data));
        let wire = serde_json::to_value(&event).unwrap();
        let decoded: ResultEnvelope = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(decoded, event);
        assert!(!Arc::ptr_eq(&decoded.data, &event.data));
        assert_eq!(stream.accept(decoded, false).unwrap(), public);
        let mut changed = event.clone();
        Arc::make_mut(&mut changed.data).insert("text".into(), json!("changed"));
        assert!(stream.accept(changed, false).is_err());
        assert_eq!(event.data["text"], json!("answer"));
        assert_eq!(serde_json::to_value(event).unwrap(), wire);
    }
    #[test]
    fn public_result_stream_continues_after_u64_sequence_boundary() {
        let mut stream = ResultStream::new(RequestKey::new("big-result", "sequence").unwrap());
        stream.sequence = Index::from(u64::MAX);
        let last_small = stream.emit(ResultKind::Wait, Map::new(), None).unwrap();
        assert_eq!(last_small.sequence, u64::MAX);
        let first_big = stream.emit(ResultKind::Wait, Map::new(), None).unwrap();
        assert_eq!(first_big.sequence.to_string(), "18446744073709551616");
        let finish = stream.finish(TerminalStatus::Succeeded, None).unwrap();
        assert_eq!(finish.sequence.to_string(), "18446744073709551617");
        assert_eq!(stream.next_sequence().to_string(), "18446744073709551618");
        assert!(stream.finished());
    }
}
