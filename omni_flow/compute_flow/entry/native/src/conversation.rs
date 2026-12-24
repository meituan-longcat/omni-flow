//! Process-local conversation content, independent of MM history_info/KV ownership.
//! No graph admission, resource lease, eviction or cancellation authority.
use crate::{Error, Result};
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

#[derive(Default)]
pub struct ConversationStore {
    sessions: Mutex<HashMap<String, Vec<Arc<Value>>>>,
}
impl ConversationStore {
    pub fn snapshot(&self, session: &str) -> Result<Vec<Value>> {
        // Copy lightweight immutable handles while locked; copy large media JSON
        // after releasing the lock, on the caller's native CPU owner.
        let messages = self
            .sessions
            .lock()
            .map_err(|_| Error::Runtime("conversation lock poisoned".into()))?
            .get(session)
            .cloned()
            .unwrap_or_default();
        Ok(messages
            .into_iter()
            .map(|message| (*message).clone())
            .collect())
    }
    pub fn append_turn(&self, session: String, messages: Vec<Value>) -> Result<usize> {
        if session.is_empty() {
            return Err(Error::Protocol(
                "conversation session must not be empty".into(),
            ));
        }
        if messages.iter().any(|message| !message.is_object()) {
            return Err(Error::Protocol(
                "conversation messages must be objects".into(),
            ));
        }
        let messages: Vec<_> = messages.into_iter().map(Arc::new).collect();
        let mut sessions = self
            .sessions
            .lock()
            .map_err(|_| Error::Runtime("conversation lock poisoned".into()))?;
        if messages.is_empty() {
            return Ok(sessions.get(&session).map_or(0, Vec::len));
        }
        let history = sessions.entry(session).or_default();
        history.extend(messages);
        Ok(history.len())
    }
}
