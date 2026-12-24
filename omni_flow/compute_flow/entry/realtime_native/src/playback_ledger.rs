//! Shared bounded multi-track playback ledger primitive for realtime Entry policies.
//!
//! Model policies (single-track or dual-track thinker/talker) share the same
//! generation-scoped checkpoint retention, lookup, mark-final, and reset rules
//! without duplicating bounded `VecDeque` bookkeeping across examples.
use omni_flow_control::{Error, Result};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug)]
pub struct GenerationLedgerEntry<T> {
    pub generation_id: String,
    pub ledger: T,
    pub finalized: bool,
}

#[derive(Clone, Debug)]
pub struct TrackLedgerStore<T> {
    max_entries: usize,
    entries: VecDeque<GenerationLedgerEntry<T>>,
}

impl<T> TrackLedgerStore<T> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: VecDeque::new(),
        }
    }

    pub fn push(&mut self, generation_id: impl Into<String>, ledger: T) -> Option<GenerationLedgerEntry<T>> {
        let generation_id = generation_id.into();
        self.entries.retain(|entry| entry.generation_id != generation_id);
        self.entries.push_back(GenerationLedgerEntry {
            generation_id,
            ledger,
            finalized: false,
        });
        let mut evicted = None;
        while self.entries.len() > self.max_entries {
            evicted = self.entries.pop_front();
        }
        evicted
    }

    pub fn get_entry(&self, generation_id: &str) -> Option<&GenerationLedgerEntry<T>> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.generation_id == generation_id)
    }

    pub fn get(&self, generation_id: &str) -> Result<&T> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.generation_id == generation_id)
            .map(|entry| &entry.ledger)
            .ok_or_else(|| Error::Protocol(format!("unknown playback generation: {generation_id}")))
    }

    pub fn get_mut(&mut self, generation_id: &str) -> Result<&mut T> {
        self.entries
            .iter_mut()
            .rev()
            .find(|entry| entry.generation_id == generation_id)
            .map(|entry| &mut entry.ledger)
            .ok_or_else(|| Error::Protocol(format!("unknown playback generation: {generation_id}")))
    }

    pub fn mark_finalized(&mut self, generation_id: &str) -> bool {
        if let Some(entry) = self
            .entries
            .iter_mut()
            .rev()
            .find(|entry| entry.generation_id == generation_id)
        {
            entry.finalized = true;
            true
        } else {
            false
        }
    }

    pub fn is_finalized(&self, generation_id: &str) -> bool {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.generation_id == generation_id)
            .is_some_and(|entry| entry.finalized)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Shared turn-history rollback helper used by realtime policies when a turn is
/// cancelled/barged-in. Commits the user message and played assistant prefix up
/// to `rollback_step` when `commit_prefix` is true; otherwise discards pending
/// uncommitted turn entries for `generation_id`.
pub fn commit_cancelled_turn_history(
    committed_messages: &mut Vec<Value>,
    generation_user: &mut HashMap<String, Value>,
    generation_assistant_chunks: &mut HashMap<String, Vec<(i64, String)>>,
    generation_id: &str,
    commit_prefix: bool,
    rollback_step: i64,
) {
    if commit_prefix {
        if let Some(user_msg) = generation_user.remove(generation_id) {
            committed_messages.push(user_msg);
        }
        if let Some(chunks) = generation_assistant_chunks.remove(generation_id) {
            let played: String = chunks
                .into_iter()
                .filter(|(step, _)| *step <= rollback_step)
                .map(|(_, text)| text)
                .collect();
            if !played.is_empty() {
                committed_messages.push(json!({"role": "assistant", "content": played}));
            }
        }
    } else {
        generation_user.remove(generation_id);
        generation_assistant_chunks.remove(generation_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_store_retains_latest_generations_and_tracks_finalization() {
        let mut store = TrackLedgerStore::new(2);
        store.push("g1", 10usize);
        store.push("g2", 20usize);
        assert_eq!(*store.get("g1").unwrap(), 10);
        assert!(store.mark_finalized("g2"));
        assert!(store.is_finalized("g2"));
        store.push("g3", 30usize);
        assert_eq!(store.len(), 2);
        assert!(store.get("g1").is_err());
        assert_eq!(*store.get("g2").unwrap(), 20);
        assert_eq!(*store.get("g3").unwrap(), 30);
        store.clear();
        assert!(store.is_empty());
    }
}
