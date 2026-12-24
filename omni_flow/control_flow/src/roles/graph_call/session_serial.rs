//! Optional graph-call ordering. The guard spans initialization through the
//! existing graph's physical drain; it does not own or release MM resources.
use crate::{Result, roles::graph_call::cancelled_error, execution::invocation::CancellationToken};
use std::{collections::HashMap, sync::{Arc, Mutex, Weak}};
struct SessionSerialState {
    sessions: HashMap<String, Weak<tokio::sync::Mutex<()>>>,
    next_prune_at: usize,
}
impl Default for SessionSerialState {
    fn default() -> Self {
        Self { sessions: HashMap::new(), next_prune_at: 256 }
    }
}
#[derive(Default)]
pub struct SessionSerial { state: Mutex<SessionSerialState> }
impl SessionSerial {
    pub async fn acquire(&self, session: &str, cancel: &CancellationToken) -> Result<tokio::sync::OwnedMutexGuard<()>> {
        let gate = {
            let mut state = self.state.lock().unwrap();
            if let Some(gate) = state.sessions.get(session).and_then(Weak::upgrade) { gate }
            else {
                if state.sessions.len() >= state.next_prune_at {
                    state.sessions.retain(|_, value| value.strong_count() > 0);
                    state.next_prune_at = state.sessions.len().saturating_mul(2).max(256);
                }
                let gate = Arc::new(tokio::sync::Mutex::new(()));
                state.sessions.insert(session.into(), Arc::downgrade(&gate)); gate
            }
        };
        tokio::select! { biased;
            _ = cancel.when_cancelled() => Err(cancelled_error()),
            guard = gate.lock_owned() => Ok(guard),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn cancellation_while_queued_preserves_active_owner_and_other_sessions() {
        let gate = SessionSerial::default(); let active_cancel = CancellationToken::default();
        let active = gate.acquire("same", &active_cancel).await.unwrap();
        let cancelled = CancellationToken::default(); cancelled.cancel();
        assert!(gate.acquire("same", &cancelled).await.is_err());
        let other = gate.acquire("other", &active_cancel).await.unwrap(); drop(other);
        assert!(tokio::time::timeout(std::time::Duration::from_millis(10), gate.acquire("same", &active_cancel)).await.is_err());
        drop(active); gate.acquire("same", &active_cancel).await.unwrap();
    }

    #[tokio::test]
    async fn amortized_pruning_reclaims_dead_sessions_without_unbounded_growth() {
        let gate = SessionSerial::default();
        let cancel = CancellationToken::default();
        for idx in 0..600 {
            let guard = gate.acquire(&format!("sess-{idx}"), &cancel).await.unwrap();
            drop(guard);
        }
        let len = gate.state.lock().unwrap().sessions.len();
        assert!(len <= 256, "dead session entries must be pruned periodically, got {len}");
    }
}
