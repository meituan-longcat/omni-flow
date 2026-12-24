//! Reentrant native ownership for mixed synchronous and async SDK adapters.
//! Owners are explicit task/thread tokens; an OS thread is not an async owner.
use crate::promise::{promise, Promise, Resolver};
use crate::limits::{KEYED_GATE_MAX_ENTRIES, KEYED_GATE_MAX_KEY_LEN, KEYED_GATE_MAX_PENDING};
use parking_lot::Mutex;
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};
struct Waiter {
    owner: u64,
    ready: Resolver<Guard>,
}
struct Entry {
    owner: u64,
    depth: u64,
    waiting: VecDeque<Waiter>,
}
struct State {
    entries: HashMap<String, Entry>,
    pending: usize,
}
pub(crate) struct Gate {
    pub(crate) pid: u32,
    owners: AtomicU64,
    state: Mutex<State>,
}
impl Gate {
    pub(crate) fn check(&self) -> Result<(), String> {
        if self.pid == crate::process::current_pid() {
            Ok(())
        } else {
            Err("native gate inherited across fork".into())
        }
    }
    pub(crate) fn acquire(
        self: &Arc<Self>,
        key: String,
        owner: u64,
        blocking: bool,
    ) -> Result<Promise<Guard>, String> {
        self.request(key, owner, blocking)?
            .ok_or_else(|| "contended synchronous gate on event loop; use async scope".into())
    }
    pub(crate) fn request(
        self: &Arc<Self>,
        key: String,
        owner: u64,
        blocking: bool,
    ) -> Result<Option<Promise<Guard>>, String> {
        self.check()?;
        if key.is_empty() || key.len() > KEYED_GATE_MAX_KEY_LEN || owner == 0 {
            return Err("invalid gate key/owner".into());
        }
        let (ready, result) = promise();
        let immediate = {
            let mut state = if blocking {
                self.state.lock()
            } else {
                let Some(state) = self.state.try_lock() else {
                    return Ok(None);
                };
                state
            };
            if state.pending >= KEYED_GATE_MAX_PENDING {
                let mut pruned = 0usize;
                for entry in state.entries.values_mut() {
                    let before = entry.waiting.len();
                    entry.waiting.retain(|waiter| !waiter.ready.is_closed());
                    pruned += before - entry.waiting.len();
                }
                state.pending = state.pending.saturating_sub(pruned);
            }
            let full = state.pending >= KEYED_GATE_MAX_PENDING;
            if let Some(entry) = state.entries.get_mut(&key) {
                if entry.owner == owner {
                    entry.depth = entry
                        .depth
                        .checked_add(1)
                        .ok_or("native gate recursion overflow")?;
                    Some(ready)
                } else {
                    if !blocking {
                        return Ok(None);
                    }
                    if full {
                        return Err("native gate pending capacity".into());
                    }
                    entry.waiting.push_back(Waiter { owner, ready });
                    state.pending += 1;
                    None
                }
            } else {
                if state.entries.len() >= KEYED_GATE_MAX_ENTRIES {
                    return Err("native gate key capacity".into());
                }
                state.entries.insert(
                    key.clone(),
                    Entry {
                        owner,
                        depth: 1,
                        waiting: VecDeque::new(),
                    },
                );
                Some(ready)
            }
        };
        if let Some(ready) = immediate {
            ready.resolve(Guard {
                gate: self.clone(),
                key,
                owner,
                active: true,
            });
        }
        Ok(Some(result))
    }
    fn release(self: &Arc<Self>, key: &str, owner: u64) {
        if self.check().is_err() {
            return;
        }
        let mut current_owner = owner;
        loop {
            let next = {
                let mut state = self.state.lock();
                let (live, popped) = {
                    let Some(entry) = state.entries.get_mut(key) else {
                        return;
                    };
                    assert_eq!(entry.owner, current_owner, "native gate guard ownership");
                    entry.depth -= 1;
                    if entry.depth != 0 {
                        return;
                    }
                    let mut live = None;
                    let mut popped = 0usize;
                    while let Some(waiter) = entry.waiting.pop_front() {
                        popped += 1;
                        if !waiter.ready.is_closed() {
                            entry.owner = waiter.owner;
                            entry.depth = 1;
                            live = Some(waiter);
                            break;
                        }
                    }
                    (live, popped)
                };
                state.pending = state.pending.saturating_sub(popped);
                if live.is_none() {
                    state.entries.remove(key);
                }
                live
            };
            let Some(waiter) = next else {
                return;
            };
            let next_owner = waiter.owner;
            match waiter.ready.try_resolve(Guard {
                gate: self.clone(),
                key: key.into(),
                owner: next_owner,
                active: true,
            }) {
                Ok(()) => return,
                Err(mut undelivered) => {
                    undelivered.active = false;
                    drop(undelivered);
                    current_owner = next_owner;
                }
            }
        }
    }
}
pub struct Guard {
    pub(crate) gate: Arc<Gate>,
    key: String,
    owner: u64,
    active: bool,
}
impl Drop for Guard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if self.gate.pid != crate::process::current_pid() {
            std::mem::forget(self.gate.clone());
            return;
        }
        self.gate.release(&self.key, self.owner);
    }
}
#[derive(Clone)]
pub struct KeyedGate {
    pub(crate) inner: Arc<Gate>,
}
impl Drop for KeyedGate {
    fn drop(&mut self) {
        if self.inner.pid != crate::process::current_pid() {
            std::mem::forget(self.inner.clone());
        }
    }
}
impl Default for KeyedGate {
    fn default() -> Self {
        Self::new()
    }
}
impl KeyedGate {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Gate {
                pid: crate::process::current_pid(),
                owners: AtomicU64::new(1),
                state: Mutex::new(State {
                    entries: HashMap::new(),
                    pending: 0,
                }),
            }),
        }
    }

    pub fn new_owner_native(&self) -> Result<u64, String> {
        self.inner.check()?;
        self.inner
            .owners
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                value.checked_add(1)
            })
            .map_err(|_| "native gate owner tokens exhausted".into())
    }
    /// Native callers share the same ownership queue as Python adapters.
    /// Explicit tokens preserve reentrant calls; unrelated native work receives
    /// a fresh owner. Keep activation guards until their physical drain; short
    /// bookkeeping scopes may release theirs before unrelated IO.
    pub async fn lease_native(&self, key: String, owner: Option<u64>) -> Result<Guard, String> {
        self.lease_native_with_wait(key, owner, true).await
    }
    pub async fn lease_native_with_wait(
        &self,
        key: String,
        owner: Option<u64>,
        blocking: bool,
    ) -> Result<Guard, String> {
        let owner = match owner {
            Some(owner) => owner,
            None => self.new_owner_native()?,
        };
        self.inner
            .acquire(key, owner, blocking)?
            .await
            .ok_or_else(|| "native gate owner stopped".into())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uncontended_try_preserves_reentrancy_and_never_jumps_waiters() {
        let gate = KeyedGate::new().inner.clone();
        let first = gate
            .request("key".into(), 1, false)
            .unwrap()
            .unwrap()
            .blocking_wait()
            .unwrap();
        let nested = gate
            .request("key".into(), 1, false)
            .unwrap()
            .unwrap()
            .blocking_wait()
            .unwrap();
        assert!(gate.request("key".into(), 2, false).unwrap().is_none());
        let waiting = gate.acquire("key".into(), 2, true).unwrap();
        drop(first);
        assert!(!waiting.is_ready());
        drop(nested);
        // Ownership transfers before the queued observer runs.
        assert!(gate.request("key".into(), 3, false).unwrap().is_none());
        drop(waiting.blocking_wait().unwrap());
        assert!(gate.request("key".into(), 3, false).unwrap().is_some());
    }
    #[test]
    fn task_owners_do_not_reenter_on_same_thread_and_nested_owner_releases_once() {
        let gate = KeyedGate::new().inner.clone();
        let first = gate
            .acquire("session".into(), 1, true)
            .unwrap()
            .blocking_wait()
            .unwrap();
        let nested = gate
            .acquire("session".into(), 1, true)
            .unwrap()
            .blocking_wait()
            .unwrap();
        let second = gate.acquire("session".into(), 2, true).unwrap();
        let unrelated = gate
            .acquire("other".into(), 2, true)
            .unwrap()
            .blocking_wait()
            .unwrap();
        assert!(!second.is_ready());
        drop(first);
        assert!(!second.is_ready());
        drop(nested);
        drop(second.blocking_wait().unwrap());
        drop(unrelated);
        assert!(gate.state.lock().entries.is_empty());
    }
    #[test]
    fn cancelled_waiters_release_iteratively_without_stack_overflow_or_pending_leak() {
        let gate = KeyedGate::new().inner.clone();
        let holder = gate
            .acquire("hot-session".into(), 1, true)
            .unwrap()
            .blocking_wait()
            .unwrap();
        let mut cancelled = Vec::with_capacity(20_000);
        for owner in 2..20_002u64 {
            cancelled.push(gate.acquire("hot-session".into(), owner, true).unwrap());
        }
        let survivor = gate.acquire("hot-session".into(), 99_999, true).unwrap();
        drop(cancelled);
        drop(holder);
        let survivor_guard = survivor.blocking_wait().unwrap();
        assert_eq!(gate.state.lock().pending, 0);
        drop(survivor_guard);
        assert!(gate.state.lock().entries.is_empty());
        assert_eq!(gate.state.lock().pending, 0);
    }
}
