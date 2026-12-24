//! Local discovery diagnostic gate. The historical type name is retained for
//! SDK lock bindings; it stores no request, subscriber reference or preload IO.
//! Request preload ownership lives exclusively in native Data Flow requests.
use std::sync::{Arc, Condvar, Mutex};

#[derive(Default)]
struct GateState {
    exclusive: bool,
    readers: usize,
    owner: Option<std::thread::ThreadId>,
    depth: usize,
}
#[derive(Default)]
struct Gate {
    state: Mutex<GateState>,
    changed: Condvar,
    reentrant: bool,
}
pub struct SubscriberLock {
    gate: Arc<Gate>,
    exclusive: bool,
}
impl Gate {
    fn acquire(self: &Arc<Self>, exclusive: bool, blocking: bool) -> Option<SubscriberLock> {
        let mut state = self.state.lock().unwrap();
        let owner = std::thread::current().id();
        while (state.exclusive && !(self.reentrant && state.owner == Some(owner)))
            || (exclusive && state.readers != 0 && state.owner != Some(owner))
        {
            if !blocking {
                return None;
            }
            state = self.changed.wait(state).unwrap();
        }
        if exclusive {
            state.exclusive = true;
            state.owner = Some(owner);
            state.depth += 1;
        } else {
            state.readers += 1;
        }
        Some(SubscriberLock {
            gate: self.clone(),
            exclusive,
        })
    }
}
impl Drop for SubscriberLock {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap();
        if self.exclusive {
            state.depth -= 1;
            if state.depth == 0 {
                state.exclusive = false;
                state.owner = None;
            }
        } else {
            state.readers -= 1;
        }
        drop(state);
        self.gate.changed.notify_all();
    }
}
impl SubscriberLock {
    pub fn can_release(&self) -> bool {
        !self.gate.reentrant
            || self.gate.state.lock().unwrap().owner == Some(std::thread::current().id())
    }
}

#[derive(Clone, Default)]
pub struct PreloadSubscribers(Arc<Gate>);
impl PreloadSubscribers {
    pub fn reentrant_gate() -> Self {
        Self(Arc::new(Gate { reentrant: true, ..Default::default() }))
    }
    pub fn shared_lock(&self) -> SubscriberLock {
        self.0.acquire(false, true).unwrap()
    }
    pub fn lock(&self, blocking: bool) -> Option<SubscriberLock> {
        self.0.acquire(true, blocking)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagnostic_gate_excludes_other_threads_until_exact_guard_drop() {
        let gate=PreloadSubscribers::default();
        let held=gate.lock(true).unwrap();
        assert!(gate.lock(false).is_none());
        let peer=gate.clone();
        assert!(std::thread::spawn(move ||peer.lock(false).is_none()).join().unwrap());
        drop(held);
        assert!(gate.lock(false).is_some());
    }
    #[test]
    fn discovery_reentrant_gate_keeps_outer_exclusion() {
        let gate=PreloadSubscribers::reentrant_gate();
        let outer=gate.lock(true).unwrap();
        let inner=gate.lock(false).unwrap();
        let shared=gate.shared_lock();
        drop(shared);drop(inner);
        let peer=gate.clone();
        assert!(std::thread::spawn(move ||peer.lock(false).is_none()).join().unwrap());
        drop(outer);
        let peer=gate.clone();
        assert!(std::thread::spawn(move ||peer.lock(false).is_some()).join().unwrap());
    }
    #[test]
    fn shared_diagnostic_guard_preserves_exclusive_exclusion() {
        let gate=PreloadSubscribers::default();
        let shared=gate.shared_lock();
        assert!(gate.lock(false).is_none());
        drop(shared);
        assert!(gate.lock(false).is_some());
    }
}
