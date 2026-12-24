//! Count sessions or requests while each graph call owns a separate lease.
use crate::protocol::ids::RequestKey;
use std::collections::{HashMap, HashSet};
use std::sync::{
    atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering},
    Arc, Mutex, Weak,
};

struct State {
    leases: HashMap<RequestKey, Arc<RequestCountLease>>,
    by_session: HashMap<String, HashSet<RequestKey>>,
    next_identity: u64,
}
struct Inner {
    limit: AtomicI64,
    count_sessions: bool,
    state: Mutex<State>,
    capacity_observers: Mutex<Vec<Arc<dyn Fn() + Send + Sync>>>,
    completed_requests: AtomicU64,
}
#[derive(Clone)]
pub struct RequestCountLimiter {
    inner: Arc<Inner>,
}
pub struct RequestCountLease {
    limiter: Weak<Inner>,
    pub request_key: RequestKey,
    identity: u64,
    released: AtomicBool,
    release_notified: AtomicBool,
    release_observers: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}
impl RequestCountLimiter {
    pub fn new(limit: i64, count_sessions: bool) -> Self {
        Self {
            inner: Arc::new(Inner {
                limit: AtomicI64::new(limit),
                count_sessions,
                state: Mutex::new(State {
                    leases: HashMap::new(),
                    by_session: HashMap::new(),
                    next_identity: 0,
                }),
                capacity_observers: Mutex::new(Vec::new()),
                completed_requests: AtomicU64::new(0),
            }),
        }
    }
    pub fn try_acquire(&self, request: &RequestKey) -> Option<Arc<RequestCountLease>> {
        let mut state = self.inner.state.lock().unwrap();
        if let Some(lease) = state.leases.get(request) {
            return Some(lease.clone());
        }
        let has_session = state.by_session.contains_key(request.session_id());
        let used = if self.inner.count_sessions {
            state.by_session.len()
        } else {
            state.leases.len()
        };
        let limit = self.limit();
        if (!has_session || !self.inner.count_sessions) && limit > 0 && used >= limit as usize {
            return None;
        }
        state.next_identity += 1;
        let identity = state.next_identity;
        let lease = Arc::new(RequestCountLease {
            limiter: Arc::downgrade(&self.inner),
            request_key: request.clone(),
            identity,
            released: AtomicBool::new(false),
            release_notified: AtomicBool::new(false),
            release_observers: Mutex::new(Vec::new()),
        });
        state
            .by_session
            .entry(request.session_id().into())
            .or_default()
            .insert(request.clone());
        state.leases.insert(request.clone(), lease.clone());
        Some(lease)
    }
    pub fn limit(&self) -> i64 {
        self.inner.limit.load(Ordering::Acquire)
    }
    pub fn set_limit(&self, limit: i64) {
        if self.inner.limit.swap(limit, Ordering::AcqRel) != limit {
            Self::notify_capacity(&self.inner);
        }
    }
    pub(crate) fn on_capacity_change(&self, observer: Arc<dyn Fn() + Send + Sync>) {
        self.inner.capacity_observers.lock().unwrap().push(observer);
    }
    fn notify_capacity(inner: &Inner) {
        let observers = inner.capacity_observers.lock().unwrap().clone();
        for observer in observers {
            observer();
        }
    }
    pub fn release(&self, request: &RequestKey) -> bool {
        Self::release_owned(&self.inner, request, None, true)
    }
    fn release_owned(
        inner: &Inner,
        request: &RequestKey,
        identity: Option<u64>,
        notify: bool,
    ) -> bool {
        let mut state = inner.state.lock().unwrap();
        if let Some(identity) = identity {
            if state.leases.get(request).map(|v| v.identity) != Some(identity) {
                return false;
            }
        }
        let Some(members) = state.by_session.get_mut(request.session_id()) else {
            return false;
        };
        if !members.remove(request) {
            return false;
        }
        if members.is_empty() {
            state.by_session.remove(request.session_id());
        }
        let removed = state.leases.remove(request);
        drop(state);
        inner.completed_requests.fetch_add(1, Ordering::Relaxed);
        if let Some(lease) = removed {
            lease.notify_released();
        }
        if notify {
            Self::notify_capacity(inner);
        }
        true
    }
    pub fn owns(&self, lease: &Arc<RequestCountLease>) -> bool {
        self.inner
            .state
            .lock()
            .unwrap()
            .leases
            .get(&lease.request_key)
            .is_some_and(|current| Arc::ptr_eq(current, lease))
    }
    pub fn current_lease(&self, request: &RequestKey) -> Option<Arc<RequestCountLease>> {
        self.inner
            .state
            .lock()
            .unwrap()
            .leases
            .get(request)
            .cloned()
    }
    pub fn contains(&self, request: &RequestKey) -> bool {
        self.inner
            .state
            .lock()
            .unwrap()
            .leases
            .contains_key(request)
    }
    pub fn active_session_count(&self) -> usize {
        self.inner.state.lock().unwrap().by_session.len()
    }
    pub fn active_request_count(&self) -> usize {
        self.inner.state.lock().unwrap().leases.len()
    }
    pub fn completed_request_count(&self) -> u64 {
        self.inner.completed_requests.load(Ordering::Relaxed)
    }
}
impl Default for RequestCountLimiter {
    fn default() -> Self {
        Self::new(-1, true)
    }
}
impl RequestCountLease {
    fn notify_released(&self) {
        let observers = {
            let mut observers = self.release_observers.lock().unwrap();
            self.released.store(true, Ordering::Release);
            self.release_notified.store(true, Ordering::Release);
            std::mem::take(&mut *observers)
        };
        for observer in observers {
            observer();
        }
    }
    pub fn on_release(&self, observer: impl FnOnce() + Send + 'static) {
        let mut observers = self.release_observers.lock().unwrap();
        if self.release_notified.load(Ordering::Acquire) {
            drop(observers);
            observer();
        } else {
            observers.push(Box::new(observer));
        }
    }
    pub fn release(&self) -> bool {
        self.release_inner(true)
    }
    /// Framework admission owners already pump their queue under their state
    /// lock. Their lease retirement still notifies SDK identity observers.
    pub(crate) fn release_without_capacity_notification(&self) -> bool {
        self.release_inner(false)
    }
    fn release_inner(&self, notify: bool) -> bool {
        if self.released.swap(true, Ordering::AcqRel) {
            return false;
        }
        let removed = self.limiter.upgrade().is_some_and(|inner| {
            RequestCountLimiter::release_owned(
                &inner,
                &self.request_key,
                Some(self.identity),
                notify,
            )
        });
        if !removed {
            self.notify_released();
        }
        removed
    }
    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(session: &str, gc: &str) -> RequestKey {
        RequestKey::new(session, gc).unwrap()
    }
    #[test]
    fn native_release_and_by_key_release_notify_once_outside_limiter_lock() {
        let limiter = RequestCountLimiter::new(1, false);
        let lease = limiter.try_acquire(&key("s", "g")).unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = calls.clone();
        let check = limiter.clone();
        lease.on_release(move || {
            assert_eq!(check.active_request_count(), 0);
            observed.fetch_add(1, Ordering::AcqRel);
        });
        assert!(limiter.release(&lease.request_key));
        assert!(lease.is_released());
        assert!(!lease.release());
        assert_eq!(calls.load(Ordering::Acquire), 1);
        let replacement = limiter.try_acquire(&lease.request_key).unwrap();
        assert!(!lease.release());
        assert!(limiter.owns(&replacement));
        let observed = calls.clone();
        replacement.on_release(move || {
            observed.fetch_add(1, Ordering::AcqRel);
        });
        assert!(replacement.release());
        assert_eq!(calls.load(Ordering::Acquire), 2);
        let observed = calls.clone();
        replacement.on_release(move || {
            observed.fetch_add(1, Ordering::AcqRel);
        });
        assert_eq!(calls.load(Ordering::Acquire), 3);
    }
    #[test]
    fn session_capacity_has_per_gc_and_identity_safe_leases() {
        let limiter = RequestCountLimiter::new(1, true);
        let one = limiter.try_acquire(&key("s", "one")).unwrap();
        let two = limiter.try_acquire(&key("s", "two")).unwrap();
        assert!(Arc::ptr_eq(
            &one,
            &limiter.try_acquire(&key("s", "one")).unwrap()
        ));
        assert!(limiter.try_acquire(&key("other", "one")).is_none());
        assert!(one.release());
        assert!(!one.release());
        assert_eq!(limiter.active_session_count(), 1);
        assert_eq!(limiter.active_request_count(), 1);
        assert!(two.release());
        assert!(limiter.try_acquire(&key("other", "one")).is_some());
        let stale = limiter.try_acquire(&key("other", "one")).unwrap();
        limiter.release(&key("other", "one"));
        let current = limiter.try_acquire(&key("other", "one")).unwrap();
        assert!(!stale.release());
        assert!(limiter.contains(&current.request_key));
    }
    #[test]
    fn request_capacity_and_unlimited_defaults() {
        let limiter = RequestCountLimiter::new(1, false);
        let one = limiter.try_acquire(&key("s", "one")).unwrap();
        assert!(limiter.try_acquire(&key("s", "two")).is_none());
        one.release();
        assert!(limiter.try_acquire(&key("s", "two")).is_some());
        let unlimited = RequestCountLimiter::default();
        for n in 0..100 {
            assert!(unlimited.try_acquire(&key(&n.to_string(), "g")).is_some());
        }
    }
}
