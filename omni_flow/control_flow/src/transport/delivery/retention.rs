//! Request binding retention with one expiry entry per retired request.
//!
//! Binding values contain native identity data only. They own no user callbacks.
use crate::protocol::RequestKey;
use ahash::AHashMap;
use std::{
    cmp::Ordering,
    collections::BTreeSet,
    ops::Deref,
    time::{Duration, Instant},
};

pub(super) trait RetiredBinding {
    fn retired_at(&self) -> Option<Instant>;
    fn set_retired_at(&mut self, time: Option<Instant>);
}

#[derive(Clone, Eq, PartialEq)]
struct Expiry {
    retired_at: Instant,
    request: RequestKey,
}
impl Ord for Expiry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.retired_at
            .cmp(&other.retired_at)
            .then_with(|| self.request.session_id().cmp(other.request.session_id()))
            .then_with(|| self.request.gc_id().cmp(other.request.gc_id()))
    }
}
impl PartialOrd for Expiry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) struct RetainedBindings<T> {
    values: AHashMap<RequestKey, T>,
    expiries: BTreeSet<Expiry>,
    #[cfg(test)]
    last_prune_visits: usize,
}
impl<T> Default for RetainedBindings<T> {
    fn default() -> Self {
        Self {
            values: AHashMap::new(),
            expiries: BTreeSet::new(),
            #[cfg(test)]
            last_prune_visits: 0,
        }
    }
}
impl<T> Deref for RetainedBindings<T> {
    type Target = AHashMap<RequestKey, T>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}
impl<T: RetiredBinding> RetainedBindings<T> {
    #[cfg(test)]
    pub fn prune_visits(&self) -> usize {
        self.last_prune_visits
    }
    fn remove_expiry(&mut self, request: &RequestKey, time: Option<Instant>) {
        if let Some(retired_at) = time {
            self.expiries.remove(&Expiry {
                retired_at,
                request: request.clone(),
            });
        }
    }
    pub fn insert(&mut self, request: RequestKey, value: T) {
        let previous = self.values.get(&request).and_then(T::retired_at);
        self.remove_expiry(&request, previous);
        if let Some(retired_at) = value.retired_at() {
            self.expiries.insert(Expiry {
                retired_at,
                request: request.clone(),
            });
        }
        self.values.insert(request, value);
    }
    pub fn set_retired(&mut self, request: &RequestKey, time: Option<Instant>) {
        let Some(value) = self.values.get_mut(request) else {
            return;
        };
        let previous = value.retired_at();
        if previous == time {
            return;
        }
        value.set_retired_at(time);
        self.remove_expiry(request, previous);
        if let Some(retired_at) = time {
            self.expiries.insert(Expiry {
                retired_at,
                request: request.clone(),
            });
        }
    }
    pub fn prune(&mut self, now: Instant, ttl: Duration) {
        #[cfg(test)]
        {
            self.last_prune_visits = 0;
        }
        while let Some(first) = self.expiries.first() {
            #[cfg(test)]
            {
                self.last_prune_visits += 1;
            }
            if now.saturating_duration_since(first.retired_at) < ttl {
                break;
            }
            let expired = self.expiries.pop_first().unwrap();
            // The indexed deadline is removed on every replacement/reactivation.
            // Still check identity so an old retirement can never evict a successor.
            if self.values.get(&expired.request).and_then(T::retired_at) == Some(expired.retired_at)
            {
                self.values.remove(&expired.request);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Binding(Option<Instant>);
    impl RetiredBinding for Binding {
        fn retired_at(&self) -> Option<Instant> {
            self.0
        }
        fn set_retired_at(&mut self, time: Option<Instant>) {
            self.0 = time;
        }
    }
    fn request(id: usize) -> RequestKey {
        RequestKey::new("session", id.to_string()).unwrap()
    }
    #[test]
    fn unexpired_history_does_not_increase_prune_work() {
        let now = Instant::now();
        let mut bindings = RetainedBindings::default();
        for id in 0..10_000 {
            bindings.insert(request(id), Binding(Some(now)));
        }
        for id in 10_000..20_000 {
            bindings.insert(request(id), Binding(None));
        }
        bindings.prune(now + Duration::from_secs(299), Duration::from_secs(300));
        assert_eq!(bindings.len(), 20_000);
        assert_eq!(bindings.last_prune_visits, 1);
        bindings.prune(now + Duration::from_secs(300), Duration::from_secs(300));
        assert_eq!(bindings.len(), 10_000);
        assert_eq!(bindings.last_prune_visits, 10_000);
        assert!(bindings.values().all(|value| value.retired_at().is_none()));
    }
    #[test]
    fn retirement_touch_and_reactivation_keep_a_single_deadline() {
        let now = Instant::now();
        let mut bindings = RetainedBindings::default();
        let key = request(1);
        bindings.insert(key.clone(), Binding(None));
        for tick in 0..10_000 {
            bindings.set_retired(&key, Some(now + Duration::from_millis(tick)));
            assert_eq!(bindings.expiries.len(), 1);
        }
        bindings.prune(now + Duration::from_secs(300), Duration::from_secs(300));
        assert!(bindings.contains_key(&key));
        bindings.set_retired(&key, None);
        assert!(bindings.expiries.is_empty());
        bindings.prune(now + Duration::from_secs(600), Duration::from_secs(300));
        assert!(bindings.contains_key(&key));
        bindings.insert(key.clone(), Binding(Some(now)));
        bindings.insert(key.clone(), Binding(None));
        assert!(bindings.expiries.is_empty());
        bindings.prune(now + Duration::from_secs(600), Duration::from_secs(300));
        assert!(bindings.contains_key(&key));
    }
    #[test]
    fn equal_retirement_times_expire_distinct_requests_only() {
        let now = Instant::now();
        let mut bindings = RetainedBindings::default();
        bindings.insert(request(1), Binding(Some(now)));
        bindings.insert(request(2), Binding(Some(now)));
        bindings.insert(request(3), Binding(Some(now + Duration::from_secs(1))));
        bindings.prune(now + Duration::from_secs(300), Duration::from_secs(300));
        assert_eq!(bindings.len(), 1);
        assert!(bindings.contains_key(&request(3)));
        assert_eq!(bindings.last_prune_visits, 3);
    }
}
