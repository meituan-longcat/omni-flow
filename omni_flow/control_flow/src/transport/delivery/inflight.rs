use crate::protocol::RequestKey;
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use ahash::{AHashMap, AHashSet};
use parking_lot::Mutex;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};

const SHARDS: usize = crate::hyperparams::transport::INFLIGHT_SHARDS;

#[inline]
fn shard_index(request: &RequestKey) -> usize {
    (request.fast_hash() as usize) & (SHARDS - 1)
}

#[derive(Default)]
struct ShardState {
    deferred_by_request: AHashMap<RequestKey, usize>,
    by_request: AHashMap<RequestKey, usize>,
    waiters: AHashMap<u64, (RequestKey, bool, Resolver<()>)>,
    request_waiters: AHashMap<RequestKey, AHashSet<u64>>,
}
#[derive(Default)]
struct GlobalWaiters {
    waiters: AHashMap<u64, (bool, Resolver<()>)>,
}
struct Inner {
    total: AtomicUsize,
    deferred: AtomicUsize,
    global_waiter_count: AtomicUsize,
    next_waiter: AtomicU64,
    shards: [Mutex<ShardState>; SHARDS],
    global: Mutex<GlobalWaiters>,
}
impl Default for Inner {
    fn default() -> Self {
        Self {
            total: AtomicUsize::new(0),
            deferred: AtomicUsize::new(0),
            global_waiter_count: AtomicUsize::new(0),
            next_waiter: AtomicU64::new(0),
            shards: std::array::from_fn(|_| Mutex::new(ShardState::default())),
            global: Mutex::new(GlobalWaiters::default()),
        }
    }
}
#[derive(Clone, Default)]
pub struct InflightLedger {
    inner: Arc<Inner>,
}
pub struct InflightWait {
    inner: Arc<Inner>,
    shard: Option<usize>,
    id: Option<u64>,
    ready: Option<Promise<()>>,
}
impl Future for InflightWait {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        match &mut self.ready {
            None => Poll::Ready(()),
            Some(ready) => Pin::new(ready).poll(cx).map(|_| ()),
        }
    }
}
impl Drop for InflightWait {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            match self.shard {
                Some(idx) => {
                    let removed = {
                        let mut state = self.inner.shards[idx].lock();
                        let removed = state.waiters.remove(&id);
                        if let Some((request, _, _)) = &removed {
                            if let Some(ids) = state.request_waiters.get_mut(request) {
                                ids.remove(&id);
                                if ids.is_empty() {
                                    state.request_waiters.remove(request);
                                }
                            }
                        }
                        removed
                    };
                    drop(removed);
                }
                None => {
                    let removed = {
                        let mut global = self.inner.global.lock();
                        let removed = global.waiters.remove(&id);
                        if removed.is_some() {
                            self.inner
                                .global_waiter_count
                                .store(global.waiters.len(), Ordering::Release);
                        }
                        removed
                    };
                    drop(removed);
                }
            }
        }
    }
}
impl InflightLedger {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn begin(&self, request: &RequestKey) {
        self.inner.total.fetch_add(1, Ordering::AcqRel);
        let mut state = self.inner.shards[shard_index(request)].lock();
        if let Some(count) = state.by_request.get_mut(request) {
            *count += 1;
        } else {
            state.by_request.insert(request.clone(), 1);
        }
    }
    pub fn end(&self, request: &RequestKey) -> Result<()> {
        let notify = {
            let mut state = self.inner.shards[shard_index(request)].lock();
            let count = state
                .by_request
                .get_mut(request)
                .ok_or_else(|| Error::Runtime("unbalanced inflight end".into()))?;
            *count -= 1;
            if *count == 0 {
                state.by_request.remove(request);
            }
            self.inner.total.fetch_sub(1, Ordering::AcqRel);
            state.take_ready(request)
        };
        for resolver in notify {
            resolver.resolve(());
        }
        self.notify_global_if_needed();
        Ok(())
    }
    /// Defer only envelopes waiting for a new participant generation. They
    /// remain physical inflight owners for cancellation and final cleanup.
    pub fn set_deferred(&self, request: &RequestKey, deferred: bool) {
        let notify = {
            let mut state = self.inner.shards[shard_index(request)].lock();
            if deferred {
                self.inner.deferred.fetch_add(1, Ordering::AcqRel);
                if let Some(count) = state.deferred_by_request.get_mut(request) {
                    *count += 1;
                } else {
                    state.deferred_by_request.insert(request.clone(), 1);
                }
            } else {
                self.inner.deferred.fetch_sub(1, Ordering::AcqRel);
                let count = state
                    .deferred_by_request
                    .get_mut(request)
                    .expect("balanced deferral");
                *count -= 1;
                if *count == 0 {
                    state.deferred_by_request.remove(request);
                }
            }
            state.take_ready(request)
        };
        for resolver in notify {
            resolver.resolve(());
        }
        self.notify_global_if_needed();
    }
    fn notify_global_if_needed(&self) {
        if self.inner.global_waiter_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let notify = {
            let mut global = self.inner.global.lock();
            let total = self.inner.total.load(Ordering::Acquire);
            let deferred = self.inner.deferred.load(Ordering::Acquire);
            let ids: Vec<u64> = global
                .waiters
                .iter()
                .filter(|(_, (retirement, _))| total == if *retirement { deferred } else { 0 })
                .map(|(id, _)| *id)
                .collect();
            let ready: Vec<_> = ids
                .into_iter()
                .filter_map(|id| global.waiters.remove(&id).map(|(_, r)| r))
                .collect();
            self.inner
                .global_waiter_count
                .store(global.waiters.len(), Ordering::Release);
            ready
        };
        for resolver in notify {
            resolver.resolve(());
        }
    }
    pub fn wait(&self, request: Option<&RequestKey>) -> InflightWait {
        self.wait_kind(request, false)
    }
    pub fn wait_retirement(&self, request: &RequestKey) -> InflightWait {
        self.wait_kind(Some(request), true)
    }
    fn wait_kind(&self, request: Option<&RequestKey>, retirement: bool) -> InflightWait {
        match request {
            Some(request) => {
                let idx = shard_index(request);
                let mut state = self.inner.shards[idx].lock();
                if state.idle(request, retirement) {
                    return InflightWait {
                        inner: self.inner.clone(),
                        shard: Some(idx),
                        id: None,
                        ready: None,
                    };
                }
                let id = self.inner.next_waiter.fetch_add(1, Ordering::Relaxed) + 1;
                let (tx, rx) = promise();
                state.waiters.insert(id, (request.clone(), retirement, tx));
                state
                    .request_waiters
                    .entry(request.clone())
                    .or_default()
                    .insert(id);
                InflightWait {
                    inner: self.inner.clone(),
                    shard: Some(idx),
                    id: Some(id),
                    ready: Some(rx),
                }
            }
            None => {
                let mut global = self.inner.global.lock();
                let total = self.inner.total.load(Ordering::Acquire);
                let deferred = self.inner.deferred.load(Ordering::Acquire);
                if total == if retirement { deferred } else { 0 } {
                    return InflightWait {
                        inner: self.inner.clone(),
                        shard: None,
                        id: None,
                        ready: None,
                    };
                }
                let id = self.inner.next_waiter.fetch_add(1, Ordering::Relaxed) + 1;
                let (tx, rx) = promise();
                global.waiters.insert(id, (retirement, tx));
                self.inner
                    .global_waiter_count
                    .store(global.waiters.len(), Ordering::Release);
                // Re-check after publishing waiter count to avoid lost wakeup.
                let total = self.inner.total.load(Ordering::SeqCst);
                let deferred = self.inner.deferred.load(Ordering::SeqCst);
                if total == if retirement { deferred } else { 0 } {
                    global.waiters.remove(&id);
                    self.inner
                        .global_waiter_count
                        .store(global.waiters.len(), Ordering::Release);
                    return InflightWait {
                        inner: self.inner.clone(),
                        shard: None,
                        id: None,
                        ready: None,
                    };
                }
                InflightWait {
                    inner: self.inner.clone(),
                    shard: None,
                    id: Some(id),
                    ready: Some(rx),
                }
            }
        }
    }
    pub fn count(&self, request: Option<&RequestKey>) -> usize {
        match request {
            None => self.inner.total.load(Ordering::Acquire),
            Some(r) => self.inner.shards[shard_index(r)]
                .lock()
                .by_request
                .get(r)
                .copied()
                .unwrap_or(0),
        }
    }
}

impl ShardState {
    fn idle(&self, request: &RequestKey, retirement: bool) -> bool {
        let total = self.by_request.get(request).copied().unwrap_or(0);
        let deferred = self.deferred_by_request.get(request).copied().unwrap_or(0);
        total == if retirement { deferred } else { 0 }
    }
    fn take_ready(&mut self, request: &RequestKey) -> Vec<Resolver<()>> {
        if self.waiters.is_empty() {
            return Vec::new();
        }
        let ids = self
            .request_waiters
            .get(request)
            .into_iter()
            .flatten()
            .copied()
            .filter(|id| {
                let (target, retirement, _) = &self.waiters[id];
                self.idle(target, *retirement)
            })
            .collect::<Vec<_>>();
        ids.into_iter()
            .map(|id| {
                let (target, _, ready) = self.waiters.remove(&id).unwrap();
                if let Some(ids) = self.request_waiters.get_mut(&target) {
                    ids.remove(&id);
                    if ids.is_empty() {
                        self.request_waiters.remove(&target);
                    }
                }
                ready
            })
            .collect()
    }
}

/// Stack-scoped physical envelope guard for paths that never defer/share ownership.
pub struct InflightGuard<'a> {
    ledger: &'a InflightLedger,
    request: &'a RequestKey,
}
impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        self.ledger
            .end(self.request)
            .expect("balanced physical guard");
    }
}
/// One physical envelope; deferral never releases its final-drain ownership.
pub struct InflightOwner {
    ledger: InflightLedger,
    request: RequestKey,
    deferred: Mutex<bool>,
}
impl InflightLedger {
    #[inline]
    pub fn scoped<'a>(&'a self, request: &'a RequestKey) -> InflightGuard<'a> {
        self.begin(request);
        InflightGuard {
            ledger: self,
            request,
        }
    }
    pub fn owner(&self, request: &RequestKey) -> Arc<InflightOwner> {
        self.begin(request);
        Arc::new(InflightOwner {
            ledger: self.clone(),
            request: request.clone(),
            deferred: Mutex::new(false),
        })
    }
    pub fn request_count(&self) -> usize {
        self.inner
            .shards
            .iter()
            .map(|shard| shard.lock().by_request.len())
            .sum()
    }
}
impl InflightOwner {
    pub fn retirement_observer(self: &Arc<Self>) -> Arc<dyn Fn(bool) + Send + Sync> {
        let owner = self.clone();
        Arc::new(move |deferred| {
            let mut prior = owner.deferred.lock();
            if *prior != deferred {
                owner.ledger.set_deferred(&owner.request, deferred);
                *prior = deferred;
            }
        })
    }
}
impl Drop for InflightOwner {
    fn drop(&mut self) {
        if *self.deferred.get_mut() {
            self.ledger.set_deferred(&self.request, false);
        }
        self.ledger
            .end(&self.request)
            .expect("balanced physical owner");
    }
}
