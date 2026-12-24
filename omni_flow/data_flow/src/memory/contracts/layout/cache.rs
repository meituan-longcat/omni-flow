//! Nonblocking, bounded single-flight plan cache. A miss returns a build permit;
//! followers poll tickets, never sleep inside a worker or hold the cache lock.
//! This caches structure only, not selected providers or transformed page bytes.
use super::{Digest, LayoutLimits, ReshardPlan, ShardSpec};
use crate::core::contract::ContractError;
use parking_lot::Mutex;
use std::{collections::{BTreeMap, VecDeque}, io::Write, sync::{Arc, atomic::{AtomicUsize, Ordering}}};

type PlanResult = Result<Arc<ReshardPlan>, ContractError>;

#[derive(Clone, Copy, Debug)]
pub struct PlanCacheLimits {
    pub entries: usize,
    pub max_builds: usize,
    pub max_tickets: usize,
    pub max_key_bytes: usize,
}

struct Flight { result: Mutex<Option<PlanResult>>, ready: omni_native_runtime::io::Notify }
struct State {
    generation: u64,
    cached: BTreeMap<Digest, Arc<ReshardPlan>>,
    recency: VecDeque<Digest>,
    flights: BTreeMap<(u64, Digest), Arc<Flight>>,
}
struct Shared {
    projection:bool,
    state: Mutex<State>,
    tickets: AtomicUsize,
    cache_limits: PlanCacheLimits,
    layout_limits: LayoutLimits,
}

pub struct PlanCache { shared: Arc<Shared> }
pub enum PlanLookup {
    Ready(Arc<ReshardPlan>),
    Pending(PlanTicket),
    Build(PlanBuild),
}
pub struct PlanTicket { shared: Arc<Shared>, flight: Arc<Flight> }
pub struct PlanBuild {
    shared: Arc<Shared>,
    flight: Arc<Flight>,
    key: (u64, Digest),
    specs: Option<(Vec<ShardSpec>, Vec<ShardSpec>)>,
    finished: bool,
}

/// Incremental hashing enforces the wire budget without allocating serialized
/// JSON. Field order, sorted shard IDs and domain match ReshardPlan::digest.
struct KeyWriter { hash: blake3::Hasher, remaining: usize }
impl Write for KeyWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.remaining { return Err(std::io::Error::other("plan key budget exceeded")); }
        self.remaining -= bytes.len(); self.hash.update(bytes); Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

fn touch(state: &mut State, key: Digest) {
    // Bounded by entries, and contains digests only; no plan destruction or
    // schema serialization occurs under the metadata lock.
    state.recency.retain(|old| *old != key); state.recency.push_back(key);
}

impl PlanCache {
    pub fn new(layout_limits: LayoutLimits, cache_limits: PlanCacheLimits) -> Result<Self, ContractError> {
        Self::new_mode(layout_limits,cache_limits,false)
    }
    pub fn new_projection(layout_limits:LayoutLimits,cache_limits:PlanCacheLimits)->Result<Self,ContractError> {
        Self::new_mode(layout_limits,cache_limits,true)
    }
    fn new_mode(layout_limits:LayoutLimits,cache_limits:PlanCacheLimits,projection:bool)->Result<Self,ContractError> {
        layout_limits.validate()?;
        if cache_limits.entries == 0 || cache_limits.max_builds == 0 || cache_limits.max_tickets == 0
            || cache_limits.max_key_bytes == 0 {
            return Err(ContractError("invalid plan cache limits"));
        }
        Ok(Self { shared: Arc::new(Shared { projection,layout_limits, cache_limits, tickets: AtomicUsize::new(0),
            state: Mutex::new(State { generation: 0, cached: BTreeMap::new(), recency: VecDeque::new(), flights: BTreeMap::new() }) }) })
    }

    pub fn request(&self, mut sources: Vec<ShardSpec>, mut targets: Vec<ShardSpec>) -> Result<PlanLookup, ContractError> {
        if sources.is_empty() || targets.is_empty() || sources.len().checked_add(targets.len())
            .is_none_or(|n| n > self.shared.layout_limits.max_shards) {
            return Err(ContractError("invalid cache plan shard count"));
        }
        sources.sort_by(|a, b| a.id.cmp(&b.id)); targets.sort_by(|a, b| a.id.cmp(&b.id));
        let mut writer = KeyWriter { hash: blake3::Hasher::new(), remaining: self.shared.cache_limits.max_key_bytes };
        writer.hash.update(b"omni.reshard.plan.v2\0");
        serde_json::to_writer(&mut writer, &(&sources, &targets)).map_err(|_| ContractError("plan cache key budget exceeded"))?;
        let digest = *writer.hash.finalize().as_bytes();
        let mut state = self.shared.state.lock();
        if let Some(plan) = state.cached.get(&digest).cloned() {
            touch(&mut state, digest); return Ok(PlanLookup::Ready(plan));
        }
        let key = (state.generation, digest);
        if let Some(flight) = state.flights.get(&key) {
            self.shared.tickets.try_update(Ordering::AcqRel, Ordering::Acquire,
                |n| (n < self.shared.cache_limits.max_tickets).then(|| n + 1))
                .map_err(|_| ContractError("plan follower budget exhausted"))?;
            return Ok(PlanLookup::Pending(PlanTicket { shared: self.shared.clone(), flight: flight.clone() }));
        }
        if state.flights.len() >= self.shared.cache_limits.max_builds {
            return Err(ContractError("plan build budget exhausted"));
        }
        let flight = Arc::new(Flight { result: Mutex::new(None), ready: omni_native_runtime::io::Notify::new() });
        state.flights.insert(key, flight.clone());
        Ok(PlanLookup::Build(PlanBuild { shared: self.shared.clone(), flight, key,
            specs: Some((sources, targets)), finished: false }))
    }

    /// New requests cannot join an old build. Existing followers still receive
    /// its outcome; old builds remain charged and cannot repopulate this cache.
    pub fn clear(&self) -> Result<(), ContractError> {
        let old = {
            let mut state = self.shared.state.lock();
            state.generation = state.generation.checked_add(1).ok_or(ContractError("plan cache epoch exhausted"))?;
            state.recency.clear(); std::mem::take(&mut state.cached)
        };
        drop(old); // potentially large plan destruction outside the metadata lock
        Ok(())
    }
}

impl PlanBuild {
    pub fn run(mut self) -> PlanResult {
        let (sources, targets) = self.specs.take().unwrap();
        // This potentially expensive part is deliberately outside every lock.
        let built=if self.shared.projection {ReshardPlan::build_projection(sources,targets,self.shared.layout_limits)}
            else {ReshardPlan::build(sources,targets,self.shared.layout_limits)};
        let result = built.and_then(|plan| {
            if plan.digest() != self.key.1 { Err(ContractError("plan cache identity mismatch")) } else { Ok(plan) }
        });
        self.finish(result.clone()); result
    }

    fn finish(&mut self, result: PlanResult) {
        let evicted = {
            let mut state = self.shared.state.lock();
            state.flights.remove(&self.key);
            let mut evicted = None;
            if let Ok(plan) = &result {
                if state.generation == self.key.0 {
                    if state.cached.len() == self.shared.cache_limits.entries {
                        let oldest = state.recency.pop_front().unwrap();
                        evicted = state.cached.remove(&oldest);
                    }
                    state.cached.insert(self.key.1, plan.clone()); touch(&mut state, self.key.1);
                }
            }
            *self.flight.result.lock() = Some(result);
            evicted
        };
        self.finished = true;
        self.flight.ready.notify_waiters();
        drop(evicted);
    }
}

impl Drop for PlanBuild {
    fn drop(&mut self) {
        if !self.finished { self.finish(Err(ContractError("plan builder cancelled"))); }
    }
}
impl PlanTicket {
    pub async fn wait(&self) -> PlanResult {
        loop {
            let notified=self.flight.ready.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(result)=self.poll() {return result;}
            notified.await;
        }
    }
    pub fn poll(&self) -> Option<PlanResult> { self.flight.result.lock().clone() }
}
impl Drop for PlanTicket {
    fn drop(&mut self) { self.shared.tickets.fetch_sub(1, Ordering::AcqRel); }
}
