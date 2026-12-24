//! Fixed execution lanes: stream/pinned allocation happens only at registration.
//! Checkout never waits, allocates CUDA resources, or holds a lock during DMA.
use super::*;
use crate::memory::{CapacityEvents, CapacityTicket};
use parking_lot::Mutex;
use std::{ops::{Deref, DerefMut}, sync::atomic::AtomicU64};

struct State { idle: Vec<NativeWave>, d2d_idle: Vec<NativeWave>, active: usize, quarantined: usize }
pub(super) struct WavePool {
    state: Mutex<State>, revision: Arc<AtomicU64>,
    events: Mutex<Option<Arc<CapacityEvents>>>, bytes: usize,
}
impl WavePool {
    pub fn new(context: Arc<Context>, lanes: usize, bytes: usize) -> Result<Arc<Self>> {
        Self::new_flags(context,lanes,bytes,0)
    }
    /// Reuse one WavePool across pools backed by the same shared device Context
    /// so per-layer pool registration does not exhaust hardware stream limits
    /// or multiply pinned staging memory. Weak caching preserves full teardown
    /// when the last owning Device drops.
    pub fn shared_for_context(context: Arc<Context>, lanes: usize, bytes: usize, flags: u32) -> Result<Arc<Self>> {
        type Key = (crate::memory::DeviceKind, u32, usize, usize, usize, u32);
        static POOLS: OnceLock<Mutex<HashMap<Key, Weak<WavePool>>>> = OnceLock::new();
        let key = (context.kind, context.ordinal, Arc::as_ptr(&context) as usize, lanes, bytes, flags);
        let cache = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
        {
            let mut guard = cache.lock();
            if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
                return Ok(existing);
            }
            guard.retain(|_, weak| weak.strong_count() > 0);
        }
        let created = Self::new_flags(context, lanes, bytes, flags)?;
        let mut guard = cache.lock();
        if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        guard.insert(key, Arc::downgrade(&created));
        Ok(created)
    }
    pub fn new_flags(context: Arc<Context>, lanes: usize, bytes: usize, flags:u32) -> Result<Arc<Self>> {
        let idle = (0..lanes).map(|_| NativeWave::new_flags(context.clone(), bytes,flags)).collect::<Result<Vec<_>>>()?;
        #[cfg(not(test))]
        let d2d_idle = if bytes > 0 {
            (0..32).map(|_| NativeWave::new_flags(context.clone(), 0, 0)).collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        #[cfg(test)]
        let d2d_idle = Vec::new();
        Ok(Arc::new(Self {state: Mutex::new(State {idle, d2d_idle, active: 0, quarantined: 0}),
            revision: Arc::new(AtomicU64::new(0)), events: Mutex::new(None), bytes}))
    }
    #[cfg(test)]
    pub(super) fn counts(&self)->(usize,usize,usize) {let state=self.state.lock();(state.idle.len(),state.active,state.quarantined)}
    pub fn set_events(&self, events: Arc<CapacityEvents>) { *self.events.lock() = Some(events); }
    pub fn checkout(self: &Arc<Self>, bytes: usize) -> Result<Wave> {
        if bytes > self.bytes { return Err(DataFlowError::Invalid("staging wave exceeds registered capacity".into())); }
        let mut state = self.state.lock();
        let ticket = CapacityTicket::from_revision(self.revision.clone());
        let popped = if bytes == 0 {
            state.d2d_idle.pop().or_else(|| state.idle.pop())
        } else {
            state.idle.pop()
        };
        let Some(mut native) = popped else {
            return Err(if state.active == 0 { DataFlowError::Exhausted("all device execution lanes quarantined".into()) }
                else { DataFlowError::DeviceCapacity(ticket) });
        };
        native.bytes = bytes;
        state.active += 1;
        Ok(Wave {native: Some(native), pool: self.clone()})
    }
    pub fn try_checkout_reserve(self: &Arc<Self>, bytes: usize, min_idle_reserve: usize) -> Option<Wave> {
        if bytes == 0 || bytes > self.bytes {
            return None;
        }
        let mut state = self.state.lock();
        if state.idle.len() <= min_idle_reserve {
            return None;
        }
        let mut native = state.idle.pop()?;
        native.bytes = bytes;
        state.active += 1;
        Some(Wave { native: Some(native), pool: self.clone() })
    }
}
pub(in crate::memory) struct Wave { native: Option<NativeWave>, pool: Arc<WavePool> }
impl Wave {
    pub(in crate::memory) fn try_checkout_sibling(&self, bytes: usize, min_idle_reserve: usize) -> Option<Wave> {
        self.pool.try_checkout_reserve(bytes, min_idle_reserve)
    }
}
impl Deref for Wave {type Target = NativeWave; fn deref(&self) -> &NativeWave {self.native.as_ref().unwrap()}}
impl DerefMut for Wave {fn deref_mut(&mut self) -> &mut NativeWave {self.native.as_mut().unwrap()}}
impl Drop for Wave {
    fn drop(&mut self) {
        let native = self.native.take().unwrap();
        let mut state = self.pool.state.lock();
        state.active -= 1;
        if native.pending || !native.context.healthy.load(Ordering::Acquire) {
            state.quarantined += 1;
            // Unknown retains handles/context. Never reinsert an unsafe lane.
            std::mem::forget(native);
        } else if native.staging.is_null() && self.pool.bytes > 0 {
            state.d2d_idle.push(native);
        } else {
            state.idle.push(native);
        }
        self.pool.revision.fetch_add(1, Ordering::Release);
        drop(state);
        if let Some(events) = &*self.pool.events.lock() { events.notify(); }
    }
}
