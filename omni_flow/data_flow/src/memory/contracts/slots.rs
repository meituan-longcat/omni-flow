use parking_lot::{Mutex, RwLock};
use std::{collections::{BTreeSet, BTreeMap}, sync::{Arc, atomic::{AtomicU64, Ordering}}};

mod group;
mod buffers;

static NEXT_ARENA: AtomicU64 = AtomicU64::new(1);

/// In-process capability: only the allocator can mint it. Not a wire token or
/// an authentication substitute. Endpoint/boot checks belong to the adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SlotKey { arena: u64, slot: u32, generation: u64, bytes: usize, span:u32 }
impl SlotKey {
    pub fn slot(self) -> u32 { self.slot }
    pub fn generation(self) -> u64 { self.generation }
    pub fn bytes(self) -> usize { self.bytes }
    pub fn span(self)->usize {self.span as usize}
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArenaError { Invalid, Capacity, Stale, Busy, Quarantined, Exhausted }
impl std::fmt::Display for ArenaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "slot arena {self:?}") }
}
impl std::error::Error for ArenaError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access { Read, Write }

#[derive(Debug)]
pub enum TryReserve { Ready(Vec<SlotKey>), Pending { available: usize } }

#[derive(Default)]
struct MemberSlot { readers:u32, writer:bool, content:Option<Arc<SlotContent>> }
/// Member geometry is fixed by registration. Keep one member inline and a
/// fixed-sized array for larger owners, without a growable vector per slot.
/// Safe slot reuse clears content but retains this same metadata storage.
#[derive(Default)]
enum MemberSlots {#[default] Empty, One(MemberSlot), Many(Box<[MemberSlot]>)}
impl MemberSlots {
    fn bind(&mut self,count:usize) {
        if !self.is_empty() {debug_assert_eq!(self.len(),count);return;}
        *self=if count==1 {Self::One(MemberSlot::default())} else {
            Self::Many((0..count).map(|_|MemberSlot::default()).collect::<Vec<_>>().into_boxed_slice())
        };
    }
    fn clear(&mut self) {
        for member in self.iter_mut() {
            debug_assert_eq!(member.readers,0);debug_assert!(!member.writer);
            member.content=None;
        }
    }
}
impl std::ops::Deref for MemberSlots {
    type Target=[MemberSlot];
    fn deref(&self)->&Self::Target {match self {Self::Empty=>&[],Self::One(member)=>std::slice::from_ref(member),Self::Many(members)=>members}}
}
impl std::ops::DerefMut for MemberSlots {
    fn deref_mut(&mut self)->&mut Self::Target {match self {Self::Empty=>&mut [],Self::One(member)=>std::slice::from_mut(member),Self::Many(members)=>members}}
}
/// Physical lifetime is exclusive; concurrent reads/writes and retention are
/// orthogonal. Content publication readiness belongs to the bound content.
#[derive(Clone,Copy,Debug,Default,Eq,PartialEq)]
enum SlotPhase {#[default] Free, Allocated, Releasing, Quarantined, Retired}
impl SlotPhase {
    fn allocated(self)->bool {matches!(self,Self::Allocated|Self::Releasing|Self::Quarantined)}
}
/// Content lifecycle on the original physical slot; pending allocation claims
/// have no slot yet and are maintained only by the content lookup index.
#[repr(u8)]
#[derive(Clone,Copy,Debug,PartialEq,Eq,serde::Serialize)]
#[serde(rename_all="snake_case")]
pub enum ReplicaPhase { Allocating, Writing, Ready, Removing, Quarantined }
/// Shared column-level read admission gate for one allocated `AlignedGroup`
/// slot (`u32::MAX` = closed admission gate during retirement). Closed
/// atomically alongside per-member `SlotContent::readers` inside
/// `SlotArena::close_content_references` so aligned column reads pay 1 atomic
/// CAS across all `L` layers while heterogeneous single-layer exports and
/// per-layer staged writes retain full member-level concurrency.
#[derive(Debug)]
pub struct AlignedSlotGate {
    readers: std::sync::atomic::AtomicU32,
}
impl AlignedSlotGate {
    pub(super) fn new() -> Self {
        Self { readers: std::sync::atomic::AtomicU32::new(0) }
    }
    #[inline]
    pub fn count(&self) -> u32 {
        match self.readers.load(Ordering::Acquire) {
            u32::MAX => 0,
            count => count,
        }
    }
    #[inline]
    pub fn acquire(&self) -> Result<(), ArenaError> {
        self.readers
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < u32::MAX - 1).then(|| count + 1)
            })
            .map(|_| ())
            .map_err(|count| if count == u32::MAX { ArenaError::Stale } else { ArenaError::Exhausted })
    }
    #[inline]
    pub fn release(&self) {
        self.readers
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| count.checked_sub(1))
            .expect("aligned slot gate released exactly once");
    }
}

/// Publication ownership for one physical member of an allocated slot.
/// The slot owns this record; native allocation descriptors only share it.
/// Retired records never become writable again when the numeric slot is reused.
#[derive(Debug)]
pub struct SlotContent {copy:Mutex<std::sync::Weak<crate::global_param::transfers::SequenceFence>>,phase:std::sync::atomic::AtomicU8,publication_owned:std::sync::atomic::AtomicBool,state:std::sync::atomic::AtomicU8,readers:std::sync::atomic::AtomicU32,group_gate:Option<Arc<AlignedSlotGate>>,owner:std::sync::Weak<SlotOwner>}
impl PartialEq for SlotContent {fn eq(&self,other:&Self)->bool {std::ptr::eq(self,other)}}
impl Eq for SlotContent {}
impl SlotContent {
    fn new_writing(owner:std::sync::Weak<SlotOwner>,group_gate:Option<Arc<AlignedSlotGate>>)->Self {
        Self {
            copy:Mutex::new(std::sync::Weak::new()),
            phase:std::sync::atomic::AtomicU8::new(ReplicaPhase::Writing as u8),
            publication_owned:std::sync::atomic::AtomicBool::new(false),
            state:std::sync::atomic::AtomicU8::new(0),
            readers:std::sync::atomic::AtomicU32::new(0),
            group_gate,
            owner,
        }
    }
    #[inline]
    pub fn group_gate(&self)->Option<&Arc<AlignedSlotGate>> {self.group_gate.as_ref()}
    pub(crate) fn shared_copy(&self)->Option<Arc<crate::global_param::transfers::SequenceFence>> {self.copy.lock().upgrade()}
    pub(crate) fn bind_copy(&self,copy:&Arc<crate::global_param::transfers::SequenceFence>) {
        let mut current=self.copy.lock();assert!(current.strong_count()==0,"one incoming copy per original slot");
        *current=Arc::downgrade(copy);
    }
    pub fn phase(&self)->ReplicaPhase {match self.phase.load(Ordering::Acquire) {
        0=>ReplicaPhase::Allocating,1=>ReplicaPhase::Writing,2=>ReplicaPhase::Ready,
        3=>ReplicaPhase::Removing,4=>ReplicaPhase::Quarantined,_=>unreachable!("valid content phase"),
    }}
    pub fn set_phase(&self,phase:ReplicaPhase) {self.phase.store(phase as u8,Ordering::Release);}
    pub fn publication_owned(&self)->bool {self.publication_owned.load(Ordering::Acquire)}
    pub fn set_publication_owned(&self,owned:bool) {self.publication_owned.store(owned,Ordering::Release);}
    #[cfg(test)]
    pub(crate) fn set_readers_for_test(&self,value:u32) {self.readers.store(value,Ordering::Release);}
    // MAX is a closed admission gate, never a reference count. Closing an
    // empty record races acquisition with one CAS, without an arena lock per
    // reader. Group release reopens provisional gates if any member is busy.
    pub fn count(&self)->u32 {
        let member_count = match self.readers.load(Ordering::Acquire) {u32::MAX=>0,count=>count};
        let group_count = self.group_gate.as_deref().map_or(0, AlignedSlotGate::count);
        member_count.saturating_add(group_count)
    }
    pub fn acquire(&self)->Result<(),ArenaError> {
        self.readers.try_update(Ordering::AcqRel,Ordering::Acquire,|count|
            (count<u32::MAX-1).then(||count+1)).map(|_|()).map_err(|count|
                if count==u32::MAX {ArenaError::Stale}else{ArenaError::Exhausted})
    }
    pub fn release(&self) {
        self.readers.try_update(Ordering::AcqRel,Ordering::Acquire,|count|count.checked_sub(1))
            .expect("slot content reference released exactly once");
    }
    pub fn writable(&self)->bool {self.state.load(Ordering::Acquire)==0}
    pub fn handoff(&self) {
        let owner=self.owner.upgrade().expect("live allocation slot owner");
        let _state=owner.state.lock();
        assert!(self.state.compare_exchange(0,1,Ordering::AcqRel,Ordering::Acquire).is_ok(),"slot content handed off exactly once");
    }
    /// Transfer consecutive records of the same physical owner under one lock.
    /// This is the same state/pin exclusion as handoff(), without a per-page
    /// owner upgrade and mutex acquisition. No new lifecycle authority.
    pub fn handoff_batch<'a>(records:impl IntoIterator<Item=&'a Arc<Self>>) {
        let mut records=records.into_iter().peekable();
        while let Some(first)=records.next() {
            let owner=first.owner.upgrade().expect("live allocation slot owner");
            let _state=owner.state.lock();
            assert!(first.state.compare_exchange(0,1,Ordering::AcqRel,Ordering::Acquire).is_ok(),"slot content handed off exactly once");
            while records.peek().is_some_and(|next|std::sync::Weak::ptr_eq(&first.owner,&next.owner)) {
                let next=records.next().unwrap();
                assert!(next.state.compare_exchange(0,1,Ordering::AcqRel,Ordering::Acquire).is_ok(),"slot content handed off exactly once");
            }
        }
    }
    fn retire(&self) {self.state.store(2,Ordering::Release);}
}
#[derive(Default)]
struct Slot {
    generation:u64, phase:SlotPhase, retained:u32, head:u32,
    group_gate:Option<Arc<AlignedSlotGate>>,
    // Physical access and content handoff share each member's original slot
    // entry. Allocation, retirement and quarantine remain group-wide.
    // Startup registration fixes the member order. Store state only, not a
    // second arena-id tree per slot; retain storage across safe slot reuse.
    members:MemberSlots,
}
impl Slot {
    fn member_mut(&mut self,index:usize,count:usize)->&mut MemberSlot {
        self.members.bind(count);
        &mut self.members[index]
    }
}
struct State {
    slots:Vec<Slot>,
    free:Vec<u32>,
    free_runs:Option<std::collections::BTreeMap<u32,u32>>,
    retired:usize, prefix:usize, floor:u64,
    generation_clock:u64,
}
struct SlotOwner { members:Vec<u64>, aligned:bool, state:Mutex<State> }
impl SlotOwner {
    fn member_index(&self,id:u64)->usize {
        self.members.binary_search(&id).expect("arena belongs to registered slot owner")
    }
}
struct Inner {
    id:u64, bytes:usize, capacity:usize, max_batch:usize,
    // Registration replaces an unused private owner with the shared owner.
    // A binding read guard spans each operation, excluding concurrent rebinding.
    binding:RwLock<Arc<SlotOwner>>,
}
#[derive(Clone)]
pub struct SlotArena { inner: Arc<Inner> }

/// IO lifetime, distinct from the longer provider/compute lease. Dropping a
/// known synchronous operation releases its pins, not the allocation. Async
/// adapters must retain this through the real fence or quarantine on unknown.
pub struct SlotPin { owner:Arc<SlotOwner>, member:usize, keys:Vec<(SlotKey,Access)> }

/// Keeps the exact allocation generations alive without granting IO access.
/// Unlike a write pin, request retention allows independently fenced,
/// published ranges to acquire readers before the whole request finishes.
pub struct SlotRetention { owner:Arc<SlotOwner>, keys:Vec<SlotKey> }

/// A release is an owned physical fence. Capacity remains unavailable until
/// complete(); losing the fence quarantines the affected logical allocations.
#[must_use]
pub struct SlotRelease { groups:Vec<(Arc<SlotOwner>,Vec<SlotKey>)>, completed:bool }
impl SlotRelease {
    pub fn complete(mut self) {
        let mut states:Vec<_>=self.groups.iter().map(|(owner,_)|owner.state.lock()).collect();
        for (state,(_,keys)) in states.iter_mut().zip(&self.groups) {
            SlotArena::free_locked(state,keys);
        }
        self.completed=true;
    }
}
impl Drop for SlotRelease {
    fn drop(&mut self) {
        if self.completed {return;}
        for (owner,keys) in &self.groups {
            let mut state=owner.state.lock();
            for key in keys {for slot in key.slot..key.slot+key.span {
                let entry=&mut state.slots[slot as usize];entry.phase=SlotPhase::Quarantined;
            }}
        }
    }
}

impl SlotArena {
    pub fn new(capacity: usize, bytes: usize, max_batch: usize) -> Result<Self, ArenaError> {
        Self::with_generation_floor(capacity,bytes,max_batch,0)
    }
    /// Cold registration path. A rebuilt backing must never repeat a wire
    /// generation from an earlier arena at the same endpoint/pool identity.
    pub fn with_generation_floor(capacity:usize,bytes:usize,max_batch:usize,floor:u64)->Result<Self,ArenaError> {
        if floor==u64::MAX {return Err(ArenaError::Exhausted);}
        if capacity == 0 || capacity > u32::MAX as usize || bytes == 0 || max_batch == 0
            || capacity.checked_mul(bytes).is_none() { return Err(ArenaError::Invalid); }
        let id = NEXT_ARENA.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| ArenaError::Exhausted)?;
        let owner=Arc::new(SlotOwner {members:vec![id],aligned:false,state:Mutex::new(State {
            slots:(0..capacity).map(|_|Slot {generation:floor,..Slot::default()}).collect(),
            free:(0..capacity as u32).rev().collect(),free_runs:None,retired:0,prefix:0,floor,
            generation_clock:floor,
        })});
        Ok(Self {inner:Arc::new(Inner {id,bytes,capacity,max_batch,binding:RwLock::new(owner)})})
    }
    pub fn generation_floor(&self)->u64 {
        let owner=self.inner.binding.read();let state=owner.state.lock();
        state.slots.iter().map(|s|s.generation).max().unwrap_or(0).max(state.generation_clock)
    }

    pub fn try_reserve_batch(&self, count: usize, bytes: usize) -> Result<TryReserve, ArenaError> {
        if count == 0 || count > self.inner.max_batch || count > self.inner.capacity || bytes != self.inner.bytes {
            return Err(ArenaError::Invalid);
        }
        // Allocate result storage before taking the metadata lock.
        let mut keys = Vec::with_capacity(count);
        let owner=self.inner.binding.read();
        let mut state=owner.state.lock();
        if owner.aligned {return Err(ArenaError::Invalid);}
        self.reserve_locked(&mut state, count, &mut keys)?;
        if keys.is_empty() {
            return Ok(TryReserve::Pending { available: state.free.len() });
        }
        Ok(TryReserve::Ready(keys))
    }

    fn reserve_locked(&self, state: &mut State, count: usize, keys: &mut Vec<SlotKey>) -> Result<(), ArenaError> {
        if count > state.slots.len() - state.retired { return Err(ArenaError::Exhausted); }
        if state.free.len() < count { return Ok(()); }
        if let Some(runs)=state.free_runs.take() {
            state.free.clear();
            for (start,len) in runs.into_iter().rev() {
                for slot in (start..start+len).rev() {
                    state.free.push(slot);
                }
            }
        }
        let base = state.generation_clock;
        let mut max_non_max = base;
        for _ in 0..count {
            let slot = state.free.pop().unwrap();
            let entry = &mut state.slots[slot as usize];
            // MAX generations retire at free, never enter the free list again.
            let next_gen = entry.generation.max(base).saturating_add(1);
            entry.generation = next_gen; entry.phase = SlotPhase::Allocated;entry.head=slot;
            if next_gen < u64::MAX { max_non_max = max_non_max.max(next_gen); }
            keys.push(SlotKey { arena: self.inner.id, slot, generation: entry.generation, bytes: self.inner.bytes,span:1 });
        }
        state.generation_clock = max_non_max;
        Ok(())
    }

    /// Process already-present requests under one short lock, in caller order.
    /// Each count is independently all-or-none. A large blocked request cannot
    /// prevent later requests that fit. No capacity wait or batching timer.
    pub fn reserve_requests(&self, counts: &[usize], bytes: usize)
        -> Result<Vec<Result<Vec<SlotKey>, ArenaError>>, ArenaError> {
        let total = counts.iter().try_fold(0usize, |sum, count| sum.checked_add(*count));
        if counts.is_empty() || counts.len() > self.inner.max_batch || bytes != self.inner.bytes
            || total.is_none_or(|total| total > self.inner.max_batch) { return Err(ArenaError::Invalid); }
        let mut buffers: Vec<_> = counts.iter().map(|count| Vec::with_capacity(*count)).collect();
        let mut results = Vec::with_capacity(counts.len());
        let owner=self.inner.binding.read();
        let mut state=owner.state.lock();
        if owner.aligned {return Err(ArenaError::Invalid);}
        for (count, keys) in counts.iter().copied().zip(&mut buffers) {
            let result = if count == 0 || count > self.inner.capacity { Err(ArenaError::Invalid) }
                else { self.reserve_locked(&mut state, count, keys) };
            results.push(result.and_then(|()| if keys.is_empty() { Err(ArenaError::Capacity) } else { Ok(std::mem::take(keys)) }));
        }
        Ok(results)
    }

    pub fn reserve_batch(&self, count: usize, bytes: usize) -> Result<Vec<SlotKey>, ArenaError> {
        match self.try_reserve_batch(count, bytes)? {
            TryReserve::Ready(keys) => Ok(keys), TryReserve::Pending { .. } => Err(ArenaError::Capacity),
        }
    }

    fn check<'a>(&self, state: &'a State, key: SlotKey) -> Result<&'a Slot, ArenaError> {
        if key.arena != self.inner.id || key.span==0 || key.bytes==0 || key.bytes>key.span as usize*self.inner.bytes { return Err(ArenaError::Stale); }
        let entry = state.slots.get(key.slot as usize).ok_or(ArenaError::Stale)?;
        if !entry.phase.allocated() || entry.generation != key.generation { return Err(ArenaError::Stale); }
        for slot in key.slot..key.slot.checked_add(key.span).ok_or(ArenaError::Stale)? {
            let member=state.slots.get(slot as usize).ok_or(ArenaError::Stale)?;
            if !member.phase.allocated() || member.head!=key.slot {return Err(ArenaError::Stale);}
            if member.phase==SlotPhase::Quarantined {return Err(ArenaError::Quarantined);}
            if member.phase==SlotPhase::Releasing {return Err(ArenaError::Busy);}
        }
        Ok(entry)
    }

    pub fn validate(&self, key: SlotKey) -> Result<(), ArenaError> {
        let owner=self.inner.binding.read();let state=owner.state.lock();self.check(&state,key).map(|_|())
    }

    /// One batch lookup under the allocation lock, including aligned member
    /// layouts. There is no process-wide allocation/handoff registry.
    pub fn content_records(&self,keys:&[SlotKey])->Result<Vec<Arc<SlotContent>>,ArenaError> {
        let mut records=Vec::with_capacity(keys.len());
        let owner=self.inner.binding.read();let mut state=owner.state.lock();
        for key in keys {self.check(&state,*key)?;}
        let member=owner.member_index(self.inner.id);
        for key in keys {
            let entry=&mut state.slots[key.slot as usize];
            let group_gate = owner.aligned.then(|| {
                entry.group_gate.get_or_insert_with(|| Arc::new(AlignedSlotGate::new())).clone()
            });
            // Registration fixes this owner's complete member geometry. Bind
            // member storage once, rather than growing a heap vector separately
            // as each component obtains its original content record. A single
            // member stays inline; larger registered layouts spill normally.
            records.push(entry.member_mut(member,owner.members.len()).content.get_or_insert_with(||Arc::new(SlotContent {
                copy:Mutex::new(std::sync::Weak::new()),phase:std::sync::atomic::AtomicU8::new(ReplicaPhase::Writing as u8),publication_owned:std::sync::atomic::AtomicBool::new(false),state:std::sync::atomic::AtomicU8::new(0),readers:std::sync::atomic::AtomicU32::new(0),group_gate,owner:Arc::downgrade(&owner),
            })).clone());
        }
        Ok(records)
    }

    fn unique(&self, keys: impl Iterator<Item = SlotKey>, count: usize) -> Result<(), ArenaError> {
        if count == 0 || count > self.inner.max_batch { return Err(ArenaError::Invalid); }
        let mut seen = BTreeSet::new();
        for key in keys {for slot in key.slot..key.slot.checked_add(key.span).ok_or(ArenaError::Invalid)? {if !seen.insert(slot) { return Err(ArenaError::Invalid); }}}
        Ok(())
    }

    pub fn free_batch(&self,keys:&[SlotKey])->Result<(),ArenaError> {
        self.begin_free_batch(keys)?.complete();Ok(())
    }
    /// Atomically reopen an exclusively idle allocated slot as writable in
    /// place without returning it to the free list or copying its bytes.
    /// Increments the slot generation and replaces its `SlotContent` record so
    /// any stale descriptor from the previous publication cannot alias it.
    pub fn reopen_exclusive_writable(&self, key: SlotKey) -> Result<SlotKey, ArenaError> {
        let owner = self.inner.binding.read();
        let mut state = owner.state.lock();
        if owner.aligned {
            return Err(ArenaError::Invalid);
        }
        self.check(&state, key)?;
        let member = owner.member_index(self.inner.id);
        if state.slots[key.slot as usize].generation == u64::MAX {
            return Err(ArenaError::Exhausted);
        }
        for slot in key.slot..key.slot + key.span {
            let entry = &state.slots[slot as usize];
            if entry.retained != 0 || entry.phase != SlotPhase::Allocated {
                return Err(ArenaError::Busy);
            }
            if entry.group_gate.as_deref().is_some_and(|gate| gate.count() != 0) {
                return Err(ArenaError::Busy);
            }
            if let Some(active) = entry.members.get(member) {
                if active.writer || active.readers != 0 {
                    return Err(ArenaError::Busy);
                }
            }
        }
        // Close old content admission gate (CAS 0 -> u32::MAX) so no concurrent
        // reader can attach while we hand the slot back to an exclusive writer.
        let mut closed_gate = false;
        if let Some(gate) = state.slots[key.slot as usize].group_gate.as_deref() {
            if gate.readers.compare_exchange(0, u32::MAX, Ordering::AcqRel, Ordering::Acquire).is_err() {
                return Err(ArenaError::Busy);
            }
            closed_gate = true;
        }
        if let Some(old_content) = state.slots[key.slot as usize]
            .members
            .get(member)
            .and_then(|m| m.content.as_ref())
        {
            if old_content.readers.compare_exchange(0, u32::MAX, Ordering::AcqRel, Ordering::Acquire).is_err() {
                if closed_gate {
                    if let Some(gate) = state.slots[key.slot as usize].group_gate.as_deref() {
                        gate.readers.store(0, Ordering::Release);
                    }
                }
                return Err(ArenaError::Busy);
            }
            old_content.retire();
        }
        let next_gen = state.slots[key.slot as usize].generation.max(state.generation_clock).saturating_add(1);
        if next_gen < u64::MAX {
            state.generation_clock = state.generation_clock.max(next_gen);
        }
        for slot in key.slot..key.slot + key.span {
            let entry = &mut state.slots[slot as usize];
            entry.generation = next_gen;
            entry.group_gate = None;
            if let Some(active) = entry.members.get_mut(member) {
                active.content = None;
            }
        }
        Ok(SlotKey {
            arena: self.inner.id,
            slot: key.slot,
            generation: next_gen,
            bytes: key.bytes,
            span: key.span,
        })
    }
    pub fn begin_free_batch(&self,keys:&[SlotKey])->Result<SlotRelease,ArenaError> {
        self.unique(keys.iter().copied(),keys.len())?;
        let owner=self.inner.binding.read();let mut state=owner.state.lock();
        if owner.aligned {return Err(ArenaError::Invalid);}
        self.check_free_locked(&state,keys)?;
        Self::close_content_references(std::iter::once((&*state,keys)))?;
        for key in keys {for slot in key.slot..key.slot+key.span {state.slots[slot as usize].phase=SlotPhase::Releasing;}}
        Ok(SlotRelease {groups:vec![(owner.clone(),keys.to_vec())],completed:false})
    }

    fn check_free_locked(&self, state: &State, keys: &[SlotKey]) -> Result<(), ArenaError> {
        for key in keys {
            self.check(state, *key)?;
            for slot in key.slot..key.slot+key.span {let entry=&state.slots[slot as usize];
                if entry.group_gate.as_deref().is_some_and(|gate| gate.count() != 0)
                    || entry.members.iter().any(|member|member.writer || member.readers!=0 || member.content.as_ref().is_some_and(|content|content.count()!=0))
                    || entry.retained != 0 { return Err(ArenaError::Busy); }
            }
        }
        Ok(())
    }

    /// Called with all addressed owner locks held, after geometry/pin checks.
    /// Physical phase is changed only after every content gate is closed.
    fn close_content_references<'a>(groups:impl IntoIterator<Item=(&'a State,&'a [SlotKey])>)->Result<(),ArenaError> {
        let mut closed_gates:Vec<&AlignedSlotGate>=Vec::new();
        let mut closed:Vec<&SlotContent>=Vec::new();
        for (state,keys) in groups {for key in keys {for slot in key.slot..key.slot+key.span {
            let slot_entry = &state.slots[slot as usize];
            if let Some(gate) = slot_entry.group_gate.as_deref() {
                if gate.readers.compare_exchange(0,u32::MAX,Ordering::AcqRel,Ordering::Acquire).is_err() {
                    for prior_gate in closed_gates {prior_gate.readers.store(0,Ordering::Release);}
                    for prior in closed {prior.readers.store(0,Ordering::Release);}
                    return Err(ArenaError::Busy);
                }
                closed_gates.push(gate);
            }
            for member in slot_entry.members.iter() {if let Some(content)=member.content.as_deref() {
                if content.readers.compare_exchange(0,u32::MAX,Ordering::AcqRel,Ordering::Acquire).is_err() {
                    for prior_gate in closed_gates {prior_gate.readers.store(0,Ordering::Release);}
                    for prior in closed {prior.readers.store(0,Ordering::Release);}
                    return Err(ArenaError::Busy);
                }
                closed.push(content);
            }}
        }}}
        Ok(())
    }
    fn free_locked(state: &mut State, keys: &[SlotKey]) {
        for key in keys {
          let mut freed_start=None;
          let mut freed_len=0u32;
          for slot in key.slot..key.slot+key.span {
            let entry = &mut state.slots[slot as usize];
            debug_assert_eq!(entry.phase,SlotPhase::Releasing);
            for member in entry.members.iter() {if let Some(record)=&member.content {record.retire();}}
            entry.members.clear();
            entry.group_gate = None;
            if entry.generation == u64::MAX {entry.phase=SlotPhase::Retired;state.retired += 1;}
            else {
                entry.phase=SlotPhase::Free;
                state.free.push(slot);
                if freed_start.is_none() {freed_start=Some(slot);}
                freed_len+=1;
            }
          }
          if let Some(runs)=&mut state.free_runs {
              if freed_len==key.span && freed_len>0 {
                  Self::insert_free_run(runs,freed_start.unwrap(),freed_len);
              } else if freed_len>0 {
                  for slot in key.slot..key.slot+key.span {
                      if state.slots[slot as usize].phase==SlotPhase::Free {Self::insert_free_run(runs,slot,1);}
                  }
              }
          }
        }
    }

    pub fn pin_batch(&self, keys: &[(SlotKey, Access)]) -> Result<SlotPin, ArenaError> {
        self.unique(keys.iter().map(|(key, _)| *key), keys.len())?;
        let mut owned = keys.to_vec();
        owned.sort_unstable_by_key(|(key,_)|*key);
        let owner=self.inner.binding.read();
        let member=owner.member_index(self.inner.id);
        let mut state=owner.state.lock();
        for (key, access) in keys {
            self.check(&state, *key)?;
            if *access==Access::Write && state.slots[key.slot as usize].members.get(member).and_then(|member|member.content.as_ref()).is_some_and(|record|!record.writable()) {
                return Err(ArenaError::Stale);
            }
            for slot in key.slot..key.slot+key.span {let entry=&state.slots[slot as usize];
                if let Some(active)=entry.members.get(member) {
                    if active.writer || (*access==Access::Write && active.readers!=0) {return Err(ArenaError::Busy);}
                    if *access==Access::Read && active.readers==u32::MAX {return Err(ArenaError::Exhausted);}
                }
            }
        }
        for (key, access) in keys {
            for slot in key.slot..key.slot+key.span {let entry = &mut state.slots[slot as usize];
                let active=entry.member_mut(member,owner.members.len());
                match access { Access::Read => active.readers += 1, Access::Write => active.writer = true }
            }
        }
        Ok(SlotPin { owner:owner.clone(), member, keys:owned })
    }

    pub fn retain_batch(&self, keys:&[SlotKey])->Result<SlotRetention,ArenaError> {
        self.unique(keys.iter().copied(),keys.len())?;
        let owned=keys.to_vec();
        let owner=self.inner.binding.read();
        let mut state=owner.state.lock();
        // Validate the complete request before taking any references. A stale
        // tail or counter overflow cannot leave a partially retained prefix.
        for key in keys {
            self.check(&state,*key)?;
            for slot in key.slot..key.slot+key.span {
                if state.slots[slot as usize].retained==u32::MAX {return Err(ArenaError::Exhausted);}
            }
        }
        for key in keys {for slot in key.slot..key.slot+key.span {state.slots[slot as usize].retained+=1;}}
        Ok(SlotRetention {owner:owner.clone(),keys:owned})
    }

    pub fn available(&self)->usize {
        let owner=self.inner.binding.read();
        let state=owner.state.lock();
        state.free.len()
    }
    pub fn aligned_group_id(&self)->Option<u64> {let owner=self.inner.binding.read();owner.aligned.then_some(owner.members[0])}
    pub fn usable_capacity(&self)->usize {let owner=self.inner.binding.read();let n=self.inner.capacity-owner.state.lock().retired;n}

    /// Reserve an immutable model dummy prefix before exposing this pool.
    /// No capability is minted, hence no caller can free these indices.
    pub fn reserve_prefix(&self,count:usize)->Result<(),ArenaError> {
        if count>=self.inner.capacity {return Err(ArenaError::Invalid);}
        let owner=self.inner.binding.read();
        let mut state=owner.state.lock();
        if state.prefix==count {return Ok(());}
        if owner.aligned || state.prefix!=0 || state.slots.iter().any(|s|s.phase.allocated() || s.generation!=state.floor) {return Err(ArenaError::Busy);}
        state.free_runs=None;
        state.free.retain(|slot|*slot as usize>=count);
        for slot in &mut state.slots[..count] {slot.phase=SlotPhase::Retired;}
        state.retired+=count;state.prefix=count;Ok(())
    }
}

impl SlotPin {
    /// Transfer an already admitted batch into one owner per allocation.
    /// No access counter changes and no unlock/relock window occur. Callers
    /// must retain every member needed by an in-flight physical operation.
    pub(crate) fn into_allocations(mut self)->Vec<(SlotKey,Self)> {
        std::mem::take(&mut self.keys).into_iter().map(|(key,access)| {
            (key,Self {owner:self.owner.clone(),member:self.member,keys:vec![(key,access)]})
        }).collect()
    }
    /// Validate an access through this exact physical pin, without returning
    /// to the allocator binding. A live pin prevents release/rebinding; only
    /// quarantine can invalidate its already checked allocation geometry.
    pub fn validate(&self,key:SlotKey)->Result<(),ArenaError> {
        if self.keys.binary_search_by_key(&key,|(key,_)|*key).is_err() {
            return Err(ArenaError::Stale);
        }
        let state=self.owner.state.lock();
        for slot in key.slot..key.slot+key.span {
            if state.slots[slot as usize].phase==SlotPhase::Quarantined {
                return Err(ArenaError::Quarantined);
            }
        }
        Ok(())
    }
    /// Unknown physical completion is sticky across all views of the owner.
    pub fn quarantine(&self) {
        let mut state=self.owner.state.lock();
        for (key,_) in &self.keys {for slot in key.slot..key.slot+key.span {state.slots[slot as usize].phase=SlotPhase::Quarantined;}}
    }
}
impl Drop for SlotPin {
    fn drop(&mut self) {
        if self.keys.is_empty() {return;}
        let mut state=self.owner.state.lock();
        for (key,access) in &self.keys {for slot in key.slot..key.slot+key.span {
            let entry=&mut state.slots[slot as usize];
            let active=entry.members.get_mut(self.member).expect("live physical pin");
            match access {Access::Read=>active.readers-=1,Access::Write=>active.writer=false}
        }}
    }
}
impl SlotRetention {
    pub fn quarantine(&self) {
        let mut state=self.owner.state.lock();
        for key in &self.keys {for slot in key.slot..key.slot+key.span {state.slots[slot as usize].phase=SlotPhase::Quarantined;}}
    }
}
impl Drop for SlotRetention {
    fn drop(&mut self) {
        let mut state=self.owner.state.lock();
        for key in &self.keys {for slot in key.slot..key.slot+key.span {state.slots[slot as usize].retained-=1;}}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slot_content_handoff_is_shared_with_pins_and_never_revives_on_reuse() {
        let arena=SlotArena::new(1,8,1).unwrap();let keys=arena.reserve_batch(1,8).unwrap();
        let record=arena.content_records(&keys).unwrap().remove(0);
        assert!(Arc::ptr_eq(&record,&arena.content_records(&keys).unwrap()[0]));
        let writer=arena.pin_batch(&[(keys[0],Access::Write)]).unwrap();
        record.handoff();assert!(!record.writable());
        assert!(matches!(arena.pin_batch(&[(keys[0],Access::Write)]),Err(ArenaError::Stale)));
        assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));
        drop(writer);
        let reader=arena.pin_batch(&[(keys[0],Access::Read)]).unwrap();
        assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));drop(reader);
        arena.free_batch(&keys).unwrap();
        let fresh=arena.reserve_batch(1,8).unwrap();
        let current=arena.content_records(&fresh).unwrap().remove(0);
        assert_eq!(fresh[0].slot(),keys[0].slot());
        assert!(!Arc::ptr_eq(&record,&current));assert!(!record.writable());assert!(current.writable());
        assert!(matches!(arena.content_records(&keys),Err(ArenaError::Stale)));
        drop(arena.pin_batch(&[(fresh[0],Access::Write)]).unwrap());arena.free_batch(&fresh).unwrap();
    }
    #[test]
    fn aligned_slot_content_keeps_member_handoff_but_one_allocation_and_release() {
        let a=SlotArena::new(1,8,1).unwrap();let b=SlotArena::new(1,16,1).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        let keys=SlotArena::reserve_aligned_group(&[(&a,1,8),(&b,1,16)]).unwrap();
        let left=a.content_records(&keys[0]).unwrap().remove(0);
        let right=b.content_records(&keys[1]).unwrap().remove(0);
        left.handoff();assert!(!left.writable());assert!(right.writable());
        assert!(matches!(a.pin_batch(&[(keys[0][0],Access::Write)]),Err(ArenaError::Stale)));
        drop(b.pin_batch(&[(keys[1][0],Access::Write)]).unwrap());
        right.handoff();
        assert!(a.free_batch(&keys[0]).is_err());
        SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]).unwrap();
        assert!(!left.writable() && !right.writable());assert_eq!((a.available(),b.available()),(1,1));
    }
    #[test]
    fn split_batch_transfers_access_without_unlocking_siblings() {
        for access in [Access::Read,Access::Write] {
            let arena=SlotArena::new(2,8,2).unwrap();
            let keys=arena.reserve_batch(2,8).unwrap();
            let batch=arena.pin_batch(&[(keys[0],access),(keys[1],access)]).unwrap();
            let mut members=batch.into_allocations();
            assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));
            drop(members.remove(0));
            arena.free_batch(&keys[..1]).unwrap();
            assert_eq!(arena.free_batch(&keys[1..]),Err(ArenaError::Busy));
            assert!(matches!(arena.pin_batch(&[(keys[1],Access::Write)]),Err(ArenaError::Busy)));
            members[0].1.quarantine();
            drop(members);
            assert_eq!(arena.validate(keys[1]),Err(ArenaError::Quarantined));
            assert!(arena.reserve_batch(1,8).is_ok());
        }
    }
    #[test]
    fn physical_pin_validates_only_its_original_keys_and_tracks_quarantine() {
        let arena=SlotArena::new(4,8,4).unwrap();
        let keys=arena.reserve_batch(4,8).unwrap();
        // Caller order is not part of the capability contract.
        let pin=arena.pin_batch(&[(keys[2],Access::Read),(keys[0],Access::Read)]).unwrap();
        assert_eq!(pin.validate(keys[0]),Ok(()));
        assert_eq!(pin.validate(keys[2]),Ok(()));
        assert_eq!(pin.validate(keys[1]),Err(ArenaError::Stale));
        let other=SlotArena::new(4,8,4).unwrap();
        let foreign=other.reserve_batch(1,8).unwrap()[0];
        assert_eq!(pin.validate(foreign),Err(ArenaError::Stale));
        assert_eq!(arena.free_batch(&[keys[0]]),Err(ArenaError::Busy));
        let reader=arena.pin_batch(&[(keys[0],Access::Read)]).unwrap();
        reader.quarantine();
        assert_eq!(pin.validate(keys[0]),Err(ArenaError::Quarantined));
        assert_eq!(pin.validate(keys[2]),Ok(()));
    }
    #[test]
    fn physical_pin_rejects_quarantine_from_an_aligned_member() {
        let a=SlotArena::new(2,8,2).unwrap();let b=SlotArena::new(2,16,2).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        let keys=SlotArena::reserve_aligned_group(&[(&a,1,8),(&b,1,16)]).unwrap();
        let pa=a.pin_batch(&[(keys[0][0],Access::Write)]).unwrap();
        let pb=b.pin_batch(&[(keys[1][0],Access::Write)]).unwrap();
        assert_eq!(pa.validate(keys[0][0]),Ok(()));
        assert_eq!(pa.validate(keys[1][0]),Err(ArenaError::Stale));
        pb.quarantine();
        assert_eq!(pa.validate(keys[0][0]),Err(ArenaError::Quarantined));
    }
    #[test]
    fn exhausted_generation_is_retired_without_wrapping_or_blocking_other_slots() {
        let arena = SlotArena::new(2, 8, 2).unwrap();
        arena.inner.binding.read().state.lock().slots[0].generation = u64::MAX - 1;
        let key = arena.reserve_batch(1, 8).unwrap()[0]; assert_eq!(key.generation(), u64::MAX);
        arena.free_batch(&[key]).unwrap();
        assert_eq!(arena.reserve_batch(2, 8).unwrap_err(), ArenaError::Exhausted);
        assert_eq!(arena.reserve_batch(1, 8).unwrap()[0].slot(), 1);
    }
    #[test]
    fn allocation_generations_are_monotonic_across_distinct_slots_in_same_pool() {
        let arena = SlotArena::new(4, 8, 4).unwrap();
        let mut last_hot_gen = 0u64;
        for _ in 0..8 {
            let hot = arena.reserve_batch(1, 8).unwrap()[0];
            assert!(hot.generation() > last_hot_gen);
            last_hot_gen = hot.generation();
            arena.free_batch(&[hot]).unwrap();
        }
        let held = arena.reserve_batch(1, 8).unwrap()[0];
        let cold = arena.reserve_batch(1, 8).unwrap()[0];
        assert_ne!(held.slot(), cold.slot());
        assert!(
            cold.generation() > held.generation() && held.generation() > last_hot_gen,
            "cold slot generation ({}) must strictly exceed earlier hot slot generations ({}, {})",
            cold.generation(),
            held.generation(),
            last_hot_gen
        );
        arena.free_batch(&[held, cold]).unwrap();
    }
}

#[cfg(test)]
mod retention_tests {
    use super::*;
    #[test]
    fn request_retention_allows_fenced_readers_but_never_reallocation() {
        let arena=SlotArena::new(4,8,4).unwrap();
        let keys=arena.reserve_batch(4,8).unwrap();
        let request=arena.retain_batch(&keys).unwrap();
        let writer=arena.pin_batch(&[(keys[0],Access::Write)]).unwrap();
        assert!(matches!(arena.pin_batch(&[(keys[0],Access::Read)]),Err(ArenaError::Busy)));
        drop(writer);
        let reader=arena.pin_batch(&[(keys[0],Access::Read)]).unwrap();
        let next=arena.pin_batch(&[(keys[1],Access::Write)]).unwrap();
        assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));
        drop(reader);drop(next);
        assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));
        drop(request);arena.free_batch(&keys).unwrap();
        let replacement=arena.reserve_batch(4,8).unwrap();
        assert!(replacement.iter().all(|key|key.generation()>keys[0].generation()));
        assert!(matches!(arena.retain_batch(&keys),Err(ArenaError::Stale)));
    }
    #[test]
    fn failed_retention_does_not_keep_an_earlier_valid_slot() {
        let arena=SlotArena::new(3,8,3).unwrap();let keys=arena.reserve_batch(3,8).unwrap();
        arena.free_batch(&keys[2..]).unwrap();
        assert!(matches!(arena.retain_batch(&keys),Err(ArenaError::Stale)));
        assert!(matches!(arena.retain_batch(&[keys[0],keys[0]]),Err(ArenaError::Invalid)));
        arena.inner.binding.read().state.lock().slots[keys[1].slot as usize].retained=u32::MAX;
        assert!(matches!(arena.retain_batch(&keys[..2]),Err(ArenaError::Exhausted)));
        arena.inner.binding.read().state.lock().slots[keys[1].slot as usize].retained=0;
        arena.free_batch(&keys[..2]).unwrap();
    }
    #[test]
    fn independent_request_references_and_buffer_spans_drain_exactly_once() {
        let arena=SlotArena::new(8,8,8).unwrap();let keys=arena.reserve_buffers(&[(24,8),(16,8)]).unwrap();
        let first=arena.retain_batch(&keys).unwrap();let second=arena.retain_batch(&keys[..1]).unwrap();
        drop(first);assert_eq!(arena.free_batch(&keys[..1]),Err(ArenaError::Busy));
        arena.free_batch(&keys[1..]).unwrap();drop(second);arena.free_batch(&keys[..1]).unwrap();
        assert_eq!(arena.available(),8);
    }
    #[test]
    fn unconfirmed_request_quarantine_survives_reference_drop() {
        let arena=SlotArena::new(2,8,2).unwrap();let keys=arena.reserve_batch(2,8).unwrap();
        let request=arena.retain_batch(&keys[..1]).unwrap();request.quarantine();drop(request);
        assert_eq!(arena.free_batch(&keys[..1]),Err(ArenaError::Quarantined));
        arena.free_batch(&keys[1..]).unwrap();assert_eq!(arena.available(),1);
    }
    #[test]
    fn content_references_gate_original_release_and_never_follow_reused_slot() {
        let arena=SlotArena::new(1,8,1).unwrap();let keys=arena.reserve_batch(1,8).unwrap();
        let content=arena.content_records(&keys).unwrap().remove(0);
        assert_eq!(content.phase(),ReplicaPhase::Writing);
        content.acquire().unwrap();content.acquire().unwrap();
        content.handoff();content.set_phase(ReplicaPhase::Ready);
        assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));
        content.release();assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));
        content.release();let release=arena.begin_free_batch(&keys).unwrap();
        assert_eq!(content.acquire(),Err(ArenaError::Stale));
        release.complete();let replacement=arena.reserve_batch(1,8).unwrap();
        let next=arena.content_records(&replacement).unwrap().remove(0);
        assert_eq!(content.acquire(),Err(ArenaError::Stale));
        assert_eq!(next.count(),0);assert_eq!(next.phase(),ReplicaPhase::Writing);
        next.acquire().unwrap();assert_eq!(arena.free_batch(&replacement),Err(ArenaError::Busy));
        next.release();arena.free_batch(&replacement).unwrap();
    }

    #[test]
    fn content_gate_rollback_reopens_earlier_slots_when_later_reader_wins() {
        let arena=SlotArena::new(2,8,2).unwrap();let keys=arena.reserve_batch(2,8).unwrap();
        let content=arena.content_records(&keys).unwrap();
        let owner=arena.inner.binding.read();let state=owner.state.lock();
        arena.check_free_locked(&state,&keys).unwrap();
        // Simulate a new reader after preflight while the owner lock remains
        // held: normal read references never contend on this lock.
        content[1].acquire().unwrap();
        assert_eq!(SlotArena::close_content_references(std::iter::once((&*state,keys.as_slice()))),Err(ArenaError::Busy));
        content[0].acquire().unwrap();content[0].release();content[1].release();
        drop(state);drop(owner);arena.free_batch(&keys).unwrap();
        assert!(content.iter().all(|record|record.acquire()==Err(ArenaError::Stale)));
    }
    #[test]
    fn concurrent_content_acquisition_and_release_have_one_winner() {
        for _ in 0..128 {
            let arena=SlotArena::new(1,8,1).unwrap();let keys=arena.reserve_batch(1,8).unwrap();
            let content=arena.content_records(&keys).unwrap().remove(0);
            let barrier=Arc::new(std::sync::Barrier::new(2));let worker_barrier=barrier.clone();
            let held=content.clone();let (sent,received)=std::sync::mpsc::channel();
            let worker=std::thread::spawn(move|| {
                worker_barrier.wait();let result=held.acquire();sent.send(result).unwrap();
                worker_barrier.wait();if result.is_ok() {held.release();}
            });
            barrier.wait();let freed=arena.free_batch(&keys);let acquired=received.recv().unwrap();
            assert!(matches!((freed,acquired),(Ok(()),Err(ArenaError::Stale))|(Err(ArenaError::Busy),Ok(()))));
            barrier.wait();worker.join().unwrap();if freed.is_err() {arena.free_batch(&keys).unwrap();}
            assert_eq!(content.acquire(),Err(ArenaError::Stale));assert_eq!(arena.available(),1);
        }
    }

}

#[cfg(test)]
mod member_storage_measurement {
    use super::*;
    #[test]
    #[ignore="manual slot metadata size and allocation accounting"]
    fn slot_member_storage_accounting() {
        #[allow(dead_code)]
        struct PreviousSlot {generation:u64,phase:SlotPhase,retained:u32,head:u32,members:Vec<MemberSlot>}
        let mut previous=Vec::new();previous.resize_with(1,MemberSlot::default);
        let mut current=MemberSlots::default();current.bind(1);
        eprintln!("DF_MEMBER_STORAGE {}",serde_json::json!({
            "previous_slot_bytes":std::mem::size_of::<PreviousSlot>(),"current_slot_bytes":std::mem::size_of::<Slot>(),
            "member_bytes":std::mem::size_of::<MemberSlot>(),"previous_first_bind_heap_capacity":previous.capacity(),
            "current_first_bind_inline":matches!(current,MemberSlots::One(_)),"current_member_count":current.len()}));
    }
}
