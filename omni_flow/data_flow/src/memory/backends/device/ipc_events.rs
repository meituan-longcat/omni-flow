//! Imported completion events outlive every member mapping. Shared records use
//! one joined CUDA stream; an unknown member retains its event until exit.
use super::*;
use parking_lot::Mutex;
use std::{collections::{HashMap,VecDeque},sync::OnceLock};
const MAX_IDLE_IMPORTED_EVENTS:usize=128;
#[derive(Clone,Hash,PartialEq,Eq)]
struct Key {context:usize,handle:[u8;64]}
enum State {Empty,Idle {handle:usize,generation:u64},Open {handle:usize,users:usize,stream:Option<usize>,shared:bool},Retired,Quarantined}
struct Entry {context:Arc<Context>,state:Mutex<State>}
#[derive(Default)]
struct EventTable {entries:HashMap<Key,Arc<Entry>>,idle_order:VecDeque<(Key,u64)>,next_generation:u64}
#[derive(Default)]
struct Events {table:Mutex<EventTable>}
pub(super) struct ImportedEvent {registry:Arc<Events>,entry:Arc<Entry>,key:Key,active:bool}
impl ImportedEvent {
    pub fn open(context:Arc<Context>,handle:abi::IpcHandle,shared:bool)->Result<Self> {
        static EVENTS:OnceLock<Arc<Events>>=OnceLock::new();
        let registry=if shared || context.pool_events {
            EVENTS.get_or_init(||Arc::new(Events::default())).clone()
        } else {
            Arc::new(Events::default())
        };
        // Include the wrapper identity: mocked contexts need independent driver
        // lifetimes, while real imported grants use Context::shared.
        let key=Key {context:Arc::as_ptr(&context) as usize,handle:handle.bytes};
        loop {
            let entry=registry.table.lock().entries.entry(key.clone()).or_insert_with(||Arc::new(Entry {
                context:context.clone(),state:Mutex::new(State::Empty),
            })).clone();
            let mut state=entry.state.lock();
            match &mut *state {
                State::Retired=>continue,
                State::Quarantined=>return Err(DataFlowError::Quarantined("IPC shared event".into())),
                State::Idle {handle:cached,..}=>{
                    if !entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC event context".into()));}
                    let cached_handle=*cached;
                    *state=State::Open {handle:cached_handle,users:1,stream:None,shared};
                }
                State::Open {users,shared:entry_shared,..}=>{
                    if !shared || !*entry_shared {
                        return Err(DataFlowError::Invalid("unshared IPC event is already active".into()));
                    }
                    if !entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC event context".into()));}
                    *users=users.checked_add(1).ok_or_else(||DataFlowError::Exhausted("IPC event references".into()))?;
                }
                State::Empty=>{
                    let opened=(|| {let current=entry.context.enter()?;let mut imported=std::ptr::null_mut();
                        check(unsafe {(entry.context.api.event_import)(&mut imported,handle)},"event import")?;
                        *state=State::Open {handle:imported as usize,users:1,stream:None,shared};drop(current);
                        if !entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC event import context restore".into()));}
                        Ok(())
                    })();
                    if let Err(error)=opened {
                        if matches!(*state,State::Open {..}) {*state=State::Quarantined;std::mem::forget(entry.context.clone());}
                        else {*state=State::Retired;registry.table.lock().entries.remove(&key);}
                        return Err(error);
                    }
                }
            }
            drop(state);return Ok(Self {registry,entry,key,active:true});
        }
    }
    fn evict_excess_idle(&self) {
        let mut evicted=Vec::new();
        {
            let mut table=self.registry.table.lock();
            while table.idle_order.len()>MAX_IDLE_IMPORTED_EVENTS {
                let Some((candidate_key,candidate_generation))=table.idle_order.pop_front() else {break;};
                if let Some(candidate)=table.entries.get(&candidate_key).cloned() {
                    evicted.push((candidate_key,candidate_generation,candidate));
                }
            }
        }
        for (candidate_key,candidate_generation,candidate) in evicted {
            let mut state=candidate.state.lock();
            if let State::Idle {handle,generation}=*state {
                if generation!=candidate_generation {
                    continue;
                }
                let closed=(|| {
                    let current=candidate.context.enter()?;
                    check(unsafe {(candidate.context.api.event_free)(handle as Handle)},"imported event evict")?;
                    drop(current);
                    Ok::<_,DataFlowError>(())
                })();
                if closed.is_err() {
                    *state=State::Quarantined;
                    std::mem::forget(candidate.context.clone());
                } else {
                    *state=State::Retired;
                    self.registry.table.lock().entries.remove(&candidate_key);
                }
            }
        }
    }
    pub unsafe fn record(&self,stream:Handle)->Result<()> {
        let mut state=self.entry.state.lock();
        let State::Open {handle,stream:joined,..}=&mut *state else {return Err(DataFlowError::Quarantined("IPC event state".into()));};
        if joined.is_some_and(|previous|previous!=stream as usize) {
            return Err(DataFlowError::Invalid("shared IPC completion requires one joined stream".into()));
        }
        *joined=Some(stream as usize);
        let result=(|| {let current=self.entry.context.enter()?;
            check((self.entry.context.api.event_record)(*handle as Handle,stream),"IPC producer record")?;
            drop(current);
            if !self.entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC event record context restore".into()));}
            Ok(())
        })();
        if result.is_err() {*state=State::Quarantined;std::mem::forget(self.entry.context.clone());}
        result
    }
    pub fn query(&self)->Result<i32> {
        let state=self.entry.state.lock();
        let State::Open {handle,..}=*state else {return Err(DataFlowError::Quarantined("IPC event state".into()));};
        let _current=self.entry.context.enter()?;
        Ok(unsafe {(self.entry.context.api.event_query)(handle as Handle)})
    }
    pub fn release(&mut self)->Result<()> {
        if !self.active {return Ok(());}
        self.active=false;let mut state=self.entry.state.lock();
        let State::Open {handle,users,..}=&mut *state else {return Err(DataFlowError::Quarantined("IPC event state".into()));};
        if *users>1 {*users-=1;return Ok(());}
        if self.entry.context.pool_events && self.entry.context.healthy.load(Ordering::Acquire) {
            let cached_handle=*handle;
            let generation={
                let mut table=self.registry.table.lock();
                table.next_generation=table.next_generation.wrapping_add(1);
                let assigned=table.next_generation;
                table.idle_order.push_back((self.key.clone(),assigned));
                assigned
            };
            *state=State::Idle {handle:cached_handle,generation};
            drop(state);
            self.evict_excess_idle();
            return Ok(());
        }
        let closed=(|| {let current=self.entry.context.enter()?;
            check(unsafe {(self.entry.context.api.event_free)(*handle as Handle)},"imported event close")?;
            drop(current);
            if !self.entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC event close context restore".into()));}
            Ok(())
        })();
        if closed.is_err() {*state=State::Quarantined;std::mem::forget(self.entry.context.clone());return closed;}
        *state=State::Retired;self.registry.table.lock().entries.remove(&self.key);Ok(())
    }
    pub fn quarantine(&mut self) {self.active=false;}
}
impl Drop for ImportedEvent {fn drop(&mut self) {let _=self.release();}}
