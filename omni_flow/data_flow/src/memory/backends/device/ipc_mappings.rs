//! Process-local pool mappings, independent of request/event lifetimes.
//! Index locks never cover CUDA. A per-handle lock serializes first import and
//! last close; retired entries make lookup/last-release races retry safely.
use super::*;
use parking_lot::Mutex;
use std::{collections::HashMap,sync::OnceLock};

#[derive(Clone,Hash,PartialEq,Eq)]
struct Key {uuid:[u8;16],context:usize,handle:[u8;64]}
enum State {Empty,Open {base:u64,users:usize},Retired,Quarantined}
struct Entry {context:Arc<Context>,state:Mutex<State>}
#[derive(Default)]
pub(super) struct Mappings {entries:Mutex<HashMap<Key,Arc<Entry>>>}
pub(super) struct Mapping {registry:Arc<Mappings>,entry:Arc<Entry>,key:Key,pub base:u64,active:bool}

impl Mappings {
    pub fn shared()->Arc<Self> {
        static REGISTRY:OnceLock<Arc<Mappings>>=OnceLock::new();
        REGISTRY.get_or_init(||Arc::new(Self::default())).clone()
    }
    pub fn acquire(self:&Arc<Self>,context:Arc<Context>,uuid:[u8;16],handle:abi::IpcHandle)->Result<Mapping> {
        let key=Key {uuid,context:context.handle as usize,handle:handle.bytes};
        loop {
            let entry=self.entries.lock().entry(key.clone()).or_insert_with(||Arc::new(Entry {
                context:context.clone(),state:Mutex::new(State::Empty),
            })).clone();
            let mut state=entry.state.lock();
            let base=match &mut *state {
                State::Retired=>continue,
                State::Quarantined=>return Err(DataFlowError::Quarantined("IPC pool mapping".into())),
                State::Open {base,users}=>{
                    if !entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC mapping context".into()));}
                    *users=users.checked_add(1).ok_or_else(||DataFlowError::Exhausted("IPC mapping references".into()))?;*base
                }
                State::Empty=>{
                    let mut base=0;
                    let opened=(|| {let current=entry.context.enter()?;
                        check(unsafe {(entry.context.api.memory_import)(&mut base,handle,1)},"memory import")?;
                        // Publish ownership before checking context restore.
                        *state=State::Open {base,users:1};drop(current);
                        if !entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC import context restore".into()));}
                        Ok(())
                    })();
                    if let Err(error)=opened {
                        if matches!(*state,State::Open {..}) {*state=State::Quarantined;}
                        else {*state=State::Retired;self.entries.lock().remove(&key);}
                        return Err(error);
                    }
                    base
                }
            };
            drop(state);
            return Ok(Mapping {registry:self.clone(),entry,key,base,active:true});
        }
    }
}
impl Mapping {
    pub fn retain(&self)->Result<Self> {
        if !self.active {return Err(DataFlowError::Stale("closed IPC mapping".into()));}
        self.registry.acquire(self.entry.context.clone(),self.key.uuid,abi::IpcHandle {bytes:self.key.handle})
    }
    /// Last close completes before a replacement may import this same handle.
    pub fn release(&mut self)->Result<()> {
        if !self.active {return Ok(());}
        self.active=false;
        let mut state=self.entry.state.lock();
        let State::Open {base,users}=&mut *state else {return Err(DataFlowError::Quarantined("IPC mapping state".into()));};
        if *users>1 {*users-=1;return Ok(());}
        let closed=(|| {let current=self.entry.context.enter()?;
            check(unsafe {(self.entry.context.api.memory_close)(*base)},"memory close")?;
            drop(current);
            if !self.entry.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC close context restore".into()));}
            Ok(())
        })();
        if closed.is_err() {*state=State::Quarantined;return closed;}
        *state=State::Retired;
        // Lookup drops the index lock before taking entry.state. Existing
        // lookup holders see Retired and retry; no duplicate import window.
        self.registry.entries.lock().remove(&self.key);
        Ok(())
    }
    /// Unknown producer access retains one reference until process exit.
    /// Healthy grants to other slots can still complete independently.
    pub fn quarantine(&mut self) {self.active=false;}
}
impl Drop for Mapping {fn drop(&mut self) {let _=self.release();}}

#[cfg(test)]
#[path="ipc_mappings_tests.rs"]
mod tests;
