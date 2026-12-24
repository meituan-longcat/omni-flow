//! Process-local request state. No disk log, replay, or restart recovery.
//! Daemon routing and dead-MM Redis cleanup are separate integration gates.
#[path="../common/identity.rs"] mod identity;
pub use identity::{OwnerToken,ManagementMember};

// Admission flag borrowed from the canonical scheduler request record.
// No progress, resource inventory, retry history or second request registry.
use crate::types::{DataFlowError, Result};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

/// Frozen deployment admission. Explicit backing retirement closes this fence;
/// individual request cancellation and compute-owner exit never change it.
pub struct AdmissionFence {pub id:String,offline:AtomicBool}
impl AdmissionFence {
    pub fn new(id:String)->Self {Self {id,offline:AtomicBool::new(false)}}
    pub fn close(&self) {self.offline.store(true,Ordering::Release);}
    pub fn offline(&self)->bool {self.offline.load(Ordering::Acquire)}
}

pub struct RequestScope {
    // Cache IO follows its initiator only during setup. After handoff the
    // original native consumer set owns cancellation, while deployment
    // admission continues to fence the whole group.
    setup_parent:std::sync::OnceLock<std::sync::Weak<RequestScope>>,setup_detached:AtomicBool,
    admission:std::sync::OnceLock<Arc<AdmissionFence>>,
    owner: OwnerToken, request: u64,session:std::sync::OnceLock<Arc<String>>,
    allocation_wait:std::sync::OnceLock<[std::time::Duration;2]>, allocation_admitted:AtomicBool,
    owner_closed: Arc<AtomicBool>, cancelled: AtomicBool, released: AtomicBool,
    retained_guards: parking_lot::Mutex<Vec<Box<dyn std::any::Any + Send + Sync>>>,
}
impl RequestScope {
    pub(crate) fn new(owner: OwnerToken, request: u64, owner_closed: Arc<AtomicBool>) -> Self {
        Self {setup_parent:std::sync::OnceLock::new(),setup_detached:AtomicBool::new(true),admission:std::sync::OnceLock::new(),allocation_admitted:AtomicBool::new(false),allocation_wait:std::sync::OnceLock::new(),owner,request,session:std::sync::OnceLock::new(),owner_closed,cancelled:AtomicBool::new(false),released:AtomicBool::new(false),retained_guards:parking_lot::Mutex::new(Vec::new())}
    }
    pub(crate) fn retain_guard(&self, guard: impl std::any::Any + Send + Sync + 'static) {
        if !self.released.load(Ordering::Acquire) {
            self.retained_guards.lock().push(Box::new(guard));
        }
    }
    /// Drop any retained guards of concrete type `T` for which `release` returns
    /// true (dropping removed values outside the scope lock).
    pub(crate) fn release_retained_guards<T: 'static>(&self, mut release: impl FnMut(&mut T) -> bool) {
        let mut dropped: Vec<Box<dyn std::any::Any + Send + Sync>> = Vec::new();
        {
            let mut guards = self.retained_guards.lock();
            let mut idx = 0;
            while idx < guards.len() {
                let should_remove = guards[idx]
                    .downcast_mut::<T>()
                    .is_some_and(|item| release(item));
                if should_remove {
                    dropped.push(guards.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
        }
        drop(dropped);
    }
    pub(crate) fn cache_fill(parent:&Arc<Self>)->Result<Arc<Self>> {
        parent.check()?;
        let scope=Arc::new(Self::new(parent.owner(),parent.request(),Arc::new(AtomicBool::new(false))));
        scope.inherit_allocation_wait(parent);
        let _=scope.setup_parent.set(Arc::downgrade(parent));
        scope.setup_detached.store(false,Ordering::Release);
        Ok(scope)
    }
    pub(crate) fn detach_initiator(&self) {self.setup_detached.store(true,Ordering::Release);}
    pub(crate) fn set_allocation_wait(&self,waits:[u64;2])->Result<()> {
        if waits.iter().any(|value|*value>86_400_000) {
            return Err(DataFlowError::Invalid("allocation wait must be within 0..86400000 ms".into()));
        }
        let waits=waits.map(std::time::Duration::from_millis);
        if *self.allocation_wait.get_or_init(||waits)!=waits {
            return Err(DataFlowError::Invalid("request allocation wait policy changed".into()));
        }
        Ok(())
    }
    pub(crate) fn inherit_allocation_wait(&self,parent:&Self) {
        if let Some(fence)=parent.admission.get() {let _=self.admission.set(fence.clone());}
        if let Some(waits)=parent.allocation_wait.get() {let _=self.allocation_wait.set(*waits);}
    }
    pub(crate) fn allocation_wait(&self)->Option<std::time::Duration> {
        self.allocation_wait.get().map(|waits|waits[usize::from(self.allocation_admitted())])
    }
    pub(crate) fn allocation_admitted(&self)->bool {self.allocation_admitted.load(Ordering::Acquire)}
    pub(crate) fn mark_allocation_admitted(&self) {self.allocation_admitted.store(true,Ordering::Release);}
    pub fn owner(&self) -> OwnerToken { self.owner }
    pub fn request(&self) -> u64 { self.request }
    pub fn session_id(&self)->Option<&str> {self.session.get().map(|key|key.as_str())}
    pub(crate) fn session_key(&self)->Option<&Arc<String>> {self.session.get()}
    pub(crate) fn bind_session(&self,session:&str)->Result<()> {
        if session.is_empty() || session.len()>4096 {return Err(DataFlowError::Invalid("request session identity".into()));}
        self.check()?;
        let bound=self.session.get_or_init(||Arc::new(session.to_owned()));
        if bound.as_str()!=session {return Err(DataFlowError::Stale("request belongs to another session".into()));}
        Ok(())
    }
    pub fn bind_admission(&self,fence:Arc<AdmissionFence>)->Result<()> {
        let current=self.admission.get_or_init(||fence.clone());
        if !Arc::ptr_eq(current,&fence) {return Err(DataFlowError::Invalid("request crosses deployment lifetimes".into()));}
        self.check()
    }
    pub(crate) fn inherit_admission(&self,parent:&Self)->Result<()> {
        if let Some(fence)=parent.admission.get() {self.bind_admission(fence.clone())?;}
        parent.check()?;self.check()
    }
    pub(crate) fn admission_id(&self)->Option<&str> {self.admission.get().map(|fence|fence.id.as_str())}
    pub fn check(&self) -> Result<()> {
        if self.admission.get().is_some_and(|fence|fence.offline()) {return Err(DataFlowError::Cancelled);}
        if !self.setup_detached.load(Ordering::Acquire) {
            self.setup_parent.get().and_then(std::sync::Weak::upgrade)
                .ok_or_else(||DataFlowError::Stale("cache fill initiator disappeared during setup".into()))?.check()?;
        }
        if self.owner_closed.load(Ordering::Acquire) { return Err(DataFlowError::Stale("request owner closed".into())); }
        if self.cancelled.load(Ordering::Acquire) { return Err(DataFlowError::Cancelled); }
        Ok(())
    }
    pub(crate) fn cancel(&self) { self.cancelled.store(true,Ordering::Release); }
    /// Cancellation fences new work; only scheduler drain ends ownership.
    pub(crate) fn released(&self)->bool {self.released.load(Ordering::Acquire)}
    pub(crate) fn release(&self) {
        self.released.store(true,Ordering::Release);
        let dropped = std::mem::take(&mut *self.retained_guards.lock());
        drop(dropped);
    }
}


#[cfg(test)]
mod deployment_tests {
    use super::*;
    fn scope(id:u64)->RequestScope {
        RequestScope::new(OwnerToken {epoch:1,id:1},id,Arc::new(AtomicBool::new(false)))
    }
    #[test]
    fn deployment_closure_fences_inherited_requests_without_releasing_io_ownership() {
        let fence=Arc::new(AdmissionFence::new("deployment".into()));
        let parent=scope(1);parent.bind_admission(fence.clone()).unwrap();
        let child=scope(2);child.inherit_allocation_wait(&parent);
        let sibling=scope(3);sibling.inherit_admission(&parent).unwrap();
        child.cancel();
        assert!(!fence.offline());assert!(parent.check().is_ok());assert!(sibling.check().is_ok());
        assert!(parent.bind_admission(Arc::new(AdmissionFence::new("deployment".into()))).is_err());
        fence.close();
        for request in [&parent,&child,&sibling] {
            assert!(matches!(request.check(),Err(DataFlowError::Cancelled)));
            assert!(!request.released(),"closing admission must not release physical ownership");
        }
        assert!(scope(4).inherit_admission(&parent).is_err());
    }
    #[test]
    fn cache_fill_handoff_detaches_only_initiator_cancellation_not_deployment() {
        let parent=Arc::new(scope(1));let fence=Arc::new(AdmissionFence::new("group".into()));
        parent.bind_admission(fence.clone()).unwrap();
        let setting_up=RequestScope::cache_fill(&parent).unwrap();
        let shared=RequestScope::cache_fill(&parent).unwrap();shared.detach_initiator();
        parent.cancel();assert!(setting_up.check().is_err());assert!(shared.check().is_ok());
        assert!(RequestScope::cache_fill(&parent).is_err());
        fence.close();assert!(shared.check().is_err());
        let another=Arc::new(scope(2));let dropped=RequestScope::cache_fill(&another).unwrap();
        drop(another);assert!(dropped.check().is_err());
    }

}
