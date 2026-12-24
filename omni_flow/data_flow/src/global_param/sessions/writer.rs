//! A request-owned capability, not a second session catalog or version counter.
//! The session retains only a Weak reference; request/job ownership fences reuse.
use super::*;
use std::sync::atomic::AtomicBool;

pub(crate) struct SessionWriter {
    session:SessionToken,
    scope:Arc<RequestScope>,
    finalized:AtomicBool,
    failed:AtomicBool,
}
impl SessionWriter {pub(crate) fn poison(&self) {self.failed.store(true,Ordering::Release);}}

pub(crate) enum CommitVersion<'a> {
    Exact(u64),
    Writer {writer:&'a Arc<SessionWriter>,finalizing:bool},
}
impl CommitVersion<'_> {
    pub(super) fn check(&self,state:&Session,session:SessionToken,scope:Option<&RequestScope>)->Result<()> {
        if state.closed {return Err(DataFlowError::Stale("closed session".into()));}
        let active=state.writer.upgrade();
        match self {
            Self::Exact(expected)=> {
                if active.is_some() {return Err(DataFlowError::Busy("session has a request writer".into()));}
                if *expected!=state.state.number {return Err(DataFlowError::Stale("session version".into()));}
            }
            Self::Writer {writer,..}=> {
                writer.scope.check()?;
                if writer.session!=session || !scope.is_some_and(|s|std::ptr::eq(s,&*writer.scope))
                    || !active.as_ref().is_some_and(|w|Arc::ptr_eq(w,writer)) {
                    return Err(DataFlowError::Stale("session writer generation".into()));
                }
                if writer.finalized.load(Ordering::Acquire) {return Err(DataFlowError::Stale("finalized session writer".into()));}
                if writer.failed.load(Ordering::Acquire) {return Err(DataFlowError::Stale("failed session writer".into()));}
            }
        }
        Ok(())
    }
    pub(super) fn committed(&self) {
        if let Self::Writer {writer,finalizing:true}=self {writer.finalized.store(true,Ordering::Release);}
    }
}
impl SessionStore {
    pub(crate) fn claim_writer(&self,scope:Arc<RequestScope>,token:SessionToken)->Result<Arc<SessionWriter>> {
        self.check_scope(&scope)?;
        let session=self.session(token)?;let mut state=session.lock();
        if state.closed {return Err(DataFlowError::Stale("closed writer session".into()));}
        if let Some(writer)=state.writer.upgrade() {
            if !Arc::ptr_eq(&scope,&writer.scope) {return Err(DataFlowError::Busy("another request owns session writer".into()));}
            return Ok(writer);
        }
        let writer=Arc::new(SessionWriter {session:token,scope,finalized:AtomicBool::new(false),failed:AtomicBool::new(false)});
        // Fence an explicit CAS that started before even an empty writer claim
        // and resumes after that claim was released without changing the version.
        state.writer_epoch=state.writer_epoch.checked_add(1).ok_or_else(||DataFlowError::Exhausted("session writer epoch".into()))?;
        state.writer=Arc::downgrade(&writer);Ok(writer)
    }
}
