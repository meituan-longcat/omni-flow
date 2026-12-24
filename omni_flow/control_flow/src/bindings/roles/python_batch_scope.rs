//! Weak close participation in the ORIGINAL batch/active-emitter authority.
//! The shared callback-scope ABI carries metadata only, never another activity
//! registry, close receipt, callback host or batch resource owner.
use super::*;
use std::sync::Weak;

#[derive(Clone)]
pub(crate) struct BatchCloseGuard(Weak<Boundary>);
impl BatchCloseGuard {
    pub(super) fn new(owner:&Arc<Boundary>)->Self {Self(Arc::downgrade(owner))}
    pub(crate) fn ensure_external_close(&self,py:Python<'_>)->PyResult<()> {
        match self.0.upgrade() {
            Some(owner)=>omni_native_runtime::bindings::callback_scope::ensure_external(py,&owner),
            None=>Ok(()),
        }
    }
}

#[derive(Clone)]
pub(super) struct BatchCallbackScope {owner:Arc<Boundary>,stage:Arc<u64>}
impl BatchCallbackScope {
    pub(super) fn new(owner:Arc<Boundary>,stage:Arc<u64>)->Self {Self {owner,stage}}
    pub(super) fn call<T>(&self,py:Python<'_>,body:impl FnOnce()->PyResult<T>)->PyResult<T> {
        omni_native_runtime::bindings::callback_scope::with_close_callback(
            py,&self.owner,&self.stage,
            |owner,stage|owner.active_emitters.lock().unwrap().contains_key(stage),body)
    }
}
