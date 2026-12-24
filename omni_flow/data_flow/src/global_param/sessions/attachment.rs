//! Opaque derived data for the current state or a live operation read view.
//! Specialized adapters own its schema; generic sessions own CAS and lifetime.
use super::*;
use std::any::Any;

pub(crate) struct Attachment {
    value:Box<dyn Any+Send+Sync>,
    pub(super) charge:capacity::Charge,
}
impl Attachment {
    pub(crate) fn new<T:Any+Send+Sync>(value:T,charge:capacity::Charge)->Arc<Self> {
        Arc::new(Self {value:Box::new(value),charge})
    }
    pub(crate) fn get<T:Any>(&self)->Result<&T> {
        self.value.downcast_ref().ok_or_else(||DataFlowError::Invalid("session projection schema".into()))
    }
}
