//! Composite shutdown of the original manager's resource and model owners.
//! The retained plan survives observer loss and failed physical joins. It does
//! not unregister global data or turn an uncertain close into successful IO.
use super::*;
use crate::{model::{ModelPools,ModelTensor},tensor::MappedPool};
use pyo3::types::PyDict;
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct ManagerClose {plan:Option<Plan>,done:bool}
#[derive(Clone)]
pub(crate) struct Plan {
    models:Vec<(ModelPools,Vec<MappedPool>)>,
    capacity_request:u64,
    streams:BTreeMap<u32,u64>,
}
impl Plan {
    pub(crate) fn capture(owner:&NativeResources,models:&Bound<'_,PyDict>,tensors:&Bound<'_,PyDict>,capacity_request:u64,streams_json:&str)->PyResult<Self> {
        let streams=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(format!("invalid shutdown streams: {e}")))?;
        let mut captured=Vec::with_capacity(models.len());
        for (name,value) in models.iter() {
            let model=value.extract::<PyRef<'_,ModelPools>>()?;
            if !model.owns_client(&owner.client) {return Err(PyValueError::new_err("shutdown model belongs to another native client"));}
            let mut mappings=Vec::new();
            if let Some(values)=tensors.get_item(&name)? {
                for value in values.try_iter()? {
                    let value=value?;
                    let mapping=value.extract::<PyRef<'_,ModelTensor>>()?.mapping_owned();
                    if !mapping.owns_client(&owner.client) {return Err(PyValueError::new_err("shutdown tensor belongs to another native client"));}
                    mappings.push(mapping);
                }
            }
            captured.push((model.clone(),mappings));
        }
        for (name,_) in tensors.iter() {
            if !models.contains(&name)? {return Err(PyValueError::new_err("shutdown tensor lacks its original model owner"));}
        }
        Ok(Self {models:captured,capacity_request,streams})
    }
}
impl NativeResources {
    pub(crate) async fn close_manager_owned(&self,plan:Plan)->Result<()> {
        let mut state=self.manager_close.lock_async().await;
        if !state.done {self.ensure_retained_drained()?;}
        if let Some(original)=state.plan.as_ref() {
            if original.capacity_request!=plan.capacity_request {return Err(invalid("manager shutdown capacity owner changed"));}
        } else {state.plan=Some(plan);}
        if state.done {return Ok(());}
        let plan=state.plan.as_ref().expect("original shutdown plan retained");
        self.close_owned(plan.streams.iter().map(|(k,v)|(*k,*v)).collect()).await?;
        for (model,mappings) in &plan.models {
            for mapping in mappings {mapping.close_native(true).await?;}
            model.close_scope_owned(plan.streams.clone()).await?;
            for mapping in mappings {mapping.close_native(false).await?;}
        }
        self.client.release_request_and_wait_async(plan.capacity_request).await?;
        self.client.close();
        state.done=true;
        Ok(())
    }
}
