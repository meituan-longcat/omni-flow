//! Original MM grants and retained claims for one numerical region.
//! Preparation awaits the shared native grant importer before numerical use;
//! this index adds no lease authority or completion fence.
use crate::{client::Client, grant::NativeGrant, retained_forward::PreparedTensorAccess};
use pyo3::{prelude::*, exceptions::PyValueError, types::{PyDict,PyList,PyTuple}};
use std::collections::{BTreeMap,HashSet};

pub(crate) struct TensorEntry {
    pub grant: NativeGrant,
    pub claim: Option<PreparedTensorAccess>,
}
#[pyclass]
#[derive(Default)]
pub struct NativeTensorIndex {
    pub(crate) entries: BTreeMap<String, TensorEntry>,
    pub(crate) submitted: bool,
    pub(crate) preparing: bool,
}
impl NativeTensorIndex {
    fn key(capability: &str) -> PyResult<String> {
        let cap: omni_flow_data_flow_v2::service::protocol::ProducerAttach =
            serde_json::from_str(capability).map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&cap).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    pub(crate) fn active(&self) -> PyResult<()> {
        if self.submitted { return Err(PyValueError::new_err("tensor index has submitted completion")); }
        if self.preparing { return Err(PyValueError::new_err("tensor index is still preparing IO grants")); }
        Ok(())
    }
    pub(crate) fn seal(&self) {
        for entry in self.entries.values() {
            if let Some(claim) = &entry.claim { claim.seal_endpoint_failure(); }
        }
    }
}
struct Preparation(Py<NativeTensorIndex>);
impl Drop for Preparation {
    fn drop(&mut self) {
        omni_native_runtime::bindings::python::with_python(|py| {
            self.0.borrow_mut(py).preparing=false;
        });
    }
}
impl Drop for NativeTensorIndex {
    fn drop(&mut self) {
        // GC is not proof of physical completion. Retained originals must stay
        // sealed if their numerical region never submitted its completion.
        self.seal();
    }
}
#[pymethods]
impl NativeTensorIndex {
    #[new]
    fn new() -> Self { Self::default() }
    fn prepare_async(slf:Py<Self>,py:Python<'_>,client:&Client,values:Py<PyAny>,consumer_index:i64,
        prepared_only:bool,ordinal:u32,host:bool,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        client.inner.owner().map_err(crate::client::error)?;
        let mut seen=HashSet::new();let mut capabilities=HashSet::new();let mut pending=vec![values];let mut plan=Vec::new();
        {
            let index=slf.borrow(py);index.active()?;
            while let Some(value)=pending.pop() {
                if !seen.insert(value.as_ptr() as usize) {continue;}
                let value=value.bind(py);
                if let Ok(mapping)=value.downcast::<PyDict>() {
                    if let Some(items)=mapping.get_item("__native_consumers__")? {
                        if consumer_index<0 || consumer_index as usize>=items.len()? {
                            return Err(PyValueError::new_err("native consumer index outside collective topology"));
                        }
                        pending.push(items.get_item(consumer_index)?.unbind());
                    }else if let Some(descriptor)=mapping.get_item("native_tmp")? {
                        let descriptor=descriptor.downcast::<PyDict>()?;
                        let prepared=descriptor.get_item("prepared")?.map(|v|v.is_truthy()).transpose()?.unwrap_or(false);
                        if prepared_only && !prepared {return Err(PyValueError::new_err("this endpoint requires request-prepared tensor grants"));}
                        let capability=descriptor.get_item("capability")?.ok_or_else(||PyValueError::new_err("tensor capability absent"))?;
                        let attach:omni_flow_data_flow_v2::service::protocol::ProducerAttach=
                            serde_json::from_value(crate::value::capture(&capability)?).map_err(|e|PyValueError::new_err(e.to_string()))?;
                        let key=serde_json::to_string(&attach).map_err(|e|PyValueError::new_err(e.to_string()))?;
                        if prepared || index.entries.contains_key(&key) || !capabilities.insert(key.clone()) {continue;}
                        if attach.request==0 || attach.operation==0 {return Err(PyValueError::new_err("request/operation must be nonzero"));}
                        let read_only=descriptor.get_item("read_only")?.ok_or_else(||PyValueError::new_err("tensor read_only absent"))?.extract::<bool>()?;
                        plan.push((key,attach,read_only));
                    }else{
                        pending.extend(mapping.values().iter().rev().map(Bound::unbind));
                    }
                }else if let Ok(values)=value.downcast::<PyList>() {
                    pending.extend(values.iter().rev().map(Bound::unbind));
                }else if let Ok(values)=value.downcast::<PyTuple>() {
                    pending.extend(values.iter().rev().map(Bound::unbind));
                }
            }
        }
        slf.borrow_mut(py).preparing=true;
        let guard=Preparation(slf);let completions=client.completions.clone();let client=client.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                for (key,attach,read_only) in plan {
                    let backend=crate::grant::attach_backend_with_client_async(&client,&attach,ordinal,host,read_only)
                        .await.map_err(crate::client::error)?;
                    let grant=crate::grant::from_backend_owned(client.clone(),completions.clone(),backend,ordinal,host,read_only);
                    omni_native_runtime::bindings::python::with_python(|py| {
                        guard.0.borrow_mut(py).entries.insert(key,TensorEntry {grant,claim:None});
                    });
                }
                drop(guard);
                Ok::<_,PyErr>(())
            },|_,py|Ok(py.None()),|error|error,||Ok(()))
    }
    fn __len__(&self) -> usize { self.entries.len() }
    fn contains(&self, capability: &str) -> PyResult<bool> {
        Ok(self.entries.contains_key(&Self::key(capability)?))
    }
    fn insert(&mut self, capability: &str, grant: NativeGrant) -> PyResult<()> {
        self.active()?;
        let key = Self::key(capability)?;
        if self.entries.contains_key(&key) {
            return Err(PyValueError::new_err("tensor capability is already indexed"));
        }
        self.entries.insert(key, TensorEntry { grant, claim: None });
        Ok(())
    }
    fn resolve(&mut self, py: Python<'_>, client: &Client, capability: &str,
        prepared: bool, ordinal: u32, host: bool, stream: u64, read_only: bool) -> PyResult<NativeGrant> {
        self.active()?;
        let key = Self::key(capability)?;
        if let Some(entry) = self.entries.get(&key) { return Ok(entry.grant.clone()); }
        if !prepared {
            return Err(PyValueError::new_err("tensor grant must be prepared asynchronously before numerical execution"));
        }
        // Claim is local registry access. The native implementation rejects
        // missing imports and retains the original MM workspace exclusion.
        let claim = client.claim_workspace_grant_impl(py, capability, ordinal, host, stream, read_only)?;
        let grant = claim.grant()?;
        self.entries.insert(key, TensorEntry { grant: grant.clone(), claim: Some(claim) });
        Ok(grant)
    }
    fn compute_payload(&self, py: Python<'_>, capability: &str) -> PyResult<Py<PyAny>> {
        self.active()?;
        self.entries.get(&Self::key(capability)?)
            .and_then(|entry| entry.claim.as_ref())
            .ok_or_else(|| PyValueError::new_err("tensor has no active prepared claim"))?
            .compute_payload(py)
    }
    #[getter]
    fn claim_count(&self) -> usize {
        self.entries.values().filter(|entry| entry.claim.is_some()).count()
    }
    #[getter]
    fn live_views(&self) -> bool {
        self.entries.values().any(|entry| entry.grant.endpoint_live_views() != 0)
    }
    #[getter]
    fn grants(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        // Diagnostic snapshot, never used for ownership or completion.
        let result = PyDict::new(py);
        for (key, entry) in &self.entries { result.set_item(key, entry.grant.clone())?; }
        Ok(result.unbind())
    }
}
