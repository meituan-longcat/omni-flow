//! Typed observers retained by the original worker guard, never a new MM scope.
use crate::{forward::Producer,client::error};
use omni_flow_data_flow_v2::{sdk::{RpcClient,frozen_child::{FrozenChildDescriptor,FrozenChildrenDescriptor},frozen_source::FrozenSource},types::DataFlowError};
use omni_native_runtime::io::StateMutex;
use omni_native_runtime::bindings::python::PythonBoundary;
use pyo3::{prelude::*,exceptions::PyRuntimeError};
use std::sync::Arc;
use serde_json::json;

#[pyfunction]
pub(crate) fn project_publication_group(py:Python<'_>,group_json:String,membership:Vec<u32>)->PyResult<String> {
    py.without_gil(|| {
        if group_json.len()>8*1024*1024 {return Err(pyo3::exceptions::PyValueError::new_err("publication group wire bound"));}
        let group:omni_flow_data_flow_v2::sdk::frozen_child::PublicationGroupDescriptor=serde_json::from_str(&group_json)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let projected=group.project_participants(&membership)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        serde_json::to_string(&projected).map_err(|error|PyRuntimeError::new_err(error.to_string()))
    })
}

/// Bounded immutable metadata only. Actual resource authorization remains in
/// the original MM writer/child attachment protocol.
#[pyfunction]
pub(crate) fn validate_publication_groups(py:Python<'_>,wire:String)->PyResult<String> {
    py.without_gil(|| {
        if wire.len()>8*1024*1024 {return Err(pyo3::exceptions::PyValueError::new_err("publication group wire bound"));}
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Declaration {
            fragments:Vec<(u32,Vec<omni_flow_data_flow_v2::sdk::frozen_child::PublicationGroupDescriptor>)>,
            participants:Vec<u32>,
        }
        let declaration:Declaration=serde_json::from_str(&wire)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let groups=omni_flow_data_flow_v2::sdk::frozen_child::PublicationGroupDescriptor::validate_collective(
            &declaration.fragments,&declaration.participants)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        serde_json::to_string(&groups).map_err(|error|PyRuntimeError::new_err(error.to_string()))
    })
}

#[pyfunction]
pub(crate) fn validate_publication_children(py:Python<'_>,group_json:String,children_json:String)->PyResult<()> {
    py.without_gil(|| {
        if group_json.len().saturating_add(children_json.len())>8*1024*1024 {
            return Err(pyo3::exceptions::PyValueError::new_err("publication children wire bound"));
        }
        let group:omni_flow_data_flow_v2::sdk::frozen_child::PublicationGroupDescriptor=serde_json::from_str(&group_json)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let children:FrozenChildrenDescriptor=serde_json::from_str(&children_json)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        children.validate_publication_group(&group)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))
    })
}

struct ChildState {attempted:bool,source:Option<Arc<FrozenSource>>,retained_prefix:Vec<Arc<FrozenSource>>,retired:bool,unconfirmed:Option<String>}
struct Inner {producer:Producer,descriptor:FrozenChildDescriptor,serving_request:u64,epoch:u64,state:StateMutex<ChildState>}
#[derive(Clone)]
#[pyclass(name="NativeFrozenChild")]
pub(crate) struct FrozenChild {inner:Arc<Inner>}
impl FrozenChild {
    pub(crate) fn new(producer:Producer,descriptor:FrozenChildDescriptor,serving_request:u64,epoch:u64)->Self {
        Self {inner:Arc::new(Inner {producer,descriptor,serving_request,epoch,state:StateMutex::new(ChildState {attempted:false,source:None,retained_prefix:Vec::new(),retired:false,unconfirmed:None})})}
    }
    pub(crate) async fn retain_prefix(&self,source:Arc<FrozenSource>)->PyResult<()> {
        let mut state=self.inner.state.lock_async().await;
        if state.attempted || state.retired {return Err(PyRuntimeError::new_err("prefix must join original child before export"));}
        state.retained_prefix.push(source);Ok(())
    }
    async fn freeze(&self)->PyResult<Vec<Arc<FrozenSource>>> {
        let child=&self.inner;let mut state=child.state.lock_async().await;
        if let Some(source)=&state.source {return Ok(state.retained_prefix.iter().cloned().chain([source.clone()]).collect());}
        if state.attempted || state.retired {return Err(PyRuntimeError::new_err("child source preparation failed or retired; drain original request"));}
        state.attempted=true;
        let result=match &child.producer {
            Producer::Kv(producer)=>producer.inner.prepare_frozen_source_completion_async(child.serving_request,child.epoch,false).await,
        };
        match result {
            Ok(source)=>{state.source=Some(source.clone());Ok(state.retained_prefix.iter().cloned().chain([source]).collect())},
            Err(failure)=> {
                // Completion is reported by the native preparation operation,
                // independently of its logical error or observation error code.
                if failure.physical_drained() {state.retired=true;}
                else {state.unconfirmed=Some(failure.error.to_string());}
                Err(error(failure.error))
            }
        }
    }
    pub(crate) async fn drain(&self,client:&RpcClient)->PyResult<()> {
        self.drain_owned(client).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) async fn drain_owned(&self,client:&RpcClient)->Result<(),crate::sequence_cleanup::Failure> {
        let mut state=self.inner.state.lock_async().await;
        let mut failures=Vec::new();
        let sources=state.retained_prefix.iter().chain(state.source.iter()).cloned().collect::<Vec<_>>();
        if let Err(error)=FrozenSource::drain_all_async(&sources).await {failures.push(error.into());}
        if state.source.is_none() && !state.retired {
            if let Some(error)=&state.unconfirmed {
                failures.push(DataFlowError::Quarantined(format!("child source drain unconfirmed: {error}")).into());
            } else {
                match self.inner.descriptor.drain_unexported(client).await {
                    Ok(())=>state.retired=true,
                    Err(error)=>failures.push(error.into()),
                }
            }
        }
        crate::sequence_cleanup::Failure::combine("frozen child drain failed",failures,false)
    }

}
#[pymethods]
impl FrozenChild {
    #[getter] fn descriptor_json(&self)->String {serde_json::to_string(&self.inner.descriptor).expect("native child descriptor")}
    fn submit_freeze_source(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let child=self.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            Ok(crate::frozen_source::FrozenSource {inner:child.freeze().await?})
        },|source,py|Ok(Py::new(py,source)?.into_any()),|error:PyErr|error)
    }
}
#[derive(Clone)]
#[pyclass(name="NativeFrozenChildren")]
pub(crate) struct FrozenChildren {pub(crate) children:Vec<FrozenChild>,pub(crate) client:Arc<RpcClient>}
impl FrozenChildren {
    /// Cancellation belongs to the original request. This joins children only;
    /// callers must signal request cancellation before draining unattached ranks.
    pub(crate) async fn drain(&self)->PyResult<()> {
        self.drain_owned().await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) async fn drain_owned(&self)->Result<(),crate::sequence_cleanup::Failure> {
        let mut failures=Vec::new();
        if let Some(limit)=std::num::NonZeroUsize::new(self.children.len()) {
            let drains=omni_native_runtime::task::collect_bounded(self.children.iter().cloned().map(|child| {
                let client=self.client.clone();
                async move {child.drain_owned(&client).await}
            }),limit).await;
            failures.extend(drains.into_iter().filter_map(Result::err));
        }
        crate::sequence_cleanup::Failure::combine("frozen children drain failed",failures,false)
    }
    pub(crate) async fn cancel_and_drain(&self)->PyResult<()> {
        let mut failures=Vec::new();
        if let Some(child)=self.children.first() {
            let d=&child.inner.descriptor;
            if let Err(failure)=self.client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request",
                "owner":d.owner,"request":d.request}})).await {
                failures.push(format!("child collection cancellation unconfirmed: {failure}"));
            }
        }
        // An uncertain cancellation acknowledgement is not evidence that the
        // original children stopped. Observe every fence before returning it.
        if let Err(failure)=self.drain().await {failures.push(failure.to_string());}
        if failures.is_empty(){Ok(())}else{Err(PyRuntimeError::new_err(failures.join("; ")))}
    }
}
#[pymethods]
impl FrozenChildren {
    #[getter] fn descriptor_json(&self)->String {
        serde_json::to_string(&FrozenChildrenDescriptor {children:self.children.iter().map(|c|c.inner.descriptor.clone()).collect()}).expect("native children descriptor")
    }
    fn submit_freeze_source(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let children=self.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let mut sources=Vec::new();
            for child in &children.children {match child.freeze().await {
                Ok(source)=>sources.extend(source),
                Err(failure)=> {
                    return match children.cancel_and_drain().await {
                        Ok(())=>Err(failure),Err(cleanup)=>Err(PyRuntimeError::new_err(format!("{failure}; child collection drain unconfirmed: {cleanup}")))
                    };
                }
            }}
            Ok(crate::frozen_source::FrozenSource {inner:sources})
        },|source,py|Ok(Py::new(py,source)?.into_any()),|error:PyErr|error)
    }
    #[pyo3(signature=(cancel_request=false))]
    fn submit_drain(&self,py:Python<'_>,cancel_request:bool)->PyResult<Py<PyAny>> {
        let children=self.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            if cancel_request {children.cancel_and_drain().await}else{children.drain().await}
        },|(),py|Ok(py.None()),|error:PyErr|error)
    }
}
