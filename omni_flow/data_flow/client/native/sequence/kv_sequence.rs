//! Opaque KV-only grants for diffusion/static prefixes. A string FenceRef
//! never authorizes publication: producer completion comes from native IPC.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::client::{Client,error};
use crate::allocation_result::{AllocationResult,allocation_result};
use omni_flow_data_flow_v2::{sdk::kv_sequence as sdk,types::DataFlowError};
use omni_flow_data_flow_v2::sdk::kv_receipt::publication_timing;
use pyo3::{prelude::*,exceptions::{PyValueError,PyRuntimeError}};
use std::{sync::Arc,time::Duration};

pub(crate) async fn finish_plan(inner:Arc<sdk::KvLease>)->omni_flow_data_flow_v2::types::Result<(Arc<sdk::KvLease>,AllocationResult)> {
    let result=if inner.is_opaque_allocation() {
        inner.pool_slots().map(crate::allocation_result::opaque_allocation_result)
    } else {inner.allocation_assignment().and_then(|slots|inner.allocation_slot_views().map(|views|allocation_result(slots,views)))};
    match result {
        Ok(result)=>Ok((inner,result)),
        // No Python handle has been returned yet. Drain the real allocation
        // ACK before returning a projection failure; request ownership remains
        // the final fallback if the release itself fails.
        Err(failure)=>{inner.close_async().await?;Err(failure)},
    }
}
#[pyclass(name="NativeKvLease")]
pub struct KvLease {pub(crate) inner:Arc<sdk::KvLease>}
#[derive(Clone)]
#[pyclass(name="NativeKvProducer")]
pub struct KvProducer {
    pub(crate) inner:sdk::KvProducer,
    // Immutable wire identity only; authorization and completion stay on inner.
    ticket:std::sync::OnceLock<String>,
}
impl KvProducer {
    pub(crate) fn new(inner:sdk::KvProducer)->Self {Self {inner,ticket:std::sync::OnceLock::new()}}
}
#[pyclass(name="NativeKvFuture")]
#[derive(Clone)]
pub struct KvFuture {pub(crate) native:omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt}
impl std::ops::Deref for KvFuture {
    type Target=omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt;
    fn deref(&self)->&Self::Target {&self.native}
}
#[pyclass(name="NativeKvInput")]
pub struct KvInput {pub(crate) inner:Arc<sdk::KvInput>}
#[pyclass(name="NativeKvStatic")]
pub struct KvStatic {pub(crate) inner:Arc<sdk::KvStatic>}
pub(crate) fn prepare_static(client:&Client,py:Python<'_>,config:&str,request:u64,intent:&str,page_size:usize,allow_prefix_miss:bool)->PyResult<KvStatic> {
    let config=serde_json::from_str(config).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let intent=serde_json::from_str(intent).map_err(|e|PyValueError::new_err(e.to_string()))?;
    py.without_gil(||sdk::KvStatic::prepare(client.inner.clone(),request,config,intent,page_size,allow_prefix_miss)).map(|inner|KvStatic {inner:Arc::new(inner)}).map_err(error)
}
#[pymethods]
impl KvStatic {
    #[pyo3(signature=(prefix_len,activation=None))]
    fn finish_alloc_plan(&self,py:Python<'_>,prefix_len:usize,activation:Option<(String,String)>)->PyResult<(KvLease,AllocationResult)> {
        py.without_gil(||omni_native_runtime::task::block_on(async {
            finish_plan(self.inner.finish_alloc_activated_async(prefix_len,activation).await?).await
        })).map(|(inner,result)|(KvLease {inner},result)).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,prefix_len,activation=None))]
    fn finish_alloc_plan_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,prefix_len:usize,activation:Option<(String,String)>)->PyResult<Py<PyAny>> {
        let input=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {finish_plan(input.finish_alloc_activated_async(prefix_len,activation).await?).await},
            |(inner,result),py|Ok((Py::new(py,KvLease {inner})?,result).into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }

    #[getter]
    pub(crate) fn snapshot<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyDict>> {
        use pyo3::types::{PyDict,PyTuple};
        let (pages,hit)=self.inner.snapshot();
        let result=PyDict::new(py);
        result.set_item("content_page_ids",PyTuple::new(py,pages.iter().copied())?)?;
        result.set_item("kv_hit_len",hit)?;
        Ok(result)
    }

    #[getter] fn summary_json(&self)->String {self.inner.summary().to_string()}
    #[pyo3(signature=(prefix_len,activation=None))]
    fn finish_alloc(&self,py:Python<'_>,prefix_len:usize,activation:Option<(String,String)>)->PyResult<KvLease> {
        py.without_gil(||omni_native_runtime::task::block_on(self.inner.finish_alloc_activated_async(prefix_len,activation))).map(|inner|KvLease {inner}).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,prefix_len,activation=None))]
    fn finish_alloc_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,prefix_len:usize,activation:Option<(String,String)>)->PyResult<Py<PyAny>> {
        let input=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {input.finish_alloc_activated_async(prefix_len,activation).await},
            |inner,py|Ok(Py::new(py,KvLease {inner})?.into_any()),error,||Ok(()))
    }

}

pub(crate) fn prepare_input(client:&Client,py:Python<'_>,config:&str,request:u64,input_ids:crate::value::IdentityRows,hash_ids:crate::value::IdentityRows,page_size:usize,budget:usize,kv_end_len:Option<usize>)->PyResult<KvInput> {
    let config=serde_json::from_str(config).map_err(|e|PyValueError::new_err(e.to_string()))?;
    py.without_gil(||sdk::KvInput::prepare(client.inner.clone(),request,config,input_ids,hash_ids,page_size,budget,kv_end_len)).map(|inner|KvInput {inner:Arc::new(inner)}).map_err(error)
}
#[pymethods]
impl KvInput {
    #[pyo3(signature=(prefix_len,total_len,activation=None))]
    fn finish_alloc_plan(&self,py:Python<'_>,prefix_len:usize,total_len:usize,activation:Option<(String,String)>)->PyResult<(KvLease,AllocationResult)> {
        py.without_gil(||omni_native_runtime::task::block_on(async {
            finish_plan(self.inner.finish_alloc_activated_async(prefix_len,total_len,activation).await?).await
        })).map(|(inner,result)|(KvLease {inner},result)).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,prefix_len,total_len,activation=None))]
    fn finish_alloc_plan_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,prefix_len:usize,total_len:usize,activation:Option<(String,String)>)->PyResult<Py<PyAny>> {
        let input=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {finish_plan(input.finish_alloc_activated_async(prefix_len,total_len,activation).await?).await},
            |(inner,result),py|Ok((Py::new(py,KvLease {inner})?,result).into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }

    /// Local DTO projection; no IO and no intermediate string/value encoding.
    #[getter]
    pub(crate) fn snapshot<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyDict>> {
        use pyo3::types::{PyDict,PyTuple};
        let (ids,hashes,pages,hit)=self.inner.snapshot();
        let result=PyDict::new(py);
        let ids_object=Py::new(py,crate::sequence::SequenceIds {values:ids.clone()})?;
        // Both fields retain their meaning; equal immutable values need only
        // one Python tuple. Different hash identities never share by accident.
        let hashes_object=if ids==hashes {ids_object.clone_ref(py)}
            else {Py::new(py,crate::sequence::SequenceIds {values:hashes.clone()})?};
        result.set_item("input_ids",ids_object)?;
        result.set_item("hash_ids",hashes_object)?;
        result.set_item("content_page_ids",PyTuple::new(py,pages.iter().copied())?)?;
        result.set_item("kv_hit_len",hit)?;
        result.set_item("total_len",ids.len())?;
        Ok(result)
    }

    #[getter] fn summary_json(&self)->String {self.inner.summary().to_string()}
    #[pyo3(signature=(prefix_len,total_len,activation=None))]
    fn finish_alloc(&self,py:Python<'_>,prefix_len:usize,total_len:usize,activation:Option<(String,String)>)->PyResult<KvLease> {
        py.without_gil(||omni_native_runtime::task::block_on(self.inner.finish_alloc_activated_async(prefix_len,total_len,activation))).map(|inner|KvLease {inner}).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,prefix_len,total_len,activation=None))]
    fn finish_alloc_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,prefix_len:usize,total_len:usize,activation:Option<(String,String)>)->PyResult<Py<PyAny>> {
        let input=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {input.finish_alloc_activated_async(prefix_len,total_len,activation).await},
            |inner,py|Ok(Py::new(py,KvLease {inner})?.into_any()),error,||Ok(()))
    }

}

pub(crate) fn prepare(client:&Client,py:Python<'_>,config:&str,request:u64,intent:&str,allow_prefix_miss:bool)->PyResult<KvLease> {
    let config=serde_json::from_str(config).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let intent=serde_json::from_str(intent).map_err(|e|PyValueError::new_err(e.to_string()))?;
    py.without_gil(||sdk::KvLease::prepare(client.inner.clone(),request,config,intent,allow_prefix_miss))
        .map(|inner|KvLease {inner}).map_err(error)
}
pub(crate) fn import_forward(client:&Client,authority:&str,stage:usize)->PyResult<KvLease> {
    let authority=serde_json::from_str(authority).map_err(|e|PyValueError::new_err(e.to_string()))?;
    sdk::KvLease::import_forward(client.inner.clone(),authority,stage).map(|inner|KvLease {inner}).map_err(error)
}
pub(crate) fn import_forward_for_pool(client:&Client,authority:&str,pool:&str)->PyResult<KvLease> {
    let authority=serde_json::from_str(authority).map_err(|e|PyValueError::new_err(e.to_string()))?;
    sdk::KvLease::import_forward_for_pool(client.inner.clone(),authority,pool).map(|inner|KvLease {inner}).map_err(error)
}
pub(crate) fn prepare_input_async(client:&Client,py:Python<'_>,config:String,request:u64,input_ids:crate::value::IdentityRows,hash_ids:crate::value::IdentityRows,page_size:usize,budget:usize,kv_end_len:Option<usize>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,serving_request:Option<u64>,serving_epoch:Option<u64>,require_complete:bool)->PyResult<Py<PyAny>> {
    let serving=match (serving_request,serving_epoch) {
        (None,None)=>None,(Some(request),Some(epoch))=>Some((request,epoch)),
        _=>return Err(PyValueError::new_err("serving request and epoch must be supplied together")),
    };
    let client=client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let config=serde_json::from_str(&config).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            sdk::KvInput::prepare_serving_with_policy_async(client,request,config,input_ids,hash_ids,page_size,budget,kv_end_len,serving,require_complete).await
        }, |inner,py|Ok(Py::new(py,KvInput {inner:Arc::new(inner)})?.into_any()),error,||Ok(()))
}
pub(crate) fn prepare_lease_async(
    client: &Client,
    py: Python<'_>,
    config: String,
    request: u64,
    input_ids: crate::value::IdentityRows,
    hash_ids: crate::value::IdentityRows,
    page_size: usize,
    budget: usize,
    kv_end_len: Option<usize>,
    event_loop: Py<PyAny>,
    port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    serving_request: Option<u64>,
    serving_epoch: Option<u64>,
    require_complete: bool,
) -> PyResult<Py<PyAny>> {
    let serving = match (serving_request, serving_epoch) {
        (None, None) => None,
        (Some(request), Some(epoch)) => Some((request, epoch)),
        _ => return Err(PyValueError::new_err("serving request and epoch must be supplied together")),
    };
    let client = client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(
        py,
        event_loop,
        port,
        async move {
            let config = serde_json::from_str(&config)
                .map_err(|error| DataFlowError::Invalid(error.to_string()))?;
            sdk::KvInput::prepare_lease_async(
                client,
                request,
                config,
                input_ids,
                hash_ids,
                page_size,
                budget,
                kv_end_len,
                serving,
                require_complete,
            )
            .await
        },
        |(lease, kv_hit_len, content_page_ids), py| {
            use pyo3::types::{PyDict, PyTuple};
            let snap = PyDict::new(py);
            snap.set_item("kv_hit_len", kv_hit_len)?;
            snap.set_item(
                "content_page_ids",
                PyTuple::new(py, content_page_ids.iter().copied())?,
            )?;
            let py_lease = Py::new(py, KvLease { inner: lease })?;
            Ok((py_lease, snap).into_pyobject(py)?.into_any().unbind())
        },
        error,
        || Ok(()),
    )
}
pub(crate) fn prepare_static_async(client:&Client,py:Python<'_>,config:String,request:u64,intent:String,page_size:usize,allow_prefix_miss:bool,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,serving_request:Option<u64>,serving_epoch:Option<u64>)->PyResult<Py<PyAny>> {
    let serving=match (serving_request,serving_epoch) {
        (None,None)=>None,(Some(request),Some(epoch))=>Some((request,epoch)),
        _=>return Err(PyValueError::new_err("serving request and epoch must be supplied together")),
    };
    let client=client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let config=serde_json::from_str(&config).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            let intent=serde_json::from_str(&intent).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            sdk::KvStatic::prepare_serving_async(client,request,config,intent,page_size,allow_prefix_miss,serving).await
        }, |inner,py|Ok(Py::new(py,KvStatic {inner:Arc::new(inner)})?.into_any()),error,||Ok(()))
}
pub(crate) fn prepare_async(client:&Client,py:Python<'_>,config:String,request:u64,intent:String,allow_prefix_miss:bool,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let client=client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let config=serde_json::from_str(&config).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            let intent=serde_json::from_str(&intent).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            sdk::KvLease::prepare_async(client,request,config,intent,allow_prefix_miss).await
        }, |inner,py|Ok(Py::new(py,KvLease {inner})?.into_any()),error,||Ok(()))
}

pub(crate) fn prepare_serving_async(client:&Client,py:Python<'_>,config:String,request:u64,intent:String,serving_request:u64,epoch:u64,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let client=client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let config=serde_json::from_str(&config).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
            let intent=serde_json::from_str(&intent).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
            sdk::KvLease::prepare_serving_async(client,request,config,intent,false,Some((serving_request,epoch))).await
        }, |inner,py|Ok(Py::new(py,KvLease {inner})?.into_any()),error,||Ok(()))
}

pub(crate) fn prepare_serving_components_async(client:&Client,py:Python<'_>,config:String,request:u64,intents:String,serving_request:u64,epoch:u64,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let client=client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let config=serde_json::from_str(&config).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
            let intents=serde_json::from_str(&intents).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
            sdk::KvLease::prepare_serving_components_async(client,request,config,intents,serving_request,epoch).await
        }, |inner,py|Ok(Py::new(py,KvLease {inner})?.into_any()),error,||Ok(()))
}

pub(crate) fn prepare_components_async(client:&Client,py:Python<'_>,config:String,request:u64,intents:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let client=client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let config=serde_json::from_str(&config).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            let intents=serde_json::from_str(&intents).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            sdk::KvLease::prepare_components_async(client,request,config,intents).await
        }, |inner,py|Ok(Py::new(py,KvLease {inner})?.into_any()),error,||Ok(()))
}

#[pymethods]
impl KvLease {
    fn local_binding_json(&self,pool:&str)->PyResult<String> {self.inner.local_binding(pool).map(|binding|binding.to_string()).map_err(error)}
    fn local_binding_for_pools(&self,py:Python<'_>,pools:Vec<String>)->PyResult<(u32,Vec<u32>)> {
        py.without_gil(||self.inner.local_binding_for_pools(&pools)).map_err(error)
    }
    #[getter] fn summary_json(&self)->PyResult<String> {self.inner.summary().map(|v|v.to_string()).map_err(error)}
    #[getter] fn rank_slots_json(&self)->PyResult<String> {self.inner.rank_slots().and_then(|slots|serde_json::to_string(&slots).map_err(Into::into)).map_err(error)}
    #[getter] fn pool_slots_json(&self)->PyResult<String> {self.inner.pool_slots().and_then(|slots|serde_json::to_string(&slots).map_err(Into::into)).map_err(error)}
    #[getter] fn request(&self)->u64 {self.inner.request}
    #[getter] fn closed(&self)->bool {self.inner.closed()}
    fn export_forward(&self)->PyResult<String> {serde_json::to_string(&self.inner.export_forward_view().map_err(error)?).map_err(|e|PyRuntimeError::new_err(e.to_string()))}
    fn begin_kv(&self,py:Python<'_>,slots:Vec<u32>)->PyResult<KvProducer> {
        py.without_gil(||self.inner.begin_kv(slots)).map(|inner|KvProducer::new(inner)).map_err(error)
    }
    fn begin_kv_for_pool(&self,py:Python<'_>,slots:Vec<u32>,pool:&str)->PyResult<KvProducer> {
        py.without_gil(||self.inner.begin_kv_for_pool(slots,pool)).map(|inner|KvProducer::new(inner)).map_err(error)
    }
    fn begin_kv_for_pools(&self,py:Python<'_>,slots:Vec<u32>,pools:Vec<String>)->PyResult<KvProducer> {
        py.without_gil(||self.inner.begin_kv_for_pools(slots,&pools)).map(|inner|KvProducer::new(inner)).map_err(error)
    }
    fn import_producer(&self,ticket_json:&str)->PyResult<KvProducer> {
        let ticket=serde_json::from_str(ticket_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        self.inner.import_producer(ticket).map(|inner|KvProducer::new(inner)).map_err(error)
    }
    fn publish(&self,producer:&KvProducer)->PyResult<KvFuture> {
        self.inner.check().map_err(error)?;
        if !producer.inner.lease.same_allocation(&self.inner) {return Err(PyValueError::new_err("producer belongs to another KV lease"));}
        Ok(KvFuture::new(self.inner.clone(),vec![producer.inner.operation],false))
    }
    pub(crate) fn publish_many(&self,py:Python<'_>,producers:Vec<PyRef<'_,KvProducer>>,slots:Vec<u32>,page_ids:Vec<u64>)->PyResult<KvFuture> {
        let producers=producers.iter().map(|producer|&producer.inner).collect::<Vec<_>>();
        let operations=py.without_gil(||sdk::seal_many(&self.inner,&producers,&slots,&page_ids)).map_err(error)?;
        Ok(KvFuture::from_publication(self.inner.clone(),operations,false))
    }
    pub(crate) fn publish_complete_queued(&self,producers:Vec<PyRef<'_,KvProducer>>,slots:Vec<u32>,page_ids:Vec<u64>)->PyResult<KvFuture> {
        let producers=producers.iter().map(|producer|producer.inner.clone()).collect();
        let timing=publication_timing(&self.inner,"publication_submit_to_receipt_for_allocation");
        let submission=self.inner.submit_publication(producers,slots,page_ids).map_err(error)?;
        Ok(KvFuture {native:omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::from_submission(self.inner.clone(),submission,timing)})
    }
    pub(crate) fn publish_token_queued(&self,producers:Vec<PyRef<'_,KvProducer>>,slots:Vec<u32>,page_ids:Vec<u64>)->PyResult<KvFuture> {
        let producers=producers.iter().map(|producer|producer.inner.clone()).collect();
        let timing=publication_timing(&self.inner,"publication_submit_to_receipt_for_allocation");
        let submission=self.inner.submit_token_publication(producers,slots,page_ids).map_err(error)?;
        Ok(KvFuture {native:omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::from_submission(self.inner.clone(),submission,timing)})
    }
    #[getter]
    fn forward_groups_json(&self)->PyResult<String> {self.inner.forward_groups().map(|value|value.to_string()).map_err(error)}
    fn publish_group_queued(&self,group_id:String,producers:Vec<PyRef<'_,KvProducer>>,slots:Vec<u32>,page_ids:Vec<u64>)->PyResult<KvFuture> {
        let producers=producers.iter().map(|producer|producer.inner.clone()).collect();
        let timing=publication_timing(&self.inner,"publication_submit_to_receipt_for_allocation");
        let submission=self.inner.submit_group_publication(group_id,producers,slots,page_ids).map_err(error)?;
        Ok(KvFuture {native:omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::from_submission(self.inner.clone(),submission,timing)})
    }
    fn publish_complete(&self,py:Python<'_>,producers:Vec<PyRef<'_,KvProducer>>,slots:Vec<u32>,page_ids:Vec<u64>)->PyResult<KvFuture> {
        let producers=producers.iter().map(|producer|&producer.inner).collect::<Vec<_>>();
        let operations=py.without_gil(||sdk::seal_many_complete(&self.inner,&producers,&slots,&page_ids)).map_err(error)?;
        Ok(KvFuture::from_publication(self.inner.clone(),operations,false))
    }
    fn close(&self,py:Python<'_>)->PyResult<String> {
        py.without_gil(||self.inner.close()).map(crate::sequence_common::lease_close_json).map_err(error)
    }
fn declare_publication_expected_async(&self,py:Python<'_>,name:String,session:String,start:usize,end:usize,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let lease=self.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {lease.declare_publication_expected_async(&name,Some(&session),start,end).await},|(),py|Ok(py.None()),error,||Ok(()))
}
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let lease=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {if lease.defers_branch_release() {Ok(crate::sequence_common::lease_close_json(false))}else{lease.close_async().await.map(crate::sequence_common::lease_close_json)}},
            |value,py|Ok(pyo3::types::PyString::new(py,&value).into_any().unbind()),error,||Ok(()))
    }
}
#[pymethods]
impl KvProducer {
    fn prepare_frozen_source_async(&self,py:Python<'_>,serving_request:u64,epoch:u64,allow_device:bool,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let producer=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {producer.prepare_frozen_source_async(serving_request,epoch,allow_device).await},
            |inner,py|Ok(Py::new(py,crate::frozen_source::FrozenSource::new(inner))?.into_any()),error,||Ok(()))
    }
    #[getter] fn operation(&self)->u64 {self.inner.operation}
    #[getter] fn canonical_slots(&self)->PyResult<Vec<u32>> {self.inner.canonical_slots().map_err(error)}
    #[getter] fn component_indices(&self)->Vec<usize> {self.inner.component_indices().to_vec()}
    #[getter] fn ticket_json(&self)->&str {self.ticket.get_or_init(||serde_json::to_string(&self.inner.ticket()).unwrap())}
    #[getter] fn capabilities(&self)->crate::grant::NativeCapabilities {crate::grant::NativeCapabilities {values:self.inner.capabilities.clone()}}
    #[getter] fn capabilities_json(&self)->String {serde_json::to_string(&self.inner.capabilities).unwrap()}
    fn seal(&self,py:Python<'_>,slots:Vec<u32>,page_ids:Vec<u64>)->PyResult<()> {
        py.without_gil(||self.inner.seal(&slots,&page_ids)).map_err(error)
    }
    fn finish_private(&self,py:Python<'_>)->PyResult<KvFuture> {
        py.without_gil(||self.inner.finish_private()).map_err(error)?;
        Ok(KvFuture::new(self.inner.lease.clone(),vec![self.inner.operation],true))
    }
    fn cancel_and_drain_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let producer=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {producer.cancel_and_drain().await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn finish_private_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let producer=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {producer.finish_private_async().await?;
                Ok::<_,DataFlowError>(KvFuture::new(producer.lease.clone(),vec![producer.operation],true))},
            |value,py|Ok(Py::new(py,value)?.into_any()),error,||Ok(()))
    }

}
impl KvFuture {
    pub(crate) fn new(lease:Arc<sdk::KvLease>,operations:Vec<u64>,retire_private:bool)->Self {
        Self {native:omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::new(lease,operations,retire_private)}
    }
    pub(crate) fn from_publication(lease:Arc<sdk::KvLease>,operations:sdk::KvPublication,retire_private:bool)->Self {
        Self {native:omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::from_publication(lease,operations,retire_private)}
    }
    async fn wait_result(self,duration:Option<Duration>)->PyResult<String> {
        let result=crate::sequence_common::observe_with_timeout(
            async move {self.observe(true).await},
            duration,
            "KV observation timeout; request remains owned",
            |e|crate::client::error_ref(&e),
        ).await?;
        result.map(|value|value.to_string()).ok_or_else(||PyRuntimeError::new_err("missing KV result"))
    }
}
#[pymethods]
impl KvFuture {
    fn done(&self,py:Python<'_>)->PyResult<bool> {
        py.without_gil(||omni_native_runtime::task::block_on(self.observe(false))).map(|value|value.is_some()).map_err(|e|crate::client::error_ref(&e))
    }
    /// Submission barrier only: never waits for a producer's physical fence.
    #[pyo3(signature=(timeout=None))]
    fn wait_submitted(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<()> {
        let duration=crate::sequence_common::parse_observation_timeout(timeout)?;
        let observer=self.clone();
        py.without_gil(||omni_native_runtime::task::block_on(async move {
            crate::sequence_common::observe_with_timeout(
                async move {observer.submitted(true).await},
                duration,
                "publication submission pending",
                |e|crate::client::error_ref(&e),
            ).await?;
            Ok(())
        }))
    }
    #[pyo3(signature=(timeout=None))]
    fn result(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<String> {
        let duration=crate::sequence_common::parse_observation_timeout(timeout)?;
        let observer=self.clone();
        py.without_gil(||omni_native_runtime::task::block_on(observer.wait_result(duration)))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn result_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        let duration=crate::sequence_common::parse_observation_timeout(timeout)?;
        let observer=self.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            observer.wait_result(duration),|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
}
