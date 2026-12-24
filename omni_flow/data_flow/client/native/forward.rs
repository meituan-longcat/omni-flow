//! Bounded producer/attach pipeline. No Python callbacks, extra executor or
//! lifecycle authority: results retain every original producer and grant owner.
use crate::{client::{Client,error},grant,kv_sequence};
use omni_flow_data_flow_v2::{sdk::kv_sequence::{KvLease,ForwardPurpose},service::protocol::ProducerAttach};
use omni_native_runtime::{io::Semaphore, task::{block_on,collect_bounded}};
use omni_native_runtime::bindings::{python::PythonBoundary as _};
use pyo3::{prelude::*,exceptions::PyValueError};
use serde_json::Value;
use std::{num::NonZeroUsize,sync::Arc};
use omni_flow_data_flow_v2::types::{DataFlowError,Result as NativeResult};
use crate::sequence_cleanup::Failure;
// Share a bounded budget across producer creation and every component attach.
// Multi-component layouts need enough independent handshakes in flight to hide
// IPC latency; the outer and inner collectors must not multiply this budget.
const IO_LIMIT:usize=8;
fn limit()->NonZeroUsize {NonZeroUsize::new(IO_LIMIT).unwrap()}

pub(crate) enum Lease {Kv(Arc<KvLease>)}
#[derive(Clone)]
pub(crate) enum Producer {Kv(kv_sequence::KvProducer)}
impl Producer {
    pub(crate) fn capabilities(&self)->Vec<Value> {match self {
        Self::Kv(value)=>value.inner.capabilities.clone(),
    }}
    pub(crate) fn into_python(self,py:Python<'_>)->PyResult<Py<PyAny>> {match self {
        Self::Kv(value)=>Ok(Py::new(py,value)?.into_any()),
    }}
}
impl Lease {
    pub(crate) async fn begin(&self,slots:Vec<u32>,pool:Option<&str>,purpose:ForwardPurpose)->PyResult<Producer> {match self {
        Self::Kv(lease)=>{
            let inner=match pool {Some(pool)=>lease.begin_forward_for_pool_async(slots,pool,purpose).await,
                None=>lease.begin_forward_for_pools_async(slots,&[],purpose).await}.map_err(error)?;
            Ok(Producer::Kv(kv_sequence::KvProducer::new(inner)))
        },
    }}
}
// Parse all components before exposing a grant, preserving the scalar API's
// validation and per-rank coverage checks.
pub(crate) fn select(values:Vec<Value>,rank:Option<u32>)->PyResult<Vec<ProducerAttach>> {select_owned(values,rank).map_err(error)}
pub(crate) fn select_owned(mut values:Vec<Value>,rank:Option<u32>)->NativeResult<Vec<ProducerAttach>> {
    let selected = select_owned_optional(values, rank)?;
    if selected.is_empty() {return Err(DataFlowError::Invalid("native producer has no capability for this rank".into()));}
    Ok(selected)
}
pub(crate) fn select_owned_optional(mut values:Vec<Value>,rank:Option<u32>)->NativeResult<Vec<ProducerAttach>> {
    let mut selected=Vec::new();
    for value in &mut values {
        if let Some(object)=value.as_object_mut() {object.remove("pool");}
        let capability:ProducerAttach=serde_json::from_value(value.take())?;
        if capability.request==0 || capability.operation==0 {return Err(DataFlowError::Invalid("request/operation must be nonzero".into()));}
        if rank.map_or(true,|rank|rank==capability.participant.rank) {selected.push(capability);}
    }
    Ok(selected)
}
fn values(value:&Bound<'_,PyAny>)->PyResult<Vec<Value>> {
    if let Ok(value)=value.extract::<PyRef<'_,grant::NativeCapabilities>>() {Ok(value.values.clone())}
    else if value.is_instance_of::<pyo3::types::PyString>() {serde_json::from_str(&value.extract::<String>()?).map_err(|e|PyValueError::new_err(e.to_string()))}
    else {match crate::value::capture(value)? {
        Value::Array(values)=>Ok(values),_=>Err(PyValueError::new_err("native capabilities require an array")),
    }}
}
pub(crate) struct Attach {client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,completions:Arc<crate::completion::Worker>,budget:Semaphore,ordinal:u32,host:bool,read_only:bool}
impl Attach {
    pub(crate) fn new(client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,completions:Arc<crate::completion::Worker>,ordinal:u32,host:bool)->Self {
        Self {client,completions,budget:Semaphore::new(IO_LIMIT),ordinal,host,read_only:false}
    }
    pub(crate) fn with_read_only(mut self,value:bool)->Self {self.read_only=value;self}
    async fn run(&self,values:PyResult<Vec<Value>>,rank:Option<u32>)->Vec<PyResult<grant::NativeGrant>> {
        let selected=match values.and_then(|values|select(values,rank)) {Ok(values)=>values,Err(e)=>return vec![Err(e)]};
        self.selected(selected).await
    }
    pub(crate) async fn selected(&self,selected:Vec<ProducerAttach>)->Vec<PyResult<grant::NativeGrant>> {
        self.selected_with_error(selected,error).await
    }
    pub(crate) async fn selected_with_error<E>(&self,selected:Vec<ProducerAttach>,map_error:fn(omni_flow_data_flow_v2::types::DataFlowError)->E)->Vec<Result<grant::NativeGrant,E>> {
        collect_bounded(selected.into_iter().map(|capability|async move {
            let _permit=self.budget.acquire().await.expect("local IO budget is never closed");
            let backend=grant::attach_backend_with_client_async(&self.client,&capability,self.ordinal,self.host,self.read_only).await.map_err(map_error)?;
            Ok(grant::from_backend_owned(self.client.clone(),self.completions.clone(),backend,self.ordinal,self.host,self.read_only))
        }),limit()).await
    }
}
fn grants_to_python(py:Python<'_>,values:Vec<PyResult<grant::NativeGrant>>)->PyResult<Vec<Py<PyAny>>> {
    values.into_iter().map(|value|match value {Ok(value)=>Ok(Py::new(py,value)?.into_any()),Err(e)=>Ok(e.into_value(py).into_any())}).collect()
}
pub(crate) type ForwardOperation = (Py<PyAny>, Option<Vec<u32>>, Option<String>, Option<u32>);
pub(crate) type ForwardResult = (Vec<Py<PyAny>>, Vec<Py<PyAny>>);

enum Input {
    Lease(Arc<Lease>, Vec<u32>, Option<String>,ForwardPurpose),
    Error(PyErr),
    Capabilities(PyResult<Vec<Value>>),
}
impl Client {
    /// One entry for local writers, remote authorities and imported worker
    /// capabilities. Chunking and IO scheduling share one native budget.
    /// Every successful owner is returned even when another operation fails.
    fn forward_inputs(&self,py:Python<'_>,operations:Vec<ForwardOperation>,attach:bool,request_scope:bool,parents:Option<Vec<u64>>)->PyResult<(usize,Vec<(usize,Input,Option<u32>)>)> {
        self.inner.owner().map_err(error)?;
        let row_count=operations.len();
        if parents.as_ref().is_some_and(|parents|request_scope || parents.len()!=row_count || parents.contains(&0)) {
            return Err(PyValueError::new_err("publication parent coverage differs"));
        }
        let mut inputs=Vec::new();
        for (row,(source,slots,pool,rank)) in operations.into_iter().enumerate() {
            let purpose=if request_scope {ForwardPurpose::Request}
                else if let Some(parents)=&parents {ForwardPurpose::Publication(parents[row])}
                else {ForwardPurpose::Bounded};
            match slots {
                Some(slots)=> {
                    let lease=if let Ok(value)=source.extract::<PyRef<'_,crate::forward_handoff::PreparedPublication>>(py) {
                        if parents.is_none() || request_scope {return Err(PyValueError::new_err("prepared handle only creates request publication receipts"));}
                        value.lease(py)?
                    } else {Lease::Kv(source.extract::<PyRef<'_,kv_sequence::KvLease>>(py)?.inner.clone())};
                    let lease=Arc::new(lease);
                    if slots.is_empty() {inputs.push((row,Input::Error(PyValueError::new_err("native forward requires writable slots")),rank));}
                    for slots in slots.chunks(purpose.slot_limit()) {
                        inputs.push((row,Input::Lease(lease.clone(),slots.to_vec(),pool.clone(),purpose),rank));
                    }
                },
                None=> {
                    if pool.is_some() || !attach || request_scope || parents.is_some() {return Err(PyValueError::new_err("imported capabilities require attach and no pool selection"));}
                    inputs.push((row,Input::Capabilities(values(source.bind(py))),rank));
                },
            }
        }
        Ok((row_count,inputs))
    }
    pub(crate) fn prepare_activation_fences_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        operations:Vec<ForwardOperation>,parents:Vec<u64>,serving_request:u64,epoch:u64,ordinal:u32,host:bool,attach:bool)->PyResult<Py<PyAny>> {
        if serving_request==0 || epoch==0 {return Err(PyValueError::new_err("activation fence requires a serving epoch"));}
        let (rows,mut inputs)=self.forward_inputs(py,operations,attach,false,Some(parents))?;
        for (_,input,_) in &mut inputs {
            if let Input::Lease(_,_,_,purpose)=input {
                let ForwardPurpose::Publication(parent)=*purpose else {return Err(PyValueError::new_err("activation requires original request writer parent"));};
                *purpose=ForwardPurpose::Activation {parent,serving_request,epoch};
            }
        }
        let context=self.forward_context(ordinal,host,false);
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {Ok::<_,PyErr>(prepare_forward(context,rows,inputs,attach).await)},
            |rows,py|Ok(forward_to_python(py,rows)?.into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
    pub(crate) fn forward_context(&self,ordinal:u32,host:bool,read_only:bool)->Attach {
        Attach {client:self.inner.clone(),completions:self.completions.clone(),budget:Semaphore::new(IO_LIMIT),ordinal,host,read_only}
    }
    pub(crate) fn prepare_forward_impl(&self,py:Python<'_>,operations:Vec<ForwardOperation>,ordinal:u32,host:bool,attach:bool,request_scope:bool,parents:Option<Vec<u64>>)->PyResult<Vec<ForwardResult>> {
        let (rows,inputs)=self.forward_inputs(py,operations,attach,request_scope,parents)?;
        let context=self.forward_context(ordinal,host,false);
        forward_to_python(py,py.without_gil(||block_on(prepare_forward(context,rows,inputs,attach))))
    }
    pub(crate) fn prepare_forward_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        operations:Vec<ForwardOperation>,ordinal:u32,host:bool,attach:bool,request_scope:bool,parents:Option<Vec<u64>>)->PyResult<Py<PyAny>> {
        let (rows,inputs)=self.forward_inputs(py,operations,attach,request_scope,parents)?;
        let context=self.forward_context(ordinal,host,false);
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {Ok::<_,PyErr>(prepare_forward(context,rows,inputs,attach).await)},
            |rows,py|Ok(forward_to_python(py,rows)?.into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
}
type ForwardRows=Vec<(Vec<PyResult<Producer>>,Vec<PyResult<grant::NativeGrant>>)>;
async fn prepare_forward(context:Attach,row_count:usize,inputs:Vec<(usize,Input,Option<u32>)>,attach:bool)->ForwardRows {
        let completed=collect_bounded(inputs.into_iter().map(|(row,input,rank)| {
            let context=&context;
            async move {
                let (producer,grants)=match input {
                    Input::Error(error)=>(Some(Err(error)),vec![]),
                    Input::Capabilities(values)=>(None,context.run(values,rank).await),
                    Input::Lease(lease,slots,pool,purpose)=> {
                        let producer={
                            let _permit=context.budget.acquire().await.expect("local IO budget is never closed");
                            lease.begin(slots,pool.as_deref(),purpose).await
                        };
                        let grants=match &producer {Ok(producer) if attach=>context.run(Ok(producer.capabilities()),rank).await,_=>vec![]};
                        (Some(producer),grants)
                    },
                };
                (row,producer,grants)
            }
        }),limit()).await;
        let mut results:Vec<(Vec<PyResult<Producer>>,Vec<PyResult<grant::NativeGrant>>)>=(0..row_count).map(|_|(vec![],vec![])).collect();
        for (row,producer,grants) in completed {
            if let Some(producer)=producer {results[row].0.push(producer);}
            results[row].1.extend(grants);
        }
        results
}
fn forward_to_python(py:Python<'_>,results:ForwardRows)->PyResult<Vec<ForwardResult>> {
        results.into_iter().map(|(producers,grants)| {
            let producers=producers.into_iter().map(|producer|match producer {
                Ok(value)=>value.into_python(py),Err(e)=>Ok(e.into_value(py).into_any()),
            }).collect::<PyResult<Vec<_>>>()?;
            Ok((producers,grants_to_python(py,grants)?))
        }).collect()
}
impl Client {
    pub(crate) fn attach_owned_grants_impl(&self,py:Python<'_>,capabilities:&Bound<'_,PyAny>,rank:Option<u32>,ordinal:u32,host:bool,read_only:bool)->PyResult<Vec<Py<PyAny>>> {
        self.inner.owner().map_err(error)?;
        // Validate the entire descriptor before submitting any IO. Preserve
        // the low-level reader API's scalar validation error contract.
        let selected=select(values(capabilities)?,rank)?;
        let context=self.forward_context(ordinal,host,read_only);
        grants_to_python(py,py.without_gil(||block_on(context.selected(selected))))
    }
}

/// Submit every original producer seal, join every local grant, and observe all
/// accepted receipts. Errors never skip sibling fences or fabricate completion.
#[pyfunction]
pub(crate) fn finish_forward_private_async(py:Python<'_>,producers:Vec<Py<PyAny>>,grants:Vec<Py<grant::NativeGrant>>,
    event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let (producers,grants)=capture_private(py,producers,grants)?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        finish_private(producers,grants),|(),py|Ok(py.None()),|error|error,||Ok(()))
}
#[pyfunction]
pub(crate) fn finish_forward_private(py:Python<'_>,producers:Vec<Py<PyAny>>,grants:Vec<Py<grant::NativeGrant>>)->PyResult<()> {
    let (producers,grants)=capture_private(py,producers,grants)?;
    py.without_gil(||block_on(finish_private(producers,grants)))
}
pub(crate) fn capture_private(py:Python<'_>,producers:Vec<Py<PyAny>>,grants:Vec<Py<grant::NativeGrant>>)->PyResult<(Vec<Producer>,Vec<grant::NativeGrant>)> {
    let producers=producers.iter().map(|value| {
        value.extract::<PyRef<'_,kv_sequence::KvProducer>>(py).map(|value|Producer::Kv((*value).clone()))
    }).collect::<PyResult<Vec<_>>>()?;
    let grants=grants.iter().map(|value|value.borrow(py).clone()).collect::<Vec<_>>();
    Ok((producers,grants))
}
pub(crate) async fn finish_private(producers:Vec<Producer>,grants:Vec<grant::NativeGrant>)->PyResult<()> {
        use crate::sequence_cleanup::{Completion,combined};
        let submitted=collect_bounded(producers.into_iter().map(|producer|async move {match producer {
            Producer::Kv(value)=>{value.inner.finish_private_async().await.map_err(error)?;
                Ok::<_,PyErr>(Completion::Kv(kv_sequence::KvFuture::new(value.inner.lease.clone(),vec![value.inner.operation],true)))},
        }}),limit()).await;
        let mut errors=vec![];let mut receipts=vec![];
        for result in submitted {match result {Ok(receipt)=>receipts.push(receipt),Err(error)=>errors.push(error)}}
        errors.extend(collect_bounded(grants.into_iter().map(|grant|async move {grant.wait_native(None).await}),limit()).await.into_iter().filter_map(Result::err));
        errors.extend(collect_bounded(receipts.into_iter().map(|receipt|async move {receipt.join(false).await}),limit()).await.into_iter().filter_map(Result::err));
        combined("private forward cleanup failed",errors)
}

#[pyfunction]
pub(crate) fn prepare_forward_views_async(py:Python<'_>,client:&Client,operations:Vec<ForwardOperation>,device:Py<PyAny>,
    ordinal:u32,host:bool,remote:bool,request_scope:bool,stream:u64,
    event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let (rows,inputs)=client.forward_inputs(py,operations,!remote,request_scope,None)?;
    let context=client.forward_context(ordinal,host,false);
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        prepare_views(context,rows,inputs,host,remote,stream),
        move |results,py|views_to_python(py,device,remote,results),|error|error,||Ok(()))
}
#[pyfunction]
pub(crate) fn prepare_forward_views(py:Python<'_>,client:&Client,operations:Vec<ForwardOperation>,device:Py<PyAny>,
    ordinal:u32,host:bool,remote:bool,request_scope:bool,stream:u64)->PyResult<Py<PyAny>> {
    let (rows,inputs)=client.forward_inputs(py,operations,!remote,request_scope,None)?;
    let context=client.forward_context(ordinal,host,false);
    let results=py.without_gil(||block_on(prepare_views(context,rows,inputs,host,remote,stream)))?;
    views_to_python(py,device,remote,results)
}
/// Native preparation retains its original component batch through projection;
/// Python no longer initializes a second recorded/stream lifecycle state.
pub(crate) struct PreparedForwardView {
    pub(crate) producers:Vec<Producer>,
    pub(crate) batch:grant::NativeGrantBatch,
}
pub(crate) type PreparedViews=Vec<PyResult<PreparedForwardView>>;
pub(crate) async fn prepare_capability_views(context:Attach,capabilities:Vec<String>,rank:u32,host:bool,stream:u64)->PyResult<PreparedViews> {
    prepare_capability_views_owned(context,capabilities,rank,host,stream).await
        .map(|rows|rows.into_iter().map(|result|result.map_err(Failure::into_python)).collect()).map_err(Failure::into_python)
}
/// Typed activation path used by the original Control owner. Every successful
/// grant is retained until its own cleanup completes, including sibling errors.
pub(crate) async fn prepare_capability_views_owned(context:Attach,capabilities:Vec<String>,rank:u32,host:bool,stream:u64)
    ->Result<Vec<Result<PreparedForwardView,Failure>>,Failure> {
    let selected=capabilities.into_iter().map(|wire| {
        serde_json::from_str::<Vec<Value>>(&wire).map_err(DataFlowError::from)
            .and_then(|values|select_owned(values,Some(rank)))
    }).collect::<Vec<_>>();
    let rows=collect_bounded(selected.into_iter().map(|selected| {
        let context=&context;
        async move {
            let selected=selected.map_err(Failure::from)?;
            let outcomes=context.selected_with_error(selected,std::convert::identity).await;
            let mut grants=Vec::new();let mut errors=Vec::new();
            for outcome in outcomes {match outcome {Ok(grant)=>grants.push(grant),Err(error)=>errors.push(Failure::from(error))}}
            for grant in &grants {if let Err(error)=grant.authorize_owned() {errors.push(Failure::from(error));}}
            if grants.is_empty() && errors.is_empty() {errors.push(Failure::from(DataFlowError::Invalid("native producer has no capability for this rank".into())));}
            if errors.is_empty() {
                return Ok(PreparedForwardView{producers:Vec::new(),batch:grant::NativeGrantBatch::from_forward_owned(grants,false)});
            }
            let mut cleanup=Vec::new();
            for grant in &grants {
                if !host {if let Err(error)=grant.record_owned(stream) {cleanup.push(Failure::from(error));continue;}}
                if let Err(error)=grant.complete_recorded_owned(host).await {cleanup.push(Failure::from(error));}
            }
            let primary=Failure::combine("native attachment failures",errors,false).unwrap_err();
            if cleanup.is_empty() {Err(primary)} else {
                cleanup.insert(0,primary);
                Err(Failure::Group("failed attachment could not drain",cleanup))
            }
        }
    }),limit()).await;
    Ok(rows)
}

async fn prepare_views(context:Attach,rows:usize,inputs:Vec<(usize,Input,Option<u32>)>,host:bool,remote:bool,stream:u64)->PyResult<PreparedViews> {
        let rows=prepare_forward(context,rows,inputs,!remote).await;
        validate_views(rows,host,remote,stream).await
}
async fn validate_views(rows:ForwardRows,host:bool,remote:bool,stream:u64)->PyResult<PreparedViews> {
        let mut results=vec![];
        for (producers,grants) in rows {
            let mut owners=vec![];let mut held=vec![];let mut errors=vec![];
            for producer in producers {match producer {Ok(owner)=>owners.push(owner),Err(error)=>errors.push(error)}}
            for grant in grants {match grant {Ok(grant)=>held.push(grant),Err(error)=>errors.push(error)}}
            if !remote {
                for grant in &held {if let Err(error)=grant.authorize_native(){errors.push(error);}}
                if held.is_empty() && errors.is_empty(){errors.push(PyValueError::new_err("native producer has no capability for this rank"));}
            }
            if !errors.is_empty() {
                let mut cleanup=vec![];
                for grant in &held {
                    if !host {if let Err(error)=grant.record_native(stream) {cleanup.push(error);continue;}}
                    if let Err(error)=grant.complete_recorded(host).await {cleanup.push(error);}
                }
                let primary=errors.remove(0);
                if !errors.is_empty() {
                    let cause=crate::sequence_cleanup::grouped("additional native grant failures",errors).unwrap_err();
                    omni_native_runtime::bindings::python::with_python(|py|primary.set_cause(py,Some(cause)));
                }
                if cleanup.is_empty(){results.push(Err(primary));}
                else {cleanup.insert(0,primary);results.push(Err(crate::sequence_cleanup::grouped("failed attachment could not drain",cleanup).unwrap_err()));}
            }else {
                let batch=grant::NativeGrantBatch::from_forward_owned(held,!owners.is_empty());
                results.push(Ok(PreparedForwardView {producers:owners,batch}));
            }
        }
        Ok::<_,PyErr>(results)
}
pub(crate) fn views_to_python(py:Python<'_>,device:Py<PyAny>,remote:bool,results:PreparedViews)->PyResult<Py<PyAny>> {

        let module=py.import("omni_flow.data_flow.client.forward")?;
        let class=module.getattr(if remote {"NativeRemoteForward"} else {"NativeForwardAccess"})?;
        let mut views=vec![];
        for result in results {
            let PreparedForwardView {producers:owners,batch}=match result {Ok(value)=>value,Err(error)=>{views.push(error.into_value(py).into_any());continue;}};
            let value=class.call_method1("__new__",(&class,))?;
            if remote {
                let capabilities=owners.iter().flat_map(Producer::capabilities).collect();
                value.setattr("capabilities",crate::value::project(py,&Value::Array(capabilities))?)?;
            }else {
                value.setattr("device",device.bind(py))?;
                // Keep component owners native. Expanding every grant into a
                // Python object only to extract it back into this same batch
                // adds no authority or tensor view.
                value.setattr("_batch",Py::new(py,batch)?)?;
            }
            let owners=owners.into_iter().map(|owner|owner.into_python(py)).collect::<PyResult<Vec<_>>>()?;
            let producer=if owners.len()==1 {owners[0].clone_ref(py)}else {pyo3::types::PyTuple::new(py,owners.iter().map(|owner|owner.clone_ref(py)))?.into_any().unbind()};
            value.setattr("producer",producer)?;value.setattr("producers",owners)?;
            views.push(value.unbind());
        }
        Ok(views.into_pyobject(py)?.into_any().unbind())
}

#[pyfunction]
pub(crate) fn adopt_forward_grants(py:Python<'_>,grants:Vec<Py<PyAny>>,device:Py<PyAny>,host:bool,stream:u64)->PyResult<Py<PyAny>> {
    let grants=grants.into_iter().map(|value| {
        if value.bind(py).is_instance_of::<pyo3::exceptions::PyBaseException>() {Ok(Err(PyErr::from_value(value.into_bound(py))))}
        else {value.extract::<PyRef<'_,grant::NativeGrant>>(py).map(|value|Ok((*value).clone()))}
    }).collect::<PyResult<Vec<_>>>()?;
    let views=py.without_gil(||block_on(validate_views(vec![(vec![],grants)],host,false,stream)))?;
    views_to_python(py,device,false,views)
}
