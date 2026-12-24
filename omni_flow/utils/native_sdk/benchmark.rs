//! Opt-in workload driver. Holds business leases on the role's ORIGINAL MM
//! client, with no alternate allocator, lifecycle or resource authority.
use crate::client::error;
use omni_flow_data_flow_v2::{sdk::{RpcClient,grant::{attach_backend_async,Backend},sequence::NativeKvConfig,kv_sequence::{KvPagePlan,KvLease}},
    service::protocol::ProducerAttach,
    global_param::sequence::identity::IdentityRows,DataFlowError,Result};
use omni_native_runtime::promise::Promise;
use omni_native_runtime::service_abi::{Service,ServiceFuture,ExportedService};
use pyo3::prelude::*;
use serde_json::{json,Value};
use std::{collections::HashMap,sync::Arc,time::Instant};
struct KvPublishState {
    private_slots:Vec<u32>,
    prefill_pages:usize,
    published_pages:usize,
    decode_tokens:usize,
    pending:Vec<Promise<Result<usize>>>,
    base_page_id:u64,
}
struct Held {
    lease:Arc<KvLease>,
    kv_publish:Option<Arc<omni_native_runtime::io::StateMutex<KvPublishState>>>,
    row:Value,
}
struct State {resources:crate::resources::NativeResources,client:Arc<RpcClient>,config:NativeKvConfig,page_size:usize,hit:usize,budget:usize,
    kv_publish:bool,device_ordinal:u32,
    held:parking_lot::Mutex<HashMap<(u64,u64),Held>>,rows:parking_lot::Mutex<Vec<Value>>}
#[pyclass]
pub struct KvBenchmark {state:Arc<State>}
impl KvBenchmark {
    pub(crate) fn new(client:Arc<RpcClient>,resources:crate::resources::NativeResources,config:&str,page_size:usize,hit:usize,budget:usize,history_config:Option<&str>,kv_publish:bool,device_ordinal:u32)->PyResult<Self> {
        if page_size==0 || hit%page_size!=0 {return Err(pyo3::exceptions::PyValueError::new_err("benchmark KV geometry"));}
        let config=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
        client.owner().map_err(error)?;
        if !Arc::ptr_eq(&client,&resources.native_client()) {
            return Err(pyo3::exceptions::PyValueError::new_err("benchmark resources must belong to the original client"));
        }
        if history_config.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err("history_info has been removed; KV benchmark does not accept history_config"));
        }
        Ok(Self {state:Arc::new(State {resources,client,config,page_size,hit,budget,kv_publish,device_ordinal,held:Default::default(),rows:Default::default()})})
    }
}
#[pymethods]
impl KvBenchmark {
    fn export_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        pyo3::types::PyCapsule::new_with_destructor(py,ExportedService::new(Arc::new(Retained(self.state.clone()))),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn snapshot_json(&self)->String {self.state.reap_retired();json!({"held":self.state.held.lock().len(),"history_enabled":false,"history_stage_diagnostics":omni_flow_data_flow_v2::sdk::history_diagnostics::snapshot(),"rows":*self.state.rows.lock()}).to_string()}
}
impl State {
    fn reap_retired(&self) {
        // This only projects the canonical client's completed request ledger.
        // Closing/cancelled entries still exist until the real physical fence;
        // resolve_named_request would be insufficient proof of retirement.
        let retired=self.held.lock().iter().filter_map(|(key,held)| {
            let name=held.row["name"].as_str()?;let session=held.row["session"].as_str()?;
            self.client.cleanup_named_request_id(name,Some(session)).ok()
                .filter(|current|*current!=Some(key.0)).map(|_|*key)
        }).collect::<Vec<_>>();
        for key in retired {if let Some(mut held)=self.held.lock().remove(&key) {
            held.row["retired_by_request_owner"]=json!(true);self.rows.lock().push(held.row);
        }}
    }
    fn spawn_kv_pages(&self,lease:Arc<KvLease>,slots:Vec<u32>,page_ids:Vec<u64>,expected_pages:usize)->Result<Promise<Result<usize>>> {
        let socket=self.client.socket().to_path_buf();
        let ordinal=self.device_ordinal;
        // Asynchronous KV page publication: submit without blocking token
        // emission; release joins every promise and validates every receipt.
        omni_native_runtime::task::submit_owned(async move {
            let producer=lease.begin_kv_for_pools_async(slots.clone(),&[]).await?;
            let caps=producer.capabilities.clone();
            let attach_tasks=caps.into_iter().map(|cap| {
                let socket=socket.clone();
                async move {
                    let attach=ProducerAttach {
                        owner:serde_json::from_value(cap["owner"].clone())?,
                        request:cap["request"].as_u64().ok_or_else(||DataFlowError::Invalid("KV capability request".into()))?,
                        operation:cap["operation"].as_u64().ok_or_else(||DataFlowError::Invalid("KV capability operation".into()))?,
                        participant:serde_json::from_value(cap["participant"].clone())?,
                    };
                    let mut backend=unsafe {attach_backend_async(&socket,&attach,ordinal,false,false).await}?;
                    match &mut backend {
                        Backend::DeviceWrite(grant)=> {
                            let _=unsafe {grant.views()}?;
                            unsafe {grant.record_completion(std::ptr::null_mut())?;}
                            loop {
                                match grant.poll() {
                                    std::task::Poll::Ready(res)=>{res?;break;},
                                    std::task::Poll::Pending=>omni_native_runtime::task::yield_once().await,
                                }
                            }
                        }
                        Backend::Host(_)=>{}
                        Backend::DeviceRead(_)=>return Err(DataFlowError::Invalid("KV publish requires writable grant".into())),
                    }
                    Ok::<_,DataFlowError>(())
                }
            });
            let results=omni_native_runtime::task::collect_bounded(attach_tasks,std::num::NonZeroUsize::new(32).unwrap()).await;
            for res in results {res?;}
            let receipt=lease.publish_complete_async(vec![producer],slots,page_ids).await?;
            let _=receipt.observe_batch(&lease,true,expected_pages as u64).await?;
            Ok(expected_pages)
        }).map_err(|e|DataFlowError::Invalid(e.into()))
    }
    async fn execute(self:Arc<Self>,v:Value)->Result<Value> {
        match v["action"].as_str() {
            Some("prepare")=> {
                let name=v["name"].as_str().ok_or_else(||DataFlowError::Invalid("KV request name".into()))?;
                let session=v["session"].as_str().ok_or_else(||DataFlowError::Invalid("KV session".into()))?;
                let request=self.client.resolve_named_request(name,Some(session))?;
                let start=Instant::now();
                use omni_flow_data_flow_v2::sdk::{history_diagnostics as diagnostics,metadata::MetaInfo,output::{Read,tensor_integers}};
                // Allocation has not been submitted yet: operation zero is an
                // explicitly unbound observation, not a resource identity.
                let capture_timer=diagnostics::Timer::wall(request,0,"tensor_capture_total");
                let descriptor_timer=diagnostics::Timer::sync(request,0,"tensor_capture_descriptor");
                let wrapper=match &v["input_ids"] {
                    Value::Array(items) if items.len()==1=>&items[0],
                    Value::Object(_)=>&v["input_ids"],
                    _=>return Err(DataFlowError::Invalid("KV input requires one Tensor descriptor".into())),
                };
                if !matches!(wrapper["__omni_transport_adapter_v1__"].as_str(),Some("omni.tensor-meta/v1"|"omni.allocation-info/v1")) {
                    return Err(DataFlowError::Invalid("KV input requires a Tensor descriptor".into()));
                }
                let meta:MetaInfo=serde_json::from_value(wrapper["value"].clone())?;
                if !meta.allocation.is_tensor || meta.allocation.source.is_none() || !meta.allocation.value.is_null() {
                    return Err(DataFlowError::Invalid("KV input must use physical tensor storage".into()));
                }
                descriptor_timer.finish(true);
                let prepare_timer=diagnostics::Timer::wall(request,0,"tensor_capture_prepare_inputs");
                let prepared=self.resources.prepare_inputs_owned(request,
                    std::collections::BTreeMap::from([("input_ids".into(),vec![meta])]),
                    std::collections::BTreeMap::from([("input_ids".into(),"cpu".into())])).await;
                prepare_timer.finish(prepared.is_ok());let mut prepared=prepared?.0;
                let allocation=prepared.remove("input_ids").unwrap().remove(0);
                let spec=serde_json::from_value(allocation.source.as_ref().unwrap()["view"].clone())?;
                let read_timer=diagnostics::Timer::wall(request,0,"tensor_capture_read_binary");
                let bytes=self.resources.read_outputs_binary_owned(vec![Read {field:"input_ids".into(),index:0,allocation,start:0,count:None}]).await;
                read_timer.finish(bytes.is_ok());let bytes=bytes?.remove(0);
                let decode_timer=diagnostics::Timer::wall(request,0,"tensor_capture_decode_wait");
                let queued=diagnostics::enabled().then(Instant::now);
                let rows=omni_native_runtime::task::submit_cpu(move|| {
                    if let Some(queued)=queued {diagnostics::observe("tensor_capture_decode_queue",request,0,queued.elapsed(),true);}
                    let timer=diagnostics::Timer::sync(request,0,"tensor_capture_decode_cpu");
                    let rows=tensor_integers(&spec,&bytes);timer.finish(rows.is_ok());rows
                }).map_err(|e|DataFlowError::Invalid(e.into()))?.await.ok_or(DataFlowError::Stopping)?;
                decode_timer.finish(rows.is_ok());let rows=rows?;
                let finalize_timer=diagnostics::Timer::sync(request,0,"tensor_capture_finalize");
                let total=rows.len();let ids:IdentityRows=rows.into();let captured=start.elapsed();
                finalize_timer.finish(true);capture_timer.finish(true);
                let plan=KvPagePlan::from_hashes(&ids,self.page_size,self.config.content_lookahead,None)?;
                use omni_flow_data_flow_v2::{sdk::resource_prepare::{self,PrepareRequest},service::resource_prepare::ResourcePrefixPolicy};
                let resource_began=Instant::now();
                let mut prepared=resource_prepare::prepare_async(self.client.clone(),request,PrepareRequest {kv_options:None,existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
                    source:plan.resource_prepare_source(),
                    kv:Some(self.config.clone()),allocate_kv:true,page_size:self.page_size,allocation_budget:self.budget,
                    prefix:ResourcePrefixPolicy::MaxAvailable {limit:None,min_forward_rows:0},demands:vec![],
                }).await?;
                let allocated=start.elapsed();let resource_ms=resource_began.elapsed().as_secs_f64()*1000.;
                let hit=prepared.prefix_len;
                if hit!=self.hit {return Err(DataFlowError::Invalid(format!("expected {} hit tokens, got {hit}",self.hit)));}
                let lease=prepared.kv.take().ok_or_else(||DataFlowError::Invalid("prepared KV lease missing".into()))?;
                let assignment=lease.allocation_assignment()?;
                let expected=(total+self.budget+self.page_size-1)/self.page_size;
                if assignment.read_slots.len()!=hit/self.page_size || assignment.private_slots.len()!=expected-hit/self.page_size {
                    lease.close_async().await?;
                    return Err(DataFlowError::Invalid("benchmark KV assignment differs from requested geometry".into()));
                }
                let operation=lease.operation;
                let kv_publish=self.kv_publish.then(|| {
                    let prefill_pages=(total.saturating_sub(hit))/self.page_size;
                    Arc::new(omni_native_runtime::io::StateMutex::new(KvPublishState {
                        private_slots:assignment.private_slots.clone(),
                        prefill_pages,
                        published_pages:0,
                        decode_tokens:0,
                        pending:Vec::new(),
                        base_page_id:(request<<20)|0x10000,
                    }))
                });
                let row=json!({"name":name,"session":session,"request":request,"operation":operation,
                    "capture_ms":captured.as_secs_f64()*1000.,"match_ms":null,"allocate_ms":null,
                    "resource_prepare_ms":resource_ms,"prepare_ms":allocated.as_secs_f64()*1000.,
                    "hit_tokens":hit,"read_pages":assignment.read_slots.len(),"private_pages":assignment.private_slots.len(),
                    "kv_publish_enabled":self.kv_publish});
                self.held.lock().insert((request,operation),Held {lease:lease.clone(),kv_publish,row});
                if let Some(held)=self.held.lock().get_mut(&(request,operation)) {held.row["total_prepare_ms"]=json!(start.elapsed().as_secs_f64()*1000.);}
                Ok(json!({"request":request,"operation":operation,"history":false,"kv_publish":self.kv_publish}))
            },
            Some("decode")=> {
                let operation=v["operation"].as_u64().ok_or_else(||DataFlowError::Invalid("KV operation".into()))?;
                let request=v["request"].as_u64().ok_or_else(||DataFlowError::Invalid("KV request".into()))?;
                let _value=v["value"].as_u64().ok_or_else(||DataFlowError::Invalid("KV sampled value".into()))?;
                let (lease,kv_pub)={
                    let held=self.held.lock();
                    let entry=held.get(&(request,operation)).ok_or_else(||DataFlowError::Stale("benchmark handle".into()))?;
                    (entry.lease.clone(),entry.kv_publish.clone())
                };
                if let Some(kv_pub)=kv_pub {
                    let mut pub_state=kv_pub.lock_async().await;
                    pub_state.decode_tokens+=1;
                    let target_pages=(pub_state.prefill_pages+pub_state.decode_tokens/self.page_size).min(pub_state.private_slots.len());
                    if target_pages>pub_state.published_pages {
                        let start_idx=pub_state.published_pages;
                        let slots=pub_state.private_slots[start_idx..target_pages].to_vec();
                        let batch_pages=slots.len()*self.config.components.len();
                        let page_ids=(start_idx..target_pages).map(|i|pub_state.base_page_id+i as u64).collect::<Vec<_>>();
                        let promise=self.spawn_kv_pages(lease.clone(),slots,page_ids,batch_pages)?;
                        pub_state.pending.push(promise);
                        pub_state.published_pages=target_pages;
                    }
                }
                Ok(Value::Null)
            },
            Some("release")=> {
                let operation=v["operation"].as_u64().ok_or_else(||DataFlowError::Invalid("KV operation".into()))?;
                let request=v["request"].as_u64().ok_or_else(||DataFlowError::Invalid("KV original request".into()))?;
                // Retain the handle until actual close succeeds. Request cleanup
                // remains the fallback after any error; no early physical ACK.
                let (lease,kv_pub)={
                    let held=self.held.lock();
                    let entry=held.get(&(request,operation)).ok_or_else(||DataFlowError::Stale("benchmark KV handle".into()))?;
                    (entry.lease.clone(),entry.kv_publish.clone())
                };
                let start=Instant::now();
                let released=async {
                    let mut pub_result:Result<usize>=Ok(0);
                    if let Some(kv_pub)=kv_pub {
                        let pending=std::mem::take(&mut kv_pub.lock_async().await.pending);
                        let mut published_total=0usize;
                        for promise in pending {
                            match promise.await {
                                Some(Ok(pages))=>{published_total+=pages;}
                                Some(Err(error))=>{if pub_result.is_ok() {pub_result=Err(error);}}
                                None=>{if pub_result.is_ok() {pub_result=Err(DataFlowError::Stopping);}}
                            }
                        }
                        if pub_result.is_ok() {pub_result=Ok(published_total);}
                    }
                    let closed=lease.close_async().await;
                    match (closed,pub_result) {
                        (Ok(_),Ok(pages))=>Ok(pages),
                        (Err(e),_)=>Err(e),
                        (Ok(_),Err(e))=>Err(e),
                    }
                }.await;
                if let Some(held)=self.held.lock().get_mut(&(request,operation)) {
                    held.row["release_ms"]=json!(start.elapsed().as_secs_f64()*1000.);
                    held.row["history"]=Value::Null;
                    if let Ok(pages)=&released {held.row["kv_published_pages"]=json!(pages);}
                    held.row["release_error"]=json!(released.as_ref().err().map(ToString::to_string));
                }
                released?;
                if let Some(mut held)=self.held.lock().remove(&(request,operation)) {
                    held.row["release_ms"]=json!(start.elapsed().as_secs_f64()*1000.);
                    self.rows.lock().push(held.row);
                }
                Ok(Value::Null)
            },
            _=>Err(DataFlowError::Invalid("benchmark KV action".into()))
        }
    }
}
// Accepted futures retain the original client and workload.
struct Retained(Arc<State>);
impl Service for Retained {
    fn call(&self,bytes:Vec<u8>)->ServiceFuture {
        let state=self.0.clone();Box::pin(async move {
            let result=match serde_json::from_slice::<Value>(&bytes) {Ok(v)=>state.execute(v).await,Err(e)=>Err(e.into())};
            match result {Ok(data)=>json!({"data":data}),Err(e)=>json!({"error":e.to_string()})}.to_string().into_bytes()
        })
    }
}
