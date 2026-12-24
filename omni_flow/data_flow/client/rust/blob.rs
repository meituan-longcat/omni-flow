//! Encoded media over the original request's typed Tmp jobs. Byte transfer is
//! native Host IPC or the existing trusted remote materializer; no HTTP server.
use super::{RpcClient,host};
use crate::{tmp_param::{blob::{BlobRef,BlobSource},TensorSpec},weight_share::Dtype,
    service::protocol::HostAttach,global_param::request_refs::RankComponent,
    types::{DataFlowError,Result}};
use parking_lot::Mutex;
use omni_native_runtime::{io::StateMutex, task::block_on, activity::ActivityGroup};
use serde_json::{json,Value};
use std::{collections::HashMap,sync::{Arc,Weak,atomic::{AtomicBool,AtomicUsize,Ordering}},time::Duration};

mod batch;
pub mod read_service;
pub mod scope_service;

pub struct BlobStore {
    client:Arc<RpcClient>,pool:String,endpoint:String,remote:Option<std::net::SocketAddr>,
    capacity:usize,used:AtomicUsize,closed:AtomicBool,scopes:Mutex<HashMap<u64,ScopeEntry>>,
}
struct ScopeEntry {scope:Arc<BlobScope>,service_handle:Option<Arc<BlobHandle>>}
pub struct BlobScope {store:Weak<BlobStore>,pub request:u64,id:u64,state:StateMutex<ScopeState>,active:Arc<ActivityGroup>}
struct ScopeState {closed:bool,records:HashMap<String,Arc<StateMutex<Record>>>}
struct Record {name:String,operation:Option<u64>,reference:Option<BlobRef>,bytes:usize,writer:Option<scope_service::PendingWrite>}
fn invalid(s:&str)->DataFlowError {DataFlowError::Invalid(s.into())}
impl BlobStore {
    pub fn new(client:Arc<RpcClient>,pool:String,capacity:usize)->Result<Arc<Self>> {
        if pool.is_empty() || capacity==0 {return Err(invalid("blob pool and capacity"));}
        let health=client.call(json!({"method":"health"}))?;
        let endpoint=health["endpoint"].as_str().ok_or_else(||invalid("blob MM endpoint"))?.into();
        let remote=health["remote_address"].as_str().map(str::parse).transpose().map_err(|_|invalid("blob remote endpoint"))?;
        Ok(Arc::new(Self {client,pool,endpoint,remote,capacity,used:AtomicUsize::new(0),closed:AtomicBool::new(false),scopes:Mutex::new(HashMap::new())}))
    }
    pub fn scope(self:&Arc<Self>,request:u64)->Result<Arc<BlobScope>> {block_on(self.scope_async(request))}
    pub async fn scope_async(self:&Arc<Self>,request:u64)->Result<Arc<BlobScope>> {
        self.check()?;
        // Caller must already have explicitly admitted the original scope.
        self.call("transfer",json!({"operation":"poll_request","owner":self.client.owner()?,"request":request})).await?;
        let id=self.client.next_id()?;
        let scope=Arc::new(BlobScope {store:Arc::downgrade(self),request,id,state:StateMutex::new(ScopeState {closed:false,records:HashMap::new()}),active:Arc::default()});
        let mut scopes=self.scopes.lock();self.check()?;scopes.insert(id,ScopeEntry {scope:scope.clone(),service_handle:None});Ok(scope)
    }
    pub fn scope_handle(self:&Arc<Self>,request:u64)->Result<Arc<BlobHandle>> {block_on(self.scope_handle_async(request))}
    pub async fn scope_handle_async(self:&Arc<Self>,request:u64)->Result<Arc<BlobHandle>> {
        self.scope_async(request).await.map(|scope|Arc::new(BlobHandle::new(scope)))
    }
    pub fn used_bytes(&self)->usize {self.used.load(Ordering::Acquire)}
    pub fn close(&self)->Result<()> {block_on(self.close_async())}
    pub async fn close_async(&self)->Result<()> {
        self.closed.store(true,Ordering::Release);
        let scopes=self.scopes.lock().values().map(|entry|entry.scope.clone()).collect::<Vec<_>>();
        let results = omni_native_runtime::task::map_bounded(scopes, 32, |scope| async move {
            scope.release_async().await
        }).await.map_err(|error| DataFlowError::Io(std::io::Error::other(error)))?;
        // Drain all accepted scopes even if one cannot release. Failed scopes
        // keep their records and quota for a subsequent explicit close retry.
        results.into_iter().collect::<Result<Vec<_>>>().map(|_| ())
    }
    fn check(&self)->Result<()> {self.client.owner()?;if self.closed.load(Ordering::Acquire) {Err(DataFlowError::Stopping)}else{Ok(())}}
    async fn call(&self,method:&str,request:Value)->Result<Value> {self.client.call_async(json!({"method":method,"request":request})).await}
    fn charge(&self,bytes:usize)->Result<()> {
        self.used.try_update(Ordering::AcqRel,Ordering::Acquire,|used|used.checked_add(bytes).filter(|n|*n<=self.capacity))
            .map_err(|_|DataFlowError::Exhausted("media blob business byte quota".into()))?;Ok(())
    }
    async fn wait(&self,request:u64,operation:u64,cancelled:bool)->Result<Value> {
        loop {
            let result=self.client.observe_operations_async(self.client.owner()?,request,&[operation]).await?;
            let status=result["operations"].as_array().and_then(|v|v.iter().find(|v|v["operation"].as_u64()==Some(operation)))
                .ok_or_else(||DataFlowError::NotFound("blob operation".into()))?["status"].clone();
            match status["state"].as_str() {
                Some("tensor_ready"|"pool_closed")=>return Ok(status),
                Some("cancelled") if cancelled=>return Ok(status),
                Some("cancelled")=>return Err(DataFlowError::Cancelled),
                Some("queued"|"waiting_capacity"|"waiting_dependencies"|"running"|"cancel_requested")=>{},
                _ if status["quarantined"]==true=>return Err(DataFlowError::Quarantined(status.to_string())),
                _=>return Err(DataFlowError::Transfer(status.to_string())),
            }
        }
    }
    async fn retire(&self,request:u64,operation:u64)->Result<()> {
        self.call("tmp",json!({"operation":"retire_operations","owner":self.client.owner()?,"request":request,"operations":[operation]})).await?;Ok(())
    }
    async fn settle(&self,request:u64,operation:u64)->Result<()> {
        match self.retire(request,operation).await {
            Ok(())=>Ok(()),
            Err(DataFlowError::Busy(_))=> {
                let deadline=std::time::Instant::now()+Duration::from_secs(30);
                let mut delay=Duration::from_micros(250);
                loop {match self.call("tmp",json!({"operation":"cancel_producers","owner":self.client.owner()?,"request":request,"operations":[operation]})).await {
                    Err(error @ DataFlowError::Busy(_))=> {
                        if std::time::Instant::now()>=deadline {return Err(error);}
                        omni_native_runtime::io::sleep(delay).await?;
                        delay=(delay*2).min(Duration::from_millis(10));
                    },
                    result=>{result?;break;},
                }}
                self.wait(request,operation,true).await?;self.retire(request,operation).await
            },
            Err(error)=>Err(error),
        }
    }
    async fn attach(&self,request:u64,operation:u64,read_only:bool)->Result<host::HostGrant> {
        let grant=unsafe {host::attach_async(self.client.socket(),&HostAttach {owner:self.client.owner()?,request,operation,
            participant:RankComponent {rank:0,component:0},host:true},Duration::from_secs(30)).await}?;
        if grant.read_only()!=read_only {return Err(invalid("blob Host access mode"));}Ok(grant)
    }
}
impl BlobScope {
    fn store(&self)->Result<Arc<BlobStore>> {self.store.upgrade().ok_or_else(||DataFlowError::Stale("blob store closed".into()))}
    fn active(state:&ScopeState)->Result<()> {if state.closed {Err(DataFlowError::Stale("blob scope released".into()))}else{Ok(())}}
    async fn reserve(&self,store:&BlobStore,bytes:usize)->Result<(Arc<StateMutex<Record>>,u64,String)> {
        let mut state=self.state.lock_async().await;
        Self::active(&state)?;store.check()?;store.charge(bytes)?;
        let operation=match store.client.next_operation_id(self.request) {Ok(v)=>v,Err(e)=>{store.used.fetch_sub(bytes,Ordering::AcqRel);return Err(e);}};
        let name=format!("media-{}-{operation}",self.id);
        let record=Arc::new(StateMutex::new(Record {name:name.clone(),operation:Some(operation),reference:None,bytes,writer:None}));
        state.records.insert(name.clone(),record.clone());Ok((record,operation,name))
    }
    async fn submitted(&self,store:&BlobStore,record:&Record,result:Result<Value>)->Result<()> {
        match result {
            Ok(_)=>Ok(()),
            Err(error)=> {
                // Only a definite pre-admission failure can drop the record.
                if matches!(error,DataFlowError::Invalid(_)|DataFlowError::Exhausted(_)|DataFlowError::Capacity(_)|DataFlowError::Cancelled|DataFlowError::Stale(_)) {
                    self.state.lock_async().await.records.remove(&record.name);
                    store.used.fetch_sub(record.bytes,Ordering::AcqRel);
                }
                Err(error)
            }
        }
    }
    async fn record(&self,name:&str)->Result<Arc<StateMutex<Record>>> {
        let state=self.state.lock_async().await;Self::active(&state)?;
        state.records.get(name).cloned().ok_or_else(||DataFlowError::Stale("blob does not belong to this consumer scope".into()))
    }
    async fn describe(&self,store:&BlobStore,name:&str,kind:&str,mime:&str,bytes:usize,media_id:String)->Result<BlobRef> {
        let owner=store.client.owner()?;
        let layout=store.call("tmp",json!({"operation":"read_tensor","owner":owner,"request":self.request,"name":name})).await?;
        let result=BlobRef {source:BlobSource {owner,request:self.request,name:name.into(),binding:serde_json::from_value(layout["binding"].clone())?,
            allocation:serde_json::from_value(layout["allocation"].clone())?,spec:serde_json::from_value(layout["spec"].clone())?,endpoint:store.endpoint.clone(),remote_address:store.remote},
            kind:kind.into(),mime_type:mime.into(),byte_length:bytes,media_id};result.validate()?;Ok(result)
    }
    pub fn put(&self,kind:&str,mime:&str,data:&[u8],media_id:&str)->Result<BlobRef> {block_on(self.put_async(kind,mime,data,media_id))}
    pub async fn put_async(&self,kind:&str,mime:&str,data:&[u8],media_id:&str)->Result<BlobRef> {
        batch::validate_media_id(media_id)?;
        if !matches!(kind,"image"|"video"|"audio") || !mime.starts_with(&format!("{kind}/")) || mime.len()>256 || mime.chars().any(char::is_control) {return Err(invalid("blob media type"));}
        let _active=self.active.enter().map_err(DataFlowError::Stale)?;
        let store=self.store()?;let (record,operation,name)=self.reserve(&store,data.len()).await?;
        let mut record=record.lock_async().await;
        let submitted=store.call("tmp",json!({"operation":"submit_tensor","owner":store.client.owner()?,"request":self.request,
            "operation_id":operation,"pool":store.pool,"names":[name],"specs":[TensorSpec::contiguous(Dtype::U8,vec![data.len()])]})).await;
        let pending=submitted.as_ref().is_ok_and(|reply|reply["producer_pending"]==true);
        self.submitted(&store,&record,submitted).await?;
        if pending {store.client.tensor_producer_layout_async(store.client.owner()?,self.request,operation).await?;}
        let mut grant=store.attach(self.request,operation,false).await?;
        unsafe {
            let views=grant.views()?;
            if views.len()!=1 || views[0].bytes!=data.len().max(1) {return Err(invalid("blob write grant extent"));}
            std::ptr::copy_nonoverlapping(data.as_ptr(),views[0].address as *mut u8,data.len());grant.close_async().await?;
        }
        store.wait(self.request,operation,false).await?;store.retire(self.request,operation).await?;record.operation=None;
        let reference=self.describe(&store,&name,kind,mime,data.len(),media_id.to_owned()).await?;
        record.reference=Some(reference.clone());Ok(reference)
    }
    pub fn import(&self,reference:&BlobRef)->Result<BlobRef> {block_on(self.import_async(reference))}
    pub async fn import_async(&self,reference:&BlobRef)->Result<BlobRef> {
        let mut imported=self.import_batch_async(std::slice::from_ref(reference)).await?;
        Ok(imported.remove(0))
    }
    pub fn read(&self,reference:&BlobRef)->Result<Vec<u8>> {block_on(self.read_async(reference))}
    pub async fn read_async(&self,reference:&BlobRef)->Result<Vec<u8>> {
        let _active=self.active.enter().map_err(DataFlowError::Stale)?;
        self.read_admitted(reference,0,reference.byte_length).await
    }
    pub async fn read_range_async(&self,reference:&BlobRef,start:usize,count:usize)->Result<Vec<u8>> {
        let _active=self.active.enter().map_err(DataFlowError::Stale)?;
        self.read_admitted(reference,start,count).await
    }
    async fn read_admitted(&self,reference:&BlobRef,start:usize,count:usize)->Result<Vec<u8>> {
        let end=start.checked_add(count).filter(|end|*end<=reference.byte_length)
            .ok_or_else(||invalid("media read range exceeds object"))?;
        reference.validate()?;let store=self.store()?;store.check()?;
        let record=self.record(&reference.source.name).await?;
        // Only reads of the same record serialize. No scope state guard spans IO.
        let mut record=record.lock_async().await;
        if reference.source.owner!=store.client.owner()? || reference.source.request!=self.request
            || !record.reference.as_ref().is_some_and(|r|r.source==reference.source) {return Err(DataFlowError::Stale("blob does not belong to this consumer scope".into()));}
        if record.operation.is_some() {return Err(DataFlowError::Busy("previous media access has not settled".into()));}
        let operation=store.client.next_operation_id(self.request)?;
        record.operation=Some(operation);
        if let Err(error)=store.call("tmp",json!({"operation":"borrow_tensors","owner":store.client.owner()?,"request":self.request,
            "operation_id":operation,"pool":store.pool,"names":[reference.source.name]})).await {
            if matches!(error,DataFlowError::Invalid(_)|DataFlowError::Exhausted(_)|DataFlowError::Capacity(_)|DataFlowError::Cancelled|DataFlowError::Stale(_)) {record.operation=None;}
            return Err(error);
        }
        let mut grant=store.attach(self.request,operation,true).await?;
        let data=unsafe {
            let views=grant.views()?;
            if views.len()!=1 || views[0].bytes!=reference.byte_length.max(1) {return Err(invalid("blob read grant extent"));}
            let data=std::slice::from_raw_parts(views[0].address as *const u8,reference.byte_length)[start..end].to_vec();grant.close_async().await?;data
        };
        store.wait(self.request,operation,false).await?;store.retire(self.request,operation).await?;record.operation=None;
        Ok(data)
    }
    pub fn release(&self)->Result<()> {block_on(self.release_async())}
    pub async fn release_async(&self)->Result<()> {
        self.active.stop().map_err(DataFlowError::Stale)?;
        self.active.drained().map_err(DataFlowError::Stale)?.await.ok_or(DataFlowError::Stopping)?;
        let store=self.store()?;let mut state=self.state.lock_async().await;if state.closed {return Ok(());}
        let mut bytes=0;
        let mut pending=std::collections::HashSet::new();
        for record in state.records.values() {
            let mut record=record.lock_async().await;
            if let Some(writer)=record.writer.as_mut() {writer.close_grant().await?;}
            record.writer=None;
            if let Some(operation)=record.operation {pending.insert(operation);}
            bytes+=record.bytes;
        }
        // A batch shares one canonical operation across its records. Settle it
        // once, and clear every member before continuing so release is retryable.
        for operation in pending {
            store.settle(self.request,operation).await?;
            for record in state.records.values() {
                let mut record=record.lock_async().await;
                if record.operation==Some(operation) {record.operation=None;}
            }
        }
        let names=state.records.keys().cloned().collect::<Vec<_>>();
        for batch in names.chunks(256) {store.call("tmp",json!({"operation":"release_names","owner":store.client.owner()?,"request":self.request,"names":batch})).await?;}
        state.records.clear();state.closed=true;
        store.used.fetch_sub(bytes,Ordering::AcqRel);drop(state);store.scopes.lock().remove(&self.id);Ok(())
    }
}

/// Independently releasable, process-local holders of one validated scope.
/// The store still owns shutdown; no URI or request ID can mint a holder.
/// Accepted operations can overlap; release stops admission and drains them.
/// Only the last holder releases names. Per-record IO remains serialized.
pub struct BlobHandle {
    scope: Arc<BlobScope>,
    holders: Arc<StateMutex<usize>>,
    released: StateMutex<bool>,
    active: Arc<ActivityGroup>,
}
impl BlobHandle {
    fn new(scope: Arc<BlobScope>) -> Self {
        Self {scope, holders: Arc::new(StateMutex::new(1)), released: StateMutex::new(false), active:Arc::default()}
    }
    pub fn request(&self) -> u64 { self.scope.request }
    pub fn put(&self, kind: &str, mime: &str, data: &[u8], media_id: &str) -> Result<BlobRef> { block_on(self.put_async(kind, mime, data, media_id)) }
    pub async fn put_async(&self, kind: &str, mime: &str, data: &[u8], media_id: &str) -> Result<BlobRef> {
        let _active = self.active.enter().map_err(DataFlowError::Stale)?;
        self.scope.put_async(kind, mime, data, media_id).await
    }
    pub fn put_data_uri(&self, source: &str, media_id: &str) -> Result<Option<BlobRef>> {
        block_on(self.put_data_uri_async(source, media_id))
    }
    pub async fn put_data_uri_async(&self, source: &str, media_id: &str) -> Result<Option<BlobRef>> {
        batch::validate_media_id(media_id)?;
        let Some((mime, data)) = crate::tmp_param::blob::decode_data_uri(source)? else { return Ok(None); };
        let kind = mime.split('/').next().unwrap_or("");
        self.put_async(kind, &mime, &data, media_id).await.map(Some)
    }
    pub fn import(&self, reference: &BlobRef) -> Result<BlobRef> { block_on(self.import_async(reference)) }
    pub async fn import_async(&self, reference: &BlobRef) -> Result<BlobRef> {
        let _active = self.active.enter().map_err(DataFlowError::Stale)?;
        self.scope.import_async(reference).await
    }
    pub fn read(&self, reference: &BlobRef) -> Result<Vec<u8>> { block_on(self.read_async(reference)) }
    pub async fn read_async(&self, reference: &BlobRef) -> Result<Vec<u8>> {
        let _active = self.active.enter().map_err(DataFlowError::Stale)?;
        self.scope.read_async(reference).await
    }
    pub fn retain_for(&self, store: &Arc<BlobStore>, request: u64, reference: &BlobRef) -> Result<Option<Self>> { block_on(self.retain_for_async(store,request,reference)) }
    pub async fn retain_for_async(&self, store: &Arc<BlobStore>, request: u64, reference: &BlobRef) -> Result<Option<Self>> {
        let _active = self.active.enter().map_err(DataFlowError::Stale)?;
        reference.validate()?;
        let owner = self.scope.store()?;
        if !Arc::ptr_eq(&owner, store) || self.scope.request != request { return Ok(None); }
        let mut holders = self.holders.lock_async().await;
        let _scope_active=self.scope.active.enter().map_err(DataFlowError::Stale)?;
        let record=self.scope.record(&reference.source.name).await?;
        let record=record.lock_async().await;
        store.check()?;
        if record.reference.as_ref() != Some(reference) {
            return Err(DataFlowError::Stale("media reference not owned by this scope".into()));
        }
        *holders = holders.checked_add(1).ok_or_else(|| invalid("media holder count overflow"))?;
        Ok(Some(Self {scope: self.scope.clone(), holders: self.holders.clone(), released: StateMutex::new(false), active:Arc::default()}))
    }
    pub fn release(&self) -> Result<()> { block_on(self.release_async()) }
    pub async fn release_async(&self) -> Result<()> {
        self.active.stop().map_err(DataFlowError::Stale)?;
        self.active.drained().map_err(DataFlowError::Stale)?.await.ok_or(DataFlowError::Stopping)?;
        let mut released = self.released.lock_async().await;
        if *released { return Ok(()); }
        let mut holders = self.holders.lock_async().await;
        if *holders == 1 { self.scope.release_async().await?; }
        *holders -= 1; *released = true; Ok(())
    }
}

// Export independently releasable holders, never the shared underlying scope.
// The service retains all stores until physical release has completed.
struct BlobLeaseService {handles:Vec<Arc<BlobHandle>>,_stores:Vec<Arc<BlobStore>>}
impl omni_native_runtime::service_abi::Service for BlobLeaseService {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self,request:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let handles=self.handles.clone();let stores=self._stores.clone();
        Box::pin(async move {
            let _stores=stores;
            let result=if request==b"release" {
                BlobHandle::release_all_async(&handles).await
            } else {Err(invalid("unknown blob lease command"))};
            let reply=match result {Ok(())=>crate::protocol::Response::ok(Value::Null),Err(error)=>crate::protocol::Response::error(&error)};
            serde_json::to_vec(&reply).expect("serializable blob lease response")
        })
    }
}
impl BlobHandle {
    pub fn release_service(self:&Arc<Self>)->Result<omni_native_runtime::service_abi::ExportedService> {
        Self::release_group_service(vec![self.clone()])
    }
    pub fn release_group_service(handles:Vec<Arc<Self>>)->Result<omni_native_runtime::service_abi::ExportedService> {
        let stores=handles.iter().map(|handle|handle.scope.store()).collect::<Result<Vec<_>>>()?;
        Ok(omni_native_runtime::service_abi::ExportedService::new(Arc::new(BlobLeaseService {handles,_stores:stores})))
    }
}
pub async fn release_service(service:Arc<omni_native_runtime::service_abi::NativeService>)->Result<()> {
    let reply=service.call(b"release").await.ok_or(DataFlowError::Stopping)?.map_err(DataFlowError::Transfer)?;
    match serde_json::from_slice::<crate::protocol::Response>(&reply)? {
        crate::protocol::Response::Ok {..}=>Ok(()),
        crate::protocol::Response::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
    }
}

/// One native localization transaction. Callers capture/deduplicate descriptors
/// before submission; retained holders still undergo full request/store checks.
pub struct MediaInput { pub uri: String, pub holder: Option<Arc<BlobHandle>> }
pub struct LocalizedMedia {
    pub values: Vec<(String, Arc<BlobHandle>)>,
    pub handles: Vec<Arc<BlobHandle>>,
}
impl BlobStore {
    pub async fn localize_async(self: &Arc<Self>, request: u64, inputs: Vec<MediaInput>) -> Result<LocalizedMedia> {
        let mut result = LocalizedMedia { values: Vec::with_capacity(inputs.len()), handles: Vec::new() };
        let operation = async {
            let mut imported_scope: Option<Arc<BlobHandle>> = None;
            let mut imports=Vec::new();
            for input in inputs {
                let reference = BlobRef::from_uri(&input.uri)?;
                if let Some(holder) = input.holder {
                    if let Some(retained) = holder.retain_for_async(self, request, &reference).await? {
                        let retained = Arc::new(retained);
                        result.handles.push(retained.clone());
                        result.values.push((input.uri, retained));
                        continue;
                    }
                }
                let scope = match &imported_scope {
                    Some(scope) => scope.clone(),
                    None => {
                        let scope = self.scope_handle_async(request).await?;
                        result.handles.push(scope.clone());
                        imported_scope = Some(scope.clone());
                        scope
                    }
                };
                let index=result.values.len();
                result.values.push((String::new(),scope.clone()));
                imports.push((index,scope,reference));
            }
            // Group by actual source authority/location, never model identity.
            let mut groups:Vec<Vec<(usize,Arc<BlobHandle>,BlobRef)>>=Vec::new();
            for item in imports {
                if let Some(group)=groups.iter_mut().find(|group|group.len()<batch::MAX_IMPORT_BATCH && batch::same_source(&group[0].2,&item.2) && group.iter().all(|member|member.2.source.name!=item.2.source.name)) {
                    group.push(item);
                } else {groups.push(vec![item]);}
            }
            let imported=omni_native_runtime::task::map_bounded(groups,4,|group| async move {
                let scope=group[0].1.clone();
                let _active=scope.active.enter().map_err(DataFlowError::Stale)?;
                let references=group.iter().map(|item|item.2.clone()).collect::<Vec<_>>();
                let values=scope.scope.import_batch_async(&references).await?;
                group.into_iter().zip(values).map(|((index,_,_),value)|value.to_uri().map(|uri|(index,uri))).collect::<Result<Vec<_>>>()
            }).await.map_err(|error|DataFlowError::Transfer(error.into()))?;
            let mut failure=None;
            for item in imported {
                match item {
                    Ok(values)=>for (index,uri) in values {result.values[index].0=uri;},
                    Err(error)=>if failure.is_none() {failure=Some(error);},
                }
            }
            failure.map_or(Ok(()),Err)
        }.await;
        if let Err(failure) = operation {
            // Do not return before every acquired holder has physically drained.
            if let Err(cleanup) = BlobHandle::release_all_async(&result.handles).await {
                return Err(DataFlowError::Transfer(format!("media import failed: {failure}; scope cleanup failed: {cleanup}")));
            }
            return Err(failure);
        }
        Ok(result)
    }
}
impl BlobHandle {
    pub async fn release_all_async(handles: &[Arc<Self>]) -> Result<()> {
        let mut failures = Vec::new();
        for handle in handles {
            if let Err(error) = handle.release_async().await { failures.push(error); }
        }
        match failures.len() {
            0 => Ok(()),
            1 => Err(failures.remove(0)),
            _ => Err(DataFlowError::Transfer(format!("media scope cleanup failed: {failures:?}"))),
        }
    }
}
