//! Original resource-owner pool mappings. This is the cache formerly held by
//! NativeResources; all admission and retirement remain original MM operations.
use super::{RpcClient,NativePool,wait_operation_async};
use crate::{memory::RetainedHostMapping,service::protocol::PoolAttach,types::{Result,DataFlowError}};
use omni_native_runtime::io::{StateMutex,Notify};
use std::{collections::HashMap,sync::{Arc,atomic::{AtomicBool,AtomicUsize,Ordering}},time::Duration};
use serde_json::json;

pub struct NativePoolOwner {
    pub pool:StateMutex<NativePool>,pub request:u64,operation:u64,client:Arc<RpcClient>,
    retiring:AtomicBool,joined:AtomicBool,borrows:AtomicUsize,changed:Notify,close_gate:StateMutex<()>,pid:u32,
    host_info:std::sync::OnceLock<(usize,usize,u64,u64)>,
}
struct Borrow {owner:Arc<NativePoolOwner>}
impl Drop for Borrow {fn drop(&mut self) {if self.owner.pid==std::process::id() {self.owner.borrows.fetch_sub(1,Ordering::SeqCst);self.owner.changed.notify_waiters();}}}
impl NativePoolOwner {
    async fn attach(client:Arc<RpcClient>,request:u64,operation:u64,pool:String,ordinal:Option<u32>)->Result<Arc<Self>> {
        let owner=client.owner()?;
        client.call_async(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":request,"mappings":[{"operation":operation,"pool":pool}]}})).await?;
        let mapped=unsafe {NativePool::attach_async(client.socket(),&PoolAttach {owner,request,operation,pool},ordinal.unwrap_or(0),Duration::from_secs(30)).await?};
        if mapped.device()!=ordinal {return Err(DataFlowError::Invalid("registered resource pool device mismatch".into()));}
        Ok(Arc::new(Self {pool:StateMutex::new(mapped),request,operation,client,retiring:AtomicBool::new(false),joined:AtomicBool::new(false),borrows:AtomicUsize::new(0),changed:Notify::new(),close_gate:StateMutex::new(()),pid:std::process::id(),host_info:std::sync::OnceLock::new()}))
    }
    pub async fn borrow_host(self:&Arc<Self>)->Result<RetainedHostMapping> {
        self.client.owner()?;
        if let Some(&(address,bytes,device,inode)) = self.host_info.get() {
            self.borrows.fetch_add(1,Ordering::SeqCst);
            if self.retiring.load(Ordering::SeqCst) {
                self.borrows.fetch_sub(1,Ordering::SeqCst);
                self.changed.notify_waiters();
                return Err(DataFlowError::Stopping);
            }
            return Ok(RetainedHostMapping {address,bytes,device,inode,owner:Arc::new(Borrow {owner:self.clone()})});
        }
        let mut pool=self.pool.lock_async().await;
        if self.retiring.load(Ordering::SeqCst) {return Err(DataFlowError::Stopping);}
        let (address,bytes,device,inode)=unsafe {pool.host_mapping()?};
        let _ = self.host_info.set((address,bytes,device,inode));
        self.borrows.fetch_add(1,Ordering::SeqCst);
        Ok(RetainedHostMapping {address,bytes,device,inode,owner:Arc::new(Borrow {owner:self.clone()})})
    }
    /// Borrow release proves its original Host grant has joined all accesses.
    /// Unknown CPU/GPU access fences retain their borrow. After an explicit
    /// joined grant close invalidates its views, its local mapping borrow may
    /// retire before D delivery; the original producer D remains a separate MM
    /// slot-retirement obligation. No timeout fabricates either completion.
    pub async fn close_and_join(&self)->Result<()> {
        self.client.owner()?;
        let _closing=self.close_gate.lock_async().await;
        if self.joined.load(Ordering::Acquire) {return Ok(());}
        {let _pool=self.pool.lock_async().await;self.retiring.store(true,Ordering::SeqCst);}
        loop {let notified=self.changed.notified();if self.borrows.load(Ordering::SeqCst)==0 {break;}notified.await;}
        unsafe {self.pool.lock_async().await.close_async(true).await?;}
        let owner=self.client.owner()?;
        match wait_operation_async(&self.client,owner,self.request,self.operation).await {
            Ok(value) if value["state"].as_str()==Some("pool_closed")=>{},
            Err(DataFlowError::Cancelled)=>{},
            Err(DataFlowError::Stale(_))=>{self.client.wait_request_release_async(owner,self.request).await?;},
            Err(error)=>return Err(error),
            Ok(_)=>return Err(DataFlowError::Invalid("pool close lacks original mapping completion".into())),
        }
        self.joined.store(true,Ordering::Release);Ok(())
    }
}
enum MappingState {Empty,Starting {request:u64},Ready(Arc<NativePoolOwner>),FailedRetirement {request:u64,cause:String}}
type Cell=Arc<StateMutex<MappingState>>;
pub struct NativePoolRegistry {client:Arc<RpcClient>,cells:parking_lot::Mutex<HashMap<String,Cell>>,ready_hosts:parking_lot::Mutex<HashMap<String,Arc<NativePoolOwner>>>,retiring:AtomicBool,close_gate:StateMutex<()>}
impl NativePoolRegistry {
    pub fn new(client:Arc<RpcClient>)->Arc<Self> {
        let registry = Arc::new(Self {client:client.clone(),cells:Default::default(),ready_hosts:Default::default(),retiring:AtomicBool::new(false),close_gate:StateMutex::new(())});
        client.register_pool_registry(&registry);
        registry
    }
    pub fn validate_client(&self,client:&Arc<RpcClient>)->Result<()> {
        if !Arc::ptr_eq(&self.client,client) || self.client.owner()?!=client.owner()? || self.client.socket()!=client.socket() {return Err(DataFlowError::Invalid("pool mappings require the original resource client/owner/socket".into()));}Ok(())
    }
    /// The cold attach owns the original MM request through retirement even if
    /// its observer is dropped. Warm lookups do not enqueue continuation work.
    pub async fn mapping(self:&Arc<Self>,pool:&str,ordinal:Option<u32>)->Result<Arc<NativePoolOwner>> {
        self.client.owner()?;
        if ordinal.is_none() && !self.retiring.load(Ordering::Acquire) {
            if let Some(cached) = self.ready_hosts.lock().get(pool).cloned() {
                return Ok(cached);
            }
        }
        let cell=self.cells.lock().entry(pool.into()).or_insert_with(||Arc::new(StateMutex::new(MappingState::Empty))).clone();
        {
            let cached=cell.lock_async().await;
            if self.retiring.load(Ordering::Acquire) {return Err(DataFlowError::Stopping);}
            match &*cached {
                MappingState::Ready(mapping)=>{
                    if mapping.pool.lock_async().await.device()!=ordinal {return Err(DataFlowError::Invalid("registered resource pool device mismatch".into()));}
                    return Ok(mapping.clone());
                },
                MappingState::FailedRetirement {request,cause}=>return Err(DataFlowError::Quarantined(format!("original pool mapping request {request} remains unretired: {cause}"))),
                MappingState::Starting {request}=>return Err(DataFlowError::Quarantined(format!("original pool mapping request {request} has an incomplete setup"))),
                MappingState::Empty=>{},
            }
        }
        let registry=self.clone();let pool=pool.to_owned();
        omni_native_runtime::task::submit_owned(async move {registry.mapping_cold(&pool,ordinal).await})
            .map_err(|error|DataFlowError::Invalid(error.into()))?.await
            .ok_or_else(||DataFlowError::Quarantined("original pool mapping setup did not complete; resource close retains its request".into()))?
    }
    async fn mapping_cold(&self,pool:&str,ordinal:Option<u32>)->Result<Arc<NativePoolOwner>> {
        self.client.owner()?;
        let cell=self.cells.lock().entry(pool.into()).or_insert_with(||Arc::new(StateMutex::new(MappingState::Empty))).clone();
        let mut cached=cell.lock_async().await;
        if self.retiring.load(Ordering::Acquire) {return Err(DataFlowError::Stopping);}
        match &*cached {
            MappingState::Ready(mapping)=>{
                if mapping.pool.lock_async().await.device()!=ordinal {return Err(DataFlowError::Invalid("registered resource pool device mismatch".into()));}
                return Ok(mapping.clone());
            },
            MappingState::FailedRetirement {request,cause}=>return Err(DataFlowError::Quarantined(format!("original pool mapping request {request} remains unretired: {cause}"))),
            MappingState::Starting {request}=>return Err(DataFlowError::Quarantined(format!("original pool mapping request {request} has an incomplete setup"))),
            MappingState::Empty=>{},
        }
        let owner=self.client.owner()?;let request=self.client.next_request_id()?;
        // Record before any MM await. A panic cannot make a later lookup
        // invent another registration or hide this request from close.
        *cached=MappingState::Starting {request};
        let result=async {
            self.client.call_async(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":request}})).await?;
            let operation=self.client.next_operation_id(request)?;
            NativePoolOwner::attach(self.client.clone(),request,operation,pool.into(),ordinal).await
        }.await;
        match result {
            Ok(mapping)=>{
                *cached=MappingState::Ready(mapping.clone());
                if ordinal.is_none() {
                    self.ready_hosts.lock().insert(pool.into(), mapping.clone());
                }
                Ok(mapping)
            },
            Err(error)=>{
                let cancelled=self.client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request","owner":owner,"request":request}})).await;
                match self.client.release_request_and_wait_async(request).await {
                    Ok(_)=>{*cached=MappingState::Empty;Err(error)},
                    Err(cleanup)=>{
                        let cause=format!("mapping failed: {error}; cancellation error: {:?}; original retirement: {cleanup}",cancelled.err().map(|error|error.to_string()));
                        *cached=MappingState::FailedRetirement {request,cause:cause.clone()};
                        Err(DataFlowError::Quarantined(format!("original pool mapping request {request} remains unretired: {cause}")))
                    },
                }
            },
        }
    }
    pub async fn close(&self)->Result<()> {
        self.client.owner()?;
        let _closing=self.close_gate.lock_async().await;
        self.retiring.store(true,Ordering::Release);
        self.ready_hosts.lock().clear();
        let cells=self.cells.lock().values().cloned().collect::<Vec<_>>();
        for cell in cells {
            let mut cached=cell.lock_async().await;
            match &*cached {
                MappingState::Ready(mapping)=>{mapping.close_and_join().await?;self.client.release_request_and_wait_async(mapping.request).await?;},
                MappingState::Starting {request}=>{
                    let owner=self.client.owner()?;
                    let _=self.client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request","owner":owner,"request":request}})).await;
                    self.client.release_request_and_wait_async(*request).await?;
                },
                MappingState::FailedRetirement {request,cause}=>{
                    if let Err(error)=self.client.wait_request_release_async(self.client.owner()?,*request).await {
                        return Err(DataFlowError::Quarantined(format!("original pool mapping request {request} remains unretired: {cause}; {error}")));
                    }
                },
                MappingState::Empty=>{},
            }
            *cached=MappingState::Empty;
        }
        Ok(())
    }
}
