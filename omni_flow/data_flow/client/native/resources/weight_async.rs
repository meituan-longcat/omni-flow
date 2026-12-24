//! Asynchronous shared-weight loading. Uses the same Resources entries,
//! TensorWork, producer/read grants and completion ledger as startup loading.
use super::*;

impl NativeResources {
    async fn weight_view_async(&self,pool:&str,d:Option<u32>,layout:&Value,access:Access)->Result<Arc<ResourceView>> {
        if d.is_none() {
            self.view_async(pool,d,layout,Arc::new(StateMutex::new(Some(access))),0).await
        } else {
            // Device grants already retain their real IPC mappings. This path
            // only checks layout and constructs a view, with no further IO.
            self.weight_view(pool,d,layout,access)
        }
    }

    async fn cleanup_weight_attempt(&self,request:u64,ticket:Option<(&Value,&str,&Value)>)->Result<()> {
        self.rpc_async("transfer",json!({"operation":"cancel_request","owner":self.client.owner()?,"request":request})).await?;
        self.client.release_request_and_wait_async(request).await?;
        if let Some((key,pool,ticket))=ticket {
            // TensorWork may already have aborted the ticket after its real
            // fence. Only stale here means there is no remaining loading entry.
            match self.rpc_async("cpu_weight",json!({"operation":"abort_tensor","key":key,"pool":pool,"ticket":ticket})).await {
                Ok(_)|Err(DataFlowError::Stale(_))=>{},Err(error)=>return Err(error),
            }
        }
        Ok(())
    }

    async fn borrow_weight_owned(&self,pool:&str,name:&str,d:Option<u32>,layout:Value)->Result<Entry> {
        let key=self.key(name);let request=self.client.next_request_id()?;
        let operation=self.client.next_operation_id(request)?;
        let result=async {
            self.rpc_async("transfer",json!({"operation":"begin_request","owner":self.client.owner()?,"request":request})).await?;
            self.rpc_async("cpu_weight",json!({"operation":"borrow_tensor","owner":self.client.owner()?,"request":request,"operation_id":operation,"key":key,"pool":pool,"spec":layout["spec"]})).await?;
            let access=Access::attach_async(&self.client,request,operation,d,true).await?;
            let view=self.weight_view_async(pool,d,&layout,access).await?;
            Ok(Entry {view,request,operation,access_state:EntryAccess::Reading,key:key.clone(),pool:pool.into()})
        }.await;
        if result.is_err() {self.cleanup_weight_attempt(request,None).await?;}
        result
    }

    pub(super) async fn alloc_shared_weight_owned(&self,name:&str,spec:TensorSpec,device_name:&str)->Result<(ResourceTensor,bool)> {
        let pool=self.pool_name(device_name,true)?;let d=device(device_name)?;
        self.check()?;let cell=self.entry(&pool,name)?;let mut cached=cell.lock_async().await;self.check()?;
        if let Some(entry)=cached.as_ref() {
            if entry.view.spec!=spec {return Err(invalid("shared weight layout mismatch"));}
            return Ok((ResourceTensor {view:entry.view.clone(),output_name:None,peer_capabilities:vec![],allocation_index:0},!entry.access_state.is_reading()));
        }
        let key=self.key(name);
        let layout=self.rpc_async("cpu_weight",json!({"operation":"lookup_tensor","key":key,"pool":pool})).await?;
        if !layout.is_null() {
            let actual:TensorSpec=serde_json::from_value(layout["spec"].clone())?;
            if actual!=spec {return Err(invalid("shared weight layout mismatch"));}
            let entry=self.borrow_weight_owned(&pool,name,d,layout).await?;
            let view=entry.view.clone();*cached=Some(entry);
            return Ok((ResourceTensor {view,output_name:None,peer_capabilities:vec![],allocation_index:0},false));
        }
        let lock=self.load_lock(&pool);let held=lock.lock_async().await;
        let (scope,_,token)=held.as_ref().ok_or_else(||invalid("acquire the per-device load lock before allocating weights"))?;
        if *scope!=self.load_scope {return Err(invalid("device load lock scope mismatch"));}
        let request=self.client.next_request_id()?;let operation=self.client.next_operation_id(request)?;
        let mut ticket=None;
        let result=async {
            self.rpc_async("transfer",json!({"operation":"begin_request","owner":self.client.owner()?,"request":request})).await?;
            ticket=Some(self.rpc_async("cpu_weight",json!({"operation":"begin_tensor","token":token,"key":key,"pool":pool,"spec":spec})).await?["ticket"].clone());
            self.rpc_async("cpu_weight",json!({"operation":"submit_tensor","owner":self.client.owner()?,"request":request,"operation_id":operation,"key":key,"pool":pool,"ticket":ticket.as_ref().unwrap(),"spec":spec})).await?;
            let layout=self.rpc_async("cpu_weight",json!({"operation":"producer_layout","owner":self.client.owner()?,"request":request,"operation_id":operation})).await?["views"][0].clone();
            let access=Access::attach_async(&self.client,request,operation,d,false).await?;
            self.weight_view_async(&pool,d,&layout,access).await
        }.await;
        let view=match result {
            Ok(view)=>view,
            Err(error)=>{
                self.cleanup_weight_attempt(request,ticket.as_ref().map(|ticket|(&key,pool.as_str(),ticket))).await?;
                return Err(error);
            }
        };
        *cached=Some(Entry {view:view.clone(),request,operation,access_state:EntryAccess::Writing,key,pool});
        Ok((ResourceTensor {view,output_name:None,peer_capabilities:vec![],allocation_index:0},true))
    }

    pub(super) async fn mark_shared_weight_loaded_owned(&self,name:&str,device_name:&str,stream:Option<u64>)->Result<()> {
        let pool=self.pool_name(device_name,true)?;self.check()?;
        let cell=self.entry(&pool,name)?;let mut cached=cell.lock_async().await;self.check()?;
        let entry=cached.as_mut().ok_or_else(||invalid("weight has no local producer"))?;
        if entry.access_state.is_reading() {return Ok(());}
        let mut access=entry.view.access.lock_async().await;
        access.as_mut().ok_or_else(||invalid("weight producer closed"))?.finish_async(stream).await?;
        self.wait_terminal_async(entry.request,entry.operation,false).await?;
        let operation=self.client.next_operation_id(entry.request)?;
        self.rpc_async("cpu_weight",json!({"operation":"borrow_tensor","owner":self.client.owner()?,"request":entry.request,"operation_id":operation,"key":entry.key,"pool":entry.pool,"spec":entry.view.spec})).await?;
        *access=Some(Access::attach_async(&self.client,entry.request,operation,entry.view.device,true).await?);
        entry.operation=operation;entry.access_state=EntryAccess::Reading;Ok(())
    }
}
