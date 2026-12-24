//! Bounded media imports over the shared multi-tensor MM protocol.
use super::*;

// Host IPC accepts at most 64 file descriptors; this also bounds temporary
// metadata and staging work independently of the size of a caller's tree.
pub(super) const MAX_IMPORT_BATCH: usize = 64;
pub(super) fn same_source(a: &BlobRef, b: &BlobRef) -> bool {
    let (a,b)=(&a.source,&b.source);
    a.owner==b.owner && a.request==b.request && a.endpoint==b.endpoint
        && a.remote_address==b.remote_address && a.allocation.location==b.allocation.location
}

impl BlobScope {
    async fn reserve_batch(&self,store:&BlobStore,sizes:&[usize])->Result<(Vec<Arc<StateMutex<Record>>>,u64,Vec<String>)> {
        let bytes=sizes.iter().try_fold(0usize,|total,item|total.checked_add(*item).ok_or_else(||invalid("media batch byte overflow")))?;
        let mut state=self.state.lock_async().await;
        Self::active(&state)?;store.check()?;store.charge(bytes)?;
        let operation=match store.client.next_operation_id(self.request) {
            Ok(value)=>value,Err(error)=>{store.used.fetch_sub(bytes,Ordering::AcqRel);return Err(error);}
        };
        let mut records=Vec::with_capacity(sizes.len());let mut names=Vec::with_capacity(sizes.len());
        for (index,bytes) in sizes.iter().copied().enumerate() {
            let name=format!("media-{}-{operation}-{index}",self.id);
            let record=Arc::new(StateMutex::new(Record {name:name.clone(),operation:Some(operation),reference:None,bytes,writer:None}));
            state.records.insert(name.clone(),record.clone());records.push(record);names.push(name);
        }
        Ok((records,operation,names))
    }
    async fn batch_operation(records:&[Arc<StateMutex<Record>>],operation:Option<u64>) {
        for record in records {record.lock_async().await.operation=operation;}
    }
    async fn batch_submitted(&self,store:&BlobStore,records:&[Arc<StateMutex<Record>>],result:Result<Value>)->Result<()> {
        match result {
            Ok(_)=>Ok(()),
            Err(error)=> {
                // A synchronous submission NotFound is rejected before admission
                // (source inspection precedes the operation-ledger commit).
                // It owns no native receipt; transport/unknown errors retain
                // the original records and physical completion obligations.
                if matches!(error,DataFlowError::Invalid(_)|DataFlowError::NotFound(_)|DataFlowError::Exhausted(_)|DataFlowError::Capacity(_)|DataFlowError::Cancelled|DataFlowError::Stale(_)) {
                    let mut state=self.state.lock_async().await;
                    for record in records {
                        let record=record.lock_async().await;
                        if state.records.remove(&record.name).is_some() {store.used.fetch_sub(record.bytes,Ordering::AcqRel);}
                    }
                }
                Err(error)
            }
        }
    }
    pub(super) async fn import_batch_async(&self,references:&[BlobRef])->Result<Vec<BlobRef>> {
        let _active=self.active.enter().map_err(DataFlowError::Stale)?;
        if references.is_empty() || references.len()>MAX_IMPORT_BATCH {return Err(invalid("media import batch bound"));}
        for reference in references {
            reference.validate()?;
            if !same_source(&references[0],reference) {return Err(invalid("media import batch source"));}
        }
        let store=self.store()?;let owner=store.client.owner()?;let source=&references[0].source;
        let local=source.endpoint==store.endpoint && source.owner.epoch==owner.epoch;
        if local {
            let names=references.iter().map(|r|r.source.name.clone()).collect::<Vec<_>>();
            let layouts=store.client.tensor_layouts_async(source.owner,source.request,&names).await?;
            for (reference,actual) in references.iter().zip(layouts) {
                if serde_json::from_value::<crate::tmp_param::blob::BlobAllocation>(actual["allocation"].clone())?!=reference.source.allocation
                    || serde_json::from_value::<crate::tmp_param::TmpBinding>(actual["binding"].clone())?!=reference.source.binding
                    || serde_json::from_value::<TensorSpec>(actual["spec"].clone())?!=reference.source.spec {
                    return Err(DataFlowError::Stale("media source physical identity changed".into()));
                }
            }
        } else if source.remote_address.is_none() {return Err(invalid("media source has no trusted remote transport"));}
        let (records,operation,names)=self.reserve_batch(&store,&references.iter().map(|r|r.byte_length).collect::<Vec<_>>()).await?;
        let request=if local {
            json!({"operation":if source.allocation.location.pool==store.pool {"alias_tensors"}else{"copy_tensors"},
                "owner":owner,"request":self.request,"operation_id":operation,"source":source.owner,"source_request":source.request,
                "names":references.iter().zip(&names).map(|(r,name)|(&r.source.name,name)).collect::<Vec<_>>(),
                "expected":references.iter().map(|r|&r.source.binding).collect::<Vec<_>>(),"pool":store.pool})
        } else {
            let selectors=references.iter().map(|r|json!({"resource":"tmp","owner":r.source.owner,"request":r.source.request,
                "name":r.source.name,"binding":r.source.binding,"spec":r.source.spec,"allocation":r.source.allocation})).collect::<Vec<_>>();
            json!({"operation":"remote_copy_tensors","owner":owner,"request":self.request,"operation_id":operation,
                "address":source.remote_address,"selectors":selectors,"names":names,"pool":store.pool})
        };
        self.batch_submitted(&store,&records,store.call("tmp",request).await).await?;
        store.wait(self.request,operation,false).await?;store.retire(self.request,operation).await?;
        Self::batch_operation(&records,None).await;
        let layouts=store.client.tensor_layouts_async(owner,self.request,&names).await?;
        let imported=references.iter().zip(names.iter().zip(layouts)).map(|(reference,(name,layout))| {
            let mut reference=reference.clone();
            reference.source=BlobSource {owner,request:self.request,name:name.clone(),binding:serde_json::from_value(layout["binding"].clone())?,
                allocation:serde_json::from_value(layout["allocation"].clone())?,spec:serde_json::from_value(layout["spec"].clone())?,
                endpoint:store.endpoint.clone(),remote_address:store.remote};
            reference.validate()?;Ok(reference)
        }).collect::<Result<Vec<_>>>()?;
        // Business owns content identity/integrity. Import retains the actual
        // MM binding and layout; it does not borrow/read/hash the payload.
        for (record,reference) in records.iter().zip(&imported) {record.lock_async().await.reference=Some(reference.clone());}
        Ok(imported)
    }
}

impl BlobScope {
    async fn put_batch_async(&self,items:&[(String,String,Vec<u8>,String)])->Result<Vec<BlobRef>> {
        let _active=self.active.enter().map_err(DataFlowError::Stale)?;
        if items.is_empty() || items.len()>MAX_IMPORT_BATCH {return Err(invalid("media staging batch bound"));}
        for (kind,mime,_,media_id) in items {
            validate_media_id(media_id)?;
            if !matches!(kind.as_str(),"image"|"video"|"audio") || !mime.starts_with(&format!("{kind}/")) || mime.len()>256 || mime.chars().any(char::is_control) {
                return Err(invalid("blob media type"));
            }
        }
        let store=self.store()?;let owner=store.client.owner()?;
        let sizes=items.iter().map(|(_,_,data,_)|data.len()).collect::<Vec<_>>();
        let specs=sizes.iter().map(|bytes|TensorSpec::contiguous(Dtype::U8,vec![*bytes])).collect::<Vec<_>>();
        let (records,operation,names)=self.reserve_batch(&store,&sizes).await?;
        let submitted=store.call("tmp",json!({"operation":"submit_tensor","owner":owner,"request":self.request,
            "operation_id":operation,"pool":store.pool,"names":names,"specs":specs})).await;
        let pending=submitted.as_ref().is_ok_and(|v|v["producer_pending"]==true);
        self.batch_submitted(&store,&records,submitted).await?;
        if pending {store.client.tensor_producer_layout_async(owner,self.request,operation).await?;}
        let mut grant=store.attach(self.request,operation,false).await?;
        unsafe {
            let views=grant.views()?;
            if views.len()!=items.len() || views.iter().zip(&sizes).any(|(view,bytes)|view.bytes!=(*bytes).max(1)) {
                return Err(invalid("blob batch write grant coverage"));
            }
            for (view,(_,_,data,_)) in views.iter().zip(items) {std::ptr::copy_nonoverlapping(data.as_ptr(),view.address as *mut u8,data.len());}
            grant.close_async().await?;
        }
        store.wait(self.request,operation,false).await?;store.retire(self.request,operation).await?;
        Self::batch_operation(&records,None).await;
        let layouts=store.client.tensor_layouts_async(owner,self.request,&names).await?;
        let mut result=Vec::with_capacity(items.len());
        for (((kind,mime,data,media_id),name),layout) in items.iter().zip(names).zip(layouts) {
            let reference=BlobRef {source:BlobSource {owner,request:self.request,name,binding:serde_json::from_value(layout["binding"].clone())?,
                allocation:serde_json::from_value(layout["allocation"].clone())?,spec:serde_json::from_value(layout["spec"].clone())?,
                endpoint:store.endpoint.clone(),remote_address:store.remote},kind:kind.clone(),mime_type:mime.clone(),byte_length:data.len(),media_id:media_id.clone()};
            reference.validate()?;result.push(reference);
        }
        for (record,reference) in records.iter().zip(&result) {record.lock_async().await.reference=Some(reference.clone());}
        Ok(result)
    }
}
impl BlobHandle {
    /// Stage a complete input list using bounded native tensor batches.
    /// Unsupported data URI forms preserve their existing passthrough values.
    pub async fn stage_data_uris_async(&self,inputs:Vec<(String,String)>)->Result<Vec<(String,bool)>> {
        let _active=self.active.enter().map_err(DataFlowError::Stale)?;
        let mut result=Vec::with_capacity(inputs.len());
        for inputs in inputs.chunks(MAX_IMPORT_BATCH) {
            let mut items=Vec::new();let mut positions=Vec::new();
            for (source,media_id) in inputs {
                validate_media_id(media_id)?;
                let index=result.len();
                match crate::tmp_param::blob::decode_data_uri(source)? {
                    Some((mime,data))=> {
                        let kind=mime.split('/').next().ok_or_else(||invalid("media MIME"))?.to_owned();
                        positions.push(index);items.push((kind,mime,data,media_id.clone()));result.push((String::new(),true));
                    },
                    None=>result.push((source.clone(),false)),
                }
            }
            if !items.is_empty() {
                let values=self.scope.put_batch_async(&items).await?;
                for (index,reference) in positions.into_iter().zip(values) {result[index].0=reference.to_uri()?;}
            }
        }
        Ok(result)
    }
}

pub(super) fn validate_media_id(value:&str)->Result<()> {
    if value.is_empty() || value.len()>1024 || value.chars().any(char::is_control) {
        return Err(invalid("media requires a nonempty business media_id (at most 1024 bytes)"));
    }
    Ok(())
}
