//! Immutable output visibility is separate from the enclosing producer's finish.
use super::*;

// Operation IDs are unique within the request; the index distinguishes views
// in a batch. Keep the diagnostic prefix within the public 480-byte name bound.
pub(super) fn snapshot_name(name:&str,operation:u64,index:Option<usize>)->String {
    let suffix=match index {
        Some(index)=>format!(":completed:{operation}:{index}"),
        None=>format!(":completed:{operation}"),
    };
    let mut end=name.len().min(480-suffix.len());
    while !name.is_char_boundary(end) {end-=1;}
    format!("{}{suffix}",&name[..end])
}


impl NativeResources {
    /// Publish completed immutable views, retaining their original write owners.
    /// The caller has joined CPU work; CUDA views use the actual producer stream.
    /// No participant may modify a published view again.
    pub(crate) async fn publish_tmp_views_owned(&self,request:u64,views:Vec<(String,TensorSpec)>,
        stream:Option<u64>)->Result<Vec<Value>> {
        self.check()?;
        if views.is_empty() || views.len()>256 {return Err(invalid("completed output batch count"));}
        let selected={let state=self.state.lock();views.iter().map(|(name,spec)| {
            let key=(request,name.clone());
            let physical=if state.tmp.contains_key(&key) {name.clone()}else {
                state.aliases.get(&key).cloned().unwrap_or_else(||name.clone())
            };
            let cell=state.tmp.get(&(request,physical.clone())).cloned()
                .ok_or_else(||invalid("completed output not allocated"))?;
            Ok((physical,spec.clone(),cell))
        }).collect::<Result<Vec<_>>>()?};
        let mut cells=selected.iter().map(|(name,_,cell)|(name.clone(),cell.clone())).collect::<Vec<_>>();
        cells.sort_by(|a,b|a.0.cmp(&b.0));cells.dedup_by(|a,b|a.0==b.0);
        let mut entries=Vec::new();for (_,cell) in &cells {entries.push(cell.lock_async().await);}
        let owner=self.client.owner()?;
        let mut sources=vec![Value::Null;selected.len()];
        let mut groups=std::collections::BTreeMap::<u64,Vec<(usize,usize,TensorSpec)>>::new();
        for (index,(name,spec,_)) in selected.iter().enumerate() {
            let slot=cells.binary_search_by(|(candidate,_)|candidate.cmp(name)).unwrap();
            let entry=entries[slot].as_ref().ok_or_else(||invalid("completed output released"))?;
            spec.validate(entry.view.bytes)?;
            if spec.offset<entry.view.spec.offset || spec.span_end()?>entry.view.spec.span_end()? {
                return Err(invalid("completed output view escapes its allocation"));
            }
            if let Some((_,source))=entry.view.published_views.lock().iter().find(|(published,_)|published==spec) {
                sources[index]=source.clone();continue;
            }
            if entry.access_state!=EntryAccess::Writing {
                let layout=self.describe_tmp_view_async(request,name,&entry.view).await?;
                let mut descriptor=json!({"owner":owner,"request":request,"name":name,"binding":layout["binding"],
                    "allocation":layout["allocation"],"spec":layout["spec"],"view":spec,"endpoint":self.endpoint,"remote_address":self.remote_address});
                if layout.get("compact").and_then(Value::as_bool).unwrap_or(false) {
                    descriptor["compact"]=Value::Bool(true);
                }
                if let Some(key)=entry.view.cache_key.lock().as_deref() {
                    descriptor["cache_key"]=Value::String(view_cache_key(key,&entry.view.spec,spec));
                }
                sources[index]=descriptor;
                continue;
            }
            groups.entry(entry.operation).or_default().push((index,slot,spec.clone()));
        }
        for (producer,items) in groups {
            let entry=entries[items[0].1].as_ref().unwrap();
            let mut access=entry.view.access.lock_async().await;
            access.as_mut().ok_or_else(||invalid("completed output producer closed"))?.checkpoint_async(stream).await?;
            let operation=self.client.next_operation_id(request)?;
            let named=items.iter().map(|(index,slot,spec)| {
                let entry=entries[*slot].as_ref().unwrap();
                (entry.view.allocation_index,snapshot_name(&cells[*slot].0,operation,Some(*index)),spec.clone())
            }).collect::<Vec<_>>();
            let published=self.rpc_async("tmp",json!({"operation":"publish_completed_tensors","owner":owner,
                "request":request,"producer":producer,"operation_id":operation,"items":named})).await?;
            let bindings=published["bindings"].as_array().filter(|v|v.len()==items.len())
                .ok_or_else(||invalid("completed output binding coverage"))?;
            let layouts=published["views"].as_array().filter(|v|v.len()==items.len())
                .ok_or_else(||invalid("completed output layout coverage"))?;
            for (((index,slot,spec),(_,name,_)),(binding,layout)) in items.iter().zip(&named).zip(bindings.iter().zip(layouts)) {
                let held=&entries[*slot].as_ref().unwrap().view;
                let identity:omni_flow_data_flow_v2::tmp_param::TmpBinding=serde_json::from_value(binding.clone())?;
                if identity.owner!=owner || identity.name!=format!("\0{request}:{name}") || identity.generation==0
                    || layout["allocation"]!=held.allocation || layout["spec"]!=serde_json::to_value(spec)? {
                    return Err(DataFlowError::Stale("completed output descriptor differs from original producer".into()));
                }
                self.state.lock().aliases.insert((request,name.clone()),name.clone());
                let mut descriptor=json!({"owner":owner,"request":request,"name":name,"binding":binding,
                    "allocation":layout["allocation"],"spec":spec,"view":spec,"compact":true,"endpoint":self.endpoint,"remote_address":self.remote_address});
                if let Some(key)=held.cache_key.lock().as_deref() {
                    descriptor["cache_key"]=Value::String(view_cache_key(key,&held.spec,spec));
                }
                sources[*index]=descriptor;
                held.published_views.lock().push((spec.clone(),sources[*index].clone()));
            }
        }
        Ok(sources)
    }
}
