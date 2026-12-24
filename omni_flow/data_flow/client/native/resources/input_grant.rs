//! Reuse an existing immutable Host read only after the original MM alias
//! transaction has validated the source binding and published independent names.
use super::*;

struct ViewHold {view:Arc<ResourceView>}
impl ViewHold {
    // The caller holds the original entry and Access gates. Shutdown cannot
    // pass its all-view preflight between validation and this increment.
    fn acquire(view:&Arc<ResourceView>)->Self {
        view.views.fetch_add(1,Ordering::AcqRel);Self {view:view.clone()}
    }
}
impl Drop for ViewHold {
    fn drop(&mut self) {self.view.views.fetch_sub(1,Ordering::AcqRel);}
}
struct Candidate {hold:ViewHold,operation:u64,layout:Value,requested:TensorSpec}

impl NativeResources {
    /// Unsupported or mismatched inputs retain the original materialization
    /// path. A positive match authorizes sharing only the existing physical
    /// grant; canonical alias publication still validates every binding.
    pub(super) async fn try_materialize_input_grants(&self,request:u64,sources:&[Value],names:&[String],device_name:&str)
        ->Result<Option<Vec<Value>>> {
        if device(device_name)?.is_some() || sources.is_empty() || sources.len()!=names.len() || sources.len()>256 {
            return Ok(None);
        }
        let owner=self.client.owner()?;let owner_json=serde_json::to_value(owner)?;
        let pool=self.pool_name(device_name,false)?;
        if names.iter().collect::<std::collections::HashSet<_>>().len()!=names.len() {return Ok(None);}
        let mut candidates=Vec::with_capacity(sources.len());
        for (source,name) in sources.iter().zip(names) {
            if source["endpoint"].as_str()!=Some(&self.endpoint) || source["owner"]!=owner_json
                || source["request"].as_u64()!=Some(request)
                || source["allocation"]["location"]["pool"].as_str()!=Some(&pool) {return Ok(None);}
            let Some(source_name)=source["name"].as_str() else {return Ok(None);};
            if source_name==name {return Ok(None);}
            let cell={self.state.lock().tmp.get(&(request,source_name.into())).cloned()};
            let Some(cell)=cell else {return Ok(None);};
            let cached=cell.lock_async().await;self.check()?;
            let Some(entry)=cached.as_ref().filter(|entry|entry.access_state.is_reading() && entry.request==request
                && entry.pool==pool && entry.view.device.is_none() && entry.view.mapping.is_some()) else {return Ok(None);};
            let access=entry.view.access.lock_async().await;
            let Some(access)=access.as_ref().filter(|access| !access.finished && !access.recorded
                && matches!(&access.backend,Backend::Host(grant) if grant.read_only())) else {return Ok(None);};
            if access.lengths.get(entry.view.allocation_index).copied()!=Some(entry.view.bytes) {return Ok(None);}
            let layout=entry.view.read_layout.lock().clone();
            let Some(layout)=layout.filter(|layout| !layout["binding"].is_null()
                && layout["binding"]==source["binding"] && layout["allocation"]==source["allocation"]
                && layout["spec"]==source["spec"]) else {return Ok(None);};
            let Ok(requested)=serde_json::from_value::<TensorSpec>(source["view"].clone()) else {return Ok(None);};
            if requested.validate(entry.view.bytes).is_err() || requested.offset<entry.view.spec.offset
                || requested.span_end()?>entry.view.spec.span_end()? {return Ok(None);}
            candidates.push(Candidate {hold:ViewHold::acquire(&entry.view),operation:entry.operation,layout,requested});
        }
        self.check()?;
        let operation=self.client.next_operation_id(request)?;
        let pairs=sources.iter().zip(names).map(|(source,name)|json!([source["name"],name])).collect::<Vec<_>>();
        let expected=sources.iter().map(|source|source["binding"].clone()).collect::<Vec<_>>();
        let submitted=self.rpc_async("tmp",json!({"operation":"alias_tensors","owner":owner,"request":request,
            "operation_id":operation,"source":owner,"source_request":request,"names":pairs,"expected":expected,"pool":pool,"auto_retire":true})).await?;
        // This remains the original physical operation and retired receipt.
        // A failed/unknown submission remains on the request's normal cleanup
        // ledger; do not infer that a transport error means no alias exists.
        let status=if let Some(status)=Self::terminal_status_from_reply(&submitted,operation,false)? {
            if !submitted.get("retired").and_then(Value::as_bool).unwrap_or(false) {
                self.retire_materialized_tmp_async(request,operation).await?;
            }
            status
        } else {
            self.wait_and_retire_tmp_async(request,operation).await?
        };
        let installed:Result<Vec<Value>>=async {
            self.check()?;
            if status["cancel_requested"]==true {return Err(DataFlowError::Cancelled);}
            let receipt=&status["receipt"];
            let bindings=receipt["bindings"].as_array().ok_or_else(||invalid("alias receipt bindings"))?;
            let views=receipt["views"].as_array().ok_or_else(||invalid("alias receipt views"))?;
            if bindings.len()!=sources.len() || views.len()!=sources.len() {return Err(invalid("alias receipt coverage"));}
            let mut prepared=Vec::with_capacity(names.len());let mut output=Vec::with_capacity(names.len());
            for (((candidate,name),binding),view) in candidates.iter().zip(names).zip(bindings).zip(views) {
                // Receipt bindings identify newly published names, never an
                // old binding relabelled by the client. Scoped names use the
                // canonical Tmp named-tensor wire encoding.
                let parsed:omni_flow_data_flow_v2::tmp_param::TmpBinding=serde_json::from_value(binding.clone())?;
                if parsed.owner!=owner || parsed.name!=format!("\0{request}:{name}") || parsed.generation==0
                    || binding==&candidate.layout["binding"]
                    || view["allocation"]!=candidate.layout["allocation"] || view["spec"]!=candidate.layout["spec"] {
                    return Err(DataFlowError::Stale("alias receipt differs from held Host read".into()));
                }
                let original=&candidate.hold.view;
                let compact=view.get("compact").and_then(Value::as_bool).unwrap_or(false);
                let mut layout=json!({"binding":binding,"allocation":view["allocation"],"spec":view["spec"]});
                if compact {layout["compact"]=Value::Bool(true);}
                let resource=Arc::new(ResourceView {allocation_index:original.allocation_index,allocation:original.allocation.clone(),
                    mapping:original.mapping.clone(),_retained:None,address:original.address,spec:original.spec.clone(),
                    offset:original.offset,bytes:original.bytes,device:None,views:AtomicUsize::new(0),pid:original.pid,
                    access:original.access.clone(),read_layout:Mutex::new(Some(layout)),published_views:Mutex::new(Vec::new()),
                    cache_key:Mutex::new(original.cache_key.lock().clone())});
                prepared.push((resource,candidate.operation));
                let mut descriptor=json!({"owner":owner,"request":request,"name":name,"binding":binding,
                    "allocation":view["allocation"],"spec":view["spec"],"view":candidate.requested,
                    "endpoint":self.endpoint,"remote_address":self.remote_address});
                if compact {descriptor["compact"]=Value::Bool(true);}
                if let Some(key)=original.cache_key.lock().as_deref() {
                    descriptor["cache_key"]=Value::String(view_cache_key(key,&original.spec,&candidate.requested));
                }
                output.push(descriptor);
            }
            let mut order=(0..names.len()).collect::<Vec<_>>();order.sort_by_key(|index|&names[*index]);
            let ordered=order.iter().map(|index|names[*index].clone()).collect::<Vec<_>>();
            let cells=self.tmp_entries(request,&ordered)?;let mut entries=Vec::with_capacity(cells.len());
            for cell in &cells {entries.push(cell.lock_async().await);}
            self.check()?;
            if entries.iter().any(|entry|entry.is_some()) {return Err(DataFlowError::Busy("input alias already has a local view".into()));}
            // Original holds remain live until every replacement entry is
            // installed. All aliases stay in this same numeric request, whose
            // cleanup checks all view counters before finishing shared Access.
            let mut accesses=prepared.iter().map(|(view,_)|view.access.clone()).collect::<Vec<_>>();
            accesses.sort_by_key(|access|Arc::as_ptr(access) as usize);
            accesses.dedup_by(|a,b|Arc::ptr_eq(a,b));
            let mut grants=Vec::with_capacity(accesses.len());
            for access in &accesses {grants.push(access.lock_async().await);}
            if grants.iter().any(|access|access.as_ref().is_none_or(|access|access.finished || access.recorded
                || !matches!(&access.backend,Backend::Host(grant) if grant.read_only()))) {
                return Err(DataFlowError::Stale("held Host input grant closed".into()));
            }
            for ((entry,cell),index) in entries.iter_mut().zip(&cells).zip(order) {
                let (view,read_operation)=&prepared[index];
                cell.publish(*read_operation,view);
                **entry=Some(Entry {view:view.clone(),request,operation:*read_operation,access_state:EntryAccess::Reading,key:Value::Null,pool:pool.clone()});
            }
            Ok(output)
        }.await;
        match installed {
            Ok(output)=> {
                if omni_flow_data_flow_v2::sdk::history_diagnostics::enabled() {
                    for _ in &output {omni_flow_data_flow_v2::sdk::history_diagnostics::observe("input.alias_grant_reused",request,operation,Duration::ZERO,true);}
                }
                Ok(Some(output))
            },
            Err(error)=> {
                // The alias operation is confirmed terminal. Only these fresh
                // target names are eligible for rollback; source names stay.
                self.rpc_async("tmp",json!({"operation":"release_names","owner":owner,"request":request,"names":names})).await
                    .map_err(|cleanup|DataFlowError::Transfer(format!("{error}; input alias rollback: {cleanup}")))?;
                Err(error)
            },
        }
    }
}
