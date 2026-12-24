//! Terminal output reads retain the existing grant through the physical copy.
use super::*;
use omni_flow_data_flow_v2::{sdk::output::{Read,encode_read_reply},memory::{TensorReadPlan,ExternalTensorRead,ExternalTensorWrite}};
use omni_native_runtime::service_abi::{Service,ServiceFuture};
use omni_flow_data_flow_v2::sdk::history_diagnostics::Timer;
pub(super) struct OutputService(pub(super) NativeResources);
impl Service for OutputService {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::NATIVE}
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let queued=request.starts_with(omni_flow_data_flow_v2::sdk::output::dense::DENSE_OUTPUT)
            .then(||Timer::wall(0,0,"output.dense.call_queue"));
        let resources=self.0.clone();Box::pin(async move {
            if request.starts_with(omni_flow_data_flow_v2::sdk::output::dense::DENSE_OUTPUT) {
                queued.unwrap().finish(true);
                let result=async {
                    let queued=Timer::wall(0,0,"output.dense.decode_queue");
                    let input=omni_native_runtime::task::submit_cpu(move|| {
                        queued.finish(true);
                        let diagnostic=Timer::sync(0,0,"output.dense.decode").with_work_bytes(request.len());
                        let result=omni_flow_data_flow_v2::sdk::output::dense::decode_dense(&request);
                        diagnostic.finish(result.is_ok());result
                    })
                        .map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??;
                    let request=resources.client.resolve_named_request(&input.request,input.session.as_deref())?;
                    resources.publish_dense_outputs_owned(request,input.tensors).await
                }.await;
                return serde_json::to_vec(&result.map_err(|e:DataFlowError|e.to_string())).expect("dense output publication reply");
            }
            if request.iter().copied().find(|b|!b.is_ascii_whitespace())==Some(b'{') {
                let value:std::result::Result<Value,_>=serde_json::from_slice(&request);
                if value.as_ref().ok().and_then(|v|v.get("operation")).and_then(Value::as_str)==Some("read_scoped") {
                    let result=async {
                        let input:omni_flow_data_flow_v2::sdk::output::ScopedReads=serde_json::from_value(value?)?;
                        if input.version!=1 || input.reads.len()>16 || input.reads.iter().any(|r|r.count.is_none_or(|n|n>32768)) {
                            return Err(invalid("invalid scoped output read"));
                        }
                        let request=resources.client.resolve_named_request(&input.request,input.session.as_deref())?;
                        resources.read_scoped_outputs_binary_owned(request,input.reads).await
                    }.await;
                    return encode_read_reply(result);
                }
            }
            if request.iter().copied().find(|b|!b.is_ascii_whitespace())==Some(b'{') {
                let result=async {
                    let request=omni_native_runtime::task::submit_cpu(move||serde_json::from_slice::<omni_flow_data_flow_v2::sdk::output::ConcatenateRows>(&request))
                        .map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??;
                    resources.concatenate_output_rows(request).await
                }.await;
                return serde_json::to_vec(&result.map_err(|e:DataFlowError|e.to_string())).expect("row concatenation reply");
            }
            let result=async {
                let reads:Vec<Read>=serde_json::from_slice(&request)?;
                if reads.len()>16 || reads.iter().any(|r|r.count.is_none_or(|n|n>32768)) {
                    return Err(invalid("output service requires bounded binary windows"));
                }
                resources.read_outputs_binary_owned(reads).await
            }.await;
            encode_read_reply(result)
        })
    }
}
struct PhysicalRead {reader:ExternalTensorRead,view:Arc<ResourceView>}
impl Drop for PhysicalRead {
    fn drop(&mut self) {
        if self.reader.physical_joined() {self.view.views.fetch_sub(1,Ordering::AcqRel);}
        else {std::mem::forget(self.view.clone());} // Unknown DMA retains storage and blocks release.
    }
}
struct PhysicalWrite {writer:ExternalTensorWrite,view:Arc<ResourceView>}
impl Drop for PhysicalWrite {
    fn drop(&mut self) {
        if self.writer.physical_joined() {self.view.views.fetch_sub(1,Ordering::AcqRel);}
        else {std::mem::forget(self.view.clone());}
    }
}
impl NativeResources {
    /// The accepted service Future owns import, physical read and retirement.
    /// Names are captured before submission and remain in the original request
    /// ledger if a transport failure cannot confirm physical completion.
    async fn read_scoped_outputs_binary_owned(&self,request:u64,mut reads:Vec<Read>)->Result<Vec<Vec<u8>>> {
        self.check()?;
        let owner=serde_json::to_value(self.client.owner()?)?;
        let mut groups=std::collections::BTreeMap::<String,Vec<usize>>::new();
        for (index,read) in reads.iter().enumerate() {
            let source=read.allocation.source.as_ref().ok_or_else(||invalid("output read requires a source"))?;
            if !read.allocation.is_tensor {return Err(invalid("output read requires a tensor"));}
            if source["owner"]!=owner {
                let group=serde_json::to_string(&json!([source["endpoint"],source["owner"],source["request"]]))?;
                groups.entry(group).or_default().push(index);
            }
        }
        let mut settled_names=Vec::new();
        let result=async {
            for indices in groups.into_values() {
                // Original MM materialization deduplicates repeated backing
                // capabilities and publishes independent destination aliases.
                let sources=indices.iter().map(|index|reads[*index].allocation.source.clone().unwrap()).collect::<Vec<_>>();
                let mut views=sources.iter().map(|source|serde_json::from_value::<TensorSpec>(source["view"].clone()))
                    .collect::<std::result::Result<Vec<_>,_>>()?;
                let names=indices.iter().map(|_|self.client.next_id().map(|id|format!("terminal-input-{id}"))).collect::<Result<Vec<_>>>()?;
                // Capture exact identities before the first MM submission.
                // An uncertain submission retains this original request; only
                // a confirmed physical receipt authorizes eager retirement.
                let (receipt,_)=self.materialize_outputs_with_operation(request,sources.clone(),names.clone(),"cpu").await?;
                rebase_materialized_views(&sources,&mut views,&receipt)?;
                settled_names.extend(names.iter().cloned());
                let sources:Vec<Value>=serde_json::from_str(&self.export_known_outputs_owned(request,names,views,"cpu").await?)?;
                if sources.len()!=indices.len() {return Err(invalid("scoped output source count"));}
                for (index,source) in indices.into_iter().zip(sources) {
                    reads[index].allocation.source=Some(source);reads[index].allocation.device="cpu".into();
                }
            }
            self.read_outputs_binary_owned(reads).await
        }.await;
        // Accepted sibling reads have all joined, including on error. Closing
        // only these fresh input names cannot retire an ordinary input or the
        // independent producer. Final request cleanup remains the fallback.
        let retired=self.release_scoped_output_imports_owned(request,&settled_names).await;
        match (result,retired) {
            (Ok(values),Ok(()))=>Ok(values),
            (Err(error),Ok(()))=>Err(error),
            (Ok(_),Err(error))=>Err(error),
            (Err(error),Err(cleanup))=>Err(DataFlowError::Transfer(format!("{error}; scoped output retirement: {cleanup}"))),
        }
    }
    pub(crate) async fn concatenate_output_rows(&self,input:omni_flow_data_flow_v2::sdk::output::ConcatenateRows)->Result<serde_json::Map<String,Value>> {
        if input.version!=1 || input.operation!="concatenate_rows" || input.fields.is_empty() || input.fields.len()>16 {
            return Err(invalid("invalid row concatenation request"));
        }
        if input.dtypes.keys().chain(input.row_selection.keys()).chain(input.shapes.keys()).any(|field|!input.fields.contains_key(field)) {
            return Err(invalid("row concatenation transform names an absent field"));
        }
        self.check()?;
        let request=self.client.resolve_named_request(&input.request,input.session.as_deref())?;
        let mut dense=std::collections::BTreeMap::new();
        for (field,parts) in input.fields {
            if parts.is_empty() {return Err(invalid("row concatenation requires typed parts"));}
            let mut spec:Option<TensorSpec>=None;let mut bytes=Vec::new();
            for part in parts {
                let allocation=std::sync::Arc::unwrap_or_clone(part.allocation);
                if !allocation.is_tensor {return Err(invalid("row concatenation requires tensors"));}
                let (layout,data)=if let Some(source)=&allocation.source {
                    let layout:TensorSpec=serde_json::from_value(source["view"].clone())?;
                    if layout.shape!=allocation.shape {return Err(invalid("row concatenation shape differs from source"));}
                    let count=layout.byte_len()?/layout.element_bytes();
                    let read=Read {field:field.clone(),index:0,allocation,start:0,count:Some(count)};
                    let data=self.read_outputs_binary_owned(vec![read]).await?.pop().unwrap();
                    (layout,data)
                }else{omni_native_runtime::task::submit_cpu(move||omni_flow_data_flow_v2::sdk::input::encode_inline(&allocation))
                    .map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??};
                let (layout,data)=if let Some(&dtype)=input.dtypes.get(&field).filter(|dtype|**dtype!=layout.dtype) {
                    // Numeric conversion is CPU work, outside the owner loop;
                    // all MM read/write waits remain original native futures.
                    omni_native_runtime::task::submit_cpu(move||omni_flow_data_flow_v2::sdk::output::cast_dense(layout,data,dtype))
                        .map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??
                }else{(layout,data)};
                if layout.shape.is_empty() {return Err(invalid("row concatenation requires an axis"));}
                match &mut spec {
                    Some(spec)=>{
                        if spec.dtype!=layout.dtype || spec.shape[1..]!=layout.shape[1..] {return Err(invalid("row concatenation layout mismatch"));}
                        spec.shape[0]=spec.shape[0].checked_add(layout.shape[0]).ok_or_else(||invalid("row count overflow"))?;
                    },
                    None=>spec=Some(TensorSpec::contiguous(layout.dtype,layout.shape)),
                }
                bytes.extend(data);
            }
            let spec=spec.unwrap();if spec.byte_len()?!=bytes.len(){return Err(invalid("row concatenation byte coverage"));}
            let (spec,bytes)=if let Some(rows)=input.row_selection.get(&field).cloned() {
                omni_native_runtime::task::submit_cpu(move||omni_flow_data_flow_v2::sdk::output::select_dense_rows(spec,bytes,rows))
                    .map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??
            }else{(spec,bytes)};
            let spec=if let Some(shape)=input.shapes.get(&field) {
                let reshaped=TensorSpec::contiguous(spec.dtype,shape.clone());
                if reshaped.byte_len()?!=bytes.len() {return Err(invalid("output reshape changes element count"));}
                reshaped
            }else{spec};
            dense.insert(field,(spec,bytes));
        }
        self.publish_dense_outputs_owned(request,dense).await
    }
    /// Native callers provide dense owned bytes, not JSON numeric payloads.
    /// Reuses the same tmp batch, mapped writes, completion and graph grants.
    pub(crate) async fn publish_dense_outputs_owned(&self,request:u64,
        dense:std::collections::BTreeMap<String,(TensorSpec,Vec<u8>)>)->Result<serde_json::Map<String,Value>> {
        self.check()?;
        if dense.is_empty() {return Ok(Default::default());}
        let mut names=Vec::new();let mut specs=Vec::new();let mut payloads=Vec::new();let mut fields=Vec::new();
        for (field,(spec,bytes)) in dense {
            if field.is_empty() || !spec.is_contiguous()? || spec.offset!=0 || spec.byte_len()?!=bytes.len() {
                return Err(invalid("dense output requires a named contiguous tensor with exact byte coverage"));
            }
            names.push(format!("joined-output-{}",self.client.next_id()?));specs.push(spec);payloads.push(bytes);fields.push(field);
        }
        // Allocate/map through the original tmp producer. Payload bytes never
        // enter MM control messages (which are bounded independently of tensors).
        let diagnostic=Timer::wall(request,0,"output.dense.allocate");
        let handles=self.create_outputs_owned(request,names.clone(),specs.clone(),"cpu",1).await;
        diagnostic.finish(handles.is_ok());let handles=handles?;
        for (handle,bytes) in handles.into_iter().zip(payloads) {
            let view=handle.view;
            let mut physical={
                let access=view.access.lock_async().await;
                if access.is_none(){return Err(invalid("output producer closed before copy"));}
                if view.device.is_some(){return Err(invalid("host concatenation requires host storage"));}
                view.spec.validate(view.bytes)?;
                let address=if let Some(mapping)=&view.mapping {
                    unsafe {mapping.pool.lock_async().await.address()}?.checked_add(view.offset as u64)
                        .ok_or_else(||invalid("output mapping address overflow"))?
                }else{view.address};
                let writer=unsafe {ExternalTensorWrite::new(address,view.spec.clone(),None)}?;
                view.views.fetch_add(1,Ordering::AcqRel);
                PhysicalWrite {writer,view:view.clone()}
            };
            // This is a host memory copy only, no MM call or capacity wait.
            // Retain the original mapped producer until the CPU worker joins.
            let queued=Timer::wall(request,0,"output.dense.copy_queue");
            omni_native_runtime::task::submit_cpu(move|| {
                queued.finish(true);
                let diagnostic=Timer::sync(request,0,"output.dense.copy").with_work_bytes(bytes.len());
                let result=omni_native_runtime::task::block_on(async {
                    unsafe {physical.writer.copy_from_host(&bytes).await}
                });
                diagnostic.finish(result.is_ok());result
            }).map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??;
        }
        // CPU copies are joined; expose immutable views without finishing the
        // request's producer on every streamed frame. The original request
        // cleanup joins it after all business interfaces have returned.
        let diagnostic=Timer::wall(request,0,"output.dense.publish");
        let sources=self.publish_tmp_views_owned(request,names.into_iter().zip(specs.clone()).collect(),None).await;
        diagnostic.finish(sources.is_ok());let sources=sources?;
        Ok(fields.into_iter().zip(specs).zip(sources).map(|((field,spec),source)|
            (field,Value::Array(vec![omni_flow_data_flow_v2::sdk::graph_output::tensor(spec.shape,spec.dtype,source)]))).collect())
    }
    pub(crate) async fn read_outputs_binary_owned(&self,reads:Vec<Read>)->Result<Vec<Vec<u8>>> {
        self.check()?;let owner=serde_json::to_value(self.client.owner()?)?;
        let mut groups=std::collections::BTreeMap::<(u64,String),Vec<(usize,Value,usize,Option<usize>)>>::new();
        for (index,read) in reads.iter().enumerate() {
            let source=read.allocation.source.as_ref().ok_or_else(||invalid("output read requires a source"))?;
            if source["owner"]!=owner {return Err(invalid("cross-owner tensors require copy_output_to_input before access"));}
            let request=source["request"].as_u64().ok_or_else(||invalid("output source request"))?;
            groups.entry((request,match read.allocation.device.as_str() {"cpu:0"=>"cpu".into(),"cuda"=>"cuda:0".into(),"npu"=>"npu:0".into(),d=>d.into()})).or_default().push((index,source.clone(),read.start,read.count));
        }
        let mut output=vec![Vec::new();reads.len()];
        // Resolve native batches; IO uses owned futures, never a Python worker.
        let groups=groups.into_iter().map(|((request,device),items)|async move {
            let names=items.iter().map(|(_,s,_,_)|s["name"].as_str().map(str::to_owned).ok_or_else(||invalid("output source name"))).collect::<Result<Vec<_>>>()?;
            let handles=self.get_outputs_owned(request,names,&device).await?;
            let copies=items.into_iter().zip(handles).map(|((index,source,start,count),handle)|async move {
                let spec:TensorSpec=serde_json::from_value(source["view"].clone())?;
                let view=handle.view;
                let mut physical={
                    let access=view.access.lock_async().await;
                    if access.is_none() {return Err(DataFlowError::Stale("output read grant closed".into()));}
                    spec.validate(view.bytes)?;
                    if spec.offset<view.spec.offset || spec.span_end()?>view.spec.span_end()? {return Err(invalid("resource subview escapes original tensor"));}
                    let address=if let Some(mapping)=&view.mapping {
                        unsafe {mapping.pool.lock_async().await.address()}?.checked_add(view.offset as u64).ok_or_else(||invalid("resource offset overflow"))?
                    } else {view.address};
                    let plan=unsafe {TensorReadPlan::new(address,spec.clone())}?;
                    let plan=if let Some(count)=count {plan.window(start,count)?}else{plan};
                    // get_outputs only yields ready read grants. Producer work
                    // is already fenced; this reader owns its own DMA stream.
                    let reader=unsafe {ExternalTensorRead::from_ready(plan,view.device)}?;
                    view.views.fetch_add(1,Ordering::AcqRel);
                    PhysicalRead {reader,view:view.clone()}
                };
                let bytes=unsafe {physical.reader.read().await}?;
                Ok::<_,DataFlowError>((index,bytes))
            });
            let results=omni_native_runtime::task::collect_bounded(copies,std::num::NonZeroUsize::new(16).unwrap()).await;
            results.into_iter().collect::<Result<Vec<_>>>()
        });
        let results=omni_native_runtime::task::collect_bounded(groups,std::num::NonZeroUsize::new(16).unwrap()).await;
        // Every sibling has drained before an error is propagated.
        for result in results {for (index,value) in result? {output[index]=value;}}
        Ok(output)
    }
}

#[path="scoped_output_release.rs"] mod scoped_output_release;
