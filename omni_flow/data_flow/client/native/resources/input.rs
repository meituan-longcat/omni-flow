//! Input orchestration uses the existing resource owner and physical fences.
use super::*;
use omni_flow_data_flow_v2::sdk::input::{self,InputRequest,PreparedInputs,InputReply,InputCommand,InputLease};
use omni_native_runtime::service_abi::{Service,ServiceFuture};
use std::collections::BTreeMap;
use omni_flow_data_flow_v2::sdk::metadata::{AllocationInfo,MetaInfo};
pub(super) struct InputService(pub(super) NativeResources);
impl Service for InputService {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::NATIVE}
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let resources=self.0.clone();Box::pin(async move {
            let result=async {
                let value:Value=serde_json::from_slice(&request)?;
                if value.get("operation").is_some() {
                    return match serde_json::from_value::<InputCommand>(value)? {
                        InputCommand::Release {lease}=>{
                            resources.release_input_lease(&lease).await?;
                            Ok(InputReply::Released)
                        },
                        InputCommand::Retain {input}=>{
                            if input.parameters.keys().any(|field|input.targets.get(field).map(String::as_str)!=Some("cpu")) {
                                return Err(invalid("retained input leases require explicit CPU targets"));
                            }
                            let session=input.session.clone().unwrap_or_else(||input.request.clone());
                            let children=resources.client.begin_named_ephemeral_child_batch_async(&input.request,
                                input.session.as_deref(),resources.client.next_id()?,vec![session]).await?;
                            let child=&children[0];
                            let lease=InputLease {name:child["name"].as_str().ok_or_else(||invalid("input child name"))?.into(),
                                session:child["session"].as_str().ok_or_else(||invalid("input child session"))?.into()};
                            let request=child["request"].as_u64().ok_or_else(||invalid("input child ID"))?;
                            match resources.prepare_inputs_owned(request,input.parameters,input.targets).await {
                                Ok(data)=>Ok(InputReply::Retained {data,lease}),
                                Err(error)=>{
                                    resources.release_input_lease(&lease).await.map_err(|cleanup|
                                        DataFlowError::Transfer(format!("{error}; retained input rollback: {cleanup}")))?;
                                    Err(error)
                                },
                            }
                        },
                    };
                }
                let input:InputRequest=serde_json::from_value(value)?;
                let request=resources.client.resolve_named_request(&input.request,input.session.as_deref())?;
                resources.prepare_inputs_owned(request,input.parameters,input.targets).await.map(|data|InputReply::Ok {data})
            }.await;
            let reply=match result {
                Ok(reply)=>return serde_json::to_vec(&reply).expect("input response"),
                Err(error)=>omni_flow_data_flow_v2::protocol::Response::error(&error),
            };
            serde_json::to_vec(&reply).expect("input response JSON")
        })
    }
}
impl NativeResources {
    async fn release_input_lease(&self,lease:&InputLease)->Result<()> {
        // An already retired ephemeral alias owns no resource to release.
        if self.client.cleanup_named_request_id(&lease.name,Some(&lease.session))?.is_none() {return Ok(());}
        if !self.client.named_request_is_child(&lease.name,Some(&lease.session))? {
            return Err(invalid("retained inputs require an original MM child request"));
        }
        if let Some(request)=self.client.cleanup_named_request_id(&lease.name,Some(&lease.session))? {
            // Retention is host-only. No unrecorded accelerator work may be
            // hidden behind this service's descriptor-only lease.
            self.release_tmp_owned(request,HashMap::new()).await?;
            self.client.finish_named_request_async(&lease.name,Some(&lease.session),false).await?;
        }
        Ok(())
    }
    pub(crate) async fn prepare_inputs_owned(&self,request:u64,parameters:BTreeMap<String,Vec<MetaInfo>>,targets:BTreeMap<String,String>)->Result<PreparedInputs> {
        self.check()?;
        let mut result=parameters.keys().map(|k|(k.clone(),Vec::<AllocationInfo>::new())).collect::<BTreeMap<_,_>>();
        // Pools are keyed by role-local ordinals, mapped at startup, not by
        // upstream or host physical ordinals. Weight-only devices have no tmp.
        let role_accels=self.accelerator_tmp_devices();
        let accelerator=role_accels.first().map(String::as_str);
        let items=input::choose(parameters,&targets,accelerator)?;
        let policy=omni_flow_data_flow_v2::sdk::sharded_tmp::ShardedTmpPolicy::from_env();
        let mut copies:BTreeMap<String,Vec<(input::Item,String)>>=BTreeMap::new();
        let mut adaptive_copies:Vec<(input::Item,Vec<String>)>=Vec::new();
        let mut sharded_copies:Vec<(input::Item,Vec<String>)>=Vec::new();
        let mut uploads:BTreeMap<String,Vec<(input::Item,String,TensorSpec,Vec<u8>)>>=BTreeMap::new();
        for mut item in items {
            let value=&item.input.allocation;
            let flexible_accel=matches!(targets.get(&item.field).map(String::as_str),None|Some("auto")|Some("accelerator"))
                && item.target!="cpu";
            let allowed_targets:&[String]=if flexible_accel && role_accels.len()>1 {
                role_accels.as_slice()
            } else {
                std::slice::from_ref(&item.target)
            };
            let local_reuse_device=value.source.as_ref()
                .filter(|source|source.get("sharded_tmp").is_none())
                .and_then(|source|self.local_role_reuse_device(source,allowed_targets));
            if let Some(ref resident)=local_reuse_device {
                item.target=resident.clone();
            }
            let output=AllocationInfo {shape:value.shape.clone(),dtype:value.dtype.clone(),
                device:if value.is_tensor {item.target.clone()}else{"cpu".into()},
                value:value.value.clone(),source:None,is_tensor:value.is_tensor,
                replica_group:None,replica_index:None,cache_hit:false,
                cache_key:value.cache_key.clone(),aux:Value::Null};
            result.get_mut(&item.field).unwrap().push(output);
            if let Some(source)=value.source.as_ref() {
                if omni_flow_data_flow_v2::sdk::history_diagnostics::enabled() {
                    // Classification only, not authority to reuse a view or
                    // skip materialization. Operation zero means that no new
                    // materialization has been submitted yet. These zero-
                    // duration events are occurrence counts, not latency data.
                    let local=source["endpoint"].as_str()==Some(self.endpoint.as_str());
                    let owned=self.client.owner().ok().is_some_and(|owner|
                        source["owner"]["epoch"].as_u64()==Some(owner.epoch)
                            && source["owner"]["id"].as_u64()==Some(owner.id)
                            && source["request"].as_u64()==Some(request));
                    let pool=self.pool_name(&item.target,false).ok();
                    let stage=if !local {"input.source_remote"}
                        else if !owned {"input.source_other_scope_local"}
                        else if pool.as_deref().is_some_and(|pool|source["allocation"]["location"]["pool"].as_str()==Some(pool)) {"input.source_same_scope_same_pool"}
                        else {"input.source_same_scope_other_pool"};
                    omni_flow_data_flow_v2::sdk::history_diagnostics::observe(stage,request,0,Duration::ZERO,true);
                }
                if source.get("sharded_tmp").is_some() {
                    let target_list=if flexible_accel && role_accels.len()>1 {
                        role_accels.clone()
                    } else {
                        vec![item.target.clone()]
                    };
                    sharded_copies.push((item,target_list));
                    continue;
                }
                // Priority 0 (highest): already local AND inside this role's
                // allowed target card pools -> batch zero-copy alias directly
                // on that exact card; skip PoolUsage, cross-card cache probes,
                // and re-sharding.
                if local_reuse_device.is_some() {
                    let group=serde_json::to_string(&json!([source["endpoint"],source["owner"],source["request"],item.target]))?;
                    let name=format!("input-{}",self.client.next_id()?);
                    copies.entry(group).or_default().push((item,name));
                    continue;
                }
                let has_cache_key=policy.cache_enabled
                    && source_cache_key(value.cache_key.as_deref(),source).is_some();
                if flexible_accel && role_accels.len()>1 {
                    adaptive_copies.push((item,role_accels.clone()));
                    continue;
                }
                if has_cache_key {
                    let target_dev=item.target.clone();
                    adaptive_copies.push((item,vec![target_dev]));
                    continue;
                }
                let group=serde_json::to_string(&json!([source["endpoint"],source["owner"],source["request"],item.target]))?;
                let name=format!("input-{}",self.client.next_id()?);
                copies.entry(group).or_default().push((item,name));
            } else if value.is_tensor && item.target!="cpu" {
                let (spec,bytes)=input::encode_inline_with_e4m3fn_overflow(value,self.inline_e4m3fn_overflow)?;let name=format!("inline-{}",self.client.next_id()?);
                uploads.entry(item.target.clone()).or_default().push((item,name,spec,bytes));
            }
        }
        // Bounded native batches preserve physical receipts and cancellation.
        for (target,items) in uploads {
            for chunk in items.chunks(64) {
                let names=chunk.iter().map(|v|v.1.clone()).collect::<Vec<_>>();
                let specs=chunk.iter().map(|v|v.2.clone()).collect::<Vec<_>>();
                let bytes=chunk.iter().map(|v|&v.3).collect::<Vec<_>>();
                let operation=self.client.next_operation_id(request)?;let pool=self.pool_name(&target,false)?;
                self.rpc_async("tmp",json!({"operation":"submit_tensor","owner":self.client.owner()?,"request":request,
                    "operation_id":operation,"pool":pool,"names":names,"specs":specs,"bytes":bytes})).await?;
                self.wait_and_retire_tmp_async(request,operation).await?;
                let sources=self.export_known_output_sources_owned(request,names,specs,&target).await?;
                for ((item,_,_,_),source) in chunk.iter().zip(sources) {
                    let output=&mut result.get_mut(&item.field).unwrap()[item.index];output.source=Some(source);output.value=Value::Null;
                }
            }
        }
        for items in copies.into_values() {
            for chunk in items.chunks(256) {
                let sources=chunk.iter().map(|v|v.0.input.allocation.source.clone().unwrap()).collect::<Vec<_>>();
                let names=chunk.iter().map(|v|v.1.clone()).collect::<Vec<_>>();
                let sources:Vec<Value>=match self.try_materialize_input_grants(request,&sources,&names,&chunk[0].0.target).await? {
                    Some(sources)=>sources,
                    None=>self.materialize_input_sources_owned(request,sources,names,&chunk[0].0.target).await?,
                };
                for ((item,_),mut source) in chunk.iter().zip(sources) {
                    let orig_key=item.input.allocation.source.as_ref()
                        .and_then(|orig|source_cache_key(item.input.allocation.cache_key.as_deref(),orig))
                        .map(str::to_owned);
                    if source.get("cache_key").is_none() {
                        if let Some(ref key)=orig_key {
                            if let Some(obj)=source.as_object_mut() {
                                obj.insert("cache_key".into(),Value::String(key.clone()));
                            }
                        }
                    }
                    let output=&mut result.get_mut(&item.field).unwrap()[item.index];
                    output.source=Some(source);
                    output.value=Value::Null;
                    if output.cache_key.is_none() {
                        output.cache_key=orig_key;
                    }
                }
            }
        }
        for (item,target_list) in adaptive_copies {
            let value=&item.input.allocation;
            let source=value.source.clone().unwrap();
            let view_spec:TensorSpec=serde_json::from_value(source["view"].clone())?;
            let base_key=source_cache_key(value.cache_key.as_deref(),&source).map(str::to_owned);
            let materialized=self.materialize_source_adaptive_owned(
                request,source,view_spec,base_key.as_deref(),&target_list,"input",
            ).await?;
            let (device,descriptor,cache_hit,sharded_meta)=self.export_materialized_source_owned(
                request,materialized,base_key.as_deref(),
            ).await?;
            let output=&mut result.get_mut(&item.field).unwrap()[item.index];
            output.device=device;
            output.source=Some(descriptor);
            output.value=Value::Null;
            output.cache_hit=cache_hit;
            output.cache_key=base_key;
            if let Some(meta)=sharded_meta {
                output.aux=json!({"sharded_tmp_meta":meta});
            }
        }
        for (item,target_list) in sharded_copies {
            let value=&item.input.allocation;
            let source=value.source.clone().unwrap();
            let base_key=source_cache_key(value.cache_key.as_deref(),&source).map(str::to_owned);
            let sharded=source.get("sharded_tmp").ok_or_else(||invalid("missing sharded_tmp payload"))?;
            let shape:Vec<usize>=serde_json::from_value(sharded["shape"].clone())?;
            let dtype:omni_flow_data_flow_v2::weight_share::Dtype=serde_json::from_value(sharded["dtype"].clone())?;
            let raw_shards=sharded["shards"].as_array().ok_or_else(||invalid("sharded_tmp shards must be an array"))?;
            let owned_shards:Vec<(usize,Value,String)>=raw_shards.iter().enumerate().map(|(idx,entry)| {
                let target_dev=self.local_role_reuse_device(&entry["source"],&target_list)
                    .unwrap_or_else(||target_list[idx%target_list.len()].clone());
                (idx,entry.clone(),target_dev)
            }).collect();
            let concurrency=std::num::NonZeroUsize::new(owned_shards.len().clamp(1,16)).unwrap();
            let shard_tasks=owned_shards.into_iter().map(|(_idx,entry,target_dev)| async move {
                    let shard_index=entry["shard_index"].as_u64().ok_or_else(||invalid("sharded_tmp shard_index"))? as usize;
                    let row_start=entry["row_start"].as_u64().ok_or_else(||invalid("sharded_tmp row_start"))? as usize;
                    let row_end=entry["row_end"].as_u64().ok_or_else(||invalid("sharded_tmp row_end"))? as usize;
                    let shard_source=entry["source"].clone();
                    let shard_spec:TensorSpec=serde_json::from_value(shard_source["view"].clone())?;
                    let shard_key=entry.get("cache_key").and_then(Value::as_str)
                        .or_else(||source_cache_key(None,&shard_source))
                        .map(str::to_owned);
                    let materialized=self.materialize_source_adaptive_owned(
                        request,shard_source,shard_spec,shard_key.as_deref(),std::slice::from_ref(&target_dev),"input-shard",
                    ).await?;
                    let graph_inputs::MaterializedSource::Single {device,name,spec,cache_hit}=materialized else {
                        return Err(invalid("expected single-device materialization per inbound shard"));
                    };
                    let pool=self.pool_name(&device,false)?;
                    let padded_rows=spec.shape.first().copied().unwrap_or(row_end.saturating_sub(row_start));
                    Ok(graph_inputs::MaterializedShard {
                        shard_index,row_start,row_end,padded_rows,device,pool,name,cache_key:shard_key,spec,cache_hit,
                    })
            });
            let results:Vec<Result<graph_inputs::MaterializedShard>>=
                omni_native_runtime::task::collect_bounded(shard_tasks,concurrency).await;
            let mut shards=Vec::with_capacity(results.len());
            let mut first_error: Option<DataFlowError> = None;
            for res in results {
                match res {
                    Ok(shard) => shards.push(shard),
                    Err(err) => {
                        if first_error.is_none() {
                            first_error = Some(err);
                        }
                    }
                }
            }
            if let Some(err) = first_error {
                let succeeded_names: Vec<String> = shards.into_iter().map(|s| s.name).collect();
                if !succeeded_names.is_empty() {
                    if let Ok(owner) = self.client.owner() {
                        let _ = self
                            .rpc_async(
                                "tmp",
                                json!({
                                    "operation": "release_names",
                                    "owner": owner,
                                    "request": request,
                                    "names": succeeded_names,
                                }),
                            )
                            .await;
                    }
                }
                return Err(err);
            }
            shards.sort_unstable_by_key(|s|s.shard_index);
            let all_cache_hits=shards.iter().all(|s|s.cache_hit);
            let (device,descriptor,cache_hit,sharded_meta)=self.export_materialized_source_owned(
                request,
                graph_inputs::MaterializedSource::Sharded {shape,dtype,shards,all_cache_hits},
                base_key.as_deref(),
            ).await?;
            let output=&mut result.get_mut(&item.field).unwrap()[item.index];
            output.device=device;
            output.source=Some(descriptor);
            output.value=Value::Null;
            output.cache_hit=cache_hit;
            output.cache_key=base_key;
            if let Some(meta)=sharded_meta {
                output.aux=json!({"sharded_tmp_meta":meta});
            }
        }
        Ok(PreparedInputs(result))
    }
}

#[path="input_grant.rs"] mod input_grant;
