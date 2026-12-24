//! Resolve immutable startup geometry into the existing native copy planner.
//! Bindings name physical pools, never pointers, generations or read/write rights.
use super::*;
use crate::core::layout::{BoundPlan,Peer};
use crate::global_param::replicas::ReplicaStore;
use serde_json::{json,Value};

#[derive(Serialize)]
struct Binding {
    endpoint:String,epoch:u64,pool:String,component:String,device:Option<u32>,
    rank:Option<u32>,pipeline_stage:Option<u32>,
}
struct Projection {
    descriptor:ManagementLayoutDescriptor,
    shards:BTreeMap<String,Vec<ShardSpec>>,
    bindings:BTreeMap<String,Binding>,
}
fn invalid(reason:&str)->DataFlowError {DataFlowError::Invalid(format!("registered layout {reason}"))}
fn name(value:&str)->bool {!value.is_empty() && value.len()<=512 && !value.contains('\0')}

impl Projection {
    fn parse(value:Value,prefix:&str)->Result<Self> {
        let descriptor:ManagementLayoutDescriptor=serde_json::from_value(value)?;
        if [&descriptor.layout_id,&descriptor.group_id,&descriptor.master_endpoint,&descriptor.parameter,
            &descriptor.revision,&descriptor.schema,&descriptor.family].iter().any(|value|!name(value))
            || descriptor.machines.is_empty() || descriptor.machines.len()>256
            || descriptor.canonical_components.is_empty() || descriptor.canonical_components.len()>MAX_MODEL_COMPONENTS
            || descriptor.tier_index.is_some_and(|index|index>=8)
            || (descriptor.tier_index.is_some() && descriptor.data_parallel_rank.is_some()) {
            return Err(invalid("identity or bounds"));
        }
        let mut shards=BTreeMap::<String,Vec<ShardSpec>>::new();let mut bindings=BTreeMap::new();
        let mut endpoints=BTreeSet::new();let mut pools=BTreeSet::new();let mut ranks=BTreeSet::new();
        for node in &descriptor.machines {
            if !name(&node.endpoint) || node.epoch==0 || !endpoints.insert(node.endpoint.as_str()) {
                return Err(invalid("machine identity"));
            }
            let components=if descriptor.tier_index.is_some() {
                if !node.members.is_empty() || node.components.is_empty() {return Err(invalid("shared machine projection"));}
                node.components.iter().map(|component|(None,None,component)).collect::<Vec<_>>()
            }else{
                if !node.components.is_empty() || node.members.is_empty() {return Err(invalid("primary machine projection"));}
                let mut components=Vec::new();
                for member in &node.members {
                    if !name(&member.layout_id) || member.components.is_empty()
                        || !ranks.insert((member.pipeline_stage,member.rank)) {return Err(invalid("rank projection"));}
                    components.extend(member.components.iter().map(|component|(Some(member.rank),member.pipeline_stage,component)));
                }
                components
            };
            for (rank,pipeline_stage,component) in components {
                if bindings.len()>=64*MAX_MODEL_COMPONENTS || !name(&component.pool) || !name(&component.component)
                    || component.slots==0 || !descriptor.canonical_components.contains_key(&component.component)
                    || !pools.insert((node.endpoint.as_str(),component.pool.as_str()))
                    || (descriptor.tier_index.is_some() && component.device.is_some()) {
                    return Err(invalid("physical component binding"));
                }
                let id=format!("{prefix}{}",bindings.len());
                let layout=component.layout.compile(layout_limits()).map_err(|error|invalid(&error.to_string()))?;
                // Preserve explicitly validated exact TP replicas. Partially
                // overlapping shards must still fail the shared coverage proof.
                shards.entry(component.component.clone()).or_default().push(ShardSpec {
                    id:id.clone(),peer:Some(Peer {endpoint:node.endpoint.clone(),boot_epoch:node.epoch}),
                    replica_group:Some(format!("{:x?}",layout.semantic_digest())),layout:component.layout.clone(),
                });
                bindings.insert(id,Binding {endpoint:node.endpoint.clone(),epoch:node.epoch,pool:component.pool.clone(),
                    component:component.component.clone(),device:component.device,rank,pipeline_stage});
            }
        }
        if (descriptor.tier_index.is_none() && !endpoints.contains(descriptor.master_endpoint.as_str()))
            || shards.keys().ne(descriptor.canonical_components.keys()) {return Err(invalid("canonical component coverage"));}
        Ok(Self {descriptor,shards,bindings})
    }
    fn validate_content(&self,other:&Self)->Result<()> {
        let source=&self.descriptor.canonical_components;
        let target=&other.descriptor.canonical_components;
        if source.keys().ne(target.keys()) {return Err(invalid("source/target canonical components differ"));}
        for (component,layout) in source {
            let destination=&target[component];
            // Identical declarations are already checked by validate(). For
            // different storage orders/codecs use the shared exact coverage
            // proof, not physical equality or target-only projection.
            if layout==destination {continue;}
            ReshardPlan::build(
                vec![ShardSpec {id:"source".into(),peer:None,replica_group:None,layout:layout.clone()}],
                vec![ShardSpec {id:"target".into(),peer:None,replica_group:None,layout:destination.clone()}],
                layout_limits()).map_err(|error|invalid(&error.to_string()))?;
        }
        Ok(())
    }
    fn validate(&self)->Result<()> {
        for (component,sources) in &self.shards {
            let canonical=self.descriptor.canonical_components[component].clone();
            // One exact coverage proof, without filling the copy plan cache
            // with temporary canonical validation routes.
            ReshardPlan::build(sources.clone(),vec![ShardSpec {id:"canonical".into(),peer:None,
                replica_group:None,layout:canonical}],layout_limits()).map_err(|error|invalid(&error.to_string()))?;
        }
        Ok(())
    }
}

pub(crate) struct ResolvedTransfer {
    source_layout_id:String,target_layout_id:String,
    sources:BTreeMap<String,Binding>,targets:BTreeMap<String,Binding>,
    plans:Vec<BoundPlan>,
}
impl ResolvedTransfer {
    pub(crate) fn describe(&self)->Result<Value> {
        let routes=self.plans.iter().flat_map(|plan|plan.routes()).map(|route|
            json!({"target":route.target,"sources":route.sources})).collect::<Vec<_>>();
        let source_extents=self.plans.iter().flat_map(|plan|plan.source_extents()).collect::<BTreeMap<_,_>>();
        let target_extents=self.plans.iter().flat_map(|plan|plan.target_extents()).collect::<BTreeMap<_,_>>();
        let mut machines=BTreeMap::<&str,Vec<&str>>::new();
        for (id,binding) in &self.targets {machines.entry(&binding.endpoint).or_default().push(id);}
        Ok(json!({"source_layout_id":self.source_layout_id,"target_layout_id":self.target_layout_id,"machines":machines,
            "sources":self.sources.iter().filter(|(id,_)|source_extents.contains_key(*id)).collect::<BTreeMap<_,_>>(),
            "targets":self.targets,"source_extents":source_extents,"target_extents":target_extents,"routes":routes}))
    }
}

/// Resolve the complete registered transfer before any member is dispatched.
/// The target bindings partition one immutable plan by machine; no caller can
/// accidentally omit a member by issuing only a subset of per-machine queries.
/// A caller must subsequently acquire actual source leases and target writers;
/// this read-only operation neither allocates slots nor submits a copy.
pub(crate) async fn resolve(store:&ReplicaStore,source:Value,target:Value)->Result<ResolvedTransfer> {
    let source=Projection::parse(source,"s")?;let target=Projection::parse(target,"t")?;
    let a=&source.descriptor;let b=&target.descriptor;
    if (&a.parameter,&a.revision,&a.schema,&a.family)!=(&b.parameter,&b.revision,&b.schema,&b.family) {
        return Err(invalid("source/target parameter identity differs"));
    }
    source.validate_content(&target)?;
    source.validate()?;target.validate()?;
    let mut plans=Vec::with_capacity(target.shards.len());
    for (component,shards) in &target.shards {
        let sources=source.shards.get(component).ok_or_else(||invalid("source lacks target component"))?;
        plans.push(store.bind_layout_projection(sources.clone(),shards.clone()).await?);
    }
    Ok(ResolvedTransfer {source_layout_id:source.descriptor.layout_id,target_layout_id:target.descriptor.layout_id,
        sources:source.bindings,targets:target.bindings,plans})
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    fn layout(columns:&[&str])->Value {
        json!({"version":2,"sub_axes":[["kv"]],"slice_axes":[columns],
            "tensor":{"page_size":1,"mid_shape":[],"post_shape":[],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},
            "codec":{"kind":"l1_block"}})
    }
    fn primary(id:&str,machines:&[(&str,Vec<&str>)])->Value {
        let nodes=machines.iter().enumerate().map(|(rank,(endpoint,columns))|json!({
            "endpoint":endpoint,"epoch":1,"members":[{"rank":rank,"pipeline_stage":null,"layout_id":format!("rank{rank}"),
            "components":[{"component":"kv","pool":format!("pool{rank}"),"device":rank,"layout":layout(columns),"slots":4,
            "slot_group":"slots","resource_group":{"group_id":"kv","kind":"token_pages","same_slots":true}}]}]})).collect::<Vec<_>>();
        json!({"layout_id":id,"group_id":"group","master_endpoint":machines[0].0,"data_parallel_rank":0,
            "parameter":"parameter","revision":"r","schema":"schema","family":"family",
            "canonical_components":{"kv":layout(&["a","b","c","d"])},"machines":nodes})
    }
    fn store()->ReplicaStore {ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default()))}

    #[test]
    fn many_to_many_registered_layouts_copy_exact_reference_bytes() {
        omni_native_runtime::task::block_on(async {
            let store=store();
            let source=primary("source",&[("source0",vec!["a","c"]),("source1",vec!["b","d"])]);
            let target=primary("target",&[("target0",vec!["a","b"]),("target1",vec!["c","d"])]);
            let resolved=resolve(&store,source,target).await.unwrap();
            let described=resolved.describe().unwrap();
            assert_eq!(described["sources"].as_object().unwrap().len(),2);
            assert_eq!(described["targets"].as_object().unwrap().len(),2);
            assert_eq!(described["machines"],json!({"target0":["t0"],"target1":["t1"]}));
            assert!(described["routes"].as_array().unwrap().iter().all(|route|route["sources"].as_array().unwrap().len()==2));
            let inputs=BTreeMap::<String,Vec<u8>>::from([("s0".into(),vec![10u8,30]),("s1".into(),vec![20u8,40])]);
            let inputs=inputs.iter().map(|(key,bytes)|(key.clone(),bytes.as_slice())).collect();
            let mut output=BTreeMap::from([("t0".to_owned(),vec![0;2]),("t1".to_owned(),vec![0;2])]);
            let mut outputs=output.iter_mut().map(|(id,bytes)|(id.clone(),bytes.as_mut_slice())).collect();
            resolved.plans[0].execute_host(&inputs,&mut outputs).unwrap();
            assert_eq!(output["t0"],vec![10,20]);assert_eq!(output["t1"],vec![30,40]);
        });
    }

    #[test]
    fn complete_validation_rejects_any_invalid_machine() {
        omni_native_runtime::task::block_on(async {
            let store=store();let valid=primary("full",&[("a",vec!["a","b"]),("b",vec!["c","d"])]);
            for broken in [
                primary("gap",&[("a",vec!["a","b"]),("b",vec!["c"])]),
                primary("overlap",&[("a",vec!["a","b"]),("b",vec!["b","c","d"])]),
                primary("extra",&[("a",vec!["a","b"]),("b",vec!["c","d","e"])]),
            ] {
                assert!(resolve(&store,valid.clone(),broken.clone()).await.is_err());
                assert!(resolve(&store,broken,valid.clone()).await.is_err());
            }
            let mut other=valid.clone();other["schema"]=json!("different");
            assert!(resolve(&store,valid.clone(),other).await.is_err());
            let mut alias=valid.clone();alias["machines"][1]["endpoint"]=json!("a");
            assert!(resolve(&store,alias,valid).await.is_err());
        });
    }

    #[test]
    fn source_and_target_must_describe_the_same_complete_content() {
        omni_native_runtime::task::block_on(async {
            let store=store();
            let valid=primary("full",&[("a",vec!["a","b"]),("b",vec!["c","d"])]);
            // Both descriptors are independently complete. The selected node
            // is unchanged, but another node silently drops canonical data.
            let mut truncated=primary("short",&[("a",vec!["a","b"]),("b",vec!["c"])]);
            truncated["canonical_components"]["kv"]=layout(&["a","b","c"]);
            assert!(resolve(&store,valid.clone(),truncated.clone()).await.is_err(),
                "local projection must not hide incompatible complete content");
            assert!(resolve(&store,truncated,valid.clone()).await.is_err());

            // A complete additional component is also not disposable merely
            // because it has no target on the requested machine.
            let mut extra=valid.clone();
            extra["canonical_components"]["history"]=layout(&["a","b","c","d"]);
            let mut component=extra["machines"][1]["members"][0]["components"][0].clone();
            component["component"]=json!("history");component["pool"]=json!("history-pool");
            component["layout"]=layout(&["a","b","c","d"]);
            extra["machines"][1]["members"][0]["components"].as_array_mut().unwrap().push(component);
            assert!(resolve(&store,extra.clone(),valid.clone()).await.is_err());
            assert!(resolve(&store,valid.clone(),extra).await.is_err());

            // Canonical storage ordering may differ without changing content.
            let mut reordered=valid.clone();
            reordered["canonical_components"]["kv"]=layout(&["d","c","b","a"]);
            assert!(resolve(&store,valid,reordered).await.is_ok());
        });
    }

    #[test]
    fn canonical_shared_tier_restores_distributed_primary() {
        omni_native_runtime::task::block_on(async {
            let store=store();
            let mut shared=primary("cold",&[("cpu",vec!["a","b","c","d"])]);
            shared.as_object_mut().unwrap().remove("data_parallel_rank");shared["tier_index"]=json!(0);
            shared["master_endpoint"]=json!("coordinator-without-cold-backing");
            let node=&mut shared["machines"][0];
            let mut components=node["members"][0]["components"].clone();components[0]["device"]=Value::Null;
            node.as_object_mut().unwrap().remove("members");node["components"]=components;
            let target=primary("hot",&[("gpu0",vec!["a","c"]),("gpu1",vec!["b","d"])]);
            let plan=resolve(&store,shared,target).await.unwrap();
            let described=plan.describe().unwrap();
            assert_eq!(described["source_extents"]["s0"],4);
            assert_eq!(described["machines"].as_object().unwrap().len(),2);
            assert_eq!(described["routes"].as_array().unwrap().len(),2);
            assert!(described["routes"].as_array().unwrap().iter().all(|route|route["sources"].as_array().unwrap().len()==1));
        });
    }
}
