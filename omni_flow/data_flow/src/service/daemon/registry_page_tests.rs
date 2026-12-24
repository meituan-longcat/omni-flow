use super::*;
use crate::core::layout::{LayoutSpec,TensorSchema,DType,Codec};

#[test]
fn slot_binding_isolates_dp_but_allows_multiple_devices() {
    use crate::memory::PoolLoadScope::{DataParallel,Shared};
    let config=config(1);
    for (scopes,domains,allowed) in [
        ([Some(DataParallel {index:0}),Some(DataParallel {index:0})],[PoolDomain::Global;2],true),
        ([Some(DataParallel {index:0}),Some(DataParallel {index:1})],[PoolDomain::Global;2],false),
        ([Some(DataParallel {index:0}),Some(Shared)],[PoolDomain::Global;2],false),
        ([Some(DataParallel {index:0}),None],[PoolDomain::Global;2],false),
        ([Some(Shared),Some(Shared)],[PoolDomain::Global;2],true),
        ([None,None],[PoolDomain::Global,PoolDomain::Tmp],false),
    ] {
        let registry=Registry::new(&config,1);
        let pools=vec!["component-a".to_owned(),"component-b".to_owned()];
        for (index,name) in pools.iter().enumerate() {
            registry.state.lock().pools.insert(PoolKey::Local(name.clone()),Entry {ready:true,busy:false,value:RegisteredPool {
                ownership:PoolOwnership::Local,load_scope:scopes[index].clone(),domain:domains[index],aligned_group:Some("slots".into()),
                config:PoolConfig {name:name.clone(),slots:16,page_bytes:64*(index+1),
                    storage:PoolStorage::device(index as u32,crate::memory::DeviceKind::Cuda),reserved_prefix_slots:1}}});
        }
        let called=std::cell::Cell::new(false);
        let result=registry.bind_aligned("slots".into(),pools.clone(),|locations| {
            called.set(true);assert_eq!(locations.len(),2);Ok(())
        });
        assert_eq!(result.is_ok(),allowed);
        assert_eq!(called.get(),allowed,"reject before any physical binding");
        assert_eq!(registry.state.lock().groups.contains_key("slots"),allowed);
        if allowed {
            registry.bind_aligned("slots".into(),pools,|_|panic!("idempotent binding")).unwrap();
        }
    }
}

fn config(components:usize)->ServiceConfig {
    let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
    let resource=&mut config.resources[0];
    resource.components=(0..components).map(|i|format!("component-{i}")).collect();
    let spec=LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["head".into()]],
        tensor:TensorSchema {page_size:64,mid_shape:vec![1],post_shape:vec![128],dtype:DType::F16,dummy_prefix_rows:64,sliding_window:None},codec:Codec::L1Block {}};
    resource.component_layouts=resource.components.iter().map(|name|(name.clone(),spec.clone())).collect();
    config
}
#[test]
fn page_identity_preserves_registration_and_retirement_boundary() {
    let config=config(128);let registry=Registry::new(&config,1);let resource=&config.resources[0];
    for component in &resource.components {
        let (page,layout)=registry.page(&resource.name,component,u64::MAX).unwrap();
        assert_eq!((page.parameter.as_ref(),page.revision.as_ref(),page.schema.as_ref(),page.component.as_ref(),page.page_id),
            (resource.parameter.as_str(),resource.revision.as_str(),resource.schema.as_str(),component.as_str(),u64::MAX));
        assert_eq!(layout,resource.layout);
    }
    assert!(matches!(registry.page("missing","component-0",0),Err(DataFlowError::NotFound(_))));
    assert!(matches!(registry.page(&resource.name,"undeclared",0),Err(DataFlowError::Invalid(_))));
    registry.state.lock().resources.get_mut(&resource.name).unwrap().ready=false;
    assert!(matches!(registry.page(&resource.name,"component-0",0),Err(DataFlowError::NotFound(_))));
    registry.state.lock().resources.get_mut(&resource.name).unwrap().ready=true;
    registry.state.lock().retirement.resources.insert(resource.name.clone());
    assert!(matches!(registry.page(&resource.name,"component-0",0),Err(DataFlowError::Busy(_))));
    registry.state.lock().resources.remove(&resource.name);
    assert!(matches!(registry.page(&resource.name,"component-0",0),Err(DataFlowError::Busy(_))));
    registry.state.lock().retirement.resources.remove(&resource.name);
    assert!(matches!(registry.page(&resource.name,"component-0",0),Err(DataFlowError::NotFound(_))));
}
#[test]
#[ignore = "manual release benchmark; not a timing gate"]
fn benchmark_registered_page_projection() {
    for components in [1,64,256] {
        let config=config(components);let registry=Registry::new(&config,1);let resource=&config.resources[0];
        for round in 0..4 {
            let start=std::time::Instant::now();
            for i in 0..2000 {let value=registry.resource(&resource.name).unwrap();
                let component=&resource.components[i%components];assert!(value.components.contains(component));
                std::hint::black_box((crate::global_param::replicas::PageIdentity {parameter:value.parameter.clone().into(),revision:value.revision.clone().into(),schema:value.schema.clone().into(),component:component.clone().into(),page_id:i as u64},value.layout.clone()));}
            let old=start.elapsed().as_secs_f64()*1e6/2000.;let start=std::time::Instant::now();
            for i in 0..2000 {std::hint::black_box(registry.page(&resource.name,&resource.components[i%components],i as u64).unwrap());}
            let new=start.elapsed().as_secs_f64()*1e6/2000.;
            eprintln!("projection_benchmark components={components} round={round} old_us={old:.3} new_us={new:.3}");
        }
    }
}

#[test]
fn landing_identity_uses_original_registered_resource() {
    let config=config(1);let registry=Registry::new(&config,1);let resource=&config.resources[0];
    let (page,_)=registry.page(&resource.name,"component-0",17).unwrap();
    let copy=|page|super::super::transfers::RequestLandingCopy {resource:resource.name.clone(),page,sources:vec![],
        participant:crate::global_param::request_refs::RankComponent {rank:0,component:0},
        branch:0,index:0,byte_offset:0,byte_length:64};
    assert_eq!(registry.landing_copy(copy(page.clone())).unwrap().page,page);
    for field in 0..3 {
        let mut wrong=page.clone();
        match field {0=>wrong.parameter=format!("{}-other",wrong.parameter).into(),1=>wrong.revision=format!("{}-other",wrong.revision).into(),_=>wrong.schema=format!("{}-other",wrong.schema).into()};
        assert!(matches!(registry.landing_copy(copy(wrong)),Err(DataFlowError::Invalid(_))));
    }
    registry.state.lock().retirement.resources.insert(resource.name.clone());
    assert!(matches!(registry.landing_copy(copy(page)),Err(DataFlowError::Busy(_))));
}

#[test]
fn managed_local_and_remote_slots_bind_once_and_retire_as_one_owner() {
    use crate::{Transport,global_param::local_transport::LocalTransport};
    let mut config=config(1);config.pools.retain(|p|matches!(p.storage,PoolStorage::Host));
    for resource in &mut config.resources {resource.component_layouts.clear();}
    config.registration=Some(RegistrationLimits {max_resources:64,max_pools:32,max_slots:1_048_576,max_device_bytes:0,max_file_bytes:0});
    let registry=Registry::new(&config,1);let transport=LocalTransport::for_endpoint(&config.endpoint,1).unwrap();
    let scope=std::sync::Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:71},1,std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))));
    let binding=crate::memory::CopyBackingBinding {deployment_id:"deployment".into(),group_id:"group".into(),layout_id:"layout".into(),master_endpoint:config.endpoint.clone(),master_epoch:1};
    let pools=(0..3).map(|index|RegisteredPool {
        ownership:if index==0 {PoolOwnership::MasterLocal {binding:binding.clone()}} else {PoolOwnership::MasterRemote {endpoint:format!("member-{index}"),epoch:2,binding:binding.clone()}},
        load_scope:Some(crate::memory::PoolLoadScope::DataParallel {index:0}),domain:PoolDomain::Global,aligned_group:Some("managed-slots".into()),
        config:PoolConfig {name:"same".into(),slots:4,page_bytes:8*(index+1),reserved_prefix_slots:0,storage:PoolStorage::Host}}).collect::<Vec<_>>();
    omni_native_runtime::task::block_on(registry.register(&config,scope.clone(),vec![],pools.clone(),vec![],|_|async {Ok(())},|pool,location|match &pool.ownership {
        PoolOwnership::MasterLocal {..}=>transport.register_pool(location,pool.config.slots,pool.config.page_bytes,crate::memory::PhysicalPoolConfig::Host),
        PoolOwnership::MasterRemote {binding,..}=>transport.register_remote_slots(location,pool.config.slots,pool.config.page_bytes,binding.clone()),
        _=>unreachable!()})).unwrap();
    let outsider=crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:72},1,std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
    assert!(registry.bind_management_pools(&outsider,&pools,|_|panic!("unowned binding")).is_err());
    assert!(registry.bind_management_pools(&scope,&pools[..2],|_|panic!("partial group")).is_err());
    assert!(registry.bind_aligned("managed-slots".into(),vec!["same".into()],|_|panic!("ordinary binding")).is_err());
    registry.bind_management_pools(&scope,&pools,|locations|transport.bind_aligned_group(locations)).unwrap();
    registry.bind_management_pools(&scope,&pools,|_|panic!("ready group replay must not rebind")).unwrap();
    let requests=pools.iter().map(|pool|(registry.registered_location(pool),pool.config.page_bytes,2)).collect::<Vec<_>>();
    let allocations=transport.allocate_aligned_group(&requests).unwrap();
    for member in &allocations[1..] {assert_eq!(member.iter().map(|a|a.slot).collect::<Vec<_>>(),allocations[0].iter().map(|a|a.slot).collect::<Vec<_>>());}
    assert!(transport.free_replicas(&allocations[0]).is_err());
    let allocations=allocations.into_iter().flatten().collect::<Vec<_>>();
    let mut retention=transport.retain_allocations(&allocations,&[2]).unwrap();
    assert!(transport.free_group(&allocations).is_err());
    unsafe {retention.retire();} // Unexposed, no IO was submitted.
    transport.free_group(&allocations).unwrap();
    let plan=registry.begin_retirement(&scope).unwrap();assert_eq!(plan.pools.len(),3);
    for pool in &plan.pools {transport.retire_pool(&registry.registered_location(pool)).unwrap();registry.retired_pool(pool);}
    registry.finish_retirement(&scope,&plan);
    assert!(!registry.state.lock().groups.contains_key("managed-slots"));
    assert!(registry.bind_management_pools(&scope,&pools,|_|panic!("retired scope")).is_err());
}

#[test]
fn in_progress_slot_binding_fences_retirement_and_cannot_return_active_after_retirement_starts() {
    let mut config=config(1);config.pools.retain(|p|matches!(p.storage,PoolStorage::Host));
    for resource in &mut config.resources {resource.component_layouts.clear();}
    config.registration=Some(RegistrationLimits {max_resources:64,max_pools:32,max_slots:1_048_576,max_device_bytes:0,max_file_bytes:0});
    let registry=Registry::new(&config,1);
    let scope=std::sync::Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:81},1,std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))));
    let pool=RegisteredPool {ownership:PoolOwnership::MasterLocal {binding:crate::memory::CopyBackingBinding {deployment_id:"d".into(),group_id:"g".into(),layout_id:"l".into(),master_endpoint:config.endpoint.clone(),master_epoch:1}},
        load_scope:None,domain:PoolDomain::Global,aligned_group:Some("managed".into()),config:PoolConfig {name:"managed".into(),slots:2,page_bytes:8,reserved_prefix_slots:0,storage:PoolStorage::Host}};
    omni_native_runtime::task::block_on(registry.register(&config,scope.clone(),vec![],vec![pool.clone()],vec![],|_|async {Ok(())},|_,_|Ok(()))).unwrap();
    assert!(registry.bind_management_pools(&scope,&[pool.clone()],|_| {
        assert!(matches!(registry.begin_retirement(&scope),Err(DataFlowError::Busy(_))));
        assert!(registry.state.lock().groups["managed"].busy);
        Ok(())
    }).is_err(),"completed physical binding cannot revive retiring startup scope");
    assert!(!registry.state.lock().groups["managed"].busy);
    let plan=registry.begin_retirement(&scope).unwrap();assert_eq!(plan.pools.len(),1);
    registry.retired_pool(&pool);registry.finish_retirement(&scope,&plan);
}

#[test]
fn request_projection_shares_identity_and_preserves_registry_boundaries() {
    let config=config(128);let registry=Registry::new(&config,1);let resource=&config.resources[0];
    let projection=registry.resource_pages(&resource.name).unwrap();
    assert_eq!(projection.layout,resource.layout);
    for component in &resource.components {
        let page=projection.page(component,u64::MAX).unwrap();
        assert_eq!(page,registry.page(&resource.name,component,u64::MAX).unwrap().0);
        let another=projection.page(component,17).unwrap();
        assert!(std::sync::Arc::ptr_eq(&page.parameter,&another.parameter));
        assert!(std::sync::Arc::ptr_eq(&page.revision,&another.revision));
        assert!(std::sync::Arc::ptr_eq(&page.schema,&another.schema));
        assert!(std::sync::Arc::ptr_eq(&page.component,&another.component));
    }
    assert!(projection.page("undeclared",0).is_err());
    assert!(matches!(registry.resource_pages("missing"),Err(DataFlowError::NotFound(_))));
    registry.state.lock().resources.get_mut(&resource.name).unwrap().ready=false;
    assert!(matches!(registry.resource_pages(&resource.name),Err(DataFlowError::NotFound(_))));
    registry.state.lock().resources.get_mut(&resource.name).unwrap().ready=true;
    registry.state.lock().retirement.resources.insert(resource.name.clone());
    assert!(matches!(registry.resource_pages(&resource.name),Err(DataFlowError::Busy(_))));
    // A request-local projection is metadata only, not a renewed resource grant.
    assert_eq!(projection.page("component-0",17).unwrap().page_id,17);
}


// Exercise sealed admission through real registration and activation, without
// including physical IO in this CPU-only registry benchmark.
fn admission_fixture(count:usize)->(ServiceConfig,Registry,std::sync::Arc<crate::lifecycle::RequestScope>,Vec<String>) {
    use super::super::models::*;
    let mut config=config(count);
    config.pools.retain(|pool|matches!(pool.storage,PoolStorage::Host));
    config.registration=Some(RegistrationLimits {max_resources:64,max_pools:count+16,max_slots:1_048_576,max_device_bytes:0,max_file_bytes:0});
    let resource=&mut config.resources[0];
    resource.layout=layout_id("token-pages",&resource.component_layouts).unwrap();
    let coverage=ModelDeclaration {rank:0,tp_size:1,parameter:resource.parameter.clone(),revision:resource.revision.clone(),
        schema:resource.schema.clone(),family:"token-pages".into(),layout:resource.layout.clone(),
        component_layouts:resource.component_layouts.clone(),canonical_component_layouts:resource.component_layouts.clone()};
    resource.layout_coverage=Some(ModelCoverage {declarations:vec![coverage.clone()]});
    let components=resource.component_layouts.iter().enumerate().map(|(index,(name,layout))|ModelComponent {
        component:name.clone(),pool:format!("model-{index}"),device:None,layout:layout.clone(),slots:2,slot_group:Some("model".into()),
        resource_group:ModelResourceGroup {group_id:"tokens".into(),kind:ResourceGroupKind::TokenPages,same_slots:true},page_stripe:None}).collect::<Vec<_>>();
    let manifest=ModelManifest {slot_domain:None,parallel_strategy:None,data_parallel_rank:None,pipeline:None,replica:None,resource:resource.clone(),components:components.clone(),rank:0,cold_tiers:vec![]};
    let declaration=ModelRegistrationDeclaration {slot_domain:None,parallel_strategy:None,coverage,mm_socket:config.socket.to_string_lossy().into_owned(),mm_endpoint:config.endpoint.clone(),mm_epoch:1,
        data_parallel_rank:None,replica:None,pipeline:None,components:components.clone(),cold_tiers:vec![]};
    let registry=Registry::new(&config,1);
    let scope=std::sync::Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:91},1,std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))));
    let pools=components.iter().map(|component|RegisteredPool {ownership:PoolOwnership::Local,load_scope:None,domain:PoolDomain::Global,aligned_group:component.slot_group.clone(),
        config:PoolConfig {name:component.pool.clone(),slots:component.slots,page_bytes:component.layout.compile(layout_limits()).unwrap().bytes() as usize,reserved_prefix_slots:1,storage:PoolStorage::Host}}).collect::<Vec<_>>();
    for chunk in pools.chunks(64) {
        omni_native_runtime::task::block_on(registry.register(&config,scope.clone(),vec![],chunk.to_vec(),vec![],|_|async {Ok(())},|_,_|Ok(()))).unwrap();
    }
    let names=components.iter().map(|component|component.pool.clone()).collect::<Vec<_>>();
    registry.bind_aligned("model".into(),names.clone(),|_|Ok(())).unwrap();
    registry.register_model(manifest,&[declaration]).unwrap();
    assert!(registry.check_model_admission(&names).is_err(),"sealed backing awaits initialization");
    assert!(registry.activate_model(scope.clone(),names.clone()).unwrap());
    (config,registry,scope,names)
}

#[test]
#[ignore = "manual release benchmark; not a timing gate"]
fn benchmark_model_admission() {
    for count in [1,32,96,256] {
        let (_,registry,_scope,pools)=admission_fixture(count);
        for round in 0..4 {
            for batch in if round%2==0 {[false,true]} else {[true,false]} {
                let start=std::time::Instant::now();
                for _ in 0..200 {
                    if batch {registry.check_model_admission(&pools).unwrap();}
                    else {for pool in &pools {registry.check_model_admission(std::slice::from_ref(pool)).unwrap();}}
                }
                eprintln!("admission_benchmark components={count} round={round} batch={batch} request_us={:.3}",start.elapsed().as_secs_f64()*1e6/200.);
            }
        }
    }
}


#[test]
fn batch_model_admission_keeps_original_initialization_vote_and_retirement_fence() {
    use std::sync::{Arc,atomic::AtomicBool};
    for ending in ["cancel","release","retire"] {
        let (config,registry,first,pools)=admission_fixture(96);
        let selectors=vec![(config.resources[0].parameter.clone(),config.resources[0].revision.clone())];
        let expected=pools.iter().cloned().collect();
        assert_eq!(registry.model_pools(&selectors,None),expected);
        let closed=Arc::new(AtomicBool::new(false));
        let second=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:92},1,closed.clone()));
        let registrations=pools.iter().map(|name|registry.pool(name).unwrap()).collect::<Vec<_>>();
        omni_native_runtime::task::block_on(registry.register(&config,second.clone(),vec![],registrations[..32].to_vec(),vec![],|_|async {Ok(())},|_,_|panic!("ready backing reused"))).unwrap();
        assert!(registry.activate_model(second.clone(),pools.clone()).is_err(),"partial owner cannot initialize complete member");
        for chunk in registrations.chunks(64) {
            omni_native_runtime::task::block_on(registry.register(&config,second.clone(),vec![],chunk.to_vec(),vec![],|_|async {Ok(())},|_,_|panic!("ready backing reused"))).unwrap();
        }
        assert!(registry.activate_model(second.clone(),pools.clone()).unwrap());
        match ending {"cancel"=>first.cancel(),"release"=>first.release(),_=>{registry.begin_retirement(&first).unwrap();}}
        registry.check_model_admission(&pools).unwrap();
        assert_eq!(registry.models(&config.resources[0].parameter,&config.resources[0].revision).len(),1,"surviving original vote admits domain");
        assert_eq!(registry.model_pools(&selectors,None),expected);
        closed.store(true,std::sync::atomic::Ordering::Release);
        assert!(registry.check_model_admission(&pools).is_err(),"closed last owner fences batch");
        assert!(registry.models(&config.resources[0].parameter,&config.resources[0].revision).is_empty());
        assert!(registry.model_pools(&selectors,None).is_empty(),"load selectors cannot keep withdrawn domains visible");
        assert_eq!(registry.model_registrations(&config.resources[0].parameter,&config.resources[0].revision).len(),1,"startup geometry is not request admission");
    }
}

#[test]
fn load_projection_matches_discovery_filters_and_deduplicates_pools() {
    let (config,registry,_scope,pools)=admission_fixture(4);
    let selectors=vec![(config.resources[0].parameter.clone(),config.resources[0].revision.clone());2];
    // Test the projection's host/device selection independently of allocation;
    // the fixture above already registered and activated its real domain.
    registry.state.lock().models.values_mut().next().unwrap().components[0].device=Some(3);
    for allowed in [None,Some(std::collections::BTreeSet::new()),Some([3].into()),Some([4].into())] {
        let expected=registry.models(&selectors[0].0,&selectors[0].1).into_iter().flat_map(|model|model.components)
            .filter(|component|component.device.is_none_or(|device|allowed.as_ref().is_none_or(|devices|devices.contains(&device))))
            .map(|component|component.pool).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(registry.model_pools(&selectors,allowed.as_ref()),expected);
    }
    assert!(registry.model_pools(&[(selectors[0].0.clone(),"other-revision".into())],None).is_empty());
    assert!(registry.model_pools(&[("other-parameter".into(),selectors[0].1.clone())],None).is_empty());
    registry.state.lock().retirement.pools.insert(PoolKey::Local(pools[0].clone()));
    assert!(registry.model_pools(&selectors,None).is_empty(),"one retiring component withdraws the whole domain");
}

#[test]
#[ignore = "manual release benchmark; not a timing gate"]
fn benchmark_load_projection() {
    for count in [1,32,96,256] {
        let (config,registry,_scope,_)=admission_fixture(count);
        let selectors=vec![(config.resources[0].parameter.clone(),config.resources[0].revision.clone())];
        let expected=registry.model_pools(&selectors,None);
        for round in 0..4 {
            for compact in if round%2==0 {[false,true]} else {[true,false]} {
                let start=std::time::Instant::now();let mut bytes=0;
                for _ in 0..200 {
                    let wire=if compact {serde_json::to_vec(&serde_json::json!({"model_pools":registry.model_pools(&selectors,None)})).unwrap()}
                        else {serde_json::to_vec(&serde_json::json!({"models":registry.models(&selectors[0].0,&selectors[0].1)})).unwrap()};
                    bytes=wire.len();
                    let reply:serde_json::Value=serde_json::from_slice(&wire).unwrap();
                    let pools=if compact {reply["model_pools"].as_array().unwrap().iter().map(|value|value.as_str().unwrap().to_owned()).collect()}
                        else {reply["models"].as_array().unwrap().iter().flat_map(|model|model["components"].as_array().unwrap()).map(|component|component["pool"].as_str().unwrap().to_owned()).collect::<std::collections::BTreeSet<_>>()};
                    assert_eq!(std::hint::black_box(pools),expected);
                }
                eprintln!("load_projection components={count} round={round} compact={compact} bytes={bytes} us={:.3}",start.elapsed().as_secs_f64()*1e6/200.);
            }
        }
    }
}

#[test]
fn physical_slot_rosters_isolate_independent_groups_without_splitting_tp() {
    use super::super::models::{ModelSlotDomain,ModelSlotMember,model_pool_scope_key};
    let member=|rank,device|ModelSlotMember {rank,mm_endpoint:"mm".into(),mm_epoch:1,device:Some(device)};
    let singleton_a=ModelSlotDomain(vec![member(0,0)]);
    let singleton_b=ModelSlotDomain(vec![member(0,1)]);
    let tp=ModelSlotDomain(vec![member(0,2),member(1,3)]);
    let logical="same-content-and-kernel-slot-table";
    let key=|domain:&ModelSlotDomain|model_pool_scope_key(logical,Some(0),Some(domain)).unwrap();
    assert_ne!(key(&singleton_a),key(&singleton_b));
    assert_ne!(key(&tp),key(&singleton_a));
    let config=config(1);let registry=Registry::new(&config,1);
    let legacy=Registry::new(&config,1);
    let legacy_group=model_pool_scope_key(logical,Some(0),None).unwrap();
    for device in 0..2 {
        let name=format!("old-{device}");
        legacy.state.lock().pools.insert(PoolKey::Local(name.clone()),Entry {ready:true,busy:false,value:RegisteredPool {
            ownership:PoolOwnership::Local,load_scope:Some(crate::memory::PoolLoadScope::DataParallel {index:0}),
            domain:PoolDomain::Global,aligned_group:Some(legacy_group.clone()),
            config:PoolConfig {name,slots:4,page_bytes:16,reserved_prefix_slots:1,storage:PoolStorage::device(device,crate::memory::DeviceKind::Cuda)}}});
    }
    let failure=legacy.bind_aligned(legacy_group,vec!["old-0".into()],|_|panic!("legacy incomplete group reached binder")).unwrap_err();
    assert!(failure.to_string().contains("aligned group must contain every declared component pool"),"{failure}");
    let groups=[(key(&singleton_a),vec![("a",0)]),(key(&singleton_b),vec![("b",1)]),
        (key(&tp),vec![("tp0",2),("tp1",3)])];
    for (group,rows) in &groups {for (name,device) in rows {
        registry.state.lock().pools.insert(PoolKey::Local((*name).into()),Entry {ready:true,busy:false,value:RegisteredPool {
            ownership:PoolOwnership::Local,load_scope:Some(crate::memory::PoolLoadScope::DataParallel {index:0}),
            domain:PoolDomain::Global,aligned_group:Some(group.clone()),
            config:PoolConfig {name:(*name).into(),slots:4,page_bytes:16,reserved_prefix_slots:1,
                storage:PoolStorage::device(*device,crate::memory::DeviceKind::Cuda)}}});
    }}
    // CPU-only registry validation; no device allocation or binder is needed.
    for (group,rows) in &groups[..2] {
        registry.bind_aligned(group.clone(),rows.iter().map(|(name,_)|(*name).into()).collect(),|locations| {
            assert_eq!(locations.len(),1);Ok(())
        }).unwrap();
    }
    assert!(registry.bind_aligned(groups[2].0.clone(),vec!["tp0".into()],|_|panic!("subset reached physical binder")).is_err());
    registry.bind_aligned(groups[2].0.clone(),vec!["tp0".into(),"tp1".into()],|locations| {
        assert_eq!(locations.len(),2);Ok(())
    }).unwrap();
    registry.bind_aligned(groups[2].0.clone(),vec!["tp1".into(),"tp0".into()],|_|panic!("ready replay must not rebind")).unwrap();
    assert!(registry.bind_aligned(groups[0].0.clone(),vec!["a".into(),"b".into()],|_|panic!("foreign group reached binder")).is_err());
}
