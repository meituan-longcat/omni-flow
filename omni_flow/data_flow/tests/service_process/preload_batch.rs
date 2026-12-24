//! Real Unix installation and authenticated TCP attachment to the original job.
use super::*;
use omni_flow_data_flow_v2::{sdk::{RpcClient,RpcLimits},service::remote::*,
    global_param::transfers::{PreloadTarget,PreloadSourceMember,PreloadSourceAssignment},types::DataFlowError};
use omni_native_runtime::task::block_on;

// These subprocess fixtures reserve an endpoint before daemon bind. Serialize
// their startup windows; transfer execution remains concurrent. This is not
// a replacement for inherited-listener startup against unrelated processes.
static STARTUP:std::sync::Mutex<()>=std::sync::Mutex::new(());

fn enable_preload_registration(c:&mut ServiceConfig) {
    use omni_flow_data_flow_v2::{
        core::layout::{Codec,DType,LayoutSpec,TensorSchema},
        service::models::{ModelCoverage,ModelDeclaration,layout_id}};
    let spec=LayoutSpec {
        version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![],
        tensor:TensorSchema {page_size:8,mid_shape:vec![],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},
        codec:Codec::L1Block {}};
    let component_layouts=std::collections::BTreeMap::from([("kv".into(),spec)]);
    let family="preload-test-v1";
    let layout=layout_id(family,&component_layouts).unwrap();
    let declaration=ModelDeclaration {
        rank:0,tp_size:1,parameter:"kv".into(),revision:"v1".into(),schema:"s1".into(),family:family.into(),layout:layout.clone(),
        component_layouts:component_layouts.clone(),canonical_component_layouts:component_layouts.clone()};
    c.resources[0].layout=layout;
    c.resources[0].component_layouts=component_layouts;
    c.resources[0].layout_coverage=Some(ModelCoverage {declarations:vec![declaration]});
    c.registration=Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {
        max_resources:16,max_pools:16,max_slots:4096,max_device_bytes:0,max_file_bytes:1<<24});
}

fn register_kv_preload_model(client:&RpcClient,c:&ServiceConfig) {
    use omni_flow_data_flow_v2::{
        service::models::{ModelComponent,ModelManifest,ModelRegistrationDeclaration,ModelResourceGroup,ResourceGroupKind}};
    let owner=client.owner().unwrap();
    let resource=c.resources[0].clone();
    let declaration=resource.layout_coverage.as_ref().unwrap().declarations[0].clone();
    let spec=resource.component_layouts["kv"].clone();
    let pool_name="kv_preload_host";
    let slot_group="kv_preload_group";
    client.call(json!({"method":"register","request":{"owner":owner,"request":1,
        "pools":[{"config":{"name":pool_name,"slots":c.pools[0].slots,"page_bytes":c.pools[0].page_bytes,"storage":{"medium":"host"}},
                  "domain":"global","aligned_group":slot_group}],
        "resources":[]}})).unwrap();
    client.call(json!({"method":"register_aligned_group","request":{"owner":owner,"request":1,"name":slot_group,"pools":[pool_name]}})).unwrap();
    let component=ModelComponent {
        component:"kv".into(),pool:pool_name.into(),device:None,layout:spec,
        slots:c.pools[0].slots,slot_group:Some(slot_group.into()),
        resource_group:ModelResourceGroup {group_id:"tokens".into(),kind:ResourceGroupKind::TokenPages,same_slots:true},page_stripe:None};
    let manifest=ModelManifest {
        slot_domain:None,parallel_strategy:None,data_parallel_rank:None,pipeline:None,replica:None,
        resource,components:vec![component.clone()],rank:0,cold_tiers:vec![]};
    let reg=ModelRegistrationDeclaration {
        slot_domain:None,parallel_strategy:None,coverage:declaration,
        mm_socket:c.socket.to_string_lossy().into_owned(),
        mm_endpoint:c.endpoint.clone(),mm_epoch:owner.epoch,
        data_parallel_rank:None,replica:None,pipeline:None,
        components:vec![component],cold_tiers:vec![]};
    client.call(json!({"method":"register_model","owner":owner,"request":1,"manifest":manifest,"domain":[reg]})).unwrap();
    client.call(json!({"method":"activate_model","owner":owner,"request":1,"pools":[pool_name]})).unwrap();
}

#[test]
fn assigned_sources_cross_mm_and_receiver_child_cancel_preserves_parent_demand() {
    exercise_assigned_cross_mm(2,1);
}

#[test]
fn assigned_source_fanout_cross_mm_keeps_other_targets_alive() {
    exercise_assigned_cross_mm(1,2);
    exercise_assigned_cross_mm(2,2);
}

#[test]
fn assigned_empty_source_must_explicitly_join_before_other_pages_copy() {
    exercise_assigned_cross_mm_with_empty_member(2,2,true);
}

fn exercise_assigned_cross_mm(source_count:usize,target_count:usize) {
    exercise_assigned_cross_mm_with_empty_member(source_count,target_count,false);
}

#[test]
fn produced_child_preload_cross_mm_preserves_original_proof_and_empty_member() {
    exercise_assigned_cross_mm_mode(2,1,false,true);
    exercise_assigned_cross_mm_mode(2,1,true,true);
    exercise_assigned_cross_mm_mode(2,2,false,true);
}

fn exercise_assigned_cross_mm_with_empty_member(source_count:usize,target_count:usize,last_empty:bool) {
    exercise_assigned_cross_mm_mode(source_count,target_count,last_empty,false);
}

#[test]
fn publication_fence_child_preload_preserves_live_request_writer() {
    exercise_assigned_cross_mm_publication(2,1,true,true,true);
}

fn exercise_assigned_cross_mm_mode(source_count:usize,target_count:usize,last_empty:bool,produced:bool) {
    exercise_assigned_cross_mm_publication(source_count,target_count,last_empty,produced,false);
}

fn exercise_assigned_cross_mm_publication(source_count:usize,target_count:usize,last_empty:bool,produced:bool,publication:bool) {
    let redis=RedisServer::start();
    let dirs=(0..source_count+target_count).map(|_|tempfile::tempdir().unwrap()).collect::<Vec<_>>();
    let mut configs=Vec::new();let mut daemons=Vec::new();let mut clients=Vec::new();
    let secret="DFV2_CROSS_MM_PRELOAD_SECRET";
    std::env::set_var(secret,"cross-mm-preload-secret-00000000000000");
    let startup=STARTUP.lock().unwrap_or_else(|error|error.into_inner());
    for dir in &dirs {
        let mut c=config(dir.path(),true);
        enable_preload_registration(&mut c);
        let reservation=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address=reservation.local_addr().unwrap();drop(reservation);
        c.endpoint=address.to_string();c.max_host_bytes=64<<20;c.max_frame_bytes=65536;
        // These multi-MM scenarios reuse SDK connections (one-second idle
        // horizon), unlike the default one-shot 200 ms framing fixture. Allow
        // the client to retire idle sockets before the server expires them;
        // short/partial-frame deadlines remain covered by server tests.
        c.io_timeout_ms=2000;
        c.transport=omni_flow_data_flow_v2::service::config::TransportConfig::Mooncake {
            library:std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required").into(),
            host:"127.0.0.1".into(),port:0,protocol:omni_flow_data_flow_v2::transfer_engine::Protocol::Tcp,timeout_ms:2000};
        c.remote=Some(RemoteConfig {bind:address,namespace:c.namespace.clone(),token_env:secret.into(),allowed_peers:vec![address.ip()],
            max_connections:4,handshake_ms:2000,staging_pool:Some("host".into()),preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1<<20});
        let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
        assert!(matches!(block_on(RpcClient::connect_endpoint_async(&c.socket,RpcLimits::default(),"wrong-provider")),
            Err(omni_flow_data_flow_v2::types::DataFlowError::Stale(_))));
        clients.push(std::sync::Arc::new(block_on(RpcClient::connect_endpoint_async(&c.socket,RpcLimits::default(),&c.endpoint)).unwrap()));
        configs.push(c);daemons.push(daemon);
    }
    drop(startup);
    let page=|id|PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s1".into(),component:"kv".into(),page_id:id};
    let mut assigned=Vec::new();let mut produced_bindings=Vec::new();
    let mut writer_grants=Vec::new();
    let mut producer_parents=vec![0;source_count];let mut producer_children=vec![Vec::new();source_count];
    for index in 0..source_count {
        let empty=last_empty && index+1==source_count;
        if produced {
            use omni_flow_data_flow_v2::{service::protocol::HostAttach,global_param::request_refs::RankComponent};
            let client=&clients[index];let owner=client.owner().unwrap();
            let parent=block_on(client.begin_named_request_async("producer",Some("session"))).unwrap();
            producer_parents[index]=parent;
            assert_eq!(private_alloc::submit(&configs[index].socket,json!(owner),parent,
                vec![private_alloc::private(1,"host",vec![],1)])["status"],"ok");
            private_alloc::wait_state(&configs[index].socket,&json!(owner),parent,"prepared");
            let ranks=json!([{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}]);
            if publication {
                // Initialize through an authorized bounded write. Request-writer
                // and publication grants are event-only, with no page views.
                client.call(json!({"method":"transfer","request":{"operation":"submit_native_producer","owner":owner,
                    "request":parent,"producer_operation":5,"allocation_operation":1,"ranks":ranks,"pages":[]}})).unwrap();
                let mut initial=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&configs[index].socket,&HostAttach {
                    host:true,owner,request:parent,operation:5,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
                unsafe {
                    assert!(!initial.views().unwrap().is_empty());
                    for view in initial.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,index as u8+1,view.bytes);}
                    initial.close().unwrap();
                }
                client.call(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":owner,
                    "request":parent,"producer_operation":5,"pages":[],"indices":[]}})).unwrap();
                block_on(omni_flow_data_flow_v2::sdk::wait_operation_async(client,owner,parent,5)).unwrap();
                client.call(json!({"method":"transfer","request":{"operation":"submit_request_writer_v2","owner":owner,
                    "request":parent,"producer_operation":4,"allocation_operation":1,"ranks":ranks}})).unwrap();
                let grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&configs[index].socket,&HostAttach {
                    host:true,owner,request:parent,operation:4,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
                assert!(unsafe {grant.views().unwrap()}.is_empty(),"request writer exposes completion fence only");
                writer_grants.push(grant);
            }
            let mut submission=json!({"operation":"submit_native_producer","owner":owner,
                "request":parent,"producer_operation":2,"allocation_operation":1,"ranks":ranks,"pages":[]});
            if publication {submission["operation"]=json!("submit_publication_fence_v1");submission["parent_operation"]=json!(4);submission.as_object_mut().unwrap().remove("pages");}
            client.call(json!({"method":"transfer","request":submission})).unwrap();
            client.call(json!({"method":"transfer","request":{"operation":"collect_native_producers","owner":owner,
                "request":parent,"group_operation":3,"allocation_operation":1,"producer_operations":[2]}})).unwrap();
            let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&configs[index].socket,&HostAttach {
                host:true,owner,request:parent,operation:2,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
            unsafe {
                for view in grant.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,index as u8+1,view.bytes);}
                grant.close().unwrap();
            }
            client.call(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":owner,
                "request":parent,"producer_operation":2,"indices":if empty {vec![]} else {vec![0]},
                "pages":if empty {vec![]} else {vec![json!({"resource":"cache","component":"kv","page_id":index+1})]}}})).unwrap();
            let deadline=Instant::now()+Duration::from_secs(5);
            loop {
                let result=block_on(client.observe_operations_async(owner,parent,&[2])).unwrap();
                let status=&result["operations"][0]["status"];
                if status["state"]=="native_produced" {
                    let mut bindings=omni_flow_data_flow_v2::sdk::preload::produced_source_assignments(owner,parent,2,
                        &[RankComponent {rank:0,component:0}],status).unwrap();
                    assert_eq!(bindings.len(),1);produced_bindings.push(bindings.remove(0));break;
                }
                assert_ne!(status["state"],"failed","{result}");
                assert!(Instant::now()<deadline,"producer did not finish: {result}");
            }
            let collected=block_on(omni_flow_data_flow_v2::sdk::wait_operation_async(client,owner,parent,3)).unwrap();
            assert_eq!(collected["state"],"native_producer_group");
            assert_eq!(collected["allocation_operation"],1);assert_eq!(collected["producer_operations"],json!([2]));
            assert_eq!(collected["page_count"],usize::from(!empty));
            produced_bindings[index].0.group_operation=Some(3);
            client.call(json!({"method":"transfer","request":{"operation":"retire_native_operations","owner":owner,
                "request":parent,"operations":[2]}})).unwrap();
            for offset in 0..target_count {
                let children=block_on(client.begin_named_child_batch_async("producer",Some("session"),
                    offset as u64+1,vec!["session".into()])).unwrap();
                producer_children[index].push(children[0]["request"].as_u64().unwrap());
            }
        } else if !empty {
            clients[index].call(json!({"method":"initialize","resource":"cache","component":"kv","page_id":index+1,
                "pool":"host","bytes":vec![index as u8+1;8]})).unwrap();
        }
        if produced {assigned.push(produced_bindings[index].1.clone());} else {
            assigned.push(PreloadSourceAssignment {source:PreloadSourceMember {participant:format!("source-{index}"),
                provider:configs[index].endpoint.clone(),epoch:clients[index].owner().unwrap().epoch},pages:if empty {vec![]} else {vec![page(index as u64+1)]}});
        }
    }
    let mut batches=Vec::new();
    for target_index in source_count..source_count+target_count {
        let target_client=&clients[target_index];let owner=target_client.owner().unwrap();
        register_kv_preload_model(target_client,&configs[target_index]);
        let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"target".into(),endpoint:configs[target_index].endpoint.clone(),parameters:vec!["kv".into()],revision:"v1".into()};
        target_client.call(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":10,"session":"session"}})).unwrap();
        target_client.call(json!({"method":"transfer","request":{"operation":"begin_request_children","owner":owner,"parent":10,"children":[[11,"session"],[12,"session"]]}})).unwrap();
        let batch=omni_flow_data_flow_v2::sdk::preload::NativePreloadBatch::prepare(target_client.clone(),11,"session".into(),target.clone(),assigned.clone()).unwrap();
        let receiver=block_on(batch.install_async()).unwrap();
        batches.push((target,receiver,batch));
    }
    if source_count==2 && target_count==1 && !produced {
        // A source rejected before opening TCP cannot notify the receiver by
        // disconnecting. Dispatch must revoke immediately, not wait 300 s.
        let target_client=&clients[source_count];
        for client in clients.iter().take(source_count) {
            let owner=client.owner().unwrap();
            client.call(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":2,"session":"session"}})).unwrap();
            client.call(json!({"method":"transfer","request":{"operation":"begin_request_children","owner":owner,"parent":2,"children":[[3,"session"]]}})).unwrap();
            assert!(matches!(client.call(json!({"method":"transfer","request":{"operation":"release_request",
                "owner":owner,"request":3,"child":{"parent":99,"operation":1}}})),Err(DataFlowError::Invalid(_))));
        }
        let mut rejected_roster=assigned.clone();rejected_roster[1].source.epoch+=1;
        let rejected=omni_flow_data_flow_v2::sdk::preload::NativePreloadBatch::prepare(target_client.clone(),12,
            "session".into(),batches[0].0.clone(),rejected_roster.clone()).unwrap();
        let receiver=block_on(rejected.install_async()).unwrap();
        let sources=rejected_roster.into_iter().enumerate().map(|(index,assignment)|
            omni_flow_data_flow_v2::sdk::preload::NativePreloadBatchSource::prepare_child(clients[index].clone(),2,3,
                "session".into(),batches[0].0.clone(),receiver.clone(),assignment).unwrap()).collect::<Vec<_>>();
        assert!(block_on(rejected.submit_sources_async(&sources)).is_err());
        assert_eq!(block_on(rejected.close_async()).unwrap()["status"]["state"],"cancelled");
        for id in 1..=source_count {
            assert!(target_client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":id,"pool":"kv_preload_host"})).is_err());
        }
        for source in &sources {assert_eq!(block_on(source.close_async()).unwrap()["released"],true);}

    }
    // Keep the final member of later targets unsubmitted until the first
    // target has drained. Its source operations share the original source
    // request but must survive the first target's control-channel closure.
    let sources=batches.iter().enumerate().map(|(offset,(target,receiver,_))| {
        (0..source_count).map(|index| {
            if produced {
                omni_flow_data_flow_v2::sdk::preload::NativePreloadBatchSource::prepare_produced_child(
                    clients[index].clone(),producer_children[index][offset],"session".into(),target.clone(),receiver.clone(),assigned[index].clone(),
                    produced_bindings[index].0.clone()).unwrap()
            } else {
                omni_flow_data_flow_v2::sdk::preload::NativePreloadBatchSource::prepare(
                    clients[index].clone(),2,"session".into(),target.clone(),receiver.clone(),assigned[index].clone()).unwrap()
            }
        }).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    if produced {
        let client=&clients[0];let owner=client.owner().unwrap();
        for field in ["allocation_operation","operation","request","group_operation"] {
            let mut producer=json!({"request":producer_parents[0],"operation":2,"allocation_operation":1,"group_operation":3,
                "participant":{"rank":0,"component":0}});
            producer[field]=json!(999);
            assert!(matches!(client.call(json!({"method":"transfer","request":{
                "operation":"submit_preload_batch_source","owner":owner,"request":producer_children[0][0],"preload_operation":777,
                "session":"session","target":batches[0].0,"receiver":batches[0].1,"assignment":assigned[0],
                "producer":producer}})),Err(DataFlowError::Invalid(_)|DataFlowError::NotFound(_))),
                "wrong original producer identity must reject before creating source IO");
        }
        let report=client.call(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":owner,"request":producer_children[0][0]}})).unwrap();
        assert!(report["operations"].as_array().unwrap().is_empty());
    }
    for target_sources in &sources {
        for source in target_sources.iter().take(if source_count==1 {1} else {source_count-1}) {
            block_on(source.submit_async()).unwrap();
        }
    }
    for (offset,(_,_,batch)) in batches.iter().enumerate() {
        let target_index=source_count+offset;let target_client=&clients[target_index];let owner=target_client.owner().unwrap();
        if produced && offset==0 {
            let source=&clients[0];let source_owner=source.owner().unwrap();
            source.call(json!({"method":"transfer","request":{"operation":"retire_native_operations",
                "owner":source_owner,"request":producer_parents[0],"operations":[3]}})).unwrap();
            assert!(source.call(json!({"method":"evict","resource":"cache","component":"kv",
                "page_id":1,"pool":"host"})).is_err(),"flight must retain real source leases after original producer and group receipt retirement");
        }
        if source_count>1 {
        thread::sleep(Duration::from_millis(80));
        assert!(target_client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":1,"pool":"kv_preload_host"})).is_err());
        let index=source_count-1;
        block_on(sources[offset][index].submit_async()).unwrap();
        }
        let deadline=Instant::now()+Duration::from_secs(5);
        for id in 1..=source_count-usize::from(last_empty) {loop {
            block_on(async {
                use std::{future::Future,task::Poll};
                let mut check=std::pin::pin!(batch.check_sources_async(&sources[offset]));
                let mut timeout=std::pin::pin!(omni_native_runtime::io::sleep(Duration::from_secs(3)));
                std::future::poll_fn(|cx| {
                    if let Poll::Ready(result)=check.as_mut().poll(cx) {return Poll::Ready(result);}
                    assert!(timeout.as_mut().poll(cx).is_pending(),
                        "checking live preload subscriptions must not wait for terminal completion");
                    Poll::Pending
                }).await
            }).unwrap();
            match target_client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":id,"pool":"kv_preload_host"})) {
                Ok(value)=>{assert_eq!(value["bytes"],json!(vec![id as u8;8]));break;},
                Err(error)=>{assert!(Instant::now()<deadline,"cross-MM assigned source failed: {error}");thread::sleep(Duration::from_millis(10));}
            }
        }}
        assert_eq!(block_on(batch.close_async()).unwrap()["released"],true);
        for source in &sources[offset] {
            assert_eq!(block_on(source.close_async()).unwrap()["released"],true);
        }
        if produced {
            for client in clients.iter().take(source_count) {
                block_on(client.finish_named_child_batch_async("producer",Some("session"),offset as u64+1,false)).unwrap();
            }
            let eviction=clients[0].call(json!({"method":"evict","resource":"cache","component":"kv",
                "page_id":1,"pool":"host"}));
            if offset+1==target_count && !publication {eviction.unwrap();}
            else {assert!(eviction.is_err(),"live writer or another target still owns source resources");}
            if publication {
                assert_eq!(clients[0].call(json!({"method":"read","resource":"cache","component":"kv",
                    "page_id":1,"pool":"host"})).unwrap()["bytes"],json!(vec![1;8]),
                    "safe refusal must leave the original replica readable while writer remains live");
            }
        }
        let socket=&configs[target_index].socket;let owner_value=json!(owner);
        assert_eq!(private_alloc::submit(socket,owner_value.clone(),10,vec![private_alloc::private(1,"host",vec![],1)])["status"],"ok");
        private_alloc::wait_state(socket,&owner_value,10,"prepared");
        assert_eq!(private_alloc::end(socket,&owner_value,10,"release_request")["data"]["released"],true);
    }
    for (index,client) in clients.iter().enumerate() {
        if index<source_count {
            if produced {
                if publication {
                    unsafe {writer_grants[index].close().unwrap();}
                    client.call(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":client.owner().unwrap(),
                        "request":producer_parents[index],"producer_operation":4,"pages":[],"indices":[]}})).unwrap();
                }
                assert_eq!(block_on(client.finish_named_request_async("producer",Some("session"),false)).unwrap()["released"],true);
                if publication && index==0 {
                    client.call(json!({"method":"evict","resource":"cache","component":"kv","page_id":1,"pool":"host"})).unwrap();
                }
            }
            else {client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":client.owner().unwrap(),"request":2}})).unwrap();}
        }
        client.close();
    }
    for (daemon,c) in daemons.iter_mut().zip(&configs) {
        assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(daemon).success());
    }
}

#[test]
fn installed_preload_rpc_collects_sources_and_rejects_wrong_session_or_retired_batch() {
    installed_preload_rpc_case();
}

fn installed_preload_rpc_case() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    enable_preload_registration(&mut c);
    let startup=STARTUP.lock().unwrap_or_else(|error|error.into_inner());
    let reservation=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let address=reservation.local_addr().unwrap();drop(reservation);
    c.endpoint=address.to_string();c.max_host_bytes=64<<20;c.max_frame_bytes=65536;
    c.transport=omni_flow_data_flow_v2::service::config::TransportConfig::Mooncake {
        library:std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required").into(),host:"127.0.0.1".into(),port:0,
        protocol:omni_flow_data_flow_v2::transfer_engine::Protocol::Tcp,timeout_ms:1000};
    let secret="DFV2_INSTALLED_PRELOAD_RPC_SECRET";let token="installed-preload-rpc-secret-000000000000";
    std::env::set_var(secret,token);
    c.remote=Some(RemoteConfig {bind:address,namespace:c.namespace.clone(),token_env:secret.into(),allowed_peers:vec![address.ip()],
        max_connections:2,handshake_ms:1000,staging_pool:Some("host".into()),preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1<<20});
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);drop(startup);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());let owner=client.owner().unwrap();
    register_kv_preload_model(&client,&c);
    let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"target".into(),endpoint:c.endpoint.clone(),parameters:vec!["kv".into()],revision:"v1".into()};
    let page=|page_id|PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s1".into(),component:"kv".into(),page_id};
    let members=(0..2).map(|index|PreloadSourceMember {participant:format!("source-{index}"),provider:c.endpoint.clone(),epoch:owner.epoch}).collect::<Vec<_>>();
    let install=|request,session:&str|client.call(json!({"method":"transfer","request":{"operation":"install_preload_batch","owner":owner,
        "request":request,"preload_operation":1,"session":session,"target":target,"members":members.iter().enumerate().map(|(i,source)|PreloadSourceAssignment {source:source.clone(),pages:vec![page(i as u64+1)]}).collect::<Vec<_>>()}}));
    let receiver:PreloadAdmission=serde_json::from_value(install(2,"session").unwrap()["receiver"].clone()).unwrap();
    assert!(matches!(install(4,"session"),Err(DataFlowError::Capacity(_))),"unconnected installed members already reserve metadata capacity");
    assert!(install(2,"another-session").is_err(),"an existing allocation cannot change its session");
    let mut changed_target=target.clone();changed_target.role="another-target".into();
    assert!(client.call(json!({"method":"transfer","request":{"operation":"install_preload_batch","owner":owner,
        "request":2,"preload_operation":1,"session":"session","target":changed_target,
        "members":members.iter().enumerate().map(|(i,source)|PreloadSourceAssignment {source:source.clone(),pages:vec![page(i as u64+1)]}).collect::<Vec<_>>()}})).is_err(),
        "reinstall must not change the original target, even with identical resolved pools");
    let connect=|receiver:&PreloadAdmission,member:usize,session:&str|block_on(connect_preload(address,&PreloadRequest {
        namespace:c.namespace.clone(),token:token.into(),provider:c.endpoint.clone(),epoch:owner.epoch,
        preload:PreloadSelector {install:None,session:session.into(),target:target.clone(),batch:Some(PreloadBatchAttachment {receiver:receiver.clone(),member:members[member].clone()})}},Duration::from_secs(3)));
    assert!(matches!(connect(&receiver,0,"wrong-session"),Err(DataFlowError::Transfer(_))));
    // A correct receiver/member capability must not accept a different target
    // manifest, even when the changed field resolves to the same local pools.
    for changed in 0..3 {
        let mut wrong=target.clone();
        match changed {0=>wrong.role="another-target".into(),1=>wrong.revision="another-revision".into(),
            _=>wrong.placement=omni_flow_data_flow_v2::global_param::transfers::PreloadPlacement::BelowL1}
        let result=block_on(connect_preload(address,&PreloadRequest {
            namespace:c.namespace.clone(),token:token.into(),provider:c.endpoint.clone(),epoch:owner.epoch,
            preload:PreloadSelector {install:None,session:"session".into(),target:wrong,
                batch:Some(PreloadBatchAttachment {receiver:receiver.clone(),member:members[0].clone()})}},Duration::from_secs(3)));
        assert!(result.is_err(),"an installed batch accepted a changed target manifest: {changed}");
    }
    let (_,mut first)=connect(&receiver,0,"session").unwrap();first.set_nonblocking(false).unwrap();first.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let metadata=RedisMetadata::new(&redis.url,&c.namespace,2,Duration::from_secs(2)).unwrap();
    let mut sources=Vec::new();
    for id in 1..=2 {
        client.call(json!({"method":"initialize","resource":"cache","component":"kv","page_id":id,"pool":"ssd","bytes":vec![id as u8;8]})).unwrap();
        let deadline=Instant::now()+Duration::from_secs(3);
        loop {
            let rows=block_on(metadata.query_ready_batch(&[page(id)])).unwrap().remove(0);
            if !rows.is_empty() {sources.push(rows);break;}
            assert!(Instant::now()<deadline,"source publication missing");thread::sleep(Duration::from_millis(5));
        }
    }
    let send=|stream:&mut std::net::TcpStream,index:usize|writeln!(stream,"{}",json!({"version":1,"offset":0,
        "pages":[page(index as u64+1)],"sources":[sources[index]],"complete":true})).unwrap();
    send(&mut first,0);thread::sleep(Duration::from_millis(60));
    assert!(client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":1,"pool":"kv_preload_host"})).is_err());
    let (_,mut second)=connect(&receiver,1,"session").unwrap();second.set_nonblocking(false).unwrap();second.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    send(&mut second,1);
    for stream in [&mut first,&mut second] {let mut ack=String::new();BufReader::new(stream).read_line(&mut ack).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&ack).unwrap()["state"],"ready");}
    for id in 1..=2 {assert_eq!(client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":id,"pool":"kv_preload_host"})).unwrap()["bytes"],json!(vec![id as u8;8]));}
    client.call(json!({"method":"transfer","request":{"operation":"cancel_preload","owner":owner,"request":2,"preload_operation":1}})).unwrap();
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {let status=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":2}})).unwrap();
        let state=status["operations"][0]["status"]["state"].as_str().unwrap();if matches!(state,"cancelled"|"failed") {break;}
        assert!(Instant::now()<deadline,"batch cancellation did not drain: {status}");thread::sleep(Duration::from_millis(5));}
    client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":2}})).unwrap();
    assert!(matches!(connect(&receiver,0,"session"),Err(DataFlowError::Transfer(_))),"retired batch must reject rather than create a new owner");
    // Demand can arrive before receiver installation. Closing the prepared
    // handle must seal that generation without admitting a task or retiring the
    // caller's existing request; a new receiver can still use that request.
    client.call(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":3,"session":"session"}})).unwrap();
    let prepared=omni_flow_data_flow_v2::sdk::preload::NativePreloadBatch::prepare(client.clone(),3,"session".into(),target.clone(),
        members.iter().enumerate().map(|(i,source)|PreloadSourceAssignment {source:source.clone(),pages:vec![page(i as u64+1)]}).collect()).unwrap();
    assert_eq!(block_on(prepared.close_async()).unwrap()["released"],true);
    assert!(matches!(block_on(prepared.install_async()),Err(DataFlowError::Stale(_))));
    let idle=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":3}})).unwrap();
    assert!(idle["operations"].as_array().unwrap().is_empty(),"preinstall close must not admit a ghost task");
    // A fresh generation must still admit after both old connection permits drain.
    let batch=omni_flow_data_flow_v2::sdk::preload::NativePreloadBatch::prepare(client.clone(),3,"session".into(),target.clone(),
        members.iter().enumerate().map(|(i,source)|PreloadSourceAssignment {source:source.clone(),pages:vec![page(i as u64+1)]}).collect()).unwrap();
    let original=batch.admission();
    let next=block_on(batch.install_async()).unwrap();assert!(next==original);
    assert!(block_on(batch.install_async()).unwrap()==original,"replay must retain original operation and connection reservations");
    let (_admission,_channel)=connect(&next,0,"session").unwrap();
    assert_eq!(block_on(batch.close_async()).unwrap()["released"],true);
    assert!(matches!(block_on(batch.install_async()),Err(DataFlowError::Stale(_))));
    assert!(matches!(connect(&next,1,"session"),Err(DataFlowError::Transfer(_))),"closed generation cannot attach missing source");
    client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":3}})).unwrap();
    // Production source jobs must attach to the installed generation, send
    // exactly their assignment, and ignore unrelated publication notices.
    let assigned=members.iter().enumerate().map(|(i,source)|PreloadSourceAssignment {
        source:source.clone(),pages:vec![page(i as u64+3),page(i as u64+13)]}).collect::<Vec<_>>();
    for id in [3,4,13,14] {
        client.call(json!({"method":"initialize","resource":"cache","component":"kv","page_id":id,"pool":"ssd","bytes":vec![id as u8;8]})).unwrap();
    }
    let batch=omni_flow_data_flow_v2::sdk::preload::NativePreloadBatch::prepare(client.clone(),5,"session".into(),target.clone(),assigned.clone()).unwrap();
    let installed=block_on(batch.install_async()).unwrap();
    let mut reordered=assigned.clone();reordered.reverse();
    for assignment in &mut reordered {assignment.pages.reverse();}
    let replay=client.call(json!({"method":"transfer","request":{"operation":"install_preload_batch","owner":owner,
        "request":5,"preload_operation":installed.operation,"session":"session","target":target,"members":reordered}})).unwrap();
    assert_eq!(replay["receiver"],json!(installed),"page order cannot change original receiver identity");
    let publish=|request,assignment:&PreloadSourceAssignment|client.call(json!({"method":"transfer","request":{
        "operation":"submit_preload_batch_source","owner":owner,"request":request,"preload_operation":1,
        "session":"session","target":target,"receiver":installed,"assignment":assignment}}));
    let mut wrong=assigned[0].clone();wrong.source.provider="127.0.0.1:1".into();
    assert!(matches!(publish(8,&wrong),Err(DataFlowError::Stale(_))));
    // Allocation membership is unordered. Independent source serialization
    // must not change the complete-roster check or the bytes copied.
    let sources=assigned.iter().enumerate().rev().map(|(index,assignment)| {
        let mut assignment=assignment.clone();assignment.pages.reverse();
        omni_flow_data_flow_v2::sdk::preload::NativePreloadBatchSource::prepare(client.clone(),6+index as u64,
            "session".into(),target.clone(),installed.clone(),assignment).unwrap()}).collect::<Vec<_>>();
    block_on(batch.submit_sources_async(&sources)).unwrap();
    for (index,assignment) in assigned.iter().enumerate() {
        let request=6+index as u64;
        let reports=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).unwrap();
        assert_eq!(reports["operations"].as_array().unwrap().len(),1);
        let operation=reports["operations"][0]["operation"].as_u64().unwrap();
        let mut assignment=assignment.clone();assignment.pages.reverse();
        client.call(json!({"method":"transfer","request":{"operation":"submit_preload_batch_source","owner":owner,
            "request":request,"preload_operation":operation,"session":"session","target":target,
            "receiver":installed,"assignment":assignment}})).unwrap();
        assignment.pages.push(assignment.pages[0].clone());
        assert!(matches!(client.call(json!({"method":"transfer","request":{"operation":"submit_preload_batch_source","owner":owner,
            "request":request,"preload_operation":operation,"session":"session","target":target,
            "receiver":installed,"assignment":assignment}})),Err(DataFlowError::Invalid(_))),"canonicalization must not deduplicate an invalid command");
        assignment.pages.pop();assignment.pages[0].page_id=999;
        assert!(matches!(client.call(json!({"method":"transfer","request":{"operation":"submit_preload_batch_source","owner":owner,
            "request":request,"preload_operation":operation,"session":"session","target":target,
            "receiver":installed,"assignment":assignment}})),Err(DataFlowError::Invalid(_))),"a real projection change must still reject");
        let reports=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).unwrap();
        assert_eq!(reports["operations"].as_array().unwrap().len(),1,"replay must not allocate another source operation");
    }
    let deadline=Instant::now()+Duration::from_secs(5);
    for id in [3,4,13,14] {loop {
        match client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":id,"pool":"kv_preload_host"})) {
            Ok(value)=>{assert_eq!(value["bytes"],json!(vec![id as u8;8]));break;},
            Err(error)=>{assert!(Instant::now()<deadline,"assigned native source failed to materialize: {error}");thread::sleep(Duration::from_millis(10));}
        }
    }}
    assert_eq!(block_on(batch.close_async()).unwrap()["released"],true);
    for source in &sources {assert_eq!(block_on(source.close_async()).unwrap()["released"],true);}
    for request in [5,6,7] {
        client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":request}})).unwrap();
    }
    // One missing source fails the entire collection without copying the
    // other member's valid page or retaining a partial-completion marker.
    client.call(json!({"method":"initialize","resource":"cache","component":"kv","page_id":5,"pool":"ssd","bytes":vec![5u8;8]})).unwrap();
    let assigned=members.iter().enumerate().map(|(i,source)|PreloadSourceAssignment {
        source:source.clone(),pages:vec![page(i as u64+5)]}).collect::<Vec<_>>();
    let batch=omni_flow_data_flow_v2::sdk::preload::NativePreloadBatch::prepare(client.clone(),9,"session".into(),target.clone(),assigned.clone()).unwrap();
    let installed=block_on(batch.install_async()).unwrap();
    for (index,assignment) in assigned.iter().enumerate() {
        client.call(json!({"method":"transfer","request":{"operation":"submit_preload_batch_source","owner":owner,
            "request":10+index,"preload_operation":1,"session":"session","target":target,"receiver":installed,"assignment":assignment}})).unwrap();
    }
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        if block_on(batch.check_async()).is_err() {break;}
        assert!(Instant::now()<deadline,"missing assigned source did not abort the whole receiver");
        thread::sleep(Duration::from_millis(10));
    }
    for id in 5..=6 {
        assert!(client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":id,"pool":"kv_preload_host"})).is_err(),
            "no member may copy before the complete assigned command set");
    }
    assert_eq!(block_on(batch.close_async()).unwrap()["released"],true);
    for request in [9,10,11] {
        client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":request}})).unwrap();
    }
    // Actual demand RPC must revoke an installed generation without a client
    // cancel_preload call, including when the requested bytes are already hot.
    let receiving:PreloadAdmission=serde_json::from_value(install(100,"session").unwrap()["receiver"].clone()).unwrap();
    assert!(matches!(client.call(json!({"method":"transfer","request":{"operation":"submit_prefix_match","owner":owner,"request":100,
        "operation_id":2,"components":[{"resource":"cache","component":"kv","pool":"kv_preload_host"}],"page_ids":[1,2]}})),Err(DataFlowError::Invalid(_))),
        "receiver scope cannot also own a demand operation");
    let untouched=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":100}})).unwrap();
    assert_eq!(untouched["operations"].as_array().unwrap().len(),1,"rejected alias must not create an operation");
    client.call(json!({"method":"transfer","request":{"operation":"submit_prefix_match","owner":owner,"request":101,
        "operation_id":1,"components":[{"resource":"cache","component":"kv","pool":"kv_preload_host"}],"page_ids":[1,2]}})).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let status=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":101}})).unwrap();
        if status["operations"][0]["status"]["state"]=="prefix_matched" {break;}
        assert!(Instant::now()<deadline,"demand RPC did not finish after speculative drain: {status}");
        thread::sleep(Duration::from_millis(5));
    }
    let retired=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":100}})).unwrap();
    assert_eq!(retired["operations"][0]["status"]["state"],"cancelled");
    assert!(connect(&receiving,0,"session").is_err(),"actual demand must seal the old receiver admission");
    for request in [100,101] {client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":request}})).unwrap();}
    // A zero-page allocation is a complete generation, not missing members.
    // Even without any copies, no acknowledgement may precede the last command.
    let empty:PreloadAdmission=serde_json::from_value(client.call(json!({"method":"transfer","request":{
        "operation":"install_preload_batch","owner":owner,"request":200,"preload_operation":1,
        "session":"session","target":target,"members":members.iter().map(|source|
            PreloadSourceAssignment {source:source.clone(),pages:vec![]}).collect::<Vec<_>>()}})).unwrap()["receiver"].clone()).unwrap();
    let (_,mut left)=connect(&empty,0,"session").unwrap();left.set_nonblocking(false).unwrap();
    left.set_read_timeout(Some(Duration::from_millis(80))).unwrap();
    writeln!(left,"{}",json!({"version":1,"offset":0,"pages":[],"sources":[],"complete":true})).unwrap();
    let mut ack=String::new();
    let error=BufReader::new(&mut left).read_line(&mut ack).unwrap_err();
    assert!(matches!(error.kind(),std::io::ErrorKind::WouldBlock|std::io::ErrorKind::TimedOut));
    let (_,mut right)=connect(&empty,1,"session").unwrap();right.set_nonblocking(false).unwrap();
    writeln!(right,"{}",json!({"version":1,"offset":0,"pages":[],"sources":[],"complete":true})).unwrap();
    for stream in [&mut left,&mut right] {
        stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut ack=String::new();BufReader::new(stream).read_line(&mut ack).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&ack).unwrap(),json!({"state":"ready","version":1}));
    }
    client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":200}})).unwrap();
    drop(left);drop(right);
    // A cold generate has no prefix page IDs. Allocation must still take
    // over the same session/pool, including a completely empty source roster.
    let cold:PreloadAdmission=serde_json::from_value(client.call(json!({"method":"transfer","request":{
        "operation":"install_preload_batch","owner":owner,"request":300,"preload_operation":1,
        "session":"cold","target":target,"members":members.iter().map(|source|
            PreloadSourceAssignment {source:source.clone(),pages:vec![]}).collect::<Vec<_>>()}})).unwrap()["receiver"].clone()).unwrap();
    for (request_id,session) in [(301,"unrelated"),(302,"cold")] {
        client.call(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,
            "request":request_id,"session":session}})).unwrap();
        assert_eq!(private_alloc::control(&c.socket,json!({"operation":"submit_allocation_groups","owner":owner,"request":request_id,
            "items":[{"operation":1,"aligned":true,"branches":[{"branch":0,"resource":"cache","component":"kv","source":"kv_preload_host","target":"kv_preload_host","read_page_ids":[],"cow_page_ids":[],"scratch_pages":1}]}]}))["status"],"ok");
        private_alloc::wait_state(&c.socket,&json!(owner),request_id,"prepared");
        let status=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":300}})).unwrap();
        if session=="cold" {
            assert_eq!(status["operations"][0]["status"]["state"],"cancelled");
        } else {
            assert_ne!(status["operations"][0]["status"]["state"],"cancelled","another session must not revoke this batch");
        }
        assert_eq!(private_alloc::end(&c.socket,&json!(owner),request_id,"release_request")["data"]["released"],true);
    }
    assert!(connect(&cold,0,"cold").is_err(),"cold allocation must seal the original batch");
    assert_eq!(private_alloc::end(&c.socket,&json!(owner),300,"release_request")["data"]["released"],true);
    // Production publication handshakes install on the target's original
    // connection-owned request. No source-side client impersonates that owner.
    let remote_install=|members:Vec<PreloadSourceAssignment>,session:&str| {
        let member=members[0].source.clone();
        block_on(connect_preload(address,&PreloadRequest {namespace:c.namespace.clone(),token:token.into(),
            provider:c.endpoint.clone(),epoch:owner.epoch,preload:PreloadSelector {
                session:session.into(),target:target.clone(),batch:None,install:Some(PreloadBatchInstall {members,member})}},Duration::from_secs(3)))
    };
    let empty_assignments=members.iter().map(|source|PreloadSourceAssignment {source:source.clone(),pages:vec![]}).collect::<Vec<_>>();
    let (automatic,mut waiting)=remote_install(empty_assignments,"automatic-cold").unwrap();
    assert_ne!(automatic.owner,owner,"target retains its own native owner, not the source client owner");
    waiting.set_nonblocking(false).unwrap();waiting.set_read_timeout(Some(Duration::from_millis(80))).unwrap();
    writeln!(waiting,"{}",json!({"version":1,"offset":0,"pages":[],"sources":[],"complete":true})).unwrap();
    let mut ack=String::new();let pending=BufReader::new(&mut waiting).read_line(&mut ack).unwrap_err();
    assert!(matches!(pending.kind(),std::io::ErrorKind::WouldBlock|std::io::ErrorKind::TimedOut),"full explicit roster must await empty second member");
    client.call(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":400,"session":"automatic-cold"}})).unwrap();
    assert_eq!(private_alloc::control(&c.socket,json!({"operation":"submit_allocation_groups","owner":owner,"request":400,
        "items":[{"operation":1,"aligned":true,"branches":[{"branch":0,"resource":"cache","component":"kv","source":"kv_preload_host","target":"kv_preload_host","read_page_ids":[],"cow_page_ids":[],"scratch_pages":1}]}]}))["status"],"ok");
    private_alloc::wait_state(&c.socket,&json!(owner),400,"prepared");
    waiting.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    assert_eq!(BufReader::new(&mut waiting).read_line(&mut ack).unwrap(),0,"cold generate must close and drain the automatic target batch");
    assert!(connect(&automatic,1,"automatic-cold").is_err(),"generate takeover cannot re-open the old target admission");
    assert_eq!(private_alloc::end(&c.socket,&json!(owner),400,"release_request")["data"]["released"],true);
    drop(waiting);
    // A sender cannot change source provider/epoch or invent a physical
    // generation merely by supplying a complete wire roster.
    client.call(json!({"method":"initialize","resource":"cache","component":"kv","page_id":99,"pool":"ssd","bytes":vec![99u8;8]})).unwrap();
    let deadline=Instant::now()+Duration::from_secs(3);
    let originals=loop {
        let rows=block_on(metadata.query_ready_batch(&[page(99)])).unwrap().remove(0);
        if !rows.is_empty() {break rows;}
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(5));
    };
    for invalid in ["provider","epoch","generation"] {
        let mut source=members[0].clone();let mut descriptors=originals.clone();
        match invalid {
            "provider"=>source.provider="wrong-provider".into(),
            "epoch"=>source.epoch=source.epoch.checked_add(1).unwrap(),
            _=>descriptors[0].generation="18446744073709551615".into()}
        let (_,mut rejected)=remote_install(vec![PreloadSourceAssignment {source,pages:vec![page(99)]}],"wrong-proof").unwrap();
        rejected.set_nonblocking(false).unwrap();rejected.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        writeln!(rejected,"{}",json!({"version":1,"offset":0,"pages":[page(99)],"sources":[descriptors],"complete":true})).unwrap();
        let mut ack=String::new();assert_eq!(BufReader::new(&mut rejected).read_line(&mut ack).unwrap(),0,"invalid {invalid} must not ACK");
        assert!(client.call(json!({"method":"read","resource":"cache","component":"kv","page_id":99,"pool":"kv_preload_host"})).is_err());
    }
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn complete_publication_subscription_installs_native_target_batches() {
    complete_publication_subscription();
}

fn complete_publication_subscription() {
    use omni_flow_data_flow_v2::{service::protocol::HostAttach,global_param::request_refs::RankComponent};
    let redis=RedisServer::start();
    let dirs=[tempfile::tempdir().unwrap(),tempfile::tempdir().unwrap()];
    let secret="DFV2_PUBLICATION_SUBSCRIPTION_SECRET";
    std::env::set_var(secret,"publication-subscription-secret-0000000000");
    let mut configs=Vec::new();let mut daemons=Vec::new();let mut clients=Vec::new();
    let startup=STARTUP.lock().unwrap_or_else(|error|error.into_inner());
    for dir in &dirs {
        let mut c=config(dir.path(),true);
        enable_preload_registration(&mut c);
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address=listener.local_addr().unwrap();drop(listener);
        c.endpoint=address.to_string();c.max_host_bytes=64<<20;c.max_frame_bytes=65536;c.io_timeout_ms=2000;
        c.transport=omni_flow_data_flow_v2::service::config::TransportConfig::Mooncake {
            library:std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required").into(),
            host:"127.0.0.1".into(),port:0,protocol:omni_flow_data_flow_v2::transfer_engine::Protocol::Tcp,timeout_ms:2000};
        c.remote=Some(RemoteConfig {bind:address,namespace:c.namespace.clone(),token_env:secret.into(),allowed_peers:vec![address.ip()],
            max_connections:4,handshake_ms:2000,staging_pool:Some("host".into()),preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1<<20});
        let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
        clients.push(std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap()));
        configs.push(c);daemons.push(daemon);
    }
    drop(startup);
    let source=&clients[0];let owner=source.owner().unwrap();let target=&clients[1];
    register_kv_preload_model(target,&configs[1]);
    let parent=block_on(source.begin_named_request_async("subscription",Some("session"))).unwrap();
    let preload=block_on(omni_flow_data_flow_v2::sdk::preload::NativePreload::new_async(source.clone(),"session".into(),parent,
        PreloadTarget {placement:Default::default(),direction:Default::default(),role:"target".into(),endpoint:configs[1].endpoint.clone(),parameters:vec!["kv".into()],revision:"v1".into()})).unwrap();
    source.call(json!({"method":"transfer","request":{"operation":"begin_request_children","owner":owner,
        "parent":parent,"children":[[2,"session"]]}})).unwrap();
    assert_eq!(private_alloc::submit(&configs[0].socket,json!(owner),2,
        vec![private_alloc::private(1,"host",vec![],6)])["status"],"ok");
    private_alloc::wait_state(&configs[0].socket,&json!(owner),2,"prepared");
    let read=|page_id|target.call(json!({"method":"read","resource":"cache","component":"kv","page_id":page_id,"pool":"kv_preload_host"}));
    for batch in 0..3u64 {
        let data=10+batch*3;let empty=data+1;let group=data+2;
        for (operation,index) in [(data,batch*2),(empty,batch*2+1)] {
            source.call(json!({"method":"transfer","request":{"operation":"submit_native_producer","owner":owner,"request":2,
                "producer_operation":operation,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[index]}],"pages":[]}})).unwrap();
        }
        source.call(json!({"method":"transfer","request":{"operation":"collect_native_producers","owner":owner,"request":2,
            "group_operation":group,"allocation_operation":1,"producer_operations":[data,empty]}})).unwrap();
        let participant=RankComponent {rank:0,component:0};
        let mut pending=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&configs[0].socket,&HostAttach {
            host:true,owner,request:2,operation:empty,participant},Duration::from_secs(2))}.unwrap();
        let mut produced=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&configs[0].socket,&HostAttach {
            host:true,owner,request:2,operation:data,participant},Duration::from_secs(2))}.unwrap();
        unsafe {
            for view in produced.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,batch as u8+1,view.bytes);}
            produced.close().unwrap();
        }
        source.call(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":owner,"request":2,
            "producer_operation":data,"indices":if batch==1 {vec![]} else {vec![0]},
            "pages":if batch==1 {vec![]} else {vec![json!({"resource":"cache","component":"kv","page_id":batch+1})]}}})).unwrap();
        block_on(omni_flow_data_flow_v2::sdk::wait_operation_async(source,owner,2,data)).unwrap();
        thread::sleep(Duration::from_millis(75));
        assert!(read(batch+1).is_err(),"incomplete group reached target before empty contributor finished");
        source.call(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":owner,"request":2,
            "producer_operation":empty,"indices":[],"pages":[]}})).unwrap();
        unsafe {pending.close().unwrap();}
        block_on(omni_flow_data_flow_v2::sdk::wait_operation_async(source,owner,2,group)).unwrap();
        if batch==1 {continue;}
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if let Ok(result)=read(batch+1) {assert_eq!(result["bytes"],json!(vec![batch as u8+1;8]));break;}
            assert!(Instant::now()<deadline,"production subscription failed: {:?}",block_on(preload.status_async()));
            thread::sleep(Duration::from_millis(5));
        }
    }
    assert!(read(2).is_err(),"the middle all-empty batch cannot invent data");
    assert_eq!(block_on(preload.close_async()).unwrap()["released"],true);
    for client in &clients {client.close();}
    for (daemon,c) in daemons.iter_mut().zip(&configs) {
        assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
        assert!(exit_status(daemon).success());
    }
}

#[test]
fn partial_subscription_capacity_failure_drains_original_request_and_tmp() {
    use omni_flow_data_flow_v2::{service::registry::PoolDomain,service::protocol::HostAttach,
        global_param::request_refs::RankComponent};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    let startup=STARTUP.lock().unwrap_or_else(|error|error.into_inner());
    let reservation=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address=reservation.local_addr().unwrap();drop(reservation);
    let secret="DFV2_PARTIAL_SUBSCRIPTION_SECRET";std::env::set_var(secret,"partial-subscription-secret-000000000000");
    c.endpoint=address.to_string();c.max_host_bytes=32<<20;c.max_frame_bytes=65536;c.io_timeout_ms=2000;
    c.pools.push(PoolConfig {name:"tmp-tensors".into(),slots:4,page_bytes:32,storage:PoolStorage::Host,reserved_prefix_slots:0});
    c.pool_domains.insert("tmp-tensors".into(),PoolDomain::Tmp);
    c.transport=omni_flow_data_flow_v2::service::config::TransportConfig::Mooncake {
        library:std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required").into(),
        host:"127.0.0.1".into(),port:0,protocol:omni_flow_data_flow_v2::transfer_engine::Protocol::Tcp,timeout_ms:2000};
    // Deliberately force a real partial admission. Production capacity is unchanged.
    c.remote=Some(RemoteConfig {bind:address,namespace:c.namespace.clone(),token_env:secret.into(),allowed_peers:vec![address.ip()],
        max_connections:1,handshake_ms:2000,staging_pool:Some("host".into()),preload_collection_timeout_ms:300000,preload_max_metadata_bytes:1<<20});
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);drop(startup);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let owner=client.owner().unwrap();
    for generation in 0..3 {
        let session=format!("partial-{generation}");
        let request_id=block_on(client.begin_named_request_async("partial",Some(&session))).unwrap();
        let operation=client.next_operation_id(request_id).unwrap();
        client.call(json!({"method":"tmp","request":{"operation":"submit_tensor","owner":owner,"request":request_id,
            "operation_id":operation,"pool":"tmp-tensors","names":["input"],"specs":[{"dtype":"u8","shape":[32]}]}})).unwrap();
        let mut writer=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&c.socket,&HostAttach {
            host:true,owner,request:request_id,operation,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
        unsafe {for view in writer.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,42,view.bytes);}writer.close().unwrap();}drop(writer);
        block_on(omni_flow_data_flow_v2::sdk::wait_operation_async(&client,owner,request_id,operation)).unwrap();
        let routing=json!({"kv":[
            {"role":"left","memory_manager":{"ip":address.ip().to_string(),"port":address.port()}},
            {"role":"right","memory_manager":{"ip":address.ip().to_string(),"port":address.port()}}]});
        let failure=block_on(client.preload_named_subscribers("partial",&session,"fixture","v1","",routing)).unwrap_err();
        assert!(failure.to_string().contains("preload source connection/metadata budget"),"{failure}");
        assert_eq!(client.cleanup_named_request_id("partial",Some(&session)).unwrap(),Some(request_id),"failed admission retains original physical owner");
        block_on(client.cancel_named_request_generation_async("partial",Some(&session),request_id)).unwrap();
        assert!(block_on(client.finish_named_request_generation_async("partial",Some(&session),request_id,true)).unwrap()["released"]==true);
        assert_eq!(client.cleanup_named_request_id("partial",Some(&session)).unwrap(),None);
        let health=client.call(json!({"method":"health"})).unwrap();
        assert_eq!(health["tmp_used_bytes"],0,"{health}");
        assert_eq!(health["allocation_scheduler"]["records"],0,"{health}");
        assert_eq!(health["global_held_references"],0,"{health}");
        assert_eq!(health["global_private_quarantined_pages"],0,"{health}");
        // The next iteration must admit one original source again. This proves
        // the actual connection reservation was returned, not just hidden.
    }
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
