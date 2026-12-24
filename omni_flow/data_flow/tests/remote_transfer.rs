#![cfg(feature="native-transfer-tests")]
//! Real TE + Redis + authenticated source listener, no raw client addresses.
use omni_flow_data_flow_v2::{Transport,global_param::{metadata::redis::{RedisMetadata,PublishedReplica},replicas::{ReplicaStore,PageIdentity,ReplicaKey},
    transfers::{PhysicalTransfers,TransferLimits,SequenceMaterializer,SequencePageTarget}},
    memory::{Location,StorageMedium,ReadOutcome},service::remote::{self,RemoteConfig,RemoteMaterializer,RemoteServer},
    transfer_engine::{NativeEngine,Protocol,transport::MooncakeTransport}};
use omni_native_runtime::task::block_on;
use std::{sync::Arc,net::TcpListener,time::{Duration,Instant},task::Poll,path::PathBuf};
#[path="support/redis.rs"]mod redis_fixture;

fn limits()->TransferLimits {TransferLimits {workers:2,capacity:16,reserved_demand:1,max_records:128,max_active_bytes:16*1024*1024,aging_ms:100}}
fn tp_layout(heads:&[&str])->omni_flow_data_flow_v2::core::layout::LayoutSpec {
    use omni_flow_data_flow_v2::core::layout::*;
    LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![heads.iter().map(|s|s.to_string()).collect()],
        tensor:TensorSchema {page_size:32768,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}
}
#[track_caller]
fn wait(mut check:impl FnMut()->bool) {let timeout=std::env::var("OMNI_REMOTE_DEADLINE_SECS").ok().map(|n|n.parse().unwrap()).unwrap_or(15);let deadline=Instant::now()+Duration::from_secs(timeout);while !check(){assert!(Instant::now()<deadline,"native completion deadline");std::thread::sleep(Duration::from_millis(2));}}
fn checked_native_child(name:&str)->bool {
    const KEY:&str="OMNI_REMOTE_CHECKED_CHILD";
    if std::env::var(KEY).as_deref()==Ok(name) {return true;}
    let output=std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact",name,"--include-ignored","--nocapture","--test-threads=1"])
        .env(KEY,name).output().unwrap();
    let stdout=String::from_utf8_lossy(&output.stdout);let stderr=String::from_utf8_lossy(&output.stderr);
    print!("{stdout}");eprint!("{stderr}");
    assert!(output.status.success(),"native remote gate failed");
    assert!(!stdout.contains("detected slice leak") && !stderr.contains("detected slice leak"),"native SDK reported slice leak");false
}

#[test]
fn exact_layout_prefix_fixture_requires_registered_physical_schema() {
    use omni_flow_data_flow_v2::global_param::local_transport::LocalTransport;
    let transport=Arc::new(LocalTransport::default());
    let source=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    transport.register_location(source.location.clone(),1,65536).unwrap();
    let allocations=transport.allocate_replicas(&source.location,65536,1).unwrap();
    let descriptor=PublishedReplica::from_allocation(&source,&allocations[0]).unwrap();
    let store=ReplicaStore::new(transport.clone());
    let mut target=source.clone();target.location.endpoint="target".into();
    let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:0};
    assert!(store.select_reshard_sources(&page,&target,&[descriptor.clone()]).unwrap().is_none(),"layout name alone cannot authorize physical transfer");
    store.register_component_layout("tp1".into(),"kv".into(),tp_layout(&["h0","h1"])).unwrap();
    let selected=store.select_reshard_sources(&page,&target,&[descriptor]).unwrap().unwrap();
    assert_eq!(selected.len(),1);assert_eq!(selected[0].bytes,"65536");
    transport.free_replicas(&allocations).unwrap();
}

#[test]
fn authenticated_remote_materialization_fences_all_pages_before_ready_and_releases_source() {
    if !checked_native_child("authenticated_remote_materialization_fences_all_pages_before_ready_and_releases_source") {return;}
    run_authenticated_materialization(false,false,false);
}

#[test]
fn authenticated_later_wave_failure_rolls_back_whole_target_group() {
    if !checked_native_child("authenticated_later_wave_failure_rolls_back_whole_target_group") {return;}
    run_authenticated_materialization(true,false,false);
}

#[test]
fn authenticated_remote_lands_in_original_full_request_slots() {
    if !checked_native_child("authenticated_remote_lands_in_original_full_request_slots") {return;}
    run_authenticated_materialization(false,true,false);
}

#[test]
fn authenticated_request_landing_later_wave_failure_keeps_target_private() {
    if !checked_native_child("authenticated_request_landing_later_wave_failure_keeps_target_private") {return;}
    run_authenticated_materialization(true,true,false);
}

#[test]
fn authenticated_later_busy_retries_without_replaying_accepted_pages() {
    if !checked_native_child("authenticated_later_busy_retries_without_replaying_accepted_pages") {return;}
    run_authenticated_materialization(true,false,true);
}

#[test]
fn authenticated_landing_busy_retries_without_replaying_accepted_pages() {
    if !checked_native_child("authenticated_landing_busy_retries_without_replaying_accepted_pages") {return;}
    run_authenticated_materialization(true,true,true);
}

fn run_authenticated_materialization(fail_after_first_wave:bool,granted:bool,capacity_refusal:bool) {
    let terminal_failure=fail_after_first_wave && !capacity_refusal;
    let started=Instant::now();
    let redis=redis_fixture::Server::new();let namespace="remote-native-materializer";
    let metadata=Arc::new(RedisMetadata::new(&redis.url,namespace,4,Duration::from_secs(2)).unwrap());
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_|"127.0.0.1".into());
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref(){Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit native protocol required")};
    let control=TcpListener::bind("127.0.0.1:0").unwrap();let address=control.local_addr().unwrap();drop(control);
    let provider=address.to_string();let bytes=8;let count:usize=std::env::var("OMNI_REMOTE_PAGE_COUNT").ok().map(|n|n.parse().unwrap()).unwrap_or(600);
    assert!(count>=600 && count%2==0 && count<=131072);
    let route=|key:&ReplicaKey,page:&PageIdentity| {let mut key=key.clone();if page.component.as_ref()=="value" {key.location.pool.push_str("-value");}key};
    let make=|endpoint:&str| {
        let engine=NativeEngine::new(&library,&host,0,protocol).unwrap();
        let transport=Arc::new(MooncakeTransport::new(engine,endpoint.into(),1,Duration::from_secs(10)).unwrap());
        let key=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:endpoint.into(),epoch:1,pool:"registered".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),count/2,bytes).unwrap();
        let mut other=key.location.clone();other.pool.push_str("-value");transport.register_location(other,count/2,bytes).unwrap();
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));(transport,store,key)
    };
    let (_source_transport,source,source_key)=make(&provider);let (target_transport,target,target_key)=make("target");
    let mut layout=tp_layout(&["h0","h1"]);layout.tensor.page_size=4;
    for component in ["kv","value"] {
        source.register_component_layout("tp1".into(),component.into(),layout.clone()).unwrap();
        target.register_component_layout("tp1".into(),component.into(),layout.clone()).unwrap();
    }
    let pages:Vec<_>=(0..count).map(|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:if id<count/2 {"kv".into()} else {"value".into()},page_id:(id%(count/2)) as u64}).collect();
    block_on(metadata.configure(&pages[0],vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap();
    block_on(metadata.heartbeat(&pages[0],&provider,1,600000)).unwrap();block_on(metadata.heartbeat(&pages[0],"target",1,600000)).unwrap();
    let published:Vec<_>=pages.iter().enumerate().map(|(id,page)|{
        let key=route(&source_key,page);let lease=block_on(source.initialize(page,&key,&vec![(id%200) as u8+11;bytes])).unwrap();
        PublishedReplica::from_allocation(&key,lease.allocation()).unwrap()
    }).collect();
    eprintln!("remote phase source_initialized count={count} elapsed={:?}",started.elapsed());
    let scheduler=Arc::new(PhysicalTransfers::new(1,source.clone(),limits()).unwrap());
    let source_calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let accepted=Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new()));
    let handler={let accepted=accepted.clone();let scheduler=scheduler.clone();let metadata=metadata.clone();let calls=source_calls.clone();Arc::new(move |request:Arc<remote::RemoteRequest>,channel| -> remote::RemoteFuture<omni_flow_data_flow_v2::memory::RemoteDescriptor> {let scheduler=scheduler.clone();let metadata=metadata.clone();let calls=calls.clone();let accepted=accepted.clone();Box::pin(async move {
        let call=calls.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
        if call%32==0 {eprintln!("remote phase source_wave call={call} elapsed={:?}",started.elapsed());}
        if fail_after_first_wave && call==1 {
            let reason="injected terminal admission failure after first real wave".into();
            return Err(if capacity_refusal {omni_flow_data_flow_v2::DataFlowError::Capacity(reason)}
                else {omni_flow_data_flow_v2::DataFlowError::Transfer(reason)});
        }
        let descriptor=remote::serve(&scheduler,metadata.clone(),&request,channel).await?;
        if capacity_refusal {
            let mut accepted=accepted.lock().unwrap();
            for row in &request.pages {assert!(accepted.insert(row.page.clone()),"Busy retry replayed an already accepted page");}
        }
        Ok(descriptor)
    })})};
    let token_env="OMNI_FLOW_V2_REMOTE_MATERIALIZER_TEST_SECRET";std::env::set_var(token_env,"0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0,staging_pool:None,bind:address,namespace:namespace.into(),token_env:token_env.into(),allowed_peers:vec![address.ip()],max_connections:2,handshake_ms:2000};
    let mut server=RemoteServer::start(config.clone(),provider.clone(),1,handler).unwrap();
    let mut bad=remote::RemoteRequest {frozen:None,typed:None,allow_device:false,speculative:false,transfer_protocol:Some(protocol),allowed_source_media:None,namespace:namespace.into(),token:"incorrect-token".into(),provider:provider.clone(),epoch:1,
        pages:vec![remote::RemotePage {page:pages[0].clone(),source:source_key.clone(),published:published[0].clone(),layout:None,transform:None}]};
    assert!(block_on(remote::connect(address,&bad,Duration::from_secs(2))).is_err());
    bad.token=std::env::var(token_env).unwrap();bad.epoch=2;
    assert!(block_on(remote::connect(address,&bad,Duration::from_secs(2))).is_err());
    let target_scheduler=PhysicalTransfers::new(1,target.clone(),limits()).unwrap();let owner=target_scheduler.open_owner().unwrap();
    let scope=target_scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let materializer=RemoteMaterializer::new(target.clone(),&config,16*1024*1024).unwrap();
    if granted {
        use omni_flow_data_flow_v2::global_param::{allocation_group::{AllocationGroup,AllocationBranch},
            allocation_plan::AllocationPlan,request_refs::{GlobalRequestRefs,RankComponent,RankSelection},
            transfers::{TransferStatus,ProducerPlan,LandingPlan,LandingCopy}};
        use omni_flow_data_flow_v2::memory::ImportedHostWrite;
        use std::os::unix::net::UnixStream;
        let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,count+16,count+16,target.clone()).unwrap());
        target_scheduler.bind_global_references(owner,refs.clone()).unwrap();
        let branches=pages.chunks(count/2).enumerate().map(|(branch,pages)|AllocationBranch {
            branch:branch as u64,plan:AllocationPlan {target:route(&target_key,&pages[0]),page_bytes:bytes,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:pages.len(), cow_copy_bytes: Vec::new()}}).collect();
        target_scheduler.submit_allocation_groups(owner,1,vec![(1,AllocationGroup {branches,aligned:false,
            persistent_workspace:false,reuse:None})],refs.clone()).unwrap();
        wait(||target_scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==1 && matches!(r.status,TransferStatus::PreparedGroup {..})));
        let allocation=refs.borrow_allocation_group(&scope,1).unwrap();
        let actual:Vec<_>=allocation.branches().unwrap().iter().flat_map(|(_,a)|a.allocations().unwrap().to_vec()).collect();
        for page in [&pages[0],&pages[count/2]] {
            assert_eq!(target_transport.pool_usage(&route(&target_key,page).location).unwrap().available,0);
        }
        target_scheduler.submit_request_writer(owner,1,2,ProducerPlan {allocation_operation:1,pages:vec![],
            ranks:(0..2).map(|branch|RankSelection {participant:RankComponent {rank:branch,component:0},
                branch:branch as u64,indices:(0..count/2).collect()}).collect()},refs.clone(),false).unwrap();
        let mut writers:Vec<_>=(0..2).map(|rank| {
            let (server,client)=UnixStream::pair().unwrap();
            let descriptor=target_scheduler.export_native_host(owner,1,2,RankComponent {rank,component:0},server).unwrap();
            unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap()
        }).collect();
        target_scheduler.submit_request_landing(owner,1,3,LandingPlan {allocation_operation:1,writer_operation:2,
            copies:pages.iter().cloned().zip(published).enumerate().map(|(i,(page,source))|LandingCopy {
                page,sources:vec![source],participant:RankComponent {rank:(i/(count/2)) as u32,component:0},
                branch:(i/(count/2)) as u64,index:i%(count/2),byte_offset:0,byte_length:bytes}).collect()},
            refs.clone(),Arc::new(materializer)).unwrap();
        wait(|| {
            let reports=target_scheduler.poll_request(owner,1).unwrap();
            if terminal_failure {
                assert!(!reports.iter().any(|r|r.operation==3 && matches!(r.status,TransferStatus::Failed {quarantined:true,..})),"confirmed source refusal is not unknown IO");
                reports.iter().any(|r|r.operation==3 && matches!(&r.status,TransferStatus::Failed {quarantined:false,error} if error.contains("injected terminal admission failure")))
            } else {
                assert!(!reports.iter().any(|r|r.operation==3 && matches!(r.status,TransferStatus::Failed {..})),"landing failed: {}",serde_json::to_string(&reports).unwrap());
                reports.iter().any(|r|r.operation==3 && matches!(r.status,TransferStatus::NativeRead {cancel_requested:false}))
            }
        });
        for (i,(page,allocation)) in pages.iter().zip(&actual).enumerate() {
            if !terminal_failure {assert_eq!(target_transport.read_replica(allocation).unwrap(),vec![(i%200) as u8+11;bytes]);}
            assert!(target.acquire(page,&route(&target_key,page)).is_err(),"mutable receive must not publish a cache replica");
        }
        if terminal_failure {assert_eq!(source_calls.load(std::sync::atomic::Ordering::Acquire),2,"terminal source refusal must not replay");}
        else {assert!(source_calls.load(std::sync::atomic::Ordering::Acquire)>=count.div_ceil(256),"must complete real remote waves");}
        wait(||pages.iter().all(|page|source.snapshot(page).unwrap().iter().all(|row|row.readers==0)));
        if terminal_failure {
            assert!(target_scheduler.retire_native_operations(owner,1,vec![3]).is_err(),
                "failed landing was incorrectly acknowledged as successful");
        } else {
            assert_eq!(target_scheduler.retire_native_operations(owner,1,vec![3]).unwrap(),1);
        }
        target_scheduler.seal_native_producer_subset(owner,1,2,vec![],vec![]).unwrap();
        for writer in &mut writers {unsafe {writer.close().unwrap();}}
        wait(||target_scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::NativeProduced {..})));
        drop(allocation);target_scheduler.close_owner(owner).unwrap();
        wait(||refs.private_reserved_pages()==0);
        assert_eq!(refs.private_quarantined_pages(),0);
        if capacity_refusal {assert_eq!(accepted.lock().unwrap().len(),count,"every original page must be accepted exactly once");}
        for page in &pages {block_on(source.evict(page,&route(&source_key,page))).unwrap();}
        block_on(server.shutdown()).unwrap();
        // Native engines may only tear down after both schedulers have joined
        // their original workers/watchers, not merely after request ACKs.
        block_on(target_scheduler.shutdown()).unwrap();block_on(scheduler.shutdown()).unwrap();return;
    }
    if count<=65536 && !fail_after_first_wave {
    let mut io=block_on(materializer.begin(scope,pages.iter().cloned().zip(published).map(|(page,source)| {let target=route(&target_key,&page);SequencePageTarget {page,sources:vec![source],target}}).collect())).unwrap();
    assert!(block_on(source.evict(&pages[0],&source_key)).is_err());
    assert!(target.acquire(&pages[0],&target_key).is_err(),"DMA completion alone is not publication");
    loop {let mut outcome=None;wait(||match io.poll(){Poll::Pending=>false,Poll::Ready(value)=>{outcome=Some(value);true}});
        assert_eq!(outcome,Some(ReadOutcome::Complete));if block_on(io.advance()).unwrap() {break;}}
    for (id,page) in pages.iter().enumerate(){assert_eq!(target.acquire(page,&route(&target_key,page)).unwrap().read().unwrap(),vec![(id%200) as u8+11;bytes]);}
    wait(||source.snapshot(&pages[0]).unwrap()[0].readers==0);
    drop(io);for page in &pages {block_on(target.evict(page,&route(&target_key,page))).unwrap();}
    }
    eprintln!("remote phase original_prefix_start count={count} elapsed={:?}",started.elapsed());
    // History-free matching must use the same original scheduler/native fence,
    // not a caller-driven read or a second discovery after remote completion.
    let refs=Arc::new(omni_flow_data_flow_v2::global_param::request_refs::GlobalRequestRefs::new_with_reference_limit(1,128,count+1,target.clone()).unwrap());
    target_scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let requested:Vec<Vec<_>>=pages.chunks(count/2).map(|component| {
        let key=route(&target_key,&component[0]);let mut rows:Vec<_>=component.iter().map(|page|(page.clone(),key.clone())).collect();
        let mut missing=component[0].clone();missing.page_id=count as u64+999;rows.push((missing,key));rows
    }).collect();
    let pool_requests:Vec<_>=[&pages[0],&pages[count/2]].into_iter().map(|page|(route(&target_key,page).location,bytes,count/2)).collect();
    let blocked:Vec<_>=target_transport.allocate_group(&pool_requests).unwrap().into_iter().flatten().collect();
    target_scheduler.submit_prefix_match(owner,3,1,requested.clone(),refs.clone(),metadata.clone(),
        Some(Arc::new(RemoteMaterializer::new(target.clone(),&config,16*1024*1024).unwrap()))).unwrap();
    target_scheduler.submit_prefix_match(owner,2,1,requested,refs.clone(),metadata.clone(),
        Some(Arc::new(RemoteMaterializer::new(target.clone(),&config,16*1024*1024).unwrap()))).unwrap();
    wait(||[2,3].into_iter().all(|request|target_scheduler.poll_request(owner,request).unwrap().iter()
        .any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::WaitingCapacity))));
    eprintln!("remote phase both_waiters_discovered count={count} elapsed={:?}",started.elapsed());
    assert!(block_on(source.evict(&pages[0],&source_key)).is_err(),"capacity waiter keeps exact source readers");
    target_scheduler.cancel_request(owner,3).unwrap();
    wait(||target_scheduler.poll_request(owner,3).unwrap().iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::Cancelled)));
    target_transport.free_group(&blocked).unwrap();
    eprintln!("remote phase cancelled_waiter_drained_and_capacity_released count={count} elapsed={:?}",started.elapsed());
    if terminal_failure {
        wait(|| {
            let reports=target_scheduler.poll_request(owner,2).unwrap();
            assert!(!reports.iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::Failed {quarantined:true,..})),"confirmed pre-export failure is not unknown DMA");
            reports.iter().any(|r|matches!(&r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::Failed {error,quarantined:false} if error.contains("injected terminal admission failure")))
        });
        assert_eq!(source_calls.load(std::sync::atomic::Ordering::Acquire),2,"non-retryable failure must not be retried as Busy");
        wait(||pool_requests.iter().all(|(location,_,slots)|target_transport.pool_usage(location).unwrap().available==*slots));
        assert_eq!(refs.held_references(),0);
        for page in &pages {assert!(target.acquire(page,&route(&target_key,page)).is_err(),"a completed earlier wave must not publish a partial group");}
        wait(||pages.iter().all(|page|source.snapshot(page).unwrap().iter().all(|row|row.readers==0)));
        for page in &pages {block_on(source.evict(page,&route(&source_key,page))).unwrap();}
        let all:Vec<_>=target_transport.allocate_group(&pool_requests).unwrap().into_iter().flatten().collect();
        target_transport.free_group(&all).unwrap();
        target_scheduler.cancel_request(owner,2).unwrap();target_scheduler.close_owner(owner).unwrap();block_on(server.shutdown()).unwrap();
        // Native engines may only tear down after both schedulers have joined
        // their original workers/watchers, not merely after request ACKs.
        block_on(target_scheduler.shutdown()).unwrap();block_on(scheduler.shutdown()).unwrap();return;
    }
    let mut polls=0;
    wait(|| {let reports=target_scheduler.poll_request(owner,2).unwrap();polls+=1;if polls%500==0 {
        let phase=target.snapshot(&pages[0]).ok().and_then(|rows|rows.into_iter().find(|row|row.key==target_key)).map(|row|row.phase);
        eprintln!("prefix pending waves={} target_phase={phase:?} request_refs={} elapsed={:?} {}",source_calls.load(std::sync::atomic::Ordering::Acquire),refs.held_references(),started.elapsed(),serde_json::to_string(&reports).unwrap());}
        assert!(!reports.iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::Failed {..})),"prefix failed: {}",serde_json::to_string(&reports).unwrap());
        reports.iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::PrefixMatched {pages,..} if pages==count/2))});
    for (id,page) in pages.iter().enumerate() {
        assert_eq!(target.acquire(page,&route(&target_key,page)).unwrap().read().unwrap(),vec![(id%200) as u8+11;bytes]);
        assert!(block_on(target.evict(page,&route(&target_key,page))).is_err(),"original request must own matched target pins");
    }
    target_scheduler.retire_native_operations(owner,2,vec![1]).unwrap();
    if capacity_refusal {assert_eq!(accepted.lock().unwrap().len(),count,"every original page must be accepted exactly once");}
    assert!(source_calls.load(std::sync::atomic::Ordering::Acquire)>=(if count<=65536 && !fail_after_first_wave {2}else{1})*count.div_ceil(256),"materialization must complete all admitted source batches");
    eprintln!("remote phase prefix_bytes_validated count={count} elapsed={:?}",started.elapsed());
    eprintln!("prefix remote matched and ACKed; target refs={}",refs.held_references());
    assert!(block_on(target.evict(&pages[0],&target_key)).is_err(),"receipt ACK must not release request references");
    target_scheduler.cancel_request(owner,2).unwrap();
    target_scheduler.close_owner(owner).unwrap();
    eprintln!("prefix owner closed; target refs={}",refs.held_references());
    // Owner cleanup drops a large inventory asynchronously. One arbitrary
    // page becoming free does not prove all other request references drained.
    wait(||refs.held_references()==0);
    wait(||pages.iter().all(|page|source.snapshot(page).unwrap().iter().all(|row|row.readers==0)));
    eprintln!("remote phase owner_drained count={count} elapsed={:?}",started.elapsed());
    for page in &pages {block_on(source.evict(page,&route(&source_key,page))).unwrap();block_on(target.evict(page,&route(&target_key,page))).unwrap();}
    let all:Vec<_>=target_transport.allocate_group(&pool_requests).unwrap().into_iter().flatten().collect();target_transport.free_group(&all).unwrap();
    eprintln!("remote phase full_pool_reallocated count={count} elapsed={:?}",started.elapsed());
    block_on(server.shutdown()).unwrap();
        // Native engines may only tear down after both schedulers have joined
        // their original workers/watchers, not merely after request ACKs.
        block_on(target_scheduler.shutdown()).unwrap();block_on(scheduler.shutdown()).unwrap();
}

#[test]
fn automatic_remote_prefix_reshards_two_tp_sources_into_permuted_native_bytes() {
    if !checked_native_child("automatic_remote_prefix_reshards_two_tp_sources_into_permuted_native_bytes") {return;}
    let redis=redis_fixture::Server::new();let namespace="automatic-prefix-tp2";
    let metadata=Arc::new(RedisMetadata::new(&redis.url,namespace,4,Duration::from_secs(2)).unwrap());
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap());let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap();
    let protocol=if std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").unwrap()=="rdma" {Protocol::Rdma} else {Protocol::Tcp};
    let socket=TcpListener::bind("127.0.0.1:0").unwrap();let address=socket.local_addr().unwrap();drop(socket);let provider=address.to_string();
    let make=|endpoint:&str| {
        let transport=Arc::new(MooncakeTransport::new(NativeEngine::new(&library,&host,0,protocol).unwrap(),endpoint.into(),1,Duration::from_secs(10)).unwrap());
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));for (name,heads) in [("full",vec!["h0","h1"]),("left",vec!["h0"]),("right",vec!["h1"]),("reversed",vec!["h1","h0"])] {store.register_component_layout(name.into(),"kv".into(),tp_layout(&heads)).unwrap();}
        (transport,store)
    };
    let (source_transport,source)=make(&provider);let (target_transport,target)=make("target-tp");
    let key=|endpoint:&str,name:&str|ReplicaKey {layout:name.into(),location:Location {endpoint:endpoint.into(),epoch:1,pool:name.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let left=key(&provider,"left");let right=key(&provider,"right");let output=key("target-tp","reversed");
    let full=key(&provider,"full");source_transport.register_location(full.location.clone(),8,65536).unwrap();
    for key in [&left,&right] {source_transport.register_location(key.location.clone(),8,32768).unwrap();}
    target_transport.register_location(output.location.clone(),8,65536).unwrap();let mut staging=output.location.clone();staging.pool="common-tmp".into();target_transport.register_location(staging.clone(),16,65536).unwrap();
    let pages:Vec<_>=(0..8).map(|page_id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id}).collect();
    block_on(metadata.configure(&pages[0],vec!["full".into(),"left".into(),"right".into(),"reversed".into()],vec![vec!["full".into()],vec!["left".into(),"right".into()],vec!["reversed".into()]])).unwrap();
    block_on(metadata.heartbeat(&pages[0],&provider,1,60000)).unwrap();block_on(metadata.heartbeat(&pages[0],"target-tp",1,60000)).unwrap();
    for page in &pages {
        drop(block_on(source.initialize(page,&full,&[page.page_id as u8+41,page.page_id as u8+91].repeat(32768))).unwrap());
        drop(block_on(source.reshard(&omni_flow_data_flow_v2::global_param::replicas::ReshardRequest {sources:vec![(page.clone(),full.clone())],targets:vec![(page.clone(),left.clone()),(page.clone(),right.clone())]})).unwrap());
        block_on(source.evict(page,&full)).unwrap();
    }
    let mut source_staging=full.location.clone();source_staging.pool="sender-tmp".into();source_transport.register_location(source_staging.clone(),16,65536).unwrap();
    let source_scheduler=Arc::new(PhysicalTransfers::new(1,source.clone(),limits()).unwrap());
    let handler={let scheduler=source_scheduler.clone();let metadata=metadata.clone();let source_staging=source_staging.clone();Arc::new(move |request:Arc<remote::RemoteRequest>,channel| -> remote::RemoteFuture<omni_flow_data_flow_v2::memory::RemoteDescriptor> {let scheduler=scheduler.clone();let metadata=metadata.clone();let source_staging=source_staging.clone();Box::pin(async move {
        assert!(request.pages.iter().all(|p|p.transform.as_ref().is_some_and(|t|t.additional_sources.len()==1)),"TP2 must gather and permute at sender before export");
        remote::serve_with_staging(&scheduler,metadata.clone(),&request,channel,Some(source_staging.clone())).await
    })})};
    let token_env="OMNI_REMOTE_AUTO_TP_SECRET";std::env::set_var(token_env,"0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0,staging_pool:None,bind:address,namespace:namespace.into(),token_env:token_env.into(),allowed_peers:vec![address.ip()],max_connections:2,handshake_ms:2000};
    let mut server=RemoteServer::start(config.clone(),provider,1,handler).unwrap();
    let scheduler=PhysicalTransfers::new(1,target.clone(),limits()).unwrap();let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(omni_flow_data_flow_v2::global_param::request_refs::GlobalRequestRefs::new(1,128,target.clone()).unwrap());scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let materializer=RemoteMaterializer::new(target.clone(),&config,16*1024*1024).unwrap().with_staging(staging.clone()).unwrap();
    scheduler.submit_prefix_match(owner,1,1,vec![pages.iter().map(|page|(page.clone(),output.clone())).collect()],refs,metadata.clone(),Some(Arc::new(materializer))).unwrap();
    wait(||{let reports=scheduler.poll_request(owner,1).unwrap();assert!(!reports.iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::Failed {..})),"{}",serde_json::to_string(&reports).unwrap());
        reports.iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::PrefixMatched {pages:8,..}))});
    for page in &pages {assert_eq!(target.acquire(page,&output).unwrap().read().unwrap(),[page.page_id as u8+91,page.page_id as u8+41].repeat(32768));}
    scheduler.close_owner(owner).unwrap();wait(||target.snapshot(&pages[0]).unwrap()[0].readers==0);
    for page in &pages {block_on(source.evict(page,&left)).unwrap();block_on(source.evict(page,&right)).unwrap();block_on(target.evict(page,&output)).unwrap();}
    let all=target_transport.allocate_replicas(&staging,65536,16).unwrap();target_transport.free_replicas(&all).unwrap();
    wait(||source_transport.pool_usage(&source_staging).unwrap().available==16);
    block_on(server.shutdown()).unwrap();
    block_on(scheduler.shutdown()).unwrap();block_on(source_scheduler.shutdown()).unwrap();
}

#[test]
fn variable_registered_ranges_transfer_as_one_native_batch_without_pool_wide_pins() {
    if !checked_native_child("variable_registered_ranges_transfer_as_one_native_batch_without_pool_wide_pins") {return;}
    use omni_flow_data_flow_v2::memory::{Completion,ProducerOutcome};
    use std::net::TcpStream;
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap());
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap();
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref(){Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit protocol")};
    let make=|endpoint:&str| {
        let transport=MooncakeTransport::new(NativeEngine::new(&library,&host,0,protocol).unwrap(),endpoint.into(),1,Duration::from_secs(10)).unwrap();
        let location=Location {endpoint:endpoint.into(),epoch:1,pool:"variable".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),1024,4096).unwrap();
        let pages=transport.allocate_buffers(&location,&[(17,256),(65539,256),(1024*1024+137,256)]).unwrap();
        (transport,location,pages)
    };
    let (source,source_location,sources)=make("variable-source");let (target,_,targets)=make("variable-target");
    for (i,a) in sources.iter().enumerate() {assert!(matches!(source.write_replica(a,&vec![i as u8+31;a.bytes]),Completion::Complete));}
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let receiver=TcpStream::connect(listener.local_addr().unwrap()).unwrap();let (sender,_)=listener.accept().unwrap();
    let mut export=source.prepare_remote_source(&sources).unwrap();let descriptor=export.export(sender).unwrap();
    let mut read=unsafe {target.prepare_remote_read(&targets,descriptor,receiver).unwrap()};
    assert!(source.free_replicas(&sources).is_err());assert!(target.free_replicas(&targets).is_err());
    let independent=source.allocate_buffers(&source_location,&[(29,256)]).unwrap();
    assert!(matches!(source.write_replica(&independent[0],&[97;29]),Completion::Complete));source.free_replicas(&independent).unwrap();
    read.submit();let mut result=None;wait(||match read.poll(){Poll::Pending=>false,Poll::Ready(outcome)=>{result=Some(outcome);true}});
    assert!(matches!(result,Some(Completion::Complete)));wait(||export.poll()==Poll::Ready(ProducerOutcome::Complete));
    for (i,a) in targets.iter().enumerate(){assert_eq!(target.read_replica(a).unwrap(),vec![i as u8+31;a.bytes]);}
    drop(read);drop(export);source.free_replicas(&sources).unwrap();target.free_replicas(&targets).unwrap();
}

#[test]
#[ignore="explicit cross-machine source fixture"]
fn remote_source_fixture() {
    use std::io::{Read,Write};
    let url=std::env::var("OMNI_REMOTE_REDIS").unwrap();let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap();
    let peer=std::env::var("OMNI_REMOTE_ALLOWED_PEER").unwrap().parse().unwrap();
    let namespace=std::env::var("OMNI_REMOTE_NAMESPACE").unwrap();
    let control=TcpListener::bind(format!("{host}:0")).unwrap();let address=control.local_addr().unwrap();drop(control);
    let metadata=Arc::new(RedisMetadata::new(&url,&namespace,4,Duration::from_secs(3)).unwrap());
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref(){Ok("rdma")=>Protocol::Rdma,Ok("tcp")=>Protocol::Tcp,_=>panic!("protocol")};
    let native=NativeEngine::new(&PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap()),&host,0,protocol).unwrap();
    let transport=Arc::new(MooncakeTransport::new(native,address.to_string(),1,Duration::from_secs(10)).unwrap());
    let use_file=std::env::var_os("OMNI_REMOTE_FILE_STAGING").is_some();let disk=tempfile::tempdir().unwrap();
    let device=std::env::var("OMNI_REMOTE_DEVICE_SOURCE").ok().map(|ordinal|ordinal.parse::<u32>().unwrap());
    let cross_tp=std::env::var_os("OMNI_REMOTE_TP_RESHARD").is_some();
    let require_direct=std::env::var_os("OMNI_REMOTE_REQUIRE_DIRECT").is_some();
    if require_direct {assert!(!cross_tp && !use_file,"direct gate must not exercise transformed/staged layouts");}
    let mut key=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:address.to_string(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut staging=key.location.clone();staging.pool="common-tmp-staging".into();transport.register_location(staging.clone(),16,65536).unwrap();
    if let Some(device)=device {key.location.storage=StorageMedium::Device {device};transport.register_device_location(key.location.clone(),8,65536).unwrap();}
    else if use_file {key.location.storage=StorageMedium::File {volume:"source".into()};transport.register_temporary_file_location(key.location.clone(),disk.path(),8,65536,omni_flow_data_flow_v2::memory::FileDurability::SyncData).unwrap();}
    else {transport.register_location(key.location.clone(),8,65536).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));store.register_component_layout("tp1".into(),"kv".into(),tp_layout(&["h0","h1"])).unwrap();
    let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
    block_on(metadata.configure(&page(0),if cross_tp {vec!["tp1".into(),"left".into(),"right".into(),"target-reversed".into()]} else {vec!["tp1".into()]},
        if cross_tp {vec![vec!["tp1".into()],vec!["left".into(),"right".into()],vec!["target-reversed".into()]]} else {vec![vec!["tp1".into()]]})).unwrap();
    block_on(metadata.heartbeat(&page(0),&address.to_string(),1,120000)).unwrap();
    let mut pages:Vec<_>=(0..8).map(|id|{let p=page(id);let data=if cross_tp {[id as u8+41,id as u8+91].repeat(32768)} else {vec![id as u8+41;65536]};let lease=block_on(store.initialize(&p,&key,&data)).unwrap();
        remote::RemotePage {page:p,source:key.clone(),published:PublishedReplica::from_allocation(&key,lease.allocation()).unwrap(),layout:Some(tp_layout(&["h0","h1"])),transform:None}}).collect();
    if cross_tp {
        let mut shards=Vec::new();
        for (name,heads) in [("left",vec!["h0"]),("right",vec!["h1"])] {
            let mut shard=key.clone();shard.layout=name.into();shard.location.pool=name.into();
            if let Some(device)=device {shard.location.storage=StorageMedium::Device {device};transport.register_device_location(shard.location.clone(),8,32768).unwrap();}
            else if use_file {shard.location.storage=StorageMedium::File {volume:name.into()};transport.register_temporary_file_location(shard.location.clone(),disk.path(),8,32768,omni_flow_data_flow_v2::memory::FileDurability::SyncData).unwrap();}
            else {shard.location.storage=StorageMedium::Host {numa:None,pinned:false};transport.register_location(shard.location.clone(),8,32768).unwrap();}
            store.register_component_layout(name.into(),"kv".into(),tp_layout(&heads)).unwrap();shards.push(shard);
        }
        pages.clear();for id in 0..8 {
            let split=block_on(store.reshard(&omni_flow_data_flow_v2::global_param::replicas::ReshardRequest {sources:vec![(page(id),key.clone())],targets:shards.iter().map(|s|(page(id),s.clone())).collect()})).unwrap();
            for (shard,lease) in shards.iter().zip(split) {pages.push(remote::RemotePage {page:page(id),source:shard.clone(),published:PublishedReplica::from_allocation(shard,lease.allocation()).unwrap(),layout:Some(store.component_layout(&shard.layout,"kv").unwrap()),transform:None});}
            block_on(store.evict(&page(id),&key)).unwrap();
        }
    }
    let scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),limits()).unwrap());
    if require_direct {assert!(transport.remote_direct(&key.location).unwrap(),"source lacks direct registration");eprintln!("direct source registration ready: {:?}",key.location);}
    let handler={let scheduler=scheduler.clone();let metadata=metadata.clone();Arc::new(move |request:Arc<remote::RemoteRequest>,channel| -> remote::RemoteFuture<omni_flow_data_flow_v2::memory::RemoteDescriptor> {let scheduler=scheduler.clone();let metadata=metadata.clone();let staging=staging.clone();Box::pin(async move {
        let descriptor=remote::serve_with_staging(&scheduler,metadata.clone(),&request,channel,if require_direct {None}else{Some(staging.clone())}).await?;
        if require_direct {assert!(request.allow_device);assert_eq!(descriptor.device,device.is_some(),"source silently staged Device bytes");eprintln!("direct source export ready: device={} spans={}",descriptor.device,descriptor.spans.len());}
        Ok(descriptor)
    })})};
    std::env::set_var("OMNI_REMOTE_FIXTURE_SECRET","0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0,staging_pool:None,bind:address,namespace,token_env:"OMNI_REMOTE_FIXTURE_SECRET".into(),allowed_peers:vec![peer],max_connections:8,handshake_ms:5000};
    let mut server=RemoteServer::start(config,address.to_string(),1,handler).unwrap();
    println!("REMOTE_READY {}",serde_json::to_string(&pages).unwrap());std::io::stdout().flush().unwrap();
    let mut command=[0];std::io::stdin().read_exact(&mut command).unwrap();assert_eq!(command[0],b'S');
    wait(||pages.iter().all(|p|store.snapshot(&p.page).unwrap().iter().all(|r|r.readers==0)));
    for p in &pages {block_on(store.evict(&p.page,&p.source)).unwrap();}block_on(server.shutdown()).unwrap();
}

#[test]
#[ignore="requires explicitly provisioned SSH peer and native SDK"]
fn authenticated_cross_machine_native_materialization() {
    if !checked_native_child("authenticated_cross_machine_native_materialization") {return;}
    use std::{io::{BufRead,BufReader,Write},process::{Command,Stdio}};
    let peer=std::env::var("OMNI_FLOW_V2_REMOTE_PEER").unwrap();
    let remote_dir=std::env::var("OMNI_FLOW_V2_REMOTE_GATE_DIR").unwrap();
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap();
    let protocol=std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").unwrap();
    let redis=redis_fixture::Server::new();let namespace=format!("remote-machine-{}",std::process::id());
    let remote_socket=format!("{remote_dir}/redis-{}.sock",std::process::id());
    let forward=format!("{remote_socket}:{}",redis.url.strip_prefix("redis+unix://").unwrap());
    let quote=|s:String|format!("'{}'",s.replace('\'',"'\\''"));
    let mut args=vec!["env".into(),"-u".into(),"MC_FORCE_TCP".into(),"MC_GID_INDEX=7".into(),"MC_IB_PCI_RELAXED_ORDERING=0".into(),
        format!("LD_LIBRARY_PATH={remote_dir}/lib:/usr/local/cuda/lib64"),format!("OMNI_REMOTE_REDIS=redis+unix://{remote_socket}"),
        format!("OMNI_REMOTE_ALLOWED_PEER={host}"),format!("OMNI_REMOTE_NAMESPACE={namespace}"),format!("OMNI_FLOW_V2_TRANSFER_HOST={peer}"),
        format!("OMNI_FLOW_V2_TRANSFER_PROTOCOL={protocol}"),format!("OMNI_FLOW_V2_TRANSFER_LIBRARY={remote_dir}/lib/libtransfer_engine.so"),
        format!("{remote_dir}/remote_transfer"),"--exact".into(),"remote_source_fixture".into(),"--ignored".into(),"--nocapture".into()];
    if std::env::var_os("OMNI_REMOTE_FILE_STAGING").is_some() {args.insert(3,"OMNI_REMOTE_FILE_STAGING=1".into());}
    if std::env::var_os("OMNI_REMOTE_TP_RESHARD").is_some() {args.insert(3,"OMNI_REMOTE_TP_RESHARD=1".into());}
    if std::env::var_os("OMNI_REMOTE_REQUIRE_DIRECT").is_some() {args.insert(3,"OMNI_REMOTE_REQUIRE_DIRECT=1".into());}
    if let Ok(device)=std::env::var("OMNI_REMOTE_DEVICE_SOURCE") {let ordinal=device.parse::<u32>().unwrap();args.insert(3,format!("OMNI_REMOTE_DEVICE_SOURCE={ordinal}"));}
    let ssh_target=std::env::var("OMNI_FLOW_V2_REMOTE_SSH").unwrap_or_else(|_|peer.clone());
    let mut child=Command::new("ssh").args(["-o","BatchMode=yes","-o","ExitOnForwardFailure=yes","-o","ConnectTimeout=10","-R",&forward,&ssh_target])
        .arg(args.into_iter().map(quote).collect::<Vec<_>>().join(" ")).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn().unwrap();
    struct ChildGuard(std::process::Child);impl Drop for ChildGuard {fn drop(&mut self){let _=self.0.kill();let _=self.0.wait();}}
    let stdout=child.stdout.take().unwrap();let mut guard=ChildGuard(child);
    let mut lines=BufReader::new(stdout).lines();
    let pages:Vec<remote::RemotePage>=loop {let line=lines.next().expect("remote source exited before admission").unwrap();
        if let Some(index)=line.find("REMOTE_READY "){break serde_json::from_str(&line[index+13..]).unwrap();}};
    let metadata=Arc::new(RedisMetadata::new(&redis.url,&namespace,4,Duration::from_secs(3)).unwrap());
    let native=NativeEngine::new(&PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap()),&host,0,if protocol=="rdma" {Protocol::Rdma}else{Protocol::Tcp}).unwrap();
    let transport=Arc::new(MooncakeTransport::new(native,"receiver".into(),1,Duration::from_secs(10)).unwrap());
    let cross_tp=std::env::var_os("OMNI_REMOTE_TP_RESHARD").is_some();
    let disk=tempfile::tempdir().unwrap();let mut key=ReplicaKey {layout:if cross_tp {"target-reversed".into()} else {"tp1".into()},location:Location {endpoint:"receiver".into(),epoch:1,pool:"target".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut staging=key.location.clone();staging.pool="common-tmp-staging".into();transport.register_location(staging.clone(),16,65536).unwrap();
    if let Ok(device)=std::env::var("OMNI_REMOTE_DEVICE_TARGET") {key.location.storage=StorageMedium::Device {device:device.parse().unwrap()};transport.register_device_location(key.location.clone(),8,65536).unwrap();}
    else if std::env::var_os("OMNI_REMOTE_FILE_STAGING").is_some() {key.location.storage=StorageMedium::File {volume:"target".into()};transport.register_temporary_file_location(key.location.clone(),disk.path(),8,65536,omni_flow_data_flow_v2::memory::FileDurability::SyncData).unwrap();}
    else {transport.register_location(key.location.clone(),8,65536).unwrap();}block_on(metadata.heartbeat(&pages[0].page,"receiver",1,120000)).unwrap();
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));store.register_component_layout("tp1".into(),"kv".into(),tp_layout(&["h0","h1"])).unwrap();
    if cross_tp {for (name,heads) in [("left",vec!["h0"]),("right",vec!["h1"]),("target-reversed",vec!["h1","h0"])] {store.register_component_layout(name.into(),"kv".into(),tp_layout(&heads)).unwrap();}}
    let scheduler=PhysicalTransfers::new(1,store.clone(),limits()).unwrap();let owner=scheduler.open_owner().unwrap();
    std::env::set_var("OMNI_REMOTE_CLIENT_SECRET","0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0,staging_pool:None,bind:"127.0.0.1:0".parse().unwrap(),namespace,token_env:"OMNI_REMOTE_CLIENT_SECRET".into(),allowed_peers:vec![peer.parse().unwrap()],max_connections:8,handshake_ms:5000};
    let require_direct=std::env::var_os("OMNI_REMOTE_REQUIRE_DIRECT").is_some();
    let materializer=RemoteMaterializer::new(store.clone(),&config,16*1024*1024).unwrap();
    let materializer=if require_direct {
        assert!(!cross_tp && protocol=="rdma","direct gate requires exact layout and RDMA");
        assert!(transport.remote_direct(&key.location).unwrap(),"target lacks direct registration");
        eprintln!("direct target registration ready: {:?}",key.location);
        materializer
    }else{materializer.with_staging(staging.clone()).unwrap()};
    let mut selected=std::collections::BTreeMap::<u64,(PageIdentity,Vec<PublishedReplica>)>::new();
    for p in &pages {selected.entry(p.page.page_id).or_insert_with(||(p.page.clone(),Vec::new())).1.push(p.published.clone());}
    let refs=Arc::new(omni_flow_data_flow_v2::global_param::request_refs::GlobalRequestRefs::new(1,128,store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    scheduler.submit_prefix_match(owner,1,1,vec![selected.values().map(|(page,_)|(page.clone(),key.clone())).collect()],
        refs.clone(),metadata,Some(Arc::new(materializer))).unwrap();
    let mut previous_reports=String::new();
    wait(|| {let reports=scheduler.poll_request(owner,1).unwrap();
        let diagnostic=format!("{reports:?}");if diagnostic!=previous_reports {eprintln!("cross-machine prefix operation state: {diagnostic}");previous_reports=diagnostic;}
        assert!(!reports.iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::Failed {..})),"cross-machine prefix: {reports:?}");
        for report in &reports {if let omni_flow_data_flow_v2::global_param::transfers::TransferStatus::PrefixMatched {pages,..}=report.status {assert_eq!(pages,8,"cross-machine fixture unexpectedly missed physical sources: {reports:?}");}}
        reports.iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::PrefixMatched {pages:8,..}))});
    for (page,_) in selected.values() {let expected=if cross_tp {[page.page_id as u8+91,page.page_id as u8+41].repeat(32768)} else {vec![page.page_id as u8+41;65536]};assert_eq!(store.acquire(page,&key).unwrap().read().unwrap(),expected);}
    guard.0.stdin.as_mut().unwrap().write_all(b"S").unwrap();
    for line in lines {println!("remote: {}",line.unwrap());}assert!(guard.0.wait().unwrap().success());
    scheduler.retire_native_operations(owner,1,vec![1]).unwrap();assert_eq!(refs.held_references(),8);
    scheduler.close_owner(owner).unwrap();wait(||refs.held_references()==0);
    for (page,_) in selected.values() {block_on(store.evict(page,&key)).unwrap();}
    let all=transport.allocate_replicas(&key.location,65536,8).unwrap();transport.free_replicas(&all).unwrap();
    let all=transport.allocate_replicas(&staging,65536,16).unwrap();transport.free_replicas(&all).unwrap();
}

#[test]
fn multi_mm_tp_gather_sender_permute_waits_for_all_sources() {
    if checked_native_child("multi_mm_tp_gather_sender_permute_waits_for_all_sources") {cross_tp_group(true,false,false,false);}
}
#[test]
fn receiver_tp_split_waits_for_all_targets_before_ready() {
    if checked_native_child("receiver_tp_split_waits_for_all_targets_before_ready") {cross_tp_group(false,false,false,false);}
}
#[test]
fn multi_mm_tp_gather_late_failure_publishes_nothing() {
    if checked_native_child("multi_mm_tp_gather_late_failure_publishes_nothing") {cross_tp_group(true,true,false,false);}
}
#[test]
fn receiver_tp_split_late_failure_publishes_nothing() {
    if checked_native_child("receiver_tp_split_late_failure_publishes_nothing") {cross_tp_group(false,true,false,false);}
}

fn cross_tp_group(gather:bool,fail_second:bool,devices:bool,universal:bool) {
    use omni_flow_data_flow_v2::{core::layout::LayoutSpec,types::DataFlowError};
    use std::sync::atomic::{AtomicUsize,Ordering};
    let redis=redis_fixture::Server::new();let namespace="tp-group-gates";
    let metadata=Arc::new(RedisMetadata::new(&redis.url,namespace,4,Duration::from_secs(2)).unwrap());
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap());
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap();
    let protocol=if std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").unwrap()=="rdma" {Protocol::Rdma} else {Protocol::Tcp};
    let sockets:Vec<_>=(0..2).map(|_|TcpListener::bind("127.0.0.1:0").unwrap()).collect();
    let addresses:Vec<_>=sockets.iter().map(|s|s.local_addr().unwrap()).collect();drop(sockets);
    let layout=|heads:&[&str]|->LayoutSpec {let mut spec=tp_layout(heads);spec.tensor.page_size=4;if universal {spec.tensor.mid_shape=vec![2];}spec};
    let mut layouts=vec![("whole",layout(&["h0","h1","h2","h3"])),("left",layout(&["h0","h2"])),("right",layout(&["h1","h3"])),
        ("merged",layout(&["h3","h1","h2","h0"])),("out-a",layout(&["h1","h0"])),("out-b",layout(&["h3","h2"]))];
    if universal {
        use omni_flow_data_flow_v2::core::layout::{Codec,Atom};
        let merged=&mut layouts.iter_mut().find(|(name,_)|*name=="merged").unwrap().1;
        merged.codec=Codec::Universal {atom_order:merged.slice_axes[0].iter().map(|head|Atom {sub:vec!["kv".into()],slice:vec![head.clone()]}).collect()};
    }
    let tensor_bytes=|heads:usize|heads*4*if universal {2}else{1};
    let value=|head:&str,t:usize,mid:usize|->u8 {
        let head=head[1..].parse::<u8>().unwrap();if universal {(head+1)*20+(t*4+mid) as u8}else{head+1}
    };
    let l1_bytes=|heads:&[String]| {
        let mut bytes=Vec::new();for t in 0..4 {for mid in 0..if universal {2}else{1} {for head in heads {bytes.push(value(head,t,mid));}}}bytes
    };
    let make=|endpoint:&str| {
        let transport=Arc::new(MooncakeTransport::new(NativeEngine::new(&library,&host,0,protocol).unwrap(),endpoint.into(),1,Duration::from_secs(10)).unwrap());
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));for (name,spec) in &layouts {store.register_component_layout((*name).into(),"kv".into(),spec.clone()).unwrap();}
        (transport,store)
    };
    let sources:Vec<_>=addresses.iter().map(|a|make(&a.to_string())).collect();let (target_transport,target)=make("receiver");
    let key=|endpoint:&str,name:&str|ReplicaKey {layout:name.into(),location:Location {endpoint:endpoint.into(),epoch:1,pool:name.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:7};
    block_on(metadata.configure(&page,layouts.iter().map(|(name,_)|(*name).into()).collect(),vec![vec!["whole".into()],vec!["left".into(),"right".into()],vec!["merged".into()],vec!["out-a".into(),"out-b".into()]])).unwrap();
    let mut source_keys=Vec::new();let mut descriptors=Vec::new();let mut source_staging=Vec::new();
    for (index,(transport,store)) in sources.iter().enumerate() {
        let endpoint=addresses[index].to_string();block_on(metadata.heartbeat(&page,&endpoint,1,60000)).unwrap();
        let name=if gather {if index==0 {"left"} else {"right"}} else {"whole"};
        let mut key=key(&endpoint,name);let bytes=tensor_bytes(if gather {2}else{4});
        if devices {key.location.storage=StorageMedium::Device {device:index as u32};transport.register_device_location(key.location.clone(),4,bytes).unwrap();}
        else {transport.register_location(key.location.clone(),4,bytes).unwrap();}
        if gather || index==0 {
            let spec=&layouts.iter().find(|(label,_)|*label==name).unwrap().1;let data=l1_bytes(&spec.slice_axes[0]);
            let lease=block_on(store.initialize(&page,&key,&data)).unwrap();descriptors.push(PublishedReplica::from_allocation(&key,lease.allocation()).unwrap());
        }
        let mut staging=key.location.clone();staging.storage=StorageMedium::Host {numa:None,pinned:false};staging.pool="sender-tmp".into();transport.register_location(staging.clone(),8,tensor_bytes(4)).unwrap();source_staging.push(staging);source_keys.push(key);
    }
    block_on(metadata.heartbeat(&page,"receiver",1,60000)).unwrap();
    let mut outputs:Vec<_>=if gather {vec![key("receiver","merged")]} else {vec![key("receiver","out-a"),key("receiver","out-b")]};
    for (index,output) in outputs.iter_mut().enumerate() {
        if devices {output.location.storage=StorageMedium::Device {device:index as u32};target_transport.register_device_location(output.location.clone(),4,tensor_bytes(if gather {4}else{2})).unwrap();}
        else {target_transport.register_location(output.location.clone(),4,tensor_bytes(if gather {4}else{2})).unwrap();}
    }
    let mut staging=outputs[0].location.clone();staging.storage=StorageMedium::Host {numa:None,pinned:false};staging.pool="receiver-tmp".into();target_transport.register_location(staging.clone(),8,tensor_bytes(4)).unwrap();
    let secret="OMNI_TP_GROUP_TEST_SECRET";std::env::set_var(secret,"0123456789abcdef0123456789abcdef");
    let calls=Arc::new(AtomicUsize::new(0));let mut servers=Vec::new();let mut source_schedulers=Vec::new();
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0,staging_pool:Some("sender-tmp".into()),bind:addresses[0],namespace:namespace.into(),token_env:secret.into(),allowed_peers:vec![addresses[0].ip()],max_connections:4,handshake_ms:2000};
    for index in 0..2 {
        let scheduler=Arc::new(PhysicalTransfers::new(1,sources[index].1.clone(),limits()).unwrap());source_schedulers.push(scheduler.clone());
        let handler={let metadata=metadata.clone();let calls=calls.clone();let stage=source_staging[index].clone();Arc::new(move |request:Arc<remote::RemoteRequest>,channel| -> remote::RemoteFuture<omni_flow_data_flow_v2::memory::RemoteDescriptor> {let scheduler=scheduler.clone();let metadata=metadata.clone();let calls=calls.clone();let stage=stage.clone();Box::pin(async move {
            let call=calls.fetch_add(1,Ordering::SeqCst);
            if fail_second && call==1 {return Err(DataFlowError::Transfer("injected later TP shard failure".into()));}
            let transform=request.pages[0].transform.as_ref().expect("both peers must own registered temporary buffers for cross TP");
            let source_layout=request.pages[0].layout.as_ref().unwrap();
            if gather {
                assert_ne!(transform.target_layout.slice_axes,source_layout.slice_axes,"sender permutes its fragment before export");
            } else {assert_eq!(&transform.target_layout,source_layout,"small TP exports its complete source; large TP converts after reception");}
            remote::serve_with_staging(&scheduler,metadata.clone(),&request,channel,Some(stage.clone())).await
        })})};
        let mut local_config=config.clone();local_config.bind=addresses[index];
        servers.push(RemoteServer::start(local_config,addresses[index].to_string(),1,handler).unwrap());
    }
    let materializer=RemoteMaterializer::new(target.clone(),&config,1<<20).unwrap().with_staging(staging.clone()).unwrap();
    let target_scheduler=PhysicalTransfers::new(1,target.clone(),limits()).unwrap();
    let target_owner=target_scheduler.open_owner().unwrap();
    let scope=target_scheduler.request_scopes(&[(target_owner,1)]).unwrap().remove(0);
    let pages=outputs.iter().map(|output|SequencePageTarget {page:page.clone(),sources:descriptors.clone(),target:output.clone()}).collect();
    let mut io=block_on(materializer.begin(scope,pages)).unwrap();
    wait(||match io.poll() {
        Poll::Pending=>false,
        Poll::Ready(ReadOutcome::Complete) if !fail_second=>true,
        Poll::Ready(ReadOutcome::FailedSafe(reason)) if fail_second=>{assert!(reason.contains("injected later TP shard failure"));true},
        other=>panic!("unexpected batch outcome: {other:?}")});
    for output in &outputs {assert!(target.acquire(&page,output).is_err(),"IO completion must not publish before whole-batch finish");}
    if fail_second {assert!(block_on(io.advance()).is_err());} else {assert!(block_on(io.advance()).unwrap());}
    drop(io);
    if fail_second {for output in &outputs {assert!(target.acquire(&page,output).is_err());assert_eq!(target_transport.pool_usage(&output.location).unwrap().available,4);}}
    if !fail_second {
        let expected=outputs.iter().map(|output| {
            let spec=&layouts.iter().find(|(name,_)|*name==output.layout).unwrap().1;
            if universal && gather {
                let mut bytes=Vec::new();for head in &spec.slice_axes[0] {for mid in 0..2 {for t in 0..4 {bytes.push(value(head,t,mid));}}}bytes
            } else {l1_bytes(&spec.slice_axes[0])}
        }).collect::<Vec<_>>();
        for (output,bytes) in outputs.iter().zip(expected) {assert_eq!(target.acquire(&page,output).unwrap().read().unwrap(),bytes);block_on(target.evict(&page,output)).unwrap();}
    }
    assert_eq!(target_transport.pool_usage(&staging).unwrap().available,8);
    for index in 0..2 {
        wait(||sources[index].0.pool_usage(&source_staging[index]).unwrap().available==8);
        if gather || index==0 {wait(||sources[index].1.snapshot(&page).unwrap().iter().all(|r|r.readers==0));block_on(sources[index].1.evict(&page,&source_keys[index])).unwrap();}
        block_on(servers[index].shutdown()).unwrap();
    }
}

#[cfg(feature="native-device-tests")]
#[test]
#[ignore="requires two idle CUDA devices and real native transport"]
fn gpu_multi_mm_tp_gather_sender_permute() {
    if checked_native_child("gpu_multi_mm_tp_gather_sender_permute") {cross_tp_group(true,false,true,false);}
}
#[cfg(feature="native-device-tests")]
#[test]
#[ignore="requires two idle CUDA devices and real native transport"]
fn gpu_receiver_tp_split_group_ready() {
    if checked_native_child("gpu_receiver_tp_split_group_ready") {cross_tp_group(false,false,true,false);}
}

#[test]
fn multi_mm_sender_codec_permute_preserves_t_mid_and_head_bytes() {
    if checked_native_child("multi_mm_sender_codec_permute_preserves_t_mid_and_head_bytes") {cross_tp_group(true,false,false,true);}
}

#[test]
fn authenticated_frozen_request_source_keeps_original_owner_until_native_read_fence() {
    if !checked_native_child("authenticated_frozen_request_source_keeps_original_owner_until_native_read_fence") {return;}
    run_frozen_request_transfer(false);
}
#[test]
fn authenticated_frozen_source_lands_in_original_full_request_slots() {
    if !checked_native_child("authenticated_frozen_source_lands_in_original_full_request_slots") {return;}
    run_frozen_request_transfer(true);
}
#[test]
fn frozen_landing_cancel_after_first_payload_waits_for_second_wave() {
    if !checked_native_child("frozen_landing_cancel_after_first_payload_waits_for_second_wave") {return;}
    run_frozen_request_transfer_mode(true,true);
}
#[test]
fn delegated_copy_cancel_preserves_writer_and_drains_second_wave() {
    if !checked_native_child("delegated_copy_cancel_preserves_writer_and_drains_second_wave") {return;}
    run_frozen_request_transfer_fanout(true,FrozenBatchOutcome::Cancel,false,true);
}
fn run_frozen_request_transfer(granted:bool) {run_frozen_request_transfer_mode(granted,false)}
#[test]
fn frozen_source_fanout_keeps_independent_consumer_fences() {
    if !checked_native_child("frozen_source_fanout_keeps_independent_consumer_fences") {return;}
    run_frozen_request_transfer_fanout(false,FrozenBatchOutcome::Single,true,false);
}
fn run_frozen_request_transfer_mode(granted:bool,partial_cancel:bool) {
    run_frozen_request_transfer_fanout(granted,if partial_cancel {FrozenBatchOutcome::Cancel} else {FrozenBatchOutcome::Single},false,false)
}
#[test]
fn frozen_multi_source_failure_drains_batch_without_partial_success() {
    if !checked_native_child("frozen_multi_source_failure_drains_batch_without_partial_success") {return;}
    run_frozen_request_transfer_fanout(true,FrozenBatchOutcome::Reject,false,false);
}
#[test]
fn frozen_multi_source_success_completes_once_after_all_sources() {
    if !checked_native_child("frozen_multi_source_success_completes_once_after_all_sources") {return;}
    run_frozen_request_transfer_fanout(true,FrozenBatchOutcome::Complete,false,false);
}
#[test]
fn frozen_graph_gathers_and_scatters_original_ranges_once() {
    if !checked_native_child("frozen_graph_gathers_and_scatters_original_ranges_once") {return;}
    run_frozen_request_transfer_fanout(true,FrozenBatchOutcome::Graph,false,false);
}
#[derive(Clone,Copy,PartialEq,Eq)]
enum FrozenBatchOutcome {Single,Cancel,Reject,Complete,Graph}
fn run_frozen_request_transfer_fanout(granted:bool,outcome:FrozenBatchOutcome,fanout:bool,delegated:bool) {
    let graph=outcome==FrozenBatchOutcome::Graph;
    let multi_source=!matches!(outcome,FrozenBatchOutcome::Single|FrozenBatchOutcome::Graph);
    let reject_second=outcome==FrozenBatchOutcome::Reject;
    use omni_flow_data_flow_v2::{global_param::{request_refs::{GlobalRequestRefs,RankComponent,RankSelection},
        allocation_plan::AllocationPlan,transfers::{TransferStatus,ProducerPlan}},memory::{Completion,ImportedHostWrite}};
    use std::os::unix::net::UnixStream;
    let redis=redis_fixture::Server::new();let namespace="private-source-native";
    let metadata=Arc::new(RedisMetadata::new(&redis.url,namespace,4,Duration::from_secs(2)).unwrap());
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap());
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_|"127.0.0.1".into());
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref(){Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit native protocol")};
    for cancelled in if granted {vec![false]} else {vec![false,true]} {
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();let address=listener.local_addr().unwrap();drop(listener);
        let provider=address.to_string();
        let make=|endpoint:&str| {
            let transport=Arc::new(MooncakeTransport::new(NativeEngine::new(&library,&host,0,protocol).unwrap(),endpoint.into(),1,Duration::from_secs(10)).unwrap());
            let key=ReplicaKey {layout:"private".into(),location:Location {endpoint:endpoint.into(),epoch:1,pool:"native-request".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),4,8).unwrap();(transport,key)
        };
        let (source,key)=make(&provider);let (target,target_key)=make("private-target");
        let store=Arc::new(ReplicaStore::new(source.clone()));
        let scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),limits()).unwrap());let owner=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,64,64,store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        scheduler.submit_allocation_request(owner,1,vec![(1,AllocationPlan {target:key.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:4, cow_copy_bytes: Vec::new()})],refs.clone()).unwrap();
        wait(||scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==1 && matches!(r.status,TransferStatus::Prepared {..})));
        let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let allocation=refs.borrow_allocation(&scope,1).unwrap();let physical=allocation.allocations().unwrap().to_vec();drop(allocation);
        assert_eq!(source.pool_usage(&key.location).unwrap().available,0);
        let plan=|indices:Vec<Vec<usize>>|ProducerPlan {allocation_operation:1,pages:vec![],ranks:indices.into_iter().enumerate().map(|(rank,indices)|RankSelection {participant:RankComponent {rank:rank as u32,component:0},branch:0,indices}).collect()};
        scheduler.submit_request_writer(owner,1,2,plan(vec![vec![0,1],vec![2,3]]),refs.clone(),false).unwrap();
        let attach=|operation,rank| {
            let (server,client)=UnixStream::pair().unwrap();
            let descriptor=scheduler.export_native_host(owner,1,operation,RankComponent {rank,component:0},server).unwrap();
            unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap()
        };
        let mut parents=vec![attach(2,0),attach(2,1)];
        for index in [0,2] {
            let bytes=if graph {(0..4).flat_map(|row|[10+row*10+index as u8,11+row*10+index as u8]).collect()} else {vec![index as u8+71;8]};
            assert!(matches!(source.write_replica(&physical[index],&bytes),Completion::Complete));
        }
        scheduler.submit_publication_fence(owner,1,3,2,plan(vec![vec![0],vec![2]]),refs.clone(),false).unwrap();
        let mut children=vec![attach(3,0),attach(3,1)];scheduler.seal_native_ranges_for_transfer(owner,1,3).unwrap();
        for child in &mut children {unsafe {child.close().unwrap();}}
        let mut rows=Vec::new();
        wait(|| {for report in scheduler.poll_request(owner,1).unwrap() {if report.operation==3 {if let TransferStatus::NativeRangesFrozen {ranges,cancel_requested:false}=report.status {rows=ranges;return true;}}}false});
        assert_eq!(rows.len(),2);assert_eq!(rows[0].index,0);assert_eq!(rows[1].index,2);
        assert!(scheduler.submit_frozen_remote_source(owner,1,4,3,vec![0,0],metadata.clone(),None,false).is_err());
        if fanout {
            // A bad last member must not leave the earlier valid export live.
            assert!(scheduler.submit_frozen_remote_sources(owner,1,3,
                vec![(4,vec![0,1]),(5,vec![999])],metadata.clone(),None,false).is_err());
            assert!(!scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==4 || r.operation==5));
            assert!(scheduler.submit_frozen_remote_sources(owner,1,3,
                vec![(4,vec![0,1]),(4,vec![0,1])],metadata.clone(),None,false).is_err());
            scheduler.submit_frozen_remote_sources(owner,1,3,
                vec![(4,vec![0,1]),(5,vec![0,1])],metadata.clone(),None,false).unwrap();
            block_on(scheduler.wait_remote_source(owner,1,5,Duration::from_secs(5))).unwrap();
        } else {
        scheduler.submit_frozen_remote_source(owner,1,4,3,if multi_source {vec![0]} else {vec![0,1]},metadata.clone(),None,false).unwrap();
        }
        block_on(scheduler.wait_remote_source(owner,1,4,Duration::from_secs(5))).unwrap();
        let projected=rows.iter().take(if multi_source {1} else {2}).cloned().collect::<Vec<_>>();
        scheduler.validate_frozen_remote_source(owner,1,4,&projected,false).unwrap();
        assert!(scheduler.validate_frozen_remote_source(owner,2,4,&projected,false).is_err(),"request identity cannot be substituted");
        let mutations:&[(&str,fn(&mut omni_flow_data_flow_v2::service::remote::FrozenRangeDescriptor))]=&[
            ("rank",|r|r.participant.rank+=1),("component",|r|r.participant.component+=1),
            ("branch",|r|r.branch+=1),("index",|r|r.index+=1),
            ("position",|r|r.canonical_position=Some(999)),
            ("identity",|r|r.immutable_identity=Some(PageIdentity {parameter:"forged".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1})),
            ("layout",|r|r.replica.layout.push_str("-forged")),
            ("replica endpoint",|r|r.replica.location.endpoint.push_str("-forged")),
            ("replica epoch",|r|r.replica.location.epoch+=1),
            ("replica pool",|r|r.replica.location.pool.push_str("-forged")),
            ("replica storage",|r|r.replica.location.storage=StorageMedium::File {volume:"forged".into()}),
            ("slot",|r|r.allocation.slot+=1),("slot capability",|r|r.allocation.generation+=1),
            ("extent",|r|r.allocation.bytes+=1),
            ("allocation endpoint",|r|r.allocation.location.endpoint.push_str("-forged")),
            ("allocation epoch",|r|r.allocation.location.epoch+=1),
            ("allocation pool",|r|r.allocation.location.pool.push_str("-forged")),
            ("allocation storage",|r|r.allocation.location.storage=StorageMedium::File {volume:"forged".into()}),
        ];
        for (name,mutate) in mutations {
            let mut forged=projected.clone();mutate(&mut forged[0]);
            assert!(scheduler.validate_frozen_remote_source(owner,1,4,&forged,false).is_err(),"original source must reject changed {name}");
        }
        assert!(scheduler.validate_frozen_remote_source(owner,1,4,&[],false).is_err());
        let mut duplicate=projected.clone();duplicate.push(projected[0].clone());
        assert!(scheduler.validate_frozen_remote_source(owner,1,4,&duplicate,false).is_err());
        if projected.len()>1 {
            let mut reversed=projected.clone();reversed.reverse();
            assert!(scheduler.validate_frozen_remote_source(owner,1,4,&reversed,false).is_err(),"source order is part of the copy mapping");
        }
        assert!(scheduler.retire_native_operations(owner,1,vec![4]).is_err(),"prepared source is not completed receive");
        scheduler.submit_frozen_remote_source(owner,1,4,3,if multi_source {vec![0]} else {vec![0,1]},metadata.clone(),None,false).unwrap();
        if multi_source {
            scheduler.submit_frozen_remote_source(owner,1,5,3,vec![1],metadata.clone(),None,false).unwrap();
            block_on(scheduler.wait_remote_source(owner,1,5,Duration::from_secs(5))).unwrap();
        }
        let second_entered=Arc::new(std::sync::atomic::AtomicBool::new(false));
        let release_second=Arc::new(std::sync::atomic::AtomicBool::new(false));
        struct ReleaseTestGate(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for ReleaseTestGate {fn drop(&mut self) {
            self.0.store(true,std::sync::atomic::Ordering::Release);
        }}
        let _release_on_failure=ReleaseTestGate(release_second.clone());
        // Source work keeps the frozen allocation even after receipt retirement.
        assert_eq!(scheduler.retire_native_operations(owner,1,vec![3]).unwrap(),1);
        let admitted=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let handler={let scheduler=scheduler.clone();let metadata=metadata.clone();let admitted=admitted.clone();let second_entered=second_entered.clone();let release_second=release_second.clone();Arc::new(move |request:Arc<remote::RemoteRequest>,channel| -> remote::RemoteFuture<omni_flow_data_flow_v2::memory::RemoteDescriptor> {let scheduler=scheduler.clone();let metadata=metadata.clone();let admitted=admitted.clone();let second_entered=second_entered.clone();let release_second=release_second.clone();Box::pin(async move {
            if granted {
                let source=request.frozen.as_ref().unwrap();
                scheduler.validate_frozen_remote_source(source.owner,source.request,source.operation,&source.ranges,request.allow_device)?;
                // Both connections must be in flight: the first sender will
                // not export until the second sender has received its command.
                if multi_source && source.operation==4 {
                    while !second_entered.load(std::sync::atomic::Ordering::Acquire)
                        || (reject_second && !release_second.load(std::sync::atomic::Ordering::Acquire)) {
                        omni_native_runtime::io::sleep(Duration::from_millis(1)).await?;
                    }
                }
                if multi_source && source.operation==5 {
                    second_entered.store(true,std::sync::atomic::Ordering::Release);
                    if reject_second {return Err(omni_flow_data_flow_v2::DataFlowError::RemoteBusy("rejected second source".into()));}
                    while !release_second.load(std::sync::atomic::Ordering::Acquire) {
                        omni_native_runtime::io::sleep(Duration::from_millis(1)).await?;
                    }
                }
                admitted.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
            }
            remote::serve(&scheduler,metadata,&request,channel).await
        })})};
        let token_env="OMNI_TEST_FROZEN_SOURCE_TOKEN";let token="original-request-private-source-native-token";
        std::env::set_var(token_env,token);
        let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0,staging_pool:None,bind:address,namespace:namespace.into(),token_env:token_env.into(),allowed_peers:vec![address.ip()],max_connections:4,handshake_ms:2000};
        let server=RemoteServer::start(config.clone(),provider.clone(),1,handler).unwrap();
        let mut request=remote::RemoteRequest {namespace:namespace.into(),token:"wrong-token".into(),provider,epoch:1,pages:vec![],typed:None,speculative:false,allowed_source_media:None,
            allow_device:false,transfer_protocol:Some(protocol),frozen:Some(remote::FrozenRemoteSelector {components:None,owner,request:1,operation:4,ranges:projected.clone()})};
        assert!(block_on(remote::connect(address,&request,Duration::from_secs(3))).is_err());request.token=token.into();
        request.frozen.as_mut().unwrap().ranges[0].allocation.generation+=1;
        assert!(block_on(remote::connect(address,&request,Duration::from_secs(3))).is_err());
        request.frozen.as_mut().unwrap().ranges=projected.clone();
        if granted {
            use omni_flow_data_flow_v2::global_param::transfers::{FrozenLandingPlan,FrozenLandingTarget,FrozenSourceIndex,LandingSlot};
            let target_store=Arc::new(ReplicaStore::new(target.clone()));
            let target_scheduler=PhysicalTransfers::new(1,target_store.clone(),limits()).unwrap();let target_owner=target_scheduler.open_owner().unwrap();
            let target_refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,64,64,target_store.clone()).unwrap());
            target_scheduler.bind_global_references(target_owner,target_refs.clone()).unwrap();
            target_scheduler.submit_allocation_request(target_owner,1,vec![(1,AllocationPlan {target:target_key.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:4, cow_copy_bytes: Vec::new()})],target_refs.clone()).unwrap();
            wait(||target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|r.operation==1 && matches!(r.status,TransferStatus::Prepared {..})));
            let target_scope=target_scheduler.request_scopes(&[(target_owner,1)]).unwrap().remove(0);
            let held=target_refs.borrow_allocation(&target_scope,1).unwrap();let actual=held.allocations().unwrap().to_vec();drop(held);
            assert_eq!(target.pool_usage(&target_key.location).unwrap().available,0,"original grant already fills target pool");
            target_scheduler.submit_request_writer(target_owner,1,2,plan(vec![vec![0,1],vec![2,3]]),target_refs.clone(),false).unwrap();
            let copy_grant=if delegated {Some(target_scheduler.authorize_request_copy(target_owner,1,1,2,"master".into(),11).unwrap())}else{None};
            let mut writers=Vec::new();
            for rank in 0..2 {
                let (server,client)=UnixStream::pair().unwrap();
                let descriptor=target_scheduler.export_native_host(target_owner,1,2,RankComponent {rank,component:0},server).unwrap();
                writers.push(unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap());
            }
            let mut materializer=RemoteMaterializer::new(target_store,&config,4096).unwrap();
            if graph {
                let mut staging=target_key.location.clone();staging.pool="graph-staging".into();
                target.register_location(staging.clone(),2,64).unwrap();
                materializer=materializer.with_staging(staging).unwrap();
            }
            let materializer=Arc::new(materializer);
            let layout:omni_flow_data_flow_v2::core::layout::LayoutSpec=serde_json::from_value(serde_json::json!({"version":2,"sub_axes":[["k"]],"slice_axes":[["v"]],
                "tensor":{"page_size":8,"mid_shape":[],"post_shape":[],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},"codec":{"kind":"l1_block"}})).unwrap();
            let mut plan=FrozenLandingPlan {allocation_operation:1,writer_operation:2,sources:vec![request.frozen.take().unwrap()],
                targets:vec![FrozenLandingTarget {slot:LandingSlot {participant:RankComponent {rank:0,component:0},branch:0,index:1,readonly:false},
                    sources:vec![FrozenSourceIndex {source:0,range:0}],layout:layout.clone()},
                    FrozenLandingTarget {slot:LandingSlot {participant:RankComponent {rank:1,component:0},branch:0,index:3,readonly:false},
                    sources:vec![FrozenSourceIndex {source:0,range:1}],layout}]};
            if multi_source {
                let mut source=plan.sources[0].clone();source.operation=5;
                source.ranges=vec![rows[1].clone()];
                plan.sources.push(source);plan.targets[1].sources=vec![FrozenSourceIndex {source:1,range:0}];
            }
            if graph {
                let spec=|heads:&[&str]| {
                    let mut layout=plan.targets[0].layout.clone();layout.tensor.page_size=4;
                    layout.slice_axes=vec![heads.iter().map(|head|head.to_string()).collect()];layout
                };
                let source_layouts=[spec(&["h0","h1"]),spec(&["h2","h3"])];
                let target_layouts=[spec(&["h0","h2"]),spec(&["h1","h3"])];
                plan.sources[0].components=Some(source_layouts.into_iter().map(|layout|remote::FrozenComponentRegistration {
                    resource:"graph".into(),component:"kv".into(),parameter:"kv".into(),revision:"r".into(),schema:"s".into(),layout}).collect());
                for (target,layout) in plan.targets.iter_mut().zip(target_layouts) {
                    target.layout=layout;target.sources=vec![FrozenSourceIndex {source:0,range:0},FrozenSourceIndex {source:0,range:1}];
                }
                let mut gap=plan.clone();gap.targets[1].layout.slice_axes[0][1]="missing".into();
                target_scheduler.submit_frozen_request_landing(target_owner,1,777,gap,target_refs.clone(),materializer.clone()).unwrap();
                wait(||target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|
                    r.operation==777 && matches!(r.status,TransferStatus::Failed {quarantined:false,..})));
                assert_eq!(admitted.load(std::sync::atomic::Ordering::Acquire),0,"invalid complete coverage must fail before any source IO");
            }
            let mut invalid=plan.clone();invalid.targets[0].slot.participant.rank=1;
            assert!(target_scheduler.submit_frozen_request_landing(target_owner,1,3,invalid,target_refs.clone(),materializer.clone()).is_err());
            let mut invalid=plan.clone();invalid.sources[0].ranges[0].allocation.bytes=7;
            assert!(target_scheduler.submit_frozen_request_landing(target_owner,1,3,invalid,target_refs.clone(),materializer.clone()).is_err());
            target_scheduler.submit_frozen_request_landing(target_owner,1,3,plan.clone(),target_refs.clone(),materializer.clone()).unwrap();
            if multi_source {
                wait(||second_entered.load(std::sync::atomic::Ordering::Acquire));
                if reject_second {
                    // A rejection must retain an in-flight sibling handshake:
                    // its peer may still export original immutable source pins.
                    assert!(!target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|
                        r.operation==3 && matches!(r.status,TransferStatus::NativeRead {..}|TransferStatus::Failed {..})));
                    release_second.store(true,std::sync::atomic::Ordering::Release);
                    wait(||target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|
                        r.operation==3 && matches!(r.status,TransferStatus::Failed {..})));
                    assert!(!target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|
                        r.operation==3 && matches!(r.status,TransferStatus::NativeRead {..})));
                } else {
                // This is real TE payload evidence, not merely connection/admission.
                let observed=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||wait(|| {
                    let reports=target_scheduler.poll_request_selected(target_owner,1,Some(&[3])).unwrap();
                    assert!(!reports.iter().any(|report|matches!(report.status,TransferStatus::Failed {..}|TransferStatus::Cancelled)),
                        "landing terminated before first payload: {}",serde_json::to_string(&reports).unwrap());
                    match target.read_replica(&actual[1]) {
                        Ok(bytes)=>bytes==vec![71;8],Err(omni_flow_data_flow_v2::DataFlowError::Busy(_))=>false,
                        Err(error)=>panic!("unexpected target observation error: {error}")}
                })));
                if let Err(failure)=observed {
                    eprintln!("first-payload timeout: target={:?}; source={:?}; admitted={}; second_entered={}; release_second={}; target_bytes={:?}",
                        target_scheduler.poll_request(target_owner,1),scheduler.poll_request(owner,1),
                        admitted.load(std::sync::atomic::Ordering::Acquire),second_entered.load(std::sync::atomic::Ordering::Acquire),
                        release_second.load(std::sync::atomic::Ordering::Acquire),target.read_replica(&actual[1]));
                    std::panic::resume_unwind(failure);
                }
                assert!(!target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|
                    r.operation==3 && matches!(r.status,TransferStatus::NativeRead {..})));
                if outcome==FrozenBatchOutcome::Cancel {
                    if let Some(grant)=&copy_grant {
                        assert!(target_scheduler.authorize_copy_operation(grant,1,true).is_err());
                        assert!(target_scheduler.authorize_copy_operation(grant,2,true).is_err());
                        target_scheduler.authorize_copy_operation(grant,3,true).unwrap();
                        // The copy delegate cannot cancel the parent writer.
                        target_scheduler.validate_request_copy_grant(grant).unwrap();
                        assert_eq!(target.pool_usage(&target_key.location).unwrap().available,0);
                    }else{target_scheduler.cancel_request(target_owner,1).unwrap();}
                    assert!(target_scheduler.retire_native_operations(target_owner,1,vec![3]).is_err(),
                        "cancel signal cannot retire a pending remote wave");
                    release_second.store(true,std::sync::atomic::Ordering::Release);
                    wait(||target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|
                        r.operation==3 && matches!(r.status,TransferStatus::Cancelled)));
                } else {
                    assert!(target_scheduler.retire_native_operations(target_owner,1,vec![3]).is_err(),
                        "one completed payload cannot retire the batch");
                    release_second.store(true,std::sync::atomic::Ordering::Release);
                }
                }
                if outcome!=FrozenBatchOutcome::Complete {
                    assert!(target_scheduler.retire_native_operations(target_owner,1,vec![3]).is_err(),
                        "failed/cancelled IO is not a successful receive ACK");
                    for writer in &mut writers {unsafe {writer.close().unwrap();}}
                    target_scheduler.close_owner(target_owner).unwrap();
                    wait(||target_refs.private_reserved_pages()==0);
                    assert_eq!(target_refs.private_quarantined_pages(),0);
                    scheduler.cancel_request(owner,1).unwrap();
                    for parent in &mut parents {unsafe {parent.close().unwrap();}}
                    scheduler.close_owner(owner).unwrap();wait(||refs.private_reserved_pages()==0);
                    assert_eq!(refs.private_quarantined_pages(),0);
                    assert_eq!(target.pool_usage(&target_key.location).unwrap().available,4);
                    assert_eq!(source.pool_usage(&key.location).unwrap().available,4);
                    block_on(server.shutdown()).unwrap();continue;
                }
            }
            wait(|| {let reports=target_scheduler.poll_request(target_owner,1).unwrap();
                assert!(!reports.iter().any(|r|r.operation==3 && matches!(r.status,TransferStatus::Failed {..})),"{}",serde_json::to_string(&reports).unwrap());
                reports.iter().any(|r|r.operation==3 && matches!(r.status,TransferStatus::NativeRead {cancel_requested:false}))});
            if graph {
                assert_eq!(target.read_replica(&actual[1]).unwrap(),vec![10,12,20,22,30,32,40,42]);
                assert_eq!(target.read_replica(&actual[3]).unwrap(),vec![11,13,21,23,31,33,41,43]);
            } else {
                assert_eq!(target.read_replica(&actual[1]).unwrap(),vec![71;8]);assert_eq!(target.read_replica(&actual[3]).unwrap(),vec![73;8]);
            }
            assert_eq!(admitted.load(std::sync::atomic::Ordering::Acquire),if multi_source {2} else {1},"one admission per source, no partial transfer replay");
            assert!(matches!(target.write_replica(&actual[1],&[99;8]),Completion::Complete));
            target_scheduler.submit_frozen_request_landing(target_owner,1,3,plan,target_refs.clone(),materializer).unwrap();
            assert_eq!(target.read_replica(&actual[1]).unwrap(),vec![99;8],"identical retry must not replay receive over decode output");
            assert_eq!(target_scheduler.retire_native_operations(target_owner,1,vec![3]).unwrap(),1);
            target_scheduler.seal_native_producer_subset(target_owner,1,2,vec![],vec![]).unwrap();
            for writer in &mut writers {unsafe {writer.close().unwrap();}}
            wait(||target_scheduler.poll_request(target_owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::NativeProduced {..})));
            target_scheduler.close_owner(target_owner).unwrap();wait(||target_refs.private_reserved_pages()==0);
            assert_eq!(target_refs.private_quarantined_pages(),0);assert_eq!(target.pool_usage(&target_key.location).unwrap().available,4);
            wait(||scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==4 && matches!(r.status,TransferStatus::NativeRead {cancel_requested:false})));
            if multi_source {
                wait(||scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==5 && matches!(r.status,TransferStatus::NativeRead {cancel_requested:false})));
                assert_eq!(scheduler.retire_native_operations(owner,1,vec![4,5]).unwrap(),2);
            } else {
                assert_eq!(scheduler.retire_native_operations(owner,1,vec![4]).unwrap(),1);
            }
            scheduler.seal_native_producer_subset(owner,1,2,vec![],vec![]).unwrap();
            for parent in &mut parents {unsafe {parent.close().unwrap();}}
            wait(||scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::NativeProduced {..})));
            scheduler.close_owner(owner).unwrap();wait(||refs.private_reserved_pages()==0);assert_eq!(refs.private_quarantined_pages(),0);
            assert_eq!(source.pool_usage(&key.location).unwrap().available,4);block_on(server.shutdown()).unwrap();continue;
        }
        let (descriptor,channel)=block_on(remote::connect(address,&request,Duration::from_secs(3))).unwrap();
        assert!(block_on(remote::connect(address,&request,Duration::from_secs(3))).is_err(),"original source cannot export twice");
        let second=if fanout {
            let mut second_request:remote::RemoteRequest=serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();second_request.frozen.as_mut().unwrap().operation=5;
            let (descriptor,channel)=block_on(remote::connect(address,&second_request,Duration::from_secs(3))).unwrap();
            assert!(block_on(remote::connect(address,&second_request,Duration::from_secs(3))).is_err());
            Some((descriptor,channel))
        } else {None};
        scheduler.seal_native_producer_subset(owner,1,2,vec![],vec![]).unwrap();
        for parent in &mut parents {unsafe {parent.close().unwrap();}}
        wait(||scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::NativeProduced {..})));
        if cancelled && !fanout {scheduler.cancel_request(owner,1).unwrap();}
        let report=scheduler.poll_request_selected(owner,1,Some(&[4])).unwrap();
        assert!(matches!(report[0].status,TransferStatus::Running|TransferStatus::WaitingCapacity|TransferStatus::CancelRequested),"parent close/cancel cannot substitute the remote read fence");
        assert!(source.free_replicas(&physical).is_err());
        let targets=target.allocate_replicas(&target_key.location,8,2).unwrap();
        let mut read=unsafe {target.prepare_remote_read(&targets,descriptor,channel)}.unwrap();read.submit();
        let mut result=None;wait(||match read.poll(){Poll::Pending=>false,Poll::Ready(value)=>{result=Some(value);true}});
        assert!(matches!(result,Some(Completion::Complete)));
        wait(||scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==4 && if cancelled && !fanout {matches!(r.status,TransferStatus::Cancelled)} else {matches!(r.status,TransferStatus::NativeRead {cancel_requested:false})}));
        assert_eq!(target.read_replica(&targets[0]).unwrap(),vec![71;8]);assert_eq!(target.read_replica(&targets[1]).unwrap(),vec![73;8]);
        drop(read);target.free_replicas(&targets).unwrap();
        if let Some((descriptor,channel))=second {
            if cancelled {scheduler.cancel_request(owner,1).unwrap();}
            assert!(scheduler.retire_native_operations(owner,1,vec![5]).is_err(),
                "first consumer's actual completion cannot retire the second");
            assert!(source.free_replicas(&physical).is_err(),"second consumer still owns source pins");
            // Retry remains idempotent after the frozen receipt was retired.
            if !cancelled {
                scheduler.submit_frozen_remote_sources(owner,1,3,
                    vec![(4,vec![0,1]),(5,vec![0,1])],metadata.clone(),None,false).unwrap();
            }
            let (target2,key2)=make("private-target-second");
            let allocations=target2.allocate_replicas(&key2.location,8,2).unwrap();
            let mut reader=unsafe {target2.prepare_remote_read(&allocations,descriptor,channel)}.unwrap();reader.submit();
            let mut outcome=None;wait(||match reader.poll(){Poll::Pending=>false,Poll::Ready(value)=>{outcome=Some(value);true}});
            assert!(matches!(outcome,Some(Completion::Complete)));
            wait(||scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==5 && if cancelled {
                matches!(r.status,TransferStatus::Cancelled)
            } else {matches!(r.status,TransferStatus::NativeRead {cancel_requested:false})}));
            assert_eq!(target2.read_replica(&allocations[0]).unwrap(),vec![71;8]);
            assert_eq!(target2.read_replica(&allocations[1]).unwrap(),vec![73;8]);
            drop(reader);target2.free_replicas(&allocations).unwrap();
        }
        scheduler.close_owner(owner).unwrap();
        wait(||refs.private_reserved_pages()==0);assert_eq!(refs.private_quarantined_pages(),0);
        assert_eq!(source.pool_usage(&key.location).unwrap().available,4);
        block_on(server.shutdown()).unwrap();
    }
}

#[test]
fn selected_registered_rows_keep_one_original_source_fence() {
    if !checked_native_child("selected_registered_rows_keep_one_original_source_fence") {return;}
    use omni_flow_data_flow_v2::memory::{Completion,ProducerOutcome};
    use std::net::TcpStream;
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap());
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap();
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref(){Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit protocol")};
    let make=|endpoint:&str| {
        let transport=MooncakeTransport::new(NativeEngine::new(&library,&host,0,protocol).unwrap(),endpoint.into(),1,Duration::from_secs(10)).unwrap();
        let location=Location {endpoint:endpoint.into(),epoch:1,pool:"selected".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),8,64).unwrap();
        (transport,location)
    };
    let (source,source_location)=make("selected-source");let (target,target_location)=make("selected-target");
    for mode in ["mixed","all_reused","cancel_before","cancel_after"] {
        let sources=source.allocate_replicas(&source_location,64,3).unwrap();
        let targets=target.allocate_replicas(&target_location,64,2).unwrap();
        for (i,row) in sources.iter().enumerate() {assert!(matches!(source.write_replica(row,&vec![71+i as u8;64]),Completion::Complete));}
        for row in &targets {assert!(matches!(target.write_replica(row,&[9;64]),Completion::Complete));}
        let mut held=source.prepare_remote_source(&sources).unwrap();
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let receiver=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let sender=listener.accept().unwrap().0;let descriptor=held.export(sender).unwrap();
        // This test owns all allocations. Production must authenticate all
        // skipped source identities before invoking this unsafe physical API.
        assert!(unsafe {target.prepare_remote_read_selected(&targets,descriptor.clone(),&[2,2],receiver.try_clone().unwrap())}.is_err());
        assert!(unsafe {target.prepare_remote_read_selected(&targets,descriptor.clone(),&[0,3],receiver.try_clone().unwrap())}.is_err());
        assert!(source.free_replicas(&sources).is_err(),"same source job stays pinned after rejected receiver mappings");
        let indices=if mode=="all_reused" {vec![]} else {vec![2,0]};
        let selected=if indices.is_empty() {&targets[..0]} else {targets.as_slice()};
        let mut read=unsafe {target.prepare_remote_read_selected(selected,descriptor,&indices,receiver)}.unwrap();
        if mode=="cancel_before" {read.cancel();} else {read.submit();if mode=="cancel_after" {read.cancel();}}
        let mut completion=None;wait(||match read.poll(){Poll::Pending=>false,Poll::Ready(value)=>{completion=Some(value);true}});
        assert!(match mode {"cancel_before"|"cancel_after"=>matches!(completion,Some(Completion::FailedSafe(_))),_=>matches!(completion,Some(Completion::Complete))});
        wait(||matches!(held.poll(),Poll::Ready(ProducerOutcome::Complete)));
        let expected=if matches!(mode,"all_reused"|"cancel_before") {[9,9]} else {[73,71]};
        for (row,value) in targets.iter().zip(expected) {assert_eq!(target.read_replica(row).unwrap(),vec![value;64]);}
        drop(read);drop(held);source.free_replicas(&sources).unwrap();target.free_replicas(&targets).unwrap();
        assert_eq!(source.pool_usage(&source_location).unwrap().available,8);
        assert_eq!(target.pool_usage(&target_location).unwrap().available,8);
    }
}

#[test]
fn copy_only_member_backing_registers_without_local_allocations() {
    if !checked_native_child("copy_only_member_backing_registers_without_local_allocations") {return;}
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").expect("explicit native host required");
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() {
        Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit native protocol required")};
    let native=MooncakeTransport::new(NativeEngine::new(&library,&host,0,protocol).unwrap(),"member".into(),1,Duration::from_secs(10)).unwrap();
    let local=omni_flow_data_flow_v2::global_param::local_transport::LocalTransport::for_endpoint("member",1).unwrap();
    let binding=omni_flow_data_flow_v2::memory::CopyBackingBinding {deployment_id:"deployment".into(),group_id:"group".into(),layout_id:"layout".into(),master_endpoint:"master".into(),master_epoch:1};
    let native_master=MooncakeTransport::new(NativeEngine::new(&library,&host,0,protocol).unwrap(),"master".into(),1,Duration::from_secs(10)).unwrap();
    let local_master=omni_flow_data_flow_v2::global_param::local_transport::LocalTransport::for_endpoint("master",1).unwrap();
    for (transport,master) in [(&native as &dyn Transport,&native_master as &dyn Transport),(&local as &dyn Transport,&local_master as &dyn Transport)] {
        let location=Location {endpoint:"member".into(),epoch:1,pool:"member-host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_copy_backing(location.clone(),4,4096,omni_flow_data_flow_v2::memory::PhysicalPoolConfig::Host,binding.clone()).unwrap();
        let mut changed=binding.clone();changed.master_epoch+=1;
        assert!(transport.register_copy_backing(location.clone(),4,4096,omni_flow_data_flow_v2::memory::PhysicalPoolConfig::Host,changed).is_err());
        transport.register_copy_backing(location.clone(),4,4096,omni_flow_data_flow_v2::memory::PhysicalPoolConfig::Host,binding.clone()).unwrap();
        assert!(transport.allocate_replica(&location,4096).is_err());
        assert!(transport.allocate_replicas(&location,4096,4).is_err());
        assert!(transport.pool_usage(&location).is_err());
        assert!(transport.register_pool(location.clone(),4,4096,omni_flow_data_flow_v2::memory::PhysicalPoolConfig::Host).is_err());
        let local_location=Location {endpoint:"master".into(),pool:"master-host".into(),..location.clone()};
        master.register_pool(local_location.clone(),4,128,omni_flow_data_flow_v2::memory::PhysicalPoolConfig::Host).unwrap();
        master.register_remote_slots(location.clone(),4,4096,binding.clone()).unwrap();
        master.bind_aligned_group(&[local_location.clone(),location.clone()]).unwrap();
        let pages=master.allocate_aligned_group(&[(local_location.clone(),128,2),(location.clone(),4096,2)]).unwrap();
        assert_eq!(pages[0].iter().map(|p|p.slot).collect::<Vec<_>>(),pages[1].iter().map(|p|p.slot).collect::<Vec<_>>());
        assert!(master.prepare_remote_source(&pages[1]).is_err());
        assert!(transport.prepare_remote_source(&pages[1]).is_err());
        assert!(master.map_pool(&location).is_err());
        assert!(master.retire_pool(&location).is_err());
        master.free_group(&pages.into_iter().flatten().collect::<Vec<_>>()).unwrap();
        master.retire_pool(&location).unwrap();master.retire_pool(&local_location).unwrap();
        transport.retire_pool(&location).unwrap();
        // Explicit retirement, not registration replay, is the role boundary.
        transport.register_pool(location.clone(),4,4096,omni_flow_data_flow_v2::memory::PhysicalPoolConfig::Host).unwrap();
        let owned=transport.allocate_replicas(&location,4096,4).unwrap();
        transport.free_replicas(&owned).unwrap();transport.retire_pool(&location).unwrap();
    }
}
