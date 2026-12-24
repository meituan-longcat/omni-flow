//! Persistent preload control owns one canonical job across real copy waves.
use omni_flow_data_flow_v2::{Transport,global_param::{local_transport::LocalTransport,
    metadata::redis::RedisMetadata,replicas::{ReplicaStore,PageIdentity,ReplicaKey},
    transfers::{PhysicalTransfers,TransferLimits,PreloadBinding}},memory::{Location,StorageMedium},
    service::remote::{RemoteConfig,RemoteMaterializer}};
use omni_native_runtime::task::block_on;
use std::{sync::Arc,net::{TcpListener,TcpStream},io::{BufRead,BufReader,Write},time::{Duration,Instant}};
#[path="support/redis.rs"]mod redis_fixture;
fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:id}}
fn limits()->TransferLimits {TransferLimits {workers:2,capacity:16,reserved_demand:1,max_records:128,max_active_bytes:1<<20,aging_ms:100}}

#[test]
fn one_preload_job_copies_chunked_versions_and_connection_eof_releases_owner() {
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-persistent",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let source=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut target=source.clone();target.location.pool="target".into();
    for key in [&source,&target] {transport.register_location(key.location.clone(),320,8).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
    use omni_flow_data_flow_v2::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
    store.register_component_layout("tp1".into(),"k".into(),LayoutSpec {version:2,
        sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["0".into()]],
        tensor:TensorSchema {page_size:8,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}).unwrap();block_on(metadata.configure(&page(1),vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap();
    block_on(metadata.heartbeat(&page(1),"local",1,60_000)).unwrap();
    for id in 0..302 {drop(block_on(store.initialize(&page(id),&source,&id.to_le_bytes())).unwrap());}
    let secret="OMNI_PRELOAD_CPU_SECRET";std::env::set_var(secret,"0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0,bind:"127.0.0.1:1".parse().unwrap(),namespace:"preload-persistent".into(),token_env:secret.into(),
        allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None};
    let materializer=Arc::new(RemoteMaterializer::new(store.clone(),&config,1<<20).unwrap());
    let scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),limits()).unwrap());let owner=scheduler.open_owner().unwrap();
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    channel.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let receiver=listener.accept().unwrap().0;
    let cleanup=Arc::downgrade(&scheduler);
    scheduler.submit_preload_receiver(owner,1,1,vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
        metadata.clone(),materializer.clone(),receiver,1024,8<<20,Box::new(move||{if let Some(scheduler)=cleanup.upgrade() {scheduler.close_owner(owner).unwrap();}})).unwrap();
    let send=|channel:&mut TcpStream,version,offset,ids:std::ops::Range<u64>,complete| {
        let mut bytes=serde_json::to_vec(&serde_json::json!({"version":version,"offset":offset,"sources":vec![Vec::<serde_json::Value>::new();(ids.end-ids.start) as usize],"pages":ids.map(page).collect::<Vec<_>>(),"complete":complete})).unwrap();
        bytes.push(b'\n');channel.write_all(&bytes).unwrap();
    };
    send(&mut channel,1,0,0..256,false);send(&mut channel,1,256,256..300,true);
    let mut reader=BufReader::new(channel.try_clone().unwrap());let mut ack=String::new();reader.read_line(&mut ack).unwrap();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"],1);
    for id in 0..300 {assert_eq!(store.acquire(&page(id),&target).unwrap().read().unwrap(),id.to_le_bytes());}
    assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),1,"not one job per version/wave");
    send(&mut channel,2,0,300..301,true);ack.clear();reader.read_line(&mut ack).unwrap();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"],2);
    assert_eq!(store.acquire(&page(300),&target).unwrap().read().unwrap(),300u64.to_le_bytes());
    // A PP announcement contains another stage's layer. This MM acknowledges
    // only its local registered component coverage, without a foreign transfer.
    let foreign=PageIdentity {component:"other-pp-layer".into(),..page(300)};
    let mut notice=serde_json::to_vec(&serde_json::json!({"version":3,"offset":0,"sources":[[]],"pages":[foreign.clone()],"complete":true})).unwrap();
    notice.push(b'\n');channel.write_all(&notice).unwrap();ack.clear();reader.read_line(&mut ack).unwrap();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"],3);
    assert!(store.acquire(&foreign,&target).is_err());
    drop(reader);drop(channel);
    let deadline=Instant::now()+Duration::from_secs(5);
    while scheduler.poll_request(owner,1).is_ok() {assert!(Instant::now()<deadline,"EOF must retire its genuine remote owner");std::thread::sleep(Duration::from_millis(5));}
    for id in 0..301 {assert!(store.snapshot(&page(id)).unwrap().iter().all(|row|row.readers==0));}
    // A speculative receiver must not retain source leases when every
    // destination slot is pinned and therefore cannot be reclaimed. The demand side must be able to retire the source
    // even while the preload connection remains open.
    let pinned=(0..301).map(|id|store.acquire(&page(id),&target).unwrap()).collect::<Vec<_>>();
    let blocked=transport.allocate_replicas(&target.location,8,19).unwrap();
    let waiting_owner=scheduler.open_owner().unwrap();
    let mut waiting_channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let waiting_receiver=listener.accept().unwrap().0;let cleanup=Arc::downgrade(&scheduler);
    scheduler.submit_preload_receiver(waiting_owner,1,1,vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
        metadata,materializer,waiting_receiver,1024,8<<20,Box::new(move||{if let Some(scheduler)=cleanup.upgrade() {scheduler.close_owner(waiting_owner).unwrap();}})).unwrap();
    send(&mut waiting_channel,1,0,301..302,true);
    let deadline=Instant::now()+Duration::from_secs(5);
    while scheduler.poll_request(waiting_owner,1).is_ok() {assert!(Instant::now()<deadline,"full destination must stop speculative preload");std::thread::sleep(Duration::from_millis(5));}
    assert!(store.acquire(&page(301),&target).is_err());
    block_on(store.evict(&page(301),&source)).unwrap();
    drop(waiting_channel);
    transport.free_replicas(&blocked).unwrap();drop(pinned);
}

#[test]
fn authenticated_source_intent_observes_real_prefix_receipts_and_cancels_only_itself() {
    source_intent_receipts(true);
}

#[test]
fn relaxed_subscription_handoff_copies_queued_sources_despite_cached_misses() {
    source_intent_receipts(false);
}

#[test]
fn authenticated_source_intent_observes_native_producer_receipts() {
    source_intent_receipts_mode(true);
}

fn read_preload_line(reader:&mut BufReader<TcpStream>,line:&mut String)->usize {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        match reader.read_line(line) {
            Ok(n)=>return n,
            Err(error) if matches!(error.kind(),std::io::ErrorKind::WouldBlock|std::io::ErrorKind::Interrupted)=>{
                assert!(Instant::now()<deadline,"preload socket did not become ready: {error}");
                std::thread::sleep(Duration::from_millis(2));
            },
            Err(error)=>panic!("preload socket read failed: {error}")}
    }
}

fn source_intent_receipts(_strict:bool) {source_intent_receipts_mode(false);}
#[test]
fn publisher_cancel_while_source_waits_for_ack_closes_original_flight() {
    source_intent_receipts_with_ack(true,true,false);
}

fn source_intent_receipts_mode(produced:bool) {source_intent_receipts_with_ack(produced,false,false);}
#[test]
fn grouped_publisher_cancel_while_waiting_for_ack_closes_original_flight() {
    source_intent_receipts_with_ack(true,true,true);
}

#[test]
fn subscription_dispatches_complete_native_group_including_empty_contribution() {
    source_intent_receipts_with_ack(true,false,true);
}

#[test]
fn queued_group_publisher_cancel_interrupts_another_publishers_unacknowledged_flight() {
    for empty in [false,true] {
        source_intent_receipts_with_queued_cancel(true,true,true,Some(empty));
    }
}

fn source_intent_receipts_with_ack(produced:bool,withhold_ack:bool,grouped:bool) {
    source_intent_receipts_with_queued_cancel(produced,withhold_ack,grouped,None);
}

fn source_intent_receipts_with_queued_cancel(produced:bool,withhold_ack:bool,grouped:bool,queued_empty:Option<bool>) {
    use omni_flow_data_flow_v2::{global_param::{request_refs::GlobalRequestRefs,transfers::PreloadTarget},
        service::remote::{RemoteServer,PreloadAdmission},types::DataFlowError};
    use std::sync::atomic::{AtomicU64,Ordering};
    let mut redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::with_domain(&redis.url,"preload-source","shared",4,Duration::from_secs(2)).unwrap());
    metadata.set_matching(omni_flow_data_flow_v2::global_param::metadata::redis::MatchingConfig {parameters:std::collections::HashMap::from([("kv".into(),omni_flow_data_flow_v2::global_param::metadata::redis::MatchPolicy {require_complete:false,remote_min_blocks:8,..Default::default()})]),..Default::default()}).unwrap();
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let source=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut target=source.clone();target.location.pool="target".into();
    for key in [&source,&target] {transport.register_location(key.location.clone(),if grouped {12}else{8},8).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
    use omni_flow_data_flow_v2::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
    store.register_component_layout("tp1".into(),"k".into(),LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["0".into()]],
        tensor:TensorSchema {page_size:8,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}).unwrap();block_on(metadata.configure(&page(1),vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap();
    block_on(metadata.heartbeat(&page(1),"local",1,60_000)).unwrap();
    for id in 0..3 {drop(block_on(store.initialize(&page(id),&source,&id.to_le_bytes())).unwrap());}
    let receiver_metadata=Arc::new(RedisMetadata::with_domain(&redis.url,"preload-source","shared",4,Duration::from_secs(2)).unwrap());
    receiver_metadata.set_matching(omni_flow_data_flow_v2::global_param::metadata::redis::MatchingConfig {parameters:std::collections::HashMap::from([("kv".into(),omni_flow_data_flow_v2::global_param::metadata::redis::MatchPolicy {require_complete:false,remote_min_blocks:8,..Default::default()})]),..Default::default()}).unwrap();
    block_on(receiver_metadata.configure(&page(1),vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap();
    assert!(block_on(receiver_metadata.query_ready_batch(&(0..3).map(page).collect::<Vec<_>>())).unwrap().iter().all(Vec::is_empty));
    let bind=TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let secret="OMNI_PRELOAD_SOURCE_SECRET";std::env::set_var(secret,"0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1<<20,bind,namespace:"preload-source".into(),token_env:secret.into(),
        allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None};
    block_on(metadata.heartbeat_mm(&bind.to_string(),1,60_000)).unwrap();
    let target_scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),limits()).unwrap());
    let source_scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),limits()).unwrap());
    let materializer=Arc::new(RemoteMaterializer::new(store.clone(),&config,1<<20).unwrap());
    let remote_owner=Arc::new(AtomicU64::new(0));
    let (held_sender,held_receiver)=std::sync::mpsc::channel();
    let handler={let scheduler=target_scheduler.clone();let metadata=receiver_metadata.clone();let target=target.clone();let remote_owner=remote_owner.clone();
        Arc::new(move |request:omni_flow_data_flow_v2::service::remote::PreloadRequest,channel:TcpStream,permit:Arc<omni_flow_data_flow_v2::service::remote::RemoteConnectionPermit>| -> omni_flow_data_flow_v2::service::remote::RemoteFuture<PreloadAdmission> {let scheduler=scheduler.clone();let metadata=metadata.clone();let target=target.clone();let remote_owner=remote_owner.clone();let materializer=materializer.clone();let held_sender=held_sender.clone();Box::pin(async move {
            let owner=scheduler.open_owner()?;remote_owner.store(owner.id,Ordering::Release);let cleanup=Arc::downgrade(&scheduler);
            if withhold_ack {
                held_sender.send((channel,permit)).unwrap();
                return Ok(PreloadAdmission {owner,request:1,operation:1});
            }
            let bindings=vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}];
            let close=Box::new(move||{let _=&permit;if let Some(scheduler)=cleanup.upgrade() {let _=scheduler.close_owner(owner);}});
            if grouped {
                let install=request.preload.install.expect("complete production group must install its assigned roster");
                assert_eq!(install.members.len(),1,"one original MM is one source command, not one per rank");
                scheduler.install_preload_batch_receiver(owner,1,1,bindings,metadata.clone(),materializer.clone(),install.members,
                    128,1<<20,close,Some(request.preload.session.clone()),Duration::from_secs(300),Some(request.preload.target.clone()))?;
                scheduler.attach_preload_batch_source_owned(owner,1,1,&install.member,channel,
                    Some(&request.preload.session),Some(&request.preload.target),Box::new(||{}))?;
            } else {
                assert!(request.preload.install.is_none());
                scheduler.submit_preload_receiver(owner,1,1,bindings,metadata.clone(),materializer.clone(),channel,128,1<<20,close)?;
            }
            Ok(PreloadAdmission {owner,request:1,operation:1})
        })})};
    let mut server=RemoteServer::start_with_handlers(config.clone(),bind.to_string(),1,Arc::new(|_,_|Box::pin(async {Err(DataFlowError::Invalid("not a data-export fixture".into()))})),Some(handler),None).unwrap();
    let owner=source_scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,128,store.clone()).unwrap());source_scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let selector=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"decode".into(),endpoint:bind.to_string(),parameters:vec!["kv".into()],revision:"v1".into()};
    let mut source_config=config;source_config.max_connections=1;
    source_scheduler.submit_preload_source(owner,1,1,"session".into(),selector.clone(),metadata.clone(),source_config.clone()).unwrap();
    assert!(matches!(source_scheduler.submit_preload_source(owner,1,8,"session".into(),selector,metadata.clone(),source_config),Err(DataFlowError::Capacity(_))),"source budget counts original live intents atomically");
    let mut children=vec![(2,"session".into())];
    if queued_empty.is_some() {children.push((3,"session".into()));}
    source_scheduler.begin_request_children(owner,1,&children).unwrap();
    if produced {
        source_scheduler.submit_allocation_request(owner,2,vec![(10,omni_flow_data_flow_v2::global_param::replicas::AllocationPlan {
            target:source.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:if grouped {6}else{3}, cow_copy_bytes: Vec::new()})],refs.clone()).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        while !source_scheduler.poll_request(owner,2).unwrap().iter().any(|r|matches!(r.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::Prepared {..})) {
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
    }
    for id in 0..3 {
        if produced {
            use omni_flow_data_flow_v2::global_param::{request_refs::{RankComponent,RankSelection},transfers::ProducerPlan};
            let participant=RankComponent {rank:0,component:0};
            source_scheduler.submit_native_producer(owner,2,2+id,ProducerPlan {allocation_operation:10,
                ranks:vec![RankSelection {participant,branch:0,indices:vec![id as usize]}],pages:vec![]},refs.clone()).unwrap();
            let mut empty_grant=if grouped {
                source_scheduler.submit_native_producer(owner,2,20+id,ProducerPlan {allocation_operation:10,
                    ranks:vec![RankSelection {participant,branch:0,indices:vec![id as usize+3]}],pages:vec![]},refs.clone()).unwrap();
                source_scheduler.collect_native_producers(owner,2,30+id,10,vec![2+id,20+id]).unwrap();
                let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
                let descriptor=source_scheduler.export_native_host(owner,2,20+id,participant,server).unwrap();
                Some(unsafe {omni_flow_data_flow_v2::memory::ImportedHostWrite::open(descriptor,client)}.unwrap())
            } else {None};
            let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
            let descriptor=source_scheduler.export_native_host(owner,2,2+id,participant,server).unwrap();
            let mut grant=unsafe {omni_flow_data_flow_v2::memory::ImportedHostWrite::open(descriptor,client)}.unwrap();
            unsafe {
                for view in grant.views().unwrap() {std::ptr::copy_nonoverlapping(id.to_le_bytes().as_ptr(),view.address as *mut u8,8);}
                grant.close().unwrap();
            }
            if grouped && id==1 {source_scheduler.seal_native_producer_subset(owner,2,2+id,vec![],vec![]).unwrap();}
            else {source_scheduler.seal_native_producer(owner,2,2+id,vec![page(id)]).unwrap();}
            if let Some(grant)=empty_grant.as_mut() {
                let deadline=Instant::now()+Duration::from_secs(5);
                while !source_scheduler.poll_request(owner,2).unwrap().iter().any(|report|
                    report.operation==2+id && matches!(report.status,omni_flow_data_flow_v2::global_param::transfers::TransferStatus::NativeProduced {..})) {
                    assert!(Instant::now()<deadline,"first producer did not finish");
                    std::thread::sleep(Duration::from_millis(5));
                }
                // Several source scheduling turns must not dispatch the first
                // ready member while the declared empty contributor is pending.
                std::thread::sleep(Duration::from_millis(75));
                assert!(store.acquire(&page(id),&target).is_err(),"group member escaped before complete roster");
                source_scheduler.seal_native_producer_subset(owner,2,20+id,vec![],vec![]).unwrap();
                unsafe {grant.close().unwrap();}
            }
        } else {
            source_scheduler.submit_prefix_match(owner,2,2+id,vec![vec![(page(id),source.clone())]],refs.clone(),metadata.clone(),None).unwrap();
        }
        if withhold_ack {
            let (channel,permit)=held_receiver.recv_timeout(Duration::from_secs(5)).unwrap();
            channel.set_nonblocking(true).unwrap();
            let mut reader=BufReader::new(channel);let mut frame=String::new();
            assert!(read_preload_line(&mut reader,&mut frame)>0);
            let frame:serde_json::Value=serde_json::from_str(&frame).unwrap();
            assert_eq!(frame["complete"],true);assert_eq!(frame["pages"].as_array().unwrap().len(),1);
            assert!(!frame["sources"][0].as_array().unwrap().is_empty(),"send original proof before cancelling publisher");
            if let Some(empty)=queued_empty {
                use omni_flow_data_flow_v2::global_param::{request_refs::{RankComponent,RankSelection},transfers::{ProducerPlan,TransferStatus}};
                source_scheduler.submit_allocation_request(owner,3,vec![(40,omni_flow_data_flow_v2::global_param::replicas::AllocationPlan {
                    target:source.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()})],refs.clone()).unwrap();
                let deadline=Instant::now()+Duration::from_secs(5);
                while !source_scheduler.poll_request(owner,3).unwrap().iter().any(|r|matches!(r.status,TransferStatus::Prepared {..})) {
                    assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(2));
                }
                let participant=RankComponent {rank:0,component:0};
                source_scheduler.submit_native_producer(owner,3,41,ProducerPlan {allocation_operation:40,
                    ranks:vec![RankSelection {participant,branch:0,indices:vec![0]}],pages:vec![]},refs.clone()).unwrap();
                source_scheduler.collect_native_producers(owner,3,42,40,vec![41]).unwrap();
                let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
                let descriptor=source_scheduler.export_native_host(owner,3,41,participant,server).unwrap();
                let mut grant=unsafe {omni_flow_data_flow_v2::memory::ImportedHostWrite::open(descriptor,client)}.unwrap();
                unsafe {grant.close().unwrap();}
                if empty {source_scheduler.seal_native_producer_subset(owner,3,41,vec![],vec![]).unwrap();}
                else {source_scheduler.seal_native_producer(owner,3,41,vec![page(9)]).unwrap();}
                while !source_scheduler.poll_request(owner,3).unwrap().iter().any(|r|matches!(r.status,TransferStatus::NativeProducerGroup {..})) {
                    assert!(Instant::now()<deadline,"queued publication did not complete");std::thread::sleep(Duration::from_millis(2));
                }
                // The first flight still has no ACK. This independent publisher
                // must be checked while its complete (possibly empty) batch waits.
                std::thread::sleep(Duration::from_millis(75));
                source_scheduler.cancel_request(owner,3).unwrap();
                assert!(source_scheduler.poll_request(owner,2).unwrap().iter().all(|r|
                    !matches!(r.status,TransferStatus::Cancelled|TransferStatus::CancelRequested)));
            } else {source_scheduler.cancel_request(owner,2).unwrap();}
            let mut after=String::new();
            assert_eq!(read_preload_line(&mut reader,&mut after),0,"cancelled publisher must close a flight awaiting ACK");
            assert!(after.is_empty(),"no partial frame may follow publisher cancellation");
            let deadline=Instant::now()+Duration::from_secs(5);
            loop {
                let reports=serde_json::to_value(source_scheduler.poll_request(owner,1).unwrap()).unwrap();
                if reports[0]["status"]["state"]=="failed" {break;}
                assert!(Instant::now()<deadline,"subscription did not record publisher failure: {reports}");
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(store.acquire(&page(id),&target).is_err(),"no ACK or target materialization was fabricated");
            if let Some(empty)=queued_empty {
                source_scheduler.release_request(owner,3).unwrap();
                if !empty {
                    block_on(store.evict(&page(9),&source)).unwrap();
                    assert!(store.acquire(&page(9),&source).is_err(),"queued proof must not pin the retired publisher");
                }
            }
            // Publisher cancellation must not cancel the subscriber's parent scope.
            source_scheduler.submit_prefix_match(owner,1,9,vec![vec![(page(id),source.clone())]],refs.clone(),metadata.clone(),None).unwrap();
            source_scheduler.close_owner(owner).unwrap();
            target_scheduler.close_owner(omni_flow_data_flow_v2::lifecycle::OwnerToken {epoch:1,id:remote_owner.load(Ordering::Acquire)}).unwrap();
            drop(reader);drop(permit);block_on(server.shutdown()).unwrap();return;
        }
        // The middle complete batch is entirely empty. The third batch can
        // arrive only after its own one-shot receiver has ACKed and retired.
        if grouped && id==1 {continue;}
        let deadline=Instant::now()+Duration::from_secs(5);
        while store.acquire(&page(id),&target).is_err() {assert!(Instant::now()<deadline,"source receipt must dispatch real prefetch id={id}: {:?}",serde_json::to_value(source_scheduler.poll_request(owner,1).unwrap()).unwrap());std::thread::sleep(Duration::from_millis(5));}
        assert_eq!(store.acquire(&page(id),&target).unwrap().read().unwrap(),id.to_le_bytes());
        if id==0 {
            // No directory flush is needed for an authenticated subscription.
            // The receiver cached a miss before the notification. Shut Redis
            // down after connection admission; later waves must still copy and
            // ACK the exact local physical generations.
            assert!(block_on(receiver_metadata.query_ready_batch(&(0..3).map(page).collect::<Vec<_>>())).unwrap().iter().all(Vec::is_empty));
            redis.stop();
            std::thread::sleep(Duration::from_millis(350)); // cross a sequence recovery poll
        }
    }
    if grouped {assert!(store.acquire(&page(1),&target).is_err(),"empty batch must not invent a page");}
    assert_eq!(source_scheduler.poll_request(owner,1).unwrap().len(),1,"subscription remains in its original request");
    assert_eq!(source_scheduler.poll_request(owner,2).unwrap().len(),if grouped {10}else if produced {4}else{3},"publication receipts remain with the producer");
    source_scheduler.cancel_preload(owner,1,1).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    let target_owner=omni_flow_data_flow_v2::lifecycle::OwnerToken {epoch:1,id:remote_owner.load(Ordering::Acquire)};
    while target_scheduler.poll_request(target_owner,1).is_ok() {assert!(Instant::now()<deadline,"source intent cancellation must close target owner");std::thread::sleep(Duration::from_millis(5));}
    // The caller's canonical request is still valid after intent cancellation.
    source_scheduler.submit_prefix_match(owner,1,9,vec![vec![(page(0),source)]],refs,metadata,None).unwrap();
    source_scheduler.release_request(owner,1).unwrap();block_on(server.shutdown()).unwrap();
}

#[test]
fn direct_preload_rejects_stale_generation_even_when_cache_matching_optional() {
    for require_complete in [false,true] {
    use omni_flow_data_flow_v2::global_param::metadata::redis::{MatchingConfig,MatchPolicy,PublishedReplica};
    let metadata=Arc::new(RedisMetadata::with_domain("redis://127.0.0.1:1/","direct-preload","shared",1,Duration::from_millis(50)).unwrap());
    metadata.set_matching(MatchingConfig {parameters:std::collections::HashMap::from([
        ("kv".into(),MatchPolicy {require_complete,remote_min_blocks:0,..Default::default()})]),..Default::default()}).unwrap();
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let source=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut target=source.clone();target.location.pool="target".into();
    for key in [&source,&target] {transport.register_location(key.location.clone(),2,8).unwrap();}
    let store=Arc::new(ReplicaStore::new(transport));
    let lease=block_on(store.initialize(&page(7),&source,&7u64.to_le_bytes())).unwrap();
    let mut descriptor=PublishedReplica::from_allocation(&source,lease.allocation()).unwrap();
    descriptor.generation=(lease.allocation().generation+1).to_string();drop(lease);
    let secret="OMNI_PRELOAD_STALE_SECRET";std::env::set_var(secret,"0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1<<20,bind:"127.0.0.1:1".parse().unwrap(),namespace:"direct-preload".into(),token_env:secret.into(),
        allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:4,handshake_ms:1000,staging_pool:None};
    let materializer=Arc::new(RemoteMaterializer::new(store.clone(),&config,1<<20).unwrap());
    let scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),limits()).unwrap());let owner=scheduler.open_owner().unwrap();
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let receiver=listener.accept().unwrap().0;
    scheduler.submit_preload_receiver(owner,1,1,vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
        metadata,materializer,receiver,8,1<<20,Box::new(||{})).unwrap();
    let mut notice=serde_json::to_vec(&serde_json::json!({"version":1,"offset":0,"pages":[page(7)],"sources":[[descriptor]],"complete":true})).unwrap();
    notice.push(b'\n');channel.write_all(&notice).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let reports=serde_json::to_value(scheduler.poll_request(owner,1).unwrap()).unwrap();
        if reports.to_string().contains("differs from leased descriptor") {break;}
        assert!(Instant::now()<deadline,"stale physical generation must fail: {reports}");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(store.acquire(&page(7),&target).is_err());
    assert!(store.snapshot(&page(7)).unwrap().iter().all(|row|row.readers==0));
    scheduler.release_request(owner,1).unwrap();
    }
}

#[test]
fn incomplete_or_silent_preload_expires_and_releases_connection_without_io() {
    use std::sync::atomic::{AtomicUsize,Ordering};
    use omni_flow_data_flow_v2::global_param::transfers::TransferStatus;
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-timeout",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let target=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"target".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    transport.register_location(target.location.clone(),2,8).unwrap();
    let store=Arc::new(ReplicaStore::new(transport.clone()));
    let materializer=Arc::new(RemoteMaterializer::local(store.clone(),1<<20).unwrap());
    let scheduler=PhysicalTransfers::new(1,store.clone(),limits()).unwrap();
    for mode in 0..4 {
        let owner=scheduler.open_owner().unwrap();
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let receiver=listener.accept().unwrap().0;
        let closed=Arc::new(AtomicUsize::new(0));let observed=closed.clone();
        scheduler.submit_preload_receiver_session_timeout(owner,1,1,
            vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
            metadata.clone(),materializer.clone(),receiver,8,1<<20,
            Box::new(move||{observed.fetch_add(1,Ordering::SeqCst);}),Some("session".into()),Duration::from_millis(300)).unwrap();
        if mode==1 {
            let mut frame=serde_json::to_vec(&serde_json::json!({"version":1,"offset":0,"pages":[page(7)],"sources":[[]],"complete":false})).unwrap();
            frame.push(b'\n');channel.write_all(&frame).unwrap();
        } else if mode>=2 {
            // Completing one version disarms its deadline. Raw bytes of the
            // next frame must rearm it, even before a JSON frame is complete.
            let mut frame=serde_json::to_vec(&serde_json::json!({"version":1,"offset":0,"pages":[],"sources":[],"complete":true})).unwrap();
            frame.push(b'\n');
            if mode==3 {frame.push(b'{');}
            channel.write_all(&frame).unwrap();
            channel.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut ack=String::new();BufReader::new(channel.try_clone().unwrap()).read_line(&mut ack).unwrap();
            assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["state"],"ready");
            if mode==2 {
                // An idle, fully collected stream must survive beyond timeout.
                std::thread::sleep(Duration::from_millis(400));
                assert_eq!(closed.load(Ordering::SeqCst),0);
                channel.write_all(b"{").unwrap();
            }
        }
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=scheduler.poll_request(owner,1).unwrap();
            if reports.iter().any(|report|matches!(&report.status,TransferStatus::Failed {error,quarantined:false} if error.contains("preload command collection timed out"))) {break;}
            assert!(Instant::now()<deadline,"incomplete collection must terminate: {}",serde_json::to_string(&reports).unwrap());
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(closed.load(Ordering::SeqCst),1);
        assert_eq!(transport.pool_usage(&target.location).unwrap().available,2);
        assert!(store.acquire(&page(7),&target).is_err());
        scheduler.release_request(owner,1).unwrap();scheduler.close_owner(owner).unwrap();
    }
}

#[test]
fn collecting_next_command_timeout_cancels_but_drains_existing_io() {held_preload_io(false,false,false);}

#[test]
fn explicit_preload_cancel_waits_for_original_physical_io() {held_preload_io(true,false,false);}

#[test]
fn native_prefix_demand_waits_for_original_preload_io_fence() {held_preload_io(true,true,false);}

#[test]
fn unknown_preload_completion_keeps_original_io_and_source_subscription() {held_preload_io(true,false,true);}

fn held_preload_io(explicit:bool,takeover:bool,unknown:bool) {
    use std::{sync::atomic::{AtomicBool,Ordering},task::Poll};
    use omni_flow_data_flow_v2::{lifecycle::RequestScope,memory::ReadOutcome,
        global_param::transfers::{MaterializerFuture,SequenceMaterializer,SequenceMaterialization,SequencePageTarget,TransferStatus}};
    #[derive(Default)]
    struct Fence {started:AtomicBool,cancelled:AtomicBool,done:AtomicBool,dropped:AtomicBool}
    struct HeldIo(Arc<Fence>,bool,Option<omni_flow_data_flow_v2::global_param::replicas::ReplicaLease>);
    impl Drop for HeldIo {fn drop(&mut self) {self.0.dropped.store(true,Ordering::SeqCst);}}
    impl SequenceMaterialization for HeldIo {
        fn poll(&mut self)->Poll<ReadOutcome> {
            if self.0.done.load(Ordering::SeqCst) {Poll::Ready(if self.1 {ReadOutcome::Unknown("unconfirmed preload DMA".into())} else {ReadOutcome::Cancelled})} else {Poll::Pending}
        }
        fn cancel(&mut self) {self.0.cancelled.store(true,Ordering::SeqCst);}
        fn finish(&mut self)->MaterializerFuture<'_,()> {panic!("cancelled speculative IO must never publish")}
    }
    struct HeldMaterializer(Arc<Fence>,bool,Arc<ReplicaStore>,ReplicaKey);
    impl SequenceMaterializer for HeldMaterializer {
        fn begin(&self,_scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
            Box::pin(async move {
                let source_lease = pages.first().and_then(|p| self.2.acquire(&p.page, &self.3).ok());
                self.0.started.store(true,Ordering::SeqCst);
                Ok(Box::new(HeldIo(self.0.clone(),self.1,source_lease)) as Box<dyn SequenceMaterialization>)
            })
        }
    }
    let wait=|check:&dyn Fn()->bool| {
        let deadline=Instant::now()+Duration::from_secs(5);
        while !check() {assert!(Instant::now()<deadline,"native fence deadline");std::thread::sleep(Duration::from_millis(5));}
    };
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-drain-timeout",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let source=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut target=source.clone();target.location.pool="target".into();
    for key in [&source,&target] {transport.register_location(key.location.clone(),2,8).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));block_on(metadata.configure(&page(7),vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap();
    block_on(metadata.heartbeat(&page(7),"local",1,60_000)).unwrap();
    drop(block_on(store.initialize(&page(7),&source,&7u64.to_le_bytes())).unwrap());
    let mut config=limits();if takeover {config.workers=1;}
    let scheduler=PhysicalTransfers::new(1,store.clone(),config).unwrap();let owner=scheduler.open_owner().unwrap();
    let fence=Arc::new(Fence::default());
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let receiver=listener.accept().unwrap().0;
    if takeover {
        use omni_flow_data_flow_v2::global_param::transfers::{PreloadSourceAssignment,PreloadSourceMember};
        scheduler.submit_preload_batch_receiver(owner,1,1,
            vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
            metadata.clone(),Arc::new(HeldMaterializer(fence.clone(),unknown,store.clone(),source.clone())),
            vec![(PreloadSourceAssignment {source:PreloadSourceMember {participant:"source".into(),provider:"local".into(),epoch:1},pages:vec![page(7)]},receiver)],
            8,1<<20,Box::new(||{}),Some("session".into()),Duration::from_secs(300)).unwrap();
    } else {
    scheduler.submit_preload_receiver_session_timeout(owner,1,1,
        vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
        metadata.clone(),Arc::new(HeldMaterializer(fence.clone(),unknown,store.clone(),source.clone())),receiver,8,1<<20,Box::new(||{}),Some("session".into()),Duration::from_millis(200)).unwrap();
    }
    let send=|channel:&mut TcpStream,version,complete| {
        let rows=if takeover {vec![omni_flow_data_flow_v2::global_param::metadata::redis::PublishedReplica::from_allocation(&source,store.acquire(&page(7),&source).unwrap().allocation()).unwrap()]} else {vec![]};
        let mut frame=serde_json::to_vec(&serde_json::json!({"version":version,"offset":0,"pages":[page(7)],"sources":[rows],"complete":complete})).unwrap();
        frame.push(b'\n');channel.write_all(&frame).unwrap();
    };
    send(&mut channel,1,true);wait(&||fence.started.load(Ordering::SeqCst));
    let demand=if takeover {
        use omni_flow_data_flow_v2::global_param::request_refs::GlobalRequestRefs;
        // Even a ready local replica cannot bypass a conflicting original IO fence.
        drop(block_on(store.copy(&page(7),&source,&target)).unwrap());
        let demand=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
        scheduler.bind_global_references(demand,refs.clone()).unwrap();
        scheduler.submit_prefix_match(demand,1,1,vec![vec![(page(7),target.clone())]],refs,metadata,None).unwrap();
        Some(demand)
    } else {
        if explicit {scheduler.cancel_preload(owner,1,1).unwrap();} else {send(&mut channel,2,false);}
        None
    };
    wait(&||fence.cancelled.load(Ordering::SeqCst));
    assert!(!fence.dropped.load(Ordering::SeqCst),"timeout cannot release a pending physical IO object");
    let reports=scheduler.poll_request(owner,1).unwrap();
    assert!(!reports.iter().any(|r|matches!(r.status,TransferStatus::Cancelled|TransferStatus::Failed {..})),"timeout signal is not terminal: {}",serde_json::to_string(&reports).unwrap());
    if let Some(demand)=demand {
        assert!(!scheduler.poll_request(demand,1).unwrap().iter().any(|report|matches!(report.status,TransferStatus::PrefixMatched {..})),
            "demand cannot expose a cache hit before original speculative IO drains");
    }
    fence.done.store(true,Ordering::SeqCst);
    if unknown {
        wait(&||scheduler.poll_request(owner,1).unwrap().iter().any(|r|matches!(r.status,TransferStatus::Failed {quarantined:true,..})));
        assert!(!fence.dropped.load(Ordering::SeqCst),"unknown IO stays owned by the original job");
        assert!(block_on(store.evict(&page(7),&source)).is_err(),"source subscription survives unknown completion");
        scheduler.cancel_request(owner,1).unwrap();
        assert!(!fence.dropped.load(Ordering::SeqCst),"cancellation is not physical completion");
        assert!(store.acquire(&page(7),&target).is_err(),"unknown copy must not become readable");
        return;
    }
    wait(&||scheduler.poll_request(owner,1).unwrap().iter().any(|r|matches!(r.status,TransferStatus::Cancelled|TransferStatus::Failed {quarantined:false,..})));
    scheduler.release_request(owner,1).unwrap();scheduler.close_owner(owner).unwrap();
    wait(&||fence.dropped.load(Ordering::SeqCst));
    if let Some(demand)=demand {
        wait(&||scheduler.poll_request(demand,1).unwrap().iter().any(|report|matches!(report.status,TransferStatus::PrefixMatched {..})));
        assert_eq!(store.acquire(&page(7),&target).unwrap().read().unwrap(),7u64.to_le_bytes());
        scheduler.cancel_request(demand,1).unwrap();scheduler.release_request(demand,1).unwrap();scheduler.close_owner(demand).unwrap();
    } else {
        assert!(store.acquire(&page(7),&target).is_err());
        assert_eq!(transport.pool_usage(&target.location).unwrap().available,2);
    }
    block_on(store.evict(&page(7),&source)).unwrap();
}

#[test]
fn optional_preload_copy_rejection_and_finish_failure_never_ack_ready_or_retry() {
    use std::{sync::atomic::{AtomicUsize,Ordering},task::Poll};
    use omni_flow_data_flow_v2::{DataFlowError,lifecycle::RequestScope,memory::ReadOutcome,
        global_param::{metadata::redis::{MatchingConfig,MatchPolicy,PublishedReplica},
            transfers::{MaterializerFuture,SequenceMaterializer,SequenceMaterialization,SequencePageTarget,TransferStatus}}};
    struct FailedFinish;
    impl SequenceMaterialization for FailedFinish {
        fn poll(&mut self)->Poll<ReadOutcome> {Poll::Ready(ReadOutcome::Complete)}
        fn cancel(&mut self) {}
        fn finish(&mut self)->MaterializerFuture<'_,()> {
            Box::pin(async {Err(DataFlowError::Transfer("injected preload finish failure".into()))})
        }
    }
    struct Failing {reject:bool,calls:AtomicUsize}
    impl SequenceMaterializer for Failing {
        fn begin(&self,_scope:Arc<RequestScope>,_pages:Vec<SequencePageTarget>)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
            self.calls.fetch_add(1,Ordering::SeqCst);
            Box::pin(async move {
                if self.reject {Err(DataFlowError::RemoteBusy("injected preload source rejection".into()))}
                else {Ok(Box::new(FailedFinish) as Box<dyn SequenceMaterialization>)}
            })
        }
    }
    for reject in [true,false] {
        let metadata=Arc::new(RedisMetadata::with_domain("redis://127.0.0.1:1/","preload-copy-failure","shared",1,Duration::from_millis(50)).unwrap());
        metadata.set_matching(MatchingConfig {parameters:std::collections::HashMap::from([
            ("kv".into(),MatchPolicy {require_complete:false,remote_min_blocks:0,..Default::default()})]),..Default::default()}).unwrap();
        let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
        let source=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut target=source.clone();target.location.pool="target".into();
        for key in [&source,&target] {transport.register_location(key.location.clone(),2,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport));
        let lease=block_on(store.initialize(&page(7),&source,&7u64.to_le_bytes())).unwrap();
        let descriptor=PublishedReplica::from_allocation(&source,lease.allocation()).unwrap();drop(lease);
        let scheduler=PhysicalTransfers::new(1,store.clone(),limits()).unwrap();let owner=scheduler.open_owner().unwrap();
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        channel.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let receiver=listener.accept().unwrap().0;
        let materializer=Arc::new(Failing {reject,calls:AtomicUsize::new(0)});
        scheduler.submit_preload_receiver(owner,1,1,vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
            metadata.clone(),materializer.clone(),receiver,8,1<<20,Box::new(||{})).unwrap();
        let mut notice=serde_json::to_vec(&serde_json::json!({"version":1,"offset":0,"pages":[page(7)],"sources":[[descriptor]],"complete":true})).unwrap();
        notice.push(b'\n');channel.write_all(&notice).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=scheduler.poll_request(owner,1).unwrap();
            if reports.iter().any(|r|matches!(&r.status,TransferStatus::Failed {error,quarantined:false} if error.contains("injected preload"))) {break;}
            assert!(Instant::now()<deadline,"selected copy failure must terminate optional preload: {}",serde_json::to_string(&reports).unwrap());
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut ack=String::new();assert_eq!(BufReader::new(channel).read_line(&mut ack).unwrap(),0,"failed batch cannot send ready");
        assert_eq!(materializer.calls.load(Ordering::SeqCst),1,"source failure cannot retry a consumed export");
        assert!(store.acquire(&page(7),&target).is_err());
        assert!(store.snapshot(&page(7)).unwrap().iter().all(|r|r.readers==0));
        scheduler.release_request(owner,1).unwrap();scheduler.close_owner(owner).unwrap();
        // A different original owner must still be able to materialize these
        // same source bytes after the failed intent is physically retired.
        let next_owner=scheduler.open_owner().unwrap();
        let mut next_channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        next_channel.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let next_receiver=listener.accept().unwrap().0;
        scheduler.submit_preload_receiver(next_owner,1,1,
            vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
            metadata,Arc::new(RemoteMaterializer::local(store.clone(),1<<20).unwrap()),next_receiver,8,1<<20,Box::new(||{})).unwrap();
        next_channel.write_all(&notice).unwrap();
        let mut next_reader=BufReader::new(next_channel);let mut ready=String::new();
        assert!(next_reader.read_line(&mut ready).unwrap()>0);
        assert_eq!(serde_json::from_str::<serde_json::Value>(&ready).unwrap()["state"],"ready");
        assert_eq!(store.acquire(&page(7),&target).unwrap().read().unwrap(),7u64.to_le_bytes());
        drop(next_reader);
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=scheduler.poll_request(next_owner,1).unwrap();
            if reports.iter().any(|r|matches!(r.status,TransferStatus::Cancelled|TransferStatus::Failed {quarantined:false,..})) {break;}
            assert!(Instant::now()<deadline,"replacement preload must drain after EOF");
            std::thread::sleep(Duration::from_millis(5));
        }
        scheduler.release_request(next_owner,1).unwrap();scheduler.close_owner(next_owner).unwrap();
    }
}

#[test]
fn assigned_batch_waits_all_commands_and_aborts_missing_closed_or_cancelled_members() {
    assigned_batch_cases(false);
}

#[test]
fn installed_batch_admits_only_declared_live_members_and_rejects_late_connections() {
    assigned_batch_cases(true);
}

fn assigned_batch_cases(installed:bool) {
    use std::sync::atomic::{AtomicUsize,Ordering};
    use omni_flow_data_flow_v2::{lifecycle::RequestScope,global_param::transfers::{PreloadSourceMember,PreloadSourceAssignment,
        MaterializerFuture,SequenceMaterializer,SequenceMaterialization,SequencePageTarget,TransferStatus}};
    struct Counted {inner:Arc<RemoteMaterializer>,begins:Arc<AtomicUsize>}
    impl SequenceMaterializer for Counted {
        fn begin(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
            self.begins.fetch_add(1,Ordering::SeqCst);self.inner.begin(scope,pages)
        }
    }
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-assigned",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let source=ReplicaKey {layout:"tp1".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut target=source.clone();target.location.pool="target".into();
    for key in [&source,&target] {transport.register_location(key.location.clone(),24,8).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
    use omni_flow_data_flow_v2::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
    for component in ["k","v"] {store.register_component_layout("tp1".into(),component.into(),LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["0".into()]],
        tensor:TensorSchema {page_size:8,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}).unwrap();}block_on(metadata.configure(&page(1),vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap();
    block_on(metadata.heartbeat(&page(1),"local",1,60_000)).unwrap();
    let scheduler=PhysicalTransfers::new(1,store.clone(),limits()).unwrap();
    for mode in 0..12u64 {
        let ids=[mode*2+1,mode*2+2];
        // Independent fields have independent content IDs; registration does
        // not imply that every component exists at every page ID.
        let page=|id| {let mut value=page(id);if mode==7 && id==ids[1] {value.component="v".into();}value};
        let mut descriptors=std::collections::BTreeMap::new();
        for id in ids {
            let lease=block_on(store.initialize(&page(id),&source,&id.to_le_bytes())).unwrap();
            descriptors.insert(id,omni_flow_data_flow_v2::global_param::metadata::redis::PublishedReplica::from_allocation(&source,lease.allocation()).unwrap());
        }
        let owner=scheduler.open_owner().unwrap();let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peers=Vec::new();let mut assigned=Vec::new();
        for member in 0..2 {
            let peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            assigned.push((PreloadSourceAssignment {source:PreloadSourceMember {participant:format!("part-{member}"),provider:"local".into(),epoch:1},pages:if mode==8 && member==1 {vec![page(ids[member]),page(2000)]} else {vec![page(ids[if mode==11 {0} else {member}])]}},listener.accept().unwrap().0));peers.push(peer);
        }
        let begins=Arc::new(AtomicUsize::new(0));let closed=Arc::new(AtomicUsize::new(0));let on_close=closed.clone();
        let mut bindings=vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}];
        if mode==7 {bindings.push(PreloadBinding {component:"v".into(),..bindings[0].clone()});}
        let materializer=Arc::new(Counted {inner:Arc::new(RemoteMaterializer::local(store.clone(),1<<20).unwrap()),begins:begins.clone()});
        let mut late=None;
        if installed {
            let members=assigned.iter().map(|(member,_)|member.clone()).collect::<Vec<_>>();
            scheduler.install_preload_batch_receiver(owner,1,1,bindings.clone(),metadata.clone(),materializer.clone(),members.clone(),
                16,1<<20,Box::new(move||{on_close.fetch_add(1,Ordering::SeqCst);}),None,Duration::from_millis(300),None).unwrap();
            // The operation digest must prevent changing the installed roster.
            let mut changed=members.clone();changed[1].source.epoch+=1;
            assert!(scheduler.install_preload_batch_receiver(owner,1,1,bindings.clone(),metadata.clone(),materializer.clone(),changed,
                16,1<<20,Box::new(||{}),None,Duration::from_millis(300),None).is_err());
            let mut changed=members;changed[1].pages.push(page(3000));
            assert!(scheduler.install_preload_batch_receiver(owner,1,1,bindings,metadata.clone(),materializer,changed,
                16,1<<20,Box::new(||{}),None,Duration::from_millis(300),None).is_err(),"allocation pages are immutable even before sources connect");
            late=assigned.pop();let (member,channel)=assigned.pop().unwrap();
            scheduler.attach_preload_batch_source(owner,1,1,&member.source,channel).unwrap();
        } else {
            scheduler.submit_preload_batch_receiver(owner,1,1,bindings,metadata.clone(),materializer,assigned,
                16,1<<20,Box::new(move||{on_close.fetch_add(1,Ordering::SeqCst);}),None,Duration::from_millis(300)).unwrap();
        }
        if mode==6 {descriptors.get_mut(&ids[1]).unwrap().provider="unassigned-provider".into();}
        let send=|peer:&mut TcpStream,id|writeln!(peer,"{}",serde_json::json!({"version":1,"offset":0,"pages":[page(id)],"sources":[descriptors.get(&id).into_iter().collect::<Vec<_>>()],"complete":true})).unwrap();
        send(&mut peers[0],ids[0]);std::thread::sleep(Duration::from_millis(60));
        assert_eq!(begins.load(Ordering::SeqCst),0,"a complete first member cannot start IO");
        assert!(store.acquire(&page(ids[0]),&target).is_err());
        if installed && mode!=1 && mode!=3 {
            let (member,channel)=late.take().unwrap();scheduler.attach_preload_batch_source(owner,1,1,&member.source,channel).unwrap();
        }
        match mode {
            0|7|11=>{
                // Distinct allocation members may declare the same page.
                // Their full command roster is still required before one copy.
                send(&mut peers[1],ids[if mode==11 {0} else {1}]);
                for peer in &peers {let mut ack=String::new();BufReader::new(peer.try_clone().unwrap()).read_line(&mut ack).unwrap();
                    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["state"],"ready");}
                assert_eq!(begins.load(Ordering::SeqCst),1,"one whole materialization for the collected commands");
                for id in if mode==11 {&ids[..1]} else {&ids[..]} {assert_eq!(store.acquire(&page(*id),&target).unwrap().read().unwrap(),id.to_le_bytes());}
                if mode==11 {assert!(store.acquire(&page(ids[1]),&target).is_err(),"undeclared page must not be copied");}
                assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),1);
                scheduler.cancel_preload(owner,1,1).unwrap();
            },
            1=>{}, // The absent member must expire the whole original job.
            2=>{peers.pop();},
            3=>scheduler.cancel_preload(owner,1,1).unwrap(),
            4=>{ // One allocated command has no discoverable source: no optional skip/ready.
                send(&mut peers[1],1000);
            },
            5=>{ // A second partial command cannot hide behind a completed member.
                peers[0].write_all(b"{").unwrap();send(&mut peers[1],ids[1]);
            },
            6|8=>send(&mut peers[1],ids[1]),
            9=>send(&mut peers[1],ids[0]), // A valid page from the wrong allocation projection.
            10=>{
                let mut unexpected=page(ids[1]);unexpected.component="v".into();
                writeln!(&mut peers[1],"{}",serde_json::json!({"version":1,"offset":0,"pages":[unexpected],
                    "sources":[[descriptors[&ids[1]].clone()]],"complete":true})).unwrap();
            }, // Reject a descriptor outside the installed source identity.
            _=>unreachable!()}
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=scheduler.poll_request(owner,1).unwrap();
            if reports.iter().all(|row|matches!(row.status,TransferStatus::Cancelled|TransferStatus::Failed {quarantined:false,..})) {break;}
            assert!(Instant::now()<deadline,"assigned batch must drain: {}",serde_json::to_string(&reports).unwrap());
            std::thread::sleep(Duration::from_millis(5));
        }
        if mode!=0 && mode!=7 && mode!=11 {assert_eq!(begins.load(Ordering::SeqCst),0);for id in ids {assert!(store.acquire(&page(id),&target).is_err());}}
        assert_eq!(closed.load(Ordering::SeqCst),1);
        for id in ids {assert!(store.snapshot(&page(id)).unwrap().iter().all(|row|row.readers==0));}
        if let Some((member,channel))=late {assert!(scheduler.attach_preload_batch_source(owner,1,1,&member.source,channel).is_err());}
        scheduler.release_request(owner,1).unwrap();
        if installed {
            let _peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();let channel=listener.accept().unwrap().0;
            let member=PreloadSourceAssignment {source:PreloadSourceMember {participant:"part-0".into(),provider:"local".into(),epoch:1},pages:vec![page(ids[0])]};
            assert!(scheduler.attach_preload_batch_source(owner,1,1,&member.source,channel).is_err(),"retired allocation cannot revive");
        }
        scheduler.close_owner(owner).unwrap();
    }
}

#[test]
fn assigned_batch_merges_complementary_shards_of_one_page_before_copy() {
    use std::sync::atomic::{AtomicUsize,Ordering};
    use omni_flow_data_flow_v2::{lifecycle::RequestScope,
        core::layout::{LayoutSpec,TensorSchema,DType,Codec},
        global_param::{metadata::redis::PublishedReplica,transfers::{PreloadSourceMember,PreloadSourceAssignment,
            SequenceMaterializer,SequenceMaterialization,SequencePageTarget,MaterializerFuture,TransferStatus}}};
    struct Counted {inner:Arc<RemoteMaterializer>,begins:Arc<AtomicUsize>}
    impl SequenceMaterializer for Counted {
        fn estimate(&self,pages:&[SequencePageTarget])->omni_flow_data_flow_v2::Result<usize> {self.inner.estimate(pages)}
        fn begin(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
            self.begins.fetch_add(1,Ordering::SeqCst);self.inner.begin(scope,pages)
        }
    }
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"assigned-complementary",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
    let key=|name:&str|ReplicaKey {layout:name.into(),location:Location {endpoint:"local".into(),epoch:1,pool:name.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let left=key("left");let right=key("right");let target=key("reversed");let full=key("full");
    for (key,heads) in [(&left,vec!["h0"]),(&right,vec!["h1"]),(&target,vec!["h1","h0"]),(&full,vec!["h0","h1"])] {
        transport.register_location(key.location.clone(),2,4*heads.len()).unwrap();
        store.register_component_layout(key.layout.clone(),"k".into(),LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],
            slice_axes:vec![heads.into_iter().map(str::to_string).collect()],tensor:TensorSchema {page_size:4,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}).unwrap();
    }let page=page(1);
    block_on(metadata.configure(&page,vec!["left".into(),"right".into(),"reversed".into(),"full".into()],vec![vec!["left".into(),"right".into()],vec!["reversed".into()],vec!["full".into()]])).unwrap();
    block_on(metadata.heartbeat(&page,"local",1,60_000)).unwrap();
    let mut descriptors=Vec::new();
    drop(block_on(store.initialize(&page,&full,&[11u8,22].repeat(4))).unwrap());
    drop(block_on(store.reshard(&omni_flow_data_flow_v2::global_param::replicas::ReshardRequest {
        sources:vec![(page.clone(),full.clone())],targets:vec![(page.clone(),left.clone()),(page.clone(),right.clone())]})).unwrap());
    block_on(store.evict(&page,&full)).unwrap();
    for key in [&left,&right] {
        let lease=store.acquire(&page,key).unwrap();
        descriptors.push(PublishedReplica::from_allocation(key,lease.allocation()).unwrap());
    }
    let scheduler=PhysicalTransfers::new(1,store.clone(),limits()).unwrap();let owner=scheduler.open_owner().unwrap();
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let mut peers=Vec::new();let mut assigned=Vec::new();
    for index in 0..2 {
        let peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peers.push(peer);assigned.push((PreloadSourceAssignment {source:PreloadSourceMember {participant:index.to_string(),provider:"local".into(),epoch:1},pages:vec![page.clone()]},listener.accept().unwrap().0));
    }
    let staging=key("staging").location;transport.register_location(staging.clone(),4,4096).unwrap();
    let begins=Arc::new(AtomicUsize::new(0));
    scheduler.submit_preload_batch_receiver(owner,1,1,
        vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],metadata,
        Arc::new(Counted {inner:Arc::new(RemoteMaterializer::local(store.clone(),1<<20).unwrap().with_staging(staging).unwrap()),begins:begins.clone()}),assigned,
        8,1<<20,Box::new(||{}),None,Duration::from_secs(5)).unwrap();
    let send=|peer:&mut TcpStream,index:usize|writeln!(peer,"{}",serde_json::json!({"version":1,"offset":0,"pages":[page],"sources":[[descriptors[index]]],"complete":true})).unwrap();
    send(&mut peers[0],0);std::thread::sleep(Duration::from_millis(60));
    assert_eq!(begins.load(Ordering::SeqCst),0);assert!(store.acquire(&page,&target).is_err());
    send(&mut peers[1],1);
    for peer in &peers {let mut ack=String::new();BufReader::new(peer.try_clone().unwrap()).read_line(&mut ack).unwrap();
        if ack.is_empty() {std::thread::sleep(Duration::from_millis(50));}
        assert!(!ack.is_empty(),"receiver closed before ready: {}",serde_json::to_string(&scheduler.poll_request(owner,1).unwrap()).unwrap());
        assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["state"],"ready");}
    assert_eq!(begins.load(Ordering::SeqCst),1);
    assert_eq!(store.acquire(&page,&target).unwrap().read().unwrap(),[22u8,11].repeat(4));
    scheduler.cancel_preload(owner,1,1).unwrap();let deadline=Instant::now()+Duration::from_secs(5);
    loop {let reports=scheduler.poll_request(owner,1).unwrap();if reports.iter().all(|row|matches!(row.status,TransferStatus::Cancelled|TransferStatus::Failed {quarantined:false,..})) {break;}
        assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(5));}
    scheduler.release_request(owner,1).unwrap();scheduler.close_owner(owner).unwrap();
    assert!(store.snapshot(&page).unwrap().iter().all(|row|row.readers==0));
}

#[test]
fn prefix_demand_joins_connected_publication_before_its_target_claim() {
    prefix_handoff(false,false);
}
#[test]
fn joined_publication_cancellation_returns_matching_to_ordinary_sources() {
    prefix_handoff(false,true);
}
#[test]
fn prefix_demand_revokes_connected_publication_when_target_capacity_is_full() {
    prefix_handoff(true,false);
}
fn prefix_handoff(pressure:bool,cancel:bool) {
    use omni_flow_data_flow_v2::global_param::{request_refs::GlobalRequestRefs,
        transfers::{PreloadSourceAssignment,PreloadSourceMember,TransferStatus}};
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-handoff",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let source=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut target=source.clone();target.location.pool="target".into();
    let mut barrier_target=source.clone();barrier_target.location.pool="barrier".into();
    for key in [&source,&target,&barrier_target] {transport.register_location(key.location.clone(),8,8).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport,Some(metadata.clone())));
    use omni_flow_data_flow_v2::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
    store.register_component_layout("whole".into(),"k".into(),LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["0".into()]],
        tensor:TensorSchema {page_size:8,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}).unwrap();block_on(metadata.configure(&page(7),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    block_on(metadata.heartbeat(&page(7),"local",1,60_000)).unwrap();
    let original=block_on(store.initialize(&page(7),&source,&7u64.to_le_bytes())).unwrap();
    let occupied=if pressure {(100u64..108).map(|id|block_on(store.initialize(&page(id),&target,&id.to_le_bytes())).unwrap()).collect::<Vec<_>>()}else{vec![]};
    let descriptor=omni_flow_data_flow_v2::global_param::metadata::redis::PublishedReplica::from_allocation(&source,original.allocation()).unwrap();
    let mut config=limits();config.workers=1;
    let scheduler=PhysicalTransfers::new(1,store.clone(),config).unwrap();
    let publisher=scheduler.open_owner().unwrap();
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();
    let mut peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let materializer=Arc::new(RemoteMaterializer::local(store.clone(),1<<20).unwrap());
    scheduler.submit_preload_batch_receiver(publisher,1,1,
        vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
        metadata.clone(),materializer.clone(),
        vec![(PreloadSourceAssignment {source:PreloadSourceMember {participant:"producer".into(),provider:"local".into(),epoch:1},pages:vec![page(7)]},listener.accept().unwrap().0)],
        8,1<<20,Box::new(||{}),Some("session".into()),Duration::from_secs(5)).unwrap();
    let consumer=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
    scheduler.bind_global_references(consumer,refs.clone()).unwrap();
    scheduler.submit_prefix_match(consumer,1,1,vec![vec![(page(7),target.clone())]],refs,metadata,Some(materializer)).unwrap();
    // With one worker, this lower-priority independent copy cannot finish
    // before the already-admitted prefix has had its first scheduling turn.
    // A join awaiting a command retries on a deadline and is reported Queued,
    // whereas a real pool-capacity wait is reported WaitingCapacity. Do not
    // use that transient status as proof that the prefix has actually run.
    let barrier=scheduler.submit(omni_flow_data_flow_v2::global_param::transfers::TransferPlan {
        page:page(7),source:source.clone(),target:barrier_target,
        kind:omni_flow_data_flow_v2::types::TransferKind::Preload,retire_source:false,queue_timeout:None}).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let rows=scheduler.poll_request(consumer,1).unwrap();
        assert!(!rows.iter().any(|row|matches!(row.status,TransferStatus::PrefixMatched {..})),"matching must wait for the original publication command");
        if matches!(scheduler.status(barrier).unwrap(),TransferStatus::Complete {..})
            && rows.iter().any(|row|matches!(row.status,TransferStatus::Queued|TransferStatus::WaitingCapacity)) {break;}
        assert!(Instant::now()<deadline,"publication join did not become observable: consumer={rows:?}, publisher={:?}",scheduler.poll_request(publisher,1).unwrap());std::thread::sleep(Duration::from_millis(2));
    }
    if pressure {
        loop {
            if scheduler.poll_request(publisher,1).unwrap().iter().any(|row|matches!(row.status,TransferStatus::Cancelled)) {break;}
            assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(2));
        }
    }else{
        assert!(!scheduler.poll_request(publisher,1).unwrap().iter().any(|row|matches!(row.status,TransferStatus::Cancelled|TransferStatus::Failed {..})));
    }
    assert!(store.acquire(&page(7),&target).is_err(),"no target or physical receipt exists yet");
    if cancel {scheduler.cancel_preload(publisher,1,1).unwrap();}
    drop(occupied);
    if !pressure && !cancel {
        serde_json::to_writer(&mut peer,&serde_json::json!({"version":1,"offset":0,"pages":[page(7)],"sources":[[descriptor]],"complete":true})).unwrap();
        peer.write_all(b"\n").unwrap();
        let mut ack=String::new();BufReader::new(peer.try_clone().unwrap()).read_line(&mut ack).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["state"],"ready");
    }
    loop {
        let rows=scheduler.poll_request(consumer,1).unwrap();
        if rows.iter().any(|row|matches!(row.status,TransferStatus::PrefixMatched {pages:1,..})) {break;}
        assert!(Instant::now()<deadline,"handoff failed: {rows:?}");std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(store.acquire(&page(7),&target).unwrap().read().unwrap(),7u64.to_le_bytes());
    scheduler.cancel_preload(publisher,1,1).unwrap();
    scheduler.close_owner(consumer).unwrap();scheduler.close_owner(publisher).unwrap();
}

#[test]
fn native_prefix_demand_revokes_only_matching_assigned_collection() {
    use omni_flow_data_flow_v2::global_param::{request_refs::GlobalRequestRefs,
        transfers::{PreloadSourceAssignment,PreloadSourceMember,TransferStatus}};
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-demand",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let target=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"target".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut other=target.clone();other.location.pool="other".into();
    for key in [&target,&other] {transport.register_location(key.location.clone(),8,8).unwrap();}
    let store=Arc::new(ReplicaStore::new(transport));
    drop(block_on(store.initialize(&page(7),&target,&7u64.to_le_bytes())).unwrap());
    let mut config=limits();config.workers=1;
    let scheduler=PhysicalTransfers::new(1,store.clone(),config).unwrap();
    let speculative=scheduler.open_owner().unwrap();
    let members=vec![PreloadSourceAssignment {source:PreloadSourceMember {participant:"source".into(),provider:"local".into(),epoch:1},pages:vec![page(7)]}];
    for (operation,key,id) in [(1,target.clone(),7),(2,other,7),(3,target.clone(),8)] {
        let mut assigned=members.clone();assigned[0].pages=vec![page(id)];
        scheduler.install_preload_batch_receiver(speculative,operation,operation,
            vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:key,page_stripe:None}],
            metadata.clone(),Arc::new(RemoteMaterializer::local(store.clone(),1<<20).unwrap()),assigned,
            8,1<<20,Box::new(||{}),Some("session".into()),Duration::from_secs(300),None).unwrap();
    }
    assert!(scheduler.install_preload_batch_receiver(speculative,1,99,
        vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
        metadata.clone(),Arc::new(RemoteMaterializer::local(store.clone(),1<<20).unwrap()),members.clone(),
        8,1<<20,Box::new(||{}),Some("session".into()),Duration::from_secs(300),None).is_err(),
        "an assigned receiver must not share its cancellation scope with another operation");
    let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    scheduler.submit_prefix_match(owner,1,1,vec![vec![(page(7),target.clone())]],refs.clone(),metadata,None).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let reports=scheduler.poll_request(owner,1).unwrap();
        if reports.iter().any(|report|matches!(report.status,TransferStatus::PrefixMatched {..})) {break;}
        assert!(Instant::now()<deadline,"single worker demand must yield for preload drain: {}",serde_json::to_string(&reports).unwrap());
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(scheduler.poll_request(speculative,1).unwrap().iter().any(|report|matches!(report.status,TransferStatus::Cancelled)));
    for operation in [2,3] {
        assert!(!scheduler.poll_request(speculative,operation).unwrap().iter().any(|report|matches!(report.status,TransferStatus::Cancelled|TransferStatus::Failed {..})),
            "different content or target must retain its own collection");
        scheduler.cancel_preload(speculative,operation,operation).unwrap();
    }
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();
    let _peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    assert!(scheduler.attach_preload_batch_source(speculative,1,1,&members[0].source,listener.accept().unwrap().0).is_err(),
        "late commands cannot revive the superseded operation");
    assert_eq!(store.acquire(&page(7),&target).unwrap().read().unwrap(),7u64.to_le_bytes());
    scheduler.cancel_request(owner,1).unwrap();
    scheduler.release_request(owner,1).unwrap();scheduler.close_owner(owner).unwrap();
    for operation in 1..=3 {
        block_on(scheduler.wait_request_selected(speculative,operation,&[operation])).unwrap();
        scheduler.release_request(speculative,operation).unwrap();
    }
    scheduler.close_owner(speculative).unwrap();
}

#[test]
fn preload_fills_primary_then_one_cold_tier_and_preserves_hot_hits() {
    capacity_fallback_case(false,false);
    capacity_fallback_case(true,false);
    capacity_fallback_case(true,true);
}
fn capacity_fallback_case(enable:bool,race:bool) {
    // Host-backed pools exercise physical copy/ACK/cleanup independently of
    // CUDA. Production admission supplies a fallback only for device primaries.
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-fallback",4,Duration::from_secs(2)).unwrap());
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let key=|pool:&str|ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let source=key("source");let primary=key("primary");let cold=key("cold");let third=key("third");
    for (key,count) in [(&source,8),(&primary,1),(&cold,if race {3} else {2}),(&third,8)] {transport.register_location(key.location.clone(),count,8).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport,Some(metadata.clone())));block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    block_on(metadata.heartbeat(&page(0),"local",1,60_000)).unwrap();
    for id in 0..5 {drop(block_on(store.initialize(&page(id),&source,&id.to_le_bytes())).unwrap());}
    std::env::set_var("OMNI_PRELOAD_FALLBACK_SECRET","0123456789abcdef0123456789abcdef");
    let config=RemoteConfig {preload_collection_timeout_ms:300000,preload_max_metadata_bytes:0,bind:"127.0.0.1:1".parse().unwrap(),namespace:"preload-fallback".into(),token_env:"OMNI_PRELOAD_FALLBACK_SECRET".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None};
    let materializer=Arc::new(RemoteMaterializer::new(store.clone(),&config,1<<20).unwrap());
    let scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),limits()).unwrap());let owner=scheduler.open_owner().unwrap();
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    channel.set_read_timeout(Some(Duration::from_secs(10))).unwrap();let receiver=listener.accept().unwrap().0;
    let cleanup=Arc::downgrade(&scheduler);
    let materializer:Arc<dyn omni_flow_data_flow_v2::global_param::transfers::SequenceMaterializer>=if race {
        Arc::new(StealPrimary {inner:materializer,store:store.clone(),primary:primary.clone(),once:std::sync::atomic::AtomicBool::new(false)})
    } else {materializer};
    scheduler.submit_preload_receiver(owner,1,1,vec![PreloadBinding {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:primary.clone(),fallback:enable.then(||cold.clone()),page_stripe:None}],
        metadata,materializer,receiver,1024,8<<20,Box::new(move||{if let Some(s)=cleanup.upgrade(){s.close_owner(owner).unwrap();}})).unwrap();
    let send=|channel:&mut TcpStream,version:u64,ids:Vec<u64>| {
        let mut bytes=serde_json::to_vec(&serde_json::json!({"version":version,"offset":0,"sources":vec![Vec::<serde_json::Value>::new();ids.len()],"pages":ids.into_iter().map(page).collect::<Vec<_>>(),"complete":true})).unwrap();
        bytes.push(b'\n');channel.write_all(&bytes).unwrap();
    };
    send(&mut channel,1,vec![0,1,2]);
    if !enable {
        let deadline=Instant::now()+Duration::from_secs(5);
        while scheduler.poll_request(owner,1).is_ok(){assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(5));}
        for id in 0..3 {assert!(store.acquire(&page(id),&primary).is_err());assert!(store.acquire(&page(id),&cold).is_err());}
        eprintln!("preload capacity control: fallback=false ready_pages=0 primary_slots=1 cold_slots=2");
        return;
    }
    let mut reader=BufReader::new(channel.try_clone().unwrap());let mut ack=String::new();reader.read_line(&mut ack).unwrap();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"],1);
    let first=if race {&cold} else {&primary};
    assert_eq!(store.acquire(&page(0),first).unwrap().read().unwrap(),0u64.to_le_bytes());
    for id in [1,2] {assert_eq!(store.acquire(&page(id),&cold).unwrap().read().unwrap(),id.to_le_bytes());assert!(store.acquire(&page(id),&primary).is_err());}
    eprintln!("preload capacity candidate: fallback=true race={race} ready_pages=3");
    // Full pools must still acknowledge existing replicas without reallocation.
    send(&mut channel,2,vec![0,1,2]);ack.clear();reader.read_line(&mut ack).unwrap();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"],2);
    // A full cold cache replaces an idle victim, not the live page reader.
    let pinned=store.acquire(&page(2),&cold).unwrap();
    send(&mut channel,3,vec![3]);ack.clear();reader.read_line(&mut ack).unwrap();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"],3);
    assert_eq!(store.acquire(&page(3),&cold).unwrap().read().unwrap(),3u64.to_le_bytes());
    assert_eq!(pinned.read().unwrap(),2u64.to_le_bytes());
    assert!((0..2).any(|id|store.acquire(&page(id),&cold).is_err()));
    // All remaining cold pages pinned: no safe eviction and no L3 spill.
    let pins=(0..4).filter_map(|id|store.acquire(&page(id),&cold).ok()).collect::<Vec<_>>();
    send(&mut channel,4,vec![4]);
    let deadline=Instant::now()+Duration::from_secs(5);
    while scheduler.poll_request(owner,1).is_ok(){assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(5));}
    assert!(store.acquire(&page(4),&primary).is_err());assert!(store.acquire(&page(4),&cold).is_err());
    for id in 0..5 {assert!(store.acquire(&page(id),&third).is_err(),"no capacity-based L3 spill");}
    drop(pins);drop(pinned);
    block_on(store.evict(&page(4),&source)).unwrap();
    assert!(store.snapshot(&page(0)).unwrap().iter().all(|r|r.readers==0));
}

// Force the real allocator race after preload's capacity snapshot. The second
// attempt still uses the production materializer and physical copy/ACK path.
struct StealPrimary {inner:Arc<RemoteMaterializer>,store:Arc<ReplicaStore>,primary:ReplicaKey,once:std::sync::atomic::AtomicBool}
impl omni_flow_data_flow_v2::global_param::transfers::SequenceMaterializer for StealPrimary {
    fn begin(&self,scope:Arc<omni_flow_data_flow_v2::lifecycle::RequestScope>,pages:Vec<omni_flow_data_flow_v2::global_param::transfers::SequencePageTarget>)
        ->omni_flow_data_flow_v2::global_param::transfers::MaterializerFuture<'_,Box<dyn omni_flow_data_flow_v2::global_param::transfers::SequenceMaterialization>> {
        Box::pin(async move {
            if !self.once.swap(true,std::sync::atomic::Ordering::SeqCst) {
                drop(self.store.initialize(&page(99),&self.primary,&99u64.to_le_bytes()).await?);
            }
            self.inner.begin(scope,pages).await
        })
    }
}

#[test]
fn preload_joins_another_sessions_fill_with_full_pool_and_byte_budget() {
    for file in [false,true] {shared_preload_full_capacity(file);}
}
fn shared_preload_full_capacity(file:bool) {
    use omni_flow_data_flow_v2::{global_param::{metadata::redis::PublishedReplica,
        transfers::{SequenceMaterializer,SequencePageTarget}},memory::ReadOutcome};
    use std::task::Poll;
    let redis=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&redis.url,"preload-shared-full",4,Duration::from_secs(2)).unwrap());
    metadata.set_matching(omni_flow_data_flow_v2::global_param::metadata::redis::MatchingConfig::default()).unwrap();
    let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
    let source=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    let mut target=source.clone();target.location.pool="target".into();
    let directory=tempfile::tempdir().unwrap();
    transport.register_location(source.location.clone(),1,8).unwrap();
    if file {
        target.location.storage=StorageMedium::File {volume:"ssd".into()};
        transport.register_temporary_file_location(target.location.clone(),directory.path(),1,8,
            omni_flow_data_flow_v2::memory::FileDurability::SyncData).unwrap();
    } else {transport.register_location(target.location.clone(),1,8).unwrap();}
    let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));block_on(metadata.configure(&page(7),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    block_on(metadata.heartbeat(&page(7),"local",1,60_000)).unwrap();
    let lease=block_on(store.initialize(&page(7),&source,&7u64.to_le_bytes())).unwrap();
    let descriptor=PublishedReplica::from_allocation(&source,lease.allocation()).unwrap();drop(lease);
    let materializer=Arc::new(RemoteMaterializer::local(store.clone(),64).unwrap());
    let mut transfer_limits=limits();transfer_limits.max_active_bytes=8;
    let scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),transfer_limits).unwrap());
    let initiating_owner=scheduler.open_owner().unwrap();
    let initiator=scheduler.request_scopes(&[(initiating_owner,1)]).unwrap().remove(0);
    // Real production materializer has copied into its one canonical slot but
    // its original owner has not run finish/publication. The receiver must join
    // that exact owner; another allocation or reclaim cannot succeed here.
    let mut original=block_on(materializer.begin(initiator.clone(),vec![SequencePageTarget {
        page:page(7),sources:vec![descriptor.clone()],target:target.clone(),valid_bytes:None}])).unwrap();
    assert_eq!(transport.pool_usage(&target.location).unwrap().available,0);
    assert!(store.acquire(&page(7),&target).is_err(),"copy has not been published by its owner");

    // A real exported reader holds all active-byte capacity until its native
    // close fence. The shared preload must run with zero new IO charge.
    let reader_owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(omni_flow_data_flow_v2::global_param::request_refs::GlobalRequestRefs::new(1,16,store.clone()).unwrap());
    scheduler.bind_global_references(reader_owner,refs.clone()).unwrap();
    scheduler.submit_native_reader(reader_owner,1,1,vec![(page(7),source.clone())],refs).unwrap();
    let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
    let descriptor_read=scheduler.export_native_host(reader_owner,1,1,
        omni_flow_data_flow_v2::global_param::request_refs::RankComponent {rank:0,component:0},server).unwrap();
    let mut held_reader=unsafe {omni_flow_data_flow_v2::memory::ImportedHostRead::open(descriptor_read,client)}.unwrap();
    assert_eq!(scheduler.allocation_diagnostics()["active_bytes"],8);
    assert_eq!(scheduler.allocation_diagnostics()["available_bytes"],0);
    let owner=scheduler.open_owner().unwrap();
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();
    let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    channel.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let receiver=listener.accept().unwrap().0;let cleanup=Arc::downgrade(&scheduler);
    scheduler.submit_preload_receiver(owner,1,1,vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None}],
        metadata,materializer,receiver,32,1<<20,Box::new(move||{if let Some(scheduler)=cleanup.upgrade() {scheduler.close_owner(owner).unwrap();}})).unwrap();
    writeln!(channel,"{}",serde_json::json!({"version":1,"offset":0,"pages":[page(7)],"sources":[[descriptor]],"complete":true})).unwrap();
    let mut reader=BufReader::new(channel.try_clone().unwrap());let mut ack=String::new();
    assert!(read_preload_line(&mut reader,&mut ack)>0,"full target pool must not reject a shared fill");
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"],1);
    assert_eq!(store.acquire(&page(7),&target).unwrap().read().unwrap(),7u64.to_le_bytes());
    assert_eq!(transport.pool_usage(&target.location).unwrap().available,0);
    assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),1);
    assert_eq!(scheduler.allocation_diagnostics()["active_bytes"],8,"shared completion cannot release the unrelated reader's budget");
    unsafe {held_reader.close().unwrap();}
    scheduler.release_request(reader_owner,1).unwrap();
    block_on(scheduler.wait_request_released(reader_owner,1)).unwrap();scheduler.close_owner(reader_owner).unwrap();
    // Finishing from another session does not transfer cancellation ownership.
    scheduler.cancel_request(initiating_owner,1).unwrap();assert!(matches!(original.poll(),Poll::Ready(ReadOutcome::Cancelled)));drop(original);scheduler.release_request(initiating_owner,1).unwrap();scheduler.close_owner(initiating_owner).unwrap();
    drop(reader);drop(channel);
    let deadline=Instant::now()+Duration::from_secs(5);
    while scheduler.poll_request(owner,1).is_ok() {
        assert!(Instant::now()<deadline,"receiver EOF must retire its original request");std::thread::sleep(Duration::from_millis(2));
    }
    block_on(store.evict(&page(7),&target)).unwrap();
    assert_eq!(transport.pool_usage(&target.location).unwrap().available,1);
    assert_eq!(scheduler.quarantined_bytes(),0);
}

#[test]
fn staged_preload_transfers_layers_incrementally_and_commits_or_aborts_atomically() {
    use omni_flow_data_flow_v2::global_param::metadata::redis::PublishedReplica;
    let redis = redis_fixture::Server::new();
    let metadata = Arc::new(
        RedisMetadata::new(&redis.url, "preload-staged", 4, Duration::from_secs(2)).unwrap(),
    );
    let transport = Arc::new(LocalTransport::for_endpoint("local", 1).unwrap());
    let source = ReplicaKey {
        layout: "whole".into(),
        location: Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "source".into(),
            storage: StorageMedium::Host {
                numa: None,
                pinned: false}}};
    let mut target = source.clone();
    target.location.pool = "target".into();
    for key in [&source, &target] {
        transport.register_location(key.location.clone(), 8, 8).unwrap();
    }
    let store = Arc::new(ReplicaStore::with_metadata(
        transport.clone(),
        Some(metadata.clone()),
    ));let page_comp = |component: &str, id: u64| PageIdentity {
        parameter: "kv".into(),
        revision: "v1".into(),
        schema: "s".into(),
        component: component.into(),
        page_id: id};
    let p0 = page_comp("layer.0.k", 1);
    let p1 = page_comp("layer.1.k", 1);
    let p2 = page_comp("layer.0.k", 2);
    block_on(metadata.configure(&p0, vec!["whole".into()], vec![vec!["whole".into()]]))
        .unwrap();
    block_on(metadata.heartbeat(&p0, "local", 1, 60_000)).unwrap();
    let d0 = {
        let l = block_on(store.initialize(&p0, &source, &11u64.to_le_bytes())).unwrap();
        PublishedReplica::from_allocation(&source, l.allocation()).unwrap()
    };
    let d1 = {
        let l = block_on(store.initialize(&p1, &source, &22u64.to_le_bytes())).unwrap();
        PublishedReplica::from_allocation(&source, l.allocation()).unwrap()
    };
    let d2 = {
        let l = block_on(store.initialize(&p2, &source, &33u64.to_le_bytes())).unwrap();
        PublishedReplica::from_allocation(&source, l.allocation()).unwrap()
    };

    let materializer = Arc::new(RemoteMaterializer::local(store.clone(), 1 << 20).unwrap());
    let scheduler = Arc::new(PhysicalTransfers::new(1, store.clone(), limits()).unwrap());
    let owner = scheduler.open_owner().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut channel = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    channel.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let receiver = listener.accept().unwrap().0;
    let cleanup = Arc::downgrade(&scheduler);
    scheduler
        .submit_preload_receiver(
            owner,
            1,
            1,
            vec![
                PreloadBinding {
                    fallback: None,
                    parameter: "kv".into(),
                    revision: "v1".into(),
                    schema: "s".into(),
                    component: "layer.0.k".into(),
                    bytes: 8,
                    target: target.clone(), page_stripe: None},
                PreloadBinding {
                    fallback: None,
                    parameter: "kv".into(),
                    revision: "v1".into(),
                    schema: "s".into(),
                    component: "layer.1.k".into(),
                    bytes: 8,
                    target: target.clone(), page_stripe: None},
            ],
            metadata.clone(),
            materializer,
            receiver,
            64,
            1 << 20,
            Box::new(move || {
                if let Some(scheduler) = cleanup.upgrade() {
                    let _ = scheduler.close_owner(owner);
                }
            }),
        )
        .unwrap();
    let mut reader = BufReader::new(channel.try_clone().unwrap());
    let mut ack = String::new();

    // Stream 100, stage 0 (commit=false): data transfers into uncommitted target slot, NOT Ready yet.
    writeln!(
        channel,
        "{}",
        serde_json::json!({
            "version": 1,
            "offset": 0,
            "pages": [p0],
            "sources": [[d0]],
            "complete": true,
            "staged": {"stream_id": 100, "stage_id": 0, "total_stages": 2, "commit": false, "abort": false}
        })
    )
    .unwrap();
    ack.clear();
    assert!(read_preload_line(&mut reader, &mut ack) > 0);
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"], 1);
    assert!(
        store.acquire(&p0, &target).is_err(),
        "stage 0 must remain uncommitted until terminal commit"
    );
    assert_eq!(
        transport.pool_usage(&target.location).unwrap().available,
        6,
        "stage 0 reserves the whole aligned logical-page reservation (both layer.0.k and layer.1.k) once and holds it uncommitted"
    );

    // Stream 100, stage 1 (commit=true): transfers stage 1 and atomically publishes BOTH stages.
    writeln!(
        channel,
        "{}",
        serde_json::json!({
            "version": 2,
            "offset": 0,
            "pages": [p1],
            "sources": [[d1]],
            "complete": true,
            "staged": {"stream_id": 100, "stage_id": 1, "total_stages": 2, "commit": true, "abort": false}
        })
    )
    .unwrap();
    ack.clear();
    assert!(read_preload_line(&mut reader, &mut ack) > 0);
    assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["version"], 2);
    assert_eq!(
        store.acquire(&p0, &target).unwrap().read().unwrap(),
        11u64.to_le_bytes()
    );
    assert_eq!(
        store.acquire(&p1, &target).unwrap().read().unwrap(),
        22u64.to_le_bytes()
    );

    // Stream 200: transfer stage 0 then abort -> uncommitted slot is freed and never published.
    writeln!(
        channel,
        "{}",
        serde_json::json!({
            "version": 3,
            "offset": 0,
            "pages": [p2],
            "sources": [[d2]],
            "complete": true,
            "staged": {"stream_id": 200, "stage_id": 0, "total_stages": 2, "commit": false, "abort": false}
        })
    )
    .unwrap();
    ack.clear();
    assert!(read_preload_line(&mut reader, &mut ack) > 0);
    assert!(store.acquire(&p2, &target).is_err());
    assert_eq!(transport.pool_usage(&target.location).unwrap().available, 4);

    writeln!(
        channel,
        "{}",
        serde_json::json!({
            "version": 4,
            "offset": 0,
            "pages": [],
            "sources": [],
            "complete": true,
            "staged": {"stream_id": 200, "stage_id": 0, "total_stages": 2, "commit": false, "abort": true}
        })
    )
    .unwrap();
    ack.clear();
    assert!(read_preload_line(&mut reader, &mut ack) > 0);
    assert!(store.acquire(&p2, &target).is_err());
    assert_eq!(
        transport.pool_usage(&target.location).unwrap().available,
        6,
        "abort must release uncommitted staged target slots cleanly"
    );

    drop(reader);
    drop(channel);
    let deadline = Instant::now() + Duration::from_secs(5);
    while scheduler.poll_request(owner, 1).is_ok() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
}
