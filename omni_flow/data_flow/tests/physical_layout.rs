use omni_native_runtime::task::block_on;
use omni_flow_data_flow_v2::{Transport,global_param::{local_transport::LocalTransport,replicas::*,transfers::*},core::layout::*};
use std::{sync::Arc,time::{Duration,Instant}};
fn spec(heads:&[&str])->LayoutSpec {LayoutSpec {version:2,sub_axes:vec![vec!["v".into(),"k".into()]],slice_axes:vec![heads.iter().map(|s|s.to_string()).collect()],
    tensor:TensorSchema {page_size:3,mid_shape:vec![2],post_shape:vec![2],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}}
fn oracle(spec:&LayoutSpec)->Vec<u8> {
    let value=|sub:&str,head:&str,t:usize,m:usize,p:usize|sub.as_bytes()[0].wrapping_add(head.as_bytes()[1]*3).wrapping_add((t*19+m*7+p) as u8);
    let mut out=Vec::new();
    match &spec.codec {
        Codec::L1Block {}=>for s in &spec.sub_axes[0] {for t in 0..3 {for m in 0..2 {for h in &spec.slice_axes[0] {for p in 0..2 {out.push(value(s,h,t,m,p));}}}}},
        Codec::Universal {atom_order}=>for a in atom_order {for m in 0..2 {for t in 0..3 {for p in 0..2 {out.push(value(&a.sub[0],&a.slice[0],t,m,p));}}}},
        Codec::OpaqueBlock {}=>unreachable!("test helper only covers L1Block and Universal codecs"),}out
}
fn page()->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:8}}
fn key(name:&str)->ReplicaKey {ReplicaKey {layout:name.into(),location:Location {endpoint:"local".into(),epoch:1,pool:name.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
fn register(transport:&LocalTransport,store:&ReplicaStore,name:&str,spec:&LayoutSpec)->ReplicaKey {
    let key=key(name);transport.register_location(key.location.clone(),4,oracle(spec).len()).unwrap();
    store.register_component_layout(name.into(),"kv".into(),spec.clone()).unwrap();key
}
#[test]
fn original_scheduler_materializes_tp_split_gather_codec_and_cached_bytes() {
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let full=spec(&["h2","h0","h3","h1"]);let left=spec(&["h3","h1"]);let right=spec(&["h0","h2"]);
    let a=register(&transport,&store,"a",&full);let b=register(&transport,&store,"b",&left);let c=register(&transport,&store,"c",&right);
    let mut gathered=full.clone();gathered.codec=Codec::Universal {atom_order:vec!["k","v"].into_iter().flat_map(|s|["h1","h3","h0","h2"].into_iter().map(move |h|Atom {sub:vec![s.into()],slice:vec![h.into()]})).collect()};
    let d=register(&transport,&store,"d",&gathered);
    drop(block_on(store.initialize(&page(),&a,&oracle(&full))).unwrap());
    let scheduler=PhysicalTransfers::new(7,store.clone(),TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1<<20,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();
    let split=ReshardRequest {sources:vec![(page(),a.clone())],targets:vec![(page(),b.clone()),(page(),c.clone())]};
    scheduler.submit_reshard(owner,1,1,split.clone()).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {let reports=scheduler.poll_request(owner,1).unwrap();match &reports[0].status {
        TransferStatus::Resharded {allocations,..}=>{assert_eq!(allocations.len(),2);break;},
        TransferStatus::Failed {error,..}=>panic!("{error}"),_=>assert!(Instant::now()<deadline)}std::thread::yield_now();}
    assert_eq!(store.acquire(&page(),&b).unwrap().read().unwrap(),oracle(&left));
    assert_eq!(store.acquire(&page(),&c).unwrap().read().unwrap(),oracle(&right));
    let before=transport.pool_usage(&b.location).unwrap().available;
    drop(block_on(store.reshard(&split)).unwrap());assert_eq!(transport.pool_usage(&b.location).unwrap().available,before);
    let output=block_on(store.reshard(&ReshardRequest {sources:vec![(page(),c),(page(),b)],targets:vec![(page(),d)]})).unwrap();
    assert_eq!(output[0].read().unwrap(),oracle(&gathered));scheduler.close_owner(owner).unwrap();
}
#[test]
fn projection_selects_subslice_and_registered_alias_mismatch_is_rejected() {
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let full=spec(&["h2","h0","h3","h1"]);let projection=spec(&["h1"]);
    let a=register(&transport,&store,"a",&full);let b=register(&transport,&store,"b",&projection);
    drop(block_on(store.initialize(&page(),&a,&oracle(&full))).unwrap());
    let output=block_on(store.reshard(&ReshardRequest {sources:vec![(page(),a)],targets:vec![(page(),b)]})).unwrap();
    assert_eq!(output[0].read().unwrap(),oracle(&projection));
    let scheduler=PhysicalTransfers::new(8,store,TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:1<<20,aging_ms:1000}).unwrap();
    assert!(scheduler.validate_remote_layout("a","kv",Some(&spec(&["h0","h2","h3","h1"]))).is_err());
    assert!(scheduler.validate_remote_layout("a","kv",None).is_err());
    scheduler.validate_remote_layout("a","kv",Some(&full)).unwrap();
}

#[test]
fn exact_source_selection_handles_tp_alternatives_without_partial_rank_hits() {
    use omni_flow_data_flow_v2::global_param::metadata::redis::PublishedReplica;
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let full=spec(&["h0","h1","h2","h3"]);let left=spec(&["h0","h1"]);let right=spec(&["h2","h3"]);
    let target=register(&transport,&store,"target",&full);
    let mut rows=Vec::new();
    for (name,spec) in [("left",&left),("right",&right),("full",&full),("pd",&full)] {
        let key=register(&transport,&store,name,spec);let allocations=transport.allocate_replicas(&key.location,oracle(spec).len(),1).unwrap();
        rows.push(PublishedReplica::from_allocation(&key,&allocations[0]).unwrap());
        transport.free_replicas(&allocations).unwrap(); // selection consumes metadata, never a physical capability
    }
    assert!(store.select_reshard_sources(&page(),&target,&rows[..1]).unwrap().is_none());
    assert_eq!(store.select_reshard_sources(&page(),&target,&rows[..2]).unwrap().unwrap().len(),2);
    let selected=store.select_reshard_sources(&page(),&target,&rows).unwrap().unwrap();
    assert!(selected.len()==1 || selected.len()==2);
    assert_eq!(store.select_reshard_sources(&page(),&target,&rows[2..]).unwrap().unwrap().len(),1);
    let mut malformed=rows[2].clone();malformed.bytes="1".into();
    assert!(store.select_reshard_sources(&page(),&target,&[malformed]).unwrap().is_none());
    let mut unknown=rows[2].clone();unknown.layout="unregistered".into();
    assert!(store.select_reshard_sources(&page(),&target,&[unknown]).unwrap().is_none());
}

#[cfg(feature="native-device-tests")]
#[test]
fn real_device_tp_transform_and_file_gather_use_native_fences() {
    let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("explicit CUDA device").parse().unwrap();
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let full=spec(&["h2","h0","h3","h1"]);let left=spec(&["h3","h1"]);let right=spec(&["h0","h2"]);
    let host=register(&transport,&store,"host",&full);
    let device=|name:&str,spec:&LayoutSpec| {
        let mut key=key(name);key.location.storage=StorageMedium::Device {device:ordinal};
        transport.register_device_location(key.location.clone(),4,oracle(spec).len()).unwrap();
        store.register_component_layout(name.into(),"kv".into(),spec.clone()).unwrap();key
    };
    let a=device("device-a",&left);let b=device("device-b",&right);let merged=device("device-merged",&full);
    let dir=tempfile::tempdir().unwrap();let mut file=key("file");file.location.storage=StorageMedium::File {volume:"file".into()};
    let mut permuted=full.clone();permuted.codec=Codec::Universal {atom_order:vec!["k","v"].into_iter().flat_map(|s|["h1","h3","h0","h2"].into_iter().map(move |h|Atom {sub:vec![s.into()],slice:vec![h.into()]})).collect()};
    transport.register_temporary_file_location(file.location.clone(),dir.path(),4,oracle(&permuted).len(),omni_flow_data_flow_v2::memory::FileDurability::SyncData).unwrap();
    store.register_component_layout(file.layout.clone(),"kv".into(),permuted.clone()).unwrap();
    drop(block_on(store.initialize(&page(),&host,&oracle(&full))).unwrap());
    let split=block_on(store.reshard(&ReshardRequest {sources:vec![(page(),host)],targets:vec![(page(),a.clone()),(page(),b.clone())]})).unwrap();
    assert_eq!(split[0].read().unwrap(),oracle(&left));assert_eq!(split[1].read().unwrap(),oracle(&right));
    let merged=block_on(store.reshard(&ReshardRequest {sources:vec![(page(),b.clone()),(page(),a.clone())],targets:vec![(page(),merged)]})).unwrap();
    assert_eq!(merged[0].read().unwrap(),oracle(&full));
    let disk=block_on(store.reshard(&ReshardRequest {sources:vec![(page(),a),(page(),b)],targets:vec![(page(),file)]})).unwrap();
    assert_eq!(disk[0].read().unwrap(),oracle(&permuted));
}

#[cfg(feature="native-device-tests")]
#[test]
fn two_device_tp_heads_merge_into_canonical_host_layout() {
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let full=spec(&["h2","h0","h3","h1"]);let left=spec(&["h3","h1"]);let right=spec(&["h0","h2"]);
    let seed=register(&transport,&store,"seed-host",&full);
    let host=register(&transport,&store,"canonical-host",&full);
    let device=|name:&str,ordinal:u32,spec:&LayoutSpec| {
        let mut key=key(name);key.location.storage=StorageMedium::Device {device:ordinal};
        transport.register_device_location(key.location.clone(),4,oracle(spec).len()).unwrap();
        store.register_component_layout(name.into(),"kv".into(),spec.clone()).unwrap();key
    };
    let left_gpu=device("tp-left-gpu",0,&left);let right_gpu=device("tp-right-gpu",1,&right);
    drop(block_on(store.initialize(&page(),&seed,&oracle(&full))).unwrap());
    drop(block_on(store.reshard(&ReshardRequest {sources:vec![(page(),seed.clone())],targets:vec![(page(),left_gpu.clone()),(page(),right_gpu.clone())]})).unwrap());
    let retained_seed=store.acquire(&page(),&seed).unwrap();
    assert!(matches!(block_on(store.evict(&page(),&seed)),Err(omni_flow_data_flow_v2::DataFlowError::Busy(_))));
    drop(retained_seed);
    // This local store has no metadata durability policy. Once its reader is
    // gone, remove the full host seed so the gather must use both GPU shards.
    block_on(store.evict(&page(),&seed)).unwrap();
    let merged=block_on(store.reshard(&ReshardRequest {sources:vec![(page(),right_gpu.clone()),(page(),left_gpu.clone())],targets:vec![(page(),host.clone())]})).unwrap();
    assert_eq!(merged[0].read().unwrap(),oracle(&full));
    drop(merged);
    block_on(store.evict(&page(),&left_gpu)).unwrap();block_on(store.evict(&page(),&right_gpu)).unwrap();
    assert_eq!(store.acquire(&page(),&host).unwrap().read().unwrap(),oracle(&full));
}

#[test]
fn automatic_tp_offload_merges_matching_cp_pages_without_crossing_pp_name() {
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let layout=|heads:&[&str]| LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],
        slice_axes:vec![heads.iter().map(|head|head.to_string()).collect()],
        tensor:TensorSchema {page_size:1,mid_shape:vec![1],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},
        codec:Codec::L1Block {}};
    let left=layout(&["h0","h2"]);let right=layout(&["h1","h3"]);let full=layout(&["h0","h1","h2","h3"]);
    let add=|name:&str,component:&str,spec:&LayoutSpec| {
        let key=key(name);let bytes=spec.compile(LayoutLimits {max_atoms:65536,max_shards:256,max_page_bytes:1<<30,max_copy_steps:1<<30,max_batch_pages:65536,max_batch_bytes:1<<34}).unwrap().bytes() as usize;
        transport.register_location(key.location.clone(),8,bytes).unwrap();store.register_component_layout(name.into(),component.into(),spec.clone()).unwrap();key
    };
    let a=add("tp-auto-left","kv",&left);let b=add("tp-auto-right","kv",&right);let c=add("tp-auto-cpu","kv",&full);
    let seed=add("tp-auto-seed","kv",&full);
    let pp_slice=add("pp-other-layer","kv-other",&left);let page=|name:&str,id|PageIdentity {parameter:name.into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
    for id in [8,9] {
        drop(block_on(store.initialize(&page("cp-model",id),&seed,&[1,2,3,4])).unwrap());
        drop(block_on(store.reshard(&ReshardRequest {sources:vec![(page("cp-model",id),seed.clone())],
            targets:vec![(page("cp-model",id),a.clone()),(page("cp-model",id),b.clone())]})).unwrap());
    }
    drop(block_on(store.initialize(&page("cp-model",10),&a,&[5,6])).unwrap());
    drop(block_on(store.initialize(&page("pp-other",8),&a,&[7,7])).unwrap());
    let pp_page=PageIdentity {component:"kv-other".into(),..page("cp-model",8)};
    drop(block_on(store.initialize(&pp_page,&pp_slice,&[9,9])).unwrap());
    let scheduler=PhysicalTransfers::new(20,store.clone(),TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1<<20,aging_ms:100}).unwrap();
    let tiers=TierMaintenance::new(vec![]).unwrap();
    tiers.add_merge_policies(vec![LayoutMergePolicy {watermark_enabled:true,template:page("cp-model",0),
        sources:vec![vec![("kv".into(),a.clone())],vec![("kv".into(),b.clone())]],
        targets:vec![("kv".into(),c.clone())],high_percent:20,low_percent:10,batch_pages:4}]).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        tiers.tick(&scheduler).unwrap();
        if [8,9].iter().all(|id|store.acquire(&page("cp-model",*id),&c).is_ok()
            && store.acquire(&page("cp-model",*id),&a).is_ok()
            && store.acquire(&page("cp-model",*id),&b).is_ok()) {break;}
        assert!(Instant::now()<deadline,"automatic TP backup did not publish while retaining complete sources");
        std::thread::sleep(Duration::from_millis(5));
    }
    for id in [8,9] {assert_eq!(store.acquire(&page("cp-model",id),&c).unwrap().read().unwrap(),vec![1,2,3,4]);}
    assert_eq!(store.acquire(&page("pp-other",8),&a).unwrap().read().unwrap(),vec![7,7]);
    assert!(store.acquire(&page("pp-other",8),&c).is_err());
    assert_eq!(store.acquire(&pp_page,&pp_slice).unwrap().read().unwrap(),vec![9,9]);
    assert!(store.acquire(&pp_page,&c).is_err());
    assert_eq!(store.acquire(&page("cp-model",10),&a).unwrap().read().unwrap(),vec![5,6]);
    assert!(store.acquire(&page("cp-model",10),&c).is_err());
}

#[test]
fn automatic_offload_accepts_replicated_cp_kv_without_merging_heads() {
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let full=spec(&["h0","h1"]);
    let a=register(&transport,&store,"cp-replica-a",&full);
    let b=register(&transport,&store,"cp-replica-b",&full);
    let cpu=register(&transport,&store,"cp-replica-cpu",&full);let expected=oracle(&full);
    drop(block_on(store.initialize(&page(),&a,&expected)).unwrap());
    drop(block_on(store.reshard(&ReshardRequest {sources:vec![(page(),a.clone())],
        targets:vec![(page(),b.clone())]})).unwrap());
    let other=PageIdentity {page_id:9,..page()};
    drop(block_on(store.initialize(&other,&a,&expected)).unwrap());
    let scheduler=PhysicalTransfers::new(21,store.clone(),TransferLimits {
        workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1<<20,aging_ms:100}).unwrap();
    let tiers=TierMaintenance::new(vec![]).unwrap();
    tiers.add_merge_policies(vec![LayoutMergePolicy {watermark_enabled:true,template:page(),
        sources:vec![vec![("kv".into(),a.clone())],vec![("kv".into(),b.clone())]],
        targets:vec![("kv".into(),cpu.clone())],high_percent:20,low_percent:10,batch_pages:4}]).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        tiers.tick(&scheduler).unwrap();
        if store.acquire(&page(),&cpu).is_ok() && store.acquire(&page(),&a).is_ok()
            && store.acquire(&page(),&b).is_ok() {break;}
        assert!(Instant::now()<deadline,"replicated CP offload did not complete");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(store.acquire(&page(),&cpu).unwrap().read().unwrap(),expected);
    assert!(store.acquire(&other,&cpu).is_err());
    assert_eq!(store.acquire(&other,&a).unwrap().read().unwrap(),expected);
    for target in [a,b] {
        block_on(store.evict(&page(),&target)).unwrap();
        let restored=block_on(store.reshard(&ReshardRequest {sources:vec![(page(),cpu.clone())],
            targets:vec![(page(),target)]})).unwrap();
        assert_eq!(restored[0].read().unwrap(),expected);
    }
}

#[test]
fn singleton_dp_routes_share_one_canonical_target_and_restore_other_dp() {
    let transport=Arc::new(LocalTransport::default());
    let store=Arc::new(ReplicaStore::new(transport.clone()));
    let layout=spec(&["h0","h1"]);
    let dp0=register(&transport,&store,"single-dp0",&layout);
    let dp1=register(&transport,&store,"single-dp1",&layout);
    let cpu=register(&transport,&store,"shared-canonical",&layout);let expected=oracle(&layout);
    drop(block_on(store.initialize(&page(),&dp0,&expected)).unwrap());
    let scheduler=PhysicalTransfers::new(31,store.clone(),TransferLimits {
        workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1<<20,aging_ms:100}).unwrap();
    let tiers=TierMaintenance::new(vec![]).unwrap();
    tiers.add_merge_policies([&dp0,&dp1].into_iter().map(|source|LayoutMergePolicy {
        watermark_enabled:true,template:page(),sources:vec![vec![("kv".into(),source.clone())]],
        targets:vec![("kv".into(),cpu.clone())],high_percent:20,low_percent:10,batch_pages:4}).collect()).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        tiers.tick(&scheduler).unwrap();
        if store.acquire(&page(),&cpu).is_ok() {break;}
        assert!(Instant::now()<deadline,"singleton canonical offload stalled");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(store.acquire(&page(),&cpu).unwrap().read().unwrap(),expected);
    block_on(store.evict(&page(),&dp0)).unwrap();
    let held=store.acquire(&page(),&cpu).unwrap();
    let restored=block_on(store.reshard(&ReshardRequest {
        sources:vec![(page(),cpu.clone())],targets:vec![(page(),dp1.clone())]})).unwrap();
    assert_eq!(restored[0].read().unwrap(),expected);
    assert_eq!(held.read().unwrap(),expected);
    assert_eq!(transport.pool_usage(&cpu.location).unwrap().available,3);
}

#[test]
fn pipeline_component_subsets_merge_only_with_complete_layout_coverage() {
    let transport=Arc::new(LocalTransport::default());
    let store=Arc::new(ReplicaStore::new(transport.clone()));let mut sources=Vec::new();let mut targets=Vec::new();let mut expected=Vec::new();
    for (index,component) in ["layer0.k","layer1.k"].into_iter().enumerate() {
        let mut layout=spec(&["h0"]);layout.sub_axes=vec![vec![component.into()]];
        let bytes=12;
        let mut pair=Vec::new();
        for suffix in ["stage","shared"] {
            let key=key(&format!("{component}-{suffix}"));
            transport.register_location(key.location.clone(),4,bytes).unwrap();
            store.register_component_layout(key.layout.clone(),component.into(),layout.clone()).unwrap();
            pair.push(key);
        }
        let identity=PageIdentity {component:component.into(),..page()};
        let payload=vec![index as u8+1;bytes];
        drop(block_on(store.initialize(&identity,&pair[0],&payload)).unwrap());
        sources.push(vec![(component.into(),pair[0].clone())]);
        targets.push((component.into(),pair[1].clone()));
        expected.push((identity,pair[1].clone(),payload));
    }
    let policy=LayoutMergePolicy {watermark_enabled:true,template:page(),sources,targets,
        high_percent:20,low_percent:10,batch_pages:4};
    let tiers=TierMaintenance::new(vec![]).unwrap();
    let mut missing=policy.clone();missing.sources.pop();
    assert!(tiers.add_merge_policies(vec![missing]).is_err());
    tiers.add_merge_policies(vec![policy]).unwrap();
    let scheduler=PhysicalTransfers::new(32,store.clone(),TransferLimits {
        workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1<<20,aging_ms:100}).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        tiers.tick(&scheduler).unwrap();
        if expected.iter().all(|(id,key,_)|store.acquire(id,key).is_ok()) {break;}
        assert!(Instant::now()<deadline,"disjoint pipeline component merge stalled");
        std::thread::sleep(Duration::from_millis(5));
    }
    for (id,key,payload) in expected {assert_eq!(store.acquire(&id,&key).unwrap().read().unwrap(),payload);}
}

#[test]
fn watermark_rotates_more_than_sixteen_merge_routes() {
    let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
    let layout=|head:&[&str]| LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![head.iter().map(|v|v.to_string()).collect()],
        tensor:TensorSchema {page_size:1,mid_shape:vec![],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
    let mut policies=Vec::new();let mut expected=Vec::new();
    for index in 0..17 {
        let page=PageIdentity {parameter:format!("resource-{index}").into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:1};let register=|suffix:&str,heads:&[&str]| {
            let key=key(&format!("rotate-{index}-{suffix}"));
            transport.register_location(key.location.clone(),2,heads.len()).unwrap();
            store.register_component_layout(key.layout.clone(),"kv".into(),layout(heads)).unwrap();key
        };
        let a=register("a",&["a"]);let b=register("b",&["b"]);let cpu=register("cpu",&["a","b"]);
        let seed=register("seed",&["a","b"]);
        drop(block_on(store.initialize(&page,&seed,&[1,2])).unwrap());
        drop(block_on(store.reshard(&ReshardRequest {sources:vec![(page.clone(),seed)],
            targets:vec![(page.clone(),a.clone()),(page.clone(),b.clone())]})).unwrap());
        policies.push(LayoutMergePolicy {watermark_enabled:true,template:page.clone(),sources:vec![vec![("kv".into(),a)],vec![("kv".into(),b)]],
            targets:vec![("kv".into(),cpu.clone())],high_percent:1,low_percent:0,batch_pages:1});
        expected.push((page,cpu));
    }
    let scheduler=PhysicalTransfers::new(30,store.clone(),TransferLimits {workers:2,capacity:32,reserved_demand:2,max_records:64,max_active_bytes:1<<20,aging_ms:100}).unwrap();
    let tiers=TierMaintenance::new(vec![]).unwrap();tiers.add_merge_policies(policies).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        tiers.tick(&scheduler).unwrap();
        if expected.iter().all(|(page,key)|store.acquire(page,key).is_ok()) {break;}
        assert!(Instant::now()<deadline,"later merge route was starved");std::thread::sleep(Duration::from_millis(5));
    }
    for (page,key) in expected {assert_eq!(store.acquire(&page,&key).unwrap().read().unwrap(),[1,2]);}
}
