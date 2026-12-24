use super::*;
use crate::{Transport,global_param::local_transport::LocalTransport,memory::{Location,StorageMedium,FileDurability,Completion}};
fn location(name:&str,storage:StorageMedium)->Location {Location {endpoint:"local".into(),epoch:1,pool:name.into(),storage}}
fn host(name:&str)->Location {location(name,StorageMedium::Host {numa:None,pinned:false})}
fn gpu(name:&str)->Location {location(name,StorageMedium::Device {device:std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("explicit CUDA ordinal").parse().unwrap()})}
fn complete(c:Completion) {assert!(matches!(c,Completion::Complete),"{c:?}");}
#[test]
fn real_gpu_watermark_aligned_group_cascades_through_host_to_ssd() {
    let transport=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();
    let keys=|tier:&str|[0,1].map(|i|ReplicaKey {layout:"model".into(),location:match tier {
        "gpu"=>gpu(&format!("gpu-layer{i}")),"host"=>host(&format!("host-layer{i}")),
        _=>location(&format!("ssd-layer{i}"),StorageMedium::File {volume:"ssd".into()})}});
    let hot=keys("gpu");let warm=keys("host");let cold=keys("ssd");
    for k in &hot {transport.register_device_location(k.location.clone(),5,4096).unwrap();}
    for k in &warm {transport.register_location(k.location.clone(),5,4096).unwrap();}
    for k in &cold {transport.register_temporary_file_location(k.location.clone(),dir.path(),9,4096,FileDurability::SyncData).unwrap();}
    for group in [&hot,&warm,&cold] {for k in group {transport.reserve_pool_prefix(&k.location,1).unwrap();}transport.bind_aligned_group(&group.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();}
    let store=Arc::new(ReplicaStore::new(transport.clone()));let page=|id,component:usize|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:format!("layer{component}").into(),page_id:id};
    for (base,group) in [(0,&hot),(4,&warm)] {
        let allocations=transport.allocate_aligned_group(&group.iter().map(|k|(k.location.clone(),4096,4)).collect::<Vec<_>>()).unwrap();let mut rows=Vec::new();
        for i in 0..2 {for j in 0..4 {let a=allocations[i][j].clone();complete(transport.write_replica(&a,&vec![(base+j+i*40) as u8;4096]));rows.push((page((base+j) as u64,i),group[i].clone(),a));}}
        drop(omni_native_runtime::task::block_on(store.adopt_completed(&rows,||{})).unwrap());
    }
    let held=store.acquire(&page(0,0),&hot[0]).unwrap();
    let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:65536,aging_ms:100}).unwrap();
    let mut policies=Vec::new();for i in 0..2 {for (source,target) in [(&hot[i],&warm[i]),(&warm[i],&cold[i])] {policies.push(TierPolicy {watermark_enabled:true,source:source.clone(),target:target.clone(),high_percent:75,low_percent:25,batch_pages:1});}}
    let tiers=TierMaintenance::new(policies).unwrap();let deadline=Instant::now()+Duration::from_secs(10);
    loop {tiers.tick(&scheduler).unwrap();if transport.pool_usage(&cold[0].location).unwrap().available==4 && !scheduler.active() {break;}
        assert!(Instant::now()<deadline,"Host backup stalled");std::thread::sleep(Duration::from_millis(2));}
    for k in hot.iter().chain(&warm) {assert_eq!(transport.pool_usage(&k.location).unwrap().available,0);}
    // Actual eviction frees only already backed Host groups. Watermark can now
    // back up GPU pages, still retaining every GPU source component.
    for id in 4..8 {omni_native_runtime::task::block_on(store.evict(&page(id,0),&warm[0])).unwrap();}
    loop {tiers.tick(&scheduler).unwrap();if transport.pool_usage(&cold[0].location).unwrap().available==1 && !scheduler.active() {break;}
        assert!(Instant::now()<deadline,"GPU backup cascade stalled");std::thread::sleep(Duration::from_millis(2));}
    assert_eq!(held.read().unwrap(),vec![0;4096]);
    for k in &hot {assert_eq!(transport.pool_usage(&k.location).unwrap().available,0);}
    for id in 1..8 {for i in 0..2 {let lease=store.acquire(&page(id,i),&cold[i]).unwrap();assert_eq!(lease.read().unwrap(),vec![id as u8+i as u8*40;4096]);}}
}
