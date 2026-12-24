//! Reproducible local IO accounting through the real watermark/copy scheduler.
//! Run unchanged on baseline and candidate; no model or benchmark identities
//! enter runtime selection. Timing is diagnostic, copy bytes are exact.
use omni_native_runtime::task::block_on;
use omni_flow_data_flow_v2::{Transport,Result,types::TransferKind,global_param::{local_transport::LocalTransport,replicas::*,transfers::*},memory::{PoolUsage,CapacityEvents}};
use std::{sync::{Arc,atomic::{AtomicUsize,Ordering}},time::{Instant,Duration}};
struct Counted {local:Arc<LocalTransport>,bytes:AtomicUsize}
impl Transport for Counted {
    fn capacity_events(&self)->Option<Arc<CapacityEvents>> {self.local.capacity_events()}
    fn pool_usage(&self,l:&Location)->Result<PoolUsage> {self.local.pool_usage(l)}
    fn allocate_replica(&self,l:&Location,b:usize)->Result<Allocation> {self.local.allocate_replica(l,b)}
    fn allocate_replicas(&self,l:&Location,b:usize,n:usize)->Result<Vec<Allocation>> {self.local.allocate_replicas(l,b,n)}
    fn allocate_requests(&self,l:&Location,b:usize,counts:&[usize])->Result<Vec<Result<Vec<Allocation>>>> {self.local.allocate_requests(l,b,counts)}
    fn free_replicas(&self,allocations:&[Allocation])->Result<()> {self.local.free_replicas(allocations)}
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.local.free_group(allocations)}
    fn free_replica(&self,a:&Allocation)->Result<()> {self.local.free_replica(a)}
    fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
    fn read_replica(&self,a:&Allocation)->Result<Vec<u8>> {self.local.read_replica(a)}
    fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        self.bytes.fetch_add(copies.iter().map(|(source,_)|source.bytes).sum(),Ordering::Relaxed);
        self.local.clone().copy_replicas_async(copies)
    }
}
#[test]
#[ignore="local A/B IO accounting; run with --ignored --nocapture"]
fn watermark_followed_by_warm_reads() {block_on(async {
    for page_bytes in [4096,1024*1024] {for iteration in 0..5 {
        let backend=Arc::new(Counted {local:Arc::new(LocalTransport::default()),bytes:AtomicUsize::new(0)});
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let cold=key("cold");
        for k in [&hot,&cold] {backend.local.register_location(k.location.clone(),16,page_bytes).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        for id in 0..12 {drop(store.initialize(&page(id),&hot,&vec![id as u8;page_bytes]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:32,reserved_demand:2,max_records:64,max_active_bytes:page_bytes*16,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold.clone(),high_percent:75,low_percent:25,batch_pages:4}]).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);let mut quiet=0;
        while quiet<20 {
            let tick=tiers.tick(&scheduler).unwrap();
            quiet=if tick.queued==0 && tick.pending==0 {quiet+1} else {0};
            assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(2));
        }
        assert!((0..12).filter(|id|store.acquire(&page(*id),&cold).is_ok()).count()>=8,"must exercise real successful backups");
        let backup_bytes=backend.bytes.load(Ordering::Relaxed);let start=Instant::now();let mut misses=0;
        for id in 0..12 {
            if store.acquire(&page(id),&hot).is_err() {
                misses+=1;let token=scheduler.submit(TransferPlan {page:page(id),source:cold.clone(),target:hot.clone(),kind:TransferKind::Demand,retire_source:false,queue_timeout:None}).unwrap();
                loop {match scheduler.status(token).unwrap() {
                    TransferStatus::Complete {..}=>break,
                    TransferStatus::Failed {error,..}=>panic!("{error}"),
                    _=>{assert!(Instant::now()<deadline);std::thread::yield_now();}
                }}
                scheduler.forget(token).unwrap();
            }
            assert_eq!(store.acquire(&page(id),&hot).unwrap().read().unwrap(),vec![id as u8;page_bytes]);
        }
        let reload_bytes=backend.bytes.load(Ordering::Relaxed)-backup_bytes;
        assert_eq!(reload_bytes,misses*page_bytes);
        println!("BENEFIT {{\"page_bytes\":{page_bytes},\"iteration\":{iteration},\"read_pages\":12,\"misses\":{misses},\"backup_bytes\":{backup_bytes},\"reload_bytes\":{reload_bytes},\"read_us\":{}}}",start.elapsed().as_micros());
    }}
})}
