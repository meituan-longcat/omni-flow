//! Real local-ledger withdrawal and physical Host/File free. Gates below only
//! control test IO completion; production has no delay or alternate lifecycle.
use super::*;
use crate::{Transport,global_param::{local_transport::LocalTransport,
    metadata::{ReplicaMetadata,Publication,redis::RedisMetadata}},
    memory::{Allocation,Completion,Location,StorageMedium,FileDurability}};
use std::sync::atomic::{AtomicBool,AtomicUsize};
struct Gate {enabled:AtomicBool,opened:AtomicBool,fail_once:AtomicBool,active:AtomicUsize,peak:AtomicUsize,
    entered:std::sync::mpsc::Sender<usize>,changed:omni_native_runtime::io::Notify}
impl Gate {
    async fn before(&self,rows:usize)->Result<()> {
        let active=self.active.fetch_add(1,Ordering::AcqRel)+1;self.peak.fetch_max(active,Ordering::AcqRel);
        self.entered.send(rows).ok();
        while self.enabled.load(Ordering::Acquire) && !self.opened.load(Ordering::Acquire) {
            let changed=self.changed.notified();if self.opened.load(Ordering::Acquire) {break;}changed.await;
        }
        self.active.fetch_sub(1,Ordering::AcqRel);
        if self.fail_once.swap(false,Ordering::AcqRel) {return Err(DataFlowError::Busy("test refused original withdrawal".into()));}
        Ok(())
    }
    fn open(&self) {self.opened.store(true,Ordering::Release);self.changed.notify_waiters();}
}
struct Metadata {inner:RedisMetadata,gate:Arc<Gate>}
#[async_trait::async_trait]
impl ReplicaMetadata for Metadata {
    async fn publish(&self,p:&PageIdentity,k:&ReplicaKey,a:&Allocation)->Result<()> {ReplicaMetadata::publish(&self.inner,p,k,a).await}
    async fn publish_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {ReplicaMetadata::publish_batch(&self.inner,rows).await}
    async fn publish_requests(&self,rows:&[Publication])->Result<Vec<Result<()>>> {ReplicaMetadata::publish_requests(&self.inner,rows).await}
    async fn withdraw(&self,p:&PageIdentity,k:&ReplicaKey,a:&Allocation)->Result<()> {self.gate.before(1).await?;ReplicaMetadata::withdraw(&self.inner,p,k,a).await}
    async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {self.gate.before(rows.len()).await?;ReplicaMetadata::withdraw_batch(&self.inner,rows).await}
}
fn identity(id:u64,field:usize)->PageIdentity {PageIdentity {parameter:"shared-retirement-pipeline".into(),revision:"r".into(),schema:"s".into(),component:format!("field-{field}").into(),page_id:id}}
struct Fixture {store:Arc<ReplicaStore>,transport:Arc<LocalTransport>,metadata:Arc<Metadata>,locations:Vec<Location>,keys:Vec<ReplicaKey>,
    entered:std::sync::mpsc::Receiver<usize>,slots:usize,_directory:tempfile::TempDir}
impl Fixture {
    async fn new(fields:usize,file:bool,slots:usize,gated:bool,fail:bool)->Self {
        let directory=tempfile::tempdir().unwrap();let transport=Arc::new(LocalTransport::default());
        let locations=(0..fields).map(|i|Location {endpoint:"local".into(),epoch:1,pool:format!("pipeline-{i}"),
            storage:if file {StorageMedium::File {volume:"test".into()}}else{StorageMedium::Host {numa:None,pinned:false}}}).collect::<Vec<_>>();
        for location in &locations {
            if file {transport.register_temporary_file_location(location.clone(),directory.path(),slots,8,FileDurability::SyncData).unwrap();}
            else {transport.register_location(location.clone(),slots,8).unwrap();}
        }
        transport.bind_aligned_group(&locations).unwrap();
        let keys=locations.iter().map(|location|ReplicaKey {layout:"full".into(),location:location.clone()}).collect::<Vec<_>>();
        let inner=RedisMetadata::new_local("shared-retirement-pipeline").unwrap();
        inner.configure(&identity(0,0),vec!["full".into()],vec![vec!["full".into()]]).await.unwrap();
        inner.heartbeat(&identity(0,0),"local",1,60_000).await.unwrap();
        let (sent,entered)=std::sync::mpsc::channel();let gate=Arc::new(Gate {enabled:AtomicBool::new(gated),opened:AtomicBool::new(false),fail_once:AtomicBool::new(fail),active:AtomicUsize::new(0),peak:AtomicUsize::new(0),entered:sent,changed:omni_native_runtime::io::Notify::new()});
        let metadata=Arc::new(Metadata {inner,gate});let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));let allocations=transport.allocate_aligned_group(&locations.iter().map(|l|(l.clone(),8,slots)).collect::<Vec<_>>()).unwrap();
        let bound=(256/fields).max(1);
        for first in (0..slots).step_by(bound) {
            let rows=(first..(first+bound).min(slots)).flat_map(|page|keys.iter().enumerate().map(|(i,key)| {
                let allocation=allocations[i][page].clone();assert!(matches!(transport.write_replica(&allocation,&[page as u8;8]),Completion::Complete));
                (identity(page as u64,i),key.clone(),allocation)
            }).collect::<Vec<_>>()).collect::<Vec<_>>();
            drop(store.adopt_completed(&rows,||{}).await.unwrap());
        }
        Self {store,transport,metadata,locations,keys,entered,slots,_directory:directory}
    }
    async fn verify(&self,available:usize) {
        for location in &self.locations {assert_eq!(self.transport.pool_usage(location).unwrap().available,available);}
        let pages=(0..self.slots).flat_map(|id|(0..self.keys.len()).map(move|i|identity(id as u64,i))).collect::<Vec<_>>();
        let mut ready=0;
        for batch in pages.chunks(256) {ready+=self.metadata.inner.query_ready_batch(batch).await.unwrap().iter().filter(|rows|!rows.is_empty()).count();}
        assert_eq!(ready,(self.slots-available)*self.keys.len());
    }
}
#[test]
fn bounded_pipeline_host_file_preserves_readers_guards_and_exact_deficit() {omni_native_runtime::task::block_on(async {
    for file in [false,true] {for fields in [1,2,27] {
        let slots=2*(256/fields)+2;let f=Fixture::new(fields,file,slots,false,false).await;
        let reader=f.store.acquire(&identity(0,0),&f.keys[0]).unwrap();let holder=f.store.protect_session_page("holder",&identity(1,0)).unwrap();
        reclaim_capacity_group(&f.store,&f.keys[0],&f.locations,slots-2,slots-2,&HashSet::new(),false,false,4).await;
        f.verify(slots-2).await;assert_eq!(reader.read().unwrap(),[0;8]);
        assert!(f.store.acquire(&identity(1,0),&f.keys[0]).is_ok());drop(holder);drop(reader);
    }}
});}
#[test]
fn bounded_pipeline_refusal_waits_for_all_admitted_withdrawals_before_fallback() {omni_native_runtime::task::block_on(async {
    let per_wave=(crate::global_param::replicas::MAX_EVICTION_ROWS/27).max(1);
    let slots=per_wave*2+2;
    let deficit=per_wave*2;
    let f=Fixture::new(27,false,slots,true,true).await;let store=f.store.clone();let key=f.keys[0].clone();let locations=f.locations.clone();
    let work=omni_native_runtime::task::submit_owned(async move {reclaim_capacity_group(&store,&key,&locations,deficit,deficit,&HashSet::new(),false,false,2).await;}).unwrap();
    for _ in 0..2 {assert!(f.entered.recv_timeout(Duration::from_secs(5)).unwrap()<=crate::global_param::replicas::MAX_EVICTION_ROWS);}
    assert_eq!(f.metadata.gate.peak.load(Ordering::Acquire),2);assert_eq!(f.transport.pool_usage(&f.locations[0]).unwrap().available,0);
    assert!(!work.is_ready(),"a refusal or caller wake cannot skip another original IO fence");
    f.metadata.gate.open();work.await.unwrap();f.verify(deficit).await;
});}
#[test]
fn eager_retirement_submission_survives_unpolled_observer_drop() {omni_native_runtime::task::block_on(async {
    let f=Fixture::new(27,false,20,true,false).await;
    let protected=HashSet::new();let mut cursor=f.store.reclaim_cursor(&f.keys[0],&f.locations,&protected,false).await.unwrap();
    let batch=cursor.claim_next_batch(9,&f.locations).await;assert_eq!(batch.len(),9);
    let observer=batch.submit();assert_eq!(f.entered.recv_timeout(Duration::from_secs(5)).unwrap(),243);
    drop(observer);assert_eq!(f.transport.pool_usage(&f.locations[0]).unwrap().available,0);
    f.metadata.gate.open();
    for _ in 0..1000 {if f.transport.pool_usage(&f.locations[0]).unwrap().available==9 {break;}omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();}
    f.verify(9).await;
});}
#[test]
#[ignore="actual local-ledger Host/File retired-slot phase AB; no model/GPU throughput claim"]
fn bounded_retirement_pipeline_local_cost() {omni_native_runtime::task::block_on(async {
    for file in [false,true] {for fields in [1,27] {for trial in 0..6 {for width in if trial%2==0 {[1,4]}else{[4,1]} {
        let f=Fixture::new(fields,file,70,false,false).await;let reader=f.store.acquire(&identity(0,0),&f.keys[0]).unwrap();let holder=f.store.protect_session_page("holder",&identity(1,0)).unwrap();
        let began=Instant::now();let cpu=process_cpu_ns();reclaim_capacity_group(&f.store,&f.keys[0],&f.locations,68,68,&HashSet::new(),false,false,width).await;
        let wall=began.elapsed().as_secs_f64()*1000.;let cpu=(process_cpu_ns()-cpu) as f64/1e6;
        f.verify(68).await;assert_eq!(reader.read().unwrap(),[0;8]);drop(holder);drop(reader);
        eprintln!("RETIREMENT_PIPELINE file={file} fields={fields} trial={trial} width={width} slots=68 wall_ms={wall:.6} cpu_ms={cpu:.6}");
    }}}}
});}
fn process_cpu_ns()->u64 {let mut t=libc::timespec {tv_sec:0,tv_nsec:0};assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID,&mut t)},0);t.tv_sec as u64*1_000_000_000+t.tv_nsec as u64}
