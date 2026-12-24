//! Real local metadata, original canonical claims and Host/File free. The
//! baseline harness changes only where the identical owned retirement is polled.
use super::*;
use crate::{global_param::{local_transport::LocalTransport,metadata::redis::RedisMetadata},
    memory::{Completion,FileDurability,StorageMedium}};
use std::{sync::{Mutex,atomic::{AtomicUsize,Ordering}},time::{Duration,Instant}};

struct ObservedMetadata {inner:RedisMetadata,io_polls:AtomicUsize,withdrawals:AtomicUsize}
impl ObservedMetadata {
    fn observe(&self) {self.withdrawals.fetch_add(1,Ordering::Relaxed);
        if tokio::runtime::Handle::try_current().is_ok() {self.io_polls.fetch_add(1,Ordering::Relaxed);}}
}
#[async_trait::async_trait]
impl ReplicaMetadata for ObservedMetadata {
    async fn publish(&self,p:&PageIdentity,k:&ReplicaKey,a:&Allocation)->Result<()> {
        ReplicaMetadata::publish(&self.inner,p,k,a).await
    }
    async fn publish_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
        ReplicaMetadata::publish_batch(&self.inner,rows).await
    }
    async fn publish_requests(&self,requests:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
        ReplicaMetadata::publish_requests(&self.inner,requests).await
    }
    async fn withdraw(&self,p:&PageIdentity,k:&ReplicaKey,a:&Allocation)->Result<()> {
        self.observe();ReplicaMetadata::withdraw(&self.inner,p,k,a).await
    }
    async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
        self.observe();ReplicaMetadata::withdraw_batch(&self.inner,rows).await
    }
}
struct Fixture {store:ReplicaStore,transport:Arc<LocalTransport>,metadata:Arc<ObservedMetadata>,
    keys:Vec<ReplicaKey>,locations:Vec<Location>,_directory:tempfile::TempDir}
fn identity(page_id:u64,index:usize)->PageIdentity {
    PageIdentity {parameter:"retirement-readiness".into(),revision:"r".into(),schema:"s".into(),
        component:format!("field-{index}").into(),page_id}
}
impl Fixture {
    async fn new(width:usize,file:bool)->Self {
        let directory=tempfile::tempdir().unwrap();let transport=Arc::new(LocalTransport::default());
        let locations=(0..width).map(|i|Location {endpoint:"local".into(),epoch:1,pool:format!("pool-{i}"),
            storage:if file {StorageMedium::File {volume:"test".into()}}else{StorageMedium::Host {numa:None,pinned:false}}}).collect::<Vec<_>>();
        for location in &locations {
            if file {transport.register_temporary_file_location(location.clone(),directory.path(),18,8,FileDurability::SyncData).unwrap();}
            else {transport.register_location(location.clone(),18,8).unwrap();}
        }
        transport.bind_aligned_group(&locations).unwrap();
        let keys=locations.iter().map(|location|ReplicaKey {layout:"full".into(),location:location.clone()}).collect::<Vec<_>>();
        let inner=RedisMetadata::new_local("retirement-readiness").unwrap();
        inner.configure(&identity(0,0),vec!["full".into()],vec![vec!["full".into()]]).await.unwrap();
        inner.heartbeat(&identity(0,0),"local",1,60_000).await.unwrap();
        let metadata=Arc::new(ObservedMetadata {inner,io_polls:AtomicUsize::new(0),withdrawals:AtomicUsize::new(0)});
        let store=ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone()));let allocations=transport.allocate_aligned_group(&locations.iter().map(|l|(l.clone(),8,18)).collect::<Vec<_>>()).unwrap();
        for first in [0,9] {
            let rows=(first..first+9).flat_map(|page|keys.iter().enumerate().map(|(i,key)| {
                let allocation=allocations[i][page].clone();
                assert!(matches!(transport.write_replica(&allocation,&[page as u8;8]),Completion::Complete));
                (identity(page as u64,i),key.clone(),allocation)
            }).collect::<Vec<_>>()).collect::<Vec<_>>();
            drop(store.adopt_completed(&rows,||{}).await.unwrap());
        }
        Self {store,transport,metadata,keys,locations,_directory:directory}
    }
    fn claim(&self,first:u64)->RetirementClaim {
        self.store.claim_retirement_slots(&(first..first+9).map(|id|identity(id,0)).collect::<Vec<_>>(),
            &self.keys[0],&self.locations,None).unwrap()
    }
    async fn verify_freed(&self) {
        for key in &self.keys {assert_eq!(self.transport.pool_usage(&key.location).unwrap().available,18);}
        for id in 0..18 {for (i,key) in self.keys.iter().enumerate() {
            assert!(self.store.acquire(&identity(id,i),key).is_err());
        }}
        let pages=(0..18).flat_map(|id|(0..self.keys.len()).map(move|i|identity(id,i))).collect::<Vec<_>>();
        for chunk in pages.chunks(256) {assert!(self.metadata.inner.query_ready_batch(chunk).await.unwrap().iter().all(Vec::is_empty));}
        assert_eq!(self.metadata.withdrawals.load(Ordering::Relaxed),2);
    }
}
#[test]
fn local_host_file_retirement_cpu_does_not_run_on_readiness_workers() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {for width in [1,27] {
            let f=Fixture::new(width,file).await;
            for first in [0,9] {f.claim(first).retire().await.unwrap();}
            f.verify_freed().await;
            assert_eq!(f.metadata.io_polls.load(Ordering::Relaxed),0);
        }}
    });
}
#[test]
#[ignore="interleaved actual canonical retirement/metadata/free vs IO readiness latency"]
fn retirement_readiness_local_cost() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {for width in [1,27] {for trial in 0..6 {
            for native in if trial%2==0 {[false,true]}else{[true,false]} {
                let f=Fixture::new(width,file).await;
                let (entered,started)=std::sync::mpsc::channel();let mut pending=Vec::new();
                let elapsed=Arc::new(Mutex::new(Vec::new()));
                for first in [0,9] {
                    let claim=f.claim(first);let entered=entered.clone();let elapsed=elapsed.clone();
                    let work=async move {
                        entered.send(()).unwrap();let began=Instant::now();
                        let result=if native {claim.retire().await}else{claim.finish(Instant::now()).await};
                        elapsed.lock().unwrap().push(began.elapsed().as_secs_f64()*1000.);result
                    };
                    pending.push(if native {omni_native_runtime::task::submit_owned(work).unwrap()}
                        else {omni_native_runtime::io::submit(work).unwrap()});
                }
                for _ in 0..2 {started.recv_timeout(Duration::from_secs(10)).unwrap();}
                let began=Instant::now();
                let readiness=omni_native_runtime::io::submit(async move {began.elapsed()}).unwrap().await.unwrap();
                for work in pending {work.await.unwrap().unwrap();}
                f.verify_freed().await;
                assert_eq!(f.metadata.io_polls.load(Ordering::Relaxed),if native {0}else{2});
                eprintln!("RETIREMENT_READINESS file={file} width={width} trial={trial} native={native} readiness_ms={:.6} retire_mean_ms={:.6}",
                    readiness.as_secs_f64()*1000.,elapsed.lock().unwrap().iter().sum::<f64>()/2.);
            }
        }}}
    });
}
