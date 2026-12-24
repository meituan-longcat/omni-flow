//! Ownership-only oracle and manual CPU experiment over the production inventory.
use super::*;
use crate::{global_param::{local_transport::LocalTransport,replicas::{ReplicaKey,Location,StorageMedium}},
    lifecycle::OwnerToken};
use std::sync::atomic::AtomicBool;

fn scope()->Arc<RequestScope> {
    Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))))
}
fn pages(count:usize)->Vec<PageIdentity> {
    (0..count).map(|row|PageIdentity {parameter:"ownership.parameter".into(),revision:"revision".into(),
        schema:"schema".into(),component:format!("field.{}",row%27).into(),page_id:(row/27) as u64}).collect()
}
fn local(file:bool,capacity:usize)->(Arc<LocalTransport>,ReplicaKey,tempfile::TempDir) {
    let transport=Arc::new(LocalTransport::default());let directory=tempfile::tempdir().unwrap();
    let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),
        storage:if file {StorageMedium::File {volume:"fixture".into()}}else{StorageMedium::Host {numa:None,pinned:false}}}};
    if file {transport.register_temporary_file_location(key.location.clone(),directory.path(),capacity,8,
        crate::memory::FileDurability::SyncData).unwrap();}else{transport.register_location(key.location.clone(),capacity,8).unwrap();}
    (transport,key,directory)
}
fn hosts(metadata:&RedisMetadata,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,count:usize,primary:bool) {
    for index in 0..count {
        let name=format!("host.{index}");metadata.note_session_pages(&name,scope,store,std::iter::empty::<PageIdentity>()).unwrap();
        metadata.host_record(&(1,1,1,name)).unwrap().lock().primary=primary;
    }
}
fn snapshot(metadata:&RedisMetadata)->Vec<(String,Vec<(PageIdentity,bool)>)> {
    let entries=metadata.hosts.lock().entries.iter().map(|(key,host)|(key.3.clone(),host.clone())).collect::<Vec<_>>();
    entries.into_iter().map(|(name,host)| {
        let mut rows=host.lock().pages.iter_owned().map(|(page,entry)|(page,entry.guard.is_some())).collect::<Vec<_>>();
        rows.sort_unstable();(name,rows)
    }).collect()
}
// Exact old lazy dispatch, calling the production borrowed inventory path.
// The new path changes only which final adapter owns the descriptor vector.
fn old_lazy(metadata:&RedisMetadata,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,
    materialize:&mut dyn FnMut()->Vec<PageIdentity>)->Result<()> {
    let names=metadata.hosts.lock().entries.range(scope_range(scope)).map(|(key,_)|key.3.clone()).collect::<Vec<_>>();
    if !names.is_empty() {let pages=materialize();for name in names {metadata.note_session_pages(&name,scope,store,pages.iter())?;}}
    Ok(())
}
fn dispatch(owned:bool,metadata:&RedisMetadata,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,
    count:usize,materialize:&mut dyn FnMut()->Vec<PageIdentity>)->Result<()> {
    if owned {metadata.note_request_pages_lazy(scope,store,count,materialize)}else{old_lazy(metadata,scope,store,materialize)}
}

#[test]
fn owned_lazy_matches_borrowed_inventory_and_real_guards() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {for primary in [false,true] {for host_count in [0,1,3] {for warm in [false,true] {
            let mut results=Vec::new();
            for owned in [false,true] {
                let metadata=RedisMetadata::new_local("ownership-oracle").unwrap();let scope=scope();
                let (transport,key,_directory)=local(file,8);let store=Arc::new(ReplicaStore::new(transport));let pages=pages(8);
                if warm {for page in &pages {drop(store.initialize(page,&key,&[73;8]).await.unwrap());}}
                hosts(&metadata,&scope,&store,host_count,primary);
                let mut calls=0;
                for input in [pages[..4].to_vec(),pages[2..].to_vec(),vec![pages[0].clone();3]] {
                    dispatch(owned,&metadata,&scope,&store,input.len(),&mut ||{calls+=1;input.clone()}).unwrap();
                }
                assert_eq!(calls,if host_count==0 {0}else{3});
                results.push(snapshot(&metadata));
                if warm && host_count>0 && primary {
                    let reader=store.acquire(&pages[0],&key).unwrap();
                    assert!(store.evict(&pages[0],&key).await.is_err());
                    for index in 0..host_count {metadata.release_request_cache_protection(&format!("host.{index}"),&scope).unwrap();}
                    assert_eq!(reader.read().unwrap(),vec![73;8]);assert!(store.evict(&pages[0],&key).await.is_err());
                    drop(reader);store.evict(&pages[0],&key).await.unwrap();
                }
            }
            assert_eq!(results[0],results[1]);
        }}}}
    });
}

#[test]
fn owned_errors_keep_accepted_prefix_and_bounds() {
    for primary in [false,true] {for owned in [false,true] {
        let metadata=RedisMetadata::new_local("ownership-errors").unwrap();let scope=scope();
        let (transport,_key,_directory)=local(false,1);let store=Arc::new(ReplicaStore::new(transport));
        hosts(&metadata,&scope,&store,1,primary);let page=pages(1).pop().unwrap();
        let invalid=PageIdentity {parameter:"".into(),..page.clone()};
        let input=vec![page.clone(),page.clone(),invalid.clone(),PageIdentity {page_id:2,..page.clone()}];
        let result=dispatch(owned,&metadata,&scope,&store,input.len(),&mut ||input.clone());
        // Inactive inventory intentionally accepts pure descriptors without
        // canonical validation; primary inventory validates at protection time.
        if primary {assert!(matches!(result,Err(DataFlowError::Invalid(_))));assert_eq!(snapshot(&metadata)[0].1.len(),1);}else{result.unwrap();}
        metadata.release_request_cache_protection("host.0",&scope).unwrap();
        let host=metadata.host_record(&(1,1,1,"host.0".into())).unwrap();
        {let mut host=host.lock();for page_id in 0..65535 {host.pages.insert(PageIdentity {page_id,..page.clone()},HostPage {guard:None,resolved:None,bindings:Default::default()});}}
        let last=PageIdentity {page_id:65535,..page.clone()};let excess=PageIdentity {page_id:65536,..page.clone()};
        let input=vec![page.clone(),last.clone(),last.clone(),excess.clone()];
        assert!(matches!(dispatch(owned,&metadata,&scope,&store,input.len(),&mut ||input.clone()),Err(DataFlowError::Exhausted(_))));
        {let host=host.lock();assert_eq!(host.pages.len(),65536);assert!(host.pages.contains_key(&last));assert!(!host.pages.contains_key(&excess));assert_eq!(host.pages[&last].guard.is_some(),primary);}
        scope.cancel();let before=snapshot(&metadata);
        assert!(dispatch(owned,&metadata,&scope,&store,1,&mut ||vec![excess.clone()]).is_err());assert_eq!(snapshot(&metadata),before);
    }}
}

#[test]
fn owned_multi_host_preserves_first_error_and_materializer_cancellation() {
    for owned in [false,true] {for cancel in [false,true] {
        let metadata=RedisMetadata::new_local("ownership-order").unwrap();let scope=scope();
        let (transport,_key,_directory)=local(false,1);let store=Arc::new(ReplicaStore::new(transport));
        hosts(&metadata,&scope,&store,3,true);let page=pages(1).pop().unwrap();
        let invalid=PageIdentity {schema:"".into(),..page.clone()};
        let result=dispatch(owned,&metadata,&scope,&store,2,&mut ||{if cancel {scope.cancel();}vec![page.clone(),invalid.clone()]});
        if cancel {assert!(matches!(result,Err(DataFlowError::Cancelled)));}else{assert!(matches!(result,Err(DataFlowError::Invalid(_))));}
        let rows=snapshot(&metadata);assert_eq!(rows[0].1.len(),usize::from(!cancel));assert!(rows[1].1.is_empty());assert!(rows[2].1.is_empty());
    }}
}

#[test]
fn owned_adapter_keeps_host_inventory_limit_and_cancelled_creation() {
    for owned in [false,true] {
        let metadata=RedisMetadata::new_local("ownership-host-limit").unwrap();let scope=scope();
        let (transport,_key,_directory)=local(false,1);let store=Arc::new(ReplicaStore::new(transport));
        hosts(&metadata,&scope,&store,4096,false);let page=pages(1).pop().unwrap();
        let note=|name:&str|if owned {metadata.note_session_pages_owned(name,&scope,&store,vec![page.clone()])}
            else {metadata.note_session_pages(name,&scope,&store,[&page])};
        assert!(matches!(note("extra"),Err(DataFlowError::Exhausted(_))));
        note("host.0").unwrap();assert_eq!(metadata.hosts.lock().entries.len(),4096);
        scope.cancel();assert!(matches!(note("extra"),Err(DataFlowError::Cancelled)));
        assert!(metadata.host_record(&(1,1,1,"extra".into())).is_none());
    }
}

#[derive(Default)]
struct WithdrawalGate {entered:tokio::sync::Notify,resume:tokio::sync::Notify}
#[async_trait::async_trait]
impl crate::global_param::metadata::ReplicaMetadata for WithdrawalGate {
    async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&crate::memory::Allocation)->Result<()> {Ok(())}
    async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,crate::memory::Allocation)])->Result<()> {Ok(())}
    async fn publish_requests(&self,rows:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
        Ok(rows.iter().map(|_|Ok(())).collect())
    }
    async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&crate::memory::Allocation)->Result<()> {
        self.entered.notify_one();self.resume.notified().await;Ok(())
    }
    async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,crate::memory::Allocation)])->Result<()> {
        self.withdraw(&rows[0].0,&rows[0].1,&rows[0].2).await
    }
}

#[test]
fn owned_removing_failure_preserves_prefix_and_error_order() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {for owned in [false,true] {
            let metadata=RedisMetadata::new_local("ownership-removing").unwrap();let scope=scope();
            let (transport,key,_directory)=local(file,2);let gate=Arc::new(WithdrawalGate::default());
            let store=Arc::new(ReplicaStore::with_metadata(transport,Some(gate.clone())));let pages=pages(2);
            for page in &pages {drop(store.initialize(page,&key,&[73;8]).await.unwrap());}
            hosts(&metadata,&scope,&store,1,true);
            let retiring_store=store.clone();let retiring_key=key.clone();let retiring_page=pages[1].clone();
            let retirement=omni_native_runtime::task::submit_owned(async move {retiring_store.evict(&retiring_page,&retiring_key).await}).unwrap();
            gate.entered.notified().await;
            let input=vec![pages[0].clone(),pages[1].clone(),PageIdentity {parameter:"".into(),..pages[0].clone()}];
            let result=dispatch(owned,&metadata,&scope,&store,input.len(),&mut ||input.clone());
            // Always release the original physical operation before assertions.
            gate.resume.notify_one();retirement.await.unwrap().unwrap();
            assert!(matches!(result,Err(DataFlowError::Busy(_))),"Removing must precede the later invalid descriptor");
            assert_eq!(snapshot(&metadata)[0].1,vec![(pages[0].clone(),true)]);
        }}
    });
}

#[test]
#[ignore="manual metadata ownership CPU A/B only; no allocation, IO or E2E benefit claim"]
fn owned_inventory_metadata_cpu_ab() {
    use std::{hint::black_box,time::Instant};
    for file in [false,true] {for count in [108,1728,27648] {for primary in [false,true] {for host_count in [0,1,3] {for pattern in ["new","overlap","duplicate"] {
        let (transport,_key,_directory)=local(file,count);let store=Arc::new(ReplicaStore::new(transport));let pages=pages(count);
        // Warm real canonical locators identically outside both timed paths.
        drop(store.protect_session_pages("warmup",pages.iter()).unwrap());
        for round in 0..6 {for owned in [round%2==0,round%2!=0] {
            let metadata=RedisMetadata::new_local("ownership-cpu").unwrap();let scope=scope();hosts(&metadata,&scope,&store,host_count,primary);
            if pattern=="overlap" {metadata.note_request_pages(&scope,&store,&pages[..count/2]).unwrap();}
            let input=if pattern=="duplicate" {vec![pages[0].clone();count]}else{pages.clone()};
            let mut calls=0;let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
            dispatch(owned,&metadata,&scope,&store,count,&mut ||{calls+=1;input.clone()}).unwrap();
            let cpu_ns=crate::util::thread_cpu_ns()-cpu;let wall_ns=began.elapsed().as_nanos();
            assert_eq!(calls,usize::from(host_count>0));black_box(&metadata);
            println!("metadata_ownership_cpu file={file} rows={count} primary={primary} hosts={host_count} pattern={pattern} round={round} owned={owned} cpu_ns={cpu_ns} wall_ns={wall_ns}");
        }}
    }}}}}
}
#[test]
fn compact_retention_matches_owned_lazy_with_resolved_handles_duplicates_and_removing() {
    omni_native_runtime::task::block_on(async {
        for primary in [false, true] {
            let metadata = RedisMetadata::new_local("compact-retention").unwrap();
            let scope = scope();
            let (transport, key, _dir) = local(false, 16);
            let store = Arc::new(ReplicaStore::new(transport));let templates: Vec<PageIdentity> = (0..3).map(|c| PageIdentity {
                parameter: "compact.param".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: format!("c{c}").into(),
                page_id: 0}).collect();
            let mut leases = Vec::new();
            for t in &templates {
                for pid in [10u64, 20u64] {
                    let mut p = t.clone();
                    p.page_id = pid;
                    leases.push(store.initialize(&p, &key, &[7; 8]).await.unwrap());
                }
            }
            hosts(&metadata, &scope, &store, 1, primary);
            let ids = [10u64, 20, 30, 10];
            metadata.note_request_pages_compact(
                &scope,
                &store,
                &templates,
                &ids,
                false,
                &mut |t_idx, col_idx| (col_idx < 2).then(|| leases[t_idx * 2 + col_idx].resolved_page()),
            ).unwrap();
            let snap = snapshot(&metadata);
            assert_eq!(snap.len(), 1);
            assert_eq!(snap[0].1.len(), 9);
            assert!(snap[0].1.iter().all(|(_, guarded)| *guarded == primary));
            if primary {
                let mut p = templates[0].clone();
                p.page_id = 10;
                drop(leases);
                assert!(store.evict(&p, &key).await.is_err(), "compact protection must hold real guard");
                metadata.release_request_cache_protection(&snap[0].0, &scope).unwrap();
                store.evict(&p, &key).await.unwrap();
            }
        }
    });
}
