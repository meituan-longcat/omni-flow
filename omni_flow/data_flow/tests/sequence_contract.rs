use omni_native_runtime::task::block_on;
use omni_flow_data_flow_v2::global_param::{allocation_plan::*, sessions::*, replicas::*, local_transport::LocalTransport};
use std::sync::{Arc,Barrier};
use omni_flow_data_flow_v2::{lifecycle::RequestScope,global_param::transfers::{PhysicalTransfers,TransferLimits}};

#[test]
fn prefix_rollback_reuses_containing_page_and_private_tail() {
    let boundary=SequenceBoundary {total_len:9,kv_hit_len:8,prefix_len:7,kv:true};
    let plan=boundary.contiguous_plan(4,3,&[101,102]).unwrap();
    assert_eq!(plan.read_page_ids,vec![101]);
    assert_eq!(plan.cow_source_page_id,Some(102));
    assert_eq!(plan.private_pages,1);
    let bound=plan.bind(vec![1,7],vec![9]).unwrap();
    assert_eq!(bound.writable_slots(),vec![7,9]);
    assert_eq!(bound.position_slots(),vec![1,7,9]);
    assert!(boundary.contiguous_plan(4,3,&[101]).is_err());
}

#[test]
fn kv_sequence_boundaries_validate_prefix_and_overflow() {
    for kv in [0,4,8,12] {
        SequenceBoundary {total_len:12,kv_hit_len:kv,prefix_len:kv,kv:true}.validate().unwrap();
    }
    let invalid=SequenceBoundary {total_len:8,kv_hit_len:8,prefix_len:9,kv:true};
    assert!(invalid.validate().is_err());
    let disabled=SequenceBoundary {prefix_len:0,kv:false,..invalid};
    assert!(disabled.validate().is_err());
    let overflow=SequenceBoundary {total_len:usize::MAX,kv_hit_len:0,prefix_len:0,kv:true};
    assert!(overflow.contiguous_plan(4,1,&[]).is_err());
}

#[test]
fn immutable_and_writable_slots_cannot_alias() {
    let plan=PageAllocationIntent::contiguous(vec![1,2],4,None,true).unwrap();
    assert_eq!(plan.cow_source_page_id,Some(2));
    assert!(plan.bind(vec![10],vec![11,12]).is_err());
    assert!(plan.bind(vec![10,10],vec![11,12]).is_err());
    assert!(plan.bind(vec![10,11],vec![11,12]).is_err());
    assert!(plan.bind(vec![10,11],vec![12,12]).is_err());
    assert!(PageAllocationIntent::contiguous(vec![1],1,Some(2),true).is_err());
    assert!(PageAllocationIntent::contiguous(vec![],1,None,true).is_err());
}

fn page(id:u64)->PageIdentity {PageIdentity {parameter:"joint".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id}}
fn key()->ReplicaKey {ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
fn update(stream:&str,ids:&[u64])->StreamUpdate {StreamUpdate {stream:stream.into(),start:0,pages:ids.iter().map(|id|PageRef {page:page(*id),replica:key()}).collect()}}
fn query(stream:&str,ids:&[u64])->StreamQuery {StreamQuery {stream:stream.into(),page_ids:ids.to_vec()}}
fn fixture()->(Arc<ReplicaStore>,Arc<SessionStore>,PhysicalTransfers,Arc<RequestScope>) {
    let transport=Arc::new(LocalTransport::default());transport.register_location(key().location,16,8).unwrap();
    let replicas=Arc::new(ReplicaStore::new(transport));for id in 1..=4 {drop(block_on(replicas.initialize(&page(id),&key(),&[id as u8;8])).unwrap());}
    let sessions=Arc::new(SessionStore::new(1,SessionLimits {max_sessions:8,max_streams:2,max_pages_per_session:8,max_retained_pages:32,max_publication_pages:32,max_retained_bytes:16*1024*1024},replicas.clone()).unwrap());
    let scheduler=PhysicalTransfers::new(1,replicas.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,
        max_records:16,max_active_bytes:128,aging_ms:100}).unwrap();
    let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    (replicas,sessions,scheduler,scope)
}

#[test]
fn joint_snapshot_survives_commit_and_close_and_pins_real_pages() {
    let (replicas,s,_scheduler,scope)=fixture();let token=s.open().unwrap();
    s.commit(token,0,vec![update("history",&[1,2]),update("kv",&[3])]).unwrap();
    let snapshot=s.resolve(scope,token,vec![query("history",&[1,2]),query("kv",&[3])]).unwrap();
    assert_eq!(snapshot.identity().unwrap().version,1);
    s.commit(token,1,vec![update("history",&[4]),update("kv",&[])]).unwrap();
    s.close(token,2).unwrap();
    assert!(block_on(replicas.evict(&page(1),&key())).is_err());
    assert_eq!(snapshot.read("history",1).unwrap(),vec![2;8]);
    assert_eq!(snapshot.read("kv",0).unwrap(),vec![3;8]);
    assert!(snapshot.read("kv",1).is_err());
    drop(snapshot);
    assert_eq!(s.retained_pages(),0);assert!(!s.active());
    block_on(replicas.evict(&page(1),&key())).unwrap();
}

#[test]
fn missing_stream_and_failed_joint_commit_never_publish_partial_state() {
    let (_,s,_scheduler,scope)=fixture();let token=s.open().unwrap();
    assert!(s.commit(token,0,vec![update("history",&[1]),update("kv",&[999])]).is_err());
    assert!(s.resolve(scope.clone(),token,vec![query("history",&[1])]).is_err());
    assert_eq!(s.retained_pages(),0);
    s.commit(token,0,vec![update("history",&[1]),update("kv",&[2])]).unwrap();
    assert!(s.commit(token,0,vec![update("kv",&[3])]).is_err());
    let snap=s.resolve(scope,token,vec![query("history",&[1]),query("kv",&[2])]).unwrap();
    assert_eq!(snap.identity().unwrap().version,1);drop(snap);s.close(token,1).unwrap();
}

#[test]
fn concurrent_commits_have_exactly_one_version_winner() {
    let (_,s,_scheduler,_scope)=fixture();let token=s.open().unwrap();let barrier=Arc::new(Barrier::new(3));
    let threads:Vec<_>=(1..=2).map(|id| {let s=s.clone();let barrier=barrier.clone();std::thread::spawn(move|| {
        barrier.wait();s.commit(token,0,vec![update("history",&[id]),update("kv",&[id+2])])
    })}).collect();
    barrier.wait();let wins=threads.into_iter().filter_map(|t|t.join().unwrap().ok()).count();
    assert_eq!(wins,1);assert_eq!(s.retained_pages(),2);s.close(token,1).unwrap();assert_eq!(s.retained_pages(),0);
}

#[test]
fn snapshot_keeps_only_selected_pages_and_has_no_manual_release_table() {
    let (replicas,s,scheduler,scope)=fixture();let token=s.open().unwrap();
    s.commit(token,0,vec![update("history",&[1,2]),update("kv",&[3,4])]).unwrap();
    let snapshot=s.resolve(scope.clone(),token,vec![query("history",&[1,99]),query("kv",&[3])]).unwrap();
    assert_eq!(snapshot.page_ids("history").unwrap(),vec![1]);
    s.close(token,1).unwrap();assert_eq!(s.retained_pages(),2);
    block_on(replicas.evict(&page(2),&key())).unwrap();block_on(replicas.evict(&page(4),&key())).unwrap();
    assert!(block_on(replicas.evict(&page(1),&key())).is_err());
    let consumer=snapshot.clone();drop(snapshot);assert!(s.active());
    scheduler.cancel_request(scope.owner(),scope.request()).unwrap();
    assert!(consumer.identity().is_err());assert!(consumer.read("history",0).is_err());
    assert_eq!(s.retained_pages(),2,"cancel is not permission to revoke a live native consumer");
    drop(consumer);assert!(!s.active());assert_eq!(s.retained_pages(),0);
    block_on(replicas.evict(&page(1),&key())).unwrap();block_on(replicas.evict(&page(3),&key())).unwrap();
}

#[test]
fn concurrent_matches_share_page_references_without_snapshot_quota() {
    let (replicas,_s,_scheduler,scope)=fixture();
    let s=SessionStore::new(1,SessionLimits {max_sessions:1,max_streams:2,max_pages_per_session:4,
        max_retained_pages:4,max_publication_pages:8,max_retained_bytes:16*1024*1024},replicas.clone()).unwrap();
    let token=s.open().unwrap();s.commit(token,0,vec![update("history",&[1,2,3])]).unwrap();
    let mut consumers=Vec::new();
    for _ in 0..100 {
        consumers.push(s.resolve(scope.clone(),token,vec![query("history",&[1])]).unwrap());
        assert_eq!(s.retained_pages(),3);
        assert_eq!(replicas.snapshot(&page(1)).unwrap()[0].readers,1);
    }
    s.close(token,1).unwrap();assert_eq!(s.retained_pages(),1);
    assert!(block_on(replicas.evict(&page(1),&key())).is_err());
    consumers.clear();assert_eq!(s.retained_pages(),0);
    block_on(replicas.evict(&page(1),&key())).unwrap();
}

#[test]
fn session_tokens_cannot_cross_store_instances_even_with_the_same_mm_epoch() {
    let (replicas,s,_scheduler,scope)=fixture();
    let other=SessionStore::new(1,SessionLimits {max_sessions:8,max_streams:2,max_pages_per_session:8,
        max_retained_pages:32,max_publication_pages:32,max_retained_bytes:16*1024*1024},replicas).unwrap();
    let a=s.open().unwrap();let b=other.open().unwrap();assert_eq!(a.id,b.id);assert_ne!(a.instance,b.instance);
    s.commit(a,0,vec![update("history",&[1])]).unwrap();other.commit(b,0,vec![update("history",&[2])]).unwrap();
    assert!(other.resolve(scope.clone(),a,vec![query("history",&[2])]).is_err());
    assert!(s.resolve(scope,b,vec![query("history",&[1])]).is_err());
    s.close(a,1).unwrap();other.close(b,1).unwrap();
}

#[test]
fn repeated_local_updates_and_views_share_one_session_reference_per_replica() {
    let (replicas,s,_scheduler,scope)=fixture();let token=s.open().unwrap();
    s.commit(token,0,vec![update("left",&[1]),update("right",&[1])]).unwrap();
    let first=s.resolve(scope.clone(),token,vec![query("left",&[1])]).unwrap();
    let views=(0..6).map(|_|s.resolve(scope.clone(),token,vec![query("left",&[1]),query("right",&[1])]).unwrap()).collect::<Vec<_>>();
    assert_eq!(s.retained_pages(),1);
    assert_eq!(replicas.snapshot(&page(1)).unwrap()[0].readers,1,"views share one real local lease");
    for revision in 1..100 {
        s.commit(token,revision,vec![update("left",&[1]),update("right",&[1])]).unwrap();
        assert_eq!(s.retained_pages(),1,"updates must not multiply the local retained set");
        assert_eq!(replicas.snapshot(&page(1)).unwrap()[0].readers,1);
    }
    let other=s.open().unwrap();s.commit(other,0,vec![update("left",&[1])]).unwrap();
    assert_eq!(s.retained_pages(),2,"different sessions retain independent ownership");
    s.close(other,1).unwrap();assert_eq!(s.retained_pages(),1);
    s.commit(token,100,vec![update("left",&[2]),update("right",&[2])]).unwrap();
    assert_eq!(s.retained_pages(),2,"old data is held only by live operations");
    assert_eq!(first.read("left",0).unwrap(),vec![1;8]);
    s.close(token,101).unwrap();assert_eq!(s.retained_pages(),1);
    block_on(replicas.evict(&page(2),&key())).unwrap();
    drop(views);assert_eq!(s.retained_pages(),1);drop(first);
    assert_eq!(s.retained_pages(),0);assert_eq!(s.retained_sessions(),0);assert_eq!(s.operation_views(),0);assert!(!s.active());block_on(replicas.evict(&page(1),&key())).unwrap();
}

#[test]
fn downstream_operation_outlives_upstream_release_and_session_close() {
    let (replicas,s,scheduler,upstream_scope)=fixture();let token=s.open().unwrap();
    s.commit(token,0,vec![update("data",&[1,2])]).unwrap();
    let upstream=s.resolve(upstream_scope.clone(),token,vec![query("data",&[1,2])]).unwrap();
    let downstream_scope=scheduler.request_scopes(&[(upstream_scope.owner(),2)]).unwrap().remove(0);
    // The receiver takes ownership before the sender drops its read view.
    let downstream=s.resolve(downstream_scope.clone(),token,vec![query("data",&[1,2])]).unwrap();
    assert_eq!(s.retained_pages(),2);assert_eq!(replicas.snapshot(&page(1)).unwrap()[0].readers,1);
    drop(upstream);assert!(scheduler.release_request(upstream_scope.owner(),1).unwrap());
    s.close(token,1).unwrap();
    assert_eq!(downstream.read("data",0).unwrap(),vec![1;8]);
    assert_eq!(s.retained_pages(),2);assert!(block_on(replicas.evict(&page(1),&key())).is_err());
    let consumer=downstream.clone();drop(downstream);
    scheduler.cancel_request(downstream_scope.owner(),2).unwrap();
    assert!(consumer.read("data",0).is_err());
    assert!(block_on(replicas.evict(&page(1),&key())).is_err(),"cancel is not a completed IO fence");
    drop(consumer);assert_eq!(s.retained_pages(),0);assert_eq!(s.retained_sessions(),0);
    block_on(replicas.evict(&page(1),&key())).unwrap();block_on(replicas.evict(&page(2),&key())).unwrap();
}

#[path="sequence_contract/checkpoints.rs"]
mod checkpoints;
