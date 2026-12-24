//! Actual mixed Host/File capacity, capabilities and byte access; no fake slots.
use omni_flow_data_flow_v2::{Transport,types::DataFlowError,
    global_param::{local_transport::LocalTransport,FileDurability,replicas::*}};
use std::sync::{Arc,Barrier};

fn location(pool:&str,file:bool)->Location {
    Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:if file {
        StorageMedium::File {volume:pool.into()}
    } else {StorageMedium::Host {numa:None,pinned:false}}}
}
fn fixture()->(tempfile::TempDir,Arc<LocalTransport>,Location,Location) {
    let dir=tempfile::tempdir().unwrap();let t=Arc::new(LocalTransport::default());
    let host=location("host",false);let file=location("file",true);
    t.register_location(host.clone(),4,64).unwrap();
    t.register_temporary_file_location(file.clone(),dir.path(),3,32,FileDurability::SyncData).unwrap();
    (dir,t,host,file)
}

#[test]
fn repeated_pool_branches_are_coalesced_but_keep_order_and_distinct_writable_slots() {
    let (_dir,t,a,b)=fixture();
    let requests=vec![(a.clone(),64,1),(b.clone(),32,2),(a.clone(),64,2)];
    let groups=t.allocate_group(&requests).unwrap();
    for (i,((location,bytes,count),group)) in requests.iter().zip(&groups).enumerate() {
        assert_eq!(group.len(),*count);
        for allocation in group {
            assert_eq!(&allocation.location,location);assert_eq!(allocation.bytes,*bytes);
            assert_eq!(allocation.generation,1);
            assert!(matches!(t.write_replica(allocation,&vec![i as u8+1;*bytes]),Completion::Complete));
        }
    }
    assert_ne!(groups[0][0].slot,groups[2][0].slot);assert_ne!(groups[2][0].slot,groups[2][1].slot);
    let pages:Vec<_>=groups.into_iter().flatten().collect();
    assert_eq!(t.read_replica(&pages[0]).unwrap(),vec![1;64]);
    assert_eq!(t.read_replica(&pages[1]).unwrap(),vec![2;32]);
    assert_eq!(t.read_replica(&pages[3]).unwrap(),vec![3;64]);
    t.free_group(&pages).unwrap();
    assert!(t.read_replica(&pages[0]).is_err());
    let all=t.allocate_group(&[(a,64,4),(b,32,3)]).unwrap();t.free_group(&all.into_iter().flatten().collect::<Vec<_>>()).unwrap();
}

#[test]
fn capacity_failure_never_reserves_or_rolls_back_another_pool() {
    for reverse in [false,true] {
        let (_dir,t,a,b)=fixture();let occupied=t.allocate_replicas(&b,32,3).unwrap();
        let mut request=vec![(a.clone(),64,2),(b.clone(),32,1)];if reverse {request.reverse();}
        assert!(matches!(t.allocate_group(&request),Err(DataFlowError::Capacity(_))));
        let free=t.allocate_replicas(&a,64,4).unwrap();assert!(free.iter().all(|a|a.generation==1));
        t.free_replicas(&free).unwrap();t.free_replicas(&occupied).unwrap();
        let all=t.allocate_group(&request).unwrap();t.free_group(&all.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    }
}

#[test]
fn invalid_later_pool_or_aggregate_count_changes_no_pool() {
    let (_dir,t,a,b)=fixture();
    for requests in [vec![],vec![(a.clone(),64,1),(b.clone(),64,1)],
        vec![(a.clone(),64,1),(location("absent",false),32,1)],
        vec![(a.clone(),64,3),(b.clone(),32,1),(a.clone(),64,2)],
        vec![(a.clone(),64,usize::MAX),(b.clone(),32,1)],vec![(a.clone(),64,0)]] {
        assert!(t.allocate_group(&requests).is_err());
    }
    let groups=t.allocate_group(&[(a,64,4),(b,32,3)]).unwrap();
    assert!(groups.iter().flatten().all(|a|a.generation==1));
    t.free_group(&groups.into_iter().flatten().collect::<Vec<_>>()).unwrap();
}

#[test]
fn invalid_group_free_cannot_release_a_valid_prefix_or_another_transports_arena() {
    let (_dir,t,a,b)=fixture();let (_other,other,_,_)=fixture();
    let groups=t.allocate_group(&[(a.clone(),64,1),(b.clone(),32,1)]).unwrap();
    let mut pages:Vec<_>=groups.into_iter().flatten().collect();
    assert!(matches!(t.write_replica(&pages[0],&[7;64]),Completion::Complete));
    let mut forged=pages[1].clone();forged.generation+=1;
    assert!(t.free_group(&[pages[0].clone(),forged]).is_err());
    assert!(t.free_group(&[pages[0].clone(),pages[1].clone(),pages[1].clone()]).is_err());
    let foreign=other.allocate_replica(&b,32).unwrap();
    assert!(t.free_group(&[pages[0].clone(),foreign.clone()]).is_err());
    t.free_replica(&pages[1]).unwrap();let replacement=t.allocate_replica(&b,32).unwrap();
    assert!(t.free_group(&pages).is_err());
    assert_eq!(t.read_replica(&pages[0]).unwrap(),vec![7;64]);
    pages[1]=replacement;t.free_group(&pages).unwrap();other.free_replica(&foreign).unwrap();
}

#[test]
fn concurrent_mixed_pool_groups_do_not_hold_partial_winners() {
    let (_dir,t,a,b)=fixture();let barrier=Arc::new(Barrier::new(9));
    let threads:Vec<_>=(0..8).map(|i| {
        let (t,a,b,barrier)=(t.clone(),a.clone(),b.clone(),barrier.clone());
        std::thread::spawn(move || {
            barrier.wait();let mut request=vec![(a,64,1),(b,32,1)];if i%2!=0 {request.reverse();}
            t.allocate_group(&request)
        })
    }).collect();barrier.wait();
    let mut batches=Vec::new();let mut seen=std::collections::HashSet::new();
    for thread in threads {
        match thread.join().unwrap() {
            Ok(group)=>{let pages:Vec<_>=group.into_iter().flatten().collect();
                for page in &pages {assert!(seen.insert((page.location.clone(),page.slot)));}batches.push(pages);},
            Err(error)=>assert!(matches!(error,DataFlowError::Capacity(_))),
        }
    }
    assert_eq!(batches.len(),3);assert_eq!(seen.len(),6);
    let max_a_gen=batches.iter().flatten().filter(|p|p.location==a).map(|p|p.generation).max().unwrap();
    let last=t.allocate_replica(&a,64).unwrap();assert_eq!(last.generation,max_a_gen+1);
    for batch in batches {t.free_group(&batch).unwrap();}t.free_replica(&last).unwrap();
    let all=t.allocate_group(&[(a,64,4),(b,32,3)]).unwrap();t.free_group(&all.into_iter().flatten().collect::<Vec<_>>()).unwrap();
}

#[cfg(feature="native-transfer-tests")]
#[test]
fn native_registered_host_file_atomic_group_uses_common_pools_and_real_byte_copies() {
    use omni_flow_data_flow_v2::transfer_engine::{NativeEngine,Protocol,transport::MooncakeTransport};
    let library=std::path::PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_|"127.0.0.1".into());
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() {
        Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit native protocol required"),
    };
    let engine=NativeEngine::new(&library,&host,0,protocol).unwrap();
    let t=std::sync::Arc::new(MooncakeTransport::new(engine,"local".into(),1,std::time::Duration::from_secs(10)).unwrap());
    let a=location("registered",false);let b=location("ssd",true);let dir=tempfile::tempdir().unwrap();
    t.register_location(a.clone(),3,4096).unwrap();
    t.register_temporary_file_location(b.clone(),dir.path(),2,4096,FileDurability::SyncData).unwrap();
    let held=t.allocate_replicas(&b,4096,2).unwrap();
    assert!(matches!(t.allocate_group(&[(a.clone(),4096,2),(b.clone(),4096,1)]),Err(DataFlowError::Capacity(_))));
    t.free_replicas(&held).unwrap();
    let group=t.allocate_group(&[(a.clone(),4096,2),(b.clone(),4096,2),(a.clone(),4096,1)]).unwrap();
    assert!(group[0].iter().all(|a|a.generation==1));
    for (i,page) in group[0].iter().enumerate() {assert!(matches!(t.write_replica(page,&vec![i as u8+7;4096]),Completion::Complete));}
    assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async((&group[0].iter().cloned().zip(group[1].iter().cloned()).collect::<Vec<_>>()).to_vec())),Completion::Complete));
    assert_eq!(t.read_replica(&group[1][1]).unwrap(),vec![8;4096]);
    let all:Vec<_>=group.into_iter().flatten().collect();t.free_group(&all).unwrap();
    assert!(t.free_group(&all).is_err());
    let fresh=t.allocate_group(&[(b,4096,2),(a,4096,3)]).unwrap();t.free_group(&fresh.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    // Local registered memory + File only, not distributed admission or GPU IO.
}
