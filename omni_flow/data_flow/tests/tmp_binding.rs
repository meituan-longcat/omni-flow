//! Binding identity is separate from the immutable allocation it references.
use omni_flow_data_flow_v2::tmp_param::*;
use std::sync::{Arc, Barrier};

fn pool() -> TmpParams {
    TmpParams::new(7,TmpLimits {capacity_bytes:16,max_owners:8,max_outputs_per_owner:8,
        max_output_bytes:16,max_cache_entries:4}).unwrap()
}
fn put(p: &TmpParams, owner: OwnerId, name: &str, bytes: &[u8]) -> TmpLease {
    p.publish_batch(owner,vec![TmpOutput {name:name.into(),bytes:bytes.into()}]).unwrap().pop().unwrap()
}

#[test]
fn repeated_release_cannot_release_reused_name_or_old_reader() {
    let p=pool(); let a=p.open().unwrap();
    let old=put(&p,a,"x",&[1,2]); let binding=old.binding.clone();
    assert_eq!(p.release_batch(a,&[binding.clone()]).unwrap(),vec![true]);
    assert_eq!(p.release_batch(a,&[binding.clone()]).unwrap(),vec![false]);
    let new=put(&p,a,"x",&[3,4]); assert!(new.binding.generation>binding.generation);
    assert_eq!(p.release_batch(a,&[binding]).unwrap(),vec![false]);
    assert_eq!(p.acquire(a,"x").unwrap().binding,new.binding);
    assert_eq!(old.bytes(),&[1,2]); assert_eq!(new.bytes(),&[3,4]);
    assert_eq!(p.used_bytes(),4); p.close(a).unwrap();
    drop(old); assert_eq!(p.used_bytes(),2); drop(new); assert_eq!(p.used_bytes(),0);
}

#[test]
fn mixed_stale_and_live_batch_releases_only_selected_generations() {
    let p=pool(); let a=p.open().unwrap();
    let old=put(&p,a,"x",&[1]).binding;
    p.release_batch(a,&[old.clone()]).unwrap();
    let current=put(&p,a,"x",&[2]).binding; let y=put(&p,a,"y",&[3]).binding;
    assert_eq!(p.release_batch(a,&[old.clone(),y.clone()]).unwrap(),vec![false,true]);
    assert_eq!(p.acquire(a,"x").unwrap().binding,current);
    assert!(p.acquire(a,"y").is_err()); assert_eq!(p.used_bytes(),1);
    assert_eq!(p.release_batch(a,&[old,y]).unwrap(),vec![false,false]);
}

#[test]
fn malformed_cross_owner_and_future_bindings_fail_before_any_release() {
    let p=pool(); let a=p.open().unwrap(); let b=p.open().unwrap();
    let x=put(&p,a,"x",&[1]).binding; let y=put(&p,a,"y",&[2]).binding;
    let foreign=put(&p,b,"y",&[3]).binding;
    for invalid in [foreign, TmpBinding {generation:0,..y.clone()},
        TmpBinding {generation:u64::MAX,..y.clone()},
        TmpBinding {owner:OwnerId {epoch:8,id:a.id},..y.clone()}] {
        assert!(p.release_batch(a,&[x.clone(),invalid]).is_err());
        assert_eq!(p.acquire(a,"x").unwrap().binding,x);
        assert_eq!(p.acquire(a,"y").unwrap().binding,y);
    }
    assert!(p.release_batch(a,&[x.clone(),x.clone()]).is_err());
    assert!(p.release_batch(a,&[]).is_err()); assert_eq!(p.used_bytes(),3);
    p.close(a).unwrap(); assert!(p.release_batch(a,&[x]).is_err());
    assert_eq!(p.acquire(b,"y").unwrap().bytes(),&[3]);
}

#[test]
fn handoff_round_trip_issues_new_reference_even_for_same_arc() {
    let p=pool(); let a=p.open().unwrap(); let b=p.open().unwrap();
    let original=put(&p,a,"x",&[1,2]);
    let target=p.handoff(a,b,&["x".into()]).unwrap().remove(0);
    assert_eq!(p.acquire(b,"x").unwrap().binding,target);
    let returned=p.handoff(b,a,&["x".into()]).unwrap().remove(0);
    assert!(returned.generation>original.binding.generation);
    assert!(Arc::ptr_eq(&original,&p.acquire(a,"x").unwrap()));
    assert_eq!(p.release_batch(a,&[original.binding.clone()]).unwrap(),vec![false]);
    assert_eq!(p.release_batch(b,&[target]).unwrap(),vec![false]);
    assert_eq!(p.acquire(a,"x").unwrap().binding,returned); assert_eq!(p.used_bytes(),2);
}

#[test]
fn cache_reborrow_of_same_allocation_has_new_generation_and_miss_has_none() {
    let p=pool(); let a=p.open().unwrap(); let b=p.open().unwrap();
    let original=put(&p,a,"x",&[1,2]);
    p.publish_cache_batch(a,vec![CachePublication {name:"x".into(),key:"k".into(),aux:None}]).unwrap();
    let query=||p.query_cache_batch(b,vec![CacheQuery {name:"out".into(),key:"k".into(),preferred_pools:vec![]},
        CacheQuery {name:"miss".into(),key:"absent".into(),preferred_pools:vec![]}]).unwrap();
    let first=query(); let old=first[0].binding.clone().unwrap();
    assert!(first[1].binding.is_none());
    p.release_batch(b,&[old.clone()]).unwrap();
    let second=query(); let new=second[0].binding.clone().unwrap();
    assert!(new.generation>old.generation);
    assert!(Arc::ptr_eq(&original,&p.acquire(b,"out").unwrap()));
    assert_eq!(p.release_batch(b,&[old]).unwrap(),vec![false]);
    assert_eq!(p.acquire(b,"out").unwrap().binding,new); assert_eq!(p.used_bytes(),2);
}

#[test]
fn fanout_reports_each_destination_identity_without_duplicate_charge() {
    let p=pool(); let a=p.open().unwrap(); let b=p.open().unwrap(); let c=p.open().unwrap();
    let original=put(&p,a,"x",&[1]);
    let refs=p.share_batch(a,&[ShareTarget {owner:b,names:vec!["x".into()]},
        ShareTarget {owner:c,names:vec!["x".into()]}]).unwrap();
    assert_eq!(refs.len(),2); assert_eq!(refs[0].owner,b); assert_eq!(refs[1].owner,c);
    assert_eq!(p.acquire(b,"x").unwrap().binding,refs[0]);
    assert!(p.release_batch(b,&[refs[1].clone()]).is_err());
    assert_eq!(p.release_batch(b,&refs[..1]).unwrap(),vec![true]);
    assert!(Arc::ptr_eq(&original,&p.acquire(c,"x").unwrap())); assert_eq!(p.used_bytes(),1);
}

#[test]
fn concurrent_release_retries_remove_exactly_one_reference() {
    for _ in 0..100 {
        let p=pool(); let a=p.open().unwrap(); let binding=put(&p,a,"x",&[1]).binding;
        let barrier=Barrier::new(2);
        let count=std::thread::scope(|s| {
            let jobs: Vec<_>=(0..2).map(|_|s.spawn(|| {
                barrier.wait(); usize::from(p.release_batch(a,&[binding.clone()]).unwrap()[0])
            })).collect(); jobs.into_iter().map(|j|j.join().unwrap()).sum::<usize>()
        });
        assert_eq!(count,1); assert_eq!(p.used_bytes(),0);
    }
}

#[test]
fn delayed_release_racing_republication_never_removes_new_output() {
    for _ in 0..100 {
        let p=pool(); let a=p.open().unwrap(); let binding=put(&p,a,"x",&[1]).binding;
        p.release_batch(a,&[binding.clone()]).unwrap(); let barrier=Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {barrier.wait(); assert_eq!(p.release_batch(a,&[binding.clone()]).unwrap(),vec![false]);});
            s.spawn(|| {barrier.wait(); put(&p,a,"x",&[2]);});
        });
        assert_eq!(p.acquire(a,"x").unwrap().bytes(),&[2]); assert_eq!(p.used_bytes(),1);
    }
}
