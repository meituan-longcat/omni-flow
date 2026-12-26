//! Original Tmp reference/LRU contracts against the daemon's actual Rust store.
use omni_flow_data_flow_v2::tmp_param::*;
use serde_json::json;
use std::sync::{Arc,Barrier};

fn pool(bytes: usize, cache: usize) -> TmpParams {
    TmpParams::new(1,TmpLimits {capacity_bytes:bytes,max_owners:64,max_outputs_per_owner:16,
        max_output_bytes:bytes,max_cache_entries:cache}).unwrap()
}
fn put(p: &TmpParams, owner: OwnerId, name: &str, bytes: &[u8]) -> TmpLease {
    p.publish_batch(owner,vec![TmpOutput {name:name.into(),bytes:bytes.into()}]).unwrap().pop().unwrap()
}
fn publication(name: &str, key: &str) -> CachePublication {
    CachePublication {name:name.into(),key:key.into(),aux:None}
}
fn query(name: &str, key: &str) -> CacheQuery { CacheQuery {name:name.into(),key:key.into(),preferred_pools:vec![]} }
fn publish(p: &TmpParams, owner: OwnerId, name: &str, key: &str) {
    assert_eq!(p.publish_cache_batch(owner,vec![publication(name,key)]).unwrap(),1);
}
fn release(p: &TmpParams, owner: OwnerId, name: &str) {
    let binding = p.acquire(owner,name).unwrap().binding;
    assert_eq!(p.release_batch(owner,&[binding]).unwrap(),vec![true]);
}
fn hit(p: &TmpParams, owner: OwnerId, name: &str, key: &str) -> bool {
    p.query_cache_batch(owner,vec![query(name,key)]).unwrap()[0].hit
}

#[test]
fn explicit_publication_borrows_without_removing_or_charging_and_returns_aux() {
    let p = pool(16,4); let a = p.open().unwrap(); let b = p.open().unwrap(); let c = p.open().unwrap();
    let original = put(&p,a,"x",&[1,2,3,4]);
    assert!(!hit(&p,b,"before","key")); assert!(p.acquire(b,"before").is_err());
    assert_eq!(p.used_bytes(),4); assert_eq!(p.cached_entries(),0);
    let aux = json!({"shape":[4]});
    p.publish_cache_batch(a,vec![CachePublication {aux:Some(aux.clone()),..publication("x","key")}]).unwrap();
    let result = p.query_cache_batch(b,vec![query("missing","miss"),query("borrowed","key")]).unwrap();
    assert!(!result[0].hit); assert_eq!(result[0].bytes,None); assert_eq!(result[0].aux,None);
    assert!(result[1].hit); assert_eq!(result[1].bytes,Some(4)); assert_eq!(result[1].aux,Some(aux));
    assert!(hit(&p,c,"also","key")); assert_eq!(p.cached_entries(),1); assert_eq!(p.used_bytes(),4);
    assert!(Arc::ptr_eq(&original,&p.acquire(b,"borrowed").unwrap()));
    assert!(Arc::ptr_eq(&original,&p.acquire(c,"also").unwrap()));
    p.close(a).unwrap(); p.close(b).unwrap(); p.close(c).unwrap();
    assert_eq!(p.clear_cache(),0); // independently acquired read lease is active
    assert_eq!(original.bytes(),&[1,2,3,4]); drop(original);
    assert_eq!(p.clear_cache(),1); assert_eq!(p.used_bytes(),0);
}

#[test]
fn fanout_validates_every_target_and_release_is_atomic() {
    let p = pool(16,0); let a=p.open().unwrap(); let b=p.open().unwrap(); let c=p.open().unwrap();
    let original=put(&p,a,"x",&[1,2]); drop(put(&p,c,"x",&[9]));
    let targets=vec![ShareTarget {owner:b,names:vec!["x".into()]},ShareTarget {owner:c,names:vec!["x".into()]}];
    assert!(p.share_batch(a,&targets).is_err()); assert!(p.acquire(b,"x").is_err());
    release(&p,c,"x"); p.share_batch(a,&targets).unwrap(); assert_eq!(p.used_bytes(),2);
    for owner in [a,b,c] { assert!(Arc::ptr_eq(&original,&p.acquire(owner,"x").unwrap())); }
    let binding = p.acquire(b,"x").unwrap().binding;
    let invalid = TmpBinding {generation:0,..binding.clone()};
    assert!(p.release_batch(b,&[binding.clone(),TmpBinding {name:"missing".into(),..invalid}]).is_err()); assert!(p.acquire(b,"x").is_ok());
    assert!(p.release_batch(b,&[binding.clone(),binding]).is_err());
    release(&p,b,"x"); p.close(a).unwrap(); p.close(c).unwrap();
    assert_eq!(original.bytes(),&[1,2]); assert_eq!(p.used_bytes(),2); drop(original); assert_eq!(p.used_bytes(),0);
}

#[test]
fn handoff_of_cached_output_keeps_cache_ref_even_without_source_owner() {
    let p=pool(4,2); let a=p.open().unwrap(); let b=p.open().unwrap(); let c=p.open().unwrap();
    drop(put(&p,a,"x",&[1,2,3,4])); publish(&p,a,"x","k");
    p.handoff(a,b,&["x".into()]).unwrap(); p.close(a).unwrap(); release(&p,b,"x");
    assert_eq!(p.used_bytes(),4); assert!(hit(&p,c,"x","k"));
    assert_eq!(p.acquire(c,"x").unwrap().bytes(),&[1,2,3,4]);
    assert!(p.publish_batch(b,vec![TmpOutput {name:"new".into(),bytes:vec![9;4]}]).is_err());
    p.close(c).unwrap(); drop(put(&p,b,"new",&[9;4]));
    assert_eq!(p.cached_entries(),0); assert_eq!(p.used_bytes(),4);
}

#[test]
fn replacement_changes_lookup_not_old_readers_or_aux() {
    let p=pool(16,1); let a=p.open().unwrap(); let b=p.open().unwrap(); let c=p.open().unwrap();
    let old=put(&p,a,"old",&[1;4]); let new=put(&p,a,"new",&[2;4]);
    p.publish_cache_batch(a,vec![CachePublication {aux:Some(json!(1)),..publication("old","k")}]).unwrap();
    assert_eq!(p.query_cache_batch(b,vec![query("x","k")]).unwrap()[0].aux,Some(json!(1)));
    p.publish_cache_batch(a,vec![CachePublication {aux:Some(json!(2)),..publication("new","k")}]).unwrap();
    assert_eq!(p.query_cache_batch(c,vec![query("x","k")]).unwrap()[0].aux,Some(json!(2)));
    assert!(Arc::ptr_eq(&old,&p.acquire(b,"x").unwrap())); assert!(Arc::ptr_eq(&new,&p.acquire(c,"x").unwrap()));
    p.close(a).unwrap(); p.close(b).unwrap(); drop(old); assert_eq!(p.used_bytes(),4);
    p.close(c).unwrap(); drop(new); assert_eq!(p.clear_cache(),1); assert_eq!(p.used_bytes(),0);
}

#[test]
fn pressure_obeys_lru_hits_and_skips_active_entries() {
    let p=pool(8,4); let a=p.open().unwrap(); let b=p.open().unwrap();
    for name in ["a","b"] { drop(put(&p,a,name,&[name.as_bytes()[0];4])); publish(&p,a,name,name); release(&p,a,name); }
    assert!(hit(&p,b,"touch","a")); release(&p,b,"touch"); // a is now MRU
    drop(put(&p,a,"c",&[3;4])); assert!(!hit(&p,b,"missing","b")); assert!(hit(&p,b,"active","a"));
    assert_eq!(p.evict_cache_batch(&["a".into()]).unwrap(),vec![false]);
    assert!(p.publish_batch(a,vec![TmpOutput {name:"d".into(),bytes:vec![4;4]}]).is_err());
    assert_eq!(p.acquire(b,"active").unwrap().bytes(),&[b'a';4]);
    release(&p,b,"active"); drop(put(&p,a,"d",&[4;4])); assert_eq!(p.cached_entries(),0);
}

#[test]
fn cache_entry_budget_failure_and_bad_batch_do_not_partially_replace() {
    let p=pool(32,1); let a=p.open().unwrap(); let b=p.open().unwrap();
    drop(put(&p,a,"a",&[1])); drop(put(&p,a,"b",&[2])); publish(&p,a,"a","k");
    assert!(p.publish_cache_batch(a,vec![publication("b","k"),publication("b","new")]).is_err());
    assert!(p.publish_cache_batch(a,vec![publication("b","new")]).is_err()); // current entry active
    assert!(p.publish_cache_batch(a,vec![publication("b","k"),publication("absent","new")]).is_err());
    assert!(p.publish_cache_batch(a,vec![publication("a","dup"),publication("b","dup")]).is_err());
    assert!(hit(&p,b,"x","k")); assert_eq!(p.acquire(b,"x").unwrap().bytes(),&[1]);
    assert!(!hit(&p,b,"missing","new")); assert_eq!(p.cached_entries(),1);
    p.close(b).unwrap(); release(&p,a,"a"); publish(&p,a,"b","new");
    assert_eq!(p.cached_entries(),1); assert_eq!(p.used_bytes(),1);
}

#[test]
fn cache_aliases_are_not_active_readers_and_all_aliases_can_be_reclaimed() {
    let p=pool(4,4); let a=p.open().unwrap(); let b=p.open().unwrap();
    drop(put(&p,a,"x",&[1;4]));
    p.publish_cache_batch(a,vec![publication("x","k1"),publication("x","k2")]).unwrap(); release(&p,a,"x");
    assert!(hit(&p,b,"x","k1")); assert_eq!(p.clear_cache(),0); release(&p,b,"x");
    assert_eq!(p.evict_cache_batch(&["k1".into()]).unwrap(),vec![true]); assert_eq!(p.used_bytes(),4);
    assert!(hit(&p,b,"x","k2")); release(&p,b,"x");
    drop(put(&p,a,"new",&[2;4])); assert_eq!(p.cached_entries(),0); assert_eq!(p.used_bytes(),4);
    publish(&p,a,"new","k1"); publish(&p,a,"new","k2"); release(&p,a,"new");
    drop(put(&p,b,"next",&[3;4])); assert_eq!(p.cached_entries(),0); assert_eq!(p.used_bytes(),4);
}

#[test]
fn disabled_cache_empty_output_and_query_misses_do_not_create_entries() {
    let p=pool(4,0); let a=p.open().unwrap(); drop(put(&p,a,"x",&[1]));
    assert!(p.publish_cache_batch(a,vec![publication("x","k")]).is_err());
    assert!(!hit(&p,a,"missing","k")); assert_eq!(p.used_bytes(),1); assert_eq!(p.clear_cache(),0);
    let p=pool(4,1); let a=p.open().unwrap(); drop(put(&p,a,"empty",&[]));
    assert_eq!(p.publish_cache_batch(a,vec![publication("empty","k")]).unwrap(),0);
    assert!(!hit(&p,a,"miss","k")); assert_eq!(p.cached_entries(),0); assert_eq!(p.used_bytes(),0);
}

#[test]
fn query_counts_only_hits_and_rejects_batch_conflicts_before_borrowing() {
    let p=TmpParams::new(1,TmpLimits {capacity_bytes:8,max_owners:3,max_outputs_per_owner:2,max_output_bytes:8,max_cache_entries:2}).unwrap();
    let a=p.open().unwrap(); let b=p.open().unwrap(); drop(put(&p,a,"x",&[1])); publish(&p,a,"x","k");
    drop(put(&p,b,"a",&[])); drop(put(&p,b,"b",&[]));
    assert!(!hit(&p,b,"no-slot-needed","missing"));
    assert!(p.query_cache_batch(b,vec![query("c","k"),query("d","missing")]).is_err());
    release(&p,b,"a");
    assert!(p.query_cache_batch(b,vec![query("c","k"),query("b","missing")]).is_err());
    assert!(p.acquire(b,"c").is_err());
    assert!(p.query_cache_batch(b,vec![query("c","k"),query("c","k")]).is_err());
    let result=p.query_cache_batch(b,vec![query("c","k"),query("d","missing")]).unwrap();
    assert!(result[0].hit); assert!(!result[1].hit); assert_eq!(p.used_bytes(),1);
}

#[test]
fn oversized_batch_does_not_evict_cache_and_named_reuse_keeps_old_readers() {
    let p=pool(4,1); let a=p.open().unwrap(); drop(put(&p,a,"x",&[1])); publish(&p,a,"x","k"); release(&p,a,"x");
    assert!(p.publish_batch(a,vec![TmpOutput {name:"a".into(),bytes:vec![0;4]},TmpOutput {name:"b".into(),bytes:vec![0]}]).is_err());
    assert_eq!(p.cached_entries(),1); assert!(hit(&p,a,"x","k")); let old=p.acquire(a,"x").unwrap(); release(&p,a,"x");
    drop(put(&p,a,"x",&[2])); assert_eq!(old.bytes(),&[1]); assert_eq!(p.acquire(a,"x").unwrap().bytes(),&[2]);
}

#[test]
fn opposite_multi_target_shares_use_one_lock_order() {
    let p=pool(8,0); let a=p.open().unwrap(); let b=p.open().unwrap(); let c=p.open().unwrap();
    drop(put(&p,a,"a",&[1])); drop(put(&p,b,"b",&[2])); let barrier=Barrier::new(2);
    std::thread::scope(|s| {
        s.spawn(||{barrier.wait();p.share_batch(a,&[ShareTarget {owner:b,names:vec!["a".into()]},ShareTarget {owner:c,names:vec!["a".into()]}]).unwrap();});
        s.spawn(||{barrier.wait();p.share_batch(b,&[ShareTarget {owner:a,names:vec!["b".into()]},ShareTarget {owner:c,names:vec!["b".into()]}]).unwrap();});
    });
    assert_eq!(p.used_bytes(),2); p.close(a).unwrap(); p.close(b).unwrap();
    assert_eq!(p.acquire(c,"a").unwrap().bytes(),&[1]); assert_eq!(p.acquire(c,"b").unwrap().bytes(),&[2]);
}

#[test]
fn concurrent_cache_borrowers_share_one_allocation_without_double_charge() {
    let p=pool(4,1); let source=p.open().unwrap(); let original=put(&p,source,"x",&[1;4]); publish(&p,source,"x","k");
    let owners:Vec<_>=(0..16).map(|_|p.open().unwrap()).collect(); let barrier=Barrier::new(16);
    std::thread::scope(|s| {
        for owner in &owners { let original=&original; let barrier=&barrier; let p=&p;
            s.spawn(move ||{barrier.wait();assert!(hit(p,*owner,"x","k"));assert!(Arc::ptr_eq(original,&p.acquire(*owner,"x").unwrap()));});
        }
    });
    assert_eq!(p.used_bytes(),4); drop(original); p.close(source).unwrap();
    for owner in owners { p.close(owner).unwrap(); }
    assert_eq!(p.clear_cache(),1); assert_eq!(p.used_bytes(),0);
}

#[test]
fn query_racing_pressure_never_reads_reused_content() {
    for _ in 0..100 {
        let p=pool(4,1); let a=p.open().unwrap(); let b=p.open().unwrap();
        drop(put(&p,a,"x",&[1;4])); publish(&p,a,"x","k"); release(&p,a,"x"); let barrier=Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(||{barrier.wait();if hit(&p,b,"x","k") {assert_eq!(p.acquire(b,"x").unwrap().bytes(),&[1;4]);}});
            s.spawn(||{barrier.wait();let _=p.publish_batch(a,vec![TmpOutput {name:"new".into(),bytes:vec![2;4]}]);});
        });
        assert!(p.used_bytes()<=4); p.close(a).unwrap();p.close(b).unwrap();p.clear_cache();assert_eq!(p.used_bytes(),0);
    }
}

#[test]
fn replacement_racing_query_keeps_aux_and_bytes_from_the_same_entry() {
    for _ in 0..100 {
        let p=pool(8,1); let a=p.open().unwrap(); let b=p.open().unwrap();
        drop(put(&p,a,"old",&[1;4]));drop(put(&p,a,"new",&[2;4]));
        p.publish_cache_batch(a,vec![CachePublication {aux:Some(json!(1)),..publication("old","k")}]).unwrap();
        let barrier=Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(||{barrier.wait();let result=p.query_cache_batch(b,vec![query("x","k")]).unwrap();
                let byte=result[0].aux.as_ref().unwrap().as_u64().unwrap() as u8;assert_eq!(p.acquire(b,"x").unwrap().bytes(),&[byte;4]);});
            s.spawn(||{barrier.wait();p.publish_cache_batch(a,vec![CachePublication {aux:Some(json!(2)),..publication("new","k")}]).unwrap();});
        });
        p.close(a).unwrap();p.close(b).unwrap();p.clear_cache();assert_eq!(p.used_bytes(),0);
    }
}
