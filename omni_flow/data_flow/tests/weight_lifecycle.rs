use omni_flow_data_flow_v2::weight_share::{WeightShare, WeightKey, WeightSpec, WeightLimits, Dtype, LoadToken, WeightStatus};
use std::sync::{Arc, Barrier};
fn reserved() -> usize { omni_flow_data_flow_v2::weight_share::mapped::MappedWeight::reservation_bytes(4).unwrap() }
fn store(capacity: usize) -> WeightShare {
    WeightShare::new(7, WeightLimits {capacity_bytes: reserved(), max_weights: 16, max_weight_bytes: capacity}).unwrap()
}
fn key(name: &str) -> WeightKey {WeightKey {model: "model".into(), revision: "v1".into(), tensor: name.into()}}
fn spec(n: usize) -> WeightSpec {WeightSpec {dtype: Dtype::U8,shape:vec![n]}}
#[test]
fn incomplete_or_wrong_typed_weights_are_never_readable() {
    let s = store(8); let token = s.try_load_lock().unwrap(); let k = key("x");
    let ticket = s.begin(token,k.clone(),spec(4)).unwrap();
    assert!(matches!(s.status(&k,&spec(4)).unwrap(), WeightStatus::Loading {..}));
    assert!(s.acquire(&k,&spec(4)).is_err());
    assert!(s.status(&k,&WeightSpec {dtype:Dtype::F32,shape:vec![1]}).is_err());
    assert!(s.commit(&k,ticket,&[1,2]).is_err());
    assert!(s.release_load_lock(token).is_err());
    assert!(s.retire_revision(token,"model","v1").is_err());
    s.commit(&k,ticket,&[1,2,3,4]).unwrap();
    assert!(matches!(s.status(&k,&spec(4)).unwrap(), WeightStatus::Ready {..}));
    assert_eq!(s.acquire(&k,&spec(4)).unwrap().bytes(), &[1,2,3,4]);
    assert!(s.commit(&k,ticket,&[5,6,7,8]).is_err());
    assert!(s.acquire(&k,&spec(3)).is_err());
}
#[test]
fn aborted_and_foreign_tickets_cannot_commit_or_release_new_load() {
    let s = store(8); let token = s.try_load_lock().unwrap(); let k = key("x");
    let old = s.begin(token,k.clone(),spec(4)).unwrap(); s.abort(&k,old).unwrap();
    assert_eq!(s.used_bytes(),0);
    let new = s.begin(token,k.clone(),spec(4)).unwrap(); assert_ne!(old,new);
    assert!(s.commit(&k,old,&[1,2,3,4]).is_err()); assert!(s.abort(&k,old).is_err());
    s.abort(&k,new).unwrap(); s.release_load_lock(token).unwrap();
    let next = s.try_load_lock().unwrap(); assert_ne!(token,next);
    assert!(s.release_load_lock(token).is_err());
    assert!(s.begin(LoadToken {epoch:8,sequence:next.sequence},k,spec(1)).is_err());
    s.release_load_lock(next).unwrap(); assert!(!s.active());
}
#[test]
fn retirement_preserves_reader_charge_and_never_reuses_revision() {
    let s = store(4); let token = s.try_load_lock().unwrap(); let k = key("x");
    let ticket = s.begin(token,k.clone(),spec(4)).unwrap();
    let a = s.commit(&k,ticket,&[1,2,3,4]).unwrap(); let b = s.acquire(&k,&spec(4)).unwrap();
    assert!(Arc::ptr_eq(&a,&b)); s.retire_revision(token,"model","v1").unwrap();
    assert!(s.acquire(&k,&spec(4)).is_err()); assert_eq!(s.used_bytes(),reserved());
    let mut next = key("x"); next.revision = "v2".into();
    assert!(s.begin(token,next.clone(),spec(1)).is_err());
    drop(a); assert_eq!(s.used_bytes(),reserved()); drop(b); assert_eq!(s.used_bytes(),0);
    assert!(s.begin(token,k,spec(4)).is_err());
    assert!(s.begin(token,next,spec(4)).is_ok());
}
#[test]
fn concurrent_lock_and_commit_have_exactly_one_winner() {
    let s = store(8); let barrier = Barrier::new(8);
    let token = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8).map(|_| scope.spawn(|| {barrier.wait();s.try_load_lock().ok()})).collect();
        let tokens: Vec<_> = jobs.into_iter().filter_map(|j|j.join().unwrap()).collect();
        assert_eq!(tokens.len(),1); tokens[0]
    });
    let k = key("x"); let ticket = s.begin(token,k.clone(),spec(4)).unwrap();
    let barrier = Barrier::new(8);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8).map(|_| scope.spawn(|| {barrier.wait();s.commit(&k,ticket,&[1,2,3,4]).is_ok()})).collect();
        assert_eq!(jobs.into_iter().map(|j|usize::from(j.join().unwrap())).sum::<usize>(),1);
    });
    assert_eq!(s.used_bytes(),reserved());
}
#[test]
fn shape_and_budget_validation_leave_no_partial_entry() {
    let s = store(4); let token = s.try_load_lock().unwrap(); let k = key("x");
    assert!(s.begin(token,k.clone(),spec(0)).is_err());
    assert!(s.begin(token,k.clone(),WeightSpec {dtype:Dtype::F64,shape:vec![usize::MAX]}).is_err());
    assert!(s.begin(token,k.clone(),spec(5)).is_err()); assert_eq!(s.used_bytes(),0);
    let ticket = s.begin(token,k.clone(),spec(4)).unwrap();
    assert!(s.begin(token,key("y"),spec(1)).is_err()); assert!(s.status(&key("y"),&spec(1)).is_err());
    assert!(s.begin(token,k.clone(),spec(4)).is_err()); assert_eq!(s.used_bytes(),reserved());
    s.abort(&k,ticket).unwrap(); assert_eq!(s.used_bytes(),0);
}

#[test]
fn retirement_tombstone_capacity_failure_preserves_ready_weight() {
    let s = WeightShare::new(7, WeightLimits {capacity_bytes:reserved(),max_weights:1,max_weight_bytes:4}).unwrap();
    let token = s.try_load_lock().unwrap(); let first = key("x");
    let ticket = s.begin(token,first.clone(),spec(4)).unwrap();
    s.commit(&first,ticket,&[1,2,3,4]).unwrap();
    s.retire_revision(token,"model","v1").unwrap();
    let mut second = key("x"); second.revision = "v2".into();
    let ticket = s.begin(token,second.clone(),spec(4)).unwrap();
    s.commit(&second,ticket,&[4,3,2,1]).unwrap();
    assert!(s.retire_revision(token,"model","v2").is_err());
    assert_eq!(s.acquire(&second,&spec(4)).unwrap().bytes(),&[4,3,2,1]);
    assert_eq!(s.used_bytes(),reserved());
}
