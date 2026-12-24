use omni_flow_data_flow_v2::{tmp_param::TmpParams, weight_share::{WeightKey, WeightShare}};
use std::sync::Arc;

#[test]
fn temporary_release_keeps_reader_and_budget_until_last_lease() {
    use omni_flow_data_flow_v2::tmp_param::{TmpLimits, TmpOutput};
    let pool = TmpParams::new(1, TmpLimits {capacity_bytes: 4, max_owners: 2, max_outputs_per_owner: 2, max_output_bytes: 4, max_cache_entries: 0}).unwrap();
    let request = pool.open().unwrap(); let other = pool.open().unwrap();
    let mut leases = pool.publish_batch(request, vec![TmpOutput {name: "output".into(), bytes: vec![1,2,3,4]}]).unwrap();
    let lease = leases.pop().unwrap();
    pool.close(request).unwrap();
    assert_eq!(lease.bytes(), &[1,2,3,4]);
    assert!(pool.publish_batch(other, vec![TmpOutput {name: "output".into(), bytes: vec![5]}]).is_err());
    drop(lease);
    assert_eq!(pool.used_bytes(), 0);
    assert!(pool.publish_batch(other, vec![TmpOutput {name: "output".into(), bytes: vec![5]}]).is_ok());
}

#[test]
fn immutable_weight_reuses_storage_and_survives_revision_retirement() {
    use omni_flow_data_flow_v2::weight_share::{WeightLimits, WeightSpec, Dtype};
    let weights = WeightShare::new(1, WeightLimits {capacity_bytes: 65536,max_weights: 2,max_weight_bytes: 8}).unwrap();
    let key = WeightKey { model: "model".into(), revision: "v1".into(), tensor: "embedding".into() };
    let spec = WeightSpec {dtype: Dtype::U8, shape: vec![2]};
    let token = weights.try_load_lock().unwrap();
    let ticket = weights.begin(token,key.clone(),spec.clone()).unwrap();
    let a = weights.commit(&key,ticket,&[1,2]).unwrap();
    let b = weights.acquire(&key,&spec).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert!(weights.commit(&key,ticket,&[3,4]).is_err());
    weights.retire_revision(token,"model", "v1").unwrap();
    assert!(weights.acquire(&key,&spec).is_err());
    assert_eq!(a.bytes(), &[1,2]);
}
