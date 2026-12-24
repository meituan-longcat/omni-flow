use super::*;
use std::sync::Arc;
fn page(component:usize,page_id:u64)->PageIdentity {PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),
    component:format!("component-{component}").into(),page_id}}
fn group(components:usize,ids:Arc<[u64]>)->AllocationGroup {
    AllocationGroup {persistent_workspace:false,reuse:None,aligned:true,branches:(0..components).map(|component|AllocationBranch {
        branch:component as u64,plan:AllocationPlan {target:ReplicaKey {layout:"full".into(),location:Location {
            endpoint:"local".into(),epoch:1,pool:format!("pool-{component}"),
            storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}},page_bytes:8,
            read_pages:super::super::read_pages::ReadPages::uniform(page(component,0),ids.clone()),cow_sources:Vec::new(),scratch_pages:1, cow_copy_bytes: Vec::new()},
    }).collect()}
}
#[test]
fn bounded_logical_delta_matches_complete_union_for_compact_expanded_cow_and_namespaces() {
    let mut group=group(3,vec![7,2,7,0,4].into());
    group.branches[1].plan.read_pages=vec![page(1,7),page(1,9),PageIdentity {revision:"different".into(),..page(1,7)}].into();
    let target=group.branches[2].plan.target.clone();
    group.branches[2].plan.cow_sources=vec![(page(2,2),target.clone()),(PageIdentity {parameter:"other".into(),..page(2,7)},target)];
    let protected=HashSet::from([page(0,2).logical_key(),page(0,99).logical_key()]);
    let original=protected.clone();let mut all=protected.clone();group.extend_logical_protection(&mut all);
    let expected=all.difference(&protected).cloned().collect::<HashSet<_>>();
    assert_eq!(expected.len(),6);
    for budget in 0..=expected.len()+1 {
        let delta=group.logical_protection_delta(&protected,budget);
        if budget<expected.len() {assert!(delta.is_none());}else {assert_eq!(delta.unwrap(),expected);}
        assert_eq!(protected,original,"declined plans never install partial protection");
    }
}
#[test]
fn shared_long_prefix_uses_only_new_logical_budget_across_components() {
    let original=group(27,(0..960).collect::<Vec<_>>().into());
    let mut protected=HashSet::new();original.extend_logical_protection(&mut protected);assert_eq!(protected.len(),960);
    assert!(original.logical_protection_delta(&protected,0).unwrap().is_empty());
    let extended=group(27,(0..963).collect::<Vec<_>>().into());
    assert!(extended.logical_protection_delta(&protected,2).is_none());
    assert_eq!(extended.logical_protection_delta(&protected,3).unwrap(),(960..963).map(|id|page(0,id).logical_key()).collect());
    // Numeric IDs alone must not alias another namespace, even with full overlap.
    let mut other=original.clone();
    for branch in &mut other.branches {
        branch.plan.read_pages=super::super::read_pages::ReadPages::uniform(
            PageIdentity {schema:"other-schema".into(),..page(branch.branch as usize,0)},(0..960).collect::<Vec<_>>().into());
    }
    assert!(other.logical_protection_delta(&protected,256).is_none());
}
