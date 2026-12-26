//! Request-owned references in the existing Tmp facade. Lifecycle authority is
//! the scheduler; this module neither issues requests nor retains tombstones.
use super::*;
impl TmpParams {
    /// Release only these names from a live or closing canonical request.
    /// Native callers have already drained their exact producer/read grants.
    pub(crate) fn release_request_names(&self,id:OwnerId,request:u64,names:&[String])->Result<usize> {
        if names.is_empty() {return Ok(0);}
        let names=names.iter().map(|name|super::tensors::scoped(request,name)).collect::<Result<Vec<_>>>()?;
        // Cleanup can name already retired or never-installed producers as
        // well as current snapshots. The live-output capacity is an admission
        // limit, not a bound on this idempotent cleanup selection.
        if names.len()>256 || names.iter().collect::<HashSet<_>>().len()!=names.len() {
            return Err(DataFlowError::Invalid("temporary release selection".into()));
        }
        let scope=self.lookup(id)?;
        let retired={let mut owner=scope.lock();Self::active(&owner)?;
            if names.iter().any(|name|owner.outputs.get(name).is_some_and(|o|
                o.request.as_ref().is_none_or(|scope|scope.request()!=request))) {
                return Err(DataFlowError::Invalid("temporary release belongs to another request".into()));
            }
            names.iter().filter_map(|name|owner.outputs.remove(name)).collect::<Vec<_>>()};
        let count=retired.len();drop(retired);Ok(count)
    }
    pub(super) fn check_request(request: Option<&Arc<RequestScope>>) -> Result<()> {
        if let Some(request)=request { request.check()?; }
        Ok(())
    }
    /// Called after canonical cancel/release fences admission. The caller must
    /// not use this as a separate cancellation API. Scan is bounded by the owner
    /// output limit, not by all MM outputs; deallocation runs outside the lock.
    pub(crate) fn release_request(&self, id: OwnerId, request: u64) -> Result<usize> {
        let scope=match self.lookup(id) {
            Ok(scope)=>scope,
            Err(DataFlowError::Stale(_))=>return Ok(0), // common owner cleanup won
            Err(error)=>return Err(error),
        };
        let retired={
            let mut owner=scope.lock();
            let names: Vec<_>=owner.outputs.iter().filter(|(_,o)|
                o.request.as_ref().is_some_and(|s|s.request()==request)).map(|(n,_)|n.clone()).collect();
            // Never discard a live request accidentally through this helper.
            if names.iter().any(|n|owner.outputs[n].check().is_ok()) {
                return Err(DataFlowError::Invalid("temporary request is not cancelled".into()));
            }
            owner.tensor_operations.retain(|(r,_),_|*r!=request);
            names.into_iter().map(|n|owner.outputs.remove(&n).unwrap()).collect::<Vec<_>>()
        };
        let count=retired.len();drop(retired);Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pool() -> TmpParams {
        TmpParams::new(1,TmpLimits {capacity_bytes:16,max_owners:4,max_outputs_per_owner:8,
            max_output_bytes:16,max_cache_entries:4}).unwrap()
    }
    fn scope(owner: OwnerId, request: u64) -> Arc<RequestScope> {
        Arc::new(RequestScope::new(owner,request,Arc::new(AtomicBool::new(false))))
    }
    fn put(p: &TmpParams, scope: &Arc<RequestScope>, name: &str, byte: u8) -> TmpLease {
        p.publish_request_batch(scope,vec![TmpOutput {name:name.into(),bytes:vec![byte]}]).unwrap().pop().unwrap()
    }
    #[test]
    fn cleanup_selection_can_include_absent_names_beyond_live_capacity() {
        let p=pool();let owner=p.open().unwrap();let request=scope(owner,11);
        let physical=super::super::tensors::scoped(11,"live").unwrap();
        let reader=put(&p,&request,"live",7);
        // Typed outputs use scoped names; keep the same actual lease and scope.
        {let scope=p.lookup(owner).unwrap();let mut state=scope.lock();
            let output=state.outputs.remove("live").unwrap();state.outputs.insert(physical,output);}
        let mut names=(0..16).map(|index|format!("retired-{index}")).collect::<Vec<_>>();
        names.push("live".into());
        assert_eq!(p.release_request_names(owner,11,&names).unwrap(),1);
        assert_eq!(p.release_request_names(owner,11,&names).unwrap(),0);
        assert_eq!(reader.bytes(),&[7]);
        assert!(p.release_request_names(owner,11,&vec!["duplicate".into();2]).is_err());
        assert!(p.release_request_names(owner,11,&(0..257).map(|i|i.to_string()).collect::<Vec<_>>()).is_err());
        drop(reader);assert_eq!(p.used_bytes(),0);
    }
    #[test]
    fn cancellation_fences_access_before_cleanup_but_preserves_other_request_cache_and_readers() {
        let p=pool();let a=p.open().unwrap();let b=p.open().unwrap();
        let first=scope(a,1);let other=scope(a,2);let consumer=scope(b,1);
        let reader=put(&p,&first,"x",1);put(&p,&other,"y",2);
        p.publish_cache_batch(a,vec![CachePublication {name:"x".into(),key:"k".into(),aux:None}]).unwrap();
        assert!(p.release_request(a,1).is_err());
        first.cancel();
        assert!(p.acquire(a,"x").is_err());assert!(p.acquire(a,"y").is_ok());
        assert!(p.publish_request_batch(&first,vec![TmpOutput {name:"late".into(),bytes:vec![3]}]).is_err());
        assert!(p.query_request_cache_batch(&first,vec![CacheQuery {name:"q".into(),key:"k".into(),preferred_pools:vec![]}]).is_err());
        assert!(p.publish_cache_batch(a,vec![CachePublication {name:"x".into(),key:"late".into(),aux:None}]).is_err());
        assert!(p.transfer_request_refs(a,&[ShareTarget {owner:b,names:vec!["x".into()]}],&[consumer.clone()],false).is_err());
        assert_eq!(p.release_request(a,1).unwrap(),1);assert_eq!(p.release_request(a,1).unwrap(),0);
        let hit=p.query_request_cache_batch(&consumer,vec![CacheQuery {name:"q".into(),key:"k".into(),preferred_pools:vec![]}]).unwrap();
        assert!(hit[0].hit);assert_eq!(reader.bytes(),&[1]);assert_eq!(p.used_bytes(),2);
        assert_eq!(p.acquire(a,"y").unwrap().bytes(),&[2]);
        consumer.cancel();assert_eq!(p.release_request(b,1).unwrap(),1);drop(reader);
        assert_eq!(p.clear_cache(),1);assert_eq!(p.used_bytes(),1);
    }
    #[test]
    fn handoff_changes_request_ownership_and_source_cancel_does_not_revoke_target() {
        let p=pool();let a=p.open().unwrap();let b=p.open().unwrap();
        let source=scope(a,1);let target=scope(b,5);let next=scope(a,2);
        put(&p,&source,"x",1);
        p.transfer_request_refs(a,&[ShareTarget {owner:b,names:vec!["x".into()]}],&[target.clone()],true).unwrap();
        source.cancel();assert_eq!(p.release_request(a,1).unwrap(),0);
        assert_eq!(p.acquire(b,"x").unwrap().bytes(),&[1]);
        put(&p,&next,"x",2);assert_eq!(p.release_request(a,1).unwrap(),0);
        assert_eq!(p.acquire(a,"x").unwrap().bytes(),&[2]);
        target.cancel();assert_eq!(p.release_request(b,5).unwrap(),1);assert_eq!(p.used_bytes(),1);
    }
    #[test]
    fn cancelled_target_aborts_entire_fanout_and_does_not_move_source() {
        let p=pool();let a=p.open().unwrap();let b=p.open().unwrap();let c=p.open().unwrap();
        let source=scope(a,1);let good=scope(b,1);let bad=scope(c,1);put(&p,&source,"x",1);bad.cancel();
        assert!(p.transfer_request_refs(a,&[ShareTarget {owner:b,names:vec!["x".into()]},
            ShareTarget {owner:c,names:vec!["x".into()]}],&[good,bad],false).is_err());
        assert!(p.acquire(a,"x").is_ok());assert!(p.acquire(b,"x").is_err());assert!(p.acquire(c,"x").is_err());
        assert_eq!(p.used_bytes(),1);
    }
    #[test]
    fn cancel_cleanup_racing_publish_never_resurrects_request_outputs() {
        for _ in 0..100 {
            let p=pool();let a=p.open().unwrap();let first=scope(a,1);let barrier=std::sync::Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(||{barrier.wait();first.cancel();p.release_request(a,1).unwrap();});
                s.spawn(||{barrier.wait();let _=p.publish_request_batch(&first,vec![TmpOutput {name:"x".into(),bytes:vec![1]}]);});
            });
            assert!(p.acquire(a,"x").is_err());assert_eq!(p.used_bytes(),0);
            assert_eq!(p.lookup(a).unwrap().lock().outputs.len(),0);
        }
    }
}
