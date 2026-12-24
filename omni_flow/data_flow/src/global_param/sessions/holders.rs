//! Session policy tracks actual request holders, never a fixed role list.
use super::*;
#[derive(Default)]
pub(crate) struct SessionHolders {scopes:Mutex<HashMap<(u64,u64,u64),std::sync::Weak<RequestScope>>>}
impl SessionHolders {
    pub(crate) fn note(&self,scope:&Arc<RequestScope>)->Result<()> {
        scope.check()?;let owner=scope.owner();let key=(owner.epoch,owner.id,scope.request());
        let mut scopes=self.scopes.lock();
        if scopes.get(&key).and_then(std::sync::Weak::upgrade).is_some_and(|held|Arc::ptr_eq(&held,scope)) {return Ok(());}
        if scopes.len()>=65536 {scopes.retain(|_,weak|weak.upgrade().is_some_and(|s|!s.released()));}
        if scopes.len()>=65536 {return Err(DataFlowError::Exhausted("session request holders".into()));}
        scopes.insert(key,Arc::downgrade(scope));Ok(())
    }
    pub(crate) fn active(&self)->bool {
        let mut scopes=self.scopes.lock();scopes.retain(|_,weak|weak.upgrade().is_some_and(|s|!s.released()));!scopes.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_request_holds_the_session_until_its_own_drain_without_role_metadata() {
        let closed=Arc::new(std::sync::atomic::AtomicBool::new(false));
        let owner=crate::lifecycle::OwnerToken {epoch:1,id:1};
        let upstream=Arc::new(RequestScope::new(owner,1,closed.clone()));
        let downstream=Arc::new(RequestScope::new(owner,2,closed));
        let holders=SessionHolders::default();
        for _ in 0..100 {holders.note(&upstream).unwrap();}
        holders.note(&downstream).unwrap();assert_eq!(holders.scopes.lock().len(),2);
        upstream.release();assert!(holders.active());
        downstream.cancel();assert!(holders.active(),"cancellation does not acknowledge IO drain");
        downstream.release();assert!(!holders.active());assert!(holders.scopes.lock().is_empty());
    }
}
