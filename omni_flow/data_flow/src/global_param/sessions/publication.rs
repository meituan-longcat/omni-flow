//! Queue ownership of immutable Ready inputs, not a producer-ready claim.
use super::*;

pub(crate) struct PublicationSources {
    _leases:Vec<ReplicaLease>,
    pub bytes:usize,
    charge:capacity::Charge,
}
impl PublicationSources {
    pub(crate) fn mark_waiting(&mut self)->Result<()> {self.charge.mark_waiting()}
}
impl SessionStore {
    pub(crate) fn uses_store(&self,store:&Arc<ReplicaStore>)->bool {Arc::ptr_eq(&self.replicas,store)}
    pub(crate) fn owns_token(&self,token:SessionToken)->bool {token.epoch==self.epoch && token.instance==self.instance}
    pub(crate) fn check_publication_session(&self,token:SessionToken)->Result<()> {
        if self.session(token)?.lock().closed {return Err(DataFlowError::Stale("closed publication session".into()));}
        Ok(())
    }
    /// Bounded, off-scheduler-lock pinning before queue admission. Pending work
    /// uses its own hard page quota; it cannot consume commit/snapshot capacity.
    /// Cancelled/rejected submissions remain charged until real leases drop.
    pub(crate) fn pin_publication(&self,scope:&RequestScope,token:SessionToken,
        updates:&[StreamUpdate],max_bytes:usize)->Result<PublicationSources> {
        self.check_scope(scope)?;
        let session=self.session(token)?;
        if session.lock().closed {return Err(DataFlowError::Stale("closed publication session".into()));}
        if updates.len()>self.limits.max_streams {
            return Err(DataFlowError::Invalid("publication stream batch".into()));
        }
        let mut names=HashSet::new();let mut pages=0usize;
        for update in updates {
            if update.stream.is_empty() || update.stream.len()>128 || !names.insert(&update.stream)
                || update.start>self.limits.max_pages_per_session {
                return Err(DataFlowError::Invalid("publication stream update".into()));
            }
            pages=pages.checked_add(update.pages.len()).filter(|n|*n<=self.limits.max_pages_per_session)
                .ok_or_else(||DataFlowError::Exhausted("publication source pages".into()))?;
        }
        let charge=self.capacity.sources(pages)?;
        let mut held=PublicationSources {_leases:Vec::with_capacity(pages),charge,bytes:0};
        for reference in updates.iter().flat_map(|u|&u.pages) {
            scope.check()?;
            // ReplicaStore::acquire accepts immutable Ready only. Device pages
            // enter through real copy completion or the fixed native rank set;
            // an IPC pointer/record message cannot create a Ready replica.
            let lease=self.replicas.acquire(&reference.page,&reference.replica)?;
            held.bytes=held.bytes.checked_add(lease.allocation().bytes).filter(|n|*n<=max_bytes)
                .ok_or_else(||DataFlowError::Exhausted("publication source byte budget".into()))?;
            held._leases.push(lease);
        }
        scope.check()?;Ok(held)
    }
}
