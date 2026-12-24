//! Bounded reference accounting, not an allocator or another wait queue.
//! A commit reserves pages + projection bytes atomically before reading data;
//! failed reservations cannot wake themselves by rolling back half a charge.
use super::*;
use crate::memory::{CapacityEvents,CapacityTicket};

type RetainedReplica=Arc<ReplicaAddress>;
#[derive(Default)]
struct Usage {sources:usize,waiting_sources:usize,pages:usize,bytes:usize,sessions:HashMap<SessionToken,usize>}
pub(super) struct SessionCapacity {
    limits:SessionLimits,used:Mutex<Usage>,revision:Arc<AtomicU64>,events:Option<Arc<CapacityEvents>>,
}
pub(crate) struct Charge {
    budget:Arc<SessionCapacity>,pages:usize,bytes:usize,source:bool,waiting:bool,retained:Option<SessionToken>,
}
impl Charge {
    pub(super) fn bytes(&self)->usize {self.bytes}
    pub(super) fn disarm_retained(&mut self,session:SessionToken)->usize {
        if !self.source && self.bytes==0 && self.retained==Some(session) {
            let pages=self.pages;
            self.pages=0;
            self.retained=None;
            pages
        } else {0}
    }
    pub(super) fn mark_waiting(&mut self)->Result<()> {
        if self.waiting || self.pages==0 {return Ok(());}
        assert!(self.source);
        let mut used=self.budget.used.lock();
        if used.waiting_sources+self.pages>self.budget.limits.max_publication_pages-self.budget.limits.max_pages_per_session {
            return Err(DataFlowError::Capacity("publication predecessor source reserve".into()));
        }
        used.waiting_sources+=self.pages;self.waiting=true;Ok(())
    }
}
impl Drop for Charge {
    fn drop(&mut self) {
        if self.pages==0 && self.bytes==0 && self.retained.is_none() {return;}
        let mut returned=self.bytes>0;
        {
            let mut used=self.budget.used.lock();
            if self.source {
                used.sources-=self.pages;returned|=self.pages>0;
                if self.waiting {used.waiting_sources-=self.pages;}
            } else {
                if let Some(session)=&self.retained {
                    let count=used.sessions.get_mut(session).expect("session retention count");
                    *count-=self.pages;
                    if *count==0 {used.sessions.remove(session);}
                }
                used.pages-=self.pages;returned|=self.pages>0;
                used.bytes-=self.bytes;
            }
        }
        // Source returns cannot make a version-budget waiter retryable.
        if !self.source && returned {
            self.budget.revision.try_update(Ordering::Release,Ordering::Relaxed,|n|n.checked_add(1))
                .expect("session capacity revision exhausted");
        }
        if returned {if let Some(events)=&self.budget.events {events.notify();}}
    }
}
impl SessionCapacity {
    pub(super) fn new(limits:SessionLimits,events:Option<Arc<CapacityEvents>>)->Arc<Self> {
        Arc::new(Self {limits,events,used:Mutex::new(Usage::default()),revision:Arc::new(AtomicU64::new(0))})
    }
    fn charge(self:&Arc<Self>,pages:usize,bytes:usize,source:bool)->Charge {
        Charge {budget:self.clone(),pages,bytes,source,waiting:false,retained:None}
    }
    pub(super) fn sources(self:&Arc<Self>,pages:usize)->Result<Charge> {
        if pages>self.limits.max_publication_pages {return Err(DataFlowError::Exhausted("publication source footprint".into()));}
        let mut used=self.used.lock();
        if used.sources+pages>self.limits.max_publication_pages {return Err(DataFlowError::Capacity("publication source capacity".into()));}
        used.sources+=pages;Ok(self.charge(pages,0,true))
    }
    pub(super) fn reserve(self:&Arc<Self>,session:Option<SessionToken>,pages:usize,bytes:usize)->Result<(Charge,Charge)> {
        if pages>self.limits.max_retained_pages || bytes>self.limits.max_retained_bytes {
            return Err(DataFlowError::Exhausted("session retained footprint".into()));
        }
        let mut used=self.used.lock();
        if used.pages+pages>self.limits.max_retained_pages
            || bytes>self.limits.max_retained_bytes-used.bytes {
            return Err(DataFlowError::Capacity(format!("session retained capacity: pages used={} limit={}, derived bytes used={} requested={} limit={}",used.pages,self.limits.max_retained_pages,used.bytes,bytes,self.limits.max_retained_bytes)));
        }
        used.pages+=pages;used.bytes+=bytes;
        if pages>0 {if let Some(session)=session {*used.sessions.entry(session).or_default()+=pages;}}
        let mut charge=self.charge(pages,0,false);charge.retained=session.filter(|_|pages>0);
        Ok((charge,self.charge(0,bytes,false)))
    }
    /// The canonical SessionPages index admits each new HeldPage once.
    /// Capacity keeps counts only; page identities and sharing belong to that
    /// index, not a second session/page reference ledger. A dying HeldPage may
    /// still be draining its destructor: its charge remains until that release,
    /// and a concurrent admission retries on the original capacity event.
    pub(super) fn retain_each(self:&Arc<Self>,session:SessionToken,pages:impl IntoIterator<Item=RetainedReplica,IntoIter:ExactSizeIterator>,bytes:usize)->Result<(Vec<(RetainedReplica,Charge)>,Charge)> {
        let pages=pages.into_iter();
        let (mut batch,projection)=self.reserve(Some(session),pages.len(),bytes)?;
        let charges=pages.map(|key| {
            let mut charge=self.charge(1,0,false);charge.retained=Some(session);(key,charge)
        }).collect();
        batch.pages=0;batch.retained=None;
        Ok((charges,projection))
    }
    pub(super) fn release_retained_batch(&self,session:SessionToken,pages:usize) {
        if pages==0 {return;}
        {
            let mut used=self.used.lock();
            let count=used.sessions.get_mut(&session).expect("session retention count");
            *count-=pages;
            if *count==0 {used.sessions.remove(&session);}
            used.pages-=pages;
        }
        self.revision.try_update(Ordering::Release,Ordering::Relaxed,|n|n.checked_add(1))
            .expect("session capacity revision exhausted");
        if let Some(events)=&self.events {events.notify();}
    }
    pub(super) fn page_limit(&self)->usize {self.limits.max_pages_per_session}
    pub(super) fn check_commit_footprint(&self,pages:impl IntoIterator<Item=RetainedReplica>,bytes:usize,old:&SessionState)->Result<()> {
        let mut footprint=pages.into_iter().collect::<HashSet<_>>();
        for chain in old.streams.values() {for page in chain.iter() {footprint.insert(page.address.clone());}}
        let old_bytes=old.attachment.as_ref().map_or(0,|a|a.charge.bytes());
        // Only genuinely different old/new replicas need simultaneous space.
        if footprint.len()>self.limits.max_retained_pages || bytes>self.limits.max_retained_bytes.saturating_sub(old_bytes) {
            return Err(DataFlowError::Exhausted("session old+new commit footprint".into()));
        }
        Ok(())
    }
    pub(crate) fn ticket(&self)->CapacityTicket {CapacityTicket::from_revision(self.revision.clone())}
    pub(super) fn retained_pages(&self)->usize {let u=self.used.lock();u.pages+u.sources}
    pub(super) fn retained_bytes(&self)->usize {self.used.lock().bytes}
    pub(super) fn retained_sessions(&self)->usize {self.used.lock().sessions.len()}
    pub(super) fn publication_pages(&self)->usize {self.used.lock().sources}
    pub(super) fn waiting_publication_pages(&self)->usize {self.used.lock().waiting_sources}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference_key()->ReplicaKey {
        ReplicaKey {layout:"full".into(),location:crate::memory::Location {endpoint:"local".into(),epoch:1,pool:"p".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}}
    }
    fn reference_page(parameter:&str,page_id:u64)->PageIdentity {
        PageIdentity {parameter:parameter.into(),revision:"r".into(),schema:"s".into(),component:"x".into(),page_id}
    }
    fn reference_store()->Arc<ReplicaStore> {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        transport.register_location(reference_key().location,6,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));
        omni_native_runtime::task::block_on(async {
            for parameter in ["resource","other"] {for id in 1..=3 {
                drop(store.initialize(&reference_page(parameter,id),&reference_key(),&[id as u8;8]).await.unwrap());
            }}
        });store
    }
    fn reference(store:&ReplicaStore,parameter:&str,id:u64)->Arc<ReplicaAddress> {
        Arc::new(store.resolve_replica(&reference_page(parameter,id),&reference_key()).unwrap())
    }
    fn limits()->SessionLimits {SessionLimits {max_sessions:8,max_streams:4,max_pages_per_session:4,
        max_retained_pages:8,max_publication_pages:8,max_retained_bytes:16}}
    #[test]
    fn failed_joint_reservation_and_source_free_do_not_change_the_retained_ticket() {
        let events=Arc::new(CapacityEvents::default());let budget=SessionCapacity::new(limits(),Some(events.clone()));
        let (pages,bytes)=budget.reserve(None,4,16).unwrap();let ticket=budget.ticket();let observed=events.observe();
        for _ in 0..100 {
            assert!(matches!(budget.reserve(None,4,1),Err(DataFlowError::Capacity(_))));
            assert_eq!(budget.retained_pages(),4);assert_eq!(budget.retained_bytes(),16);assert!(ticket.unchanged());
        }
        let source=budget.sources(4).unwrap();drop(source);assert!(ticket.unchanged());
        drop(bytes);assert!(!ticket.unchanged());
        // Release between the failed check and waiting must not lose its wake.
        events.wait(observed,None);
        let extra=budget.reserve(None,4,16).unwrap();drop(extra);drop(pages);
        assert_eq!((budget.retained_pages(),budget.retained_bytes()),(0,0));
    }
    #[test]
    fn concurrent_waiting_source_admission_has_one_winner_and_returns_every_charge() {
        for _ in 0..32 {
            let budget=SessionCapacity::new(limits(),None);let mut a=budget.sources(4).unwrap();let mut b=budget.sources(4).unwrap();
            let barrier=std::sync::Barrier::new(2);
            std::thread::scope(|threads| {
                let x=threads.spawn(||{barrier.wait();a.mark_waiting()});let y=threads.spawn(||{barrier.wait();b.mark_waiting()});
                assert_ne!(x.join().unwrap().is_ok(),y.join().unwrap().is_ok());
            });
            assert_eq!(budget.waiting_publication_pages(),4);assert_eq!(budget.publication_pages(),8);
            drop(a);drop(b);assert_eq!(budget.waiting_publication_pages(),0);assert_eq!(budget.publication_pages(),0);
        }
    }
    #[test]
    fn repeated_session_holders_do_not_consume_capacity_or_signal_false_wakeups() {
        let budget=SessionCapacity::new(limits(),None);
        let session=SessionToken {epoch:1,instance:1,id:1};
        let store=reference_store();
        let pages=Arc::new(SessionPages::new(session,None,store.clone(),budget.clone()));
        let reference=PageRef {page:reference_page("resource",1),replica:reference_key()};
        let held=HashMap::new();
        let current=pages.acquire_ordered([&reference],&held,0).unwrap();let ticket=budget.ticket();
        for _ in 0..100 {
            let view=pages.acquire_ordered([&reference,&reference],&held,0).unwrap();
            assert!(Arc::ptr_eq(&current.0[0],&view.0[0]));
            assert_eq!(budget.retained_pages(),1);drop(view);assert!(ticket.unchanged());
        }
        let other_pages=Arc::new(SessionPages::new(SessionToken {id:2,..session},None,store,budget.clone()));
        let other=other_pages.acquire_ordered([&reference],&held,0).unwrap();assert_eq!(budget.retained_pages(),2);
        let isolated=PageRef {page:reference_page("other",1),replica:reference_key()};
        let isolated=pages.acquire_ordered([&isolated],&held,0).unwrap();assert_eq!(budget.retained_pages(),3);
        drop(isolated);drop(other);drop(current);assert_eq!(budget.retained_pages(),0);assert!(budget.used.lock().sessions.is_empty());
    }
    #[test]
    fn limits_require_an_explicit_bounded_source_reserve() {
        let base=limits();assert!(base.validate().is_ok());
        // The shared publication budget can exceed one session's page limit.
        for max_publication_pages in [base.max_pages_per_session,1_048_577,16_777_216] {
            let changed=SessionLimits {max_publication_pages,..base.clone()};assert!(changed.validate().is_ok());
        }
        for max_publication_pages in [0,3,16_777_217] {
            let changed=SessionLimits {max_publication_pages,..base.clone()};assert!(changed.validate().is_err());
        }
        let mut json=serde_json::to_value(&base).unwrap();json.as_object_mut().unwrap().remove("max_publication_pages");
        assert!(serde_json::from_value::<SessionLimits>(json).is_err(),"do not silently expand an old configuration's bound");
    }
    #[test]
    fn individual_charges_preserve_partial_release_and_atomic_capacity() {
        let budget=SessionCapacity::new(limits(),None);
        let session=SessionToken {epoch:1,instance:1,id:1};
        let store=reference_store();let reference=|page_id|reference(&store,"resource",page_id);
        let (mut charges,projection)=budget.retain_each(session,[reference(1),reference(2),reference(1)].into_iter().collect::<HashSet<_>>(),8).unwrap();
        assert_eq!(charges.len(),2);assert_eq!((budget.retained_pages(),budget.retained_bytes()),(2,8));
        let ticket=budget.ticket();
        assert!(budget.retain_each(session,[reference(3)].into_iter().collect::<HashSet<_>>(),9).is_err());
        assert_eq!((budget.retained_pages(),budget.retained_bytes()),(2,8));assert!(ticket.unchanged());
        let (extra,empty)=budget.retain_each(session,[reference(3)].into_iter().collect::<HashSet<_>>(),0).unwrap();
        let at=charges.iter().position(|(key,_)|key.identity().page_id==1).unwrap();drop(charges.swap_remove(at));
        assert_eq!(budget.retained_pages(),2);assert!(!ticket.unchanged());
        drop(charges);assert_eq!(budget.retained_pages(),1);assert!(!ticket.unchanged());
        drop(extra);drop(empty);assert_eq!((budget.retained_pages(),budget.retained_bytes()),(0,8));
        drop(projection);assert_eq!(budget.retained_bytes(),0);assert!(budget.used.lock().sessions.is_empty());
    }

}
