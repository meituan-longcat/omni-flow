//! Capacity notifications and physical workspace occupancy projections.
//! Capture a revision before checking work; wait atomically checks it again.
//! No entry reserves a slot; the physical arena is the allocation authority.
use super::Location;
use crate::types::{DataFlowError,Result};
use parking_lot::{Condvar, Mutex};
use std::{collections::{HashMap,HashSet}, sync::{Arc, atomic::{AtomicU64, AtomicUsize, Ordering}}, time::Instant};

#[derive(Default)]
struct State { revision: u64, pool_revision:u64, pools: HashMap<Location, RegisteredPool> }
// Registered geometry plus long-lived private occupancy. The latter is charged
// only after physical allocation and travels with its original ownership fence.
struct RegisteredPool { revision:Arc<AtomicU64>, reclaim_revision:Arc<AtomicU64>, location:Arc<Location>, slots:usize, bytes:usize,
    persistent:Arc<AtomicUsize> }

/// Capacity projection of already allocated workspace. The original physical
/// PrivateBatch owns this charge and retains it if freeing is uncertain.
pub(crate) struct PersistentWorkspaceCharge {
    events:Arc<CapacityEvents>, pools:Vec<(Location,Arc<AtomicUsize>,usize)>,
}
impl Drop for PersistentWorkspaceCharge {
    fn drop(&mut self) {
        let mut state=self.events.state.lock();let mut changed=HashSet::new();
        for (location,used,count) in &self.pools {
            used.fetch_sub(*count,Ordering::AcqRel);
            if let Some(pool)=state.pools.get(location).filter(|pool|Arc::ptr_eq(&pool.persistent,used)) {
                if changed.insert(Arc::as_ptr(&pool.revision) as usize) {pool.revision.fetch_add(1,Ordering::Release);}
            }
        }
        self.events.pool_changed(&mut state);self.events.advance(&mut state);
        drop(state);self.events.signal_async();
    }
}

/// A notification snapshot, never a slot capability. Queue eligibility reads
/// one atomic per waiting item, not a shared registry lock per item.
#[derive(Clone, Debug)]
pub struct CapacityTicket { revision: Arc<AtomicU64>, observed: u64, location: Option<Arc<Location>> }
impl CapacityTicket {
    /// Logical budgets share the existing scheduler wakeup, without pretending
    /// to be a physical pool or depending on unrelated pool frees.
    pub(crate) fn from_revision(revision:Arc<AtomicU64>)->Self {
        Self {observed:revision.load(Ordering::Acquire),revision,location:None}
    }
    pub(crate) fn location(&self)->Option<&Location> {self.location.as_deref()}
    pub(crate) fn unchanged(&self) -> bool { self.revision.load(Ordering::Acquire) == self.observed }
    pub(crate) fn coalesce(tickets:&mut Vec<Self>) {
        // Preserve the oldest observation when equivalent owner counters were
        // sampled across a release. Keeping a newer snapshot could lose a wake.
        let mut indices=HashMap::new();let mut unique:Vec<Self>=Vec::with_capacity(tickets.len());
        for ticket in tickets.drain(..) {
            let id=Arc::as_ptr(&ticket.revision) as usize;
            if let Some(index)=indices.get(&id).copied() {
                let prior:&mut Self=&mut unique[index];prior.observed=prior.observed.min(ticket.observed);
            } else {indices.insert(id,unique.len());unique.push(ticket);}
        }
        *tickets=unique;
    }
}

#[derive(Default)]
pub struct CapacityEvents {
    state: Mutex<State>,
    revision: AtomicU64,
    changed: Condvar,
    async_changed: omni_native_runtime::io::Notify,
    worker_wake_all: omni_native_runtime::io::Notify,
    worker_wake_fast: omni_native_runtime::io::Notify,
    worker_wake_all_rev: AtomicU64,
    worker_wake_fast_rev: AtomicU64,
    worker_schedulers: AtomicUsize,
    reactor: Mutex<Option<std::sync::Weak<std::os::unix::net::UnixStream>>>,
}

#[path="capacity/notifications.rs"]
mod notifications;

impl CapacityEvents {
    pub(crate) fn retired(&self,location:&Location) {
        let mut state=self.state.lock();
        if let Some(pool)=state.pools.remove(location) {pool.revision.fetch_add(1,Ordering::Release);self.pool_changed(&mut state);self.advance(&mut state);drop(state);self.signal_async();}
    }
    /// Reuse the service reactor's nonblocking wake socket; no watcher thread.
    pub(crate) fn attach_reactor(&self,wake:&Arc<std::os::unix::net::UnixStream>) { *self.reactor.lock()=Some(Arc::downgrade(wake)); }
    pub(crate) fn pool_observe(&self)->u64 {self.state.lock().pool_revision}
    /// Occupancy increased: wake policy observation without claiming capacity
    /// became available or invalidating any blocked allocation's free ticket.
    pub(crate) fn allocated(&self) {self.pool_changed(&mut self.state.lock());}
    fn pool_changed(&self,state:&mut State) {
        state.pool_revision=state.pool_revision.checked_add(1).expect("pool wake revision exhausted");
        self.signal_reactor();
    }
    pub(crate) fn reserved_prefix(&self,location:&Location,usable:usize) {
        let mut state=self.state.lock();let pool=state.pools.get_mut(location).expect("registered physical pool");
        if pool.slots!=usable {pool.slots=usable;pool.revision.fetch_add(1,Ordering::Release);self.pool_changed(&mut state);self.advance(&mut state);drop(state);self.signal_async();}
    }
    pub(crate) fn registered(&self, location: Location, slots:usize, bytes:usize) {
        let mut state = self.state.lock();
        assert!(state.pools.insert(location.clone(), RegisteredPool {revision:Arc::new(AtomicU64::new(0)),reclaim_revision:Arc::new(AtomicU64::new(0)),location:Arc::new(location),slots,bytes,persistent:Arc::new(AtomicUsize::new(0))}).is_none());
        self.pool_changed(&mut state);
        self.advance(&mut state);
        drop(state);self.signal_async();
    }
    /// Startup projection of the allocator's immutable owner membership.
    /// Both kinds of notification are shared, but remain distinct: releasing
    /// a reader permits eviction; it does not manufacture a free slot.
    pub(crate) fn bind_slot_owner(&self,locations:&[Location]) {
        let mut state=self.state.lock();
        let first=state.pools.get(&locations[0]).expect("registered owner member");
        if locations.iter().all(|location| {
            let pool=state.pools.get(location).expect("registered owner member");
            Arc::ptr_eq(&first.revision,&pool.revision) && Arc::ptr_eq(&first.reclaim_revision,&pool.reclaim_revision)
        }) {return;}
        let capacity=Arc::new(AtomicU64::new(0));let reclaim=Arc::new(AtomicU64::new(0));
        let mut changed=HashSet::new();
        for location in locations {
            let pool=state.pools.get_mut(location).expect("registered owner member");
            // An observer predating activation must not remain asleep on an
            // orphaned counter after the binding is replaced.
            for revision in [&pool.revision,&pool.reclaim_revision] {
                if changed.insert(Arc::as_ptr(revision) as usize) {revision.fetch_add(1,Ordering::Release);}
            }
            pool.revision=capacity.clone();pool.reclaim_revision=reclaim.clone();
        }
        self.pool_changed(&mut state);self.advance(&mut state);
        drop(state);self.signal_async();
    }
    pub(crate) fn check_footprint(&self,location:&Location,bytes:usize,pages:usize)->Result<()> {
        let state=self.state.lock();
        let pool=state.pools.get(location).ok_or_else(||DataFlowError::Invalid("allocation pool is not registered".into()))?;
        if bytes!=pool.bytes {return Err(DataFlowError::Invalid("allocation page size differs from pool".into()));}
        if pages>pool.slots.saturating_sub(pool.persistent.load(Ordering::Acquire)) {return Err(DataFlowError::Exhausted("allocation footprint exceeds pool capacity after persistent workspace".into()));}
        Ok(())
    }
    pub(crate) fn charge_persistent(self:&Arc<Self>, allocations:&[(Location,usize,usize)])->Result<PersistentWorkspaceCharge> {
        let mut counts=HashMap::<Location,(usize,usize)>::new();
        for (location,bytes,count) in allocations {
            let entry=counts.entry(location.clone()).or_insert((*bytes,0));
            if entry.0!=*bytes {return Err(DataFlowError::Invalid("persistent workspace page sizes differ".into()));}
            entry.1=entry.1.checked_add(*count).ok_or_else(||DataFlowError::Invalid("workspace count overflow".into()))?;
        }
        let mut state=self.state.lock();
        for (location,(bytes,count)) in &counts {
            let pool=state.pools.get(location).ok_or_else(||DataFlowError::Invalid("workspace pool is not registered".into()))?;
            if *bytes!=pool.bytes || *count>pool.slots.saturating_sub(pool.persistent.load(Ordering::Acquire)) {
                return Err(DataFlowError::Invalid("physical workspace exceeds registered pool geometry".into()));
            }
        }
        let mut changed=HashSet::new();
        let pools=counts.into_iter().map(|(location,(_,count))| {
            let pool=&state.pools[&location];
            pool.persistent.fetch_add(count,Ordering::AcqRel);
            // Pending requests must recheck a newly reduced capacity ceiling.
            if changed.insert(Arc::as_ptr(&pool.revision) as usize) {pool.revision.fetch_add(1,Ordering::Release);}
            (location,pool.persistent.clone(),count)
        }).collect();
        self.pool_changed(&mut state);self.advance(&mut state);
        drop(state);self.signal_async();
        Ok(PersistentWorkspaceCharge {events:self.clone(),pools})
    }
    pub(crate) fn freed(&self, location: &Location) {
        self.freed_batch(std::slice::from_ref(location));
    }
    pub(crate) fn freed_batch(&self,locations:&[Location]) {
        if locations.is_empty() {return;}
        let mut state = self.state.lock();
        let mut changed=HashSet::new();
        for location in locations {
            let revision = &state.pools.get(location).expect("registered physical pool").revision;
            if !changed.insert(Arc::as_ptr(revision) as usize) {continue;}
            revision.try_update(Ordering::Release, Ordering::Relaxed, |n| n.checked_add(1))
                .expect("capacity revision exhausted");
        }
        self.pool_changed(&mut state);self.advance(&mut state);
        drop(state);self.signal_async();
    }
    fn advance(&self, state: &mut State) {
        state.revision = state.revision.checked_add(1).expect("wake revision exhausted");
        self.revision.store(state.revision, Ordering::Release);
        self.signal_condvar();
    }
    pub(crate) fn ticket(&self, location: &Location) -> Option<CapacityTicket> {
        let state=self.state.lock();let pool=state.pools.get(location)?;
        Some(CapacityTicket { observed: pool.revision.load(Ordering::Acquire), revision:pool.revision.clone(), location:Some(pool.location.clone()) })
    }
    /// Losing a final reader/protection permits a new reclaim attempt, but
    /// does not claim that physical capacity has already become available.
    pub(crate) fn reclaimable(&self, locations:&[Location]) {
        if locations.is_empty() {return;}
        if self.defer_reclaimable(locations) {return;}
        let mut state=self.state.lock();
        let mut changed=HashSet::new();
        for location in locations {
            if let Some(pool)=state.pools.get(location) {
                if changed.insert(Arc::as_ptr(&pool.reclaim_revision) as usize) {pool.reclaim_revision.fetch_add(1,Ordering::Release);}
            }
        }
        self.pool_changed(&mut state);self.advance(&mut state);
        drop(state);self.signal_async();
    }
    pub(crate) fn reclaim_ticket(&self,location:&Location)->Option<CapacityTicket> {
        let state=self.state.lock();let pool=state.pools.get(location)?;
        Some(CapacityTicket {observed:pool.reclaim_revision.load(Ordering::Acquire),
            revision:pool.reclaim_revision.clone(),location:Some(pool.location.clone())})
    }
    #[cfg(test)]
    pub(crate) fn pool_revision(&self, location: &Location) -> Option<u64> {
        self.ticket(location).map(|ticket| ticket.observed)
    }
    pub(crate) fn observe(&self) -> u64 { self.revision.load(Ordering::Acquire) }
    /// Admission/cancel/completion wakes workers, but cannot make an unchanged
    /// full pool retryable. No callbacks into a scheduler while freeing slots.
    pub(crate) fn notify(&self) {
        self.advance(&mut self.state.lock());
        self.signal_async();
    }
    /// Register before checking the revision so a transition between a ledger
    /// read and this wait cannot be lost. Wakers run outside the state lock.
    /// Dropping this observer has no effect on the underlying operation.
    pub(crate) async fn wait_changed_async(&self, observed: u64) {
        loop {
            let mut notified = Box::pin(self.async_changed.notified());
            notified.as_mut().enable();
            if self.observe() != observed { return; }
            notified.await;
        }
    }
    /// One revision owner, readiness driven; deadlines use the shared IO runtime.
    pub(crate) async fn wait_until_async(self:&Arc<Self>,observed:u64,deadline:Option<Instant>) {
        if let Some(deadline)=deadline {
            let events=self.clone();
            let _=omni_native_runtime::io::observe(async move {events.wait_changed_async(observed).await;},Some(deadline.saturating_duration_since(Instant::now()))).await;
        } else {self.wait_changed_async(observed).await;}
    }
    /// Worker-scoped readiness wait: wakes one worker per class on events and
    /// relies on peer work-relay when more runnable work remains, avoiding
    /// thundering-herd wakeups across the full worker pool.
    pub(crate) fn observe_worker_wake(&self, fast: bool) -> u64 {
        let wake_rev = if fast { &self.worker_wake_fast_rev } else { &self.worker_wake_all_rev };
        wake_rev.load(Ordering::Acquire)
    }
    pub(crate) async fn wait_worker_changed_async(&self, observed: u64, wake_observed: u64, fast: bool) {
        let (notify, wake_rev) = if fast {
            (&self.worker_wake_fast, &self.worker_wake_fast_rev)
        } else {
            (&self.worker_wake_all, &self.worker_wake_all_rev)
        };
        // Check BEFORE `enable()` so a stale observer never consumes a stored
        // `notify_one()` relay permit intended for a peer worker.
        if self.observe() != observed || wake_rev.load(Ordering::Acquire) != wake_observed {
            return;
        }
        let mut notified = Box::pin(notify.notified());
        let consumed_permit = notified.as_mut().enable();
        if self.observe() != observed || wake_rev.load(Ordering::Acquire) != wake_observed {
            if consumed_permit {
                notify.notify_one();
            }
            return;
        }
        notified.await;
    }
    pub(crate) async fn wait_worker_until_async(self:&Arc<Self>,observed:u64,wake_observed:u64,deadline:Option<Instant>,fast:bool) {
        if let Some(deadline)=deadline {
            let events=self.clone();
            let _=omni_native_runtime::io::observe(async move {events.wait_worker_changed_async(observed,wake_observed,fast).await;},Some(deadline.saturating_duration_since(Instant::now()))).await;
        } else {self.wait_worker_changed_async(observed,wake_observed,fast).await;}
    }
    pub(crate) fn attach_worker_scheduler(&self) {
        self.worker_schedulers.fetch_add(1, Ordering::AcqRel);
    }
    pub(crate) fn detach_worker_scheduler(&self) {
        let _ = self.worker_schedulers.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| Some(n.saturating_sub(1)));
    }
    pub(crate) fn notify_worker_one(&self, fast: bool) {
        let wake_rev = if fast { &self.worker_wake_fast_rev } else { &self.worker_wake_all_rev };
        wake_rev.fetch_add(1, Ordering::AcqRel);
        if self.worker_schedulers.load(Ordering::Acquire) > 1 {
            if fast { self.worker_wake_fast.notify_waiters(); } else { self.worker_wake_all.notify_waiters(); }
        } else if fast {
            self.worker_wake_fast.notify_one();
        } else {
            self.worker_wake_all.notify_one();
        }
    }
    pub(crate) fn notify_workers_all(&self) {
        self.worker_wake_all_rev.fetch_add(1, Ordering::AcqRel);
        self.worker_wake_fast_rev.fetch_add(1, Ordering::AcqRel);
        self.worker_wake_all.notify_waiters();
        self.worker_wake_fast.notify_waiters();
    }
    pub(crate) fn wait(&self, observed: u64, deadline: Option<Instant>) {
        let mut state = self.state.lock();
        while state.revision == observed {
            if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline { return; }
                self.changed.wait_for(&mut state, deadline - now);
            } else { self.changed.wait(&mut state); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::{Arc, mpsc}, thread, time::Duration};

    #[test]
    fn owner_members_share_capacity_but_not_reclaim_or_other_domain_notifications() {
        let events=Arc::new(CapacityEvents::default());
        let location=|pool:&str|Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:super::super::StorageMedium::Host {numa:None,pinned:false}};
        let a=location("dp0-tp0");let b=location("dp0-tp1");let c=location("dp1");
        for pool in [&a,&b,&c] {events.registered(pool.clone(),4,8);}
        let before=[events.ticket(&a).unwrap(),events.ticket(&b).unwrap()];
        events.bind_slot_owner(&[a.clone(),b.clone()]);
        assert!(before.iter().all(|ticket|!ticket.unchanged()));
        let capacity=[events.ticket(&a).unwrap(),events.ticket(&b).unwrap()];
        let reclaim=[events.reclaim_ticket(&a).unwrap(),events.reclaim_ticket(&b).unwrap()];
        assert!(Arc::ptr_eq(&capacity[0].revision,&capacity[1].revision));
        assert!(Arc::ptr_eq(&reclaim[0].revision,&reclaim[1].revision));
        events.freed(&c);assert!(capacity.iter().all(CapacityTicket::unchanged));
        events.reclaimable(&[a.clone(),b.clone()]);
        assert!(capacity.iter().all(CapacityTicket::unchanged));
        assert!(reclaim.iter().all(|ticket|!ticket.unchanged()));
        let other=events.ticket(&c).unwrap();
        events.freed_batch(&[a.clone(),b.clone()]);
        assert_eq!(events.pool_revision(&a),Some(1));assert_eq!(events.pool_revision(&b),Some(1));
        assert!(capacity.iter().all(|ticket|!ticket.unchanged()));assert!(other.unchanged());
        let fresh=events.ticket(&b).unwrap();
        let mut snapshots=vec![fresh,capacity[0].clone(),other];CapacityTicket::coalesce(&mut snapshots);
        assert_eq!(snapshots.len(),2);assert!(!snapshots[0].unchanged());
        let charge=events.charge_persistent(&[(a.clone(),8,1),(b.clone(),8,1)]).unwrap();
        assert_eq!(events.pool_revision(&a),Some(2));assert_eq!(events.pool_revision(&b),Some(2));
        assert!(events.check_footprint(&a,8,4).is_err());assert!(events.check_footprint(&b,8,3).is_ok());
        drop(charge);
        assert_eq!(events.pool_revision(&a),Some(3));assert!(events.check_footprint(&a,8,4).is_ok());
        assert!(snapshots[1].unchanged());
        let revision=events.observe();events.bind_slot_owner(&[b,a]);assert_eq!(revision,events.observe());
    }

    #[test]
    fn async_revision_wait_survives_early_signal_and_observer_drop() {
        use std::{future::Future, task::{Context, Poll, Wake, Waker}};
        struct Count(AtomicU64);
        impl Wake for Count {
            fn wake(self: Arc<Self>) { self.0.fetch_add(1, Ordering::SeqCst); }
            fn wake_by_ref(self: &Arc<Self>) { self.0.fetch_add(1, Ordering::SeqCst); }
        }
        let events = CapacityEvents::default();
        let count = Arc::new(Count(AtomicU64::new(0)));
        let waker = Waker::from(count.clone());
        let mut cx = Context::from_waker(&waker);
        let observed = events.observe();
        events.notify();
        assert!(Box::pin(events.wait_changed_async(observed)).as_mut().poll(&mut cx).is_ready());
        let observed = events.observe();
        let mut observers: Vec<_> = (0..32).map(|_| Box::pin(events.wait_changed_async(observed))).collect();
        for observer in &mut observers { assert_eq!(observer.as_mut().poll(&mut cx), Poll::Pending); }
        drop(observers.pop());
        events.notify();
        assert_eq!(count.0.load(Ordering::SeqCst), 31);
        for observer in &mut observers { assert!(observer.as_mut().poll(&mut cx).is_ready()); }
    }
    #[test]
    fn physical_changes_wake_existing_nonblocking_reactor_without_logical_churn() {
        use std::{io::Read,os::unix::net::UnixStream};
        let events=CapacityEvents::default();let (mut read,write)=UnixStream::pair().unwrap();
        read.set_nonblocking(true).unwrap();write.set_nonblocking(true).unwrap();
        let write=Arc::new(write);events.attach_reactor(&write);
        let location=Location {endpoint:"test".into(),epoch:1,pool:"pool".into(),storage:super::super::StorageMedium::Host {numa:None,pinned:false}};
        events.registered(location.clone(),2,8);
        assert_eq!(events.pool_observe(),1);assert_eq!(read.read(&mut [0;8]).unwrap(),1);
        events.notify();assert_eq!(events.pool_observe(),1);
        assert_eq!(read.read(&mut [0;8]).unwrap_err().kind(),std::io::ErrorKind::WouldBlock);
        let ticket=events.ticket(&location).unwrap();let revision=events.observe();
        events.allocated();assert_eq!(events.pool_observe(),2);
        assert!(ticket.unchanged());assert_eq!(events.observe(),revision);
        assert_eq!(read.read(&mut [0;8]).unwrap(),1);
        events.freed(&location);assert_eq!(events.pool_observe(),3);
        assert_eq!(read.read(&mut [0;8]).unwrap(),1);
        // Teardown drops only a weak reference; capacity notifications survive.
        drop(write);events.freed(&location);assert_eq!(events.pool_observe(),4);
    }
    #[test]
    fn signal_between_check_and_wait_is_not_lost() {
        let events = Arc::new(CapacityEvents::default());
        let observed = events.observe();
        events.notify();
        let (tx, rx) = mpsc::channel();
        let worker = { let events = events.clone(); thread::spawn(move || {
            events.wait(observed, None); tx.send(()).unwrap();
        }) };
        let result = rx.recv_timeout(Duration::from_secs(2));
        // Always unblock before joining, including on a regression.
        events.notify(); worker.join().unwrap();
        result.expect("lost wakeup");
    }

    #[test]
    fn worker_wake_revision_prevents_lost_shutdown_and_stale_permit_theft() {
        omni_native_runtime::task::block_on(async {
            let events = Arc::new(CapacityEvents::default());
            // Case 1: notify_workers_all() firing between observe_worker_wake and wait
            // (e.g. peer bounced on scan_gate during shutdown) must never strand the waiter.
            let obs = events.observe();
            let wake_obs = events.observe_worker_wake(false);
            events.notify_workers_all();
            let res = omni_native_runtime::io::observe(
                {
                    let events = events.clone();
                    async move { events.wait_worker_changed_async(obs, wake_obs, false).await }
                },
                Some(Duration::from_secs(1)),
            )
            .await
            .unwrap();
            assert!(res.is_some(), "notify_workers_all before wait must wake immediately");

            // Case 2: a stale observer (old `observed`) must not consume a stored
            // notify_one() permit needed by a fresh observer.
            let stale_obs = events.observe();
            let stale_wake = events.observe_worker_wake(false);
            events.notify();
            let fresh_obs = events.observe();
            let fresh_wake = events.observe_worker_wake(false);
            events.wait_worker_changed_async(stale_obs, stale_wake, false).await;
            let res2 = omni_native_runtime::io::observe(
                {
                    let events = events.clone();
                    async move { events.wait_worker_changed_async(fresh_obs, fresh_wake, false).await }
                },
                Some(Duration::from_secs(1)),
            )
            .await
            .unwrap();
            assert!(res2.is_some(), "stale observer must not steal stored notify_one permit");
        });
    }
}
