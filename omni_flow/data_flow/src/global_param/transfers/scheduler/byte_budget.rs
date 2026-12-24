//! One scheduler byte ledger. Charges can move to the original physical IO;
//! neither a request observer nor a slot lookup owns an extra budget counter.
use super::*;
use std::sync::atomic::AtomicUsize;

pub(super) struct ByteBudget {
    used:AtomicUsize,quarantined:AtomicUsize,events:Arc<CapacityEvents>,
}
pub(crate) struct ByteCharge {budget:Arc<ByteBudget>,bytes:usize,armed:bool}
impl ByteBudget {
    pub fn new(events:Arc<CapacityEvents>)->Arc<Self> {
        Arc::new(Self {used:AtomicUsize::new(0),quarantined:AtomicUsize::new(0),events})
    }
    pub fn active(&self)->usize {
        let quarantined=self.quarantined.load(Ordering::Acquire);
        self.used.load(Ordering::Acquire).saturating_sub(quarantined)
    }
    pub fn quarantined(&self)->usize {self.quarantined.load(Ordering::Acquire)}
    pub fn available(&self,limit:usize)->usize {limit.saturating_sub(self.used.load(Ordering::Acquire))}
    pub fn reserve(self:&Arc<Self>,bytes:usize,limit:usize)->Option<ByteCharge> {
        self.used.try_update(Ordering::AcqRel,Ordering::Acquire,|used|
            used.checked_add(bytes).filter(|next|*next<=limit)).ok()?;
        Some(ByteCharge {budget:self.clone(),bytes,armed:false})
    }
}
impl ByteCharge {
    pub fn bytes(&self)->usize {self.bytes}
    pub(crate) fn arm(&mut self) {self.armed=true;}
    pub(crate) fn fenced(&mut self) {self.armed=false;}
    /// Split an already admitted whole batch without reacquiring capacity.
    pub fn split(&mut self,bytes:usize)->Self {
        self.bytes=self.bytes.checked_sub(bytes).expect("split admitted byte charge");
        Self {budget:self.budget.clone(),bytes,armed:self.armed}
    }
    pub fn resize(&mut self,bytes:usize,limit:usize)->bool {
        if bytes>self.bytes {
            let Some(mut extra)=self.budget.reserve(bytes-self.bytes,limit) else {return false;};
            extra.bytes=0;
        } else if bytes<self.bytes {
            self.budget.used.fetch_sub(self.bytes-bytes,Ordering::AcqRel);self.budget.events.notify();
        }
        self.bytes=bytes;true
    }
    /// Unknown remains charged after the observer/job is gone. No elapsed time
    /// or destructor can turn it into physical completion.
    pub fn quarantine(mut self) {
        self.budget.quarantined.fetch_add(self.bytes,Ordering::AcqRel);self.bytes=0;
    }
}
impl Drop for ByteCharge {
    fn drop(&mut self) {
        if self.bytes!=0 {
            if self.armed {self.budget.quarantined.fetch_add(self.bytes,Ordering::AcqRel);}
            else {self.budget.used.fetch_sub(self.bytes,Ordering::AcqRel);self.budget.events.notify();}
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_charge_survives_transfer_split_and_unknown() {
        let events=Arc::new(CapacityEvents::default());let budget=ByteBudget::new(events.clone());
        let mut owner=budget.reserve(32,32).unwrap();assert!(budget.reserve(1,32).is_none());
        let io=owner.split(24);drop(owner);assert_eq!(budget.active(),24);
        let mut observer=Some(io);let physical=observer.take().unwrap();drop(observer);
        assert_eq!(budget.available(32),8);
        let revision=events.observe();drop(budget.reserve(8,32).unwrap());
        assert_ne!(events.observe(),revision);
        physical.quarantine();assert_eq!(budget.active(),0);assert_eq!(budget.quarantined(),24);
        assert_eq!(budget.available(32),8);assert!(budget.reserve(9,32).is_none());
    }
    #[test]
    fn failed_growth_keeps_original_charge_and_concurrent_admission_never_overcommits() {
        let budget=ByteBudget::new(Arc::new(CapacityEvents::default()));
        let mut first=budget.reserve(8,16).unwrap();let second=budget.reserve(8,16).unwrap();
        assert!(!first.resize(9,16));assert_eq!(first.bytes(),8);drop(second);
        assert!(first.resize(16,16));assert!(first.resize(0,16));drop(first);
        let barrier=Arc::new(std::sync::Barrier::new(16));
        let workers=(0..16).map(|_|{let budget=budget.clone();let barrier=barrier.clone();std::thread::spawn(move|| {
            barrier.wait();let held=budget.reserve(4,16);barrier.wait();assert!(budget.active()<=16);
            barrier.wait();held.is_some()
        })}).collect::<Vec<_>>();
        assert_eq!(workers.into_iter().filter_map(|worker|worker.join().ok()).filter(|v|*v).count(),4);
        assert_eq!(budget.active(),0);
    }
}
