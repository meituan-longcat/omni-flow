//! Bounded timed native batches. Accepted values outlive their observers.
use std::{future::Future, pin::Pin, sync::{Arc, Mutex}, time::{Duration,Instant}};
type Work<T> = Arc<dyn Fn(Vec<T>) -> Pin<Box<dyn Future<Output=()> + Send>> + Send + Sync>;
struct State<T> { pending: Vec<T>, running: bool, occupied: usize }
pub struct TimedBatch<T> { name:&'static str, driver:Mutex<Option<std::sync::mpsc::Sender<Arc<Self>>>>,
    pid:u32, capacity:usize, interval:Duration, state:Mutex<State<T>>, work:Work<T> }
// Actual starts, not completions, anchor the cadence. Overdue batches run once
// after the physical predecessor finishes; missed ticks never cause overlap.
fn next_start(previous:Option<Instant>,now:Instant,interval:Duration)->Instant {
    previous.unwrap_or(now).checked_add(interval).expect("batch interval exceeds monotonic clock")
}
impl<T:Send+'static> TimedBatch<T> {
    /// One lazy, persistent native thread per owner. Blocking the batch's IO
    /// owner never occupies a business/cancel-hook worker or an event loop.
    pub fn new_dedicated(capacity:usize, interval:Duration, name:&'static str, work:Work<T>)->Arc<Self> {
        assert!(capacity>0);
        Arc::new(Self {name,driver:Mutex::new(None),pid:std::process::id(),capacity,interval,work,
            state:Mutex::new(State {pending:vec![],running:false,occupied:0})})
    }
    fn dedicated(self:&Arc<Self>)->Result<std::sync::mpsc::Sender<Arc<Self>>,&'static str> {
        let mut driver=self.driver.lock().unwrap();
        if let Some(sender)=driver.as_ref() {return Ok(sender.clone());}
        let (sender,receiver)=std::sync::mpsc::channel::<Arc<Self>>();
        std::thread::Builder::new().name(self.name.into()).spawn(move || {
            let mut previous_start:Option<Instant>=None;
            while let Ok(owner)=receiver.recv() {
                loop {
                    let now=Instant::now();
                    let deadline=next_start(previous_start,now,owner.interval);
                    if let Some(wait)=deadline.checked_duration_since(now) {std::thread::sleep(wait);}
                    let batch={let mut state=owner.state.lock().unwrap();std::mem::take(&mut state.pending)};
                    let count=batch.len();
                    previous_start=Some(Instant::now());
                    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||crate::task::block_on((owner.work)(batch))));
                    let mut state=owner.state.lock().unwrap();state.occupied-=count;
                    if state.pending.is_empty() {state.running=false;break;}
                }
            }
        }).map_err(|_|"batch query thread unavailable")?;
        *driver=Some(sender.clone());Ok(sender)
    }
    /// Rejection returns the untouched payload. No accepted mutation is replayed.
    pub fn submit(self:&Arc<Self>, value:T)->Result<(),(T, &'static str)> {
        if self.pid!=std::process::id() {return Err((value,"batch inherited across fork"));}
        let dedicated=match self.dedicated() {Ok(driver)=>driver,Err(reason)=>return Err((value,reason))};
        let start={let mut state=self.state.lock().unwrap();
            if state.occupied==self.capacity {return Err((value,"batch capacity exhausted"));}
            state.occupied+=1;state.pending.push(value);
            let start=!state.running;state.running=true;start
        };
        if start {
            // The queued wake owns accepted payloads until the worker drains
            // them, even if the submitting owner is dropped immediately.
            dedicated.send(self.clone()).expect("live batch query owner");
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::promise::promise;
    use std::sync::atomic::{AtomicUsize,Ordering};
    #[test]
    fn cadence_uses_start_time_and_does_not_add_delay_after_slow_work() {
        let start=Instant::now();let interval=Duration::from_millis(5);
        assert_eq!(next_start(None,start,interval),start+interval);
        assert_eq!(next_start(Some(start),start+Duration::from_millis(2),interval),start+interval);
        assert!(next_start(Some(start),start+Duration::from_millis(8),interval)<start+Duration::from_millis(8));
    }
    #[test]
    fn dedicated_batches_queue_until_physical_completion_and_keep_minimum_spacing() {
        let (release,blocked)=promise();let blocked=Arc::new(Mutex::new(Some(blocked)));
        let (entered,entry)=std::sync::mpsc::channel();
        let queue=TimedBatch::new_dedicated(8,Duration::from_millis(5),"serial-copy-test",Arc::new(move |batch:Vec<crate::promise::Resolver<()>>| {
            let blocked=blocked.lock().unwrap().take();let entered=entered.clone();
            Box::pin(async move {entered.send(Instant::now()).unwrap();if let Some(blocked)=blocked{blocked.await;};for ready in batch{ready.resolve(());}})
        }));
        let (first,done)=promise();queue.submit(first).ok().unwrap();let start=entry.recv_timeout(Duration::from_secs(2)).unwrap();
        let (second,other)=promise();queue.submit(second).ok().unwrap();
        assert!(entry.recv_timeout(Duration::from_millis(10)).is_err());assert!(!other.is_ready());
        release.resolve(());done.blocking_wait().unwrap();
        let next=entry.recv_timeout(Duration::from_secs(2)).unwrap();assert!(next.duration_since(start)>=Duration::from_millis(5));other.blocking_wait().unwrap();
    }
    #[test]
    fn dedicated_owner_reuses_one_thread_and_rejects_excess_capacity() {
        let queue=TimedBatch::new_dedicated(2,Duration::from_millis(5),"test-batch",Arc::new(|batch:Vec<crate::promise::Resolver<std::thread::ThreadId>>| {
            Box::pin(async move {for ready in batch {ready.resolve(std::thread::current().id());}})
        }));
        let (first,done)=promise();let (second,other)=promise();let (third,_)=promise();
        queue.submit(first).ok().unwrap();queue.submit(second).ok().unwrap();assert!(queue.submit(third).is_err());
        let first=done.blocking_wait().unwrap();assert_eq!(first,other.blocking_wait().unwrap());
        assert_ne!(first,std::thread::current().id());
        // Capacity is released after physical completion, before reuse.
        std::thread::sleep(Duration::from_millis(2));
        let (next,done)=promise();queue.submit(next).ok().unwrap();assert_eq!(first,done.blocking_wait().unwrap());
    }
    #[test]
    fn coalesces_preserves_order_and_drains_after_observer_drop() {
        let batches=Arc::new(AtomicUsize::new(0));let count=batches.clone();
        let queue=TimedBatch::new_dedicated(128,Duration::from_millis(5),"coalesce-test",Arc::new(move |batch:Vec<(usize,crate::promise::Resolver<usize>)>| {
            count.fetch_add(1,Ordering::SeqCst);
            Box::pin(async move {for (value,ready) in batch {ready.resolve(value);}})
        }));
        let mut observers=vec![];
        for value in 0..64 {let (ready,done)=promise();queue.submit((value,ready)).ok().unwrap();observers.push(done);}
        drop(observers.remove(0));
        for (index,done) in observers.into_iter().enumerate() {assert_eq!(done.blocking_wait(),Some(index+1));}
        assert_eq!(batches.load(Ordering::SeqCst),1);
    }
    #[test]
    fn accepted_batch_survives_last_submitter_drop() {
        let queue=TimedBatch::new_dedicated(1,Duration::from_millis(5),"owner-test",Arc::new(|batch:Vec<crate::promise::Resolver<()>>| {
            Box::pin(async move {for ready in batch {ready.resolve(());}})
        }));
        let (ready,done)=promise();queue.submit(ready).ok().unwrap();drop(queue);
        assert_eq!(done.blocking_wait(),Some(()));
    }
}
