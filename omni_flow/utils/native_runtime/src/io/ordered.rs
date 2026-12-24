//! Native-only ordered submissions. A lane serializes submission futures, not
//! physical operation completion. Accepted jobs survive observer/handle drop.
use std::{collections::VecDeque,future::Future,pin::Pin,sync::{Arc,Mutex},io};
use crate::promise::{promise,Promise};
type Completion=Box<dyn FnOnce()+Send>;
type Job=Pin<Box<dyn Future<Output=Completion>+Send>>;
struct State {pending:VecDeque<Job>,running:bool,occupied:usize,closed:bool,aborted:bool}
pub struct OrderedLane {pid:u32,capacity:usize,state:Mutex<State>,idle_notify:super::Notify}
struct Drain {lane:Arc<OrderedLane>,finished:bool}
impl Drop for Drain {
    fn drop(&mut self) {
        if self.finished {return;}
        let abandoned={let mut state=self.lane.state.lock().unwrap();
            state.closed=true;state.aborted=true;state.running=false;state.occupied=0;
            std::mem::take(&mut state.pending)
        };
        // Pending resolvers close outside the lane mutex; their wakers may
        // immediately reenter admission. No accepted mutation is replayed.
        drop(abandoned);
        self.lane.idle_notify.notify_waiters();
    }
}
impl OrderedLane {
    pub fn new(capacity:usize)->io::Result<Arc<Self>> {
        if capacity==0 {return Err(io::Error::new(io::ErrorKind::InvalidInput,"empty submission capacity"));}
        Ok(Arc::new(Self {pid:crate::process::current_pid(),capacity,state:Mutex::new(State {pending:VecDeque::new(),running:false,occupied:0,closed:false,aborted:false}),idle_notify:super::Notify::new()}))
    }
    pub fn submit<F,T>(self:&Arc<Self>,future:F)->io::Result<Promise<T>>
    where F:Future<Output=T>+Send+'static,T:Send+'static {
        let (mut job,result)=Self::job(future);
        if !self.try_submit(&mut job)? {
            return Err(io::Error::new(io::ErrorKind::WouldBlock,"submission lane capacity"));
        }
        Ok(result)
    }
    /// Capacity waiting is native and does not occupy the execution lane. A
    /// cancelled pre-admission waiter drops its job without executing it;
    /// admitted work retains the same independent physical owner as submit.
    pub async fn submit_wait<F,T>(self:&Arc<Self>,future:F)->io::Result<Promise<T>>
    where F:Future<Output=T>+Send+'static,T:Send+'static {
        if self.pid!=crate::process::current_pid() {return Err(io::Error::other("submission lane inherited across fork"));}
        let (mut job,result)=Self::job(future);
        loop {
            let mut changed=Box::pin(self.idle_notify.notified());
            changed.as_mut().enable();
            if self.try_submit(&mut job)? {return Ok(result);}
            changed.await;
        }
    }
    fn job<F,T>(future:F)->(Option<Job>,Promise<T>)
    where F:Future<Output=T>+Send+'static,T:Send+'static {
        let (complete,result)=promise();
        (Some(Box::pin(async move {
            let value=future.await;
            Box::new(move || {complete.resolve(value);}) as Completion
        })),result)
    }
    fn try_submit(self:&Arc<Self>,job:&mut Option<Job>)->io::Result<bool> {
        // Check before inherited mutexes, and initialize the runtime before
        // accepting any mutation. No job is abandoned on initialization failure.
        if self.pid!=crate::process::current_pid() {return Err(io::Error::other("submission lane inherited across fork"));}
        let runtime=super::runtime()?;
        let start={
            let mut state=self.state.lock().unwrap();
            if state.closed {return Err(io::Error::new(io::ErrorKind::BrokenPipe,"submission lane closed"));}
            if state.occupied>=self.capacity {
                return Ok(false);
            }
            state.occupied+=1;
            state.pending.push_back(job.take().expect("submission admitted once"));
            let start=!state.running;state.running=true;start
        };
        if start {
            let lane=self.clone();
            runtime.runtime.spawn(async move {
                let mut drain=Drain {lane:lane.clone(),finished:false};
                loop {
                    let job={let mut state=lane.state.lock().unwrap();
                        match state.pending.pop_front() {Some(job)=>job,None=>{state.running=false;drain.finished=true;break;}}
                    };
                    let complete=job.await;
                    lane.state.lock().unwrap().occupied-=1;
                    // A receipt can trigger immediate writer retirement or a
                    // reentrant submission. Retire capacity before waking it.
                    complete();
                    lane.idle_notify.notify_waiters();
                }
            });
        }
        Ok(true)
    }
    pub fn idle(&self)->bool {
        self.pid==crate::process::current_pid() && self.state.lock().unwrap().occupied==0
    }
    /// Wait for accepted jobs without polling or blocking a business thread.
    /// Call close first when admission must remain empty after this returns.
    pub async fn drain(&self)->io::Result<()> {
        if self.pid!=crate::process::current_pid() {return Err(io::Error::other("submission lane inherited across fork"));}
        loop {
            let mut changed=Box::pin(self.idle_notify.notified());
            changed.as_mut().enable();
            {
                let state=self.state.lock().unwrap();
                if state.aborted {return Err(io::Error::other("submission lane aborted before drain"));}
                if state.occupied==0 {return Ok(());}
            }
            changed.await;
        }
    }
    /// Stop admission while preserving every already accepted submission.
    pub fn close(&self) {
        if self.pid==crate::process::current_pid() {
            self.state.lock().unwrap().closed=true;
            self.idle_notify.notify_waiters();
        }
    }
}
/// Independent keys execute concurrently; each key retains OrderedLane's
/// accepted-work ownership and FIFO completion. Capacity covers ALL keys.
/// Idle lanes are weakly indexed and periodically reclaimed.
pub struct KeyedOrderedLanes {
    pid: u32,
    capacity: usize,
    occupied: Arc<std::sync::atomic::AtomicUsize>,
    lanes: Mutex<(std::collections::HashMap<String, std::sync::Weak<OrderedLane>>, usize)>,
}
struct KeyedPermit(Arc<std::sync::atomic::AtomicUsize>);
impl Drop for KeyedPermit {
    fn drop(&mut self) { self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel); }
}
impl KeyedOrderedLanes {
    pub fn new(capacity: usize) -> io::Result<Arc<Self>> {
        if capacity == 0 {return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty submission capacity"));}
        Ok(Arc::new(Self {pid:crate::process::current_pid(), capacity,
            occupied:Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            lanes:Mutex::new((Default::default(),0))}))
    }
    pub fn submit<F,T>(&self, key: &str, future: F) -> io::Result<Promise<T>>
    where F:Future<Output=T>+Send+'static,T:Send+'static {
        if self.pid != crate::process::current_pid() {return Err(io::Error::other("submission lanes inherited across fork"));}
        use std::sync::atomic::Ordering;
        self.occupied.fetch_update(Ordering::AcqRel, Ordering::Acquire,
            |n| (n < self.capacity).then_some(n + 1))
            .map_err(|_|io::Error::new(io::ErrorKind::WouldBlock,"submission lane capacity"))?;
        let permit=KeyedPermit(self.occupied.clone());
        let lane={
            let mut lanes=self.lanes.lock().unwrap();
            lanes.1 += 1;
            if lanes.1 >= 64 {lanes.0.retain(|_,lane|lane.strong_count()>0);lanes.1=0;}
            if let Some(lane)=lanes.0.get(key).and_then(std::sync::Weak::upgrade) {lane}
            else {
                let lane=OrderedLane::new(self.capacity)?;
                lanes.0.insert(key.to_owned(),Arc::downgrade(&lane));lane
            }
        };
        lane.submit(async move {
            let value=future.await;
            // Restore global capacity before waking the completion observer.
            drop(permit);
            value
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keyed_order_survives_observer_drop_without_blocking_other_keys() {
        let lanes=KeyedOrderedLanes::new(3).unwrap();
        let (release,wait)=promise();
        let first=lanes.submit("a",async move {wait.await;1}).unwrap();
        let second=lanes.submit("a",async {2}).unwrap();
        let other=lanes.submit("b",async {3}).unwrap();
        assert_eq!(other.blocking_wait(),Some(3));
        assert!(!second.is_ready());
        drop(first);drop(lanes);
        release.resolve(());
        assert_eq!(second.blocking_wait(),Some(2));
    }
    #[test]
    fn keyed_capacity_is_global_and_returns_after_failure_and_completion() {
        let lanes=KeyedOrderedLanes::new(1).unwrap();
        let (release,wait)=promise();
        let work=lanes.submit("a",async move {wait.await;}).unwrap();
        assert!(matches!(lanes.submit("b",async {}),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
        release.resolve(());work.blocking_wait().unwrap();
        assert_eq!(lanes.submit("b",async {2}).unwrap().blocking_wait(),Some(2));
        let failed=lanes.submit("a",async {panic!("test operation failure");}).unwrap();
        assert!(failed.blocking_wait().is_none());
        assert_eq!(lanes.submit("b",async {3}).unwrap().blocking_wait(),Some(3));
    }
    #[test]
    fn keyed_idle_index_does_not_retain_completed_sessions() {
        let lanes=KeyedOrderedLanes::new(1).unwrap();
        for i in 0..256 {
            lanes.submit(&i.to_string(),async {}).unwrap().blocking_wait().unwrap();
        }
        // The most recently completed worker may still own its lane briefly.
        assert!(lanes.lanes.lock().unwrap().0.len() <= 65);
    }
    #[test]
    fn capacity_wait_is_native_and_cancelled_waiter_never_executes() {
        use std::task::{Context,Poll,Waker};
        use std::sync::atomic::{AtomicUsize,Ordering};
        let lane=OrderedLane::new(1).unwrap();
        let (release,wait)=promise();
        let first=lane.submit(async move {wait.await;1}).unwrap();
        let executed=Arc::new(AtomicUsize::new(0));let observed=executed.clone();
        let mut cancelled=Box::pin(lane.submit_wait(async move {observed.fetch_add(1,Ordering::SeqCst);}));
        assert!(matches!(cancelled.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        drop(cancelled);
        let mut accepted=Box::pin(lane.submit_wait(async {2}));
        assert!(matches!(accepted.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        release.resolve(());
        assert_eq!(first.blocking_wait(),Some(1));
        let reply=crate::task::block_on(accepted).unwrap();
        assert_eq!(reply.blocking_wait(),Some(2));
        assert_eq!(executed.load(Ordering::SeqCst),0);
    }
    #[test]
    fn close_wakes_capacity_waiters_and_preserves_accepted_work() {
        use std::task::{Context,Poll,Wake,Waker};
        use std::sync::atomic::{AtomicUsize,Ordering};
        struct Counter(AtomicUsize);
        impl Wake for Counter {fn wake(self:Arc<Self>){self.0.fetch_add(1,Ordering::SeqCst);}}
        let lane=OrderedLane::new(1).unwrap();
        let (release,wait)=promise();
        let first=lane.submit(async move {wait.await;1}).unwrap();
        let count=Arc::new(Counter(AtomicUsize::new(0)));let waker=Waker::from(count.clone());
        let mut waiting=Box::pin(lane.submit_wait(async {2}));
        assert!(matches!(waiting.as_mut().poll(&mut Context::from_waker(&waker)),Poll::Pending));
        lane.close();
        assert!(count.0.load(Ordering::SeqCst)>0);
        assert!(matches!(waiting.as_mut().poll(&mut Context::from_waker(&waker)),Poll::Ready(Err(e)) if e.kind()==io::ErrorKind::BrokenPipe));
        release.resolve(());assert_eq!(first.blocking_wait(),Some(1));
        crate::task::block_on(lane.drain()).unwrap();
    }
    #[test]
    fn aborted_submission_is_not_a_successful_drain() {
        let lane=OrderedLane::new(1).unwrap();
        let work=lane.submit(async {panic!("failed native submission");}).unwrap();
        assert!(work.blocking_wait().is_none());
        lane.close();
        let result=super::super::submit(async move {lane.drain().await}).unwrap();
        assert!(result.blocking_wait().unwrap().is_err());
    }
    #[test]
    fn completion_observer_sees_retired_submission_capacity() {
        let lane=OrderedLane::new(1).unwrap();
        for _ in 0..1000 {
            assert_eq!(lane.submit(async {7}).unwrap().blocking_wait(),Some(7));
            assert!(lane.idle());
        }
    }
    #[test]
    fn ordered_bounded_and_observer_drop_does_not_abort_accepted_work() {
        let lane=OrderedLane::new(2).unwrap();
        let (release,wait)=promise();
        let (entered,started)=std::sync::mpsc::channel();
        let first=lane.submit(async move {entered.send(()).unwrap();wait.await;1}).unwrap();
        started.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        let second=lane.submit(async {2}).unwrap();
        assert!(matches!(lane.submit(async {3}),Err(error) if error.kind()==io::ErrorKind::WouldBlock));
        assert!(!second.is_ready());drop(first);lane.close();
        assert!(lane.submit(async {4}).is_err());drop(lane);
        release.resolve(());assert_eq!(second.blocking_wait(),Some(2));
    }
}
