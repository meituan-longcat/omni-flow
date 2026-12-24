//! Coalesce notifications during synchronous destruction, never resource state.
use super::CapacityEvents;
use std::{cell::RefCell, io::Write};
const CONDVAR:u8=1;
const ASYNC:u8=2;
const REACTOR:u8=4;
struct Batch {owner:usize,signals:u8,reclaimable:std::collections::HashSet<crate::memory::Location,ahash::RandomState>}
thread_local! {static BATCHES:RefCell<Vec<Batch>>=const {RefCell::new(Vec::new())};}

impl CapacityEvents {
    /// The closure must only perform bounded synchronous work, never wait for
    /// capacity or execute/poll an async operation. All state and ticket changes
    /// remain immediate. Only this thread's notifications for this exact owner
    /// are combined; final borrowers on another thread remain independent.
    pub(crate) fn batch_notifications<R>(&self,work:impl FnOnce()->R)->R {
        struct Flush<'a>(&'a CapacityEvents);
        impl Drop for Flush<'_> {
            fn drop(&mut self) {
                let (signals,reclaimable)=BATCHES.with(|batches| {
                    let batch=batches.borrow_mut().pop().expect("notification batch");
                    debug_assert_eq!(batch.owner,self.0 as *const CapacityEvents as usize);
                    (batch.signals,batch.reclaimable)
                });
                // No TLS borrow while waking; nested scopes merge into their
                // parent's owner, and unwinding flushes before returning.
                if !reclaimable.is_empty() {
                    let locations=reclaimable.into_iter().collect::<Vec<_>>();
                    self.0.reclaimable(&locations);
                }
                if signals&CONDVAR!=0 {self.0.signal_condvar();}
                if signals&ASYNC!=0 {self.0.signal_async();}
                if signals&REACTOR!=0 {self.0.signal_reactor();}
            }
        }
        BATCHES.with(|batches|batches.borrow_mut().push(Batch {owner:self as *const Self as usize,signals:0,reclaimable:Default::default()}));
        let _flush=Flush(self);
        work()
    }
    pub(super) fn defer_reclaimable(&self,locations:&[crate::memory::Location])->bool {
        BATCHES.with(|batches| {
            if let Some(batch)=batches.borrow_mut().iter_mut().rev().find(|batch|batch.owner==self as *const Self as usize) {
                batch.reclaimable.extend(locations.iter().cloned());
                true
            } else {false}
        })
    }
    fn defer_signal(&self,signal:u8)->bool {
        BATCHES.with(|batches| {
            if let Some(batch)=batches.borrow_mut().iter_mut().rev().find(|batch|batch.owner==self as *const Self as usize) {
                batch.signals|=signal;true
            } else {false}
        })
    }
    pub(super) fn signal_condvar(&self) {
        if !self.defer_signal(CONDVAR) {self.changed.notify_all();}
    }
    pub(super) fn signal_async(&self) {
        if !self.defer_signal(ASYNC) {
            self.async_changed.notify_waiters();
            if self.worker_schedulers.load(std::sync::atomic::Ordering::Acquire) > 1 {
                self.worker_wake_all.notify_waiters();
                self.worker_wake_fast.notify_waiters();
            } else {
                self.worker_wake_all.notify_one();
                self.worker_wake_fast.notify_one();
            }
        }
    }
    pub(super) fn signal_reactor(&self) {
        if self.defer_signal(REACTOR) {return;}
        if let Some(wake)=self.reactor.lock().as_ref().and_then(std::sync::Weak::upgrade) {
            // Full means readable already. Never block a resource release.
            loop {match (&*wake).write(&[1]) {Err(e) if e.kind()==std::io::ErrorKind::Interrupted=>continue,_=>break}}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{future::Future, io::Read, os::unix::net::UnixStream, sync::{Arc,atomic::{AtomicUsize,Ordering}}, task::{Context,Wake,Waker}};
    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self:Arc<Self>) {self.wake_by_ref();}
        fn wake_by_ref(self:&Arc<Self>) {self.0.fetch_add(1,Ordering::SeqCst);}
    }
    fn observer()->(Arc<Count>,Waker) {
        let count=Arc::new(Count(AtomicUsize::new(0)));let waker=Waker::from(count.clone());(count,waker)
    }
    #[test]
    fn nested_batches_update_versions_immediately_and_flush_once() {
        let events=CapacityEvents::default();let (count,waker)=observer();let mut cx=Context::from_waker(&waker);
        let observed=events.observe();let mut waiting=Box::pin(events.wait_changed_async(observed));
        assert!(waiting.as_mut().poll(&mut cx).is_pending());
        let (mut read,write)=UnixStream::pair().unwrap();read.set_nonblocking(true).unwrap();write.set_nonblocking(true).unwrap();
        let write=Arc::new(write);events.attach_reactor(&write);
        events.batch_notifications(|| {
            for _ in 0..256 {events.notify();events.allocated();}
            events.batch_notifications(||events.notify());
            assert_eq!(events.observe(),observed+257);assert_eq!(events.pool_observe(),256);
            assert_eq!(count.0.load(Ordering::SeqCst),0);
            assert_eq!(read.read(&mut [0;512]).unwrap_err().kind(),std::io::ErrorKind::WouldBlock);
            // Notification registration after the mutation still sees the
            // original revision change, even before the deferred flush.
            assert!(Box::pin(events.wait_changed_async(observed)).as_mut().poll(&mut cx).is_ready());
        });
        assert_eq!(count.0.load(Ordering::SeqCst),1);
        assert!(waiting.as_mut().poll(&mut cx).is_ready());
        assert_eq!(read.read(&mut [0;512]).unwrap(),1);
    }
    #[test]
    fn unwind_flushes_and_other_owners_are_independent() {
        let a=CapacityEvents::default();let b=CapacityEvents::default();
        let (ca,wa)=observer();let (cb,wb)=observer();let mut xa=Context::from_waker(&wa);let mut xb=Context::from_waker(&wb);
        let mut fa=Box::pin(a.wait_changed_async(a.observe()));let mut fb=Box::pin(b.wait_changed_async(b.observe()));
        assert!(fa.as_mut().poll(&mut xa).is_pending());assert!(fb.as_mut().poll(&mut xb).is_pending());
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||a.batch_notifications(|| {
            a.notify();b.batch_notifications(|| {a.notify();b.notify();});
            assert_eq!(cb.0.load(Ordering::SeqCst),1);assert_eq!(ca.0.load(Ordering::SeqCst),0);
            panic!("drop failure");
        })));
        assert!(result.is_err());assert_eq!(ca.0.load(Ordering::SeqCst),1);
        assert!(fa.as_mut().poll(&mut xa).is_ready());assert!(fb.as_mut().poll(&mut xb).is_ready());
        let mut again=Box::pin(a.wait_changed_async(a.observe()));assert!(again.as_mut().poll(&mut xa).is_pending());
        a.notify();assert!(again.as_mut().poll(&mut xa).is_ready());assert_eq!(ca.0.load(Ordering::SeqCst),2);
    }
    #[test]
    fn other_thread_and_later_releases_are_never_suppressed() {
        let events=Arc::new(CapacityEvents::default());let (count,waker)=observer();let mut cx=Context::from_waker(&waker);
        let mut waiting=Box::pin(events.wait_changed_async(events.observe()));assert!(waiting.as_mut().poll(&mut cx).is_pending());
        events.batch_notifications(|| {
            events.notify();
            let other=events.clone();std::thread::spawn(move ||other.notify()).join().unwrap();
            assert_eq!(count.0.load(Ordering::SeqCst),1);
            assert!(waiting.as_mut().poll(&mut cx).is_ready());
        });
        let mut later=Box::pin(events.wait_changed_async(events.observe()));assert!(later.as_mut().poll(&mut cx).is_pending());
        events.notify();assert!(later.as_mut().poll(&mut cx).is_ready());
    }
}
