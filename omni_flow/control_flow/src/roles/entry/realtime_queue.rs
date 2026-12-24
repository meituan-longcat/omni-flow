//! One bounded FIFO owner for realtime business work and ordered writers.
//! Reset fences queued producers and joins the actual active callback.
use crate::{Error,Result};
use crate::execution::invocation::CancellationToken;
use super::graph_call::OriginFuture;
use std::{collections::VecDeque,sync::{Arc,Mutex}};
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum Phase {Created,Active,Draining,Resetting,Closed,Failed}
impl Phase {pub fn name(self)->&'static str {match self {Self::Created=>"created",Self::Active=>"active",Self::Draining=>"draining",Self::Resetting=>"resetting",Self::Closed=>"closed",Self::Failed=>"failed"}}}
#[derive(Clone)]
pub struct Work<T> {pub sequence_no:u64,pub epoch:u64,pub payload:T}
pub trait Runner<T>:Send+Sync+'static {
    fn run(&self,work:Work<T>,cancel:CancellationToken)->OriginFuture<()>;
    fn failed(&self,_work:Work<T>,error:Error,_cancel:CancellationToken)->OriginFuture<()> {Box::pin(async move {Err(error)})}
}
struct State<T> {
    phase:Phase,epoch:u64,next:u64,pending:VecDeque<Work<T>>,active:Option<(Work<T>,CancellationToken)>,
    worker:bool,worker_done:bool,failure:Option<Error>,
}
pub struct OrderedQueue<T> {
    state:Mutex<State<T>>,changed:tokio::sync::Notify,
    reset:omni_native_runtime::io::AsyncMutex<()>,capacity:usize,runner:Arc<dyn Runner<T>>,
}
impl<T:Clone+Send+Sync+'static> OrderedQueue<T> {
    pub fn new(capacity:usize,runner:Arc<dyn Runner<T>>)->Result<Arc<Self>> {
        if capacity==0 {return Err(Error::Protocol("max_pending must be positive".into()));}
        Ok(Arc::new(Self {state:Mutex::new(State {phase:Phase::Created,epoch:0,next:0,pending:VecDeque::new(),active:None,
            worker:false,worker_done:false,failure:None}),changed:Default::default(),reset:Default::default(),capacity,runner}))
    }
    pub fn snapshot(&self)->(Phase,u64,usize,Option<Work<T>>) {
        let state=self.state.lock().unwrap();(state.phase,state.epoch,state.pending.len(),state.active.as_ref().map(|(work,_)|work.clone()))
    }
    pub fn start(self:&Arc<Self>)->Result<()> {
        let launch={let mut state=self.state.lock().unwrap();
            if state.phase==Phase::Closed {return Err(Error::Runtime("cannot restart a closed realtime queue".into()));}
            if state.worker {false}else{state.phase=Phase::Active;state.worker=true;true}};
        if launch {let owner=self.clone();crate::support::task::Task::spawn(async move {owner.worker().await;});}Ok(())
    }
    /// Nonblocking admission for transports that must continue receiving
    /// cancellation/control frames when ordinary work reaches capacity.
    pub fn try_submit(self:&Arc<Self>,payload:T)->Result<Option<Work<T>>> {
        self.start()?;
        let work={let mut state=self.state.lock().unwrap();
            if matches!(state.phase,Phase::Closed|Phase::Failed) {
                return Err(state.failure.clone().unwrap_or_else(||Error::Runtime("realtime queue is unavailable".into())));
            }
            if state.phase==Phase::Resetting || state.pending.len()>=self.capacity {None}
            else {
                let work=Work {sequence_no:state.next,epoch:state.epoch,payload};
                state.next=state.next.checked_add(1).ok_or_else(||Error::Runtime("realtime sequence exhausted".into()))?;
                state.pending.push_back(work.clone());Some(work)
            }
        };
        if work.is_some(){self.changed.notify_waiters();}Ok(work)
    }
    pub async fn submit(self:&Arc<Self>,payload:T)->Result<Work<T>> {
        self.start()?;let epoch=self.state.lock().unwrap().epoch;
        loop {
            let changed=self.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
            let work={let mut state=self.state.lock().unwrap();
                if matches!(state.phase,Phase::Closed|Phase::Failed) {return Err(state.failure.clone().unwrap_or_else(||Error::Runtime(format!("realtime session is {}",state.phase.name()))));}
                if state.epoch!=epoch {return Err(Error::Settled);}
                if state.phase!=Phase::Resetting && state.pending.len()<self.capacity {
                    let work=Work {sequence_no:state.next,epoch,payload:payload.clone()};
                    state.next=state.next.checked_add(1).ok_or_else(||Error::Runtime("realtime sequence exhausted".into()))?;
                    state.pending.push_back(work.clone());Some(work)
                }else{None}};
            if let Some(work)=work {self.changed.notify_waiters();return Ok(work);}
            changed.await;
        }
    }
    async fn worker(self:Arc<Self>) {
        loop {
            let changed=self.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
            let next={let mut state=self.state.lock().unwrap();
                if state.phase==Phase::Closed {state.worker_done=true;drop(state);self.changed.notify_waiters();return;}
                if state.phase==Phase::Resetting {None} else if let Some(work)=state.pending.pop_front() {
                    let token=CancellationToken::default();state.active=Some((work.clone(),token.clone()));Some((work,token))
                }else{None}};
            let Some((work,token))=next else {changed.await;continue;};self.changed.notify_waiters();
            let result=crate::support::task::catch_result(async {self.runner.run(work.clone(),token.clone()).await},"realtime runner panicked").await;
            let failure=if let Err(error)=result {
                if token.is_cancelled() || error==Error::Settled {None}else {
                    let removed={let mut state=self.state.lock().unwrap();if state.phase!=Phase::Closed {state.phase=Phase::Failed;}std::mem::take(&mut state.pending)};
                    drop(removed);self.changed.notify_waiters();
                    let result=crate::support::task::catch_result(async {self.runner.failed(work,error,token.clone()).await},"realtime error callback panicked").await;
                    if token.is_cancelled(){None}else{result.err()}
                }
            }else{None};
            let active={let mut state=self.state.lock().unwrap();if failure.is_some(){state.failure=failure;}state.active.take()};
            drop(active);self.changed.notify_waiters();
        }
    }
    pub async fn drain(&self)->Result<()> {
        {let mut state=self.state.lock().unwrap();if matches!(state.phase,Phase::Created|Phase::Active|Phase::Draining) {state.phase=Phase::Draining;}}
        loop {
            let changed=self.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
            {let mut state=self.state.lock().unwrap();
                if state.pending.is_empty() && state.active.is_none() {
                    if state.phase==Phase::Draining {state.phase=Phase::Active;}
                    return state.failure.clone().map_or(Ok(()),Err);
                }}
            changed.await;
        }
    }
    pub async fn reset(&self,reset_sequence:bool,cancel_active:bool)->Result<u64> {
        let _serial=self.reset.lock().await;
        self.reset_inner(reset_sequence,cancel_active,false).await
    }
    async fn reset_inner(&self,reset_sequence:bool,cancel_active:bool,close:bool)->Result<u64> {
        let (epoch,active,pending)={let mut state=self.state.lock().unwrap();
            if state.phase==Phase::Closed {return Ok(state.epoch);}
            state.epoch=state.epoch.checked_add(1).ok_or_else(||Error::Runtime("realtime epoch exhausted".into()))?;
            state.phase=if close {Phase::Closed}else{Phase::Resetting};
            if reset_sequence {state.next=0;}
            let active=state.active.as_ref().map(|(work,token)|(work.epoch,work.sequence_no,token.clone()));
            (state.epoch,active,std::mem::take(&mut state.pending))};
        drop(pending);self.changed.notify_waiters();
        struct ResetGuard<'a, T> {
            queue: &'a OrderedQueue<T>,
            restore_active: bool,
        }
        impl<T> Drop for ResetGuard<'_, T> {
            fn drop(&mut self) {
                if !self.restore_active {
                    return;
                }
                let restored = {
                    let mut state = self.queue.state.lock().unwrap();
                    if state.phase == Phase::Resetting {
                        state.failure = None;
                        state.phase = Phase::Active;
                        true
                    } else {
                        false
                    }
                };
                if restored {
                    self.queue.changed.notify_waiters();
                }
            }
        }
        let mut guard = ResetGuard { queue: self, restore_active: !close };
        if cancel_active {
            if let Some((epoch,sequence,token))=active {
                token.cancel();
                loop {
                    let changed=self.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
                    if !self.state.lock().unwrap().active.as_ref().is_some_and(|(work,_)|work.epoch==epoch && work.sequence_no==sequence) {break;}
                    changed.await;
                }
            }
        }
        {let mut state=self.state.lock().unwrap();
            if !close {state.failure=None;state.phase=Phase::Active;}}
        guard.restore_active = false;
        self.changed.notify_waiters();Ok(epoch)
    }
    pub async fn close(&self)->Result<()> {
        let _serial=self.reset.lock().await;
        self.reset_inner(false,true,true).await?;
        loop {
            let changed=self.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
            {let state=self.state.lock().unwrap();if !state.worker || state.worker_done {return state.failure.clone().map_or(Ok(()),Err);}}
            changed.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool,Ordering};
    struct Callback {
        seen:Arc<Mutex<Vec<(u64,u64,&'static str)>>>,entered:Arc<tokio::sync::Notify>,
        closing:Arc<tokio::sync::Notify>,release:Arc<tokio::sync::Notify>,finished:Arc<AtomicBool>,fail:bool,
    }
    impl Callback {fn new(fail:bool)->Arc<Self> {Arc::new(Self {seen:Default::default(),entered:Default::default(),
        closing:Default::default(),release:Default::default(),finished:Default::default(),fail})}}
    impl Runner<&'static str> for Callback {
        fn run(&self,work:Work<&'static str>,cancel:CancellationToken)->OriginFuture<()> {
            let seen=self.seen.clone();let entered=self.entered.clone();let closing=self.closing.clone();
            let release=self.release.clone();let finished=self.finished.clone();let fail=self.fail;
            Box::pin(async move {
                seen.lock().unwrap().push((work.epoch,work.sequence_no,work.payload));entered.notify_one();
                if work.payload=="blocked" {
                    cancel.when_cancelled().await;closing.notify_one();release.notified().await;
                    finished.store(true,Ordering::Release);return Err(Error::Settled);
                }
                if work.payload=="drain" {release.notified().await;}
                if fail {Err(Error::Runtime("writer failed".into()))}else{Ok(())}
            })
        }
    }
    #[test]
    fn fifo_epoch_and_sequence_are_native() {
        crate::support::task::block_on(async {
            let callback=Callback::new(false);let queue=OrderedQueue::new(2,callback.clone()).unwrap();
            queue.submit("a").await.unwrap();queue.submit("b").await.unwrap();queue.drain().await.unwrap();
            assert_eq!(queue.reset(false,true).await.unwrap(),1);queue.submit("c").await.unwrap();queue.drain().await.unwrap();
            assert_eq!(*callback.seen.lock().unwrap(),vec![(0,0,"a"),(0,1,"b"),(1,2,"c")]);queue.close().await.unwrap();
        });
    }
    #[test]
    fn reset_joins_callback_finally_and_fences_pending_work() {
        crate::support::task::block_on(async {
            let callback=Callback::new(false);let queue=OrderedQueue::new(1,callback.clone()).unwrap();
            queue.submit("blocked").await.unwrap();callback.entered.notified().await;queue.submit("stale").await.unwrap();
            let reset=queue.reset(true,true);
            let release=async {callback.closing.notified().await;assert!(!callback.finished.load(Ordering::Acquire));
                assert_eq!(queue.snapshot().0,Phase::Resetting);callback.release.notify_one();};
            let (result,())=futures_util::join!(reset,release);assert_eq!(result.unwrap(),1);assert!(callback.finished.load(Ordering::Acquire));
            queue.submit("new").await.unwrap();queue.drain().await.unwrap();
            assert_eq!(*callback.seen.lock().unwrap(),vec![(0,0,"blocked"),(1,0,"new")]);queue.close().await.unwrap();
        });
    }
    #[test]
    fn reset_without_cancel_keeps_physical_drain_before_new_epoch() {
        crate::support::task::block_on(async {
            let callback=Callback::new(false);let queue=OrderedQueue::new(2,callback.clone()).unwrap();
            queue.submit("drain").await.unwrap();callback.entered.notified().await;queue.submit("stale").await.unwrap();
            queue.reset(false,false).await.unwrap();queue.submit("new").await.unwrap();
            assert_eq!(callback.seen.lock().unwrap().len(),1);callback.release.notify_one();queue.drain().await.unwrap();
            assert_eq!(*callback.seen.lock().unwrap(),vec![(0,0,"drain"),(1,2,"new")]);queue.close().await.unwrap();
        });
    }
    #[test]
    fn writer_failure_terminates_drain_and_rejects_new_work() {
        crate::support::task::block_on(async {
            let queue=OrderedQueue::new(2,Callback::new(true)).unwrap();queue.submit("fail").await.unwrap();
            assert!(queue.drain().await.is_err());assert_eq!(queue.snapshot().0,Phase::Failed);
            assert!(queue.submit("late").await.is_err());assert!(queue.close().await.is_err());assert_eq!(queue.snapshot().0,Phase::Closed);
        });
    }
    #[test]
    fn callback_factory_panics_settle_drain_and_close() {
        struct PanicRunner {error_callback:bool}
        impl Runner<()> for PanicRunner {
            fn run(&self,_:Work<()>,_:CancellationToken)->OriginFuture<()> {
                if !self.error_callback {panic!("synchronous runner factory panic");}
                Box::pin(async {Err(Error::Runtime("write failed".into()))})
            }
            fn failed(&self,_:Work<()>,error:Error,_:CancellationToken)->OriginFuture<()> {
                if self.error_callback {panic!("synchronous error callback panic");}
                Box::pin(async {Err(error)})
            }
        }
        for error_callback in [false,true] {
            let (done,finished)=std::sync::mpsc::channel();
            crate::support::task::Task::spawn(async move {
                let queue=OrderedQueue::new(1,Arc::new(PanicRunner {error_callback})).unwrap();
                queue.submit(()).await.unwrap();
                assert!(queue.drain().await.is_err());
                assert!(queue.snapshot().3.is_none());
                assert!(queue.close().await.is_err());
                done.send(()).unwrap();
            });
            finished.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        }
    }
    #[test]
    fn cancelled_reset_restores_active_phase_and_unblocks_waiters() {
        crate::support::task::block_on(async {
            let callback = Callback::new(false);
            let queue = OrderedQueue::new(2, callback.clone()).unwrap();
            queue.submit("blocked").await.unwrap();
            callback.entered.notified().await;
            // Cancel reset() while it is waiting for the active callback to finish.
            let reset_timed = omni_native_runtime::io::timeout_future(
                std::time::Duration::from_millis(30),
                queue.reset(true, true),
            )
            .unwrap()
            .await;
            assert!(reset_timed.is_err());
            // Drop of reset() must immediately restore Active rather than wedging in Resetting.
            assert_eq!(queue.snapshot().0, Phase::Active);
            callback.release.notify_one();
            queue.submit("after-cancelled-reset").await.unwrap();
            queue.drain().await.unwrap();
            queue.close().await.unwrap();
            let seen = callback.seen.lock().unwrap().clone();
            assert_eq!(seen.len(), 2);
            assert_eq!(seen[1].2, "after-cancelled-reset");
        });
    }

}
