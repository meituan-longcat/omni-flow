//! A single native completion cached for independent observers. Cancellation or
//! timeout drops only the observer; the accepted producer keeps its resolver.
use super::StateMutex;
use crate::promise::Promise;
use std::{io, sync::Arc};

struct State<T> { pending: Option<Promise<T>>, outcome: Option<T> }
pub struct Receipt<T> { pid:u32, state:Arc<StateMutex<State<T>>> }
impl<T> Clone for Receipt<T> {
    fn clone(&self)->Self {Self {pid:self.pid,state:self.state.clone()}}
}
impl<T:Clone+Send+'static> Receipt<T> {
    pub fn new(pending:Promise<T>)->Self {
        Self {pid:crate::process::current_pid(),state:Arc::new(StateMutex::new(State {pending:Some(pending),outcome:None}))}
    }
    pub fn try_observe(&self) -> io::Result<Option<T>> {
        if self.pid != crate::process::current_pid() {
            return Err(io::Error::other("native receipt inherited across fork"));
        }
        let mut state = match self.state.try_lock() {
            Some(state) => state,
            None => return Ok(None),
        };
        if let Some(pending) = state.pending.as_mut() {
            let Some(ready) = pending.try_take() else {
                return Ok(None);
            };
            let value = ready.ok_or_else(|| io::Error::other("native receipt producer stopped"))?;
            state.outcome = Some(value);
            state.pending = None;
        }
        Ok(state.outcome.clone())
    }
    pub async fn observe(&self,wait:bool)->io::Result<Option<T>> {
        if self.pid!=crate::process::current_pid() {return Err(io::Error::other("native receipt inherited across fork"));}
        let mut state=if wait {self.state.lock_async().await} else {
            match self.state.try_lock() {Some(state)=>state,None=>return Ok(None)}
        };
        if let Some(pending)=state.pending.as_mut() {
            if !wait && !pending.is_ready() {return Ok(None);}
            let value=pending.await.ok_or_else(||io::Error::other("native receipt producer stopped"))?;
            state.outcome=Some(value);state.pending=None;
        }
        Ok(state.outcome.clone())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancelled_observer_does_not_consume_completion_and_error_is_cached() {
        use std::{future::Future,task::{Context,Wake,Waker}};
        struct Noop;impl Wake for Noop {fn wake(self:Arc<Self>) {}}
        let (producer,pending)=crate::promise::promise::<Result<usize,String>>();
        let receipt=Receipt::new(pending);
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        let mut observer=Box::pin(receipt.observe(true));
        assert!(observer.as_mut().poll(&mut cx).is_pending());drop(observer);
        producer.resolve(Err("physical failure".into()));
        for _ in 0..32 {
            let outcome=crate::task::block_on(receipt.observe(true)).unwrap().unwrap();
            assert_eq!(outcome.as_ref().unwrap_err(),"physical failure");
        }
    }
}
