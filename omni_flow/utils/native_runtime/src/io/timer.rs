//! Owner-scoped alarms on the shared IO runtime. No per-owner timer thread.
//! Dropping an alarm or its group removes its resolver and cancels only the timer.
use std::{collections::HashMap, future::Future, io, pin::Pin,
    sync::{Arc, Mutex, Weak}, task::{Context, Poll}, time::{Duration, Instant}};
use crate::promise::{promise, Promise, Resolver};

struct Entry { task: tokio::task::AbortHandle, ready: Resolver<()> }
#[derive(Default)]
struct State { next: u64, entries: HashMap<u64, Entry> }

pub struct AlarmGroup { state: Arc<Mutex<State>> }
pub struct Alarm { id: u64, state: Weak<Mutex<State>>, future: Promise<()> }
impl AlarmGroup {
    pub fn new() -> io::Result<Self> {
        super::runtime()?;
        Ok(Self {state: Arc::new(Mutex::new(State::default()))})
    }
    pub fn schedule(&self, duration: Duration) -> io::Result<Alarm> {
        let runtime=super::runtime()?;
        let deadline=Instant::now().checked_add(duration);
        let (ready,future)=promise();
        let mut state=self.state.lock().unwrap();
        let id=state.next;
        state.next=state.next.checked_add(1).ok_or_else(||io::Error::other("alarm ID exhausted"))?;
        let owner=Arc::downgrade(&self.state);
        let task=runtime.runtime.spawn(async move {
            if let Some(deadline)=deadline {
                loop {
                    let remaining=deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {break;}
                    // Tokio's wheel has a finite horizon. Large finite deadlines
                    // remain pending instead of overflowing or expiring early.
                    tokio::time::sleep(remaining.min(Duration::from_secs(86400))).await;
                }
            } else {std::future::pending::<()>().await;}
            let entry=owner.upgrade().and_then(|state|state.lock().unwrap().entries.remove(&id));
            if let Some(entry)=entry {entry.ready.resolve(());}
        });
        state.entries.insert(id,Entry {task:task.abort_handle(),ready});
        Ok(Alarm {id,state:Arc::downgrade(&self.state),future})
    }
}
impl Drop for AlarmGroup {
    fn drop(&mut self) {
        let entries=std::mem::take(&mut self.state.lock().unwrap().entries);
        for (_,entry) in entries {entry.task.abort();drop(entry.ready);}
    }
}
impl Alarm { pub fn is_ready(&self)->bool {self.future.is_ready()} }
impl Future for Alarm {
    type Output=Option<()>;
    fn poll(mut self:Pin<&mut Self>,cx:&mut Context<'_>)->Poll<Self::Output> {
        Pin::new(&mut self.future).poll(cx)
    }
}
impl Drop for Alarm {
    fn drop(&mut self) {
        let entry=self.state.upgrade().and_then(|state|state.lock().unwrap().entries.remove(&self.id));
        if let Some(entry)=entry {entry.task.abort();drop(entry.ready);}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owner_close_wakes_unbounded_alarm_and_observer_drop_removes_registration() {
        let owner=AlarmGroup::new().unwrap();
        let alarm=owner.schedule(Duration::MAX).unwrap();
        assert!(!alarm.is_ready());
        let abandoned=owner.schedule(Duration::from_secs(300)).unwrap();
        assert_eq!(owner.state.lock().unwrap().entries.len(),2);
        drop(abandoned);
        assert_eq!(owner.state.lock().unwrap().entries.len(),1);
        drop(owner);
        assert!(alarm.is_ready());
        assert_eq!(crate::task::block_on(alarm),None);
    }
    #[test]
    fn zero_and_finite_deadlines_complete_without_retaining_registrations() {
        let owner=AlarmGroup::new().unwrap();
        for duration in [Duration::ZERO,Duration::from_millis(2)] {
            let start=Instant::now();
            assert_eq!(crate::task::block_on(owner.schedule(duration).unwrap()),Some(()));
            assert!(start.elapsed()>=duration);
            assert!(owner.state.lock().unwrap().entries.is_empty());
        }
    }
}
