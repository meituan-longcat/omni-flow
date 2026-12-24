//! Generate activation admission. This is a scheduling fence, not an MM lease:
//! backend drain and framework Tmp retirement remain distinct acknowledgements.
use omni_flow_data_flow_v2::{DataFlowError, Result};
use omni_native_runtime::io::Notify;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Physical completion of one allocation, independent of observer cancellation.
#[derive(Default)]
pub struct AllocationEpoch {
    done: AtomicBool,
    changed: Notify,
}
impl AllocationEpoch {
    pub fn done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
    pub fn finish(&self) {
        self.done.store(true, Ordering::Release);
        self.changed.notify_waiters();
    }
    /// Retry only the cancellation signal; its ACK is never the IO fence.
    pub async fn cancel_with<F, Fut>(self: &Arc<Self>, mut signal: F) -> CancelOutcome
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = std::result::Result<bool, String>>,
    {
        let mut outcome = CancelOutcome::default();
        let mut delay = std::time::Duration::from_millis(50);
        for _ in 0..8 {
            if self.done() {
                return outcome;
            }
            outcome.attempts += 1;
            match signal().await {
                Ok(true) => {
                    self.wait().await;
                    return outcome;
                }
                Ok(false) => {}
                Err(error) => outcome.last_error = Some(error),
            }
            let epoch = self.clone();
            match omni_native_runtime::io::observe(async move { epoch.wait().await }, Some(delay))
                .await
            {
                Ok(Some(())) => return outcome,
                Ok(None) => {}
                Err(error) => {
                    outcome.last_error = Some(error.to_string());
                    break;
                }
            }
            delay = (delay * 2).min(std::time::Duration::from_millis(500));
        }
        outcome.exhausted = !self.done();
        outcome
    }
    pub async fn wait(&self) {
        loop {
            let changed = self.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            if self.done() {
                return;
            }
            changed.await;
        }
    }
}

#[derive(Default, Clone, serde::Serialize)]
pub struct CancelOutcome {
    pub attempts: usize,
    pub exhausted: bool,
    pub last_error: Option<String>,
}

#[derive(Default, Clone, Copy)]
pub struct Status {
    pub cancelled: bool,
    pub poisoned: bool,
    pub backend_done: bool,
    pub framework_started: bool,
    pub framework_done: bool,
    pub released: bool,
}
pub struct Lease {
    pub session: String,
    pub request: String,
    status: Mutex<Status>,
    allocation: Mutex<Option<Arc<AllocationEpoch>>>,
    changed: Notify,
}
impl Lease {
    pub fn allocation(&self) -> Option<Arc<AllocationEpoch>> {
        self.allocation.lock().unwrap().clone()
    }
    pub fn status(&self) -> Status {
        *self.status.lock().unwrap()
    }
    /// Observe this exact lease, never a successor with the same session.
    /// Register before reading status so a concurrent update cannot be lost.
    async fn wait_for(&self, ready: fn(Status) -> bool) {
        loop {
            let changed = self.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            if ready(self.status()) { return; }
            changed.await;
        }
    }
    pub async fn wait_cancelled(&self) {
        self.wait_for(|status| status.cancelled).await;
    }
    pub async fn wait_backend(&self) {
        self.wait_for(|status| status.backend_done).await;
    }
}
struct Inner {
    pid: u32,
    entries: Mutex<HashMap<String, Arc<Lease>>>,
}
#[derive(Clone)]
pub struct Admission {
    inner: Arc<Inner>,
}
impl Default for Admission {
    fn default() -> Self {
        Self {
            inner: Arc::new(Inner {
                pid: std::process::id(),
                entries: Mutex::new(HashMap::new()),
            }),
        }
    }
}
/// Before adoption, a cancelled observer may discard the result. Dropping that
/// reservation opens only the unused scheduling slot; no MM work was admitted.
pub struct Reservation {
    pub lease: Arc<Lease>,
    registry: Weak<Inner>,
    adopted: bool,
}
impl Reservation {
    pub fn adopt(&mut self) -> Arc<Lease> {
        self.adopted = true;
        self.lease.clone()
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if self.adopted {
            return;
        }
        if let Some(inner) = self.registry.upgrade() {
            if inner.pid == std::process::id() {
                Admission { inner }.release(&self.lease).ok();
            }
        }
    }
}
impl Admission {
    fn check(&self) -> Result<()> {
        if self.inner.pid != std::process::id() {
            Err(DataFlowError::Invalid(
                "generate admission inherited across fork".into(),
            ))
        } else {
            Ok(())
        }
    }
    fn attempt(&self, session: &str, request: &str) -> Result<(Arc<Lease>, bool)> {
        self.check()?;
        let (lease, previous, admitted) = {
            let mut entries = self.inner.entries.lock().unwrap();
            let previous = entries.get(session).cloned();
            let rollover = if let Some(previous) = &previous {
                let state = previous.status();
                if previous.request == request && state.cancelled {
                    return Err(DataFlowError::Cancelled);
                }
                previous.request == request
                    && state.backend_done
                    && !state.poisoned
                    && !state.framework_started
            } else {
                true
            };
            if rollover {
                let lease = Arc::new(Lease {
                    session: session.into(),
                    request: request.into(),
                    status: Mutex::new(Status::default()),
                    allocation: Mutex::new(None),
                    changed: Notify::new(),
                });
                if let Some(previous) = &previous {
                    previous.status.lock().unwrap().released = true;
                }
                entries.insert(session.into(), lease.clone());
                (lease, previous, true)
            } else {
                (previous.unwrap(), None, false)
            }
        };
        if let Some(previous) = previous {
            previous.changed.notify_waiters();
        }
        Ok((lease, admitted))
    }
    fn reservation(&self, lease: Arc<Lease>) -> Reservation {
        Reservation {
            lease,
            registry: Arc::downgrade(&self.inner),
            adopted: false,
        }
    }
    pub fn try_acquire(&self, session: &str, request: &str) -> Result<Option<Reservation>> {
        let (lease, admitted) = self.attempt(session, request)?;
        Ok(admitted.then(|| self.reservation(lease)))
    }
    pub async fn acquire(&self, session: String, request: String) -> Result<Reservation> {
        loop {
            let (lease, admitted) = self.attempt(&session, &request)?;
            if admitted {
                return Ok(self.reservation(lease));
            }
            let changed = lease.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            let state = lease.status();
            if state.released
                || (lease.request == request
                    && (state.cancelled
                        || (state.backend_done && !state.poisoned && !state.framework_started)))
            {
                continue;
            }
            changed.await;
        }
    }
    /// Admission and cancellation share the registry lock. A cancelled or stale
    /// activation cannot register another allocation, even before MM sees it.
    pub fn begin_allocation(&self, lease: &Arc<Lease>) -> Result<Arc<AllocationEpoch>> {
        self.check()?;
        let entries = self.inner.entries.lock().unwrap();
        if !entries
            .get(&lease.session)
            .is_some_and(|v| Arc::ptr_eq(v, lease))
            || lease.status().cancelled
        {
            return Err(DataFlowError::Cancelled);
        }
        let mut allocation = lease.allocation.lock().unwrap();
        if allocation.as_ref().is_some_and(|epoch| !epoch.done()) {
            return Err(DataFlowError::Invalid(
                "overlapping allocation epochs".into(),
            ));
        }
        let epoch = Arc::new(AllocationEpoch::default());
        *allocation = Some(epoch.clone());
        Ok(epoch)
    }
    pub fn current(&self, lease: &Arc<Lease>) -> Result<bool> {
        self.check()?;
        Ok(self
            .inner
            .entries
            .lock()
            .unwrap()
            .get(&lease.session)
            .is_some_and(|current| Arc::ptr_eq(current, lease)))
    }
    fn update(&self, lease: &Arc<Lease>, change: impl FnOnce(&mut Status) -> bool) -> Result<bool> {
        self.check()?;
        let released = {
            let mut entries = self.inner.entries.lock().unwrap();
            if !entries
                .get(&lease.session)
                .is_some_and(|current| Arc::ptr_eq(current, lease))
            {
                return Ok(false);
            }
            let mut state = lease.status.lock().unwrap();
            let release = change(&mut state) && !state.poisoned;
            if release {
                state.backend_done = true;
                state.released = true;
                entries.remove(&lease.session);
            }
            release
        };
        lease.changed.notify_waiters();
        Ok(released)
    }
    pub fn release(&self, lease: &Arc<Lease>) -> Result<bool> {
        self.update(lease, |_| true)
    }
    pub fn backend_done(&self, lease: &Arc<Lease>, defer: bool) -> Result<bool> {
        self.update(lease, |s| {
            s.backend_done = true;
            !defer || s.framework_done
        })
    }
    pub fn poison(&self, lease: &Arc<Lease>) -> Result<()> {
        self.update(lease, |s| {
            s.poisoned = true;
            false
        })
        .map(|_| ())
    }
    pub fn cancel(&self, session: &str, request: &str) -> Result<()> {
        self.check()?;
        let lease = self
            .inner
            .entries
            .lock()
            .unwrap()
            .get(session)
            .filter(|lease| lease.request == request)
            .cloned();
        if let Some(lease) = lease {
            self.update(&lease, |s| {
                s.cancelled = true;
                false
            })?;
        }
        Ok(())
    }
    /// Complete the exact lease captured before framework cleanup. A delayed
    /// completion must never resolve a successor by its reused request name.
    pub fn framework_done_owned(&self, lease:&Arc<Lease>)->Result<bool> {
        if lease.status().poisoned {
            return Err(DataFlowError::Quarantined("framework cannot release poisoned generation".into()));
        }
        self.update(lease,|state| {state.framework_done=true;state.backend_done})
    }
    pub fn framework_done(&self, session: &str, request: &str) -> Result<bool> {
        self.check()?;
        let lease = self
            .inner
            .entries
            .lock()
            .unwrap()
            .get(session)
            .filter(|lease| lease.request == request)
            .cloned();
        match lease {
            Some(lease) => self.update(&lease, |s| {
                s.framework_done = true;
                s.backend_done
            }),
            None => Ok(false),
        }
    }
    /// Atomically prevent same-request rollover after backend completion.
    /// Returns the captured owner; a stale request never blocks its successor.
    pub async fn begin_framework_release(
        &self,
        session: &str,
        request: &str,
    ) -> Result<Option<Arc<Lease>>> {
        self.check()?;
        loop {
            let lease = {
                let entries = self.inner.entries.lock().unwrap();
                let Some(lease) = entries
                    .get(session)
                    .filter(|lease| lease.request == request)
                else {
                    return Ok(None);
                };
                let mut state = lease.status.lock().unwrap();
                if state.backend_done {
                    state.framework_started = true;
                    return Ok(Some(lease.clone()));
                }
                lease.clone()
            };
            lease.wait_backend().await;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };
    fn acquire(owner: &Admission, session: &str, request: &str) -> Arc<Lease> {
        owner
            .try_acquire(session, request)
            .unwrap()
            .unwrap()
            .adopt()
    }
    #[test]
    fn cancellation_notification_is_exact_and_survives_late_observation() {
        let owner = Admission::default();
        let lease = acquire(&owner, "session", "current");
        let mut observer = Box::pin(lease.wait_cancelled());
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(observer.as_mut().poll(&mut context), Poll::Pending));
        owner.cancel("session", "old").unwrap();
        assert!(matches!(observer.as_mut().poll(&mut context), Poll::Pending));
        owner.cancel("session", "current").unwrap();
        assert!(matches!(observer.as_mut().poll(&mut context), Poll::Ready(())));
        let mut late = Box::pin(lease.wait_cancelled());
        assert!(matches!(late.as_mut().poll(&mut context), Poll::Ready(())));
        owner.release(&lease).unwrap();
        let successor = acquire(&owner, "session", "next");
        owner.cancel("session", "current").unwrap();
        let mut next = Box::pin(successor.wait_cancelled());
        assert!(matches!(next.as_mut().poll(&mut context), Poll::Pending));
    }
    #[test]
    fn allocation_epochs_are_original_and_cancel_prevents_registration() {
        omni_native_runtime::task::block_on(async {
            let owner = Admission::default();
            let lease = acquire(&owner, "s", "r");
            let first = owner.begin_allocation(&lease).unwrap();
            assert!(owner.begin_allocation(&lease).is_err());
            let waiting = first.wait();
            let mut waiting = std::pin::pin!(waiting);
            assert!(waiting
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending());
            first.finish();
            waiting.await;
            let second = owner.begin_allocation(&lease).unwrap();
            first.finish();
            assert!(!second.done());
            owner.cancel("s", "r").unwrap();
            let outcome = second
                .cancel_with(|| async {
                    second.finish();
                    Ok(true)
                })
                .await;
            assert_eq!(outcome.attempts, 1);
            assert!(!outcome.exhausted);
            assert!(matches!(
                owner.begin_allocation(&lease),
                Err(DataFlowError::Cancelled)
            ));
            let completed = second
                .cancel_with(|| async { panic!("completed epoch must not send cancel") })
                .await;
            assert_eq!(completed.attempts, 0);
            owner.backend_done(&lease, false).unwrap();
            let successor = acquire(&owner, "s", "next");
            assert!(owner.begin_allocation(&lease).is_err());
            assert!(owner.begin_allocation(&successor).is_ok());
        });
    }
    #[test]
    fn same_request_rollover_and_framework_drain_are_distinct() {
        omni_native_runtime::task::block_on(async {
            let owner = Admission::default();
            let first = acquire(&owner, "s", "r");
            let next = owner.acquire("s".into(), "r".into());
            let mut next = std::pin::pin!(next);
            assert!(matches!(
                next.as_mut().poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            assert!(!owner.backend_done(&first, true).unwrap());
            let second = next.await.unwrap().adopt();
            assert!(first.status().released);
            assert!(!owner.release(&first).unwrap());
            assert!(owner.current(&second).unwrap());
            owner.backend_done(&second, true).unwrap();
            let captured = owner
                .begin_framework_release("s", "r")
                .await
                .unwrap()
                .unwrap();
            assert!(Arc::ptr_eq(&second, &captured));
            assert!(owner.try_acquire("s", "r").unwrap().is_none());
            assert!(owner.framework_done("s", "r").unwrap());
            assert!(owner.try_acquire("s", "next").unwrap().is_some());
        });
    }
    #[test]
    fn unobserved_admission_releases_only_its_original_slot() {
        let owner = Admission::default();
        let unused = owner.try_acquire("s", "r").unwrap().unwrap();
        let lease = unused.lease.clone();
        drop(unused);
        assert!(lease.status().released);
        let successor = acquire(&owner, "s", "next");
        assert!(!owner.release(&lease).unwrap());
        assert!(owner.current(&successor).unwrap());
    }
    #[test]
    fn quarantine_is_sticky_and_does_not_block_another_session() {
        let owner = Admission::default();
        let lease = acquire(&owner, "s", "r");
        owner.poison(&lease).unwrap();
        owner.backend_done(&lease, false).unwrap();
        owner.framework_done("s", "r").unwrap();
        assert!(!owner.release(&lease).unwrap());
        assert!(owner.try_acquire("s", "r").unwrap().is_none());
        assert!(owner.try_acquire("s", "next").unwrap().is_none());
        assert!(owner.try_acquire("other", "r").unwrap().is_some());
    }
    #[test]
    fn cancel_is_scoped_to_the_current_request_and_cannot_roll_over() {
        let owner = Admission::default();
        let lease = acquire(&owner, "s", "r");
        owner.cancel("s", "older").unwrap();
        assert!(!lease.status().cancelled);
        owner.cancel("s", "r").unwrap();
        owner.backend_done(&lease, true).unwrap();
        assert!(matches!(
            owner.try_acquire("s", "r"),
            Err(DataFlowError::Cancelled)
        ));
        owner.framework_done("s", "r").unwrap();
        let next = acquire(&owner, "s", "next");
        owner.cancel("s", "r").unwrap();
        assert!(!next.status().cancelled);
    }
}
