//! Tagged session/request locks with persistent user data and native recursion.
use crate::protocol::ids::RequestKey;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ops::Deref;
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum SessionLockKey {
    Session { session: String, job: String },
    Request { request: RequestKey, job: String },
}
struct LockState {
    owner: Option<ThreadId>,
    depth: usize,
}
struct ReentrantLock {
    state: Mutex<LockState>,
    ready: Condvar,
}
impl ReentrantLock {
    fn new() -> Self {
        Self {
            state: Mutex::new(LockState {
                owner: None,
                depth: 0,
            }),
            ready: Condvar::new(),
        }
    }
    fn acquire(&self) {
        let owner = thread::current().id();
        let mut state = self.state.lock().unwrap();
        while state.owner.is_some_and(|old| old != owner) {
            state = self.ready.wait(state).unwrap();
        }
        state.owner = Some(owner);
        state.depth += 1;
    }
    fn try_acquire(&self) -> bool {
        let owner = thread::current().id();
        // Only logical ownership can reject recursion; bookkeeping contention cannot.
        let mut state = self.state.lock().unwrap();
        if state.owner.is_some_and(|old| old != owner) {
            return false;
        }
        state.owner = Some(owner);
        state.depth += 1;
        true
    }
    fn release_checked(&self) -> crate::Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.owner != Some(thread::current().id()) || state.depth == 0 {
            return Err(crate::Error::Runtime(
                "cannot release an unowned recursive lock".into(),
            ));
        }
        state.depth -= 1;
        if state.depth == 0 {
            state.owner = None;
            self.ready.notify_one();
        }
        Ok(())
    }
    fn idle(&self) -> bool {
        self.state.lock().unwrap().owner.is_none()
    }
}
struct Record<T> {
    lock: Arc<ReentrantLock>,
    data: Arc<OnceLock<Arc<T>>>,
    last_access: Instant,
}
struct Inner<T> {
    records: Mutex<HashMap<SessionLockKey, Record<T>>>,
    cleaner: Mutex<Option<Cleaner>>,
}
struct Cleaner {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: thread::JoinHandle<()>,
}
pub struct SessionLockManager<T> {
    inner: Arc<Inner<T>>,
}
impl<T> Clone for SessionLockManager<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl<T> Default for SessionLockManager<T> {
    fn default() -> Self {
        Self {
            inner: Arc::new(Inner {
                records: Mutex::new(HashMap::new()),
                cleaner: Mutex::new(None),
            }),
        }
    }
}

pub struct SessionJobLock<T> {
    pub key: SessionLockKey,
    pub instance: Arc<T>,
    lock: Arc<ReentrantLock>,
}
pub struct SessionJobGuard<T> {
    instance: Arc<T>,
    lock: Arc<ReentrantLock>,
    not_send: PhantomData<Rc<()>>,
}
impl<T> SessionJobLock<T> {
    pub fn acquire(&self) {
        self.lock.acquire();
    }
    pub fn try_acquire(&self) -> bool {
        self.lock.try_acquire()
    }
    pub fn release_checked(&self) -> crate::Result<()> {
        self.lock.release_checked()
    }
    pub fn enter(&self) -> SessionJobGuard<T> {
        self.lock.acquire();
        SessionJobGuard {
            instance: self.instance.clone(),
            lock: self.lock.clone(),
            not_send: PhantomData,
        }
    }
}
impl<T> Deref for SessionJobGuard<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.instance
    }
}
impl<T> Drop for SessionJobGuard<T> {
    fn drop(&mut self) {
        self.lock
            .release_checked()
            .expect("session guard must be released by its owning thread");
    }
}
impl<T: Default> SessionLockManager<T> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn get_session_lock<F: FnOnce() -> T>(
        &self,
        session: &str,
        job: &str,
        gc: Option<&str>,
        factory: Option<F>,
    ) -> SessionJobLock<T> {
        let key = match gc {
            None => SessionLockKey::Session {
                session: session.into(),
                job: job.into(),
            },
            Some(gc) => SessionLockKey::Request {
                request: RequestKey::new(session, gc)
                    .expect("request lock requires nonempty identity"),
                job: job.into(),
            },
        };
        self.get_lock(key, factory)
    }
    pub fn get_request_lock<F: FnOnce() -> T>(
        &self,
        request: &RequestKey,
        job: &str,
        factory: Option<F>,
    ) -> SessionJobLock<T> {
        self.get_lock(
            SessionLockKey::Request {
                request: request.clone(),
                job: job.into(),
            },
            factory,
        )
    }
    pub fn get_lock<F: FnOnce() -> T>(
        &self,
        key: SessionLockKey,
        factory: Option<F>,
    ) -> SessionJobLock<T> {
        let (lock, data) = {
            let mut records = self.inner.records.lock().unwrap();
            let record = records.entry(key.clone()).or_insert_with(|| Record {
                lock: Arc::new(ReentrantLock::new()),
                data: Arc::new(OnceLock::new()),
                last_access: Instant::now(),
            });
            record.last_access = Instant::now();
            (record.lock.clone(), record.data.clone())
        };
        let instance = match factory {
            Some(factory) => data.get_or_init(|| Arc::new(factory())).clone(),
            None => Arc::new(T::default()),
        };
        SessionJobLock {
            key,
            instance,
            lock,
        }
    }
    pub fn empty_session_lock(&self, session: &str, job: &str) -> SessionJobLock<T> {
        self.get_session_lock::<fn() -> T>(session, job, None, None)
    }
    pub fn empty_request_lock(&self, request: &RequestKey, job: &str) -> SessionJobLock<T> {
        self.get_request_lock::<fn() -> T>(request, job, None)
    }
    pub fn cleanup_idle(&self, period: Duration) -> usize {
        Self::cleanup_inner(&self.inner, period)
    }
    fn cleanup_inner(inner: &Inner<T>, period: Duration) -> usize {
        let now = Instant::now();
        let mut records = inner.records.lock().unwrap();
        // Outstanding handles may enter later. Retaining their lock prevents a
        // second lock identity from being created during an idle cleanup race.
        let expired: Vec<_> = records
            .iter()
            .filter(|(_, record)| {
                now.duration_since(record.last_access) > period
                    && Arc::strong_count(&record.lock) == 1
                    && record.lock.idle()
            })
            .map(|(key, _)| key.clone())
            .collect();
        let removed: Vec<_> = expired
            .iter()
            .filter_map(|key| records.remove(key))
            .collect();
        drop(records);
        drop(removed);
        expired.len()
    }
    pub fn len(&self) -> usize {
        self.inner.records.lock().unwrap().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
impl<T: Default + Send + Sync + 'static> SessionLockManager<T> {
    pub fn start_cleaner(&self, period: Duration, hook: Arc<dyn Fn() + Send + Sync>) {
        let mut cleaner = self.inner.cleaner.lock().unwrap();
        if cleaner
            .as_ref()
            .is_some_and(|old| !old.thread.is_finished())
        {
            return;
        }
        if let Some(old) = cleaner.take() {
            let _ = old.thread.join();
        }
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_stop = stop.clone();
        let weak = Arc::downgrade(&self.inner);
        let interval = Duration::from_secs((period.as_secs() / 2).max(1));
        let thread = thread::Builder::new()
            .name("session-job-cleaner".into())
            .spawn(move || loop {
                let (lock, wake) = &*worker_stop;
                let mut stopped = lock.lock().unwrap();
                if *stopped {
                    break;
                }
                let started = Instant::now();
                while !*stopped {
                    let remaining = interval.saturating_sub(started.elapsed());
                    if remaining.is_zero() {
                        break;
                    }
                    stopped = wake
                        .wait_timeout(stopped, super::deadline::wait_slice(remaining))
                        .unwrap()
                        .0;
                }
                if *stopped {
                    break;
                }
                drop(stopped);
                let Some(inner) = weak.upgrade() else {
                    break;
                };
                Self::cleanup_inner(&inner, period);
                drop(inner);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| hook()));
            })
            .expect("session cleaner thread");
        *cleaner = Some(Cleaner { stop, thread });
    }
    pub fn stop_cleaner(&self) {
        let cleaner = self.inner.cleaner.lock().unwrap().take();
        if let Some(cleaner) = cleaner {
            let (lock, wake) = &*cleaner.stop;
            *lock.lock().unwrap() = true;
            wake.notify_all();
            if cleaner.thread.thread().id() != thread::current().id() {
                let _ = cleaner.thread.join();
            }
        }
    }
}
impl<T> Drop for Inner<T> {
    fn drop(&mut self) {
        if let Some(cleaner) = self.cleaner.get_mut().unwrap().take() {
            let (lock, wake) = &*cleaner.stop;
            *lock.lock().unwrap() = true;
            wake.notify_all(); /* detached: the cleaner may own the last upgraded inner on this thread */
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[test]
    fn nonblocking_acquire_recurses_and_reports_contention() {
        let lock = Arc::new(ReentrantLock::new());
        assert!(lock.try_acquire());
        assert!(lock.try_acquire());
        for _ in 0..2 {
            let other = lock.clone();
            assert!(!thread::spawn(move || other.try_acquire()).join().unwrap());
            lock.release_checked().unwrap();
        }
        let other = lock.clone();
        thread::spawn(move || {
            assert!(other.try_acquire());
            other.release_checked().unwrap();
        })
        .join()
        .unwrap();
    }
    #[test]
    fn nonblocking_recursion_survives_bookkeeping_contention() {
        let lock = Arc::new(ReentrantLock::new());
        let (owned, owner_ready) = std::sync::mpsc::channel();
        let (probe, probe_ready) = std::sync::mpsc::channel();
        let (result, received) = std::sync::mpsc::channel();
        let other = lock.clone();
        let owner = thread::spawn(move || {
            other.acquire();
            owned.send(()).unwrap();
            probe_ready.recv().unwrap();
            let acquired = other.try_acquire();
            result.send(acquired).unwrap();
            if acquired {
                other.release_checked().unwrap();
            }
            other.release_checked().unwrap();
        });
        owner_ready.recv_timeout(Duration::from_secs(1)).unwrap();
        let bookkeeping = lock.state.lock().unwrap();
        probe.send(()).unwrap();
        let early = received.recv_timeout(Duration::from_millis(20)).ok();
        drop(bookkeeping);
        let acquired =
            early.unwrap_or_else(|| received.recv_timeout(Duration::from_secs(1)).unwrap());
        owner.join().unwrap();
        assert!(acquired);
        assert!(lock.idle());
    }
    #[test]
    fn tagged_keys_persist_data_and_request_ids_do_not_collide() {
        let manager = SessionLockManager::<AtomicUsize>::new();
        let one = manager.get_session_lock("a", "b_c", None, Some(|| AtomicUsize::new(7)));
        let other = manager.get_session_lock("a_b", "c", None, Some(|| AtomicUsize::new(9)));
        assert!(!Arc::ptr_eq(&one.instance, &other.instance));
        {
            let guard = one.enter();
            guard.store(12, Ordering::Relaxed);
            let nested = one.enter();
            assert_eq!(nested.load(Ordering::Relaxed), 12);
        }
        let reused = manager.get_session_lock("a", "b_c", None, Some(|| AtomicUsize::new(99)));
        assert!(Arc::ptr_eq(&one.instance, &reused.instance));
        assert_eq!(reused.enter().load(Ordering::Relaxed), 12);
        let req1 = RequestKey::new("s", "one").unwrap();
        let req2 = RequestKey::new("s", "two").unwrap();
        let one = manager.get_request_lock(&req1, "job", Some(AtomicUsize::default));
        let two = manager.get_request_lock(&req2, "job", Some(AtomicUsize::default));
        assert!(!Arc::ptr_eq(&one.instance, &two.instance));
    }
    #[test]
    fn locks_serialize_threads_and_cleanup_keeps_outstanding_handles() {
        let manager = SessionLockManager::<AtomicUsize>::new();
        let lock = Arc::new(manager.get_session_lock("s", "job", None, Some(AtomicUsize::default)));
        let guard = lock.enter();
        let clone = lock.clone();
        let (entered, received) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || {
            let _guard = clone.enter();
            entered.send(()).unwrap();
        });
        assert!(received.recv_timeout(Duration::from_millis(10)).is_err());
        assert_eq!(manager.cleanup_idle(Duration::ZERO), 0);
        drop(guard);
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        worker.join().unwrap();
        drop(lock);
        assert_eq!(manager.cleanup_idle(Duration::ZERO), 1);
    }
}
