//! Loop-neutral local admission: one active graph call per session, FIFO.
use super::promise::{promise, Resolver};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

struct Entry {
    gc_id: String,
    ready: Option<Resolver<bool>>,
    admitted: bool,
}
#[derive(Clone, Default)]
pub struct GCScheduler {
    sessions: Arc<Mutex<HashMap<String, VecDeque<Entry>>>>,
}
struct AdmissionGuard {
    scheduler: GCScheduler,
    session: String,
    gc: String,
    armed: bool,
}
impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        if self.armed {
            self.scheduler.on_gc_finished(&self.session, &self.gc);
        }
    }
}
impl GCScheduler {
    pub fn new() -> Self {
        Self::default()
    }
    /// Zero-allocation fast path for admitting a session with no active prior
    /// graph call. Returns `true` when admitted immediately, or `false` when
    /// the caller must await FIFO admission via `admit()`.
    pub fn try_admit_immediate(&self, session: &str, gc: &str) -> bool {
        let mut sessions = self.sessions.lock().unwrap();
        if sessions.contains_key(session) {
            return false;
        }
        let mut queue = VecDeque::with_capacity(1);
        queue.push_back(Entry {
            gc_id: gc.into(),
            ready: None,
            admitted: true,
        });
        sessions.insert(session.into(), queue);
        true
    }
    fn admit_entry(entry: &mut Entry) -> Option<Resolver<bool>> {
        entry.admitted = true;
        entry.ready.take()
    }
    pub async fn admit(&self, session: &str, gc: &str) -> bool {
        let (tx, rx) = promise();
        let ready = {
            let mut sessions = self.sessions.lock().unwrap();
            let queue = sessions.entry(session.into()).or_default();
            queue.push_back(Entry {
                gc_id: gc.into(),
                ready: Some(tx),
                admitted: false,
            });
            if queue.len() == 1 {
                Self::admit_entry(queue.front_mut().unwrap())
            } else {
                None
            }
        };
        if let Some(ready) = ready {
            ready.resolve(true);
        }
        let mut guard = AdmissionGuard {
            scheduler: self.clone(),
            session: session.into(),
            gc: gc.into(),
            armed: true,
        };
        let result = rx.await.unwrap_or(false);
        guard.armed = false;
        result
    }
    pub fn on_gc_finished(&self, session: &str, gc: &str) {
        let mut completions = vec![];
        let mut sessions = self.sessions.lock().unwrap();
        let Some(queue) = sessions.get_mut(session) else {
            return;
        };
        let removed_head = queue.front().is_some_and(|entry| entry.gc_id == gc);
        let mut retained = VecDeque::new();
        while let Some(mut entry) = queue.pop_front() {
            if entry.gc_id == gc {
                if let Some(ready) = entry.ready.take() {
                    completions.push((ready, false));
                }
            } else {
                retained.push_back(entry);
            }
        }
        if retained.is_empty() {
            sessions.remove(session);
        } else {
            if removed_head {
                if let Some(ready) = Self::admit_entry(retained.front_mut().unwrap()) {
                    completions.push((ready, true));
                }
            }
            *sessions.get_mut(session).unwrap() = retained;
        }
        drop(sessions);
        for (ready, value) in completions {
            ready.resolve(value);
        }
    }
    pub fn cancel(&self, session: &str, gc: Option<&str>) -> Vec<String> {
        let mut completions = vec![];
        let mut sessions = self.sessions.lock().unwrap();
        let Some(queue) = sessions.get_mut(session) else {
            return vec![];
        };
        let targets = queue
            .iter()
            .filter(|entry| gc.map_or(true, |gc| gc == entry.gc_id))
            .map(|entry| entry.gc_id.clone())
            .collect();
        let mut retained = VecDeque::new();
        while let Some(mut entry) = queue.pop_front() {
            if gc.map_or(true, |gc| gc == entry.gc_id) && !entry.admitted {
                if let Some(ready) = entry.ready.take() {
                    completions.push(ready);
                }
            } else {
                retained.push_back(entry);
            }
        }
        if retained.is_empty() {
            sessions.remove(session);
        } else {
            *sessions.get_mut(session).unwrap() = retained;
        }
        drop(sessions);
        for ready in completions {
            ready.resolve(false);
        }
        targets
    }
    pub fn prior_gc_ids(&self, session: &str, gc: &str) -> Vec<String> {
        self.gc_ids_for_session(session)
            .into_iter()
            .filter(|id| id != gc)
            .collect()
    }
    pub fn gc_ids_for_session(&self, session: &str) -> Vec<String> {
        self.sessions
            .lock()
            .unwrap()
            .get(session)
            .map(|queue| queue.iter().map(|entry| entry.gc_id.clone()).collect())
            .unwrap_or_default()
    }
    pub fn queue_depth(&self, session: &str) -> usize {
        self.sessions
            .lock()
            .unwrap()
            .get(session)
            .map_or(0, VecDeque::len)
    }
    pub fn head_of(&self, session: &str) -> Option<String> {
        self.sessions
            .lock()
            .unwrap()
            .get(session)
            .and_then(|queue| queue.front())
            .map(|entry| entry.gc_id.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_admit_immediate_matches_fifo_admission() {
        let scheduler = GCScheduler::new();
        assert!(scheduler.try_admit_immediate("sess-1", "gc-1"));
        assert!(!scheduler.try_admit_immediate("sess-1", "gc-2"));
        assert!(scheduler.try_admit_immediate("sess-2", "gc-a"));
        scheduler.on_gc_finished("sess-1", "gc-1");
        assert!(scheduler.try_admit_immediate("sess-1", "gc-2"));
        scheduler.on_gc_finished("sess-1", "gc-2");
        scheduler.on_gc_finished("sess-2", "gc-a");
    }
    use std::future::Future;
    use std::task::{Context, Poll, Wake, Waker};
    struct Noop;
    impl Wake for Noop {
        fn wake(self: Arc<Self>) {}
    }
    fn context() -> Waker {
        Waker::from(Arc::new(Noop))
    }
    #[test]
    fn independent_sessions_run_while_same_session_waits_fifo() {
        let scheduler = GCScheduler::new();
        let waker = context();
        let mut context = Context::from_waker(&waker);
        let mut one = Box::pin(scheduler.admit("s", "one"));
        assert_eq!(one.as_mut().poll(&mut context), Poll::Ready(true));
        let mut other = Box::pin(scheduler.admit("other", "one"));
        assert_eq!(other.as_mut().poll(&mut context), Poll::Ready(true));
        let mut two = Box::pin(scheduler.admit("s", "two"));
        let mut three = Box::pin(scheduler.admit("s", "three"));
        assert!(two.as_mut().poll(&mut context).is_pending());
        assert!(three.as_mut().poll(&mut context).is_pending());
        assert_eq!(
            scheduler.gc_ids_for_session("s"),
            vec!["one", "two", "three"]
        );
        scheduler.on_gc_finished("s", "one");
        assert_eq!(two.as_mut().poll(&mut context), Poll::Ready(true));
        assert!(three.as_mut().poll(&mut context).is_pending());
        scheduler.on_gc_finished("s", "two");
        assert_eq!(three.as_mut().poll(&mut context), Poll::Ready(true));
    }
    #[test]
    fn cancellation_fences_queued_calls_without_removing_active_call() {
        let scheduler = GCScheduler::new();
        let waker = context();
        let mut context = Context::from_waker(&waker);
        let mut one = Box::pin(scheduler.admit("s", "one"));
        assert_eq!(one.as_mut().poll(&mut context), Poll::Ready(true));
        let mut two = Box::pin(scheduler.admit("s", "two"));
        assert!(two.as_mut().poll(&mut context).is_pending());
        assert_eq!(scheduler.cancel("s", None), vec!["one", "two"]);
        assert_eq!(two.as_mut().poll(&mut context), Poll::Ready(false));
        assert_eq!(scheduler.head_of("s").as_deref(), Some("one"));
        scheduler.on_gc_finished("s", "one");
        assert_eq!(scheduler.queue_depth("s"), 0);
    }
    #[test]
    fn dropped_waiter_is_removed_from_fifo() {
        let scheduler = GCScheduler::new();
        let waker = context();
        let mut context = Context::from_waker(&waker);
        let mut one = Box::pin(scheduler.admit("s", "one"));
        assert_eq!(one.as_mut().poll(&mut context), Poll::Ready(true));
        let mut waiting = Box::pin(scheduler.admit("s", "two"));
        assert!(waiting.as_mut().poll(&mut context).is_pending());
        drop(waiting);
        assert_eq!(scheduler.gc_ids_for_session("s"), vec!["one"]);
    }
}
