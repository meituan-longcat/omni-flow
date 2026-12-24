//! Existing fixed callback workers and cooperative waits.
//! Native IO uses owned futures; these workers isolate synchronous callbacks.
use crate::{Error, Result};
use std::{sync::{Arc, Condvar, Mutex}, thread};

type Job = Box<dyn FnOnce() + Send>;
struct QueuedJob {
    job: Job,
    dependencies: Vec<String>,
}
struct WorkerQueue {
    jobs: omni_native_runtime::fair_queue::FairQueue<QueuedJob>,
    closed: bool,
}
struct WorkerState {
    queue: Mutex<WorkerQueue>,
    ready: Condvar,
}
thread_local! {
    static CURRENT_WORKER:std::cell::RefCell<Option<Arc<WorkerState>>>=const{std::cell::RefCell::new(None)};
    static WORKER_DEPENDENCIES:std::cell::RefCell<Vec<String>>=const{std::cell::RefCell::new(Vec::new())};
    static COOPERATIVE_DEADLINE:std::cell::Cell<Option<std::time::Instant>>=const{std::cell::Cell::new(None)};
    static HELPER_STACK:std::cell::Cell<Option<(usize,usize)>>=const{std::cell::Cell::new(None)};
}
static HELPER_DEPTH_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HELPER_STACK_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) fn worker_helper_diagnostics() -> (usize, usize) {
    (
        HELPER_DEPTH_PEAK.load(std::sync::atomic::Ordering::Relaxed),
        HELPER_STACK_PEAK.load(std::sync::atomic::Ordering::Relaxed),
    )
}
#[allow(dead_code)]
pub(crate) struct WorkerDependency(String);
#[allow(dead_code)]
impl WorkerDependency {
    pub(crate) fn enter(key: String) -> Self {
        WORKER_DEPENDENCIES.with(|keys| keys.borrow_mut().push(key.clone()));
        Self(key)
    }
}
impl Drop for WorkerDependency {
    fn drop(&mut self) {
        WORKER_DEPENDENCIES.with(|keys| {
            let mut keys = keys.borrow_mut();
            if let Some(index) = keys.iter().rposition(|key| key == &self.0) {
                keys.remove(index);
            }
        });
    }
}
/// An SDK wait can yield this fixed worker to queued native control jobs.
/// The completion and submit notifications share this condition variable,
/// so helping neither polls nor creates a worker for each nested request.
#[derive(Clone)]
pub(crate) struct WorkerWait {
    state: Arc<WorkerState>,
}
impl WorkerWait {
    pub(crate) fn current() -> Option<Self> {
        CURRENT_WORKER.with(|state| state.borrow().clone().map(|state| Self { state }))
    }
    pub(crate) fn notify(&self) {
        let _queue = self.state.queue.lock().unwrap();
        self.state.ready.notify_all();
    }
    pub(crate) fn wait_until(
        &self,
        timeout: std::time::Duration,
        ready: impl Fn() -> bool,
    ) -> bool {
        struct Deadline(Option<std::time::Instant>);
        impl Drop for Deadline {
            fn drop(&mut self) {
                COOPERATIVE_DEADLINE.with(|slot| slot.set(self.0));
            }
        }
        let own = crate::support::deadline::after(timeout);
        let previous = COOPERATIVE_DEADLINE.with(|slot| slot.get());
        let deadline = match (previous, own) {
            (Some(parent), Some(own)) => Some(parent.min(own)),
            (parent, own) => parent.or(own),
        };
        COOPERATIVE_DEADLINE.with(|slot| slot.set(deadline));
        let _guard = Deadline(previous);
        loop {
            let mut queue = self.state.queue.lock().unwrap();
            if ready() {
                return true;
            }
            let remaining = deadline
                .map(|deadline| deadline.saturating_duration_since(std::time::Instant::now()));
            if remaining.is_some_and(|remaining| remaining.is_zero()) {
                return false;
            }
            let eligible = WORKER_DEPENDENCIES.with(|active| {
                let active=active.borrow();
                queue.jobs.pop_matching(|job|job.dependencies.iter().all(|key|!active.contains(key)))
            });
            if let Some(queued) = eligible {
                struct HelperStack(Option<(usize, usize)>);
                impl Drop for HelperStack {
                    fn drop(&mut self) {
                        HELPER_STACK.with(|slot| slot.set(self.0));
                    }
                }
                let marker = 0u8;
                let address = std::ptr::addr_of!(marker) as usize;
                let previous = HELPER_STACK.with(|slot| slot.get());
                let (base, depth) =
                    previous.map_or((address, 1), |(base, depth)| (base, depth + 1));
                HELPER_STACK.with(|slot| slot.set(Some((base, depth))));
                let _stack = HelperStack(previous);
                HELPER_DEPTH_PEAK.fetch_max(depth, std::sync::atomic::Ordering::Relaxed);
                HELPER_STACK_PEAK
                    .fetch_max(base.abs_diff(address), std::sync::atomic::Ordering::Relaxed);
                let job = queued.job;
                drop(queue);
                let inherited = COOPERATIVE_DEADLINE.with(|slot| slot.replace(None));
                let _job_deadline = Deadline(inherited);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            } else {
                if let Some(remaining) = remaining {
                    drop(
                        self.state
                            .ready
                            .wait_timeout(queue, crate::support::deadline::wait_slice(remaining))
                            .unwrap(),
                    );
                } else {
                    drop(self.state.ready.wait(queue).unwrap());
                }
            }
        }
    }
}
pub(crate) struct WorkerPool {
    state: Arc<WorkerState>,
    workers: Mutex<Vec<thread::JoinHandle<()>>>,
    lazy: Option<(usize, &'static str)>,
}
impl WorkerPool {
    pub(crate) fn new(count: usize, name: &str) -> Result<Self> {
        Self::with_spawn(count, name, |builder, job| builder.spawn(job))
    }
    /// Construct a lazily initialized pool that spawns zero OS threads until
    /// the first job is submitted. Validates `count > 0` up front.
    pub(crate) fn new_lazy(count: usize, name: &'static str) -> Result<Self> {
        if count == 0 {
            return Err(Error::Runtime("worker count must be positive".into()));
        }
        let state = Arc::new(WorkerState {
            queue: Mutex::new(WorkerQueue {
                jobs: Default::default(),
                closed: false,
            }),
            ready: Condvar::new(),
        });
        Ok(Self {
            state,
            workers: Mutex::new(vec![]),
            lazy: Some((count, name)),
        })
    }
    fn with_spawn(count: usize, name: &str,
        mut spawn: impl FnMut(thread::Builder, Job) -> std::io::Result<thread::JoinHandle<()>>,
    ) -> Result<Self> {
        if count == 0 {
            return Err(Error::Runtime("worker count must be positive".into()));
        }
        let state = Arc::new(WorkerState {
            queue: Mutex::new(WorkerQueue {
                jobs: Default::default(),
                closed: false,
            }),
            ready: Condvar::new(),
        });
        // Own shutdown before starting the first thread. Any subsequent
        // spawn error drops this owner, wakes and joins the earlier workers.
        let mut pool = Self {
            state: state.clone(),
            workers: Mutex::new(vec![]),
            lazy: None,
        };
        for index in 0..count {
            let state = state.clone();
            pool.workers.get_mut().unwrap().push(
                spawn(thread::Builder::new().name(format!("control-flow-{name}-{index}")),
                    Box::new(move || {
                        CURRENT_WORKER.with(|slot| slot.replace(Some(state.clone())));
                        loop {
                            let job = {
                                let mut queue = state.queue.lock().unwrap();
                                while queue.jobs.is_empty() && !queue.closed {
                                    queue = state.ready.wait(queue).unwrap();
                                }
                                queue.jobs.pop()
                            };
                            let Some(job) = job else {
                                break;
                            };
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job.job));
                        }
                        CURRENT_WORKER.with(|slot| slot.take());
                    }))
                    .map_err(|error| Error::Runtime(error.to_string()))?,
            );
        }
        Ok(pool)
    }
    fn ensure_started(&self) -> Result<()> {
        let Some((count, name)) = self.lazy else {
            return Ok(());
        };
        let mut workers = self.workers.lock().unwrap();
        if !workers.is_empty() {
            return Ok(());
        }
        for index in 0..count {
            let state = self.state.clone();
            match thread::Builder::new()
                .name(format!("control-flow-{name}-{index}"))
                .spawn(move || {
                    CURRENT_WORKER.with(|slot| slot.replace(Some(state.clone())));
                    loop {
                        let job = {
                            let mut queue = state.queue.lock().unwrap();
                            while queue.jobs.is_empty() && !queue.closed {
                                queue = state.ready.wait(queue).unwrap();
                            }
                            queue.jobs.pop()
                        };
                        let Some(job) = job else {
                            break;
                        };
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job.job));
                    }
                    CURRENT_WORKER.with(|slot| slot.take());
                }) {
                Ok(handle) => workers.push(handle),
                Err(error) => {
                    self.state.queue.lock().unwrap().closed = true;
                    self.state.ready.notify_all();
                    for handle in workers.drain(..) {
                        let _ = handle.join();
                    }
                    return Err(Error::Runtime(error.to_string()));
                }
            }
        }
        Ok(())
    }
    pub(crate) fn submit(&self, job: Job) -> Result<()> {
        self.submit_dependent(job, vec![])
    }
    pub(crate) fn submit_poll(&self,job:Job,resumed:bool)->Result<()> {
        self.ensure_started()?;
        let mut queue=self.state.queue.lock().unwrap();
        if queue.closed {return Err(Error::Runtime("control-flow worker pool closed".into()));}
        queue.jobs.push(QueuedJob {job,dependencies:vec![]},resumed);
        drop(queue);self.state.ready.notify_one();Ok(())
    }
    pub(crate) fn submit_dependent(&self, job: Job, dependencies: Vec<String>) -> Result<()> {
        self.ensure_started()?;
        let mut queue = self.state.queue.lock().unwrap();
        if queue.closed {
            return Err(Error::Runtime("control-flow worker pool closed".into()));
        }
        queue.jobs.push(QueuedJob { job, dependencies },false);
        drop(queue);
        self.state.ready.notify_one();
        Ok(())
    }
}
impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.state.queue.lock().unwrap().closed = true;
        self.state.ready.notify_all();
        for worker in self.workers.get_mut().unwrap().drain(..) {
            if worker.thread().id() != thread::current().id() {
                let _ = worker.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_startup_failure_joins_started_workers() {
        let (started, entered) = std::sync::mpsc::channel();
        let (stopped, exited) = std::sync::mpsc::channel();
        let mut attempts = 0;
        let result = WorkerPool::with_spawn(2, "startup-rollback", |builder, job| {
            attempts += 1;
            if attempts == 2 {
                entered.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
                return Err(std::io::Error::other("injected thread startup failure"));
            }
            let started = started.clone();
            let stopped = stopped.clone();
            builder.spawn(move || {
                started.send(()).unwrap();
                job();
                stopped.send(()).unwrap();
            })
        });
        assert!(result.is_err());
        exited.recv_timeout(std::time::Duration::from_millis(200))
            .expect("constructor error left a worker waiting forever");
    }
}
