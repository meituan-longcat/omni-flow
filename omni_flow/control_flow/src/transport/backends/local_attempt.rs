//! A DATA deadline observes a physical local reader without cancelling it.
use crate::support::worker::{WorkerPool, WorkerWait};
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

struct Flight {
    result: Mutex<Option<Result<()>>>,
    ready: Condvar,
    waiters: Mutex<Vec<WorkerWait>>,
    async_waiters: Mutex<Vec<crate::support::promise::Resolver<Result<()>>>>,
}
impl Flight {
    fn complete(&self, value: Result<()>) {
        let waiters = {
            let mut result = self.result.lock().unwrap();
            *result = Some(value.clone());
            std::mem::take(&mut *self.async_waiters.lock().unwrap())
        };
        self.ready.notify_all();
        let blocking = std::mem::take(&mut *self.waiters.lock().unwrap());
        for waiter in blocking {
            waiter.notify();
        }
        for waiter in waiters {
            waiter.resolve(value.clone());
        }
    }
    fn future(&self) -> crate::support::promise::Promise<Result<()>> {
        let (ready, future) = crate::support::promise::promise();
        let result = self.result.lock().unwrap();
        if let Some(completed) = result.as_ref() {
            let completed = completed.clone();
            drop(result);
            ready.resolve(completed);
        } else {
            self.async_waiters.lock().unwrap().push(ready);
        }
        future
    }
}
pub(crate) struct LocalAttempts {
    worker_count: usize,
    pool: Mutex<Option<Arc<WorkerPool>>>,
    flights: Arc<Mutex<HashMap<String, Arc<Flight>>>>,
}
impl LocalAttempts {
    pub(crate) fn new(workers: usize) -> Result<Self> {
        if workers == 0 {
            return Err(Error::Runtime("worker count must be positive".into()));
        }
        Ok(Self {
            worker_count: workers,
            pool: Mutex::new(None),
            flights: Arc::new(Mutex::new(HashMap::new())),
        })
    }
    fn blocking_pool(&self) -> Result<Arc<WorkerPool>> {
        let mut slot = self.pool.lock().unwrap();
        if slot.is_none() {
            *slot = Some(Arc::new(WorkerPool::new(
                self.worker_count,
                "local-ingress",
            )?));
        }
        Ok(slot.as_ref().unwrap().clone())
    }
    pub(crate) fn run(
        &self,
        key: String,
        timeout: Duration,
        operation: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> Result<()> {
        // Construct before admitting a physical flight, so startup failure
        // cannot strand followers. Async readers never need these workers.
        let pool = self.blocking_pool()?;
        let started = Instant::now();
        let flight = {
            let mut flights = self.flights.lock().unwrap();
            if flights.contains_key(&key) {
                return Err(Error::Protocol(
                    "local physical delivery already active".into(),
                ));
            } else {
                let flight = Arc::new(Flight {
                    result: Mutex::new(None),
                    ready: Condvar::new(),
                    waiters: Mutex::new(Vec::new()),
                    async_waiters: Default::default(),
                });
                flights.insert(key.clone(), flight.clone());
                flight
            }
        };
        {
            let active = flight.clone();
            let flights = self.flights.clone();
            let submitted_key = key.clone();
            let submitted = pool.submit(Box::new(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation))
                    .unwrap_or_else(|_| Err(Error::Runtime("local DATA handler panicked".into())));
                let waiters = std::mem::take(&mut *active.waiters.lock().unwrap());
                for waiter in waiters {
                    waiter.notify();
                }
                let removed = {
                    let mut flights = flights.lock().unwrap();
                    if flights
                        .get(&key)
                        .is_some_and(|flight| Arc::ptr_eq(flight, &active))
                    {
                        flights.remove(&key)
                    } else {
                        None
                    }
                };
                drop(removed);
                active.complete(result);
            }));
            if let Err(error) = submitted {
                let removed = {
                    let mut flights = self.flights.lock().unwrap();
                    if flights
                        .get(&submitted_key)
                        .is_some_and(|value| Arc::ptr_eq(value, &flight))
                    {
                        flights.remove(&submitted_key)
                    } else {
                        None
                    }
                };
                // Completion and dropping callbacks may reenter the registry.
                flight.complete(Err(error.clone()));
                drop(removed);
                return Err(error);
            }
        }
        if let Some(worker) = WorkerWait::current() {
            {
                let result = flight.result.lock().unwrap();
                if result.is_none() {
                    flight.waiters.lock().unwrap().push(worker.clone());
                }
            }
            let done = worker.wait_until(timeout.saturating_sub(started.elapsed()), || {
                flight.result.lock().unwrap().is_some()
            });
            return if done {
                flight.result.lock().unwrap().as_ref().unwrap().clone()
            } else {
                Err(Error::RpcTimeout(
                    "local DATA physical reader exceeded attempt timeout".into(),
                ))
            };
        }
        let mut result = flight.result.lock().unwrap();
        loop {
            if let Some(result) = result.as_ref() {
                return result.clone();
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Err(Error::RpcTimeout(
                    "local DATA physical reader exceeded attempt timeout".into(),
                ));
            }
            let (next, _) = flight
                .ready
                .wait_timeout(result, crate::support::deadline::wait_slice(remaining))
                .unwrap();
            result = next;
        }
    }
    pub(crate) async fn run_async(
        &self,
        key: String,
        timeout: Duration,
        operation: impl std::future::Future<Output = Result<()>> + Send + 'static,
    ) -> Result<()> {
        self.run_async_inner(key, timeout, operation, false).await
    }
    pub(crate) async fn run_async_eager(
        &self,
        key: String,
        timeout: Duration,
        operation: impl std::future::Future<Output = Result<()>> + Send + 'static,
    ) -> Result<()> {
        self.run_async_inner(key, timeout, operation, true).await
    }
    async fn run_async_inner(
        &self,
        key: String,
        timeout: Duration,
        operation: impl std::future::Future<Output = Result<()>> + Send + 'static,
        eager: bool,
    ) -> Result<()> {
        let started = Instant::now();
        let flight = {
            let mut flights = self.flights.lock().unwrap();
            if flights.contains_key(&key) {
                return Err(Error::Protocol(
                    "local physical delivery already active".into(),
                ));
            } else {
                let flight = Arc::new(Flight {
                    result: Mutex::new(None),
                    ready: Condvar::new(),
                    waiters: Default::default(),
                    async_waiters: Default::default(),
                });
                flights.insert(key.clone(), flight.clone());
                flight
            }
        };
        {
            let active = flight.clone();
            let flights = self.flights.clone();
            let owner = async move {
                let result =
                    crate::support::task::catch_result(operation, "local DATA handler panicked")
                        .await;
                let removed = {
                    let mut flights = flights.lock().unwrap();
                    if flights
                        .get(&key)
                        .is_some_and(|flight| Arc::ptr_eq(flight, &active))
                    {
                        flights.remove(&key)
                    } else {
                        None
                    }
                };
                drop(removed);
                active.complete(result);
            };
            if eager {
                crate::support::task::Task::spawn(owner);
            } else {
                crate::support::task::Task::spawn_background(owner);
            }
        }
        let mut physical = flight.future();
        if physical.is_ready() {
            return physical.await.unwrap_or_else(|| {
                Err(Error::Runtime("local DATA physical owner stopped".into()))
            });
        }
        let (ready, mut deadline) = crate::support::promise::promise();
        let _deadline = crate::support::deadline::schedule(
            timeout.saturating_sub(started.elapsed()),
            move || {
                ready.resolve(());
            },
        )?;
        std::future::poll_fn(|cx| {
            use std::{future::Future, pin::Pin, task::Poll};
            if let Poll::Ready(result) = Pin::new(&mut physical).poll(cx) {
                return Poll::Ready(result.unwrap_or_else(|| {
                    Err(Error::Runtime("local DATA physical owner stopped".into()))
                }));
            }
            if Pin::new(&mut deadline).poll(cx).is_ready() {
                return Poll::Ready(Err(Error::RpcTimeout(
                    "local DATA physical reader exceeded attempt timeout".into(),
                )));
            }
            Poll::Pending
        })
        .await
    }
    pub(crate) fn active_count(&self) -> usize {
        self.flights
            .lock()
            .unwrap()
            .values()
            .filter(|flight| flight.result.lock().unwrap().is_none())
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };
    #[test]
    fn async_readers_allocate_no_blocking_workers_and_sync_first_use_is_shared() {
        assert!(LocalAttempts::new(0).is_err());
        let attempts = Arc::new(LocalAttempts::new(2).unwrap());
        crate::support::task::block_on(attempts.run_async(
            "async-only".into(),
            Duration::from_secs(2),
            async { Ok(()) },
        ))
        .unwrap();
        assert!(attempts.pool.lock().unwrap().is_none());
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let threads: Vec<_> = (0..8)
            .map(|index| {
                let attempts = attempts.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    attempts
                        .run(
                            format!("first-sync-{index}"),
                            Duration::from_secs(2),
                            || {
                                assert!(std::thread::current()
                                    .name()
                                    .unwrap()
                                    .starts_with("control-flow-local-ingress-"));
                                Ok(())
                            },
                        )
                        .unwrap();
                    Arc::as_ptr(&attempts.blocking_pool().unwrap()) as usize
                })
            })
            .collect();
        let pools: std::collections::HashSet<_> = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect();
        assert_eq!(pools.len(), 1);
        assert_eq!(attempts.active_count(), 0);
    }

    #[test]
    fn timeout_retains_reader_and_rejects_concurrent_duplicate() {
        let attempts = LocalAttempts::new(2).unwrap();
        let (release, finish) = mpsc::channel();
        let (started, entered) = mpsc::channel();
        assert!(matches!(
            attempts.run("delivery".into(), Duration::from_millis(10), move || {
                started.send(()).unwrap();
                finish.recv().unwrap();
                Ok(())
            }),
            Err(Error::RpcTimeout(_))
        ));
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(attempts.active_count(), 1);
        assert!(matches!(
            attempts.run("delivery".into(), Duration::from_secs(1), || {
                panic!("active physical envelope must not be executed twice")
            }),
            Err(Error::Protocol(_))
        ));
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while attempts.active_count() != 0 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    }
    #[test]
    fn async_timeout_keeps_physical_owner_and_never_replays_completion() {
        let attempts = LocalAttempts::new(2).unwrap();
        let (release, physical) = crate::support::promise::promise();
        assert!(matches!(
            crate::support::task::block_on(attempts.run_async(
                "copy".into(),
                Duration::from_millis(10),
                async move {
                    physical.await;
                    Ok(())
                },
            )),
            Err(Error::RpcTimeout(_))
        ));
        assert!(matches!(
            crate::support::task::block_on(attempts.run_async(
                "copy".into(),
                Duration::from_secs(1),
                async { panic!("duplicate active envelope") },
            )),
            Err(Error::Protocol(_))
        ));
        release.resolve(());
        let deadline = Instant::now() + Duration::from_secs(2);
        while attempts.active_count() != 0 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let calls = Arc::new(AtomicUsize::new(0));
        for _ in 0..3 {
            let calls = calls.clone();
            crate::support::task::block_on(attempts.run_async(
                "copy".into(),
                Duration::from_secs(1),
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
            ))
            .unwrap();
        }
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert!(attempts.flights.lock().unwrap().is_empty());
    }
}
