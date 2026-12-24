//! Native-only readiness runtime. Blocking native syscalls use the runtime
//! blocking lane, never its readiness workers. No Python callbacks.
//! Each cdylib owns its runtime; handles must not cross extension ABIs or fork.
use std::{future::Future, io};
use crate::promise::{promise, Promise};

struct Runtime { pid: u32, runtime: tokio::runtime::Runtime }
fn native_io_workers() -> usize {
    if let Ok(value) = std::env::var("OMNI_NATIVE_IO_WORKERS") {
        if let Ok(parsed) = value.trim().parse::<usize>() {
            if (1..=32).contains(&parsed) {
                return parsed;
            }
        }
    }
    std::thread::available_parallelism()
        .map(|count| count.get().clamp(4, 4))
        .unwrap_or(4)
}
fn runtime() -> io::Result<&'static Runtime> {
    static RUNTIME: crate::process::ProcessOnce<Result<Runtime, io::Error>> = crate::process::ProcessOnce::new();
    let runtime = RUNTIME.get_or_init(|| {
        descriptors::prepare_capacity()?;
        tokio::runtime::Builder::new_multi_thread().worker_threads(native_io_workers())
            .thread_name("bridge-io").enable_io().enable_time().build()
            .map(|runtime| Runtime { pid: crate::process::current_pid(), runtime })
    }).map_err(io::Error::other)?.as_ref().map_err(|e| io::Error::new(e.kind(), e.to_string()))?;
    if runtime.pid != crate::process::current_pid() {
        return Err(io::Error::other("native IO runtime inherited across fork"));
    }
    Ok(runtime)
}
/// A submitted IO operation owns its work independently of the observing Future.
/// Dropping the observer does not abort a possibly committed mutation.
/// The closure and output must be native-only; conversion runs in the bridge.
pub fn submit<F, T>(future: F) -> io::Result<Promise<T>>
where F: Future<Output=T> + Send + 'static, T: Send + 'static {
    let runtime = runtime()?;
    let (complete, result) = promise();
    runtime.runtime.spawn(async move { complete.resolve(future.await); });
    Ok(result)
}


/// Own a native blocking syscall until physical return, independently of its
/// observer. Uses this runtime's existing blocking lane; no Python/GIL or new
/// executor. Admission and retained-byte bounds belong to the resource caller.
pub fn submit_blocking<F, T>(operation: F) -> io::Result<Promise<T>>
where F: FnOnce() -> T + Send + 'static, T: Send + 'static {
    let runtime = runtime()?;
    let (complete, result) = promise();
    runtime.runtime.spawn_blocking(move || complete.resolve(operation()));
    Ok(result)
}


pub mod descriptors;
pub mod framed;
pub mod multiplex;
pub mod ordered;
pub mod batch;
pub mod retention;
pub mod timer;
pub mod unix;
pub mod tcp;
mod continuation;
pub use continuation::submit_continuation;

#[cfg(test)]
mod framed_tests;

/// Version-free readiness signal; callers register before inspecting owner state.
pub use tokio::sync::{Notify, Semaphore, OwnedSemaphorePermit};

/// Bound an observation lifetime without cancelling its underlying operation.
pub use tokio::time::timeout;

/// Construct a timer on the existing IO reactor, then return it to the caller's
/// executor. The enter guard never crosses an await; no timer task is spawned.
/// Dropping the Timeout drops only its inner Future. Already submitted IO retains
/// its original independent ownership, as with `submit` observers.
pub fn timeout_future<F:Future>(duration:std::time::Duration,future:F)->io::Result<tokio::time::Timeout<F>> {
    let runtime=runtime()?;
    let timeout={let _entered=runtime.runtime.enter();tokio::time::timeout(duration,future)};
    Ok(timeout)
}

/// Cancellable deadline future backed by the existing IO reactor timer wheel.
/// Spawns no detached task and creates no kernel `timerfd`; dropping the future
/// immediately removes the wheel registration. Handles arbitrarily large finite
/// durations by slicing within Tokio's timer horizon.
pub async fn deadline_future(duration: std::time::Duration) -> io::Result<()> {
    if duration.is_zero() {
        return Ok(());
    }
    let runtime = runtime()?;
    let Some(deadline) = std::time::Instant::now().checked_add(duration) else {
        std::future::pending::<()>().await;
        return Ok(());
    };
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Ok(());
        }
        let slice = remaining.min(std::time::Duration::from_secs(86400));
        let timer = {
            let _entered = runtime.runtime.enter();
            tokio::time::sleep(slice)
        };
        timer.await;
    }
}

#[cfg(test)]
mod timeout_future_tests {
    use super::*;
    use std::time::Duration;
    async fn exercise() {
        assert_eq!(timeout_future(Duration::from_secs(1),async {17}).unwrap().await.unwrap(),17);
        assert!(timeout_future(Duration::from_millis(1),std::future::pending::<()>()).unwrap().await.is_err());
        assert!(deadline_future(Duration::ZERO).await.is_ok());
        assert!(deadline_future(Duration::from_millis(2)).await.is_ok());
    }
    #[test]
    fn timeout_future_supports_plain_owned_and_io_executors() {
        std::thread::spawn(|| {
            assert!(tokio::runtime::Handle::try_current().is_err());
            let timer=timeout_future(Duration::from_secs(1),async {23}).unwrap();
            assert!(tokio::runtime::Handle::try_current().is_err(),"enter guard escaped construction");
            assert_eq!(crate::task::block_on(timer).unwrap(),23);
            crate::task::block_on(exercise());
        }).join().unwrap();
        crate::task::block_on(crate::task::submit_owned(exercise()).unwrap()).unwrap();
        crate::task::block_on(submit(exercise()).unwrap()).unwrap();
    }
    #[test]
    fn timeout_future_dropped_observer_preserves_submitted_io_completion() {
        let (release,wait)=tokio::sync::oneshot::channel::<()>();
        let (entered,started)=std::sync::mpsc::channel();
        let (finished,done)=std::sync::mpsc::channel();
        let original=submit(async move {entered.send(()).unwrap();wait.await.unwrap();finished.send(()).unwrap();29}).unwrap();
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut timeout=Box::pin(timeout_future(Duration::from_secs(30),original).unwrap());
        struct Wake;impl std::task::Wake for Wake {fn wake(self:std::sync::Arc<Self>) {}}
        let waker=std::task::Waker::from(std::sync::Arc::new(Wake));
        {let mut cx=std::task::Context::from_waker(&waker);assert!(timeout.as_mut().poll(&mut cx).is_pending());}
        drop(timeout);
        assert!(done.try_recv().is_err(),"observer drop cannot complete real IO");
        release.send(()).unwrap();done.recv_timeout(Duration::from_secs(2)).unwrap();
    }
    #[test]
    fn dropped_deadline_future_creates_no_descriptors_and_handles_max_duration() {
        crate::task::block_on(deadline_future(Duration::from_millis(1))).unwrap();
        #[cfg(target_os = "linux")]
        let timerfd_count = || {
            std::fs::read_dir("/proc/self/fd")
                .unwrap()
                .filter_map(|entry| entry.ok())
                .filter(|entry| {
                    std::fs::read_link(entry.path())
                        .ok()
                        .is_some_and(|target| target.to_string_lossy().contains("[timerfd]"))
                })
                .count()
        };
        #[cfg(target_os = "linux")]
        let before = timerfd_count();
        struct Wake;
        impl std::task::Wake for Wake {
            fn wake(self: std::sync::Arc<Self>) {}
        }
        let waker = std::task::Waker::from(std::sync::Arc::new(Wake));
        let mut cx = std::task::Context::from_waker(&waker);
        for duration in [Duration::from_secs(60), Duration::MAX] {
            for _ in 0..64 {
                let mut timer = Box::pin(deadline_future(duration));
                assert!(timer.as_mut().poll(&mut cx).is_pending());
                drop(timer);
            }
        }
        #[cfg(target_os = "linux")]
        assert!(
            timerfd_count() <= before + 2,
            "deadline_future created timerfds: before={before} after={}",
            timerfd_count()
        );
    }
}

/// Compatibility backoff for protocols that do not yet expose a readiness
/// notification. It suspends the caller and never sleeps a worker thread.
pub async fn sleep(duration:std::time::Duration)->io::Result<()> {
    submit(async move {
        // Relative deadlines must not be rounded to a timer-wheel tick.
        // Use the same IO reactor and owned task; no spin or blocking worker.
        #[cfg(target_os="linux")]
        if !duration.is_zero() && duration.as_secs() <= libc::time_t::MAX as u64 {
            return precise_sleep::wait(duration).await;
        }
        tokio::time::sleep(duration).await;
        Ok(())
    })?.await.ok_or_else(||io::Error::other("native timer runtime stopped"))?
}

/// Async state serialization; waiting never parks a business worker.
pub use tokio::sync::{Mutex as AsyncMutex, RwLock as AsyncRwLock};

/// Run a cancellable observation on the IO runtime. Dropping this Future
/// detaches its waiter; framed IO already submitted remains independently owned.
pub async fn observe<F>(future:F, duration:Option<std::time::Duration>)->io::Result<Option<F::Output>>
where F:Future+Send+'static, F::Output:Send+'static {
    struct Observer<T>(tokio::task::JoinHandle<T>);
    impl<T> Drop for Observer<T> {fn drop(&mut self) {self.0.abort();}}
    let mut observer=Observer(runtime()?.runtime.spawn(async move {
        match duration {Some(duration)=>timeout(duration,future).await.ok(),None=>Some(future.await)}
    }));
    (&mut observer.0).await.map_err(|error|io::Error::other(error.to_string()))
}

/// One state owner shared by synchronous compatibility APIs and native futures.
/// Async callers must use lock_async; lock is an explicit blocking boundary.
pub struct StateMutex<T>(AsyncMutex<T>);
impl<T> StateMutex<T> {
    pub fn new(value:T)->Self {Self(AsyncMutex::new(value))}
    pub fn get_mut(&mut self)->&mut T {self.0.get_mut()}
    pub fn try_lock(&self)->Option<tokio::sync::MutexGuard<'_,T>> {self.0.try_lock().ok()}
    pub fn lock(&self)->tokio::sync::MutexGuard<'_,T> {crate::task::block_on(self.0.lock())}
    pub async fn lock_async(&self)->tokio::sync::MutexGuard<'_,T> {self.0.lock().await}
}
impl<T:Default> Default for StateMutex<T> {fn default()->Self {Self::new(T::default())}}

#[cfg(test)]
mod observation_tests {
    use super::*;
    #[test]
    fn dropping_observer_releases_future_without_a_polling_worker() {
        use std::{sync::{Arc,mpsc},future::Future,task::{Context,Wake,Waker}};
        struct Noop;impl Wake for Noop {fn wake(self:Arc<Self>) {}}
        struct Dropped(mpsc::Sender<()>);impl Drop for Dropped {fn drop(&mut self) {let _=self.0.send(());}}
        let (started_tx,started)=mpsc::channel();let (drop_tx,dropped)=mpsc::channel();
        let mut future=Box::pin(observe(async move {
            let _guard=Dropped(drop_tx);started_tx.send(()).unwrap();
            std::future::pending::<()>().await;
        },None));
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        assert!(future.as_mut().poll(&mut cx).is_pending());
        started.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        drop(future);
        dropped.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    }
    #[test]
    fn zero_deadline_preserves_already_ready_completion() {
        assert_eq!(crate::task::block_on(observe(async {7},Some(std::time::Duration::ZERO))).unwrap(),Some(7));
        assert_eq!(crate::task::block_on(observe(std::future::pending::<()>(),Some(std::time::Duration::ZERO))).unwrap(),None);
    }
    #[test]
    fn owned_continuation_deadline_preserves_the_original_physical_receipt() {
        use std::time::Duration;
        // Generate lifecycle continuations run outside Tokio. Both constructing
        // the deadline and polling its waiter must enter the original IO runtime.
        let ready=crate::task::submit_owned(async {
            assert!(tokio::runtime::Handle::try_current().is_err());
            observe(async {7},Some(Duration::from_secs(60))).await.unwrap()
        }).unwrap();
        assert_eq!(crate::task::block_on(ready),Some(Some(7)));
        for physical in [Ok(42usize),Err("physical completion failed".to_owned())] {
            let (producer,pending)=crate::promise::promise();
            let receipt=receipt::Receipt::new(pending);
            let observing=receipt.clone();
            let timed_out=crate::task::submit_owned(async move {
                assert!(tokio::runtime::Handle::try_current().is_err());
                observe(async move {observing.observe(true).await},Some(Duration::ZERO)).await.unwrap()
            }).unwrap();
            assert!(crate::task::block_on(timed_out).unwrap().is_none());
            assert_eq!(crate::task::block_on(receipt.observe(false)).unwrap(),None,
                "an expired observer cannot certify physical completion");
            assert!(producer.resolve(physical.clone()));
            // The original owner can rejoin and retain the same successful or
            // failed physical receipt after its earlier observation timed out.
            for _ in 0..2 {
                let original=receipt.clone();
                let joined=crate::task::submit_owned(async move {original.observe(true).await.unwrap()}).unwrap();
                assert_eq!(crate::task::block_on(joined),Some(Some(physical.clone())));
            }
        }
    }
    #[test]
    fn sync_and_async_callers_share_one_state_lock() {
        let state=std::sync::Arc::new(StateMutex::new(0));
        let guard=state.lock();let other=state.clone();
        let future=submit(async move {*other.lock_async().await+=1;}).unwrap();
        assert!(!future.is_ready());drop(guard);
        future.blocking_wait().unwrap();assert_eq!(*state.lock(),1);
    }
}

pub mod receipt;

/// Register an owned descriptor with this runtime without exposing its owner.
#[cfg(unix)]
pub fn register_fd<T: std::os::fd::AsRawFd>(descriptor: T) -> io::Result<tokio::io::unix::AsyncFd<T>> {
    let _guard = runtime()?.runtime.enter();
    tokio::io::unix::AsyncFd::new(descriptor)
}


#[cfg(test)]
mod blocking_tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    #[test]
    fn blocking_syscall_retains_owned_work_after_observer_drop() {
        let (entered_tx,entered)=mpsc::channel();
        let (resume_tx,resume)=mpsc::channel();
        let (done_tx,done)=mpsc::channel();
        let pending=submit_blocking(move || {
            entered_tx.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(5)).unwrap();
            done_tx.send(()).unwrap();
            42
        }).unwrap();
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(!pending.is_ready());
        drop(pending);
        // Readiness work must progress while the syscall is parked.
        let progress=submit(async {7}).unwrap();
        assert_eq!(crate::task::block_on(progress),Some(7));
        assert!(done.try_recv().is_err());
        resume_tx.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn c32_blocking_syscalls_leave_readiness_workers_available() {
        use std::sync::{Arc,Mutex,Condvar};
        let gate=Arc::new((Mutex::new(false),Condvar::new()));
        let (entered_tx,entered)=mpsc::channel();
        let mut pending=Vec::new();
        for n in 0..32 {
            let gate=gate.clone();let entered_tx=entered_tx.clone();
            pending.push(submit_blocking(move || {
                entered_tx.send(()).unwrap();
                let (lock,changed)=&*gate;
                let (released,timeout)=changed.wait_timeout_while(lock.lock().unwrap(),Duration::from_secs(5),|v| !*v).unwrap();
                assert!(*released && !timeout.timed_out());
                n
            }).unwrap());
        }
        for _ in 0..32 {entered.recv_timeout(Duration::from_secs(2)).unwrap();}
        assert_eq!(crate::task::block_on(submit(async {42}).unwrap()),Some(42));
        *gate.0.lock().unwrap()=true;gate.1.notify_all();
        for (n,result) in pending.into_iter().enumerate() {
            assert_eq!(crate::task::block_on(result),Some(n));
        }
    }

    #[test]
    fn blocking_syscall_panic_closes_completion_without_success() {
        let pending=submit_blocking(|| -> usize {panic!("injected syscall adapter panic")}).unwrap();
        assert_eq!(crate::task::block_on(pending),None);
    }
}

#[cfg(target_os="linux")]
mod precise_sleep;

#[cfg(feature = "zmq")]
pub mod zmq;

pub mod correlated_rpc;

#[cfg(unix)]
pub mod scheduler_transport;
