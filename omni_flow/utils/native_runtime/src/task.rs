//! Drive a detached future from completion notifications, without polling workers.
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::task::{Context, Poll, Wake, Waker};

// Execution context only: this is not a request/resource/lifecycle registry.
// A depth guard, rather than a boolean, covers eager and nested/reentrant polls.
thread_local! { static EXECUTION_DEPTH: std::cell::Cell<usize> = const {std::cell::Cell::new(0)}; }
struct ExecutionDepth { prior:usize }

/// True when executing on a native continuation worker rather than an IO
/// reactor or caller thread.
pub fn in_native_execution() -> bool {
    EXECUTION_DEPTH.with(|depth| depth.get() != 0)
}
impl ExecutionDepth {
    fn enter()->Self {
        let prior=EXECUTION_DEPTH.with(|depth| {let prior=depth.get();depth.set(prior.checked_add(1).expect("native execution nesting overflow"));prior});
        Self {prior}
    }
}
impl Drop for ExecutionDepth {fn drop(&mut self) {EXECUTION_DEPTH.with(|depth|depth.set(self.prior));}}

/// Local proof that only this synchronous numerical host may block observing a
/// previously accepted native operation. The Future itself must be submitted to
/// the existing native execution domain, never polled by this host wait.
/// Every observation rechecks PID/thread/domain, so moving this value cannot
/// authorize another thread or a fork child.
pub struct ComputeHostToken {
    pid:u32,
    thread:std::thread::ThreadId,
}
pub fn checked_compute_host()->Result<ComputeHostToken,&'static str> {
    if EXECUTION_DEPTH.with(|depth|depth.get()!=0) {
        return Err("native continuation cannot block on compute IO completion");
    }
    #[cfg(feature="io")]
    if tokio::runtime::Handle::try_current().is_ok() {
        return Err("native IO runtime cannot block on compute IO completion");
    }
    Ok(ComputeHostToken {pid:std::process::id(),thread:std::thread::current().id()})
}
impl ComputeHostToken {
    /// The caller releases the GIL around this observation. It neither accepts
    /// MM IO nor supplies a synchronous MM fallback. Missing producer outcome
    /// remains explicit None and must become Unknown in the original domain.
    pub fn observe<T>(&self,pending:crate::promise::Promise<T>)->Result<Option<T>,&'static str> {
        if self.pid!=std::process::id() {return Err("compute host proof inherited across fork");}
        if self.thread!=std::thread::current().id() {return Err("compute host proof belongs to another thread");}
        let _current=checked_compute_host()?;
        Ok(pending.blocking_wait())
    }
}

/// Own a native future on the existing continuation workers. CPU metadata
/// phases must not monopolize IO readiness threads; actual IO still uses its
/// native asynchronous adapters. Admission/retained-byte limits belong to the
/// caller. Dropping the observer never interrupts accepted work or its fences.
pub fn submit_owned<F,T>(future:F)->Result<crate::promise::Promise<T>,&'static str>
where F:Future<Output=T>+Send+'static,T:Send+'static {
    let (complete,pending)=crate::promise::promise();
    Task::try_spawn_background(async move {complete.resolve(future.await);})?;
    Ok(pending)
}

/// Explicit business continuation: retain the caller's interface execution
/// capability. Framework IO/control tasks use submit_owned and must not inherit
/// a saturated business lane merely because their caller is business code.
pub fn submit_in_domain<F,T>(future:F)->Result<crate::promise::Promise<T>,&'static str>
where F:Future<Output=T>+Send+'static,T:Send+'static {
    let (complete,pending)=crate::promise::promise();
    Task::try_spawn_in_domain(async move {complete.resolve(future.await);})?;
    Ok(pending)
}

/// Framework metadata/serialization stays with the existing system workers.
pub fn submit_cpu<F,T>(operation:F)->Result<crate::promise::Promise<T>,&'static str>
where F:FnOnce()->T+Send+'static,T:Send+'static {
    submit_owned(async move {operation()})
}
/// Explicit business computation uses the configured interface workers. A
/// framework orchestration Future can await it without occupying those workers.
pub fn submit_business_cpu<F,T>(operation:F)->Result<crate::promise::Promise<T>,&'static str>
where F:FnOnce()->T+Send+'static,T:Send+'static {
    let (complete,pending)=crate::promise::promise();
    Task::try_spawn_business(async move {complete.resolve(operation());})?;
    Ok(pending)
}

pub fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// Drive bounded IO futures on the caller's executor, preserving input order.
/// All outcomes are retained: an error value must not cancel sibling resource
/// acquisitions. The owner must keep driving this future through physical drain.
/// Synchronous callers may use block_on with the GIL released; no worker per item.
pub async fn collect_bounded<I, F>(futures: I, limit: std::num::NonZeroUsize) -> Vec<F::Output>
where I: IntoIterator<Item = F>, F: Future {
    let mut source = futures.into_iter().enumerate();
    let mut active = Vec::new();
    let mut results = Vec::new();
    std::future::poll_fn(|cx| {
        loop {
            while active.len() < limit.get() {
                match source.next() {
                    Some((index, future)) => {
                        results.push(None);
                        active.push((index, Box::pin(future)));
                    }
                    None => break,
                }
            }
            if active.is_empty() { return Poll::Ready(()); }
            let mut progressed = false;
            let mut index = 0;
            while index < active.len() {
                if let Poll::Ready(value) = active[index].1.as_mut().poll(cx) {
                    let (position, _) = active.swap_remove(index);
                    results[position] = Some(value);
                    progressed = true;
                } else { index += 1; }
            }
            if !progressed { return Poll::Pending; }
        }
    }).await;
    results.into_iter().map(|value| value.expect("completed bounded future")).collect()
}

/// Hand off after a short eager policy phase before entering a callback which
/// may perform synchronous SDK work on the next scheduler poll.
pub async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}

/// Ready work submitted by an adapter. Implementations must keep native polling
/// separate from blocking language callbacks; ownership stays with the adapter.
pub trait ReadyWork: Send + Sync {
    fn run(self: Arc<Self>);
}

type TaskFuture = Pin<Box<dyn Future<Output = ()> + Send>>;
enum ReadyJob {
    Future(Arc<Task>),
    #[cfg(feature = "callbacks")]
    Observer(Arc<dyn ReadyWork>),
    #[cfg(feature = "callbacks")]
    CallbackCompletion(Box<dyn FnOnce() + Send>),
}
impl ReadyJob {
    fn poll(self) {
        let _execution=ExecutionDepth::enter();
        match self {
            Self::Future(task) => task.poll(),
            #[cfg(feature = "callbacks")]
            Self::CallbackCompletion(deliver) => {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(deliver));
            }
            #[cfg(feature = "callbacks")]
            Self::Observer(waiter) => {
                // Keep the panic isolation formerly supplied by the Task wrapper.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| waiter.run()));
            }
        }
    }
}
#[cfg(feature = "callbacks")]
pub fn enqueue_observer(waiter: Arc<dyn ReadyWork>) -> bool {
    let Ok(queue) = ready_queue() else { return false; };
    let mut state = queue.tasks.lock();
    if queue.closed.load(Ordering::Acquire) { return false; }
    state.push(ReadyJob::Observer(waiter));
    let should_wake = state.sleeping > 0;
    drop(state);
    if should_wake {
        queue.ready.notify_one();
    }
    true
}
#[derive(Default)]
struct ReadyState {
    jobs:crate::fair_queue::FairQueue<ReadyJob>,
    sleeping:usize,
}
impl ReadyState {
    fn is_empty(&self)->bool {self.jobs.is_empty()}
    fn push(&mut self,job:ReadyJob) {
        let resumed=matches!(&job,ReadyJob::Future(task) if task.started.load(Ordering::Acquire));
        self.jobs.push(job,resumed);
    }
    fn pop(&mut self)->Option<ReadyJob> {self.jobs.pop()}
}
// Keep the hot queue mutex first in its own aligned allocation region, away
// from Arc's reference counters and neighboring owners. Adding the idle
// condition variable without a stable layout regressed sustained polling in
// matched-layout measurements; 128-byte alignment preserves both workloads.
// This is an internal allocation layout, not a cross-extension ABI.
#[repr(C, align(128))]
struct ReadyQueue {
    tasks: parking_lot::Mutex<ReadyState>,
    ready: parking_lot::Condvar,
    // Drain observers must neither consume work notifications nor wake idle workers.
    idle: parking_lot::Condvar,
    active: AtomicUsize,
    drain_waiters: AtomicUsize,
    closed: AtomicBool,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
}
static QUEUE: crate::process::ProcessOnce<Arc<ReadyQueue>> = crate::process::ProcessOnce::new();
#[cfg(feature = "callbacks")]
static CALLBACK_COMPLETIONS: crate::process::ProcessOnce<Arc<ReadyQueue>> = crate::process::ProcessOnce::new();
const NATIVE_FUTURE_WORKERS: usize = crate::limits::NATIVE_FUTURE_WORKERS;
const MAX_DEFAULT_NATIVE_FUTURE_WORKERS: usize = crate::limits::MAX_DEFAULT_NATIVE_FUTURE_WORKERS;
#[cfg(feature = "callbacks")]
const CALLBACK_COMPLETION_WORKERS: usize = crate::limits::CALLBACK_COMPLETION_WORKERS;

fn native_future_workers() -> usize {
    if let Ok(value) = std::env::var("OMNI_NATIVE_FUTURE_WORKERS") {
        if let Ok(parsed) = value.trim().parse::<usize>() {
            if (1..=crate::limits::MAX_CONFIGURED_NATIVE_FUTURE_WORKERS).contains(&parsed) {
                return parsed;
            }
        }
    }
    std::thread::available_parallelism()
        .map(|count| count.get().clamp(NATIVE_FUTURE_WORKERS, MAX_DEFAULT_NATIVE_FUTURE_WORKERS))
        .unwrap_or(NATIVE_FUTURE_WORKERS)
}

fn create_queue(name: &str, worker_count: usize) -> Arc<ReadyQueue> {
    struct ActiveGuard<'a>(&'a ReadyQueue);
    impl Drop for ActiveGuard<'_> {
        fn drop(&mut self) {
            let remaining = self.0.active.fetch_sub(1, Ordering::AcqRel) - 1;
            if remaining == 0 && self.0.drain_waiters.load(Ordering::Acquire) > 0 {
                let state = self.0.tasks.lock();
                if self.0.active.load(Ordering::Acquire) == 0 && state.is_empty() {
                    self.0.idle.notify_all();
                }
            }
        }
    }
    let queue = Arc::new(ReadyQueue {
        tasks: parking_lot::Mutex::new(Default::default()), ready: parking_lot::Condvar::new(), idle: parking_lot::Condvar::new(),
        active: AtomicUsize::new(0), drain_waiters: AtomicUsize::new(0),
        closed: AtomicBool::new(false), workers: Mutex::new(Vec::new()),
    });
    for index in 0..worker_count {
        let owner = queue.clone();
        let worker = std::thread::Builder::new().name(format!("{name}-{index}"))
            .spawn(move || { let queue = owner; loop {
                let task = {
                    let mut tasks = queue.tasks.lock();
                    while tasks.is_empty() {
                        if queue.closed.load(Ordering::Acquire) { return; }
                        tasks.sleeping += 1;
                        queue.ready.wait(&mut tasks);
                        tasks.sleeping -= 1;
                    }
                    queue.active.fetch_add(1, Ordering::AcqRel);
                    tasks.pop().unwrap()
                };
                let _active_guard = ActiveGuard(&queue);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || task.poll()));
            }}).expect("native future worker creation failed");
        queue.workers.lock().unwrap().push(worker);
    }
    queue
}
fn ready_queue() -> Result<&'static Arc<ReadyQueue>, &'static str> {
    QUEUE.get_or_init(|| create_queue("bridge-future", native_future_workers()))
}
/// Compatibility observers may acquire GIL and run arbitrary Python callbacks.
/// They must never occupy a native future/IO worker or the business workers
/// whose synchronous callers can be awaiting these very results. Loop-bound
/// observers bypass this lazily created domain through CompletionPort.
#[cfg(feature = "callbacks")]
pub fn enqueue_completion(deliver: Box<dyn FnOnce() + Send>) -> bool {
    let Ok(queue) = CALLBACK_COMPLETIONS.get_or_init(||create_queue("bridge-python-completion", CALLBACK_COMPLETION_WORKERS)) else {return false;};
    let mut state = queue.tasks.lock();
    if queue.closed.load(Ordering::Acquire) {return false;}
    state.push(ReadyJob::CallbackCompletion(deliver));
    let should_wake = state.sleeping > 0;
    drop(state);
    if should_wake {
        queue.ready.notify_one();
    }
    true
}
fn drain_queue(queue: &ReadyQueue) {
    queue.drain_waiters.fetch_add(1, Ordering::AcqRel);
    let mut state = queue.tasks.lock();
    while queue.active.load(Ordering::Acquire) != 0 || !state.is_empty() {
        queue.idle.wait(&mut state);
    }
    drop(state);
    queue.drain_waiters.fetch_sub(1, Ordering::AcqRel);
}
fn idle(queue: &ReadyQueue) -> bool {
    let state = queue.tasks.lock();
    queue.active.load(Ordering::Acquire) == 0 && state.is_empty()
}
/// Join accepted callbacks as well as native polls. A Python callback may
/// reenter native work, so a single pass over the two domains is insufficient.
/// Admission remains open until application-owned operations have drained.
pub fn drain() {
    loop {
        if let Some(queue) = QUEUE.get() {drain_queue(queue);}
        #[cfg(feature = "callbacks")]
        if let Some(queue) = CALLBACK_COMPLETIONS.get() {drain_queue(queue);}
        let native_idle = QUEUE.get().is_none_or(|queue|idle(queue));
        #[cfg(feature = "callbacks")]
        let python_idle = CALLBACK_COMPLETIONS.get().is_none_or(|queue|idle(queue));
        #[cfg(not(feature = "callbacks"))]
        let python_idle = true;
        if native_idle && python_idle {return;}
    }
}
fn stop_queue(queue: &ReadyQueue) {
    {
        let _state = queue.tasks.lock();
        queue.closed.store(true, Ordering::Release);
        queue.ready.notify_all();
    }
    let workers = std::mem::take(&mut *queue.workers.lock().unwrap());
    for worker in workers {
        if worker.thread().id() != std::thread::current().id() {let _ = worker.join();}
    }
}
/// Process teardown only; fork children never inspect inherited owners.
pub fn shutdown() {
    // Closing an unused domain must also prevent later lazy initialization.
    // OnceLock waits for any in-progress original constructor; no new owner or
    // executor is introduced. Callers release GIL before reaching this path.
    let closed=||Arc::new(ReadyQueue {
        tasks:parking_lot::Mutex::new(Default::default()),ready:parking_lot::Condvar::new(),idle:parking_lot::Condvar::new(),
        active:AtomicUsize::new(0),drain_waiters:AtomicUsize::new(0),
        closed:AtomicBool::new(true),workers:Mutex::new(Vec::new()),
    });
    let _=QUEUE.get_or_init(closed);
    #[cfg(feature="callbacks")]
    let _=CALLBACK_COMPLETIONS.get_or_init(closed);
    drain();
    if let Some(queue) = QUEUE.get() {stop_queue(queue);}
    #[cfg(feature = "callbacks")]
    if let Some(queue) = CALLBACK_COMPLETIONS.get() {stop_queue(queue);}
}

pub struct Task {
    domain: Option<crate::execution_domain::ExecutionDomain>,
    pid: u32,
    future: Mutex<Option<TaskFuture>>,
    polling: AtomicBool,
    // Set only when the Future body is actually polled, including eager polls.
    started: AtomicBool,
    notified: AtomicBool,
    queued: AtomicBool,
}
impl Task {
    fn new(future: impl Future<Output = ()> + Send + 'static) -> Arc<Self> {
        Self::with_domain(future,None)
    }
    fn with_domain(future: impl Future<Output = ()> + Send + 'static,
        domain:Option<crate::execution_domain::ExecutionDomain>)->Arc<Self> {
        Arc::new(Self {
            domain,
            pid: crate::process::current_pid(),
            future: Mutex::new(Some(Box::pin(future))),
            polling: AtomicBool::new(false),
            started: AtomicBool::new(false),
            notified: AtomicBool::new(false),
            queued: AtomicBool::new(false),
        })
    }
    pub fn spawn(future: impl Future<Output = ()> + Send + 'static) {
        let Ok(queue) = ready_queue() else { return; };
        if queue.closed.load(Ordering::Acquire) { return; }
        // Keep eager startup for SDK hooks. Nested eager starts are trampolined.
        thread_local! { static STARTS: std::cell::RefCell<Option<std::collections::VecDeque<Arc<Task>>>> = const { std::cell::RefCell::new(None) }; }
        let task = Self::new(future);
        let outer = STARTS.with(|starts| {
            let mut starts = starts.borrow_mut();
            if let Some(queue) = starts.as_mut() {
                queue.push_back(task.clone());
                false
            } else {
                *starts = Some(std::collections::VecDeque::from([task]));
                true
            }
        });
        if outer {
            loop {
                let task = STARTS.with(|starts| starts.borrow_mut().as_mut().unwrap().pop_front());
                match task {
                    Some(task) => task.poll(),
                    None => {
                        STARTS.with(|starts| {
                            starts.borrow_mut().take();
                        });
                        break;
                    }
                }
            }
        }
    }
    pub fn spawn_background(future: impl Future<Output = ()> + Send + 'static) {
        Self::new(future).enqueue();
    }
    /// Submit an owned continuation with explicit shutdown rejection. The
    /// caller retains its existing lifecycle ledger and reports admission
    /// failure there; no worker handoff is needed just to enqueue a Future.
    pub fn try_spawn_background(future: impl Future<Output = ()> + Send + 'static) -> Result<(), &'static str> {
        Self::try_spawn_task(Self::new(future))
    }
    /// Eagerly poll an explicitly nonblocking native future while preserving
    /// shutdown rejection semantics matching `try_spawn_background`.
    pub fn try_spawn(future: impl Future<Output = ()> + Send + 'static) -> Result<(), &'static str> {
        let queue = ready_queue()?;
        if queue.closed.load(Ordering::Acquire) {
            return Err("native future runtime is shut down");
        }
        Self::spawn(future);
        Ok(())
    }
    /// Only explicitly bound business work inherits the current interface.
    pub fn try_spawn_in_domain(future:impl Future<Output=()>+Send+'static)->Result<(),&'static str> {
        Self::try_spawn_task(Self::with_domain(future,crate::execution_domain::ExecutionDomain::current()))
    }
    /// User/model Futures are isolated even when their framework caller is
    /// explicitly nonblocking; their own polls may perform computation.
    pub fn try_spawn_business(future:impl Future<Output=()>+Send+'static)->Result<(),&'static str> {
        let domain=crate::execution_domain::ExecutionDomain::current().map(|d|d.with_nonblocking_poll(false));
        Self::try_spawn_task(Self::with_domain(future,domain))
    }
    fn try_spawn_task(task:Arc<Self>)->Result<(),&'static str> {
        if let Some(domain)=task.domain.as_ref().filter(|d|d.polls_on_worker()) {
            task.notified.store(true,Ordering::Release);
            task.queued.store(true,Ordering::Release);
            let owned=task.clone();
            return domain.submit(Box::new(move || owned.poll()),false).map_err(|_| "business execution domain stopped");
        }
        let queue = ready_queue()?;
        Self::submit_to(task, queue)
    }
    fn submit_to(task: Arc<Self>, queue: &ReadyQueue) -> Result<(), &'static str> {
        let mut state = queue.tasks.lock();
        if queue.closed.load(Ordering::Acquire) {
            return Err("native future runtime closed");
        }
        task.notified.store(true, Ordering::Release);
        task.queued.store(true, Ordering::Release);
        state.push(ReadyJob::Future(task));
        let should_wake = state.sleeping > 0;
        drop(state);
        if should_wake {
            queue.ready.notify_one();
        }
        Ok(())
    }
    fn enqueue(self: &Arc<Self>) {
        if self.pid != crate::process::current_pid() { return; }
        if let Some(domain)=self.domain.as_ref().filter(|d|d.polls_on_worker()) {
            self.notified.store(true,Ordering::Release);
            if !self.queued.swap(true,Ordering::AcqRel) {
                let task=self.clone();
                if domain.submit(Box::new(move || task.poll()),self.started.load(Ordering::Acquire)).is_err() {
                    self.queued.store(false,Ordering::Release);
                    let future=self.future.lock().unwrap().take();
                    drop(future);
                }
            }
            return;
        }
        let Ok(queue) = ready_queue() else { return; };
        self.notified.store(true, Ordering::Release);
        if !self.queued.swap(true, Ordering::AcqRel) {
            let mut tasks = queue.tasks.lock();
            if queue.closed.load(Ordering::Acquire) {
                self.queued.store(false, Ordering::Release);
                return;
            }
            tasks.push(ReadyJob::Future(self.clone()));
            let should_wake = tasks.sleeping > 0;
            drop(tasks);
            if should_wake {
                queue.ready.notify_one();
            }
        }
    }
    fn poll(self: &Arc<Self>) {
        if self.pid != crate::process::current_pid() { return; }
        let _domain=crate::execution_domain::ExecutionDomain::enter(self.domain.clone());
        let _execution=ExecutionDepth::enter();
        self.queued.store(false, Ordering::Release);
        if self.polling.swap(true, Ordering::AcqRel) {
            return;
        }
        self.notified.store(false, Ordering::Release);
        let future = self.future.lock().unwrap().take();
        if let Some(mut future) = future {
            // Publish before invoking user code: a wake during this first poll
            // must already be classified as continuation work. The existing
            // queued/polling/notified protocol still owns enqueue deduplication.
            self.started.store(true, Ordering::Release);
            let waker = Waker::from(self.clone());
            let mut context = Context::from_waker(&waker);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                future.as_mut().poll(&mut context)
            }));
            if matches!(result, Ok(Poll::Pending)) {
                *self.future.lock().unwrap() = Some(future);
            }
        }
        self.polling.store(false, Ordering::Release);
        if self.notified.load(Ordering::Acquire) {
            self.enqueue();
        }
    }
}
impl Wake for Task {
    fn wake(self: Arc<Self>) {
        self.enqueue();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.enqueue();
    }
}

#[cfg(test)]
mod tests {
    /// Queue isolation only: identical occupied business slots, comparing the
    /// original shared executor with an explicitly bound business dispatcher.
    /// This is not model throughput or end-to-end latency.
    #[test]
    #[ignore = "manual queue responsiveness diagnostic; run without other load"]
    fn business_isolation_responsiveness() {
        use crate::execution_domain::{ExecutionDomain, Job};
        use std::sync::{mpsc, Arc, Mutex};
        use std::time::{Duration, Instant};
        for round in 0..4 {
            for isolated in if round % 2 == 0 { [false, true] } else { [true, false] } {
                super::drain();
                let (send, recv) = mpsc::channel::<Job>();
                let recv = Arc::new(Mutex::new(recv));
                let workers: Vec<_> = (0..super::NATIVE_FUTURE_WORKERS).map(|_| {
                    let recv = recv.clone();
                    std::thread::spawn(move || loop {
                        let job = recv.lock().unwrap().recv();
                        match job { Ok(job) => job(), Err(_) => break }
                    })
                }).collect();
                let domain = ExecutionDomain::new(move |job| send.send(job).map_err(|_| "closed".into()));
                let (entered, ready) = mpsc::channel();
                let mut release = Vec::new();
                let mut pending = Vec::new();
                for _ in 0..super::NATIVE_FUTURE_WORKERS {
                    let (signal, wait) = mpsc::channel();
                    release.push(signal);
                    let entered = entered.clone();
                    let _scope = ExecutionDomain::enter(isolated.then(|| domain.clone()));
                    pending.push(super::submit_business_cpu(move || {
                        entered.send(()).unwrap();
                        wait.recv_timeout(Duration::from_secs(5)).unwrap();
                    }).unwrap());
                }
                for _ in 0..super::NATIVE_FUTURE_WORKERS {
                    ready.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                let timer = std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(50));
                    for signal in release { signal.send(()).unwrap(); }
                });
                let start = Instant::now();
                super::submit_owned(async {}).unwrap().blocking_wait().unwrap();
                let elapsed = start.elapsed();
                timer.join().unwrap();
                for task in pending { task.blocking_wait().unwrap(); }
                drop(domain);
                for worker in workers { worker.join().unwrap(); }
                eprintln!("BUSINESS_ISOLATION round={round} isolated={isolated} system_resume_us={:.3}", elapsed.as_secs_f64()*1e6);
            }
        }
    }

    /// Diagnostic workload using the production queue and owned promises.
    /// Run alone: CPU admission and resumed IO must both make progress.
    #[test]
    #[ignore]
    fn mixed_cpu_and_resumed_io_diagnostic() {
        use std::sync::{mpsc, Arc, Condvar, Mutex};
        use std::time::{Duration, Instant};
        for count in [1usize, 128] {
            for round in 0..5 {
                super::drain();
                let (completed, done) = mpsc::channel();
                let mut releases = Vec::new();
                for _ in 0..count {
                    let (release, gate) = crate::promise::promise();
                    releases.push(release);
                    let completed = completed.clone();
                    super::Task::spawn(async move {
                        let start: Instant = gate.await.unwrap();
                        completed.send(start.elapsed().as_secs_f64() * 1000.0).unwrap();
                    });
                }
                let gate = Arc::new((Mutex::new(false), Condvar::new()));
                let (entered, entered_rx) = mpsc::channel();
                for _ in 0..super::NATIVE_FUTURE_WORKERS {
                    let gate = gate.clone();
                    let entered = entered.clone();
                    drop(super::submit_cpu(move || {
                        let (lock, cv) = &*gate;
                        let mut released = lock.lock().unwrap();
                        entered.send(()).unwrap();
                        while !*released { released = cv.wait(released).unwrap(); }
                    }).unwrap());
                }
                for _ in 0..super::NATIVE_FUTURE_WORKERS { entered_rx.recv_timeout(Duration::from_secs(5)).unwrap(); }
                let (cpu_done, cpu_rx) = mpsc::channel();
                let start = Instant::now();
                for _ in 0..count {
                    let cpu_done = cpu_done.clone();
                    drop(super::submit_cpu(move || {
                        let began = Instant::now();
                        let mut value = 1u64;
                        while began.elapsed() < Duration::from_millis(1) {
                            value = std::hint::black_box(value.wrapping_mul(6364136223846793005).wrapping_add(1));
                        }
                        std::hint::black_box(value);
                        cpu_done.send(start.elapsed().as_secs_f64() * 1000.0).unwrap();
                    }).unwrap());
                }
                for release in releases { release.resolve(Instant::now()); }
                { let (lock, cv) = &*gate; *lock.lock().unwrap() = true; cv.notify_all(); }
                let mut io_ms: Vec<_> = (0..count).map(|_| done.recv_timeout(Duration::from_secs(5)).unwrap()).collect();
                let cpu_ms: Vec<_> = (0..count).map(|_| cpu_rx.recv_timeout(Duration::from_secs(5)).unwrap()).collect();
                super::drain();
                io_ms.sort_by(f64::total_cmp);
                println!("mixed_queue count={count} round={round} io_mean_ms={:.6} io_p95_ms={:.6} cpu_last_ms={:.6}",
                    io_ms.iter().sum::<f64>() / count as f64, io_ms[(count * 95).div_ceil(100) - 1],
                    cpu_ms.into_iter().fold(0.0, f64::max));
            }
        }
    }
    #[test]
    fn owned_future_survives_observer_drop_and_resumes_on_native_workers() {
        let (release,gate)=crate::promise::promise();
        let (entered,started)=std::sync::mpsc::channel();
        let (finished,done)=std::sync::mpsc::channel();
        let pending=super::submit_owned(async move {
            assert!(std::thread::current().name().unwrap_or("").starts_with("bridge-future-"));
            entered.send(()).unwrap();
            assert_eq!(gate.await,Some(7));
            assert!(std::thread::current().name().unwrap_or("").starts_with("bridge-future-"));
            finished.send(()).unwrap();
        }).unwrap();
        started.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        drop(pending);
        assert!(done.try_recv().is_err());
        release.resolve(7);
        done.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    }
    #[test]
    fn owned_future_panic_closes_observation_without_success() {
        let pending=super::submit_owned(async {panic!("injected native future panic");}).unwrap();
        assert_eq!(super::block_on(pending),None);
    }
    #[test]
    #[cfg(feature="io")]
    fn owned_cpu_work_does_not_occupy_readiness_or_end_on_observer_drop() {
        let (entered,started)=std::sync::mpsc::channel();
        let (release,gate)=std::sync::mpsc::channel();
        let (finished,done)=std::sync::mpsc::channel();
        let pending=super::submit_cpu(move || {
            assert!(!std::thread::current().name().unwrap_or("").starts_with("bridge-io"));
            entered.send(()).unwrap();gate.recv().unwrap();finished.send(()).unwrap();
        }).unwrap();
        started.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        drop(pending);
        assert!(done.try_recv().is_err());
        assert_eq!(super::block_on(crate::io::submit(async {17}).unwrap()),Some(17));
        release.send(()).unwrap();
        done.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    }
    use super::*;
    fn queued_test_task(resumed: bool) -> Arc<Task> {
        let task = Task::new(std::future::pending());
        if resumed { task.poll(); }
        task
    }
    fn assert_task(job: ReadyJob, expected: &Arc<Task>) {
        match job {
            ReadyJob::Future(actual) => assert!(Arc::ptr_eq(&actual, expected)),
            #[cfg(feature = "callbacks")]
            _ => panic!("expected a future job"),
        }
    }
    #[test]
    fn ready_lanes_preserve_fifo_and_bound_both_sides_of_contention() {
        let mut state = ReadyState::default();
        let ordinary: Vec<_> = (0..3).map(|_| queued_test_task(false)).collect();
        let resumed: Vec<_> = (0..10).map(|_| queued_test_task(true)).collect();
        // Interleave insertion; each lane must retain its own FIFO order.
        for index in 0..10 {
            state.push(ReadyJob::Future(resumed[index].clone()));
            if index < ordinary.len() { state.push(ReadyJob::Future(ordinary[index].clone())); }
        }
        for index in 0..4 { assert_task(state.pop().unwrap(), &resumed[index]); }
        assert_task(state.pop().unwrap(), &ordinary[0]);
        for index in 4..8 { assert_task(state.pop().unwrap(), &resumed[index]); }
        assert_task(state.pop().unwrap(), &ordinary[1]);
        for index in 8..10 { assert_task(state.pop().unwrap(), &resumed[index]); }
        assert_task(state.pop().unwrap(), &ordinary[2]);
        assert!(state.is_empty());
        assert!(state.pop().is_none());
    }
    #[test]
    fn ready_lanes_account_for_resumed_only_work_and_new_arrivals() {
        let mut state = ReadyState::default();
        for _ in 0..8 {
            let task = queued_test_task(true);
            state.push(ReadyJob::Future(task.clone()));
            assert!(!state.is_empty(), "resumed work must prevent drain/idle");
            assert_task(state.pop().unwrap(), &task);
        }
        let ordinary = queued_test_task(false);
        let resumed = queued_test_task(true);
        state.push(ReadyJob::Future(resumed.clone()));
        state.push(ReadyJob::Future(ordinary.clone()));
        assert_task(state.pop().unwrap(), &ordinary);
        assert_task(state.pop().unwrap(), &resumed);
        // Conversely, an ordinary backlog cannot delay the next continuation.
        for _ in 0..8 { state.push(ReadyJob::Future(queued_test_task(false))); }
        let resumed = queued_test_task(true);
        state.push(ReadyJob::Future(resumed.clone()));
        assert_task(state.pop().unwrap(), &resumed);
        while state.pop().is_some() {}
        assert!(state.is_empty());
    }
    #[test]
    fn only_an_actual_poll_promotes_a_future_including_direct_eager_poll() {
        let task = queued_test_task(false);
        let mut state = ReadyState::default();
        state.push(ReadyJob::Future(task.clone()));
        assert_eq!(state.jobs.lane_lengths(), (1,0));
        assert_task(state.pop().unwrap(), &task);
        task.poll(); // Same direct poll used by the eager trampoline.
        state.push(ReadyJob::Future(task.clone()));
        assert_eq!(state.jobs.lane_lengths(), (0,1));
        assert_task(state.pop().unwrap(), &task);
    }
    #[test]
    fn repeated_self_wakes_preserve_one_future_body_and_completion() {
        let (finished, done) = std::sync::mpsc::channel();
        let mut polls = 0;
        Task::spawn(std::future::poll_fn(move |cx| {
            polls += 1;
            if polls <= 128 {
                for _ in 0..8 { cx.waker().wake_by_ref(); }
                Poll::Pending
            } else {
                assert_eq!(polls, 129);
                finished.send(()).unwrap();
                Poll::Ready(())
            }
        }));
        done.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert!(matches!(done.recv_timeout(std::time::Duration::from_millis(10)),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)));
    }
    #[test]
    fn drain_waiters_do_not_consume_work_notifications_and_all_finish() {
        use std::sync::mpsc;
        use std::time::Duration;
        let queue=create_queue("test-native-idle", 4);
        let (entered,entry)=mpsc::channel();let (release,hold)=mpsc::channel();
        Task::submit_to(Task::new(async move {entered.send(()).unwrap();hold.recv().unwrap();}),&queue).unwrap();
        entry.recv_timeout(Duration::from_secs(3)).unwrap();
        let (finished,done)=mpsc::channel();let mut drains=vec![];
        for _ in 0..16 {
            let queue=queue.clone();let finished=finished.clone();
            drains.push(std::thread::spawn(move || {drain_queue(&queue);finished.send(()).unwrap();}));
        }
        assert!(done.recv_timeout(Duration::from_millis(10)).is_err(),"drain returned before physical poll completed");
        let (worked,work)=mpsc::channel();
        Task::submit_to(Task::new(async move {worked.send(()).unwrap();}),&queue).unwrap();
        work.recv_timeout(Duration::from_secs(3)).expect("drainers must not consume ready notifications");
        let (resumed_done, resumed_work) = mpsc::channel();
        let mut first = true;
        let resumed = Task::new(std::future::poll_fn(move |_| {
            if first { first = false; Poll::Pending }
            else { resumed_done.send(()).unwrap(); Poll::Ready(()) }
        }));
        resumed.poll();
        Task::submit_to(resumed, &queue).unwrap();
        resumed_work.recv_timeout(Duration::from_secs(3)).expect("resumed lane must notify ready workers");
        release.send(()).unwrap();
        for _ in 0..16 {done.recv_timeout(Duration::from_secs(3)).unwrap();}
        for drain in drains {drain.join().unwrap();}
        stop_queue(&queue);
    }

    #[test]
    fn native_submission_reports_shutdown_and_never_polls_rejected_work() {
        let queue = ReadyQueue {
            tasks: parking_lot::Mutex::new(Default::default()), ready: parking_lot::Condvar::new(), idle: parking_lot::Condvar::new(),
            active: AtomicUsize::new(0), drain_waiters: AtomicUsize::new(0),
            closed: AtomicBool::new(false), workers: Mutex::new(Vec::new()),
        };
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        Task::submit_to(Task::new(async move { flag.store(true, Ordering::Release); }), &queue).unwrap();
        assert!(!ran.load(Ordering::Acquire));
        let job = queue.tasks.lock().pop().unwrap();
        job.poll();
        assert!(ran.load(Ordering::Acquire));
        queue.closed.store(true, Ordering::Release);
        let (sender, receiver) = std::sync::mpsc::channel::<()>();
        let rejected = Task::new(async move { sender.send(()).unwrap(); });
        assert!(Task::submit_to(rejected, &queue).is_err());
        assert!(matches!(receiver.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected)));
        assert!(queue.tasks.lock().is_empty());
    }
    #[test]
    fn eager_nested_starts_use_a_trampoline() {
        struct Start {
            depth: usize,
            done: std::sync::mpsc::Sender<()>,
        }
        impl Future for Start {
            type Output = ();
            fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
                if self.depth == 0 {
                    self.done.send(()).unwrap();
                } else {
                    Task::spawn(Start {
                        depth: self.depth - 1,
                        done: self.done.clone(),
                    });
                }
                Poll::Ready(())
            }
        }
        let (done, wait) = std::sync::mpsc::channel();
        Task::spawn(Start { depth: 10000, done });
        wait.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
    }
    #[test]
    fn wake_fanout_resumes_all_future_owners_without_recursive_polls() {
        let mut release = Vec::new();
        let (done, wait) = std::sync::mpsc::channel();
        for _ in 0..512 {
            let (ready, future) = crate::promise::promise();
            release.push(ready);
            let done = done.clone();
            Task::spawn_background(async move {
                future.await;
                done.send(()).unwrap();
            });
        }
        for ready in release {
            ready.resolve(());
        }
        for _ in 0..512 {
            wait.recv_timeout(std::time::Duration::from_secs(2))
                .unwrap();
        }
    }
}

/// Ordered results from bounded native asynchronous operations. Each accepted
/// worker owns its queue through completion; dropping an observer never drops
/// already admitted operations. Domain failures remain values chosen by F.
pub async fn map_bounded<T,R,F,Fut>(items:Vec<T>,limit:usize,operation:F)->Result<Vec<R>,&'static str>
where T:Send+'static,R:Send+'static,F:Fn(T)->Fut+Send+Sync+'static,
      Fut:Future<Output=R>+Send+'static {
    if limit==0 {return Err("native fanout limit must be positive");}
    let count=items.len();let workers=count.min(limit);
    let queue=Arc::new(Mutex::new(items.into_iter().enumerate()));let operation=Arc::new(operation);
    let mut waiters=Vec::with_capacity(workers);
    for _ in 0..workers {
        let queue=queue.clone();let operation=operation.clone();
        let (ready,future)=crate::promise::promise();waiters.push(future);
        Task::spawn_background(async move {
            let mut results=Vec::new();
            loop {
                let next=queue.lock().unwrap().next();
                let Some((index,item))=next else {break;};
                results.push((index,operation(item).await));
            }
            ready.resolve(results);
        });
    }
    let mut results=Vec::with_capacity(count);let mut failed=false;
    // Join every accepted worker even when one panicked, before returning error.
    for waiter in waiters {match waiter.await {Some(values)=>results.extend(values),None=>failed=true}}
    if failed {return Err("native fanout worker stopped before completion");}
    results.sort_unstable_by_key(|(index,_)|*index);
    Ok(results.into_iter().map(|(_,value)|value).collect())
}

#[cfg(test)]
mod fanout_tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};
    const DEADLINE: Duration = Duration::from_secs(3);
    struct Noop;
    impl Wake for Noop { fn wake(self: Arc<Self>) {} }

    #[test]
    fn fanout_bounds_inflight_and_returns_input_order() {
        let (entered, calls) = mpsc::channel();
        let (finished, result) = mpsc::channel();
        Task::spawn_background(async move {
            let values = map_bounded((0..8).collect(), 2, move |item| {
                let (ready, done) = crate::promise::promise();
                entered.send((item, ready)).unwrap();
                async move { done.await.unwrap(); item }
            }).await;
            finished.send(values).unwrap();
        });
        for _ in 0..4 {
            let first = calls.recv_timeout(DEADLINE).unwrap();
            let second = calls.recv_timeout(DEADLINE).unwrap();
            assert!(calls.try_recv().is_err(), "fanout exceeded its bound");
            second.1.resolve(());
            first.1.resolve(());
        }
        assert_eq!(result.recv_timeout(DEADLINE).unwrap().unwrap(), (0..8).collect::<Vec<_>>());
        assert!(block_on(map_bounded(vec![1], 0, |value| async move {value})).is_err());
    }

    #[test]
    fn dropping_fanout_observer_keeps_all_accepted_work_owned() {
        let (entered, calls) = mpsc::channel();
        let (finished, completions) = mpsc::channel();
        let mut observer = Box::pin(map_bounded((0..8).collect(), 2, move |item| {
            let (ready, done) = crate::promise::promise();
            entered.send(ready).unwrap();
            let finished = finished.clone();
            async move { done.await.unwrap(); finished.send(item).unwrap(); }
        }));
        let waker = Waker::from(Arc::new(Noop));
        assert!(observer.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
        drop(observer);
        for _ in 0..4 {
            let first = calls.recv_timeout(DEADLINE).unwrap();
            let second = calls.recv_timeout(DEADLINE).unwrap();
            second.resolve(()); first.resolve(());
        }
        let mut done: Vec<_> = (0..8).map(|_| completions.recv_timeout(DEADLINE).unwrap()).collect();
        done.sort_unstable();
        assert_eq!(done, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn fanout_panic_joins_other_physical_operations_before_reporting_failure() {
        let (entered, calls) = mpsc::channel();
        let (finished, result) = mpsc::channel();
        Task::spawn_background(async move {
            let value = map_bounded(vec![0, 1], 2, move |item| {
                let (ready, done) = crate::promise::promise();
                entered.send((item, ready)).unwrap();
                async move {
                    done.await.unwrap();
                    assert_ne!(item, 0, "injected fanout failure");
                }
            }).await;
            finished.send(value).unwrap();
        });
        let mut pending = vec![calls.recv_timeout(DEADLINE).unwrap(), calls.recv_timeout(DEADLINE).unwrap()];
        pending.sort_by_key(|(item, _)| *item);
        let second = pending.pop().unwrap().1;
        pending.pop().unwrap().1.resolve(());
        assert!(result.try_recv().is_err());
        second.resolve(());
        assert!(result.recv_timeout(DEADLINE).unwrap().is_err());
    }
}

/// Catch a panic at any poll so the domain owner can publish failure and run
/// physical cleanup. This wrapper never detaches or retries its future.
pub async fn catch_unwind<F:std::future::Future>(future:F)->Result<F::Output,()> {
    let mut future=std::pin::pin!(future);
    std::future::poll_fn(|cx| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(||future.as_mut().poll(cx)))
            .map(|poll|poll.map(Ok)).unwrap_or(std::task::Poll::Ready(Err(())))
    }).await
}


#[cfg(test)]
mod bounded_tests {
    use super::*;
    use std::{cell::Cell, num::NonZeroUsize};
    #[test]
    fn bounded_collect_preserves_order_and_drains_error_siblings() {
        let active=Cell::new(0usize);let peak=Cell::new(0usize);let completed=Cell::new(0usize);
        let tasks=(0..17).map(|index| {
            let active=&active;let peak=&peak;let completed=&completed;
            async move {
                active.set(active.get()+1);peak.set(peak.get().max(active.get()));
                for _ in 0..(1+index%3) {yield_once().await;}
                active.set(active.get()-1);completed.set(completed.get()+1);
                if index==3 {Err(index)} else {Ok(index)}
            }
        });
        let results=block_on(collect_bounded(tasks,NonZeroUsize::new(4).unwrap()));
        assert_eq!(completed.get(),17);assert_eq!(active.get(),0);assert_eq!(peak.get(),4);
        assert_eq!(results,(0..17).map(|i|if i==3 {Err(i)} else {Ok(i)}).collect::<Vec<_>>());
    }
    #[test]
    fn bounded_collect_empty_and_serial() {
        let empty=std::iter::empty::<std::future::Ready<usize>>();
        assert!(block_on(collect_bounded(empty,NonZeroUsize::new(4).unwrap())).is_empty());
        assert_eq!(block_on(collect_bounded((0..4).map(std::future::ready),NonZeroUsize::new(1).unwrap())),vec![0,1,2,3]);
    }
}

#[cfg(test)]
mod compute_host_tests {
    use super::*;
    #[test]
    fn ordinary_host_observes_existing_owned_future_without_running_its_body() {
        let host=checked_compute_host().unwrap();
        let caller=std::thread::current().id();
        let pending=submit_owned(async move {(std::thread::current().id()!=caller,checked_compute_host().is_err())}).unwrap();
        assert_eq!(host.observe(pending).unwrap(),Some((true,true)));
    }
    #[test]
    fn eager_nested_poll_and_unwind_restore_execution_context() {
        assert!(checked_compute_host().is_ok());
        Task::spawn(async {
            assert!(checked_compute_host().is_err());
            Task::spawn(async {assert!(checked_compute_host().is_err());});
            panic!("intentional eager poll failure");
        });
        assert!(checked_compute_host().is_ok());
    }
    #[cfg(feature="callbacks")]
    #[test]
    fn completion_callback_cannot_block_and_restores_on_unwind() {
        ReadyJob::CallbackCompletion(Box::new(|| {
            assert!(checked_compute_host().is_err());
            panic!("intentional callback failure");
        })).poll();
        assert!(checked_compute_host().is_ok());
    }
    #[cfg(feature="io")]
    #[test]
    fn entered_io_runtime_cannot_observe_as_a_compute_host() {
        let runtime=tokio::runtime::Builder::new_current_thread().build().unwrap();
        let _entered=runtime.enter();
        assert!(checked_compute_host().is_err());
    }
    #[test]
    fn panicking_worker_job_releases_active_count_and_never_deadlocks_drain() {
        let queue = create_queue("panic-drain-test", 1);
        {
            let mut state = queue.tasks.lock();
            state.push(ReadyJob::Future(Task::new(async {
                panic!("intentional worker future panic");
            })));
            queue.ready.notify_one();
        }
        drain_queue(&queue);
        assert_eq!(queue.active.load(Ordering::Acquire), 0);
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        {
            let mut state = queue.tasks.lock();
            state.push(ReadyJob::Future(Task::new(async move {
                flag.store(true, Ordering::Release);
            })));
            queue.ready.notify_one();
        }
        drain_queue(&queue);
        assert!(ran.load(Ordering::Acquire), "worker thread must survive job panic");
        stop_queue(&queue);
    }
}
