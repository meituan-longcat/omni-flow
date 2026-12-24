//! Immutable tokenizer/template, bounded-size batches, private Rayon pool.
//! No Python callbacks or process-global TOKENIZERS_PARALLELISM changes.
use omni_native_runtime::{promise::{promise, Resolver}};
use omni_native_runtime::bindings::{python::PythonBoundary as _};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

mod row_hash;
mod frozen_tokenizer;

struct Core {
    codec: omni_flow_compute_entry::tokenizer::RequestCodec,
    pool: Mutex<Option<Arc<rayon::ThreadPool>>>,
    threads: usize,
    max_batch_size: usize,
    active: AtomicUsize,
    maximum_active: AtomicUsize,
    batches: AtomicUsize,
    maximum_batch: AtomicUsize,
    completed: AtomicUsize,
    compute_cpu_ns: AtomicU64,
    compute_wall_ns: AtomicU64,
}

struct Job {
    input: String,
    completion: Completion,
    admission: Option<tokio::sync::OwnedSemaphorePermit>,
}

// Compute batching owns the work; shared promises own native completion.
// Only an explicitly supplied external Future needs a Python callback.
enum Completion {
    Native(Resolver<String>),
    External(Py<PyAny>),
}
#[derive(Default)]
struct Lifecycle {
    closed: bool,
    direct: usize,
    owner_done: bool,
}
type DrainState = Arc<(Mutex<Lifecycle>, Condvar)>;
struct DirectCall(DrainState);
impl Drop for DirectCall {
    fn drop(&mut self) {
        let mut state = self.0 .0.lock().unwrap();
        state.direct -= 1;
        self.0 .1.notify_all();
    }
}
#[pyclass]
struct BatchTokenizer {
    core: Arc<Core>,
    // One admission authority for both sync and async callers. A permit
    // follows each mailbox item and is released when the batcher receives it.
    capacity: Arc<tokio::sync::Semaphore>,
    sender: Mutex<Option<mpsc::Sender<Job>>>,
    owner: Mutex<Option<JoinHandle<()>>>,
    owner_thread: thread::ThreadId,
    drain: DrainState,
}

#[pymethods]
impl BatchTokenizer {
    #[new]
    #[pyo3(signature = (tokenizer_json, chat_template=None, threads=4, max_batch_size=32, capacity=64, max_wait_ms=1.0, chat_templates_json=None))]
    fn new(
        py: Python<'_>,
        tokenizer_json: String,
        chat_template: Option<String>,
        threads: usize,
        max_batch_size: usize,
        capacity: usize,
        max_wait_ms: f64,
        chat_templates_json: Option<String>,
    ) -> PyResult<Self> {
        if threads == 0
            || max_batch_size == 0
            || capacity == 0
            || capacity > tokio::sync::Semaphore::MAX_PERMITS
            || !max_wait_ms.is_finite()
            || !(0.0..=1000.0).contains(&max_wait_ms)
        {
            return Err(PyValueError::new_err(
                "threads and max_batch_size must be positive",
            ));
        }
        py.without_gil(move || {
            let codec = omni_flow_compute_entry::tokenizer::RequestCodec::new(
                &tokenizer_json, chat_template, chat_templates_json,
            ).map_err(PyValueError::new_err)?;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
                .thread_name(|n| format!("omni-tokenizer-{n}"))
                .build().map_err(|e| PyValueError::new_err(e.to_string()))?;
            let core = Arc::new(Core { codec,
                pool: Mutex::new(Some(Arc::new(pool))), threads, max_batch_size,
                active: AtomicUsize::new(0), maximum_active: AtomicUsize::new(0),
                batches: AtomicUsize::new(0), maximum_batch: AtomicUsize::new(0), completed: AtomicUsize::new(0),
                compute_cpu_ns: AtomicU64::new(0), compute_wall_ns: AtomicU64::new(0) });
            let (sender, receiver) = mpsc::channel::<Job>();
            let worker_core = core.clone();
            let drain = Arc::new((Mutex::new(Lifecycle::default()), Condvar::new()));
            let worker_drain = drain.clone();
            let owner = thread::Builder::new().name("omni-tokenizer-batcher".into())
                .spawn(move || {
                    while let Ok(mut first) = receiver.recv() {
                        first.admission.take();
                        let mut jobs = vec![first];
                        let deadline = Instant::now() + Duration::from_secs_f64(max_wait_ms / 1000.0);
                        while jobs.len() < worker_core.max_batch_size {
                            match receiver.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                                Ok(mut job) => { job.admission.take(); jobs.push(job); },
                                Err(_) => break,
                            }
                        }
                        worker_core.batches.fetch_add(1, Ordering::Relaxed);
                        worker_core.maximum_batch.fetch_max(jobs.len(), Ordering::Relaxed);
                        let pool = worker_core.pool.lock().unwrap().as_ref().unwrap().clone();
                        let compute_started = Instant::now();
                        // At most one bounded batch is outstanding. Compute
                        // workers never acquire the GIL or invoke callbacks;
                        // the owner publishes whichever members finish first.
                        let (finished_tx, finished_rx) = mpsc::sync_channel(worker_core.max_batch_size);
                        for job in jobs {
                            let core = worker_core.clone();
                            let finished = finished_tx.clone();
                            pool.spawn_fifo(move || {
                                let result = core.result_json(&job.input);
                                let _ = finished.send((job.completion, result, Instant::now()));
                            });
                        }
                        drop(finished_tx);
                        let mut compute_finished = compute_started;
                        while let Ok(first) = finished_rx.recv() {
                            // Coalesce already-ready completions without a
                            // timer or a slow-member completion barrier.
                            let ready = std::iter::once(first)
                                .chain(finished_rx.try_iter()).collect::<Vec<_>>();
                            let mut external = Vec::new();
                            for (completion, result, finished) in ready {
                                compute_finished = compute_finished.max(finished);
                                match completion {
                                    Completion::Native(ready) => { ready.resolve(result); }
                                    Completion::External(future) => external.push((future, result)),
                                }
                            }
                            if !external.is_empty() {
                            omni_native_runtime::bindings::python::with_python(|py| {
                            for (future, result) in external {
                                let future = future.bind(py);
                                if !future.call_method0("done").and_then(|x| x.extract::<bool>()).unwrap_or(true) {
                                    if let Err(e) = future.call_method1("set_result", (result,)) {
                                        e.write_unraisable(py, Some(future));
                                    }
                                }
                            }
                            });
                            }
                        }
                        worker_core.compute_wall_ns.fetch_add(compute_finished.duration_since(compute_started).as_nanos() as u64, Ordering::Relaxed);
                    }
                    worker_drain.0.lock().unwrap().owner_done = true;
                    worker_drain.1.notify_all();
                }).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let owner_thread = owner.thread().id();
            Ok(Self { core, capacity: Arc::new(tokio::sync::Semaphore::new(capacity)), sender: Mutex::new(Some(sender)), owner: Mutex::new(Some(owner)), owner_thread, drain })
        })
    }

    #[getter]
    fn threads(&self) -> usize {
        self.core.threads
    }

    /// One JSON input/output per member: errors never poison another member.
    /// All rendering and encoding runs outside the GIL on this private pool.
    fn process_batch(&self, py: Python<'_>, jobs: Vec<String>) -> PyResult<Vec<String>> {
        if jobs.len() > self.core.max_batch_size {
            return Err(PyValueError::new_err("batch exceeds max_batch_size"));
        }
        let _call = {
            let mut state = self.drain.0.lock().unwrap();
            if state.closed {
                return Err(PyValueError::new_err("tokenizer closed"));
            }
            state.direct += 1;
            DirectCall(self.drain.clone())
        };
        Ok(py.without_gil(|| {
            let started = Instant::now();
            let pool = self.core.pool.lock().unwrap().as_ref().unwrap().clone();
            let result = pool.install(|| {
                jobs.par_iter()
                    .map(|job| self.core.result_json(job))
                    .collect()
            });
            self.core
                .compute_wall_ns
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            result
        }))
    }
    fn submit(&self, py: Python<'_>, input: String, future: Py<PyAny>) -> PyResult<()> {
        if self.owner_thread == thread::current().id() {
            return Err(PyValueError::new_err(
                "cannot submit tokenizer work from its completion callback",
            ));
        }
        let sender = self
            .sender
            .lock()
            .unwrap()
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("tokenizer closed"))?
            .clone();
        // Backpressure waits outside the GIL and outside the lifecycle lock.
        py.without_gil(move || {
            let admission = omni_native_runtime::task::block_on(self.capacity.clone().acquire_owned()).unwrap();
            sender.send(Job { input, completion: Completion::External(future), admission: Some(admission) })
        })
            .map_err(|e| PyValueError::new_err(format!("tokenizer closed: {e}")))
    }

    /// Synchronous business-worker API: queue and wait entirely in Rust.
    /// It shares batching, backpressure and close/drain with explicit submit.
    fn submit_wait(&self, py: Python<'_>, input: String) -> PyResult<String> {
        if self.owner_thread == thread::current().id() {
            return Err(PyValueError::new_err(
                "cannot submit tokenizer work from its completion callback",
            ));
        }
        let sender = self.sender.lock().unwrap().as_ref()
            .ok_or_else(|| PyValueError::new_err("tokenizer closed"))?.clone();
        py.without_gil(move || {
            let (ready, pending) = promise();
            let admission = omni_native_runtime::task::block_on(self.capacity.clone().acquire_owned()).unwrap();
            sender.send(Job { input, completion: Completion::Native(ready), admission: Some(admission) })
                .map_err(|_| PyValueError::new_err("tokenizer closed"))?;
            // Do not retain a sender while waiting: close drains accepted work.
            drop(sender);
            pending.blocking_wait()
                .ok_or_else(|| PyValueError::new_err("tokenizer completion owner stopped"))
        })
    }

    /// Async admission and completion never occupy a Python business worker.
    /// The owned driver retains accepted work through observer cancellation.
    fn submit_async(&self, py: Python<'_>, input: String, event_loop: Py<PyAny>,
                    port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        if self.owner_thread == thread::current().id() {
            return Err(PyValueError::new_err(
                "cannot submit tokenizer work from its completion callback"));
        }
        let sender = self.sender.lock().unwrap().as_ref()
            .ok_or_else(|| PyValueError::new_err("tokenizer closed"))?.clone();
        let capacity = self.capacity.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py, event_loop, port,
            async move {
                let (ready, pending) = promise();
                let admission = capacity.acquire_owned().await.map_err(|_| "tokenizer closed")?;
                sender.send(Job { input, completion: Completion::Native(ready), admission: Some(admission) })
                    .map_err(|_| "tokenizer closed")?;
                drop(sender);
                pending.await.ok_or("tokenizer completion owner stopped")
            },
            |result, py| Ok(result.into_pyobject(py)?.unbind().into_any()),
            PyValueError::new_err, || Ok(()))
    }

    fn stats(&self) -> HashMap<String, usize> {
        HashMap::from([
            ("threads".into(), self.core.threads),
            (
                "compute_cpu_ns".into(),
                self.core.compute_cpu_ns.load(Ordering::Relaxed) as usize,
            ),
            (
                "compute_wall_ns".into(),
                self.core.compute_wall_ns.load(Ordering::Relaxed) as usize,
            ),
            ("active".into(), self.core.active.load(Ordering::SeqCst)),
            (
                "maximum_active".into(),
                self.core.maximum_active.load(Ordering::SeqCst),
            ),
            ("batches".into(), self.core.batches.load(Ordering::Relaxed)),
            (
                "maximum_batch".into(),
                self.core.maximum_batch.load(Ordering::Relaxed),
            ),
            (
                "completed".into(),
                self.core.completed.load(Ordering::Relaxed),
            ),
        ])
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.owner_thread == thread::current().id() {
            return Err(PyValueError::new_err(
                "cannot close tokenizer from its completion callback",
            ));
        }
        self.drain.0.lock().unwrap().closed = true;
        self.sender.lock().unwrap().take();
        let owner = self.owner.lock().unwrap().take();
        // Never hold a lifecycle mutex while releasing/reacquiring the GIL.
        py.without_gil(move || {
            if let Some(owner) = owner {
                let _ = owner.join();
            }
            let mut state = self.drain.0.lock().unwrap();
            while !state.owner_done || state.direct != 0 {
                state = self.drain.1.wait(state).unwrap();
            }
            drop(state);
            self.core.pool.lock().unwrap().take();
        });
        Ok(())
    }
}

impl Drop for BatchTokenizer {
    fn drop(&mut self) {
        // Disconnect only: joining under the GIL would deadlock completion.
        self.sender.get_mut().unwrap().take();
    }
}

impl Core {
    fn result_json(&self, job: &str) -> String {
        let cpu_started = thread_cpu_ns();
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.maximum_active.fetch_max(active, Ordering::SeqCst);
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.codec.process_json(job)
        })) {
            Ok(Ok(result)) => result.to_string(),
            Ok(Err(error)) => json!({"error": error}).to_string(),
            Err(_) => json!({"error": "native tokenizer panic"}).to_string(),
        };
        self.compute_cpu_ns.fetch_add(
            thread_cpu_ns().saturating_sub(cpu_started),
            Ordering::Relaxed,
        );
        self.active.fetch_sub(1, Ordering::SeqCst);
        self.completed.fetch_add(1, Ordering::Relaxed);
        result
    }

}

// Linux thread CPU clock: excludes scheduling waits and other Python threads.
fn thread_cpu_ns() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid writable timespec; CLOCK_THREAD_CPUTIME_ID is a Linux clock.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) } != 0 {
        return 0;
    }
    (time.tv_sec as u64) * 1_000_000_000 + time.tv_nsec as u64
}

#[pymodule]
fn omni_flow_preprocess_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    omni_native_runtime::bindings::future::register(module)?;
    omni_native_runtime::bindings::async_loop::register(module)?;
    module.add_class::<BatchTokenizer>()?;
    module.add_class::<frozen_tokenizer::FrozenTokenizer>()?;
    module.add_function(wrap_pyfunction!(row_hash::hash_rows_blake2b, module)?)?;
    Ok(())
}
