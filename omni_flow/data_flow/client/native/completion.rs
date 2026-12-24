//! Bounded execution of existing completion handles, not a second ownership ledger.
//! A task owns its actual grant until its backend fence succeeds or quarantines.
use std::{sync::{Arc, OnceLock, mpsc::{self, SyncSender, TryRecvError}}, time::Duration};

/// One compute batch's actual stream frontier, shared by all borrowed inputs.
/// This receipt neither allocates MM resources nor changes their ownership.
#[pyo3::pyclass]
#[derive(Clone)]
pub(crate) struct NativeComputeCompletion {
    receipt:omni_native_runtime::io::receipt::Receipt<Result<(),Arc<omni_flow_data_flow_v2::DataFlowError>>>,
}
impl NativeComputeCompletion {
    pub(crate) async fn wait(&self)->pyo3::PyResult<()> {
        self.receipt.observe(true).await.map_err(|error|pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?
            .ok_or_else(||pyo3::exceptions::PyRuntimeError::new_err("compute receipt has no completion"))?
            .map_err(|error|crate::client::error_ref(&error))
    }
}
#[pyo3::pymethods]
impl NativeComputeCompletion {
    fn result_async(&self,py:pyo3::Python<'_>,event_loop:pyo3::Py<pyo3::PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
        let receipt=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {receipt.wait().await},|(),py|Ok(py.None()),|error:pyo3::PyErr|error,||Ok(()))
    }
}
#[pyo3::pyfunction]
#[pyo3(signature=(streams,sources=Vec::new()))]
pub(crate) fn record_compute_completion(py:pyo3::Python<'_>,streams:Vec<(u32,u64)>,sources:Vec<pyo3::Py<pyo3::PyAny>>)->pyo3::PyResult<NativeComputeCompletion> {
    use omni_native_runtime::bindings::python::PythonBoundary as _;
    use omni_flow_data_flow_v2::DataFlowError;
    let captured=py.without_gil(||streams.into_iter().map(|(ordinal,stream)|
        omni_flow_data_flow_v2::memory::record_compute_stream(ordinal,stream))
        .collect::<Vec<_>>());
    let (resolve,pending)=omni_native_runtime::promise::promise();
    let mut sources=CompletionSources {values:sources,completed:false};
    omni_native_runtime::task::Task::try_spawn_background(async move {
        let results=omni_native_runtime::task::collect_bounded(captured.into_iter().map(|capture|async move {capture?.await}),
            std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await;
        let errors=results.into_iter().filter_map(Result::err).map(|error|error.to_string()).collect::<Vec<_>>();
        sources.completed=errors.is_empty();
        drop(sources);
        resolve.resolve(if errors.is_empty(){Ok(())}else{Err(Arc::new(DataFlowError::Quarantined(errors.join("; "))))});
    }).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    Ok(NativeComputeCompletion {receipt:omni_native_runtime::io::receipt::Receipt::new(pending)})
}

// Ordinary CPU tensor conversions are not MM grants. Keep their framework
// storage through asynchronous DMA; the original native grant registry retains
// MM-backed views separately. Mirror TensorCopy's unknown-fence retention.
struct CompletionSources {values:Vec<pyo3::Py<pyo3::PyAny>>,completed:bool}
impl Drop for CompletionSources {
    fn drop(&mut self) {
        if !self.completed {std::mem::forget(std::mem::take(&mut self.values));}
    }
}

pub(crate) trait Completion: Send + Sync { fn poll_complete(&self) -> bool; }
#[derive(Default)]
pub(crate) struct Worker { sender: OnceLock<Result<SyncSender<Arc<dyn Completion>>, String>> }
impl Worker {
    pub fn submit(&self, task: Arc<dyn Completion>) -> Result<(), String> {
        let sender=self.sender.get_or_init(|| {
            let (sender, receiver)=mpsc::sync_channel::<Arc<dyn Completion>>(4096);
            std::thread::Builder::new().name("native-completion".into()).spawn(move || {
                let mut pending=Vec::new();
                let mut disconnected=false;
                loop {
                    if pending.is_empty() {
                        match receiver.recv() {Ok(task)=>pending.push(task),Err(_)=>return}
                    }
                    while pending.len()<4096 && !disconnected {
                        match receiver.try_recv() {
                            Ok(task)=>pending.push(task),
                            Err(TryRecvError::Empty)=>break,
                            Err(TryRecvError::Disconnected)=>disconnected=true,
                        }
                    }
                    pending.retain(|task|!task.poll_complete());
                    if disconnected && pending.is_empty() {return;}
                    if !pending.is_empty() {std::thread::sleep(Duration::from_micros(250));}
                }
            }).map_err(|error|format!("native completion worker creation: {error}"))?;
            Ok(sender)
        }).as_ref().map_err(Clone::clone)?;
        // Backpressure is bounded; no pending grant is discarded on saturation.
        sender.send(task).map_err(|_|"native completion worker stopped; grant remains owned".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    struct Fence {ready:Arc<AtomicBool>, polls:Arc<AtomicUsize>, dropped:Arc<AtomicBool>}
    impl Completion for Fence {
        fn poll_complete(&self)->bool {self.polls.fetch_add(1,Ordering::SeqCst);self.ready.load(Ordering::SeqCst)}
    }
    impl Drop for Fence {fn drop(&mut self) {self.dropped.store(true,Ordering::SeqCst);}}
    fn wait(predicate:impl Fn()->bool) {
        let started=std::time::Instant::now();
        while !predicate() {assert!(started.elapsed()<Duration::from_secs(3));std::thread::sleep(Duration::from_millis(1));}
    }
    #[test]
    fn pending_grant_outlives_client_and_python_handle_until_actual_fence() {
        let worker=Worker::default();
        let ready=Arc::new(AtomicBool::new(false));
        let polls=Arc::new(AtomicUsize::new(0));
        let dropped=Arc::new(AtomicBool::new(false));
        worker.submit(Arc::new(Fence {ready:ready.clone(),polls:polls.clone(),dropped:dropped.clone()})).unwrap();
        drop(worker);
        wait(||polls.load(Ordering::SeqCst)>2);
        assert!(!dropped.load(Ordering::SeqCst));
        ready.store(true,Ordering::SeqCst);
        wait(||dropped.load(Ordering::SeqCst));
    }
    #[test]
    fn pending_first_grant_does_not_starve_later_ready_grant() {
        let worker=Worker::default();
        let first=Arc::new(AtomicBool::new(false));
        let second_dropped=Arc::new(AtomicBool::new(false));
        worker.submit(Arc::new(Fence {ready:first.clone(),polls:Arc::default(),dropped:Arc::default()})).unwrap();
        worker.submit(Arc::new(Fence {ready:Arc::new(AtomicBool::new(true)),polls:Arc::default(),dropped:second_dropped.clone()})).unwrap();
        wait(||second_dropped.load(Ordering::SeqCst));
        first.store(true,Ordering::SeqCst);
    }
    #[test]
    fn saturation_applies_backpressure_without_discarding_grants() {
        let ready=Arc::new(AtomicBool::new(false));
        let submitted=Arc::new(AtomicUsize::new(0));
        let thread={let ready=ready.clone();let submitted=submitted.clone();std::thread::spawn(move || {
            let worker=Worker::default();
            for _ in 0..10000 {
                worker.submit(Arc::new(Fence {ready:ready.clone(),polls:Arc::default(),dropped:Arc::default()})).unwrap();
                submitted.fetch_add(1,Ordering::SeqCst);
            }
        })};
        wait(||submitted.load(Ordering::SeqCst)>=8192);
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(submitted.load(Ordering::SeqCst),8192);
        ready.store(true,Ordering::SeqCst);
        thread.join().unwrap();
        assert_eq!(submitted.load(Ordering::SeqCst),10000);
    }
}
