use omni_flow_diffusion_v2::batch_lifecycle::Batches;
use omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed;
use omni_native_runtime::bindings::future::{
    bound_cancellable_owned_future_to_python_with_priority, NativeCompletionPort,
    OwnerCancelPriority,
};
use parking_lot::Mutex;
use pyo3::prelude::*;
use std::sync::Arc;
use omni_native_runtime::{io::receipt::Receipt, bindings::business_abi::Executor};
type CloseOutcome=Arc<PyResult<()>>;
#[derive(Default)]
struct CloseState {pending:Option<Receipt<CloseOutcome>>,closed:bool}

#[pyclass(name = "NativeComputeBatches", frozen)]
pub struct Owner {
    state: Mutex<Batches>,
    close: Arc<Mutex<CloseState>>,
}
#[pymethods]
impl Owner {
    #[new]
    fn new() -> Self {
        Self {
            state: Mutex::new(Batches::default()),
            close: Arc::default(),
        }
    }
    pub(crate) fn begin(&self, id: String, generations: Vec<String>) -> PyResult<u64> {
        self.state
            .lock()
            .begin(id, generations)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
    #[pyo3(signature=(id,ticket,primary=None))]
    pub(crate) fn complete(
        &self,
        py: Python<'_>,
        id: &str,
        ticket: u64,
        primary: Option<Py<pyo3::exceptions::PyBaseException>>,
    ) -> PyResult<()> {
        let primary = primary.map(|value| PyErr::from_value(value.into_bound(py).into_any()));
        let outcome =
            match crate::endpoint_completion::numerical_error_unconfirmed(py, primary.as_ref()) {
                Ok(false) => Ok(()),
            Ok(true) => Err(primary
                .as_ref()
                .map(|error| omni_native_runtime::bindings::python::error_diagnostic(py, error, &[]))
                .unwrap_or_else(|| "physical completion unknown".into())),
                Err(error) => Err(format!(
                    "physical completion classification failed: {error}"
                )),
            };
        let resolver = {
            let mut state = self.state.lock();
            if outcome.is_ok() {
                state.complete(id, ticket)
            } else {
                state.quarantine(id, ticket)
            }
        }.map_err(pyo3::exceptions::PyValueError::new_err)?;
        // Notification must not execute while holding the membership lock.
        resolver.resolve(outcome);
        Ok(())
    }
    pub(crate) fn is_aborted(&self, generation: &str) -> bool {
        self.state.lock().is_aborted(generation)
    }
    #[getter]
    fn active(&self) -> Vec<String> {
        self.state.lock().active()
    }
    #[getter]
    fn aborted(&self) -> Vec<String> {
        self.state.lock().aborted()
    }
    #[getter]
    fn closed(&self)->bool {self.close.lock().closed}
    fn reopen(&self)->PyResult<()> {
        let mut close=self.close.lock();
        if close.pending.is_some() {return Err(pyo3::exceptions::PyValueError::new_err("compute unload is pending"));}
        self.state.lock().reopen().map_err(pyo3::exceptions::PyValueError::new_err)?;
        close.closed=false;Ok(())
    }
    fn close_compute_async(&self,py:Python<'_>,executor:&Bound<'_,PyAny>,
        callback:Py<PyAny>,args:Py<pyo3::types::PyTuple>,event_loop:Py<PyAny>,port:&NativeCompletionPort)
        ->PyResult<Py<PyAny>> {
        let executor=Executor::import(executor)?;
        self.close_with(py,event_loop,port,async move {
            executor.call(move|py| {
                let result=callback.call1(py,args)?;
                if !result.is_none(py) {
                    if py.import("inspect")?.call_method1("iscoroutine",(result.bind(py),))?.is_truthy()? {
                        result.call_method0(py,"close")?;
                    }
                    return Err(pyo3::exceptions::PyTypeError::new_err("synchronous compute unload must return None; async unload requires its callback boundary"));
                }
                Ok(())
            }).await.unwrap_or_else(||Err(pyo3::exceptions::PyRuntimeError::new_err("compute unload completion was lost")))
        })
    }
    fn close_callback_async(&self,py:Python<'_>,
        dispatcher:&omni_native_runtime::bindings::dispatch::NativeDispatchPort,
        callback:Py<PyAny>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let sender=dispatcher.sender()?;
        let context=py.import("contextvars")?.call_method0("copy_context")?.unbind();
        self.close_with(py,event_loop,port,async move {
            let pending=sender.call_async(move|py|omni_native_runtime::bindings::work_group::invoke_async_in_context(py,&context,callback),|_,result|result.map(|_|()))
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            pending.result.await.unwrap_or_else(||Err(pyo3::exceptions::PyRuntimeError::new_err("async unload completion was lost")))
        })
    }
    fn abort_async(
        &self,
        py: Python<'_>,
        generation: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let (first, receipts) = self.state.lock().abort(&generation);
        bound_cancellable_owned_future_to_python_with_priority(
            py,
            event_loop,
            port,
            async move {
                let mut failures = Vec::new();
                for receipt in receipts {
                    match receipt.observe(true).await {
                        Ok(Some(Ok(()))) => {}
                        Ok(Some(Err(error))) => failures.push(error),
                        Ok(None) => failures.push("batch physical completion is unavailable".into()),
                        Err(error) => failures.push(error.to_string()),
                    }
                }
                if !failures.is_empty() {return Err(failures.join("; "));}
                Ok::<bool, String>(first)
            },
            |value, py| Ok(value.into_pyobject(py)?.to_owned().into_any().unbind()),
            NativeRpcUnconfirmed::new_err,|| Ok(()),Arc::new(|| {}),OwnerCancelPriority::FailureFirst,
        )
    }
}
impl Owner {
    fn close_with<F>(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,body:F)->PyResult<Py<PyAny>>
    where F:std::future::Future<Output=PyResult<()>>+Send+'static {
        let receipt={
            let mut close=self.close.lock();
            self.state.lock().seal_idle().map_err(pyo3::exceptions::PyValueError::new_err)?;
            if close.closed {
                let (ready,pending)=omni_native_runtime::promise::promise();
                ready.resolve(Arc::new(Ok(())));Receipt::new(pending)
            } else if let Some(pending)=&close.pending {pending.clone()}
            else {
                let state=self.close.clone();
                let pending=omni_native_runtime::task::submit_owned(async move {
                    let result=body.await;
                    {let mut state=state.lock();state.closed=result.is_ok();state.pending=None;}
                    Arc::new(result)
                }).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                let receipt=Receipt::new(pending);close.pending=Some(receipt.clone());receipt
            }
        };
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,
            async move {receipt.observe(true).await.map_err(|e|pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
                .ok_or_else(||pyo3::exceptions::PyRuntimeError::new_err("compute unload receipt was lost"))},
            |outcome,py|match outcome.as_ref() {Ok(())=>Ok(py.None()),Err(error)=>Err(error.clone_ref(py))},
            |error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Owner>()?;
    module.add_class::<BatchRows>()
}

/// Logical row membership only. Collective completion remains the executor's
/// physical IO boundary; marking a row inactive never shortens that boundary.
#[pyclass(name = "NativeBatchRows", frozen)]
struct BatchRows {
    generations: Vec<String>,
    signature: Vec<String>,
    state: Mutex<RowState>,
}
struct RowState {
    active: Vec<bool>,
    collective: bool,
}
#[pymethods]
impl BatchRows {
    #[new]
    fn new(rows: Vec<(String, bool)>, signature: Vec<String>) -> Self {
        let (generations, active) = rows.into_iter().unzip();
        Self { generations, signature, state: Mutex::new(RowState {active, collective:false}) }
    }
    #[getter]
    fn active_mask(&self) -> Vec<bool> { self.state.lock().active.clone() }
    #[getter]
    fn collective_active(&self) -> bool { self.state.lock().collective }
    fn begin_collective(&self, signature: Vec<String>) -> PyResult<()> {
        if signature != self.signature {
            return Err(pyo3::exceptions::PyValueError::new_err("collective signature does not match batch plan"));
        }
        let mut state = self.state.lock();
        if state.collective {
            return Err(pyo3::exceptions::PyValueError::new_err("another batch collective is already active"));
        }
        state.collective = true;
        Ok(())
    }
    fn end_collective(&self, signature: Vec<String>) -> PyResult<()> {
        let mut state = self.state.lock();
        if !state.collective || signature != self.signature {
            return Err(pyo3::exceptions::PyValueError::new_err("collective completion signature mismatch"));
        }
        state.collective = false;
        Ok(())
    }
    fn mark_request_inactive(&self, generation: &str) -> PyResult<Vec<usize>> {
        let affected: Vec<_> = self.generations.iter().enumerate()
            .filter_map(|(i, value)| (value == generation).then_some(i)).collect();
        if affected.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("request is not present in batch plan"));
        }
        let mut state = self.state.lock();
        for &i in &affected { state.active[i] = false; }
        Ok(affected)
    }
    fn compact(&self) -> PyResult<(Vec<usize>, Vec<usize>)> {
        let state = self.state.lock();
        if state.collective {
            return Err(pyo3::exceptions::PyValueError::new_err("cannot compact rows while a collective is active"));
        }
        Ok((0..state.active.len()).partition(|&i| state.active[i]))
    }
}
