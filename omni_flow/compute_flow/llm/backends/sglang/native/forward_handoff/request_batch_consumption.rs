//! Immutable numerical result projection of the ORIGINAL invocation rows.
//! It cannot authorize a resource release, checkpoint, ACK or retirement.
use super::*;
use std::sync::{OnceLock, Weak};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) struct Snapshot {
    rows: Vec<(Weak<PreparedRequestState>, Option<String>)>,
    iteration: OnceLock<u64>,
    consumed: AtomicBool,
}
#[pyclass(name = "NativeNumericalInputFailure", frozen)]
struct InputFailure {
    message: String,
}
#[pymethods]
impl InputFailure {
    #[getter]
    fn message(&self) -> &str {
        &self.message
    }
    #[getter]
    fn status_code(&self) -> u16 {
        503
    }
    #[getter]
    fn err_type(&self) -> Option<String> {
        None
    }
    fn to_json(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::value::project(py,&serde_json::json!({"type":"abort","status_code":503,"message":self.message,"err_type":null})).map(Bound::unbind)
    }
}
#[pyclass(name = "NativeNumericalConsumption", frozen)]
pub(crate) struct Consumption {
    snapshot: Arc<Snapshot>,
}
#[pymethods]
impl Consumption {
    /// Indices refer to the validated, exact original invocation order.
    #[getter]
    fn failed_rows(&self) -> Vec<usize> {
        self.snapshot
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, (_, error))| error.as_ref().map(|_| i))
            .collect()
    }
}
impl NativeNumericalInvocation {
    pub(in super::super) fn snapshot_consumption(&mut self) -> PyResult<()> {
        let rows=self.execution()?.scope().with_batch(|batch| batch.rows.iter().map(|row| {
            let error=if row.failed {
                Some(row.state.settled_input_failure_diagnostic_owned().map_err(crate::client::error)?
                    .ok_or_else(||PyRuntimeError::new_err("failed numerical row has no original settled input outcome"))?)
            }else{None};
            Ok((Arc::downgrade(&row.state),error))
        }).collect::<PyResult<Vec<_>>>())?;
        self.consumption = Some(Arc::new(Snapshot {
            rows,
            iteration: OnceLock::new(),
            consumed: AtomicBool::new(false),
        }));
        Ok(())
    }
}
// Pure numerical DTO validation, before copy waits or any result mutation.
// Standalone SGLang batches have no original native request and need no handle.
fn invocation_for_result(py: Python<'_>, requests: &[Py<PyAny>],
    result: &Bound<'_, PyAny>) -> PyResult<Option<Py<NativeNumericalInvocation>>> {
    let mut native = 0;
    for request in requests {
        let request = request.bind(py);
        if request.hasattr("native_prepared_request")? {
            let prepared = request.getattr("native_prepared_request")?;
            if !prepared.is_none() {
                let _ = prepared.extract::<PyRef<'_, NativePreparedRequest>>()?;
                native += 1;
            }
        }
    }
    let invocation = if result.hasattr("_omni_numerical_invocation")? {
        let value = result.getattr("_omni_numerical_invocation")?;
        if value.is_none() { None } else { Some(value.extract::<Py<NativeNumericalInvocation>>()?) }
    } else { None };
    if native == 0 && invocation.is_none() { return Ok(None); }
    if native != requests.len() || requests.is_empty() {
        return Err(PyValueError::new_err("numerical result has a mixed or empty original request cohort"));
    }
    invocation.map(Some).ok_or_else(||PyValueError::new_err(
        "native numerical result is missing its original invocation"))
}
impl NativeNumericalInvocation {
    /// Common actual-result producer: no missing/default iteration is accepted.
    pub(in super::super) fn bind_result_owned(py: Python<'_>, batch: &Bound<'_, PyAny>, result: &Bound<'_, PyAny>) -> PyResult<()> {
        let requests = batch.getattr("reqs")?.extract::<Vec<Py<PyAny>>>()?;
        if let Some(invocation) = invocation_for_result(py, &requests, result)? {
            let iteration = batch.getattr("forward_iter")?.extract::<u64>()?;
            invocation.borrow(py).bind_result_iteration_owned(iteration)?;
        }
        Ok(())
    }
    /// Validate before even the original D2H wait. Consuming stays a separate
    /// operation after that existing numerical event has completed.
    pub(in super::super) fn validate_result_owned(py: Python<'_>, batch: &Bound<'_, PyAny>, result: &Bound<'_, PyAny>) -> PyResult<()> {
        let requests = batch.getattr("reqs")?.extract::<Vec<Py<PyAny>>>()?;
        if let Some(invocation) = invocation_for_result(py, &requests, result)? {
            let iteration = batch.getattr("forward_iter")?.extract::<u64>()?;
            let handle = invocation.borrow(py);
            let snapshot = handle.consumption.as_ref().ok_or_else(||
                PyRuntimeError::new_err("numerical invocation has no completed input outcome"))?;
            if snapshot.iteration.get() != Some(&iteration) {
                return Err(PyValueError::new_err("numerical result iteration differs from original invocation"));
            }
            if snapshot.consumed.load(Ordering::Acquire) {
                return Err(PyValueError::new_err("numerical result was already consumed"));
            }
            if requests.len() != snapshot.rows.len() {
                return Err(PyValueError::new_err("numerical result cohort size differs from original invocation"));
            }
            for (request, (expected, _)) in requests.iter().zip(&snapshot.rows) {
                let actual = request.bind(py).getattr("native_prepared_request")?
                    .extract::<PyRef<'_, NativePreparedRequest>>()?;
                let expected = expected.upgrade().ok_or_else(||
                    PyRuntimeError::new_err("original numerical state disappeared"))?;
                if !Arc::ptr_eq(&actual.state, &expected) {
                    return Err(PyValueError::new_err("numerical result request order/identity differs from original invocation"));
                }
            }
        }
        Ok(())
    }
    /// Bind the original SG forward_iter once at its actual result producer.
    /// ScheduleBatch.copy preserves that existing numerical iteration exactly.
    pub(in super::super) fn bind_result_iteration_owned(&self, iteration: u64) -> PyResult<()> {
        let snapshot = self.consumption.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("numerical invocation has no completed input outcome")
        })?;
        match snapshot.iteration.set(iteration) {
            Ok(()) => Ok(()),
            Err(value) if snapshot.iteration.get() == Some(&value) => Ok(()),
            Err(_) => Err(PyValueError::new_err(
                "numerical invocation already belongs to another result iteration",
            )),
        }
    }
    pub(in super::super) fn consume_input_outcome_owned(
        &self,
        py: Python<'_>,
        requests: Vec<Py<PyAny>>,
        iteration: u64,
    ) -> PyResult<Consumption> {
        let snapshot = self.consumption.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("numerical invocation has no completed input outcome")
        })?;
        if snapshot.iteration.get() != Some(&iteration) {
            return Err(PyValueError::new_err(
                "numerical result iteration differs from original invocation",
            ));
        }
        if requests.len() != snapshot.rows.len() {
            return Err(PyValueError::new_err(
                "numerical result cohort size differs from original invocation",
            ));
        }
        let mut failed = Vec::new();
        let mut projected = Vec::new();
        // Whole-cohort identity and every required field precede mutation.
        for (request, (expected, error)) in requests.iter().zip(&snapshot.rows) {
            let actual = request
                .bind(py)
                .getattr("native_prepared_request")?
                .extract::<PyRef<'_, NativePreparedRequest>>()?;
            let expected = expected
                .upgrade()
                .ok_or_else(|| PyRuntimeError::new_err("original numerical state disappeared"))?;
            if !Arc::ptr_eq(&actual.state, &expected) {
                return Err(PyValueError::new_err(
                    "numerical result request order/identity differs from original invocation",
                ));
            }
            if let Some(message) = error {
                let previous = request.bind(py).getattr("finished_reason")?;
                let reason = Py::new(
                    py,
                    InputFailure {
                        message: message.clone(),
                    },
                )?;
                failed.push(expected);
                projected.push((request.clone_ref(py), previous.is_none(), reason));
            }
        }
        // Whole-cohort validation is retryable; an accepted numerical result
        // consumption is not. Claim it BEFORE its first mutation, including
        // native failed-row closure. A partial projection error stays Unknown
        // on the original Entry and can never authorize a second token append.
        if snapshot.consumed.compare_exchange(false, true, Ordering::AcqRel,
                Ordering::Acquire).is_err() {
            return Err(PyValueError::new_err("numerical result was already consumed"));
        }
        // Closing compute admission is native and retains every original
        // active scope/receipt. This never represents physical completion.
        let projection = (|| -> PyResult<()> {
            // Lookup validates the whole selection first, but starting each
            // original terminal may still partially succeed before an error.
            // Its failure joins the SAME Unknown path as DTO mutation; the
            // original grouped PyErr is returned unchanged, never replayed.
            self.scheduler.borrow(py).close_failed_input_rows_owned(&failed)?;
            for (request, unfinished, reason) in projected {
                request
                    .bind(py)
                    .setattr("discard_output_reason", reason.bind(py))?;
                if unfinished {
                    request.bind(py).setattr("finished_reason", reason)?;
                }
            }
            Ok(())
        })();
        if let Err(error) = projection {
            self.scheduler
                .borrow(py)
                .input_outcome_projection_unknown_owned(&failed, &error.to_string());
            return Err(error);
        }
        Ok(Consumption {
            snapshot: snapshot.clone(),
        })
    }
}
