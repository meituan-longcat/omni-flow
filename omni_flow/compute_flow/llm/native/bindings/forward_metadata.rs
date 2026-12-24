//! Transitional object projection only; the same native parser consumes the
//! actual ZMQ Value directly. Unrelated model outputs are never serialized.
use omni_flow_llm_engine::forward_metadata::{parse, Value};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyBool, PyDict, PyInt, PyList, PyString, PyTuple},
};
#[derive(Clone, Copy)]
enum Context {
    Metadata,
    Record,
    Scalar,
}
fn project(value: &Bound<'_, PyAny>, context: Context, depth: usize) -> PyResult<Value> {
    // Bound pathological/cyclic object adapters. Request-level proof rows
    // carry only tickets, slot arrays and logical endpoints.
    if depth > 16 {
        return Err(PyRuntimeError::new_err(
            "native forward metadata nesting exceeds protocol",
        ));
    }
    if value.is_none() {
        return Ok(Value::Nil);
    }
    if let Ok(values) = value.downcast::<PyDict>() {
        let mut projected = Vec::with_capacity(values.len());
        for (key, value) in values.iter() {
            let key: String = key.extract()?;
            let next = match context {
                Context::Metadata => match key.as_str() {
                    "native_complete_proofs" => Some(Context::Record),
                    "native_prefill_end"
                    | "native_prefill_publications"
                    | "native_prefill_proofs"
                    | "native_sequence_producer"
                    | "native_sequence_slots"
                    | "native_sequence_end" => Some(Context::Scalar),
                    _ => None,
                },
                Context::Record => match key.as_str() {
                    "ticket" | "slots" | "end" => Some(Context::Scalar),
                    _ => None,
                },
                Context::Scalar => {
                    return Err(PyRuntimeError::new_err(
                        "native forward scalar has map type",
                    ))
                }
            };
            // Keep keys so the native parser can reject retired stage envelopes,
            // but never materialize unrelated tensors/opaque model data.
            projected.push((
                key.into(),
                next.map(|next| project(&value, next, depth + 1))
                    .transpose()?
                    .unwrap_or(Value::Nil),
            ));
        }
        return Ok(Value::Map(projected));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return value
            .try_iter()?
            .map(|v| project(&v?, context, depth + 1))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Value::Boolean(value.extract()?));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Value::from(value.extract::<u64>().map_err(|_| {
            PyRuntimeError::new_err("native forward integer out of range")
        })?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Value::from(value.extract::<String>()?));
    }
    Err(PyRuntimeError::new_err(
        "native forward metadata requires plain protocol values",
    ))
}
type Packet = (
    usize,
    Vec<u64>,
    Vec<String>,
    Vec<(String, Option<Vec<u32>>, usize)>,
);
#[pyfunction]
pub fn parse_native_forward(
    py: Python<'_>,
    info: &Bound<'_, PyAny>,
    pp: usize,
    tp: usize,
) -> PyResult<Vec<Packet>> {
    let value = project(info, Context::Metadata, 0)?;
    py.without_gil(|| parse(&value, pp, tp))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        .map(|packets| {
            packets
                .into_iter()
                .map(|p| {
                    (
                        p.end,
                        p.operations,
                        p.prefill_tickets,
                        p.records
                            .into_iter()
                            .map(|r| (r.ticket, r.slots, r.end))
                            .collect(),
                    )
                })
                .collect()
        })
}
// Existing local frontier fields only: no hashes, tensors or slots are copied.
type Frontier = (usize, usize, usize, usize, usize, usize);
type Prepared = (
    usize,
    usize,
    usize,
    Option<usize>,
    Vec<u64>,
    Vec<String>,
    Vec<(String, Option<Vec<u32>>, usize)>,
);
#[pyfunction]
pub fn prepare_native_forward(
    py: Python<'_>,
    info: &Bound<'_, PyAny>,
    pp: usize,
    tp: usize,
    frontier: Frontier,
) -> PyResult<Vec<Prepared>> {
    use omni_flow_llm_engine::forward_metadata::{prepare, Frontier};
    let value = project(info, Context::Metadata, 0)?;
    let (offset, prefill_len, page_size, hash_rows, pending_pages, full_page_ids) = frontier;
    py.without_gil(|| {
        prepare(
            parse(&value, pp, tp)?,
            Frontier {
                offset,
                prefill_len,
                page_size,
                hash_rows,
                pending_pages,
                full_page_ids,
            },
        )
    })
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    .map(|packets| {
        packets
            .into_iter()
            .map(|(p, a)| {
                (
                    p.end,
                    a.rows,
                    a.pages,
                    a.last_page_index,
                    p.operations,
                    p.prefill_tickets,
                    p.records
                        .into_iter()
                        .map(|r| (r.ticket, r.slots, r.end))
                        .collect(),
                )
            })
            .collect()
    })
}

/// Own the whole metadata ingestion, including submission progress on failure.
#[pyclass(name = "NativeForwardIngest", frozen)]
pub struct Ingest(std::sync::Arc<omni_flow_llm_engine::forward_ingest::Ingest>);
#[pymethods]
impl Ingest {
    #[staticmethod]
    fn for_bookkeeping(py:Python<'_>,info:&Bound<'_,PyAny>,pp:usize,tp:usize,
        prefill_len:usize,page_size:usize,book:&crate::compute_bookkeeping::State,
        lease:&Bound<'_,PyAny>,ledger:&crate::compute_prefill::Ledger,
        proofs:&crate::compute_proofs::Index)->PyResult<Self> {
        if ledger.creation_pid!=std::process::id() || proofs.creation_pid!=std::process::id() {
            return Err(PyRuntimeError::new_err("forward ingestion owners inherited across fork"));
        }
        let info=project(info,Context::Metadata,0)?;
        let lease=crate::compute_proofs::extract_lease(lease)?;
        let book=book.inner.clone();let ledger=ledger.native.clone();let index=proofs.inner.clone();
        // The native preparation parses owned packets before returning; this
        // local projection is never borrowed across a Future or Python callback.
        py.without_gil(||omni_flow_llm_engine::forward_ingest::Ingest::prepare_bookkeeping(
            &info,pp,tp,prefill_len,page_size,book,lease,ledger,index))
            .map(|value|Self(std::sync::Arc::new(value))).map_err(crate::client::error)
    }
    #[getter]
    fn progress(&self, py: Python<'_>) -> PyResult<(usize,usize,usize,Option<usize>)> {
        py.without_gil(||self.0.progress())
            .map(|p|(p.offset,p.rows,p.pages,p.last_page_index)).map_err(crate::client::error)
    }
    fn wait_async(&self, py:Python<'_>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let owner=self.0.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.join().await},|(),py|Ok(py.None()),
            |error|crate::client::error_ref(&error),||Ok(()))
    }
}
