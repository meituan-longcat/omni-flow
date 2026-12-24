//! Transitional argument projection; arithmetic and cursor authority stay native.
use omni_flow_llm_engine::{
    accounting::{Boundaries, GenerationAccounting},
    planning::{BudgetInput, ExecutionBudget, InputSplit},
};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::Mutex;

#[pyclass(name = "NativeGenerationAccounting")]
pub struct Accounting {
    pid: u32,
    state: Mutex<GenerationAccounting>,
}
#[pymethods]
impl Accounting {
    #[new]
    #[pyo3(signature=(*,prefill,page_size,verified_kv,lookahead,intermediate,prefill_role,prefill_only,suppress_sample))]
    fn new(
        prefill: usize,
        page_size: usize,
        verified_kv: usize,
        lookahead: usize,
        intermediate: bool,
        prefill_role: bool,
        prefill_only: bool,
        suppress_sample: bool,
    ) -> PyResult<Self> {
        let state = GenerationAccounting::new(Boundaries {
            prefill,
            page_size,
            verified_kv,
            lookahead,
            intermediate,
            prefill_role,
            prefill_only,
            suppress_sample,
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            pid: std::process::id(),
            state: Mutex::new(state),
        })
    }
    #[pyo3(signature=(cumulative,completed_rows=None))]
    fn observe(
        &self,
        py: Python<'_>,
        cumulative: usize,
        completed_rows: Option<usize>,
    ) -> PyResult<(usize, usize, usize)> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "generation accounting inherited across fork",
            ));
        }
        py.without_gil(|| {
            self.state
                .lock()
                .unwrap()
                .observe(cumulative, completed_rows)
        })
        .map(|delta| (delta.output_start, delta.output_count, delta.step_end))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}
#[pyclass(name = "NativeExecutionBudget", frozen)]
pub struct Budget(ExecutionBudget);
#[pymethods]
impl Budget {
    #[new]
    #[pyo3(signature=(*,explicit,declared,remaining,session_hold,held_activation,prefill_stage,only_prefill,forward_only,allocation_chunk))]
    fn new(
        explicit: Option<i64>,
        declared: i64,
        remaining: Option<i64>,
        session_hold: bool,
        held_activation: bool,
        prefill_stage: bool,
        only_prefill: bool,
        forward_only: bool,
        allocation_chunk: usize,
    ) -> PyResult<Self> {
        BudgetInput {
            explicit,
            declared,
            remaining,
            session_hold,
            held_activation,
            prefill_stage,
            only_prefill,
            forward_only,
            allocation_chunk,
        }
        .resolve()
        .map(Self)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
    #[getter]
    fn logical(&self) -> i64 {
        self.0.logical
    }
    #[getter]
    fn engine_samples(&self) -> usize {
        self.0.engine_samples
    }
    #[getter]
    fn allocation_samples(&self) -> usize {
        self.0.allocation_samples
    }
    #[getter]
    fn prefill_stage(&self) -> bool {
        self.0.prefill_stage
    }
    #[getter]
    fn intermediate(&self) -> bool {
        self.0.intermediate
    }
    #[getter]
    fn suppress_sample(&self) -> bool {
        self.0.suppress_sample
    }
    fn suggested_prefix(&self, total: usize, matched: usize) -> PyResult<usize> {
        InputSplit::suggested_prefix(total, matched, &self.0)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
    fn after_policy(
        &self,
        total: usize,
        matched: usize,
        adjusted: usize,
        forward_only: bool,
    ) -> PyResult<usize> {
        InputSplit::after_policy(total, matched, adjusted, forward_only)
            .map(|split| split.prefix)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }
}

#[pyfunction]
#[pyo3(signature=(samples,previous,tensor_rows,history_end,kv_end,history_cursor,lookahead))]
fn decode_advance(
    py: Python<'_>,
    samples: Vec<i128>,
    previous: Option<i128>,
    tensor_rows: Vec<usize>,
    history_end: usize,
    kv_end: usize,
    history_cursor: usize,
    lookahead: usize,
) -> PyResult<Option<(Vec<i128>, i128, usize, usize, usize)>> {
    py.without_gil(|| {
        omni_flow_llm_engine::accounting::DecodeAdvance::prepare(
            &samples,
            previous,
            &tensor_rows,
            history_end,
            kv_end,
            history_cursor,
            lookahead,
        )
    })
    .map(|plan| {
        plan.map(|v| {
            (
                v.promoted,
                v.pending,
                v.history_end,
                v.kv_end,
                v.committed_rows,
            )
        })
    })
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Transitional binding only: the complete snapshot policy is resolved by the
/// same pure Rust function used by native request preparation.
#[pyclass(name = "NativeSamplingPlan", frozen)]
struct SamplingPlan(omni_flow_llm_engine::sampling::Resolved);
fn capture_object(
    value: &Bound<'_, PyAny>,
) -> PyResult<serde_json::Map<String, serde_json::Value>> {
    match crate::value::capture(value)? {
        serde_json::Value::Object(value) => Ok(value),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "sampling metadata must be an object",
        )),
    }
}
fn capture_generation_metadata(
    value: &Bound<'_, PyAny>,
) -> PyResult<serde_json::Map<String, serde_json::Value>> {
    use pyo3::types::PyDictMethods;
    let metadata = value.downcast::<pyo3::types::PyDict>()?;
    let mut result = serde_json::Map::new();
    if let Some(generation) = metadata.get_item("generation")? {
        result.insert("generation".into(), crate::value::capture(&generation)?);
    }
    Ok(result)
}
#[pymethods]
impl SamplingPlan {
    #[new]
    #[pyo3(signature=(*,metadata,sampling,explicit,declared,remaining,session_hold,held_activation,prefill_stage,only_prefill,forward_only,allocation_chunk))]
    fn new(
        py: Python<'_>,
        metadata: &Bound<'_, PyAny>,
        sampling: &Bound<'_, PyAny>,
        explicit: Option<i64>,
        declared: i64,
        remaining: Option<i64>,
        session_hold: bool,
        held_activation: bool,
        prefill_stage: bool,
        only_prefill: bool,
        forward_only: bool,
        allocation_chunk: usize,
    ) -> PyResult<Self> {
        let metadata = capture_generation_metadata(metadata)?;
        let sampling = capture_object(sampling)?;
        py.without_gil(|| {
            omni_flow_llm_engine::sampling::resolve(
                &metadata,
                sampling,
                BudgetInput {
                    explicit,
                    declared,
                    remaining,
                    session_hold,
                    held_activation,
                    prefill_stage,
                    only_prefill,
                    forward_only,
                    allocation_chunk,
                },
            )
        })
        .map(Self)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    #[getter]
    fn budget(&self) -> Budget {
        Budget(self.0.budget.clone())
    }
    #[getter]
    fn sampling<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::value::object(py, &self.0.sampling)
    }
    #[getter]
    fn generation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::value::object(py, &self.0.generation)
    }
}
#[pyfunction]
#[pyo3(signature=(metadata,sampling,budget,*,declared))]
fn publication_generation<'py>(
    py: Python<'py>,
    metadata: &Bound<'_, PyAny>,
    sampling: &Bound<'_, PyAny>,
    budget: i64,
    declared: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let metadata = capture_generation_metadata(metadata)?;
    let sampling = capture_object(sampling)?;
    let result = py
        .without_gil(|| {
            omni_flow_llm_engine::sampling::publication_generation(
                &metadata, &sampling, budget, declared,
            )
        })
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    crate::value::object(py, &result)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(resolve_output_ids, module)?)?;
    module.add_class::<Accounting>()?;
    module.add_class::<Emission>()?;
    module.add_class::<Budget>()?;
    module.add_class::<SamplingPlan>()?;
    module.add_function(wrap_pyfunction!(publication_generation, module)?)?;
    module.add_function(wrap_pyfunction!(decode_advance, module)?)
}

/// Capture already materialized compute IDs once; all selection and fallback
/// arithmetic is shared with the native frontend.
#[pyfunction]
#[pyo3(signature=(engine,buffer,hashes,start,count))]
pub fn resolve_output_ids(
    py: Python<'_>,
    engine: Vec<i128>,
    buffer: Option<Vec<i128>>,
    hashes: Option<Vec<i128>>,
    start: usize,
    count: usize,
) -> PyResult<(Vec<i128>, Vec<i128>, Option<Vec<i128>>)> {
    py.without_gil(|| {
        omni_flow_llm_engine::output_ids::resolve(
            &engine,
            buffer.as_deref(),
            hashes.as_deref(),
            start,
            count,
        )
    })
    .map(|value| (value.ids, value.hashes, value.mismatched_engine))
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyclass(name = "NativeGenerationEmission")]
pub struct Emission {
    pid: u32,
    state: Mutex<omni_flow_llm_engine::emission::Emission>,
}
impl Emission {
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "generation emission inherited across fork",
            ));
        }
        Ok(())
    }
}
#[pymethods]
impl Emission {
    #[new]
    #[pyo3(signature=(prefill,max_new_tokens,prefill_role,intermediate,suppress_sample,triggers=None))]
    fn new(
        prefill: usize,
        max_new_tokens: i64,
        prefill_role: bool,
        intermediate: bool,
        suppress_sample: bool,
        triggers: Option<std::collections::BTreeMap<i64, String>>,
    ) -> Self {
        Self {
            pid: std::process::id(),
            state: Mutex::new(omni_flow_llm_engine::emission::Emission::with_triggers(
                omni_flow_llm_engine::emission::Policy {
                    prefill,
                    max_new_tokens,
                    prefill_role,
                    intermediate,
                    suppress_sample,
                },
                triggers.unwrap_or_default(),
            )),
        }
    }
    #[pyo3(signature=(ids,step,text,finished))]
    fn observe(
        &self,
        py: Python<'_>,
        ids: Vec<i64>,
        step: usize,
        text: Option<String>,
        finished: bool,
    ) -> PyResult<(
        Py<PyAny>,
        String,
        usize,
        bool,
        Option<(String, i64)>,
        Py<PyAny>,
    )> {
        self.check()?;
        let update = py
            .without_gil(|| {
                self.state
                    .lock()
                    .unwrap()
                    .observe(ids, step, text.as_deref(), finished, false)
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let frame = match update.frame {
            Some(fields) => crate::value::object(py, &fields)?.unbind().into_any(),
            None => py.None(),
        };
        let completion = match update.completion {
            Some(fields) => crate::value::object(py, &fields)?.unbind().into_any(),
            None => py.None(),
        };
        Ok((
            frame,
            update.text,
            update.step,
            update.finish_merged,
            update.triggered,
            completion,
        ))
    }
    fn complete_fields(
        &self,
        py: Python<'_>,
        finished: bool,
        triggered: bool,
    ) -> PyResult<(Py<PyAny>, bool)> {
        self.check()?;
        let (fields, merged) =
            py.without_gil(|| self.state.lock().unwrap().completion(finished, triggered));
        Ok((
            crate::value::object(py, &fields)?.unbind().into_any(),
            merged,
        ))
    }
    fn terminal(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check()?;
        let fields = py.without_gil(|| self.state.lock().unwrap().terminal());
        Ok(crate::value::object(py, &fields)?.unbind().into_any())
    }
    fn tokens(&self, py: Python<'_>) -> PyResult<Vec<i64>> {
        self.check()?;
        Ok(py.without_gil(|| self.state.lock().unwrap().ids().to_vec()))
    }
}
