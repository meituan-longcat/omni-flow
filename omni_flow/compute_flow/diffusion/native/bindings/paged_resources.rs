//! Thin Python adapter for the shared Rust resource declaration hook.
use omni_flow_diffusion_v2::paged_resources as core;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use omni_native_runtime::{
    bindings::future::{bound_owned_future_to_python, NativeCompletionPort},
    service_abi::NativeService,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyCapsule};
use std::sync::Arc;

#[pyclass(name = "NativePagedResourcePlanner", frozen)]
pub struct Planner {
    hook: Option<Arc<NativeService>>,
}
#[pyclass(name = "NativePagedResourcePlan", frozen)]
pub struct Plan {
    branches: Vec<core::BranchPlan>,
}
fn invalid(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}
fn capture(request: &Bound<'_, PyAny>) -> PyResult<core::Request> {
    serde_json::from_value(crate::value::capture(request)?).map_err(invalid)
}
type RawBranch = (String, usize, Vec<i128>, Vec<i128>, usize, Vec<u64>, usize);
fn capture_branches(
    py: Python<'_>,
    page_size: usize,
    branches: &Bound<'_, PyAny>,
) -> PyResult<core::Request> {
    let raw = branches
        .try_iter()?
        .map(|branch| {
            let branch = branch?;
            Ok((
                branch.getattr("branch_id")?.extract()?,
                branch.getattr("extend_tokens")?.extract()?,
                branch.getattr("prefix_hash_ids")?.extract()?,
                branch
                    .getattr("cacheable_causal_prefix_hash_ids")?
                    .extract()?,
                branch.getattr("private_prefix_tokens")?.extract()?,
                branch.getattr("resident_page_ids")?.extract()?,
                branch.getattr("resident_tokens")?.extract()?,
            ))
        })
        .collect::<PyResult<Vec<RawBranch>>>()?;
    py.without_gil(move || {
        use core::Prefix;
        use omni_flow_data_flow_v2::global_param::sequence::content::derive_page_ids;
        let branches = raw
            .into_iter()
            .map(
                |(branch, suffix_tokens, hashes, causal, private, pages, resident)| {
                    if [
                        !hashes.is_empty(),
                        !causal.is_empty(),
                        private > 0,
                        !pages.is_empty(),
                    ]
                    .into_iter()
                    .filter(|v| *v)
                    .count()
                        > 1
                        || pages.is_empty() != (resident == 0)
                    {
                        return Err(invalid(
                            "a branch cannot combine resident, cacheable, and private prefixes",
                        ));
                    }
                    let prefix = if !pages.is_empty() {
                        Prefix::Resident {
                            pages,
                            tokens: resident,
                        }
                    } else if !hashes.is_empty() {
                        Prefix::Resident {
                            tokens: hashes.len(),
                            pages: derive_page_ids(&hashes, page_size, None).map_err(invalid)?,
                        }
                    } else if !causal.is_empty() {
                        Prefix::CausalCache {
                            tokens: causal.len(),
                            pages: derive_page_ids(&causal, page_size, None).map_err(invalid)?,
                        }
                    } else if private > 0 {
                        Prefix::Private { tokens: private }
                    } else {
                        Prefix::None
                    };
                    Ok(core::BranchRequest {
                        branch,
                        suffix_tokens,
                        prefix,
                    })
                },
            )
            .collect::<PyResult<Vec<_>>>()?;
        Ok(core::Request {
            page_size,
            branches,
        })
    })
}
#[pymethods]
impl Planner {
    #[new]
    #[pyo3(signature=(hook=None))]
    fn new(hook: Option<&Bound<'_, PyCapsule>>) -> PyResult<Self> {
        let hook = hook
            .map(omni_native_runtime::bindings::service_abi::import_capsule)
            .transpose()?;
        if let Some(service) = &hook {
            service
                .require_native_framework("paged resource strategy", false)
                .map_err(invalid)?;
        }
        Ok(Self { hook })
    }
    #[getter]
    fn has_hook(&self) -> bool {
        self.hook.is_some()
    }
    fn plan(&self, py: Python<'_>, request: &Bound<'_, PyAny>) -> PyResult<Plan> {
        if self.hook.is_some() {
            return Err(invalid("native resource hook requires plan_async"));
        }
        let request = capture(request)?;
        py.without_gil(|| core::plan_with(&core::DeclaredResources, &request))
            .map(|branches| Plan { branches })
            .map_err(invalid)
    }
    fn plan_branches(
        &self,
        py: Python<'_>,
        page_size: usize,
        branches: &Bound<'_, PyAny>,
    ) -> PyResult<Plan> {
        if self.hook.is_some() {
            return Err(invalid("native resource hook requires plan_branches_async"));
        }
        let request = capture_branches(py, page_size, branches)?;
        py.without_gil(|| core::plan_with(&core::DeclaredResources, &request))
            .map(|branches| Plan { branches })
            .map_err(invalid)
    }
    fn plan_branches_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        page_size: usize,
        branches: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let request = capture_branches(py, page_size, branches)?;
        self.submit(py, event_loop, port, request)
    }
    fn plan_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        request: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.submit(py, event_loop, port, capture(request)?)
    }
}
impl Planner {
    fn submit(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        request: core::Request,
    ) -> PyResult<Py<PyAny>> {
        let hook = self.hook.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                let branches = match hook {
                    Some(hook) => {
                        core::plan_native_hook(&hook, serde_json::to_value(&request)?).await?
                    }
                    None => core::plan_with(&core::DeclaredResources, &request)?,
                };
                core::validate_layout(&request, &branches)?;
                Ok::<_, omni_flow_data_flow_v2::DataFlowError>(Plan { branches })
            },
            |plan, py| Ok(Py::new(py, plan)?.into_any()),
            invalid,
            || Ok(()),
        )
    }
}
#[pymethods]
impl Plan {
    #[getter]
    fn branches<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let value = py.without_gil(|| serde_json::to_value(&self.branches)).map_err(invalid)?;
        crate::value::project(py, &value)
    }
    fn bind<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        matched: Vec<u32>,
        writable: Vec<u32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let branch = self
            .branches
            .get(index)
            .ok_or_else(|| invalid("resource branch index outside plan"))?;
        let value = py.without_gil(|| {
            let bound = branch.bind(matched, writable)?;
            Ok::<_, omni_flow_data_flow_v2::DataFlowError>(serde_json::to_value(bound)?)
        }).map_err(invalid)?;
        crate::value::project(py, &value)
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Planner>()?;
    module.add_class::<Plan>()
}
