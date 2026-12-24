//! Typed local projection of already imported request resources.
//!
//! This is a child of retained_forward so it can use the original Registry and
//! PreparedTensorAccess directly. It imports nothing and creates no owner/map.
//! The parent stores this value in its original PreparedRequestState until the
//! terminal compute/checkpoint fence permits releasing the original claims.
use super::{Binding, NativeBusy, PreparedTensorAccess, Registry, RetainedForwardStep};
use crate::grant::NativeGrant;
use crate::request_plan::{Device, InputTree, RequestPlan, TensorView, WorkspacePlan};
use omni_flow_data_flow_v2::tmp_param::TensorSpec;
use omni_flow_data_flow_v2::types::{DataFlowError, Result as NativeResult};
use omni_flow_data_flow_v2::{service::protocol::ProducerAttach, weight_share::Dtype};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};
use std::sync::Arc;

#[path="request_projections.rs"]
pub(crate) mod history;
#[path="request_output.rs"]
pub(crate) mod output;

/// Actual preparation binding captured on the submitting compute context.
/// In particular, stream is neither startup TLS nor the async IO thread's TLS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedWorkspaceBinding {
    pub ordinal: u32,
    pub host: bool,
    pub stream: u64,
    pub read_only: bool,
}

impl ResolvedWorkspaceBinding {
    pub(crate) fn validate(&self, plan: &WorkspacePlan) -> PyResult<()> {
        self.validate_owned(plan).map_err(crate::client::error)
    }
    pub(crate) fn validate_owned(&self, plan: &WorkspacePlan) -> NativeResult<()> {
        let matches = match plan.device {
            Device::Cpu => self.host && self.ordinal == 0 && self.stream == 0,
            Device::Accelerator(_, ordinal) => !self.host && self.ordinal == ordinal,
        };
        if !matches || self.read_only != plan.read_only {
            return Err(DataFlowError::Invalid(
                "workspace binding differs from request device/read-only contract".into(),
            ));
        }
        Ok(())
    }

    fn retained(self) -> Binding {
        Binding {
            ordinal: self.ordinal,
            host: self.host,
            stream: self.stream,
            read_only: self.read_only,
        }
    }
}

impl Registry {
    /// Claim only the already imported exact entry. No Python method, MM IO,
    /// repeated import or authorization lookup occurs here. The original
    /// prepare path already authorized it; its real Binding remains checked.
    pub(crate) fn claim_prepared(
        self: &Arc<Self>,
        capability: ProducerAttach,
        binding: ResolvedWorkspaceBinding,
    ) -> PyResult<PreparedTensorAccess> {
        self.claim_prepared_owned(capability, binding)
            .map_err(crate::client::error)
    }
    pub(crate) fn claim_prepared_owned(
        self: &Arc<Self>,
        capability: ProducerAttach,
        binding: ResolvedWorkspaceBinding,
    ) -> NativeResult<PreparedTensorAccess> {
        if binding.host && binding.stream != 0 {
            return Err(DataFlowError::Invalid(
                "host forward cannot bind a CUDA stream".into(),
            ));
        }
        let key = serde_json::to_string(&capability)?;
        let (grant, reopened) = {
            let mut entries = self.entries.lock();
            self.ensure_admission_locked(&entries)?;
            let entry = entries.get_mut(&key).ok_or_else(|| {
                DataFlowError::Invalid("workspace must be prepared before entering compute".into())
            })?;
            if entry.busy || entry.retiring {
                return Err(DataFlowError::Busy(
                    "workspace is active or retiring".into(),
                ));
            }
            if entry.binding != binding.retained() {
                return Err(DataFlowError::Invalid(
                    "workspace device or submitting stream changed".into(),
                ));
            }
            let grant = entry.grant.clone().ok_or_else(|| {
                DataFlowError::Invalid("workspace import did not complete".into())
            })?;
            entry.busy = true;
            let reopened = grant.begin_retained_compute_owned();
            if reopened.is_err() {
                entry.busy = false;
            }
            (grant, reopened)
        };
        // Mapping to Python happens only after both native locks are released.
        reopened?;
        Ok(PreparedTensorAccess {
            step: RetainedForwardStep {
                registry: self.clone(),
                keys: vec![key],
                active: true,
            },
            grant,
        })
    }
}

pub(crate) struct ComputeOutputTensors {
    pub name: String,
    pub tensors: Py<PyDict>,
}

/// Numerical Tensor objects only; no Python claim, guard or close tuple.
/// Borrowers must share these exact containers, never rebuild tensor dictionaries.
pub(crate) struct MaterializedComputeViews {
    pub inputs: Option<Py<PyAny>>,
    pub outputs: Vec<ComputeOutputTensors>,
}

impl MaterializedComputeViews {
    /// Clear shared containers while the original claims are still retained.
    /// A surviving external Tensor reference remains visible to the original
    /// physical checkpoint/retirement validation; clearing does not fake a fence.
    fn clear(self, py: Python<'_>) -> PyResult<()> {
        if let Some(inputs) = self.inputs {
            clear_containers(inputs.bind(py))?;
            inputs.drop_ref(py);
        }
        for output in self.outputs {
            output.tensors.bind(py).clear();
            output.tensors.drop_ref(py);
        }
        Ok(())
    }
}

enum ProjectionState {
    Unmaterialized,
    Materialized,
    Cleared,
}

pub(crate) struct PreparedRequestProjection {
    plan: Arc<RequestPlan>,
    // If an unexposed/failed projection is dropped, views precede claims.
    // Published state must still use explicit clear + the parent's real fence.
    views: Option<MaterializedComputeViews>,
    // Owned Rust claims retain the original Registry exclusion. No Py<claim>.
    claims: Vec<Vec<PreparedTensorAccess>>,
    pub(crate) history: history::HistoryProjection,
    output: output::OutputProgress,
    // Native numerical sources share this original projection and remain here
    // when their actual copy fence cannot be confirmed.
    // Mutable-only access to DMA state; the mutex makes the surrounding
    // Python handle Sync without claiming raw CUDA lanes are thread-shareable.
    native_output_copies: parking_lot::Mutex<Vec<crate::grant::PreparedGrantTransfer>>,
    state: ProjectionState,
}

impl PreparedRequestProjection {
    pub(crate) fn claim(
        registry: &Arc<Registry>,
        plan: Arc<RequestPlan>,
        bindings: &[ResolvedWorkspaceBinding],
    ) -> PyResult<Self> {
        Self::claim_owned(registry, plan, bindings).map_err(crate::client::error)
    }
    pub(crate) fn claim_owned(
        registry: &Arc<Registry>,
        plan: Arc<RequestPlan>,
        bindings: &[ResolvedWorkspaceBinding],
    ) -> NativeResult<Self> {
        if bindings.len() != plan.workspaces.len() {
            return Err(DataFlowError::Invalid(
                "workspace binding count differs from request plan".into(),
            ));
        }
        // Validate all topology before taking the first local exclusion.
        for (workspace, binding) in plan.workspaces.iter().zip(bindings) {
            binding.validate_owned(workspace)?;
        }
        let mut claims = Vec::with_capacity(bindings.len());
        for (workspace, binding) in plan.workspaces.iter().zip(bindings) {
            let mut row = Vec::with_capacity(workspace.capabilities.len());
            for capability in &workspace.capabilities {
                row.push(registry.claim_prepared_owned(capability.clone(), *binding)?);
            }
            claims.push(row);
        }
        Ok(Self {
            plan,
            claims,
            history: history::HistoryProjection::default(),
            output: output::OutputProgress::default(),
            native_output_copies: parking_lot::Mutex::new(Vec::new()),
            views: None,
            state: ProjectionState::Unmaterialized,
        })
    }

    pub(crate) fn plan(&self) -> &RequestPlan {
        &self.plan
    }

    /// Borrow the original grant for either a mapped Tensor view or a native
    /// unmapped output copy. This creates no Python resource wrapper.
    pub(crate) fn grant(&self, view: &TensorView) -> PyResult<&NativeGrant> {
        self.grant_capability(crate::request_plan::CapabilityRef {
            workspace: view.workspace,
            capability: view.capability,
        })
    }

    pub(crate) fn grant_capability(
        &self,
        source: crate::request_plan::CapabilityRef,
    ) -> PyResult<&NativeGrant> {
        self.grant_capability_owned(source).map_err(crate::client::error)
    }
    pub(crate) fn grant_capability_owned(&self, source: crate::request_plan::CapabilityRef) -> NativeResult<&NativeGrant> {
        if matches!(self.state, ProjectionState::Cleared) {
            return Err(DataFlowError::Invalid(
                "request compute views have been cleared".into(),
            ));
        }
        let claim = self
            .claims
            .get(source.workspace)
            .and_then(|row| row.get(source.capability))
            .ok_or_else(|| {
                DataFlowError::Invalid("tensor view is outside prepared capability projection".into())
            })?;
        if !claim.step.active {
            return Err(DataFlowError::Invalid("workspace compute use has finished".into()));
        }
        Ok(&claim.grant)
    }

    pub(crate) fn materialize_compute_views(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<&MaterializedComputeViews> {
        if matches!(self.state, ProjectionState::Cleared) {
            return Err(PyValueError::new_err(
                "request compute views cannot be rematerialized after clear",
            ));
        }
        if self.views.is_none() {
            // Import only the tensor library's C bridge. No resource resolver
            // callback, Python claim method or metadata tuple round trip.
            let importer = py.import("torch._C")?.getattr("_from_dlpack")?;
            let inputs = self
                .plan
                .inputs
                .as_ref()
                .map(|tree| self.input(py, &importer, tree))
                .transpose()?;
            let mut outputs = Vec::new();
            for group in &self.plan.outputs {
                if !group.map_tensors {
                    continue;
                }
                let tensors = PyDict::new(py);
                for (name, view) in &group.fields {
                    tensors.set_item(name, self.tensor(py, &importer, view)?)?;
                }
                outputs.push(ComputeOutputTensors {
                    name: group.name.clone(),
                    tensors: tensors.unbind(),
                });
            }
            self.views = Some(MaterializedComputeViews { inputs, outputs });
            self.state = ProjectionState::Materialized;
        }
        Ok(self.views.as_ref().unwrap())
    }

    fn tensor(
        &self,
        py: Python<'_>,
        importer: &Bound<'_, PyAny>,
        view: &TensorView,
    ) -> PyResult<Py<PyAny>> {
        materialize_tensor_view(py, importer, self.grant(view)?, view.index, &view.spec)
    }

    pub(crate) fn materialize_sharded_range(
        &self,
        py: Python<'_>,
        shards: &[(usize, usize, TensorView)],
        range: std::ops::Range<usize>,
    ) -> PyResult<Py<PyAny>> {
        let importer = py.import("torch._C")?.getattr("_from_dlpack")?;
        let torch = py.import("torch")?;
        let mut parts: Vec<Py<PyAny>> = Vec::new();
        let mut covered = range.start;
        for (row_start, row_end, view) in shards {
            if *row_end <= range.start || *row_start >= range.end {
                continue;
            }
            let left = (*row_start).max(range.start);
            let right = (*row_end).min(range.end);
            if left != covered {
                return Err(crate::client::error(DataFlowError::Invalid(
                    "sharded tmp range has gap or unsorted shards".into(),
                )));
            }
            let shard_tensor = self.tensor(py, &importer, view)?;
            let local_start = (left - *row_start) as isize;
            let local_end = (right - *row_start) as isize;
            let sliced = shard_tensor
                .bind(py)
                .get_item(pyo3::types::PySlice::new(py, local_start, local_end, 1))?
                .unbind();
            parts.push(sliced);
            covered = right;
        }
        if covered != range.end {
            return Err(crate::client::error(DataFlowError::Invalid(
                "sharded tmp range exceeds available shards".into(),
            )));
        }
        let first_device = parts[0].bind(py).getattr("device")?;
        let first_type: String = first_device.getattr("type")?.extract()?;
        let target_device = if first_type == "cuda" || first_type == "npu" {
            torch.call_method1(
                "device",
                (format!("{first_type}:{}", self.plan.worker_device_ordinal),),
            )?
        } else {
            first_device
        };
        if parts.len() == 1 {
            let single = parts.pop().unwrap();
            let bound = single.bind(py);
            if bound.getattr("device")?.eq(&target_device)? {
                return Ok(single);
            }
            let kwargs = PyDict::new(py);
            kwargs.set_item("non_blocking", true)?;
            return Ok(bound.call_method("to", (&target_device,), Some(&kwargs))?.unbind());
        }
        let mut aligned = Vec::with_capacity(parts.len());
        for part in parts {
            let bound = part.bind(py);
            if bound.getattr("device")?.eq(&target_device)? {
                aligned.push(part);
            } else {
                let kwargs = PyDict::new(py);
                kwargs.set_item("non_blocking", true)?;
                aligned.push(
                    bound
                        .call_method("to", (&target_device,), Some(&kwargs))?
                        .unbind(),
                );
            }
        }
        let list = PyList::new(py, aligned)?;
        Ok(torch.call_method1("cat", (list, 0))?.unbind())
    }

    fn input(
        &self,
        py: Python<'_>,
        importer: &Bound<'_, PyAny>,
        tree: &InputTree,
    ) -> PyResult<Py<PyAny>> {
        match tree {
            InputTree::Literal(value) => Ok(crate::value::project(py, value)?.unbind()),
            InputTree::Tensor(view) => self.tensor(py, importer, view),
            InputTree::InlineTensor { dtype, shape, bytes } => {
                let torch = py.import("torch")?;
                let torch_dtype = match dtype.as_str() {
                    "bool" => torch.getattr("bool")?,
                    "u8" => torch.getattr("uint8")?,
                    "i8" => torch.getattr("int8")?,
                    "i16" => torch.getattr("int16")?,
                    "i32" => torch.getattr("int32")?,
                    "i64" => torch.getattr("int64")?,
                    "f16" => torch.getattr("float16")?,
                    "bf16" => torch.getattr("bfloat16")?,
                    "f32" => torch.getattr("float32")?,
                    "f64" => torch.getattr("float64")?,
                    other => return Err(PyValueError::new_err(format!("unsupported inline tensor dtype {other:?}"))),
                };
                let py_bytes = pyo3::types::PyBytes::new(py, bytes);
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", torch_dtype)?;
                let flat = torch.call_method("frombuffer", (py_bytes,), Some(&kwargs))?;
                let cloned = flat.call_method0("clone")?;
                Ok(cloned.call_method1("reshape", (shape.clone(),))?.unbind())
            }
            InputTree::ShardedTensor { shape, shards } => {
                let total_rows = shape.first().copied().unwrap_or(0);
                self.materialize_sharded_range(py, shards, 0..total_rows)
            }
            InputTree::Array(values) => Ok(PyList::new(
                py,
                values
                    .iter()
                    .map(|value| self.input(py, importer, value))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any()
            .unbind()),
            InputTree::Object(values) => {
                let result = PyDict::new(py);
                for (name, value) in values {
                    result.set_item(name, self.input(py, importer, value)?)?;
                }
                Ok(result.into_any().unbind())
            }
        }
    }

    /// Must run before the parent's physical checkpoint/fence and subsequent
    /// claim release/retirement. This function deliberately releases no claim.
    pub(crate) fn clear_compute_views(&mut self, py: Python<'_>) -> PyResult<()> {
        self.history.clear_numeric_views(py);
        if let Some(views) = self.views.take() {
            views.clear(py)?;
        }
        self.state = ProjectionState::Cleared;
        Ok(())
    }

    pub(crate) fn native_output_unconfirmed_owned(&self)->bool { !self.native_output_copies.lock().is_empty() }

    pub(crate) fn has_compute_views(&self) -> bool {
        self.views.is_some() || self.history.has_numeric_views()
    }

    /// The numerical boundary already cleared the exact shared containers, or
    /// preparation was never materialized. This performs no Python operation.
    pub(crate) fn confirm_compute_views_cleared_owned(&mut self) -> NativeResult<()> {
        if self.native_output_unconfirmed_owned() {return Err(DataFlowError::Quarantined("native numerical output copy remains unconfirmed".into()));}
        if self.has_compute_views() {
            return Err(DataFlowError::Busy(
                "numerical projection cleanup has not completed".into(),
            ));
        }
        self.state = ProjectionState::Cleared;
        Ok(())
    }

    /// Move, do not finish, the original claims into the parent's existing
    /// terminal drain. Caller must retain them through the physical fence.
    pub(crate) fn take_terminal_claims(&mut self) -> PyResult<Vec<PreparedTensorAccess>> {
        self.take_terminal_claims_owned()
            .map_err(crate::client::error)
    }
    pub(crate) fn take_terminal_claims_owned(&mut self) -> NativeResult<Vec<PreparedTensorAccess>> {
        if !matches!(self.state, ProjectionState::Cleared) {
            return Err(DataFlowError::Invalid(
                ("clear compute views before transferring terminal claims").into(),
            ));
        }
        let mut claims = std::mem::take(&mut self.claims)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        claims.extend(self.history.take_claims());
        Ok(claims)
    }
}

/// The shared numerical DLPack adapter; resource lookup/ownership remains on
/// the caller's original typed claim. This helper performs no MM IO.
pub(crate) fn materialize_tensor_view(
        py: Python<'_>, importer: &Bound<'_, PyAny>, grant: &NativeGrant,
        index: usize, spec: &TensorSpec,
    ) -> PyResult<Py<PyAny>> {
        let mut storage_spec = spec.clone();
        let float8 = match storage_spec.dtype {
            Dtype::Float8E4m3fn => Some("float8_e4m3fn"),
            Dtype::Float8E5m2 => Some("float8_e5m2"),
            _ => None,
        };
        if float8.is_some() {
            storage_spec.dtype = Dtype::U8;
        }
        let capsule = grant.dlpack_typed(py, index, &storage_spec)?;
        let tensor = importer.call1((capsule,))?;
        Ok(if let Some(dtype) = float8 {
            // Necessary numerical zero-copy dtype view, matching the original
            // grant_tensor adapter; no framework lifecycle callback occurs.
            tensor
                .call_method1("view", (py.import("torch")?.getattr(dtype)?,))?
                .unbind()
        } else {
            tensor.unbind()
        })
    }

pub(crate) fn clear_containers(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if let Ok(values) = value.downcast::<PyDict>() {
        for child in values.values().iter() {
            clear_containers(&child)?;
        }
        values.clear();
    } else if let Ok(values) = value.downcast::<PyList>() {
        for child in values.iter() {
            clear_containers(&child)?;
        }
        values.del_slice(0, values.len())?;
    }
    Ok(())
}

#[cfg(test)]
#[path="request_binding_tests.rs"]
mod tests;
