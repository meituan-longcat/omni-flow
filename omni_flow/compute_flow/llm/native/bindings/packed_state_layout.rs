//! PyO3 bindings exposing packed-state transform planning and staged preload
//! schedule compilation.
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
pub(crate) fn plan_packed_state_transform(
    sources_json: String,
    targets_json: String,
) -> PyResult<String> {
    let sources: Vec<omni_flow_data_flow_v2::core::memory::PackedContainerManifest> =
        serde_json::from_str(&sources_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let targets: Vec<omni_flow_data_flow_v2::core::memory::PackedContainerManifest> =
        serde_json::from_str(&targets_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let plan = omni_flow_data_flow_v2::core::memory::plan_packed_transform(&sources, &targets)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    serde_json::to_string(&plan).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (sources_json, field_align_bytes=16, container_align_bytes=4096))]
pub(crate) fn derive_canonical_packed_state(
    sources_json: String,
    field_align_bytes: usize,
    container_align_bytes: usize,
) -> PyResult<String> {
    let sources: Vec<omni_flow_data_flow_v2::core::memory::PackedContainerManifest> =
        serde_json::from_str(&sources_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let manifest = omni_flow_data_flow_v2::core::memory::derive_canonical_manifest(
        &sources,
        field_align_bytes,
        container_align_bytes,
    )
    .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    serde_json::to_string(&manifest).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (rank, container_prefix, policy_json, fields_json, field_align_bytes=16, container_align_bytes=4096))]
pub(crate) fn pack_linear_layer_groups(
    rank: u32,
    container_prefix: String,
    policy_json: String,
    fields_json: String,
    field_align_bytes: usize,
    container_align_bytes: usize,
) -> PyResult<String> {
    let policy: omni_flow_data_flow_v2::core::memory::LinearPackingPolicy =
        serde_json::from_str(&policy_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fields: Vec<omni_flow_data_flow_v2::core::memory::LayeredFieldInput> =
        serde_json::from_str(&fields_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let containers = omni_flow_data_flow_v2::core::memory::pack_layered_containers(
        rank,
        &container_prefix,
        &policy,
        &fields,
        field_align_bytes,
        container_align_bytes,
    )
    .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    serde_json::to_string(&containers).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (sources_json, targets_json, allow_target_subset=false))]
pub(crate) fn plan_grouped_packed_state_transform(
    sources_json: String,
    targets_json: String,
    allow_target_subset: bool,
) -> PyResult<String> {
    let sources: Vec<omni_flow_data_flow_v2::core::memory::IndexedPackedContainer> =
        serde_json::from_str(&sources_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let targets: Vec<omni_flow_data_flow_v2::core::memory::IndexedPackedContainer> =
        serde_json::from_str(&targets_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let plan = omni_flow_data_flow_v2::core::memory::plan_grouped_packed_transform(
        &sources,
        &targets,
        allow_target_subset,
    )
    .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    serde_json::to_string(&plan).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (parameter, revision, steps_json, stride=1))]
pub(crate) fn build_production_stage_schedule(
    parameter: String,
    revision: String,
    steps_json: String,
    stride: usize,
) -> PyResult<String> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RawStep {
        components: Vec<String>,
        #[serde(default)]
        terminal_chunk_only: bool,
    }
    let steps: Vec<RawStep> =
        serde_json::from_str(&steps_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let raw: Vec<(Vec<String>, bool)> = steps
        .into_iter()
        .map(|s| (s.components, s.terminal_chunk_only))
        .collect();
    let schedule = omni_flow_data_flow_v2::global_param::transfers::ProductionStageSchedule::from_ordered_steps(
        parameter,
        revision,
        raw,
        stride,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&schedule).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (target_json, schedule_json=None))]
pub(crate) fn target_uses_staged_preload(
    target_json: String,
    schedule_json: Option<String>,
) -> PyResult<bool> {
    let target: omni_flow_data_flow_v2::global_param::transfers::PreloadTarget =
        serde_json::from_str(&target_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    target
        .validate()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let schedule: Option<omni_flow_data_flow_v2::global_param::transfers::ProductionStageSchedule> =
        match schedule_json {
            Some(raw) => {
                let parsed: omni_flow_data_flow_v2::global_param::transfers::ProductionStageSchedule =
                    serde_json::from_str(&raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
                parsed
                    .validate(None)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Some(parsed)
            }
            None => None,
        };
    Ok(
        omni_flow_data_flow_v2::global_param::transfers::target_uses_staged_preload(
            &target,
            schedule.as_ref(),
        ),
    )
}
