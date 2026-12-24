//! Application composition: statically link selected examples into one SDK owner.
use omni_flow_control_core::{extensions, Result};

#[cfg(feature = "python")]
#[pyo3::pymodule]
fn _native(py: pyo3::Python<'_>, module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    #[cfg(feature = "benchmark")]
    use pyo3::types::PyModuleMethods;
    static REGISTERED: std::sync::OnceLock<Result<()>> = std::sync::OnceLock::new();
    REGISTERED.get_or_init(|| {
        #[cfg(feature = "benchmark")]
        omni_flow_framework_benchmark::register(extensions::linked_registry())?;
        omni_flow_personaplex_entry::register(extensions::linked_registry())?;
        omni_flow_bagel_entry::register(extensions::linked_registry())?;
        omni_flow_lance_entry::register(extensions::linked_registry())?;
        omni_flow_solar_h3_entry::register(extensions::linked_registry())?;
        omni_flow_lingbot_world_entry::register(extensions::linked_registry())?;
        omni_flow_minimax_h3_entry::register(extensions::linked_registry())?;
        omni_flow_openvla_entry::register(extensions::linked_registry())?;
        omni_flow_cosmos3_entry::register(extensions::linked_registry())?;
        omni_flow_minicpmo_entry::register(extensions::linked_registry())?;
        omni_flow_smolvla_entry::register(extensions::linked_registry())?;
        omni_flow_whisper_entry::register(extensions::linked_registry())?;
        omni_flow_hunyuan_entry::register(extensions::linked_registry())?;
        omni_flow_longcat_next_entry::register(extensions::linked_registry())?;
        omni_flow_qwen3_asr_entry::register(extensions::linked_registry())?;
        omni_flow_qwen3_omni_entry::register(extensions::linked_registry())?;
        omni_flow_qwen3_tts_entry::register(extensions::linked_registry())?;
        omni_flow_fish_speech_entry::register(extensions::linked_registry())?;
        omni_flow_deepseek_v41_flash_entry::register(extensions::linked_registry())?;
        Ok(())
    })
        .as_ref().map_err(|e|pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    omni_flow_control_bindings::register_python(py, module)?;
    #[cfg(feature = "benchmark")]
    module.add_function(pyo3::wrap_pyfunction!(benchmark_empty_service, module)?)?;
    Ok(())
}

#[cfg(all(feature = "python", feature = "benchmark"))]
#[pyo3::pyfunction]
fn benchmark_empty_service(py: pyo3::Python<'_>) -> pyo3::PyResult<pyo3::Bound<'_, pyo3::types::PyCapsule>> {
    let service = omni_native_runtime::service_abi::ExportedService::new(
        std::sync::Arc::new(omni_flow_framework_benchmark::EmptyService::default()));
    pyo3::types::PyCapsule::new_with_destructor(py, service,
        Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
        |service, _| omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
}
