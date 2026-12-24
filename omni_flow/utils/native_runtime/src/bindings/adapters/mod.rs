//! Optional external-protocol adapters, explicitly registered by their host.
pub mod readiness;
pub mod zmq_rpc;
pub mod scheduler_transport;
#[cfg(target_os = "linux")]
pub mod subprocess;

pub fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;
    module.add("DEFAULT_MAX_FRAME_BYTES", crate::DEFAULT_MAX_FRAME_BYTES)?;
    module.add_class::<readiness::NativeFdReadiness>()?;
    module.add_class::<zmq_rpc::NativeZmqRpc>()?;
    module.add_class::<scheduler_transport::NativeSchedulerSocket>()?;
    module.add("NativeRpcUnconfirmed", module.py().get_type::<zmq_rpc::NativeRpcUnconfirmed>())?;
    #[cfg(target_os = "linux")]
    subprocess::register(module)?;
    Ok(())
}
