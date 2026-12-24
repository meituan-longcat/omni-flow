//! Shared protocol, runtime and business error carriers.

#[derive(Clone)]
pub struct SdkErrorPayload(std::sync::Arc<dyn std::any::Any + Send + Sync>);
impl SdkErrorPayload {
    pub fn new<T: std::any::Any + Send + Sync>(value: T) -> Self {
        Self(std::sync::Arc::new(value))
    }
    pub fn downcast_ref<T: std::any::Any>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}
impl std::fmt::Debug for SdkErrorPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SdkErrorPayload")
    }
}
impl PartialEq for SdkErrorPayload {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for SdkErrorPayload {}

#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum Error {
    #[error("protocol invariant: {0}")]
    Protocol(String),
    #[error("runtime invariant: {0}")]
    Runtime(String),
    #[error("{exception_type}: {message}")]
    Business {
        exception_type: String,
        message: String,
        traceback: String,
    },
    #[error("{message}")]
    Sdk {
        key: String,
        message: String,
        rpc: bool,
        detail: SdkErrorPayload,
        uncertain: bool,
        pending_delivery: bool,
    },
    #[error("capacity exceeded: {0}")]
    Capacity(String),
    #[error("graph already settled")]
    Settled,
    #[error("RPC timeout: {0}")]
    RpcTimeout(String),
    #[error("RPC capacity: {0}")]
    RpcBusy(String),
    #[error("RPC connection: {0}")]
    RpcConnection(String),
    #[error("resource busy: {0}")]
    ResourceBusy(String),
    #[error("delivery rejected before admission: {0}")]
    DeliveryRejected(String),
}

#[cfg(feature = "python")]
impl From<omni_flow_compute_entry::Error> for Error {
    fn from(error: omni_flow_compute_entry::Error) -> Self {
        match error {
            omni_flow_compute_entry::Error::Protocol(message) => Self::Protocol(message),
            omni_flow_compute_entry::Error::Runtime(message) => Self::Runtime(message),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
