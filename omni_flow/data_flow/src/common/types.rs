use serde::{Deserialize, Serialize};
use thiserror::Error;

pub type PageId = u64;

#[derive(Debug, Error)]
pub enum DataFlowError {
    #[error("invalid request: {0}")] Invalid(String),
    #[error("resource exhausted: {0}")] Exhausted(String),
    /// Retry on the owning resource's capacity signal, not on every poll.
    #[error("resource capacity unavailable: {0}")] Capacity(String),
    /// Peer explicitly declined before exporting an IO capability. Safe to
    /// retry the same snapshot after bounded backoff, unlike EOF or IO errors.
    #[error("remote admission busy: {0}")] RemoteBusy(String),
    #[error("device execution capacity unavailable")] DeviceCapacity(crate::memory::CapacityTicket),
    #[error("resource busy: {0}")] Busy(String),
    #[error("stale transaction: {0}")] Stale(String),
    #[error("not found: {0}")] NotFound(String),
    /// Exact published replica absent at a read-only acquisition preflight.
    /// This is not an absent logical session and must not trigger create-on-miss.
    #[error("required page replica is unavailable")] MissingReplica,
    #[error("engine is stopping")]
    Stopping,
    #[error("operation cancelled before publication")]
    Cancelled,
    #[error("transfer failed: {0}")] Transfer(String),
    /// An observed operation failed after confirmed physical completion.
    /// Transport errors and missing/quarantined receipts never use this variant.
    #[error("operation failed after physical completion: {0}")] OperationFailed(String),
    #[error("physical allocation quarantined: {0}")] Quarantined(String),
    #[error("metadata validation/availability failure: {0}")] Metadata(String),
    #[error("I/O error: {0}")] Io(#[from] std::io::Error),
    #[error("protocol error: {0}")] Protocol(#[from] serde_json::Error),
}
pub type Result<T> = std::result::Result<T, DataFlowError>;

impl DataFlowError {
    /// Preserve the daemon's typed terminal result across both ordinary RPC
    /// and capability handshakes. In particular cancellation is not an IO fault.
    pub fn from_wire(kind:&str,message:String)->Self {
        match kind {
            "invalid"=>Self::Invalid(message),"exhausted"=>Self::Exhausted(message),
            "capacity"=>Self::Capacity(message),"busy"=>Self::Busy(message),
            "remote_busy"=>Self::RemoteBusy(message),"stale"=>Self::Stale(message),
            "not_found"=>Self::NotFound(message),"cancelled"=>Self::Cancelled,
            "stopping"=>Self::Stopping,"quarantined"=>Self::Quarantined(message),
            "operation_failed"=>Self::OperationFailed(message),
            "missing_replica"=>Self::MissingReplica,
            "metadata"=>Self::Metadata(message),_=>Self::Transfer(format!("{kind}: {message}")),
        }
    }
}

impl From<crate::core::memory::ArenaError> for DataFlowError {
    fn from(error: crate::core::memory::ArenaError) -> Self {
        use crate::core::memory::ArenaError::*;
        let text = error.to_string();
        match error {
            Invalid => Self::Invalid(text), Capacity => Self::Capacity(text), Exhausted => Self::Exhausted(text),
            Stale => Self::Stale(text), Busy => Self::Busy(text), Quarantined => Self::Quarantined(text),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferKind { Demand, Upload, Preload, Offload }

impl TransferKind {
    pub(crate) fn rank(self) -> u8 {
        match self { Self::Demand => 4, Self::Upload => 3, Self::Preload => 2, Self::Offload => 1 }
    }
}

/// Maximum registered components shared by resource contracts and service ingress.
pub const MAX_MODEL_COMPONENTS: usize = 256;

#[path="packed_i128.rs"]
pub mod packed_i128;
