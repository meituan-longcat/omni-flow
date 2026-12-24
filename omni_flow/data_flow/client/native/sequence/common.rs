//! Shared PyO3 boundary helpers reused by native KV sequence bindings.

use pyo3::{
    exceptions::{PyTimeoutError, PyValueError},
    prelude::*,
};
use serde_json::json;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use crate::client::error;
use omni_flow_data_flow_v2::types::DataFlowError;

/// Parse an optional Python `timeout: float | None` into `Option<Duration>`.
pub(crate) fn parse_observation_timeout(timeout: Option<f64>) -> PyResult<Option<Duration>> {
    timeout
        .map(Duration::try_from_secs_f64)
        .transpose()
        .map_err(|_| PyValueError::new_err("invalid observation timeout"))
}

/// Observe an async future under an optional timeout and map IO/timeout errors
/// consistently for `KvFuture` and `SequenceFuture`.
pub(crate) async fn observe_with_timeout<T, E, F>(
    future: F,
    duration: Option<Duration>,
    timeout_message: &'static str,
    map_err: impl FnOnce(E) -> PyErr,
) -> PyResult<T>
where
    F: Future<Output = std::result::Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
{
    omni_native_runtime::io::observe(future, duration)
        .await
        .map_err(|e| error(DataFlowError::Io(e)))?
        .ok_or_else(|| PyTimeoutError::new_err(timeout_message))?
        .map_err(map_err)
}

/// Format lease close outcome JSON consistently across native sequence leases.
pub(crate) fn lease_close_json(released: bool) -> String {
    json!({"released": released, "delegated": !released}).to_string()
}

/// Aggregated preparation/cleanup error helper shared by native sequence paths.
pub(crate) struct PreparationFailure {
    pub(crate) errors: Vec<Arc<DataFlowError>>,
}
impl From<DataFlowError> for PreparationFailure {
    fn from(error: DataFlowError) -> Self {
        Self {
            errors: vec![Arc::new(error)],
        }
    }
}
impl From<Arc<DataFlowError>> for PreparationFailure {
    fn from(error: Arc<DataFlowError>) -> Self {
        Self {
            errors: vec![error],
        }
    }
}
impl PreparationFailure {
    pub(crate) fn into_native(mut self) -> DataFlowError {
        if !self.errors.is_empty()
            && self
                .errors
                .iter()
                .all(|error| matches!(&**error, DataFlowError::Cancelled))
        {
            return DataFlowError::Cancelled;
        }
        if self.errors.len() == 1 {
            match Arc::try_unwrap(self.errors.pop().unwrap()) {
                Ok(error) => return error,
                Err(error) => {
                    use DataFlowError::*;
                    let copied = match &*error {
                        Invalid(v) => Some(Invalid(v.clone())),
                        Exhausted(v) => Some(Exhausted(v.clone())),
                        Capacity(v) => Some(Capacity(v.clone())),
                        RemoteBusy(v) => Some(RemoteBusy(v.clone())),
                        DeviceCapacity(v) => Some(DeviceCapacity(v.clone())),
                        Busy(v) => Some(Busy(v.clone())),
                        Stale(v) => Some(Stale(v.clone())),
                        NotFound(v) => Some(NotFound(v.clone())),
                        MissingReplica => Some(MissingReplica),
                        Stopping => Some(Stopping),
                        Cancelled => Some(Cancelled),
                        Transfer(v) => Some(Transfer(v.clone())),
                        OperationFailed(v) => Some(OperationFailed(v.clone())),
                        Quarantined(v) => Some(Quarantined(v.clone())),
                        Metadata(v) => Some(Metadata(v.clone())),
                        Io(v) => Some(Io(match v.raw_os_error() {
                            Some(code) => std::io::Error::from_raw_os_error(code),
                            None => std::io::Error::new(v.kind(), v.to_string()),
                        })),
                        Protocol(_) => None,
                    };
                    if let Some(error) = copied {
                        return error;
                    }
                    self.errors.push(error);
                }
            }
        }
        let message = self
            .errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        if self
            .errors
            .iter()
            .all(|error| matches!(error.as_ref(), DataFlowError::Cancelled))
        {
            DataFlowError::Cancelled
        } else if self.errors.iter().all(|error| {
            matches!(
                error.as_ref(),
                DataFlowError::Exhausted(_) | DataFlowError::Cancelled
            )
        }) {
            DataFlowError::Exhausted(message)
        } else if self.errors.iter().all(|error| {
            matches!(
                error.as_ref(),
                DataFlowError::Exhausted(_)
                    | DataFlowError::OperationFailed(_)
                    | DataFlowError::Cancelled
            )
        }) {
            DataFlowError::OperationFailed(message)
        } else {
            DataFlowError::Quarantined(message)
        }
    }
}
