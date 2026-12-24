//! Opaque asynchronous business callbacks on the original RPC receipt queue.
//! Resource endpoints use their typed native ABI, never this adapter. Python
//! runs only the actual business coroutine and its opaque value codec. The
//! codec stays on the original numerical host, preserving thread/CUDA context.
use omni_native_runtime::{
    bindings::{
        async_loop::{NativeObservation, NativeProgress},
        python::{capture_error, PythonBoundary as _},
    },
    io::receipt::Receipt,
};
use pyo3::{prelude::*, types::PyBytes};
use std::sync::{Arc, Mutex};

pub(super) struct Outcome {
    pub stage: Option<Vec<u8>>,
    pub failure: Option<String>,
    pub unknown: Option<String>,
    _error: Option<PyErr>,
}
enum Encoding {
    Pending,
    Encoding,
    Ready(Arc<Outcome>),
}
pub(super) struct BusinessCompletion {
    receipt: Option<Receipt<Arc<PyResult<Py<PyAny>>>>>,
    notification: Option<NativeObservation>,
    stage_local: bool,
    // Only a once-only business value projection; no IO/resource truth lives
    // here. The original callback/result stays on the same original RPC Entry.
    encoded: Mutex<Encoding>,
}
fn failure(py: Python<'_>, error: PyErr, forced_unknown: bool) -> Outcome {
    let error = capture_error(error);
    let classification = crate::endpoint_completion::numerical_error_unconfirmed(py, Some(&error));
    let message = omni_native_runtime::bindings::python::error_diagnostic(py, &error, &[]);
    let unknown = if forced_unknown {
        Some(message.clone())
    } else {
        match classification {
            Ok(false) => None,
            Ok(true) => Some(message.clone()),
            Err(diagnostic) => Some(format!(
                "business physical outcome classification failed: {diagnostic}; {message}"
            )),
        }
    };
    Outcome {
        stage: None,
        failure: Some(message),
        unknown,
        _error: Some(error),
    }
}
impl BusinessCompletion {
    /// Failed observer setup remains a ready Unknown row in the original peer
    /// agreement. Poisoning early would strand other ranks in their collective.
    pub(super) fn unconfirmed(py: Python<'_>, error: PyErr) -> Self {
        Self {
            receipt: None,
            notification: None,
            stage_local: false,
            encoded: Mutex::new(Encoding::Ready(Arc::new(failure(py, error, true)))),
        }
    }
    pub(super) fn capture(
        py: Python<'_>,
        progress: &NativeProgress,
        task: &Bound<'_, PyAny>,
        stage_local: bool,
    ) -> PyResult<Self> {
        let original = progress.retain_business(py, task)?;
        let notification = progress
            .observe()
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        let signal = notification.clone();
        let (producer, pending) = omni_native_runtime::promise::promise();
        // Store result before signalling the original compute host. No codec,
        // GPU work or framework Python continuation runs on this native worker.
        omni_native_runtime::task::Task::try_spawn_background(async move {
            producer.resolve(Arc::new(original.join().await));
            let _ = signal.signal();
        })
        .map_err(|error| {
            omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(error)
        })?;
        Ok(Self {
            receipt: Some(Receipt::new(pending)),
            notification: Some(notification),
            stage_local,
            encoded: Mutex::new(Encoding::Pending),
        })
    }
    pub(super) fn ready(&self, py: Python<'_>) -> PyResult<Option<Arc<Outcome>>> {
        {
            let state = self.encoded.lock().unwrap();
            if let Encoding::Ready(value) = &*state {
                return Ok(Some(value.clone()));
            }
        }
        let receipt = self.receipt.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("business receipt is absent")
        })?;
        let raw = py
            .without_gil(|| omni_native_runtime::task::block_on(receipt.observe(false)))
            .map_err(|error| {
                omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                    error.to_string(),
                )
            })?;
        let Some(raw) = raw else {
            return Ok(None);
        };
        let reentrant = {
            let mut state = self.encoded.lock().unwrap();
            match &*state {
                Encoding::Ready(value) => return Ok(Some(value.clone())),
                Encoding::Encoding => true,
                Encoding::Pending => {
                    *state = Encoding::Encoding;
                    false
                }
            }
        };
        let outcome = if reentrant {
            failure(
                py,
                omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                    "business result codec reentered its original completion",
                ),
                true,
            )
        } else {
            match raw.as_ref() {
                Err(error) => failure(py, error.clone_ref(py), false),
                Ok(value) => {
                    let stage = if self.stage_local {
                        py.import("pickle")
                            .and_then(|codec| codec.call_method1("dumps", (value.bind(py),)))
                            .and_then(|value| Ok(value.downcast::<PyBytes>()?.as_bytes().to_vec()))
                            .map(Some)
                    } else {
                        Ok(None)
                    };
                    match stage {
                        Ok(stage) => Outcome {
                            stage,
                            failure: None,
                            unknown: None,
                            _error: None,
                        },
                        Err(error) => failure(py, error, false),
                    }
                }
            }
        };
        let outcome = Arc::new(outcome);
        let selected = {
            let mut state = self.encoded.lock().unwrap();
            // A reentrant observer may already have recorded Unknown. Never
            // overwrite that observation with the outer codec's later success.
            if let Encoding::Ready(prior) = &*state {
                prior.clone()
            } else {
                *state = Encoding::Ready(outcome.clone());
                outcome.clone()
            }
        };
        drop(outcome);
        if let Some(notification) = &self.notification {
            notification.observed();
        }
        Ok(Some(selected))
    }
}

/// Gather opaque business values without multiplying them into JSON integer
/// arrays or exceeding the shared service frame bound. All ranks first agree
/// exact lengths, then use the same original group's sequence for each chunk.
/// This is transport framing, not another RPC/resource lifetime authority.
pub(super) fn gather_values(
    owner: &super::NativeRpcCompletions,
    py: Python<'_>,
    order: u64,
    value: &[u8],
) -> PyResult<Vec<Vec<u8>>> {
    let layouts = owner.exchange(
        py,
        "business-stage-layout",
        serde_json::json!({"order":order,"bytes":value.len()}),
    )?;
    let mut lengths = Vec::with_capacity(layouts.len());
    for layout in layouts {
        if layout.get("order").and_then(serde_json::Value::as_u64) != Some(order) {
            return Err(owner.poison("business result layout identity differs".into()));
        }
        let length = layout
            .get("bytes")
            .and_then(serde_json::Value::as_u64)
            .and_then(|length| usize::try_from(length).ok())
            .ok_or_else(|| owner.poison("business result length is invalid".into()))?;
        lengths.push(length);
    }
    if lengths.get(owner.rank).copied() != Some(value.len()) {
        return Err(owner.poison("business result local layout changed".into()));
    }
    let Some(group) = &owner.collective else {
        return Ok(vec![value.to_vec()]);
    };
    let chunk = omni_native_runtime::DEFAULT_MAX_FRAME_BYTES
        .checked_sub(6)
        .and_then(|size| size.checked_div(owner.members))
        .and_then(|size| size.checked_sub(32))
        .filter(|size| *size > 0)
        .ok_or_else(|| {
            owner.poison("business collective frame cannot fit original group".into())
        })?;
    let mut output = (0..lengths.len()).map(|_| Vec::new()).collect::<Vec<_>>();
    let largest = lengths.iter().copied().max().unwrap_or(0);
    for offset in (0..largest).step_by(chunk) {
        let mut frame = Vec::new();
        frame.extend_from_slice(&order.to_le_bytes());
        frame.extend_from_slice(&(offset as u64).to_le_bytes());
        frame.extend_from_slice(&(value.len() as u64).to_le_bytes());
        if offset < value.len() {
            frame.extend_from_slice(&value[offset..value.len().min(offset.saturating_add(chunk))]);
        }
        let sequence = owner
            .sequence
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rows = py
            .without_gil(|| {
                omni_native_runtime::task::block_on(group.all_gather_bytes(sequence, &frame))
            })
            .map_err(|error| owner.poison(error.to_string()))?;
        if rows.len() != lengths.len() {
            return Err(owner.poison("business result chunk omitted a rank".into()));
        }
        for (rank, row) in rows.into_iter().enumerate() {
            let expected = lengths[rank].saturating_sub(offset).min(chunk);
            if row.len() != 24 + expected
                || row[..8] != order.to_le_bytes()
                || row[8..16] != (offset as u64).to_le_bytes()
                || row[16..24] != (lengths[rank] as u64).to_le_bytes()
            {
                return Err(
                    owner.poison("business result chunk identity, offset or size differs".into())
                );
            }
            output[rank].extend_from_slice(&row[24..]);
        }
    }
    Ok(output)
}
