//! Scheduler-thread byte ingress/DTO projection over original transport and PG.
use omni_flow_llm_engine::control_transport::{self, Request};
use omni_native_runtime::{
    bindings::{adapters::scheduler_transport::NativeSchedulerSocket, python::PythonBoundary as _},
    torch_collective::{CollectiveClient, Identity},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyCapsule},
};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};
#[pyclass(frozen)]
pub(crate) struct NativeRpcRequest {
    pub(crate) value: Request,
}
#[pymethods]
impl NativeRpcRequest {
    fn send_response(
        &self,
        py: Python<'_>,
        socket: &NativeSchedulerSocket,
        success: bool,
        message: String,
        stage_results: Option<Vec<Vec<u8>>>,
    ) -> PyResult<()> {
        let frames = control_transport::response(&self.value, success, message, stage_results)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let handle = socket.checked_handle()?;
        if handle.kind() != omni_native_runtime::io::scheduler_transport::Kind::Dealer {
            return Err(PyValueError::new_err(
                "RPC response requires the original duplex sender",
            ));
        }
        py.without_gil(|| omni_native_runtime::task::block_on(handle.send(frames)))
            .map_err(
                omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err,
            )
    }
    #[getter]
    fn rid(&self) -> Option<String> {
        self.value.rid.clone()
    }
    #[getter]
    fn http_worker_ipc(&self) -> Option<String> {
        self.value.http_worker_ipc.clone()
    }
    #[getter]
    fn method(&self) -> String {
        self.value.method.clone()
    }
    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::value::project(
            py,
            &self
                .value
                .parameters
                .clone()
                .map(serde_json::Value::Object)
                .unwrap_or(serde_json::Value::Null),
        )
        .map(Bound::unbind)
    }
    #[getter]
    fn rpc_correlation(&self, py: Python<'_>) -> Option<Py<PyBytes>> {
        self.value
            .correlation
            .as_ref()
            .map(|v| PyBytes::new(py, v).unbind())
    }
    #[getter]
    fn rpc_stage_local(&self) -> bool {
        self.value.stage_local
    }
}
#[pyclass(frozen)]
pub(crate) struct NativeSchedulerRpcIngress {
    pid: u32,
    thread: std::thread::ThreadId,
    identity: Identity,
    group: Option<CollectiveClient>,
    socket: Option<omni_native_runtime::io::scheduler_transport::Handle>,
    sequence: AtomicU64,
    poison: Mutex<Option<String>>,
    stage_local: bool,
}
const EMPTY_INGRESS_MAGIC: &[u8; 3] = b"OR0";
const EMPTY_INGRESS_LEN: usize = 8;

fn encode_empty_ingress_header(rank: usize, stage_local: bool) -> Option<Vec<u8>> {
    let rank = u32::try_from(rank).ok()?;
    let mut bytes = Vec::with_capacity(EMPTY_INGRESS_LEN);
    bytes.extend_from_slice(EMPTY_INGRESS_MAGIC);
    bytes.push(u8::from(stage_local));
    bytes.extend_from_slice(&rank.to_le_bytes());
    Some(bytes)
}

fn parse_empty_ingress_header(
    bytes: &[u8],
    expected_rank: usize,
    expected_stage_local: bool,
) -> Option<Result<(), &'static str>> {
    if !bytes.starts_with(EMPTY_INGRESS_MAGIC) {
        return None;
    }
    if bytes.len() != EMPTY_INGRESS_LEN {
        return Some(Err("RPC ingress original rank/stage contract differs"));
    }
    let stage_local = bytes[3];
    let peer_rank = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if stage_local != u8::from(expected_stage_local) || peer_rank != expected_rank {
        return Some(Err("RPC ingress original rank/stage contract differs"));
    }
    Some(Ok(()))
}

#[pymethods]
impl NativeSchedulerRpcIngress {
    #[new]
    #[pyo3(signature=(members,rank,socket=None,collective=None,stage_local=false))]
    fn new(
        py: Python<'_>,
        members: Vec<i64>,
        rank: usize,
        socket: Option<&NativeSchedulerSocket>,
        collective: Option<&Bound<'_, PyCapsule>>,
        stage_local: bool,
    ) -> PyResult<Self> {
        let identity = Identity { members, rank };
        identity
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if (rank == 0) != socket.is_some() {
            return Err(PyValueError::new_err(
                "RPC ingress must bind only its actual original group leader socket",
            ));
        }
        let group = match collective {
            Some(capsule) => {
                let service = omni_native_runtime::bindings::service_abi::import_capsule(capsule)?;
                let group = py
                    .without_gil(|| {
                        omni_native_runtime::task::block_on(CollectiveClient::bind(service))
                    })
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                if group.identity != identity {
                    return Err(PyValueError::new_err(
                        "RPC ingress original ProcessGroup differs",
                    ));
                }
                Some(group)
            }
            None if identity.members.len() == 1 => None,
            None => {
                return Err(PyValueError::new_err(
                    "RPC ingress requires the original native ProcessGroup",
                ))
            }
        };
        Ok(Self {
            pid: std::process::id(),
            thread: std::thread::current().id(),
            identity,
            group,
            socket: socket.map(NativeSchedulerSocket::handle),
            sequence: AtomicU64::new(0),
            poison: Mutex::new(None),
            stage_local,
        })
    }
    fn drain(&self, py: Python<'_>, limit: usize) -> PyResult<Vec<NativeRpcRequest>> {
        if self.pid != std::process::id() || self.thread != std::thread::current().id() {
            return Err(PyRuntimeError::new_err(
                "RPC ingress belongs to its original scheduler thread/process",
            ));
        }
        if let Some(error) = self.poison.lock().unwrap().clone() {
            return Err(PyRuntimeError::new_err(error));
        }
        let result = (|| {
            let (frames, failure) = match &self.socket {
                Some(socket) => match socket.drain(limit) {
                    Ok(frames) => (frames, None),
                    Err(error) => (vec![], Some(error)),
                },
                None => (vec![], None),
            };
            // TP=1 follows the same original socket FIFO without encoding a
            // synthetic collective. For TP>1, ALL ranks enter the checkpoint,
            // including a leader whose original socket observation failed.
            let frames = if self.group.is_some() {
                self.share_frames(py, frames, failure)?
            } else {
                if let Some(error) = failure {
                    return Err(error);
                }
                frames
            };
            frames
                .iter()
                .map(|frames| {
                    let request = control_transport::request(frames).map_err(|e| e.to_string())?;
                    if self.stage_local && (!request.stage_local || request.correlation.is_none()) {
                        return Err(
                            "stage RPC ingress requires original correlated stage-local request"
                                .into(),
                        );
                    }
                    Ok(NativeRpcRequest { value: request })
                })
                .collect::<Result<Vec<_>, String>>()
        })();
        result.map_err(|error| {
            let mut poison = self.poison.lock().unwrap();
            let error = poison.get_or_insert(error).clone();
            omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(error)
        })
    }
}
impl NativeSchedulerRpcIngress {
    fn gather(&self, py: Python<'_>, payload: &[u8]) -> Result<Vec<Vec<u8>>, String> {
        let sequence = self
            .sequence
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
            .map_err(|_| "RPC ingress sequence exhausted".to_owned())?;
        let group = self
            .group
            .as_ref()
            .ok_or("original RPC ProcessGroup absent")?;
        let rows = py
            .without_gil(|| {
                omni_native_runtime::task::block_on(group.all_gather_bytes(sequence, payload))
            })
            .map_err(|e| e.to_string())?;
        if rows.len() != self.identity.members.len() {
            return Err("RPC ingress omitted a participant".into());
        }
        Ok(rows)
    }
    fn share_frames(
        &self,
        py: Python<'_>,
        frames: Vec<Vec<Vec<u8>>>,
        failure: Option<String>,
    ) -> Result<Vec<Vec<Vec<u8>>>, String> {
        // Bound each ABI call, not the total ordered ingress batch. Group
        // replies contain every rank, including the length/header overhead.
        let budget =
            (omni_native_runtime::DEFAULT_MAX_FRAME_BYTES - 128) / self.identity.members.len() - 64;
        let header = if frames.is_empty() && failure.is_none() {
            encode_empty_ingress_header(self.identity.rank, self.stage_local)
        } else {
            None
        };
        let header = match header {
            Some(compact) => compact,
            None => {
                let header = serde_json::json!({"version":1,"rank":self.identity.rank,
                    "stage_local":self.stage_local,"count":frames.len(),"failure":failure});
                let header = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
                // Error strings originate in the native socket actor and are bounded
                // diagnostics. If serialization ever exceeds the group bound, send a
                // small FAILURE frame, never leave peers awaiting our collective.
                if header.len() <= budget {
                    header
                } else {
                    serde_json::to_vec(&serde_json::json!({
                    "version":1,"rank":self.identity.rank,"stage_local":self.stage_local,"count":0,
                    "failure":"RPC ingress diagnostic exceeds collective frame bound"}))
                    .map_err(|e| e.to_string())?
                }
            }
        };
        let peers = self.gather(py, &header)?;
        let mut count = None;
        let mut failures = vec![];
        for (rank, bytes) in peers.iter().enumerate() {
            if let Some(compact) = parse_empty_ingress_header(bytes, rank, self.stage_local) {
                compact?;
                if rank == 0 {
                    count = Some(0);
                }
                continue;
            }
            let peer: serde_json::Value =
                serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
            if peer["version"] != 1
                || peer["rank"] != rank
                || peer["stage_local"] != self.stage_local
            {
                return Err("RPC ingress original rank/stage contract differs".into());
            }
            let n = peer["count"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("RPC ingress count invalid")?;
            if rank == 0 {
                count = Some(n)
            } else if n != 0 {
                return Err("nonleader RPC ingress supplied requests".into());
            }
            if let Some(error) = peer["failure"].as_str() {
                failures.push(error.to_owned())
            }
        }
        if !failures.is_empty() {
            return Err(failures.join("; "));
        }
        let count = count.ok_or("RPC ingress original leader absent")?;
        let mut shared = Vec::new();
        for request in 0..count {
            let shape = if self.identity.rank == 0 {
                serde_json::to_vec(&frames[request].iter().map(Vec::len).collect::<Vec<_>>())
                    .map_err(|e| e.to_string())?
            } else {
                vec![]
            };
            let peers = self.gather(py, &shape)?;
            if peers.iter().skip(1).any(|p| !p.is_empty()) {
                return Err("nonleader RPC ingress supplied a shape".into());
            }
            let sizes: Vec<usize> = serde_json::from_slice(&peers[0]).map_err(|e| e.to_string())?;
            if !(1..=2).contains(&sizes.len())
                || (sizes.len() == 2 && sizes[0] != 8)
                || sizes
                    .iter()
                    .try_fold(0usize, |n, s| n.checked_add(*s))
                    .is_none_or(|n| n > omni_native_runtime::DEFAULT_MAX_FRAME_BYTES)
            {
                return Err("RPC ingress original multipart extent differs".into());
            }
            let mut message = Vec::new();
            for (part, size) in sizes.into_iter().enumerate() {
                let mut value = Vec::with_capacity(size);
                // Empty original frames are preserved without a fake payload.
                let mut offset = 0;
                while offset < size {
                    let length = budget.min(size - offset);
                    let local = if self.identity.rank == 0 {
                        &frames[request][part][offset..offset + length]
                    } else {
                        &[]
                    };
                    let peers = self.gather(py, local)?;
                    if peers[0].len() != length || peers.iter().skip(1).any(|p| !p.is_empty()) {
                        return Err("RPC ingress original ordered chunk differs".into());
                    }
                    value.extend_from_slice(&peers[0]);
                    offset += length;
                }
                message.push(value);
            }
            shared.push(message);
        }
        Ok(shared)
    }
}
pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_class::<NativeRpcRequest>()?;
    module.add_class::<NativeSchedulerRpcIngress>()
}

/// Sender receipt notification reuses the ORIGINAL async host's observation.
/// No new queue, thread, timer, request record or lifecycle authority.
struct ReceiptWake(omni_native_runtime::bindings::async_loop::NativeObservation);
impl std::task::Wake for ReceiptWake {
    fn wake(self: std::sync::Arc<Self>) {
        let _ = self.0.signal();
    }
    fn wake_by_ref(self: &std::sync::Arc<Self>) {
        let _ = self.0.signal();
    }
}
pub(super) fn arm_receipt(
    receipt: &mut omni_native_runtime::scheduler_transport::Receipt,
    progress: &omni_native_runtime::bindings::async_loop::NativeProgress,
) -> Result<omni_native_runtime::bindings::async_loop::NativeObservation, String> {
    let observation = progress.observe()?;
    let waker = std::task::Waker::from(std::sync::Arc::new(ReceiptWake(observation.clone())));
    if receipt.observe_with_waker(&waker).is_some() {
        observation.signal()?;
    }
    Ok(observation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_empty_ingress_header_validates_rank_stage_and_length() {
        let hdr = encode_empty_ingress_header(3, true).unwrap();
        assert_eq!(hdr.len(), EMPTY_INGRESS_LEN);
        assert!(matches!(parse_empty_ingress_header(&hdr, 3, true), Some(Ok(()))));
        assert!(matches!(parse_empty_ingress_header(&hdr, 2, true), Some(Err(_))));
        assert!(matches!(parse_empty_ingress_header(&hdr, 3, false), Some(Err(_))));
        assert!(matches!(parse_empty_ingress_header(b"OR0\x01", 0, true), Some(Err(_))));
        assert!(parse_empty_ingress_header(b"{\"version\":1}", 0, true).is_none());
    }
}
