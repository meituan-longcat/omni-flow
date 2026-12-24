//! Scheduler-thread observation of original native RPC receipts. This queue
//! owns delivery order only; grants and physical truth remain on each receipt.
use crate::endpoint_completion::NativeEndpointCompletion;
#[path="rpc_dispatch.rs"]
mod dispatch;
#[path="rpc_business.rs"]
mod business;
use omni_native_runtime::{
    bindings::{adapters::zmq_rpc::NativeRpcUnconfirmed, python::PythonBoundary as _},
    torch_collective::CollectiveClient,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyCapsule, PyList},
};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    order: u64,
    method: String,
    correlation: Option<Vec<u8>>,
    parameters: serde_json::Value,
    stage_local: bool,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    identity: Identity,
    ready: bool,
    unknown: Option<String>,
    failure: Option<String>,
    business: bool,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    version: u32,
    sequence: u64,
    rank: usize,
    rows: Vec<Observation>,
}
struct Entry {
    identity: Identity,
    request: Py<PyAny>,
    completion: Option<dispatch::RetainedCompletion>,
    // Original accepted business task survives even if attaching its native
    // observation fails. Unknown cannot drop the callback/resource projection.
    business_task: Option<Py<PyAny>>,
    /// Only the synchronous original dispatch stack may hold this phase.
    /// No resource/completion truth is inferred from it.
    invoking: bool,
    delivering: bool,
    transport_accepted: bool,
    route: omni_flow_llm_engine::control_transport::Request,
    delivery: Option<omni_native_runtime::scheduler_transport::Receipt>,
    delivery_failure: Option<String>,
    delivery_notify: Option<omni_native_runtime::bindings::async_loop::NativeObservation>,
}
#[derive(Default)]
struct State {
    entries: Vec<Entry>,
    poison: Option<String>,
    observing: bool,
    observation_failure: Option<String>,
    closed: bool,
    sender_bound: bool,
    progress: Option<omni_native_runtime::bindings::async_loop::NativeProgress>,
    sender: Option<omni_native_runtime::scheduler_transport::Client>,
    declarations: std::collections::BTreeMap<String, String>,
    native_bindings: Option<std::collections::BTreeMap<String, dispatch::BoundEndpoint>>,
}

#[pyclass(frozen)]
pub(crate) struct NativeRpcCompletions {
    pid: u32,
    thread: std::thread::ThreadId,
    state: Mutex<State>,
    collective: Option<CollectiveClient>,
    members: usize,
    rank: usize,
    pipeline_stages: usize,
    sequence: AtomicU64,
    next_order: AtomicU64,
}

fn agree(
    local: &Checkpoint,
    peers: &[Checkpoint],
    members: usize,
) -> Result<Vec<Option<Vec<String>>>, String> {
    if peers.len() != members {
        return Err("RPC agreement omitted a participant".into());
    }
    for (rank, peer) in peers.iter().enumerate() {
        if peer.version != 1
            || peer.sequence != local.sequence
            || peer.rank != rank
            || peer.rows.len() != local.rows.len()
            || peer
                .rows
                .iter()
                .zip(&local.rows)
                .any(|(a, b)| a.identity != b.identity || a.business != b.business)
        {
            return Err("RPC agreement sequence, rank or original cohort differs".into());
        }
    }
    (0..local.rows.len())
        .map(|index| {
            if peers.iter().any(|peer| !peer.rows[index].ready) {
                return Ok(None);
            }
            let unknown = peers
                .iter()
                .filter_map(|peer| peer.rows[index].unknown.as_deref())
                .collect::<Vec<_>>();
            if !unknown.is_empty() {
                return Err(format!(
                    "RPC physical completion unconfirmed: {}",
                    unknown.join("; ")
                ));
            }
            Ok(Some(
                peers
                    .iter()
                    .filter_map(|peer| peer.rows[index].failure.clone())
                    .collect(),
            ))
        })
        .collect()
}

impl NativeRpcCompletions {
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() || self.thread != std::thread::current().id() {
            return Err(PyRuntimeError::new_err(
                "RPC completions belong to the original scheduler thread/process",
            ));
        }
        if let Some(error) = &self.state.lock().unwrap().poison {
            return Err(NativeRpcUnconfirmed::new_err(error.clone()));
        }
        Ok(())
    }
    fn poison(&self, message: String) -> PyErr {
        let mut state = self.state.lock().unwrap();
        let retained = state.poison.get_or_insert(message).clone();
        NativeRpcUnconfirmed::new_err(retained)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn checkpoint(rank: usize, ready: bool) -> Checkpoint {
        Checkpoint {
            version: 1,
            sequence: 3,
            rank,
            rows: vec![Observation {
                identity: Identity {
                    order: 7,
                    method: "release".into(),
                    correlation: Some(vec![0; 8]),
                    parameters: serde_json::json!({"ticket":"original"}),
                    stage_local: true,
                },
                ready,
                unknown: None,
                failure: None,
                business: false,
            }],
        }
    }
    #[test]
    fn unknown_waits_for_peer_physical_receipt_then_poison() {
        let local = checkpoint(0, true);
        let mut a = checkpoint(0, true);
        a.rows[0].unknown = Some("observer lost".into());
        let b = checkpoint(1, false);
        assert_eq!(agree(&local, &[a, b], 2).unwrap(), vec![None]);
        let mut a = checkpoint(0, true);
        a.rows[0].unknown = Some("observer lost".into());
        assert!(agree(&local, &[a, checkpoint(1, true)], 2).is_err());
    }
    #[test]
    fn same_length_swapped_identity_cannot_ack() {
        let local = checkpoint(0, true);
        let mut peer = checkpoint(1, true);
        peer.rows[0].identity.parameters = serde_json::json!({"ticket":"another"});
        assert!(agree(&local, &[checkpoint(0, true), peer], 2).is_err());
        assert!(agree(&local, &[checkpoint(0, true), checkpoint(0, true)], 2).is_err());
    }
    #[test]
    fn business_and_native_receipts_cannot_share_an_ambiguous_cohort() {
        let local=checkpoint(0,true);
        let mut peer=checkpoint(1,true);
        peer.rows[0].business=true;
        assert!(agree(&local,&[checkpoint(0,true),peer],2).is_err());
    }
    #[test]
    fn settled_error_requires_every_original_participant_ready() {
        let local = checkpoint(0, true);
        let mut peer = checkpoint(1, true);
        peer.rows[0].failure = Some("numerical failure".into());
        assert_eq!(
            agree(&local, &[checkpoint(0, true), peer], 2).unwrap(),
            vec![Some(vec!["numerical failure".into()])]
        );
        assert!(agree(&local, &[checkpoint(0, true)], 2).is_err());
    }
}

impl NativeRpcCompletions {
    pub(super) fn is_leader(&self) -> bool {
        self.rank == 0
    }
    /// Serial checkpoints share the actual RPC ProcessGroup and its ordering.
    /// This is transport agreement, not another transaction/resource owner.
    pub(crate) fn exchange(
        &self,
        py: Python<'_>,
        domain: &str,
        value: serde_json::Value,
    ) -> PyResult<Vec<serde_json::Value>> {
        self.check()?;
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        let encoded=serde_json::to_vec(&serde_json::json!({"domain":domain,"sequence":sequence,"rank":self.rank,"value":value}))
            .map_err(|error|self.poison(error.to_string()))?;
        let peers = if let Some(group) = &self.collective {
            py.without_gil(|| {
                omni_native_runtime::task::block_on(group.all_gather_bytes(sequence, &encoded))
            })
            .map_err(|error| self.poison(error.to_string()))?
        } else {
            vec![encoded]
        };
        if peers.len() != self.members {
            return Err(self.poison("RPC checkpoint membership changed".into()));
        }
        peers
            .iter()
            .enumerate()
            .map(|(rank, bytes)| {
                let envelope: serde_json::Value = serde_json::from_slice(bytes)
                    .map_err(|error| self.poison(error.to_string()))?;
                if envelope["domain"] != domain
                    || envelope["sequence"] != sequence
                    || envelope["rank"] != rank
                {
                    return Err(self.poison("RPC checkpoint order or rank mismatch".into()));
                }
                envelope
                    .get("value")
                    .cloned()
                    .ok_or_else(|| self.poison("RPC checkpoint payload missing".into()))
            })
            .collect()
    }
}

#[pymethods]
impl NativeRpcCompletions {
    fn retained_admission_counts(&self) -> PyResult<(usize, usize)> {
        self.retained_admission_counts_owned()
    }
    fn declare_native_endpoint(&self, name: String, operation: String) -> PyResult<()> {
        self.declare_native_endpoint_owned(name, operation)
    }
    fn bind_native_endpoints(&self, py: Python<'_>, scheduler: &Bound<'_, PyAny>, stage_scope: &Bound<'_, PyAny>) -> PyResult<()> {
        self.bind_native_endpoints_owned(py, scheduler, stage_scope)
    }
    fn dispatch_native(&self, py: Python<'_>, scheduler: &Bound<'_, PyAny>, request: Py<PyAny>) -> PyResult<bool> {
        self.dispatch_native_owned(py, scheduler, request)
    }
    #[new]
    #[pyo3(signature=(members,rank,collective=None,*,pipeline_stages=1))]
    fn new(
        py: Python<'_>,
        members: Vec<i64>,
        rank: usize,
        collective: Option<&Bound<'_, PyCapsule>>,
        pipeline_stages: usize,
    ) -> PyResult<Self> {
        if pipeline_stages==0 {return Err(PyValueError::new_err("RPC pipeline stages must be positive"));}
        let expected = omni_native_runtime::torch_collective::Identity { members, rank };
        expected
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let collective = match collective {
            Some(capsule) => {
                let service = omni_native_runtime::bindings::service_abi::import_capsule(capsule)?;
                let value = py
                    .without_gil(|| {
                        omni_native_runtime::task::block_on(CollectiveClient::bind(service))
                    })
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                if value.identity != expected {
                    return Err(PyValueError::new_err(
                        "RPC collective differs from its original group",
                    ));
                }
                Some(value)
            }
            None if expected.members.len() == 1 => None,
            None => {
                return Err(PyValueError::new_err(
                    "multi-rank RPC requires its native original process group",
                ))
            }
        };
        Ok(Self {
            pid: std::process::id(),
            thread: std::thread::current().id(),
            state: Mutex::new(State::default()),
            collective,
            members: expected.members.len(),
            rank,
            pipeline_stages,
            sequence: AtomicU64::new(0),
            next_order: AtomicU64::new(0),
        })
    }
    #[pyo3(signature=(sender=None,progress=None))]
    fn bind_sender(
        &self,
        py: Python<'_>,
        sender: Option<&Bound<'_, PyCapsule>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.check()?;
        if (self.rank == 0) != sender.is_some() {
            return Err(PyValueError::new_err(
                "RPC sender must bind the original ingress group leader endpoint",
            ));
        }
        let sender = sender
            .map(|capsule| omni_native_runtime::bindings::service_abi::import_capsule(capsule))
            .transpose()?;
        let sender = sender
            .map(|service| {
                py.without_gil(|| {
                    omni_native_runtime::task::block_on(
                        omni_native_runtime::scheduler_transport::Client::bind(service),
                    )
                })
            })
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if sender.as_ref().is_some_and(|sender| {
            sender.kind != omni_native_runtime::io::scheduler_transport::Kind::Dealer
        }) {
            return Err(PyValueError::new_err(
                "RPC responses require the original duplex DEALER sender",
            ));
        }
        let mut state = self.state.lock().unwrap();
        if state.sender_bound || !state.entries.is_empty() {
            return Err(PyValueError::new_err(
                "RPC sender must bind once before endpoint admission",
            ));
        }
        state.progress = progress
            .map(omni_native_runtime::bindings::async_loop::native_progress)
            .transpose()?;
        state.sender = sender;
        state.sender_bound = true;
        Ok(())
    }
    /// Drive native acceptance receipts on the original entries. No Python
    /// response class/codec/socket call and no new endpoint transaction map.
    pub(crate) fn deliver_ready_owned(&self, py: Python<'_>) -> PyResult<()> {
        let _observation = self.begin_observation()?;
        self.check()?;
        let pending = {
            let mut state = self.state.lock().unwrap();
            if !state.sender_bound {
                return Err(PyRuntimeError::new_err("RPC native sender is not bound"));
            }
            state.entries.iter_mut().filter(|entry|entry.delivering).map(|entry| {
                let result=if let Some(error)=&entry.delivery_failure {Some(Err(omni_native_runtime::scheduler_transport::Failure::unknown(error)))}else{match entry.delivery.as_mut(){Some(receipt)=>receipt.observe(),None if self.rank!=0=>Some(Ok(())),None=>Some(Err(omni_native_runtime::scheduler_transport::Failure::unknown("original RPC sender receipt absent")))}};
                if result.is_some() {if let Some(observation)=entry.delivery_notify.take() {observation.observed();}}
                serde_json::json!({"order":entry.identity.order,"ready":result.is_some(),"failure":result.and_then(Result::err).map(|e|e.to_string())})
            }).collect::<Vec<_>>()
        };
        if !pending.is_empty() {
            let peers =
                self.exchange(py, "rpc.transport-acceptance", serde_json::json!(pending))?;
            let mut completed = vec![];
            for (index, row) in pending.iter().enumerate() {
                for peer in &peers {
                    let other = peer
                        .as_array()
                        .filter(|v| v.len() == pending.len())
                        .and_then(|v| v.get(index))
                        .ok_or_else(|| self.poison("RPC delivery cohort differs".into()))?;
                    if other["order"] != row["order"] {
                        return Err(self.poison("RPC delivery original order differs".into()));
                    }
                }
                if peers.iter().any(|peer| peer[index]["ready"] != true) {
                    continue;
                }
                let errors = peers
                    .iter()
                    .filter_map(|peer| peer[index]["failure"].as_str())
                    .collect::<Vec<_>>();
                if !errors.is_empty() {
                    return Err(self.poison(format!(
                        "RPC transport acceptance unconfirmed: {}",
                        errors.join("; ")
                    )));
                }
                completed.push(
                    row["order"]
                        .as_u64()
                        .ok_or_else(|| self.poison("RPC delivery order missing".into()))?,
                );
            }
            for order in completed {
                {
                    let mut state = self.state.lock().unwrap();
                    let entry = state
                        .entries
                        .iter_mut()
                        .find(|e| e.identity.order == order)
                        .ok_or_else(|| {
                            NativeRpcUnconfirmed::new_err(
                                "original RPC receipt disappeared before accepted commit",
                            )
                        })?;
                    entry.transport_accepted = true;
                }
                self.delivered(order)?;
            }
            if self
                .state
                .lock()
                .unwrap()
                .entries
                .iter()
                .any(|entry| entry.delivering)
            {
                return Ok(());
            }
        }
        // Native core retains the original physical/cohort algorithm without
        // constructing a Python stage list and immediately extracting it again.
        let rows = self.ready_in_observation(py)?;
        if rows.is_empty() {
            return Ok(());
        }
        let mut projected = Vec::with_capacity(rows.len());
        let result = (|| {
            for ReadyRpc {
                order,
                request: _request,
                success,
                message,
                stage,
            } in rows
            {
                let (route, sender) = {
                    let state = self.state.lock().unwrap();
                    let entry = state
                        .entries
                        .iter()
                        .find(|entry| entry.identity.order == order)
                        .ok_or_else(|| {
                            NativeRpcUnconfirmed::new_err(
                                "original RPC receipt disappeared before native send",
                            )
                        })?;
                    (entry.route.clone(), state.sender.clone())
                };
                let frames = omni_flow_llm_engine::control_transport::response(
                    &route, success, message, stage,
                )
                .map_err(crate::client::error)?;
                projected.push((order, sender, frames));
            }
            Ok::<_, PyErr>(())
        })();
        let local = result.as_ref().err().map(ToString::to_string);
        let peers = self.exchange(py, "rpc.response-projection", serde_json::json!(local))?;
        let errors = peers
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect::<Vec<_>>();
        if !errors.is_empty() {
            return Err(self.poison(format!(
                "RPC response projection unconfirmed: {}",
                errors.join("; ")
            )));
        }
        result?;
        // All encoding succeeded before the first frame is submitted.
        for (order, sender, frames) in projected {
            let receipt = sender.map(|sender| sender.submit(frames)).transpose();
            let mut state = self.state.lock().unwrap();
            let progress = state.progress.clone();
            let entry = state
                .entries
                .iter_mut()
                .find(|entry| entry.identity.order == order)
                .ok_or_else(|| {
                    NativeRpcUnconfirmed::new_err(
                        "original RPC receipt disappeared after native send",
                    )
                })?;
            match receipt {
                Ok(mut receipt) => {
                    if let (Some(receipt), Some(progress)) = (receipt.as_mut(), progress.as_ref()) {
                        match crate::scheduler_transport::arm_receipt(receipt, progress) {
                            Ok(observation) => entry.delivery_notify = Some(observation),
                            Err(error) => entry.delivery_failure = Some(error),
                        }
                    }
                    entry.delivery = receipt;
                }
                Err(error) => entry.delivery_failure = Some(error.to_string()),
            }
            // Local submission failure participates in the NEXT original
            // delivery checkpoint; never strand peers by exiting before it.
        }
        Ok(())
    }
    fn submit(&self,py:Python<'_>,request:Py<PyAny>,completion:Py<NativeEndpointCompletion>)->PyResult<()> {
        self.retain_receipt(py,request,Some(dispatch::RetainedCompletion::Python(completion)),false).map(|_|())
    }
    fn submit_business(&self,py:Python<'_>,request:Py<PyAny>,coroutine:Py<PyAny>)->PyResult<()> {
        let admission=(|| {
            self.check()?;
            let progress=self.state.lock().unwrap().progress.clone().ok_or_else(||
                NativeRpcUnconfirmed::new_err("business RPC requires its original native progress owner"))?;
            let order=self.retain_receipt(py,request,None,true)?;
            Ok::<_,PyErr>((progress,order))
        })();
        let (progress,order)=match admission {
            Ok(value)=>value,
            Err(error)=>{let _=coroutine.call_method0(py,"close");return Err(error);},
        };
        let stage_local={let state=self.state.lock().unwrap();
            state.entries.iter().find(|entry|entry.identity.order==order).unwrap().identity.stage_local};
        {
            let mut state=self.state.lock().unwrap();
            state.entries.iter_mut().find(|entry|entry.identity.order==order).unwrap()
                .business_task=Some(coroutine.clone_ref(py));
        }
        let completion=progress.submit_business_coroutine(py,coroutine).and_then(|task| {
            let prior={
                let mut state=self.state.lock().unwrap();
                let entry=state.entries.iter_mut().find(|entry|entry.identity.order==order)
                    .ok_or_else(||NativeRpcUnconfirmed::new_err("original business RPC admission disappeared"))?;
                entry.business_task.replace(task.clone_ref(py))
            };
            drop(prior); // Python finalizers cannot run under the RPC owner lock.
            business::BusinessCompletion::capture(py,&progress,task.bind(py),stage_local)
        });
        let completion=completion.unwrap_or_else(|error|business::BusinessCompletion::unconfirmed(py,error));
        let mut state=self.state.lock().unwrap();
        let entry=state.entries.iter_mut().find(|entry|entry.identity.order==order)
            .ok_or_else(||NativeRpcUnconfirmed::new_err("original business RPC admission disappeared"))?;
        entry.completion=Some(dispatch::RetainedCompletion::Business(std::sync::Arc::new(completion)));
        entry.invoking=false;Ok(())
    }
    #[getter]
    pub(crate) fn pending(&self) -> PyResult<bool> {
        self.check()?;
        Ok(!self.state.lock().unwrap().entries.is_empty())
    }

    /// Projection only: delivery acknowledgement is explicit after the actual
    /// transport accepts the response. A failed sender retains this receipt.
    fn ready(&self, py: Python<'_>) -> PyResult<Vec<(u64, Py<PyAny>, bool, String, Py<PyAny>)>> {
        self.ready_owned(py)?
            .into_iter()
            .map(|row| {
                let stage = match row.stage {
                    Some(stage) => {
                        PyList::new(py, stage.iter().map(|bytes| PyBytes::new(py, bytes)))?
                            .into_any()
                            .unbind()
                    }
                    None => py.None(),
                };
                Ok((row.order, row.request, row.success, row.message, stage))
            })
            .collect()
    }
    fn delivered(&self, order: u64) -> PyResult<()> {
        self.check()?;
        let removed = {
            let mut state = self.state.lock().unwrap();
            let bound = state.sender_bound;
            let index = state
                .entries
                .iter()
                .position(|entry| {
                    entry.identity.order == order
                        && entry.delivering
                        && (!bound || entry.transport_accepted)
                })
                .ok_or_else(|| {
                    PyValueError::new_err("RPC delivery has no original ready receipt")
                })?;
            state.entries.remove(index)
        };
        drop(removed);
        Ok(())
    }
    fn delivery_failed(&self, message: String) -> PyResult<()> {
        Err(self.poison(message))
    }
    pub(crate) fn close(&self) -> PyResult<()> {
        self.check()?;
        let mut state = self.state.lock().unwrap();
        if !state.entries.is_empty() {
            return Err(PyRuntimeError::new_err(
                "native RPC completions must drain before close",
            ));
        }
        state.closed = true;
        Ok(())
    }
}

/// Native delivery projection of original physical/outcome agreement. The
/// Python observer API projects this only when explicitly requested by SDKs.
struct ReadyRpc {
    order: u64,
    request: Py<PyAny>,
    success: bool,
    message: String,
    stage: Option<Vec<Vec<u8>>>,
}
impl NativeRpcCompletions {
    fn ready_owned(&self, py: Python<'_>) -> PyResult<Vec<ReadyRpc>> {
        let _observation = self.begin_observation()?;
        self.ready_in_observation(py)
    }
    fn ready_in_observation(&self, py: Python<'_>) -> PyResult<Vec<ReadyRpc>> {
        self.check()?;
        let snapshot = {
            let state = self.state.lock().unwrap();
            state
                .entries
                .iter()
                .map(|entry| {
                    (
                        entry.identity.clone(),
                        entry.request.clone_ref(py),
                        entry.completion.as_ref().map(|value| value.clone_ref(py)),
                        entry.delivering,
                    )
                })
                .collect::<Vec<_>>()
        };
        if snapshot.is_empty() {
            return Ok(vec![]);
        }
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        let mut rows = Vec::with_capacity(snapshot.len());
        let mut business_values = Vec::with_capacity(snapshot.len());
        for (identity, _, completion, delivering) in &snapshot {
            if *delivering {
                return Err(self.poison("previous RPC delivery was not acknowledged".into()));
            }
            let completion = completion.as_ref().ok_or_else(|| {
                self.poison("native RPC admission has no retained completion receipt".into())
            })?;
            let (ready,unknown,failure,business,stage)=match completion {
                dispatch::RetainedCompletion::Business(completion)=>match completion.ready(py) {
                    Ok(None)=>(false,None,None,true,None),
                    Ok(Some(outcome))=>(true,outcome.unknown.clone(),outcome.failure.clone(),true,outcome.stage.clone()),
                    Err(error)=>(true,Some(error.to_string()),None,true,None),
                },
                _=>{
                    let (ready, unknown, failure) = match completion.ready(py) {
                Ok(None) => (false, None, None),
                Ok(Some(outcome)) => {
                    let failure = outcome.failure();
                    let unknown = match outcome.unconfirmed(py) {
                        Ok(false) => None,
                        Ok(true) => Some(
                            failure
                                .clone()
                                .unwrap_or_else(|| "native receipt unconfirmed".into()),
                        ),
                        Err(error) => {
                            Some(format!("native receipt diagnostic unavailable: {error}"))
                        }
                    };
                    let failure = if identity.stage_local
                        && failure.is_none()
                        && !outcome.value(py).is_none(py)
                    {
                        Some("native stage-local management completion must return None".into())
                    } else {
                        failure
                    };
                    (true, unknown, failure)
                }
                Err(error) => (true, Some(error.to_string()), None),
            };
                    (ready,unknown,failure,false,None)
                }
            };
            business_values.push(stage);
            rows.push(Observation {identity:identity.clone(),ready,unknown,failure,business});
        }
        // A Python business codec/diagnostic can reenter the observer. The
        // inner call must not start another collective. Report its sticky
        // Unknown in THIS original round, even if the codec swallowed it.
        if let Some(error) = self.state.lock().unwrap().observation_failure.clone() {
            for row in &mut rows { row.unknown = Some(error.clone()); }
        }
        let local = Checkpoint {
            version: 1,
            sequence,
            rank: self.rank,
            rows,
        };
        let encoded = serde_json::to_vec(&local).map_err(|error| self.poison(error.to_string()))?;
        let peers = if let Some(group) = &self.collective {
            py.without_gil(|| {
                omni_native_runtime::task::block_on(group.all_gather_bytes(sequence, &encoded))
            })
            .map_err(|error| self.poison(error.to_string()))?
        } else {
            vec![encoded]
        };
        let peers = peers
            .iter()
            .map(|bytes| serde_json::from_slice::<Checkpoint>(bytes))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| self.poison(error.to_string()))?;
        let decisions = agree(&local, &peers, self.members).map_err(|error| self.poison(error))?;
        let mut output = vec![];
        for (index,((identity, request, completion, _), decision)) in snapshot.into_iter().zip(decisions).enumerate() {
            let Some(errors) = decision else {
                continue;
            };
            let success = errors.is_empty();
            let stage = if identity.stage_local && success {
                if matches!(completion,Some(dispatch::RetainedCompletion::Business(_))) {
                    // Opaque values are encoded exactly once at the business
                    // boundary. Gather only AFTER all original tasks and codec
                    // outcomes agree, never repeat reducers while peers wait.
                    let value=business_values[index].as_ref().ok_or_else(||self.poison("successful stage business completion omitted its value".into()))?;
                    Some(business::gather_values(self,py,identity.order,value)?)
                }else{
                    // Typed native management returns None without Python.
                    Some((0..self.members).map(|_| b"\x80\x04N.".to_vec()).collect())
                }
            } else {
                None
            };
            {
                let mut state = self.state.lock().unwrap();
                let entry = state
                    .entries
                    .iter_mut()
                    .find(|entry| entry.identity.order == identity.order)
                    .ok_or_else(|| {
                        NativeRpcUnconfirmed::new_err("original RPC receipt disappeared")
                    })?;
                entry.delivering = true;
            }
            output.push(ReadyRpc {
                order: identity.order,
                request,
                success,
                message: errors.join("; "),
                stage,
            });
        }
        Ok(output)
    }
}

impl NativeRpcCompletions {
    fn retain_receipt(&self,py:Python<'_>,request:Py<PyAny>,completion:Option<dispatch::RetainedCompletion>,invoking:bool)->PyResult<u64> {
        self.check()?;
        let value = request.bind(py);
        let order = self.next_order.fetch_add(1, Ordering::Relaxed);
        // The native ingress already owns its decoded Request. Keep that
        // representation instead of projecting parameters to Python and
        // immediately capturing the same JSON back into Rust.
        let native = value
            .extract::<PyRef<'_, crate::scheduler_transport::NativeRpcRequest>>()
            .ok()
            .map(|request| request.value.clone());
        let identity = if let Some(request) = &native {
            Identity {
                order,
                method: request.method.clone(),
                correlation: request.correlation.clone(),
                parameters: request
                    .parameters
                    .clone()
                    .map(serde_json::Value::Object)
                    .unwrap_or(serde_json::Value::Null),
                stage_local: request.stage_local,
            }
        } else {
            Identity {
                order,
                method: value.getattr("method")?.extract()?,
                correlation: value.getattr("rpc_correlation")?.extract()?,
                parameters: crate::value::capture(&value.getattr("parameters")?)?,
                stage_local: value.getattr("rpc_stage_local")?.extract()?,
            }
        };
        if identity
            .correlation
            .as_ref()
            .is_some_and(|bytes| bytes.len() != 8)
        {
            return Err(self.poison("native RPC receipt has invalid transport correlation".into()));
        }
        if invoking && self.pipeline_stages>1 && !identity.stage_local {
            return Err(PyValueError::new_err("pipeline RPC requires independent stage-local transport"));
        }
        let route = if let Some(route) = native {
            route
        } else {
            omni_flow_llm_engine::control_transport::Request {
                rid: value.getattr("rid")?.extract()?,
                http_worker_ipc: value.getattr("http_worker_ipc")?.extract()?,
                method: identity.method.clone(),
                parameters: identity.parameters.as_object().cloned(),
                correlation: identity.correlation.clone(),
                stage_local: identity.stage_local,
            }
        };
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Err(NativeRpcUnconfirmed::new_err(
                "RPC completion queue is closed",
            ));
        }
        state.entries.push(Entry {
            identity,
            request,
            completion,
            business_task: None,
            invoking,
            delivering: false,
            transport_accepted: false,
            route,
            delivery: None,
            delivery_failure: None,
            delivery_notify: None,
        });
        Ok(order)
    }
}


/// Stack-only observation exclusion. It owns no request, resource, receipt or
/// queue. A reentrant call records Unknown for the still-active original round.
struct ObservationGuard<'a>(&'a NativeRpcCompletions);
impl Drop for ObservationGuard<'_> {
    fn drop(&mut self) { self.0.state.lock().unwrap().observing = false; }
}
impl NativeRpcCompletions {
    fn reject_reentrant_observation(&self) -> PyResult<()> {
        self.check()?;
        let mut state = self.state.lock().unwrap();
        if state.observing {
            let message = state.observation_failure.get_or_insert_with(||
                "RPC completion observation reentered its original round".into()).clone();
            return Err(NativeRpcUnconfirmed::new_err(message));
        }
        Ok(())
    }
    fn begin_observation(&self) -> PyResult<ObservationGuard<'_>> {
        self.reject_reentrant_observation()?;
        self.state.lock().unwrap().observing = true;
        Ok(ObservationGuard(self))
    }
}
