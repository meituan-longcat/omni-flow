//! Transport observations live on each ORIGINAL embedding Entry. They confer
//! no MM authority; only Stage::Reply after the original close may be sent.
use super::*;
use omni_native_runtime::{
    io::scheduler_transport::Kind,
    scheduler_transport::{Client, Receipt},
};
#[derive(Default)]
pub(super) struct Delivery {
    pub started: bool,
    pub accepted: bool,
    receipt: Option<Receipt>,
    failure: Option<String>,
    key: Option<serde_json::Value>,
    notify: Option<omni_native_runtime::bindings::async_loop::NativeObservation>,
}
pub(super) struct Binding {
    sender: Option<Client>,
}
#[cfg(test)]
impl Binding {
    pub(super) fn observer_only() -> Self {
        Self { sender: None }
    }
}
fn group(
    control: &NativeEmbeddingControl,
    py: Python<'_>,
) -> PyResult<Py<crate::rpc_completions::NativeRpcCompletions>> {
    control
        .owner
        .collective
        .lock()
        .unwrap()
        .as_ref()
        .map(|g| g.clone_ref(py))
        .ok_or_else(|| PyRuntimeError::new_err("embedding original RPC collective is not bound"))
}
pub(super) fn bind(
    control: &NativeEmbeddingControl,
    py: Python<'_>,
    capsule: Option<&Bound<'_, pyo3::types::PyCapsule>>,
) -> PyResult<()> {
    control.owner.check()?;
    let group = group(control, py)?;
    let is_leader = group.borrow(py).is_leader();
    let multi_stage = control.owner.pipeline_stages.load(std::sync::atomic::Ordering::Relaxed) > 1;
    if (!is_leader && capsule.is_some()) || (is_leader && !multi_stage && capsule.is_none()) {
        return Err(PyValueError::new_err(
            "embedding sender must bind only the original ingress leader",
        ));
    }
    let client = capsule
        .map(crate::ring_sender_adapter::import_sender_capsule)
        .transpose()?
        .map(|service| {
            py.without_gil(|| omni_native_runtime::task::block_on(Client::bind(service)))
        })
        .transpose()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if client
        .as_ref()
        .is_some_and(|s| !matches!(s.kind, Kind::Push | Kind::Ring))
    {
        return Err(PyValueError::new_err(
            "embedding response requires original tokenizer PUSH or Rust ring",
        ));
    }
    let mut sender = control.owner.sender.lock().unwrap();
    if sender.is_some() || !control.owner.state.lock().unwrap().entries.is_empty() {
        return Err(PyRuntimeError::new_err(
            "embedding sender must bind once before admission",
        ));
    }
    *sender = Some(Binding { sender: client });
    Ok(())
}
fn quarantine(control: &NativeEmbeddingControl, ids: &[u64], message: String) -> PyErr {
    let mut state = control.owner.state.lock().unwrap();
    for id in ids {
        if let Some(entry) = state.entries.get_mut(id) {
            if !matches!(entry.stage, Stage::Unknown(_)) {
                entry.stage = Stage::Unknown(message.clone());
            }
        }
    }
    crate::client::NativeQuarantined::new_err(message)
}
pub(super) fn deliver(
    control: &NativeEmbeddingControl,
    py: Python<'_>,
    compute: &Bound<'_, PyAny>,
) -> PyResult<()> {
    control.owner.check()?;
    let sender = control
        .owner
        .sender
        .lock()
        .unwrap()
        .as_ref()
        .ok_or_else(|| PyRuntimeError::new_err("embedding native sender is not bound"))?
        .sender
        .clone();
    let group = group(control, py)?;
    let pending = {
        let mut state = control.owner.state.lock().unwrap();
        state.entries.iter_mut()
        .filter(|(_,entry)|entry.delivery.started && !entry.delivery.accepted)
        .map(|(id,entry)| {
            let result=if let Some(error)=&entry.delivery.failure {Some(Err(error.clone()))}
                else if let Some(receipt)=entry.delivery.receipt.as_mut() {receipt.observe().map(|r|r.map_err(|e|e.to_string()))}
                else if sender.is_none() {Some(Ok(()))}
                else {Some(Err("embedding original send receipt absent".into()))};
            if result.is_some() {if let Some(observation)=entry.delivery.notify.take() {observation.observed();}}
            (*id,serde_json::json!({"key":entry.delivery.key,"ready":result.is_some(),"failure":result.and_then(Result::err)}))
        }).collect::<Vec<_>>()
    };
    if !pending.is_empty() {
        let peers = group.borrow(py).exchange(
            py,
            "embedding.transport-acceptance",
            serde_json::Value::Array(pending.iter().map(|(_, r)| r.clone()).collect()),
        )?;
        let ids = pending.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        let mut completed = vec![];
        for (index, (id, row)) in pending.iter().enumerate() {
            for peer in &peers {
                let other = peer
                    .as_array()
                    .filter(|v| v.len() == pending.len())
                    .and_then(|v| v.get(index))
                    .ok_or_else(|| {
                        quarantine(control, &ids, "embedding delivery cohort differs".into())
                    })?;
                if other["key"] != row["key"] {
                    return Err(quarantine(
                        control,
                        &ids,
                        "embedding delivery original identity/order differs".into(),
                    ));
                }
            }
            if peers.iter().any(|p| p[index]["ready"] != true) {
                continue;
            }
            let failures = peers
                .iter()
                .filter_map(|p| p[index]["failure"].as_str())
                .collect::<Vec<_>>();
            if !failures.is_empty() {
                return Err(quarantine(
                    control,
                    &ids,
                    format!(
                        "embedding response acceptance unconfirmed: {}",
                        failures.join("; ")
                    ),
                ));
            }
            completed.push(*id);
        }
        for id in completed {
            {
                let mut state = control.owner.state.lock().unwrap();
                let entry = state.entries.get_mut(&id).ok_or_else(|| {
                    PyRuntimeError::new_err("embedding original receipt disappeared")
                })?;
                entry.delivery.accepted = true;
            }
            NativeEmbeddingStep {
                owner: control.owner.clone(),
                id,
            }
            .retire()?;
        }
    }
    let ready = control.progress_compute(py, compute)?;
    if ready.is_empty() {
        return Ok(());
    }
    // Encode the entire ready batch BEFORE the first transport submission. All
    // ranks agree projection errors at the same original scheduler checkpoint.
    let mut projected = vec![];
    let projection: PyResult<()> = (|| {
        for step in &ready {
            let request = step.request(py)?;
            let rid: String = request.bind(py).getattr("rid")?.extract()?;
            let http: Option<String> = request.bind(py).getattr("http_worker_ipc")?.extract()?;
            let metadata = crate::value::capture(&request.bind(py).getattr("aux_info")?)?;
            let key = serde_json::json!({"rid":rid,"action":metadata.get("native_action"),"phase":metadata.get("native_embedding_phase")});
            let (output, error) = step.read(|e| {
                if !matches!(e.stage, Stage::Reply) {
                    return Err(PyRuntimeError::new_err(
                        "embedding sender requires original confirmed close",
                    ));
                }
                Ok((
                    e.native_output.clone().ok_or_else(|| {
                        PyRuntimeError::new_err("embedding native reply payload absent")
                    })?,
                    e.completion_failure.clone().unwrap_or_default(),
                ))
            })?;
            let frames = match &sender {
                Some(sender) => omni_flow_llm_engine::control_transport::embedding_reply_frames(
                    sender.kind,
                    &rid,
                    http.as_deref(),
                    output,
                    &error,
                )
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
                None => vec![],
            };
            projected.push((step.id, key, frames));
        }
        Ok(())
    })();
    let peers = group.borrow(py).exchange(
        py,
        "embedding.response-projection",
        serde_json::json!(projection.as_ref().err().map(ToString::to_string)),
    )?;
    let errors = peers
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    let ids = ready.iter().map(|s| s.id).collect::<Vec<_>>();
    if !errors.is_empty() {
        return Err(quarantine(
            control,
            &ids,
            format!(
                "embedding reply projection unconfirmed: {}",
                errors.join("; ")
            ),
        ));
    }
    projection?;
    for (id, key, frames) in projected {
        let receipt = sender.as_ref().map(|s| s.submit(frames)).transpose();
        let mut state = control.owner.state.lock().unwrap();
        let entry = state.entries.get_mut(&id).ok_or_else(|| {
            PyRuntimeError::new_err("embedding original receipt disappeared during send")
        })?;
        entry.delivery.started = true;
        entry.delivery.key = Some(key);
        match receipt {
            Ok(mut receipt) => {
                if let (Some(receipt), Some(progress)) =
                    (receipt.as_mut(), control.owner.progress.as_ref())
                {
                    match crate::scheduler_transport::arm_receipt(receipt, progress) {
                        Ok(observation) => entry.delivery.notify = Some(observation),
                        Err(error) => entry.delivery.failure = Some(error),
                    }
                }
                entry.delivery.receipt = receipt;
            }
            Err(error) => entry.delivery.failure = Some(error.to_string()),
        }
        // A rejected submit stays on its ORIGINAL entry and is propagated at
        // the next all-rank acceptance checkpoint, never a local early return.
    }
    Ok(())
}
