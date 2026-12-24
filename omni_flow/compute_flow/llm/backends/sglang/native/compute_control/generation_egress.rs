//! Typed terminal-failure projection. Sender ownership stays with the original
//! socket/ring; its receipt lives on the original scheduler Entry.
use omni_native_runtime::{
    bindings::{async_loop::{NativeObservation, NativeProgress}, python::PythonBoundary as _},
    io::scheduler_transport::Kind,
    scheduler_transport::{Client, Receipt},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyCapsule,
};
use serde_json::Value;
#[derive(Clone)]
pub(super) struct Sender(Option<Client>);
pub(super) struct Delivery {
    receipt: Receipt,
    observation: NativeObservation,
}
impl Delivery {
    pub(super) fn observe(&mut self) -> Option<Result<(), String>> {
        let result = self.receipt.observe()?;
        self.observation.observed();
        Some(result.map_err(|e| e.to_string()))
    }
}
#[derive(Clone)]
pub(super) struct Abort {
    rid: String,
    http: Option<String>,
    reason: Value,
    message: Option<String>,
    weight_versions: Value,
}
impl Abort {
    pub(super) fn failed(
        rid: &str,
        http: Option<String>,
        cancelled: bool,
        message: String,
    ) -> Self {
        Self {
            rid: rid.to_owned(),
            http,
            reason: serde_json::json!({"type":"abort","status_code":if cancelled {499} else {503},"message":message}),
            message: None,
            weight_versions: Value::Null,
        }
    }
    pub(super) fn rejected(rid:&str,http:Option<String>,status:u16,message:String)->Self {
        let mut abort=Self::failed(rid,http,false,message.clone());
        abort.reason=serde_json::json!({"type":"abort","status_code":status,"message":message});
        abort
    }
    pub(super) fn capture(output: &Bound<'_, PyAny>, rid: &str) -> PyResult<Self> {
        let actual: String = output.getattr("rid")?.extract()?;
        let all: bool = output.getattr("abort_all")?.extract()?;
        if actual != rid || all {
            return Err(PyValueError::new_err(
                "terminal abort must select the original request only",
            ));
        }
        Ok(Self {
            rid: actual,
            http: output.getattr("http_worker_ipc")?.extract()?,
            reason: crate::value::capture(&output.getattr("finished_reason")?)?,
            message: output.getattr("abort_message")?.extract()?,
            weight_versions: {
                let spans = output.getattr("weight_versions")?;
                if spans.is_none() {
                    Value::Null
                } else {
                    let mut values = vec![];
                    for span in spans.try_iter()? {
                        let span = span?;
                        values.push(serde_json::json!([
                            span.getattr("version")?.extract::<String>()?,
                            crate::value::capture(&span.getattr("start")?)?,
                            crate::value::capture(&span.getattr("end")?)?,
                        ]));
                    }
                    Value::Array(values)
                }
            },
        })
    }
}
impl Sender {
    pub(super) fn bind(
        py: Python<'_>,
        capsule: Option<&Bound<'_, PyCapsule>>,
        emits_output: bool,
    ) -> PyResult<Self> {
        if emits_output != capsule.is_some() {
            return Err(PyValueError::new_err("actual emitter requires exactly its original native generation sender; non-emitter must not bind one"));
        }
        let client = match capsule {
            None => None,
            Some(capsule) => {
                let service = crate::ring_sender_adapter::import_sender_capsule(capsule)?;
                let client = py
                    .without_gil(|| omni_native_runtime::task::block_on(Client::bind(service)))
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                if !matches!(client.kind, Kind::Push | Kind::GenerationRing) {
                    return Err(PyValueError::new_err(
                        "generation sender is not original tokenizer PUSH or generation ring",
                    ));
                }
                Some(client)
            }
        };
        Ok(Self(client))
    }
    pub(super) fn submit(&self, abort: Abort) -> PyResult<Option<Receipt>> {
        // Every rank validates the same output schema, including a proven
        // non-emitter; absence of a local frame is not metadata permission.
        let kind = self
            .0
            .as_ref()
            .map(|client| client.kind)
            .unwrap_or(Kind::Push);
        let frames = omni_flow_llm_engine::control_transport::generation_abort_frames(
            kind,
            &abort.rid,
            abort.http.as_deref(),
            abort.reason,
            abort.message,
            abort.weight_versions,
        )
        .map_err(crate::client::error)?;
        let Some(client) = &self.0 else {
            return Ok(None);
        };
        client
            .submit(frames)
            .map(Some)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
    pub(super) fn start(
        &self,
        abort: Abort,
        progress: &NativeProgress,
    ) -> PyResult<Option<Delivery>> {
        let Some(mut receipt) = self.submit(abort)? else {
            return Ok(None);
        };
        let observation = crate::scheduler_transport::arm_receipt(&mut receipt, progress)
            .map_err(PyRuntimeError::new_err)?;
        Ok(Some(Delivery {
            receipt,
            observation,
        }))
    }
}
