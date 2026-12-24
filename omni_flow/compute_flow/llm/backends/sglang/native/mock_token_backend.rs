//! Deterministic numerical implementation for production generate. All request
//! preparation, projections, publication and terminal ownership remain native
//! production components. KV data contents are intentionally not validated.
use crate::{
    compute_control::{native_request::OwnedRequestIdentity, NativeComputeControl, Owner},
    forward_handoff::request_batch::{
        self,
        owned::{self, NativeSampleSchema},
    },
    sequence_cleanup::Failure,
};
use engine::forward_metadata::Value;
use omni_flow_data_flow_v2::types::{DataFlowError, Result as NativeResult};
use omni_flow_llm_engine::{
    self as engine, Generation, NativeCancellation, NativeEmitter, TokenBackend, TokenOutput,
    TokenRequest,
};
use omni_native_runtime::bindings::{
    future::{bound_owned_future_to_python, NativeCompletionPort},
    python::PythonBoundary as _,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{io, sync::Arc, time::Duration};

struct Backend {
    owner: Arc<Owner>,
    pid: u32,
    delay: Duration,
    schema: NativeSampleSchema,
}
fn unknown(error: &Failure) -> bool {
    match error {
        Failure::Native(error) => matches!(
            error.as_ref(),
            DataFlowError::Quarantined(_)
                | DataFlowError::Transfer(_)
                | DataFlowError::Io(_)
                | DataFlowError::Protocol(_)
        ),
        Failure::Group(_, errors) => errors.iter().any(unknown),
        Failure::Python(_) => true,
    }
}
fn io_error(error: impl ToString) -> io::Error {
    io::Error::other(error.to_string())
}

// The production scheduler strips the transport envelope before admitting
// the same native owner. This numerical adapter preserves that exact boundary.
fn request_metadata(extra: Option<&serde_json::Map<String, serde_json::Value>>,kv_enabled:bool,input_rows:usize)
    -> io::Result<serde_json::Map<String, serde_json::Value>> {
    let mut metadata=extra.and_then(|extra| extra.get("omni_flow"))
        .filter(|value| !value.is_null())
        .map(|value| value.as_object().cloned()
            .ok_or_else(|| io_error("omni_flow request metadata must be an object")))
        .transpose()?.unwrap_or_default();
    // The production scheduler supplies the actual prompt length before native
    // admission even when no resource envelope is needed. Reproduce only that
    // scalar boundary from the owned request; retain supplied metadata and all
    // normal resource validation. No lease, grant or completion is fabricated.
    if !kv_enabled {metadata.entry("prefill_len").or_insert_with(||input_rows.into());}
    Ok(metadata)
}

impl Backend {
    async fn run(
        self: Arc<Self>,
        request: TokenRequest,
        emit: NativeEmitter,
        cancel: NativeCancellation,
    ) -> io::Result<()> {
        if cancel.is_cancelled() {
            return Ok(());
        }
        let (_, kv_enabled) = self.owner.numerical_context_owned().map_err(io_error)?;
        let metadata = request_metadata(request.options.as_ref()
            .and_then(|options| options.input_extra_infos.as_ref()),kv_enabled,request.input_ids.len())?;
        let admission = self
            .owner
            .admit_owned(
                OwnedRequestIdentity {
                    rid: request.rid.clone(),
                    group: None,
                },
                metadata,
            )
            .map_err(|error| io_error(error.diagnostic_owned()))?;
        let mut generated = 0usize;
        let mut last = None;
        let mut request_state = None;
        let mut primary = None;
        let prepared = admission.ready_owned().await;
        match prepared {
            Ok(state) => {
                request_state = Some(state.clone());
                let computed = omni_native_runtime::task::catch_unwind(async {
                    let steps = (request.max_new_tokens as usize).max(1);
                    for index in 0..steps {
                        if cancel.is_cancelled() {
                            break;
                        }
                        let (begin, count) = if index == 0 {
                            (
                                state.plan.prefix_len,
                                state
                                    .plan
                                    .prefill_len
                                    .checked_sub(state.plan.prefix_len)
                                    .ok_or_else(|| {
                                        Failure::from(DataFlowError::Invalid(
                                            "native prefix exceeds prefill".into(),
                                        ))
                                    })?,
                            )
                        } else {
                            (state.accepted_end(), 1)
                        };
                        let token = (request.max_new_tokens != 0).then_some(index as u64 + 1);
                        if token.is_some_and(|value| value >= u64::from(request.vocab_size)) {
                            return Err(Failure::from(DataFlowError::Invalid(
                                "deterministic token exceeds declared vocabulary".into(),
                            )));
                        }
                        let output = owned::step_owned(
                            state.clone(),
                            begin,
                            count,
                            token,
                            self.delay,
                            kv_enabled,
                            &self.schema,
                        )
                        .await?;
                        if token.is_some() {
                            generated += 1;
                        }
                        let packet = packet(
                            &request,
                            generated,
                            token.into_iter().collect(),
                            false,
                            None,
                            output,
                        );
                        // Preserve the final numerical packet until the original
                        // physical terminal joins. Earlier frames stream normally.
                        if index + 1 == steps {
                            last = Some(packet);
                        } else {
                            if let Err(error) = emit.send(packet).await {
                                if error.kind() == io::ErrorKind::BrokenPipe {
                                    break;
                                }
                                return Err(Failure::from(DataFlowError::Quarantined(
                                    error.to_string(),
                                )));
                            }
                        }
                    }
                    if !cancel.is_cancelled() {
                        let end = request_batch::terminal_numerical_end(
                            state.plan.prefill_len,
                            state.accepted_end(),
                            generated,
                        )?;
                        request_batch::request_terminal_checkpoint_owned(&state, end)?;
                    }
                    Ok::<_, Failure>(())
                })
                .await
                .unwrap_or_else(|()| {
                    let message = "native numerical adapter panicked before physical confirmation";
                    owned::mark_unknown(&state, message);
                    self.owner
                        .record_native_uncertainty(admission.id, message.into());
                    Err(DataFlowError::Quarantined(message.into()).into())
                });
                if let Err(error) = computed {
                    let diagnostic = error.diagnostic_owned();
                    primary = Some(
                        match self
                            .owner
                            .record_numerical_failure(admission.id, &state, &diagnostic)
                        {
                            Ok(()) => error,
                            Err(record) => Failure::Group(
                                "numerical failure recording",
                                vec![error, record.into()],
                            ),
                        },
                    );
                }
            }
            Err(error) => primary = Some(error),
        }
        // Every path, including prepare failure and cancelled sleep/copy,
        // observes the same original terminal before reporting completion.
        let terminal = self
            .owner
            .observe_terminal_owned(admission.id, cancel.is_cancelled() || primary.is_some())
            .await
            .map_err(|error| io_error(error.diagnostic_owned()))?;
        if let Some(error) = &primary {
            if unknown(error) {
                return Err(io_error(error.diagnostic_owned()));
            }
        }
        let message = primary.as_ref().map(Failure::diagnostic_owned).or_else(|| {
            (!terminal.primary.is_empty()).then(|| {
                terminal
                    .primary
                    .iter()
                    .map(Failure::diagnostic_owned)
                    .collect::<Vec<_>>()
                    .join("; ")
            })
        });
        let mut output = last.unwrap_or_else(|| {
            packet(&request, generated, Vec::new(), false, None, empty_output())
        });
        let Value::Array(columns) = Arc::make_mut(&mut output.batch) else {
            return Err(io_error("native packet columns absent"));
        };
        columns[3] = Value::Array(vec![if let Some(message) = &message {
            engine::wire::json_value(
                serde_json::json!({"type":"abort","status_code":503,"message":message}),
            )
        } else if cancel.is_cancelled() {
            engine::wire::json_value(
                serde_json::json!({"type":"abort","status_code":499,"message":"cancelled"}),
            )
        } else {
            engine::wire::json_value(serde_json::json!({"type":"length","length":generated}))
        }]);
        if let Some(state) = request_state {
            let trailing = request_batch::take_scheduler_output_owned(&state).map_err(io_error)?;
            merge_terminal(columns, &trailing.resource_metadata)?;
        }
        merge_terminal(columns, &terminal.output_metadata)?;
        output.terminal = true;
        // Retire only after the original terminal observer accepted its receipt.
        self.owner.retire_owned(admission.id).map_err(io_error)?;
        if let Err(error) = emit.send(output).await {
            if error.kind() != io::ErrorKind::BrokenPipe {
                return Err(error);
            }
        }
        Ok(())
    }
}
impl TokenBackend for Backend {
    fn check_process(&self) -> io::Result<()> {
        if self.pid != std::process::id() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "native numerical backend inherited across fork",
            ));
        }
        self.owner.check_native().map_err(io_error)
    }
    fn generate(&self, request: TokenRequest) -> io::Result<Generation> {
        self.check_process()?;
        let owner = Arc::new(Self {
            owner: self.owner.clone(),
            pid: self.pid,
            delay: self.delay,
            schema: self.schema.clone(),
        });
        let capacity = (request.max_new_tokens as usize)
            .saturating_add(2)
            .min(1024)
            .max(2);
        Generation::from_native(capacity, move |emit, cancel| {
            owner.run(request, emit, cancel)
        })
    }
}
fn empty_output() -> request_batch::SchedulerOutput {
    request_batch::SchedulerOutput {
        resource_metadata: serde_json::json!({}),
        sample_metadata: Default::default(),
        output_destinations: Default::default(),
        customized_metadata: Default::default(),
    }
}
fn packet(
    request: &TokenRequest,
    count: usize,
    tokens: Vec<u64>,
    terminal: bool,
    message: Option<String>,
    output: request_batch::SchedulerOutput,
) -> TokenOutput {
    let mut columns = vec![Value::Nil; 53];
    columns[0] = "BatchTokenIDOutput".into();
    columns[1] = Value::Array(vec![request.rid.clone().into()]);
    columns[3] = Value::Array(vec![message
        .map(|message| {
            engine::wire::json_value(serde_json::json!({"type":"abort","message":message}))
        })
        .unwrap_or(Value::Nil)]);
    let mut ids = vec![0, 0, 0, 2, 0xa1, b'q'];
    let token_count = tokens.len();
    for token in tokens {
        ids.extend_from_slice(&(token as i64).to_ne_bytes());
    }
    columns[4] = Value::Ext(1, ids);
    columns[5] = Value::Array(vec![0.into(), (token_count as u64).into()]);
    for (column, value) in [(7, 0), (8, count), (35, request.input_ids.len()), (36, 0)] {
        columns[column] = Value::Array(vec![(value as u64).into()]);
    }
    columns[51] = Value::Array(vec![engine::wire::json_value(output.resource_metadata)]);
    let mut custom = output.customized_metadata;
    for (field, destination) in output.output_destinations {
        let Some(packets) = output.sample_metadata.get(&field) else {
            continue;
        };
        match destination {
            request_batch::NumericalOutputDestination::HiddenStates => {
                columns[23] = Value::Array(vec![engine::wire::json_value(packets.clone())])
            }
            request_batch::NumericalOutputDestination::CustomizedInfo => {
                custom.insert(field, packets.clone());
            }
            request_batch::NumericalOutputDestination::RoutedExperts { .. } => {}
        }
    }
    columns[52] = Value::Array(vec![engine::wire::json_value(
        serde_json::json!({"tokens":custom,"request":{}}),
    )]);
    TokenOutput {
        batch: Arc::new(Value::Array(columns)),
        row: 0,
        terminal,
    }
}
fn merge_terminal(columns: &mut [Value], metadata: &serde_json::Value) -> io::Result<()> {
    let prior = columns[51]
        .as_array()
        .and_then(|rows| rows.first())
        .ok_or_else(|| io_error("native terminal metadata row absent"))?;
    let mut prior = engine::wire::metadata_json(prior)?;
    let target = prior
        .as_object_mut()
        .ok_or_else(|| io_error("native terminal metadata must be an object"))?;
    let terminal = metadata
        .as_object()
        .ok_or_else(|| io_error("original terminal metadata must be an object"))?;
    for (key, value) in terminal {
        if matches!(
            key.as_str(),
            "native_complete_proofs" | "native_output_rows" | "native_private_producers" | "native_retired_context_writers" | "native_context_published_slots"
        ) {
            let incoming = value
                .as_array()
                .ok_or_else(|| io_error("incremental terminal metadata must be arrays"))?;
            let prior = target
                .entry(key.clone())
                .or_insert_with(|| serde_json::json!([]))
                .as_array_mut()
                .ok_or_else(|| io_error("incremental prior metadata must be arrays"))?;
            prior.extend(incoming.iter().cloned());
        } else {
            if target.get(key).is_some_and(|prior| prior != value) {
                return Err(io_error(format!(
                    "terminal metadata changed original field {key}"
                )));
            }
            target.insert(key.clone(), value.clone());
        }
    }
    columns[51] = Value::Array(vec![engine::wire::json_value(prior)]);
    Ok(())
}

impl engine::control::LocalControl for Backend {
    fn request(
        &self,
        payload: Vec<u8>,
        participants: Option<Vec<u64>>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Vec<(u64, Vec<u8>)>, String>> + Send>,
    > {
        let checked = self.check_process();
        let owner = self.owner.clone();
        Box::pin(async move {
            checked.map_err(|error| error.to_string())?;
            let participants = participants.unwrap_or_else(|| vec![0]);
            if participants != [0] {
                return Err("local numerical backend has one actual participant".into());
            }
            let request = engine::control_transport::request(&[payload])
                .map_err(|error| error.to_string())?;
            let method = request.method.as_str();
            let parameters =
                serde_json::Value::Object(request.parameters.clone().unwrap_or_default());
            let client = owner.local_session_client();
            let work =
                crate::session_management::local_session_owned(&client, 0, method, parameters)
                    .map_err(|error| error.to_string())?;
            let result = work.await;
            let (success, message) = match result {
                Ok(()) => (true, String::new()),
                Err(error) => {
                    if unknown(&error) {
                        return Err(error.diagnostic_owned());
                    }
                    (false, error.diagnostic_owned())
                }
            };
            let mut frames = engine::control_transport::response(&request, success, message, None)
                .map_err(|error| error.to_string())?;
            if frames.len() != 1 {
                return Err("local control must not introduce transport correlation".into());
            }
            let bytes = frames.remove(0);
            Ok(vec![(0, bytes)])
        })
    }
}

#[pyclass(name = "NativeMockTokenBackend", frozen)]
pub(crate) struct NativeMockTokenBackend {
    backend: Arc<Backend>,
}
#[pymethods]
impl NativeMockTokenBackend {
    #[new]
    #[pyo3(signature=(control,delay_ms=10,identity_fields=None,embedding_field=None,input_fields=Vec::new()))]
    fn new(
        control: &NativeComputeControl,
        delay_ms: u64,
        identity_fields: Option<(String, String)>,
        embedding_field: Option<String>,
        input_fields: Vec<String>,
    ) -> PyResult<Self> {
        if delay_ms > 60_000
            || identity_fields
                .as_ref()
                .is_some_and(|(ids, hashes)| ids.is_empty() || hashes.is_empty())
            || embedding_field.as_ref().is_some_and(String::is_empty)
            || input_fields.iter().any(String::is_empty)
            || input_fields.iter().collect::<std::collections::BTreeSet<_>>().len() != input_fields.len()
        {
            return Err(PyValueError::new_err(
                "invalid native numerical source schema/delay",
            ));
        }
        let owner = control.native_owner();
        owner
            .numerical_context_owned()
            .map_err(crate::client::error)?;
        Ok(Self {
            backend: Arc::new(Backend {
                owner,
                pid: std::process::id(),
                delay: Duration::from_millis(delay_ms),
                schema: NativeSampleSchema {
                    identity_fields,
                    embedding_field,
                    input_fields,
                },
            }),
        })
    }
    fn binding(&self) -> crate::compute_admission::TokenBackendBinding {
        crate::compute_admission::TokenBackendBinding {
            backend: self.backend.clone(),
            control: engine::control::ControlTransport::Local(self.backend.clone()),
        }
    }
    fn close_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.backend
            .check_process()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let owner = self.backend.owner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.close_numerical_owned().await },
            |(), py| Ok(py.None()),
            crate::client::error,
            || Ok(()),
        )
    }
    /// Startup rollback only. Runtime callers use the owned async interface.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.backend
            .check_process()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        py.without_gil(|| {
            omni_native_runtime::task::block_on(self.backend.owner.close_numerical_owned())
        })
        .map_err(crate::client::error)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn admission_uses_original_nested_resource_metadata() {
        let extra = serde_json::json!({"omni_flow":{"prefix_len":61440,"prefill_len":65536,
            "resources":{"kv_cache":{"ticket":"original"}}},"business_value":42});
        assert_eq!(request_metadata(extra.as_object(),true,0).unwrap(), extra["omni_flow"].as_object().unwrap().clone());
        assert!(request_metadata(serde_json::json!({"omni_flow":3}).as_object(),true,0).is_err());
        assert!(request_metadata(None,true,17).unwrap().is_empty());
    }
    use super::*;
    #[test]
    fn resource_free_admission_derives_only_missing_prompt_length_from_request() {
        for rows in [0,1,4096,65536] {
            assert_eq!(request_metadata(None,false,rows).unwrap(),
                serde_json::json!({"prefill_len":rows}).as_object().unwrap().clone());
        }
        let extra=serde_json::json!({"omni_flow":{"prefill_len":7,"custom":true}});
        assert_eq!(request_metadata(extra.as_object(),false,19).unwrap(),extra["omni_flow"].as_object().unwrap().clone());
        assert!(request_metadata(serde_json::json!({"omni_flow":false}).as_object(),false,19).is_err());
    }
    fn columns(metadata: serde_json::Value) -> Vec<Value> {
        let mut columns = vec![Value::Nil; 53];
        columns[51] = Value::Array(vec![engine::wire::json_value(metadata)]);
        columns
    }
    #[test]
    fn terminal_preserves_last_unconsumed_proof_and_appends_original_receipts() {
        let mut value = columns(
            serde_json::json!({"native_complete_proofs":[{"end":64}],"native_output_rows":[{"end":1}],"native_sequence_end":65}),
        );
        merge_terminal(&mut value,&serde_json::json!({"native_complete_proofs":[{"end":128}],"native_private_producers":["ticket"],"native_sequence_end":65})).unwrap();
        let data = engine::wire::metadata_json(&value[51].as_array().unwrap()[0]).unwrap();
        assert_eq!(
            data["native_complete_proofs"],
            serde_json::json!([{"end":64},{"end":128}])
        );
        assert_eq!(data["native_output_rows"], serde_json::json!([{"end":1}]));
        assert_eq!(
            data["native_private_producers"],
            serde_json::json!(["ticket"])
        );
    }
    #[test]
    fn terminal_rejects_changed_scalar_and_malformed_incremental_metadata() {
        assert!(merge_terminal(
            &mut columns(serde_json::json!({"native_sequence_end":65})),
            &serde_json::json!({"native_sequence_end":66})
        )
        .is_err());
        assert!(merge_terminal(
            &mut columns(serde_json::json!({"native_complete_proofs":1})),
            &serde_json::json!({"native_complete_proofs":[]})
        )
        .is_err());
    }
    #[test]
    fn ordinary_parameter_failure_is_not_physical_unknown() {
        assert!(!unknown(&DataFlowError::Invalid("shape".into()).into()));
        assert!(unknown(&Failure::Group(
            "mixed",
            vec![
                DataFlowError::Invalid("shape".into()).into(),
                DataFlowError::Quarantined("fence".into()).into()
            ]
        )));
    }
}
