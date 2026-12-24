//! PersonaPlex wire policy. All graph execution and cancellation use the shared
//! native Entry executor; model frame/conditioning semantics live here.
use omni_flow_compute_entry::pcm::{Buffer, Format};
use omni_flow_compute_entry_realtime::{
    Action, Admission, Business, BusinessFactory, GraphTurn, Options,
};
use omni_flow_control::{
    extensions::{Context, Implementation, Registry},
    protocol::{ResultEnvelope, ResultKind},
    roles::graph_call::OriginFuture,
    transport::http::HttpRequest,
    Error, Result,
};
use omni_flow_data_flow_v2::sdk::output::{self, OutputBridge};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
const SAMPLE_RATE: u64 = 24000;
const FRAME_SAMPLES: usize = 1920;
const WINDOW: usize = 16;
fn invalid(value: &str) -> Error {
    Error::Protocol(value.into())
}
fn entry_err(error: omni_flow_compute_entry::Error) -> Error {
    match error {
        omni_flow_compute_entry::Error::Protocol(message) => Error::Protocol(message),
        omni_flow_compute_entry::Error::Runtime(message) => Error::Runtime(message),
    }
}
struct Factory {
    output: Option<OutputBridge>,
}
struct State {
    pcm: Buffer,
    sequence: u64,
    opened: bool,
    reset_pending: bool,
    frozen: bool,
    cancel_pending: bool,
    persona: String,
    voice: String,
    active: Option<(u64, String)>,
}
struct Session {
    id: String,
    generation: String,
    state: Mutex<State>,
    output: Option<OutputBridge>,
}
impl BusinessFactory for Factory {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {
        self.output.as_ref().map(OutputBridge::execution_contract)
            .unwrap_or(omni_flow_control::extensions::ExecutionContract::NATIVE)
    }
    fn duplicate(&self, session: &str) -> Option<Value> {
        Some(
            json!({"type":"error","session_id":session,"message":"realtime session is already attached","fatal":true}),
        )
    }
    fn create(&self, session: &str, request: &HttpRequest) -> Result<Arc<dyn Business>> {
        let query = request
            .uri
            .split_once('?')
            .map(|(_, value)| value)
            .unwrap_or("");
        let generation = url::form_urlencoded::parse(query.as_bytes())
            .find(|(key, _)| key == "generation_id")
            .map(|(_, value)| value.into_owned())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| session.into());
        Ok(Arc::new(Session {
            id: session.into(),
            generation,
            output: self.output.clone(),
            state: Mutex::new(State {
                pcm: Buffer::new(Format::F32le, FRAME_SAMPLES, WINDOW).map_err(entry_err)?,
                sequence: 0,
                opened: false,
                reset_pending: false,
                frozen: false,
                cancel_pending: false,
                active: None,
                persona: "You are a helpful, natural spoken-dialogue assistant.".into(),
                voice: "NATF2.pt".into(),
            }),
        }))
    }
}
impl Session {
    fn event(&self, kind: &str, mut body: Value) -> Value {
        body["type"] = json!(kind);
        body["session_id"] = json!(self.id);
        body
    }
    fn turn(&self, operation: &str, audio: Vec<u8>) -> Result<Action> {
        Ok(Action::Submit(GraphTurn { graph: "duplex_step".into(),
            gc_id: omni_flow_compute_entry::http_request::identifier().map_err(entry_err)?,
            inputs: json!({"input_request":{"operation":operation,"audio":format!("pcm_f32le;base64,{}",base64::encode(audio))}}).as_object().unwrap().clone(),
            metadata: Default::default(), timeout: None, cancel_pre_call: false }))
    }
}
impl Business for Session {
    fn close_reason(&self) -> Option<&str> {
        Some("websocket_closed")
    }
    fn input_error(&self, error: &Error) -> Value {
        self.event("error",json!({"message":error.to_string(),"reset_required":self.state.lock().unwrap().reset_pending}))
    }
    fn opened(&self) -> omni_flow_compute_entry_realtime::BusinessFuture<'_, Vec<Action>> {
        Box::pin(async move {
            Ok(vec![Action::Emit(self.event(
                "session.created",
                json!({"generation_id":self.generation,
            "input_format":"pcm_f32le","output_format":"pcm_f32le","sample_rate":SAMPLE_RATE,
            "frame_samples":FRAME_SAMPLES,"input_frame_window":WINDOW}),
            ))])
        })
    }
    fn message(
        &self,
        value: Value,
    ) -> omni_flow_compute_entry_realtime::BusinessFuture<'_, Vec<Action>> {
        Box::pin(async move {
            let mut state = self.state.lock().unwrap();
            match value.get("type").and_then(Value::as_str).unwrap_or("") {
                "session.update" => {
                    if state.frozen {
                        return Err(invalid("voice/persona is frozen until session.reset"));
                    }
                    if let Some(value) = value.get("persona").filter(|v| !v.is_null()) {
                        state.persona = value
                            .as_str()
                            .ok_or_else(|| invalid("persona must be a string"))?
                            .into();
                    }
                    if let Some(value) = value.get("voice").filter(|v| !v.is_null()) {
                        state.voice = value
                            .as_str()
                            .ok_or_else(|| invalid("voice must be a string"))?
                            .into();
                    }
                    Ok(vec![Action::Emit(self.event(
                        "session.updated",
                        json!({"persona":state.persona,"voice":state.voice}),
                    ))])
                }
                "input_audio_buffer.append" => {
                    if value
                        .get("sample_rate")
                        .unwrap_or(&json!(SAMPLE_RATE))
                        .as_u64()
                        != Some(SAMPLE_RATE)
                    {
                        return Err(invalid("PersonaPlex input sample_rate must be 24000"));
                    }
                    let audio = value
                        .get("audio")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid("audio must be base64 encoded PCM"))?;
                    let raw = Format::F32le.decode(audio).map_err(entry_err)?;
                    state
                        .pcm
                        .append(&raw).map_err(entry_err)?
                        .into_iter()
                        .map(|frame| self.turn("frame", frame.data))
                        .collect()
                }
                "input_audio_buffer.commit" => {
                    let mut actions = state
                        .pcm
                        .flush(true).map_err(entry_err)?
                        .into_iter()
                        .map(|frame| self.turn("frame", frame.data))
                        .collect::<Result<Vec<_>>>()?;
                    actions.push(self.turn("flush", vec![0; FRAME_SAMPLES * 4])?);
                    Ok(actions)
                }
                "response.cancel" => Ok(vec![Action::Cancel(Some("realtime_cancel".into()))]),
                "session.reset" => Ok(vec![Action::Reset(Some("session_reset".into()))]),
                _ => Err(invalid("unsupported realtime event")),
            }
        })
    }
    fn prepare(
        &self,
        mut turn: GraphTurn,
    ) -> omni_flow_compute_entry_realtime::BusinessFuture<'_, GraphTurn> {
        Box::pin(async move {
            let mut state = self.state.lock().unwrap();
            let input = turn
                .inputs
                .get_mut("input_request")
                .and_then(Value::as_object_mut)
                .ok_or_else(|| invalid("missing frame input"))?;
            let operation = if state.reset_pending {
                "reset"
            } else if !state.opened {
                "open"
            } else {
                input
                    .get("operation")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("missing frame operation"))?
            }
            .to_string();
            let sequence = if matches!(operation.as_str(), "open" | "reset") {
                0
            } else {
                state.sequence
            };
            input.extend(json!({"operation":operation,"sequence_no":sequence,
            "prefill":matches!(operation.as_str(),"open"|"reset"),"persona":state.persona,"voice":state.voice,
            "generation_id":self.generation,"session_final":operation=="flush"}).as_object().unwrap().clone());
            state.active = Some((sequence, operation));
            Ok(turn)
        })
    }
    fn output(&self, envelope: ResultEnvelope) -> OriginFuture<Vec<Value>> {
        let output = self.output.clone();
        let session = self.id.clone();
        let sequence = self
            .state
            .lock()
            .unwrap()
            .active
            .as_ref()
            .map(|v| v.0)
            .unwrap_or(0);
        Box::pin(async move {
            if envelope.kind == ResultKind::Error || envelope.success == Some(false) {
                let result = omni_flow_control::roles::models::result_from_envelope(&envelope);
                return Err(Error::Runtime(
                    result
                        .error
                        .unwrap_or_else(|| "duplex graph call failed".into()),
                ));
            }
            if envelope.kind != ResultKind::Wait {
                return Ok(vec![]);
            }
            let data = Arc::unwrap_or_clone(envelope.data);
            // Physical outputs always use the native MM service. Inline-only
            // fixtures use the exact same metadata planning/projection rules.
            let values = if let Some(output) = output {
                output
                    .for_request(envelope.request.gc_id(),Some(envelope.request.session_id()))
                    .materialize(data)
                    .await
                    .map_err(|e| Error::Runtime(e.to_string()))?
            } else {
                let plan = output::plan(data, "cpu").map_err(|e| Error::Runtime(e.to_string()))?;
                if !plan.reads.is_empty() {
                    return Err(invalid("realtime output requires native MM output service"));
                }
                output::finish(plan.fields)
            };
            let mut frames = Vec::new();
            if values
                .get("output_text")
                .and_then(Value::as_str)
                .is_some_and(|v| !v.is_empty())
                || values
                    .get("output_tokens")
                    .and_then(Value::as_array)
                    .is_some_and(|v| !v.is_empty())
            {
                frames.push(json!({"type":"response.text.delta","session_id":session,
                    "sequence_no":values.get("text_sequence_no").cloned().unwrap_or(json!(sequence)),
                    "text":values.get("output_text").cloned().unwrap_or(json!("")),
                    "token_ids":values.get("output_tokens").cloned().unwrap_or(json!([])),"metadata":values["model_metadata"]}));
            }
            if let Some(audio) = values.get("audio_parts").filter(|v| !v.is_null()) {
                fn samples(value: &Value, bytes: &mut Vec<u8>) -> Result<()> {
                    if let Some(values) = value.as_array() {
                        for value in values {
                            samples(value, bytes)?;
                        }
                    } else {
                        let value = value
                            .as_f64()
                            .ok_or_else(|| invalid("audio output is not numeric"))?
                            as f32;
                        if !value.is_finite() {
                            return Err(invalid("audio output must be finite"));
                        }
                        bytes.extend(value.to_le_bytes());
                    }
                    Ok(())
                }
                let mut bytes = Vec::new();
                samples(audio, &mut bytes)?;
                frames.push(json!({"type":"response.audio.delta","session_id":session,
                    "sequence_no":values.get("decoded_sequence_no").cloned().unwrap_or(json!(0)),"format":"pcm_f32le",
                    "sample_rate":values.get("sample_rate").cloned().unwrap_or(json!(SAMPLE_RATE)),
                    "audio":base64::encode(bytes),"metadata":values["decoder_metadata"]}));
            }
            Ok(frames)
        })
    }
    fn finished(
        &self,
        _gc_id: String,
        result: Result<()>,
        cancelled: bool,
    ) -> OriginFuture<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        let active = state.active.take();
        let response = if cancelled || state.cancel_pending {
            state.reset_pending = true;
            Ok(vec![])
        } else if let Err(error) = result {
            state.reset_pending = true;
            Err(error)
        } else if let Some((sequence, operation)) = active {
            state.opened = operation != "flush";
            state.reset_pending = operation == "flush";
            state.frozen = state.opened;
            state.sequence = sequence + 1;
            Ok(vec![self.event(
                "response.frame.done",
                json!({"sequence_no":sequence,"operation":operation}),
            )])
        } else {
            Err(invalid("completed graph has no active frame"))
        };
        Box::pin(async move { response })
    }
    fn cancelling(&self, _reset: bool) -> Result<()> {
        self.state.lock().unwrap().cancel_pending = true;
        Ok(())
    }
    fn cancelled(&self) -> Result<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        state.pcm.reset(false);
        state.reset_pending = true;
        state.cancel_pending = false;
        Ok(vec![self.event(
            "response.cancelled",
            json!({"reset_required":true}),
        )])
    }
    fn reset(&self) -> Result<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        state.pcm.reset(true);
        state.sequence = 0;
        state.opened = false;
        state.reset_pending = true;
        state.frozen = false;
        state.cancel_pending = false;
        Ok(vec![self.event("session.reset", json!({}))])
    }
    fn failed(&self, error: &Error) -> Vec<Value> {
        if self.state.lock().unwrap().cancel_pending {
            return vec![];
        }
        vec![self.event(
            "error",
            json!({"message":error.to_string(),"reset_required":true}),
        )]
    }
}
mod request;
pub fn register(registry: &Registry) -> Result<()> {
    request::register(registry)?;
    registry.register_with_context(
        "personaplex.realtime.v1",
        Arc::new(|_config, context: Context| {
            if !context.graphs.contains_key("duplex_step") {
                return Err(invalid("PersonaPlex requires duplex_step graph"));
            }
            let handler = omni_flow_compute_entry_realtime::http_implementation(
                Arc::new(Factory {
                    output: context.output,
                }),
                context.graphs,
                Options {
                    admission: Admission::Wait,
                    max_message_bytes: 16 * 1024 * 1024,
                    max_pending_graphs: WINDOW,
                    heartbeat_s: Some(20.),
                },
            )?;
            Ok(Implementation::Http(handler))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_flow_control::protocol::RequestKey;

    fn session() -> Session {
        Session {
            id: "session".into(),
            generation: "generation".into(),
            output: None,
            state: Mutex::new(State {
                pcm: Buffer::new(Format::F32le, FRAME_SAMPLES, WINDOW).unwrap(),
                sequence: 7,
                opened: true,
                reset_pending: false,
                frozen: true,
                cancel_pending: false,
                persona: "persona".into(),
                voice: "voice".into(),
                active: Some((7, "frame".into())),
            }),
        }
    }

    #[tokio::test]
    async fn output_preserves_audio_bytes_text_and_metadata() {
        let envelope = ResultEnvelope {
            request: RequestKey::new("session", "call").unwrap(),
            result_id: "fixture".into(),
            sequence: Default::default(),
            kind: ResultKind::Wait,
            success: Some(true),
            terminal_status: None,
            error: None,
            data: Arc::new(
                json!({
                    "output_text":"hello", "output_tokens":[1,2], "text_sequence_no":6,
                    "model_metadata":{"thinker_step":8},
                    "audio_parts":[[0.25,-0.5],[0.0,1.0]], "sample_rate":24000,
                    "decoded_sequence_no":5, "decoder_metadata":{"final":false}
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        };
        let frames = session().output(envelope).await.unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(
            frames[0],
            json!({"type":"response.text.delta","session_id":"session",
            "sequence_no":6,"text":"hello","token_ids":[1,2],"metadata":{"thinker_step":8}})
        );
        assert_eq!(frames[1]["sequence_no"], 5);
        assert_eq!(frames[1]["format"], "pcm_f32le");
        assert_eq!(frames[1]["sample_rate"], 24000);
        assert_eq!(frames[1]["metadata"], json!({"final":false}));
        let bytes = base64::decode(frames[1]["audio"].as_str().unwrap()).unwrap();
        let expected: Vec<u8> = [0.25f32, -0.5, 0.0, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(bytes, expected);
    }
}
