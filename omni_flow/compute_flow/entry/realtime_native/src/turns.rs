//! Shared speech-turn protocol. Model policies own only request/output meaning.
//! Graph execution, cancellation and ACK still belong to the existing owner.
use super::compute::Compute;
use super::{Action, Business, BusinessFuture, GraphTurn, PreparedInputV1};
use omni_flow_control::{
    protocol::{ResultEnvelope, ResultKind},
    roles::{
        graph_call::OriginFuture,
        realtime::{PrefillGate, PrefillPolicy},
    },
    Error, Result,
};
use omni_flow_data_flow_v2::sdk::output::{self, OutputBridge};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
fn invalid(e: impl ToString) -> Error {
    Error::Protocol(e.to_string())
}
fn s<'a>(v: &'a Value, k: &str, d: &'a str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or(d)
}
pub trait Policy: Send + Sync + 'static {
    fn request(&self, media: Value, prefill: bool) -> BusinessFuture<'_, Value>;
    fn begin(&self, generation: &str) -> Result<()>;
    fn update(&self, event: Value) -> Result<Value>;
    fn playing(&self, generation: &str) -> Result<Option<bool>>;
    fn cancel(&self, generation: &str) -> Result<Vec<Value>>;
    fn ack(&self, event: Value) -> BusinessFuture<'_, Vec<Value>>;
    fn output<'a>(&'a self, generation: &'a str, values: Value) -> BusinessFuture<'a, Vec<Value>>;
    fn finish(&self, generation: &str, result: Result<()>, cancelled: bool) -> Result<Vec<Value>>;
    fn reset(&self) -> Result<()>;
}
struct Call {
    generation: String,
    prefill: bool,
    sequence: u64,
    started: Instant,
    error: Option<Error>,
    cancelled: bool,
    prepared: bool,
}
struct State {
    rate: usize,
    gate: PrefillGate,
    speech: bool,
    candidate: Option<String>,
    confirmed: bool,
    latest: Option<String>,
    active: Option<String>,
    prefilling: bool,
    sequence: u64,
    turn: u64,
    calls: HashMap<String, Call>,
    pending_created: HashMap<String, Value>,
}
pub struct Session {
    id: String,
    generation: String,
    graph: String,
    config: Value,
    compute: Compute,
    policy: Arc<dyn Policy>,
    output: Option<OutputBridge>,
    state: Arc<Mutex<State>>,
    clock: Instant,
}
impl Session {
    pub fn new(
        id: String,
        generation: String,
        graph: String,
        config: Value,
        compute: Compute,
        policy: Arc<dyn Policy>,
        output: Option<OutputBridge>,
    ) -> Result<Self> {
        let gate = PrefillGate::new(
            serde_json::from_value::<PrefillPolicy>(
                config.get("prefill").cloned().unwrap_or(json!({})),
            )
            .map_err(invalid)?,
        )?;
        Ok(Self {
            id,
            generation,
            graph,
            config,
            compute,
            policy,
            output,
            clock: Instant::now(),
            state: Arc::new(Mutex::new(State {
                rate: 16000,
                gate,
                speech: false,
                candidate: None,
                confirmed: false,
                latest: None,
                active: None,
                prefilling: false,
                sequence: 0,
                turn: 0,
                calls: HashMap::new(),
                pending_created: HashMap::new(),
            })),
        })
    }
    fn now(&self) -> i64 {
        self.clock.elapsed().as_millis().min(i64::MAX as u128) as i64
    }
    fn event(&self, kind: &str, mut value: Value) -> Value {
        value["type"] = json!(kind);
        value["session_id"] = json!(self.id);
        value
    }
    fn turn(
        &self,
        audio: &[u8],
        images: &[Vec<u8>],
        prefill: bool,
        number: u64,
        rate: usize,
    ) -> Result<GraphTurn> {
        let media = omni_flow_compute_entry::http_audio::realtime_media(
            audio,
            rate as u32,
            &images.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
        .map_err(invalid)?;
        Ok(GraphTurn{graph:self.graph.clone(),gc_id:omni_flow_compute_entry::http_request::identifier().map_err(crate::entry_err)?,
            inputs:json!({"media":media,"prefill":prefill,"number":number,"audio_ms":audio.len()/2*1000/rate,"video_frames":images.len()}).as_object().unwrap().clone(),
            metadata:json!({"session_id":self.id,"realtime_prefill":prefill}).as_object().unwrap().clone(),timeout:Some(Duration::from_secs(600)),cancel_pre_call:false})
    }
    // The caller has already segmented PCM and selected images. Entry validates
    // the versioned payload and owns only graph/playback/interrupt decisions.
    fn media(&self, value: &Value) -> Result<(Vec<u8>, Vec<Vec<u8>>)> {
        if value["version"].as_u64() != Some(1)
            || s(value, "format", "") != "pcm_s16le"
            || value["sample_rate"].as_u64() != Some(16000)
        { return Err(invalid("prepared media requires version=1 pcm_s16le/16000")); }
        let audio = omni_flow_compute_entry::pcm::Format::S16le
            .decode(s(value, "audio", "")).map_err(invalid)?;
        if audio.is_empty() { return Err(invalid("prepared media audio cannot be empty")); }
        let images = value["images"].as_array().ok_or_else(|| invalid("prepared media requires selected images"))?;
        // The wire/adapter has its own limits; independently bound direct Entry
        // callers before decoding or scheduling graph work.
        if audio.len() > 16 * 1024 * 1024 || images.len() > 48 {
            return Err(invalid("prepared media exceeds Entry payload bounds"));
        }
        let images = images.iter().map(|image| {
            omni_flow_compute_entry::video::decode_jpeg(
                image.as_str().ok_or_else(|| invalid("selected image must be base64 JPEG"))?,
                4 * 1024 * 1024).map_err(invalid)
        }).collect::<Result<Vec<_>>>()?;
        Ok((audio, images))
    }
    fn validate_media(&self,audio:&[u8],images:&[Vec<u8>])->Result<()> {
        if audio.is_empty() || audio.len()%2!=0 || audio.len()>16*1024*1024 || images.len()>48
            || images.iter().any(|image| image.len()>4*1024*1024 || !image.starts_with(&[0xff,0xd8]) || !image.ends_with(&[0xff,0xd9])) {
            return Err(invalid("invalid prepared PCM/JPEG payload or bounds"));
        }
        Ok(())
    }
    fn speech_started(&self, probability:f64) -> Result<Vec<Action>> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(invalid("prepared probability must be finite in [0,1]"));
        }
        let mut state = self.state.lock().unwrap();
        if state.speech { return Err(invalid("speech already started")); }
        state.speech = true;
        state.candidate = None;
        state.confirmed = false;
        let mut immediate = None;
        if self.config["vad"].get("interrupt_on_speech") != Some(&json!(false)) {
            if let Some(generation) = state.active.clone().or_else(|| state.latest.clone()) {
                if let Some(has_audio) = self.policy.playing(&generation)? {
                    if has_audio { state.candidate = Some(generation) }
                    else { immediate = Some(generation) }
                }
            }
        }
        if state.candidate.is_none() { state.gate.begin(self.now()) }
        let mut actions = vec![Action::Emit(self.event("input_audio_buffer.speech_started",
            json!({"probability":probability,"barge_in_candidate_generation_id":state.candidate,"interrupted_generation_id":immediate})))];
        if let Some(generation) = immediate {
            let frames = self.policy.cancel(&generation)?;
            actions.push(Action::Cancel(Some("realtime_barge_in".into())));
            actions.extend(frames.into_iter().map(|frame| Action::Emit(self.with_session(frame))));
        }
        Ok(actions)
    }
    fn segment(&self, audio:&[u8], images:&[Vec<u8>], probability:f64) -> Result<Vec<Action>> {
        self.validate_media(audio,images)?;
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {return Err(invalid("prepared probability must be finite in [0,1]"));}
        let mut state = self.state.lock().unwrap();
        if !state.speech { return Err(invalid("prepared segment requires speech start")); }
        state.speech = false;
        state.gate.end();
        state.prefilling = false;
        let mut actions = vec![Action::CancelLane {lane:"prefill".into(),reason:None}];
        if state.candidate.is_some() && !state.confirmed {
            actions.push(Action::Emit(self.event("input_audio_buffer.speech_stopped",
                json!({"probability":probability,"discarded_reason":"unconfirmed_playback_overlap"}))));
        } else {
            state.turn = state.turn.checked_add(1).ok_or_else(|| invalid("turn sequence exhausted"))?;
            actions.push(Action::Emit(self.event("input_audio_buffer.speech_stopped",
                json!({"turn":state.turn,"probability":probability,"video_frames":images.len(),"format":"pcm_s16le","sample_rate":state.rate,"audio":base64::encode(&audio)}))));
            actions.push(Action::Submit(self.turn(&audio,&images,false,state.turn,state.rate)?));
        }
        state.candidate = None;
        state.confirmed = false;
        Ok(actions)
    }
    fn prefill(&self, audio:&[u8], images:&[Vec<u8>]) -> Result<Vec<Action>> {
        self.validate_media(audio,images)?;
        let mut state = self.state.lock().unwrap();
        let now = self.now();
        if !state.speech || state.active.is_some() || state.prefilling
            || state.candidate.is_some() && !state.confirmed { return Ok(vec![]); }
        let ms = (audio.len()/2*1000/state.rate) as i64;
        if !state.gate.should_schedule(now, ms, images.len() as i64) { return Ok(vec![]); }
        state.gate.mark(now,ms,images.len() as i64);
        state.sequence = state.sequence.checked_add(1).ok_or_else(|| invalid("prefill sequence exhausted"))?;
        state.prefilling = true;
        Ok(vec![Action::SubmitTo {lane:"prefill".into(),turn:self.turn(&audio,&images,true,state.sequence,state.rate)?}])
    }
    fn with_session(&self, mut frame: Value) -> Value {
        frame["session_id"] = json!(self.id);
        frame
    }

}
impl Business for Session {
    fn input_error(&self, error: &Error) -> Value {
        self.event("error", json!({"message":error.to_string(),"fatal":false}))
    }
    fn prepared(&self,input:PreparedInputV1)->BusinessFuture<'_,Vec<Action>> {
        Box::pin(async move {match input {
            PreparedInputV1::SpeechStarted{probability}=>self.speech_started(probability),
            PreparedInputV1::Segment{audio,images,probability}=>self.segment(&audio,&images,probability),
            PreparedInputV1::Prefill{audio,images}=>self.prefill(&audio,&images),
        }})
    }
    fn prefill_ready(&self, audio_ms:i64, video_frames:i64) -> Result<bool> {
        let state=self.state.lock().unwrap();
        Ok(state.speech && state.active.is_none() && !state.prefilling
            && (state.candidate.is_none() || state.confirmed)
            && state.gate.should_schedule(self.now(),audio_ms,video_frames))
    }
    fn opened(&self) -> BusinessFuture<'_, Vec<Action>> {
        Box::pin(async move {
            let state = self.state.lock().unwrap();
            Ok(vec![Action::Emit(self.event("session.created",json!({"generation_id":self.generation,"transport":"websocket_turns","input_contract":"prepared_media_v1","input_format":"pcm_s16le","output_format":"pcm_s16le","sample_rate":state.rate,"prefill":state.gate.policy,"playback":self.config["playback"]})))])
        })
    }
    fn message(&self, value: Value) -> BusinessFuture<'_, Vec<Action>> {
        Box::pin(async move {
            match s(&value, "type", "") {
                "session.update" => Ok(vec![Action::Emit(
                    self.with_session(self.policy.update(value)?),
                )]),
                "media.speech_started" => {
                    if value["version"].as_u64()!=Some(1) {return Err(invalid("prepared speech start requires version=1"));}
                    self.speech_started(value["probability"].as_f64().ok_or_else(||invalid("prepared speech probability required"))?)
                },
                "media.segment" => {
                    let (audio,images)=self.media(&value)?;
                    self.segment(&audio,&images,value["probability"].as_f64().ok_or_else(||invalid("prepared segment probability required"))?)
                },
                "media.prefill" => {let (audio,images)=self.media(&value)?;self.prefill(&audio,&images)},
                "input_audio_buffer.commit" => Ok(vec![
                    Action::EmitQueue {lane:String::new(),frame:self.event("input_audio_buffer.committed",json!({}))},
                    Action::NotifyDrained {lane:String::new(),frame:self.event("input_audio_buffer.drained",json!({}))},
                ]),
                "input_video_buffer.clear" => Ok(vec![Action::Emit(self.event("input_video_buffer.cleared",json!({})))]),
                "input_audio_buffer.append" | "input_video_frame.append" =>
                    Err(invalid("raw media requires the deployment preprocessor before Entry")),
                "playback.ack" => Ok(self
                    .policy
                    .ack(value)
                    .await?
                    .into_iter()
                    .map(|v| Action::Emit(self.with_session(v)))
                    .collect()),
                "response.cancel" => {
                    let mut state = self.state.lock().unwrap();
                    let generation = value["generation_id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .or_else(|| state.active.clone())
                        .or_else(|| state.latest.clone());
                    let Some(generation) = generation else {
                        return Ok(vec![]);
                    };
                    if state.speech && state.candidate.as_deref() == Some(&generation) {
                        state.confirmed = true;
                        state.gate.begin(self.now())
                    }
                    if self.policy.playing(&generation)?.is_none() {
                        return Ok(vec![]);
                    }
                    let mut actions: Vec<_> = self
                        .policy
                        .cancel(&generation)?
                        .into_iter()
                        .map(|v| Action::Emit(self.with_session(v)))
                        .collect();
                    if state.active.as_deref() == Some(&generation) {
                        actions.insert(0, Action::Cancel(Some("realtime_cancel".into())))
                    } else {
                        actions.insert(0, Action::DiscardPending(String::new()))
                    }
                    Ok(actions)
                }
                "session.reset" => {
                    if self.config["playback_schema"].is_object() {
                        self.compute
                            .call("playback_reset", json!({"session":self.id}), &[])
                            .await?;
                    }
                    Ok(vec![Action::Reset(Some("realtime_reset".into()))])
                }
                "session.close" => Ok(vec![Action::Close]),
                _ => Err(invalid("unsupported realtime event")),
            }
        })
    }
    fn prepare(&self, mut turn: GraphTurn) -> BusinessFuture<'_, GraphTurn> {
        Box::pin(async move {
            let prefill = turn.inputs["prefill"].as_bool().unwrap_or(false);
            let number = turn.inputs["number"].as_u64().unwrap_or(0);
            let generation = format!("realtime-{number}-{}", turn.gc_id);
            self.state.lock().unwrap().calls.insert(
                turn.gc_id.clone(),
                Call {
                    generation: generation.clone(),
                    prefill,
                    sequence: number,
                    started: Instant::now(),
                    error: None,
                    cancelled: false,
                    prepared: false,
                },
            );
            let request = self
                .policy
                .request(turn.inputs["media"].clone(), prefill)
                .await;
            let request = match request {
                Ok(req) => req,
                Err(err) => {
                    self.state.lock().unwrap().calls.remove(&turn.gc_id);
                    return Err(err);
                }
            };
            if !prefill {
                if let Err(err) = self.policy.begin(&generation) {
                    self.state.lock().unwrap().calls.remove(&turn.gc_id);
                    return Err(err);
                }
            }
            let mut state = self.state.lock().unwrap();
            let Some(call) = state.calls.get_mut(&turn.gc_id) else {
                return Err(Error::Settled);
            };
            call.prepared = true;
            let frame = if prefill {
                self.event("input_audio_buffer.prefill_started",json!({"prefill_sequence":number,"audio_ms":turn.inputs["audio_ms"],"video_frames":turn.inputs["video_frames"]}))
            } else {
                state.active = Some(generation.clone());
                state.latest = Some(generation.clone());
                self.event("response.created",json!({"generation_id":generation,"turn":number,"video_frames":turn.inputs["video_frames"]}))
            };
            state.pending_created.insert(turn.gc_id.clone(), frame);
            turn.inputs = json!({"input_request":request})
                .as_object()
                .unwrap()
                .clone();
            Ok(turn)
        })
    }
    fn started(&self, turn: &GraphTurn) -> Result<Vec<Value>> {
        Ok(self
            .state
            .lock()
            .unwrap()
            .pending_created
            .remove(&turn.gc_id)
            .into_iter()
            .collect())
    }
    fn output(&self, envelope: ResultEnvelope) -> OriginFuture<Vec<Value>> {
        let state = self.state.clone();
        let output = self.output.clone();
        let policy = self.policy.clone();
        let id = self.id.clone();
        Box::pin(async move {
            let generation = {
                let mut state = state.lock().unwrap();
                let Some(call) = state.calls.get_mut(envelope.request.gc_id()) else {
                    return Ok(vec![]);
                };
                if envelope.kind == ResultKind::Error || envelope.success == Some(false) {
                    let error = envelope
                        .error
                        .clone()
                        .unwrap_or_else(|| "realtime graph failed".into());
                    if [
                        "realtime_cancel",
                        "realtime_barge_in",
                        "realtime_reset",
                        "realtime_socket_closed",
                        "user_cancel",
                        "user_interrupt",
                    ]
                    .contains(&error.as_str())
                    {
                        call.cancelled = true
                    } else {
                        call.error = Some(Error::Runtime(error))
                    }
                    return Ok(vec![]);
                }
                if call.prefill
                    || call.cancelled
                    || !matches!(envelope.kind, ResultKind::Wait | ResultKind::SystemFinish)
                {
                    return Ok(vec![]);
                }
                call.generation.clone()
            };
            if policy.playing(&generation)?.is_none() {
                return Ok(vec![]);
            }
            let data = Arc::unwrap_or_clone(envelope.data);
            let values = if let Some(output) = output {
                output.for_request(envelope.request.gc_id(),Some(envelope.request.session_id())).materialize(data).await.map_err(invalid)?
            } else {
                let plan = output::plan(data, "cpu").map_err(invalid)?;
                if !plan.reads.is_empty() {
                    return Err(invalid("native MM output service required"));
                }
                output::finish(plan.fields)
            };
            policy.output(&generation, values).await.map(|frames| {
                frames
                    .into_iter()
                    .map(|mut frame| {
                        frame["session_id"] = json!(id);
                        frame
                    })
                    .collect()
            })
        })
    }
    fn finished(
        &self,
        gc: String,
        result: Result<()>,
        cancelled: bool,
    ) -> OriginFuture<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        let call = state.calls.remove(&gc);
        state.pending_created.remove(&gc);
        let result = if let Some(call) = call {
            if call.prefill {
                let result = call.error.map_or(result, Err);
                state.prefilling = false;
                if cancelled {
                    Ok(vec![])
                } else {
                    Ok(vec![self.event(if result.is_ok(){"input_audio_buffer.prefill_done"}else{"input_audio_buffer.prefill_failed"},json!({"prefill_sequence":call.sequence,"elapsed_ms":call.started.elapsed().as_millis(),"message":result.err().map(|e|e.to_string())}))])
                }
            } else if !call.prepared {
                Ok(if cancelled {
                    vec![]
                } else {
                    vec![self.event(
                        "error",
                        json!({"message":result.err().map(|e|e.to_string()),"fatal":false}),
                    )]
                })
            } else {
                if state.active.as_deref() == Some(&call.generation) {
                    state.active = None
                }
                self.policy
                    .finish(
                        &call.generation,
                        call.error.map_or(result, Err),
                        cancelled || call.cancelled,
                    )
                    .map(|frames| frames.into_iter().map(|v| self.with_session(v)).collect())
            }
        } else {
            result.map(|_| vec![])
        };
        Box::pin(async move { result })
    }
    fn cancelling(&self, _reset: bool) -> Result<()> {
        for call in self.state.lock().unwrap().calls.values_mut() {
            call.cancelled = true
        }
        Ok(())
    }
    fn cancelled(&self) -> Result<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        state.prefilling = false;
        match state.latest.clone() {
            Some(g) => self
                .policy
                .cancel(&g)
                .map(|frames| frames.into_iter().map(|v| self.with_session(v)).collect()),
            None => Ok(vec![]),
        }
    }
    fn reset(&self) -> Result<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        state.gate.end();
        state.speech = false;
        state.active = None;
        state.latest = None;
        state.candidate = None;
        state.confirmed = false;
        state.prefilling = false;
        state.turn = 0;
        state.sequence = 0;
        self.policy.reset()?;
        Ok(vec![self.event("session.reset", json!({}))])
    }
    fn close_reason(&self) -> Option<&str> {
        Some("realtime_socket_closed")
    }
}

/// Startup declares prepared-turn policy and an explicit playback service. This is shared by all speech-turn examples, without model dispatch.
pub struct Factory {
    pub config: Value,
    pub service: Arc<omni_native_runtime::service_abi::NativeService>,
    pub graph: String,
    pub output: Option<OutputBridge>,
    pub policy_execution: omni_flow_control::extensions::ExecutionContract,
    pub policy: Arc<dyn Fn(&Value, Compute) -> Result<Arc<dyn Policy>> + Send + Sync>,
}
impl super::BusinessFactory for Factory {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {
        self.policy_execution.union(self.service.execution_contract()).union(
            self.output.as_ref().map(OutputBridge::execution_contract)
                .unwrap_or(omni_flow_control::extensions::ExecutionContract::NATIVE))
    }
    fn lanes(&self) -> Vec<String> {
        vec!["prefill".into()]
    }
    fn detach_timeout(&self) -> Option<Duration> {
        Some(Duration::from_secs(3))
    }
    fn duplicate(&self, session: &str) -> Option<Value> {
        Some(
            json!({"type":"error","session_id":session,"message":"realtime session is already attached","fatal":true}),
        )
    }
    fn create(
        &self,
        session: &str,
        request: &omni_flow_control::transport::http::HttpRequest,
    ) -> Result<Arc<dyn Business>> {
        let query: HashMap<_, _> = url::form_urlencoded::parse(
            request
                .uri
                .split_once('?')
                .map(|(_, v)| v)
                .unwrap_or("")
                .as_bytes(),
        )
        .into_owned()
        .collect();
        let client = query
            .get("client_profile")
            .map(String::as_str)
            .unwrap_or("desktop")
            .to_lowercase();
        if !["desktop", "mobile"].contains(&client.as_str()) {
            return Err(invalid("unsupported realtime client profile"));
        }
        let mut config = self.config.clone();
        config["client_profile"] = json!(client);
        config["model"] = query
            .get("model")
            .map(|s| json!(s))
            .unwrap_or_else(|| config["model"].clone());
        config["session_id"] = json!(session);
        let compute = Compute::new(self.service.clone())?;
        let policy = (self.policy)(&config, compute.clone())?;
        let generation = query
            .get("generation_id")
            .cloned()
            .unwrap_or_else(|| session.into());
        Ok(Arc::new(Session::new(
            session.into(),
            generation,
            self.graph.clone(),
            config,
            compute,
            policy,
            self.output.clone(),
        )?))
    }
}

#[cfg(test)]
mod prepared_tests {
    use super::*;
    use omni_native_runtime::service_abi::{ExecutionContract,ExportedService,NativeService,Service,ServiceFuture};
    use std::sync::atomic::{AtomicUsize,Ordering};
    struct ForbiddenCompute(Arc<AtomicUsize>);
    impl Service for ForbiddenCompute {
        fn execution_contract(&self)->ExecutionContract{ExecutionContract::NATIVE}
        fn call(&self,_:Vec<u8>)->ServiceFuture {
            self.0.fetch_add(1,Ordering::SeqCst);
            Box::pin(async{br#"{"error":"Entry must not execute media computation"}"#.to_vec()})
        }
    }
    struct ProtocolPolicy;
    impl Policy for ProtocolPolicy {
        fn request(&self,value:Value,_:bool)->BusinessFuture<'_,Value>{Box::pin(async move{Ok(value)})}
        fn begin(&self,_:&str)->Result<()>{Ok(())}
        fn update(&self,event:Value)->Result<Value>{Ok(event)}
        fn playing(&self,_:&str)->Result<Option<bool>>{Ok(None)}
        fn cancel(&self,_:&str)->Result<Vec<Value>>{Ok(vec![])}
        fn ack(&self,_:Value)->BusinessFuture<'_,Vec<Value>>{Box::pin(async{Ok(vec![])})}
        fn output<'a>(&'a self,_:&'a str,_:Value)->BusinessFuture<'a,Vec<Value>>{Box::pin(async{Ok(vec![])})}
        fn finish(&self,_:&str,result:Result<()>,_:bool)->Result<Vec<Value>>{result.map(|_|vec![])}
        fn reset(&self)->Result<()>{Ok(())}
    }
    fn session()->(Session,Arc<AtomicUsize>) {
        let calls=Arc::new(AtomicUsize::new(0));
        let exported=Arc::new(ExportedService::new(Arc::new(ForbiddenCompute(calls.clone()))));
        let service=unsafe{NativeService::import(exported.table(),exported.clone())}.unwrap();
        let config=json!({"prefill":{"enabled":true,"interval_ms":1,"min_audio_ms":0,"min_audio_growth_ms":0}});
        (Session::new("session".into(),"generation".into(),"graph".into(),config,
            Compute::new(service).unwrap(),Arc::new(ProtocolPolicy),None).unwrap(),calls)
    }
    fn media(kind:&str)->Value{json!({"type":kind,"version":1,"format":"pcm_s16le","sample_rate":16000,"audio":base64::encode([1,0,2,0]),"images":[],"probability":0.8})}
    #[tokio::test]
    async fn prepared_entry_never_opens_or_executes_a_vad_or_sampler() {
        let (session,calls)=session();
        let opened=session.opened().await.unwrap();
        assert!(matches!(&opened[0],Action::Emit(v) if v["input_contract"]=="prepared_media_v1"));
        assert!(session.message(media("media.segment")).await.is_err());
        session.message(json!({"type":"media.speech_started","version":1,"probability":0.8})).await.unwrap();
        let actions=session.message(media("media.segment")).await.unwrap();
        assert!(matches!(&actions[0],Action::CancelLane{lane,..} if lane=="prefill"));
        assert!(matches!(&actions[2],Action::Submit(turn) if turn.inputs["video_frames"]==0));
        session.message(json!({"type":"session.reset"})).await.unwrap();session.reset().unwrap();session.closed().await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst),0);
    }
    #[tokio::test]
    async fn malformed_and_raw_payloads_have_no_graph_side_effect() {
        let (session,calls)=session();
        for value in [json!({"type":"input_audio_buffer.append","audio":"AAAA"}),json!({"type":"input_video_frame.append","image":"/9j/2Q=="}),{
            let mut value=media("media.segment");value["version"]=json!(2);value},{
            let mut value=media("media.segment");value["sample_rate"]=json!(8000);value},{
            let mut value=media("media.segment");value["audio"]=json!("AA==");value}] {
            assert!(session.message(value).await.is_err());
        }
        assert_eq!(session.state.lock().unwrap().turn,0);
        assert_eq!(calls.load(Ordering::SeqCst),0);
    }
    #[test]
    fn prefill_hint_uses_the_original_gate_and_never_spends_budget() {
        let (session,_)=session();
        let mut state=session.state.lock().unwrap();state.speech=true;state.gate.begin(-100);drop(state);
        assert!(session.prefill_ready(50,0).unwrap());assert!(session.prefill_ready(50,0).unwrap());
        assert_eq!(session.state.lock().unwrap().gate.count,0);
        session.state.lock().unwrap().active=Some("active".into());
        assert!(!session.prefill_ready(50,0).unwrap());
    }
}
