//! MiniCPM's independent Thinker/Talker histories and official voice prompt.
use omni_flow_compute_entry_realtime::policy::{flag, flattened, get, transform};
use omni_flow_compute_entry_realtime::{
    compute::Compute,
    playback_ledger::{commit_cancelled_turn_history, TrackLedgerStore},
    turns::{Factory, Policy},
    Admission, BusinessFuture, Options,
};
use omni_flow_control::{
    extensions::{Implementation, Registry, Transform},
    Error, Result,
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
fn invalid(e: impl ToString) -> Error {
    Error::Protocol(e.to_string())
}
struct State {
    thinker: i64,
    talker: i64,
    initialized: bool,
    instructions: Value,
    system_message: Option<Value>,
    committed_messages: Vec<Value>,
    pending_user: Option<Value>,
    pending_assistant_text: String,
    generation_user: HashMap<String, Value>,
    generation_assistant_chunks: HashMap<String, Vec<(i64, String)>>,
    ledgers: TrackLedgerStore<Arc<dyn Transform>>,
}
struct Mini {
    config: Value,
    request: Arc<dyn Transform>,
    system: Arc<dyn Transform>,
    compute: Compute,
    state: Mutex<State>,
}
fn ledger(state: &State, generation: &str) -> Result<Arc<dyn Transform>> {
    state.ledgers.get(generation).cloned()
}
impl Policy for Mini {
    fn request(&self, media: Value, prefill: bool) -> BusinessFuture<'_, Value> {
        Box::pin(async move {
            let (cached_system, committed_messages, instructions) = {
                let state = self.state.lock().unwrap();
                (
                    state.system_message.clone(),
                    state.committed_messages.clone(),
                    state.instructions.clone(),
                )
            };
            let prompt = &self.config["system_prompt"];
            let reference = prompt["reference_audio"].as_str().unwrap_or("").trim();
            let system = if let Some(existing) = cached_system {
                existing
            } else {
                let mut audio = Value::Null;
                if !reference.is_empty() {
                    let mut loaded = omni_flow_compute_entry::http_media::load_with_default(
                        vec![reference.into()],
                        HashMap::new(),
                        Some("audio/wav".into()),
                    )
                    .await
                    .map_err(invalid)?;
                    if loaded.len() != 1 {
                        return Err(invalid(format!(
                            "reference audio is not a readable file: {reference}"
                        )));
                    }
                    audio = loaded.remove(0);
                }
                let built = self
                    .system
                    .transform(json!({"prompt":prompt,"media":audio}))?;
                if !built.is_null() {
                    self.state.lock().unwrap().system_message = Some(built.clone());
                }
                built
            };
            if !prefill {
                let mut content = media["images"].as_array().cloned().unwrap_or_default();
                content.push(media["audio"].clone());
                let mut state = self.state.lock().unwrap();
                state.pending_user = Some(json!({"role":"user","content":content}));
                state.pending_assistant_text.clear();
            }
            self.request.transform(json!({"images":media["images"],"audio":media["audio"],"include_system":true,"system_message":system,"history_messages":committed_messages,"instructions":instructions,"reference_audio":reference,"base_step":0,"prefill_only":prefill,"sampling":self.config["sampling_params"],"model":self.config["model"]}))
        })
    }
    fn begin(&self, generation: &str) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if let Some(user_msg) = state.pending_user.take() {
            state.generation_user.insert(generation.into(), user_msg);
        }
        state
            .generation_assistant_chunks
            .insert(generation.into(), Vec::new());
        let ledger = transform(
            "minicpmo.playback",
            json!({"generation_id":generation,"base_thinker_step":state.thinker,"base_talker_step":state.talker}),
        )?;
        if let Some(evicted) = state.ledgers.push(generation, ledger) {
            state.generation_user.remove(&evicted.generation_id);
            state.generation_assistant_chunks.remove(&evicted.generation_id);
        }
        Ok(())
    }
    fn update(&self, event: Value) -> Result<Value> {
        let mut state = self.state.lock().unwrap();
        if self.config["allow_instruction_override"] == true {
            if let Some(v) = event.get("instructions").filter(|v| !v.is_null()) {
                state.instructions = v.clone()
            }
        }
        Ok(json!({"type":"session.updated"}))
    }
    fn playing(&self, generation: &str) -> Result<Option<bool>> {
        let state = self.state.lock().unwrap();
        let Ok(ledger) = ledger(&state, generation) else {
            return Ok(None);
        };
        let latest = get(&ledger, "latest_playback_step")?.as_i64().unwrap_or(-1);
        let played = get(&ledger, "played_playback_step")?.as_i64().unwrap_or(-1);
        if get(&ledger, "cancelled")? == true || get(&ledger, "done")? == true && played >= latest {
            return Ok(None);
        }
        Ok(Some(latest >= 0))
    }
    fn cancel(&self, generation: &str) -> Result<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        let Some(entry) = state.ledgers.get_entry(generation) else {
            return Ok(vec![]);
        };
        let ledger = entry.ledger.clone();
        let sent = entry.finalized;
        flag(&ledger, "cancelled")?;
        let thinker = get(&ledger, "rollback_thinker_step")?;
        let talker = get(&ledger, "rollback_talker_step")?;
        let rollback_step = thinker.as_i64().unwrap_or(0).max(0);
        let base_thinker = get(&ledger, "base_thinker_step")?.as_i64().unwrap_or(0);
        if !sent {
            let state_ref = &mut *state;
            commit_cancelled_turn_history(
                &mut state_ref.committed_messages,
                &mut state_ref.generation_user,
                &mut state_ref.generation_assistant_chunks,
                generation,
                rollback_step > base_thinker,
                rollback_step,
            );
        }
        state.thinker = thinker.as_i64().unwrap_or(0).max(0);
        state.talker = talker.as_i64().unwrap_or(0).max(0);
        if sent {
            return Ok(vec![]);
        }
        state.ledgers.mark_finalized(generation);
        Ok(vec![
            json!({"type":"response.cancelled","generation_id":generation,"playback_step":get(&ledger,"played_playback_step")?,"thinker_step":thinker,"talker_step":talker}),
        ])
    }
    fn ack(&self, event: Value) -> BusinessFuture<'_, Vec<Value>> {
        Box::pin(async move {
            let checkpoint = self
                .compute
                .call(
                    "playback_resolve",
                    json!({"session":self.config["session_id"],"step":event["playback_step"]}),
                    &[],
                )
                .await?;
            let id = checkpoint["generation_id"]
                .as_str()
                .ok_or_else(|| invalid("playback checkpoint omitted generation"))?;
            if event["generation_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .is_some_and(|v| v != id)
            {
                return Err(invalid(
                    "playback.ack generation does not own playback_step",
                ));
            }
            let state = self.state.lock().unwrap();
            let ledger = ledger(&state, id)?;
            ledger.transform(json!({"op":"ack","playback_step":checkpoint["playback_step"],"thinker_step":checkpoint["thinker_step"],"talker_step":checkpoint["talker_step"]}))?;
            Ok(vec![
                json!({"type":"playback.acknowledged","generation_id":id,"playback_step":checkpoint["playback_step"],"thinker_step":checkpoint["thinker_step"],"talker_step":checkpoint["talker_step"]}),
            ])
        })
    }
    fn output<'a>(
        &'a self,
        generation: &'a str,
        mut values: Value,
    ) -> BusinessFuture<'a, Vec<Value>> {
        Box::pin(async move {
            let ledger = { ledger(&self.state.lock().unwrap(), generation)? };
            if get(&ledger, "cancelled")? == true {
                return Ok(vec![]);
            }
            if !values["audio_parts"].is_null() {
                // Only checkpoint metadata crosses the ABI; PCM retains its owner.
                let mut metadata =
                    json!({"audio_parts":true,"decoder_metadata":values["decoder_metadata"]});
                if !values["decoded_sequence_no"].is_null() {
                    metadata["decoded_sequence_no"] = values["decoded_sequence_no"].clone();
                }
                let marks=self.compute.call("playback_output",json!({"session":self.config["session_id"],"generation":generation,"values":metadata}),&[]).await?;
                for key in ["playback_step", "thinker_step", "talker_step"] {
                    values[key] = marks[key].clone();
                }
            }
            if get(&ledger, "cancelled")? == true {
                return Ok(vec![]);
            }
            if !values["step"].is_null() {
                ledger.transform(json!({"op":"thinker","tokens":flattened(&values["output_tokens"]),"steps":flattened(&values["step"])}))?;
                if !get(&ledger, "user_step")?.is_null() {
                    self.state.lock().unwrap().initialized = true;
                }
            }
            let mut frames = vec![];
            let text = values
                .get("output_text")
                .or_else(|| values.get("text"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if !text.is_empty() {
                let end_step = flattened(&values["step"])
                    .into_iter()
                    .filter_map(|v| v.as_i64())
                    .last()
                    .unwrap_or(i64::MAX);
                if let Some(chunks) = self
                    .state
                    .lock()
                    .unwrap()
                    .generation_assistant_chunks
                    .get_mut(generation)
                {
                    chunks.push((end_step, text.to_owned()));
                }
                frames.push(
                    json!({"type":"response.text.delta","generation_id":generation,"text":text}),
                );
            }
            if !values["audio_parts"].is_null() {
                ledger.transform(json!({"op":"audio","playback_step":values["playback_step"],"thinker_step":values["thinker_step"],"talker_step":values["talker_step"]}))?;
                let pcm = omni_flow_compute_entry::http_audio::pcm16_bytes(&values["audio_parts"])
                    .map_err(invalid)?;
                frames.push(json!({"type":"response.audio.delta","generation_id":generation,"format":"pcm_s16le","sample_rate":values.get("sample_rate").cloned().unwrap_or(json!(24000)),"audio":base64::encode(pcm),"playback_step":values["playback_step"],"thinker_step":values["thinker_step"],"talker_step":values["talker_step"]}));
            }
            Ok(frames)
        })
    }
    fn finish(&self, generation: &str, result: Result<()>, cancelled: bool) -> Result<Vec<Value>> {
        if cancelled {
            return self.cancel(generation);
        }
        if let Err(error) = result {
            return Ok(vec![
                json!({"type":"error","generation_id":generation,"message":error.to_string(),"fatal":false}),
            ]);
        }
        let mut state = self.state.lock().unwrap();
        let ledger = ledger(&state, generation)?;
        if get(&ledger, "cancelled")? == true {
            return Ok(vec![]);
        }
        flag(&ledger, "done")?;
        if let Some(user_msg) = state.generation_user.remove(generation) {
            state.committed_messages.push(user_msg);
        }
        if let Some(chunks) = state.generation_assistant_chunks.remove(generation) {
            let full: String = chunks.into_iter().map(|(_, text)| text).collect();
            if !full.is_empty() {
                state
                    .committed_messages
                    .push(json!({"role":"assistant","content":full}));
            }
        }
        state.thinker = get(&ledger, "final_thinker_step")?
            .as_i64()
            .unwrap_or(0)
            .max(0);
        state.talker = get(&ledger, "final_talker_step")?
            .as_i64()
            .unwrap_or(0)
            .max(0);
        state.initialized = true;
        Ok(vec![
            json!({"type":"response.done","generation_id":generation}),
        ])
    }
    fn reset(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        state.thinker = 0;
        state.talker = 0;
        state.initialized = false;
        state.committed_messages.clear();
        state.pending_user = None;
        state.pending_assistant_text.clear();
        state.generation_user.clear();
        state.generation_assistant_chunks.clear();
        state.ledgers.clear();
        Ok(())
    }
}
pub fn register(registry: &Registry) -> Result<()> {
    registry.register_with_context(
        "minicpmo.realtime.v1",
        Arc::new(|config, context| {
            let service = context
                .forward
                .ok_or_else(|| invalid("realtime requires an explicit compute service"))?;
            if !context.graphs.contains_key("send_request") {
                return Err(invalid("realtime requires send_request graph"));
            }
            let factory = Factory {
                config:config.clone(),
                service:service.clone(),
                graph: "send_request".into(),
                output: context.output,
                policy_execution: omni_flow_control::extensions::ExecutionContract::NATIVE,
                policy: Arc::new(|config, compute| {
                    Ok(Arc::new(Mini {
                        config: config.clone(),
                        request: transform("minicpmo.realtime_request", json!({}))?,
                        system: transform("minicpmo.system_prompt", json!({}))?,
                        compute,
                        state: Mutex::new(State {
                            thinker: 0,
                            talker: 0,
                            initialized: false,
                            instructions: config.get("instructions").cloned().unwrap_or(json!("")),
                            system_message: None,
                            committed_messages: Vec::new(),
                            pending_user: None,
                            pending_assistant_text: String::new(),
                            generation_user: HashMap::new(),
                            generation_assistant_chunks: HashMap::new(),
                            ledgers: TrackLedgerStore::new(32),
                        }),
                    }))
                }),
            };
            Ok(Implementation::Http(
                omni_flow_compute_entry_realtime::http_implementation(
                    Arc::new(omni_flow_realtime_media::frontend::RawMediaFactory::new(Arc::new(factory),config,service)?),
                    context.graphs,
                    Options {
                        admission: Admission::Wait,
                        max_message_bytes: 24 * 1024 * 1024,
                        max_pending_graphs: 8,
                        heartbeat_s: Some(20.),
                    },
                )?,
            ))
        }),
    )
}
