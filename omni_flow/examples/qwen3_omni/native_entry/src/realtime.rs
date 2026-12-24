//! Qwen's token/audio alignment policy; all transport and graph ownership is shared.
use omni_flow_compute_entry_realtime::policy::{flag, flattened, get, transform};
use omni_flow_compute_entry_realtime::{
    playback_ledger::{commit_cancelled_turn_history, TrackLedgerStore},
    turns::{Factory, Policy},
    Admission, BusinessFuture, Options,
};
use omni_flow_control::{
    extensions::{Implementation, Registry, Transform},
    Error, Result,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
fn invalid(e: impl ToString) -> Error {
    Error::Protocol(e.to_string())
}
struct State {
    step: i64,
    token: Value,
    voice: Value,
    instructions: Value,
    committed_messages: Vec<Value>,
    pending_user: Option<Value>,
    generation_user: std::collections::HashMap<String, Value>,
    generation_assistant_chunks: std::collections::HashMap<String, Vec<(i64, String)>>,
    ledgers: TrackLedgerStore<Arc<dyn Transform>>,
}
struct Qwen {
    config: Value,
    request: Arc<dyn Transform>,
    state: Mutex<State>,
}
fn ledger(state: &State, generation: &str) -> Result<Arc<dyn Transform>> {
    state.ledgers.get(generation).cloned()
}
impl Policy for Qwen {
    fn request(&self, media: Value, prefill: bool) -> BusinessFuture<'_, Value> {
        Box::pin(async move {
            let mut state = self.state.lock().unwrap();
            let mut content = vec![media["audio"].clone()];
            content.extend(media["images"].as_array().cloned().unwrap_or_default());
            if !prefill {
                state.pending_user = Some(json!({"role":"user","content":content}));
            }
            self.request.transform(json!({"content":content,"instructions":state.instructions,"history_messages":state.committed_messages,"base_step":0,"prefill_only":prefill,"committed_step":0,"committed_token_id":Value::Null,
            "codec_chunk_frames":self.config["playback"]["codec_chunk_frames"],"sampling":self.config["sampling_params"],"talker_sampling":self.config["talker_sampling_params"],"model":self.config["model"],"voice":state.voice}))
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
            "qwen3_omni.playback",
            json!({"base_step":state.step,"base_token_id":state.token}),
        )?;
        if let Some(evicted) = state.ledgers.push(generation, ledger) {
            state.generation_user.remove(&evicted.generation_id);
            state.generation_assistant_chunks.remove(&evicted.generation_id);
        }
        Ok(())
    }
    fn update(&self, event: Value) -> Result<Value> {
        let mut state = self.state.lock().unwrap();
        if let Some(voice) = event.get("voice").filter(|v| !v.is_null()) {
            state.voice = voice.clone()
        }
        if self.config["allow_instruction_override"] == true {
            if let Some(v) = event.get("instructions").filter(|v| !v.is_null()) {
                state.instructions = v.clone()
            }
        }
        Ok(json!({"type":"session.updated","voice":state.voice}))
    }
    fn playing(&self, generation: &str) -> Result<Option<bool>> {
        let state = self.state.lock().unwrap();
        let Ok(ledger) = ledger(&state, generation) else {
            return Ok(None);
        };
        if get(&ledger, "still_playing")? != true {
            return Ok(None);
        }
        Ok(Some(
            get(&ledger, "generated_samples")?.as_u64().unwrap_or(0) > 0,
        ))
    }
    fn cancel(&self, generation: &str) -> Result<Vec<Value>> {
        let mut state = self.state.lock().unwrap();
        let Some(entry) = state.ledgers.get_entry(generation) else {
            return Ok(vec![]);
        };
        let ledger = entry.ledger.clone();
        let sent = entry.finalized;
        flag(&ledger, "cancelled")?;
        let step = get(&ledger, "rollback_step")?;
        let rollback = step.as_i64().unwrap_or(0).max(0);
        let base = get(&ledger, "base_step")?.as_i64().unwrap_or(0);
        if !sent {
            let state_ref = &mut *state;
            commit_cancelled_turn_history(
                &mut state_ref.committed_messages,
                &mut state_ref.generation_user,
                &mut state_ref.generation_assistant_chunks,
                generation,
                rollback > base,
                rollback,
            );
        }
        state.step = step.as_i64().unwrap_or(0).max(0);
        state.token = if state.step == 0 {
            Value::Null
        } else {
            ledger.transform(json!({"op":"token","step":state.step}))?
        };
        if sent {
            return Ok(vec![]);
        }
        state.ledgers.mark_finalized(generation);
        Ok(vec![
            json!({"type":"response.cancelled","generation_id":generation,"played_samples":get(&ledger,"played_samples")?,"generated_samples":get(&ledger,"generated_samples")?,"rollback_step":step}),
        ])
    }
    fn ack(&self, event: Value) -> BusinessFuture<'_, Vec<Value>> {
        Box::pin(async move {
            let state = self.state.lock().unwrap();
            let id = event["generation_id"]
                .as_str()
                .ok_or_else(|| invalid("playback generation required"))?;
            let ledger = ledger(&state, id)?;
            let step=ledger.transform(json!({"op":"ack","audio_seq":event.get("audio_seq").unwrap_or(&json!(-1)),"played_samples":event.get("played_samples").unwrap_or(&json!(-1))}))?;
            Ok(vec![
                json!({"type":"playback.acknowledged","generation_id":id,"audio_seq":event["audio_seq"],"played_samples":get(&ledger,"played_samples")?,"generated_samples":get(&ledger,"generated_samples")?,"thinker_step":step}),
            ])
        })
    }
    fn output<'a>(&'a self, generation: &'a str, values: Value) -> BusinessFuture<'a, Vec<Value>> {
        Box::pin(async move {
            let state = self.state.lock().unwrap();
            let ledger = ledger(&state, generation)?;
            if get(&ledger, "cancelled")? == true {
                return Ok(vec![]);
            }
            if !values["step"].is_null() || !values["output_tokens"].is_null() {
                ledger.transform(json!({"op":"thinker","tokens":flattened(&values["output_tokens"]),"steps":flattened(&values["step"])}))?;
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
                drop(state);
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
                let rate = values["sample_rate"].as_u64().unwrap_or(24000);
                let bytes =
                    omni_flow_compute_entry::http_audio::pcm16_bytes(&values["audio_parts"])
                        .map_err(invalid)?;
                let seq = get(&ledger, "latest_audio_seq")?.as_i64().unwrap_or(-1) + 1;
                let encoded = base64::encode(&bytes);
                let checkpoint=ledger.transform(json!({"op":"audio","audio_seq":seq,"pcm_samples":bytes.len()/2,"sample_rate":rate,"decoder_metadata":values["decoder_metadata"],"alignment_lag_tokens":self.config["playback"]["alignment_lag_tokens"]}))?;
                let count = get(&ledger, "generated_samples")?;
                let samples = count.as_u64().unwrap_or(0);
                let mut frame = json!({"type":"response.audio.delta","generation_id":generation,"format":"pcm_s16le","sample_rate":rate,"audio_seq":seq,"pcm_end_sample":count,"audio_end_ms":(samples as f64*1000./rate as f64).round_ties_even() as u64,"audio":encoded});
                frame
                    .as_object_mut()
                    .unwrap()
                    .extend(checkpoint.as_object().unwrap().clone());
                frames.push(frame);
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
        if let Some(step) = get(&ledger, "candidate_step")?.as_i64() {
            state.step = step.max(0);
            state.token = ledger.transform(json!({"op":"token","step":state.step}))?;
        }
        Ok(vec![
            json!({"type":"response.done","generation_id":generation}),
        ])
    }
    fn reset(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        state.step = 0;
        state.token = Value::Null;
        state.committed_messages.clear();
        state.pending_user = None;
        state.generation_user.clear();
        state.generation_assistant_chunks.clear();
        state.ledgers.clear();
        Ok(())
    }
}
pub fn register(registry: &Registry) -> Result<()> {
    registry.register_with_context(
        "qwen3_omni.realtime.v1",
        Arc::new(|config, context| {
            let service = context
                .forward
                .ok_or_else(|| invalid("realtime requires an explicit compute service"))?;
            if !context.graphs.contains_key("chat") {
                return Err(invalid("realtime requires chat graph"));
            }
            let factory = Factory {
                config:config.clone(),
                service:service.clone(),
                graph: "chat".into(),
                output: context.output,
                policy_execution: omni_flow_control::extensions::ExecutionContract::NATIVE,
                policy: Arc::new(|config, _compute| {
                    Ok(Arc::new(Qwen {
                        config: config.clone(),
                        request: transform("qwen3_omni.realtime_request", json!({}))?,
                        state: Mutex::new(State {
                            step: 0,
                            token: Value::Null,
                            voice: config["transport"]
                                .get("voice")
                                .cloned()
                                .unwrap_or(json!("Ethan")),
                            instructions: config.get("instructions").cloned().unwrap_or(json!("")),
                            committed_messages: Vec::new(),
                            pending_user: None,
                            generation_user: std::collections::HashMap::new(),
                            generation_assistant_chunks: std::collections::HashMap::new(),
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
