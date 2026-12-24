//! Entry-side chunked generation reload policy and state machine.
//!
//! Splits a single logical generation request with a large `max_new_tokens`
//! into sequential graph calls of bounded `chunk_tokens`. Between chunks:
//! - Checks the actual `finish_reason`: only `"length"` with remaining budget
//!   triggers a follow-up chunk; `"stop"`, `"eos"`, `"tool_calls"`, `"error"`,
//!   or budget exhaustion terminates immediately.
//! - Tracks the generated token IDs (or text fallback) and attaches a
//!   `generation_sampling` `RestorePrefix` boundary anchored at the original
//!   prefill length so SGLang restores repetition/frequency/presence penalties
//!   and cross-chunk text stops against the true prefilled sequence length.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

pub const CONFIG_KEY: &str = "reload_chunk_tokens";
pub const SAMPLING_HISTORY_CONTROL: &str = "generation_sampling";

fn invalid(message: impl Into<String>) -> Error {
    Error::Protocol(message.into())
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChunkedReloadConfig {
    pub chunk_tokens: i64,
    pub max_chunks: usize,
}

impl ChunkedReloadConfig {
    pub fn validate(&self) -> Result<()> {
        if self.chunk_tokens < -1 {
            return Err(invalid("reload_chunk_tokens must be >= -1"));
        }
        Ok(())
    }

    pub fn enabled(&self) -> bool {
        self.chunk_tokens > 0
    }

    pub fn effective_max_chunks(&self) -> usize {
        if self.max_chunks == 0 {
            1024
        } else {
            self.max_chunks
        }
    }
}

pub fn resolve_chunk_tokens(inputs: &Map<String, Value>, default_chunk_tokens: i64) -> Result<i64> {
    let from_input = inputs
        .get("input_request")
        .and_then(Value::as_object)
        .and_then(|req| {
            req.get(CONFIG_KEY).or_else(|| {
                req.get("sampling_params")
                    .and_then(Value::as_object)
                    .and_then(|sp| sp.get(CONFIG_KEY))
            })
        });
    match from_input {
        None | Some(Value::Null) => Ok(default_chunk_tokens),
        Some(value) => {
            let parsed = value
                .as_i64()
                .ok_or_else(|| invalid("reload_chunk_tokens must be an integer"))?;
            if parsed < -1 {
                return Err(invalid("reload_chunk_tokens must be >= -1"));
            }
            Ok(parsed)
        }
    }
}

pub fn extract_total_max_new_tokens(inputs: &Map<String, Value>) -> Option<i64> {
    let req = inputs.get("input_request").and_then(Value::as_object)?;
    let raw = req
        .get("sampling_params")
        .and_then(Value::as_object)
        .and_then(|sp| sp.get("max_new_tokens"))
        .or_else(|| req.get("max_new_tokens"))?;
    raw.as_i64().filter(|value| *value > 0)
}

#[derive(Clone, Debug, Default)]
pub struct ChunkObservation {
    pub generated_tokens: Vec<i64>,
    pub generated_token_count: usize,
    pub generated_text: String,
    pub finish_reason: Option<String>,
    pub prefill_len: Option<usize>,
}

impl ChunkObservation {
    pub fn observe_wait(&mut self, payload: &Value, text_output_key: &str) {
        let Some(obj) = payload.as_object() else {
            return;
        };
        if let Some(tokens) = obj.get("output_tokens").and_then(Value::as_array) {
            for item in tokens {
                if let Some(token_id) = item.as_i64() {
                    self.generated_tokens.push(token_id);
                }
            }
            self.generated_token_count = self.generated_tokens.len();
        }
        if let Some(text) = obj.get(text_output_key).and_then(Value::as_str) {
            self.generated_text.push_str(text);
        }
        self.observe_metadata(obj);
    }

    pub fn observe_finish(&mut self, payload: &Value) {
        let Some(obj) = payload.as_object() else {
            return;
        };
        self.observe_metadata(obj);
    }

    fn observe_metadata(&mut self, obj: &Map<String, Value>) {
        if let Some(reason) = extract_finish_reason(obj) {
            self.finish_reason = Some(reason);
        }
        if self.prefill_len.is_none() {
            for key in ["prefill_len", "prompt_len", "input_len"] {
                if let Some(len) = obj.get(key).and_then(Value::as_u64) {
                    self.prefill_len = usize::try_from(len).ok();
                    break;
                }
            }
            if self.prefill_len.is_none() {
                if let Some(steps) = obj.get("step").and_then(Value::as_array) {
                    if let Some(first_step) = steps.first().and_then(Value::as_u64) {
                        if first_step >= 1 {
                            self.prefill_len = usize::try_from(first_step - 1).ok();
                        }
                    }
                }
            }
        }
        if self.generated_token_count == 0 {
            if let Some(count) = obj
                .get("completion_tokens")
                .or_else(|| obj.get("generated_tokens"))
                .and_then(Value::as_u64)
            {
                self.generated_token_count = usize::try_from(count).unwrap_or(0);
            }
        }
    }
}

pub fn extract_finish_reason(obj: &Map<String, Value>) -> Option<String> {
    if let Some(reason) = obj.get("finish_reason") {
        if let Some(text) = reason.as_str() {
            if !text.is_empty() {
                return Some(text.to_owned());
            }
        } else if let Some(inner) = reason.as_object() {
            if let Some(kind) = inner.get("type").and_then(Value::as_str) {
                if !kind.is_empty() {
                    return Some(kind.to_owned());
                }
            }
        }
    }
    if let Some(choices) = obj.get("choices").and_then(Value::as_array) {
        if let Some(reason) = choices
            .first()
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(Value::as_str)
        {
            if !reason.is_empty() {
                return Some(reason.to_owned());
            }
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChunkDecision {
    Continue {
        next_chunk_budget: i64,
        chunk_index: usize,
    },
    Finished,
}

pub struct ChunkedReloadState {
    scope: String,
    chunk_tokens: i64,
    max_chunks: usize,
    total_budget: i64,
    remaining_budget: i64,
    chunk_index: usize,
    base_inputs: Map<String, Value>,
    initial_prompt_len: Option<usize>,
    accumulated_tokens: Vec<i64>,
    accumulated_text: String,
    initial_min_new_tokens: Option<i64>,
}

impl ChunkedReloadState {
    pub fn maybe_new(
        scope: String,
        inputs: &Map<String, Value>,
        chunk_tokens: i64,
        max_chunks: usize,
    ) -> Result<Option<Self>> {
        if chunk_tokens <= 0 {
            return Ok(None);
        }
        let Some(total_budget) = extract_total_max_new_tokens(inputs) else {
            return Ok(None);
        };
        if total_budget <= chunk_tokens {
            return Ok(None);
        }
        let initial_min_new_tokens = inputs
            .get("input_request")
            .and_then(Value::as_object)
            .and_then(|req| req.get("sampling_params"))
            .and_then(Value::as_object)
            .and_then(|sp| sp.get("min_new_tokens"))
            .and_then(Value::as_i64);
        let initial_prompt_len = inputs
            .get("input_request")
            .and_then(Value::as_object)
            .and_then(|req| req.get("input_ids"))
            .and_then(Value::as_array)
            .map(Vec::len);
        Ok(Some(Self {
            scope,
            chunk_tokens,
            max_chunks: if max_chunks == 0 { 1024 } else { max_chunks },
            total_budget,
            remaining_budget: total_budget,
            chunk_index: 0,
            base_inputs: inputs.clone(),
            initial_prompt_len,
            accumulated_tokens: Vec::new(),
            accumulated_text: String::new(),
            initial_min_new_tokens,
        }))
    }

    pub fn chunk_index(&self) -> usize {
        self.chunk_index
    }

    pub fn total_budget(&self) -> i64 {
        self.total_budget
    }

    pub fn remaining_budget(&self) -> i64 {
        self.remaining_budget
    }

    pub fn accumulated_tokens(&self) -> &[i64] {
        &self.accumulated_tokens
    }

    pub fn accumulated_text(&self) -> &str {
        &self.accumulated_text
    }

    pub fn current_chunk_budget(&self) -> i64 {
        self.remaining_budget.min(self.chunk_tokens)
    }

    pub fn build_chunk_inputs(&self) -> Result<Map<String, Value>> {
        let mut inputs = self.base_inputs.clone();
        let req = inputs
            .get_mut("input_request")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| invalid("chunked reload requires object input_request"))?;
        let chunk_budget = self.current_chunk_budget();
        req.remove(CONFIG_KEY);
        if let Some(sp) = req.get_mut("sampling_params").and_then(Value::as_object_mut) {
            sp.remove(CONFIG_KEY);
            sp.insert("max_new_tokens".into(), json!(chunk_budget));
            if let Some(min_tokens) = self.initial_min_new_tokens {
                let consumed = (self.total_budget - self.remaining_budget).max(0);
                let adjusted = (min_tokens - consumed).max(0);
                sp.insert("min_new_tokens".into(), json!(adjusted));
            }
        }
        if req.contains_key("max_new_tokens") {
            req.insert("max_new_tokens".into(), json!(chunk_budget));
        }

        if self.chunk_index > 0 {
            if let Some(input_ids) = req.get_mut("input_ids").and_then(Value::as_array_mut) {
                for &token_id in &self.accumulated_tokens {
                    input_ids.push(json!(token_id));
                }
            } else if !self.accumulated_tokens.is_empty() {
                // Preserve exact generated token IDs rather than re-tokenizing
                // accumulated assistant text (which can cause BPE boundary
                // merges and shift token positions for repetition_penalty).
                req.insert("_reload_append_tokens".into(), json!(self.accumulated_tokens));
            } else if let Some(messages) = req.get_mut("messages").and_then(Value::as_array_mut) {
                let last_is_assistant = messages
                    .last()
                    .and_then(|msg| msg.get("role"))
                    .and_then(Value::as_str)
                    == Some("assistant");
                if last_is_assistant {
                    if let Some(last) = messages.last_mut().and_then(Value::as_object_mut) {
                        let existing = last
                            .get("content")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        last.insert(
                            "content".into(),
                            json!(format!("{existing}{}", self.accumulated_text)),
                        );
                        last.insert("continue_final_message".into(), json!(true));
                    }
                } else {
                    messages.push(json!({
                        "role": "assistant",
                        "content": self.accumulated_text,
                        "continue_final_message": true,
                    }));
                }
            }

            let extra = req
                .entry("input_extra_infos")
                .or_insert_with(|| Value::Object(Map::new()));
            let extra_map = extra
                .as_object_mut()
                .ok_or_else(|| invalid("input_extra_infos must be an object"))?;
            if let Some(prompt_len) = self.initial_prompt_len {
                extra_map.insert(
                    SAMPLING_HISTORY_CONTROL.into(),
                    json!({
                        "kind": "restore_prefix",
                        "scope": self.scope,
                        "start": prompt_len,
                    }),
                );
            }
        }
        Ok(inputs)
    }

    pub fn advance(&mut self, observation: ChunkObservation) -> ChunkDecision {
        if self.initial_prompt_len.is_none() {
            self.initial_prompt_len = observation.prefill_len;
        }
        let generated_count = if !observation.generated_tokens.is_empty() {
            self.accumulated_tokens
                .extend_from_slice(&observation.generated_tokens);
            observation.generated_tokens.len()
        } else {
            observation.generated_token_count
        };
        self.accumulated_text.push_str(&observation.generated_text);

        let chunk_budget = self.current_chunk_budget();
        let consumed = i64::try_from(generated_count)
            .unwrap_or(chunk_budget)
            .max(0);
        let effective_consumed = if consumed == 0
            && observation.finish_reason.as_deref() == Some("length")
        {
            chunk_budget
        } else {
            consumed
        };
        self.remaining_budget = (self.remaining_budget - effective_consumed).max(0);

        let is_length = match observation.finish_reason.as_deref() {
            Some("length") => true,
            Some(_) => false,
            None => consumed >= chunk_budget && chunk_budget > 0,
        };
        if is_length
            && self.remaining_budget > 0
            && self.chunk_index + 1 < self.max_chunks
            && (!self.accumulated_tokens.is_empty() || !self.accumulated_text.is_empty())
        {
            self.chunk_index += 1;
            ChunkDecision::Continue {
                next_chunk_budget: self.current_chunk_budget(),
                chunk_index: self.chunk_index,
            }
        } else {
            ChunkDecision::Finished
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_inputs(max_new_tokens: i64) -> Map<String, Value> {
        json!({
            "input_request": {
                "input_ids": [10, 20, 30],
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "min_new_tokens": 50,
                    "repetition_penalty": 1.2,
                    "temperature": 0.0
                }
            }
        })
        .as_object()
        .unwrap()
        .clone()
    }

    #[test]
    fn splits_budget_across_chunks_and_restores_sampling_prefix() {
        let inputs = sample_inputs(70);
        let mut state = ChunkedReloadState::maybe_new("req-1".into(), &inputs, 32, 16)
            .unwrap()
            .unwrap();

        let chunk0 = state.build_chunk_inputs().unwrap();
        assert_eq!(chunk0["input_request"]["sampling_params"]["max_new_tokens"], 32);
        assert_eq!(chunk0["input_request"]["sampling_params"]["min_new_tokens"], 50);
        assert!(chunk0["input_request"].get("input_extra_infos").is_none());

        let mut obs0 = ChunkObservation::default();
        obs0.observe_wait(&json!({"output_tokens": vec![100; 32], "output_text": "aaa"}), "output_text");
        obs0.observe_finish(&json!({"finish_reason": "length"}));
        assert_eq!(
            state.advance(obs0),
            ChunkDecision::Continue {
                next_chunk_budget: 32,
                chunk_index: 1
            }
        );

        let chunk1 = state.build_chunk_inputs().unwrap();
        assert_eq!(chunk1["input_request"]["sampling_params"]["max_new_tokens"], 32);
        assert_eq!(chunk1["input_request"]["sampling_params"]["min_new_tokens"], 18);
        assert_eq!(chunk1["input_request"]["input_ids"].as_array().unwrap().len(), 35);
        assert_eq!(
            chunk1["input_request"]["input_extra_infos"]["generation_sampling"],
            json!({"kind": "restore_prefix", "scope": "req-1", "start": 3})
        );

        let mut obs1 = ChunkObservation::default();
        obs1.observe_wait(&json!({"output_tokens": vec![101; 32], "output_text": "bbb"}), "output_text");
        obs1.observe_finish(&json!({"finish_reason": {"type": "length"}}));
        assert_eq!(
            state.advance(obs1),
            ChunkDecision::Continue {
                next_chunk_budget: 6,
                chunk_index: 2
            }
        );

        let chunk2 = state.build_chunk_inputs().unwrap();
        assert_eq!(chunk2["input_request"]["sampling_params"]["max_new_tokens"], 6);
        assert_eq!(chunk2["input_request"]["sampling_params"]["min_new_tokens"], 0);
        assert_eq!(chunk2["input_request"]["input_ids"].as_array().unwrap().len(), 67);

        let mut obs2 = ChunkObservation::default();
        obs2.observe_wait(&json!({"output_tokens": vec![102; 6], "output_text": "ccc"}), "output_text");
        obs2.observe_finish(&json!({"finish_reason": "length"}));
        assert_eq!(state.advance(obs2), ChunkDecision::Finished);
        assert_eq!(state.remaining_budget(), 0);
    }

    #[test]
    fn stops_immediately_on_non_length_finish_reason() {
        let inputs = sample_inputs(100);
        let mut state = ChunkedReloadState::maybe_new("req-2".into(), &inputs, 32, 16)
            .unwrap()
            .unwrap();
        let mut obs = ChunkObservation::default();
        obs.observe_wait(&json!({"output_tokens": [1, 2, 3], "output_text": "hi"}), "output_text");
        obs.observe_finish(&json!({"finish_reason": "stop"}));
        assert_eq!(state.advance(obs), ChunkDecision::Finished);
    }

    #[test]
    fn disabled_when_chunk_tokens_nonpositive_or_budget_fits_single_chunk() {
        let inputs = sample_inputs(32);
        assert!(ChunkedReloadState::maybe_new("r".into(), &inputs, 0, 16).unwrap().is_none());
        assert!(ChunkedReloadState::maybe_new("r".into(), &inputs, -1, 16).unwrap().is_none());
        assert!(ChunkedReloadState::maybe_new("r".into(), &inputs, 32, 16).unwrap().is_none());
        assert!(ChunkedReloadState::maybe_new("r".into(), &inputs, 64, 16).unwrap().is_none());
    }

    #[test]
    fn chat_messages_append_assistant_continuation_and_use_reported_prefill_len() {
        let inputs = json!({
            "input_request": {
                "messages": [{"role": "user", "content": "tell a story"}],
                "sampling_params": {"max_new_tokens": 80, "repetition_penalty": 1.1}
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let mut state = ChunkedReloadState::maybe_new("chat-1".into(), &inputs, 32, 16)
            .unwrap()
            .unwrap();
        let mut obs0 = ChunkObservation::default();
        obs0.observe_wait(&json!({"output_text": "Once upon a time", "prefill_len": 15}), "output_text");
        obs0.observe_finish(&json!({"finish_reason": "length"}));
        assert_eq!(
            state.advance(obs0),
            ChunkDecision::Continue {
                next_chunk_budget: 32,
                chunk_index: 1
            }
        );
        let chunk1 = state.build_chunk_inputs().unwrap();
        let messages = chunk1["input_request"]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[1]["content"], "Once upon a time");
        assert_eq!(messages[1]["continue_final_message"], true);
        assert_eq!(
            chunk1["input_request"]["input_extra_infos"]["generation_sampling"],
            json!({"kind": "restore_prefix", "scope": "chat-1", "start": 15})
        );
    }
}
