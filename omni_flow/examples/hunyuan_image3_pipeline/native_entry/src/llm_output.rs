//! Checkpoint token protocol for the AR phase; no graph lifecycle ownership.
use omni_flow_compute_entry::tokenizer::RequestCodec;
use omni_flow_control::{extensions::Transform, Error, Result};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

const THINK_START: i64 = 128023;
const THINK_END: i64 = 128024;
const ANSWER_START: i64 = 128025;
const ANSWER_END: i64 = 128026;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum UnderstandPhase {
    #[default]
    Normal,
    InThink,
    InAnswer,
    AfterAnswer,
}

#[derive(Default)]
struct State {
    text: String,
    tokens: Vec<i64>,
    finished: bool,
    phase: UnderstandPhase,
}
#[derive(Default)]
pub struct LlmOutput {
    state: Mutex<State>,
    understanding: bool,
    openai_deltas: bool,
    codec: Option<Arc<RequestCodec>>,
}
impl LlmOutput {
    pub fn understand() -> Self {
        Self {
            state: Mutex::new(State::default()),
            understanding: true,
            openai_deltas: false,
            codec: None,
        }
    }
    pub fn understand_openai(codec: Option<Arc<RequestCodec>>) -> Self {
        Self {
            state: Mutex::new(State::default()),
            understanding: true,
            openai_deltas: true,
            codec,
        }
    }
}
fn ratio(token: i64) -> bool {
    (128044..=128076).contains(&token) || (130103..=130106).contains(&token)
}
fn decode_span(codec: Option<&RequestCodec>, ids: &[i64]) -> Option<String> {
    let codec = codec?;
    let u32_ids: Option<Vec<u32>> = ids.iter().map(|&id| u32::try_from(id).ok()).collect();
    let u32_ids = u32_ids?;
    let decoded = codec
        .process(&json!({"decode_ids": u32_ids, "skip_special_tokens": true}))
        .ok()?;
    decoded["text"].as_str().map(str::to_owned)
}
fn build_understand_deltas(
    phase: &mut UnderstandPhase,
    tokens: &[i64],
    text: &str,
    codec: Option<&RequestCodec>,
) -> Vec<Value> {
    if tokens.is_empty() {
        if text.is_empty() {
            return vec![];
        }
        return match *phase {
            UnderstandPhase::InThink => vec![json!({"delta": {"reasoning_content": text}})],
            UnderstandPhase::AfterAnswer => vec![],
            UnderstandPhase::Normal | UnderstandPhase::InAnswer => {
                vec![json!({"delta": {"content": text}})]
            }
        };
    }
    let mut runs: Vec<(UnderstandPhase, Vec<i64>)> = Vec::new();
    let mut discarded_after_answer = false;
    for &token in tokens {
        match token {
            THINK_START => *phase = UnderstandPhase::InThink,
            THINK_END | ANSWER_START => *phase = UnderstandPhase::InAnswer,
            ANSWER_END => *phase = UnderstandPhase::AfterAnswer,
            _ => {
                let target = *phase;
                if target == UnderstandPhase::AfterAnswer {
                    discarded_after_answer = true;
                    continue;
                }
                let is_reasoning = target == UnderstandPhase::InThink;
                if let Some((last_phase, last_ids)) = runs.last_mut() {
                    if (*last_phase == UnderstandPhase::InThink) == is_reasoning {
                        last_ids.push(token);
                        continue;
                    }
                }
                runs.push((target, vec![token]));
            }
        }
    }
    let mut deltas: Vec<Value> = Vec::new();
    if runs.len() == 1 {
        let (run_phase, ref run_ids) = runs[0];
        let segment = if !discarded_after_answer {
            text.to_owned()
        } else {
            decode_span(codec, run_ids).unwrap_or_else(|| text.to_owned())
        };
        if !segment.is_empty() {
            let key = if run_phase == UnderstandPhase::InThink {
                "reasoning_content"
            } else {
                "content"
            };
            deltas.push(json!({"delta": {key: segment}}));
        }
    } else if runs.len() > 1 {
        for (run_phase, run_ids) in &runs {
            let Some(segment) = decode_span(codec, run_ids) else {
                continue;
            };
            if segment.is_empty() {
                continue;
            }
            let key = if *run_phase == UnderstandPhase::InThink {
                "reasoning_content"
            } else {
                "content"
            };
            deltas.push(json!({"delta": {key: segment}}));
        }
        if deltas.is_empty() && !text.is_empty() {
            let key = if *phase == UnderstandPhase::InThink {
                "reasoning_content"
            } else {
                "content"
            };
            deltas.push(json!({"delta": {key: text}}));
        }
    }
    if deltas.is_empty() {
        let key = if *phase == UnderstandPhase::InThink {
            "reasoning_content"
        } else {
            "content"
        };
        deltas.push(json!({"delta": {key: ""}}));
    }
    deltas
}
impl Transform for LlmOutput {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> Result<Value> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Runtime("LLM output lock poisoned".into()))?;
        if state.finished {
            return Ok(json!({"frames":[]}));
        }
        if value.get("finish").and_then(Value::as_bool) == Some(true) {
            state.finished = true;
            let ratio = if self.understanding {
                None
            } else {
                state
                    .tokens
                    .iter()
                    .rev()
                    .copied()
                    .find(|token| ratio(*token))
            };
            let text = std::mem::take(&mut state.text);
            let tokens = std::mem::take(&mut state.tokens);
            let terminal = if ratio.is_none() && !self.understanding {
                json!({"kind":"finish","task":"auto_split","phase":"llm",
                "data":{"full_output_text":text,"full_output_tokens":tokens}})
            } else {
                Value::Null
            };
            return Ok(
                json!({"frames":[],"summary":{"text":text,"tokens":tokens,"ratio_token":ratio,"terminal_frame":terminal}}),
            );
        }
        let data = &value["data"];
        // Validate the entire token batch before mutating the aggregate.
        let tokens = match data.get("output_tokens") {
            None | Some(Value::Null) => vec![],
            Some(Value::Array(values)) => values
                .iter()
                .map(|v| {
                    v.as_i64().ok_or_else(|| {
                        Error::Protocol("output_tokens must contain integers".into())
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            Some(value) => vec![value
                .as_i64()
                .ok_or_else(|| Error::Protocol("output_tokens must contain integers".into()))?],
        };
        let text = match data.get("output_text") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(value)) => value.clone(),
            Some(Value::Array(values)) => values
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string())
                })
                .collect(),
            Some(value) => value.to_string(),
        };
        let deltas = if self.understanding && self.openai_deltas {
            Some(build_understand_deltas(
                &mut state.phase,
                &tokens,
                &text,
                self.codec.as_deref(),
            ))
        } else {
            None
        };
        state.tokens.extend(tokens);
        state.text.push_str(&text);
        let frames = if value.get("wait").and_then(Value::as_bool) == Some(true) {
            if self.understanding {
                if let Some(deltas) = deltas {
                    let mut payload = data.as_object().cloned().unwrap_or_default();
                    payload.insert("response_deltas".into(), json!(deltas));
                    vec![json!({"kind":"wait","task":"understand","data":Value::Object(payload)})]
                } else {
                    vec![json!({"kind":"wait","task":"understand","data":data})]
                }
            } else if !text.is_empty() {
                vec![
                    json!({"kind":"wait","task":"auto_split","phase":"llm","data":{"output_text":text}}),
                ]
            } else {
                vec![]
            }
        } else {
            vec![]
        };
        Ok(json!({"frames":frames}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn understand_openai_routes_think_and_answer_without_redecoding_single_phase() {
        let output = LlmOutput::understand_openai(None);
        let f1 = output
            .transform(json!({"wait": true, "data": {"output_tokens": [THINK_START, 10], "output_text": "step1"}}))
            .unwrap();
        assert_eq!(
            f1["frames"][0]["data"]["response_deltas"],
            json!([{"delta": {"reasoning_content": "step1"}}])
        );
        let f2 = output
            .transform(json!({"wait": true, "data": {"output_tokens": [11, THINK_END], "output_text": " step2"}}))
            .unwrap();
        assert_eq!(
            f2["frames"][0]["data"]["response_deltas"],
            json!([{"delta": {"reasoning_content": " step2"}}])
        );
        let f3 = output
            .transform(json!({"wait": true, "data": {"output_tokens": [ANSWER_START, 12, ANSWER_END], "output_text": "Green"}}))
            .unwrap();
        assert_eq!(
            f3["frames"][0]["data"]["response_deltas"],
            json!([{"delta": {"content": "Green"}}])
        );
        let f4 = output
            .transform(json!({"wait": true, "data": {"output_tokens": [99], "output_text": "trailing"}}))
            .unwrap();
        assert_eq!(
            f4["frames"][0]["data"]["response_deltas"],
            json!([{"delta": {"content": ""}}])
        );
    }

    #[test]
    fn understand_openai_splits_straddling_think_and_answer_chunk() {
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "thought": 1, "Green": 2, "noise": 3},
                "unk_token": "<unk>"
            }
        })
        .to_string();
        let codec = Arc::new(RequestCodec::new(&tokenizer, None, None).unwrap());
        let output = LlmOutput::understand_openai(Some(codec));
        let f1 = output
            .transform(json!({
                "wait": true,
                "data": {
                    "output_tokens": [THINK_START, 1, THINK_END, ANSWER_START, 2, ANSWER_END, 3],
                    "output_text": "thought Green noise"
                }
            }))
            .unwrap();
        assert_eq!(
            f1["frames"][0]["data"]["response_deltas"],
            json!([
                {"delta": {"reasoning_content": "thought"}},
                {"delta": {"content": "Green"}}
            ])
        );
    }
}
