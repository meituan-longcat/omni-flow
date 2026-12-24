//! Invocation-local graph result conversion. Transport, graph ownership and ACK
//! stay with the caller; no additional graph activation or producer protocol.
use crate::{
    chat_request,
    detokenize::{CodecConfig, Codecs, OutputStream},
    openai::{ChatOptions, ChatState},
    tool_output::{ToolParseFailureMode, ToolProtocol},
    Error, Result,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// False is an exact pass-through: no tokenizer assets or tool parser needed.
    pub decode_text: bool,
    #[serde(default)]
    pub codecs: Vec<CodecConfig>,
    #[serde(default)]
    pub tool_protocol: Option<ToolProtocol>,
    #[serde(default)]
    pub tool_parse_failure_mode: ToolParseFailureMode,
    #[serde(default)]
    pub reasoning_tags: bool,
    #[serde(default)]
    pub initial_in_reasoning: Option<bool>,
    #[serde(default)]
    pub dynamic_initial_in_reasoning: bool,
    #[serde(default)]
    pub reasoning_exit_markers: Vec<String>,
}
pub struct Factory {
    config: Config,
    codecs: Option<Codecs>,
}
impl Factory {
    pub fn new(config: Config) -> Result<Self> {
        let codecs = if config.decode_text {
            if config.codecs.is_empty() {
                return Err(Error::Protocol(
                    "decode_text requires tokenizer codecs".into(),
                ));
            }
            Some(Codecs::new(config.codecs.clone())?)
        } else {
            None
        };
        Ok(Self { config, codecs })
    }
    pub fn stream(&self, request: &Map<String, Value>) -> Result<Formatter> {
        let Some(codecs) = &self.codecs else {
            return Ok(Formatter {
                state: None,
                finished: false,
            });
        };
        let mut request = chat_request::output_request(request)?;
        request.entry("messages").or_insert_with(|| json!([]));
        let request = chat_request::normalize_owned(request)?;
        let (protocol, names, parallel) =
            chat_request::output_protocol_normalized(&request, self.config.tool_protocol.clone())?;
        let preserve = protocol.is_some() || self.config.reasoning_tags;
        let mut stream = codecs.stream(preserve);
        stream.configure(request["sampling_params"].as_object().unwrap(), preserve)?;
        let resolved_initial = if self.config.reasoning_tags && self.config.dynamic_initial_in_reasoning {
            Some(chat_request::resolve_initial_in_reasoning(
                &request,
                self.config.initial_in_reasoning,
            ))
        } else {
            self.config.initial_in_reasoning
        };
        let chat = ChatState::new(ChatOptions {
            request_id: crate::http_request::identifier()?,
            model: String::new(),
            stream: true,
            created: 0,
            output_text_keys: self
                .config
                .codecs
                .iter()
                .map(|codec| codec.text_field.clone())
                .collect(),
            text_frame_kinds: vec!["wait".into()],
            media_fields: vec![],
            media_frame_kinds: vec![],
            action_fields: vec![],
            extension_fields: vec![],
            reasoning_tags: self.config.reasoning_tags,
            emit_ack: false,
            initial_in_reasoning: resolved_initial,
            reasoning_exit_markers: self.config.reasoning_exit_markers.clone(),
            preformatted: false,
            audio_field: None,
            tool_protocol: protocol,
            tool_names: names,
            parallel_tool_calls: parallel,
            tool_parse_failure_mode: self.config.tool_parse_failure_mode,
        })?;
        Ok(Formatter {
            state: Some((stream, chat)),
            finished: false,
        })
    }
}
pub struct Formatter {
    state: Option<(OutputStream, ChatState)>,
    finished: bool,
}
impl Formatter {
    pub fn is_active(&self) -> bool {
        self.state.is_some()
    }
    /// Consume only actual WAIT deltas. FINISH summaries can repeat token IDs
    /// and must never be fed into this method as a second delta.
    pub fn wait(&mut self, fields: Map<String, Value>) -> Result<Map<String, Value>> {
        if self.finished {
            return Err(Error::Protocol("graph results already finished".into()));
        }
        self.convert(fields, false)
    }
    /// Flush once on the graph's successful terminal boundary. Return a tail
    /// separately so the caller can preserve the original terminal envelope.
    pub fn finish(&mut self) -> Result<Map<String, Value>> {
        if self.finished {
            return Ok(Map::new());
        }
        self.finished = true;
        let result = self.convert(Map::new(), true);
        self.state.take();
        result
    }
    /// Error/cancellation does not manufacture a successful tool-call completion.
    pub fn abort(&mut self) {
        self.finished = true;
        self.state.take();
    }
    fn convert(
        &mut self,
        mut fields: Map<String, Value>,
        terminal: bool,
    ) -> Result<Map<String, Value>> {
        let Some((stream, chat)) = &mut self.state else {
            return Ok(fields);
        };
        if terminal {
            fields.insert("output_tokens".into(), json!([]));
        }
        stream.consume(&mut fields, terminal)?;
        let mut frames = chat.frame("wait", json!(fields), vec![])?;
        if terminal {
            frames.extend(chat.finish());
        }
        if chat.has_error() {
            return Err(Error::Protocol(
                "incomplete or invalid response tool call".into(),
            ));
        }
        let deltas = frames
            .into_iter()
            .map(|frame| frame["choices"][0].clone())
            .collect::<Vec<_>>();
        let content = deltas
            .iter()
            .filter_map(|value| value["delta"]["content"].as_str())
            .collect::<String>();
        let reasoning = deltas
            .iter()
            .filter_map(|value| value["delta"]["reasoning_content"].as_str())
            .collect::<String>();
        let calls = deltas
            .iter()
            .filter_map(|value| value["delta"]["tool_calls"].as_array())
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        fields.insert("output_text".into(), json!(content));
        if !reasoning.is_empty() {
            fields.insert("reasoning_content".into(), json!(reasoning));
        }
        if !calls.is_empty() {
            fields.insert("tool_calls".into(), json!(calls));
        }
        fields.insert("response_deltas".into(), json!(deltas));
        Ok(fields)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn factory(enabled: bool) -> Factory {
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(
                    (0..256)
                        .map(|i| (format!("<0x{i:02X}>"), i))
                        .collect::<tokenizers::models::bpe::Vocab>(),
                    vec![],
                )
                .byte_fallback(true)
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(
            tokenizers::decoders::byte_fallback::ByteFallback::new(),
        ));
        Factory::new(Config {
            decode_text: enabled,
            codecs: vec![CodecConfig {
                tokenizer_json: tokenizer.to_string(false).unwrap(),
                token_ids_field: "output_tokens".into(),
                text_field: "output_text".into(),
                skip_special_tokens: true,
                eos_token_ids: vec![],
            }],
            tool_protocol: None,
            tool_parse_failure_mode: ToolParseFailureMode::Error,
            reasoning_tags: false,
            initial_in_reasoning: None,
            dynamic_initial_in_reasoning: false,
            reasoning_exit_markers: vec![],
        })
        .unwrap()
    }
    #[test]
    fn disabled_is_exact_passthrough_without_request_or_assets() {
        let factory = Factory::new(Config {
            decode_text: false,
            codecs: vec![],
            tool_protocol: None,
            tool_parse_failure_mode: ToolParseFailureMode::Error,
            reasoning_tags: false,
            initial_in_reasoning: None,
            dynamic_initial_in_reasoning: false,
            reasoning_exit_markers: vec![],
        })
        .unwrap();
        let mut stream = factory.stream(&Map::new()).unwrap();
        let fields =
            json!({"output_tokens":[1,2],"output_text":"backend text","audio":{"ref":"unchanged"}})
                .as_object()
                .unwrap()
                .clone();
        assert_eq!(stream.wait(fields.clone()).unwrap(), fields);
        assert!(stream.finish().unwrap().is_empty());
    }
    #[test]
    fn native_terminal_flushes_once_without_replaying_token_ids() {
        let mut stream = factory(true)
            .stream(
                json!({"messages":[{"role":"user","content":"hello"}]})
                    .as_object()
                    .unwrap(),
            )
            .unwrap();
        let mut text = String::new();
        for token in "你🙂".as_bytes() {
            let result = stream
                .wait(
                    json!({"output_tokens":[token]})
                        .as_object()
                        .unwrap()
                        .clone(),
                )
                .unwrap();
            text.push_str(result["output_text"].as_str().unwrap());
        }
        text.push_str(stream.finish().unwrap()["output_text"].as_str().unwrap());
        assert_eq!(text, "你🙂");
        assert!(stream.finish().unwrap().is_empty());
        assert!(stream.wait(Map::new()).is_err());
    }
    #[test]
    fn media_request_and_alternate_text_channel_share_native_conversion() {
        let mut config = factory(true).config;
        let mut alternate = config.codecs[0].clone();
        alternate.token_ids_field = "output_tokens_a".into();
        alternate.text_field = "output_text_a".into();
        config.codecs.push(alternate);
        let factory = Factory::new(config).unwrap();
        // ASR and media inputs need no chat messages to decode their results.
        let mut a = factory
            .stream(json!({"audio":"input.wav"}).as_object().unwrap())
            .unwrap();
        let mut b = factory.stream(&Map::new()).unwrap();
        let partial = a
            .wait(
                json!({"output_tokens_a":[228],"audio":{"ref":"unchanged"}})
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap();
        assert_eq!(partial["output_text"], "");
        assert_eq!(partial["audio"], json!({"ref":"unchanged"}));
        let independent = b
            .wait(
                json!({"output_tokens_a":[120]})
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap();
        assert_eq!(independent["output_text"], "x");
        let complete = a
            .wait(
                json!({"output_tokens_a":[189,160]})
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap();
        assert_eq!(complete["output_text_a"], "你");
        assert_eq!(complete["output_text"], "你");
        assert_eq!(complete["response_deltas"][0]["delta"]["content"], "你");
        assert_eq!(a.finish().unwrap()["output_text"], "");
    }
    #[test]
    fn truncated_tool_calls_fail_on_successful_graph_end_but_abort_does_not_flush() {
        let request = json!({"messages":[{"role":"user","content":"hello"}],"tool_choice":"required",
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]});
        for abort in [false, true] {
            let mut stream = factory(true).stream(request.as_object().unwrap()).unwrap();
            stream
                .wait(
                    json!({"output_tokens":b"[{\"name\":\"f\",\"parameters\":{\"x\":".to_vec()})
                        .as_object()
                        .unwrap()
                        .clone(),
                )
                .unwrap();
            if abort {
                stream.abort();
                assert!(stream.finish().unwrap().is_empty());
            } else {
                assert!(stream.finish().is_err());
            }
        }
    }
}
