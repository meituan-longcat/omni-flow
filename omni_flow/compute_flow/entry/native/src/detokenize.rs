//! Request-owned incremental token decoding. The route holds immutable assets;
//! each response holds its own cursor and runs CPU work on native workers.
use crate::{Error, Result};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::sync::Arc;
use tokenizers::Tokenizer;
fn invalid(message: impl ToString) -> Error {
    Error::Protocol(message.to_string())
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodecConfig {
    pub tokenizer_json: String,
    #[serde(default = "ids_field")]
    pub token_ids_field: String,
    #[serde(default = "text_field")]
    pub text_field: String,
    #[serde(default)]
    pub skip_special_tokens: bool,
    #[serde(default)]
    pub eos_token_ids: Vec<u32>,
}
fn ids_field() -> String {
    "output_tokens".into()
}
fn text_field() -> String {
    "output_text".into()
}
pub struct Codec {
    tokenizer: Arc<Tokenizer>,
    fast_table: Option<Arc<omni_native_runtime::text_codec::FastByteDecoderTable>>,
    config: CodecConfig,
}
impl Codec {
    pub fn new(config: CodecConfig) -> Result<Self> {
        if config.token_ids_field.is_empty()
            || config.text_field.is_empty()
            || config.token_ids_field == config.text_field
        {
            return Err(invalid(
                "output codec needs distinct token ID and text fields",
            ));
        }
        let tokenizer = Tokenizer::from_bytes(config.tokenizer_json.as_bytes()).map_err(invalid)?;
        let fast_table = omni_native_runtime::text_codec::FastByteDecoderTable::try_from_tokenizer(&tokenizer);
        Ok(Self { tokenizer: Arc::new(tokenizer), fast_table, config })
    }
    pub fn stream(self: &Arc<Self>, preserve_special_tokens: bool) -> Stream {
        Stream {
            codec: self.clone(),
            decoder: omni_native_runtime::text_codec::Decoder::with_fast_table(
                self.tokenizer.clone(),
                self.fast_table.clone(),
                self.config.skip_special_tokens && !preserve_special_tokens,
            ),
            stops: None,
            skip: self.config.skip_special_tokens && !preserve_special_tokens,
            policy: omni_native_runtime::text_codec::TokenPolicy::new(&Map::new(), &self.config.eos_token_ids, self.config.skip_special_tokens, preserve_special_tokens).expect("default codec policy"),
            finished: false,
        }
    }
}
pub struct Stream {
    codec: Arc<Codec>,
    decoder: omni_native_runtime::text_codec::Decoder,
    stops: Option<omni_native_runtime::text_codec::Stops>,
    skip: bool,
    policy: omni_native_runtime::text_codec::TokenPolicy,
    finished: bool,
}
impl Stream {
    pub fn append(&mut self, ids: &[u32]) -> Result<String> {
        if self.finished {
            return Err(invalid("detokenizer already finished"));
        }
        // Step per token: grouping graph deltas must not alter decoding semantics.
        let mut text = String::new();
        for id in ids {
            if self.policy.excludes(*id) {
                continue;
            }
            let delta = self.decoder.append(*id).map_err(invalid)?;
            if let Some(stops)=&mut self.stops {text.push_str(&stops.append(&delta,false));}
            else {text.push_str(&delta);}
        }
        Ok(text)
    }
    pub fn finish(&mut self) -> Result<String> {
        if self.finished {
            return Ok(String::new());
        }
        self.finished = true;
        // At completion SGLang flushes the decoder's remaining text, including
        // a replacement character for a genuinely incomplete final sequence.
        let tail = self.decoder.finish().map_err(invalid)?;
        Ok(match &mut self.stops {Some(stops)=>stops.append(&tail,true),None=>tail})
    }
    pub fn frame(&mut self, fields: &mut Map<String, Value>, terminal: bool) -> Result<()> {
        let mut text = if terminal {
            String::new()
        } else {
            let ids = match fields.get(&self.codec.config.token_ids_field) {
                None | Some(Value::Null) => return Ok(()),
                Some(Value::Array(ids)) => ids
                    .iter()
                    .map(|id| {
                        id.as_u64()
                            .and_then(|id| u32::try_from(id).ok())
                            .ok_or_else(|| {
                                invalid("output codec expects a flat uint32 token delta")
                            })
                    })
                    .collect::<Result<Vec<_>>>()?,
                Some(id) => vec![id
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| invalid("output codec expects uint32 token IDs"))?],
            };
            self.append(&ids)?
        };
        if terminal {
            text.push_str(&self.finish()?);
        }
        // This binding explicitly owns text production, including empty byte prefixes.
        fields.insert(self.codec.config.text_field.clone(), Value::String(text));
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{decoders::byte_fallback::ByteFallback, models::bpe::BPE};
    fn codec() -> Arc<Codec> {
        let vocab: tokenizers::models::bpe::Vocab = [
            ("<0xE4>".into(), 0),
            ("<0xBD>".into(), 1),
            ("<0xA0>".into(), 2),
            ("x".into(), 3),
        ]
        .into_iter()
        .collect();
        let mut tokenizer = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .byte_fallback(true)
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(ByteFallback::default()));
        Arc::new(
            Codec::new(CodecConfig {
                tokenizer_json: tokenizer.to_string(false).unwrap(),
                token_ids_field: ids_field(),
                text_field: text_field(),
                skip_special_tokens: false,
                eos_token_ids: vec![],
            })
            .unwrap(),
        )
    }
    #[test]
    fn byte_prefixes_batching_and_request_isolation() {
        let codec = codec();
        let mut a = codec.stream(false);
        let mut b = codec.stream(false);
        assert_eq!(a.append(&[0]).unwrap(), "");
        assert_eq!(b.append(&[3]).unwrap(), "x");
        assert_eq!(a.append(&[1, 2]).unwrap(), "你");
        assert_eq!(a.finish().unwrap(), "");
        assert_eq!(a.finish().unwrap(), "");
        assert!(a.append(&[3]).is_err());
        assert_eq!(codec.stream(false).append(&[0, 1, 2, 3]).unwrap(), "你x");
    }
    #[test]
    fn literal_stop_trims_cross_frames_and_flushes_unmatched_unicode_prefix() {
        let codec=codec();
        for no_trim in [false,true] {
            let codecs=Codecs {codecs:vec![codec.clone()]};
            let mut output=codecs.stream(false);
            output.configure(serde_json::json!({"stop":["你x","xx"],"no_stop_trim":no_trim}).as_object().unwrap(),false).unwrap();
            let mut text=String::new();
            for ids in [vec![0],vec![1,2],vec![3,3]] {
                let mut fields=serde_json::json!({"output_tokens":ids}).as_object().unwrap().clone();
                output.consume(&mut fields,false).unwrap();
                text.push_str(fields["output_text"].as_str().unwrap());
            }
            let mut final_frame=Map::new();output.consume(&mut final_frame,true).unwrap();
            text.push_str(final_frame.get("output_text").and_then(Value::as_str).unwrap_or(""));
            assert_eq!(text,if no_trim {"你x"}else{""});
        }
        let mut output=Codecs {codecs:vec![codec]}.stream(false);
        output.configure(serde_json::json!({"stop":"你x"}).as_object().unwrap(),false).unwrap();
        let mut fields=serde_json::json!({"output_tokens":[0,1,2]}).as_object().unwrap().clone();
        output.consume(&mut fields,false).unwrap();assert_eq!(fields["output_text"],"");
        let mut fields=Map::new();output.consume(&mut fields,true).unwrap();assert_eq!(fields["output_text"],"你");
    }
    #[test]
    fn ordinary_stream_and_empty_stop_policy_have_no_matcher() {
        let codecs=Codecs {codecs:vec![codec()]};
        for sampling in [serde_json::json!({}),serde_json::json!({"stop":[]}),serde_json::json!({"stop":null})] {
            let mut output=codecs.stream(false);
            assert!(output.streams[0].stops.is_none());
            output.configure(sampling.as_object().unwrap(),false).unwrap();
            assert!(output.streams[0].stops.is_none());
            let mut fields=serde_json::json!({"output_tokens":[0,1,2,3]}).as_object().unwrap().clone();
            output.consume(&mut fields,true).unwrap();assert_eq!(fields["output_text"],"你x");
        }
    }
    #[test]
    fn incomplete_terminal_bytes_and_invalid_ids() {
        let mut stream = codec().stream(false);
        assert_eq!(stream.append(&[0]).unwrap(), "");
        assert_eq!(stream.finish().unwrap(), "�");
        for value in [
            serde_json::json!([-1]),
            serde_json::json!([true]),
            serde_json::json!([[1]]),
        ] {
            let mut stream = codec().stream(false);
            let mut fields = Map::new();
            fields.insert(ids_field(), value);
            assert!(stream.frame(&mut fields, false).is_err());
        }
    }
}

#[derive(Clone, Deserialize)]
#[serde(untagged)]
pub enum CodecConfigs {
    One(CodecConfig),
    Many(Vec<CodecConfig>),
}
impl CodecConfigs {
    pub fn into_vec(self) -> Vec<CodecConfig> {
        match self {
            Self::One(one) => vec![one],
            Self::Many(many) => many,
        }
    }
}
pub struct Codecs {
    codecs: Vec<Arc<Codec>>,
}
impl Codecs {
    pub fn new(configs: Vec<CodecConfig>) -> Result<Self> {
        let mut ids = std::collections::HashSet::new();
        let mut texts = std::collections::HashSet::new();
        let mut codecs = vec![];
        for config in configs {
            if !ids.insert(config.token_ids_field.clone())
                || !texts.insert(config.text_field.clone())
            {
                return Err(invalid("duplicate output codec channel"));
            }
            codecs.push(Arc::new(Codec::new(config)?));
        }
        Ok(Self { codecs })
    }
    pub fn stream(&self, preserve: bool) -> OutputStream {
        OutputStream {
            streams: self
                .codecs
                .iter()
                .map(|codec| codec.stream(preserve))
                .collect(),
        }
    }
}
pub struct OutputStream {
    streams: Vec<Stream>,
}
impl OutputStream {
    /// Business callbacks pass only the current WAIT fields, plus a separate
    /// terminal flag. Flush the delayed decoder suffix in the same native job.
    pub fn consume(&mut self, fields: &mut Map<String, Value>, terminal: bool) -> Result<()> {
        self.frame(fields, false)?;
        if terminal {
            let mut tail = Map::new();
            self.frame(&mut tail, true)?;
            for (key, value) in tail {
                if let Some(suffix) = value.as_str().filter(|v| !v.is_empty()) {
                    let prefix = fields.get(&key).and_then(Value::as_str).unwrap_or("");
                    fields.insert(key, Value::String(format!("{prefix}{suffix}")));
                }
            }
        }
        Ok(())
    }
    pub fn configure(&mut self, sampling: &Map<String, Value>, preserve: bool) -> Result<()> {
        let patterns=omni_native_runtime::text_codec::stops(sampling).map_err(invalid)?;
        for stream in &mut self.streams {
            let policy=omni_native_runtime::text_codec::TokenPolicy::new(sampling,&stream.codec.config.eos_token_ids,
                stream.codec.config.skip_special_tokens,preserve).map_err(invalid)?;
            if stream.skip!=policy.skip_special_tokens {
                stream.skip=policy.skip_special_tokens;
                stream.decoder=omni_native_runtime::text_codec::Decoder::with_fast_table(
                    stream.codec.tokenizer.clone(),
                    stream.codec.fast_table.clone(),
                    stream.skip,
                );
            }
            stream.stops=(!patterns.is_empty()).then(||omni_native_runtime::text_codec::Stops::new(patterns.clone(),policy.no_stop_trim));
            stream.policy=policy;
        }
        Ok(())
    }
    pub fn frame(&mut self, fields: &mut Map<String, Value>, terminal: bool) -> Result<()> {
        for stream in &mut self.streams {
            stream.frame(fields, terminal)?;
        }
        Ok(())
    }
}
