//! Immutable Entry codec shared by native graph nodes and Python bindings.
//! This module has no Python, executor, transport, or request lifecycle owner.
use minijinja::{Environment, Error, ErrorKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{borrow::Cow, collections::HashMap, sync::OnceLock, time::Instant};
use tokenizers::{
    pre_tokenizers::{
        metaspace::{Metaspace, PrependScheme},
        PreTokenizerWrapper,
    },
    tokenizer::pattern::Invert,
    AddedVocabulary, Encoding, Model, OffsetType, PreTokenizedString, PreTokenizer,
    SplitDelimiterBehavior, Tokenizer,
};

/// One piece of a rendered prompt, tagged with whether added/special token
/// spellings in it map to control IDs (`allow_special = true`) or stay plain
/// text encoded without the added vocabulary (`allow_special = false`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSegment {
    pub text: String,
    pub allow_special: bool,
}

impl PromptSegment {
    pub fn control(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: true,
        }
    }

    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: false,
        }
    }
}

pub fn join_segments(segments: &[PromptSegment]) -> String {
    let total = segments.iter().map(|segment| segment.text.len()).sum();
    let mut out = String::with_capacity(total);
    for segment in segments {
        out.push_str(&segment.text);
    }
    out
}

fn pre_tokenize_owned(pre: &PreTokenizerWrapper, value: &mut PreTokenizedString) -> tokenizers::Result<()> {
    match pre {
        PreTokenizerWrapper::Sequence(sequence) => {
            for pre in sequence.as_ref() {
                pre_tokenize_owned(pre, value)?;
            }
            Ok(())
        }
        PreTokenizerWrapper::Split(split) => value.split(|_, normalized| {
            // Inspect only enough regex matches to recognize the identity.
            // The usual no-match/full-match case allocates no match vector.
            let mut matches = split.regex.find_iter(normalized.get());
            let identity = match matches.next() {
                None => Some(false),
                Some((0, end)) if end == normalized.len() && matches.next().is_none() => Some(true),
                _ => None,
            };
            drop(matches);
            // A single retained full interval leaves content and alignment
            // unchanged. Retain its owned storage instead of slicing three
            // buffers again for every later stage in a pretokenizer sequence.
            if identity.is_some_and(|is_match| split.behavior != SplitDelimiterBehavior::Removed
                || !(is_match ^ split.invert))
            {
                Ok(Some(normalized).into_iter().chain(Vec::new()))
            } else {
                // Changed splits retain the upstream algorithm for every
                // delimiter behavior, zero-width match and inverted pattern.
                let parts = if split.invert {
                    normalized.split(Invert(&split.regex), split.behavior)?
                } else {
                    normalized.split(&split.regex, split.behavior)?
                };
                Ok(None.into_iter().chain(parts))
            }
        }),
        pre => pre.pre_tokenize(value),
    }
}

/// Same single-text pipeline as Tokenizer::encode. Padding and truncation are
/// disabled on this immutable tokenizer at construction and applied by the codec.
fn encode_owned(tokenizer: &Tokenizer, text: &str, special: bool, offsets: OffsetType) -> tokenizers::Result<Encoding> {
    let mut split = tokenizer.get_added_vocabulary()
        .extract_and_normalize(tokenizer.get_normalizer(), text);
    if let Some(pre) = tokenizer.get_pre_tokenizer() {
        pre_tokenize_owned(pre, &mut split)?;
    }
    tokenizer.get_model().tokenize_in_pretokenized(&mut split, None)?;
    tokenizer.post_process(split.into_encoding(None, 0, offsets)?, None, special)
}

pub struct RequestCodec {
    tokenizer: Tokenizer,
    fast_bpe: Option<crate::fast_bpe::FastByteBpe>,
    environment: Environment<'static>,
    plain_start: OnceLock<Tokenizer>,
    plain_after_control: OnceLock<Tokenizer>,
}
impl RequestCodec {
    pub fn new(
        tokenizer_json: &str,
        chat_template: Option<String>,
        chat_templates_json: Option<String>,
    ) -> Result<Self, String> {
        let mut tokenizer =
            Tokenizer::from_bytes(tokenizer_json.as_bytes()).map_err(|e| e.to_string())?;
        // HF mutable padding/truncation state is not a request default.
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
        let fast_bpe = crate::fast_bpe::FastByteBpe::try_from_json(tokenizer_json);
        let mut environment = Environment::new();
        environment.set_trim_blocks(true);
        environment.set_lstrip_blocks(true);
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function(
            "raise_exception",
            |message: String| -> Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        environment.add_filter("tojson", super::template_json::tojson);
        let mut templates: HashMap<String, String> = if let Some(encoded) = chat_templates_json {
            serde_json::from_str(&encoded).map_err(|e| format!("invalid chat templates: {e}"))?
        } else {
            HashMap::new()
        };
        if let Some(template) = chat_template {
            templates.insert("chat".into(), template);
        }
        for (name, template) in templates {
            // Assistant-mask/time-dependent semantics still need an
            // explicit rendered-text boundary.
            if template.contains("strftime_now") {
                return Err("unsupported native template feature (strftime_now); explicitly provide rendered text".into());
            }
            let template = strip_generation_mask_tags(&template);
            environment
                .add_template_owned(name, template)
                .map_err(|e| e.to_string())?;
        }
        Ok(Self {
            tokenizer,
            fast_bpe,
            environment,
            plain_start: OnceLock::new(),
            plain_after_control: OnceLock::new(),
        })
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    fn plain_tokenizer(&self, at_start: bool) -> &Tokenizer {
        let build_plain = || {
            let mut plain = self.tokenizer.clone();
            plain.with_added_vocabulary(AddedVocabulary::new());
            plain
        };
        if !at_start {
            if let Some(PreTokenizerWrapper::Metaspace(metaspace)) =
                self.tokenizer.get_pre_tokenizer()
            {
                if metaspace.get_prepend_scheme() == PrependScheme::First {
                    return self.plain_after_control.get_or_init(|| {
                        let mut plain = build_plain();
                        plain.with_pre_tokenizer(Some(Metaspace::new(
                            metaspace.get_replacement(),
                            PrependScheme::Never,
                            metaspace.get_split(),
                        )));
                        plain
                    });
                }
            }
        }
        self.plain_start.get_or_init(build_plain)
    }

    /// Encode structured prompt segments: control segments map directly to
    /// vocabulary IDs, while plain segments encode without added-token matching
    /// so user text cannot forge control tokens.
    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        let mut plain = String::new();
        for segment in segments {
            let control_id = segment
                .allow_special
                .then(|| self.tokenizer.token_to_id(&segment.text))
                .flatten();
            match control_id {
                Some(id) => {
                    if !plain.is_empty() {
                        let encoding = encode_owned(
                            self.plain_tokenizer(ids.is_empty()),
                            plain.as_str(),
                            false,
                            OffsetType::None,
                        )
                        .map_err(|e| e.to_string())?;
                        ids.extend_from_slice(encoding.get_ids());
                        plain.clear();
                    }
                    ids.push(id);
                }
                None => {
                    plain.push_str(&segment.text);
                }
            }
        }
        if !plain.is_empty() {
            let encoding = encode_owned(
                self.plain_tokenizer(ids.is_empty()),
                plain.as_str(),
                false,
                OffsetType::None,
            )
            .map_err(|e| e.to_string())?;
            ids.extend_from_slice(encoding.get_ids());
        }
        Ok(ids)
    }
    /// Encode-only consumers retain the token column by ownership. The full
    /// codec exposes optional text, attention-mask and alignment outputs.
    /// This capability is independent of model, template and token count.
    pub fn token_ids(&self, job: Value) -> Result<Vec<Value>, String> {
        self.token_ids_typed(job).map(|ids|ids.into_iter().map(Value::from).collect())
    }
    /// Preserve the tokenizer's native integer column until tensor projection.
    pub fn token_ids_typed(&self, mut job: Value) -> Result<Vec<u32>, String> {
        let fields = job.as_object_mut().ok_or("token job must be an object")?;
        if fields.contains_key("decode_ids")
            || fields.get("render_only").and_then(Value::as_bool) == Some(true)
        {
            return Err("token IDs require an encoding job".into());
        }
        fields.insert("return_text".into(), Value::Bool(false));
        fields.insert("return_attention_mask".into(), Value::Bool(false));
        fields.insert("return_offsets_mapping".into(), Value::Bool(false));
        let mut ids=Vec::new();
        self.process_with_tokens(&job,Some(&mut ids))?;
        Ok(ids)
    }

    pub fn process_json(&self, job: &str) -> Result<Value, String> {
        let job: Value = serde_json::from_str(job).map_err(|e| e.to_string())?;
        self.process(&job)
    }

    pub fn process(&self, job: &Value) -> Result<Value, String> {
        self.process_with_tokens(job,None)
    }
    fn process_with_tokens(&self, job:&Value, output:Option<&mut Vec<u32>>)->Result<Value,String> {
        if job.get("decode_ids").is_some() {
            return super::decode::process(&self.tokenizer, &job);
        }
        let started = Instant::now();
        let input_count = usize::from(job.get("text").is_some())
            + usize::from(job.get("context").is_some())
            + usize::from(job.get("segments").is_some());
        if input_count == 0 {
            return Err("missing text/context/segments".into());
        }
        if input_count > 1 {
            return Err("provide exactly one of text, context, or segments".into());
        }
        let (text, segments) = if let Some(raw_segments) = job.get("segments") {
            let parsed: Vec<PromptSegment> = serde_json::from_value(raw_segments.clone())
                .map_err(|e| format!("invalid segments: {e}"))?;
            let joined = join_segments(&parsed);
            (Cow::Owned(joined), Some(parsed))
        } else if let Some(text) = job.get("text") {
            (
                Cow::Borrowed(text.as_str().ok_or("text must be a string")?),
                None,
            )
        } else {
            let context = job.get("context").ok_or("missing text/context")?;
            if !context.is_object() {
                return Err("context must be an object".into());
            }
            (
                Cow::Owned(
                    self.environment
                        .get_template(
                            job.get("template_name")
                                .and_then(Value::as_str)
                                .unwrap_or("chat"),
                        )
                        .map_err(|e| e.to_string())?
                        .render(template_value(context)?)
                        .map_err(|e| e.to_string())?,
                ),
                None,
            )
        };
        let render_ns = started.elapsed().as_nanos() as u64;
        let started = Instant::now();
        let special = match job.get("add_special_tokens") {
            None => false,
            Some(v) => v.as_bool().ok_or("add_special_tokens must be boolean")?,
        };
        if job
            .get("render_only")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Ok(
                json!({"text": text, "input_ids": [], "render_ns": render_ns, "encode_ns": 0}),
            );
        }
        let flag=|name:&str,default:bool|->Result<bool,String> {
            match job.get(name) {None=>Ok(default),Some(value)=>value.as_bool().ok_or_else(||format!("{name} must be boolean"))}
        };
        let return_offsets=flag("return_offsets_mapping",false)?;
        let return_attention=flag("return_attention_mask",false)?;
        // Alignment is explicit: mappings are character ranges in the rendered
        // text, not media token indices. ID-only users retain encode_fast's
        // compact columns; both paths preserve identical post-processing.
        let (mut ids, mut offsets) = if let Some(segments) = &segments {
            (self.encode_segments(segments)?, None)
        } else if !return_offsets {
            if let Some(fast_ids) = self
                .fast_bpe
                .as_ref()
                .filter(|fast| fast.supports_direct_ids(special))
                .and_then(|fast| fast.encode_ids_with_special(text.as_ref(), special))
            {
                (fast_ids, None)
            } else {
                let encoding = encode_owned(&self.tokenizer, text.as_ref(), special, OffsetType::None)
                    .map_err(|e| e.to_string())?;
                (encoding.get_ids().to_vec(), None)
            }
        } else {
            let encoding = encode_owned(&self.tokenizer, text.as_ref(), special, OffsetType::Char)
                .map_err(|e| e.to_string())?;
            (encoding.get_ids().to_vec(), Some(encoding.get_offsets().to_vec()))
        };
        let maximum = job
            .get("max_length")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        if job
            .get("truncation")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            let maximum = maximum
                .filter(|n| *n > 0)
                .ok_or("truncation requires positive max_length")?;
            if ids.len() > maximum {
                if job.get("truncation_side").and_then(Value::as_str) == Some("left") {
                    if let Some(offsets)=&mut offsets {offsets.drain(..ids.len()-maximum);}
                    ids.drain(..ids.len() - maximum);
                } else {
                    ids.truncate(maximum);
                    if let Some(offsets)=&mut offsets {offsets.truncate(maximum);}
                }
            }
        }
        let mut attention = if return_attention {
            vec![1u8; ids.len()]
        } else {
            Vec::new()
        };
        if job.get("padding").and_then(Value::as_bool).unwrap_or(false) {
            let maximum = maximum.ok_or("padding requires max_length")?;
            let pad = job
                .get("pad_token_id")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("padding requires pad_token_id")?;
            if ids.len() > maximum {
                return Err("token sequence exceeds max_length without truncation".into());
            }
            let amount = maximum - ids.len();
            if job.get("padding_side").and_then(Value::as_str) == Some("left") {
                ids.splice(..0, std::iter::repeat_n(pad, amount));
                if let Some(offsets)=&mut offsets {offsets.splice(..0,std::iter::repeat_n((0,0),amount));}
                if return_attention {
                    attention.splice(..0, std::iter::repeat_n(0, amount));
                }
            } else {
                ids.resize(maximum, pad);
                if let Some(offsets)=&mut offsets {offsets.resize(maximum,(0,0));}
                if return_attention {
                    attention.resize(maximum, 0);
                }
            }
        }
        let tokens=if let Some(output)=output {*output=ids;Value::Null}else{json!(ids)};
        let mut result = json!({"input_ids": null,
            "render_ns": render_ns, "encode_ns": started.elapsed().as_nanos() as u64});
        result["input_ids"]=tokens;
        if job
            .get("return_text")
            .and_then(Value::as_bool)
            .unwrap_or(true)
        {
            result["text"] = json!(text);
        }
        if return_attention {
            result["attention_mask"] = json!(attention);
        }
        if let Some(offsets)=offsets {result["offset_mapping"]=json!(offsets);}
        Ok(result)
    }
}

// serde_json's arbitrary_precision feature can be enabled by another linked
// workspace crate. Generic Serialize exposes its private number marker to
// MiniJinja; build real numeric values so rendering never depends on feature union.
fn template_value(value: &Value) -> Result<minijinja::Value, String> {
    Ok(match value {
        Value::Null => minijinja::Value::from(()),
        Value::Bool(value) => minijinja::Value::from(*value),
        Value::String(value) => minijinja::Value::from(value.clone()),
        Value::Number(value) => {
            let literal = value.to_string();
            if !literal.contains(['.', 'e', 'E']) {
                if let Ok(value) = literal.parse::<i128>() {
                    minijinja::Value::from(value)
                } else if let Ok(value) = literal.parse::<u128>() {
                    minijinja::Value::from(value)
                } else {
                    return Err("template integer exceeds 128-bit range".into());
                }
            } else {
                let value = value
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or("template float must be finite")?;
                minijinja::Value::from(value)
            }
        }
        Value::Array(values) => minijinja::Value::from(
            values
                .iter()
                .map(template_value)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Value::Object(values) => values
            .iter()
            .map(|(key, value)| Ok((key.clone(), template_value(value)?)))
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .collect(),
    })
}

#[cfg(test)]
mod token_column_tests {
    use super::*;
    fn probe_inputs()->(Tokenizer,Vec<String>) {
        use std::io::{BufRead,BufReader};
        let checkpoint = std::path::PathBuf::from(std::env::var("TEXT_PROBE_CHECKPOINT").unwrap());
        let source = std::fs::read_to_string(checkpoint.join("tokenizer.json")).unwrap();
        let config: Value = serde_json::from_slice(&std::fs::read(checkpoint.join("tokenizer_config.json")).unwrap()).unwrap();
        let codec = RequestCodec::new(&source, Some(config["chat_template"].as_str().unwrap().to_owned()), None).unwrap();
        let specials: serde_json::Map<String, Value> = config.as_object().unwrap().iter()
            .filter(|(key, value)| key.ends_with("_token") && !value.is_null())
            .map(|(key, value)| (key.clone(), value.get("content").unwrap_or(value).clone())).collect();
        let rows = BufReader::new(std::fs::File::open(std::env::var("TEXT_PROBE_PAYLOAD").unwrap()).unwrap());
        let texts: Vec<_> = rows.lines().take(128).map(|row| {
            let row: Value = serde_json::from_str(&row.unwrap()).unwrap();
            let mut context = specials.clone();
            context.insert("messages".into(), row["messages"].clone());
            context.insert("add_generation_prompt".into(), json!(true));
            codec.process(&json!({"context":context,"render_only":true})).unwrap()["text"].as_str().unwrap().to_owned()
        }).collect();
        assert_eq!(texts.len(), 128);
        (codec.tokenizer,texts)
    }
    #[test]
    #[ignore = "real tokenizer C1/C128 encode A/B; run alone with TEXT_PROBE_CHECKPOINT and TEXT_PROBE_PAYLOAD"]
    fn owned_split_production_ab() {
        use std::sync::Arc;
        let (tokenizer,texts)=probe_inputs();
        let tokenizer = Arc::new(tokenizer);
        for text in &texts {
            for special in [false, true] {
                assert_eq!(encode_owned(&tokenizer, text, special, OffsetType::Byte).unwrap(), tokenizer.encode(text.as_str(), special).unwrap());
            }
        }
        fn cpu() -> u64 {
            let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) }, 0);
            t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
        }
        for round in 0..3 {
            for concurrency in [1usize, 128] {
                for candidate in [round % 2 != 0, round % 2 == 0] {
                    let inputs = texts.clone();
                    let began = Instant::now();
                    let tasks = inputs.into_iter().map(|text| {
                        let tokenizer = tokenizer.clone();
                        async move {
                            let queued = Instant::now();
                            omni_native_runtime::task::submit_cpu(move || {
                                let start = Instant::now();
                                let cpu_start = cpu();
                                let encoded = if candidate { encode_owned(&tokenizer, &text, false, OffsetType::Byte).unwrap() }
                                    else { tokenizer.encode(text.as_str(), false).unwrap() };
                                std::hint::black_box(&encoded);
                                drop(encoded);
                                (start.duration_since(queued).as_secs_f64() * 1000.,
                                    start.elapsed().as_secs_f64() * 1000., (cpu() - cpu_start) as f64 / 1e6)
                            }).unwrap().await.unwrap()
                        }
                    });
                    let measurements = omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
                        tasks, std::num::NonZeroUsize::new(concurrency).unwrap()));
                    let mean = |select: fn(&(f64, f64, f64)) -> f64| measurements.iter().map(select).sum::<f64>() / measurements.len() as f64;
                    println!("OWNED_SPLIT {}", json!({"round":round,"concurrency":concurrency,
                        "mode":if candidate {"owned_split"} else {"upstream_encode"},"samples":measurements.len(),
                        "batch_ms":began.elapsed().as_secs_f64()*1000.,"queue_ms":mean(|x|x.0),
                        "wall_ms":mean(|x|x.1),"cpu_ms":mean(|x|x.2)}));
                }
            }
        }
    }
    #[test]
    #[ignore="real token column Byte/None local A/B; TEXT_PROBE_CHECKPOINT and TEXT_PROBE_PAYLOAD required"]
    fn compact_columns_production_ab() {
        use std::sync::Arc;
        let (tokenizer,texts)=probe_inputs();
        // Full upstream IDs are the oracle, including special post-processing.
        for text in &texts {
            for special in [false,true] {
                let compact=encode_owned(&tokenizer,text,special,OffsetType::None).unwrap();
                assert_eq!(compact.get_ids(),tokenizer.encode(text.as_str(),special).unwrap().get_ids());
                assert_eq!(compact,tokenizer.encode_fast(text.as_str(),special).unwrap());
            }
        }
        fn cpu()->u64 {
            let mut t=libc::timespec {tv_sec:0,tv_nsec:0};
            assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t)},0);
            t.tv_sec as u64*1_000_000_000+t.tv_nsec as u64
        }
        for round in 0..2 {
            for concurrency in [1usize,128] {
                for compact in if round%2==0 {[false,true]}else{[true,false]} {
                    // Tokenizer clones have independent fresh BPE caches. Both
                    // arms run the same cold batch and an explicit warm replay.
                    let tokenizer=Arc::new(tokenizer.clone());
                    for replay in [false,true] {
                        let began=Instant::now();
                        let tasks=texts.iter().take(if concurrency==1 {16}else{128}).cloned().map(|text| {
                            let tokenizer=tokenizer.clone();async move {
                                let queued=Instant::now();
                                omni_native_runtime::task::submit_cpu(move || {
                                    let began=Instant::now();let cpu_start=cpu();
                                    let encoded=encode_owned(&tokenizer,&text,false,
                                        if compact {OffsetType::None}else{OffsetType::Byte}).unwrap();
                                    let ids=encoded.get_ids().to_vec();std::hint::black_box(ids);drop(encoded);
                                    (began.duration_since(queued).as_secs_f64()*1000.,
                                        began.elapsed().as_secs_f64()*1000.,(cpu()-cpu_start) as f64/1e6)
                                }).unwrap().await.unwrap()
                            }
                        });
                        let samples=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
                            tasks,std::num::NonZeroUsize::new(concurrency).unwrap()));
                        let mean=|f:fn(&(f64,f64,f64))->f64|samples.iter().map(f).sum::<f64>()/samples.len() as f64;
                        println!("COMPACT_COLUMNS {}",json!({"round":round,"concurrency":concurrency,
                            "compact":compact,"replay":replay,"samples":samples.len(),
                            "batch_ms":began.elapsed().as_secs_f64()*1000.,"queue_ms":mean(|x|x.0),
                            "wall_ms":mean(|x|x.1),"cpu_ms":mean(|x|x.2)}));
                    }
                }
            }
        }
    }
    fn codec() -> RequestCodec {
        let mut tokenizer=Tokenizer::new(tokenizers::models::wordlevel::WordLevel::builder()
            .vocab([("[UNK]".into(),0),("hello".into(),1),("world".into(),2),("[PAD]".into(),3)].into_iter().collect())
            .unk_token("[UNK]".into()).build().unwrap());
        tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        RequestCodec::new(&tokenizer.to_string(false).unwrap(),Some("{{messages[0].content}}".into()),None).unwrap()
    }
    #[test]
    fn token_column_retains_full_codec_semantics() {
        let codec=codec();
        for job in [json!({"text":"hello world"}), json!({"text":""}),
            json!({"context":{"messages":[{"content":"hello world"}]}}),
            json!({"text":"hello world","truncation":true,"max_length":1,"truncation_side":"left"}),
            json!({"text":"hello","padding":true,"max_length":4,"pad_token_id":3,"padding_side":"left"})] {
            let before=codec.process(&job).unwrap();
            assert_eq!(Value::Array(codec.token_ids(job.clone()).unwrap()),before["input_ids"]);
            assert_eq!(json!(codec.token_ids_typed(job.clone()).unwrap()),before["input_ids"]);
            let after=codec.process(&job).unwrap();
            // A token-only call must not change defaults for other consumers.
            assert_eq!(after["attention_mask"],before["attention_mask"]);
            assert_eq!(after["text"],before["text"]);
        }
    }
    #[test]
    fn optional_alignment_columns_follow_tokens_through_truncation_and_padding() {
        let mut codec=codec();
        codec.tokenizer.with_normalizer(Some(tokenizers::normalizers::NFKC)).unwrap();
        codec.tokenizer.with_post_processor(Some(tokenizers::processors::bert::BertProcessing::new(
            ("[SEP]".into(),5),("[CLS]".into(),4))));
        for text in ["","hello world","ＨＥＬＬＯ 世界 👩🏽‍💻"] {
            for special in [false,true] {
                let full=codec.tokenizer.encode_char_offsets(text,special).unwrap();
                let plain=codec.process(&json!({"text":text,"add_special_tokens":special})).unwrap();
                assert!(plain.get("offset_mapping").is_none());
                assert!(plain.get("attention_mask").is_none());
                assert_eq!(plain["input_ids"],json!(full.get_ids()));
                for maximum in [1,12] {for side in ["left","right"] {for attention in [false,true] {
                    let mut ids=full.get_ids().to_vec();let mut offsets=full.get_offsets().to_vec();
                    if ids.len()>maximum {
                        if side=="left" {offsets.drain(..ids.len()-maximum);ids.drain(..ids.len()-maximum);}
                        else {ids.truncate(maximum);offsets.truncate(maximum);}
                    }
                    let mut mask=vec![1;ids.len()];let padding=maximum-ids.len();
                    if side=="left" {
                        ids.splice(..0,std::iter::repeat_n(3,padding));
                        offsets.splice(..0,std::iter::repeat_n((0,0),padding));
                        mask.splice(..0,std::iter::repeat_n(0,padding));
                    } else {ids.resize(maximum,3);offsets.resize(maximum,(0,0));mask.resize(maximum,0);}
                    let job=json!({"text":text,"add_special_tokens":special,"return_offsets_mapping":true,
                        "return_attention_mask":attention,"padding":true,"truncation":true,
                        "max_length":maximum,"pad_token_id":3,"padding_side":side,"truncation_side":side});
                    let result=codec.process(&job).unwrap();
                    assert_eq!(result["input_ids"],json!(ids));
                    assert_eq!(result["offset_mapping"],json!(offsets));
                    if attention {assert_eq!(result["attention_mask"],json!(mask));}
                    else {assert!(result.get("attention_mask").is_none());}
                    assert_eq!(codec.token_ids_typed(job).unwrap(),ids);
                }}}
            }
        }
        for flag in ["return_offsets_mapping","return_attention_mask"] {
            for invalid in [Value::Null,json!(1),json!("true")] {
                let mut job=json!({"text":"hello"});job[flag]=invalid;
                assert_eq!(codec.process(&job).unwrap_err(),format!("{flag} must be boolean"));
            }
        }
    }
    #[test]
    fn token_column_preserves_errors_and_rejects_other_operations() {
        let codec=codec();
        for job in [json!({"text":1}),json!({"text":"hello","context":{}}),
            json!({"text":"hello","truncation":true}),json!({"text":"hello","padding":true})] {
            assert_eq!(codec.token_ids(job.clone()).unwrap_err(),codec.process(&job).unwrap_err());
        }
        assert!(codec.token_ids(json!({"decode_ids":[1]})).is_err());
        assert!(codec.token_ids(json!({"text":"hello","render_only":true})).is_err());
    }

    #[test]
    fn token_column_preserves_normalization_added_tokens_and_bpe_layout() {
        use tokenizers::{AddedToken, models::bpe::BPE,
            normalizers::Lowercase, pre_tokenizers::{byte_level::ByteLevel,
                sequence::Sequence, split::{Split, SplitPattern}},
            processors::template::TemplateProcessing};
        let vocab: tokenizers::models::bpe::Vocab = [("[UNK]", 0), ("[CLS]", 1), ("[SPECIAL]", 2),
            ("h", 3), ("e", 4), ("l", 5), ("o", 6), ("he", 7), ("ll", 8),
            ("hell", 9), ("hello", 10), ("Ġ", 11)]
            .into_iter().map(|(token, id)| (token.to_owned(), id)).collect();
        let merges = [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o")]
            .into_iter().map(|(a, b)| (a.to_owned(), b.to_owned())).collect();
        let mut tokenizer = Tokenizer::new(BPE::builder().vocab_and_merges(vocab, merges)
            .unk_token("[UNK]".into()).build().unwrap());
        tokenizer.with_normalizer(Some(Lowercase)).unwrap();
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            Split::new(SplitPattern::Regex(r"\s+".into()), SplitDelimiterBehavior::Isolated, false).unwrap().into(),
            ByteLevel::default().into(),
        ])));
        tokenizer.add_special_tokens([AddedToken::from("[SPECIAL]", true)]).unwrap();
        tokenizer.with_post_processor(Some(TemplateProcessing::builder()
            .try_single("[CLS] $A").unwrap()
            .special_tokens(vec![("[CLS]", 1)]).build().unwrap()));
        let codec = RequestCodec::new(&tokenizer.to_string(false).unwrap(),
            Some("{{ messages[0].content }}".into()), None).unwrap();
        for text in ["", "hello", "HELLO hello", "héllo 世界 👩🏽‍💻", "[SPECIAL]HELLO"] {
            for special in [false, true] {
                let job = json!({"text": text, "add_special_tokens": special, "return_attention_mask":true});
                let expected = tokenizer.encode(text, special).unwrap();
                assert_eq!(Value::Array(codec.token_ids(job.clone()).unwrap()), json!(expected.get_ids()));
                // Explicit mask requests retain their text and dense mask.
                let full = codec.process(&job).unwrap();
                assert_eq!(full["text"], text);
                assert_eq!(full["attention_mask"], json!(vec![1; expected.get_ids().len()]));
                for side in ["left", "right"] {
                    for maximum in [1, 4, 16] {
                        let mut job = job.clone();
                        job["truncation"] = json!(true);
                        job["max_length"] = json!(maximum);
                        job["truncation_side"] = json!(side);
                        job["padding"] = json!(true);
                        job["padding_side"] = json!(side);
                        job["pad_token_id"] = json!(0);
                        assert_eq!(Value::Array(codec.token_ids(job.clone()).unwrap()),
                            codec.process(&job).unwrap()["input_ids"]);
                    }
                }
            }
        }
        for job in [json!({"context":{},"template_name":"missing"}),
            json!({"text":"hello","add_special_tokens":"false"}),
            json!({"text":"hello hello","padding":true,"max_length":0,"pad_token_id":0}),
            json!({"text":"hello","truncation":true,"max_length":0})] {
            assert_eq!(codec.token_ids(job.clone()).unwrap_err(), codec.process(&job).unwrap_err());
        }
    }

    #[test]
    fn compact_codec_matches_full_ids_across_models_and_processors() {
        use tokenizers::{ModelWrapper,AddedToken,models::{wordpiece::WordPiece,unigram::Unigram},
            normalizers::{Lowercase,NFKC,Sequence as Normalizers},
            pre_tokenizers::whitespace::Whitespace,
            processors::{bert::BertProcessing,roberta::RobertaProcessing,template::TemplateProcessing,PostProcessorWrapper}};
        let tokens=["[UNK]","hello","world","##s","[CLS]","[SEP]","h","e","l","o","世","界"];
        let wordpiece=WordPiece::builder().vocab(tokens.iter().enumerate().map(|(i,s)|(s.to_string(),i as u32)).collect::<tokenizers::models::bpe::Vocab>())
            .unk_token("[UNK]".into()).build().unwrap();
        let unigram=Unigram::from(tokens.iter().map(|s|(s.to_string(),-1.)).collect(),Some(0),false).unwrap();
        let models:Vec<ModelWrapper>=vec![wordpiece.into(),unigram.into()];
        let processors:Vec<PostProcessorWrapper>=vec![
            BertProcessing::new(("[SEP]".into(),5),("[CLS]".into(),4)).into(),
            RobertaProcessing::new(("[SEP]".into(),5),("[CLS]".into(),4)).into(),
            TemplateProcessing::builder().try_single("[CLS] $A [SEP]").unwrap()
                .special_tokens(vec![("[CLS]",4),("[SEP]",5)]).build().unwrap().into(),
        ];
        for model in models {
            for processor in &processors {
                let mut tokenizer=Tokenizer::new(model.clone());
                tokenizer.with_normalizer(Some(Normalizers::new(vec![NFKC.into(),Lowercase.into()]))).unwrap();
                tokenizer.with_pre_tokenizer(Some(Whitespace));
                tokenizer.with_post_processor(Some(processor.clone()));
                tokenizer.add_special_tokens([AddedToken::from("[SPECIAL]",true).lstrip(true).rstrip(true)]).unwrap();
                let codec=RequestCodec::new(&tokenizer.to_string(false).unwrap(),None,None).unwrap();
                for text in ["","hello worlds"," HELLO 世界 ","héllo 👩🏽‍💻"," [SPECIAL] hello ","ＨＥＬＬＯ"] {
                    for special in [false,true] {
                        let expected=tokenizer.encode(text,special).unwrap().get_ids().to_vec();
                        let compact=encode_owned(&tokenizer,text,special,OffsetType::None).unwrap();
                        assert_eq!(compact.get_ids(),expected);
                        assert_eq!(compact,tokenizer.encode_fast(text,special).unwrap());
                        for side in ["left","right"] {
                            for maximum in [1,4,16] {
                                let mut ids=expected.clone();
                                if ids.len()>maximum {
                                    if side=="left" {ids.drain(..ids.len()-maximum);}else{ids.truncate(maximum);}
                                }
                                let mut mask=vec![1;ids.len()];let padding=maximum-ids.len();
                                if side=="left" {ids.splice(..0,std::iter::repeat_n(0,padding));mask.splice(..0,std::iter::repeat_n(0,padding));}
                                else {ids.resize(maximum,0);mask.resize(maximum,0);}
                                let job=json!({"text":text,"add_special_tokens":special,"truncation":true,
                                    "max_length":maximum,"truncation_side":side,"padding":true,"padding_side":side,"pad_token_id":0,"return_attention_mask":true});
                                assert_eq!(codec.token_ids_typed(job.clone()).unwrap(),ids);
                                let full=codec.process(&job).unwrap();
                                assert_eq!(full["input_ids"],json!(ids));assert_eq!(full["attention_mask"],json!(mask));
                                assert_eq!(full["text"],text);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn owned_split_matches_upstream_complete_encoding() {
        use tokenizers::{AddedToken, models::wordlevel::WordLevel,
            normalizers::{Lowercase, NFKC, Strip, Sequence as NormalizerSequence},
            pre_tokenizers::{split::{Split, SplitPattern}, sequence::Sequence},
            processors::template::TemplateProcessing};
        for behavior in [SplitDelimiterBehavior::Removed, SplitDelimiterBehavior::Isolated,
            SplitDelimiterBehavior::Contiguous, SplitDelimiterBehavior::MergedWithPrevious,
            SplitDelimiterBehavior::MergedWithNext] {
            for invert in [false, true] {
                for pattern in [r"\s+", r"\p{L}+", r"\d+", r"(?=o)", "", ".*"] {
                    for normalize in [false, true] {
                        let mut tokenizer = Tokenizer::new(WordLevel::builder()
                            .vocab([("[UNK]".into(), 0), ("hello".into(), 1),
                                ("[SPECIAL]".into(), 2), ("[CLS]".into(), 3)].into_iter().collect())
                            .unk_token("[UNK]".into()).build().unwrap());
                        if normalize {
                            tokenizer.with_normalizer(Some(NormalizerSequence::new(vec![
                                Strip::new(true, true).into(), NFKC.into(), Lowercase.into()]))).unwrap();
                        }
                        tokenizer.add_special_tokens([AddedToken::from("[SPECIAL]", true)
                            .lstrip(true).rstrip(true)]).unwrap();
                        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
                            Split::new(SplitPattern::Regex(pattern.into()), behavior, invert).unwrap().into(),
                            // An additional stage exercises retained alignment
                            // after a no-op and after a real split.
                            Split::new(SplitPattern::Regex(r"[0-9]+".into()),
                                SplitDelimiterBehavior::Isolated, false).unwrap().into(),
                        ])));
                        tokenizer.with_post_processor(Some(TemplateProcessing::builder()
                            .try_single("[CLS] $A").unwrap()
                            .special_tokens(vec![("[CLS]", 3)]).build().unwrap()));
                        for text in ["", "hello", " HELLO world 123 ", "no match", "ooo",
                            "héllo 世界 👩🏽‍💻", "  ℌéllo ﬁ ＨＥＬＬＯ  ", " [SPECIAL] hello [SPECIAL] ", "\n\t"] {
                            for special in [false, true] {
                                let compact=encode_owned(&tokenizer,text,special,OffsetType::None).unwrap();
                                let full=tokenizer.encode(text,special).unwrap();
                                assert_eq!(compact,tokenizer.encode_fast(text,special).unwrap());
                                assert_eq!(compact.get_ids(),full.get_ids());
                                assert_eq!(encode_owned(&tokenizer, text, special, OffsetType::Byte).unwrap(),
                                    full,
                                    "behavior={behavior:?} invert={invert} pattern={pattern:?} normalize={normalize} text={text:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}
fn strip_generation_mask_tags(template: &str) -> String {
    // Inference rendering does not construct training assistant-loss masks;
    // strip Jinja `{% generation %}` / `{%- generation -%}` and `{% endgeneration %}`
    // markers so templates with training-mask annotations render identically to HF.
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find("{%") {
        let Some(rel_close) = rest[open + 2..].find("%}") else {
            out.push_str(rest);
            return out;
        };
        let close = open + 2 + rel_close + 2;
        let inner = rest[open + 2..close - 2]
            .trim()
            .trim_start_matches('-')
            .trim_end_matches('-')
            .trim();
        if inner == "generation" || inner == "endgeneration" {
            out.push_str(&rest[..open]);
        } else {
            out.push_str(&rest[..close]);
        }
        rest = &rest[close..];
    }
    out.push_str(rest);
    out
}

