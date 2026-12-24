//! Isolated 3-arm experiment, no production mode/configuration.
//! Baseline is pre_tokenize_owned copied from d70e71e7, renamed only.
//! Original tokenizer.rs SHA256: 8cd085d02da01ffcc3998294f467e2d76cfbc681801a1a319fd99966e8bd8e22.
//! Compare CURRENT owned-Split baseline, one scan with original capacity, and
//! one scan with bounded speculative capacity. Upstream encode is oracle only.
use omni_flow_compute_entry::tokenizer::RequestCodec;
use tokenizers::{tokenizer::pattern::{Invert, Pattern}, pre_tokenizers::PreTokenizerWrapper,
    Encoding, Model, OffsetType, PreTokenizedString, PreTokenizer, SplitDelimiterBehavior, Tokenizer};
use serde_json::{json, Value};
use std::{io::{BufRead, BufReader}, sync::Arc, time::Instant};

#[derive(Clone, Copy, Debug)]
enum Arm { Current, SingleScan, SmallCapacity }
impl Arm {
    fn name(self) -> &'static str { match self {
        Self::Current => "current_d70", Self::SingleScan => "single_scan", Self::SmallCapacity => "single_scan_small_capacity",
    }}
}
fn baseline_pre(pre: &PreTokenizerWrapper, value: &mut PreTokenizedString) -> tokenizers::Result<()> {
    match pre {
        PreTokenizerWrapper::Sequence(sequence) => {
            for pre in sequence.as_ref() {
                baseline_pre(pre, value)?;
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

// The upstream NormalizedString::split API borrows its Pattern. Its one
// find_matches call consumes this local vector without copying it. No shared
// state, executor, or lifecycle is introduced.
struct OwnedMatches(std::cell::RefCell<Option<Vec<(tokenizers::Offsets, bool)>>>);
impl Pattern for OwnedMatches {
    fn find_matches(&self, _inside: &str) -> tokenizers::Result<Vec<(tokenizers::Offsets, bool)>> {
        self.0.borrow_mut().take().ok_or_else(|| "split matches already consumed".into())
    }
}

fn collect_split_matches<const SMALL: bool>(
    len: usize,
    matches: impl Iterator<Item = tokenizers::Offsets>,
) -> Vec<(tokenizers::Offsets, bool)> {
    // Same interval construction as tokenizers::Pattern for &SysRegex.
    // Preserve its empty-input convention, including inverted patterns.
    if len == 0 {
        return vec![((0, 0), false)];
    }
    // Bound speculative capacity by a small number of intervals, rather than
    // reserving one 24-byte interval per input byte for a sparse regex.
    let mut intervals = Vec::with_capacity(if SMALL { len.min(32) } else { len });
    let mut previous = 0;
    for (start, end) in matches {
        if previous != start {
            intervals.push(((previous, start), false));
        }
        intervals.push(((start, end), true));
        previous = end;
    }
    if previous != len {
        intervals.push(((previous, len), false));
    }
    intervals
}

fn candidate_pre<const SMALL: bool>(pre: &PreTokenizerWrapper, value: &mut PreTokenizedString) -> tokenizers::Result<()> {
    match pre {
        PreTokenizerWrapper::Sequence(sequence) => {
            for pre in sequence.as_ref() {
                candidate_pre::<SMALL>(pre, value)?;
            }
            Ok(())
        }
        PreTokenizerWrapper::Split(split) => value.split(|_, normalized| {
            // Inspect only enough regex matches to recognize the identity.
            // The usual no-match/full-match case allocates no match vector.
            let mut matches = split.regex.find_iter(normalized.get());
            let first = matches.next();
            // Only the full-match case peeks twice, exactly as before. Retain
            // both observations so a changed split never restarts regex search.
            let second = if first == Some((0, normalized.len())) { matches.next() } else { None };
            let identity = match first {
                None => Some(false),
                Some((0, end)) if end == normalized.len() && second.is_none() => Some(true),
                _ => None,
            };
            // A single retained full interval leaves content and alignment
            // unchanged. Retain its owned storage instead of slicing three
            // buffers again for every later stage in a pretokenizer sequence.
            if identity.is_some_and(|is_match| split.behavior != SplitDelimiterBehavior::Removed
                || !(is_match ^ split.invert))
            {
                drop(matches);
                Ok(Some(normalized).into_iter().chain(Vec::new()))
            } else {
                let intervals = collect_split_matches::<SMALL>(normalized.len(),
                    first.into_iter().chain(second).chain(matches));
                let pattern = OwnedMatches(std::cell::RefCell::new(Some(intervals)));
                // Keep upstream delimiter processing and NormalizedString
                // slicing/alignment. Only the pattern's already observed match
                // intervals are transferred, in original iterator order.
                let parts = if split.invert {
                    normalized.split(Invert(pattern), split.behavior)?
                } else {
                    normalized.split(pattern, split.behavior)?
                };
                Ok(None.into_iter().chain(parts))
            }
        }),
        pre => pre.pre_tokenize(value),
    }
}


fn encode_arm(tokenizer: &Tokenizer, text: &str, special: bool, arm: Arm) -> tokenizers::Result<Encoding> {
    let mut split = tokenizer.get_added_vocabulary().extract_and_normalize(tokenizer.get_normalizer(), text);
    if let Some(pre) = tokenizer.get_pre_tokenizer() {
        match arm {
            Arm::Current => baseline_pre(pre, &mut split)?,
            Arm::SingleScan => candidate_pre::<false>(pre, &mut split)?,
            Arm::SmallCapacity => candidate_pre::<true>(pre, &mut split)?,
        }
    }
    tokenizer.get_model().tokenize_in_pretokenized(&mut split, None)?;
    tokenizer.post_process(split.into_encoding(None, 0, OffsetType::Byte)?, None, special)
}
fn oracle(tokenizer: &Tokenizer, texts: &[String]) {
    for (sample, text) in texts.iter().enumerate() {
        for special in [false, true] {
            let expected = tokenizer.encode(text.as_str(), special).unwrap();
            for arm in [Arm::Current, Arm::SingleScan, Arm::SmallCapacity] {
                assert_eq!(encode_arm(tokenizer, text, special, arm).unwrap(), expected,
                    "arm={arm:?} sample={sample} special={special} bytes={}", text.len());
            }
        }
    }
}
fn fixture(pattern: &str, behavior: SplitDelimiterBehavior, invert: bool, normalize: bool) -> Tokenizer {
    use tokenizers::{AddedToken, models::wordlevel::WordLevel,
        normalizers::{Lowercase, NFKC, Strip, Sequence as NormalizerSequence},
        pre_tokenizers::{split::{Split, SplitPattern}, sequence::Sequence},
        processors::template::TemplateProcessing};
    let mut tokenizer = Tokenizer::new(WordLevel::builder().vocab([
        ("[UNK]".into(),0), ("hello".into(),1), ("[SPECIAL]".into(),2), ("[CLS]".into(),3)
    ].into_iter().collect()).unk_token("[UNK]".into()).build().unwrap());
    if normalize {
        tokenizer.with_normalizer(Some(NormalizerSequence::new(vec![
            Strip::new(true,true).into(), NFKC.into(), Lowercase.into()]))).unwrap();
    }
    tokenizer.add_special_tokens([AddedToken::from("[SPECIAL]",true).lstrip(true).rstrip(true)]).unwrap();
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
        Split::new(SplitPattern::Regex(pattern.into()),behavior,invert).unwrap().into(),
        Split::new(SplitPattern::Regex(r"[0-9]+".into()),SplitDelimiterBehavior::Isolated,false).unwrap().into(),
    ])));
    tokenizer.with_post_processor(Some(TemplateProcessing::builder().try_single("[CLS] $A").unwrap()
        .special_tokens(vec![("[CLS]",3)]).build().unwrap()));
    tokenizer
}
#[test]
fn three_arm_complete_encoding_short_oracle() {
    let texts: Vec<String> = ["", "a", "hello", " HELLO world 123 ", "no match", "ooo", "a\n",
        "héllo 世界 👩🏽‍💻", "  ℌéllo ﬁ ＨＥＬＬＯ  ", " [SPECIAL] hello [SPECIAL] ", "\n\t"].map(String::from).into();
    for behavior in [SplitDelimiterBehavior::Removed, SplitDelimiterBehavior::Isolated,
        SplitDelimiterBehavior::Contiguous, SplitDelimiterBehavior::MergedWithPrevious, SplitDelimiterBehavior::MergedWithNext] {
        for invert in [false,true] { for normalize in [false,true] {
            for pattern in [r"\s+",r"\p{L}+",r"\d+",r"(?=o)","", ".*", ".+", "a|$", "^|$", "a*", "(?<=o)"] {
                oracle(&fixture(pattern,behavior,invert,normalize),&texts);
            }
        }}
    }
}
fn layouts() -> Vec<(&'static str, &'static str, &'static str)> { vec![
    ("no_match","z$","abcdefgh"),
    ("sparse","z$","abcdefgh"),
    ("dense",".","ab0123!?"),
    ("zero_width",r"(?=o)","ooo ooo "),
    ("unicode",r"[\p{P}\p{S}]","é世界👩🏽‍💻!ℌﬁ "),
    ("full_match",".*","abcdefgh"),
] }
fn inputs(name: &str, unit: &str, bytes: usize, count: usize) -> Vec<String> {
    (0..count).map(|sample| {
        let mut text=unit.repeat(bytes.div_ceil(unit.len()));
        while text.len()>bytes { text.pop(); }
        // Different exact inputs preserve length scale and avoid whole-document caching.
        // Suffix is outside the repeated material and included in all oracle comparisons.
        text.push_str(&format!(" {sample:04}"));
        if name=="sparse" {text.push('z');}
        text
    }).collect()
}
#[test]
#[ignore = "long complete-Encoding oracle; run in isolated tokenizer validation window"]
fn three_arm_complete_encoding_long_oracle() {
    for (name,pattern,unit) in layouts() {
        let texts=inputs(name,unit,65536,2);
        for behavior in [SplitDelimiterBehavior::Removed,SplitDelimiterBehavior::Isolated,
            SplitDelimiterBehavior::Contiguous,SplitDelimiterBehavior::MergedWithPrevious,SplitDelimiterBehavior::MergedWithNext] {
            for invert in [false,true] { for normalize in [false,true] {
                oracle(&fixture(pattern,behavior,invert,normalize),&texts);
            }}
        }
    }
}
fn cpu_ns() -> u64 {
    let mut time=libc::timespec{tv_sec:0,tv_nsec:0};
    assert_eq!(unsafe{libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut time)},0);
    time.tv_sec as u64*1_000_000_000+time.tv_nsec as u64
}
// Emit every sample after the measured batch, keeping logging out of hot work.
fn batch(tokenizer: Arc<Tokenizer>, texts: &[String], arm: Arm, concurrency: usize) -> Value {
    let inputs=texts.to_vec();
    let began=Instant::now();
    let tasks=inputs.into_iter().enumerate().map(|(index,text)| {
        let tokenizer=tokenizer.clone();
        async move {
            let queued=Instant::now();
            omni_native_runtime::task::submit_cpu(move || {
                let start=Instant::now(); let cpu=cpu_ns();
                let encoded=encode_arm(&tokenizer,&text,false,arm).unwrap();
                let tokens=encoded.get_ids().len();
                std::hint::black_box(&encoded); drop(encoded);
                // Measured CPU includes Encoding destruction, matching all three arms.
                let cpu_ms=(cpu_ns()-cpu)as f64/1e6;
                let wall_ms=start.elapsed().as_secs_f64()*1000.;
                json!({"index":index,"bytes":text.len(),"tokens":tokens,
                    "queue_ms":start.duration_since(queued).as_secs_f64()*1000.,
                    "wall_ms":wall_ms,"cpu_ms":cpu_ms,
                    "worker":std::thread::current().name().unwrap_or("unnamed")})
            }).unwrap().await.unwrap()
        }
    });
    let samples=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
        tasks,std::num::NonZeroUsize::new(concurrency).unwrap()));
    let elapsed=began.elapsed().as_secs_f64()*1000.;
    omni_native_runtime::task::drain();
    json!({"arm":arm.name(),"concurrency":concurrency,"batch_ms":elapsed,"samples":samples})
}
fn bench(label: &str, tokenizer: Tokenizer, texts: &[String]) {
    // Three rounds rotate the three arms. Each arm gets a NEW tokenizer/BPE cache
    // generation; otherwise an earlier arm would warm later arms' model cache.
    // Each first batch begins with empty BPE caches, but warms during the batch.
    // It is NOT a claim that every request is a fully cold isolated service.
    for round in 0..3 {
        for concurrency in [1usize,128] {
            let orders=[
                [Arm::Current,Arm::SingleScan,Arm::SmallCapacity],
                [Arm::SingleScan,Arm::SmallCapacity,Arm::Current],
                [Arm::SmallCapacity,Arm::Current,Arm::SingleScan],
            ];
            for arm in orders[round] {
                let tokenizer=Arc::new(tokenizer.clone());
                for phase in ["fresh_cache_batch","replayed_corpus_warm_batch"] {
                    let result=batch(tokenizer.clone(),texts,arm,concurrency);
                    println!("TOKENIZER_THREE_ARM {}",json!({"label":label,"round":round,"phase":phase,"result":result}));
                }
            }
        }
    }
}
#[test]
#[ignore = "synthetic density A/B/C; run alone after oracle; set TOKENIZER_LAYOUT_FILTER to select one"]
fn three_arm_synthetic_benchmark() {
    let filter=std::env::var("TOKENIZER_LAYOUT_FILTER").unwrap_or_default();
    for (name,pattern,unit) in layouts() {
        if !filter.is_empty() && name!=filter {continue;}
        for bytes in [32,4096,65536] {
            let texts=inputs(name,unit,bytes,128);
            let tokenizer=fixture(pattern,SplitDelimiterBehavior::Isolated,false,true);
            oracle(&tokenizer,&texts[..2]);
            bench(&format!("{name}_{bytes}"),tokenizer,&texts);
        }
    }
}
fn real_asset() -> (Tokenizer,Vec<String>) {
    // Wrapper script MUST validate the two hashes before executing this binary.
    // These are frozen normalized startup assets, never a raw-checkpoint fallback.
    let checkpoint=std::path::PathBuf::from(std::env::var("TEXT_PROBE_CHECKPOINT").expect("explicit normalized startup asset required"));
    let source=std::fs::read_to_string(checkpoint.join("tokenizer.json")).unwrap();
    let config:Value=serde_json::from_slice(&std::fs::read(checkpoint.join("tokenizer_config.json")).unwrap()).unwrap();
    let codec=RequestCodec::new(&source,Some(config["chat_template"].as_str().unwrap().to_owned()),None).unwrap();
    let specials:serde_json::Map<String,Value>=config.as_object().unwrap().iter()
        .filter(|(key,value)|key.ends_with("_token")&&!value.is_null())
        .map(|(key,value)|(key.clone(),value.get("content").unwrap_or(value).clone())).collect();
    let rows=BufReader::new(std::fs::File::open(std::env::var("TEXT_PROBE_PAYLOAD").expect("explicit real payload required")).unwrap());
    let texts:Vec<_>=rows.lines().take(128).map(|row| {
        let row:Value=serde_json::from_str(&row.unwrap()).unwrap();
        let mut context=specials.clone(); context.insert("messages".into(),row["messages"].clone());
        context.insert("add_generation_prompt".into(),json!(true));
        codec.process(&json!({"context":context,"render_only":true})).unwrap()["text"].as_str().unwrap().to_owned()
    }).collect();
    assert_eq!(texts.len(),128);
    let mut tokenizer=Tokenizer::from_bytes(source.as_bytes()).unwrap();
    tokenizer.with_padding(None); tokenizer.with_truncation(None).unwrap();
    (tokenizer,texts)
}
#[test]
#[ignore = "real normalized startup asset complete-Encoding oracle, 128 inputs x special false/true x 3 arms"]
fn three_arm_real_oracle() {let (tokenizer,texts)=real_asset();oracle(&tokenizer,&texts);}
#[test]
#[ignore = "real three-arm C1/C128; run alone after separate real oracle process"]
fn three_arm_real_benchmark() {let (tokenizer,texts)=real_asset();bench("normalized_startup_asset",tokenizer,&texts);}
