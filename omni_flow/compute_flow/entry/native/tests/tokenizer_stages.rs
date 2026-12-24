//! Opt-in decomposition of the real tokenizer. Never an HTTP/TTFT benchmark.
use omni_flow_compute_entry::tokenizer::RequestCodec;
use serde_json::{json, Value};
use std::{io::{BufRead, BufReader}, time::Instant};
use tokenizers::{Model, OffsetType, PreTokenizer, pre_tokenizers::PreTokenizerWrapper};

fn cpu_ns() -> u64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}
fn measure<T>(stage: &str, round: usize, sample: usize, action: impl FnOnce() -> T) -> T {
    let wall = Instant::now();
    let cpu = cpu_ns();
    let result = action();
    let elapsed = cpu_ns() - cpu;
    println!("TOKENIZER_STAGE {}", json!({"stage":stage,"round":round,"sample":sample,
        "cpu_ms":elapsed as f64/1e6,"wall_ms":wall.elapsed().as_secs_f64()*1000.}));
    result
}

#[test]
#[ignore = "run alone; interleaved real tokenizer token-column A/B, C1/C128"]
fn production_token_column() {
    use std::sync::Arc;
    let checkpoint = std::path::PathBuf::from(std::env::var("TEXT_PROBE_CHECKPOINT").unwrap());
    let source = std::fs::read_to_string(checkpoint.join("tokenizer.json")).unwrap();
    let config: Value = serde_json::from_slice(&std::fs::read(checkpoint.join("tokenizer_config.json")).unwrap()).unwrap();
    let codec = Arc::new(RequestCodec::new(&source, Some(config["chat_template"].as_str().unwrap().to_owned()), None).unwrap());
    let specials: serde_json::Map<String, Value> = config.as_object().unwrap().iter()
        .filter(|(key, value)| key.ends_with("_token") && !value.is_null())
        .map(|(key, value)| (key.clone(), value.get("content").unwrap_or(value).clone())).collect();
    let rows = BufReader::new(std::fs::File::open(std::env::var("TEXT_PROBE_PAYLOAD").unwrap()).unwrap());
    let jobs: Vec<_> = rows.lines().take(128).map(|row| {
        let row: Value = serde_json::from_str(&row.unwrap()).unwrap();
        let mut context = specials.clone();
        context.insert("messages".into(), row["messages"].clone());
        context.insert("add_generation_prompt".into(), json!(true));
        json!({"context":context})
    }).collect();
    assert_eq!(jobs.len(), 128);
    for job in &jobs {
        assert_eq!(Value::Array(codec.token_ids(job.clone()).unwrap()), codec.process(job).unwrap()["input_ids"]);
    }
    for round in 0..3 {
        for concurrency in [1usize, 128] {
            // Alternate order each round. Copies required by the task boundary
            // are outside measured work in both arms.
            for candidate in [round % 2 != 0, round % 2 == 0] {
                let inputs = jobs.clone();
                let began = Instant::now();
                let tasks = inputs.into_iter().map(|job| {
                    let codec = codec.clone();
                    async move {
                        let queued = Instant::now();
                        omni_native_runtime::task::submit_cpu(move || {
                            let start = Instant::now();
                            let cpu = cpu_ns();
                            let ids = if candidate {
                                codec.token_ids(job).unwrap()
                            } else {
                                // Exact pre-change Parser extraction: full public
                                // codec outputs followed by an owned ID clone.
                                codec.process(&job).unwrap()["input_ids"].as_array().unwrap().clone()
                            };
                            std::hint::black_box(&ids);
                            drop(ids);
                            (start.duration_since(queued).as_secs_f64() * 1000.,
                                start.elapsed().as_secs_f64() * 1000., (cpu_ns() - cpu) as f64 / 1e6)
                        }).unwrap().await.unwrap()
                    }
                });
                let measurements = omni_native_runtime::task::block_on(
                    omni_native_runtime::task::collect_bounded(tasks, std::num::NonZeroUsize::new(concurrency).unwrap()));
                let mean = |select: fn(&(f64, f64, f64)) -> f64|
                    measurements.iter().map(select).sum::<f64>() / measurements.len() as f64;
                println!("TOKEN_COLUMN {}", json!({"round":round,"concurrency":concurrency,
                    "mode":if candidate {"owned_ids"} else {"full_codec_clone"},
                    "batch_ms":began.elapsed().as_secs_f64()*1000.,"queue_ms":mean(|x|x.0),
                    "wall_ms":mean(|x|x.1),"cpu_ms":mean(|x|x.2),"samples":measurements.len()}));
            }
        }
    }
}

#[test]
#[ignore = "run alone with TEXT_PROBE_CHECKPOINT and TEXT_PROBE_PAYLOAD; real tokenizer stage diagnosis"]
fn production_tokenizer_stages() {
    let checkpoint = std::path::PathBuf::from(std::env::var("TEXT_PROBE_CHECKPOINT").unwrap());
    let source = std::fs::read_to_string(checkpoint.join("tokenizer.json")).unwrap();
    let config: Value = serde_json::from_slice(&std::fs::read(checkpoint.join("tokenizer_config.json")).unwrap()).unwrap();
    let template = config["chat_template"].as_str().unwrap().to_owned();
    let codec = RequestCodec::new(&source, Some(template), None).unwrap();
    let mut tokenizer = tokenizers::Tokenizer::from_bytes(source.as_bytes()).unwrap();
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None).unwrap();
    let specials: serde_json::Map<String, Value> = config.as_object().unwrap().iter()
        .filter(|(key, value)| key.ends_with("_token") && !value.is_null())
        .map(|(key, value)| (key.clone(), value.get("content").unwrap_or(value).clone())).collect();
    let rows = BufReader::new(std::fs::File::open(std::env::var("TEXT_PROBE_PAYLOAD").unwrap()).unwrap());
    let texts: Vec<_> = rows.lines().take(8).map(|row| {
        let row: Value = serde_json::from_str(&row.unwrap()).unwrap();
        let mut context = specials.clone();
        context.insert("messages".into(), row["messages"].clone());
        context.insert("add_generation_prompt".into(), json!(true));
        codec.process(&json!({"context":context,"render_only":true})).unwrap()["text"]
            .as_str().unwrap().to_owned()
    }).collect();
    assert!(!texts.is_empty());
    // First round includes cold per-thread model cache state. Remaining rounds
    // reuse changing inputs; this is a stage diagnosis, not a cold-serving claim.
    for round in 0..3 {
        for (sample, text) in texts.iter().enumerate() {
            let mut split = measure("added_vocabulary_and_normalize", round, sample, ||
                tokenizer.get_added_vocabulary().extract_and_normalize(tokenizer.get_normalizer(), text));
            if let Some(pre) = tokenizer.get_pre_tokenizer() {
                match pre {
                    PreTokenizerWrapper::Sequence(sequence) => {
                        for (index, pre) in sequence.as_ref().iter().enumerate() {
                            measure(&format!("pretokenizer_{index}"), round, sample,
                                || pre.pre_tokenize(&mut split).unwrap());
                        }
                    }
                    pre => measure("pretokenizer", round, sample, || pre.pre_tokenize(&mut split).unwrap()),
                }
            }
            measure("model", round, sample, ||
                tokenizer.get_model().tokenize_in_pretokenized(&mut split, None).unwrap());
            let encoding = measure("into_encoding", round, sample, ||
                split.into_encoding(None, 0, OffsetType::Byte).unwrap());
            let encoding = measure("postprocess", round, sample, ||
                tokenizer.post_process(encoding, None, false).unwrap());
            let oracle = measure("full_encode", round, sample, || tokenizer.encode(text.as_str(), false).unwrap());
            assert_eq!(encoding.get_ids(), oracle.get_ids());
            assert_eq!(encoding.get_attention_mask(), oracle.get_attention_mask());
            assert_eq!(encoding.get_offsets(), oracle.get_offsets());
            println!("TOKENIZER_INPUT {}", json!({"round":round,"sample":sample,
                "bytes":text.len(),"tokens":oracle.get_ids().len()}));
            // Encoding destruction can be material; keep it visible separately.
            measure("drop_encodings", round, sample, || drop((encoding, oracle)));
        }
    }
}
