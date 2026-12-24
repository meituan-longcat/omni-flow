//! Independent Rust HTTP/NDJSON load generator. Python never sends or consumes
//! measured requests. Absolute timestamps use CLOCK_MONOTONIC on this host.
// Standalone clients share the same CPU allocator as the native services.
use serde_json::{json, Value};
use std::{collections::HashMap, io::Write, path::PathBuf, sync::Arc, time::Duration};

mod production;

type Failure = Box<dyn std::error::Error + Send + Sync>;
#[derive(Clone)]
struct Config {
    address: String,
    production: Option<Arc<production::Config>>,
    output: PathBuf,
    concurrency: usize,
    requests: usize,
    warmup: usize,
    items: u64,
    start: u64,
    timeout: Duration,
}
impl Config {
    fn warmup_count(&self) -> usize {
        if self.production.is_some() {
            self.warmup
        } else {
            self.warmup.max(self.concurrency)
        }
    }
    fn parse() -> Result<Self, Failure> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.len() % 2 != 0 {
            return Err("arguments must be --name value pairs".into());
        }
        let allowed = [
            "--url",
            "--output",
            "--concurrency",
            "--requests",
            "--warmup",
            "--stream-items",
            "--stream-start",
            "--timeout",
            "--payloads",
            "--path",
            "--protocol",
            "--token-pointer",
            "--token-mode",
            "--token-event",
            "--expected-token-start",
        ];
        let mut values = HashMap::new();
        for pair in args.chunks_exact(2) {
            if !allowed.contains(&pair[0].as_str())
                || values.insert(pair[0].as_str(), pair[1].as_str()).is_some()
            {
                return Err(format!("unknown or duplicate argument {}", pair[0]).into());
            }
        }
        let get = |key| {
            values
                .get(key)
                .copied()
                .ok_or_else(|| format!("missing {key}"))
        };
        let url = get("--url")?;
        let address = url
            .strip_prefix("http://")
            .filter(|v| !v.is_empty() && !v.contains('/'))
            .ok_or("--url must be http://host:port")?
            .to_owned();
        let config = Self {
            address,
            production: production::Config::parse(&values)?.map(Arc::new),
            output: get("--output")?.into(),
            concurrency: get("--concurrency")?.parse()?,
            requests: get("--requests")?.parse()?,
            warmup: get("--warmup")?.parse()?,
            items: get("--stream-items")?.parse()?,
            start: get("--stream-start")?.parse()?,
            timeout: Duration::try_from_secs_f64(get("--timeout")?.parse()?)?,
        };
        if config.concurrency == 0
            || config.requests == 0
            || config.items > 4096
            || (config.production.is_some() && config.items == 0)
            || config.start.checked_add(config.items).is_none()
            || config.timeout.is_zero()
        {
            return Err("invalid concurrency, requests, count, range or timeout".into());
        }
        if let Some(production) = &config.production {
            if Some(production.payloads.len()) != config.requests.checked_add(config.warmup_count())
            {
                return Err("JSONL must contain exactly warmup + requests bodies".into());
            }
        }
        Ok(config)
    }
}
fn summary(mut values: Vec<f64>) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    json!({"samples":n,"avg_ms":values.iter().sum::<f64>() / n as f64,"max_ms":values[n-1],"p50_ms":values[(n*50).div_ceil(100)-1],"p95_ms":values[(n*95).div_ceil(100)-1],"p99_ms":values[(n*99).div_ceil(100)-1]})
}
#[derive(Default)]
struct Frames {
    events: Vec<Value>,
    first_batch_count: u64,
    production_state: production::State,
    first: Option<u64>,
    last: u64,
    finish: Option<u64>,
    count: u64,
}
impl Frames {
    fn accept(&mut self, frame: Value, observed: u64, config: &Config) -> Result<(), String> {
        if self.finish.is_some() {
            return Err("frame after terminal".into());
        }
        if let Some(production) = &config.production {
            let delta = self.production_state.accept(&frame, production)?;
            if delta > 0 {
                if self.first.is_none() {
                    self.first_batch_count = delta;
                }
                self.first.get_or_insert(observed);
                self.last = observed;
                self.count += delta;
                if self.count > config.items {
                    return Err("output exceeds requested token count".into());
                }
            }
            if self.production_state.finished {
                self.finish = Some(observed);
            }
            self.events
                .push(json!({"observed_ns":observed,"frame":frame}));
            return Ok(());
        }
        match frame["kind"].as_str() {
            Some("wait") if self.count < config.items.max(1) => {
                let value = if config.items == 0 {
                    1
                } else {
                    config.start + self.count
                };
                if frame["data"] != json!({"value":value}) {
                    return Err(format!("invalid output {}: {frame}", self.count));
                }
                self.count += 1;
                self.first_batch_count = 1;
                self.first.get_or_insert(observed);
                self.last = observed;
            }
            Some("finish")
                if self.count == config.items.max(1)
                    && frame["data"].get("__system_finish__") == Some(&json!([])) =>
            {
                self.finish = Some(observed)
            }
            _ => return Err(format!("unexpected frame: {frame}")),
        }
        self.events
            .push(json!({"observed_ns":observed,"frame":frame}));
        Ok(())
    }
}
fn append_error(error: &mut Option<String>, next: String) {
    match error {
        Some(previous) if previous != &next => {
            previous.push_str("; ");
            previous.push_str(&next);
        }
        None => *error = Some(next),
        _ => (),
    }
}
fn request_index(id: &str) -> Result<(bool, usize), Failure> {
    let (phase, index) = id
        .rsplit_once('-')
        .ok_or("invalid native request identity")?;
    let warmup = match phase {
        "warmup" => true,
        "requests" => false,
        _ => return Err("invalid native request phase".into()),
    };
    Ok((warmup, index.parse()?))
}
fn prepare_plan(config: &Config, directory: &std::path::Path) -> Result<Value, Failure> {
    let mut plan = json!({"version":1,"concurrency":config.concurrency,
        "warmup_concurrency":config.concurrency,"timeout_s":config.timeout.as_secs_f64(),
        "max_frame_bytes":1024*1024,"max_response_bytes":256*1024*1024,
        "warmup":[],"requests":[]});
    for (phase, count) in [
        ("warmup", config.warmup_count()),
        ("requests", config.requests),
    ] {
        let warmup = phase == "warmup";
        for index in 0..count {
            let body=match &config.production {
                Some(p)=>p.payloads[index+if warmup {0}else{config.warmup_count()}].clone(),
                None=>json!({"name":"run","meta":{"session_id":format!("rust-c{}-{warmup}-{index}",config.concurrency)},
                    "input_params":{"request":config.items,"start":config.start}}).to_string(),
            };
            let filename = format!("{phase}-{index}.body");
            std::fs::write(directory.join(&filename), body)?;
            let mut request = json!({"id":format!("{phase}-{index}"),
                "url":format!("http://{}{}",config.address,config.production.as_ref().map_or("/benchmark/request",|p|p.path.as_str())),
                "body_file":filename,"headers":{"content-type":"application/json"}});
            if let Some(production) = &config.production {
                production.declare_wire(&mut request);
            } else {
                request["framing"] = json!("ndjson");
                request["terminal"] = json!("finish");
                request["terminal_json_pointer"] = json!("/kind");
                request["terminal_json_equals"] = json!({"/data/__system_finish__":[]});
                request["expected_frames"]=json!((0..config.items.max(1)).map(|index|json!({"equals":{
                    "/kind":"wait","/data/value":if config.items==0 {1} else {config.start+index}}}))
                    .chain(std::iter::once(json!({"equals":{"/kind":"finish","/data/__system_finish__":[]}}))).collect::<Vec<_>>());
            }
            plan[phase].as_array_mut().unwrap().push(request);
        }
    }
    Ok(plan)
}
fn run(config: Config) -> Result<(), Failure> {
    // Compatibility input/output adapter only. The shared native client owns
    // initialization, fixed warmup waves, requests, signals, deadlines and IO.
    let directory = config.output.join("native-framework");
    std::fs::create_dir_all(&config.output)?;
    std::fs::create_dir(&directory)?;
    if let Some(production) = &config.production {
        std::fs::write(
            config.output.join("request-bodies.jsonl"),
            production.payloads.join("\n") + "\n",
        )?;
    }
    let plan = prepare_plan(&config, &directory)?;
    let path = directory.join("plan.json");
    std::fs::write(&path, serde_json::to_vec(&plan)?)?;
    let prepared = omni_flow_client::Plan::read(&path)?;
    let report = omni_native_runtime::io::submit(omni_flow_client::run(prepared))?
        .blocking_wait()
        .ok_or("native IO runtime stopped")??;
    std::fs::write(directory.join("events.json"), serde_json::to_vec(&report)?)?;
    let mut raw =
        std::io::BufWriter::new(std::fs::File::create(config.output.join("requests.jsonl"))?);
    let mut measured = Vec::new();
    let mut failed = !report.passed;
    for (warmup, records) in [(true, &report.warmup), (false, &report.requests)] {
        for record in records {
            let mut frames = Frames::default();
            let mut error = record.error.clone();
            if config.production.is_some() && record.status != 200 {
                append_error(&mut error, format!("HTTP {}", record.status));
            }
            let (phase, index) = request_index(&record.id)?;
            if phase != warmup {
                return Err("native request phase mismatch".into());
            }
            for event in &record.events {
                let parsed = if config.production.as_ref().is_some_and(|p| p.sse)
                    && event.data == b"[DONE]"
                {
                    Ok(json!({"__sse_done__":true}))
                } else {
                    serde_json::from_slice(&event.data)
                };
                let accepted = parsed
                    .map_err(|e| e.to_string())
                    .and_then(|value| frames.accept(value, event.observed_ns, &config));
                if let Err(e) = accepted {
                    append_error(&mut error, e);
                    break;
                }
            }
            let expected = if config.production.is_some() {
                config.items
            } else {
                config.items.max(1)
            };
            if frames.count != expected || frames.finish.is_none() {
                append_error(
                    &mut error,
                    format!(
                        "incomplete stream: observed {} expected {}, terminal {}",
                        frames.count,
                        expected,
                        frames.finish.is_some()
                    ),
                );
            }
            let session = config
                .production
                .as_ref()
                .and_then(|p| {
                    p.sessions[index + if warmup { 0 } else { config.warmup_count() }].clone()
                })
                .unwrap_or_else(|| format!("rust-c{}-{warmup}-{index}", config.concurrency));
            let ms = |time: u64| time.saturating_sub(record.start_ns) as f64 / 1e6;
            let first = frames.first.unwrap_or(record.start_ns);
            let mut row = json!({"session_id":session,"client_request_id":format!("rust-c{}-{warmup}-{index}",config.concurrency),
                "phase":format!("r0-c{}-{}",config.concurrency,if warmup {"warmup"} else {"measured"}),
                "concurrency":config.concurrency,"repeat":0,"warmup":warmup,"start_ns":record.start_ns,
                "value_ms":ms(first),"last_value_ms":ms(frames.last.max(first)),
                "finish_ms":frames.finish.map(ms),"eof_ms":ms(record.drained_ns),
                "stream_ms":frames.last.saturating_sub(first) as f64/1e6,
                "tpot_ms":if frames.count>frames.first_batch_count {Some(frames.last.saturating_sub(first) as f64/1e6/(frames.count-frames.first_batch_count) as f64)} else {None},
                "tokens":frames.count,"first_batch_tokens":frames.first_batch_count,
                "tail_ms":record.drained_ns.saturating_sub(frames.last.max(first)) as f64/1e6,
                "events":frames.events,"timing_identity":report.timing_identity,
                "native_events_file":directory.join("events.json").to_string_lossy()});
            if record.protocol_metadata.contains_key("first_body_ready_ns") {
                row["first_output_diagnostics"] = json!({
                    "body_ready_ns":record.protocol_metadata.get("first_body_ready_ns").and_then(|v|v.parse::<u64>().ok()),
                    "line_ready_ns":record.protocol_metadata.get("first_line_ready_ns").and_then(|v|v.parse::<u64>().ok()),
                    "parse_finished_ns":record.protocol_metadata.get("first_parse_finished_ns").and_then(|v|v.parse::<u64>().ok())});
            }
            if let Some(error) = error {
                row["error"] = error.into();
                failed = true;
            }
            writeln!(raw, "{row}")?;
            if !warmup {
                measured.push(row);
            }
        }
    }
    raw.flush()?;
    let elapsed = (report.measured_drained_ns - report.measured_started_ns) as f64 / 1e9;
    let good: Vec<_> = measured
        .iter()
        .filter(|r| r.get("error").is_none())
        .collect();
    let mut batch = json!({"repeat":0,"concurrency":config.concurrency,"requests":measured.len(),
        "errors":measured.len()-good.len(),"elapsed_s":elapsed,"throughput_rps":good.len() as f64/elapsed,
        "timing_identity":report.timing_identity,"lifecycle_errors":report.errors});
    for key in ["value", "finish", "eof", "stream", "tpot", "tail"] {
        batch[key] = summary(
            good.iter()
                .filter_map(|r| r[format!("{key}_ms")].as_f64())
                .collect(),
        );
    }
    for file in ["batches.json", "summary.json"] {
        std::fs::write(
            config.output.join(file),
            serde_json::to_vec_pretty(&vec![&batch])?,
        )?;
    }
    println!("{batch}");
    if failed {
        return Err("failed requests; see native-framework/events.json and requests.jsonl".into());
    }
    Ok(())
}
fn main() -> Result<(), Failure> {
    omni_benchmark_client::cli::watch_parent()?;
    if std::env::args().nth(1).is_some_and(|v| {
        matches!(
            v.as_str(),
            "--plan" | "--ws-plan" | "--grpc-script" | "--serve-queue"
        )
    }) {
        return omni_benchmark_client::cli::main();
    }
    run(Config::parse()?)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Config {
        Config {
            address: "localhost:1".into(),
            production: None,
            output: ".".into(),
            concurrency: 1,
            requests: 1,
            warmup: 1,
            items: 2,
            start: 3,
            timeout: Duration::from_secs(1),
        }
    }
    #[test]
    fn production_plan_preserves_exact_bodies_zero_warmup_and_token_batches() {
        let directory =
            std::env::temp_dir().join(format!("omni-client-plan-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let payloads = directory.join("payloads.jsonl");
        let body = r#"{"session_id":"seed-and-append","input_ids":[1,2],"step":61440}"#;
        std::fs::write(&payloads, format!("{body}\n")).unwrap();
        let args = HashMap::from([
            ("--payloads", payloads.to_str().unwrap()),
            ("--path", "/v1/chat/completions"),
            ("--protocol", "sse"),
            ("--token-pointer", "/output_ids"),
            ("--token-mode", "delta"),
        ]);
        let mut c = config();
        c.warmup = 0;
        c.start = 1;
        c.items = 256;
        c.production = production::Config::parse(&args).unwrap().map(Arc::new);
        let plan = prepare_plan(&c, &directory).unwrap();
        assert!(plan["warmup"].as_array().unwrap().is_empty());
        assert_eq!(plan["requests"].as_array().unwrap().len(), 1);
        assert_eq!(
            plan["requests"][0]["url"],
            "http://localhost:1/v1/chat/completions"
        );
        assert_eq!(
            std::fs::read_to_string(directory.join("requests-0.body")).unwrap(),
            body
        );
        assert_eq!(request_index("requests-0").unwrap(), (false, 0));
        let mut frames = Frames::default();
        frames
            .accept(json!({"output_ids":[1,2,3]}), 100, &c)
            .unwrap();
        frames.accept(json!({"output_ids":[4,5]}), 200, &c).unwrap();
        assert_eq!(
            (
                frames.count,
                frames.first_batch_count,
                frames.first,
                frames.last
            ),
            (5, 3, Some(100), 200)
        );
        let remaining = (6..=256).collect::<Vec<_>>();
        frames
            .accept(json!({"output_ids":remaining}), 300, &c)
            .unwrap();
        frames
            .accept(json!({"__sse_done__":true}), 400, &c)
            .unwrap();
        assert_eq!(
            (frames.count, frames.first_batch_count, frames.finish),
            (256, 3, Some(400))
        );
        assert_eq!(frames.count - frames.first_batch_count, 253);
        // Warm/formal are exact immutable body partitions, not fabricated requests.
        let bodies = [
            r#"{"session_id":"warm","step":0}"#,
            body,
            r#"{"session_id":"formal-two","step":61440}"#,
        ];
        std::fs::write(&payloads, bodies.join("\n") + "\n").unwrap();
        c.warmup = 1;
        c.requests = 2;
        c.production = production::Config::parse(&args).unwrap().map(Arc::new);
        let plan = prepare_plan(&c, &directory).unwrap();
        assert_eq!(plan["warmup"].as_array().unwrap().len(), 1);
        assert_eq!(plan["requests"].as_array().unwrap().len(), 2);
        for (file, expected) in [
            ("warmup-0.body", bodies[0]),
            ("requests-0.body", bodies[1]),
            ("requests-1.body", bodies[2]),
        ] {
            assert_eq!(
                std::fs::read_to_string(directory.join(file)).unwrap(),
                expected
            );
        }
        // Independent seed/append client invocations preserve literal body.step;
        // no client-side cursor, seeded cache, or lifecycle is manufactured.
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn legacy_zero_items_and_minimum_warmup_keep_upstream_contract() {
        let mut c = config();
        c.items = 0;
        c.warmup = 0;
        assert_eq!(c.warmup_count(), c.concurrency);
        let mut frames = Frames::default();
        frames
            .accept(json!({"kind":"wait","data":{"value":1}}), 1, &c)
            .unwrap();
        frames
            .accept(
                json!({"kind":"finish","data":{"__system_finish__":[]}}),
                2,
                &c,
            )
            .unwrap();
        assert_eq!((frames.count, frames.finish), (1, Some(2)));
    }
    #[test]
    fn stream_protocol_rejects_missing_reordered_extra_and_post_terminal_frames() {
        let c = config();
        let mut f = Frames::default();
        assert!(f
            .accept(json!({"kind":"wait","data":{"value":4}}), 1, &c)
            .is_err());
        assert!(f
            .accept(
                json!({"kind":"finish","data":{"__system_finish__":[]}}),
                1,
                &c
            )
            .is_err());
        for value in [3, 4] {
            f.accept(json!({"kind":"wait","data":{"value":value}}), value, &c)
                .unwrap();
        }
        assert!(f
            .accept(json!({"kind":"wait","data":{"value":5}}), 5, &c)
            .is_err());
        f.accept(
            json!({"kind":"finish","data":{"__system_finish__":[]}}),
            6,
            &c,
        )
        .unwrap();
        assert!(f
            .accept(
                json!({"kind":"finish","data":{"__system_finish__":[]}}),
                7,
                &c
            )
            .is_err());
    }
}
