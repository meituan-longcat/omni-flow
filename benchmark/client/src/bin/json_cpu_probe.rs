//! CPU-only diagnostic for the production JSON representation and native queue.
//! Input construction is outside measurement. No model or HTTP shortcuts.
use std::{io::{BufRead, BufReader}, sync::Arc, time::Instant};
use serde_json::{json, Value};

fn thread_cpu_ns() -> u64 {
    let mut ts = std::mem::MaybeUninit::<libc::timespec>::uninit();
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, ts.as_mut_ptr()) };
    assert_eq!(rc, 0, "thread CPU clock unavailable");
    let ts = unsafe { ts.assume_init() };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 { return Err("usage: json_cpu_probe PAYLOADS_JSONL CONCURRENCY".into()); }
    let concurrency: usize = args[1].parse()?;
    let limit = std::num::NonZeroUsize::new(concurrency).ok_or("concurrency must be positive")?;
    if concurrency > 128 { return Err("diagnostic supports concurrency up to 128".into()); }
    let payloads: Vec<Arc<[u8]>> = BufReader::new(std::fs::File::open(&args[0])?).lines()
        .take(128).map(|line| line.map(|line| Arc::from(line.into_bytes())))
        .collect::<Result<_, _>>()?;
    if payloads.len() != 128 { return Err("provide at least 128 distinct payload rows".into()); }
    for round in 0..5 {
        let began = Instant::now();
        let jobs = payloads.iter().map(|bytes| {
            let bytes = bytes.clone();
            async move {
                let queued = Instant::now();
                omni_native_runtime::task::submit_cpu(move || {
                    let start = Instant::now();
                    let cpu = thread_cpu_ns();
                    let value: Value = serde_json::from_slice(&bytes).expect("valid JSON payload");
                    let parse_cpu = thread_cpu_ns() - cpu;
                    let parse_wall = start.elapsed();
                    std::hint::black_box(&value);
                    let drop_cpu = thread_cpu_ns();
                    drop(value);
                    let drop_cpu = thread_cpu_ns() - drop_cpu;
                    (start.duration_since(queued).as_secs_f64()*1000.0,
                        parse_wall.as_secs_f64()*1000.0, parse_cpu as f64/1e6, drop_cpu as f64/1e6)
                }).expect("native worker admission").await.expect("physical completion")
            }
        });
        let rows = omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(jobs,limit));
        let mean = |f: fn(&(f64,f64,f64,f64))->f64| rows.iter().map(f).sum::<f64>()/rows.len() as f64;
        println!("{}", json!({"round":round,"concurrency":concurrency,"samples":rows.len(),
            "batch_ms":began.elapsed().as_secs_f64()*1000.0,"queue_mean_ms":mean(|r|r.0),
            "parse_wall_mean_ms":mean(|r|r.1),"parse_cpu_mean_ms":mean(|r|r.2),
            "drop_cpu_mean_ms":mean(|r|r.3),
            "production_json_feature":cfg!(feature="json-production"),
            "arbitrary_precision":serde_json::from_str::<Value>("18446744073709551617").unwrap().to_string()=="18446744073709551617",
            "note":"CPU-only diagnostic; includes Value destruction in worker workload; not HTTP TTFT"}));
    }
    Ok(())
}
