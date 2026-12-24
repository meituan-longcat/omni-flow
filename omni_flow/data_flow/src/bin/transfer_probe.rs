//! Disposable-data native transport diagnostic, NOT a production remote API.
//! The orchestrator must retain the source process until every reader confirms
//! native completion. No authenticated Redis descriptor is implied by this wire.
use omni_flow_data_flow_v2::{transfer_engine::{NativeEngine, Protocol, ReadSpan},
    global_param::replicas::Completion, types::{DataFlowError, Result},
    memory::{Location, StorageMedium}, transport::Transport};
use serde::{Deserialize, Serialize};
use std::{io::{BufRead, Read, Write}, path::Path, time::Duration};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Export { endpoint: String, address: u64, bytes: usize }
fn pattern(bytes: usize) -> Vec<u8> { (0..bytes).map(|i| (i % 251) as u8).collect() }
fn emit(value: impl Serialize) -> Result<()> {
    serde_json::to_writer(std::io::stdout().lock(), &value)?;
    println!(); std::io::stdout().flush()?; Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("register") { return register_probe(&args); }
    if args.len() != 5 { return Err(DataFlowError::Invalid("usage: transfer-probe source|read LIBRARY HOST tcp|rdma; read accepts source JSON on stdin".into())); }
    let protocol = match args[4].as_str() { "tcp" => Protocol::Tcp, "rdma" => Protocol::Rdma,
        _ => return Err(DataFlowError::Invalid("expected tcp or rdma".into())) };
    let engine = NativeEngine::new(Path::new(&args[2]), &args[3], 0, protocol)?;
    let mut input = std::io::stdin().lock();
    match args[1].as_str() {
        "source" => {
            let buffer = engine.allocate_host(1024 * 1024)?; buffer.write(0, &pattern(1024 * 1024))?;
            let export = buffer.export_read()?;
            emit(Export { endpoint: export.endpoint().into(), address: export.address(), bytes: export.len() })?;
            let mut command = String::new();
            // Exact explicit acknowledgement, not EOF/disconnect or a timeout.
            input.by_ref().take(32).read_line(&mut command)?;
            if command != "complete\n" {
                export.quarantine();
                eprintln!("unconfirmed remote read: retaining source; only disposable-fixture teardown may terminate this probe");
                loop { std::thread::park(); }
            }
            drop(export); emit(serde_json::json!({"released":true}))?;
        }
        "read" => {
            let mut line = String::new(); input.by_ref().take(8192).read_line(&mut line)?;
            let source: Export = serde_json::from_str(&line)?;
            if source.bytes == 0 || source.bytes > 64 * 1024 * 1024 {
                return Err(DataFlowError::Invalid("probe descriptor size limit".into()));
            }
            let target = engine.allocate_host(source.bytes)?;
            let spans: Vec<_> = (0..source.bytes).step_by(65536).map(|offset| ReadSpan {
                local_offset: offset, remote_address: source.address.checked_add(offset as u64).unwrap_or(0),
                bytes: (source.bytes - offset).min(65536),
            }).collect();
            // Only for the cooperating probe owner retaining its source export.
            let completion = unsafe { engine.read_batch(&target, &source.endpoint, &spans, Duration::from_secs(10)) };
            if !matches!(completion, Completion::Complete) {
                emit(serde_json::json!({"native_completed":false,"error":format!("{completion:?}")}))?;
                return Err(DataFlowError::Quarantined("probe native completion failed".into()));
            }
            let equal = target.read()? == pattern(source.bytes);
            emit(serde_json::json!({"native_completed":true,"bytes_equal":equal,"bytes":source.bytes,"segments":spans.len()}))?;
            if !equal { return Err(DataFlowError::Transfer("native byte mismatch".into())); }
        }
        _ => return Err(DataFlowError::Invalid("expected source or read".into())),
    }
    Ok(())
}


/// Register the full diagnostic footprint through the production Rust Host pool
/// implementation. Every chunk remains registered until all chunks are created.
fn register_probe(args: &[String]) -> Result<()> {
    use omni_flow_data_flow_v2::transfer_engine::transport::MooncakeTransport;
    use std::time::Instant;
    if args.len() != 7 {
        return Err(DataFlowError::Invalid("usage: transfer-probe register LIBRARY HOST tcp|rdma CAPACITY_BYTES CHUNK_BYTES".into()));
    }
    let capacity: usize = args[5].parse().map_err(|_| DataFlowError::Invalid("capacity".into()))?;
    let chunk: usize = args[6].parse().map_err(|_| DataFlowError::Invalid("chunk size".into()))?;
    if capacity == 0 || chunk == 0 || chunk > capacity || capacity.div_ceil(chunk) > 65536 {
        return Err(DataFlowError::Invalid("registration footprint bounds".into()));
    }
    let protocol = match args[4].as_str() { "tcp" => Protocol::Tcp, "rdma" => Protocol::Rdma,
        _ => return Err(DataFlowError::Invalid("expected tcp or rdma".into())) };
    let engine = NativeEngine::new(Path::new(&args[2]), &args[3], 0, protocol)?;
    let endpoint = engine.endpoint().to_string();
    let transport = MooncakeTransport::new(engine, endpoint.clone(), 1, Duration::from_secs(30))?;
    let mut pools = Vec::new();
    let mut timings = Vec::new();
    let mut bytes = 0usize;
    let mut error = None;
    for (index, offset) in (0..capacity).step_by(chunk).enumerate() {
        let location = Location {endpoint: endpoint.clone(), epoch: 1, pool: format!("mr-probe-{index}"),
            storage: StorageMedium::Host {numa: None, pinned: false}};
        let size = chunk.min(capacity - offset);
        let started = Instant::now();
        if let Err(failure) = transport.register_location(location.clone(), 1, size) {
            error = Some(failure.to_string()); break;
        }
        timings.push(started.elapsed().as_secs_f64() * 1000.0);
        pools.push(location); bytes += size;
    }
    let registered_chunks = pools.len();
    let mut cleaned = true;
    for pool in pools.iter().rev() {
        if let Err(failure) = transport.retire_pool(pool) {
            cleaned = false; error.get_or_insert(failure.to_string());
        }
    }
    let healthy = transport.healthy();
    drop(transport);
    let success = error.is_none() && bytes == capacity && cleaned && healthy;
    emit(serde_json::json!({"success":success, "registered_chunks":registered_chunks,
        "registered_bytes":bytes, "allocated_chunks":registered_chunks, "registration_ms":timings,
        "error":error, "cleanup":{"engine_closed":healthy, "pool_cleaned":cleaned}}))?;
    if success {Ok(())} else {Err(DataFlowError::Transfer("registration probe failed".into()))}
}
