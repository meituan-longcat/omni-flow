//! Batch owner for the external CI client. No Python callbacks or per-request
//! processes. Asset preparation and result evaluation are offline operations.
use omni_flow_client::{grpc_script, websocket, Plan};
use std::{
    io::{BufWriter, Write},
    path::Path,
};

pub fn watch_parent() -> Result<(), omni_flow_client::Error> {
    if let Some(parent) = std::env::var_os("OMNI_BENCHMARK_PARENT_PID") {
        let parent: libc::pid_t = parent.to_str().ok_or("invalid parent PID")?.parse()?;
        if parent <= 1 || unsafe { libc::getppid() } != parent {
            return Err("native benchmark launch owner already exited".into());
        }
        if unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        if unsafe { libc::getppid() } != parent {
            return Err("native benchmark launch owner exited during binding".into());
        }
    }
    Ok(())
}

pub fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    watch_parent()?;
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let events_stdout = args
        .iter()
        .position(|v| v == "--events-stdout")
        .map(|index| {
            args.remove(index);
            true
        })
        .unwrap_or(false);
    if args.len() != 4
        || !matches!(
            args[0].as_str(),
            "--plan" | "--ws-plan" | "--grpc-script" | "--serve-queue"
        )
        || args[2] != "--output"
    {
        return Err("usage: omni-benchmark-client (--plan|--ws-plan|--grpc-script|--serve-queue) plan.json --output events.json".into());
    }
    if events_stdout && args[0] != "--plan" {
        return Err("live output is currently an HTTP application-frame contract".into());
    }
    // Read and validate every immutable input before creating the IO owner.
    let prepare_started = omni_flow_client::now();
    let native_asset_preparation_ns;
    let (mut report, passed) = if args[0] == "--serve-queue" {
        let plan = omni_flow_client::queue_service::Plan::read(Path::new(&args[1]))?;
        native_asset_preparation_ns = omni_flow_client::now() - prepare_started;
        let report = omni_native_runtime::io::submit(omni_flow_client::queue_service::run(plan))?
            .blocking_wait()
            .ok_or("native IO runtime stopped")??;
        (report, true)
    } else if args[0] == "--ws-plan" {
        let plan = websocket::Plan::read(Path::new(&args[1]))?;
        native_asset_preparation_ns = omni_flow_client::now() - prepare_started;
        let report = omni_native_runtime::io::submit(websocket::run(plan))?
            .blocking_wait()
            .ok_or("native IO runtime stopped")??;
        let passed = report.batch.passed;
        (serde_json::to_value(report)?, passed)
    } else if args[0] == "--grpc-script" {
        let plan = grpc_script::Plan::read(Path::new(&args[1]))?;
        native_asset_preparation_ns = omni_flow_client::now() - prepare_started;
        let report = omni_native_runtime::io::submit(grpc_script::run(plan))?
            .blocking_wait()
            .ok_or("native IO runtime stopped")??;
        let passed = report.batch.passed;
        (serde_json::to_value(report)?, passed)
    } else {
        let mut plan = Plan::read(Path::new(&args[1]))?;
        if events_stdout
            && (plan.concurrency != 1 || plan.requests.len() != 1 || !plan.warmup.is_empty())
        {
            return Err("live event feed requires one request, one lane and no warmup; batch benchmarks use the complete raw report".into());
        }
        native_asset_preparation_ns = omni_flow_client::now() - prepare_started;
        let output_path = std::path::PathBuf::from(&args[3]);
        let report = omni_native_runtime::io::submit(async move {
            // One signal owner covers network IO and the live presentation
            // fence. Neither task can outlive an acknowledged cancellation.
            let (stop, interrupted, signal) = omni_flow_client::signal_owner();
            let (presentation_stop, presentation) = tokio::sync::watch::channel(false);
            let output =
                events_stdout.then(|| omni_flow_client::event_output::start(stop.clone(), presentation));
            let presentation_timeout = std::time::Duration::from_secs_f64(plan.timeout_s);
            if let Some((observer, _)) = &output {
                plan.set_event_output(observer.clone());
            }
            let result = omni_flow_client::run_with_cancellation(plan, stop, interrupted.clone()).await;
            let result = if let Some((observer, mut writer)) = output {
                drop(observer);
                // Preserve the already-drained network evidence even if the
                // consumer never reads another byte or the process is killed.
                let saved = match &result {
                    Ok(report) => {
                        let mut provisional = serde_json::to_value(report)?;
                        provisional["network_passed"] = report.passed.into();
                        provisional["passed"] = false.into();
                        provisional["presentation_pending"] = true.into();
                        provisional["native_asset_preparation_ns"] =
                            native_asset_preparation_ns.into();
                        omni_native_runtime::io::submit_blocking(move || {
                            write_report(&output_path, &provisional)
                        })?
                        .await
                        .ok_or("native report persistence owner stopped")?
                    }
                    Err(_) => Ok(()),
                };
                let output_result =
                    match tokio::time::timeout(presentation_timeout, &mut writer).await {
                        Ok(result) => result,
                        Err(_) => {
                            let _ = presentation_stop.send(true);
                            writer.await
                        }
                    }
                    .map_err(|e| -> omni_flow_client::Error { e.into() })
                    .and_then(|r| r);
                result.and_then(|mut report| {
                    report.interrupted |= interrupted.load(std::sync::atomic::Ordering::Acquire);
                    if report.interrupted {
                        report.passed = false;
                    }
                    for error in [saved.err(), output_result.err()].into_iter().flatten() {
                        report.passed = false;
                        report
                            .errors
                            .push(format!("native event presentation: {error}"));
                    }
                    Ok(report)
                })
            } else {
                result
            };
            signal.abort();
            let _ = signal.await;
            result
        })?
        .blocking_wait()
        .ok_or("native IO runtime stopped")??;
        let passed = report.passed;
        (serde_json::to_value(report)?, passed)
    };
    report.as_object_mut().unwrap().insert(
        "native_asset_preparation_ns".into(),
        native_asset_preparation_ns.into(),
    );
    write_report(Path::new(&args[3]), &report)?;
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}

fn write_report(target: &Path, report: &serde_json::Value) -> Result<(), omni_flow_client::Error> {
    let temporary = target.with_extension("json.tmp");
    let file = std::fs::File::create(&temporary)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, report)?;
    writer.write_all(b"\n")?;
    // Flush explicitly so buffered write failures cannot be hidden by Drop.
    writer.flush()?;
    writer.get_ref().sync_all()?;
    std::fs::rename(temporary, target)?;
    Ok(())
}
