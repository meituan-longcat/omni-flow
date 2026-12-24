use omni_flow_control::observability::{
    aggregate::WindowedStat,
    collector, config, monotonic_now,
    profiler::{ProcessProfiler, ProfileAdapter, ProfileInstance},
    report::GlobalReport,
    stats::{RunningStat, TDigest},
    trace::RequestTraceRecorder,
    Aggregator, Span, SpanKey, TimelineRecorder,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn approximate(a: &Value, b: &Value) {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!(
                (a - b).abs() < 1e-11 * (1.0 + a.abs().max(b.abs())),
                "{a} != {b}"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                approximate(a, b);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len());
            for (k, v) in a {
                approximate(v, &b[k]);
            }
        }
        _ => assert_eq!(a, b),
    }
}
#[test]
fn real_python_tdigest_span_aggregation_and_report_oracle() {
    let fixture: Value = serde_json::from_str(include_str!("observability.fixture")).unwrap();
    for case in fixture["stats"].as_array().unwrap() {
        let mut st = RunningStat::default();
        for x in case["values"].as_array().unwrap() {
            st.add(x.as_f64().unwrap());
        }
        for pair in case["quantiles"].as_array().unwrap() {
            approximate(&json!(st.pct(pair[0].as_f64().unwrap())), &pair[1]);
        }
        approximate(&st.to_value(), &case["stat"]);
        let mut restored = RunningStat::from_value(&st.to_value()).unwrap();
        assert_eq!(st.count, restored.count);
        if st.count > 0 {
            assert_eq!(st.pct(0.99), restored.pct(0.99));
        }
    }
    for case in fixture["spans"].as_array().unwrap() {
        let span: Span = serde_json::from_value(case["span"].clone()).unwrap();
        approximate(&json!(span.intervals()), &case["intervals"]);
        approximate(&json!(span.metric_intervals()), &case["metrics"]);
        approximate(&json!(span.cross_role_dt()), &case["cross"]);
        approximate(&json!(span.total_dt()), &case["total"]);
        let agg = Aggregator::new(3600.0, vec![], 10, 4096);
        agg.submit(span);
        agg.flush_at(1000.0);
        let snap = agg.snapshot_at(1000.0);
        approximate(&json!(snap), &case["snapshot"]);
        let mut report = GlobalReport::default();
        report.merge_role("llm", snap);
        approximate(&report.to_value(), &case["report"]);
        assert_eq!(
            report.render_text(&["cum".into()]),
            case["text"].as_str().unwrap()
        );
        assert_eq!(
            omni_flow_control::observability::analyze::summarize_report(
                &report.to_value(),
                "cum",
                12,
                Some(1000.0)
            )
            .unwrap(),
            case["summary"].as_str().unwrap()
        );
    }
}
#[test]
fn digest_merges_all_points_and_excludes_nonfinite_samples() {
    let mut parts = [TDigest::default(), TDigest::default()];
    for i in 0..1000 {
        parts[i % 2].add(i as f64, 1.0);
    }
    parts[0].add(f64::NAN, 1.0);
    parts[0].add(f64::INFINITY, 1.0);
    parts[0].add(-100.0, 0.0);
    let mut merged = TDigest::default();
    for part in &parts {
        merged.merge(part);
    }
    assert!((merged.quantile(0.5) - 499.5).abs() < 2.0);
    assert!(TDigest::default().quantile(0.5).is_nan());
    let mut w = WindowedStat::new(10, 90);
    w.add(1.0, 1000000.0);
    for _ in 0..100 {
        w.add(2.0, 1001000.0);
    }
    assert_eq!(w.window(60, 1001000.0).count, 100);
    assert_eq!(w.window(60, 1002000.0).count, 0);
}
#[test]
fn trace_identity_eviction_lru_bounded_spans_and_active_dump() {
    let traces = RequestTraceRecorder::new("worker", 2, 1);
    assert!(!traces.enable("", "g", "s", ""));
    traces.enable("a", "g", "s1", "");
    traces.enable("b", "g", "s2", "");
    let first = Span::new(SpanKey {
        session_id: "s1".into(),
        gc_id: "g".into(),
        ..SpanKey::default()
    });
    traces.capture(first.clone());
    traces.capture(first.clone());
    assert_eq!(traces.dump("a", [first]).unwrap().spans.len(), 2);
    assert_eq!(traces.diagnostics()["dropped_request_spans"], 1);
    traces.enable("c", "new", "s3", "");
    assert!(traces.request_for("b").is_none());
    assert!(!traces.is_enabled("g", "s2"));
    assert_eq!(traces.summaries()[0]["trace_id"], "c");
}

// Global switches mirror the process-global Python switches; serialize the
// recorder lifecycle test so independent test workers cannot change its epoch.
static CONFIG_LOCK: Mutex<()> = Mutex::new(());
#[test]
fn recorder_profiles_exclude_inflight_spans_restore_switches_and_clamp() {
    let _serial = CONFIG_LOCK.lock().unwrap();
    config::set_enabled(true);
    config::set_request_trace_enabled(false);
    let rec = TimelineRecorder::new("worker");
    let old = SpanKey {
        gc_id: "g".into(),
        node: "r.interface.run".into(),
        activation_id: "old".into(),
        ..SpanKey::default()
    };
    rec.record(old.clone(), "_start", None, Some(monotonic_now()));
    rec.begin_profile_session("profile", true);
    rec.record(old.clone(), "_end", None, None);
    rec.close_span(&old);
    let fresh = SpanKey {
        activation_id: "fresh".into(),
        ..old.clone()
    };
    rec.record(fresh.clone(), "_start", None, Some(10.0));
    rec.record(fresh.clone(), "_end", None, Some(5.0));
    assert_eq!(rec.diagnostics()["timestamp_clamps"], 1);
    assert_eq!(
        rec.active_spans()[0].events[1].attrs.as_ref().unwrap()["raw_ts"],
        5.0
    );
    rec.close_span(&fresh);
    let snap = rec.end_profile_session(Some("profile"));
    assert_eq!(snap.data["run/start→end"]["cum"].count, 1);
    assert_eq!(snap.data["run/start→end"]["cum"].avg(), 0.0);
    assert!(config::is_enabled());
    assert!(!config::request_trace_enabled());
    rec.stop();
    config::set_enabled(false);
    let rec = TimelineRecorder::new("worker");
    rec.begin_profile_session("off", true);
    rec.end_profile_session(Some("off"));
    assert!(!config::is_enabled());
}
#[test]
fn offline_concurrent_aggregation_remains_lossless_and_is_snapshot_safe() {
    let agg = Arc::new(Aggregator::new(3600.0, vec![60], 10, 32));
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let agg = agg.clone();
            scope.spawn(move || {
                for n in 0..100 {
                    let mut span = Span::new(SpanKey {
                        node: "r.interface.run".into(),
                        activation_id: format!("{thread}:{n}"),
                        ..SpanKey::default()
                    });
                    span.values.push(("size".into(), 2.0));
                    agg.submit(span);
                    if n % 20 == 0 {
                        agg.snapshot();
                    }
                }
            });
        }
    });
    agg.flush();
    assert_eq!(agg.snapshot().data["run/#size"]["cum"].count, 800);
    assert_eq!(agg.diagnostics()["dropped_spans"], 0);
}
#[derive(Default)]
struct Adapter {
    log: Arc<Mutex<Vec<String>>>,
    fail_start: bool,
    fail_stop: Arc<Mutex<bool>>,
}
struct Profile {
    log: Arc<Mutex<Vec<String>>>,
    fail_start: bool,
    fail_stop: Arc<Mutex<bool>>,
}
impl ProfileAdapter for Adapter {
    fn cuda_available(&self) -> Result<bool, String> {
        Ok(false)
    }
    fn prepare(&self, _: &[String]) -> Result<Box<dyn ProfileInstance>, String> {
        Ok(Box::new(Profile {
            log: self.log.clone(),
            fail_start: self.fail_start,
            fail_stop: self.fail_stop.clone(),
        }))
    }
}
impl ProfileInstance for Profile {
    fn start(&mut self) -> Result<(), String> {
        self.log
            .lock()
            .unwrap()
            .push(format!("start:{:?}", std::thread::current().id()));
        if self.fail_start {
            Err("start failed".into())
        } else {
            Ok(())
        }
    }
    fn stop(&mut self) -> Result<(), String> {
        self.log
            .lock()
            .unwrap()
            .push(format!("stop:{:?}", std::thread::current().id()));
        if *self.fail_stop.lock().unwrap() {
            Err("stop failed".into())
        } else {
            Ok(())
        }
    }
    fn export(&mut self, _: &str) -> Result<(), String> {
        self.log
            .lock()
            .unwrap()
            .push(format!("export:{:?}", std::thread::current().id()));
        Ok(())
    }
}
#[test]
fn profiler_lazy_single_owner_deadline_retry_cleanup_and_session_fence() {
    let adapter = Arc::new(Adapter::default());
    let profiler = ProcessProfiler::new(adapter.clone());
    assert_eq!(
        profiler.control(json!({"action":"status"}), "worker".into())["running"],
        false
    );
    assert!(!profiler.worker_started());
    assert_eq!(
        profiler.control(
            json!({"action":"start","session":"bad/id"}),
            "worker".into()
        )["success"],
        false
    );
    assert_eq!(
        profiler.control(
            json!({"action":"start","session":"ok","duration_s":true}),
            "worker".into()
        )["success"],
        false
    );
    assert_eq!(
        profiler.control(
            json!({"action":"start","session":"ok","duration_s":0.025,"activities":["CPU"]}),
            "worker".into()
        )["running"],
        true
    );
    std::thread::sleep(Duration::from_millis(60));
    assert_eq!(
        profiler.control(json!({"action":"status"}), "worker".into())["running"],
        false
    );
    let log = adapter.log.lock().unwrap();
    let ids: Vec<_> = log.iter().map(|s| s.split_once(':').unwrap().1).collect();
    assert_eq!(ids.len(), 3);
    assert!(ids.iter().all(|id| id == &ids[0]));
    drop(log);
    assert_eq!(
        profiler.control(json!({"action":"start","session":"ok"}), "worker".into())["success"],
        false
    );
    let adapter = Arc::new(Adapter {
        fail_start: true,
        ..Adapter::default()
    });
    *adapter.fail_stop.lock().unwrap() = true;
    let p = ProcessProfiler::new(adapter.clone());
    let fail = p.control(
        json!({"action":"start","session":"partial","activities":["CPU"]}),
        "worker".into(),
    );
    assert_eq!(fail["running"], true);
    assert_eq!(fail["cleanup"]["success"], false);
    *adapter.fail_stop.lock().unwrap() = false;
    assert_eq!(
        p.control(
            json!({"action":"stop","session":"partial"}),
            "worker".into()
        )["running"],
        false
    );
}
#[test]
fn participant_summary_keeps_replicas_and_requires_every_ack() {
    let result = collector::participant_summary(&vec![
        (
            "worker".into(),
            Some(json!({"success":true,"instance_id":"a"})),
        ),
        ("worker".into(), None),
    ]);
    assert_eq!(result["participants"].as_array().unwrap().len(), 2);
    assert_eq!(result["acknowledged_instances"], 1);
    assert_eq!(result["complete"], false);
    assert_eq!(result["participants"][1]["error"], "no response");
    let error = collector::participant_summary(&vec![(
        "worker".into(),
        Some(json!({"success":true,"error":"service error"})),
    )]);
    assert_eq!(error["complete"], false);
    assert_eq!(error["participants"][0]["error"], "service error");
}

#[test]
fn background_overflow_does_not_wait_for_blocked_statistics_work() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Barrier,
    };
    let agg = Arc::new(Aggregator::new(0.001, vec![], 10, 2));
    let weak = Arc::downgrade(&agg);
    let gate = Arc::new(Barrier::new(2));
    let first = Arc::new(AtomicBool::new(true));
    let (entered, ready) = mpsc::channel();
    let release = gate.clone();
    agg.set_absorb_hook(Some(Arc::new(move |name, value, wall| {
        if first.swap(false, Ordering::AcqRel) {
            entered.send(()).unwrap();
            release.wait();
        }
        weak.upgrade().unwrap().absorb(name, value, wall);
    })));
    agg.start();
    let mut span = Span::new(SpanKey {
        node: "r.interface.run".into(),
        ..SpanKey::default()
    });
    span.values.push(("size".into(), 1.0));
    agg.submit(span.clone());
    ready.recv_timeout(Duration::from_secs(2)).unwrap();
    let (submitted, wait) = mpsc::channel();
    let producer = agg.clone();
    let join = std::thread::spawn(move || {
        for _ in 0..3 {
            producer.submit(span.clone());
        }
        submitted.send(()).unwrap();
    });
    wait.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(agg.diagnostics()["pending_spans"], 2);
    assert_eq!(agg.diagnostics()["dropped_spans"], 1);
    gate.wait();
    join.join().unwrap();
    agg.stop();
    agg.set_absorb_hook(None);
    agg.flush();
    assert_eq!(agg.snapshot().data["run/#size"]["cum"].count, 3);
}
#[test]
fn profiler_coordinator_rolls_back_partial_start_and_retains_failed_cleanup_ownership() {
    use omni_flow_control::observability::profiler_coordinator::advance;
    let mut c = json!({"body":{"action":"start","session":"s","duration_s":0.05},"result":{"success":true,"running":true},"role":"llm","timeline_sessions":[],"backend_session":null,"backend_error":null,"external_running":false,"deadline_session":null});
    let p = advance("begin", c).unwrap();
    assert_eq!(p["actions"][0]["op"], "arm_timeout");
    c = p["context"].clone();
    c["callbacks"] = json!([]);
    c = advance("external_done", c).unwrap()["context"].clone();
    let p = advance("owned", c).unwrap();
    assert_eq!(p["actions"][0]["op"], "timeline");
    c = p["context"].clone();
    assert_eq!(c["timeline_sessions"], json!(["s"]));
    c["callbacks"] = json!([{"response":{"success":true}}]);
    c = advance("start_timeline_done", c).unwrap()["context"].clone();
    c["callbacks"] = json!([{"error":"backend rejected"}]);
    let p = advance("start_backend_done", c).unwrap();
    assert_eq!(p["actions"][0]["op"], "native");
    c = p["context"].clone();
    c["callbacks"] = json!([{"response":{"success":true,"running":false}}]);
    let p = advance("start_native_rollback_done", c).unwrap();
    assert_eq!(p["actions"][0]["body"]["action"], "stop");
    c = p["context"].clone();
    c["callbacks"] = json!([{"error":"flush failed"}]);
    c = advance("start_timeline_rollback_done", c).unwrap()["context"].clone();
    assert_eq!(c["timeline_sessions"], json!(["s"]));
    assert_eq!(c["result"]["running"], false);
    assert!(c["result"]["error"]
        .as_str()
        .unwrap()
        .contains("timeline rollback: flush failed"));
    c["body"] = json!({"action":"stop","session":"s"});
    c["callbacks"] = json!([]);
    let p = advance("owned", c).unwrap();
    c = p["context"].clone();
    c["callbacks"] = json!([{"error":"flush failed again"}]);
    let p = advance("stop_timeline_done", c).unwrap();
    assert_eq!(p["actions"][0]["op"], "backend");
    assert_eq!(p["context"]["timeline_sessions"], json!(["s"]));
}
