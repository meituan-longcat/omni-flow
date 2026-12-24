use super::stats::RunningStat;
use super::{config, wall_now, Span};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct WindowedStat {
    bucket_sec: i64,
    epochs: Vec<i64>,
    stats: Vec<RunningStat>,
}
impl WindowedStat {
    pub fn new(bucket_sec: i64, n: usize) -> Self {
        assert!(bucket_sec > 0 && n > 0);
        Self {
            bucket_sec,
            epochs: vec![-1; n],
            stats: vec![RunningStat::default(); n],
        }
    }
    pub fn add(&mut self, x: f64, wall: f64) {
        let epoch = (wall / self.bucket_sec as f64).floor() as i64;
        let slot = epoch.rem_euclid(self.epochs.len() as i64) as usize;
        if self.epochs[slot] != epoch {
            self.epochs[slot] = epoch;
            self.stats[slot] = RunningStat::default();
        }
        self.stats[slot].add(x);
    }
    pub fn window(&self, span_sec: i64, wall: f64) -> RunningStat {
        let cutoff = (wall / self.bucket_sec as f64).floor() as i64
            - (span_sec.div_euclid(self.bucket_sec)).max(1);
        let mut out = RunningStat::default();
        for (i, epoch) in self.epochs.iter().enumerate() {
            if *epoch > cutoff {
                out.merge(&self.stats[i]);
            }
        }
        out
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StatSnapshot {
    pub data: IndexMap<String, IndexMap<String, RunningStat>>,
}
impl StatSnapshot {
    pub fn merge(&mut self, other: &Self) {
        for (name, wins) in &other.data {
            let dst = self.data.entry(name.clone()).or_default();
            for (win, st) in wins {
                dst.entry(win.clone()).or_default().merge(st);
            }
        }
    }
}
#[derive(Default)]
struct Pending {
    spans: Vec<Span>,
    high_water: usize,
    dropped: u64,
    stop: bool,
    ready: bool,
}
#[derive(Default)]
struct Statistics {
    cum: IndexMap<String, RunningStat>,
    win: IndexMap<String, WindowedStat>,
}
struct Inner {
    flush_lock: Mutex<()>,
    pending: Mutex<Pending>,
    ready: Condvar,
    statistics: Mutex<Statistics>,
    background: std::sync::atomic::AtomicBool,
    flush_interval: f64,
    windows: Vec<i64>,
    bucket_sec: i64,
    n_buckets: usize,
    max_pending: usize,
    hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    absorb_hook: Mutex<Option<Arc<dyn Fn(&str, f64, f64) + Send + Sync>>>,
    submit_hook: Mutex<Option<Arc<dyn Fn(Span) + Send + Sync>>>,
}
#[derive(Clone)]
pub struct Aggregator {
    inner: Arc<Inner>,
    worker: Arc<WorkerOwner>,
}
struct WorkerOwner {
    inner: Arc<Inner>,
    handle: Mutex<Option<JoinHandle<()>>>,
}
impl Drop for WorkerOwner {
    fn drop(&mut self) {
        {
            let mut pending = self.inner.pending.lock().unwrap();
            pending.stop = true;
            pending.ready = true;
        }
        self.inner.ready.notify_all();
        if let Some(handle) = self.handle.get_mut().unwrap().take() {
            // A pre-flush hook may temporarily hold the final recorder owner.
            // That owner must signal its own worker, rather than join itself.
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}
impl Default for Aggregator {
    fn default() -> Self {
        Self::new(
            config::flush_interval_sec(),
            config::windows_sec(),
            10,
            4096,
        )
    }
}
impl Aggregator {
    pub fn new(
        flush_interval: f64,
        windows: Vec<i64>,
        bucket_sec: i64,
        max_pending: usize,
    ) -> Self {
        assert!(bucket_sec > 0);
        let n = windows
            .iter()
            .max()
            .map(|v| (v.div_euclid(bucket_sec) + 1).max(1) as usize)
            .unwrap_or(1);
        let inner = Arc::new(Inner {
            flush_lock: Mutex::new(()),
            pending: Mutex::new(Pending::default()),
            ready: Condvar::new(),
            statistics: Mutex::new(Statistics::default()),
            background: std::sync::atomic::AtomicBool::new(false),
            flush_interval,
            windows,
            bucket_sec,
            n_buckets: n,
            max_pending: max_pending.max(1),
            hook: Mutex::new(None),
            absorb_hook: Mutex::new(None),
            submit_hook: Mutex::new(None),
        });
        Self {
            worker: Arc::new(WorkerOwner {
                inner: inner.clone(),
                handle: Mutex::new(None),
            }),
            inner,
        }
    }
    pub fn set_pre_flush_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        let previous = std::mem::replace(&mut *self.inner.hook.lock().unwrap(), hook);
        drop(previous);
    }
    pub fn set_absorb_hook(&self, hook: Option<Arc<dyn Fn(&str, f64, f64) + Send + Sync>>) {
        let previous = std::mem::replace(&mut *self.inner.absorb_hook.lock().unwrap(), hook);
        drop(previous);
    }
    /// An embedding may replace the existing public submit callback. The
    /// default path stores and aggregates entirely in Rust.
    pub fn set_submit_hook(&self, hook: Option<Arc<dyn Fn(Span) + Send + Sync>>) {
        let previous = std::mem::replace(&mut *self.inner.submit_hook.lock().unwrap(), hook);
        drop(previous);
    }
    pub fn absorb(&self, name: &str, value: f64, wall: f64) {
        absorb(
            &self.inner,
            &mut self.inner.statistics.lock().unwrap(),
            name.to_string(),
            value,
            wall,
        );
    }
    pub fn start(&self) {
        let mut worker = self.worker.handle.lock().unwrap();
        if worker.is_some() {
            return;
        }
        self.inner.pending.lock().unwrap().stop = false;
        self.inner
            .background
            .store(true, std::sync::atomic::Ordering::Release);
        let inner = self.inner.clone();
        *worker = Some(
            thread::Builder::new()
                .name("timeline-aggregator".into())
                .spawn(move || loop {
                    let mut pending = inner.pending.lock().unwrap();
                    let timeout = Duration::from_secs_f64(if inner.flush_interval.is_finite() {
                        inner.flush_interval.max(0.001)
                    } else {
                        5.0
                    });
                    pending = inner
                        .ready
                        .wait_timeout_while(pending, timeout, |p| !p.ready && !p.stop)
                        .unwrap()
                        .0;
                    pending.ready = false;
                    if pending.stop {
                        break;
                    }
                    drop(pending);
                    let hook = inner.hook.lock().unwrap().clone();
                    if let Some(hook) = hook {
                        hook();
                    }
                    flush_inner(&inner, wall_now());
                })
                .expect("timeline aggregation worker"),
        );
    }
    pub fn stop(&self) {
        let mut worker = self.worker.handle.lock().unwrap();
        {
            let mut p = self.inner.pending.lock().unwrap();
            p.stop = true;
            p.ready = true;
        }
        self.inner.ready.notify_all();
        if let Some(handle) = worker.take() {
            let _ = handle.join();
        }
        self.inner
            .background
            .store(false, std::sync::atomic::Ordering::Release);
    }
    pub fn submit(&self, span: Span) {
        let replacement = self.inner.submit_hook.lock().unwrap().clone();
        if let Some(replacement) = replacement {
            replacement(span);
            return;
        }
        let background = self
            .inner
            .background
            .load(std::sync::atomic::Ordering::Acquire);
        let mut p = self.inner.pending.lock().unwrap();
        if background && p.spans.len() >= self.inner.max_pending {
            p.dropped += 1;
            return;
        }
        p.spans.push(span);
        let size = p.spans.len();
        p.high_water = p.high_water.max(size);
        if background && size >= 64.min(self.inner.max_pending) {
            p.ready = true;
            self.inner.ready.notify_one();
        }
        drop(p);
        if !background && size >= self.inner.max_pending {
            self.flush();
        }
    }
    pub fn worker_identity(&self) -> Option<String> {
        self.worker
            .handle
            .lock()
            .unwrap()
            .as_ref()
            .map(|worker| format!("{:?}", worker.thread().id()))
    }
    pub fn worker_alive(&self, identity: &str) -> bool {
        self.worker
            .handle
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|worker| {
                format!("{:?}", worker.thread().id()) == identity && !worker.is_finished()
            })
    }
    pub fn diagnostics(&self) -> Value {
        let p = self.inner.pending.lock().unwrap();
        json!({"pending_spans":p.spans.len(),"pending_high_water":p.high_water,"max_pending_spans":self.inner.max_pending,"dropped_spans":p.dropped})
    }
    pub fn flush(&self) {
        self.flush_at(wall_now());
    }
    pub fn flush_at(&self, wall: f64) {
        flush_inner(&self.inner, wall);
    }
    pub fn snapshot(&self) -> StatSnapshot {
        self.snapshot_at(wall_now())
    }
    pub fn snapshot_at(&self, wall: f64) -> StatSnapshot {
        let _flush = self.inner.flush_lock.lock().unwrap();
        let stats = self.inner.statistics.lock().unwrap();
        let mut snap = StatSnapshot::default();
        for (name, stat) in &stats.cum {
            let mut copy = RunningStat::default();
            copy.merge(stat);
            let mut wins = IndexMap::from([("cum".into(), copy)]);
            if let Some(w) = stats.win.get(name) {
                for window in &self.inner.windows {
                    wins.insert(format!("w{window}"), w.window(*window, wall));
                }
            }
            snap.data.insert(name.clone(), wins);
        }
        snap
    }
}
fn flush_inner(inner: &Inner, wall: f64) {
    let _flush = inner.flush_lock.lock().unwrap();
    let hook = inner.absorb_hook.lock().unwrap().clone();
    let mut stats = if hook.is_none() {
        Some(inner.statistics.lock().unwrap())
    } else {
        None
    };
    let spans = std::mem::take(&mut inner.pending.lock().unwrap().spans);
    for span in spans {
        let iface = span
            .span_key
            .node
            .rsplit('.')
            .next()
            .filter(|v| !v.is_empty())
            .unwrap_or("?");
        let prefix = if span.span_key.or_group.is_empty() {
            iface.to_string()
        } else {
            format!("{iface}/{}", span.span_key.or_group)
        };
        let mut values = span.metric_intervals();
        if let Some(cross) = span.cross_role_dt() {
            values.push(("_upstream_send→_start".into(), cross));
        }
        if let Some(total) = span.total_dt() {
            values.push(("total".into(), total));
        }
        values.extend(span.values.into_iter().map(|(n, v)| (format!("#{n}"), v)));
        for (name, v) in values {
            let name = format!("{prefix}/{name}");
            if let Some(hook) = &hook {
                hook(&name, v, wall);
            } else {
                absorb(inner, stats.as_mut().unwrap(), name, v, wall);
            }
        }
    }
}
fn absorb(inner: &Inner, stats: &mut Statistics, name: String, value: f64, wall: f64) {
    stats.cum.entry(name.clone()).or_default().add(value);
    stats
        .win
        .entry(name)
        .or_insert_with(|| WindowedStat::new(inner.bucket_sec, inner.n_buckets))
        .add(value, wall);
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    #[test]
    fn concurrent_last_aggregator_owners_stop_the_actual_worker() {
        let first = Aggregator::new(60.0, vec![60], 10, 64);
        let inner = Arc::downgrade(&first.inner);
        first.start();
        let second = first.clone();
        let barrier = Arc::new(std::sync::Barrier::new(3));
        std::thread::scope(|scope| {
            for owner in [first, second] {
                let barrier = barrier.clone();
                scope.spawn(move || {
                    barrier.wait();
                    drop(owner);
                });
            }
            barrier.wait();
        });
        assert!(
            inner.upgrade().is_none(),
            "last owners leaked an aggregation worker"
        );
    }
}
