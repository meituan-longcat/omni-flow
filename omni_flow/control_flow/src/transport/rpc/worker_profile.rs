//! Bounded, opt-in synchronous RPC worker measurements; no scheduling state.
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const STAGES: [&str; 5] = [
    "receive_wait",
    "decode",
    "dispatch_prepare",
    "handler_first_poll",
    "reply_handoff",
];

#[derive(Clone, Copy)]
pub(super) struct Stamp {
    wall: Instant,
    cpu: Option<u64>,
}

struct Histogram {
    count: u64,
    wall_ns: u64,
    cpu_ns: u64,
    cpu_count: u64,
    max_wall_ns: u64,
    // Bucket i covers durations <= 2^i nanoseconds (last bucket saturates).
    buckets: [u64; 64],
}
impl Default for Histogram {
    fn default() -> Self {
        Self {
            count: 0,
            wall_ns: 0,
            cpu_ns: 0,
            cpu_count: 0,
            max_wall_ns: 0,
            buckets: [0; 64],
        }
    }
}
impl Histogram {
    fn observe(&mut self, before: Stamp, after: Stamp) {
        let wall = after
            .wall
            .saturating_duration_since(before.wall)
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        self.count += 1;
        self.wall_ns = self.wall_ns.saturating_add(wall);
        self.max_wall_ns = self.max_wall_ns.max(wall);
        let bucket = if wall <= 1 {
            0
        } else {
            (64 - (wall - 1).leading_zeros() as usize).min(63)
        };
        self.buckets[bucket] += 1;
        if let (Some(before), Some(after)) = (before.cpu, after.cpu) {
            self.cpu_ns = self.cpu_ns.saturating_add(after.saturating_sub(before));
            self.cpu_count += 1;
        }
    }
    fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({"count":self.count,"wall_ns":self.wall_ns,"cpu_ns":self.cpu_ns,
            "cpu_count":self.cpu_count,"max_wall_ns":self.max_wall_ns,"wall_log2_ns":self.buckets.as_slice()})
    }
}

struct Totals {
    first: Option<Stamp>,
    last: Option<Stamp>,
    stages: [Histogram; 5],
}
pub(super) struct Profile {
    endpoint: String,
    worker: usize,
    totals: Mutex<Totals>,
}
fn registry() -> &'static Mutex<Vec<Arc<Profile>>> {
    static REGISTRY: OnceLock<Mutex<Vec<Arc<Profile>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}
impl Profile {
    pub(super) fn new(endpoint: &str, worker: usize) -> Option<Arc<Self>> {
        if !crate::observability::first_output::FirstOutput::enabled() {
            return None;
        }
        let mut registered = registry().lock().unwrap();
        if registered.len() >= 64 {
            return None;
        }
        let profile = Arc::new(Self {
            endpoint: endpoint.to_owned(),
            worker,
            totals: Mutex::new(Totals {
                first: None,
                last: None,
                stages: std::array::from_fn(|_| Histogram::default()),
            }),
        });
        registered.push(profile.clone());
        Some(profile)
    }
    pub(super) fn stamp(profile: &Option<Arc<Self>>) -> Option<Stamp> {
        profile.as_ref().map(|_| Stamp {
            wall: Instant::now(),
            cpu: thread_cpu_ns(),
        })
    }
    pub(super) fn record(&self, stamps: [Option<Stamp>; 6]) {
        let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)] = stamps else {
            return;
        };
        let mut totals = self.totals.lock().unwrap();
        totals.first.get_or_insert(a);
        totals.last = Some(f);
        for (histogram, (before, after)) in
            totals
                .stages
                .iter_mut()
                .zip([(a, b), (b, c), (c, d), (d, e), (e, f)])
        {
            histogram.observe(before, after);
        }
    }
}

pub(crate) fn snapshot() -> serde_json::Value {
    if !crate::observability::first_output::FirstOutput::enabled() {
        return serde_json::json!([]);
    }
    let profiles = registry().lock().unwrap().clone();
    serde_json::Value::Array(
        profiles
            .iter()
            .map(|profile| {
                let totals = profile.totals.lock().unwrap();
                let (wall, cpu) = match (totals.first, totals.last) {
                    (Some(first), Some(last)) => (
                        Some(last.wall.saturating_duration_since(first.wall).as_nanos() as u64),
                        first.cpu.zip(last.cpu).map(|(a, b)| b.saturating_sub(a)),
                    ),
                    _ => (None, None),
                };
                let stages: serde_json::Map<String, serde_json::Value> = STAGES
                    .iter()
                    .zip(&totals.stages)
                    .map(|(name, histogram)| (name.to_string(), histogram.snapshot()))
                    .collect();
                serde_json::json!({"endpoint":profile.endpoint,"worker":profile.worker,
            "span_wall_ns":wall,"span_thread_cpu_ns":cpu,"stages":stages})
            })
            .collect(),
    )
}

#[cfg(target_os = "linux")]
fn thread_cpu_ns() -> Option<u64> {
    #[repr(C)]
    struct Timespec {
        seconds: std::os::raw::c_long,
        nanoseconds: std::os::raw::c_long,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: std::os::raw::c_int, time: *mut Timespec) -> std::os::raw::c_int;
    }
    let mut time = Timespec {
        seconds: 0,
        nanoseconds: 0,
    };
    // Linux CLOCK_THREAD_CPUTIME_ID; only executed with explicit diagnostics.
    if unsafe { clock_gettime(3, &mut time) } != 0 {
        return None;
    }
    u64::try_from(time.seconds)
        .ok()?
        .checked_mul(1_000_000_000)?
        .checked_add(u64::try_from(time.nanoseconds).ok()?)
}
#[cfg(not(target_os = "linux"))]
fn thread_cpu_ns() -> Option<u64> {
    None
}
