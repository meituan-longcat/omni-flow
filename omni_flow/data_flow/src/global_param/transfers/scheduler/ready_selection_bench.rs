//! Manual scheduler CPU isolation; no physical IO or model speedup claim.
use super::*;
use crate::{global_param::local_transport::LocalTransport,memory::{Location,StorageMedium}};
fn key(pool: &str) -> ReplicaKey {
    ReplicaKey { layout: "full".into(), location: Location { endpoint: "local".into(), epoch: 1,
        pool: pool.into(), storage: StorageMedium::Host { numa: None, pinned: false } } }
}
fn plan(id: u64) -> TransferPlan {
    TransferPlan { page: PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(),
        component: "kv".into(), page_id: id }, source: key("a"), target: key("b"),
        kind: TransferKind::Demand, retire_source: false, queue_timeout: None }
}
fn fixture() -> PhysicalTransfers {
    let backend = Arc::new(LocalTransport::default());
    for pool in ["a", "b"] { backend.register_location(key(pool).location, 4, 8).unwrap(); }
    fixture_with_store(Arc::new(ReplicaStore::new(backend)))
}
fn fixture_with_store(store:Arc<ReplicaStore>)->PhysicalTransfers {for id in [1, 2] { drop(omni_native_runtime::task::block_on(store.initialize(&plan(id).page, &key("a"), &[0;8])).unwrap()); }
    let bytes=ByteBudget::new(store.capacity_events().unwrap());
    let runnable_hint=Arc::new(AtomicUsize::new(0));
    let native_obligations_hint=Arc::new(AtomicUsize::new(0));
    let shared = Arc::new(Shared {tier_routes:Mutex::new(None),preload_receiver_capacity:std::sync::OnceLock::new(),peer_sessions:std::sync::OnceLock::new(),peer_page_lookup:std::sync::OnceLock::new(),owner_drain_stats:requests::OwnerDrainStats::default(), native_ready:native_ready::NativeReady::new(store.capacity_events().unwrap(),1024), events: store.capacity_events().unwrap(), store,
        limits: TransferLimits { workers: 1, capacity: 4, reserved_demand: 1, max_records: 1024, max_active_bytes: 32, aging_ms: 1000 },
        state: Mutex::new(State { next_owner: 1, owners: HashMap::new(), requests: 0, closing: VecDeque::new(),preload_sessions:HashMap::new(),preload_receivers:BTreeSet::new(),native_obligations:BTreeSet::new(),native_obligations_hint:Some(native_obligations_hint.clone()),idle_scan:None,idle_scan_fast:None,continuation_deferred:[false;256],multistage_prepares:HashMap::with_hasher(ahash::RandomState::new()),
            next: 1, jobs: HashMap::new(), queue: PendingQueue::with_hint(runnable_hint.clone()), active: 0, progress: None, executing_ids:BTreeSet::new(),bytes,
            background: 0, pages: HashSet::new(), targets: HashMap::new(), stopping: false }), idle_rev_all: AtomicU64::new(u64::MAX), idle_deadline_all_ns: AtomicU64::new(0), idle_rev_fast: AtomicU64::new(u64::MAX), idle_deadline_fast_ns: AtomicU64::new(0), cached_capacity_hint: Mutex::new(None), runnable_hint, native_obligations_hint, stopping_hint: AtomicBool::new(false), progress: Arc::new(TransferProgressMirror::default()), scanning_all: AtomicBool::new(false), scanning_fast: AtomicBool::new(false), scan_bounced_all: AtomicBool::new(false), scan_bounced_fast: AtomicBool::new(false), owner_ready: omni_native_runtime::io::Notify::new() });
    PhysicalTransfers { epoch: 1, shared, tasks:omni_native_runtime::io::AsyncMutex::new(shutdown::TaskDrains::default()) }
}

#[test]
#[ignore = "explicit production scheduler CPU benchmark; no IO or model speedup claim"]
fn benchmark_ready_queue_selection() {
    use std::hint::black_box;
    for queued in [128,1024,4096] {
        let mut scheduler=fixture();
        let shared=Arc::get_mut(&mut scheduler.shared).unwrap();
        shared.limits.capacity=8192;shared.limits.max_records=8192;
        for _ in 0..queued {scheduler.submit(plan(1)).unwrap();}
        let state=scheduler.shared.state.lock();let now=Instant::now();
        let selected=candidates(&state,now,1000);
        assert_eq!(selected.iter().map(|row|row.0).collect::<Vec<_>>(),state.queue.iter().copied().collect::<Vec<_>>());
        for sample in 0..10 {
            let started=Instant::now();
            for _ in 0..100 {black_box(candidates(black_box(&state),now,1000));}
            println!("ready_queue_selection queued={queued} sample={sample} ns={}",started.elapsed().as_nanos()/100);
        }
    }
}

#[test]
#[ignore = "multi-worker scheduler lock-contention ABBA on take_with_capacity"]
fn benchmark_worker_take_contention_abba() {
    use std::{sync::{Arc, Barrier, atomic::{AtomicU64, Ordering}}, thread};
    let scheduler = fixture();
    let shared = scheduler.shared.clone();
    // Populate 64 queued jobs with an unsatisfied capacity ticket so every
    // worker scan is a negative scan under revision churn (modeling saturated
    // steady-state where `events.notify()` fires while workers wake/poll).
    let events = shared.events.clone();
    let location = key("b").location;
    let ticket = events.ticket(&location).unwrap();
    {
        let mut state = shared.state.lock();
        for id in 1..=64u64 {
            let mut p = plan(id);
            p.page.page_id = id;
            let target = (p.page.clone(), p.target.clone());
            *state.targets.entry(target).or_default() += 1;
            let job = Job::new(
                Pending {
                    plan: WorkPlan::Copy(p),
                    bytes: 8,
                    waiting_for: Some(vec![ticket.clone()]),
                    after: Vec::new(),
                    frontier: Vec::new()},
                Instant::now(),
                None,
                false,
            );
            state.jobs.insert(id, job);
            state.queue.insert(id);
        }
    }
    let threads = 16usize;
    let iters = 4_000usize;
    for (arm, use_gate) in [("LEGACY_LOCK_CONVOY", false), ("GATED_FAST_EXIT", true), ("GATED_FAST_EXIT", true), ("LEGACY_LOCK_CONVOY", false)] {
        let barrier = Arc::new(Barrier::new(threads + 1));
        let total_cpu_ns = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let shared = shared.clone();
            let barrier = barrier.clone();
            let total_cpu_ns = total_cpu_ns.clone();
            let class = if tid % 2 == 0 { worker::WorkerClass::All } else { worker::WorkerClass::FastForeground };
            handles.push(thread::spawn(move || {
                barrier.wait();
                let c0 = crate::util::thread_cpu_ns();
                for step in 0..iters {
                    if tid == 0 && step % 4 == 0 {
                        shared.events.notify();
                    }
                    if use_gate {
                        let _ = std::hint::black_box(worker::take_with_capacity_for_bench(&shared, class));
                    } else {
                        let _ = std::hint::black_box(worker::take_ungated_for_bench(&shared, class));
                    }
                }
                total_cpu_ns.fetch_add(crate::util::thread_cpu_ns() - c0, Ordering::Relaxed);
            }));
        }
        let started = Instant::now();
        barrier.wait();
        for h in handles { h.join().unwrap(); }
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        let cpu_ms = total_cpu_ns.load(Ordering::Relaxed) as f64 / 1e6;
        eprintln!("WORKER_TAKE_ABBA arm={arm:18} threads={threads} iters={iters} wall_ms={wall_ms:.2} total_cpu_ms={cpu_ms:.2}");
    }
}
