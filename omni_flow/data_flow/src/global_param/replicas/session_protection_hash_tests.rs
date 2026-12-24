//! Compare frozen test binaries using the same canonical guard workload.
//! Both binaries execute the original canonical protection and destruction path.
use super::*;
use crate::global_param::local_transport::LocalTransport;
use std::{io::Read, os::unix::net::UnixStream, sync::Barrier, time::Instant};

struct Fixture {
    store: ReplicaStore,
    transport: Arc<LocalTransport>,
    keys: Vec<ReplicaKey>,
    pages: Vec<PageIdentity>,
    handles: Vec<PageHandle>,
    _directory: tempfile::TempDir}

impl Fixture {
    async fn new(file: bool, width: usize, pages: usize) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let transport = Arc::new(LocalTransport::default());
        let store = ReplicaStore::new(transport.clone());let mut keys = Vec::new();
        let mut identities = Vec::new();
        for component in 0..width {
            let key = ReplicaKey {
                location: Location {
                    endpoint: "local".into(), epoch: 1, pool: format!("field-{component}"),
                    storage: if file { StorageMedium::File { volume: "fixture".into() } }
                        else { StorageMedium::Host { numa: None, pinned: false } }},
                layout: format!("field-layout-{component}")};
            // Small real allocations isolate metadata cost, not KV transfer throughput.
            if file {
                transport.register_temporary_file_location(key.location.clone(), directory.path(),
                    pages, 8, crate::memory::FileDurability::SyncData).unwrap();
            } else {
                transport.register_location(key.location.clone(), pages, 8).unwrap();
            }
            for page_id in 0..pages {
                let page = PageIdentity {
                    parameter: "protection-resource".into(), revision: "revision".into(),
                    schema: "independent-component-layouts".into(),
                    component: format!("field-{component}").into(), page_id: page_id as u64};
                drop(store.initialize(&page, &key, &[73; 8]).await.unwrap());
                identities.push(page);
            }
            keys.push(key);
        }
        let handles = identities.iter().map(|page| store.page(page, false).unwrap()).collect();
        Self { store, transport, keys, pages: identities, handles, _directory: directory }
    }

    fn protect(&self, name: &str) -> Vec<SessionPageProtection> {
        self.store.protect_session_pages(name, self.pages.iter()).unwrap()
    }

    fn assert_empty(&self) {
        assert!(self.handles.iter().all(|page| page.lock().protection_count()==0));
    }

    async fn retire(&self) {
        self.assert_empty();
        let pages_per_component = self.pages.len() / self.keys.len();
        for (index, page) in self.pages.iter().enumerate() {
            let key = &self.keys[index / pages_per_component];
            let reader = self.store.acquire(page, key).unwrap();
            assert_eq!(reader.read().unwrap(), vec![73; 8]);
            drop(reader);
            self.store.evict(page, key).await.unwrap();
        }
        for key in &self.keys {
            let usage = self.transport.pool_usage(&key.location).unwrap();
            assert_eq!(usage.available, usage.capacity);
        }
    }
}

fn name(index: usize, bytes: usize) -> String {
    let suffix = format!("-{index:08}");
    assert!(bytes >= suffix.len());
    format!("{}{}", "s".repeat(bytes - suffix.len()), suffix)
}

fn drain(read: &mut UnixStream) -> usize {
    let mut total = 0;
    loop {
        match read.read(&mut [0; 4096]) {
            Ok(0) => return total,
            Ok(count) => total += count,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return total,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => (),
            Err(error) => panic!("reactor read: {error}")}
    }
}

#[test]
fn full_equal_names_keep_counts_and_last_holder_notification_semantics() {
    omni_native_runtime::task::block_on(async {
        for file in [false, true] { for hosts in [1, 16, 128] { for bytes in [32, 256] {
            let f = Fixture::new(file, 2, 2).await;
            let names = (0..hosts).map(|index| name(index, bytes)).collect::<Vec<_>>();
            let mut guards = names.iter().map(|name| f.protect(name)).collect::<Vec<_>>();
            // The same contents arrive through separately allocated batch Arcs.
            let duplicate = f.protect(&names[0].clone());
            for page in &f.handles {
                let page = page.lock();
                assert_eq!(page.protection_count(), hosts + 1);
            }
            let events = f.store.capacity_events().unwrap();
            let (mut read, write) = UnixStream::pair().unwrap();
            read.set_nonblocking(true).unwrap(); write.set_nonblocking(true).unwrap();
            let write = Arc::new(write); events.attach_reactor(&write);
            drain(&mut read);
            let observed = events.observe();
            SessionPageProtection::release_many(duplicate);
            assert_eq!(events.observe(), observed); assert_eq!(drain(&mut read), 0);
            // Keep one host while all other names disappear, then reinsert one.
            for guard in guards.drain(1..) { SessionPageProtection::release_many(guard); }
            if hosts > 1 {
                let reinserted = f.protect(&names[1]);
                SessionPageProtection::release_many(reinserted);
            }
            assert_eq!(events.observe(), observed); assert_eq!(drain(&mut read), 0);
            let capacity = events.ticket(&f.keys[0].location).unwrap();
            let reclaim = events.reclaim_ticket(&f.keys[0].location).unwrap();
            SessionPageProtection::release_many(guards.pop().unwrap());
            assert!(capacity.unchanged(), "unprotecting does not physically free a slot");
            assert!(!reclaim.unchanged()); assert!(events.observe() > observed);
            assert_eq!(drain(&mut read), 1, "one original owner, one synchronous batch");
            f.assert_empty();
            // An actual reader postpones reclaimability after the final host.
            let reader = f.store.acquire(&f.pages[0], &f.keys[0]).unwrap();
            let guard = f.store.protect_session_page(&names[0], &f.pages[0]).unwrap();
            drain(&mut read);
            let observed = events.observe();
            let reclaim = events.reclaim_ticket(&f.keys[0].location).unwrap();
            drop(guard);
            assert!(reclaim.unchanged()); assert!(events.observe() > observed);
            assert_eq!(drain(&mut read), 0, "notify alone does not signal pool reclaimability");
            assert!(f.store.evict(&f.pages[0], &f.keys[0]).await.is_err());
            assert_eq!(reader.read().unwrap(), vec![73; 8]);
            drop(reader); assert!(!reclaim.unchanged());
            f.retire().await;
            assert!(!capacity.unchanged(), "actual retirement changes physical capacity");
        }}}
    });
}

#[test]
fn removing_preserves_incremental_prefix_and_batch_rollback() {
    omni_native_runtime::task::block_on(async {
        for file in [false, true] {
            let f = Fixture::new(file, 1, 3).await;
            let residents = (0..16).flat_map(|index| f.protect(&name(index, 32))).collect::<Vec<_>>();
            f.handles[1].lock().replicas.get_mut(&f.keys[0]).unwrap().set_phase(ReplicaPhase::Removing);
            let cold = PageIdentity { parameter: "unvisited-namespace".into(), page_id: 99, ..f.pages[0].clone() };
            let invalid = PageIdentity { parameter: "".into(), ..cold.clone() };
            let mut accepted = Vec::new();
            let error = f.store.protect_session_pages_into("probe", vec![f.pages[0].clone(),
                f.pages[0].clone(), f.pages[1].clone(), cold.clone(), invalid.clone()],
                |page, guard| accepted.push((page, guard))).unwrap_err();
            assert!(matches!(error, DataFlowError::Busy(_))); assert_eq!(accepted.len(), 2);
            assert_eq!(f.handles[0].lock().protection_count(), 18);
            assert!(f.store.find_existing_pages(std::slice::from_ref(&cold))[0].is_none());
            let error = f.store.protect_session_pages_into("probe", vec![invalid, f.pages[1].clone()],
                |_, _| panic!("invalid first identity cannot be accepted")).unwrap_err();
            assert!(matches!(error, DataFlowError::Invalid(_)));
            SessionPageProtection::release_many(accepted.into_iter().map(|(_, guard)| guard));
            assert!(matches!(f.store.protect_session_pages("provisional", f.pages.iter()), Err(DataFlowError::Busy(_))));
            assert!(f.handles.iter().all(|page| page.lock().protection_count() == 16));
            f.handles[1].lock().replicas.get_mut(&f.keys[0]).unwrap().set_phase(ReplicaPhase::Ready);
            SessionPageProtection::release_many(residents);
            f.retire().await;
        }
    });
}

// Frozen notification grouping from before InlineMap. Canonical guard Drop is
// intentionally shared, so the oracle checks grouping and iterator boundaries.
fn original_release_many(guards:impl IntoIterator<Item=SessionPageProtection>) {
    let mut owners=HashMap::<usize,(Arc<crate::memory::CapacityEvents>,Vec<SessionPageProtection>)>::new();
    for guard in guards {
        if let Some(events)=guard.events().cloned() {
            owners.entry(Arc::as_ptr(&events) as usize).or_insert_with(||(events,Vec::new())).1.push(guard);
        }else{drop(guard);}
    }
    for (_, (events,guards)) in owners {events.batch_notifications(||drop(guards));}
}

#[test]
fn release_grouping_matches_original_multiple_owners_none_and_iterator_unwind() {
    fn observe(candidate:bool,no_events:bool,panic_at:Option<usize>)->Vec<(Vec<usize>,usize,bool,bool)> {
        omni_native_runtime::task::block_on(async {
            let fixtures=[Fixture::new(false,1,4).await,Fixture::new(true,1,4).await];
            let mut resident=Vec::new();let mut guards=Vec::new();let mut reads=Vec::new();let mut writes=Vec::new();
            let mut capacity=Vec::new();let mut reclaim=Vec::new();
            for f in &fixtures {
                resident.push(f.store.protect_session_page("resident",&f.pages[0]).unwrap());
                let (read,write)=UnixStream::pair().unwrap();read.set_nonblocking(true).unwrap();write.set_nonblocking(true).unwrap();
                let write=Arc::new(write);let events=f.store.capacity_events().unwrap();events.attach_reactor(&write);
                capacity.push(events.ticket(&f.keys[0].location).unwrap());
                reclaim.push(events.reclaim_ticket(&f.keys[0].location).unwrap());reads.push(read);writes.push(write);
            }
            for page in 0..4 {for f in &fixtures {
                let mut guard=f.store.protect_session_page("released",&f.pages[page]).unwrap();
                if no_events && page==1 {guard.events_override=Some(None);}
                guards.push(guard);
            }}
            let handles=fixtures.iter().flat_map(|f|f.handles.iter().cloned()).collect::<Vec<_>>();
            let mut source=guards.into_iter();let mut seen=0;
            let input=std::iter::from_fn(move || {
                // Event-backed guards must all stay alive until collection is
                // complete, including the final call which returns None.
                if !no_events {assert!(handles.iter().enumerate().all(|(index,page)|page.lock().protection_count()==if index%4==0 {2}else{1}));}
                if panic_at==Some(seen) {panic!("intentional guard iterator unwind");}
                seen+=1;source.next()
            });
            let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if candidate {SessionPageProtection::release_many(input);}else{original_release_many(input);}
            }));
            assert_eq!(outcome.is_err(),panic_at.is_some());
            let observations=fixtures.iter().enumerate().map(|(index,f)| {
                let counts=f.handles.iter().map(|page|page.lock().protection_count()).collect::<Vec<_>>();
                assert_eq!(counts,vec![1,0,0,0]);
                let wakes=drain(&mut reads[index]);
                if panic_at.is_none() {assert_eq!(wakes,1,"one batch wake for each original events owner");}
                (counts,wakes,capacity[index].unchanged(),reclaim[index].unchanged())
            }).collect::<Vec<_>>();
            assert!(observations.iter().all(|row|row.2 && !row.3));
            SessionPageProtection::release_many(resident);
            for f in &fixtures {f.retire().await;}
            observations
        })
    }
    for no_events in [false,true] {for panic_at in [None,Some(3)] {
        assert_eq!(observe(false,no_events,panic_at),observe(true,no_events,panic_at));
    }}
}

fn setting(key: &str, default: usize) -> usize {
    std::env::var(key).map_or(default, |value| value.parse().expect("unsigned benchmark setting"))
}

#[derive(Debug)]
struct Sample { acquire_ms: f64, acquire_cpu_ms: f64, release_ms: f64, release_cpu_ms: f64 }

#[test]
#[ignore = "explicit frozen-binary canonical host protection/drop A/B; no IO or E2E claim"]
fn canonical_host_hash_local_cost() {
    let medium = std::env::var("HOST_HASH_MEDIUM").unwrap_or_else(|_| "host".into());
    assert!(["host", "file"].contains(&medium.as_str()));
    let mode = std::env::var("HOST_HASH_MODE").unwrap_or_else(|_| "existing".into());
    assert!(["existing", "growth"].contains(&mode.as_str()));
    let width = setting("HOST_HASH_WIDTH", 2);
    let pages = setting("HOST_HASH_PAGES", 64);
    let concurrency = setting("HOST_HASH_CONCURRENCY", 1);
    let hosts = setting("HOST_HASH_HOSTS", 1);
    let bytes = setting("HOST_HASH_NAME_BYTES", 32);
    let rounds = setting("HOST_HASH_ROUNDS", 1);
    assert!([1, 128].contains(&concurrency)); assert!([1, 16, 128].contains(&hosts));
    assert!([32, 256].contains(&bytes));
    assert!(width > 0 && width <= crate::types::MAX_MODEL_COMPONENTS && pages > 0 && rounds > 0);
    let resident_hosts = if mode == "existing" { hosts } else if concurrency == 1 { hosts - 1 } else { 0 };
    let count = width.checked_mul(pages).unwrap();
    let live_guards = count.checked_mul(resident_hosts + concurrency).unwrap();
    assert!(live_guards <= setting("HOST_HASH_MAX_LIVE_GUARDS", 4_000_000),
        "explicit live-guard budget exceeded: {live_guards}; reduce dimensions or set an inspected budget");
    eprintln!("HOST_HASH_CONFIG medium={medium} mode={mode} width={width} pages={pages} concurrency={concurrency} hosts={hosts} name_bytes={bytes} rounds={rounds} max_live_guards={live_guards} page_bytes=8 fresh_fixture_per_round=true");
    for round in 0..rounds {
        let f = omni_native_runtime::task::block_on(Fixture::new(medium == "file", width, pages));
        let names = (0..hosts).map(|index| name(index, bytes)).collect::<Vec<_>>();
        let resident = names[..resident_hosts].iter().flat_map(|name| f.protect(name)).collect::<Vec<_>>();
        let (mut wake_read, wake_write) = UnixStream::pair().unwrap();
        wake_read.set_nonblocking(true).unwrap(); wake_write.set_nonblocking(true).unwrap();
        let wake_write = Arc::new(wake_write);
        f.store.capacity_events().unwrap().attach_reactor(&wake_write);
        drain(&mut wake_read);
        let ready = Barrier::new(concurrency + 1);
        let start_acquire = Barrier::new(concurrency + 1);
        let acquired = Barrier::new(concurrency + 1);
        let release = Barrier::new(concurrency + 1);
        let released = Barrier::new(concurrency + 1);
        let (samples, acquire_wave_ms, release_wave_ms) = std::thread::scope(|threads| {
            let workers = (0..concurrency).map(|worker| {
                let (f, names, ready, start_acquire, acquired, release, released) =
                    (&f, &names, &ready, &start_acquire, &acquired, &release, &released);
                let mode = &mode;
                threads.spawn(move || {
                    let index = if mode == "growth" && concurrency == 1 { hosts - 1 } else { worker % hosts };
                    let name = names[index].clone();
                    let input = f.pages.clone();
                    let mut held = Vec::with_capacity(input.len());
                    ready.wait(); start_acquire.wait();
                    let start = Instant::now(); let cpu = crate::util::thread_cpu_ns();
                    f.store.protect_session_pages_into(&name, input, |_, guard| held.push(guard)).unwrap();
                    let acquire_cpu_ms = (crate::util::thread_cpu_ns() - cpu) as f64 / 1e6;
                    let acquire_ms = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(held.len(), count); acquired.wait(); release.wait();
                    let start = Instant::now(); let cpu = crate::util::thread_cpu_ns();
                    SessionPageProtection::release_many(held);
                    let release_cpu_ms = (crate::util::thread_cpu_ns() - cpu) as f64 / 1e6;
                    let release_ms = start.elapsed().as_secs_f64() * 1000.;
                    released.wait();
                    Sample { acquire_ms, acquire_cpu_ms, release_ms, release_cpu_ms }
                })
            }).collect::<Vec<_>>();
            // Threads, Strings and input descriptor clones precede the measured wave.
            ready.wait(); let start = Instant::now(); start_acquire.wait(); acquired.wait();
            let acquire_wave_ms = start.elapsed().as_secs_f64() * 1000.;
            for handle in [&f.handles[0], f.handles.last().unwrap()] {
                let page = handle.lock();
                assert_eq!(page.protection_count(), resident_hosts + concurrency);
            }
            let start = Instant::now(); release.wait(); released.wait();
            let release_wave_ms = start.elapsed().as_secs_f64() * 1000.;
            let samples = workers.into_iter().map(|worker| worker.join().unwrap()).collect::<Vec<_>>();
            (samples, acquire_wave_ms, release_wave_ms)
        });
        let release_wake_bytes = drain(&mut wake_read);
        if resident_hosts != 0 { assert_eq!(release_wake_bytes, 0); }
        else { assert!((1..=concurrency).contains(&release_wake_bytes)); }
        assert!(f.handles.iter().all(|page| page.lock().protection_count() == resident_hosts));
        SessionPageProtection::release_many(resident); f.assert_empty();
        let mean = |get: fn(&Sample) -> f64| samples.iter().map(get).sum::<f64>() / concurrency as f64;
        let max = |get: fn(&Sample) -> f64| samples.iter().map(get).fold(0., f64::max);
        eprintln!("HOST_HASH_RESULT round={round} acquire_ms={:.6} acquire_cpu_ms={:.6} acquire_max_ms={:.6} acquire_wave_ms={acquire_wave_ms:.6} release_ms={:.6} release_cpu_ms={:.6} release_max_ms={:.6} release_wave_ms={release_wave_ms:.6} release_wake_bytes={release_wake_bytes} acquired_guards={} final_host_keys=0 samples={samples:?}",
            mean(|s|s.acquire_ms), mean(|s|s.acquire_cpu_ms), max(|s|s.acquire_ms),
            mean(|s|s.release_ms), mean(|s|s.release_cpu_ms), max(|s|s.release_ms), count * concurrency);
        // Real content and asynchronous physical retirement are checked outside CPU windows.
        omni_native_runtime::task::block_on(f.retire());
    }
}
