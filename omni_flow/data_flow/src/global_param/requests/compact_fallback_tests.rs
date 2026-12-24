//! Actual session-source fallback: no preinstalled request groups or readers.
//! Complete allocation uses the original owned Future. The independent probe
//! calls original synchronous read helpers; it is not another allocator.
use super::*;
use crate::{
    global_param::{
        allocation_group::AllocationBranch,
        local_transport::LocalTransport,
        session_allocation::SessionAllocation,
        sessions::{
            PageRef as SessionPageRef, SessionLimits, SessionResources, SessionStore, SessionToken,
            StreamUpdate}},
    memory::{Completion, FileDurability, Location, StorageMedium},
    transport::Transport};
use std::{hint::black_box, sync::Barrier, time::Instant};

struct Fixture {
    _directory: tempfile::TempDir,
    backend: Arc<LocalTransport>,
    store: Arc<ReplicaStore>,
    refs: Arc<GlobalRequestRefs>,
    sessions: SessionStore,
    tokens: Vec<SessionToken>,
    names: Vec<String>,
    owner: OwnerToken,
    closed: Arc<AtomicBool>,
    templates: Vec<(PageIdentity, ReplicaKey, usize)>,
    ids: Arc<[u64]>,
    slots: usize,
    private_pages: usize}

struct Context {
    scope: Arc<RequestScope>,
    resources: Arc<SessionResources>}

impl Fixture {
    fn new(file: bool, width: usize, pages: usize, workers: usize, private_pages: usize) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let backend = Arc::new(LocalTransport::default());
        let slots = pages + private_pages * workers + 8;
        let templates = (0..width)
            .map(|component| {
                let bytes = 8 + component * 8;
                let key = ReplicaKey {
                    layout: format!("layout-{component}"),
                    location: Location {
                        endpoint: "local".into(),
                        epoch: 1,
                        pool: format!("component-{component}"),
                        storage: if file {
                            StorageMedium::File {
                                volume: "file".into()}
                        } else {
                            StorageMedium::Host {
                                numa: None,
                                pinned: false}
                        }}};
                if file {
                    backend
                        .register_temporary_file_location(
                            key.location.clone(),
                            directory.path(),
                            slots,
                            bytes,
                            FileDurability::Buffered,
                        )
                        .unwrap();
                } else {
                    backend
                        .register_location(key.location.clone(), slots, bytes)
                        .unwrap();
                }
                (
                    PageIdentity {
                        parameter: "fallback-resource".into(),
                        revision: "revision".into(),
                        schema: "fields".into(),
                        component: format!("component-{component}").into(),
                        page_id: 0},
                    key,
                    bytes,
                )
            })
            .collect::<Vec<_>>();
        backend
            .bind_aligned_group(
                &templates
                    .iter()
                    .map(|(_, key, _)| key.location.clone())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));let allocations = backend
            .allocate_aligned_group(
                &templates
                    .iter()
                    .map(|(_, key, bytes)| (key.location.clone(), *bytes, pages))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut rows = Vec::new();
        for (component, allocations) in allocations.into_iter().enumerate() {
            let (template, key, bytes) = &templates[component];
            for (index, allocation) in allocations.into_iter().enumerate() {
                assert!(matches!(
                    backend.write_replica(&allocation, &vec![component as u8 + 1; *bytes]),
                    Completion::Complete
                ));
                let mut identity = template.clone();
                identity.page_id = index as u64 + 1;
                rows.push((identity, key.clone(), allocation));
            }
        }
        drop(omni_native_runtime::task::block_on(store.adopt_completed(&rows, || {})).unwrap());
        let page_limit = (width * pages * 2).max(4);
        let sessions = SessionStore::new(
            1,
            SessionLimits {
                max_sessions: workers,
                max_streams: width,
                max_pages_per_session: page_limit,
                max_retained_pages: page_limit * workers,
                max_publication_pages: page_limit * workers,
                max_retained_bytes: 1024 * 1024},
            store.clone(),
        )
        .unwrap();
        let ids: Arc<[u64]> = (1..=pages as u64).collect::<Vec<_>>().into();
        let mut tokens = Vec::new();
        let mut names = Vec::new();
        for worker in 0..workers {
            let name = format!("source-session-{worker}");
            let token = sessions.open_named("fallback-resource", &name).unwrap();
            sessions
                .commit(
                    token,
                    0,
                    templates
                        .iter()
                        .enumerate()
                        .map(|(component, (template, key, _))| StreamUpdate {
                            stream: format!("stream-{component}"),
                            start: 0,
                            pages: ids
                                .iter()
                                .map(|id| {
                                    let mut identity = template.clone();
                                    identity.page_id = *id;
                                    SessionPageRef {
                                        page: identity,
                                        replica: key.clone()}
                                })
                                .collect()})
                        .collect(),
                )
                .unwrap();
            tokens.push(token);
            names.push(name);
        }
        let refs = Arc::new(
            GlobalRequestRefs::new_with_reference_limit(1, 32, 1_048_576, store.clone()).unwrap(),
        );
        let owner = OwnerToken { epoch: 1, id: 1 };
        let closed = Arc::new(AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        Self {
            _directory: directory,
            backend,
            store,
            refs,
            sessions,
            tokens,
            names,
            owner,
            closed,
            templates,
            ids,
            slots,
            private_pages}
    }

    fn context(&self, worker: usize, request: u64) -> Context {
        let scope = Arc::new(RequestScope::new(self.owner, request, self.closed.clone()));
        scope.bind_session(&self.names[worker]).unwrap();
        let resources = self
            .sessions
            .borrow_current(scope.clone(), self.tokens[worker])
            .unwrap();
        Context { scope, resources }
    }

    fn plan(&self, ids: Arc<[u64]>, compact: bool) -> AllocationGroup {
        AllocationGroup {
            aligned: true,
            persistent_workspace: false,
            reuse: None,
            branches: self
                .templates
                .iter()
                .enumerate()
                .map(|(branch, (template, key, bytes))| {
                    let plan = if compact {
                        AllocationPlan::from_shared_ids(
                            template,
                            key.clone(),
                            key.clone(),
                            *bytes,
                            ids.clone(),
                            [],
                            self.private_pages,
                        )
                        .unwrap()
                    } else {
                        let plan = AllocationPlan {
                            target: key.clone(),
                            page_bytes: *bytes,
                            read_pages: ids
                                .iter()
                                .map(|id| {
                                    let mut page = template.clone();
                                    page.page_id = *id;
                                    page
                                })
                                .collect(),
                            cow_sources: vec![],
                            scratch_pages: self.private_pages, cow_copy_bytes: Vec::new()
                        };
                        plan.count().unwrap();
                        plan
                    };
                    AllocationBranch {
                        branch: branch as u64,
                        plan}
                })
                .collect()}
    }

    fn assert_no_request_sources(&self, context: &Context) {
        let owner = self.refs.owner(self.owner).unwrap();
        let owner = owner.lock();
        assert!(
            !owner.requests.contains_key(&context.scope.request()),
            "each measured call starts with no request readers, groups or allocation replay"
        );
    }

    fn release(&self, context: Context) {
        context.scope.cancel();
        self.refs
            .release_request(self.owner, context.scope.request())
            .unwrap();
        drop(context);
    }

    fn check_released(&self) {
        assert_eq!(self.refs.held_references(), 0);
        assert_eq!(self.refs.private_reserved_pages(), 0);
        assert_eq!(self.refs.private_quarantined_pages(), 0);
        assert_eq!(
            self.sessions.retained_pages(),
            self.templates.len() * self.ids.len() * self.tokens.len()
        );
        assert!(self
            .refs
            .owner(self.owner)
            .unwrap()
            .lock()
            .requests
            .is_empty());
        for (_, key, _) in &self.templates {
            assert_eq!(
                self.backend.pool_usage(&key.location).unwrap().available,
                self.slots - self.ids.len()
            );
        }
    }

    fn finish(self) {
        self.check_released();
        for token in &self.tokens {
            self.sessions.close(*token, 1).unwrap();
        }
        assert_eq!(self.sessions.retained_pages(), 0);
        assert_eq!(self.sessions.operation_views(), 0);
        self.refs.close_owner(self.owner).unwrap();
    }
}

// Verify the actually returned reader, not an assumed source hit based on IDs.
// Exact Arc equality proves this fixture reused the original session lease.
fn check_reader(f: &Fixture, context: &Context, lease: &Arc<ReplicaLease>) {
    let address = f
        .store
        .address_from_source(lease.identity(), lease.replica_key(), lease)
        .unwrap();
    assert!(Arc::ptr_eq(
        lease,
        context
            .resources
            .sources()
            .get(&address)
            .expect("exact session source")
    ));
}

#[test]
fn session_sources_fallback_keeps_exact_leases_quotas_order_and_cancel_retention() {
    for file in [false, true] {
        let f = Fixture::new(file, 2, 3, 1, 4);
        for (index, compact) in [false, true].into_iter().enumerate() {
            let context = f.context(0, index as u64 + 1);
            f.assert_no_request_sources(&context);
            let ids: Arc<[u64]> = vec![2, 1, 2].into();
            let selection = SessionAllocation::select(
                context.resources.clone(),
                1,
                |_| Ok(f.plan(ids.clone(), compact)),
                |_, _| Ok(()),
            )
            .unwrap();
            let batch = omni_native_runtime::task::block_on(
                f.refs.prepare_allocation_group_from_resources(
                    &context.scope,
                    1,
                    selection.submission,
                ),
            )
            .unwrap();
            for (component, (_, branch)) in batch.branches().unwrap().iter().enumerate() {
                let reads = branch.read_leases().unwrap();
                assert_eq!(
                    reads
                        .iter()
                        .map(|row| row.lease.identity().page_id)
                        .collect::<Vec<_>>(),
                    [2, 1, 2]
                );
                assert!(Arc::ptr_eq(&reads[0].lease, &reads[2].lease));
                for row in reads {
                    check_reader(&f, &context, &row.lease);
                    assert_eq!(
                        row.lease.read().unwrap(),
                        vec![component as u8 + 1; 8 + component * 8]
                    );
                }
                assert_eq!(branch.allocations().unwrap().len(), 4);
            }
            assert_eq!(f.refs.held_references(), 4);
            assert_eq!(f.refs.private_reserved_pages(), 8);
            let owner = f.refs.owner(f.owner).unwrap();
            let owner = owner.lock();
            assert!(owner.requests[&context.scope.request()]
                .read_groups
                .is_empty());
            drop(owner);
            let mut identity = f.templates[0].0.clone();
            identity.page_id = 2;
            assert!(omni_native_runtime::task::block_on(
                f.store.evict(&identity, &f.templates[0].1)
            )
            .is_err());
            context.scope.cancel();
            f.refs
                .release_request(f.owner, context.scope.request())
                .unwrap();
            assert!(batch.branches().is_err());
            assert_eq!(
                f.refs.held_references(),
                4,
                "escaped allocation still owns original reference charges"
            );
            assert_eq!(
                f.refs.private_reserved_pages(),
                8,
                "owner cancellation is not a physical release fence"
            );
            drop(batch);
            drop(context);
            f.check_released();
        }
        let context = f.context(0, 3);
        let selection = SessionAllocation::select(
            context.resources.clone(),
            1,
            |_| Ok(f.plan(f.ids.clone(), true)),
            |_, _| Ok(()),
        )
        .unwrap();
        context.scope.cancel();
        assert!(matches!(
            omni_native_runtime::task::block_on(f.refs.prepare_allocation_group_from_resources(
                &context.scope,
                1,
                selection.submission
            )),
            Err(DataFlowError::Cancelled)
        ));
        f.release(context);
        f.finish();
    }
}

fn process_cpu_ns() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0};
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) },
        0
    );
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

fn elapsed(at: Instant, cpu: u64) -> serde_json::Value {
    serde_json::json!({"wall_ns":at.elapsed().as_nanos(),"thread_cpu_ns":crate::util::thread_cpu_ns()-cpu})
}

// Original actual helper boundaries, measured independently from the complete
// async allocation. This intentionally performs no private-write reservation.
fn probe(
    f: &Fixture,
    context: &Context,
    compact: bool,
) -> (
    Vec<Arc<RequestReplicaLease>>,
    ReadInstall,
    serde_json::Value,
) {
    let plan = f.plan(f.ids.clone(), compact);
    let owner = f.refs.owner(f.owner).unwrap();
    let at = Instant::now();
    let cpu = crate::util::thread_cpu_ns();
    let items = (!compact).then(|| {
        plan.branches
            .iter()
            .flat_map(|b| {
                b.plan
                    .read_pages
                    .as_slice()
                    .iter()
                    .map(|p| (p, &b.plan.target))
            })
            .collect::<Vec<_>>()
    });
    let map = elapsed(at, cpu);
    let at = Instant::now();
    let cpu = crate::util::thread_cpu_ns();
    let projected = if compact {
        f.refs
            .project_group_plan_read_refs(&owner, &context.scope, &plan)
    } else {
        f.refs.project_group_read_refs(
            &owner,
            &context.scope,
            items.as_ref().unwrap().iter().copied(),
        )
    }
    .unwrap();
    assert!(projected.is_none());
    let projection = elapsed(at, cpu);
    let at = Instant::now();
    let cpu = crate::util::thread_cpu_ns();
    let mut fallback = Vec::with_capacity(plan.read_count());
    if let Some(items) = &items {
        fallback.extend(
            items
                .iter()
                .map(|(page, key)| ((*page).clone(), (*key).clone())),
        );
    } else {
        plan.visit_reads::<std::convert::Infallible>(|page, key| {
            fallback.push((page.clone(), key.clone()));
            Ok(())
        })
        .unwrap();
    }
    let owned_rows = elapsed(at, cpu);
    let at = Instant::now();
    let cpu = crate::util::thread_cpu_ns();
    let prepared = f
        .refs
        .prepare_reads_from(
            &owner,
            &context.scope,
            &fallback,
            None,
            Some(context.resources.sources()),
        )
        .unwrap();
    let prepare = elapsed(at, cpu);
    let unique = prepared.entries.len();
    let at = Instant::now();
    let cpu = crate::util::thread_cpu_ns();
    let mut install = prepared.into_install();
    let into_install = elapsed(at, cpu);
    let fresh = install.fresh.len();
    assert_eq!(fresh, unique);
    let at = Instant::now();
    let cpu = crate::util::thread_cpu_ns();
    let mut guard = owner.lock();
    let lock_wait = elapsed(at, cpu);
    let at = Instant::now();
    let cpu = crate::util::thread_cpu_ns();
    GlobalRequestRefs::active(&guard, &context.scope).unwrap();
    let reads = f
        .refs
        .install_reads(&mut guard, &context.scope, &mut install)
        .unwrap();
    let locked_install = elapsed(at, cpu);
    drop(guard);
    (
        reads,
        install,
        serde_json::json!({"map":map,"projection":projection,"owned_rows":owned_rows,"prepare_reads_from":prepare,
        "into_install":into_install,"owner_lock_wait":lock_wait,"locked_reader_install":locked_install,
        "rows":fallback.len(),"unique":unique,"fresh_request_readers":fresh,"preexisting_request_groups":0,"preexisting_request_readers":0}),
    )
}

#[test]
#[ignore = "real SessionResources-source fallback full allocation and synchronous probe; exclusive local token required"]
fn session_sources_fallback_local_cost() {
    let concurrency = std::env::var("OMNI_ALLOCATION_FALLBACK_CONCURRENCY")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()
        .unwrap();
    assert!([1, 8].contains(&concurrency));
    for file in [false, true] {
        for (width, pages) in [(1, 16), (1, 960), (27, 960)] {
            let f = Fixture::new(file, width, pages, concurrency, 68);
            for track in ["full", "read_probe"] {
                for round in 0..7 {
                    for (order, compact) in (if round % 2 == 0 {
                        [false, true]
                    } else {
                        [true, false]
                    })
                    .into_iter()
                    .enumerate()
                    {
                        let barrier = Barrier::new(concurrency + 1);
                        let mut process = serde_json::Value::Null;
                        let samples = std::thread::scope(|threads| {
                            let handles = (0..concurrency)
                                .map(|worker| {
                                    let f = &f;
                                    let barrier = &barrier;
                                    threads.spawn(move || {
                                        let request =
                                            (round * 2 + order + 1) as u64 * 1024 + worker as u64;
                                        // A failing setup or measured helper must still cross all
                                        // cohort barriers. Resume the original panic afterwards so
                                        // a fixture error fails libtest instead of hanging its owner.
                                        let context = std::panic::catch_unwind(
                                            std::panic::AssertUnwindSafe(|| {
                                                let context = f.context(worker, request);
                                                f.assert_no_request_sources(&context);
                                                context
                                            }),
                                        );
                                        barrier.wait();
                                        barrier.wait();
                                        let measured = context.as_ref().ok().map(|context| {
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let mut batch = None;
                                let mut probe_reads = None;
                                let mut redundant = None;
                                let sample = if track == "full" {
                                    let at = Instant::now();
                                    let cpu = crate::util::thread_cpu_ns();
                                    let selected = SessionAllocation::select(
                                        context.resources.clone(), 1,
                                        |_| Ok(f.plan(f.ids.clone(), compact)), |_, _| Ok(())
                                    ).unwrap();
                                    let select = elapsed(at, cpu);
                                    let at = Instant::now();
                                    let cpu = crate::util::thread_cpu_ns();
                                    batch = Some(black_box(omni_native_runtime::task::block_on(
                                        f.refs.prepare_allocation_group_from_resources(
                                            &context.scope, 1, selected.submission
                                        )
                                    ).unwrap()));
                                    serde_json::json!({"request": request, "select": select,
                                        "owned_future": elapsed(at, cpu),
                                        "caller_cpu_is_not_owned_worker_cpu": true})
                                } else {
                                    let (reads, install, mut timing) = probe(f, context, compact);
                                    timing["request"] = request.into();
                                    probe_reads = Some(reads);
                                    redundant = Some(install);
                                    timing
                                };
                                (batch, probe_reads, redundant, sample)
                            }))
                        });
                                        barrier.wait();
                                        barrier.wait();
                                        let context = context.unwrap_or_else(|failure| {
                                            std::panic::resume_unwind(failure)
                                        });
                                        let (batch, probe_reads, redundant, mut sample) =
                                            match measured.unwrap() {
                                                Ok(result) => result,
                                                Err(failure) => {
                                                    f.release(context);
                                                    std::panic::resume_unwind(failure)
                                                }
                                            };
                                        // All measured workers stopped before readback and
                                        // cancellation/teardown contend with their metadata.
                                        let mut checked_rows = 0;
                                        if let Some(batch) = &batch {
                                            let owner = f.refs.owner(f.owner).unwrap();
                                            let owner = owner.lock();
                                            let request = &owner.requests[&context.scope.request()];
                                            assert!(request.read_groups.is_empty());
                                            assert_eq!(request.pages.len(), width * pages);
                                            drop(owner);
                                            for (_, branch) in batch.branches().unwrap() {
                                                assert_eq!(branch.allocations().unwrap().len(), 68);
                                                for reader in branch.read_leases().unwrap() {
                                                    check_reader(f, &context, &reader.lease);
                                                    checked_rows += 1;
                                                }
                                            }
                                        }
                                        if let Some(reads) = &probe_reads {
                                            for reader in reads {
                                                check_reader(f, &context, &reader.lease);
                                                checked_rows += 1;
                                            }
                                        }
                                        assert_eq!(checked_rows, width * pages);
                                        sample["exact_source_rows_checked"] = checked_rows.into();
                                        drop((batch, probe_reads, redundant));
                                        f.release(context);
                                        sample
                                    })
                                })
                                .collect::<Vec<_>>();
                            barrier.wait();
                            let at = Instant::now();
                            let cpu = process_cpu_ns();
                            barrier.wait();
                            barrier.wait();
                            process = serde_json::json!({"wall_ns":at.elapsed().as_nanos(),"process_cpu_ns":process_cpu_ns()-cpu});
                            barrier.wait();
                            handles
                                .into_iter()
                                .map(|handle| handle.join().unwrap())
                                .collect::<Vec<_>>()
                        });
                        f.check_released();
                        // Every exact source existed in SessionResources and all returned
                        // reader Arcs were checked against that physical source. This is
                        // evidence of lease reuse, not a count inferred from page IDs.
                        eprintln!(
                            "[compact.fallback.bench] {}",
                            serde_json::json!({"file":file,"width":width,"pages":pages,"private_pages_per_component":68,
                "concurrency":concurrency,"track":track,"round":round,"compact":compact,"process":process,"samples":samples,
                "exact_source_rows_checked":width*pages*concurrency,"same_original_lease_arcs":true,"request_groups_preinstalled":false,
                "limits":"full caller thread CPU excludes owned worker; process CPU includes original runtime/helpers; read_probe omits private writes and full result commit"})
                        );
                    }
                }
            }
            f.finish();
        }
    }
}
