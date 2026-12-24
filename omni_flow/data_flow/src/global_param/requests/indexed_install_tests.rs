//! Indexed projection keeps the original physical and logical reader ledger.
use super::*;
use crate::{
    global_param::local_transport::LocalTransport,
    memory::{FileDurability, Location, StorageMedium}};

struct Fixture {
    _directory: tempfile::TempDir,
    refs: GlobalRequestRefs,
    store: Arc<ReplicaStore>,
    keys: Vec<ReplicaKey>,
    owner: OwnerToken,
    closed: Arc<AtomicBool>}
impl Fixture {
    fn new(file: bool, limit: usize) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let backend = Arc::new(LocalTransport::default());
        let keys = (0..2)
            .map(|target| ReplicaKey {
                layout: "layout".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: format!("pool-{target}"),
                    storage: if file {
                        StorageMedium::File {
                            volume: "file".into()}
                    } else {
                        StorageMedium::Host {
                            numa: None,
                            pinned: false}
                    }}})
            .collect::<Vec<_>>();
        for key in &keys {
            if file {
                backend
                    .register_temporary_file_location(
                        key.location.clone(),
                        directory.path(),
                        8,
                        8,
                        FileDurability::Buffered,
                    )
                    .unwrap();
            } else {
                backend
                    .register_location(key.location.clone(), 8, 8)
                    .unwrap();
            }
        }
        let store = Arc::new(ReplicaStore::new(backend));for id in 1..=3 {
            let page = Self::page(id);
            // A logical page has one producer initialization. Further exact
            // target replicas must complete the real copy/Ready transition.
            drop(
                omni_native_runtime::task::block_on(store.initialize(
                    &page,
                    &keys[0],
                    &[id as u8; 8],
                ))
                .unwrap(),
            );
            drop(
                omni_native_runtime::task::block_on(store.copy(&page, &keys[0], &keys[1]))
                    .unwrap(),
            );
        }
        let refs = GlobalRequestRefs::new_with_reference_limit(1, 8, limit, store.clone()).unwrap();
        let owner = OwnerToken { epoch: 1, id: 1 };
        let closed = Arc::new(AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        Self {
            _directory: directory,
            refs,
            store,
            keys,
            owner,
            closed}
    }
    fn page(id: u64) -> PageIdentity {
        PageIdentity {
            parameter: "indexed-resource".into(),
            revision: "revision".into(),
            schema: "schema".into(),
            component: "component".into(),
            page_id: id}
    }
    fn item(&self, id: u64, target: usize) -> PageRef {
        (Self::page(id), self.keys[target].clone())
    }
    fn scope(&self, request: u64) -> Arc<RequestScope> {
        Arc::new(RequestScope::new(self.owner, request, self.closed.clone()))
    }
    fn readers(&self, id: u64, target: usize) -> u32 {
        let key = &self.keys[target];
        self.store
            .snapshot(&Self::page(id))
            .unwrap()
            .into_iter()
            .find(|row| &row.key == key)
            .unwrap()
            .readers
    }
    fn release(&self, scope: &RequestScope) {
        scope.cancel();
        self.refs
            .release_request(self.owner, scope.request())
            .unwrap();
    }
    fn finish(self) {
        assert_eq!(self.refs.held_references(), 0);
        for id in 1..=3 {
            for target in 0..2 {
                assert_eq!(self.readers(id, target), 0);
            }
        }
        self.refs.close_owner(self.owner).unwrap();
    }
}

#[test]
fn mixed_held_fresh_duplicates_and_distinct_targets_preserve_reader_order_and_charges() {
    for file in [false, true] {
        let f = Fixture::new(file, 8);
        let scope = f.scope(1);
        let prior = f.refs.acquire_batch(&scope, &[f.item(1, 0)]).unwrap();
        let items = [
            f.item(2, 0),
            f.item(1, 0),
            f.item(2, 0),
            f.item(1, 1),
            f.item(1, 0),
        ];
        let owner = f.refs.owner(f.owner).unwrap();
        let prepared = f
            .refs
            .prepare_reads(&owner, &scope, &items, Some(8))
            .unwrap();
        // Generic/COW callers keep exact full-key lookup, including target.
        assert!(Arc::ptr_eq(
            prepared.get(&f.item(1, 0)).unwrap(),
            &prior[0].lease
        ));
        assert!(!Arc::ptr_eq(
            prepared.get(&f.item(1, 1)).unwrap(),
            &prior[0].lease
        ));
        for (index, item) in items.iter().enumerate() {
            let by_order = prepared.reader_at(index).unwrap();
            assert!(Arc::ptr_eq(by_order, prepared.get(item).unwrap()));
            f.store.check_source_matches(&item.0, &item.1, by_order).unwrap();
        }
        assert!(prepared.reader_at(items.len()).is_none());
        assert!(prepared.reader_at(usize::MAX).is_none());
        let mut prepared = prepared.into_install();
        let mut guard = owner.lock();
        GlobalRequestRefs::active(&guard, &scope).unwrap();
        let readers = f
            .refs
            .install_reads(&mut guard, &scope, &mut prepared)
            .unwrap();
        drop(guard);
        drop(prepared);
        assert_eq!(readers.len(), items.len());
        for (reader, (page, target)) in readers.iter().zip(&items) {
            f.store
                .check_source_matches(page, target, &reader.lease)
                .unwrap();
            assert_eq!(reader.lease.replica_key(), target);
            assert_eq!(reader.read().unwrap(), vec![page.page_id as u8; 8]);
        }
        assert!(Arc::ptr_eq(&readers[0], &readers[2]));
        assert!(Arc::ptr_eq(&readers[1], &readers[4]));
        assert!(Arc::ptr_eq(&readers[1], &prior[0]));
        assert!(!Arc::ptr_eq(&readers[1], &readers[3]));
        assert_eq!(f.refs.held_references(), 3);
        f.release(&scope);
        assert_eq!(
            f.refs.held_references(),
            3,
            "escaped readers retain original charges"
        );
        assert!(
            omni_native_runtime::task::block_on(f.store.evict(&items[0].0, &items[0].1)).is_err()
        );
        drop(readers);
        assert_eq!(f.refs.held_references(), 1);
        drop(prior);
        f.finish();
    }
}

#[test]
fn concurrent_winner_and_inventory_only_adapter_hold_losers_and_reused_readers_until_unlock() {
    for file in [false, true] {
        let f = Fixture::new(file, 8);
        let scope = f.scope(1);
        let items = [f.item(1, 0), f.item(1, 0)];
        let owner = f.refs.owner(f.owner).unwrap();
        let mut first = f
            .refs
            .prepare_reads(&owner, &scope, &items, None)
            .unwrap()
            .into_install();
        let mut second = f
            .refs
            .prepare_reads(&owner, &scope, &items, None)
            .unwrap()
            .into_install();
        assert_eq!(f.readers(1, 0), 2);
        let mut guard = owner.lock();
        GlobalRequestRefs::active(&guard, &scope).unwrap();
        let a = f
            .refs
            .install_reads(&mut guard, &scope, &mut first)
            .unwrap();
        let b = f
            .refs
            .install_reads(&mut guard, &scope, &mut second)
            .unwrap();
        assert!(Arc::ptr_eq(&a[0], &b[0]));
        assert!(Arc::ptr_eq(&b[0], &b[1]));
        assert_eq!(f.refs.held_references(), 1);
        assert_eq!(
            f.readers(1, 0),
            2,
            "losing physical preparation is still owned while owner is locked"
        );
        drop(guard);
        drop(first);
        drop(second);
        assert_eq!(f.readers(1, 0), 1);
        let source = Arc::new(f.store.acquire(&f.item(2, 0).0, &f.keys[0]).unwrap());
        let address = f
            .store
            .address_from_source(&f.item(2, 0).0, &f.keys[0], &source)
            .unwrap();
        let mut prefix = ReadInstall::inventory_only(vec![(address, source)], vec![a[0].clone()]);
        let mut guard = owner.lock();
        GlobalRequestRefs::active(&guard, &scope).unwrap();
        assert!(f
            .refs
            .install_reads(&mut guard, &scope, &mut prefix)
            .unwrap()
            .is_empty());
        drop(guard);
        assert_eq!(f.refs.held_references(), 2);
        f.release(&scope);
        drop(a);
        drop(b);
        assert_eq!(
            f.refs.held_references(),
            1,
            "empty-order adapter retains original reused reader across cancellation"
        );
        assert_eq!(f.readers(1, 0), 1);
        assert_eq!(f.readers(2, 0), 0);
        drop(prefix);
        f.finish();
    }
}

#[test]
fn quota_rejection_preserves_preparation_for_retry_and_cancellation_rejects_before_install() {
    for file in [false, true] {
        let f = Fixture::new(file, 2);
        let first = f.scope(1);
        let second = f.scope(2);
        drop(
            f.refs
                .acquire_batch(&first, &[f.item(1, 0), f.item(2, 0)])
                .unwrap(),
        );
        let items = [f.item(3, 0), f.item(3, 0)];
        let owner = f.refs.owner(f.owner).unwrap();
        let mut prepared = f
            .refs
            .prepare_reads(&owner, &second, &items, None)
            .unwrap()
            .into_install();
        let mut guard = owner.lock();
        GlobalRequestRefs::active(&guard, &second).unwrap();
        assert!(matches!(
            f.refs.install_reads(&mut guard, &second, &mut prepared),
            Err(DataFlowError::DeviceCapacity(_))
        ));
        assert!(!guard.requests.contains_key(&second.request()));
        drop(guard);
        assert_eq!(f.readers(3, 0), 1);
        assert_eq!(f.refs.held_references(), 2);
        f.release(&first);
        let mut guard = owner.lock();
        GlobalRequestRefs::active(&guard, &second).unwrap();
        let result = f
            .refs
            .install_reads(&mut guard, &second, &mut prepared)
            .unwrap();
        drop(guard);
        drop(prepared);
        assert!(Arc::ptr_eq(&result[0], &result[1]));
        assert_eq!(f.refs.held_references(), 1);
        let extra = [f.item(1, 1)];
        let prepared = f
            .refs
            .prepare_reads(&owner, &second, &extra, None)
            .unwrap()
            .into_install();
        f.release(&second);
        let guard = owner.lock();
        assert!(matches!(
            GlobalRequestRefs::active(&guard, &second),
            Err(DataFlowError::Cancelled)
        ));
        drop(guard);
        assert_eq!(
            f.readers(1, 1),
            1,
            "uncommitted real preparation still owns its pin"
        );
        drop(prepared);
        drop(result);
        f.finish();
    }
}

#[test]
fn empty_preparation_installs_no_readers_or_charges() {
    for file in [false, true] {
        let f = Fixture::new(file, 1);
        let scope = f.scope(1);
        let items = [];
        let owner = f.refs.owner(f.owner).unwrap();
        let prepared = f.refs.prepare_reads(&owner, &scope, &items, Some(8)).unwrap();
        assert!(prepared.reader_at(0).is_none());
        assert!(prepared.get(&f.item(1, 0)).is_none());
        let mut prepared = prepared.into_install();
        let mut guard = owner.lock();
        GlobalRequestRefs::active(&guard, &scope).unwrap();
        assert!(f.refs.install_reads(&mut guard, &scope, &mut prepared).unwrap().is_empty());
        drop(guard);
        drop(prepared);
        assert_eq!(f.refs.held_references(), 0);
        f.release(&scope);
        f.finish();
    }
}

#[test]
fn size_rejection_drops_only_uncommitted_pins_and_preserves_existing_inventory() {
    for file in [false, true] {
        let f = Fixture::new(file, 2);
        let scope = f.scope(1);
        let prior = f.refs.acquire_batch(&scope, &[f.item(1, 0)]).unwrap();
        let owner = f.refs.owner(f.owner).unwrap();
        let items = [f.item(2, 0), f.item(1, 0), f.item(2, 0)];
        assert!(matches!(f.refs.prepare_reads(&owner, &scope, &items, Some(9)),
            Err(DataFlowError::Invalid(_))));
        assert_eq!(f.readers(2, 0), 0, "failed preparation must release its new physical pin");
        // The native-read caller must reject unsupported backing before
        // installation, also after borrowing an already held reader.
        assert!(f.refs.prepare_device_read(&scope, &[f.item(1, 0), f.item(2, 0)]).is_err());
        assert_eq!(f.readers(2, 0), 0);
        assert_eq!(f.readers(1, 0), 1);
        assert_eq!(f.refs.held_references(), 1);
        let current = f.refs.borrow_batch(&scope, &[f.item(1, 0)]).unwrap();
        assert!(Arc::ptr_eq(&current[0], &prior[0]));
        drop(current);
        f.release(&scope);
        assert_eq!(prior[0].read().unwrap(), vec![1; 8]);
        drop(prior);
        f.finish();
    }
}

#[test]
fn checked_projection_index_rejects_overflow() {
    assert_eq!(checked_read_ordinal(0).unwrap(), 0);
    let max = usize::try_from(u32::MAX).unwrap();
    assert_eq!(checked_read_ordinal(max).unwrap(), u32::MAX);
    if let Some(overflow) = max.checked_add(1) {
        assert!(matches!(
            checked_read_ordinal(overflow),
            Err(DataFlowError::Exhausted(_))
        ));
    }
}

#[test]
fn repeated_common_prefix_routes_install_unique_charges_and_release_them() {
    for file in [false, true] {
        let f = Fixture::new(file, 2);
        let scope = f.scope(1);
        let rows = vec![f.item(1, 0), f.item(2, 0)];
        let routes = [rows.clone(), rows];
        assert_eq!(f.refs.acquire_common_prefix(&scope, &routes).unwrap(), 2);
        assert_eq!(f.refs.held_references(), 2);
        assert_eq!(f.readers(1, 0), 1);
        assert_eq!(f.readers(2, 0), 1);
        assert_eq!(f.refs.acquire_common_prefix(&scope, &routes).unwrap(), 2);
        assert_eq!(f.refs.held_references(), 2);
        f.release(&scope);
        f.finish();
    }
}

// BEGIN SHARED BASELINE BENCHMARK
mod cost {
    //! Actual session-source fallback: no preinstalled request groups or readers.
    //! Complete allocation uses the original owned Future. The independent probe
    //! calls original synchronous read helpers; it is not another allocator.
    use super::*;
    use crate::{
        global_param::{
            allocation_group::{AllocationBranch, AllocationGroup},
            local_transport::LocalTransport,
            replicas::AllocationPlan,
            session_allocation::SessionAllocation,
            sessions::{
                PageRef as SessionPageRef, SessionLimits, SessionResources, SessionStore,
                SessionToken, StreamUpdate}},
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
        fn new(
            file: bool,
            width: usize,
            pages: usize,
            workers: usize,
            private_pages: usize,
        ) -> Self {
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
            let store = Arc::new(ReplicaStore::new(backend.clone()));// An empty read set owns no physical pages. Keep the real empty
            // prepare/install/release pipeline below without issuing an
            // invalid zero-slot allocation or empty adoption transaction.
            let allocations = if pages == 0 {
                Vec::new()
            } else {
                backend
                    .allocate_aligned_group(
                        &templates
                            .iter()
                            .map(|(_, key, bytes)| (key.location.clone(), *bytes, pages))
                            .collect::<Vec<_>>(),
                    )
                    .unwrap()
            };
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
            if !rows.is_empty() {
                drop(omni_native_runtime::task::block_on(store.adopt_completed(&rows, || {})).unwrap());
            }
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
                GlobalRequestRefs::new_with_reference_limit(1, 32, 1_048_576, store.clone())
                    .unwrap(),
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

        fn plan(&self, ids: Arc<[u64]>) -> AllocationGroup {
            AllocationGroup {
                aligned: true,
                persistent_workspace: false,
                reuse: None,
                branches: self
                    .templates
                    .iter()
                    .enumerate()
                    .map(|(branch, (template, key, bytes))| {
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
    fn check_reader(
        f: &Fixture,
        context: &Context,
        page: &PageIdentity,
        target: &ReplicaKey,
        lease: &Arc<ReplicaLease>,
    ) {
        let address = f.store.address_from_source(page, target, lease).unwrap();
        assert!(Arc::ptr_eq(
            lease,
            context
                .resources
                .sources()
                .get(&address)
                .expect("exact session source")
        ));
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
    fn memory() -> serde_json::Value {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let mut output = serde_json::Map::new();
        for line in status.lines() {
            if let Some((name, value)) = line.split_once(':') {
                if ["VmRSS", "VmHWM", "VmSize"].contains(&name) {
                    output.insert(
                        format!("{name}_kib"),
                        value
                            .split_whitespace()
                            .next()
                            .unwrap()
                            .parse::<u64>()
                            .unwrap()
                            .into(),
                    );
                }
            }
        }
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        assert_eq!(
            unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
            0
        );
        output.insert(
            "getrusage_maxrss_kib".into(),
            unsafe { usage.assume_init() }.ru_maxrss.into(),
        );
        output.into()
    }
    fn setting(name: &str, default: usize) -> usize {
        std::env::var(name)
            .map(|v| v.parse().unwrap())
            .unwrap_or(default)
    }
    #[test]
    #[ignore = "same real source fixture across independent before/candidate binaries; exclusive token required"]
    fn complete_prepare_install_drop_local_cost() {
        let workers = setting("OMNI_INDEXED_WORKERS", 1);
        let width = setting("OMNI_INDEXED_FIELDS", 27);
        let pages = setting("OMNI_INDEXED_PAGES", 960);
        let file = setting("OMNI_INDEXED_FILE", 0) == 1;
        let memory_only = setting("OMNI_INDEXED_MEMORY", 0) == 1;
        let mode = std::env::var("OMNI_INDEXED_MODE").unwrap_or_else(|_| "fresh".into());
        assert!([1, 8].contains(&workers));
        assert!(["fresh", "partial", "held", "group", "prefix"].contains(&mode.as_str()));
        let f = Fixture::new(file, width, pages, workers, 68);
        let setup_memory = memory();
        let barrier = Barrier::new(workers + 1);
        let mut cohort = serde_json::Value::Null;
        let samples = std::thread::scope(|threads| {
            let handles=(0..workers).map(|worker| {
            let f=&f;let barrier=&barrier;let mode=&mode;
            threads.spawn(move|| {
                let setup=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let context=f.context(worker,worker as u64+1);
                    f.assert_no_request_sources(&context);
                    let plan=f.plan(f.ids.clone());
                    let groups=plan.branches.iter().map(|b|b.plan.read_pages.as_slice().iter()
                        .map(|page|(page.clone(),b.plan.target.clone())).collect::<Vec<_>>()).collect::<Vec<_>>();
                    let prefix=if mode=="group" {
                        let prefix=f.refs.prepare_aligned_prefix(&context.scope,&groups).unwrap().expect("declared aligned group fixture");
                        f.refs.install_aligned_prefix(&context.scope,&prefix).unwrap();Some(prefix)
                    } else {None};
                    if mode=="partial" || mode=="held" {
                        let items=groups.iter().flatten().enumerate().filter(|(i,_)|mode=="held" || i%2==0)
                            .map(|(_,row)|row.clone()).collect::<Vec<_>>();
                        for chunk in items.chunks(256) {drop(f.refs.acquire_batch(&context.scope,chunk).unwrap());}
                    }
                    let sources=if mode=="prefix" {groups.iter().flatten().map(|item|
                        (item.clone(),context.resources.source(item).expect("prefix exact source").clone())).collect::<HashMap<_,_>>()}
                        else {HashMap::new()};
                    (context,plan,groups,prefix,sources)
                }));
                barrier.wait();barrier.wait();
                let measured=setup.as_ref().ok().map(|(context,plan,groups,_,sources)|
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let total=Instant::now();let total_cpu=crate::util::thread_cpu_ns();
                        let mut timings=serde_json::Map::new();let mut snapshots=serde_json::Map::new();
                        if memory_only {snapshots.insert("before".into(),memory());}
                        let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                        let items=plan.branches.iter().flat_map(|b|b.plan.read_pages.as_slice().iter()
                            .map(|page|(page.clone(),b.plan.target.clone()))).collect::<Vec<_>>();
                        timings.insert("owned_rows".into(),elapsed(at,cpu));
                        let owner=f.refs.owner(f.owner).unwrap();
                        let mut direct=None;let mut grouped=None;
                        if mode=="group" {
                            let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            grouped=Some(f.refs.project_group_read_refs(&owner,&context.scope,items.iter().map(|(p,k)|(p,k))).unwrap().unwrap());
                            timings.insert("group_projection".into(),elapsed(at,cpu));
                        } else if mode=="prefix" {
                            let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            assert_eq!(f.refs.acquire_common_prefix_with_sources(&context.scope,groups,sources).unwrap(),pages);
                            timings.insert("common_prefix".into(),elapsed(at,cpu));
                        } else {
                            let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            let prepared=f.refs.prepare_reads_from(&owner,&context.scope,&items,None,Some(context.resources.sources())).unwrap();
                            timings.insert("prepare_reads_from".into(),elapsed(at,cpu));
                            assert_eq!(prepared.entries.len(),width*pages);
                            if memory_only {snapshots.insert("prepared".into(),memory());}
                            let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            let mut prepared=prepared.into_install();
                            timings.insert("into_install".into(),elapsed(at,cpu));
                            if memory_only {snapshots.insert("install_ready".into(),memory());}
                            let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            let mut guard=owner.lock();timings.insert("owner_wait".into(),elapsed(at,cpu));
                            let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            GlobalRequestRefs::active(&guard,&context.scope).unwrap();
                            direct=Some(f.refs.install_reads(&mut guard,&context.scope,&mut prepared).unwrap());
                            timings.insert("locked_install".into(),elapsed(at,cpu));
                            drop(guard);
                            if memory_only {snapshots.insert("installed_after_unlock".into(),memory());}
                            let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            drop(prepared);timings.insert("drop_prepared".into(),elapsed(at,cpu));
                            if memory_only {snapshots.insert("dropped_prepared".into(),memory());}
                        }
                        timings.insert("pipeline".into(),elapsed(total,total_cpu));
                        if memory_only {snapshots.insert("pipeline_done".into(),memory());}
                        (items,direct,grouped,timings,snapshots)
                    })));
                barrier.wait();barrier.wait();
                let (context,_plan,groups,prefix,_sources)=setup.unwrap_or_else(|p|std::panic::resume_unwind(p));
                let (items,mut direct,grouped,mut timings,mut snapshots)=match measured.unwrap() {
                    Ok(value)=>value,Err(p)=> {drop(prefix);f.release(context);std::panic::resume_unwind(p)}
                };
                if mode=="prefix" {
                    let mut reads=Vec::new();for rows in groups.iter().flatten().cloned().collect::<Vec<_>>().chunks(256) {
                        reads.extend(f.refs.borrow_batch(&context.scope,rows).unwrap());
                    }direct=Some(reads);
                }
                let mut checked=0;
                if let Some(rows)=&direct {
                    assert_eq!(rows.len(),items.len());
                    for (row,(page,target)) in rows.iter().zip(&items) {
                        f.store.check_source_matches(page,target,&row.lease).unwrap();assert_eq!(row.lease.replica_key(),target);
                        check_reader(f,&context,page,target,&row.lease);checked+=1;
                    }
                }
                if let Some(rows)=&grouped {
                    assert_eq!(rows.len(),items.len());
                    for (row,(page,target)) in rows.iter().zip(&items) {
                        f.store.check_source_matches(page,target,row.lease()).unwrap();checked+=1;
                    }
                }
                assert_eq!(checked,width*pages);
                let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                f.release(context);timings.insert("cancel_release_request".into(),elapsed(at,cpu));
                let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                drop((direct,grouped,prefix));timings.insert("drop_result".into(),elapsed(at,cpu));
                if memory_only {snapshots.insert("released_result".into(),memory());}
                serde_json::json!({"worker":worker,"timings":timings,"memory":snapshots,"verified_rows":checked,
                    "same_session_source_arcs":mode!="group","group_is_original_independent_group_pins":mode=="group"})
            })
        }).collect::<Vec<_>>();
            barrier.wait();
            let at = Instant::now();
            let cpu = process_cpu_ns();
            barrier.wait();
            barrier.wait();
            cohort = serde_json::json!({"wall_ns":at.elapsed().as_nanos(),"process_cpu_ns":process_cpu_ns()-cpu});
            barrier.wait();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        f.check_released();
        let released_memory = memory();
        f.finish();
        let final_memory = memory();
        eprintln!(
            "[indexed.install.bench] {}",
            serde_json::json!({"file":file,"fields":width,"pages":pages,"workers":workers,"mode":mode,
        "timing_valid":!memory_only,"memory_only":memory_only,"setup_memory":setup_memory,"released_memory":released_memory,"final_memory":final_memory,
        "cohort":cohort,"samples":samples,"scope":"actual resident SessionResources-source read pipeline; no private allocation/IO armed in this helper track",
        "memory_limits":"RSS/HWM are whole-process; C8 worker snapshots overlap and are not additive; memory diagnostic timings invalid"})
        );
    }
}
// END SHARED BASELINE BENCHMARK
