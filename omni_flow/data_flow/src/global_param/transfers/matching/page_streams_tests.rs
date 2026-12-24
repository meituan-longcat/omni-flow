use super::*;
use crate::{
    global_param::{
        local_transport::LocalTransport,
        replicas::{PageIdentity, ReplicaStore},
        sessions::{
            SessionLimits, SessionResources, SessionStore, SessionToken, StreamQuery, StreamUpdate},
        transfers::{PhysicalTransfers, TransferLimits}},
    lifecycle::OwnerToken,
    memory::{FileDurability, Location, StorageMedium},
    types::DataFlowError};
use std::sync::Arc;

#[derive(Clone)]
struct Route {
    name: String,
    component: String,
    target: ReplicaKey}

fn route_refs(routes: &[Route]) -> impl Iterator<Item = (String, &str, &ReplicaKey)> {
    routes
        .iter()
        .map(|route| (route.name.clone(), route.component.as_str(), &route.target))
}

// Frozen production filter from history_info/execution/sequence.rs. Keep its
// order and exact equality in the oracle; do not implement it using the index.
fn repeated_filter(pages: &[SequencePageTarget], routes: &[Route]) -> Vec<(String, Vec<PageRef>)> {
    routes
        .iter()
        .map(|route| {
            let refs = pages
                .iter()
                .filter(|page| {
                    page.target == route.target && page.page.component.as_ref() == route.component
                })
                .map(|page| PageRef {
                    page: page.page.clone(),
                    replica: page.target.clone()})
                .collect();
            (route.name.clone(), refs)
        })
        .collect()
}

fn grouped(
    pages: &[SequencePageTarget],
    routes: &[Route],
    indexed: bool,
) -> Vec<(String, Vec<PageRef>)> {
    if indexed {
        SequencePageTarget::group_streams(pages, route_refs(routes))
    } else {
        repeated_filter(pages, routes)
    }
}

fn assert_same(actual: &[(String, Vec<PageRef>)], expected: &[(String, Vec<PageRef>)]) {
    assert_eq!(
        serde_json::to_value(actual).unwrap(),
        serde_json::to_value(expected).unwrap()
    );
}

fn key() -> ReplicaKey {
    ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "pages".into(),
            storage: StorageMedium::Host {
                numa: None,
                pinned: false}}}
}

fn page(component: &str, id: u64, target: &ReplicaKey) -> SequencePageTarget {
    SequencePageTarget {
        page: PageIdentity {
            parameter: "stream-projection".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: component.into(),
            page_id: id},
        sources: vec![],
        target: target.clone(),
        valid_bytes: None,
    }
}

#[test]
fn grouping_preserves_stream_order_rows_duplicates_and_multi_target_fanout() {
    let target = key();
    let mut other = target.clone();
    other.layout = "other-layout".into();
    let routes = vec![
        Route {
            name: "second".into(),
            component: "b".into(),
            target: target.clone()},
        Route {
            name: "first".into(),
            component: "a".into(),
            target: target.clone()},
        Route {
            name: "alias".into(),
            component: "a".into(),
            target: target.clone()},
        Route {
            name: "different-layout".into(),
            component: "a".into(),
            target: other.clone()},
        Route {
            name: "empty".into(),
            component: "missing".into(),
            target: target.clone()},
        // Duplicate stream declarations must reach the unchanged installer.
        Route {
            name: "first".into(),
            component: "b".into(),
            target: target.clone()},
    ];
    let original = vec![
        page("a", 9, &target),
        page("b", 8, &target),
        page("a", 9, &target),
        page("a", 4, &other),
        page("unrouted", 7, &target),
        page("a", 3, &target),
    ];
    for rotate in 0..original.len() {
        let mut pages = original.clone();
        pages.rotate_left(rotate);
        for reverse in [false, true] {
            if reverse {
                pages.reverse();
            }
            assert_same(
                &grouped(&pages, &routes, true),
                &repeated_filter(&pages, &routes),
            );
        }
    }
    let output = grouped(&original, &routes, true);
    assert_eq!(
        output
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>(),
        [
            "second",
            "first",
            "alias",
            "different-layout",
            "empty",
            "first"
        ]
    );
    assert_eq!(
        output[1]
            .1
            .iter()
            .map(|p| p.page.page_id)
            .collect::<Vec<_>>(),
        [9, 9, 3]
    );
    assert!(output[4].1.is_empty());
    assert_same(&grouped(&[], &routes, true), &repeated_filter(&[], &routes));
    assert!(grouped(&original, &[], true).is_empty());
}

#[test]
fn grouping_uses_exact_replica_key_and_keeps_complete_page_identity() {
    let target = key();
    let mut alternatives = vec![target.clone(); 8];
    alternatives[0].layout = "compatible-but-not-equal".into();
    alternatives[1].location.endpoint = "remote".into();
    alternatives[2].location.epoch += 1;
    alternatives[3].location.pool = "another-pool".into();
    alternatives[4].location.storage = StorageMedium::Host {
        numa: Some(1),
        pinned: false};
    alternatives[5].location.storage = StorageMedium::Host {
        numa: None,
        pinned: true};
    alternatives[6].location.storage = StorageMedium::File {
        volume: "disk".into()};
    alternatives[7].location.storage = StorageMedium::Device { device: 0 };
    let mut pages = alternatives
        .iter()
        .map(|key| page("c", 1, key))
        .collect::<Vec<_>>();
    for field in 0..4 {
        let mut selected = page("c", 1, &target);
        match field {
            0 => selected.page.parameter = "other-parameter".into(),
            1 => selected.page.revision = "other-revision".into(),
            2 => selected.page.schema = "other-schema".into(),
            _ => ()}
        pages.push(selected);
    }
    let routes = vec![Route {
        name: "stream".into(),
        component: "c".into(),
        target}];
    let output = grouped(&pages, &routes, true);
    assert_same(&output, &repeated_filter(&pages, &routes));
    assert_eq!(
        output[0].1.len(),
        4,
        "namespace differences remain in output, not routing keys"
    );
    for (actual, selected) in output[0].1.iter().zip(&pages[8..]) {
        assert_eq!(actual.page, selected.page);
        assert!(Arc::ptr_eq(
            &actual.page.parameter,
            &selected.page.parameter
        ));
    }
}

struct Fixture {
    _directory: tempfile::TempDir,
    store: Arc<ReplicaStore>,
    sessions: Arc<SessionStore>,
    scheduler: PhysicalTransfers,
    owner: OwnerToken,
    tokens: Vec<SessionToken>,
    originals: Vec<Arc<SessionResources>>,
    routes: Vec<Route>,
    pages: Vec<SequencePageTarget>}

impl Fixture {
    fn new(file: bool, fields: usize, count: usize, workers: usize, page_limit: usize) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let mut target = key();
        if file {
            target.location.storage = StorageMedium::File {
                volume: "disk".into()};
        }
        let transport = Arc::new(LocalTransport::default());
        let slots = (fields * count).max(1) + 1;
        if file {
            // Real File-backed writes/read grants; durability is outside this
            // metadata projection experiment and setup is outside timing.
            transport
                .register_temporary_file_location(
                    target.location.clone(),
                    directory.path(),
                    slots,
                    8,
                    FileDurability::Buffered,
                )
                .unwrap();
        } else {
            transport
                .register_location(target.location.clone(), slots, 8)
                .unwrap();
        }
        let store = Arc::new(ReplicaStore::new(transport));let routes = (0..fields)
            .map(|field| Route {
                name: format!("stream-{field}"),
                component: format!("field-{field}"),
                target: target.clone()})
            .collect::<Vec<_>>();
        let pages = (0..count)
            .flat_map(|id| {
                routes
                    .iter()
                    .map(move |route| page(&route.component, id as u64, &route.target))
            })
            .collect::<Vec<_>>();
        omni_native_runtime::task::block_on(async {
            for selected in &pages {
                drop(
                    store
                        .initialize(
                            &selected.page,
                            &selected.target,
                            &[selected.page.page_id as u8; 8],
                        )
                        .await
                        .unwrap(),
                );
            }
        });
        let sessions = Arc::new(
            SessionStore::new(
                1,
                SessionLimits {
                    max_sessions: workers + 2,
                    max_streams: fields.max(1) + 2,
                    max_pages_per_session: page_limit,
                    max_retained_pages: page_limit * workers,
                    max_publication_pages: page_limit * workers,
                    max_retained_bytes: 1024 * 1024},
                store.clone(),
            )
            .unwrap(),
        );
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 1,
                max_records: 16,
                max_active_bytes: 128,
                aging_ms: 100},
        )
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        let mut tokens = Vec::new();
        let mut originals = Vec::new();
        for worker in 0..workers {
            let token = sessions
                .open_named("stream-projection", &format!("holder-{worker}"))
                .unwrap();
            sessions
                .commit(
                    token,
                    0,
                    routes
                        .iter()
                        .map(|route| StreamUpdate {
                            stream: route.name.clone(),
                            start: 0,
                            pages: vec![]})
                        .collect(),
                )
                .unwrap();
            let scope = scheduler
                .request_scopes(&[(owner, worker as u64 + 1)])
                .unwrap()
                .remove(0);
            originals.push(
                sessions
                    .resolve(
                        scope,
                        token,
                        routes
                            .iter()
                            .map(|route| StreamQuery {
                                stream: route.name.clone(),
                                page_ids: vec![]})
                            .collect(),
                    )
                    .unwrap(),
            );
            tokens.push(token);
        }
        Self {
            _directory: directory,
            store,
            sessions,
            scheduler,
            owner,
            tokens,
            originals,
            routes,
            pages}
    }

    fn finish(mut self) {
        self.originals.clear();
        for token in &self.tokens {
            self.sessions.close(*token, 1).unwrap();
        }
        assert_eq!(self.sessions.retained_pages(), 0);
        assert_eq!(self.sessions.operation_views(), 0);
        for request in 1..=self.tokens.len() {
            assert!(self
                .scheduler
                .release_request(self.owner, request as u64)
                .unwrap());
        }
        self.scheduler.close_owner(self.owner).unwrap();
    }
}

#[test]
fn grouped_updates_use_real_host_and_file_holders_and_release_them() {
    for file in [false, true] {
        let f = Fixture::new(file, 2, 3, 1, 32);
        let original = &f.originals[0];
        let mut routes = f.routes.clone();
        routes[1].component = routes[0].component.clone();
        let selected = vec![f.pages[4].clone(), f.pages[0].clone(), f.pages[4].clone()];
        let old = original
            .with_ready_streams(repeated_filter(&selected, &routes))
            .unwrap();
        let next = original
            .with_ready_streams(grouped(&selected, &routes, true))
            .unwrap();
        assert_eq!(
            f.sessions.retained_pages(),
            2,
            "both views and alias streams share the canonical holders"
        );
        for route in &routes {
            assert_eq!(next.page_ids(&route.name).unwrap(), [2, 0, 2]);
            assert_eq!(next.read(&route.name, 0).unwrap(), [2; 8]);
            assert_eq!(next.read(&route.name, 1).unwrap(), [0; 8]);
        }
        for (address, lease) in next.sources().iter() {
            assert!(Arc::ptr_eq(lease, old.sources().get(address).unwrap()));
        }
        assert!(omni_native_runtime::task::block_on(
            f.store.evict(&selected[0].page, &selected[0].target)
        )
        .is_err());
        let unchanged = next
            .with_ready_streams(grouped(&selected, &routes, true))
            .unwrap();
        assert!(Arc::ptr_eq(&next, &unchanged));
        let changed = vec![
            f.pages[4].clone(),
            f.pages[2].clone(),
            f.pages[4].clone(),
            f.pages[2].clone(),
        ];
        let old_changed = old
            .with_ready_streams(repeated_filter(&changed, &routes))
            .unwrap();
        let next_changed = next
            .with_ready_streams(grouped(&changed, &routes, true))
            .unwrap();
        for route in &routes {
            assert_eq!(next_changed.page_ids(&route.name).unwrap(), [2, 1, 2, 1]);
            assert_eq!(old.page_ids(&route.name).unwrap(), [2, 0, 2]);
        }
        for (address, lease) in next_changed.sources().iter() {
            assert!(Arc::ptr_eq(
                lease,
                old_changed.sources().get(address).unwrap()
            ));
        }
        assert_eq!(f.sessions.retained_pages(), 3);
        drop(next_changed);
        drop(old_changed);
        drop(unchanged);
        drop(next);
        drop(old);
        assert_eq!(f.sessions.retained_pages(), 0);
        omni_native_runtime::task::block_on(f.store.evict(&selected[0].page, &selected[0].target))
            .unwrap();
        f.finish();
    }
}

#[test]
fn grouped_updates_keep_installer_errors_capacity_and_cancellation() {
    for file in [false, true] {
        let f = Fixture::new(file, 2, 2, 1, 4);
        let original = &f.originals[0];
        for indexed in [false, true] {
            let mut duplicate = f.routes.clone();
            duplicate[1].name = duplicate[0].name.clone();
            let error = original
                .with_ready_streams(grouped(&f.pages, &duplicate, indexed))
                .err()
                .unwrap();
            assert!(
                matches!(error, DataFlowError::Invalid(ref m) if m == "resources extension duplicate stream or page bound")
            );
            let mut undeclared = f.routes.clone();
            undeclared[0].name = "undeclared".into();
            let error = original
                .with_ready_streams(grouped(&[], &undeclared, indexed))
                .err()
                .unwrap();
            assert!(
                matches!(error, DataFlowError::Invalid(ref m) if m == "resources extension stream is not declared")
            );
            let error = original
                .with_ready_streams(grouped(&f.pages, &[], indexed))
                .err()
                .unwrap();
            assert!(
                matches!(error, DataFlowError::Invalid(ref m) if m == "resources extension requires streams")
            );
            let same = original
                .with_ready_streams(grouped(&[], &f.routes, indexed))
                .unwrap();
            assert!(Arc::ptr_eq(original, &same));
            drop(same);
            let mut too_many = vec![f.pages[0].clone(); 5];
            let error = original
                .with_ready_streams(grouped(&too_many, &f.routes, indexed))
                .err()
                .unwrap();
            assert!(
                matches!(error, DataFlowError::Invalid(ref m) if m == "resources extension duplicate stream or page bound")
            );
            too_many.truncate(1);
            too_many[0].page.page_id = 999;
            assert!(matches!(
                original.with_ready_streams(grouped(&too_many, &f.routes, indexed)),
                Err(DataFlowError::NotFound(_))
            ));
            assert_eq!(f.sessions.retained_pages(), 0);
        }
        // A separate session owns a real charge for an existing physical page.
        // All four requested rows fit alone, but cannot bypass that holder.
        let pressure = f.sessions.open().unwrap();
        f.sessions
            .commit(
                pressure,
                0,
                vec![StreamUpdate {
                    stream: "pressure".into(),
                    start: 0,
                    pages: vec![PageRef {
                        page: f.pages[0].page.clone(),
                        replica: f.pages[0].target.clone()}]}],
            )
            .unwrap();
        for indexed in [false, true] {
            assert!(matches!(
                original.with_ready_streams(grouped(&f.pages, &f.routes, indexed)),
                Err(DataFlowError::DeviceCapacity(_))
            ));
            assert_eq!(f.sessions.retained_pages(), 1);
        }
        f.sessions.close(pressure, 1).unwrap();
        for indexed in [false, true] {
            let boundary = original
                .with_ready_streams(grouped(&f.pages, &f.routes, indexed))
                .unwrap();
            assert_eq!(f.sessions.retained_pages(), 4);
            drop(boundary);
            assert_eq!(f.sessions.retained_pages(), 0);
        }
        original.scope().cancel();
        for indexed in [false, true] {
            assert!(matches!(
                original.with_ready_streams(grouped(&f.pages, &f.routes, indexed)),
                Err(DataFlowError::Cancelled)
            ));
            assert_eq!(f.sessions.retained_pages(), 0);
        }
        f.finish();
    }
}

#[test]
fn single_route_counts_actual_items_and_keeps_installer_errors() {
    let f = Fixture::new(false, 1, 2, 1, 8);
    let original = &f.originals[0];
    for count in 0..=2 {
        let routes = vec![f.routes[0].clone(); count];
        // A filtered iterator has a zero lower size bound for all three cases.
        // Two identical declarations must still reach duplicate-stream checks.
        let actual =
            SequencePageTarget::group_streams(&f.pages, route_refs(&routes).filter(|_| true));
        let expected = repeated_filter(&f.pages, &routes);
        assert_same(&actual, &expected);
        let old = original.with_ready_streams(expected);
        let new = original.with_ready_streams(actual);
        if count == 1 {
            let old = old.unwrap();
            let new = new.unwrap();
            assert_eq!(old.page_ids(&routes[0].name).unwrap(), [0, 1]);
            assert_eq!(new.page_ids(&routes[0].name).unwrap(), [0, 1]);
            drop(old);
            drop(new);
        } else {
            assert_eq!(
                old.err().unwrap().to_string(),
                new.err().unwrap().to_string()
            );
        }
        assert_eq!(f.sessions.retained_pages(), 0);
    }
    for name in ["", "undeclared"] {
        let mut route = f.routes[0].clone();
        route.name = name.into();
        let routes = [route];
        let actual =
            SequencePageTarget::group_streams(&f.pages, route_refs(&routes).filter(|_| true));
        let expected = repeated_filter(&f.pages, &routes);
        assert_same(&actual, &expected);
        assert_eq!(
            original
                .with_ready_streams(expected)
                .err()
                .unwrap()
                .to_string(),
            original
                .with_ready_streams(actual)
                .err()
                .unwrap()
                .to_string()
        );
        assert_eq!(f.sessions.retained_pages(), 0);
    }
    f.finish();
}

#[test]
#[ignore = "real Host/File grouping and SessionResources AB; run explicitly with exclusive local token"]
fn grouped_ready_streams_local_cost() {
    use std::{hint::black_box, time::Instant};
    let workers = std::env::var("OMNI_FLOW_READY_STREAM_BENCH_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()
        .unwrap();
    assert!([1, 8].contains(&workers));
    for file in [false, true] {
        for fields in [1, 27] {
            for count in [0, 1, 960] {
                let page_limit = (fields * count * 2).max(4);
                let f = Fixture::new(file, fields, count, workers, page_limit);
                assert_same(
                    &grouped(&f.pages, &f.routes, true),
                    &repeated_filter(&f.pages, &f.routes),
                );
                for warm in [false, true] {
                    // Keep the same exact holder alive in the same SessionPages for
                    // warm acquisitions. The original view still has empty streams,
                    // so acquisition/inventory are exercised, not the unchanged return.
                    let keepers = if warm {
                        f.originals
                            .iter()
                            .map(|original| {
                                original
                                    .with_ready_streams(repeated_filter(&f.pages, &f.routes))
                                    .unwrap()
                            })
                            .collect::<Vec<_>>()
                    } else {
                        vec![]
                    };
                    for round in 0..7 {
                        for indexed in if round % 2 == 0 {
                            [false, true]
                        } else {
                            [true, false]
                        } {
                            let barrier = std::sync::Barrier::new(workers);
                            let samples = std::thread::scope(|threads| {
                                let handles = f.originals.iter().map(|original| {
                            let f = &f; let barrier = &barrier;
                            threads.spawn(move || {
                                barrier.wait();
                                let total = Instant::now(); let total_cpu = crate::util::thread_cpu_ns();
                                let begin = Instant::now(); let cpu = crate::util::thread_cpu_ns();
                                let updates = black_box(grouped(black_box(&f.pages), black_box(&f.routes), indexed));
                                let group_cpu_ns = crate::util::thread_cpu_ns() - cpu;
                                let group_wall_ns = begin.elapsed().as_nanos();
                                let begin = Instant::now(); let cpu = crate::util::thread_cpu_ns();
                                let result = black_box(original.with_ready_streams(updates).unwrap());
                                let install_cpu_ns = crate::util::thread_cpu_ns() - cpu;
                                let install_wall_ns = begin.elapsed().as_nanos();
                                let total_cpu_ns = crate::util::thread_cpu_ns() - total_cpu;
                                let total_wall_ns = total.elapsed().as_nanos();
                                let begin = Instant::now(); let cpu = crate::util::thread_cpu_ns();
                                drop(result);
                                let drop_cpu_ns = crate::util::thread_cpu_ns()-cpu;
                                let drop_wall_ns = begin.elapsed().as_nanos();
                                serde_json::json!({"group_cpu_ns": group_cpu_ns, "group_wall_ns": group_wall_ns,
                                    "install_cpu_ns": install_cpu_ns, "install_wall_ns": install_wall_ns,
                                    "total_cpu_ns": total_cpu_ns, "total_wall_ns": total_wall_ns,
                                    "drop_cpu_ns": drop_cpu_ns, "drop_wall_ns": drop_wall_ns})
                            })
                        }).collect::<Vec<_>>();
                                handles
                                    .into_iter()
                                    .map(|handle| handle.join().unwrap())
                                    .collect::<Vec<_>>()
                            });
                            eprintln!(
                                "[ready.streams.bench] {}",
                                serde_json::json!({"file": file, "fields": fields,
                        "pages_per_field": count, "workers": workers, "warm": warm, "round": round,
                        "indexed": indexed, "samples": samples})
                            );
                            assert_eq!(
                                f.sessions.retained_pages(),
                                if warm { fields * count * workers } else { 0 }
                            );
                        }
                    }
                    drop(keepers);
                    assert_eq!(f.sessions.retained_pages(), 0);
                }
                f.finish();
            }
        }
    }
}
