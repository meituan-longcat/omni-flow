//! Real Host/File replicas, original session index and physical read pins.
use super::*;
use crate::global_param::{
    local_transport::LocalTransport,
    replicas::SelectedReplicaSources,
    sessions::{
        PageRef, SessionLimits, SessionResources, SessionStore, SessionToken, StreamQuery,
        StreamUpdate},
    transfers::{PhysicalTransfers, TransferLimits}};
use crate::memory::FileDurability;

struct Fixture {
    _directory: tempfile::TempDir,
    store: Arc<ReplicaStore>,
    sessions: SessionStore,
    transfers: PhysicalTransfers,
    owner: crate::lifecycle::OwnerToken,
    tokens: Vec<SessionToken>,
    originals: Vec<Arc<SessionResources>>,
    refs: Vec<PageRef>,
    fields: usize,
    count: usize}
impl Fixture {
    async fn new(file: bool, fields: usize, count: usize, workers: usize, limit: usize) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let transport = Arc::new(LocalTransport::default());
        let mut refs = Vec::new();
        for field in 0..fields {
            let target = ReplicaKey {
                layout: format!("field-{field}"),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: format!("pool-{field}"),
                    storage: if file {
                        StorageMedium::File {
                            volume: "files".into()}
                    } else {
                        StorageMedium::Host {
                            numa: None,
                            pinned: false}
                    }}};
            let bytes = 8 * (field + 1);
            if file {
                transport
                    .register_temporary_file_location(
                        target.location.clone(),
                        directory.path(),
                        count.max(1),
                        bytes,
                        FileDurability::Buffered,
                    )
                    .unwrap();
            } else {
                transport
                    .register_location(target.location.clone(), count.max(1), bytes)
                    .unwrap();
            }
            for id in 0..count {
                refs.push(PageRef {
                    page: PageIdentity {
                        parameter: "selected-proof".into(),
                        revision: "r".into(),
                        schema: "s".into(),
                        component: format!("field-{field}").into(),
                        page_id: id as u64},
                    replica: target.clone()});
            }
        }
        let store = Arc::new(ReplicaStore::new(transport));for reference in &refs {
            let field = reference
                .page
                .component
                .strip_prefix("field-")
                .unwrap()
                .parse::<usize>()
                .unwrap();
            drop(
                store
                    .initialize(
                        &reference.page,
                        &reference.replica,
                        &vec![reference.page.page_id as u8; 8 * (field + 1)],
                    )
                    .await
                    .unwrap(),
            );
        }
        let sessions = SessionStore::new(
            1,
            SessionLimits {
                max_sessions: workers + 2,
                max_streams: fields + 2,
                max_pages_per_session: limit,
                max_retained_pages: limit * workers.max(1),
                max_publication_pages: limit * workers.max(1),
                // Keep all independent business sessions admissible in the C8 A/B.
                // This is fixture capacity derived from the actual heterogeneous
                // field geometry; production quota and the pressure tests stay unchanged.
                max_retained_bytes: (1..=fields)
                    .map(|field| 8usize.checked_mul(field).unwrap())
                    .sum::<usize>()
                    .checked_mul(count)
                    .and_then(|bytes| bytes.checked_mul(workers.max(1)))
                    .unwrap()
                    .max(16 * 1024 * 1024)},
            store.clone(),
        )
        .unwrap();
        let transfers = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: workers + 4,
                reserved_demand: 1,
                max_records: workers + 8,
                max_active_bytes: 1024,
                aging_ms: 100},
        )
        .unwrap();
        let owner = transfers.open_owner().unwrap();
        let mut tokens = Vec::new();
        let mut originals = Vec::new();
        for worker in 0..workers {
            let token = sessions
                .open_named("selected-proof", &format!("session-{worker}"))
                .unwrap();
            sessions
                .commit(
                    token,
                    0,
                    (0..fields)
                        .map(|field| StreamUpdate {
                            stream: format!("field-{field}"),
                            start: 0,
                            pages: vec![]})
                        .collect(),
                )
                .unwrap();
            let scope = transfers
                .request_scopes(&[(owner, worker as u64 + 1)])
                .unwrap()
                .remove(0);
            originals.push(
                sessions
                    .resolve(
                        scope,
                        token,
                        (0..fields)
                            .map(|field| StreamQuery {
                                stream: format!("field-{field}"),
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
            transfers,
            owner,
            tokens,
            originals,
            refs,
            fields,
            count}
    }
    fn raw_proofs(&self) -> Vec<ReplicaLease> {
        self.refs
            .iter()
            .map(|reference| {
                self.store
                    .acquire(&reference.page, &reference.replica)
                    .unwrap()
            })
            .collect()
    }
    fn proofs(&self) -> Vec<Arc<ReplicaLease>> {
        self.raw_proofs().into_iter().map(Arc::new).collect()
    }
    fn updates(&self) -> Vec<(String, Vec<PageRef>)> {
        (0..self.fields)
            .map(|field| {
                (
                    format!("field-{field}"),
                    self.refs[field * self.count..(field + 1) * self.count].to_vec(),
                )
            })
            .collect()
    }
    fn readers(&self) -> usize {
        self.refs
            .iter()
            .map(|reference| {
                self.store
                    .snapshot(&reference.page)
                    .unwrap()
                    .iter()
                    .map(|row| row.readers as usize)
                    .sum::<usize>()
            })
            .sum()
    }
    fn close(mut self) {
        self.originals.clear();
        for token in &self.tokens {
            self.sessions.close(*token, 1).unwrap();
        }
        assert_eq!(self.sessions.retained_pages(), 0);
        assert_eq!(self.readers(), 0);
        for request in 1..=self.tokens.len() {
            assert!(self
                .transfers
                .release_request(self.owner, request as u64)
                .unwrap());
        }
        self.transfers.close_owner(self.owner).unwrap();
    }
}

#[test]
fn exact_selected_sources_adopt_original_host_file_pins_and_keep_session_quota() {
    omni_native_runtime::task::block_on(async {
        for file in [false, true] {
            let f = Fixture::new(file, 3, 3, 2, 16).await;
            let proofs = f.proofs();
            let selected = SelectedReplicaSources::from_targets(&f.store, &proofs).unwrap();
            assert_eq!(selected.len(), 9);
            assert_eq!(f.readers(), 9);
            let baseline = f.originals[0].with_ready_streams(f.updates()).unwrap();
            assert_eq!(f.readers(),18,"original empty-source installer really acquires another physical pin per missing holder");
            drop(baseline);
            assert_eq!(f.readers(), 9);
            assert_eq!(f.sessions.retained_pages(), 0);
            let first = f.originals[0]
                .with_ready_streams_selected(f.updates(), &selected)
                .unwrap();
            assert_eq!(
                f.readers(),
                9,
                "first session adopts the original unbound exact proofs"
            );
            assert_eq!(
                f.sessions.retained_pages(),
                9,
                "proof ownership never skips session charges"
            );
            let hot = first
                .with_ready_streams_selected(f.updates(), &selected)
                .unwrap();
            assert!(Arc::ptr_eq(&hot, &first));
            let second = f.originals[1]
                .with_ready_streams_selected(f.updates(), &selected)
                .unwrap();
            assert_eq!(
                f.readers(),
                18,
                "a distinct business session gets its original independent pin"
            );
            assert_eq!(f.sessions.retained_pages(), 18);
            for field in 0..3 {
                assert_eq!(
                    first.read(&format!("field-{field}"), 2).unwrap(),
                    vec![2; 8 * (field + 1)]
                );
            }
            drop(selected);
            drop(proofs);
            assert_eq!(
                first.read("field-0", 1).unwrap(),
                vec![1; 8],
                "installed HeldPage survives discovery owner release"
            );
            drop(hot);
            drop(first);
            assert_eq!(f.readers(), 9);
            drop(second);
            assert_eq!(f.readers(), 0);
            f.close();
        }
    });
}

#[test]
fn exact_selected_sources_use_semantic_keys_for_reordering_duplicates_and_sparse_fallback() {
    omni_native_runtime::task::block_on(async {
        for file in [false, true] {
            let f = Fixture::new(file, 2, 3, 1, 8).await;
            // Deliberately mixed order: there is no positional proof/page pairing.
            let all = f.proofs();
            let subset = vec![all[4].clone(), all[1].clone()];
            let selected = SelectedReplicaSources::from_targets(&f.store, &subset).unwrap();
            let updates = vec![
                (
                    "field-1".into(),
                    vec![f.refs[4].clone(), f.refs[3].clone(), f.refs[4].clone()],
                ),
                (
                    "field-0".into(),
                    vec![f.refs[2].clone(), f.refs[1].clone(), f.refs[2].clone()],
                ),
            ];
            let next = f.originals[0]
                .with_ready_streams_selected(updates.clone(), &selected)
                .unwrap();
            assert_eq!(next.page_ids("field-1").unwrap(), [1, 0, 1]);
            assert_eq!(next.page_ids("field-0").unwrap(), [2, 1, 2]);
            assert_eq!(
                f.sessions.retained_pages(),
                4,
                "aliases share the canonical HeldPage and charge"
            );
            assert_eq!(
                f.readers(),
                8,
                "two hinted targets reused; two unhinted targets used original acquire"
            );
            for (stream, refs) in updates {
                for (index, reference) in refs.iter().enumerate() {
                    let bytes = if stream == "field-0" { 8 } else { 16 };
                    assert_eq!(
                        next.read(&stream, index).unwrap(),
                        vec![reference.page.page_id as u8; bytes]
                    );
                }
            }
            drop(next);
            drop(selected);
            drop(subset);
            drop(all);
            f.close();
        }
    });
}

#[test]
fn exact_selected_sources_do_not_match_other_identity_dimensions_or_replica_layouts() {
    omni_native_runtime::task::block_on(async {
        let f = Fixture::new(false, 1, 1, 1, 2).await;
        let proofs = f.proofs();
        let selected = SelectedReplicaSources::from_targets(&f.store, &proofs).unwrap();
        for dimension in 0..7 {
            let mut changed = f.updates();
            let reference = &mut changed[0].1[0];
            match dimension {
                0 => reference.page.parameter = "different".into(),
                1 => reference.page.revision = "different".into(),
                2 => reference.page.schema = "different".into(),
                3 => reference.page.component = "different".into(),
                4 => reference.page.page_id = 99,
                5 => reference.replica.layout = "different".into(),
                _ => reference.replica.location.epoch = 99}
            assert!(matches!(
                f.originals[0].with_ready_streams_selected(changed, &selected),
                Err(DataFlowError::NotFound(_))
            ));
            assert_eq!(f.sessions.retained_pages(), 0);
            assert_eq!(f.readers(), 1);
        }
        drop(selected);
        drop(proofs);
        f.close();
    });
}

#[test]
fn exact_selected_sources_preserve_scope_capacity_and_missing_error_order() {
    omni_native_runtime::task::block_on(async {
        let f = Fixture::new(false, 2, 2, 1, 4).await;
        let proofs = f.proofs();
        let selected = SelectedReplicaSources::from_targets(&f.store, &proofs).unwrap();
        let pressure = f.sessions.open().unwrap();
        f.sessions
            .commit(
                pressure,
                0,
                vec![StreamUpdate {
                    stream: "pressure".into(),
                    start: 0,
                    pages: vec![f.refs[0].clone()]}],
            )
            .unwrap();
        for with_hint in [false, true] {
            let result = if with_hint {
                f.originals[0].with_ready_streams_selected(f.updates(), &selected)
            } else {
                f.originals[0].with_ready_streams(f.updates())
            };
            assert!(matches!(result, Err(DataFlowError::DeviceCapacity(_))));
            assert_eq!(f.sessions.retained_pages(), 1);
        }
        let mut absent = f.updates();
        absent[1].1[1].page.page_id = 999;
        assert!(
            matches!(
                f.originals[0].with_ready_streams_selected(absent, &selected),
                Err(DataFlowError::NotFound(_))
            ),
            "canonical resolution of missing pages still precedes capacity admission"
        );
        f.sessions.close(pressure, 1).unwrap();
        f.originals[0].scope().cancel();
        assert!(matches!(
            f.originals[0].with_ready_streams_selected(f.updates(), &selected),
            Err(DataFlowError::Cancelled)
        ));
        assert_eq!(f.sessions.retained_pages(), 0);
        assert_eq!(
            f.readers(),
            4,
            "cancel does not discard the original discovery proofs before its fence"
        );
        drop(selected);
        drop(proofs);
        f.close();
    });
}

#[test]
fn exact_selected_sources_reject_foreign_store_unknown_phase_and_require_new_source_after_retirement(
) {
    omni_native_runtime::task::block_on(async {
        for file in [false, true] {
            let f = Fixture::new(file, 1, 1, 1, 2).await;
            let other = Fixture::new(file, 1, 1, 1, 2).await;
            let foreign_proofs = other.proofs();
            let foreign =
                SelectedReplicaSources::from_targets(&other.store, &foreign_proofs).unwrap();
            assert!(matches!(
                f.originals[0].with_ready_streams_selected(f.updates(), &foreign),
                Err(DataFlowError::Stale(_))
            ));
            assert_eq!(f.sessions.retained_pages(), 0);
            let proofs = f.proofs();
            let selected = SelectedReplicaSources::from_targets(&f.store, &proofs).unwrap();
            let reference = &f.refs[0];
            let page = f.store.page(&reference.page, false).unwrap();
            // Fault injection in the actual original phase authority. No fake
            // physical fence or successful cleanup of this Unknown is asserted.
            page.lock()
                .replicas
                .get_mut(&reference.replica)
                .unwrap()
                .set_phase(ReplicaPhase::Quarantined);
            assert!(matches!(
                f.originals[0].with_ready_streams_selected(f.updates(), &selected),
                Err(DataFlowError::Stale(_))
            ));
            assert_eq!(f.sessions.retained_pages(), 0);
            assert_eq!(
                f.readers(),
                1,
                "unknown still retains its original source proof"
            );
            assert!(f
                .store
                .evict(&reference.page, &reference.replica)
                .await
                .is_err());
            drop(selected);
            drop(proofs);
            // Restore phase only for this injected-state test's fixture teardown;
            // this is not a product Unknown recovery protocol.
            page.lock()
                .replicas
                .get_mut(&reference.replica)
                .unwrap()
                .mark_ready();
            f.store
                .evict(&reference.page, &reference.replica)
                .await
                .unwrap();
            drop(
                f.store
                    .initialize(&reference.page, &reference.replica, &vec![9; 8])
                    .await
                    .unwrap(),
            );
            let new = f.proofs();
            let new_sources = SelectedReplicaSources::from_targets(&f.store, &new).unwrap();
            let next = f.originals[0]
                .with_ready_streams_selected(f.updates(), &new_sources)
                .unwrap();
            assert_eq!(next.read("field-0", 0).unwrap(), vec![9; 8]);
            drop(next);
            drop(new_sources);
            drop(new);
            drop(foreign);
            drop(foreign_proofs);
            other.close();
            f.close();
        }
    });
}

#[test]
fn exact_selected_source_requires_original_staged_publication_promotion() {
    omni_native_runtime::task::block_on(async {
        for file in [false, true] {
            let f = Fixture::new(file, 2, 1, 1, 3).await;
            let reference = &f.refs[0];
            f.store
                .evict(&reference.page, &reference.replica)
                .await
                .unwrap();
            let allocation = f
                .store
                .transport
                .allocate_replica(&reference.replica.location, 8)
                .unwrap();
            assert!(matches!(
                f.store
                    .transport
                    .clone()
                    .write_replicas_async(vec![(allocation.clone(), vec![17; 8])])
                    .await,
                Completion::Complete
            ));
            let rows = vec![(
                reference.page.clone(),
                reference.replica.clone(),
                allocation,
            )];
            let mut proofs = f
                .store
                .adopt_staged_dedup(
                    &rows,
                    "11111111111111111111111111111111",
                    Arc::downgrade(f.originals[0].scope()),
                    |indices| assert_eq!(indices, &[0]),
                )
                .await
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect::<Vec<_>>();
            proofs.push(Arc::new(
                f.store
                    .acquire(&f.refs[1].page, &f.refs[1].replica)
                    .unwrap(),
            ));
            let selected = SelectedReplicaSources::from_targets(&f.store, &proofs).unwrap();
            // A producer's physical proof is deliberately offered here: it
            // must never stand in for the original manifest promotion gate.
            for hint in [false, true].into_iter().cycle().take(32) {
                let result = if hint {
                    f.originals[0].with_ready_streams_selected(f.updates(), &selected)
                } else {
                    f.originals[0].with_ready_streams(f.updates())
                };
                assert!(matches!(result, Err(DataFlowError::Busy(_))));
                assert_eq!(f.sessions.retained_pages(), 0);
                assert_eq!(f.readers(), 2);
            }
            assert!(matches!(
                f.store.promote_staged(&rows, "22222222222222222222222222222222"),
                Err(DataFlowError::Stale(_))
            ));
            // This tests the actual local original promotion, not Redis CAS IO.
            f.store.promote_staged(&rows, "11111111111111111111111111111111").unwrap();
            let next = f.originals[0]
                .with_ready_streams_selected(f.updates(), &selected)
                .unwrap();
            assert_eq!(next.read("field-0", 0).unwrap(), vec![17; 8]);
            assert_eq!(f.readers(), 2);
            drop(next);
            drop(selected);
            drop(proofs);
            f.close();
        }
    });
}

#[test]
fn exact_selected_source_revalidates_withdrawal_and_allocation_generation_after_selection() {
    omni_native_runtime::task::block_on(async {
        let f = Fixture::new(false, 1, 1, 1, 2).await;
        let proofs = f.proofs();
        let selected = SelectedReplicaSources::from_targets(&f.store, &proofs).unwrap();
        let reference = &f.refs[0];
        let page = f.store.page(&reference.page, false).unwrap();
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|threads| {
            let page = &page;
            let gate = &gate;
            threads.spawn(move || {
                page.lock()
                    .replicas
                    .get_mut(&reference.replica)
                    .unwrap()
                    .set_phase(ReplicaPhase::Removing);
                gate.wait();
                gate.wait();
                page.lock()
                    .replicas
                    .get_mut(&reference.replica)
                    .unwrap()
                    .mark_ready();
            });
            gate.wait();
            let result = f.originals[0].with_ready_streams_selected(f.updates(), &selected);
            let retained = f.sessions.retained_pages();
            let readers = f.readers();
            gate.wait();
            assert!(matches!(result, Err(DataFlowError::Stale(_))));
            assert_eq!(retained, 0);
            assert_eq!(readers, 1);
        });
        let original = page.lock().replicas[&reference.replica]
            .allocation
            .clone()
            .unwrap();
        let mut changed = original.as_ref().clone();
        changed.generation = changed.generation.checked_add(1).unwrap();
        // Inject an inconsistent canonical incarnation; no IO is submitted and
        // neither the source nor its original allocation is released by failure.
        page.lock()
            .replicas
            .get_mut(&reference.replica)
            .unwrap()
            .allocation = Some(Arc::new(changed));
        assert!(matches!(
            f.originals[0].with_ready_streams_selected(f.updates(), &selected),
            Err(DataFlowError::Stale(_))
        ));
        assert_eq!(f.sessions.retained_pages(), 0);
        page.lock()
            .replicas
            .get_mut(&reference.replica)
            .unwrap()
            .allocation = Some(original);
        assert_eq!(f.readers(), 1);
        drop(selected);
        drop(proofs);
        f.close();
    });
}

#[test]
#[ignore = "representative real Host/File selected-proof handoff A/B; requires sole test token"]
fn exact_selected_sources_local_handoff_ab() {
    use std::{hint::black_box, time::Instant};
    omni_native_runtime::task::block_on(async {
        for file in [false, true] {
            for (fields, count) in [(1, 64), (27, 960)] {
                for workers in [1, 8] {
                    let f = Fixture::new(file, fields, count, workers, fields * count + 1).await;
                    for round in 0..5 {
                        for candidate in if round % 2 == 0 {
                            [false, true]
                        } else {
                            [true, false]
                        } {
                            let wall = Instant::now();
                            let times = std::thread::scope(|threads| {
                                let mut joins = vec![];
                                let gate = Arc::new(std::sync::Barrier::new(workers));
                                for worker in 0..workers {
                                    let f = &f;
                                    let gate = gate.clone();
                                    joins.push(threads.spawn(move || {
                                        // Common physical discovery probes occur before timing.
                                        // New target proofs per trial avoid warming a later
                                        // baseline with a prior session-bound candidate lease.
                                        let mut proofs = f.raw_proofs();
                                        let updates = f.updates();
                                        gate.wait();
                                        let start = Instant::now();
                                        // Include the candidate's new Arc capture and
                                        // exact-source table construction, not only install.
                                        let captured = if candidate {
                                            Some(proofs.drain(..).map(Arc::new).collect::<Vec<_>>())
                                        } else {
                                            None
                                        };
                                        let selected = captured.as_ref().map(|sources| {
                                            SelectedReplicaSources::from_targets(&f.store, sources)
                                                .unwrap()
                                        });
                                        let next = match &selected {
                                            Some(s) => f.originals[worker]
                                                .with_ready_streams_selected(updates, s),
                                            None => f.originals[worker].with_ready_streams(updates)}
                                        .unwrap();
                                        let ms = start.elapsed().as_secs_f64() * 1000.;
                                        assert_eq!(next.page_ids("field-0").unwrap().len(), count);
                                        black_box(&next);
                                        drop(next);
                                        drop(selected);
                                        drop(captured);
                                        drop(proofs);
                                        ms
                                    }));
                                }
                                joins
                                    .into_iter()
                                    .map(|j| j.join().unwrap())
                                    .collect::<Vec<_>>()
                            });
                            assert_eq!(f.sessions.retained_pages(), 0);
                            assert_eq!(f.readers(), 0);
                            eprintln!("[selected-source.handoff.ab] file={file} fields={fields} pages={count} workers={workers} round={round} candidate={candidate} install_plus_projection_ms={times:?} trial_wall_ms={:.3}",wall.elapsed().as_secs_f64()*1000.);
                        }
                    }
                    f.close();
                }
            }
        }
    });
}
