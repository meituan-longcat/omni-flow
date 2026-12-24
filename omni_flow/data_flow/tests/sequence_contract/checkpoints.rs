use super::*;
use omni_flow_data_flow_v2::{
    global_param::checkpoint::retention::RetentionPolicy,
    global_param::checkpoint::manifest::*};
fn contract(policy: RetentionPolicy) -> CheckpointContract {
    CheckpointContract::new(
        [("state", 0), ("conv", 1)]
            .into_iter()
            .map(|(field, rank)| CheckpointBinding {
                key: ComponentKey {
                    field: field.into(),
                    rank},
                parameter: "joint".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "data".into(),
                layout: "full".into()})
            .collect(),
        policy,
    )
    .unwrap()
}
fn record(end: u64, ids: [u64; 2]) -> CheckpointRecord {
    CheckpointRecord {
        end,
        fields: [("state", 0, ids[0]), ("conv", 1, ids[1])]
            .into_iter()
            .map(|(field, rank, id)| CheckpointField {
                key: ComponentKey {
                    field: field.into(),
                    rank},
                pages: vec![PageRef {
                    page: page(id),
                    replica: key()}]})
            .collect()}
}
#[test]
fn old_reader_survives_terminal_replacement_and_close() {
    let (replicas, s, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(&s, token, 0, &scope, 1, &[1], vec![record(1, [1, 2])])).unwrap();
    let old = block_on(c.borrow(&s, token, scope.clone())).unwrap();
    block_on(c.publish(&s, token, 1, &scope, 2, &[2], vec![record(2, [3, 4])])).unwrap();
    assert_eq!(s.retained_pages(), 4);
    assert_eq!(c.endpoints(&old).unwrap(), [1]);
    assert!(block_on(replicas.evict(&page(1), &key())).is_err());
    drop(old);
    block_on(replicas.evict(&page(1), &key())).unwrap();
    assert_eq!(s.retained_pages(), 2);
    let current = block_on(c.borrow(&s, token, scope)).unwrap();
    s.close(token, 2).unwrap();
    assert!(block_on(replicas.evict(&page(3), &key())).is_err());
    drop(current);
    assert_eq!(s.retained_bytes(), 0);
    block_on(replicas.evict(&page(3), &key())).unwrap();
}
#[test]
fn invalid_candidates_cannot_replace_predecessor() {
    let (_, s, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(&s, token, 0, &scope, 4, &[4], vec![record(4, [1, 2])])).unwrap();
    let bytes = s.retained_bytes();
    let mut missing = record(5, [3, 4]);
    missing.fields.pop();
    let mut duplicate = record(5, [3, 4]);
    duplicate.fields[1].key = duplicate.fields[0].key.clone();
    for records in [
        vec![record(4, [1, 2]), missing],
        vec![record(4, [1, 2]), duplicate],
        vec![record(4, [3, 2]), record(5, [3, 4])],
        vec![record(4, [1, 2]), record(5, [3, 999])],
        vec![record(5, [3, 4])],
    ] {
        assert!(block_on(c.publish(&s, token, 1, &scope, 5, &[5], records)).is_err());
        assert_eq!(s.retained_bytes(), bytes);
    }
    assert!(block_on(c.publish(&s, token, 1, &scope, 8, &[], vec![record(4, [1, 2])])).is_err());
    s.close(token, 1).unwrap();
    assert_eq!(s.retained_bytes(), 0);
}
#[test]
fn preserve_content_does_not_apply_terminal_deletion() {
    let (_, s, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::PreserveContent);
    block_on(c.publish(&s, token, 0, &scope, 1, &[1], vec![record(1, [1, 2])])).unwrap();
    assert!(block_on(c.publish(&s, token, 1, &scope, 2, &[2], vec![record(2, [3, 4])])).is_err());
    block_on(c.publish(
        &s,
        token,
        1,
        &scope,
        2,
        &[2],
        vec![record(1, [1, 2]), record(2, [3, 4])],
    ))
    .unwrap();
    let reader = block_on(c.borrow(&s, token, scope)).unwrap();
    assert_eq!(c.endpoints(&reader).unwrap(), [1, 2]);
    drop(reader);
    s.close(token, 2).unwrap();
}
#[test]
fn cancelled_request_and_named_manifest_are_rejected() {
    let (replicas, s, scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    let named = s.open_named("p", "s").unwrap();
    assert!(block_on(c.publish(&s, named, 0, &scope, 1, &[1], vec![record(1, [1, 2])])).is_err());
    s.close(named, 0).unwrap();
    block_on(c.publish(&s, token, 0, &scope, 1, &[1], vec![record(1, [1, 2])])).unwrap();
    scheduler
        .cancel_request(scope.owner(), scope.request())
        .unwrap();
    assert!(block_on(c.publish(&s, token, 1, &scope, 2, &[2], vec![record(2, [3, 4])])).is_err());
    assert!(block_on(replicas.evict(&page(1), &key())).is_err());
    s.close(token, 1).unwrap();
    assert_eq!(s.retained_bytes(), 0);
}
#[test]
fn concurrent_candidates_have_one_cas_winner() {
    let (_, s, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    let barrier = Arc::new(Barrier::new(3));
    let threads: Vec<_> = (1..=2)
        .map(|n| {
            let (s, c, scope, b) = (s.clone(), c.clone(), scope.clone(), barrier.clone());
            std::thread::spawn(move || {
                b.wait();
                block_on(c.publish(
                    &s,
                    token,
                    0,
                    &scope,
                    n,
                    &[n],
                    vec![record(n, if n == 1 { [1, 2] } else { [3, 4] })],
                ))
            })
        })
        .collect();
    barrier.wait();
    let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(s.retained_pages(), 2);
    s.close(token, 1).unwrap();
    assert_eq!(s.retained_bytes(), 0);
}
#[test]
fn cursor_cannot_rewind_between_anchors_without_terminal_saving() {
    let (_, s, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, false).unwrap());
    block_on(c.publish(&s, token, 0, &scope, 3, &[], vec![])).unwrap();
    assert!(block_on(c.publish(&s, token, 1, &scope, 2, &[], vec![])).is_err());
    s.close(token, 1).unwrap();
}
#[test]
fn capacity_rejection_preserves_predecessor() {
    let (replicas, _, _scheduler, scope) = fixture();
    let s = SessionStore::new(
        1,
        SessionLimits {
            max_sessions: 1,
            max_streams: 2,
            max_pages_per_session: 2,
            max_retained_pages: 2,
            max_publication_pages: 2,
            max_retained_bytes: 1_048_576},
        replicas,
    )
    .unwrap();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(&s, token, 0, &scope, 1, &[1], vec![record(1, [1, 2])])).unwrap();
    let bytes = s.retained_bytes();
    assert!(block_on(c.publish(&s, token, 1, &scope, 2, &[2], vec![record(2, [3, 4])])).is_err());
    assert_eq!(s.retained_bytes(), bytes);
    assert_eq!(s.retained_pages(), 2);
    s.close(token, 1).unwrap();
    assert_eq!(s.retained_bytes(), 0);
}
#[test]
fn two_host_slots_offload_to_file_and_reuse_only_after_readers_drain() {
    let transport = Arc::new(LocalTransport::default());
    transport.register_location(key().location, 2, 8).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let file = ReplicaKey {
        layout: key().layout,
        location: Location {
            pool: "file".into(),
            storage: StorageMedium::File {
                volume: "checkpoint-test".into()},
            ..key().location
        }};
    transport
        .register_temporary_file_location(
            file.location.clone(),
            dir.path(),
            4,
            8,
            omni_flow_data_flow_v2::global_param::FileDurability::Buffered,
        )
        .unwrap();
    let replicas = Arc::new(ReplicaStore::new(transport));for id in 1..=2 {
        drop(block_on(replicas.initialize(&page(id), &key(), &[id as u8; 8])).unwrap());
    }
    let s = SessionStore::new(
        1,
        SessionLimits {
            max_sessions: 1,
            max_streams: 2,
            max_pages_per_session: 4,
            max_retained_pages: 8,
            max_publication_pages: 8,
            max_retained_bytes: 1_048_576},
        replicas.clone(),
    )
    .unwrap();
    let (_, _, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(&s, token, 0, &scope, 1, &[1], vec![record(1, [1, 2])])).unwrap();
    let old = block_on(c.borrow(&s, token, scope.clone())).unwrap();
    assert!(block_on(replicas.initialize(&page(3), &key(), &[3; 8])).is_err());
    block_on(s.relocate_replicas(&scope, token, 1, &key(), &file)).unwrap();
    assert!(block_on(replicas.evict(&page(1), &key())).is_err());
    drop(old);
    for id in 1..=2 {
        block_on(replicas.evict(&page(id), &key())).unwrap();
    }
    let cold = block_on(c.borrow(&s, token, scope.clone())).unwrap();
    for field in c.checkpoint(&cold, 1).unwrap().fields {
        let p = &field.pages[0];
        assert!(p.replica == file);
        assert_eq!(
            replicas
                .acquire(&p.page, &p.replica)
                .unwrap()
                .read()
                .unwrap(),
            vec![p.page.page_id as u8; 8]
        );
    }
    for id in 3..=4 {
        drop(block_on(replicas.initialize(&page(id), &key(), &[id as u8; 8])).unwrap());
    }
    block_on(c.publish(&s, token, 2, &scope, 2, &[2], vec![record(2, [3, 4])])).unwrap();
    assert!(block_on(replicas.evict(&page(1), &file)).is_err());
    drop(cold);
    for id in 1..=2 {
        block_on(replicas.evict(&page(id), &file)).unwrap();
    }
    s.close(token, 3).unwrap();
    assert_eq!(s.retained_bytes(), 0);
}
#[test]
fn anchor_is_kept_and_only_old_terminal_is_released() {
    let (replicas, s, _scheduler, scope) = fixture();
    for id in 5..=6 {
        drop(block_on(replicas.initialize(&page(id), &key(), &[id as u8; 8])).unwrap());
    }
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(
        &s,
        token,
        0,
        &scope,
        5,
        &[4, 5],
        vec![record(4, [1, 2]), record(5, [3, 4])],
    ))
    .unwrap();
    block_on(c.publish(
        &s,
        token,
        1,
        &scope,
        6,
        &[6],
        vec![record(4, [1, 2]), record(6, [5, 6])],
    ))
    .unwrap();
    assert_eq!(s.retained_pages(), 4);
    for id in 3..=4 {
        block_on(replicas.evict(&page(id), &key())).unwrap();
    }
    assert!(block_on(replicas.evict(&page(1), &key())).is_err());
    s.close(token, 2).unwrap();
    assert_eq!(s.retained_bytes(), 0);
}
#[test]
fn explicit_binding_rejects_wrong_content_even_for_complete_replacement() {
    let (_, s, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(&s, token, 0, &scope, 1, &[1], vec![record(1, [1, 2])])).unwrap();
    let bytes = s.retained_bytes();
    for which in 0..5 {
        let mut record = record(2, [3, 4]);
        let p = &mut record.fields[0].pages[0];
        match which {
            0 => p.page.parameter = "other".into(),
            1 => p.page.revision = "other".into(),
            2 => p.page.schema = "other".into(),
            3 => p.page.component = "other".into(),
            _ => p.replica.layout = "other".into()}
        assert!(
            block_on(c.publish(&s, token, 1, &scope, 2, &[2], vec![record]))
                .unwrap_err()
                .to_string()
                .contains("content/layout binding")
        );
        assert_eq!(s.retained_bytes(), bytes);
    }
    s.close(token, 1).unwrap();
}

#[test]
fn restore_selects_common_endpoint_from_the_held_generation() {
    use omni_flow_data_flow_v2::global_param::checkpoint::restore::*;
    let (_, store, _scheduler, scope) = fixture();
    let token = store.open().unwrap();
    let checkpoint = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(checkpoint.publish(
        &store,
        token,
        0,
        &scope,
        8,
        &[4, 8],
        vec![record(4, [1, 2]), record(8, [3, 4])],
    ))
    .unwrap();
    let held = block_on(checkpoint.borrow(&store, token, scope)).unwrap();
    let mut members = vec![];
    for (field, rank, kind) in [
        ("state", 0, RestoreKind::Checkpoint),
        ("conv", 1, RestoreKind::Checkpoint),
        ("prefix", 0, RestoreKind::Prefix),
    ] {
        members.push(RestoreMember {
            key: ComponentKey {
                field: field.into(),
                rank},
            kind,
            optional: false});
    }
    let restore = RestoreContract::new(members).unwrap();
    for (limit, prefix_end, expected) in [
        (100, 100, Some(8)),
        (8, 7, Some(4)),
        (3, 100, None),
        (8, 0, None),
    ] {
        let other = [RestoreEvidence {
            key: ComponentKey {
                field: "prefix".into(),
                rank: 0},
            coverage: RestoreCoverage::Prefix { end: prefix_end }}];
        let selected = checkpoint
            .select_restore(&held, limit, &restore, &other)
            .unwrap();
        assert_eq!(selected.as_ref().map(|record| record.end), expected);
        let reader = checkpoint
            .select_reader(&held, limit, &restore, &other)
            .unwrap();
        assert_eq!(
            reader.as_ref().map(|r| r.checkpoint().unwrap().end),
            expected
        );
        if let Some(reader) = reader {
            assert_eq!(
                reader.identity().unwrap().version,
                held.identity().unwrap().version
            );
        }
        if let Some(record) = selected {
            assert_eq!(record.fields.len(), 2);
        }
    }
    // Closing the mutable session must not invalidate this acquired version.
    store.close(token, 1).unwrap();
    let other = [RestoreEvidence {
        key: ComponentKey {
            field: "prefix".into(),
            rank: 0},
        coverage: RestoreCoverage::Prefix { end: 8 }}];
    assert_eq!(
        checkpoint
            .select_restore(&held, 8, &restore, &other)
            .unwrap()
            .unwrap()
            .fields[0]
            .pages
            .len(),
        1
    );
}

#[test]
fn selected_reader_does_not_pin_replaced_unrelated_terminal() {
    let (replicas, s, _scheduler, scope) = fixture();
    for id in 5..=6 {
        drop(block_on(replicas.initialize(&page(id), &key(), &[id as u8; 8])).unwrap());
    }
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(
        &s,
        token,
        0,
        &scope,
        6,
        &[4, 6],
        vec![record(4, [1, 2]), record(6, [3, 4])],
    ))
    .unwrap();
    let all = block_on(c.borrow(&s, token, scope.clone())).unwrap();
    let selected = c.reader_at(&all, 4).unwrap();
    assert!(c.reader_at(&all, 5).is_err());
    drop(all);
    block_on(c.publish(
        &s,
        token,
        1,
        &scope,
        7,
        &[7],
        vec![record(4, [1, 2]), record(7, [5, 6])],
    ))
    .unwrap();
    assert_eq!(
        s.retained_pages(),
        4,
        "selected anchor must not retain old terminal pages"
    );
    for id in 3..=4 {
        block_on(replicas.evict(&page(id), &key())).unwrap();
    }
    s.close(token, 2).unwrap();
    assert_eq!(s.retained_pages(), 2);
    assert_eq!(selected.identity().unwrap().version, 1);
    assert_eq!(selected.checkpoint().unwrap().end, 4);
    for id in 5..=6 {
        block_on(replicas.evict(&page(id), &key())).unwrap();
    }
    assert!(block_on(replicas.evict(&page(1), &key())).is_err());
    drop(selected);
    assert_eq!(s.retained_bytes(), 0);
    assert!(!s.active());
    block_on(replicas.evict(&page(1), &key())).unwrap();
}

#[test]
fn selected_reader_rebases_variable_field_ranges_and_checks_cancellation() {
    let (replicas, s, scheduler, scope) = fixture();
    for id in 5..=6 {
        drop(block_on(replicas.initialize(&page(id), &key(), &[id as u8; 8])).unwrap());
    }
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::PreserveContent);
    let mut first = record(1, [1, 3]);
    first.fields[0].pages.push(PageRef {
        page: page(2),
        replica: key()});
    let mut second = record(2, [4, 5]);
    second.fields[1].pages.push(PageRef {
        page: page(6),
        replica: key()});
    block_on(c.publish(&s, token, 0, &scope, 2, &[1, 2], vec![first, second])).unwrap();
    let all = block_on(c.borrow(&s, token, scope.clone())).unwrap();
    let selected = c.reader_at(&all, 2).unwrap();
    drop(all);
    s.close(token, 1).unwrap();
    assert_eq!(s.retained_pages(), 3);
    let record = selected.checkpoint().unwrap();
    let mut ids = record
        .fields
        .iter()
        .flat_map(|field| field.pages.iter().map(|p| p.page.page_id))
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(ids, [4, 5, 6]);
    for id in 1..=3 {
        block_on(replicas.evict(&page(id), &key())).unwrap();
    }
    scheduler
        .cancel_request(scope.owner(), scope.request())
        .unwrap();
    assert!(selected.checkpoint().is_err());
    assert!(selected.identity().is_err());
    assert!(block_on(replicas.evict(&page(4), &key())).is_err());
    drop(selected);
    assert_eq!(s.retained_bytes(), 0);
    assert!(!s.active());
    block_on(replicas.evict(&page(4), &key())).unwrap();
}

#[test]
fn borrow_selected_drops_temporary_reader_on_hit_miss_and_error() {
    use omni_flow_data_flow_v2::global_param::checkpoint::restore::*;
    let (replicas, s, _scheduler, scope) = fixture();
    let token = s.open().unwrap();
    let c = contract(RetentionPolicy::interval(4, true).unwrap());
    block_on(c.publish(
        &s,
        token,
        0,
        &scope,
        6,
        &[4, 6],
        vec![record(4, [1, 2]), record(6, [3, 4])],
    ))
    .unwrap();
    let restore = RestoreContract::new(vec![
        RestoreMember {
            key: ComponentKey {
                field: "state".into(),
                rank: 0},
            kind: RestoreKind::Checkpoint,
            optional: false},
        RestoreMember {
            key: ComponentKey {
                field: "conv".into(),
                rank: 1},
            kind: RestoreKind::Checkpoint,
            optional: false},
    ])
    .unwrap();
    assert!(
        block_on(c.borrow_selected(&s, token, scope.clone(), 3, &restore, &[]))
            .unwrap()
            .is_none()
    );
    let wrong = RestoreContract::new(vec![RestoreMember {
        key: ComponentKey {
            field: "wrong".into(),
            rank: 0},
        kind: RestoreKind::Checkpoint,
        optional: false}])
    .unwrap();
    assert!(block_on(c.borrow_selected(&s, token, scope.clone(), 6, &wrong, &[])).is_err());
    let reader = block_on(c.borrow_selected(&s, token, scope, 5, &restore, &[]))
        .unwrap()
        .unwrap();
    s.close(token, 1).unwrap();
    assert_eq!(s.retained_pages(), 2);
    assert_eq!(reader.checkpoint().unwrap().end, 4);
    for id in 3..=4 {
        block_on(replicas.evict(&page(id), &key())).unwrap();
    }
    drop(reader);
    assert_eq!(s.retained_bytes(), 0);
    assert!(!s.active());
}
