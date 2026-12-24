use omni_flow_control::protocol::{ids::root_lease_id, make_lease_seal, LeaseOutcome, RequestKey};
use omni_flow_control::runtime::{
    leases::LeaseRegistry,
    predecessor::{Milestone as M, PredecessorLedger},
    work::WorkLedger,
};
fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|s| s.to_string()).collect()
}
#[test]
fn all_cross_peer_completion_orders_preserve_causal_barrier() {
    let records = [
        ("root-to-a", vec!["a"], vec!["root"]),
        ("a-to-b", vec!["b"], vec!["a"]),
        ("b-done", vec![], vec!["b"]),
    ];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut ledger = WorkLedger::new("root", 100, 100).unwrap();
        for (i, index) in order.into_iter().enumerate() {
            let (id, opened, closed) = &records[index];
            assert!(ledger.apply(id, strings(opened), strings(closed)).unwrap());
            assert_eq!(ledger.idle(), i == 2);
            assert!(!ledger.apply(id, strings(opened), strings(closed)).unwrap());
        }
    }
}
#[test]
fn capacity_rejection_is_atomic_and_replays_survive_full_capacity() {
    let mut ledger = WorkLedger::new("root", 2, 1).unwrap();
    ledger.apply("one", strings(&["a"]), vec![]).unwrap();
    assert!(ledger
        .apply("two", strings(&["b"]), strings(&["root", "a"]))
        .is_err());
    assert_eq!(ledger.pending().len(), 2);
    assert!(!ledger.root_closed());
    assert!(!ledger.apply("one", strings(&["a", "a"]), vec![]).unwrap());
    assert!(ledger.apply("one", strings(&["b"]), vec![]).is_err());
}
#[test]
fn overlapping_batch_settles_each_identity_without_overcounting_capacity() {
    let mut ledger = WorkLedger::new("root", 3, 8).unwrap();
    ledger.apply("early", vec![], strings(&["b"])).unwrap();
    assert!(ledger.unknown_closed().contains("b"));
    let opened = strings(&["a", "b", "a"]);
    let closed = strings(&["root", "a"]);
    assert!(ledger.apply("join", opened, closed).unwrap());
    assert!(ledger.idle());
    assert!(!ledger.apply("join", strings(&["b", "a"]), strings(&["a", "root"])).unwrap());
    let before = ledger.snapshot();
    assert!(ledger.apply("excess", vec![], strings(&["new"])).is_err());
    assert_eq!(ledger.snapshot(), before);
}
#[test]
fn predecessor_waits_on_explicit_identity_and_releases_facets_in_arrival_order() {
    let mut ledger = PredecessorLedger::new();
    assert!(ledger
        .admit("third", Some("unknown"), M::ContributionCommitted, 3)
        .unwrap()
        .is_none());
    assert!(ledger
        .admit("second", Some("unknown"), M::ActivationSettled, 2)
        .unwrap()
        .is_none());
    assert_eq!(
        ledger
            .admit("first", None, M::ActivationSettled, 1)
            .unwrap(),
        Some(1)
    );
    assert!(ledger.mark("unrelated", M::ActivationSettled).is_empty());
    assert_eq!(ledger.mark("unknown", M::ContributionCommitted), vec![3]);
    assert_eq!(ledger.mark("unknown", M::ActivationSettled), vec![2]);
    assert!(ledger.mark("unknown", M::Observed).is_empty());
    assert_eq!(ledger.milestone("unknown"), Some(M::ActivationSettled));
    ledger.close().unwrap();
    assert!(ledger.admit("later", None, M::Observed, 4).is_err());
}
#[test]
fn cancellation_settles_pending_in_global_arrival_order() {
    let mut ledger = PredecessorLedger::new();
    ledger
        .admit("x", Some("a"), M::ActivationSettled, 0)
        .unwrap();
    ledger
        .admit("y", Some("b"), M::ActivationSettled, 1)
        .unwrap();
    ledger
        .admit("z", Some("a"), M::ActivationSettled, 2)
        .unwrap();
    assert_eq!(ledger.settle_all(M::ActivationSettled), vec![0, 1, 2]);
    assert!(ledger.is_empty());
}
#[test]
fn lease_out_of_order_children_do_not_close_root_early() {
    let r = RequestKey::new("s", "g").unwrap();
    let mut registry = LeaseRegistry::new();
    let root = root_lease_id(&r, "scope", "occ", "slot");
    let seal = |id: &str, children: Vec<String>| {
        make_lease_seal(
            r.clone(),
            "scope".into(),
            "occ".into(),
            "slot".into(),
            id.into(),
            children,
            LeaseOutcome::Success,
            None,
        )
        .unwrap()
    };
    registry.seal(seal("child-a", vec![])).unwrap();
    registry
        .seal(seal(&root, strings(&["child-a", "child-b"])))
        .unwrap();
    assert!(!registry.scope_slot_resolved("scope", "occ", "slot", Some(&r)));
    registry
        .seal(seal("child-b", strings(&["grandchild"])))
        .unwrap();
    assert_eq!(
        registry.seal(seal("grandchild", vec![])).unwrap(),
        strings(&["grandchild", "child-b", &root])
    );
    assert!(registry.scope_slot_resolved("scope", "occ", "slot", Some(&r)));
    assert!(registry
        .seal(seal("child-b", strings(&["grandchild"])))
        .unwrap()
        .is_empty());
    assert!(registry.seal(seal("child-b", vec![])).is_err());
    assert_eq!(registry.discard_request(&r), 4);
    assert!(registry.is_empty());
}
#[test]
fn canonical_root_cannot_become_child_and_cross_request_metadata_is_rejected() {
    let r = RequestKey::new("s", "g").unwrap();
    let mut registry = LeaseRegistry::new();
    let root = root_lease_id(&r, "scope", "occ", "slot");
    let seal = make_lease_seal(
        r.clone(),
        "scope".into(),
        "occ".into(),
        "slot".into(),
        "child".into(),
        vec![root],
        LeaseOutcome::Success,
        None,
    )
    .unwrap();
    assert!(registry.seal(seal).is_err());
    let other = RequestKey::new("s2", "g").unwrap();
    let seal = make_lease_seal(
        other,
        "scope".into(),
        "occ".into(),
        "slot".into(),
        "child".into(),
        vec![],
        LeaseOutcome::Success,
        None,
    )
    .unwrap();
    assert!(registry.seal(seal).is_err());
}

#[test]
fn removing_ready_successor_does_not_reorder_remaining_cancellation() {
    let mut ledger = PredecessorLedger::new();
    for (id, pred, value) in [("a", "p", 0), ("b", "q", 1), ("c", "r", 2), ("d", "q", 3)] {
        ledger
            .admit(id, Some(pred), M::ActivationSettled, value)
            .unwrap();
    }
    assert_eq!(ledger.mark("p", M::ActivationSettled), vec![0]);
    assert_eq!(
        ledger.pending_values().copied().collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert_eq!(ledger.settle_all(M::ActivationSettled), vec![1, 2, 3]);
}
#[test]
fn terminal_cancel_promotes_error_and_first_error_is_stable() {
    use omni_flow_control::protocol::{ResultKind, TerminalStatus};
    use omni_flow_control::runtime::activity::GraphLifecycle;
    let mut life = GraphLifecycle::new(RequestKey::new("s", "g").unwrap());
    life.activity.acquire("forward", 1).unwrap();
    life.close_source();
    assert!(life.fail("first".into(), None));
    assert!(!life.fail("second".into(), None));
    assert_eq!(life.terminal_error(), Some("first"));
    assert!(life.cancel("stop".into()));
    assert!(!life.cancel("later".into()));
    assert!(life.settle_if_idle().unwrap().is_none());
    life.activity.release("forward", 1).unwrap();
    let settled = life.settle_if_idle().unwrap().unwrap();
    assert_eq!(settled.terminal_status, TerminalStatus::Cancelled);
    assert_eq!(settled.terminal_result.kind, ResultKind::Error);
    assert_eq!(life.results.results().len(), 1);
    assert_eq!(settled.terminal_result.data["cancelled"], true);
    assert!(!life.fail("late".into(), None));
    assert!(!life.cancel("late".into()));
    assert_eq!(
        life.settle_if_idle().unwrap().unwrap().terminal_result,
        settled.terminal_result
    );
}
#[test]
fn result_owner_sequences_replays_and_freezes_success_exactly_once() {
    use omni_flow_control::protocol::{make_result, ResultKind, TerminalStatus};
    use omni_flow_control::runtime::activity::ResultStream;
    let request = RequestKey::new("s", "g").unwrap();
    let mut stream = ResultStream::new(request.clone());
    let event = make_result(request, 200, ResultKind::Wait, serde_json::Map::new(), None).unwrap();
    assert_eq!(stream.accept(event.clone(), false).unwrap().sequence, 0);
    assert_eq!(stream.accept(event.clone(), false).unwrap().sequence, 0);
    stream.begin_closing();
    assert!(stream
        .emit(ResultKind::Wait, serde_json::Map::new(), None)
        .is_err());
    let finish = stream
        .reserve_finish(TerminalStatus::Succeeded, None)
        .unwrap();
    assert_eq!(stream.results().len(), 1);
    assert_eq!(stream.commit_finish(finish.clone()).unwrap(), finish);
    assert_eq!(stream.commit_finish(finish.clone()).unwrap(), finish);
    assert_eq!(stream.results().len(), 2);
    assert!(stream.finished());
    assert_eq!(stream.accept(event, false).unwrap().sequence, 0);
}
