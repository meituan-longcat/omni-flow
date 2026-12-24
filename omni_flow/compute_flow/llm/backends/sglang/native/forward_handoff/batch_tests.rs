//! Projection tests are metadata-only. They do not stand in for real guard IO.
//! The ignored integration gate below uses actual RpcClient/WorkerGuard owners
//! from a live original fixture; it is never replaced by fake lease state.
use super::*;

fn row(begin: usize, count: usize) -> RowProjection {
    let first = begin / 2;
    let stop = (begin + count).div_ceil(2);
    let slots = (first..stop).map(|n| u32::try_from(n).unwrap().checked_add(10).unwrap()).collect::<Vec<_>>();
    RowProjection {begin, count, expected_end: begin, page_size: 2, rank: 0,
        device: "cpu".into(), engine_slots: SlotSlice {first_page: first, slots: slots.clone()},
        spans: vec![SpanProjection {first_page: 0, page_count: stop,
            slots: SlotSlice {first_page: first, slots}, rank: 0, device: "cpu".into(), publishable: true}],
        workspace_tail_slots: Vec::new()}
}

#[test]
fn signed_slot_projection_checks_uint32_bounds() {
    assert_eq!(SlotSlice::from_indices(7, [0, u32::MAX as i128]).unwrap(),
        SlotSlice {first_page: 7, slots: vec![0, u32::MAX]});
    for value in [-1, u32::MAX as i128 + 1, i128::MAX] {
        assert_eq!(SlotSlice::from_indices(7, [value]), Err(ProjectionError::SlotBounds));
    }
}

#[test]
fn decode_and_prefill_keep_exact_selected_page_ranges() {
    for (begin, count) in [(0, 1), (3, 1), (0, 9), (3, 6)] {
        let input = row(begin, count);
        let selected = plan_row(&input, |_| false).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].first_page, begin / 2);
        assert_eq!(selected[0].end, begin + count);
        assert_eq!(selected[0].slots, input.engine_slots.slots);
    }
}

#[test]
fn metadata_mutations_are_rechecked_instead_of_cached() {
    let original = row(3, 1);
    for mutation in 0..5 {
        let mut input = original.clone();
        match mutation {
            0 => input.engine_slots.slots[0] += 1,
            1 => input.spans[0].slots.slots[0] += 1,
            2 => input.spans[0].rank += 1,
            3 => input.spans[0].device = "cuda:0".into(),
            _ => input.expected_end += 1,
        }
        assert_eq!(plan_row(&input, |_| false), Err(ProjectionError::AuthorityChanged));
    }
    assert!(plan_row(&original, |_| false).is_ok());
}

#[test]
fn rejected_projection_diagnostics_report_coordinates_without_slot_contents() {
    let mut input=row(3,1);
    input.expected_end=0;
    input.engine_slots.slots[0]=987654321;
    assert_eq!(plan_row(&input, |_|false),Err(ProjectionError::AuthorityChanged));
    let diagnostic=projection_diagnostic(&input);
    assert!(diagnostic.contains("begin=3, count=1, accepted_end=0"));
    assert!(diagnostic.contains("slots_match=false"));
    assert!(!diagnostic.contains("987654321"));
    input.page_size=0;
    assert!(projection_diagnostic(&input).contains("first_page=None"));
}

#[test]
fn all_selected_spans_cover_contiguously_without_duplicates_or_gaps() {
    let mut input = row(1, 4);
    input.spans = vec![
        SpanProjection {first_page: 0, page_count: 1,
            slots: SlotSlice {first_page: 0, slots: vec![10]}, rank: 0, device: "cpu".into(), publishable: true},
        SpanProjection {first_page: 1, page_count: 2,
            slots: SlotSlice {first_page: 1, slots: vec![11, 12]}, rank: 0, device: "cpu".into(), publishable: true},
    ];
    let selected = plan_row(&input, |_| false).unwrap();
    assert_eq!(selected.iter().map(|s| (s.span, s.first_page, s.end)).collect::<Vec<_>>(),
        vec![(0, 0, 2), (1, 1, 5)]);
    input.spans[1].first_page = 2;
    input.spans[1].slots = SlotSlice {first_page: 2, slots: vec![12]};
    assert_eq!(plan_row(&input, |_| false), Err(ProjectionError::AuthorityChanged));
}

#[test]
fn nonpublishable_recorded_is_checked_but_not_a_token_write() {
    let mut input = row(1, 1);
    input.spans.push(SpanProjection {first_page: 50, page_count: 1,
        slots: SlotSlice {first_page: 0, slots: vec![]}, rank: 9,
        device: "independent-state-device".into(), publishable: false});
    let mut checked = Vec::new();
    assert_eq!(plan_row(&input, |span| {checked.push(span); false}).unwrap().len(), 1);
    assert_eq!(checked, vec![0, 1]);
    assert_eq!(plan_row(&input, |span| span == 1), Err(ProjectionError::StateRetired));
    assert_eq!(plan_row(&input, |span| span == 0), Err(ProjectionError::WriterRetired));
}

#[test]
fn unselected_publishable_span_has_no_recorded_preflight() {
    let mut input = row(0, 1);
    input.spans.push(SpanProjection {first_page: 8, page_count: 1,
        slots: SlotSlice {first_page: 0, slots: vec![]}, rank: 99,
        device: "other".into(), publishable: true});
    let mut checked = Vec::new();
    assert_eq!(plan_row(&input, |span| {checked.push(span); false}).unwrap().len(), 1);
    assert_eq!(checked, vec![0]);
    // Binding is a separate operation and still visits this span. This test
    // makes no claim about a resource fence or actual guard state.
}

#[test]
fn empty_rows_do_not_touch_guards_and_bad_bounds_fail() {
    let mut empty = row(0, 0);
    empty.page_size = 0;
    assert!(plan_row(&empty, |_| panic!("zero-count row touched a guard")).unwrap().is_empty());
    let mut overflow = row(0, 1);
    overflow.begin = usize::MAX;
    overflow.expected_end = usize::MAX;
    assert_eq!(plan_row(&overflow, |_| false), Err(ProjectionError::Bounds));
}

#[derive(serde::Deserialize)]
struct ActualWorker {
    authority: String, ticket: String, capabilities: String, pools: Vec<String>,
    rank: u32, ordinal: u32, sequence_has_history: bool, import_lease: bool,
}
#[derive(serde::Deserialize)]
struct ActualFixture {
    socket: String, page_size: usize, workers: Vec<ActualWorker>,
}

/// The fixture driver MUST retain its original producers/parents until this
/// binary exits, then perform their original terminal/cancel/drain. It supplies
/// two host worker descriptors from test_native_client.kv_fixture, not invented
/// tickets. This ignored gate starts no daemon and changes no installed module.
#[test]
#[ignore = "requires live original MM fixture manifest and exclusive test token"]
fn actual_partial_bind_keeps_current_row_owners_without_completed_write_ledger() {
    use std::{path::Path, sync::Arc};
    let path = std::env::var("OMNI_FLOW_FORWARD_BATCH_FIXTURE").expect("real fixture manifest required");
    let fixture: ActualFixture = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(fixture.workers.len(), 2);
    assert!(fixture.page_size > 0);
    pyo3::prepare_freethreaded_python();
    let client = crate::client::Client {
        inner: Arc::new(omni_flow_data_flow_v2::sdk::RpcClient::connect(Path::new(&fixture.socket), Default::default()).unwrap()),
        completions: Arc::default(), streams: Default::default(), retained_forwards: Arc::default(),
    };
    let guards = fixture.workers.iter().map(|w| client.forward_worker_guard_impl(
        w.authority.clone(), w.ticket.clone(), w.capabilities.clone(), w.pools.clone(),
        w.rank, w.ordinal, true, w.sequence_has_history, w.import_lease, None).unwrap()).collect::<Vec<_>>();
    omni_native_runtime::task::block_on(async {
        for guard in &guards {guard.prepare_owned().await.unwrap();}
    });
    // A stream mismatch is native bounded state validation; no forged IO state.
    bind_stream_state(&mut guards[1].inner.state.lock(), Some(1)).unwrap();
    let slots = guards[0].inner.state.lock().slots.clone();
    assert!(!slots.is_empty());
    let projection = RowProjection {begin: 0, count: 1, expected_end: 0,
        page_size: fixture.page_size, rank: fixture.workers[0].rank, device: "cpu".into(),
        engine_slots: SlotSlice {first_page: 0, slots: slots[..1].to_vec()},
        spans: vec![
            SpanProjection {first_page: 0, page_count: slots.len(),
                slots: SlotSlice {first_page: 0, slots: slots[..1].to_vec()},
                rank: fixture.workers[0].rank, device: "cpu".into(), publishable: true},
            SpanProjection {first_page: 0, page_count: 0,
                slots: SlotSlice {first_page: 0, slots: vec![]},
                rank: fixture.workers[1].rank, device: "cpu".into(), publishable: false},
        ],
        workspace_tail_slots: Vec::new()};
    let row = WorkerRow {projection, guards: guards.clone()};
    let mut invalid = row.clone();
    invalid.projection.expected_end += 1;
    let rejected = match preflight_workers(vec![row.clone(), invalid]) {
        Err(failure) => failure, Ok(_) => panic!("last-row cursor change was accepted"),
    };
    assert_eq!(rejected.row, 1);
    assert_eq!(rejected.error, ProjectionError::AuthorityChanged);
    assert_eq!(guards[0].inner.state.lock().stream, None,
        "a later metadata failure must not bind the earlier ready worker");
    assert_eq!(rejected.rows.len(), 2, "validation failure must retain original handles");
    let prepared = match preflight_workers(vec![row]) {
        Ok(batch) => batch, Err(error) => panic!("real guard preflight: {:?}", error.error),
    };
    let failure = match prepared.bind(vec![vec![None, None]]) {
        Err(failure) => failure, Ok(_) => panic!("changed stream unexpectedly bound"),
    };
    assert_eq!(failure.error, BindFailureKind::Guard(BindStreamError::StreamChanged));
    assert!(failure.progress.completed_rows.is_empty());
    assert_eq!(failure.progress.bound, vec![Binding {row: 0, span: 0, stream: 0}]);
    assert_eq!(failure.attempted, Some(Binding {row: 0, span: 1, stream: 0}));
    assert_eq!(failure.batch.rows[0].selected.len(), 1, "planned writes are not completed-write drain authority");
    for (index, original) in guards.iter().enumerate() {
        assert!(Arc::ptr_eq(&original.inner, &failure.batch.rows[0].row.guards[index].inner));
    }
    assert_eq!(guards[0].inner.state.lock().stream, Some(0));
    assert_eq!(guards[1].inner.state.lock().stream, Some(1), "failed bind cannot rewind the original stream");
    // Exercise real original record/drain, without relying on completed writes.
    pyo3::Python::with_gil(|py| {
        for guard in &guards {guard.record_completion(py, None).unwrap();}
    });
    omni_native_runtime::task::block_on(async {
        for guard in &guards {guard.drain_owned(true).await.unwrap();}
    });
    for guard in &guards {assert!(guard.inner.state.lock().closed);}
}

#[test]
fn plan_row_allows_trailing_workspace_slots_without_creating_publishable_write() {
    let mut input = RowProjection {
        begin: 2,
        count: 4,
        expected_end: 2,
        page_size: 2,
        rank: 0,
        device: "cpu".into(),
        engine_slots: SlotSlice {first_page: 1, slots: vec![11, 90]},
        spans: vec![SpanProjection {
            first_page: 0,
            page_count: 2,
            slots: SlotSlice {first_page: 1, slots: vec![11]},
            rank: 0,
            device: "cpu".into(),
            publishable: true,
        }],
        workspace_tail_slots: vec![90, 91],
    };
    let selected = plan_row(&input, |_| false).unwrap();
    assert_eq!(selected, vec![SelectedWrite {span: 0, first_page: 1, end: 4, slots: vec![11]}]);
    input.engine_slots.slots[1] = 99;
    assert_eq!(plan_row(&input, |_| false), Err(ProjectionError::AuthorityChanged));
}
