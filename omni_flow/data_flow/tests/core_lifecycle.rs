use omni_flow_data_flow_v2::core::lifecycle::*;

fn journal() -> ClientState {
    ClientState::new([1; 16], Limits { requests: 4, operations_per_request: 4, batch: 4 }).unwrap()
}
fn spec(sequence: u64) -> OperationSpec { OperationSpec { sequence, digest: [sequence as u8; 32] } }
fn stage(j: &mut ClientState, events: &[Event]) {
    for event in events { j.apply(1, 0, *event).unwrap(); }
}
fn status(j: &ClientState) -> Snapshot { j.poll(1, &[0]).unwrap()[0] }

#[test]
fn execution_reducer_requires_real_fences_and_never_releases_unknown_work() {
    let mut execution = ExecutionState::new();
    for event in [Event::Reserve, Event::Launch] { execution.apply(event, false).unwrap(); }
    assert!(execution.apply(Event::CommitConfirmed, false).is_err());
    assert_eq!(execution.snapshot(false).progress, Progress::InFlight);
    execution.apply(Event::Fence, false).unwrap();
    assert!(execution.apply(Event::CapacityUnavailable, false).is_err());
    execution.apply(Event::BeginCommit, false).unwrap();
    execution.apply(Event::CompletionUnknown, true).unwrap();
    assert_eq!(execution.snapshot(true).progress, Progress::Quarantined);
    assert!(!execution.snapshot(true).progress.terminal());
    assert!(execution.acknowledge(true).is_err());
    assert!(execution.apply(Event::Reserve, true).is_err());
    assert!(execution.apply(Event::AbortConfirmed, true).is_err());
    // Only explicit live-process reconciliation can resolve this state, and
    // cancelling a possibly committed operation cannot change its outcome.
    execution.apply(Event::ReconciledCommitted, true).unwrap();
    assert_eq!(execution.snapshot(true).progress, Progress::Committed);
    execution.acknowledge(true).unwrap();
}

#[test]
fn batch_transition_preflight_has_no_partial_events_or_operations() {
    let mut j = journal(); j.submit_batch(1, &[spec(0),spec(1)]).unwrap();
    let step = |operation, events| Transition { operation, events };
    for transitions in [
        vec![step(0,vec![Event::Reserve,Event::Launch]),step(1,vec![Event::Fence])],
        vec![step(0,vec![Event::Reserve]),step(0,vec![Event::Launch])],
        vec![step(0,vec![])], vec![step(0,vec![Event::Reserve;5])], vec![],
    ] {
        assert!(j.prepare(&Command::ApplyBatch { request:1, transitions }).is_err());
        assert!(j.poll(1,&[0,1]).unwrap().iter().all(|s| s.progress == Progress::WaitingCapacity));
    }
    j.prepare(&Command::ApplyBatch { request:1, transitions: vec![
        step(0,vec![Event::Reserve,Event::Launch]),step(1,vec![Event::Reserve,Event::Launch])]
    }).unwrap().commit();
    assert!(j.poll(1,&[0,1]).unwrap().iter().all(|s| s.progress == Progress::InFlight));
}

#[test]
fn capacity_deferral_is_not_available_after_fence_or_unknown_io() {
    let mut j = journal(); j.submit_batch(1, &[spec(0)]).unwrap();
    stage(&mut j, &[Event::Reserve, Event::Launch, Event::CapacityUnavailable]);
    assert_eq!(status(&j).progress, Progress::WaitingCapacity);
    stage(&mut j, &[Event::Reserve, Event::Launch, Event::Fence]);
    assert!(j.apply(1,0,Event::CapacityUnavailable).is_err());
    stage(&mut j, &[Event::CompletionUnknown]);
    assert!(j.apply(1,0,Event::CapacityUnavailable).is_err());
    assert_eq!(status(&j).progress, Progress::Quarantined);
}

#[test]
fn cancellation_during_confirmed_reservation_failure_cannot_return_to_waiting() {
    let mut j = journal(); j.submit_batch(1, &[spec(0)]).unwrap();
    stage(&mut j, &[Event::Reserve, Event::Launch]); j.cancel(1).unwrap();
    stage(&mut j, &[Event::CapacityUnavailable]);
    assert_eq!(status(&j).progress, Progress::Cancelled);
    assert!(j.apply(1,0,Event::Reserve).is_err());
}

#[test]
fn prepared_commands_require_commit_and_identical_replay_is_unchanged() {
    let mut j = journal();
    let command = Command::Submit { request: 1, batch: vec![spec(0)] };
    assert!(j.prepare(&command).unwrap().changed()); // dropped without commit
    assert!(j.poll(1, &[0]).is_err());
    j.prepare(&command).unwrap().commit();
    assert!(!j.prepare(&command).unwrap().changed());
    assert!(j.prepare(&Command::Cancel { request: 1 }).unwrap().changed());
    assert_eq!(status(&j).progress, Progress::WaitingCapacity);
    j.prepare(&Command::Cancel { request: 1 }).unwrap().commit();
    assert_eq!(status(&j).progress, Progress::Cancelled);
    assert!(!j.prepare(&Command::Cancel { request: 1 }).unwrap().changed());
}

#[test]
fn request_scoped_preflight_preserves_whole_owner_capacity_and_retirement() {
    let mut j = journal();
    for request in 1..=4 {
        j.prepare(&Command::Submit { request, batch: vec![spec(0)] }).unwrap().commit();
    }
    assert!(j.prepare(&Command::Submit { request: 5, batch: vec![spec(0)] }).is_err());
    assert!(j.prepare(&Command::Cancel { request: 5 }).is_err());
    j.prepare(&Command::Submit { request: 1, batch: vec![spec(1)] }).unwrap().commit();
    assert!(j.prepare(&Command::Retire { through: 4 }).is_err());
    j.prepare(&Command::Cancel { request: 1 }).unwrap().commit();
    j.prepare(&Command::Acknowledge { request: 1, operations: vec![0,1] }).unwrap().commit();
    j.prepare(&Command::ReleaseConfirmed { request: 1 }).unwrap().commit();
    j.prepare(&Command::Retire { through: 1 }).unwrap().commit();
    j.prepare(&Command::Submit { request: 5, batch: vec![spec(0)] }).unwrap().commit();
    assert!(j.prepare(&Command::Submit { request: 1, batch: vec![spec(0)] }).is_err());
}

#[test]
fn close_is_staged_and_preserves_inflight_until_actual_completion() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0), spec(1)]).unwrap();
    stage(&mut j, &[Event::Reserve, Event::Launch, Event::Fence, Event::BeginCommit]);
    assert!(j.prepare(&Command::Close).unwrap().changed());
    assert!(!j.closed());
    assert_eq!(status(&j).progress, Progress::MetadataPending);
    j.prepare(&Command::Close).unwrap().commit();
    assert!(j.closed());
    assert_eq!(status(&j).progress, Progress::MetadataPending);
    assert_eq!(j.poll(1, &[1]).unwrap()[0].progress, Progress::Cancelled);
    assert!(!j.prepare(&Command::Close).unwrap().changed());
    j.prepare(&Command::Apply { request: 1, operation: 0, event: Event::CommitConfirmed }).unwrap().commit();
    assert_eq!(status(&j).progress, Progress::Committed);
}

#[test]
fn poll_and_retries_never_reserve_or_repeat_work() {
    let mut j = journal();
    let first = j.submit_batch(1, &[spec(0), spec(1)]).unwrap();
    for _ in 0..1000 {
        assert_eq!(j.poll(1, &[0, 1]).unwrap(), first);
        assert_eq!(j.submit_batch(1, &[spec(0), spec(1)]).unwrap(), first);
    }
    j.apply(1, 0, Event::Reserve).unwrap();
    assert_eq!(j.submit_batch(1, &[spec(0)]).unwrap()[0].progress, Progress::Reserved);
}

#[test]
fn malformed_or_overfull_batch_has_no_partial_admission() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    let changed = OperationSpec { sequence: 0, digest: [9; 32] };
    assert!(j.submit_batch(1, &[spec(1), changed]).is_err());
    assert!(j.poll(1, &[1]).is_err());
    assert!(j.submit_batch(1, &[spec(1), spec(1)]).is_err());
    assert!(j.poll(1, &[1]).is_err());
    assert!(j.submit_batch(1, &[spec(1), spec(2), spec(3), spec(4)]).is_err());
    assert!(j.poll(1, &[1]).is_err());
    assert_eq!(status(&j).progress, Progress::WaitingCapacity);
}

#[test]
fn cancel_before_submit_blocks_future_operations_but_not_other_requests() {
    let mut j = journal();
    j.cancel(1).unwrap();
    j.cancel(1).unwrap();
    assert!(j.submit_batch(1, &[spec(0)]).is_err());
    assert_eq!(j.submit_batch(2, &[spec(0)]).unwrap()[0].progress, Progress::WaitingCapacity);
}

#[test]
fn cancel_before_reserve_is_terminal_without_physical_work() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    j.cancel(1).unwrap();
    assert_eq!(status(&j).progress, Progress::Cancelled);
    assert!(j.apply(1, 0, Event::Reserve).is_err());
    assert!(j.submit_batch(1, &[spec(1)]).is_err());
    assert_eq!(j.submit_batch(1, &[spec(0)]).unwrap()[0], status(&j));
    j.acknowledge(1, &[0]).unwrap();
    j.release_confirmed(1).unwrap();
}

#[test]
fn reservation_cancel_prevents_launch_and_requires_confirmed_cleanup() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    stage(&mut j, &[Event::Reserve]);
    j.cancel(1).unwrap();
    assert_eq!(status(&j).progress, Progress::Reserved);
    assert!(j.apply(1, 0, Event::Launch).is_err());
    assert!(j.acknowledge(1, &[0]).is_err());
    assert!(j.release_confirmed(1).is_err());
    stage(&mut j, &[Event::AbortConfirmed]);
    assert_eq!(status(&j).progress, Progress::Cancelled);
}

#[test]
fn in_flight_cancel_drains_and_cannot_begin_new_commit() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    stage(&mut j, &[Event::Reserve, Event::Launch]);
    j.close();
    assert_eq!(status(&j).progress, Progress::InFlight);
    assert!(status(&j).cancel_requested);
    assert!(j.acknowledge(1, &[0]).is_err());
    stage(&mut j, &[Event::Fence]);
    assert!(j.apply(1, 0, Event::BeginCommit).is_err());
    stage(&mut j, &[Event::AbortConfirmed]);
    assert_eq!(status(&j).progress, Progress::Cancelled);
}

#[test]
fn lost_metadata_ack_and_cancel_never_roll_back_a_confirmed_commit() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    stage(&mut j, &[Event::Reserve, Event::Launch, Event::Fence, Event::BeginCommit]);
    j.cancel(1).unwrap();
    stage(&mut j, &[Event::CompletionUnknown]);
    assert_eq!(status(&j).progress, Progress::Quarantined);
    assert!(j.acknowledge(1, &[0]).is_err());
    assert!(j.release_confirmed(1).is_err());
    assert!(j.apply(1, 0, Event::AbortConfirmed).is_err());
    stage(&mut j, &[Event::ReconciledCommitted]);
    assert_eq!(status(&j).progress, Progress::Committed);
    assert!(status(&j).cancel_requested);
    assert!(j.apply(1, 0, Event::AbortConfirmed).is_err());
}

#[test]
fn unknown_dma_cannot_be_reconciled_as_a_manifest_commit() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    stage(&mut j, &[Event::Reserve, Event::Launch, Event::CompletionUnknown]);
    assert!(j.apply(1, 0, Event::ReconciledCommitted).is_err());
    stage(&mut j, &[Event::ReconciledAborted]);
    assert_eq!(status(&j).progress, Progress::Failed);
}

#[test]
fn owner_loss_preserves_queries_but_fences_all_new_admission() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    j.submit_batch(2, &[spec(0)]).unwrap();
    j.close(); j.close();
    assert_eq!(status(&j).progress, Progress::Cancelled);
    assert_eq!(j.poll(2, &[0]).unwrap()[0].progress, Progress::Cancelled);
    assert!(j.submit_batch(3, &[spec(0)]).is_err());
    assert!(j.submit_batch(2, &[spec(1)]).is_err());
    assert_eq!(j.incarnation(), [1; 16]);
}

#[test]
fn acknowledgements_are_atomic_and_quarantine_prevents_retirement() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0), spec(1)]).unwrap();
    stage(&mut j, &[Event::AbortConfirmed]);
    assert!(j.acknowledge(1, &[0, 99]).is_err());
    assert!(!status(&j).acknowledged);
    assert!(j.acknowledge(1, &[0, 1]).is_err());
    assert!(!status(&j).acknowledged);
    j.apply(1, 1, Event::Reserve).unwrap();
    j.apply(1, 1, Event::CompletionUnknown).unwrap();
    j.acknowledge(1, &[0]).unwrap();
    assert!(j.release_confirmed(1).is_err());
    assert!(j.retire_through(1).is_err());
}

#[test]
fn bounded_tombstones_backpressure_then_retire_without_replay_aba() {
    let mut j = ClientState::new([2; 16], Limits { requests: 1, operations_per_request: 1, batch: 1 }).unwrap();
    j.cancel(2).unwrap();
    assert!(j.cancel(3).is_err());
    assert!(j.submit_batch(3, &[spec(0)]).is_err());
    assert!(j.retire_through(2).is_err());
    j.release_confirmed(2).unwrap();
    j.retire_through(2).unwrap();
    assert!(j.submit_batch(1, &[spec(0)]).is_err()); // Unseen, but covered by watermark.
    assert!(j.submit_batch(2, &[spec(0)]).is_err());
    assert!(j.retire_through(1).is_err());
    j.submit_batch(3, &[spec(0)]).unwrap();
}

#[test]
fn committed_results_remain_replayable_until_explicit_retirement() {
    let mut j = journal();
    j.submit_batch(1, &[spec(0)]).unwrap();
    stage(&mut j, &[Event::Reserve, Event::Launch, Event::Fence, Event::BeginCommit, Event::CommitConfirmed]);
    assert!(j.release_confirmed(1).is_err());
    j.acknowledge(1, &[0]).unwrap();
    j.acknowledge(1, &[0]).unwrap();
    j.release_confirmed(1).unwrap();
    assert_eq!(j.submit_batch(1, &[spec(0)]).unwrap()[0].progress, Progress::Committed);
    assert!(j.submit_batch(1, &[spec(1)]).is_err());
    j.retire_through(1).unwrap();
    assert!(j.poll(1, &[0]).is_err());
    assert!(j.submit_batch(1, &[spec(0)]).is_err());
}

#[test]
fn invalid_limits_and_empty_batches_fail_closed() {
    assert!(ClientState::new([0; 16], Limits { requests: 0, operations_per_request: 1, batch: 1 }).is_err());
    assert!(ClientState::new([0; 16], Limits { requests: 1, operations_per_request: 1, batch: 2 }).is_err());
    let mut j = journal();
    assert!(j.submit_batch(0, &[spec(0)]).is_err());
    assert!(j.submit_batch(1, &[]).is_err());
    assert!(j.poll(1, &[]).is_err());
}
