use omni_flow_data_flow_v2::core::completion::*;

fn requirements() -> Vec<Requirement> {
    (0..2).flat_map(|rank| [Stage::Producer, Stage::Transfer, Stage::Release].map(|stage|
        Requirement { rank: Some(rank), component: 0, stage, part: 0 })).collect()
}

#[test]
fn all_ranks_components_and_stages_are_required_before_completion() {
    let mut set = CompletionSet::new(&requirements()).unwrap(); let tickets: Vec<_> = set.tickets().collect();
    set.start_batch(&tickets).unwrap();
    for ticket in &tickets[..tickets.len() - 1] {
        set.observe_batch(&[(*ticket, Observation::Complete)]).unwrap();
        assert_eq!(set.state(), SetState::Pending);
    }
    set.observe_batch(&[(*tickets.last().unwrap(), Observation::Complete)]).unwrap();
    assert_eq!(set.state(), SetState::Complete);
    for (ticket, requirement) in tickets.iter().zip(requirements()) { assert_eq!(set.requirement(*ticket).unwrap(), requirement); }
}

#[test]
fn identities_are_set_scoped_even_when_requirements_are_identical() {
    let mut a = CompletionSet::new(&requirements()).unwrap(); let b = CompletionSet::new(&requirements()).unwrap();
    let tickets: Vec<_> = a.tickets().collect(); let foreign = b.tickets().next().unwrap();
    assert!(a.start_batch(&[tickets[0], foreign]).is_err());
    assert_eq!(a.fence_state(tickets[0]).unwrap(), FenceState::Planned);
    assert!(a.requirement(foreign).is_err());
    a.start_batch(&tickets).unwrap();
    assert!(a.observe_batch(&[(tickets[0], Observation::Complete), (foreign, Observation::Complete)]).is_err());
    assert_eq!(a.fence_state(tickets[0]).unwrap(), FenceState::InFlight);
}

#[test]
fn duplicates_conflicts_and_prelaunch_claims_never_partially_advance_a_batch() {
    let mut set = CompletionSet::new(&requirements()).unwrap(); let t: Vec<_> = set.tickets().collect();
    assert!(set.start_batch(&[t[0], t[0]]).is_err());
    assert!(set.observe_batch(&[(t[0], Observation::Complete)]).is_err());
    set.start_batch(&t).unwrap();
    set.observe_batch(&[(t[1], Observation::FailedSafe)]).unwrap();
    assert!(set.observe_batch(&[(t[0], Observation::Complete), (t[1], Observation::Complete)]).is_err());
    assert_eq!(set.fence_state(t[0]).unwrap(), FenceState::InFlight);
    assert!(set.observe_batch(&[(t[0], Observation::Complete), (t[0], Observation::Complete)]).is_err());
}

#[test]
fn failure_or_cancellation_does_not_release_another_inflight_rank() {
    let mut set = CompletionSet::new(&requirements()).unwrap(); let t: Vec<_> = set.tickets().collect();
    set.start_batch(&t[..2]).unwrap();
    set.observe_batch(&[(t[0], Observation::FailedSafe)]).unwrap();
    assert!(set.start_batch(&t[2..]).is_err());
    set.cancel_unsubmitted();
    assert_eq!(set.state(), SetState::Pending);
    set.observe_batch(&[(t[1], Observation::Complete)]).unwrap();
    assert_eq!(set.state(), SetState::FailedSafe);
}

#[test]
fn unknown_is_sticky_and_successful_retries_cannot_overwrite_it() {
    let mut set = CompletionSet::new(&requirements()).unwrap(); let t: Vec<_> = set.tickets().collect();
    set.start_batch(&t[..1]).unwrap();
    set.observe_batch(&[(t[0], Observation::Unknown)]).unwrap(); set.cancel_unsubmitted();
    assert_eq!(set.state(), SetState::Quarantined);
    assert!(set.observe_batch(&[(t[0], Observation::Complete)]).is_err());
    set.observe_batch(&[(t[0], Observation::Unknown)]).unwrap();
    assert_eq!(set.state(), SetState::Quarantined);
}

#[test]
fn terminal_replays_are_idempotent_and_cancellation_cannot_undo_completed_io() {
    let mut set = CompletionSet::new(&requirements()).unwrap(); let t: Vec<_> = set.tickets().collect();
    set.start_batch(&t).unwrap();
    let complete: Vec<_> = t.iter().map(|t| (*t, Observation::Complete)).collect();
    set.observe_batch(&complete).unwrap(); set.observe_batch(&complete).unwrap(); set.cancel_unsubmitted();
    assert_eq!(set.state(), SetState::Complete);
    assert!(set.start_batch(&t).is_err());
}

#[test]
fn empty_duplicate_and_overbudget_plans_are_rejected() {
    assert!(CompletionSet::new(&[]).is_err());
    let r = requirements()[0]; assert!(CompletionSet::new(&[r, r]).is_err());
    assert!(CompletionSet::new(&(0..8193).map(|part| Requirement { part, ..r }).collect::<Vec<_>>()).is_err());
}
