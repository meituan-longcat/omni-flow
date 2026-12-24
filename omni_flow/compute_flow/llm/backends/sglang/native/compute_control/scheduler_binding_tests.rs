//! Local intake validation only; not a physical MM/TP fence gate.
use super::*;
fn original() -> super::super::State {
    super::super::State {
        scheduler_bound: true,
        next: 1,
        accepting: true,
        entries: std::collections::BTreeMap::new(),
    }
}
fn cohort() -> Vec<Member> {
    vec![
        Member {
            id: 0,
            identity: Identity {
                rid: "alpha".into(),
                group: None,
            },
        },
        Member {
            id: 1,
            identity: Identity {
                rid: "beta".into(),
                group: Some(("session".into(), "call".into())),
            },
        },
    ]
}
#[test]
fn intake_validation_rejects_every_duplicate_without_reserving_healthy_rows() {
    let owner=original();let mut rows=cohort();
    rows.push(Member{id:2,identity:rows[0].identity.clone()});
    let errors=intake_row_errors(&owner,&rows);
    assert!(errors[0].as_ref().unwrap().message.contains("duplicate"));
    assert!(errors[1].is_none());assert!(errors[2].is_some());
    assert_eq!(intake_available(&owner,1,0),1);
    assert!(owner.entries.is_empty());assert_eq!(owner.next,1);
}
#[test]
fn empty_segment_has_no_capacity_or_identity_demand() {
    let owner=original();assert!(intake_row_errors(&owner,&[]).is_empty());
    assert_eq!(intake_available(&owner,0,u64::MAX),0);assert!(owner.entries.is_empty());
}
#[test]
fn intake_requires_original_channel_and_counters_bound_the_shared_capacity() {
    let mut owner=original();let rows=cohort();
    owner.scheduler_bound=false;
    assert!(intake_row_errors(&owner,&rows).iter().all(|error|error.as_ref().unwrap().status==503));
    owner.scheduler_bound=true;owner.accepting=false;
    assert!(intake_row_errors(&owner,&rows).iter().all(Option::is_some));
    owner.accepting=true;owner.next=u64::MAX;
    assert_eq!(intake_available(&owner,10,0),0);
    owner.next=1;assert_eq!(intake_available(&owner,10,u64::MAX),0);
    assert_eq!(intake_available(&owner,2,0),2);
    assert!(intake_row_errors(&owner,&rows).iter().all(Option::is_none));
}

#[test]
fn admission_and_retirement_share_the_original_exclusive_channel() {
    let mut owner = original();
    assert!(owner.check_scheduler_channel(true).is_ok());
    assert!(owner.check_scheduler_channel(false).is_err());
    owner.scheduler_bound = false;
    assert!(owner.check_scheduler_channel(false).is_ok());
    assert!(owner.check_scheduler_channel(true).is_err());
    assert!(owner.entries.is_empty());
    assert_eq!(owner.next, 1);
}

#[test]
fn sender_submitted_and_accepted_remain_in_original_order_until_entry_retirement() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let make = |order, submitted, accepted| RequestProjection {
            transport: py.None(), numerical: None, order, prefill_tokens: 1, admitted: true,
            terminal_delivered: submitted, rejection: None, first_logged: false,
            delivery: accepted, failure_delivery: None, binding: None, binding_done: true,
        };
        let mut first=make(0,true,false); // Original sender receipt is Pending.
        let second=make(1,false,false);
        let identities=cohort();
        let selected=ordered_live_cohort(vec![(identities[1].clone(),&second),(identities[0].clone(),&first)].into_iter());
        assert_eq!(selected.iter().map(|row|row.id).collect::<Vec<_>>(),vec![0,1]);
        first.delivery=true; // Acceptance still does not remove the Entry.
        assert_eq!(ordered_live_cohort(vec![(identities[0].clone(),&first),(identities[1].clone(),&second)].into_iter()).len(),2);
        // Only the original owner removing the Entry changes the next cohort.
        assert_eq!(ordered_live_cohort(vec![(identities[1].clone(),&second)].into_iter()).len(),1);
    });
}

#[test]
fn sampled_output_count_preserves_native_array_storage_and_observation_errors() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let values = PyList::new(py, [1_i64, 2, 3]).unwrap();
        assert_eq!(sampled_output_count(values.as_any()).unwrap().unwrap(), 3);
        let array = py.import("array").unwrap().getattr("array").unwrap();
        let native = array.call1(("q", &values)).unwrap();
        assert_eq!(sampled_output_count(&native).unwrap().unwrap(), 3);
        native.call_method1("append", (4_i64,)).unwrap();
        assert_eq!(sampled_output_count(&native).unwrap().unwrap(), 4);
        let empty = array.call1(("q",)).unwrap();
        assert_eq!(sampled_output_count(&empty).unwrap().unwrap(), 0);
        // Wrong-width numerical storage is never silently copied/coerced.
        let narrow = array.call1(("i", &values)).unwrap();
        assert!(sampled_output_count(&narrow).is_err());
        let scope = PyDict::new(py);
        py.run(pyo3::ffi::c_str!("class ExportFailure:\n def __buffer__(self, flags):\n  raise RuntimeError('original exporter failure')\nbad = ExportFailure()"),
            Some(&scope), None).unwrap();
        let failure = sampled_output_count(&scope.get_item("bad").unwrap().unwrap()).unwrap_err();
        assert!(failure.is_instance_of::<PyRuntimeError>(py));
        assert!(failure.to_string().contains("original exporter failure"));
    });
}
