//! Receipt/borrow serialization only, using the real empty typed projection.
//! These unit gates do not claim MM/GPU physical completion coverage; actual
//! copy/cancel/fence fixtures remain required by the unified integration gate.
use super::*;
use crate::{request_plan::{RequestPlan,WorkerBinding},retained_forward::{Registry,request_binding::PreparedRequestProjection}};

fn projection()->(Arc<PreparedRequestState>,ProjectionBorrow) {
    let registry=Arc::new(Registry::default());
    let plan=Arc::new(RequestPlan::parse(json!({"prefill_len":0}).as_object().unwrap(),&WorkerBinding{
        rank:0,page_size:64,kv_pools:vec![],kv_enabled:false,tp_size:1,attn_tp_size:1,default_cuda_ordinal:0,
    }).unwrap());
    let view=PreparedRequestProjection::claim_owned(&registry,plan.clone(),&[]).unwrap();
    let state=PreparedRequestState::new(&registry,plan);
    state.install_projection_owned(view).unwrap();
    let borrowed=state.borrow_owned().unwrap();
    (state,borrowed)
}
fn receipt()->CopyReceipt {
    CopyReceipt{payload:omni_native_runtime::io::StateMutex::new(CopyPayload::default())}
}

#[test]
fn confirmed_before_observer_transfer_returns_exact_projection() {
    let (state,borrowed)=projection();
    let receipt=receipt();
    receipt.retain_result(CopyOutcome::confirmed(Ok(Value::Null)));
    drop(receipt.retain_abandoned_projection(borrowed));
    assert!(receipt.payload.lock().abandoned_projection.is_empty());
    assert!(state.borrow_owned().is_ok());
    assert!(!state.is_retired());
}

#[test]
fn confirmed_after_observer_transfer_returns_exact_projection() {
    let (state,borrowed)=projection();
    let receipt=receipt();
    assert!(receipt.retain_abandoned_projection(borrowed).is_none());
    assert!(state.borrow_owned().is_err());
    receipt.retain_result(CopyOutcome::confirmed(Ok(Value::Null)));
    assert!(receipt.payload.lock().abandoned_projection.is_empty());
    assert!(state.borrow_owned().is_ok());
    assert!(!state.is_retired());
}

#[test]
fn unconfirmed_retains_projection_and_complete_native_failure_graph() {
    let (state,borrowed)=projection();
    let receipt=Arc::new(receipt());
    assert!(receipt.retain_abandoned_projection(borrowed).is_none());
    receipt.retain_result(CopyOutcome{physical:CopyPhysical::Unconfirmed,
        result:Err(Failure::Group("copy and cleanup",vec![
            Failure::from(DataFlowError::Invalid("primary".into())),
            Failure::from(DataFlowError::Io(std::io::Error::other("cleanup"))),
        ]))});
    assert!(state.borrow_owned().is_err());
    assert_eq!(receipt.payload.lock().abandoned_projection.len(),1);
    let mut ledger=ForwardLedger::default();
    ledger.copy_receipt=Some(receipt.clone());
    assert!(ledger.terminal_copy_failure_owned().is_some());
    assert!(matches!(ledger.completion_failure_owned(),Some(Failure::Group(_,failures))
        if matches!(&failures[0],Failure::Group(_,original) if original.len()==2)));
    assert!(!state.is_retired());
    // No MM IO exists in this local fixture. Drop the receipt at fixture end;
    // production Unknown remains mounted on the original resource owner.
    drop(ledger);drop(receipt);
}

#[test]
fn pending_copy_is_not_a_terminal_physical_unknown() {
    let mut ledger=ForwardLedger::default();
    ledger.copy_receipt=Some(Arc::new(receipt()));
    assert!(ledger.terminal_copy_failure_owned().is_none());
    assert!(ledger.ensure_completion_confirmed_failure().is_err());
}

#[test]
fn owned_preparation_returns_the_same_borrow_once_after_payload_retention() {
    let (state,borrowed)=projection();
    let receipt=receipt();
    receipt.retain_returned_result(CopyOutcome::confirmed(Ok(Value::Null)),Some(borrowed));
    assert!(state.borrow_owned().is_err());
    let returned={
        let mut payload=receipt.payload.lock();
        assert_eq!(payload.result.as_ref().unwrap().physical,CopyPhysical::Confirmed);
        payload.returned_projection.take().unwrap()
    };
    assert!(receipt.payload.lock().returned_projection.take().is_none());
    drop(returned);
    assert!(state.borrow_owned().is_ok());
}

#[test]
fn owned_preparation_unknown_keeps_returned_projection_on_original_receipt() {
    let (state,borrowed)=projection();
    let receipt=Arc::new(receipt());
    receipt.retain_returned_result(CopyOutcome::with_fence(Err(DataFlowError::Quarantined(
        "accepted preparation outcome unavailable".into())),false),Some(borrowed));
    assert!(state.borrow_owned().is_err());
    assert!(receipt.payload.lock().returned_projection.is_some());
    let mut ledger=ForwardLedger::default();ledger.copy_receipt=Some(receipt.clone());
    assert!(ledger.terminal_copy_failure_owned().is_some());
    assert!(!state.is_retired());
    drop(ledger);drop(receipt); // fixture has no MM IO, not a production ACK
}

#[test]
fn stopped_owned_preparation_retains_borrow_instead_of_running_its_drop() {
    let (state,borrowed)=projection();
    let receipt=Arc::new(receipt());
    let moved=ProjectionOnCopy::new(borrowed,receipt.clone());
    drop(moved); // same move guard drop as unwind/stopped producer
    assert!(state.borrow_owned().is_err());
    assert_eq!(receipt.payload.lock().abandoned_projection.len(),1);
    // A proven physical result, not observer Drop, permits eventual return.
    receipt.retain_result(CopyOutcome::confirmed(Ok(Value::Null)));
    assert!(state.borrow_owned().is_ok());
}


// This is numerical reference retention only, not a simulated CUDA/MM fence.
// The existing physical integration tests must still prove actual completion.
#[pyclass]
struct NumericalSourceProbe {
    receipt: std::sync::Weak<CopyReceipt>,
    dropped: Arc<std::sync::atomic::AtomicUsize>,
    borrowed: Option<std::sync::Weak<PreparedRequestState>>,
}
impl Drop for NumericalSourceProbe {
    fn drop(&mut self) {
        let unlocked = self
            .receipt
            .upgrade()
            .is_none_or(|receipt| receipt.payload.try_lock().is_some());
        let still_borrowed = self
            .borrowed
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_none_or(|state| state.borrow_owned().is_err());
        // Record a violation rather than panic across tp_dealloc. Assertions
        // run back in the test body, outside the Python finalizer boundary.
        self.dropped.fetch_add(
            if unlocked && still_borrowed { 1 } else { 1000 },
            std::sync::atomic::Ordering::SeqCst,
        );
    }
}
fn retain_source_probe(
    py: Python<'_>,
    receipt: &Arc<CopyReceipt>,
) -> Arc<std::sync::atomic::AtomicUsize> {
    let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let source = Py::new(
        py,
        NumericalSourceProbe {
            receipt: Arc::downgrade(receipt),
            dropped: dropped.clone(),
            borrowed: None,
        },
    )
    .unwrap();
    receipt.retain_numerical_sources(vec![source.into_any()]);
    dropped
}
#[test]
fn numerical_sources_leave_original_receipt_only_after_confirmed_fence() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let receipt = Arc::new(receipt());
        let dropped = retain_source_probe(py, &receipt);
        assert_eq!(receipt.payload.lock().numerical_sources.len(), 1);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 0);
        receipt.retain_result(CopyOutcome::confirmed(Err(DataFlowError::OperationFailed(
            "numerical copy rejected after confirmed fence".into(),
        ))));
        assert!(receipt.payload.lock().numerical_sources.is_empty());
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 1);
    });
}
#[test]
fn numerical_source_and_borrow_remain_on_original_unknown_receipt() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (state, borrowed) = projection();
        let receipt = Arc::new(receipt());
        let dropped = retain_source_probe(py, &receipt);
        drop(ProjectionOnCopy::new(borrowed, receipt.clone()));
        receipt.retain_result(CopyOutcome::with_fence(
            Err(DataFlowError::OperationFailed(
                "actual fence unavailable".into(),
            )),
            false,
        ));
        assert_eq!(receipt.payload.lock().numerical_sources.len(), 1);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(state.borrow_owned().is_err());
        let mut ledger = ForwardLedger::default();
        ledger.copy_receipt = Some(receipt.clone());
        assert!(ledger.terminal_copy_failure_owned().is_some());
        // Fixture has no physical IO. Production keeps this ledger mounted on
        // the original owner; dropping a fixture is not a retirement ACK.
        drop(ledger);
        drop(receipt);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 1);
    });
}
#[test]
fn stopped_pairing_keeps_source_on_the_same_receipt_as_abandoned_borrow() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (state, borrowed) = projection();
        let receipt = Arc::new(receipt());
        let dropped = retain_source_probe(py, &receipt);
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _moved = ProjectionOnCopy::new(borrowed, receipt.clone());
            panic!("injected producer stop before result retention");
        }));
        assert!(stopped.is_err());
        assert_eq!(receipt.payload.lock().numerical_sources.len(), 1);
        assert_eq!(receipt.payload.lock().abandoned_projection.len(), 1);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(state.borrow_owned().is_err());
        drop(receipt); // no IO exists in this serialization-only fixture
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 1);
    });
}

fn paired_fixture(
    py: Python<'_>,
) -> (
    Arc<Registry>,
    Arc<PreparedRequestState>,
    NativeForwardBatch,
    Py<PyAny>,
) {
    let module = PyModule::new(py, "paired_projection_receipt_unit").unwrap();
    omni_native_runtime::bindings::async_loop::register(&module).unwrap();
    let loop_owner = module.getattr("NativeAsyncLoop").unwrap().call0().unwrap();
    let progress = omni_native_runtime::bindings::async_loop::native_progress(&loop_owner).unwrap();
    let registry = Arc::new(Registry::default());
    let plan = Arc::new(
        RequestPlan::parse(
            json!({"prefill_len":0}).as_object().unwrap(),
            &WorkerBinding {
                rank: 0,
                page_size: 64,
                kv_pools: vec![],
                kv_enabled: false,
                tp_size: 1,
                attn_tp_size: 1,
                default_cuda_ordinal: 0,
            },
        )
        .unwrap(),
    );
    let projection = PreparedRequestProjection::claim_owned(&registry, plan.clone(), &[]).unwrap();
    let state = PreparedRequestState::new(&registry, plan);
    state.install_projection_owned(projection).unwrap();
    state.bind_progress_owned(progress.clone()).unwrap();
    state.preparation_confirmed();
    state.resources.lock().context = Some(ComputeContext::host_stub(64));
    let mut batch = prepare(
        vec![state.clone()],
        vec![(0, 0)],
        vec![vec![]],
        0,
        "cpu".into(),
        64,
        false,
        false,
        progress,
    )
    .unwrap();
    batch.bind(None, vec![vec![]]).unwrap();
    (registry, state, batch, loop_owner.unbind())
}
#[test]
fn preinstalled_pairing_without_submission_rolls_back_only_its_exact_receipt() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (_registry, state, batch, loop_owner) = paired_fixture(py);
        let admitted = batch.preinstall_projection_batch(vec![0]).unwrap();
        let expected = admitted.rows[0].2.clone();
        assert!(
            state
                .resources
                .lock()
                .forward
                .copy_receipt
                .as_ref()
                .is_some_and(|receipt| Arc::ptr_eq(receipt, &expected))
        );
        drop(admitted);
        assert!(state.resources.lock().forward.copy_receipt.is_none());
        assert!(
            state
                .resources
                .lock()
                .forward
                .terminal_copy_failure_owned()
                .is_none()
        );
        assert!(batch.rows[0]._borrowed.is_some());
        drop(batch);
        loop_owner.bind(py).call_method0("close").unwrap();
    });
}
#[test]
fn stopped_numerical_pairing_keeps_original_sources_and_reports_unknown() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (_registry, state, batch, loop_owner) = paired_fixture(py);
        let mut admitted = batch.preinstall_projection_batch(vec![0]).unwrap();
        let receipt = admitted.rows[0].2.clone();
        let dropped = retain_source_probe(py, &receipt);
        admitted.numerical_submission_started();
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _admitted = admitted;
            panic!("injected stop between numerical submission and owned join");
        }));
        assert!(stopped.is_err());
        assert!(
            state
                .resources
                .lock()
                .forward
                .copy_receipt
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &receipt))
        );
        assert!(
            state
                .resources
                .lock()
                .forward
                .terminal_copy_failure_owned()
                .is_some()
        );
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 0);
        drop(batch);
        assert_eq!(receipt.payload.lock().abandoned_projection.len(), 1);
        assert!(state.borrow_owned().is_err());
        // Notification is consumed even though the original resource state is
        // Unknown. Closing this empty fixture's loop is not an MM retirement.
        loop_owner.bind(py).call_method0("close").unwrap();
        // Explicit fixture-only teardown: there has been no actual copy or MM
        // allocation. Never use this removal as a production Unknown recovery.
        let removed = {
            let mut resources = state.resources.lock();
            (
                resources.forward.copy_receipt.take(),
                resources.forward.copy_unknown.take(),
            )
        };
        drop(removed);
        drop(receipt);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 1);
    });
}

#[test]
fn confirmed_source_drop_precedes_original_projection_return_notification() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (state, borrowed) = projection();
        let receipt = Arc::new(receipt());
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let source = Py::new(
            py,
            NumericalSourceProbe {
                receipt: Arc::downgrade(&receipt),
                dropped: dropped.clone(),
                borrowed: Some(Arc::downgrade(&state)),
            },
        )
        .unwrap();
        receipt.retain_numerical_sources(vec![source.into_any()]);
        assert!(receipt.retain_abandoned_projection(borrowed).is_none());
        receipt.retain_result(CopyOutcome::confirmed(Ok(Value::Null)));
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(state.borrow_owned().is_ok());
    });
}

#[test]
fn retirement_preserves_unsent_response_values_without_physical_owners() {
    let (state, borrowed) = projection();
    drop(borrowed);
    let original_receipt = Arc::new(receipt());
    original_receipt.retain_result(CopyOutcome::confirmed(Ok(Value::Null)));
    {
        let mut resources = state.resources.lock();
        let ledger = &mut resources.forward;
        ledger.copy_receipt = Some(original_receipt.clone());
        ledger.output_metadata.insert("native_complete_proofs".into(), json!([{"ticket":1}]));
        ledger.output_metadata.insert("native_output_rows".into(), json!([{"row":2}]));
        ledger.sample_metadata.insert("business".into(), json!([3]));
        ledger.output_destinations.insert("hidden".into(), NumericalOutputDestination::HiddenStates);
        ledger.customized_metadata.insert("score".into(), json!(4));
        let mut retired = std::mem::take(&mut *resources);
        resources.forward = retired.forward.take_output_projection();
        assert!(resources.forward.copy_receipt.is_none());
        assert!(resources.forward.dependencies.is_empty());
        assert!(resources.forward.numerical_scope.is_none());
        assert!(retired.forward.output_metadata.is_empty());
        drop(resources);
        drop(retired);
    }
    assert_eq!(Arc::strong_count(&original_receipt), 1);
    let output = preview_scheduler_output_owned(&state).unwrap();
    assert_eq!(output.resource_metadata["native_complete_proofs"], json!([{"ticket":1}]));
    assert_eq!(output.resource_metadata["native_output_rows"], json!([{"row":2}]));
    assert_eq!(output.sample_metadata["business"], json!([3]));
    assert_eq!(output.output_destinations["hidden"], NumericalOutputDestination::HiddenStates);
    assert_eq!(output.customized_metadata["score"], json!(4));
    consume_scheduler_output_owned(&state, &output).unwrap();
    let next = preview_scheduler_output_owned(&state).unwrap();
    assert!(next.resource_metadata.get("native_complete_proofs").is_none());
    assert!(next.resource_metadata.get("native_output_rows").is_none());
    assert_eq!(next.sample_metadata, output.sample_metadata);
    assert!(consume_scheduler_output_owned(&state, &output).is_err());
}

// Protocol-value coverage only. These opaque tickets are not imported and do
// not simulate producer authority, MM completion or a successful private seal.
#[test]
fn terminal_private_parent_tickets_survive_retirement_without_checkpoint() {
    let (state, borrowed) = projection();
    drop(borrowed);
    {
        let mut resources = state.resources.lock();
        resources.forward.output_metadata.insert("native_complete_proofs".into(), json!([{"ticket":"child"}]));
        resources.forward.retain_terminal_private_producers(false, Some(0),
            ["parent-a", "parent-b", "parent-a"].into_iter().map(|ticket|Ok(ticket.into()))).unwrap();
    }
    // A KV-only terminal has no state checkpoint. Its separate scheduler
    // response projection must nevertheless preserve every private parent.
    assert_eq!(terminal_output_owned(&state, false, &[]).unwrap(), json!({}));
    {
        let mut resources = state.resources.lock();
        let mut retired = std::mem::take(&mut *resources);
        resources.forward = retired.forward.take_output_projection();
    }
    let output = preview_scheduler_output_owned(&state).unwrap();
    assert_eq!(output.resource_metadata["native_private_producers"], json!(["parent-a", "parent-b"]));
    assert_eq!(output.resource_metadata["native_complete_proofs"], json!([{"ticket":"child"}]));
}

#[test]
fn terminal_private_parent_tickets_exclude_held_tail_and_peer_ranks() {
    for (held, tail, rank) in [(true, false, Some(0)), (false, true, Some(0)),
        (false, false, Some(1)), (false, false, None)] {
        let mut ledger = ForwardLedger::default();
        ledger.private_tail = tail;
        ledger.retain_terminal_private_producers(held, rank, std::iter::once_with(|| {
            panic!("ineligible terminal must not export original producer tickets")
        })).unwrap();
        assert!(!ledger.output_metadata.contains_key("native_private_producers"));
    }
    let mut ledger = ForwardLedger::default();
    assert!(ledger.retain_terminal_private_producers(false, Some(0),
        [Ok("parent-a".into()), Err(DataFlowError::Metadata("ticket export failed".into()))].into_iter()).is_err());
    assert!(!ledger.output_metadata.contains_key("native_private_producers"));
}

#[test]
fn retired_context_writer_tickets_deduplicate_and_exclude_ineligible_or_peer_ranks() {
    let mut ledger = ForwardLedger::default();
    ledger
        .retain_terminal_retired_context_writers(
            true,
            Some(0),
            ["ctx-a", "ctx-b", "ctx-a"].into_iter().map(|t| Ok(t.into())),
        )
        .unwrap();
    let projected = ledger.take_output_projection();
    assert_eq!(
        projected.output_metadata["native_retired_context_writers"],
        json!(["ctx-a", "ctx-b"])
    );
    for (eligible, rank) in [(false, Some(0)), (true, Some(1)), (true, None)] {
        let mut ledger = ForwardLedger::default();
        ledger
            .retain_terminal_retired_context_writers(
                eligible,
                rank,
                std::iter::once_with(|| panic!("ineligible rank must not export tickets")),
            )
            .unwrap();
        assert!(!ledger.output_metadata.contains_key("native_retired_context_writers"));
    }
}

#[test]
fn terminal_visible_endpoint_shrinks_or_removes_only_original_tail_snapshot() {
    let mut ledger=ForwardLedger::default();
    ledger.private_tail=true;
    ledger.output_metadata=json!({"native_sequence_producer":"original-ticket","native_sequence_start":64,
        "native_sequence_end":193,"native_sequence_slots":[11,17,23],"native_complete_proofs":[{"ticket":"child"}],
        "business":7}).as_object().unwrap().clone();
    ledger.clip_terminal_output(128,false,64).unwrap();
    assert!(ledger.private_tail);
    assert_eq!(ledger.output_metadata["native_sequence_end"],json!(128));
    assert_eq!(ledger.output_metadata["native_sequence_slots"],json!([11]));
    ledger.clip_terminal_output(64,false,64).unwrap();
    assert!(!ledger.private_tail);
    for key in ["native_sequence_producer","native_sequence_start","native_sequence_end","native_sequence_slots"] {
        assert!(!ledger.output_metadata.contains_key(key));
    }
    assert_eq!(ledger.output_metadata["native_complete_proofs"],json!([{"ticket":"child"}]));
    assert_eq!(ledger.output_metadata["business"],json!(7));
    ledger.retain_terminal_private_producers(false,Some(0),[Ok("original-ticket".to_owned())].into_iter()).unwrap();
    assert_eq!(ledger.output_metadata["native_private_producers"],json!(["original-ticket"]));
}

#[test]
fn held_logical_endpoint_does_not_invent_tail_or_expand_slots() {
    let mut ledger=ForwardLedger::default();
    ledger.output_metadata.insert("native_held_end".into(),json!(193));
    ledger.clip_terminal_output(128,true,64).unwrap();
    assert_eq!(ledger.output_metadata["native_held_end"],json!(128));
    assert!(!ledger.private_tail);
    ledger.output_metadata.extend(json!({"native_sequence_producer":"ticket","native_sequence_start":64,
        "native_sequence_end":193,"native_sequence_slots":[11]}).as_object().unwrap().clone());
    assert!(ledger.clip_terminal_output(193,false,64).is_err());
    assert_eq!(ledger.output_metadata["native_sequence_slots"],json!([11]));
}
