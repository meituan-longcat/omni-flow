//! Local last-strong-reference and original-notification contracts. The fixture
//! runs actual batch metadata helpers with an empty native projection. It owns
//! no MM allocations or kernels and cannot establish a physical fence. Real
//! worker/copy/GPU cleanup remains a separate integration gate.
use super::*;
use crate::{request_plan::{RequestPlan,WorkerBinding},retained_forward::{Registry,
    request_binding::PreparedRequestProjection}};
use std::{future::Future,task::{Context,Poll,Waker}};

fn fixture(py:Python<'_>)->(Arc<Registry>,Arc<PreparedRequestState>,NativeNumericalExecution,Py<PyAny>) {
    // Use the original NativeAsyncLoop/progress implementation, rather than a
    // synthetic progress token or a second notifier. It performs no MM IO.
    let module=PyModule::new(py,"numerical_scope_unit").unwrap();
    omni_native_runtime::bindings::async_loop::register(&module).unwrap();
    let loop_owner=module.getattr("NativeAsyncLoop").unwrap().call0().unwrap();
    let progress=omni_native_runtime::bindings::async_loop::native_progress(&loop_owner).unwrap();
    let registry=Arc::new(Registry::default());
    let plan=Arc::new(RequestPlan::parse(json!({"prefill_len":0}).as_object().unwrap(),&WorkerBinding {
        rank:0,page_size:64,kv_pools:vec![],kv_enabled:false,tp_size:1,attn_tp_size:1,default_cuda_ordinal:0,
    }).unwrap());
    let projection=PreparedRequestProjection::claim_owned(&registry,plan.clone(),&[]).unwrap();
    let state=PreparedRequestState::new(&registry,plan);
    state.bind_progress_owned(progress.clone()).unwrap();
    state.install_projection_owned(projection).unwrap();
    state.preparation_confirmed();
    state.resources.lock().context=Some(ComputeContext::host_stub(64));
    let batch=prepare(vec![state.clone()],vec![(0,0)],vec![vec![]],0,"cpu".into(),64,false,false,progress).unwrap();
    let execution=NativeNumericalExecution::enter(batch,Arc::new(crate::client::physical_failure_types(py).unwrap())).unwrap();
    (registry,state,execution,loop_owner.unbind())
}

fn publish_empty(py:Python<'_>,execution:&NativeNumericalExecution) {
    execution.scope().with_batch(|batch| {
        batch.bind(None,vec![vec![]])?;
        batch.accept(vec![true])?;
        batch.submit_local(None)?;
        batch.publication_agreed(py,vec![vec![]])?;
        Ok(())
    }).unwrap();
}

#[test]
fn last_nested_scope_keeps_busy_after_publication_returned_projection() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (registry,state,execution,loop_owner)=fixture(py);
        publish_empty(py,&execution);
        let nested=execution.scope().clone();
        state.close_compute_admission();
        assert!(matches!(clear_terminal_numerical_projection(py,&state),Err(DataFlowError::Busy(_))));
        // Register after the publication's earlier ProjectionBorrow drop. A
        // wake here must come from final scope last-use, not the earlier wake.
        let changed=state.resources_changed_for_test();let mut changed=std::pin::pin!(changed);
        let mut cx=Context::from_waker(Waker::noop());
        assert!(matches!(changed.as_mut().poll(&mut cx),Poll::Pending));
        drop(execution);
        assert!(state.resources.lock().forward.numerical_scope.as_ref().unwrap().upgrade().is_some());
        assert!(matches!(clear_terminal_numerical_projection(py,&state),Err(DataFlowError::Busy(_))));
        assert!(matches!(changed.as_mut().poll(&mut cx),Poll::Pending));
        drop(nested);
        assert!(state.resources.lock().forward.numerical_scope.is_none());
        assert!(matches!(changed.as_mut().poll(&mut cx),Poll::Ready(())));
        clear_terminal_numerical_projection(py,&state).unwrap();
        assert!(!state.is_retired(),"local projection clear is not resource retirement");
        loop_owner.bind(py).call_method0("close").unwrap();
    });
}

#[test]
fn last_scope_returns_borrow_before_terminal_projection_can_be_taken() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (registry,state,execution,loop_owner)=fixture(py);
        let nested=execution.scope().clone();
        state.close_compute_admission();
        let terminal=state.take_terminal_projection_owned();let mut terminal=std::pin::pin!(terminal);
        let mut cx=Context::from_waker(Waker::noop());
        assert!(matches!(terminal.as_mut().poll(&mut cx),Poll::Pending));
        drop(execution);
        assert!(matches!(terminal.as_mut().poll(&mut cx),Poll::Pending));
        drop(nested);
        // Final scope Drop removes its locator, then the real RequestRow Drop
        // returns the original projection and notifies this same Registry.
        let result=terminal.as_mut().poll(&mut cx);
        assert!(matches!(result,Poll::Ready(Ok(_))));
        assert!(!state.is_retired());
        drop(registry);
        loop_owner.bind(py).call_method0("close").unwrap();
    });
}

#[test]
fn scope_drop_does_not_erase_a_different_locator_or_fabricate_notification() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (registry,state,execution,loop_owner)=fixture(py);
        publish_empty(py,&execution);
        // A replacement identity alone grants no scope/compute permission.
        // Exercise only exact-pointer deletion, not a second resource owner.
        state.resources.lock().forward.numerical_scope=Some(Weak::new());
        let changed=state.resources_changed_for_test();let mut changed=std::pin::pin!(changed);
        let mut cx=Context::from_waker(Waker::noop());
        assert!(matches!(changed.as_mut().poll(&mut cx),Poll::Pending));
        drop(execution);
        assert!(state.resources.lock().forward.numerical_scope.is_some());
        assert!(matches!(changed.as_mut().poll(&mut cx),Poll::Pending));
        loop_owner.bind(py).call_method0("close").unwrap();
    });
}

#[test]
fn ordinary_numerical_error_does_not_manufacture_physical_unknown() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (_registry,state,execution,loop_owner)=fixture(py);
        let error=PyValueError::new_err("invalid numerical input");
        execution.scope().record_physical_uncertainty(&error,"invalid numerical input").unwrap();
        assert!(state.resources.lock().forward.copy_unknown.is_none());
        // An actually settled native failure truncates only its historical
        // diagnostic cause, preserving the shared receipt classification.
        let settled=crate::client::NativeOperationFailed::new_err("confirmed failure");
        settled.set_cause(py,Some(crate::client::NativeQuarantined::new_err("historical cause")));
        execution.scope().record_physical_uncertainty(&settled,"confirmed failure").unwrap();
        assert!(state.resources.lock().forward.copy_unknown.is_none());
        drop(execution);loop_owner.bind(py).call_method0("close").unwrap();
    });
}

#[test]
fn wrapped_and_grouped_numerical_unknown_retain_original_ledger_and_error_graph() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        for grouped in [false,true] {
            let (_registry,state,execution,loop_owner)=fixture(py);
            let unknown=omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err("physical return absent");
            let wrapped=PyRuntimeError::new_err("numerical boundary failed");
            let original=unknown.value(py).clone().into_any().unbind();
            wrapped.set_cause(py,Some(unknown));
            let error=if grouped {
                crate::sequence_cleanup::grouped("mixed numerical failures",vec![PyValueError::new_err("ordinary"),wrapped]).unwrap_err()
            }else{wrapped};
            execution.scope().record_physical_uncertainty(&error,"physical return absent").unwrap();
            assert!(state.resources.lock().forward.copy_unknown.is_some());
            assert!(state.ensure_completion_confirmed_failure().is_err());
            let leaf=if grouped {error.value(py).getattr("exceptions").unwrap().get_item(1).unwrap()}
                else {error.value(py).clone().into_any()};
            assert!(leaf.getattr("__cause__").unwrap().is(original.bind(py)),"the real exception graph was rewritten");
            drop(execution);loop_owner.bind(py).call_method0("close").unwrap();
        }
    });
}

#[test]
fn pre_scope_typed_failure_and_classifier_failure_retain_original_state() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        for broken_graph in [false,true] {
            let (_registry,state,execution,loop_owner)=fixture(py);
            let types=execution.scope().physical_failure_types.clone();
            drop(execution);
            assert!(state.resources.lock().forward.numerical_scope.is_none());
            let primary=if broken_graph {
                let module=PyModule::from_code(py,c"class BadGraph(RuntimeError):\n def __getattribute__(self,name):\n  if name=='__cause__': raise RuntimeError('graph unreadable')\n  return super().__getattribute__(name)\n",c"bad_graph.py",c"bad_graph").unwrap();
                PyErr::from_value(module.getattr("BadGraph").unwrap().call1(("original numerical failure",)).unwrap())
            }else{crate::client::NativeQuarantined::new_err("numerical physical return absent")};
            let result=record_state_uncertainty(&types,&[state.clone()],&primary,"original numerical failure");
            if broken_graph {assert!(result.unwrap_err().to_string().contains("graph unreadable"));}
            else {assert!(result.unwrap());}
            assert!(state.resources.lock().forward.copy_unknown.is_some());
            assert!(state.ensure_completion_confirmed_failure().is_err());
            assert!(primary.value(py).getattr("args").unwrap().len().unwrap()>0);
            loop_owner.bind(py).call_method0("close").unwrap();
        }
    });
}

#[test]
fn terminal_waits_for_actual_state_planes_without_any_input_materialization() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (_registry,state,execution,loop_owner)=fixture(py);
        publish_empty(py,&execution);
        // A real numerical tensor/layout, with no MM grant or synthetic fence.
        // This exercises the original local last-use gate, not physical IO.
        let tensor=py.import("torch").unwrap().call_method1("zeros",(vec![2,1],)).unwrap();
        let layout=py.get_type::<NativeNumericalLayout>().call1((vec![("state","resident",None::<(usize,usize)>,tensor)],)).unwrap();
        let retained=layout.extract::<PyRef<'_,NativeNumericalLayout>>().unwrap().clone_numerical(py);
        state.resources.lock().forward.terminal_layout=Some((retained,NumericalStateSlots::new()));
        drop(layout);
        drop(execution);
        {
            let mut original=state.borrow_owned().unwrap();
            assert!(!original.projection().has_compute_views(),"no input/output tensor dictionary was materialized");
        }
        let terminal=state.take_terminal_projection_owned();let mut terminal=std::pin::pin!(terminal);
        let mut cx=Context::from_waker(Waker::noop());
        assert!(matches!(terminal.as_mut().poll(&mut cx),Poll::Pending));
        clear_terminal_numerical_projection(py,&state).unwrap();
        assert!(!state.resources.lock().forward.has_terminal_numerical_projection());
        assert!(matches!(terminal.as_mut().poll(&mut cx),Poll::Ready(Ok(_))));
        assert!(!state.is_retired(),"numeric last-use is not MM retirement");
        loop_owner.bind(py).call_method0("close").unwrap();
    });
}
