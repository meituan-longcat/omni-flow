//! Local identity/collision gates for the actual worker mount predicate.
//! These do not substitute for MM/activation checkpoint integration tests.
use super::*;
use crate::{
    request_plan::{RequestPlan, WorkerBinding},
    retained_forward::request_state::PreparedRequestState,
};

fn request(registry: &Arc<crate::retained_forward::Registry>) -> Arc<PreparedRequestState> {
    let plan = RequestPlan::parse(
        serde_json::json!({"prefill_len":0}).as_object().unwrap(),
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
    .unwrap();
    PreparedRequestState::new(registry, Arc::new(plan))
}
fn activation() -> Arc<Activation> {
    Arc::new(Activation {
        completed: AtomicBool::new(false),
        changed: omni_native_runtime::io::Notify::new(),
    })
}

#[test]
fn distinct_worker_anchors_share_one_request_terminal_projection() {
    pyo3::prepare_freethreaded_python();
    let registry = Arc::new(crate::retained_forward::Registry::default());
    let request = request(&registry);
    let first = WorkerRequestMount {
        request: request.clone(),
        activation: None,
        submissions_closed:false,
    };
    let second = WorkerRequestMount {
        request: request.clone(),
        activation: None,
        submissions_closed:false,
    };
    assert!(Arc::ptr_eq(&first.request, &second.request));
    let terminal =
        omni_native_runtime::task::block_on(first.request.take_terminal_projection()).unwrap();
    assert!(
        omni_native_runtime::task::block_on(second.request.take_terminal_projection()).is_err()
    );
    drop(terminal);
    assert!(!request.is_retired());
}

#[test]
fn held_writer_mount_requires_same_request_and_exact_activation_incarnation() {
    let registry = Arc::new(crate::retained_forward::Registry::default());
    let old = request(&registry);
    let next = request(&registry);
    let current_activation = activation();
    let later_activation = activation();
    let mounted = WorkerRequestMount {
        request: old.clone(),
        activation: Some(current_activation.clone()),
        submissions_closed:false,
    };
    assert!(mounted.matches(&old, &Some(current_activation.clone())));
    assert!(!mounted.matches(&next, &Some(current_activation)));
    assert!(!mounted.matches(&old, &Some(later_activation)));
    assert!(!mounted.matches(&old, &None));
}

#[test]
fn stale_terminal_identity_cannot_match_adjacent_held_request() {
    let registry = Arc::new(crate::retained_forward::Registry::default());
    let old = request(&registry);
    let next = request(&registry);
    let first = activation();
    let second = activation();
    let current = WorkerRequestMount {
        request: next.clone(),
        activation: Some(second.clone()),
        submissions_closed:false,
    };
    assert!(!current.matches(&old, &Some(first)));
    assert!(!current.matches(&old, &Some(second.clone())));
    assert!(current.matches(&next, &Some(second)));
}

#[test]
fn terminal_receipts_include_initial_submission_but_never_adjacent_request_or_round() {
    let registry=Arc::new(crate::retained_forward::Registry::default());
    let old=request(&registry);let next=request(&registry);
    let source=Arc::downgrade(&old);let first=activation();let second=activation();
    assert!(request_publication_receipt_matches(Some(&source),None,&old,None));
    assert!(request_publication_receipt_matches(Some(&source),None,&old,Some(&first)));
    assert!(request_publication_receipt_matches(Some(&source),Some(&first),&old,Some(&first)));
    assert!(!request_publication_receipt_matches(Some(&source),Some(&first),&old,Some(&second)));
    assert!(!request_publication_receipt_matches(Some(&source),None,&next,Some(&first)));
    assert!(!request_publication_receipt_matches(Some(&source),Some(&first),&old,None));
    assert!(!request_publication_receipt_matches(None,None,&old,None));
}

#[test]
fn submission_close_is_exact_and_replayed_close_cannot_reopen_mount() {
    let registry=Arc::new(crate::retained_forward::Registry::default());
    let old=request(&registry);let next=request(&registry);
    let first=activation();let second=activation();
    let mut mount=WorkerRequestMount {request:old.clone(),activation:Some(first.clone()),submissions_closed:false};
    assert!(mount.close_submissions(&next,&Some(first.clone())).is_err());
    assert!(mount.close_submissions(&old,&Some(second)).is_err());
    assert!(!mount.submissions_closed);
    mount.close_submissions(&old,&Some(first.clone())).unwrap();
    mount.close_submissions(&old,&Some(first)).unwrap();
    assert!(mount.submissions_closed);
}

#[test]
fn closed_mount_can_upgrade_only_same_request_and_successor_requires_unmount() {
    let registry=Arc::new(crate::retained_forward::Registry::default());
    let old=request(&registry);let next=request(&registry);let first=activation();
    let mut current=Some(WorkerRequestMount {request:old.clone(),activation:None,submissions_closed:true});
    assert!(current.as_ref().unwrap().can_remount(&old,&Some(first.clone())));
    assert!(!current.as_ref().unwrap().can_remount(&next,&None));
    assert!(!current.as_ref().unwrap().can_remount(&next,&Some(first)));
    assert!(current.as_ref().is_some_and(|old|old.submissions_closed));
    current.take(); // original exact terminal unmount removes the old mount
    assert!(!current.as_ref().is_some_and(|old|old.submissions_closed));
}

#[test]
fn deferred_writer_drain_waits_for_mounted_request_unmount_before_recording_completion() {
    use std::{
        future::Future,
        io::{Read, Write},
        os::unix::net::UnixListener,
        pin::Pin,
        task::{Context, Poll, Waker},
    };
    let directory = std::env::temp_dir().join(format!(
        "deferred-drain-mount-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let socket = directory.join("owner");
    let endpoint = omni_flow_data_flow_v2::service::protocol::owner_socket(&socket);
    let listener = UnixListener::bind(&endpoint).unwrap();
    let owner_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        writeln!(
            stream,
            "{}",
            serde_json::json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},
                "endpoint":"deferred-drain-synthetic-fixture",
                "wire_revision":omni_flow_data_flow_v2::protocol::SERVICE_WIRE_REVISION}})
        )
        .unwrap();
        let _ = stream.read(&mut [0]);
    });
    let registry = Arc::new(crate::retained_forward::Registry::default());
    let req = request(&registry);
    let act = activation();
    let client = Arc::new(
        omni_flow_data_flow_v2::sdk::RpcClient::connect(
            &socket,
            omni_flow_data_flow_v2::sdk::RpcLimits::default(),
        )
        .unwrap(),
    );
    let factory = WorkerFactory {
        registry: registry.clone(),
        client,
        completions: Arc::new(crate::completion::Worker::default()),
        streams: None,
        pool_owner: None,
    };
    let guard = factory
        .create_owned(
            "{}".into(),
            "t-pp-race".into(),
            "[]".into(),
            vec!["host".into()],
            0,
            0,
            true,
            false,
            false,
        )
        .unwrap();
    {
        let mut state = guard.inner.state.lock();
        state.ready = true;
        state.checkpoint_ready = true;
        state.activation = Some(act.clone());
        state.activation_start = Some(0);
        state.request_mount = Some(WorkerRequestMount {
            request: req.clone(),
            activation: Some(act.clone()),
            submissions_closed: false,
        });
    }
    assert!(guard.has_request_mount_owned());
    let drain_guard = guard.clone();
    let mut drain_fut: Pin<Box<dyn Future<Output = Result<bool, crate::sequence_cleanup::Failure>> + Send>> =
        Box::pin(async move { drain_guard.wait_unmounted_and_drain_native(false).await });
    let mut cx = Context::from_waker(Waker::noop());
    assert!(matches!(drain_fut.as_mut().poll(&mut cx), Poll::Pending));
    // While mounted, the writer must NOT have been marked recording/recorded,
    // so the mounted stage's own activation checkpoint still succeeds.
    {
        let state = guard.inner.state.lock();
        assert!(!state.recording && !state.recorded);
    }
    guard.inner.record_activation_checkpoint_owned(&act, 0, None).unwrap();
    omni_native_runtime::task::block_on(guard.inner.wait_activation_checkpoint_owned(&act)).unwrap();
    // Simulate terminal unmount waking the deferred drain.
    {
        let mut state = guard.inner.state.lock();
        state.request_mount = None;
    }
    guard.inner.mount_changed.notify_waiters();
    let drained = omni_native_runtime::task::block_on(drain_fut).unwrap();
    assert!(!drained);
    assert!(guard.inner.state.lock().recorded);
    drop(guard);
    drop(factory);
    owner_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn settled_physically_drained_publication_failure_does_not_quarantine_worker() {
    use std::{
        io::{Read, Write},
        os::unix::net::UnixListener,
    };
    let settled_hb = CopyFailure::Group(
        "native publication failed",
        vec![DataFlowError::Metadata("provider heartbeat is not confirmed".into()).into()],
    );
    assert!(settled_hb.is_settled_publication_failure());
    assert!(CopyFailure::from(DataFlowError::Exhausted("oom".into())).is_settled_publication_failure());
    assert!(CopyFailure::from(DataFlowError::OperationFailed("settled".into())).is_settled_publication_failure());
    assert!(!CopyFailure::from(DataFlowError::Quarantined("dma unknown".into())).is_settled_publication_failure());
    assert!(!CopyFailure::from(DataFlowError::Metadata("corrupted schema".into())).is_settled_publication_failure());
    assert!(!CopyFailure::from(DataFlowError::Transfer("socket eof".into())).is_settled_publication_failure());
    assert!(!CopyFailure::Group("empty", vec![]).is_settled_publication_failure());
    assert!(!CopyFailure::Group(
        "mixed",
        vec![
            settled_hb.clone(),
            DataFlowError::Quarantined("dma unknown".into()).into(),
        ],
    )
    .is_settled_publication_failure());

    let directory = std::env::temp_dir().join(format!(
        "omni-settled-pub-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let socket = directory.join("owner");
    let endpoint = omni_flow_data_flow_v2::service::protocol::owner_socket(&socket);
    let listener = UnixListener::bind(&endpoint).unwrap();
    let owner_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        writeln!(
            stream,
            "{}",
            serde_json::json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},
                "endpoint":"settled-pub-fixture",
                "wire_revision":omni_flow_data_flow_v2::protocol::SERVICE_WIRE_REVISION}})
        )
        .unwrap();
        let _ = stream.read(&mut [0]);
    });
    let registry = Arc::new(crate::retained_forward::Registry::default());
    let req = request(&registry);
    let act = activation();
    let client = Arc::new(
        omni_flow_data_flow_v2::sdk::RpcClient::connect(
            &socket,
            omni_flow_data_flow_v2::sdk::RpcLimits::default(),
        )
        .unwrap(),
    );
    let factory = WorkerFactory {
        registry: registry.clone(),
        client,
        completions: Arc::new(crate::completion::Worker::default()),
        streams: None,
        pool_owner: None,
    };
    let guard = factory
        .create_owned(
            "{}".into(),
            "t-settled-pub".into(),
            "[]".into(),
            vec!["host".into()],
            0,
            0,
            true,
            false,
            false,
        )
        .unwrap();
    let worker_act = WorkerActivation {
        owner: guard.inner.clone(),
        activation: act.clone(),
    };
    let (resolve, pending) = omni_native_runtime::promise::promise::<PublicationOutcome>();
    assert!(resolve.resolve(PublicationOutcome {
        result: Err(settled_hb.clone()),
        compute_drained: true,
        physical_drained: true,
    }));
    {
        let mut state = guard.inner.state.lock();
        state.ready = true;
        state.checkpoint_ready = true;
        state.activation = Some(act.clone());
        state.activation_start = Some(0);
        state.request_mount = Some(WorkerRequestMount {
            request: req.clone(),
            activation: Some(act.clone()),
            submissions_closed: false,
        });
        state.publication_receipts.push(WorkerPublicationReceipt {
            operation: 77,
            canonical: "{}".into(),
            stream: None,
            receipt: PublicationReceipt::new(pending),
            activation: Some(act.clone()),
            source: Some(Arc::downgrade(&req)),
            final_context: None,
            publication_context: None,
            observed: false,
            physical_drained: false,
        });
    }

    // 1. Settled, physically-drained publication rejection yields settled error
    //    strings instead of unconfirmed physical Err, allowing checkpoint and
    //    worker close to retire cleanly without quarantining the scheduler.
    let close_settled = omni_native_runtime::task::block_on(
        guard
            .close_request_publication_submissions_owned(&req, Some(&worker_act))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(close_settled.len(), 1);
    assert!(close_settled[0].diagnostic_owned().contains("provider heartbeat is not confirmed"));

    guard
        .inner
        .record_activation_checkpoint_owned(&act, 0, None)
        .unwrap();
    let checkpoint_settled = omni_native_runtime::task::block_on(worker_act.wait_native_settled()).unwrap();
    assert_eq!(checkpoint_settled.len(), 1);
    assert!(act.completed.load(Ordering::Acquire));

    let (cancelled, drain_settled) = omni_native_runtime::task::block_on(guard.drain_native_settled(true)).unwrap();
    assert!(!cancelled);
    assert_eq!(drain_settled.len(), 1);
    assert!(guard.inner.state.lock().closed);

    // Legacy wait_locked_native preserves the original Failure::Group variant
    // (so Python callers still receive ExceptionGroup with original leaf types).
    let legacy_err = omni_native_runtime::task::block_on(guard.drain_native(true))
        .unwrap_err();
    assert!(
        matches!(legacy_err, CopyFailure::Group("native publication failed", _)),
        "got {legacy_err:?}"
    );
    assert!(legacy_err.diagnostic_owned().contains("provider heartbeat is not confirmed"));

    // 2. Unconfirmed physical drain (physical_drained == false) MUST still fail
    //    as unconfirmed Err so quarantine invariants are strictly preserved.
    let guard_unconfirmed = factory
        .create_owned(
            "{}".into(),
            "t-unconfirmed-pub".into(),
            "[]".into(),
            vec!["host".into()],
            0,
            0,
            true,
            false,
            false,
        )
        .unwrap();
    let (resolve2, pending2) = omni_native_runtime::promise::promise::<PublicationOutcome>();
    assert!(resolve2.resolve(PublicationOutcome {
        result: Err(settled_hb),
        compute_drained: false,
        physical_drained: false,
    }));
    {
        let mut state = guard_unconfirmed.inner.state.lock();
        state.ready = true;
        state.request_mount = Some(WorkerRequestMount {
            request: req.clone(),
            activation: None,
            submissions_closed: false,
        });
        state.publication_receipts.push(WorkerPublicationReceipt {
            operation: 88,
            canonical: "{}".into(),
            stream: None,
            receipt: PublicationReceipt::new(pending2),
            activation: None,
            source: Some(Arc::downgrade(&req)),
            final_context: None,
            publication_context: None,
            observed: false,
            physical_drained: false,
        });
    }
    let unconfirmed_err = omni_native_runtime::task::block_on(
        guard_unconfirmed
            .close_request_publication_submissions_owned(&req, None)
            .unwrap(),
    )
    .unwrap_err();
    assert!(unconfirmed_err.diagnostic_owned().contains("provider heartbeat is not confirmed"));
    assert!(omni_native_runtime::task::block_on(guard_unconfirmed.drain_native_settled(true)).is_err());

    drop(worker_act);
    drop(guard);
    drop(guard_unconfirmed);
    drop(factory);
    owner_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn striped_unallocated_rank_skips_publication_completion_without_error() {
    use std::{
        io::{Read, Write},
        os::unix::net::UnixListener,
    };
    use omni_flow_data_flow_v2::{
        global_param::request_refs::{RankComponent, RankSelection},
        lifecycle::OwnerToken,
        sdk::publication::PublicationPlan,
        service::models::{NativeKvComponent, NativeKvConfig, PageStripe},
    };
    let directory = std::env::temp_dir().join(format!(
        "striped-empty-pub-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let socket = directory.join("owner");
    let endpoint = omni_flow_data_flow_v2::service::protocol::owner_socket(&socket);
    let listener = UnixListener::bind(&endpoint).unwrap();
    let owner_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        writeln!(
            stream,
            "{}",
            serde_json::json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},
                "endpoint":"striped-empty-pub-fixture",
                "wire_revision":omni_flow_data_flow_v2::protocol::SERVICE_WIRE_REVISION}})
        )
        .unwrap();
        let _ = stream.read(&mut [0]);
    });
    let owner = OwnerToken { epoch: 1, id: 1 };
    let config = NativeKvConfig {
        resource: "cache".into(),
        component: "layer.0.k".into(),
        pool: None,
        rank: None,
        content_lookahead: 0,
        components: vec![
            NativeKvComponent {
                component: "layer.0.k".into(),
                pool: "pool-r0".into(),
                rank: RankComponent { rank: 0, component: 0 },
                resource: None,
                page_stripe: Some(PageStripe { stride: 2, first: 0 }),
            },
            NativeKvComponent {
                component: "layer.0.k".into(),
                pool: "pool-r1".into(),
                rank: RankComponent { rank: 1, component: 0 },
                resource: None,
                page_stripe: Some(PageStripe { stride: 2, first: 1 }),
            },
        ],
        independent_groups: false,
        resource_groups: vec![],
    };
    let receipt = serde_json::json!({
        "state": "prepared_group",
        "branches": [
            {"branch": 0, "assignment": {"read_slots": [], "cow_slot": null, "private_slots": [5]}}
        ]
    });
    let authority_value = serde_json::json!({
        "config": config,
        "components": config.components,
        "owner": owner,
        "request": 11,
        "operation": 20,
        "receipt": receipt,
        "first_operation": 100,
        "operation_count": 200,
    });
    let authority = serde_json::to_string(&authority_value).unwrap();
    let ticket = serde_json::to_string(&serde_json::json!({
        "owner": owner,
        "request": 11,
        "operation": 21,
        "allocation_operation": 20,
        "components": [0, 1],
        "slots": [10],
        "participants": [{"rank": 0, "component": 0}],
        "publication_delegate": 0,
    }))
    .unwrap();
    let capabilities = serde_json::to_string(&serde_json::json!([
        {"owner": owner, "request": 11, "operation": 21, "participant": {"rank": 0, "component": 0}, "pool": "pool-r0"}
    ]))
    .unwrap();
    let client = Arc::new(
        omni_flow_data_flow_v2::sdk::RpcClient::connect(
            &socket,
            omni_flow_data_flow_v2::sdk::RpcLimits::default(),
        )
        .unwrap(),
    );
    let lease = KvLease::import_forward_for_pool(
        client.clone(),
        serde_json::from_str(&authority).unwrap(),
        "pool-r1",
    )
    .unwrap();
    assert!(lease.is_striped_unallocated_pools(&["pool-r1".into()]).unwrap());
    assert!(!lease.is_striped_unallocated_pools(&["pool-r0".into()]).unwrap());
    let registry = Arc::new(crate::retained_forward::Registry::default());
    let factory = WorkerFactory {
        registry: registry.clone(),
        client,
        completions: Arc::new(crate::completion::Worker::default()),
        streams: None,
        pool_owner: None,
    };
    let guard = factory
        .create_owned(
            authority,
            ticket,
            capabilities,
            vec!["pool-r1".into()],
            1,
            0,
            true,
            false,
            false,
        )
        .unwrap();
    {
        let mut state = guard.inner.state.lock();
        state.ready = true;
        state.lease = Some(HeldLease::Kv(lease));
    }
    let plan = PublicationPlan {
        owner,
        request: 11,
        producer_operation: 22,
        allocation_operation: 20,
        parent_operation: 21,
        ranks: vec![RankSelection {
            participant: RankComponent { rank: 0, component: 0 },
            branch: 0,
            indices: vec![0],
        }],
        request_staging: false,
        publication_context: None,
    };
    let descriptor = serde_json::to_string(&plan).unwrap();
    guard
        .submit_publication_completion_owned(&descriptor, None)
        .unwrap();
    assert!(guard.inner.state.lock().publication_receipts.is_empty());
    let mut bad_plan = plan.clone();
    bad_plan.parent_operation = 999;
    assert!(guard
        .submit_publication_completion_owned(&serde_json::to_string(&bad_plan).unwrap(), None)
        .is_err());
    drop(guard);
    drop(factory);
    owner_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&directory);
}
