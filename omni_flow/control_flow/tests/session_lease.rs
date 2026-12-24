use omni_flow_control::protocol::RequestKey;
use omni_flow_control::roles::lease::*;
use omni_flow_control::{Error, Result};
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

fn spec(id: usize, ttl: i64) -> LeaseSpec {
    LeaseSpec {
        request: RequestKey::new("session", format!("gc-{id}")).unwrap(),
        param_names: vec!["kv".into(), "history".into()],
        subscribers: vec![],
        downstream: vec![],
        ttl_ms: ttl,
    }
}
fn result(future: omni_flow_control::support::promise::Promise<Result<()>>) -> Result<()> {
    future.blocking_wait().unwrap()
}
fn until(mut check: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !check() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for physical lease action"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
struct Gate { ready: std::sync::atomic::AtomicBool, notify: omni_native_runtime::io::Notify }
impl Gate {
    fn new() -> Arc<Self> { Arc::new(Self {ready: false.into(), notify: omni_native_runtime::io::Notify::new()}) }
    async fn wait(&self) {
        loop {
            let notified = self.notify.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            if self.ready.load(Ordering::Acquire) { return; }
            notified.await;
        }
    }
    fn open(&self) { self.ready.store(true,Ordering::Release); self.notify.notify_waiters(); }
}
#[derive(Default)]
struct Backend {
    calls: Mutex<Vec<(LeaseAction, Vec<Value>)>>,
    acquire_gate: Option<Arc<Gate>>,
    acquire_result: Mutex<Vec<Result<bool>>>,
    renew_result: Mutex<Vec<Result<bool>>>,
    mm: Mutex<Vec<Vec<Option<MmAddress>>>>,
    lost: AtomicUsize,
    release_error: AtomicUsize,
    active: AtomicUsize,
    max_active: AtomicUsize,
    delay: bool,
}
impl LeaseBackend for Backend {
    fn lookup_mm_async<'a>(&'a self, _addresses: &'a [DownstreamAddress]) -> LeaseFuture<'a, Option<Vec<Option<MmAddress>>>> {
        Box::pin(async move {
        let mut mm = self.mm.lock().unwrap();
        Ok(if mm.is_empty() {
            None
        } else {
            Some(if mm.len() > 1 {
                mm.remove(0)
            } else {
                mm[0].clone()
            })
        })

        })
    }
    fn apply_async<'a>(&'a self, action: LeaseAction, _spec: &'a LeaseSpec, subscribers: &'a [Value]) -> LeaseFuture<'a, bool> {
        Box::pin(async move {
        self.calls
            .lock()
            .unwrap()
            .push((action, subscribers.to_vec()));
        let current = self.active.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_active.fetch_max(current, Ordering::AcqRel);
        if action == LeaseAction::Acquire {
            if let Some(gate) = &self.acquire_gate {
                gate.wait().await;
            }
        }
        if self.delay {
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.map_err(|e|Error::Runtime(e.to_string()))?;
        }
        self.active.fetch_sub(1, Ordering::AcqRel);
        let selected = match action {
            LeaseAction::Acquire => Some(&self.acquire_result),
            LeaseAction::Renew => Some(&self.renew_result),
            LeaseAction::Release => None,
        };
        if let Some(selected) = selected {
            let mut selected = selected.lock().unwrap();
            if !selected.is_empty() {
                return selected.remove(0);
            }
        }
        if action == LeaseAction::Release && self.release_error.load(Ordering::Acquire) != 0 {
            return Err(Error::Runtime("release RPC failed".into()));
        }
        Ok(true)

        })
    }
    fn lease_lost_async(&self) -> LeaseFuture<'_, ()> {
        Box::pin(async move {
        self.lost.fetch_add(1, Ordering::AcqRel);
        Ok(())

        })
    }
    fn release_failed(&self, _error: &Error) {
        self.release_error.fetch_add(1, Ordering::AcqRel);
    }
}
impl Backend {
    fn actions(&self) -> Vec<LeaseAction> {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .map(|(action, _)| *action)
            .collect()
    }
}

#[test]
fn stopping_pending_acquire_drains_late_owner_and_releases_exactly_once() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let gate = Gate::new();
    let backend = Arc::new(Backend {
        acquire_gate: Some(gate.clone()),
        ..Default::default()
    });
    let lease = manager.begin(spec(1, 60_000), backend.clone()).unwrap();
    until(|| backend.actions() == vec![LeaseAction::Acquire]);
    let closed_a = lease.finish();
    let closed_b = lease.finish();
    assert!(!closed_a.is_ready());
    assert!(!closed_b.is_ready());
    gate.open();
    result(lease.acquired()).unwrap();
    result(closed_a).unwrap();
    result(closed_b).unwrap();
    assert_eq!(
        backend.actions(),
        vec![LeaseAction::Acquire, LeaseAction::Release]
    );
    until(|| manager.active_count() == 0);
}

#[test]
fn renew_reacquires_owner_then_loss_invokes_hook_and_surfaces_after_release() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(Backend {
        acquire_result: Mutex::new(vec![Ok(true), Ok(true), Ok(false)]),
        renew_result: Mutex::new(vec![Ok(false), Ok(false)]),
        ..Default::default()
    });
    let lease = manager.begin(spec(2, 9), backend.clone()).unwrap();
    result(lease.acquired()).unwrap();
    until(|| backend.lost.load(Ordering::Acquire) == 1);
    assert!(
        lease.close_result().is_none(),
        "loss belongs to exit, not an invented immediate release"
    );
    assert!(result(lease.finish())
        .unwrap_err()
        .to_string()
        .contains("lease lost"));
    assert_eq!(
        backend.actions(),
        vec![
            LeaseAction::Acquire,
            LeaseAction::Renew,
            LeaseAction::Acquire,
            LeaseAction::Renew,
            LeaseAction::Acquire,
            LeaseAction::Release
        ]
    );
    assert_eq!(backend.lost.load(Ordering::Acquire), 1);
}

#[test]
fn false_acquire_and_empty_resources_never_release_an_unowned_lease() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(Backend {
        acquire_result: Mutex::new(vec![Ok(false)]),
        ..Default::default()
    });
    let lease = manager.begin(spec(3, 60_000), backend.clone()).unwrap();
    assert!(result(lease.acquired())
        .unwrap_err()
        .to_string()
        .contains("failed to acquire session"));
    result(lease.finish()).unwrap();
    assert_eq!(backend.actions(), vec![LeaseAction::Acquire]);
    let mut empty = spec(4, 60_000);
    empty.param_names.clear();
    let lease = manager.begin(empty, backend.clone()).unwrap();
    result(lease.acquired()).unwrap();
    result(lease.finish()).unwrap();
    assert_eq!(backend.actions(), vec![LeaseAction::Acquire]);
}

#[test]
fn renew_refresh_keeps_prior_subscribers_and_discovers_distinct_mm_incarnations() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(Backend {
        mm: Mutex::new(vec![
            vec![None, None],
            vec![
                Some(MmAddress {
                    port: 9100,
                    ipc_path: Some("first".into()),
                }),
                Some(MmAddress {
                    port: 9101,
                    ipc_path: None,
                }),
            ],
        ]),
        ..Default::default()
    });
    let mut input = spec(5, 9);
    input.subscribers.push(
        json!({"role":"decode","ip":"10.0.0.2","port":9100,"ipc_path":"first","extra":"keep"}),
    );
    input.downstream = vec![
        DownstreamAddress {
            role: "decode".into(),
            ip: "10.0.0.2".into(),
            service_port: 9000,
        },
        DownstreamAddress {
            role: "decode".into(),
            ip: "10.0.0.3".into(),
            service_port: 9001,
        },
    ];
    let lease = manager.begin(input, backend.clone()).unwrap();
    result(lease.acquired()).unwrap();
    until(|| {
        backend
            .calls
            .lock()
            .unwrap()
            .iter()
            .any(|(action, subscribers)| *action == LeaseAction::Renew && subscribers.len() == 2)
    });
    result(lease.finish()).unwrap();
    let calls = backend.calls.lock().unwrap();
    assert_eq!(calls[0].1.len(), 1);
    assert!(calls
        .iter()
        .all(|(_, subscribers)| subscribers[0]["extra"] == "keep"));
    assert_eq!(calls.last().unwrap().1.len(), 2);
}

#[test]
fn many_leases_suspend_io_without_serializing_physical_rpc() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(Backend {
        delay: true,
        ..Default::default()
    });
    let leases = (0..64)
        .map(|id| manager.begin(spec(id, 60_000), backend.clone()).unwrap())
        .collect::<Vec<_>>();
    for lease in &leases {
        result(lease.acquired()).unwrap();
    }
    let closes = leases.iter().map(SessionLease::finish).collect::<Vec<_>>();
    for close in closes {
        result(close).unwrap();
    }
    assert!(backend.max_active.load(Ordering::Acquire) > 1);
    assert!(backend.max_active.load(Ordering::Acquire) <= 64);
    assert_eq!(
        backend
            .actions()
            .iter()
            .filter(|action| **action == LeaseAction::Release)
            .count(),
        64
    );
    until(|| manager.active_count() == 0);
}

#[test]
fn renew_exception_precedes_suppressed_release_failure_and_skips_loss_hook() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(Backend {
        renew_result: Mutex::new(vec![Err(Error::Runtime("renew SDK failed".into()))]),
        release_error: AtomicUsize::new(1),
        ..Default::default()
    });
    let lease = manager.begin(spec(6, 9), backend.clone()).unwrap();
    result(lease.acquired()).unwrap();
    until(|| backend.actions().contains(&LeaseAction::Renew));
    assert!(result(lease.finish())
        .unwrap_err()
        .to_string()
        .contains("renew SDK failed"));
    assert_eq!(backend.lost.load(Ordering::Acquire), 0);
    assert_eq!(backend.release_error.load(Ordering::Acquire), 2);
    assert_eq!(backend.actions().last(), Some(&LeaseAction::Release));
}

#[derive(Default)]
struct GroupBackend {
    calls: Mutex<Vec<(String, LeaseAction)>>,
    prepare: Mutex<Vec<String>>,
    block_second: Option<Arc<Gate>>,
    fail_second: bool,
    fail_release: bool,
}
impl LeaseBackend for GroupBackend {
    fn lookup_mm_async<'a>(&'a self, _addresses: &'a [DownstreamAddress]) -> LeaseFuture<'a, Option<Vec<Option<MmAddress>>>> {
        Box::pin(async move {
        Ok(None)

        })
    }
    fn apply_async<'a>(&'a self, action: LeaseAction, spec: &'a LeaseSpec, _subscribers: &'a [Value]) -> LeaseFuture<'a, bool> {
        Box::pin(async move {
        self.calls
            .lock()
            .unwrap()
            .push((spec.request.gc_id().into(), action));
        if action == LeaseAction::Acquire && spec.request.gc_id() == "gc-2" {
            if let Some(gate) = &self.block_second {
                gate.wait().await;
            }
            return Ok(!self.fail_second);
        }
        if action == LeaseAction::Release && self.fail_release {
            return Err(Error::Runtime(format!(
                "release failed {}",
                spec.request.gc_id()
            )));
        }
        Ok(true)

        })
    }
    fn suppress_release_error(&self, _: &Error) -> bool {
        false
    }
}
struct Factory(Arc<GroupBackend>);
impl LeaseBackendFactory for Factory {
    fn prepare(&self, spec: &LeaseSpec) -> Result<Arc<dyn LeaseBackend>> {
        self.0
            .prepare
            .lock()
            .unwrap()
            .push(spec.request.gc_id().into());
        Ok(self.0.clone())
    }
}
fn group_specs() -> Vec<LeaseSpec> {
    (1..=3).map(|id| spec(id, 60_000)).collect()
}
#[test]
fn groups_enter_in_order_close_in_reverse_order_and_skip_empty_scopes() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(GroupBackend::default());
    let mut specs = group_specs();
    let mut empty = spec(0, 60_000);
    empty.param_names.clear();
    specs.insert(1, empty);
    let group = manager.begin_group(specs, Arc::new(Factory(backend.clone())));
    result(group.acquired()).unwrap();
    result(group.finish()).unwrap();
    assert_eq!(
        *backend.calls.lock().unwrap(),
        vec![
            ("gc-1".into(), LeaseAction::Acquire),
            ("gc-2".into(), LeaseAction::Acquire),
            ("gc-3".into(), LeaseAction::Acquire),
            ("gc-3".into(), LeaseAction::Release),
            ("gc-2".into(), LeaseAction::Release),
            ("gc-1".into(), LeaseAction::Release)
        ]
    );
    assert_eq!(
        *backend.prepare.lock().unwrap(),
        vec!["gc-1", "gc-2", "gc-3"]
    );
}
#[test]
fn group_failed_entry_rolls_back_before_publishing_error_and_never_enters_later_scopes() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(GroupBackend {
        fail_second: true,
        ..Default::default()
    });
    let group = manager.begin_group(group_specs(), Arc::new(Factory(backend.clone())));
    assert!(result(group.acquired())
        .unwrap_err()
        .to_string()
        .contains("failed to acquire"));
    result(group.finish()).unwrap();
    assert_eq!(
        *backend.calls.lock().unwrap(),
        vec![
            ("gc-1".into(), LeaseAction::Acquire),
            ("gc-2".into(), LeaseAction::Acquire),
            ("gc-1".into(), LeaseAction::Release)
        ]
    );
    assert_eq!(*backend.prepare.lock().unwrap(), vec!["gc-1", "gc-2"]);
}
#[test]
fn group_cancel_during_second_acquire_drains_its_late_owner_and_skips_third_scope() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let gate = Gate::new();
    let backend = Arc::new(GroupBackend {
        block_second: Some(gate.clone()),
        ..Default::default()
    });
    let group = manager.begin_group(group_specs(), Arc::new(Factory(backend.clone())));
    until(|| backend.calls.lock().unwrap().len() == 2);
    group.request_stop();
    let acquired = group.acquired();
    let closed = group.finish();
    assert!(!acquired.is_ready());
    assert!(!closed.is_ready());
    gate.open();
    result(acquired).unwrap();
    result(closed).unwrap();
    assert_eq!(
        *backend.calls.lock().unwrap(),
        vec![
            ("gc-1".into(), LeaseAction::Acquire),
            ("gc-2".into(), LeaseAction::Acquire),
            ("gc-2".into(), LeaseAction::Release),
            ("gc-1".into(), LeaseAction::Release)
        ]
    );
    assert_eq!(*backend.prepare.lock().unwrap(), vec!["gc-1", "gc-2"]);
}
#[test]
fn group_close_errors_preserve_async_exit_stack_override_order_and_still_close_every_scope() {
    let manager = SessionLeaseCoordinator::new().unwrap();
    let backend = Arc::new(GroupBackend {
        fail_release: true,
        ..Default::default()
    });
    let group = manager.begin_group(group_specs(), Arc::new(Factory(backend.clone())));
    result(group.acquired()).unwrap();
    assert!(result(group.finish())
        .unwrap_err()
        .to_string()
        .contains("release failed gc-1"));
    assert_eq!(
        backend
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, action)| *action == LeaseAction::Release)
            .count(),
        3
    );
}

#[test]
fn async_leases_progress_beyond_business_worker_count_and_drain_cancelled_acquire() {
    use omni_flow_control::support::promise::{promise, Resolver};
    struct AsyncBackend {
        gates: Mutex<Vec<Resolver<()>>>,
        releases: AtomicUsize,
    }
    impl LeaseBackend for AsyncBackend {
        fn apply_async<'a>(&'a self, action: LeaseAction, _: &'a LeaseSpec, _: &'a [Value]) -> LeaseFuture<'a, bool> {
            Box::pin(async move {
                if action == LeaseAction::Acquire {
                    let (release, wait) = promise();
                    self.gates.lock().unwrap().push(release);
                    wait.await.ok_or_else(|| Error::Runtime("gate disappeared".into()))?;
                } else if action == LeaseAction::Release {
                    self.releases.fetch_add(1, Ordering::AcqRel);
                }
                Ok(true)
            })
        }
    }
    let backend = Arc::new(AsyncBackend { gates: Mutex::new(vec![]), releases: AtomicUsize::new(0) });
    let coordinator = SessionLeaseCoordinator::new().unwrap();
    let leases = (0..32).map(|index| coordinator.begin(spec(index, 60_000), backend.clone()).unwrap()).collect::<Vec<_>>();
    until(|| backend.gates.lock().unwrap().len() == 32);
    let closed = leases.iter().map(|lease| lease.finish()).collect::<Vec<_>>();
    assert_eq!(backend.releases.load(Ordering::Acquire), 0);
    for gate in std::mem::take(&mut *backend.gates.lock().unwrap()) { gate.resolve(()); }
    for close in closed { result(close).unwrap(); }
    assert_eq!(backend.releases.load(Ordering::Acquire), 32);
}
