//! Native Role request ownership, physical draining and quarantine behavior.
use omni_flow_control::protocol::RequestKey;
use omni_flow_control::roles::lease::*;
use omni_flow_control::roles::lease_boundary::*;
use omni_flow_control::{Error, Result};
use serde_json::Value;
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Backend {
    calls: Mutex<Vec<(String, LeaseAction)>>,
    gate: Option<Arc<(std::sync::atomic::AtomicBool, omni_native_runtime::io::Notify)>>,
}
impl LeaseBackend for Backend {
    fn apply_async<'a>(&'a self, action: LeaseAction, spec: &'a LeaseSpec, _: &'a [Value]) -> LeaseFuture<'a, bool> {
        Box::pin(async move {
        let name = spec.param_names[0].clone();
        self.calls.lock().unwrap().push((name.clone(), action));
        if action == LeaseAction::Acquire && name == "b" {
            if let Some(gate) = &self.gate {
                loop {
                    let notified=gate.1.notified();let mut notified=std::pin::pin!(notified);notified.as_mut().enable();
                    if gate.0.load(std::sync::atomic::Ordering::Acquire) {break;}
                    notified.await;
                }
            }
        }
        Ok(true)
        })
    }
}
struct Factory(Arc<Backend>);
impl LeaseBackendFactory for Factory {
    fn prepare(&self, _: &LeaseSpec) -> Result<Arc<dyn LeaseBackend>> {
        Ok(self.0.clone())
    }
}
fn request() -> RequestKey {
    RequestKey::new("session", "call").unwrap()
}
fn specs(names: &[&str]) -> Vec<LeaseSpec> {
    names
        .iter()
        .map(|name| LeaseSpec {
            request: request(),
            param_names: vec![(*name).into()],
            subscribers: vec![],
            downstream: vec![],
            ttl_ms: 60_000,
        })
        .collect()
}
fn close(boundary: &RoleLeaseBoundary, owner: &Arc<RoleLeaseEntry>) -> Result<()> {
    boundary.finish_entry(owner).blocking_wait().unwrap()
}
fn until(mut predicate: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(2);
    while !predicate() {
        assert!(Instant::now() < end);
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn simultaneous_origin_and_remote_initializers_share_one_native_owner() {
    let boundary = RoleLeaseBoundary::new().unwrap();
    let backend = Arc::new(Backend::default());
    let start = Arc::new(Barrier::new(32));
    let owners = std::thread::scope(|scope| {
        let jobs = (0..32)
            .map(|_| {
                let boundary = boundary.clone();
                let backend = backend.clone();
                let start = start.clone();
                scope.spawn(move || {
                    start.wait();
                    let owner = boundary
                        .prepare(request(), specs(&["a"]), Arc::new(Factory(backend)))
                        .unwrap();
                    omni_native_runtime::task::block_on(owner.acquired()).unwrap();
                    owner
                })
            })
            .collect::<Vec<_>>();
        jobs.into_iter()
            .map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(owners.iter().all(|owner| Arc::ptr_eq(owner, &owners[0])));
    assert_eq!(boundary.active_count(), 1);
    assert_eq!(boundary.physical_count(), 1);
    let closes = owners
        .iter()
        .map(|owner| boundary.finish_entry(owner))
        .collect::<Vec<_>>();
    for closed in closes {
        closed.blocking_wait().unwrap().unwrap();
    }
    assert_eq!(boundary.active_count(), 0);
    assert_eq!(boundary.physical_count(), 0);
    assert_eq!(
        *backend.calls.lock().unwrap(),
        vec![
            ("a".into(), LeaseAction::Acquire),
            ("a".into(), LeaseAction::Release)
        ]
    );
    boundary
        .finish(&request())
        .blocking_wait()
        .unwrap()
        .unwrap();
}

#[test]
fn finalizer_waits_for_pending_acquire_and_never_enters_the_next_group() {
    let gate = Arc::new((std::sync::atomic::AtomicBool::new(false), omni_native_runtime::io::Notify::new()));
    let backend = Arc::new(Backend {
        gate: Some(gate.clone()),
        ..Default::default()
    });
    let boundary = RoleLeaseBoundary::new().unwrap();
    let owner = boundary
        .prepare(
            request(),
            specs(&["a", "b", "c"]),
            Arc::new(Factory(backend.clone())),
        )
        .unwrap();
    until(|| backend.calls.lock().unwrap().len() == 2);
    let closed = boundary.finish_entry(&owner);
    assert!(!closed.is_ready());
    assert_eq!(boundary.active_count(), 1);
    gate.0.store(true,std::sync::atomic::Ordering::Release);
    gate.1.notify_waiters();
    closed.blocking_wait().unwrap().unwrap();
    assert_eq!(boundary.active_count(), 0);
    assert_eq!(boundary.physical_count(), 0);
    assert_eq!(
        *backend.calls.lock().unwrap(),
        vec![
            ("a".into(), LeaseAction::Acquire),
            ("b".into(), LeaseAction::Acquire),
            ("b".into(), LeaseAction::Release),
            ("a".into(), LeaseAction::Release)
        ]
    );
}

#[test]
fn quarantine_retains_the_existing_lease_and_rejects_logical_finalization() {
    let boundary = RoleLeaseBoundary::new().unwrap();
    let backend = Arc::new(Backend::default());
    let owner = boundary
        .prepare(request(), specs(&["a"]), Arc::new(Factory(backend.clone())))
        .unwrap();
    omni_native_runtime::task::block_on(owner.acquired()).unwrap();
    boundary.quarantine(&request(), "MM release timed out".into());
    assert!(close(&boundary, &owner)
        .unwrap_err()
        .to_string()
        .contains("quarantined"));
    assert_eq!(boundary.active_count(), 1);
    assert_eq!(boundary.physical_count(), 1);
    assert_eq!(
        *backend.calls.lock().unwrap(),
        vec![("a".into(), LeaseAction::Acquire)]
    );
}

#[test]
fn ownership_rejects_foreign_request_specs_and_foreign_boundary_finalizers() {
    let first = RoleLeaseBoundary::new().unwrap();
    let second = RoleLeaseBoundary::new().unwrap();
    let backend = Arc::new(Backend::default());
    let mut invalid = specs(&["a"]);
    invalid[0].request = RequestKey::new("session", "other").unwrap();
    assert!(matches!(
        first.prepare(request(), invalid, Arc::new(Factory(backend.clone()))),
        Err(Error::Runtime(_))
    ));
    assert_eq!(first.active_count(), 0);
    assert!(backend.calls.lock().unwrap().is_empty());
    let owner = first
        .prepare(request(), specs(&["a"]), Arc::new(Factory(backend.clone())))
        .unwrap();
    omni_native_runtime::task::block_on(owner.acquired()).unwrap();
    assert!(close(&second, &owner)
        .unwrap_err()
        .to_string()
        .contains("another Role boundary"));
    assert_eq!(backend.calls.lock().unwrap().len(), 1);
    close(&first, &owner).unwrap();
}
