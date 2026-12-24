use super::*;
use crate::bindings::python::PythonBoundary as _;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Mutex,
};

struct PhysicalHost {
    pid: u32,
    ready: AtomicBool,
    calls: AtomicUsize,
    error: Py<PyAny>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    exited: Arc<AtomicBool>,
    caller: std::thread::ThreadId,
    release: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}
unsafe extern "C" fn retain(context: *const c_void) {
    unsafe {
        Arc::increment_strong_count(context.cast::<PhysicalHost>());
    }
}
unsafe extern "C" fn release(context: *const c_void) {
    drop(unsafe { Arc::from_raw(context.cast::<PhysicalHost>()) });
}
unsafe extern "C" fn invoke(context: *const c_void) -> i32 {
    restore(|py| {
        let owner = unsafe { &*context.cast::<PhysicalHost>() };
        assert_eq!(owner.pid, std::process::id());
        assert_eq!(owner.caller, std::thread::current().id());
        owner.calls.fetch_add(1, Ordering::SeqCst);
        if !owner.ready.load(Ordering::Acquire) {
            return Err(PyErr::from_value(owner.error.bind(py).clone()));
        }
        if let Some(release)=owner.release.lock().unwrap().take() {release.send(()).unwrap();}
        if let Some(thread) = owner.thread.lock().unwrap().take() {
            // The physical worker must attach to Python before it can exit.
            // Joining while holding GIL would deadlock this real worker.
            py.without_gil(|| thread.join()).unwrap();
        }
        Ok(())
    })
}
fn group(py: Python<'_>) -> Arc<Group> {
    Arc::new(Group {
        pid: std::process::id(),
        interpreter: interpreter(py).unwrap(),
        hooks: HostGroup::new(),
        _library: py.None(),
    })
}
fn host(py: Python<'_>, identity: usize) -> (Arc<PhysicalHost>, HostCloseV1) {
    let exited = Arc::new(AtomicBool::new(false));
    let output = exited.clone();
    // Readiness is an explicit physical gate. A legal GIL release during the
    // failing close attempt must not make the still-held fixture finish early.
    let (release_worker,ready)=std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        if ready.recv().is_ok() {
            crate::bindings::python::with_python(|_| output.store(true, Ordering::Release));
        }
    });
    let owner = Arc::new(PhysicalHost {
        pid: std::process::id(),
        ready: AtomicBool::new(false),
        calls: AtomicUsize::new(0),
        error: PyRuntimeError::new_err("original host still physically live")
            .value(py)
            .clone()
            .into_any()
            .unbind(),
        thread: Mutex::new(Some(thread)),
        exited,
        caller: std::thread::current().id(),
        release:Mutex::new(Some(release_worker)),
    });
    let api = HostCloseV1 {
        version: VERSION,
        size: std::mem::size_of::<HostCloseV1>() as u32,
        pid: std::process::id(),
        flags: 0,
        interpreter: interpreter(py).unwrap(),
        identity,
        context: Arc::as_ptr(&owner).cast(),
        retain: Some(retain),
        release: Some(release),
        invoke: Some(invoke),
        rollback: None,
    };
    (owner, api)
}
#[test]
fn attached_abi_preserves_actual_errors_dependencies_and_retry_joins_python_worker_without_gil() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let group = group(py);
        let context = Arc::as_ptr(&group).cast();
        let (original, api) = host(py, 1);
        received(py, unsafe { register_host(context, 0, &api) }).unwrap();
        let later = Arc::new(AtomicBool::new(false));
        let observed = later.clone();
        group
            .hooks
            .register(
                2,
                1,
                false,
                Arc::new(move || {
                    observed.store(true, Ordering::Release);
                    Ok(())
                }),
            )
            .unwrap();
        let error = received(py, unsafe { close_group(context) }).unwrap_err();
        assert!(!later.load(Ordering::Acquire));
        assert!(!original.exited.load(Ordering::Acquire));
        let exceptions = error
            .cause(py)
            .unwrap()
            .value(py)
            .getattr("exceptions")
            .unwrap();
        assert!(exceptions.get_item(0).unwrap().is(original.error.bind(py)));
        original.ready.store(true, Ordering::Release);
        received(py, unsafe { close_group(context) }).unwrap();
        assert!(original.exited.load(Ordering::Acquire));
        assert!(later.load(Ordering::Acquire));
        assert_eq!(original.calls.load(Ordering::SeqCst), 2);
        received(py, unsafe { close_group(context) }).unwrap();
        assert_eq!(original.calls.load(Ordering::SeqCst), 2);
        assert!(received(py, unsafe { register_host(context, 0, &api) })
            .unwrap_err()
            .to_string()
            .contains("closed"));
    });
}
#[test]
fn attached_registration_rejects_invalid_geometry_before_retaining_or_invoking_provider() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let group = group(py);
        let context = Arc::as_ptr(&group).cast();
        let (original, mut api) = host(py, 1);
        let baseline = Arc::strong_count(&original);
        api.size = std::mem::size_of::<Prefix>() as u32;
        assert!(received(py, unsafe { register_host(context, 0, &api) }).is_err());
        api.size = std::mem::size_of::<HostCloseV1>() as u32;
        api.flags = 2;
        assert!(received(py, unsafe { register_host(context, 0, &api) }).is_err());
        api.flags = 0;
        api.interpreter += 1;
        assert!(received(py, unsafe { register_host(context, 0, &api) }).is_err());
        api.interpreter -= 1;
        api.pid = api.pid.wrapping_add(1);
        assert!(received(py, unsafe { register_host(context, 0, &api) }).is_err());
        assert_eq!(Arc::strong_count(&original), baseline);
        assert_eq!(original.calls.load(Ordering::SeqCst), 0);
        original.ready.store(true, Ordering::Release);
        received(py, unsafe { invoke(api.context) }).unwrap();
    });
}

#[test]
fn actual_executor_self_shutdown_is_rejected_before_stopping_its_original_owner() {
    // This uses the same process-global worker pool as pinned_tests. In
    // particular it must not enqueue a Python step ahead of that test's
    // deliberately GIL-held native continuation on the same assigned worker.
    let _session=super::super::business::PINNED_TEST_SESSION.lock().unwrap();
    pyo3::prepare_freethreaded_python();
    let worker = crate::bindings::business::PinnedWorker::new().unwrap();
    let failure = worker
        .call(|py| super::super::business::shutdown_business_workers(py))
        .unwrap()
        .blocking_wait()
        .unwrap()
        .unwrap_err();
    assert!(failure.to_string().contains("cannot join its own domain"));
    assert_eq!(
        worker
            .call(|_| Ok(17))
            .unwrap()
            .blocking_wait()
            .unwrap()
            .unwrap(),
        17
    );
    let future = crate::task::submit_owned(async {
        crate::bindings::python::with_python(|py| super::super::future::drain_future_workers(py))
    })
    .unwrap();
    assert!(future
        .blocking_wait()
        .unwrap()
        .unwrap_err()
        .to_string()
        .contains("cannot block"));
    let (complete, result) = std::sync::mpsc::channel();
    assert!(crate::task::enqueue_completion(Box::new(move || {
        let rejected = crate::bindings::python::with_python(|py| {
            super::super::future::drain_future_workers(py).is_err()
        });
        complete.send(rejected).unwrap();
    })));
    assert!(result
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap());
}
