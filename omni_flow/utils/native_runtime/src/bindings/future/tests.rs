use super::*;
use pyo3::exceptions::PyRuntimeError;
use std::sync::mpsc;
use std::time::Duration;

fn integer(value: i64, py: Python<'_>) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}
fn exception(value: &'static str) -> PyErr { PyRuntimeError::new_err(value) }

#[test]
fn private_observer_transfers_result_without_changing_repeatable_reads() {
    pyo3::prepare_freethreaded_python();
    crate::bindings::python::with_python(|py| {
        let module = PyModule::from_code(py, c"import weakref\nclass View: pass\n",
            c"observer_view.py", c"observer_view").unwrap();
        let event_loop = py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap();
        let target = await_adapter::NativeResultWait::new_direct(py, event_loop.clone().unbind()).unwrap();
        assert!(target.call_method0(py, "_take_result").is_err());
        let value = module.getattr("View").unwrap().call0().unwrap();
        let weak = module.getattr("weakref").unwrap().getattr("ref").unwrap().call1((&value,)).unwrap();
        await_adapter::NativeResultWait::complete_direct(target.bind(py), Ok(value.unbind())).unwrap();
        let first = target.call_method0(py, "result").unwrap();
        let second = target.call_method0(py, "result").unwrap();
        assert!(first.bind(py).is(second.bind(py)));
        drop((first, second));
        let transferred = target.call_method0(py, "_take_result").unwrap();
        assert!(!weak.call0().unwrap().is_none());
        drop(transferred);
        assert!(weak.call0().unwrap().is_none(), "completed observer retained the consumed view");
        assert!(target.call_method0(py, "result").is_err());
        assert!(target.call_method0(py, "_take_result").is_err());
        event_loop.call_method0("close").unwrap();
    });
}

#[cfg(unix)]
#[test]
fn port_completion_is_invisible_until_completed_domain_frame_drops() {
    struct CompletedFrame {
        dropping: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }
    impl Future for CompletedFrame {
        type Output = PythonResult;
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
            Poll::Ready(Box::new(|py| integer(19, py)))
        }
    }
    impl Drop for CompletedFrame {
        fn drop(&mut self) {
            assert_eq!(unsafe { pyo3::ffi::PyGILState_Check() }, 0);
            self.dropping.send(()).unwrap();
            self.release.recv_timeout(Duration::from_secs(5)).unwrap();
        }
    }
    pyo3::prepare_freethreaded_python();
    let mut port = crate::completion_port::CompletionPort::new(1).unwrap();
    let target = crate::bindings::python::with_python(|py| {
        let event_loop = py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap().unbind();
        await_adapter::NativeResultWait::new_direct(py, event_loop).unwrap()
    });
    let (dropping, observed) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let owner = Arc::new(PythonWait {
        pid: std::process::id(),
        future: Mutex::new(Some(Box::pin(CompletedFrame {dropping, release: resume}))),
        target: WaitTarget::Loop(Mutex::new(Some((target, port.submitter().reserve().unwrap())))),
        polling: AtomicBool::new(false), notified: AtomicBool::new(false),
        cancelled: AtomicBool::new(false), queued: AtomicBool::new(false),
    });
    let worker = std::thread::spawn(move || {assert!(owner.poll_native().is_none());});
    observed.recv_timeout(Duration::from_secs(5)).unwrap();
    let premature = !port.drain().unwrap().is_empty();
    release.send(()).unwrap();
    worker.join().unwrap();
    assert!(!premature, "completion became visible before domain-owned view release");
    assert_eq!(port.drain().unwrap().len(), 1);
}

#[test]
fn immediate_poll_and_domain_drop_are_detached_but_conversion_is_attached() {
    struct Probe { panic: bool, dropped: Arc<AtomicBool> }
    impl Future for Probe {
        type Output = Result<i64, &'static str>;
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
            assert_eq!(unsafe { pyo3::ffi::PyGILState_Check() }, 0);
            assert!(!self.panic, "domain poll failure");
            Poll::Ready(Ok(19))
        }
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            self.dropped.store(unsafe { pyo3::ffi::PyGILState_Check() } == 0, Ordering::Release);
        }
    }
    pyo3::prepare_freethreaded_python();
    for panic in [false, true] {
        let dropped = Arc::new(AtomicBool::new(false));
        crate::bindings::python::with_python(|py| {
            let future = future_to_python(py, Probe { panic, dropped: dropped.clone() },
                |value, py| {
                    assert_ne!(unsafe { pyo3::ffi::PyGILState_Check() }, 0);
                    integer(value, py)
                }, exception).unwrap();
            assert!(future.bind(py).call_method0("done").unwrap().is_truthy().unwrap());
            let value = future.bind(py).call_method0("result");
            if panic { assert!(value.unwrap_err().to_string().contains("panicked")); }
            else { assert_eq!(value.unwrap().extract::<i64>().unwrap(), 19); }
        });
        assert!(dropped.load(Ordering::Acquire), "domain destructor ran holding the GIL");
    }
}

#[test]
fn queued_observers_survive_wake_bursts_and_independent_cancellation() {
    pyo3::prepare_freethreaded_python();
    let mut releases = Vec::new();
    let mut targets = Vec::new();
    crate::bindings::python::with_python(|py| {
        for index in 0..256 {
            let (release, ready) = crate::promise::promise();
            releases.push(release);
            let target = future_to_python(py, async move {
                ready.await.unwrap(); Ok::<_, &'static str>(index)
            }, integer, exception).unwrap();
            if index % 3 == 0 { target.call_method0(py, "cancel").unwrap(); }
            targets.push(target);
        }
    });
    std::thread::scope(|scope| {
        let mut releases = releases.into_iter();
        for _ in 0..8 {
            let chunk: Vec<_> = releases.by_ref().take(32).collect();
            scope.spawn(move || {
                for release in chunk { release.resolve(()); }
            });
        }
    });
    crate::task::drain();
    crate::bindings::python::with_python(|py| {
        for (index, target) in targets.iter().enumerate() {
            if index % 3 == 0 {
                assert!(target.call_method0(py, "cancelled").unwrap().extract::<bool>(py).unwrap());
            } else {
                assert_eq!(target.call_method0(py, "result").unwrap().extract::<usize>(py).unwrap(), index);
            }
        }
    });
}

#[test]
fn value_and_domain_error_reach_the_original_future() {
    pyo3::prepare_freethreaded_python();
    super::super::python::with_python(|py| {
        let value = future_to_python(py, async { Ok::<_, &'static str>(42) }, integer, exception).unwrap();
        assert_eq!(value.bind(py).call_method1("result", (2.,)).unwrap().extract::<i64>().unwrap(), 42);
        let failure = future_to_python(py, async { Err::<i64, _>("actual native failure") }, integer, exception).unwrap();
        let error = failure.bind(py).call_method1("result", (2.,)).unwrap_err();
        assert!(error.is_instance_of::<PyRuntimeError>(py));
        assert!(error.to_string().contains("actual native failure"));
    });
}

#[test]
fn wake_returns_while_the_interpreter_is_owned_by_another_thread() {
    pyo3::prepare_freethreaded_python();
    let slot = Arc::new(Mutex::new(None::<Waker>));
    let ready = Arc::new(AtomicBool::new(false));
    let (registered, registration) = mpsc::channel();
    let future = {
        let slot = slot.clone(); let ready = ready.clone();
        std::future::poll_fn(move |cx| {
            if ready.load(Ordering::Acquire) { return Poll::Ready(Ok::<i64, &'static str>(7)); }
            *slot.lock().unwrap() = Some(cx.waker().clone());
            let _ = registered.send(());
            Poll::Pending
        })
    };
    let target = super::super::python::with_python(|py| future_to_python(py, future, integer, exception).unwrap());
    registration.recv_timeout(Duration::from_secs(2)).unwrap();
    super::super::python::with_python(|py| {
        let (returned, receiver) = mpsc::channel();
        ready.store(true, Ordering::Release);
        let waker = slot.lock().unwrap().take().unwrap();
        let worker = std::thread::spawn(move || { waker.wake(); returned.send(()).unwrap(); });
        // Deliberately retain the GIL while waiting. An inline wake->poll->
        // Python completion would block this notifier until the GIL is released.
        let observed = receiver.recv_timeout(Duration::from_millis(300));
        py.without_gil(|| worker.join().unwrap());
        assert!(observed.is_ok(), "native notifier waited for Python completion");
        assert_eq!(target.bind(py).call_method1("result", (2.,)).unwrap().extract::<i64>().unwrap(), 7);
    });
}

#[test]
fn panic_completes_with_an_error_instead_of_stranding_the_waiter() {
    pyo3::prepare_freethreaded_python();
    super::super::python::with_python(|py| {
        let future = std::future::poll_fn(|_| -> Poll<Result<i64, &'static str>> { panic!("test panic") });
        let target = future_to_python(py, future, integer, exception).unwrap();
        let error = target.bind(py).call_method1("result", (2.,)).unwrap_err();
        assert!(error.is_instance_of::<PyRuntimeError>(py));
        assert!(error.to_string().contains("native bridge future panicked"));
    });
}

/// Controlled GIL-contention experiment, not an end-to-end performance gate.
#[test]
#[ignore = "explicit C32 latency experiment"]
fn c32_native_notifier_latency_under_gil_contention() {
    pyo3::prepare_freethreaded_python();
    let mut targets = Vec::new();
    let mut slots = Vec::new();
    let ready = Arc::new(AtomicBool::new(false));
    let (registered, registration) = mpsc::channel();
    for _ in 0..32 {
        let slot = Arc::new(Mutex::new(None::<Waker>));
        let future = {
            let slot = slot.clone();
            let ready = ready.clone();
            let registered = registered.clone();
            std::future::poll_fn(move |cx| {
                if ready.load(Ordering::Acquire) { return Poll::Ready(Ok::<i64, &'static str>(7)); }
                *slot.lock().unwrap() = Some(cx.waker().clone());
                let _ = registered.send(());
                Poll::Pending
            })
        };
        targets.push(crate::bindings::python::with_python(|py| future_to_python(py, future, integer, exception).unwrap()));
        slots.push(slot);
        registration.recv_timeout(Duration::from_secs(2)).unwrap();
    }
    let barrier = Arc::new(std::sync::Barrier::new(33));
    let (measured, measurements) = mpsc::channel();
    let mut workers = Vec::new();
    crate::bindings::python::with_python(|_| {
        ready.store(true, Ordering::Release);
        for slot in slots {
            let waker = slot.lock().unwrap().take().unwrap();
            let barrier = barrier.clone();
            let measured = measured.clone();
            workers.push(std::thread::spawn(move || {
                barrier.wait();
                let start = std::time::Instant::now();
                waker.wake();
                measured.send(start.elapsed().as_secs_f64() * 1000.).unwrap();
            }));
        }
        barrier.wait();
        // Native sleep intentionally retains the interpreter lock for 100 ms.
        std::thread::sleep(Duration::from_millis(100));
    });
    for worker in workers { worker.join().unwrap(); }
    let mut latencies: Vec<f64> = (0..32).map(|_| measurements.recv_timeout(Duration::from_secs(2)).unwrap()).collect();
    latencies.sort_by(f64::total_cmp);
    println!("C32_NATIVE_WAKE_MS count=32 mean={:.6} p50={:.6} p95={:.6} max={:.6}",
        latencies.iter().sum::<f64>() / 32., latencies[15], latencies[30], latencies[31]);
    crate::bindings::python::with_python(|py| {
        for target in targets {
            assert_eq!(target.bind(py).call_method1("result", (2.,)).unwrap().extract::<i64>().unwrap(), 7);
        }
    });
}

#[test]
fn owned_operation_finishes_after_python_observer_cancellation() {
    pyo3::prepare_freethreaded_python();
    let (resolve, pending)=crate::promise::promise::<()>();
    let (finished, observed)=mpsc::channel();
    let target=crate::bindings::python::with_python(|py| owned_future_to_python(py, async move {
        pending.await.ok_or("operation lost")?;
        finished.send(()).unwrap();
        Ok::<_, &'static str>(7)
    }, integer, exception).unwrap());
    crate::bindings::python::with_python(|py| {assert!(target.call_method0(py,"cancel").unwrap().extract::<bool>(py).unwrap());});
    resolve.resolve(());
    observed.recv_timeout(Duration::from_secs(2)).unwrap();
    crate::bindings::python::with_python(|py| {assert!(target.call_method0(py,"cancelled").unwrap().extract::<bool>(py).unwrap());});
}

#[cfg(unix)]
mod loop_port {
    use super::*;
    use crate::completion_port::CompletionPort;
    use std::os::fd::AsRawFd;
    use pyo3::types::{PyDict, PyList};

    #[pyclass]
    struct Receiver { port: Mutex<CompletionPort<PythonCompletion>> }
    #[pymethods]
    impl Receiver {
        fn fileno(&self) -> i32 { self.port.lock().unwrap().as_raw_fd() }
        fn drain(&self, py: Python<'_>) -> PyResult<()> {
            let completions = self.port.lock().unwrap().drain()?;
            for completion in completions { completion.deliver(py)?; }
            Ok(())
        }
        fn close(&self) { self.port.lock().unwrap().close(); }
    }

    #[test]
    fn owner_loop_preserves_values_errors_cancellation_and_callback_context() {
        pyo3::prepare_freethreaded_python();
        for port_mode in [false, true] {
        crate::bindings::python::with_python(|py| {
            let event_loop = py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap().unbind();
            let port = CompletionPort::new(32).unwrap();
            let mut releases = Vec::new();
            let mut targets = Vec::new();
            let conversion_thread = std::thread::current().id();
            for value in 0..32i64 {
                let (release, promise) = crate::promise::promise();
                releases.push(release);
                let future = async move { promise.await.unwrap() };
                targets.push(if port_mode {
                    direct_future_to_python_on_port(py, event_loop.clone_ref(py),
                        port.submitter().reserve().unwrap(), future,
                        move |value, py| {
                            assert_eq!(std::thread::current().id(), conversion_thread);
                            integer(value, py)
                        }, exception, ||Ok(())).unwrap()
                } else {
                    direct_future_to_python(py, event_loop.clone_ref(py), future, integer, exception, ||Ok(())).unwrap()
                });
                let _ = value;
            }
            let producer = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                for (index, release) in releases.into_iter().enumerate() {
                    release.resolve(if index == 1 {Err("publication failed")} else {Ok(index as i64)});
                }
            });
            let globals = PyDict::new(py);
            globals.set_item("loop", event_loop.bind(py)).unwrap();
            globals.set_item("targets", PyList::new(py, targets).unwrap()).unwrap();
            globals.set_item("receiver", Py::new(py, Receiver { port: Mutex::new(port) }).unwrap()).unwrap();
            let code = std::ffi::CString::new(r#"
import asyncio, contextvars
async def exercise():
    marker = contextvars.ContextVar('marker')
    observed = []
    marker.set('submit')
    targets[2].add_done_callback(lambda future: observed.append(marker.get()))
    marker.set('later')
    targets[0].cancel('detach observer')
    fd = receiver.fileno()
    loop.add_reader(fd, receiver.drain)
    try:
        result = await asyncio.wait_for(asyncio.gather(*targets, return_exceptions=True), 2)
        assert isinstance(result[0], asyncio.CancelledError)
        assert isinstance(result[1], RuntimeError) and str(result[1]) == 'publication failed'
        assert result[2:] == list(range(2, 32))
        assert observed == ['submit']
        try:
            await asyncio.gather(targets[0])
            raise AssertionError('cancelled gather unexpectedly succeeded')
        except asyncio.CancelledError as exc:
            assert exc.args == ('detach observer',)
    finally:
        assert loop.remove_reader(fd)
        receiver.close()
try:
    loop.run_until_complete(exercise())
finally:
    loop.close()
"#).unwrap();
            py.run(&code, Some(&globals), None).unwrap();
            py.without_gil(|| producer.join().unwrap());
        });
        }
    }
    #[pyclass]
    struct Factory { sender: crate::completion_port::Submitter<PythonCompletion> }
    #[pymethods]
    impl Factory {
        #[pyo3(signature=(event_loop, port_mode, bound_port=None))]
        fn batch(&self, py: Python<'_>, event_loop: Py<PyAny>, port_mode: bool, bound_port: Option<PyRef<'_,super::super::NativeCompletionPort>>) -> PyResult<Vec<Py<PyAny>>> {
            let mut releases = Vec::new();
            let mut targets = Vec::new();
            for value in 0..32i64 {
                let (release, promise) = crate::promise::promise();
                releases.push((release, value));
                let future = async move { Ok::<_, &'static str>(promise.await.unwrap()) };
                targets.push(if port_mode && bound_port.is_some() {
                    super::super::bound_future_to_python(py,event_loop.clone_ref(py),bound_port.as_ref().unwrap(),
                        future,integer,exception,||Ok(()))?
                } else if port_mode {
                    direct_future_to_python_on_port(py, event_loop.clone_ref(py),
                        self.sender.reserve().map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?,
                        future, integer, exception, ||Ok(()))?
                } else {
                    direct_future_to_python(py, event_loop.clone_ref(py), future, integer, exception, ||Ok(()))?
                });
            }
            for (release, value) in releases { release.resolve(value); }
            Ok(targets)
        }
    }

    #[test]
    #[ignore = "C32 loop delivery microbenchmark, not model CI"]
    fn compare_c32_owner_loop_delivery() { benchmark_loop(false); }

    #[test]
    #[ignore = "C32 production binding microbenchmark, not model CI"]
    fn compare_c32_bound_loop_delivery() { benchmark_loop(true); }

    fn benchmark_loop(bound: bool) {
        pyo3::prepare_freethreaded_python();
        crate::bindings::python::with_python(|py| {
            let port = CompletionPort::new(32).unwrap();
            let sender = port.submitter();
            let globals = PyDict::new(py);
            let receiver=if bound {
                py.get_type::<super::super::NativeCompletionPort>().call0().unwrap().unbind()
            } else {
                Py::new(py, Receiver { port: Mutex::new(port) }).unwrap().into_any()
            };
            globals.set_item("receiver", receiver).unwrap();
            globals.set_item("bound", bound).unwrap();
            globals.set_item("factory", Py::new(py, Factory { sender }).unwrap()).unwrap();
            let code = std::ffi::CString::new(r#"
import asyncio, time, json
async def exercise():
    loop = asyncio.get_running_loop()
    fd = receiver.fileno()
    loop.add_reader(fd, receiver.drain)
    try:
        for round in range(3):
            for port_mode in ([False, True] if round % 2 == 0 else [True, False]):
                samples = []
                for i in range(210):
                    start = time.perf_counter_ns()
                    targets = factory.batch(loop, port_mode, receiver if bound else None)
                    assert await asyncio.gather(*targets) == list(range(32))
                    elapsed = (time.perf_counter_ns() - start) / 1000
                    if i >= 10:
                        samples.append(elapsed)
                ordered = sorted(samples)
                print(('C32_BOUND ' if bound else 'C32_LOOP ') + json.dumps(dict(round=round, mode='port' if port_mode else 'direct',
                    batches=len(samples), completions=len(samples)*32, samples_us=samples,
                    batch_avg_us=sum(samples)/len(samples), batch_p95_us=ordered[189], batch_p99_us=ordered[197])), flush=True)
    finally:
        loop.remove_reader(fd)
        receiver.close()
asyncio.run(exercise())
"#).unwrap();
            py.run(&code, Some(&globals), None).unwrap();
        });
    }

}

#[cfg(unix)]
#[test]
fn owned_port_operation_drains_after_observer_cancel_and_port_close() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let module=PyModule::new(py,"owned_port_test").unwrap();
        super::register(&module).unwrap();
        let port_obj=module.getattr("NativeCompletionPort").unwrap().call0().unwrap();
        let port=port_obj.extract::<PyRef<'_,super::NativeCompletionPort>>().unwrap();
        let event_loop=py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap();
        let (sender, pending)=crate::promise::promise::<()>();
        let (finished, done)=std::sync::mpsc::channel();
        let target=super::bound_owned_future_to_python(py,event_loop.clone().unbind(),&port,
            async move { pending.await; finished.send(()).unwrap(); Ok::<i32,String>(17) },
            |v:i32,py|Ok(v.into_pyobject(py)?.into_any().unbind()),
            pyo3::exceptions::PyRuntimeError::new_err,||Ok(())).unwrap();
        target.call_method0(py,"cancel").unwrap();
        port_obj.call_method0("close").unwrap();
        sender.resolve(());
        // Hold the GIL: native terminal bookkeeping must not depend on it.
        done.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert!(target.call_method0(py,"cancelled").unwrap().is_truthy(py).unwrap());
        event_loop.call_method0("close").unwrap();
    });
}

#[test]
fn concurrent_python_completions_cannot_occupy_native_future_workers() {
    pyo3::prepare_freethreaded_python();
    crate::bindings::python::with_python(|py| {
        let mut targets = Vec::new();
        let mut completions = Vec::new();
        let (polled, observed) = mpsc::channel();
        for _ in 0..4 {
            let (ready, result) = crate::promise::promise();
            let polled = polled.clone();
            targets.push(future_to_python(py, async move {
                result.await.unwrap();
                polled.send(()).unwrap();
                Ok::<i64, &'static str>(31)
            }, integer, exception).unwrap());
            completions.push(ready);
        }
        // Retain GIL until all four observations have reached conversion. On
        // the old shared queue they occupy every native future worker here.
        for complete in completions { complete.resolve(()); }
        for _ in 0..4 { observed.recv_timeout(Duration::from_secs(2)).unwrap(); }
        let (started, native) = mpsc::channel();
        crate::task::Task::spawn_background(async move { started.send(()).unwrap(); });
        let progressed = native.recv_timeout(Duration::from_secs(2));
        assert!(progressed.is_ok(), "Python completions blocked independent native work");
        for target in targets {
            assert_eq!(target.call_method1(py,"result",(2.,)).unwrap().extract::<i64>(py).unwrap(),31);
        }
    });
}


#[test]
fn explicit_owner_cancellation_waits_for_native_terminal_and_keeps_physical_failure_cause() {
    use std::sync::{Arc,atomic::{AtomicUsize,Ordering}};
    pyo3::prepare_freethreaded_python();
    crate::bindings::python::with_python(|py| {
        let event_loop=py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap();
        let target=await_adapter::NativeResultWait::new_direct(py,event_loop.clone().unbind()).unwrap();
        let cancelled=Arc::new(AtomicUsize::new(0));let calls=cancelled.clone();
        target.borrow(py).bind_owner_cancel(Arc::new(move ||{calls.fetch_add(1,Ordering::SeqCst);}));
        assert!(target.call_method0(py,"cancel").unwrap().is_truthy(py).unwrap());
        assert!(target.call_method0(py,"cancel").unwrap().is_truthy(py).unwrap());
        assert_eq!(cancelled.load(Ordering::SeqCst),1);
        assert!(!target.call_method0(py,"done").unwrap().is_truthy(py).unwrap());
        assert!(!target.call_method0(py,"cancelled").unwrap().is_truthy(py).unwrap());
        assert!(target.call_method0(py,"result").unwrap_err().is_instance(py,&py.import("asyncio").unwrap().getattr("InvalidStateError").unwrap()));
        await_adapter::NativeResultWait::complete_direct(target.bind(py),Err(PyRuntimeError::new_err("actual physical owner failed"))).unwrap();
        assert!(target.call_method0(py,"done").unwrap().is_truthy(py).unwrap());
        assert!(target.call_method0(py,"cancelled").unwrap().is_truthy(py).unwrap());
        let error=target.call_method0(py,"result").unwrap_err();
        assert!(error.is_instance(py,&py.import("asyncio").unwrap().getattr("CancelledError").unwrap()));
        assert!(error.cause(py).unwrap().to_string().contains("actual physical owner failed"));
        let physical=crate::bindings::errors::PhysicalFailureTypes::new(py,vec![],vec![]).unwrap();
        assert!(physical.unconfirmed(py,&error).unwrap());
        event_loop.call_method0("close").unwrap();
    });
}

#[test]
fn cleanup_failure_priority_preserves_actual_exception_after_repeated_cancellation() {
    use std::sync::{Arc,atomic::{AtomicUsize,Ordering}};
    pyo3::prepare_freethreaded_python();
    crate::bindings::python::with_python(|py| {
        let event_loop=py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap();
        let target=await_adapter::NativeResultWait::new_direct(py,event_loop.clone().unbind()).unwrap();
        let count=Arc::new(AtomicUsize::new(0));let calls=count.clone();
        target.borrow(py).bind_owner_cancel_with_priority(Arc::new(move ||{calls.fetch_add(1,Ordering::SeqCst);}),OwnerCancelPriority::FailureFirst);
        target.call_method1(py,"cancel",("first",)).unwrap();
        target.call_method1(py,"cancel",("second",)).unwrap();
        assert_eq!(count.load(Ordering::SeqCst),1);
        assert!(!target.call_method0(py,"done").unwrap().is_truthy(py).unwrap());
        let failure=PyRuntimeError::new_err("actual cleanup failed");
        let identity=failure.value(py).as_ptr();
        await_adapter::NativeResultWait::complete_direct(target.bind(py),Err(failure)).unwrap();
        assert!(!target.call_method0(py,"cancelled").unwrap().is_truthy(py).unwrap());
        assert_eq!(target.call_method0(py,"result").unwrap_err().value(py).as_ptr(),identity);
        event_loop.call_method0("close").unwrap();
    });
}

#[test]
fn cleanup_success_priority_delays_first_cancellation_until_physical_return() {
    pyo3::prepare_freethreaded_python();
    crate::bindings::python::with_python(|py| {
        let event_loop=py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap();
        let target=await_adapter::NativeResultWait::new_direct(py,event_loop.clone().unbind()).unwrap();
        target.borrow(py).bind_owner_cancel_with_priority(Arc::new(||{}),OwnerCancelPriority::FailureFirst);
        target.call_method1(py,"cancel",("first",)).unwrap();
        target.call_method1(py,"cancel",("second",)).unwrap();
        assert!(!target.call_method0(py,"done").unwrap().is_truthy(py).unwrap());
        await_adapter::NativeResultWait::complete_direct(target.bind(py),Ok(py.None())).unwrap();
        assert!(target.call_method0(py,"cancelled").unwrap().is_truthy(py).unwrap());
        let error=target.call_method0(py,"result").unwrap_err();
        assert!(error.is_instance(py,&py.import("asyncio").unwrap().getattr("CancelledError").unwrap()));
        assert_eq!(error.value(py).getattr("args").unwrap().extract::<(String,)>().unwrap().0,"first");
        let physical=crate::bindings::errors::PhysicalFailureTypes::new(py,vec![],vec![]).unwrap();
        assert!(!physical.unconfirmed(py,&error).unwrap());
        let made=PyErr::from_value(target.call_method0(py,"_make_cancelled_error").unwrap().into_bound(py));
        assert!(!physical.unconfirmed(py,&made).unwrap());
        let bare=PyErr::from_value(py.import("asyncio").unwrap().getattr("CancelledError").unwrap().call0().unwrap());
        assert!(physical.unconfirmed(py,&bare).unwrap());
        event_loop.call_method0("close").unwrap();
    });
}
