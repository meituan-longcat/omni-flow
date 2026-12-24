#[cfg(feature = "python")]
mod python_loop {
    use crate::completion_port::*;
    use std::{sync::{Arc, Mutex}, time::Duration, os::fd::AsRawFd};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use crate::bindings::python::PythonBoundary as _;

    #[pyclass]
    struct Receiver { port: Mutex<CompletionPort<i64>> }
    #[pymethods]
    impl Receiver {
        fn fileno(&self) -> i32 { self.port.lock().unwrap().as_raw_fd() }
        fn drain(&self) -> PyResult<Vec<i64>> { Ok(self.port.lock().unwrap().drain()?) }
        fn close(&self) { self.port.lock().unwrap().close(); }
    }

    #[test]
    fn asyncio_reader_delivers_native_results_and_unregisters_before_close() {
        pyo3::prepare_freethreaded_python();
        let port = CompletionPort::new(32).unwrap();
        let tickets = (0..32).map(|_|port.submitter().reserve().unwrap()).collect::<Vec<_>>();
        // Results can arrive before registration or while the loop is draining.
        let producer = std::thread::spawn(move || {
            for (index, ticket) in tickets.into_iter().enumerate() {
                ticket.complete(index as i64).unwrap();
                std::thread::sleep(Duration::from_micros(50));
            }
        });
        crate::bindings::python::with_python(|py| {
            let globals = PyDict::new(py);
            globals.set_item("receiver", Py::new(py, Receiver { port: Mutex::new(port) }).unwrap()).unwrap();
            let code = std::ffi::CString::new(r#"
import asyncio
async def exercise():
    loop = asyncio.get_running_loop()
    done = loop.create_future()
    observed = []
    def receive():
        observed.extend(receiver.drain())
        if len(observed) == 32 and not done.done():
            done.set_result(sorted(observed))
    fd = receiver.fileno()
    loop.add_reader(fd, receive)
    try:
        assert await asyncio.wait_for(done, 2) == list(range(32))
    finally:
        assert loop.remove_reader(fd)
        receiver.close()
asyncio.run(exercise())
"#).unwrap();
            py.run(&code, Some(&globals), None).unwrap();
            py.without_gil(||producer.join().unwrap());
        });
    }

    #[test]
    fn c32_native_tasks_complete_while_python_holds_gil() {
        pyo3::prepare_freethreaded_python();
        let mut port = CompletionPort::new(32).unwrap();
        crate::bindings::python::with_python(|_py| {
            let (done, wait) = std::sync::mpsc::channel();
            for value in 0..32 {
                let ticket = port.submitter().reserve().unwrap();
                let done = done.clone();
                crate::task::Task::spawn_background(async move {
                    ticket.complete(value).unwrap();
                    done.send(()).unwrap();
                });
            }
            // recv_timeout retains the GIL. Any Python callback in the native
            // completion path would deadlock this test until its deadline.
            for _ in 0..32 { wait.recv_timeout(Duration::from_secs(2)).unwrap(); }
            assert_eq!(port.drain().unwrap().len(), 32);
        });
    }

    #[test]
    #[ignore = "controlled C32 GIL experiment; not a model performance gate"]
    fn compare_c32_native_progress_under_gil_contention() {
        pyo3::prepare_freethreaded_python();
        for round in 0..3 {
            for port_mode in if round % 2 == 0 { [false, true] } else { [true, false] } {
                let polled = Arc::new(AtomicUsize::new(0));
                let mut port = CompletionPort::new(32).unwrap();
                let mut releases = Vec::new();
                let mut targets = Vec::new();
                let event_loop = crate::bindings::python::with_python(|py| {
                    let event_loop = py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap().unbind();
                    for value in 0..32i64 {
                        let (release, promise) = crate::promise::promise();
                        releases.push(release);
                        let polled = polled.clone();
                        let future = async move {
                            promise.await;
                            polled.fetch_add(1, Ordering::SeqCst);
                            Ok::<_, &'static str>(value)
                        };
                        if port_mode {
                            let ticket = port.submitter().reserve().unwrap();
                            targets.push(crate::bindings::future::direct_future_to_python_on_port(py, event_loop.clone_ref(py), ticket, future,
                                |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()),
                                |error| pyo3::exceptions::PyRuntimeError::new_err(error), ||Ok(())).unwrap());
                        } else {
                            targets.push(crate::bindings::future::direct_future_to_python(py, event_loop.clone_ref(py), future,
                                |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()),
                                |error| pyo3::exceptions::PyRuntimeError::new_err(error), ||Ok(())).unwrap());
                        }
                    }
                    event_loop
                });
                crate::bindings::python::with_python(|_py| {
                    let started = std::time::Instant::now();
                    for release in releases.drain(..) { release.resolve(()); }
                    // Controlled stall, not ordinary Python business timing.
                    std::thread::sleep(Duration::from_millis(100));
                    println!("C32_GIL round={round} mode={} completed_native={} window_us={}",
                        if port_mode {"port"} else {"direct"}, polled.load(Ordering::SeqCst), started.elapsed().as_micros());
                });
                let deadline = std::time::Instant::now();
                while polled.load(Ordering::SeqCst) != 32 {
                    assert!(deadline.elapsed() < Duration::from_secs(2));
                    std::thread::sleep(Duration::from_millis(1));
                }
                if port_mode {
                    let mut drained = 0;
                    while drained != 32 {
                        let completions = port.drain().unwrap();
                        drained += completions.len();
                        crate::bindings::python::with_python(|py| {
                            for completion in completions { completion.deliver(py).unwrap(); }
                        });
                        assert!(deadline.elapsed() < Duration::from_secs(2));
                        std::thread::yield_now();
                    }
                }
                // Settle adapters before the next variant shares the queue.
                loop {
                    let done = crate::bindings::python::with_python(|py| targets.iter().all(|t| t.bind(py).call_method0("done").unwrap().is_truthy().unwrap()));
                    if done { break; }
                    assert!(deadline.elapsed() < Duration::from_secs(2));
                    std::thread::sleep(Duration::from_millis(1));
                }
                crate::bindings::python::with_python(|py| { event_loop.call_method0(py, "close").unwrap(); drop(targets); });
            }
        }
    }
}
