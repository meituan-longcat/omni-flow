//! Explicit interpreter entry/exit used by every native extension.
//! A released GIL does not make a synchronous call safe on an asyncio loop.
use pyo3::{marker::Ungil, prelude::*};

#[inline]
#[track_caller]
pub fn with_python<F, R>(operation: F) -> R
where F: for<'py> FnOnce(Python<'py>) -> R {
    static DIAGNOSTICS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*DIAGNOSTICS.get_or_init(|| std::env::var("OMNI_FLOW_INTERPRETER_DIAGNOSTICS").as_deref() == Ok("1")) {
        return Python::with_gil(operation);
    }
    let caller = std::panic::Location::caller();
    let start = std::time::Instant::now();
    let (result, entered, callback) = Python::with_gil(|py| {
        let entered = start.elapsed();
        let callback = std::time::Instant::now();
        let result = operation(py);
        (result, entered, callback.elapsed())
    });
    // Entry wall includes scheduling, attachment and timer overhead.
    // Callback wall may release the interpreter; it is NOT exclusive GIL hold.
    // An outer attachment can still hold the GIL after this scope. Explicitly
    // release it for stderr IO; the diagnostic's extra attachment is unmeasured.
    // Only completed callbacks are recorded; panic attempts are not a census.
    let boundary = start.elapsed();
    Python::with_gil(|py| py.allow_threads(|| {
        eprintln!("[detail.native.interpreter] pid={} thread={:?} file={} line={} entry_wall_ns={} callback_wall_ns={} boundary_wall_ns={}",
            std::process::id(), std::thread::current().id(), caller.file(), caller.line(),
            entered.as_nanos(), callback.as_nanos(), boundary.as_nanos());
    }));
    result
}

/// Access bounded native state, releasing the interpreter on contention.
/// The native guard must be dropped before reacquiring the interpreter. The
/// callback must not enter Python or perform IO; use `without_gil` for IO.
/// This remains a synchronous call and can still block an asyncio loop.
pub fn with_native_lock<S: Send, T: Send>(
    state: &parking_lot::Mutex<S>,
    py: Python<'_>,
    access: impl FnOnce(&mut S) -> T + Send,
) -> T {
    if let Some(mut state) = state.try_lock() {
        access(&mut state)
    } else {
        py.without_gil(|| access(&mut state.lock()))
    }
}

/// Bounded synchronous view of state also shared with native async operations.
/// The callback must obey the same no-IO/no-Python rules as with_native_lock.
#[cfg(feature = "io")]
pub fn with_native_state<S: Send, T: Send>(
    state: &crate::io::StateMutex<S>, py: Python<'_>,
    access: impl FnOnce(&mut S) -> T + Send,
) -> T {
    if let Some(mut state) = state.try_lock() { access(&mut state) }
    else { py.without_gil(|| access(&mut state.lock())) }
}

/// Access two distinct native mutexes in the caller's established lock order.
/// Drop speculative guards before releasing GIL, and both blocking guards
/// before reattaching. The callback has the same restrictions as above.
pub fn with_native_locks<A: Send, B: Send, T: Send>(
    first: &parking_lot::Mutex<A>,
    second: &parking_lot::Mutex<B>,
    py: Python<'_>,
    access: impl FnOnce(&mut A, &mut B) -> T + Send,
) -> T {
    {
        if let Some(mut first) = first.try_lock() {
            if let Some(mut second) = second.try_lock() {
                return access(&mut first, &mut second);
            }
        }
    }
    py.without_gil(|| {
        let mut first = first.lock();
        let mut second = second.lock();
        access(&mut first, &mut second)
    })
}

pub trait PythonBoundary {
    fn without_gil<T, F>(self, operation: F) -> T
    where T: Ungil, F: Ungil + FnOnce() -> T;
}
impl PythonBoundary for Python<'_> {
    #[inline]
    fn without_gil<T, F>(self, operation: F) -> T
    where T: Ungil, F: Ungil + FnOnce() -> T {
        self.allow_threads(operation)
    }
}

// Stored receipts must not retain the adapting callback's traceback, nor may
// delivering an error attach an observer frame to the stored exception object.
pub fn detached_error(py:Python<'_>,error:&PyErr)->PyResult<PyErr> {
    let value=super::errors::snapshot(py, error.value(py).as_any())?;
    Ok(PyErr::from_value(value))
}
/// Preserve typed uncertainty through cause/context/group edges on every
/// retained receipt delivery, while detaching the observer's traceback.
pub fn retained_error(py:Python<'_>,error:&PyErr)->PyResult<PyErr> {
    super::errors::snapshot_graph(py,error.value(py).as_any()).map(PyErr::from_value)
}
pub fn capture_error(error:PyErr)->PyErr {
    with_python(|py| retained_error(py,&error).unwrap_or(error))
}

/// Diagnostic projection only; physical uncertainty is classified separately.
pub fn error_diagnostic(py:Python<'_>,error:&PyErr,related:&[PyErr])->String {
    super::errors::diagnostic(py,error,related)
}
