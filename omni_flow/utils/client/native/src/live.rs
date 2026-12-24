//! Live service clients use the same native IO owner and Python completion ABI
//! as batch clients. No benchmark plan, subprocess, or Python network executor.
use omni_native_runtime::bindings::future::{bound_owned_future_to_python, NativeCompletionPort};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyBytes};
use std::{sync::Arc, time::Duration};
use tokio::sync::{watch, Mutex};
mod http;
mod openai;
mod websocket;

type Result<T> = std::result::Result<T, String>;
type Output = (String, Vec<u8>);
#[derive(Clone)]
struct Stop(watch::Sender<bool>);
impl Stop {
    fn new() -> Self {
        Self(watch::channel(false).0)
    }
    fn stop(&self) {
        self.0.send_replace(true);
    }
    async fn cancelled(&self) {
        let mut rx = self.0.subscribe();
        if !*rx.borrow_and_update() {
            let _ = rx.changed().await;
        }
    }
}
fn deadline_after(duration: Duration) -> Result<tokio::time::Instant> {
    tokio::time::Instant::now().checked_add(duration)
        .ok_or_else(|| "timeout exceeds native clock range".to_owned())
}
fn bind<F>(
    py: Python<'_>,
    event_loop: Py<PyAny>,
    port: &NativeCompletionPort,
    future: F,
) -> PyResult<Py<PyAny>>
where
    F: std::future::Future<Output = Result<Output>> + Send + 'static,
{
    let pending = omni_native_runtime::io::submit(future)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    bound_owned_future_to_python(
        py,
        event_loop,
        port,
        async move { pending.await.ok_or("native IO stopped".to_string())? },
        |(meta, data), py| {
            Ok((meta, PyBytes::new(py, &data))
                .into_pyobject(py)?
                .unbind()
                .into_any())
        },
        PyRuntimeError::new_err,
        || Ok(()),
    )
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<openai::NativeOpenAIStreamValidator>()?;
    module.add_class::<http::NativeHttpPool>()?;
    module.add_class::<http::NativeHttpExchange>()?;
    module.add_class::<http::NativeSyncHttpClient>()?;
    module.add_class::<websocket::NativeWebSocket>()?;
    Ok(())
}
