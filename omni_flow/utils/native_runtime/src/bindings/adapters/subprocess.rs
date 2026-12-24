//! Python process adapter; transport and reaping belong to native_runtime.
use crate::subprocess::*;
use crate::io as native_io;
use std::{io, path::PathBuf, sync::Arc, os::fd::{FromRawFd, OwnedFd}};
use tokio::{io::{AsyncReadExt, AsyncWriteExt}, net::unix::pipe::{Sender, Receiver}};

use crate::bindings::{future::{self, NativeCompletionPort}, python::PythonBoundary as _};
use pyo3::{prelude::*, exceptions::PyRuntimeError, types::PyBytes};

fn error(error: impl std::fmt::Display) -> PyErr { PyRuntimeError::new_err(error.to_string()) }

#[pyclass(module="omni_flow.utils.native_runtime", name="NativeComputeProcess")]
pub struct NativeComputeProcess { inner: Arc<ComputeProcess> }

#[pymethods]
impl NativeComputeProcess {
    /// One-time startup may block its caller while releasing the GIL.
    #[new]
    fn new(py: Python<'_>, executable: PathBuf, args: Vec<String>, capacity: usize, max_frame_bytes: usize) -> PyResult<Self> {
        let started = ComputeProcess::start(executable, args, capacity, max_frame_bytes).map_err(error)?;
        let inner = py.without_gil(|| started.blocking_wait())
            .ok_or_else(|| error("compute startup runtime stopped"))?.map_err(error)?;
        Ok(Self {inner})
    }

    fn exchange_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort, payload: Vec<u8>) -> PyResult<Py<PyAny>> {
        let reply = self.inner.exchange(payload).map_err(error)?;
        future::bound_owned_future_to_python(py, event_loop, port,
            async move {reply.await.ok_or_else(|| uncertain("compute observer runtime stopped"))?},
            |value, py| Ok(PyBytes::new(py, &value).into_any().unbind()), error, || Ok(()))
    }

    fn abort_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let reply = self.inner.abort().map_err(error)?;
        future::bound_owned_future_to_python(py, event_loop, port,
            async move {reply.await.ok_or_else(|| uncertain("compute abort runtime stopped"))?},
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()), error, || Ok(()))
    }

    fn close_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let reply = self.inner.close().map_err(error)?;
        future::bound_owned_future_to_python(py, event_loop, port,
            async move {reply.await.ok_or_else(|| uncertain("compute close runtime stopped"))?},
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()), error, || Ok(()))
    }
}

#[pyclass(module="omni_flow.utils.native_runtime", name="NativeComputeGroup")]
pub struct NativeComputeGroup { inner: Arc<ComputeGroup> }

impl NativeComputeGroup {
    /// Same original process owner, projected by a protocol-specific startup
    /// helper only after validating its actual initialization replies.
    pub fn from_handle(inner:Arc<ComputeGroup>)->Self {Self {inner}}
    pub fn handle(&self) -> Arc<ComputeGroup> { self.inner.clone() }
}

#[pymethods]
impl NativeComputeGroup {
    #[new]
    #[pyo3(signature=(executable, rank_args, capacity, max_frame_bytes, startup_payloads=None))]
    fn new(py: Python<'_>, executable: PathBuf, rank_args: Vec<Vec<String>>, capacity: usize, max_frame_bytes: usize, startup_payloads: Option<Vec<Vec<u8>>>) -> PyResult<Self> {
        let started = ComputeGroup::start(executable, rank_args, capacity, max_frame_bytes).map_err(error)?;
        let inner = py.without_gil(|| started.blocking_wait())
            .ok_or_else(|| error("compute group startup runtime stopped"))?.map_err(error)?;
        if let Some(payloads) = startup_payloads {
            let initialized = inner.exchange(payloads).map_err(error)?;
            py.without_gil(|| initialized.blocking_wait())
                .ok_or_else(|| error("compute group initialization runtime stopped"))?.map_err(error)?;
        }
        Ok(Self {inner})
    }

    fn is_alive(&self) -> bool { self.inner.is_alive() }

    fn exchange_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort, payloads: Vec<Vec<u8>>) -> PyResult<Py<PyAny>> {
        let owner = self.inner.clone();
        future::bound_owned_future_to_python(py, event_loop, port,
            async move {owner.exchange_wait(payloads).await?.await.ok_or_else(|| uncertain("compute group runtime stopped"))?},
            |values, py| Ok(pyo3::types::PyList::new(py, values.iter().map(|v| PyBytes::new(py, v)))?.into_any().unbind()), error, || Ok(()))
    }

    fn close_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let reply = self.inner.close().map_err(error)?;
        future::bound_owned_future_to_python(py, event_loop, port,
            async move {reply.await.ok_or_else(|| uncertain("compute group close runtime stopped"))?},
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()), error, || Ok(()))
    }

    fn abort_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let reply = self.inner.abort().map_err(error)?;
        future::bound_owned_future_to_python(py, event_loop, port,
            async move {reply.await.ok_or_else(|| uncertain("compute group abort runtime stopped"))?},
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()), error, || Ok(()))
    }

    /// OS-only isolation; the result never authorizes domain/MM reclamation.
    fn isolate_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let reply=self.inner.isolate().map_err(error)?;
        future::bound_owned_future_to_python(py,event_loop,port,
            async move {reply.await.ok_or_else(||uncertain("compute group isolation runtime stopped"))?},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
}

/// Worker-side framed service. Descriptor ownership is duplicated once;
/// callback creation/completion goes through the shared owner-loop port.
/// The callback must await its actual compute/IO fence before returning.
#[pyfunction]
fn serve_compute_async(py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort,
    dispatch: &crate::bindings::dispatch::NativeDispatchPort, callback: Py<PyAny>,
    input_fd: i32, output_fd: i32, max_frame_bytes: usize) -> PyResult<Py<PyAny>> {
    if max_frame_bytes == 0 || max_frame_bytes > crate::DEFAULT_MAX_FRAME_BYTES {
        return Err(error("invalid worker frame capacity"));
    }
    let input = duplicate_pipe(input_fd).map_err(error)?;
    let output = duplicate_pipe(output_fd).map_err(error)?;
    let dispatch = dispatch.sender()?;
    let callback = Arc::new(callback);
    let serving = native_io::submit(serve_frames(input,output,max_frame_bytes,
        move |_frame,payload| {
            let dispatch=dispatch.clone();let callback=callback.clone();
            async move {
                let dispatched=dispatch.call_async(move |py| {
                    callback.call1(py,(PyBytes::new(py,&payload),))
                },|py,value|value.and_then(|value|value.extract::<Vec<u8>>(py))
                    .map_err(|error|error.to_string())).map_err(uncertain)?;
                dispatched.result.await.ok_or_else(||uncertain("compute callback port closed"))?.map_err(uncertain)
            }
        })).map_err(error)?;
    future::bound_owned_future_to_python(py, event_loop, port,
        async move {serving.await.ok_or_else(|| uncertain("compute service runtime stopped"))?},
        |(), py| Ok(py.None()), error, || Ok(()))
}


fn duplicate_pipe(fd:i32)->io::Result<OwnedFd> {
    let copied=unsafe {libc::fcntl(fd,libc::F_DUPFD_CLOEXEC,3)};
    if copied<0 {return Err(io::Error::last_os_error());}
    Ok(unsafe {OwnedFd::from_raw_fd(copied)})
}
/// Both adapters use this exact framing/sequence lane. A domain reply still
/// needs the provider's actual physical fence; writing bytes is not that proof.
async fn serve_frames<F,Fut>(input:OwnedFd,output:OwnedFd,max_frame_bytes:usize,mut serve:F)->io::Result<()>
where F:FnMut(crate::service_abi::FrameV1,Vec<u8>)->Fut,
    Fut:std::future::Future<Output=io::Result<Vec<u8>>> {
        let mut input = Receiver::from_owned_fd(input)?;
        let mut output = Sender::from_owned_fd(output)?;
        let mut sequence = 0u64;
        loop {
            // EOF is valid only at a frame boundary. Partial headers fail.
            let mut first = [0u8; 1];
            if input.read(&mut first).await? == 0 {return Ok::<(),io::Error>(());}
            let mut header = [0u8; 16]; header[0] = first[0];
            input.read_exact(&mut header[1..]).await?;
            let version = u32::from_le_bytes(header[..4].try_into().unwrap());
            let id = u64::from_le_bytes(header[4..12].try_into().unwrap());
            let length = u32::from_le_bytes(header[12..].try_into().unwrap()) as usize;
            sequence = sequence.checked_add(1).ok_or_else(|| invalid("worker sequence exhausted"))?;
            if version != VERSION || id != sequence || length > max_frame_bytes {
                return Err(invalid("invalid worker request version, sequence or size"));
            }
            let mut payload = vec![0u8; length];
            input.read_exact(&mut payload).await?;
            let frame=crate::service_abi::FrameV1::new(version,id,max_frame_bytes).map_err(uncertain)?;
            let response=serve(frame,payload).await?;
            if response.len() > max_frame_bytes {return Err(invalid("compute result exceeds frame capacity"));}
            output.write_u32_le(VERSION).await?;
            output.write_u64_le(sequence).await?;
            output.write_u32_le(response.len() as u32).await?;
            output.write_all(&response).await?;
            output.flush().await?;
        }

}

/// Native framed service; resolve the actual capability once at startup. A
/// byte-only provider is rejected before descriptor duplication or any request.
#[pyfunction]
fn serve_compute_native_async(py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    service:&Bound<'_,pyo3::types::PyCapsule>,input_fd:i32,output_fd:i32,max_frame_bytes:usize)->PyResult<Py<PyAny>> {
    if max_frame_bytes==0 || max_frame_bytes>crate::DEFAULT_MAX_FRAME_BYTES {
        return Err(error("invalid worker frame capacity"));
    }
    let service=crate::bindings::service_abi::import_capsule(service)?
        .native_only("native framed compute worker",true).map_err(error)?;
    service.require_framed("native framed compute worker").map_err(error)?;
    let input=duplicate_pipe(input_fd).map_err(error)?;let output=duplicate_pipe(output_fd).map_err(error)?;
    let serving=native_io::submit(serve_frames(input,output,max_frame_bytes,move |frame,payload| {
        let service=service.clone();async move {
            service.call_framed(frame,&payload).await
                .ok_or_else(||uncertain("native framed service producer stopped"))?.map_err(uncertain)
        }
    })).map_err(error)?;
    future::bound_owned_future_to_python(py,event_loop,port,
        async move {serving.await.ok_or_else(||uncertain("native compute service runtime stopped"))?},
        |(),py|Ok(py.None()),error,||Ok(()))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeComputeProcess>()?;
    module.add_class::<NativeComputeGroup>()?;
    module.add_function(wrap_pyfunction!(serve_compute_async, module)?)?;
    module.add_function(wrap_pyfunction!(serve_compute_native_async, module)?)
}
