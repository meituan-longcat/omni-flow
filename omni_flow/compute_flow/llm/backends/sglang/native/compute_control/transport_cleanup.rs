//! The original SG proxy's release protocol, on its numerical scheduler thread.
//! Proxy fields and the existing SG storage cache remain the only owners. This
//! binding adds no cache, release queue, lease, background task or CUDA owner.
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::collections::HashSet;
use std::sync::Arc;

const RETAINED: &str = "_sglang_retained_cuda_ipc_feature_proxy";
const COPY_EVENT: &str = "_sglang_cuda_ipc_feature_copy_event";
struct Driver {
    wait: Py<PyAny>,
    write: Py<PyAny>,
    check: Py<PyAny>,
}
pub(super) struct TransportCleanup {
    pid: u32,
    rank: usize,
    proxy: Py<PyAny>,
    inputs: Vec<Py<PyAny>>,
    cuda: Py<PyAny>,
    open: Py<PyAny>,
    cache: Py<PyDict>,
    cache_lock: Py<PyAny>,
    driver: Option<Driver>,
}
/// Startup metadata adapter, not a request/resource owner. Both the native
/// generation binding and the SG numerical stack share this exact adapter.
#[pyclass(name = "NativeTransportCleanup", frozen)]
pub(crate) struct NativeTransportCleanup {
    pub(super) inner: Arc<TransportCleanup>,
}
#[pymethods]
impl NativeTransportCleanup {
    #[new]
    #[pyo3(signature=(rank,cuda_ipc=false))]
    fn new(py: Python<'_>, rank: usize, cuda_ipc: bool) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(TransportCleanup::bind(py, rank, cuda_ipc)?),
        })
    }
    fn __call__(&self, request: Py<PyAny>) -> NativeTransportCleanupScope {
        NativeTransportCleanupScope {
            cleanup: self.inner.clone(),
            request,
            active: true,
        }
    }
}
/// Replaces only the existing stack ExitStack. The original proxy and Entry
/// retain physical ownership; dropping this guard never invents a release.
#[pyclass(name = "NativeTransportCleanupScope")]
pub(crate) struct NativeTransportCleanupScope {
    cleanup: Arc<TransportCleanup>,
    request: Py<PyAny>,
    active: bool,
}
impl NativeTransportCleanupScope {
    pub(super) fn new(cleanup: Arc<TransportCleanup>, request: Py<PyAny>) -> Self {
        Self {
            cleanup,
            request,
            active: true,
        }
    }
}
#[pymethods]
impl NativeTransportCleanupScope {
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if !std::mem::replace(&mut self.active, false) {
            return Ok(());
        }
        self.cleanup.cleanup(py, self.request.bind(py))
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _kind: &Bound<'_, PyAny>,
        _error: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }
    fn pop_all(&mut self, py: Python<'_>) -> Self {
        Self {
            cleanup: self.cleanup.clone(),
            request: self.request.clone_ref(py),
            active: std::mem::replace(&mut self.active, false),
        }
    }
}
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeTransportCleanup>()?;
    module.add_class::<NativeTransportCleanupScope>()
}
fn optional<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    match value.getattr(name) {
        Ok(value) => Ok(value),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(value.py()) => {
            Ok(value.py().None().into_bound(value.py()))
        }
        Err(error) => Err(error),
    }
}
fn grouped(message: &'static str, errors: Vec<PyErr>) -> PyResult<()> {
    crate::sequence_cleanup::grouped(message, errors)
}
impl TransportCleanup {
    pub(super) fn bind(py: Python<'_>, rank: usize, cuda_ipc: bool) -> PyResult<Self> {
        let transport = py.import("sglang.srt.multimodal.transport.cuda_ipc")?;
        let req_types = py.import("sglang.srt.managers.req_types")?;
        let torch = py.import("torch")?;
        let cuda = torch.getattr("cuda")?;
        // Bind only the already configured transport capability. CPU/VMM and
        // other compute backends do not acquire a new CUDA-driver dependency.
        let driver = if cuda_ipc {
            if !cuda.call_method0("is_available")?.is_truthy()? {
                return Err(PyValueError::new_err(
                    "CUDA IPC transport requires an available CUDA backend",
                ));
            }
            let driver = py.import("cuda.bindings.driver")?;
            Some(Driver {
                wait: driver.getattr("cuStreamWaitValue32")?.unbind(),
                write: driver.getattr("cuStreamWriteValue32")?.unbind(),
                check: py
                    .import("sglang.srt.utils.cuda_vmm_utils")?
                    .getattr("check_drv")?
                    .unbind(),
            })
        } else {
            None
        };
        Ok(Self {
            pid: std::process::id(),
            rank,
            proxy: transport.getattr("CudaIpcTensorTransportProxy")?.unbind(),
            inputs: vec![
                req_types.getattr("MultimodalInputs")?.unbind(),
                req_types.getattr("MultimodalProcessorOutput")?.unbind(),
            ],
            cuda: cuda.unbind(),
            open: torch
                .getattr("UntypedStorage")?
                .getattr("_new_shared_cuda")?
                .unbind(),
            cache: transport
                .getattr("_pool_storage_cache")?
                .downcast::<PyDict>()?
                .clone()
                .unbind(),
            cache_lock: transport.getattr("_pool_cache_lock")?.unbind(),
            driver,
        })
    }

    pub(super) fn cleanup<'py>(
        &self,
        py: Python<'py>,
        request: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "transport cleanup inherited across fork",
            ));
        }
        // Fixtures without media have no transport DTO field; a real SG DTO
        // always supplies mm_inputs. Never inspect historical numerical Req.
        let inputs = optional(request, "mm_inputs")?;
        if inputs.is_none() {
            return Ok(());
        }
        let mut supported = false;
        for class in &self.inputs {
            supported |= inputs.is_instance(class.bind(py))?;
        }
        if !supported {
            return Ok(());
        }
        let items = inputs
            .getattr("mm_items")?
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?;
        let mut errors = Vec::new();
        // ExitStack ran callbacks in reverse registration order. Keep that
        // exact ordering and attempt every accepted item's cleanup on failure.
        for item in items.into_iter().rev() {
            if let Err(error) = self.cleanup_item(py, &item) {
                errors.push(error);
            }
        }
        grouped("multimodal transport cleanup failed", errors)
    }

    fn cleanup_item<'py>(&self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        let metadata = item.getattr("model_specific_data")?;
        let metadata = metadata.downcast::<PyDict>()?;
        let mut values = vec![
            item.getattr("feature")?,
            item.getattr("precomputed_embeddings")?,
        ];
        if let Some(value) = metadata.get_item(RETAINED)? {
            values.push(value);
        }
        values.extend(metadata.values().iter());
        let mut seen = HashSet::new();
        let mut errors = Vec::new();
        for value in values {
            if !value.is_instance(self.proxy.bind(py))? || !seen.insert(value.as_ptr() as usize) {
                continue;
            }
            if let Err(error) = self.release_proxy(py, &value) {
                errors.push(error);
            }
        }
        grouped("multimodal transport cleanup is unconfirmed", errors)?;
        if metadata.contains(RETAINED)? {
            metadata.del_item(RETAINED)?;
        }
        if metadata.contains(COPY_EVENT)? {
            metadata.del_item(COPY_EVENT)?;
        }
        Ok(())
    }

    fn open_storage<'py>(
        &self,
        py: Python<'py>,
        proxy: &Bound<'py, PyAny>,
        device: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let extra = proxy.getattr("proxy_state")?.get_item("ipc_extra")?;
        let handle = extra
            .get_item("pool_handle")?
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?;
        if handle.is_empty() {
            return Err(PyValueError::new_err("empty CUDA IPC storage handle"));
        }
        let handle = PyTuple::new(py, handle)?;
        let key = (device, handle.clone()).into_pyobject(py)?;
        let cache = self.cache.bind(py);
        let open = || -> PyResult<Bound<'py, PyAny>> {
            let mut redirected = vec![device.into_pyobject(py)?.into_any()];
            redirected.extend(handle.iter().skip(1));
            self.open
                .bind(py)
                .call(&PyTuple::new(py, redirected)?, None)
        };
        if !extra.get_item("use_pool_handle_cache")?.is_truthy()? {
            return open();
        }
        if let Some(storage) = cache.get_item(&key)? {
            return Ok(storage);
        }
        let opened = self.with_cache_lock(py, || {
            if let Some(storage) = cache.get_item(&key)? {
                return Ok(storage);
            }
            let storage = open()?;
            cache.set_item(&key, &storage)?;
            Ok(storage)
        });
        match opened {
            Ok(storage) => Ok(storage),
            Err(primary) => {
                // Preserve the original cached-open fallback: invalidate the
                // same cache, retry uncached, then install only a real mapping.
                let retried = (|| {
                    self.with_cache_lock(py, || {
                        if cache.contains(&key)? {
                            cache.del_item(&key)?;
                        }
                        Ok(())
                    })?;
                    let storage = open()?;
                    self.with_cache_lock(py, || cache.set_item(&key, &storage))?;
                    Ok(storage)
                })();
                retried.map_err(|retry| {
                    grouped(
                        "CUDA IPC cached and uncached mapping failed",
                        vec![primary, retry],
                    )
                    .unwrap_err()
                })
            }
        }
    }

    fn with_cache_lock<T>(
        &self,
        py: Python<'_>,
        operation: impl FnOnce() -> PyResult<T>,
    ) -> PyResult<T> {
        // This is the original cache's lock, held for synchronous CUDA mapping
        // only. No native Future/await or model callback runs under it.
        let lock = self.cache_lock.bind(py);
        lock.call_method0("__enter__")?;
        let opened = operation();
        let unlocked = lock.call_method1("__exit__", (py.None(), py.None(), py.None()));
        match (opened, unlocked) {
            (Ok(value), Ok(_)) => Ok(value),
            (Err(error), Ok(_)) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Err(primary), Err(cleanup)) => Err(grouped(
                "CUDA IPC cache mapping and unlock failed",
                vec![primary, cleanup],
            )
            .unwrap_err()),
        }
    }

    fn release_proxy<'py>(&self, py: Python<'py>, proxy: &Bound<'py, PyAny>) -> PyResult<()> {
        let borrowed = optional(proxy, "_borrowed_storage")?;
        if borrowed.is_none() && proxy.getattr("_consumer_acknowledged")?.extract::<bool>()? {
            let retained = optional(proxy, "_pool_storage")?;
            if retained.is_none()
                || proxy
                    .getattr("proxy_state")?
                    .get_item("ipc_extra")?
                    .get_item("use_pool_handle_cache")?
                    .is_truthy()?
            {
                return Ok(());
            }
            // A prior uncached ACK succeeded but its original stream fence
            // did not. A different current stream cannot certify that release.
            return Err(crate::client::NativeQuarantined::new_err(
                "original uncached CUDA IPC release stream remains unconfirmed",
            ));
        }
        let device = if borrowed.is_none() {
            self.cuda
                .bind(py)
                .call_method0("current_device")?
                .extract::<usize>()?
        } else {
            proxy.getattr("_borrowed_device_id")?.extract::<usize>()?
        };
        let guard = self.cuda.bind(py).call_method1("device", (device,))?;
        guard.call_method0("__enter__")?;
        let released = self.release_on_device(py, proxy, &borrowed, device);
        let exited = guard.call_method1("__exit__", (py.None(), py.None(), py.None()));
        match (released, exited) {
            (Ok(()), Ok(_)) => Ok(()),
            (Err(error), Ok(_)) | (Ok(()), Err(error)) => Err(error),
            (Err(primary), Err(cleanup)) => Err(grouped(
                "CUDA IPC release and device restore failed",
                vec![primary, cleanup],
            )
            .unwrap_err()),
        }
    }

    fn release_on_device<'py>(
        &self,
        py: Python<'py>,
        proxy: &Bound<'py, PyAny>,
        borrowed: &Bound<'py, PyAny>,
        device: usize,
    ) -> PyResult<()> {
        let retained = optional(proxy, "_pool_storage")?;
        let storage = if !borrowed.is_none() {
            borrowed.clone()
        } else if !retained.is_none() {
            retained
        } else {
            self.open_storage(py, proxy, device)?
        };
        // Mount the mapping before the first potentially accepted CUDA command.
        // A Rust local has no Python traceback owner on driver failure.
        proxy.setattr("_pool_storage", &storage)?;
        let address = if borrowed.is_none() {
            storage.call_method0("data_ptr")?.extract::<u64>()?
        } else {
            proxy.getattr("_borrowed_base_address")?.extract::<u64>()?
        };
        let stream = self
            .cuda
            .bind(py)
            .call_method1("current_stream", (device,))?;
        let stream_id = stream.getattr("cuda_stream")?.extract::<u64>()?;
        let driver = self.driver.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "CUDA IPC release requires startup-bound CUDA driver operations",
            )
        })?;
        let generation = proxy.getattr("generation")?.extract::<u32>()?;
        if borrowed.is_none() {
            let ready = proxy.getattr("ready_byte_offset")?.extract::<u64>()?;
            let target = address
                .checked_add(ready)
                .ok_or_else(|| PyValueError::new_err("CUDA ready address overflow"))?;
            let result = driver
                .wait
                .bind(py)
                .call1((stream_id, target, generation, 0))?;
            driver
                .check
                .bind(py)
                .call1((result, "cuStreamWaitValue32(mm CUDA IPC)"))?;
        }
        if !proxy.getattr("_consumer_acknowledged")?.extract::<bool>()? {
            let total = proxy.getattr("total_consumer_count")?.extract::<usize>()?;
            if total == 0 {
                return Err(PyValueError::new_err("CUDA IPC consumer set is empty"));
            }
            // Original item cleanup requests one consumer, clamped to the
            // actual set; its TP-local rank selects that same acknowledgement.
            let rank = if total == 1 { 0 } else { self.rank % total };
            let offset = proxy.getattr("ack_byte_offset")?.extract::<u64>()?;
            let target = address
                .checked_add(offset)
                .and_then(|v| v.checked_add((rank as u64).checked_mul(4)?))
                .ok_or_else(|| PyValueError::new_err("CUDA ACK address overflow"))?;
            let result = driver
                .write
                .bind(py)
                .call1((stream_id, target, generation, 0))?;
            driver
                .check
                .bind(py)
                .call1((result, "cuStreamWriteValue32(mm CUDA IPC)"))?;
            proxy.setattr("_consumer_acknowledged", true)?;
        }
        let cached = proxy
            .getattr("proxy_state")?
            .get_item("ipc_extra")?
            .get_item("use_pool_handle_cache")?
            .is_truthy()?;
        if cached {
            proxy.setattr("_pool_storage", &storage)?;
        } else {
            // Preserve SG's original uncached mapping fence on this exact
            // numerical stream, never a device-wide synchronize/owner-loop wait.
            stream.call_method0("synchronize")?;
            proxy.setattr("_pool_storage", py.None())?;
        }
        if !borrowed.is_none() {
            proxy.setattr("_borrowed_storage", py.None())?;
            proxy.setattr("_borrowed_base_address", py.None())?;
            proxy.setattr("_borrowed_device_id", py.None())?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "transport_cleanup_tests.rs"]
mod tests;
