//! The original ordered-stream state table, moved behind its native owner.
//! Python values are opaque numerical state; no model callback runs under locks.
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};
pub(super) type Key = [String; 5];
pub(super) fn key(value: &Bound<'_, PyAny>) -> PyResult<Key> {
    let names = [
        "session_id",
        "request_id",
        "generation_id",
        "decoder_name",
        "replica_epoch",
    ];
    let mut result: [String; 5] = Default::default();
    for (slot, name) in result.iter_mut().zip(names) {
        *slot = value.getattr(name)?.extract()?;
        if slot.is_empty() {
            return Err(PyValueError::new_err(
                "stream key fields must be non-empty strings",
            ));
        }
    }
    Ok(result)
}
pub(super) struct Record {
    pub serial: u64,
    pub key: Py<PyAny>,
    pub state: Py<PyAny>,
    pub next: u64,
    pub created: f64,
    pub touched: f64,
    pub expires: Option<f64>,
    pub ttl: Option<f64>,
    pub leased: Option<u64>,
    pub pending: usize,
    pub abort_requested: bool,
}
pub(super) struct Store {
    pub pid: u32,
    serial: AtomicU64,
    pub records: Mutex<HashMap<Key, Record>>,
    pub ttl: Option<f64>,
    test_time: Mutex<Option<f64>>,
    origin: Instant,
    epoch: f64,
    types: Py<PyAny>,
}
impl Store {
    pub fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            Err(PyRuntimeError::new_err(
                "stream state inherited across fork",
            ))
        } else {
            Ok(())
        }
    }
    pub fn now(&self, _py: Python<'_>) -> PyResult<f64> {
        Ok(self
            .test_time
            .lock()
            .unwrap()
            .unwrap_or_else(|| self.epoch + self.origin.elapsed().as_secs_f64()))
    }
    pub fn error(&self, py: Python<'_>, name: &str, message: String) -> PyErr {
        self.types
            .bind(py)
            .getattr(name)
            .and_then(|class| class.call1((message,)))
            .map(PyErr::from_value)
            .unwrap_or_else(|e| e)
    }
    pub fn order_error(
        &self,
        py: Python<'_>,
        key: &Py<PyAny>,
        expected: u64,
        actual: u64,
    ) -> PyErr {
        self.types
            .bind(py)
            .getattr("OutOfOrderChunkError")
            .and_then(|class| class.call1((key.bind(py), expected, actual)))
            .map(PyErr::from_value)
            .unwrap_or_else(|e| e)
    }
    pub fn touch(record: &mut Record, now: f64) {
        record.touched = now;
        record.expires = record.ttl.map(|ttl| now + ttl);
    }
    pub fn begin(
        &self,
        py: Python<'_>,
        identity: Key,
        key: Py<PyAny>,
        state: Py<PyAny>,
        next: u64,
        ttl: Option<f64>,
    ) -> PyResult<()> {
        self.check()?;
        let ttl = ttl.or(self.ttl);
        valid_ttl(ttl)?;
        let now = self.now(py)?;
        let mut records = self.records.lock().unwrap();
        if records.contains_key(&identity) {
            drop(records);
            return Err(self.error(
                py,
                "DuplicateStreamError",
                format!("stream already exists: {identity:?}"),
            ));
        }
        let serial = self.serial.fetch_add(1, Ordering::Relaxed);
        records.insert(
            identity,
            Record {
                serial,
                key,
                state,
                next,
                created: now,
                touched: now,
                expires: ttl.map(|v| now + v),
                ttl,
                leased: None,
                pending: 0,
                abort_requested: false,
            },
        );
        Ok(())
    }
    fn reserve_inner(
        &self,
        accepted: bool,
        py: Python<'_>,
        identity: &Key,
        sequence: u64,
    ) -> PyResult<Py<PyAny>> {
        self.check()?;
        let now = self.now(py)?;
        let mut records = self.records.lock().unwrap();
        let Some(record) = records.get_mut(identity) else {
            drop(records);
            return Err(self.error(
                py,
                "UnknownStreamError",
                format!("unknown decoder stream: {identity:?}"),
            ));
        };
        if (!accepted && record.abort_requested) || record.leased.is_some() {
            drop(records);
            return Err(self.error(
                py,
                "StreamBusyError",
                format!("stream is busy or aborting: {identity:?}"),
            ));
        }
        if sequence != record.next {
            let expected = record.next;
            let key = record.key.clone_ref(py);
            drop(records);
            return Err(self.order_error(py, &key, expected, sequence));
        }
        record.leased = Some(sequence);
        Self::touch(record, now);
        Ok(record.state.clone_ref(py))
    }
    pub fn reserve(&self, py: Python<'_>, identity: &Key, sequence: u64) -> PyResult<Py<PyAny>> {
        self.reserve_inner(false, py, identity, sequence)
    }
    pub fn reserve_accepted(
        &self,
        py: Python<'_>,
        identity: &Key,
        sequence: u64,
    ) -> PyResult<Py<PyAny>> {
        self.reserve_inner(true, py, identity, sequence)
    }
    pub fn settle(
        &self,
        py: Python<'_>,
        identity: &Key,
        sequence: u64,
        commit: bool,
    ) -> PyResult<()> {
        self.check()?;
        let now = self.now(py)?;
        let mut records = self.records.lock().unwrap();
        let Some(record) = records.get_mut(identity) else {
            drop(records);
            return Err(self.error(
                py,
                "UnknownStreamError",
                format!("unknown decoder stream: {identity:?}"),
            ));
        };
        if record.leased != Some(sequence) {
            drop(records);
            return Err(self.error(
                py,
                "StreamStateError",
                format!("cannot settle unreserved sequence {sequence} for {identity:?}"),
            ));
        }
        if commit {
            record.next = record
                .next
                .checked_add(1)
                .ok_or_else(|| PyValueError::new_err("stream sequence overflow"))?;
        }
        record.leased = None;
        Self::touch(record, now);
        Ok(())
    }
    pub fn retain(&self, py: Python<'_>, identity: &Key) -> PyResult<Py<PyAny>> {
        self.check()?;
        let now = self.now(py)?;
        let mut records = self.records.lock().unwrap();
        let Some(record) = records.get_mut(identity) else {
            drop(records);
            return Err(self.error(
                py,
                "UnknownStreamError",
                format!("unknown decoder stream: {identity:?}"),
            ));
        };
        if record.abort_requested {
            drop(records);
            return Err(self.error(
                py,
                "StreamBusyError",
                format!("stream is aborting: {identity:?}"),
            ));
        }
        record.pending = record
            .pending
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("stream pending count overflow"))?;
        Self::touch(record, now);
        Ok(record.state.clone_ref(py))
    }
    pub fn release_pending(&self, py: Python<'_>, identity: &Key) -> PyResult<bool> {
        self.check()?;
        let now = self.now(py)?;
        let mut records = self.records.lock().unwrap();
        let Some(record) = records.get_mut(identity) else {
            return Ok(false);
        };
        if record.pending == 0 {
            drop(records);
            return Err(self.error(
                py,
                "StreamStateError",
                format!("stream has no pending scheduler item: {identity:?}"),
            ));
        }
        record.pending -= 1;
        Self::touch(record, now);
        Ok(true)
    }
    pub fn finalize(
        &self,
        py: Python<'_>,
        identity: &Key,
        expected: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        self.check()?;
        let mut records = self.records.lock().unwrap();
        let Some(record) = records.get(identity) else {
            drop(records);
            return Err(self.error(
                py,
                "UnknownStreamError",
                format!("unknown decoder stream: {identity:?}"),
            ));
        };
        if record.leased.is_some() {
            drop(records);
            return Err(self.error(
                py,
                "StreamBusyError",
                format!("cannot finalize an in-flight stream: {identity:?}"),
            ));
        }
        if let Some(expected) = expected {
            if record.next != expected {
                let next = record.next;
                let key = record.key.clone_ref(py);
                drop(records);
                return Err(self.order_error(py, &key, next, expected));
            }
        }
        let record = records.remove(identity).unwrap();
        drop(records);
        Ok(record.state)
    }
    pub fn evict(&self, py: Python<'_>, all: bool) -> PyResult<Vec<(Py<PyAny>, Py<PyAny>)>> {
        self.check()?;
        let now = self.now(py)?;
        let mut records = self.records.lock().unwrap();
        let mut identities = records
            .iter()
            .filter(|(_, r)| {
                r.leased.is_none()
                    && r.pending == 0
                    && (all || r.expires.is_some_and(|end| end <= now) || r.abort_requested)
            })
            .map(|(k, r)| (r.serial, k.clone()))
            .collect::<Vec<_>>();
        identities.sort_by_key(|(serial, _)| *serial);
        Ok(identities
            .into_iter()
            .map(|(_, key)| {
                let r = records.remove(&key).unwrap();
                (r.key, r.state)
            })
            .collect())
    }
}
fn valid_ttl(ttl: Option<f64>) -> PyResult<()> {
    if ttl.is_some_and(|v| !v.is_finite() || v <= 0.) {
        Err(PyValueError::new_err("TTL must be finite and > 0 or None"))
    } else {
        Ok(())
    }
}
#[pyclass(
    name = "NativeStreamStateStore",
    module = "omni_flow.utils.native_runtime"
)]
#[derive(Clone)]
pub(super) struct NativeStore {
    pub inner: Arc<Store>,
}
#[pymethods]
impl NativeStore {
    #[new]
    #[pyo3(signature=(types,default_ttl_seconds=Some(300.)))]
    fn new(py: Python<'_>, types: Py<PyAny>, default_ttl_seconds: Option<f64>) -> PyResult<Self> {
        valid_ttl(default_ttl_seconds)?;
        Ok(Self {
            inner: Arc::new(Store {
                pid: std::process::id(),
                serial: AtomicU64::new(0),
                records: Mutex::new(HashMap::new()),
                ttl: default_ttl_seconds,
                test_time: Mutex::new(None),
                origin: Instant::now(),
                epoch: py.import("time")?.call_method0("monotonic")?.extract()?,
                types,
            }),
        })
    }
    #[getter]
    fn default_ttl_seconds(&self) -> PyResult<Option<f64>> {
        self.inner.check()?;
        Ok(self.inner.ttl)
    }
    /// Deterministic test clock. Production never calls Python for time.
    fn _set_test_time(&self, value: f64) -> PyResult<()> {
        self.inner.check()?;
        if !value.is_finite() || value < 0. {
            return Err(PyValueError::new_err("invalid native test clock"));
        }
        let mut now = self.inner.test_time.lock().unwrap();
        if now.is_some_and(|old| value < old) {
            return Err(PyValueError::new_err(
                "native test clock cannot go backwards",
            ));
        }
        *now = Some(value);
        Ok(())
    }
    fn __len__(&self) -> PyResult<usize> {
        self.inner.check()?;
        Ok(self.inner.records.lock().unwrap().len())
    }
    #[pyo3(signature=(key,state,next_sequence_no=0,ttl_seconds=None))]
    fn begin(
        &self,
        py: Python<'_>,
        key: Py<PyAny>,
        state: Py<PyAny>,
        next_sequence_no: u64,
        ttl_seconds: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let result = state.clone_ref(py);
        self.inner.begin(
            py,
            self::key(key.bind(py))?,
            key,
            state,
            next_sequence_no,
            ttl_seconds,
        )?;
        Ok(result)
    }
    #[pyo3(signature=(key,touch=true))]
    fn get(&self, py: Python<'_>, key: &Bound<'_, PyAny>, touch: bool) -> PyResult<Py<PyAny>> {
        self.inner.check()?;
        let identity = self::key(key)?;
        let now = self.inner.now(py)?;
        let mut records = self.inner.records.lock().unwrap();
        let Some(record) = records.get_mut(&identity) else {
            drop(records);
            return Err(self.inner.error(
                py,
                "UnknownStreamError",
                format!("unknown decoder stream: {identity:?}"),
            ));
        };
        if touch {
            Store::touch(record, now);
        }
        Ok(record.state.clone_ref(py))
    }
    fn snapshot(&self, py: Python<'_>, key: Py<PyAny>) -> PyResult<Py<PyAny>> {
        self.inner.check()?;
        let identity = self::key(key.bind(py))?;
        let values = {
            let records = self.inner.records.lock().unwrap();
            let Some(r) = records.get(&identity) else {
                drop(records);
                return Err(self.inner.error(
                    py,
                    "UnknownStreamError",
                    format!("unknown decoder stream: {identity:?}"),
                ));
            };
            (
                r.state.clone_ref(py),
                r.next,
                r.created,
                r.touched,
                r.expires,
                r.leased,
                r.pending,
            )
        };
        Ok(self
            .inner
            .types
            .bind(py)
            .getattr("StreamStateSnapshot")?
            .call1((
                key, values.0, values.1, values.2, values.3, values.4, values.5, values.6,
            ))?
            .unbind())
    }
    fn retain_pending(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.retain(py, &self::key(key)?).map(|_| ())
    }
    fn release_pending(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.inner.release_pending(py, &self::key(key)?)
    }
    fn reserve(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        sequence_no: u64,
    ) -> PyResult<Py<PyAny>> {
        self.inner.reserve(py, &self::key(key)?, sequence_no)
    }
    fn commit(&self, py: Python<'_>, key: &Bound<'_, PyAny>, sequence_no: u64) -> PyResult<()> {
        self.inner.settle(py, &self::key(key)?, sequence_no, true)
    }
    fn release(&self, py: Python<'_>, key: &Bound<'_, PyAny>, sequence_no: u64) -> PyResult<()> {
        self.inner.settle(py, &self::key(key)?, sequence_no, false)
    }
    #[pyo3(signature=(key,expected_sequence_no=None))]
    fn finalize(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        expected_sequence_no: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        self.inner
            .finalize(py, &self::key(key)?, expected_sequence_no)
    }
    fn abort(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.inner.check()?;
        let identity = self::key(key)?;
        let mut records = self.inner.records.lock().unwrap();
        if let Some(record) = records.get(&identity) {
            if record.leased.is_some() || record.pending != 0 {
                drop(records);
                return Err(self.inner.error(
                    py,
                    "StreamBusyError",
                    format!("cannot remove state before its compute fence: {identity:?}"),
                ));
            }
        }
        let removed = records.remove(&identity);
        drop(records);
        Ok(removed.map(|r| r.state).unwrap_or_else(|| py.None()))
    }
    fn sweep_expired(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = self.inner.evict(py, false)?;
        let class = self.inner.types.bind(py).getattr("EvictedStream")?;
        let values = values
            .into_iter()
            .map(|(key, state)| class.call1((key, state, "ttl")).map(Bound::unbind))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
    }
    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.check()?;
        let mut values = self
            .inner
            .records
            .lock()
            .unwrap()
            .values()
            .map(|r| (r.serial, r.key.clone_ref(py)))
            .collect::<Vec<_>>();
        values.sort_by_key(|(serial, _)| *serial);
        Ok(
            pyo3::types::PyTuple::new(py, values.into_iter().map(|(_, key)| key))?
                .into_any()
                .unbind(),
        )
    }
}
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeStore>()
}
