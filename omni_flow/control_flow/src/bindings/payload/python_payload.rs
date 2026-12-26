//! Opaque Python objects and explicit MM wire adapters. Traversal, adapter
//! dispatch, request ownership and receive-copy singleflight are native; only
//! Python object construction and the existing MM SDK run through the GIL.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::{
    protocol::{DataEvent, Event, RequestKey, ResultEnvelope},
    python_roles::PythonRequestKey,
    runtime::models::Fields,
    Error, Result,
};
use pyo3::{
    exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use serde_json::{Map, Number, Value};
use std::{
    collections::HashMap,
    str::FromStr,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Condvar, Mutex, Weak,
    },
};
#[path="python_payload_inbound.rs"]
mod inbound;
#[path="python_payload_outbound.rs"]
mod outbound;
const REF: &str = crate::protocol::constants::PY_OBJECT_REF_KEY;
const CONTROL_SCALAR: &str = crate::protocol::constants::CONTROL_SCALAR_KEY;
const ADAPTER: &str = crate::protocol::constants::TRANSPORT_ADAPTER_TAG;

/// Carries a validated native result to its SDK consumer without traversing its
/// payload on the future-completion thread. Network codecs continue using wire
/// events; this object is only a same-process language boundary.
#[pyclass(
    name = "ResultEnvelopeCarrier",
    frozen,
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonResultEnvelopeCarrier {
    pub(crate) event: ResultEnvelope,
}
#[pymethods]
impl PythonResultEnvelopeCarrier {
    #[getter]
    fn result_id(&self) -> &str {
        &self.event.result_id
    }
    /// Materialization is necessary only when a user supplied an SDK decoder.
    fn stream_fields(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let fields = PyDict::new(py);
        fields.set_item("result_id", &self.event.result_id)?;
        fields.set_item(
            "sequence",
            crate::python_protocol::to_python(py, &self.event.sequence)?,
        )?;
        fields.set_item("success", self.event.success)?;
        fields.set_item("error", self.event.error.as_deref())?;
        fields.set_item("kind", self.event.kind.as_str())?;
        fields.set_item(
            "terminal_status",
            crate::python_protocol::to_python(py, &self.event.terminal_status)?,
        )?;
        fields.set_item("data", fields_carrier(py, self.event.data.as_ref().clone())?)?;
        Ok(fields.into_any().unbind())
    }
    fn encoded(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::python_protocol::to_python(py, &self.event)
    }
}
pub(crate) fn result_carrier(py: Python<'_>, event: ResultEnvelope) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PythonResultEnvelopeCarrier { event })?.into_any())
}

/// Encoded fields stay native between the opaque-object boundary and engine.
#[pyclass(
    name = "NativeEncodedFields",
    frozen,
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonEncodedFields {
    pub(crate) fields: Fields,
}
#[pymethods]
impl PythonEncodedFields {
    fn encoded(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::python_protocol::to_python(py, &self.fields)
    }
}
#[pyclass(
    name = "NativeEncodedGrouped",
    frozen,
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonEncodedGrouped {
    pub(crate) fields: crate::runtime::models::GroupedInputs,
}
pub(crate) fn fields_carrier(py: Python<'_>, fields: Fields) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PythonEncodedFields { fields })?.into_any())
}
pub(crate) fn fields_from_python(value: &Bound<'_, PyAny>) -> PyResult<Fields> {
    if let Ok(fields) = value.extract::<PyRef<'_, PythonEncodedFields>>() {
        return Ok(fields.fields.clone());
    }
    // A real custom boundary can return its original encoded mapping.
    crate::python_protocol::from_python(value)
}

// JSON-only DATA can bypass the Python boundary after native admission. Keep
// this shared with direct SDK entry points so opaque/media routing is identical.
fn needs_inbound_boundary(value: &Value) -> bool {
    match value {
        Value::String(value) => value.starts_with("omniflow-media://v2/"),
        Value::Object(value) => {
            value.contains_key(ADAPTER)
                || value.contains_key(REF)
                || value.values().any(needs_inbound_boundary)
        }
        Value::Array(value) => value.iter().any(needs_inbound_boundary),
        _ => false,
    }
}
pub(crate) fn has_inbound_boundary(payload: &Fields) -> bool {
    payload.values().any(needs_inbound_boundary)
}
fn error(error: impl std::fmt::Display) -> Error {
    Error::Runtime(format!("Python payload boundary: {error}"))
}
pub(crate) fn to_py(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    Ok(match value {
        Value::Null => py.None(),
        Value::Bool(value) => value.into_pyobject(py)?.to_owned().into_any().unbind(),
        Value::String(value) => value.into_pyobject(py)?.into_any().unbind(),
        Value::Number(value) => {
            if let Some(number) = value.as_i64() {
                number.into_pyobject(py)?.into_any().unbind()
            } else if let Some(number) = value.as_u64() {
                number.into_pyobject(py)?.into_any().unbind()
            } else if value.is_f64() {
                value
                    .as_f64()
                    .unwrap()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            } else {
                py.import("builtins")?
                    .getattr("int")?
                    .call1((value.to_string(),))?
                    .unbind()
            }
        }
        Value::Array(values) => PyList::new(
            py,
            values
                .iter()
                .map(|value| to_py(py, value))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any()
        .unbind(),
        Value::Object(values) => {
            let result = PyDict::new(py);
            for (key, value) in values {
                result.set_item(key, to_py(py, value)?)?;
            }
            result.into_any().unbind()
        }
    })
}
type ObjectValues = Mutex<HashMap<String, Py<PyAny>>>;
struct ObjectEntry {
    values: Weak<ObjectValues>,
    owned: Option<Arc<ObjectValues>>,
    consumers: usize,
    engine_owner: Option<u64>,
    native_scopes: usize,
}
/// Execution constraint on the original object store. This guard neither
/// releases resources nor replaces the graph's physical completion owner.
pub(crate) struct NativePayloadScope { store: Arc<PayloadObjectStore>, request: RequestKey, values: Arc<ObjectValues> }
impl Drop for NativePayloadScope {
    fn drop(&mut self) {
        let mut objects = self.store.objects.lock().unwrap();
        let remove = if let Some(entry) = objects.get_mut(&self.request)
            .filter(|entry|entry.values.ptr_eq(&Arc::downgrade(&self.values))) {
            entry.native_scopes = entry.native_scopes.saturating_sub(1);
            entry.native_scopes == 0 && entry.consumers == 0 && entry.engine_owner.is_none()
                && self.values.lock().unwrap().is_empty()
        } else { false };
        let removed=if remove { objects.remove(&self.request) }else{None};
        drop(objects);drop(removed);
    }
}
struct Flight {
    value: Mutex<Option<Result<Fields>>>,
    python_error: Mutex<Option<PyErr>>,
    cleanup: AtomicBool,
    ready: Condvar,
    waiters:Mutex<Vec<omni_native_runtime::promise::Resolver<Result<Fields>>>>,
}
#[derive(Default)]
pub(crate) struct PayloadObjectStore {
    objects: Mutex<HashMap<RequestKey, ObjectEntry>>,
    serial: AtomicU64,
}
// The original MediaLeaseSet owns both imported scopes and explicit native
// SDK lease capabilities. Python objects are diagnostic/conversion projections.
struct MediaProvider {
    client: omni_native_runtime::media_scope::Client,
    project: Arc<Py<PyAny>>,
}
struct NativeMediaLease {
    provider: Arc<MediaProvider>,
    scope: Mutex<Option<omni_native_runtime::media_scope::Scope>>,
    uris: Mutex<Vec<String>>,
}
#[derive(Clone)]
enum MediaLease {
    Scope(Arc<NativeMediaLease>),
    External {
        python: Arc<Py<PyAny>>,
        native: Arc<omni_native_runtime::service_abi::NativeService>,
    },
}
impl MediaLease {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Scope(left), Self::Scope(right)) => Arc::ptr_eq(left, right),
            (Self::External { python: left, .. }, Self::External { python: right, .. }) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
    fn new(py: Python<'_>, value: Py<PyAny>) -> PyResult<Self> {
        if let Ok(value) = value.bind(py).extract::<PyRef<'_, PythonInboundMediaLease>>() {
            return Ok(Self::Scope(value.inner.clone()));
        }
        let capability = value.bind(py).getattr("native_release_service")
            .map_err(|_| PyTypeError::new_err("media lease requires an explicit native release capability"))?
            .call0()?;
        let native = omni_native_runtime::bindings::service_abi::import_capsule(capability.downcast()?)?
            .native_only("inbound media release", false).map_err(PyTypeError::new_err)?;
        Ok(Self::External { python: Arc::new(value), native })
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Self::Scope(inner) => Ok(Py::new(py, PythonInboundMediaLease { inner: inner.clone() })?.into_any()),
            Self::External { python, .. } => Ok(python.clone_ref(py)),
        }
    }
    async fn release(&self, _sender: Option<&omni_native_runtime::bindings::dispatch::DispatchSender>) -> PyResult<()> {
        match self {
            Self::Scope(inner) => {
                let scope = (*inner.scope.lock().unwrap()).ok_or_else(||
                    PyRuntimeError::new_err("media scope creation unconfirmed; original store retained"))?;
                inner.provider.client.release(scope).await.map_err(|error| PyRuntimeError::new_err(error.to_string()))
            },
            Self::External { native, .. } => omni_flow_data_flow_v2::sdk::blob::release_service(native.clone()).await
                .map_err(|error| PyRuntimeError::new_err(error.to_string())),
        }
    }
}
/// Diagnostic view of the SAME scope lease, not a new holder or release ledger.
#[pyclass(name = "InboundMediaLease", module = "omni_flow.control_flow._native")]
struct PythonInboundMediaLease { inner: Arc<NativeMediaLease> }
#[pymethods]
impl PythonInboundMediaLease {
    #[getter]
    fn scope(&self) -> Option<(u64, u64)> { self.inner.scope.lock().unwrap().map(|scope| (scope.request, scope.id)) }
    #[getter]
    fn localized_uris(&self) -> Vec<String> { self.inner.uris.lock().unwrap().clone() }
    fn release(&self, py: Python<'_>) -> PyResult<()> {
        let scope = (*self.inner.scope.lock().unwrap()).ok_or_else(||
            PyRuntimeError::new_err("media scope creation unconfirmed; original store retained"))?;
        py.without_gil(|| omni_native_runtime::task::block_on(self.inner.provider.client.release(scope)))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
}
#[derive(Default)]
struct MediaLeaseSet {
    observers: AtomicUsize,
    leases: Mutex<Vec<MediaLease>>,
    releasing: omni_native_runtime::io::StateMutex<()>,
}
// An Arc may outlive its completed observer by a scheduler turn. Track actual
// release observations explicitly, including a dropped future, under the index
// lock shared with retain_media. The last observer retires only an empty set.
struct MediaReleaseObserver<'a> {
    boundary: &'a PayloadInner,
    request: &'a RequestKey,
    batch: Arc<MediaLeaseSet>,
    completed: bool,
}
impl Drop for MediaReleaseObserver<'_> {
    fn drop(&mut self) {
        let retired = {
            let mut entries = self.boundary.media_leases.lock().unwrap();
            let last = self.batch.observers.fetch_sub(1, Ordering::Relaxed) == 1;
            if last && self.completed && self.batch.leases.lock().unwrap().is_empty()
                && entries.get(self.request).is_some_and(|value| Arc::ptr_eq(value, &self.batch)) {
                entries.remove(self.request)
            } else { None }
        };
        drop(retired);
    }
}
static ARENA_IDENTITIES: AtomicU64 = AtomicU64::new(1);
#[derive(Default)]
struct NativePayloadBindingState {native_borrows:usize,media_rebinding:bool}
struct NativePayloadBindingLease {state:Arc<Mutex<NativePayloadBindingState>>}
impl Drop for NativePayloadBindingLease {fn drop(&mut self) {self.state.lock().unwrap().native_borrows-=1;}}
pub(crate) struct NativeMediaRebindGuard {
    owner:Arc<PayloadInner>,pending:Option<Arc<crate::roles::media_scopes::MediaScopes>>,
    previous:Option<Arc<crate::roles::media_scopes::MediaScopes>>,committed:bool,
}
impl NativeMediaRebindGuard {
    pub(crate) fn commit(&mut self) {
        if self.committed {return;}
        self.previous=std::mem::replace(&mut *self.owner.native_media.lock().unwrap(),self.pending.clone());
        self.committed=true;
    }
}
impl Drop for NativeMediaRebindGuard {fn drop(&mut self) {self.owner.native_binding_state.lock().unwrap().media_rebinding=false;}}
pub(crate) struct PayloadInner {
    native_binding_state:Arc<Mutex<NativePayloadBindingState>>,
    native_media:Mutex<Option<Arc<crate::roles::media_scopes::MediaScopes>>>,
    store: Arc<PayloadObjectStore>,
    identity: u64,
    memory: Mutex<Option<Py<PyAny>>>,
    native_input: Mutex<Option<omni_flow_data_flow_v2::sdk::input::InputBridge>>,
    native_preload: Mutex<Option<(omni_flow_data_flow_v2::sdk::bridge::ClientBridge,String,String,String,bool)>>,
    // Negotiated from the actual native provider at startup. No Python type
    // test or per-request service query can waive a resource boundary.
    native_inline_only: AtomicBool,
    media: Mutex<Option<Arc<MediaProvider>>>,
    timeline: Mutex<Option<Py<PyAny>>>,
    media_leases: Mutex<HashMap<RequestKey, Arc<MediaLeaseSet>>>,
    flights: Mutex<HashMap<(RequestKey, String), Arc<Flight>>>,
}
impl PayloadInner {
    pub(crate) fn reserve_native_media_rebind(self:&Arc<Self>,media:Option<Arc<crate::roles::media_scopes::MediaScopes>>)->Result<NativeMediaRebindGuard> {
        let mut state=self.native_binding_state.lock().unwrap();
        if state.media_rebinding {return Err(Error::Protocol("payload media binding is being configured".into()));}
        let same=match (&*self.native_media.lock().unwrap(),&media) {(None,None)=>true,(Some(current),Some(next))=>Arc::ptr_eq(current,next),_=>false};
        if !same && state.native_borrows>0 {return Err(Error::Protocol("native input export freezes its media owner binding".into()));}
        state.media_rebinding=true;
        Ok(NativeMediaRebindGuard {owner:self.clone(),pending:media,previous:None,committed:false})
    }
    pub(crate) fn set_native_media(self:&Arc<Self>,media:Option<Arc<crate::roles::media_scopes::MediaScopes>>)->Result<()> {
        let mut binding=self.reserve_native_media_rebind(media)?;binding.commit();Ok(())
    }

    /// Retain only opaque values referenced by a detached SDK snapshot. A
    /// diagnostic view must not pin unrelated inputs from the whole request.
    pub(crate) fn detached(
        &self,
        py: Python<'_>,
        request: &RequestKey,
        snapshot: &Value,
    ) -> Arc<Self> {
        fn references(value: &Value, ids: &mut std::collections::HashSet<String>) {
            match value {
                Value::Object(fields) => {
                    if let Some(id) = fields.get(REF).and_then(Value::as_str) {
                        ids.insert(id.into());
                    }
                    if let (Some(delivery), Some(metadata)) = (
                        fields.get("delivery_id").and_then(Value::as_str),
                        fields.get("framework_meta"),
                    ) {
                        ids.insert(format!("event-metadata:{delivery}:{metadata}"));
                    }
                    for value in fields.values() {
                        references(value, ids);
                    }
                }
                Value::Array(values) => {
                    for value in values {
                        references(value, ids);
                    }
                }
                _ => {}
            }
        }
        let mut ids = std::collections::HashSet::new();
        references(snapshot, &mut ids);
        let retained = self
            .values(request, false)
            .map(|values| {
                let values = values.lock().unwrap();
                ids.into_iter()
                    .filter_map(|id| values.get(&id).map(|value| (id, value.clone_ref(py))))
                    .collect()
            })
            .unwrap_or_default();
        let values = Arc::new(Mutex::new(retained));
        let store = Arc::new(PayloadObjectStore::default());
        store
            .serial
            .store(self.store.serial.load(Ordering::Relaxed), Ordering::Relaxed);
        store.objects.lock().unwrap().insert(
            request.clone(),
            ObjectEntry {
                values: Arc::downgrade(&values),
                owned: Some(values),
                consumers: 0,
                engine_owner: None,
                native_scopes: 0,
            },
        );
        Arc::new(Self {
            store,
            identity: ARENA_IDENTITIES.fetch_add(1, Ordering::Relaxed),
            memory: Mutex::new(None),
            native_binding_state:Arc::new(Mutex::new(NativePayloadBindingState::default())),
            native_media:Mutex::new(None),
            native_input: Mutex::new(None),native_preload:Mutex::new(None),
            native_inline_only: AtomicBool::new(self.native_inline_only.load(Ordering::Acquire)),
            media: Mutex::new(None),
            timeline: Mutex::new(None),
            media_leases: Mutex::new(HashMap::new()),
            flights: Mutex::new(HashMap::new()),
        })
    }
    pub(crate) fn visit_objects(
        &self,
        visit: pyo3::pyclass::PyVisit<'_>,
    ) -> std::result::Result<(), pyo3::pyclass::PyTraverseError> {
        let objects = self.store.objects.lock().unwrap();
        for values in objects.values().filter_map(|entry| entry.values.upgrade()) {
            for value in values.lock().unwrap().values() {
                visit.call(value)?;
            }
        }
        Ok(())
    }
    fn values(&self, request: &RequestKey, create: bool) -> Option<Arc<ObjectValues>> {
        let mut objects = self.store.objects.lock().unwrap();
        if let Some(values) = objects
            .get(request)
            .and_then(|entry| entry.values.upgrade())
        {
            return Some(values);
        }
        if !create {
            return None;
        }
        let values = Arc::new(Mutex::new(HashMap::new()));
        objects.insert(
            request.clone(),
            ObjectEntry {
                values: Arc::downgrade(&values),
                owned: Some(values.clone()),
                consumers: 0,
                engine_owner: None,
                native_scopes: 0,
            },
        );
        Some(values)
    }
    pub(crate) fn native_scope(self: &Arc<Self>, request: &RequestKey) -> Result<NativePayloadScope> {
        let mut objects = self.store.objects.lock().unwrap();
        let values=objects.get(request).and_then(|entry|entry.values.upgrade())
            .unwrap_or_else(||Arc::new(Mutex::new(HashMap::new())));
        if !values.lock().unwrap().is_empty() {
            return Err(Error::Protocol("native graph scope cannot acquire existing opaque Python payloads".into()));
        }
        if self.media_leases.lock().unwrap().contains_key(request)
            || self.flights.lock().unwrap().keys().any(|(key,_)|key==request) {
            return Err(Error::Protocol("native graph scope cannot acquire existing Python media or input flights".into()));
        }
        let entry=objects.entry(request.clone()).or_insert_with(||ObjectEntry {
            values:Arc::downgrade(&values),owned:Some(values.clone()),consumers:0,engine_owner:None,native_scopes:0,
        });
        if !entry.values.ptr_eq(&Arc::downgrade(&values)) {return Err(Error::Runtime("native payload owner disappeared".into()));}
        entry.native_scopes += 1;
        Ok(NativePayloadScope { store: self.store.clone(), request: request.clone(), values })
    }
    fn python_request_guard(&self, request: &RequestKey) -> PyResult<std::sync::MutexGuard<'_, HashMap<RequestKey, ObjectEntry>>> {
        let objects = self.store.objects.lock().unwrap();
        if objects.get(request).is_some_and(|entry|entry.native_scopes>0) {
            return Err(PyTypeError::new_err("native graph scope rejects Python payload, media and input flights"));
        }
        Ok(objects)
    }
    pub(crate) fn release_native_media(&self, request: &RequestKey) -> Result<()> {
        let objects = self.store.objects.lock().unwrap();
        if !objects.get(request).is_some_and(|entry|entry.native_scopes>0) {
            return Err(Error::Protocol("native media release requires its original native payload scope".into()));
        }
        if self.media_leases.lock().unwrap().contains_key(request)
            || self.flights.lock().unwrap().keys().any(|(key,_)|key==request) {
            return Err(Error::Protocol("native payload scope contains unsupported Python media or input flights".into()));
        }
        Ok(())
    }
    fn put(&self, request: &RequestKey, value: Py<PyAny>) -> PyResult<Value> {
        let values = self.values(request, true).unwrap();
        // The same original store lock pairs scope admission with insertion;
        // no opaque value can race a successful native scope admission.
        let objects = self.store.objects.lock().unwrap();
        if objects.get(request).is_some_and(|entry|entry.native_scopes > 0) {
            return Err(PyTypeError::new_err("native graph scope rejects opaque Python payloads"));
        }
        let id = self.store.serial.fetch_add(1, Ordering::Relaxed).to_string();
        values.lock().unwrap().insert(id.clone(), value);
        drop(objects);
        Ok(serde_json::json!({REF:id}))
    }
    fn get(&self, py: Python<'_>, request: &RequestKey, id: &str) -> PyResult<Py<PyAny>> {
        self.values(request, false)
            .and_then(|values| {
                values
                    .lock()
                    .unwrap()
                    .get(id)
                    .map(|value| value.clone_ref(py))
            })
            .ok_or_else(|| PyKeyError::new_err("opaque value is outside its request lifetime"))
    }
    pub(crate) fn lease(self: &Arc<Self>, request: &RequestKey) -> PythonPayloadLease {
        let request = request.clone();
        let values = self.values(&request, true).unwrap();
        self
            .store
            .objects
            .lock()
            .unwrap()
            .entry(request.clone())
            .or_insert_with(|| ObjectEntry {
                values: Arc::downgrade(&values),
                owned: None,
                consumers: 0,
                engine_owner: None,
                native_scopes: 0,
            })
            .consumers += 1;
        PythonPayloadLease {
            inner: self.clone(),
            request,
            values,
            aborted: AtomicBool::new(false),
        }
    }
    pub(crate) fn retire(&self, request: &RequestKey) {
        let owned = {
            let mut objects = self.store.objects.lock().unwrap();
            if objects.get(request).is_some_and(|entry| {
                entry
                    .engine_owner
                    .is_some_and(|owner| owner != self.identity)
            }) {
                return;
            }
            let owned = objects
                .get_mut(request)
                .and_then(|entry| entry.owned.take());
            if objects
                .get(request)
                .is_some_and(|entry| entry.consumers == 0 && entry.native_scopes == 0)
            {
                objects.remove(request);
            }
            owned
        };
        // Releasing a Python object may run its destructor; no arena lock is held.
        drop(owned);
    }
    pub(crate) fn has_reserved_json(value: &Value) -> bool {
        match value {
            Value::Object(fields) => fields.contains_key(REF) || fields.contains_key(ADAPTER)
                || fields.values().any(Self::has_reserved_json),
            Value::Array(values) => values.iter().any(Self::has_reserved_json),
            _ => false,
        }
    }
    pub(crate) fn encode_fields(
        &self,
        request: &RequestKey,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Fields> {
        let mut fields = Fields::new();
        for pair in value.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let name: String = pair.get_item(0)?.extract()?;
            fields.insert(name, self.encode(request, &pair.get_item(1)?)?);
        }
        Ok(fields)
    }
    pub(crate) fn decode_fields(
        &self,
        py: Python<'_>,
        request: &RequestKey,
        fields: &Fields,
    ) -> PyResult<Py<PyAny>> {
        let output = PyDict::new(py);
        for (name, value) in fields {
            output.set_item(name, self.decode(py, request, value)?)?;
        }
        Ok(output.into_any().unbind())
    }
    pub(crate) fn remember_metadata(
        &self,
        py: Python<'_>,
        request: &RequestKey,
        delivery: &str,
        metadata: &Fields,
        value: Py<PyAny>,
    ) -> PyResult<()> {
        let key = format!(
            "event-metadata:{delivery}:{}",
            Value::Object(metadata.clone())
        );
        let values = self.values(request, true).unwrap();
        let guard = self.python_request_guard(request)?;
        let previous = values.lock().unwrap().insert(key, value);
        drop(guard);
        drop(previous);
        let _ = py;
        Ok(())
    }
    pub(crate) fn restore_metadata(
        &self,
        py: Python<'_>,
        request: &RequestKey,
        delivery: &str,
        metadata: &Fields,
    ) -> PyResult<Py<PyAny>> {
        let value = Value::Object(metadata.clone());
        let key = format!("event-metadata:{delivery}:{value}");
        if let Some(values) = self.values(request, false) {
            if let Some(value) = values.lock().unwrap().get(&key) {
                return Ok(value.clone_ref(py));
            }
        }
        to_py(py, &value)
    }
    fn result_key(event: &ResultEnvelope) -> String {
        // This is a content identity, not an adapter encode/parse round trip.
        // Keep typed field order, preserve_order data, and number representation.
        format!("result-envelope:{}", serde_json::to_string(event).unwrap())
    }
    fn intern_result(
        &self,
        py: Python<'_>,
        request: &RequestKey,
        key: String,
        candidate: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let values = self.values(request, true).unwrap();
        let guard = self.python_request_guard(request)?;
        let result = {
            let mut values = values.lock().unwrap();
            match values.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.get().clone_ref(py),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(candidate.clone_ref(py));
                    candidate.clone_ref(py)
                }
            }
        };
        // The losing candidate can contain SDK objects with Python destructors.
        drop(guard);
        drop(candidate);
        Ok(result)
    }
    fn decode_result(
        &self,
        py: Python<'_>,
        event: &ResultEnvelope,
        _boundary: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let key = Self::result_key(event);
        // Adapter constructors (including nested ones) run on every observation
        // before interning, exactly as the original SDK decoder did. Plain JSON
        // and opaque references have no user callback and can reuse immediately.
        fn has_adapter(value: &Value) -> bool {
            match value {
                Value::Object(values) => {
                    values.contains_key(ADAPTER) || values.values().any(has_adapter)
                }
                Value::Array(values) => values.iter().any(has_adapter),
                _ => false,
            }
        }
        let has_callbacks = event.data.values().any(has_adapter);
        if !has_callbacks {
            if let Some(values) = self.values(&event.request, false) {
                let existing = values
                    .lock()
                    .unwrap()
                    .get(&key)
                    .map(|value| value.clone_ref(py));
                if let Some(existing) = existing {
                    return Ok(existing);
                }
            }
        }
        let data = self.decode_fields(py, &event.request, &event.data)?;
        let mut objects = HashMap::new();
        objects.insert(
            "request",
            crate::python_runtime_codec::request_to_python(py, &event.request)?,
        );
        objects.insert("data", data);
        let candidate = crate::python_protocol_values::allocate(
            py,
            crate::python_protocol_values::EventValue {
                // Keep payload decoding on this consumer thread without first
                // deep-cloning data merely to discard it from the header.
                header: Event::ResultEnvelope(ResultEnvelope {
                    request: event.request.clone(),
                    result_id: event.result_id.clone(),
                    sequence: event.sequence.clone(),
                    kind: event.kind,
                    data: Default::default(),
                    success: event.success,
                    terminal_status: event.terminal_status,
                    error: event.error.clone(),
                }),
                objects,
            },
        )?;
        self.intern_result(py, &event.request, key, candidate)
    }
    fn wire_fields(&self, py: Python<'_>, fields: &Bound<'_, PyDict>) -> PyResult<Fields> {
        let mut output = Fields::new();
        for (name, value) in fields.iter() {
            let name: String = name.extract()?;
            if name == ADAPTER {
                return Err(PyValueError::new_err(
                    "business mapping uses reserved adapter key",
                ));
            }
            output.insert(name, self.wire_value(py, &value)?);
        }
        Ok(output)
    }
    fn encode(&self, request: &RequestKey, value: &Bound<'_, PyAny>) -> PyResult<Value> {
        match self.encode_inner(request, value, &mut Vec::new())? {
            Some(encoded) => Ok(encoded),
            None => self.put(request, value.clone().unbind()),
        }
    }
    fn encode_inner(
        &self,
        request: &RequestKey,
        value: &Bound<'_, PyAny>,
        ancestors: &mut Vec<usize>,
    ) -> PyResult<Option<Value>> {
        if value.is_none() {
            return Ok(Some(Value::Null));
        }
        if value.is_exact_instance_of::<PyBool>() {
            return Ok(Some(Value::Bool(value.extract()?)));
        }
        if value.is_exact_instance_of::<PyInt>() {
            return Number::from_str(value.str()?.to_str()?)
                .map(|number| Some(Value::Number(number)))
                .map_err(|e| PyValueError::new_err(e.to_string()));
        }
        if value.is_exact_instance_of::<PyString>() {
            return Ok(Some(Value::String(value.extract()?)));
        }
        if value.is_exact_instance_of::<PyFloat>() {
            if let Some(number) = Number::from_f64(value.extract()?) {
                return Ok(Some(Value::Number(number)));
            }
        }
        // ABC observes inline MM count metadata before the business adapter.
        // Preserve the actual outer SDK object while exposing only the scalar
        // to native bookkeeping. Ordinary lists/dictionaries are not wrappers.
        if (value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>())
            && value.len()? == 1
        {
            let item = value.get_item(0)?;
            if item.hasattr("dtype")? && item.hasattr("value")? {
                let scalar = item.getattr("value")?;
                let number =
                    if scalar.is_instance_of::<PyInt>() && !scalar.is_instance_of::<PyBool>() {
                        Number::from_str(scalar.str()?.to_str()?)
                            .map(Value::Number)
                            .map_err(|e| PyValueError::new_err(e.to_string()))?
                    } else if scalar.is_exact_instance_of::<PyString>()
                        && item.getattr("is_tensor").and_then(|v| v.extract::<bool>()).is_ok_and(|v| !v)
                        && item.getattr("source").is_ok_and(|v| v.is_none())
                        && item.getattr("shape").and_then(|v| v.len()).is_ok_and(|v| v == 0)
                    {
                        Value::String(scalar.extract()?)
                    } else {
                        Value::Null
                    };
                let mut reference = self.put(request, value.clone().unbind())?;
                reference
                    .as_object_mut()
                    .unwrap()
                    .insert(CONTROL_SCALAR.into(), number);
                return Ok(Some(reference));
            }
        }
        if value.is_exact_instance_of::<PyList>() || value.is_exact_instance_of::<PyDict>() {
            let identity = value.as_ptr() as usize;
            // Cyclic/deep local values are legal opaque business objects. Propagate
            // fallback to the field root so self references retain their identity.
            // Bound JSON nesting as well: its native parser has a finite depth.
            if ancestors.len() >= 64 || ancestors.contains(&identity) {
                return Ok(None);
            }
            ancestors.push(identity);
            let result = (|| -> PyResult<Option<Value>> {
                if let Ok(values) = value.downcast_exact::<PyList>() {
                    let mut encoded = Vec::with_capacity(values.len());
                    for item in values.iter() {
                        let Some(item) = self.encode_inner(request, &item, ancestors)? else {
                            return Ok(None);
                        };
                        encoded.push(item);
                    }
                    return Ok(Some(Value::Array(encoded)));
                }
                let values = value.downcast_exact::<PyDict>()?;
                if !values.contains(REF)?
                    && !values.contains(ADAPTER)?
                    && values
                        .keys()
                        .iter()
                        .all(|key| key.is_exact_instance_of::<PyString>())
                {
                    let mut encoded = Map::new();
                    for (key, value) in values.iter() {
                        let Some(value) = self.encode_inner(request, &value, ancestors)? else {
                            return Ok(None);
                        };
                        encoded.insert(key.extract()?, value);
                    }
                    return Ok(Some(Value::Object(encoded)));
                }
                self.put(request, value.clone().unbind()).map(Some)
            })();
            ancestors.pop();
            return result;
        }
        self.put(request, value.clone().unbind()).map(Some)
    }
    fn decode(&self, py: Python<'_>, request: &RequestKey, value: &Value) -> PyResult<Py<PyAny>> {
        match value {
            Value::String(uri) if uri.starts_with("omniflow-media://v2/") => {
                let lease = self.media_leases.lock().unwrap().get(request).and_then(|batch|
                    batch.leases.lock().unwrap().iter().find_map(|lease| match lease {
                        MediaLease::Scope(lease) if lease.uris.lock().unwrap().contains(uri) => Some(lease.clone()),
                        _ => None,
                    }));
                match lease {
                    Some(lease) => {
                        let scope = (*lease.scope.lock().unwrap()).ok_or_else(||
                            PyRuntimeError::new_err("localized URI has no confirmed original scope"))?;
                        // Preserve deduplicated URI object identity using the
                        // existing object arena, never a second resource map.
                        let key = format!("media-uri:{}:{uri}", scope.id);
                        let values = self.values(request, true).expect("created media projection arena");
                        if let Some(value) = values.lock().unwrap().get(&key) {
                            return Ok(value.clone_ref(py));
                        }
                        let projected = lease.provider.project.call1(py, (scope.request, scope.id, uri))?;
                        let guard=self.python_request_guard(request)?;
                        let result={let mut values = values.lock().unwrap();
                            values.entry(key).or_insert_with(||projected.clone_ref(py)).clone_ref(py)};
                        drop(guard);drop(projected);Ok(result)
                    },
                    None => to_py(py, value),
                }
            }
            Value::Object(values)
                if values.contains_key(REF)
                    && (values.len() == 1
                        || (values.len() == 2 && values.contains_key(CONTROL_SCALAR))) =>
            {
                self.get(
                    py,
                    request,
                    values[REF]
                        .as_str()
                        .ok_or_else(|| PyValueError::new_err("invalid opaque reference"))?,
                )
            }
            Value::Object(values) if values.contains_key(ADAPTER) => {
                if values.len() != 2 || !values.contains_key("value") {
                    return Err(PyValueError::new_err("malformed transport adapter wrapper"));
                }
                let data = self.decode(py, request, &values["value"])?;
                let class = match values[ADAPTER].as_str() {
                    Some("omni.tensor-meta/v1") => {
                        crate::python_allocation::validate_meta(py,&values["value"])?;
                        let fields=data.bind(py).downcast::<PyDict>()?;
                        if fields.contains("schema")? {fields.del_item("schema")?;}
                        crate::python_allocation::data_flow_types_module(py)?.getattr("AllocationInfo")?
                    },
                    Some("omni.allocation-info/v1") => crate::python_allocation::data_flow_types_module(py)?
                        .getattr("AllocationInfo")?,
                    Some("omni.rust-mapping/v1") => {
                        return Ok(py
                            .import("builtins")?
                            .getattr("dict")?
                            .call1((data,))?
                            .unbind())
                    }
                    _ => return Err(PyValueError::new_err("unknown transport adapter tag")),
                };
                Ok(class.call_method1("from_json", (data,))?.unbind())
            }
            Value::Object(values) => {
                let output = PyDict::new(py);
                for (key, value) in values {
                    output.set_item(key, self.decode(py, request, value)?)?;
                }
                Ok(output.into_any().unbind())
            }
            Value::Array(values) => Ok(PyList::new(
                py,
                values
                    .iter()
                    .map(|value| self.decode(py, request, value))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any()
            .unbind()),
            _ => to_py(py, value),
        }
    }
    fn wire_value(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Value> {
        self.wire_value_inner(py, value, &mut Vec::new())
    }
    fn wire_value_inner(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        ancestors: &mut Vec<usize>,
    ) -> PyResult<Value> {
        if value.is_none() {
            return Ok(Value::Null);
        }
        if value.is_instance_of::<PyBool>() {
            return Ok(Value::Bool(value.extract()?));
        }
        if value.is_instance_of::<PyInt>() {
            return Number::from_str(value.str()?.to_str()?)
                .map(Value::Number)
                .map_err(|e| PyValueError::new_err(e.to_string()));
        }
        if value.is_instance_of::<PyString>() {
            return Ok(Value::String(value.extract()?));
        }
        if value.is_instance_of::<PyFloat>() {
            let number: f64 = value.extract()?;
            return Number::from_f64(number)
                .map(Value::Number)
                .ok_or_else(|| PyValueError::new_err("non-finite wire float"));
        }
        let identity = value.as_ptr() as usize;
        if ancestors.contains(&identity) {
            return Err(pyo3::exceptions::PyRecursionError::new_err(
                "wire payload contains a cyclic container",
            ));
        }
        ancestors.push(identity);
        let result = (|| -> PyResult<Value> {
            for (module, class, tag) in [
                (
                    "omni_flow.data_flow.client.types",
                    "AllocationInfo",
                    "omni.allocation-info/v1",
                ),
            ] {
                if value.is_instance(&py.import(module)?.getattr(class)?)? {
                    let encoded =
                        self.wire_value_inner(py, &value.call_method0("to_dict")?, ancestors)?;
                    return Ok(serde_json::json!({ADAPTER:tag,"value":encoded}));
                }
            }
            if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
                return value
                    .try_iter()?
                    .map(|item| self.wire_value_inner(py, &item?, ancestors))
                    .collect::<PyResult<Vec<_>>>()
                    .map(Value::Array);
            }
            if value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
                let mut result = Map::new();
                for item in value.call_method0("items")?.try_iter()? {
                    let pair = item?;
                    let key: String = pair
                        .get_item(0)?
                        .extract()
                        .map_err(|_| PyTypeError::new_err("wire mappings require string keys"))?;
                    if key == ADAPTER {
                        return Err(PyValueError::new_err(
                            "business mapping uses reserved adapter key",
                        ));
                    }
                    result.insert(
                        key,
                        self.wire_value_inner(py, &pair.get_item(1)?, ancestors)?,
                    );
                }
                if result.contains_key(REF) {
                    return Ok(
                        serde_json::json!({ADAPTER:"omni.rust-mapping/v1","value":result.into_iter().map(|(key,value)|serde_json::json!([key,value])).collect::<Vec<_>>() }),
                    );
                }
                return Ok(Value::Object(result));
            }
            Err(PyTypeError::new_err(format!(
                "no explicit wire adapter registered for {}",
                value.get_type().name()?
            )))
        })();
        ancestors.pop();
        result
    }
    fn memory(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.memory
            .lock()
            .unwrap()
            .as_ref()
            .map(|value| value.clone_ref(py))
            .ok_or_else(|| {
                PyRuntimeError::new_err("resource ownership transfer requires an MM converter")
            })
    }
    fn copy(
        &self,
        py: Python<'_>,
        event: &DataEvent,
        payload: &Bound<'_, PyDict>,
        devices: &indexmap::IndexMap<String, String>,
        mark_resource: Option<&dyn Fn()>,
    ) -> PyResult<Fields> {
        let target = PyDict::new(py);
        for (name, _) in payload.iter() {
            let name: String = name.extract()?;
            target.set_item(
                &name,
                devices.get(&name).map(String::as_str).unwrap_or("cpu"),
            )?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("target_residencies", target)?;
        kwargs.set_item("managed_cleanup", true)?;
        let memory = self.memory(py)?;
        let recorder = self
            .timeline
            .lock()
            .unwrap()
            .as_ref()
            .map(|value| value.clone_ref(py));
        let span = if let Some(recorder) = recorder {
            if recorder.bind(py).call_method0("enabled")?.is_truthy()? {
                let timeline = py.import("omni_flow.control_flow.sdk.timeline")?;
                let key = timeline.getattr("SpanKey")?.call1((
                    event.request.gc_id(),
                    recorder.bind(py).getattr("role")?,
                    &event.target_node,
                    &event.event_id,
                    "",
                    event.request.session_id(),
                ))?;
                Some((
                    timeline.getattr("reset_current_span")?.unbind(),
                    timeline
                        .getattr("set_current_span")?
                        .call1((key,))?
                        .unbind(),
                ))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(mark) = mark_resource {
            mark();
        }
        let result = memory.bind(py).call_method(
            "copy_output_to_input",
            (event.request.gc_id(), event.request.session_id(), payload),
            Some(&kwargs),
        );
        if let Some((reset, token)) = span {
            reset.call1(py, (token,))?;
        }
        self.encode_fields(&event.request, &result?)
    }
    pub(crate) fn inbound(
        self:&Arc<Self>,
        event: &DataEvent,
        plan: &crate::graph::compiler::CompiledGraph,
    ) -> Result<DataEvent> {
        if !self.native_inline_only.load(Ordering::Acquire) && !has_inbound_boundary(&event.payload) {
            return Ok(event.clone());
        }
        self.inbound_devices(
            event,
            &plan.input_devices(&event.target_node, &event.group_id),
        )
    }
    fn inbound_devices(
        self:&Arc<Self>,
        event: &DataEvent,
        devices: &indexmap::IndexMap<String, String>,
    ) -> Result<DataEvent> {
        if !self.native_inline_only.load(Ordering::Acquire) && !has_inbound_boundary(&event.payload) {
            return Ok(event.clone());
        }
        omni_native_runtime::bindings::python::with_python(|py| self.inbound_python(py, event, devices, None)).map_err(inbound::inbound_error)
    }
    fn inbound_python(self:&Arc<Self>,py:Python<'_>,event:&DataEvent,
        devices:&indexmap::IndexMap<String,String>,mark_resource:Option<Arc<dyn Fn()+Send+Sync>>)->PyResult<DataEvent> {
        py.without_gil(||omni_native_runtime::task::block_on(self.inbound_async(
            event.clone(),devices.clone(),inbound::PythonMode::Inline,mark_resource))).map_err(inbound::InboundFailure::into_python)
    }
    fn retain_media(&self, request: &RequestKey, lease: MediaLease) -> PyResult<()> {
        let _guard = self.python_request_guard(request)?;
        self.media_leases.lock().unwrap().entry(request.clone()).or_default()
            .leases.lock().unwrap().push(lease);
        Ok(())
    }
    pub(crate) fn release_media(&self, request: &RequestKey) -> Result<()> {
        omni_native_runtime::task::block_on(self.release_media_async(request, None)).map_err(error)
    }
    pub(crate) async fn release_media_async(&self, request: &RequestKey,
        sender: Option<omni_native_runtime::bindings::dispatch::DispatchSender>) -> PyResult<()> {
        let flights = {
            let mut all = self.flights.lock().unwrap();
            let keys = all.keys().filter(|(key, _)| key == request).cloned().collect::<Vec<_>>();
            keys.into_iter().filter_map(|key| all.remove(&key)).collect::<Vec<_>>()
        };
        drop(flights);
        let batch = {
            let entries = self.media_leases.lock().unwrap();
            entries.get(request).map(|batch| {
                batch.observers.fetch_add(1, Ordering::Relaxed);
                batch.clone()
            })
        };
        let Some(batch) = batch else { return Ok(()); };
        let mut observer = MediaReleaseObserver { boundary: self, request, batch: batch.clone(), completed: false };
        // Concurrent release observers join the physical operation; removing
        // the index before its ACK would allow a second release to finish early.
        let _releasing = batch.releasing.lock_async().await;
        // Keep each receipt on the original set across every await. Dropping
        // an observer cannot turn an accepted release into an empty set that a
        // later observer could incorrectly report as physically completed.
        let leases = batch.leases.lock().unwrap().clone();
        let mut first = None;
        for lease in leases {
            match lease.release(sender.as_ref()).await {
                Err(error) => { first.get_or_insert(error); },
                Ok(()) => batch.leases.lock().unwrap().retain(|value| !value.same(&lease)),
            }
        }
        observer.completed = true;
        first.map_or(Ok(()), Err)
    }
    fn metadata_wire(
        &self,
        py: Python<'_>,
        request: &RequestKey,
        fields: &Fields,
    ) -> PyResult<Fields> {
        // Decoding precedes wire encoding for the entire metadata field. A
        // constructor in a later leaf can mutate an earlier opaque object;
        // preserve that phase boundary without allocating the plain Py tree.
        enum Decoded {
            Native(Value),
            Array(Vec<Decoded>),
            Object(Vec<(String, Decoded)>),
            Python(Py<PyAny>),
        }
        fn decode(
            inner: &PayloadInner,
            py: Python<'_>,
            request: &RequestKey,
            value: &Value,
        ) -> PyResult<Decoded> {
            Ok(match value {
                Value::Object(values)
                    if values.contains_key(REF) || values.contains_key(ADAPTER) =>
                {
                    Decoded::Python(inner.decode(py, request, value)?)
                }
                Value::Object(values) => Decoded::Object(
                    values
                        .iter()
                        .map(|(name, value)| Ok((name.clone(), decode(inner, py, request, value)?)))
                        .collect::<PyResult<_>>()?,
                ),
                Value::Array(values) => Decoded::Array(
                    values
                        .iter()
                        .map(|value| decode(inner, py, request, value))
                        .collect::<PyResult<_>>()?,
                ),
                // The original decode -> strict wire boundary normalizes float
                // number spellings while arbitrary integers stay exact.
                Value::Number(number) => {
                    Decoded::Native(Value::Number(if let Some(integer) = number.as_i64() {
                        integer.into()
                    } else if let Some(integer) = number.as_u64() {
                        integer.into()
                    } else if number.is_f64() {
                        Number::from_f64(
                            number
                                .as_f64()
                                .ok_or_else(|| PyValueError::new_err("non-finite wire float"))?,
                        )
                        .ok_or_else(|| PyValueError::new_err("non-finite wire float"))?
                    } else {
                        number.clone()
                    }))
                }
                value => Decoded::Native(value.clone()),
            })
        }
        fn wire(py: Python<'_>, value: Decoded) -> PyResult<Value> {
            Ok(match value {
                Decoded::Native(value) => value,
                Decoded::Python(value) => crate::python_protocol::wire_value(py, value.bind(py))?,
                Decoded::Array(values) => Value::Array(
                    values
                        .into_iter()
                        .map(|value| wire(py, value))
                        .collect::<PyResult<_>>()?,
                ),
                Decoded::Object(values) => Value::Object(
                    values
                        .into_iter()
                        .map(|(name, value)| Ok((name, wire(py, value)?)))
                        .collect::<PyResult<_>>()?,
                ),
            })
        }
        let decoded = fields
            .iter()
            .map(|(name, value)| Ok((name.clone(), decode(self, py, request, value)?)))
            .collect::<PyResult<Vec<_>>>()?;
        decoded
            .into_iter()
            .map(|(name, value)| Ok((name, escape_metadata(wire(py, value)?))))
            .collect()
    }
    pub(crate) fn outbound(&self, event: &Event, remote: bool) -> Result<Event> {
        // JSON-only traffic has no Python object or SDK work on its fast path.
        fn opaque(value: &Value) -> bool {
            match value {
                Value::Object(value) => value.contains_key(REF) || value.values().any(opaque),
                Value::Array(value) => value.iter().any(opaque),
                _ => false,
            }
        }
        let data: &serde_json::Map<String,Value> = match event {
            Event::DataEvent(data) => &data.payload,
            Event::ResultEnvelope(result) => &result.data,
            _ => return Ok(event.clone()),
        };
        if remote && data.contains_key(ADAPTER) {
            return Err(error("business mapping uses reserved adapter key"));
        }
        let metadata_opaque = remote
            && matches!(event,Event::DataEvent(value) if value.user_meta.values().any(opaque)||value.framework_meta.values().any(opaque));
        if !data.values().any(opaque) && !metadata_opaque {
            return Ok(event.clone());
        }
        omni_native_runtime::bindings::python::with_python(|py| -> PyResult<outbound::Output> {
            let decoded = self.decode_fields(py, event.request(), data)?;
            let payload = decoded.bind(py).downcast::<PyDict>()?;
            if let Some(mut output)=outbound::try_outbound(self,py,event,payload,remote)? {
                if metadata_opaque {
                    if let Event::DataEvent(value)=event {
                        let mut user=(*value.user_meta).clone();
                        let mut framework=value.framework_meta.clone();
                        for metadata in [&mut user,&mut framework] {
                            if metadata.values().any(opaque) {*metadata=self.metadata_wire(py,&value.request,metadata)?;}
                        }
                        output.metadata=Some((user,framework));
                    }
                }
                return Ok(outbound::Output::Native(output));
            }
            let encoded = if remote {
                self.wire_fields(py, payload)?
            } else {
                self.encode_fields(event.request(), payload.as_any())?
            };
            let mut output = event.clone();
            match &mut output {
                Event::DataEvent(event) => event.payload = encoded.into(),
                Event::ResultEnvelope(event) => event.data = encoded.into(),
                _ => {}
            }
            if remote {
                if let Event::DataEvent(value) = &mut output {
                    for metadata in [&mut *value.user_meta, &mut value.framework_meta] {
                        if metadata.values().any(opaque) {
                            *metadata = self.metadata_wire(py, &value.request, metadata)?;
                        }
                    }
                }
            }
            Ok(outbound::Output::Python(output))
        })
        .and_then(|output|output.finish(event))
        .map_err(error)
    }
}
fn escape_metadata(value: Value) -> Value {
    match value {
        Value::Object(fields) => {
            let fields = fields
                .into_iter()
                .map(|(key, value)| (key, escape_metadata(value)))
                .collect::<Map<_, _>>();
            if fields.contains_key(REF) || fields.contains_key(ADAPTER) {
                serde_json::json!({ADAPTER:"omni.rust-mapping/v1","value":fields.into_iter().map(|(key,value)|serde_json::json!([key,value])).collect::<Vec<_>>()})
            } else {
                Value::Object(fields)
            }
        }
        Value::Array(values) => Value::Array(values.into_iter().map(escape_metadata).collect()),
        value => value,
    }
}
/// SDK diagnostic view of an actual native singleflight, including the
/// generation-checked failure callback used by legacy diagnostic tooling.
#[pyclass(module = "omni_flow.control_flow._native")]
struct PythonCopyFlight {
    inner: Weak<PayloadInner>,
    key: (RequestKey, String),
    flight: Arc<Flight>,
}
#[pymethods]
impl PythonCopyFlight {
    fn done(&self) -> bool {
        self.flight.value.lock().unwrap().is_some()
    }
    fn __eq__(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.flight, &other.flight)
    }
    #[getter]
    fn _callbacks(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let object = slf.into_pyobject(py)?;
        Ok(
            PyList::new(py, [(object.getattr("discard_failed")?, py.None())])?
                .into_any()
                .unbind(),
        )
    }
    fn remove_done_callback(&self, _callback: &Bound<'_, PyAny>) -> usize {
        usize::from(self.flight.cleanup.swap(false, Ordering::AcqRel))
    }
    fn discard_failed(&self, _future: &Bound<'_, PyAny>) {
        if !self
            .flight
            .value
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(Result::is_err)
        {
            return;
        }
        if let Some(inner) = self.inner.upgrade() {
            let removed = {
                let mut flights = inner.flights.lock().unwrap();
                if flights
                    .get(&self.key)
                    .is_some_and(|current| Arc::ptr_eq(current, &self.flight))
                {
                    flights.remove(&self.key)
                } else {
                    None
                }
            };
            drop(removed);
        }
    }
}
#[pyclass(
    name = "PayloadBoundary",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonPayloadBoundary {
    pub(crate) inner: Arc<PayloadInner>,
}
impl PythonPayloadBoundary {
    pub(crate) fn sdk_event_fields(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
        _replacement_module: &str,
    ) -> PyResult<Event> {
        let mut overrides = Map::new();
        for pair in fields.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let name: String = pair.get_item(0)?.extract()?;
            overrides.insert(name, Value::Object(fields_from_python(&pair.get_item(1)?)?));
        }
        crate::python_protocol_values::with_value(event, |value| {
            value.encoded(py, true, &overrides)
        })
    }

    pub(crate) fn sdk_action(
        &self,
        py: Python<'_>,
        action: &Bound<'_, PyAny>,
        boundary: &Bound<'_, PyAny>,
        request_object: &Bound<'_, PyAny>,
        payload: &Bound<'_, PyAny>,
        grouped: bool,
    ) -> PyResult<crate::runtime::models::ActivationRequest> {
        use crate::runtime::models::{ActivationPayload, GroupedInputs};
        let request = request_object
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone();
        let action =
            action.extract::<PyRef<'_, crate::python_runtime_values::PythonActivationRequest>>()?;
        // Snapshot immutable Rust headers before invoking business encoders.
        let mut header = action.header.clone();
        let events = action.contributing_events.clone_ref(py);
        let metadata_object = action.metadata.clone_ref(py);
        drop(action);
        let codec = py.import("omni_flow.control_flow.sdk.payload")?;
        let contributing_events = events
            .bind(py)
            .try_iter()?
            .map(|event| {
                match crate::python_runtime_codec::event_from_python(
                    &codec.getattr("encode_event")?.call1((boundary, event?))?,
                )? {
                    Event::DataEvent(event) => Ok(event),
                    _ => Err(PyValueError::new_err(
                        "activation contribution must be DATA",
                    )),
                }
            })
            .collect::<PyResult<_>>()?;
        let metadata = codec.getattr("encode_fields")?.call1((
            boundary,
            request_object,
            metadata_object.bind(py),
        ))?;
        let metadata = fields_from_python(&metadata)?;
        let payload = if grouped {
            if let Ok(payload) = payload.extract::<PyRef<'_, PythonEncodedGrouped>>() {
                ActivationPayload::Grouped(payload.fields.clone())
            } else {
                ActivationPayload::Grouped(crate::python_protocol::from_python::<GroupedInputs>(
                    payload,
                )?)
            }
        } else {
            ActivationPayload::Mapping(fields_from_python(payload)?)
        };
        header.request = request;
        header.payload = payload;
        header.contributing_events = contributing_events;
        header.metadata = metadata;
        Ok(header)
    }
}
#[pymethods]
impl PythonPayloadBoundary {
    fn encode_event(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        crate::python_runtime_codec::event_carrier(
            py,
            self.sdk_event_fields(
                py,
                event,
                fields,
                "omni_flow.control_flow.sdk.payload",
            )?,
        )
    }
    fn encode_action(
        &self,
        py: Python<'_>,
        action: &Bound<'_, PyAny>,
        boundary: &Bound<'_, PyAny>,
        request: &Bound<'_, PyAny>,
        payload: &Bound<'_, PyAny>,
        grouped: bool,
    ) -> PyResult<Py<PyAny>> {
        crate::python_runtime_codec::action_carrier(
            py,
            crate::runtime::models::RuntimeAction::Activation(
                self.sdk_action(py, action, boundary, request, payload, grouped)?,
            ),
        )
    }
    fn encode_grouped_fields(
        &self,
        request: &PythonRequestKey,
        groups: &Bound<'_, PyAny>,
        extras: &Bound<'_, PyAny>,
    ) -> PyResult<PythonEncodedGrouped> {
        let groups = groups
            .try_iter()?
            .map(|group| self.inner.encode_fields(&request.request, &group?))
            .collect::<PyResult<Vec<_>>>()?;
        let extras = self.inner.encode_fields(&request.request, extras)?;
        Ok(PythonEncodedGrouped {
            fields: crate::runtime::models::GroupedInputs { groups: groups.into(), extras },
        })
    }
    fn encode_stream_result(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let fields = PyDict::new(py);
        fields.set_item("data", data)?;
        crate::python_runtime_codec::event_carrier(
            py,
            self.sdk_event_fields(py, event, fields.as_any(), "dataclasses")?,
        )
    }
    fn encode_materialization_event(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        payload: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let fields = PyDict::new(py);
        fields.set_item("payload", payload)?;
        crate::python_runtime_codec::event_carrier(
            py,
            self.sdk_event_fields(
                py,
                event,
                fields.as_any(),
                "omni_flow.control_flow.sdk.role_transport",
            )?,
        )
    }
    fn encode_fields(
        &self,
        request: &PythonRequestKey,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PythonEncodedFields> {
        Ok(PythonEncodedFields {
            fields: self.inner.encode_fields(&request.request, value)?,
        })
    }
    fn decode_result(
        &self,
        py: Python<'_>,
        carrier: &PythonResultEnvelopeCarrier,
        boundary: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.inner.decode_result(py, &carrier.event, boundary)
    }
    fn intern_result_carrier(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        carrier: &PythonResultEnvelopeCarrier,
        candidate: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.inner.intern_result(py, &request.request,
            PayloadInner::result_key(&carrier.event), candidate)
    }

    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(PayloadInner {
                store: Arc::new(PayloadObjectStore::default()),
                identity: ARENA_IDENTITIES.fetch_add(1, Ordering::Relaxed),
                memory: Mutex::new(None),
                native_binding_state:Arc::new(Mutex::new(NativePayloadBindingState::default())),
            native_media:Mutex::new(None),
            native_input: Mutex::new(None),native_preload:Mutex::new(None),
                native_inline_only: AtomicBool::new(false),
                media: Mutex::new(None),
                timeline: Mutex::new(None),
                media_leases: Mutex::new(HashMap::new()),
                flights: Mutex::new(HashMap::new()),
            }),
        }
    }
    // Preserve local SDK metadata container types while reducers inspect the
    // normalized JSON form. These references share the request arena lifetime.
    fn remember_event_metadata(
        &self,
        request_key: &PythonRequestKey,
        delivery: &str,
        normalized: &Bound<'_, PyAny>,
        value: Py<PyAny>,
    ) -> PyResult<()> {
        let canonical = crate::python_protocol::wire_value(normalized.py(), normalized)?;
        let key = format!("event-metadata:{delivery}:{canonical}");
        let values = self.inner.values(&request_key.request, true).unwrap();
        let guard = self.inner.python_request_guard(&request_key.request)?;
        let previous = values.lock().unwrap().insert(key, value);
        drop(guard);
        drop(previous);
        Ok(())
    }
    fn restore_event_metadata(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        delivery: &str,
        normalized: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let canonical = crate::python_protocol::wire_value(normalized.py(), normalized)?;
        let key = format!("event-metadata:{delivery}:{canonical}");
        if let Some(values) = self.inner.values(&request_key.request, false) {
            if let Some(value) = values.lock().unwrap().get(&key) {
                return Ok(value.clone_ref(py));
            }
        }
        to_py(py, &canonical)
    }
    /// Reuse the same immutable SDK envelope for a frozen native event. This
    /// stores opaque DTO references in the existing request arena; native
    /// ResultStream still owns acceptance, sequencing and terminal reservation.
    fn intern_result_event(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        normalized: &Bound<'_, PyAny>,
        candidate: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let mut wire = crate::python_protocol::wire_value(py, normalized)?;
        let fields = wire
            .as_object_mut()
            .ok_or_else(|| PyValueError::new_err("result envelope must be an object"))?;
        fields.remove("version");
        fields.remove("message_type");
        // A typed envelope fixes field order. In preserve_order maps, removing
        // wire header fields may swap the last field into their positions;
        // equal wire objects must still name the same frozen SDK envelope.
        let event: crate::protocol::ResultEnvelope = serde_json::from_value(wire)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        self.inner.intern_result(py, &request_key.request,
            PayloadInner::result_key(&event), candidate)
    }
    pub(crate) fn lease(&self, request_key: &PythonRequestKey) -> PyResult<PythonPayloadLease> {
        Ok(self.inner.lease(&request_key.request))
    }
    fn retire_all(&self) {
        let requests: Vec<_> = self
            .inner
            .store
            .objects
            .lock()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        for request in requests {
            self.inner.retire(&request);
        }
    }
    fn retire_request(&self, request_key: &PythonRequestKey) -> PyResult<()> {
        self.inner.retire(&request_key.request);
        Ok(())
    }
    fn encode_envelope(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        to_py(
            py,
            &Value::Object(self.inner.encode_fields(&request_key.request, value)?),
        )
    }
    fn encode_grouped(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        groups: &Bound<'_, PyAny>,
        extras: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let request = request_key.request.clone();
        let groups = groups
            .try_iter()?
            .map(|group| {
                self.inner
                    .encode_fields(&request, &group?)
                    .map(Value::Object)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let extras = self.inner.encode_fields(&request, extras)?;
        to_py(py, &serde_json::json!({"groups":groups,"extras":extras}))
    }
    #[pyo3(signature=(request_key,value,grouped=false))]
    fn decode_envelope(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        value: &Bound<'_, PyAny>,
        grouped: bool,
    ) -> PyResult<Py<PyAny>> {
        let request = request_key.request.clone();
        if !grouped {
            if let Ok(fields) = value.extract::<PyRef<'_, PythonEncodedFields>>() {
                return self.inner.decode_fields(py, &request, &fields.fields);
            }
        }
        let value = crate::python_protocol::wire_value(py, value)?;
        let fields = value
            .as_object()
            .ok_or_else(|| PyTypeError::new_err("native envelope must be a mapping"))?;
        if !grouped {
            return self.inner.decode_fields(py, &request, fields);
        }
        let result = PyDict::new(py);
        let mut groups = vec![];
        for group in fields["groups"]
            .as_array()
            .ok_or_else(|| PyTypeError::new_err("groups must be an array"))?
        {
            groups.push(
                self.inner.decode_fields(
                    py,
                    &request,
                    group
                        .as_object()
                        .ok_or_else(|| PyTypeError::new_err("group must be a mapping"))?,
                )?,
            );
        }
        result.set_item("groups", PyList::new(py, groups)?)?;
        result.set_item(
            "extras",
            self.inner.decode_fields(
                py,
                &request,
                fields["extras"]
                    .as_object()
                    .ok_or_else(|| PyTypeError::new_err("extras must be a mapping"))?,
            )?,
        )?;
        Ok(result.into_any().unbind())
    }
    fn encode(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        to_py(py, &self.inner.encode(&request_key.request, value)?)
    }
    fn decode(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let value = crate::python_protocol::wire_value(py, value)?;
        self.inner.decode(py, &request_key.request, &value)
    }
    #[pyo3(signature=(event,remote=true))]
    fn adapt_outbound(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        remote: bool,
    ) -> PyResult<Py<PyAny>> {
        let wire=crate::python_protocol::wire_value(py,event)?;
        let wire=py.without_gil(|| {
            let event=crate::protocol::codec::event_from_wire(&wire)
                .map_err(|e|PyValueError::new_err(e.to_string()))?;
            let event=self.inner.outbound(&event,remote)
                .map_err(|e|PyRuntimeError::new_err(e.to_string()))?;
            crate::protocol::codec::event_to_wire(&event)
                .map_err(|e|PyValueError::new_err(e.to_string()))
        })?;
        to_py(py,&wire)
    }
    fn materialize(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        plan: &crate::python::PythonCompiledGraph,
    ) -> PyResult<Py<PyAny>> {
        let event = crate::python_runtime_codec::event_from_python(event)?;
        let Event::DataEvent(event) = event else {
            return Err(PyValueError::new_err("materialization requires DATA"));
        };
        let plan = plan.plan.clone();
        let event = py
            .without_gil(|| self.inner.inbound(&event, &plan))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_runtime_codec::event_carrier(py, Event::DataEvent(event))
    }
    #[getter]
    fn native_input_enabled(&self) -> bool {
        self.inner.native_input.lock().unwrap().is_some()
    }
    fn materialize_inline(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        devices: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let Event::DataEvent(event) = crate::python_runtime_codec::event_from_python(event)? else {
            return Err(PyValueError::new_err("materialization requires DATA"));
        };
        let devices = serde_json::from_value(crate::python_protocol::wire_value(py, devices)?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let event = self.inner.inbound_python(py, &event, &devices, None)?;
        crate::python_runtime_codec::event_carrier(py, Event::DataEvent(event))
    }
    fn materialize_async(&self,py:Python<'_>,event:&Bound<'_,PyAny>,devices:&Bound<'_,PyAny>,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        dispatcher:&omni_native_runtime::bindings::dispatch::NativeDispatchPort)->PyResult<Py<PyAny>> {
        let Event::DataEvent(event)=crate::python_runtime_codec::event_from_python(event)? else {
            return Err(PyValueError::new_err("materialization requires DATA"));
        };
        let devices=serde_json::from_value(crate::python_protocol::wire_value(py,devices)?)
            .map_err(|error|PyValueError::new_err(error.to_string()))?;
        let boundary=self.inner.clone();let sender=dispatcher.sender()?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {boundary.inbound_async(event,devices,inbound::PythonMode::Owner(sender),None).await},
            |event,py|crate::python_runtime_codec::event_carrier(py,Event::DataEvent(event)),inbound::InboundFailure::into_python,||Ok(()))
    }
    fn inbound_snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let leases = PyList::empty(py);
        {
            let entries = self.inner.media_leases.lock().unwrap();
            for (request, values) in entries.iter() {
                leases.append((
                    Py::new(
                        py,
                        PythonRequestKey {
                            request: request.clone(),
                        },
                    )?,
                    PyList::new(py, values.leases.lock().unwrap().iter()
                        .map(|value| value.snapshot(py)).collect::<PyResult<Vec<_>>>()?)?,
                ))?;
            }
        }
        let copies = self
            .inner
            .flights
            .lock()
            .unwrap()
            .iter()
            .map(|((request, key), flight)| {
                Ok((
                    Py::new(
                        py,
                        PythonRequestKey {
                            request: request.clone(),
                        },
                    )?,
                    key.clone(),
                    Py::new(
                        py,
                        PythonCopyFlight {
                            inner: Arc::downgrade(&self.inner),
                            key: (request.clone(), key.clone()),
                            flight: flight.clone(),
                        },
                    )?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((leases, copies).into_pyobject(py)?.into_any().unbind())
    }
    fn set_media_leases(&self, py: Python<'_>, request_key: &PythonRequestKey, leases: Vec<Py<PyAny>>) -> PyResult<()> {
        let leases = leases.into_iter().map(|lease| MediaLease::new(py, lease)).collect::<PyResult<Vec<_>>>()?;
        let old = {
            let _guard = self.inner.python_request_guard(&request_key.request)?;
            let mut entries = self.inner.media_leases.lock().unwrap();
            let batch = entries.entry(request_key.request.clone()).or_default();
            let old = std::mem::replace(&mut *batch.leases.lock().unwrap(), leases);
            old
        };
        drop(old);
        Ok(())
    }
    #[staticmethod]
    fn tensor_payload(py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let tensor = crate::python_allocation::data_flow_types_module(py)?
            .getattr("AllocationInfo")?;
        let result = PyDict::new(py);
        for pair in payload.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let values = pair.get_item(1)?;
            if let Ok(items) = values.downcast::<PyList>() {
                if !items.is_empty()
                    && items
                        .iter()
                        .all(|v| v.is_instance(&tensor).unwrap_or(false))
                {
                    result.set_item(pair.get_item(0)?, items)?;
                }
            }
        }
        Ok(result.into_any().unbind())
    }
    #[staticmethod]
    fn tensor_copy_may_allocate(py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<bool> {
        let fields = Self::tensor_payload(py, payload)?;
        for (_, values) in fields.bind(py).downcast::<PyDict>()?.iter() {
            for value in values.try_iter()? {
                let value = value?;
                if !value.getattr("source")?.is_none() || value.getattr("is_tensor")?.is_truthy()? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
    fn retain_media_lease(&self, py: Python<'_>, request_key: &PythonRequestKey, lease: Py<PyAny>) -> PyResult<()> {
        let lease = MediaLease::new(py, lease)?;
        self.inner.retain_media(&request_key.request, lease)
    }
    fn install_inbound(&self,engine:&crate::python_execution::PythonControlFlowEngine)->PyResult<()> {
        let boundary=self.inner.clone();let native=self.inner.clone();let dispatcher=engine.dispatcher.clone();
        engine.engine.set_async_inbound_materializer_with_export(Arc::new(move |event,plan,context| {
            let boundary=boundary.clone();let dispatcher=dispatcher.clone();
            Box::pin(async move {
                if !has_inbound_boundary(&event.payload)
                    && !event.framework_meta.contains_key("global_parameter_subscribers")
                    && !crate::protocol::events::has_early_kv_prefetch(&event)
                {
                    return Ok(event);
                }
                let original=context.clone();
                let mark=Arc::new(move || original.mark_resource_activity());
                let mode=dispatcher.lock().unwrap().clone().map(inbound::PythonMode::Owner)
                    .unwrap_or(inbound::PythonMode::Inline);
                let devices=plan.input_devices(&event.target_node,&event.group_id);
                let identity=inbound::InputIdentity::new(&event);
                boundary.inbound_async(event,devices,mode,Some(mark)).await.map_err(|cause| {
                    match inbound::unacquired_input_reason(&cause,&identity) {
                        Some(reason)=>context.reject_unacquired_input(&identity.request,&identity.delivery,&identity.target,reason),
                        None=>inbound::inbound_error(cause.into_python()),
                    }
                })
            })
        }),Arc::new(move ||native.native_inbound_snapshot())).map_err(|error|PyRuntimeError::new_err(error.to_string()))
    }
    fn install_outbound(
        &mut self,
        py: Python<'_>,
        transport: &Bound<'_, PyAny>,
        graph_id: String,
    ) -> PyResult<()> {
        use crate::python_public_transport::{PythonMemoryTransport, PythonPublicTransport};
        if let Ok(transport) =
            transport.extract::<PyRef<'_, crate::python_transport::PythonNativeTransport>>()
        {
            transport
                .network
                .set_payload_adapter(graph_id, self.inner.clone());
            return Ok(());
        }
        let shared = if let Ok(transport) = transport.extract::<PyRef<'_, PythonMemoryTransport>>()
        {
            let mut store = transport.payload_store.lock().unwrap();
            store
                .get_or_insert_with(|| self.inner.store.clone())
                .clone()
        } else if let Ok(transport) = transport.extract::<PyRef<'_, PythonPublicTransport>>() {
            let mut store = transport.payload_store.lock().unwrap();
            store
                .get_or_insert_with(|| self.inner.store.clone())
                .clone()
        } else {
            return Err(PyTypeError::new_err(
                "payload boundary requires a native control-flow transport",
            ));
        };
        if !Arc::ptr_eq(&shared, &self.inner.store) {
            if !self.inner.store.objects.lock().unwrap().is_empty() {
                return Err(PyRuntimeError::new_err(
                    "attach the transport before encoding request payloads",
                ));
            }
            let inner = PayloadInner {
                store: shared,
                identity: self.inner.identity,
                native_binding_state:Arc::new(Mutex::new(NativePayloadBindingState::default())),
                native_media:Mutex::new(self.inner.native_media.lock().unwrap().clone()),
                native_input: Mutex::new(self.inner.native_input.lock().unwrap().clone()),native_preload:Mutex::new(self.inner.native_preload.lock().unwrap().clone()),
                native_inline_only: AtomicBool::new(self.inner.native_inline_only.load(Ordering::Acquire)),
                memory: Mutex::new(
                    self.inner
                        .memory
                        .lock()
                        .unwrap()
                        .as_ref()
                        .map(|v| v.clone_ref(py)),
                ),
                media: Mutex::new(self.inner.media.lock().unwrap().clone()),
                timeline: Mutex::new(
                    self.inner
                        .timeline
                        .lock()
                        .unwrap()
                        .as_ref()
                        .map(|v| v.clone_ref(py)),
                ),
                media_leases: Mutex::new(HashMap::new()),
                flights: Mutex::new(HashMap::new()),
            };
            self.inner = Arc::new(inner);
        }
        // PublicTransport already dispatches prepare/encode through its SDK
        // adapter registry using this shared arena. Applying the production
        // wire adapter a second time would reject valid custom SDK adapters.
        Ok(())
    }
    #[pyo3(signature=(media=None))]
    fn configure_media(&self, py: Python<'_>, media: Option<Py<PyAny>>) -> PyResult<()> {
        let provider = match media {
            None => None,
            Some(media) => {
                let binding = media.bind(py).getattr("native_inbound_service")
                    .map_err(|_| PyTypeError::new_err("inbound media requires an explicit native_inbound_service; Python localization hooks are unsupported"))?
                    .call0()?;
                if binding.len()? != 2 { return Err(PyTypeError::new_err("native inbound media binding requires service and local object projection")); }
                let capsule = binding.get_item(0)?;
                let service = omni_native_runtime::bindings::service_abi::import_capsule(capsule.downcast()?)?;
                let project = binding.get_item(1)?.unbind();
                if !project.bind(py).is_callable() { return Err(PyTypeError::new_err("native inbound media object projection must be callable")); }
                let client = py.without_gil(|| omni_native_runtime::task::block_on(async move {
                    let client = omni_native_runtime::media_scope::Client::bind(service).await?;
                    client.require_import().await?;
                    Ok::<_, omni_native_runtime::media_scope::Failure>(client)
                })).map_err(|error| PyTypeError::new_err(error.to_string()))?;
                Some(Arc::new(MediaProvider { client, project: Arc::new(project) }))
            }
        };
        let previous = std::mem::replace(&mut *self.inner.media.lock().unwrap(), provider);
        drop(previous);
        Ok(())
    }
    fn release_inbound_media(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
    ) -> PyResult<()> {
        let request = request_key.request.clone();
        py.without_gil(|| self.inner.release_media(&request))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    fn release_inbound_media_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        dispatcher: &omni_native_runtime::bindings::dispatch::NativeDispatchPort,
        request_key: &PythonRequestKey) -> PyResult<Py<PyAny>> {
        let boundary = self.inner.clone();
        let request = request_key.request.clone();
        let sender = dispatcher.sender()?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py, event_loop, port,
            async move { boundary.release_media_async(&request, Some(sender)).await },
            |(), py| Ok(py.None()), |error| error, || Ok(()))
    }
    #[pyo3(signature=(recorder=None))]
    fn configure_timeline(&self, recorder: Option<Py<PyAny>>) {
        let previous = std::mem::replace(&mut *self.inner.timeline.lock().unwrap(), recorder);
        drop(previous);
    }
    fn configure_memory(&self, py:Python<'_>, memory: Py<PyAny>) -> PyResult<()> {
        // Standalone native tensor-input providers need not implement request
        // admission. A Role's request binding is validated separately. When a
        // provider declares a request service, its actual scope is mandatory.
        let scope=if memory.bind(py).hasattr("native_request_service")? {
            Some(crate::python_no_resources::request_scope_kind(py,memory.bind(py))?)
        } else {None};
        let service=if memory.bind(py).hasattr("native_input_service")? {
            let capsule=memory.bind(py).call_method0("native_input_service")?;
            if capsule.is_none() {None} else {Some(omni_flow_data_flow_v2::sdk::input::InputBridge::new(
                omni_native_runtime::bindings::service_abi::import_capsule(capsule.downcast()?)?))}
        } else {None};
        let preload=if memory.bind(py).hasattr("native_preload_service")? {
            let config=memory.bind(py).call_method0("native_preload_service")?;
            if config.is_none() {None} else {
                let capsule=config.get_item(0)?;
                let enable_preload=if config.len().unwrap_or(4)>=5 {config.get_item(4)?.extract()?} else {true};
                Some((omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new(
                    omni_native_runtime::bindings::service_abi::import_capsule(capsule.downcast()?)?),
                    config.get_item(1)?.extract()?,config.get_item(2)?.extract()?,config.get_item(3)?.extract()?,enable_preload))
            }
        } else {None};
        let inline_only=scope==Some(omni_flow_data_flow_v2::sdk::bridge::RequestScopeKind::NoPhysicalResourcesV1);
        if inline_only && (service.is_some() || preload.is_some()) {
            return Err(PyTypeError::new_err("resource-free native provider cannot bind input or preload services"));
        }
        let bindings=self.inner.native_binding_state.lock().unwrap();
        if bindings.native_borrows>0 || bindings.media_rebinding {return Err(PyRuntimeError::new_err("native input export freezes payload provider bindings"));}
        let old_input=std::mem::replace(&mut *self.inner.native_input.lock().unwrap(),service);
        let old_preload=std::mem::replace(&mut *self.inner.native_preload.lock().unwrap(),preload);
        self.inner.native_inline_only.store(inline_only,Ordering::Release);
        let previous = self.inner.memory.lock().unwrap().replace(memory);
        drop(bindings);drop((old_input,old_preload,previous));
        Ok(())
    }
    fn release(&self, request_key: &PythonRequestKey) -> PyResult<usize> {
        let request = request_key.request.clone();
        let removed = self.inner.python_request_guard(&request)?.remove(&request);
        let flights = {
            let mut flights = self.inner.flights.lock().unwrap();
            let keys = flights
                .keys()
                .filter(|(key, _)| key == &request)
                .cloned()
                .collect::<Vec<_>>();
            keys.into_iter()
                .filter_map(|key| flights.remove(&key))
                .collect::<Vec<_>>()
        };
        drop(flights);
        let values = removed.and_then(|entry| entry.values.upgrade());
        let removed = values.map(|values| std::mem::take(&mut *values.lock().unwrap()));
        Ok(removed.map_or(0, |values| {
            values
                .keys()
                .filter(|key| !key.starts_with("result-envelope:"))
                .count()
        }))
    }
    #[getter]
    fn retained_request_count(&self) -> usize {
        self.inner.store.objects.lock().unwrap().len()
    }
    #[getter]
    fn retained_result_event_count(&self) -> usize {
        self.inner
            .store
            .objects
            .lock()
            .unwrap()
            .values()
            .filter_map(|entry| entry.values.upgrade())
            .map(|values| {
                values
                    .lock()
                    .unwrap()
                    .keys()
                    .filter(|key| key.starts_with("result-envelope:"))
                    .count()
            })
            .sum()
    }
    // __len__ reports encoded payload objects. Immutable protocol DTOs have
    // their own genuine count and do not create additional payload handles.
    fn __len__(&self) -> usize {
        self.inner
            .store
            .objects
            .lock()
            .unwrap()
            .values()
            .filter_map(|entry| entry.values.upgrade())
            .map(|values| {
                values
                    .lock()
                    .unwrap()
                    .keys()
                    .filter(|key| !key.starts_with("result-envelope:"))
                    .count()
            })
            .sum()
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(crate::python_allocation::allocation_from_meta,module)?)?;
    module.add_class::<PythonResultEnvelopeCarrier>()?;
    module.add_class::<PythonEncodedFields>()?;
    module.add_class::<PythonEncodedGrouped>()?;
    module.add_class::<PythonPayloadBoundary>()?;
    module.add_class::<PythonPayloadLease>()?;
    module.add_class::<PythonInboundMediaLease>()?;
    Ok(())
}

impl crate::transport::network::PayloadAdapter for PayloadInner {
    fn outbound(&self, event: &Event, remote: bool) -> Result<Event> {
        PayloadInner::outbound(self, event, remote)
    }
}

/// A consumer keeps local object identity alive after native physical drain.
/// It does not participate in the MM drain barrier or require a user release.
#[pyclass(name = "PayloadLease", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonPayloadLease {
    inner: Arc<PayloadInner>,
    request: RequestKey,
    values: Arc<ObjectValues>,
    aborted: AtomicBool,
}
impl Drop for PythonPayloadLease {
    fn drop(&mut self) {
        let mut objects = self.inner.store.objects.lock().unwrap();
        let remove = if let Some(entry) = objects
            .get_mut(&self.request)
            .filter(|entry| entry.values.ptr_eq(&Arc::downgrade(&self.values)))
        {
            entry.consumers -= 1;
            entry.consumers == 0 && entry.native_scopes == 0
                && (entry.owned.is_none()
                    || (self.aborted.load(Ordering::Acquire) && entry.engine_owner.is_none()))
        } else {
            false
        };
        if remove {
            objects.remove(&self.request);
        }
    }
}
#[pymethods]
impl PythonPayloadLease {
    pub(crate) fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }
    fn retire_on_drain(
        &self,
        py: Python<'_>,
        handle: &crate::python_execution::PythonGraphCallHandle,
    ) {
        py.without_gil(|| self.bind_handle(&handle.handle));
    }
}
impl PythonPayloadLease {
    pub(crate) fn bind_handle(&self, handle: &crate::execution::GraphCallHandle) {
        if let Some(entry) = self
            .inner
            .store
            .objects
            .lock()
            .unwrap()
            .get_mut(&self.request)
            .filter(|entry| entry.values.ptr_eq(&Arc::downgrade(&self.values)))
        {
            // A remote SDK view can be created during origin startup. The
            // origin's consumer lease already pins these values across that
            // call, and its physical drain must own final arena retirement.
            if handle.context.is_origin() {
                entry.engine_owner = Some(self.inner.identity);
            } else {
                entry.engine_owner.get_or_insert(self.inner.identity);
            }
            if entry.owned.is_none() {
                entry.owned = Some(self.values.clone());
            }
        }
        let observer = Arc::new(DrainObserver {
            future: Mutex::new(Some(Box::pin(handle.context.wait_drained()))),
            inner: Arc::downgrade(&self.inner),
            request: self.request.clone(),
            polling: AtomicBool::new(false),
            notified: AtomicBool::new(false),
        });
        observer.poll();
    }
}
struct DrainObserver {
    future: Mutex<Option<std::pin::Pin<Box<crate::support::promise::Promise<Result<()>>>>>>,
    inner: Weak<PayloadInner>,
    request: RequestKey,
    polling: AtomicBool,
    notified: AtomicBool,
}
impl DrainObserver {
    fn poll(self: &Arc<Self>) {
        use std::{
            future::Future,
            task::{Context, Poll, Waker},
        };
        self.notified.store(true, Ordering::Release);
        if self.polling.swap(true, Ordering::AcqRel) {
            return;
        }
        loop {
            self.notified.store(false, Ordering::Release);
            let future = self.future.lock().unwrap().take();
            let Some(mut future) = future else {
                self.polling.store(false, Ordering::Release);
                return;
            };
            let waker = Waker::from(self.clone());
            match future.as_mut().poll(&mut Context::from_waker(&waker)) {
                Poll::Ready(result) => {
                    if matches!(result, Some(Ok(()))) {
                        if let Some(inner) = self.inner.upgrade() {
                            inner.retire(&self.request);
                        }
                    }
                    self.polling.store(false, Ordering::Release);
                    return;
                }
                Poll::Pending => *self.future.lock().unwrap() = Some(future),
            }
            self.polling.store(false, Ordering::Release);
            if !self.notified.load(Ordering::Acquire) || self.polling.swap(true, Ordering::AcqRel) {
                return;
            }
        }
    }
}
impl std::task::Wake for DrainObserver {
    fn wake(self: Arc<Self>) {
        self.poll();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.poll();
    }
}

#[cfg(test)]
mod native_scope_tests {
    use super::*;
    #[test]
    fn native_payload_scope_internal_rejection_keeps_only_original_input_flight() {
        let arena=PythonPayloadBoundary::new().inner;
        let request=RequestKey::new("native-payload","existing-flight").unwrap();
        let flight=Arc::new(Flight {value:Mutex::new(None),python_error:Mutex::new(None),
            cleanup:AtomicBool::new(true),ready:Condvar::new(),waiters:Mutex::new(vec![])});
        arena.flights.lock().unwrap().insert((request.clone(),"original".into()),flight.clone());
        assert!(arena.native_scope(&request).is_err());
        assert!(!arena.store.objects.lock().unwrap().contains_key(&request));
        assert!(Arc::ptr_eq(&arena.flights.lock().unwrap()[&(request,"original".into())],&flight));
    }
    #[test]
    fn native_payload_scope_reuses_store_and_removes_empty_preparation_on_failure() {
        let arena=PythonPayloadBoundary::new().inner;
        let request=RequestKey::new("native-payload","scope").unwrap();
        let guard=arena.native_scope(&request).unwrap();
        assert!(Arc::ptr_eq(&guard.store,&arena.store));
        assert!(arena.python_request_guard(&request).is_err());
        assert!(arena.release_native_media(&request).is_ok());
        let nested=arena.native_scope(&request).unwrap();
        drop(guard);
        assert!(arena.python_request_guard(&request).is_err());
        drop(nested);
        assert!(!arena.store.objects.lock().unwrap().contains_key(&request));
        assert!(arena.python_request_guard(&request).is_ok());
    }
}
