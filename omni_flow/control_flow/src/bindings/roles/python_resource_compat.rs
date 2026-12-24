//! Opaque Python Future/gate adapters over the actual native resource indices.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use super::{PythonRelease, PythonRequestResourceCoordinator};
use crate::protocol::RequestKey;
use crate::python_roles::PythonRequestKey;
use crate::roles::resources::{
    ReleaseFlight, ReleaseGate, RequestResourceCoordinator, ResourceJob, ResourceScheduler,
};
use crate::{Error, Result};
use pyo3::{
    exceptions::{PyKeyError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

fn error(error: Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
fn identity(flight: &Arc<ReleaseFlight>) -> usize {
    Arc::as_ptr(flight) as usize
}
struct BoundGate {
    manager: RequestResourceCoordinator,
    gate: Arc<ReleaseGate>,
    cache: Weak<Cache>,
}
struct GateState {
    bound: Option<BoundGate>,
    current: Option<(Arc<ReleaseFlight>, Py<PyAny>)>,
    unbound: Option<Py<PyAny>>,
}
#[pyclass(
    name = "RequestResourceReleaseGate",
    module = "omni_flow.control_flow._native"
)]
struct PythonCompatGate {
    request: RequestKey,
    state: Mutex<GateState>,
}
#[pymethods]
impl PythonCompatGate {
    #[new]
    fn new(request: &PythonRequestKey) -> Self {
        Self {
            request: request.request.clone(),
            state: Mutex::new(GateState {
                bound: None,
                current: None,
                unbound: None,
            }),
        }
    }
    #[getter]
    fn request(&self) -> PythonRequestKey {
        PythonRequestKey {
            request: self.request.clone(),
        }
    }
    fn __hash__(slf: PyRef<'_, Self>) -> isize {
        (slf.as_ptr() as usize >> 4) as isize
    }
    #[getter]
    fn current_flight(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let state = self.state.lock().unwrap();
        Ok(state
            .current
            .as_ref()
            .map(|(_, future)| future.clone_ref(py))
            .or_else(|| state.unbound.as_ref().map(|future| future.clone_ref(py))))
    }
    #[setter]
    fn set_current_flight(&self, py: Python<'_>, value: Option<Py<PyAny>>) -> PyResult<()> {
        let binding = {
            let state = self.state.lock().unwrap();
            state.bound.as_ref().map(|bound| {
                (
                    bound.manager.clone(),
                    bound.gate.clone(),
                    bound.cache.clone(),
                )
            })
        };
        if let Some((manager, gate, cache)) = binding {
            let value = value.ok_or_else(|| {
                PyValueError::new_err("a bound resource gate cannot discard its current flight")
            })?;
            let cache = cache
                .upgrade()
                .ok_or_else(|| PyRuntimeError::new_err("resource gate owner closed"))?;
            let flight = cache.observe(py, &value, &manager)?;
            manager
                .publish_flight(&gate, flight.clone())
                .map_err(error)?;
            let previous = self.state.lock().unwrap().current.replace((flight, value));
            drop(previous);
        } else {
            let previous = std::mem::replace(&mut self.state.lock().unwrap().unbound, value);
            drop(previous);
        }
        Ok(())
    }
}
struct CacheState {
    gates: HashMap<u64, Py<PythonCompatGate>>,
    flights: HashMap<usize, (Arc<ReleaseFlight>, Py<PyAny>)>,
    external: HashSet<usize>,
}
struct Cache {
    state: Mutex<CacheState>,
    backend: Arc<PythonRelease>,
}
impl Cache {
    fn new(backend: Arc<PythonRelease>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(CacheState {
                gates: HashMap::new(),
                flights: HashMap::new(),
                external: HashSet::new(),
            }),
            backend,
        })
    }
    fn bind(
        self: &Arc<Self>,
        py: Python<'_>,
        value: &Py<PythonCompatGate>,
        manager: &RequestResourceCoordinator,
    ) -> PyResult<Arc<ReleaseGate>> {
        // Native generation creation and publication share the gate lock.
        // Python callbacks are observed only after releasing this lock.
        let (gate, unbound) = {
            let reference = value.borrow(py);
            let mut state = reference.state.lock().unwrap();
            if let Some(bound) = &state.bound {
                manager.current_flight(&bound.gate).map_err(error)?;
                return Ok(bound.gate.clone());
            }
            let gate = manager.start_generation(reference.request.clone()).map_err(error)?;
            let unbound = state.unbound.take();
            state.bound = Some(BoundGate {
                manager: manager.clone(),
                gate: gate.clone(),
                cache: Arc::downgrade(self),
            });
            (gate, unbound)
        };
        self.state
            .lock()
            .unwrap()
            .gates
            .insert(gate.generation, value.clone_ref(py));
        if let Some(future) = unbound {
            let flight = self.observe(py, &future, manager)?;
            manager
                .publish_flight(&gate, flight.clone())
                .map_err(error)?;
            let previous = value
                .borrow(py)
                .state
                .lock()
                .unwrap()
                .current
                .replace((flight, future));
            drop(previous);
        }
        Ok(gate)
    }
    fn gate(
        self: &Arc<Self>,
        py: Python<'_>,
        gate: &Arc<ReleaseGate>,
        manager: &RequestResourceCoordinator,
    ) -> PyResult<Py<PythonCompatGate>> {
        if let Some(value) = self.state.lock().unwrap().gates.get(&gate.generation) {
            return Ok(value.clone_ref(py));
        }
        let value = Py::new(
            py,
            PythonCompatGate {
                request: gate.request.clone(),
                state: Mutex::new(GateState {
                    bound: Some(BoundGate {
                        manager: manager.clone(),
                        gate: gate.clone(),
                        cache: Arc::downgrade(self),
                    }),
                    current: None,
                    unbound: None,
                }),
            },
        )?;
        self.state
            .lock()
            .unwrap()
            .gates
            .insert(gate.generation, value.clone_ref(py));
        Ok(value)
    }
    fn future(
        self: &Arc<Self>,
        py: Python<'_>,
        flight: &Arc<ReleaseFlight>,
        manager: &RequestResourceCoordinator,
    ) -> PyResult<Py<PyAny>> {
        let key = identity(flight);
        if let Some((_, value)) = self.state.lock().unwrap().flights.get(&key) {
            return Ok(value.clone_ref(py));
        }
        let value = omni_native_runtime::bindings::future::new_future(py)?;
        self.state
            .lock()
            .unwrap()
            .flights
            .insert(key, (flight.clone(), value.clone_ref(py)));
        // A manually completed deferred publication may settle its native
        // barrier. Once scheduled, physical ownership belongs to the worker.
        let sink = Py::new(
            py,
            FutureSink {
                flight: flight.clone(),
                only_deferred: true,
            },
        )?;
        value.call_method1(py, "add_done_callback", (sink,))?;
        let completed = value.clone_ref(py);
        let weak = Arc::downgrade(self);
        let owner = manager.clone();
        let backend = self.backend.clone();
        flight.subscribe(Box::new(move |result| {
            omni_native_runtime::bindings::python::with_python(|py| {
                if !completed
                    .call_method0(py, "done")
                    .and_then(|value| value.extract::<bool>(py))
                    .unwrap_or(true)
                {
                    match result {
                        Ok(()) => {
                            let _ = completed.call_method1(py, "set_result", (py.None(),));
                        }
                        Err(failure) => {
                            let _ = completed.call_method1(
                                py,
                                "set_exception",
                                (backend.exception(py, failure).into_value(py),),
                            );
                        }
                    }
                }
                if let Some(cache) = weak.upgrade() {
                    cache.prune(py, &owner);
                }
            });
        }));
        Ok(value)
    }
    fn observe(
        self: &Arc<Self>,
        py: Python<'_>,
        value: &Py<PyAny>,
        manager: &RequestResourceCoordinator,
    ) -> PyResult<Arc<ReleaseFlight>> {
        let found = {
            let state = self.state.lock().unwrap();
            state
                .flights
                .values()
                .find(|(_, future)| future.bind(py).is(value.bind(py)))
                .map(|(flight, _)| flight.clone())
        };
        if let Some(flight) = found {
            return Ok(flight);
        }
        let flight = ReleaseFlight::new();
        let key = identity(&flight);
        {
            let mut state = self.state.lock().unwrap();
            state
                .flights
                .insert(key, (flight.clone(), value.clone_ref(py)));
            state.external.insert(key);
        }
        value.call_method1(
            py,
            "add_done_callback",
            (Py::new(
                py,
                FutureSink {
                    flight: flight.clone(),
                    only_deferred: false,
                },
            )?,),
        )?;
        let _ = manager;
        Ok(flight)
    }
    fn prune(&self, py: Python<'_>, manager: &RequestResourceCoordinator) {
        let gates = manager.gate_snapshot();
        let generations = gates
            .iter()
            .map(|gate| gate.generation)
            .collect::<HashSet<_>>();
        self.backend.retain_generations(&generations);
        let mut flights = HashSet::new();
        for gate in gates {
            for flight in [
                manager.current_flight(&gate).ok().flatten(),
                manager.terminal_flight(&gate).ok().flatten(),
            ]
            .into_iter()
            .flatten()
            {
                flights.insert(identity(&flight));
            }
        }
        for (_, flight) in manager.physical_snapshot() {
            flights.insert(identity(&flight));
        }
        let removed = {
            let mut state = self.state.lock().unwrap();
            let expired_gates = state
                .gates
                .keys()
                .filter(|key| !generations.contains(key))
                .copied()
                .collect::<Vec<_>>();
            let expired_flights = state
                .flights
                .keys()
                .filter(|key| !flights.contains(key))
                .copied()
                .collect::<Vec<_>>();
            let mut removed = vec![];
            for key in expired_gates {
                if let Some(value) = state.gates.remove(&key) {
                    removed.push(value.into_any());
                }
            }
            for key in expired_flights {
                if let Some((_, value)) = state.flights.remove(&key) {
                    removed.push(value);
                }
            }
            state.external.retain(|key| flights.contains(key));
            removed
        };
        let _ = py;
        drop(removed);
    }
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct FutureSink {
    flight: Arc<ReleaseFlight>,
    only_deferred: bool,
}
#[pymethods]
impl FutureSink {
    fn __call__(&self, py: Python<'_>, future: &Bound<'_, PyAny>) {
        if self.only_deferred && self.flight.is_scheduled() {
            return;
        }
        let result = future
            .call_method0("result")
            .map(|_| ())
            .map_err(|error| Error::Runtime(error.to_string()));
        py.without_gil(|| self.flight.complete(result));
    }
}
#[pyclass(
    name = "ResourceCompatibility",
    module = "omni_flow.control_flow._native"
)]
struct PythonResourceCompatibility {
    manager: RequestResourceCoordinator,
    cache: Arc<Cache>,
    executor: Mutex<Option<Py<PyAny>>>,
}
struct PythonScheduler {
    executor: Py<PyAny>,
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct PythonResourceJob {
    job: Mutex<Option<ResourceJob>>,
}
#[pymethods]
impl PythonResourceJob {
    fn __call__(&self, py: Python<'_>) {
        let job = self.job.lock().unwrap().take();
        if let Some(job) = job {
            py.without_gil(job);
        }
    }
}
impl ResourceScheduler for PythonScheduler {
    fn submit(&self, job: ResourceJob) -> Result<()> {
        omni_native_runtime::bindings::python::with_python(|py| {
            let job = Py::new(
                py,
                PythonResourceJob {
                    job: Mutex::new(Some(job)),
                },
            )
            .map_err(|failure| Error::Runtime(failure.to_string()))?;
            self.executor
                .call_method1(py, "submit", (job,))
                .map(|_| ())
                .map_err(|failure| {
                    Error::Runtime(format!(
                        "failed to schedule request resource release: {failure}"
                    ))
                })
        })
    }
}
#[pymethods]
impl PythonResourceCompatibility {
    #[new]
    fn new(coordinator: &PythonRequestResourceCoordinator) -> Self {
        Self {
            manager: coordinator.manager.clone(),
            cache: Cache::new(coordinator.backend.clone()),
            executor: Mutex::new(None),
        }
    }
    #[getter]
    fn executor(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.executor
            .lock()
            .unwrap()
            .as_ref()
            .map(|value| value.clone_ref(py))
    }
    #[setter]
    fn set_executor(&self, py: Python<'_>, executor: Option<Py<PyAny>>) {
        self.manager.set_scheduler(executor.as_ref().map(|value| {
            Arc::new(PythonScheduler {
                executor: value.clone_ref(py),
            }) as Arc<dyn ResourceScheduler>
        }));
        let old = std::mem::replace(&mut *self.executor.lock().unwrap(), executor);
        drop(old);
    }
    fn claim(
        &self,
        py: Python<'_>,
        gate: Py<PythonCompatGate>,
        new_idle_epoch: bool,
    ) -> PyResult<(Py<PyAny>, bool)> {
        let bound = self.cache.bind(py, &gate, &self.manager)?;
        let (flight, owner) = self
            .manager
            .claim_release(&bound, new_idle_epoch)
            .map_err(error)?;
        let future = self.cache.future(py, &flight, &self.manager)?;
        let previous = gate
            .borrow(py)
            .state
            .lock()
            .unwrap()
            .current
            .replace((flight, future.clone_ref(py)));
        drop(previous);
        Ok((future, owner))
    }
    fn schedule(
        &self,
        py: Python<'_>,
        gate: Py<PythonCompatGate>,
        future: Py<PyAny>,
    ) -> PyResult<()> {
        let bound = self.cache.bind(py, &gate, &self.manager)?;
        let flight = self.cache.observe(py, &future, &self.manager)?;
        py.without_gil(|| self.manager.schedule_release(&bound, &flight))
            .map_err(error)
    }
    fn terminal(&self, py: Python<'_>, gate: Py<PythonCompatGate>) -> PyResult<Py<PyAny>> {
        let bound = self.cache.bind(py, &gate, &self.manager)?;
        let flight = py
            .without_gil(|| self.manager.terminal_release(&bound))
            .map_err(error)?;
        self.cache.future(py, &flight, &self.manager)
    }
    fn remove(
        &self,
        py: Python<'_>,
        gate: Py<PythonCompatGate>,
        future: Py<PyAny>,
    ) -> PyResult<()> {
        let bound = self.cache.bind(py, &gate, &self.manager)?;
        let flight = self.cache.observe(py, &future, &self.manager)?;
        self.manager
            .remove_session_flight(&bound, &flight)
            .map_err(error)?;
        self.cache.prune(py, &self.manager);
        Ok(())
    }
    #[pyo3(signature=(kind,session=None))]
    fn snapshot(&self, py: Python<'_>, kind: &str, session: Option<&str>) -> PyResult<Py<PyDict>> {
        let result = PyDict::new(py);
        match kind {
            "sessions" => {
                for (name, flights) in self.manager.session_snapshot(session) {
                    let values = PyDict::new(py);
                    for (gate, flight) in flights {
                        values.set_item(
                            self.cache.gate(py, &gate, &self.manager)?,
                            self.cache.future(py, &flight, &self.manager)?,
                        )?;
                    }
                    result.set_item(name, values)?;
                }
            }
            "terminal" => {
                for gate in self.manager.gate_snapshot() {
                    if let Some(flight) = self.manager.terminal_flight(&gate).map_err(error)? {
                        let visible = flight.result().is_none()
                            || self
                                .cache
                                .state
                                .lock()
                                .unwrap()
                                .external
                                .contains(&identity(&flight));
                        if visible {
                            result.set_item(
                                self.cache.gate(py, &gate, &self.manager)?,
                                self.cache.future(py, &flight, &self.manager)?,
                            )?;
                        }
                    }
                }
            }
            "physical" => {
                for (request, flight) in self.manager.physical_snapshot() {
                    result.set_item(
                        PythonRequestKey { request },
                        self.cache.future(py, &flight, &self.manager)?,
                    )?;
                }
            }
            "holds" => {
                for (request, count) in self.manager.holds_snapshot() {
                    result.set_item(PythonRequestKey { request }, count)?;
                }
            }
            "quarantine" => {
                for (request, reason) in self.manager.quarantine_snapshot() {
                    result.set_item(PythonRequestKey { request }, reason)?;
                }
            }
            _ => return Err(PyValueError::new_err("unknown resource index")),
        }
        Ok(result.unbind())
    }
    #[pyo3(signature=(kind,key,value=None))]
    fn edit(
        &self,
        py: Python<'_>,
        kind: &str,
        key: &Bound<'_, PyAny>,
        value: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        match kind {
            "sessions" => {
                let session: String = key.extract()?;
                let mut flights = vec![];
                if let Some(value) = value {
                    for (gate, future) in value.bind(py).downcast::<PyDict>()?.iter() {
                        let gate: Py<PythonCompatGate> = gate.extract()?;
                        let bound = self.cache.bind(py, &gate, &self.manager)?;
                        let future = future.unbind();
                        let flight = self.cache.observe(py, &future, &self.manager)?;
                        let previous = gate
                            .borrow(py)
                            .state
                            .lock()
                            .unwrap()
                            .current
                            .replace((flight.clone(), future));
                        drop(previous);
                        flights.push((bound, flight));
                    }
                }
                self.manager
                    .set_session_flights(session, flights)
                    .map_err(error)?;
            }
            "terminal" => {
                let gate: Py<PythonCompatGate> = key.extract()?;
                let bound = self.cache.bind(py, &gate, &self.manager)?;
                let flight = value
                    .as_ref()
                    .map(|value| self.cache.observe(py, value, &self.manager))
                    .transpose()?;
                self.manager.edit_terminal(&bound, flight).map_err(error)?;
            }
            "physical" => {
                let request = key.extract::<PyRef<PythonRequestKey>>()?.request.clone();
                let flight = value
                    .as_ref()
                    .map(|value| self.cache.observe(py, value, &self.manager))
                    .transpose()?;
                self.manager.edit_physical(request, flight);
            }
            "holds" => self.manager.edit_hold_count(
                key.extract::<PyRef<PythonRequestKey>>()?.request.clone(),
                value.map(|value| value.extract::<usize>(py)).transpose()?,
            ),
            "quarantine" => self.manager.edit_quarantine(
                key.extract::<PyRef<PythonRequestKey>>()?.request.clone(),
                value.map(|value| value.extract::<String>(py)).transpose()?,
            ),
            _ => return Err(PyKeyError::new_err(kind.to_owned())),
        }
        self.cache.prune(py, &self.manager);
        Ok(())
    }
    #[pyo3(signature=(session,gate,value=None))]
    fn edit_session(
        &self,
        py: Python<'_>,
        session: &str,
        gate: Py<PythonCompatGate>,
        value: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let bound = self.cache.bind(py, &gate, &self.manager)?;
        let flight = value
            .as_ref()
            .map(|value| self.cache.observe(py, value, &self.manager))
            .transpose()?;
        self.manager
            .edit_session_flight(session, &bound, flight.clone())
            .map_err(error)?;
        if let Some(flight) = flight {
            let previous = gate
                .borrow(py)
                .state
                .lock()
                .unwrap()
                .current
                .replace((flight, value.unwrap()));
            drop(previous);
        }
        self.cache.prune(py, &self.manager);
        Ok(())
    }
}
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonCompatGate>()?;
    module.add_class::<PythonResourceCompatibility>()?;
    Ok(())
}
