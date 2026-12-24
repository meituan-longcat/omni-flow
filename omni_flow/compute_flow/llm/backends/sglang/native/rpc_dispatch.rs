//! Native management dispatch on the original RPC owner/FIFO/ProcessGroup.
//! Declarations are immutable startup protocol metadata. Only Entry retains
//! admissions and original receipts; this module owns no resource queue.
use super::*;
#[path="rpc_static_binding.rs"]
mod static_binding;
use crate::{
    external_release::{NativeExternalReleaseEndpoint, PreparedRelease},
    retained_forward::external_endpoint::{NativeExternalWorkerEndpoint, PreparedExternalOperation},
    session_management::{NativeSessionManagementEndpoint, PreparedSession},
    worker_shutdown::NativeWorkerShutdownEndpoint,
};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) enum RetainedCompletion {
    Python(Py<NativeEndpointCompletion>),
    Native(Arc<NativeEndpointCompletion>),
    Business(Arc<super::business::BusinessCompletion>),
}
impl RetainedCompletion {
    pub(super) fn clone_ref(&self, py: Python<'_>) -> Self {
        match self {
            Self::Python(value) => Self::Python(value.clone_ref(py)),
            Self::Native(value) => Self::Native(value.clone()),
            Self::Business(value) => Self::Business(value.clone()),
        }
    }
    pub(super) fn ready(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<Arc<crate::endpoint_completion::Outcome>>> {
        match self {
            Self::Native(value) => py.without_gil(|| value.ready()),
            Self::Python(value) => py.without_gil(|| value.get().ready()),
            Self::Business(_) => Err(NativeRpcUnconfirmed::new_err("business receipt requires its original business outcome ABI")),
        }
    }
}
#[derive(Clone, Copy)]
enum Kind {
    Session,
    Shutdown,
    External,
    ExternalWorker,
}
pub(super) struct BoundEndpoint {
    actual: Py<PyAny>,
    operation: String,
    kind: Kind,
}
enum Prepared {
    Session(PreparedSession),
    Shutdown,
    External(PreparedRelease),
    ExternalWorker(PreparedExternalOperation),
}
enum ValidationFailure {
    Settled(PyErr),
    Unknown(PyErr),
}
impl ValidationFailure {
    fn python(py: Python<'_>, error: PyErr) -> Self {
        // These cores return ValueError only for their pure schema checks.
        // PID/owner/Quarantined/runtime errors never become settled strings.
        if error.is_instance_of::<PyValueError>(py) {
            Self::Settled(error)
        } else {
            Self::Unknown(error)
        }
    }
}
fn pure_native_validation_failure(
    error: omni_flow_data_flow_v2::DataFlowError,
) -> ValidationFailure {
    // Both exact helpers only parse/select and construct UNPOLLED original
    // Futures. Invalid/serde Protocol at THIS stage are pre-IO; their name
    // does not authorize completion at any accepted IO stage.
    let settled = matches!(
        error,
        omni_flow_data_flow_v2::DataFlowError::Invalid(_)
            | omni_flow_data_flow_v2::DataFlowError::Protocol(_)
    );
    let error = crate::client::error(error);
    if settled {
        ValidationFailure::Settled(error)
    } else {
        ValidationFailure::Unknown(error)
    }
}
/// Only the external worker's exact *read-only* preflight can classify Busy
/// as a settled refusal: this invocation has not reserved/claimed/imported or
/// exported anything. The existing holder remains untouched. Never call this
/// classifier on invoke/receipt failures, whose physical outcome is separate.
fn pure_external_worker_validation_failure(
    error: omni_flow_data_flow_v2::DataFlowError,
) -> ValidationFailure {
    if matches!(error, omni_flow_data_flow_v2::DataFlowError::Busy(_)) {
        ValidationFailure::Settled(crate::client::error(error))
    } else {
        pure_native_validation_failure(error)
    }
}
impl BoundEndpoint {
    fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            actual: self.actual.clone_ref(py),
            operation: self.operation.clone(),
            kind: self.kind,
        }
    }
    fn capture(
        py: Python<'_>,
        actual: Bound<'_, PyAny>,
        operation: &str,
        scope: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (kind, contract, actual_scope) = if let Ok(value) =
            actual.extract::<PyRef<'_, NativeSessionManagementEndpoint>>()
        {
            (
                Kind::Session,
                value.operation_contract(),
                value.stage_scope_owned(py),
            )
        } else if let Ok(value) = actual.extract::<PyRef<'_, NativeWorkerShutdownEndpoint>>() {
            (
                Kind::Shutdown,
                value.operation_contract(),
                value.stage_scope_owned(py),
            )
        } else if let Ok(value) = actual.extract::<PyRef<'_, NativeExternalReleaseEndpoint>>() {
            (
                Kind::External,
                value.operation_contract(),
                value.stage_scope_owned(py),
            )
        } else if let Ok(value) = actual.extract::<PyRef<'_, NativeExternalWorkerEndpoint>>() {
            (
                Kind::ExternalWorker,
                value.operation_contract(),
                value.stage_scope_owned(py),
            )
        } else {
            return Err(PyValueError::new_err("declared native RPC binding was missing or replaced by a non-native implementation"));
        };
        if contract != operation || !actual_scope.bind(py).is(scope) {
            return Err(PyValueError::new_err(
                "native RPC operation or original execution scope differs from its declaration",
            ));
        }
        Ok(Self {
            actual: actual.unbind(),
            operation: operation.into(),
            kind,
        })
    }
    fn validate(
        &self,
        py: Python<'_>,
        value: &serde_json::Value,
    ) -> Result<Prepared, ValidationFailure> {
        match self.kind {
            Kind::Session => {
                let endpoint = self
                    .actual
                    .bind(py)
                    .extract::<PyRef<'_, NativeSessionManagementEndpoint>>()
                    .map_err(ValidationFailure::Unknown)?;
                endpoint
                    .validate_native(value)
                    .map(Prepared::Session)
                    .map_err(pure_native_validation_failure)
            }
            Kind::Shutdown => self
                .actual
                .bind(py)
                .extract::<PyRef<'_, NativeWorkerShutdownEndpoint>>()
                .and_then(|endpoint| endpoint.validate_native(value))
                .map(|()| Prepared::Shutdown)
                .map_err(|error| ValidationFailure::python(py, error)),
            Kind::External => {
                let endpoint = self
                    .actual
                    .bind(py)
                    .extract::<PyRef<'_, NativeExternalReleaseEndpoint>>()
                    .map_err(ValidationFailure::Unknown)?;
                endpoint
                    .validate_native(value)
                    .map(Prepared::External)
                    .map_err(pure_native_validation_failure)
            }
            Kind::ExternalWorker => {
                let endpoint = self.actual.bind(py)
                    .extract::<PyRef<'_, NativeExternalWorkerEndpoint>>()
                    .map_err(ValidationFailure::Unknown)?;
                endpoint.validate_native(value)
                    .map(Prepared::ExternalWorker)
                    .map_err(pure_external_worker_validation_failure)
            }
        }
    }
    fn invoke(&self, py: Python<'_>, prepared: Prepared) -> PyResult<NativeEndpointCompletion> {
        match prepared {
            Prepared::Session(value) => self
                .actual
                .bind(py)
                .extract::<PyRef<'_, NativeSessionManagementEndpoint>>()?
                .invoke_native(py, value),
            Prepared::Shutdown => self
                .actual
                .bind(py)
                .extract::<PyRef<'_, NativeWorkerShutdownEndpoint>>()?
                .invoke_native(py, ()),
            Prepared::External(value) => self
                .actual
                .bind(py)
                .extract::<PyRef<'_, NativeExternalReleaseEndpoint>>()?
                .invoke_native(value),
            Prepared::ExternalWorker(value) => self.actual.bind(py)
                .extract::<PyRef<'_, NativeExternalWorkerEndpoint>>()?
                .invoke_native(py, value),
        }
    }
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    method: String,
    rid: Option<String>,
    http_worker_ipc: Option<String>,
    correlation: Option<Vec<u8>>,
    stage_local: bool,
}
impl Header {
    fn capture(request: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(native) =
            request.extract::<PyRef<'_, crate::scheduler_transport::NativeRpcRequest>>()
        {
            let value = &native.value;
            return Ok(Self {
                method: value.method.clone(),
                rid: value.rid.clone(),
                http_worker_ipc: value.http_worker_ipc.clone(),
                correlation: value.correlation.clone(),
                stage_local: value.stage_local,
            });
        }
        Ok(Self {
            method: request.getattr("method")?.extract()?,
            rid: request.getattr("rid")?.extract()?,
            http_worker_ipc: request.getattr("http_worker_ipc")?.extract()?,
            correlation: request.getattr("rpc_correlation")?.extract()?,
            stage_local: request.getattr("rpc_stage_local")?.extract()?,
        })
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KindFrame {
    version: u32,
    header: Option<Header>,
    operation: Option<String>,
    shutdown: bool,
    undeclared_native: bool,
    error: Option<String>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DispatchIdentity {
    request: Identity,
    rid: Option<String>,
    http_worker_ipc: Option<String>,
}
impl DispatchIdentity {
    fn capture(request: &Bound<'_, PyAny>, order: u64) -> PyResult<Self> {
        if let Ok(native) =
            request.extract::<PyRef<'_, crate::scheduler_transport::NativeRpcRequest>>()
        {
            let value = &native.value;
            let identity = Self {
                request: Identity {
                    order,
                    method: value.method.clone(),
                    correlation: value.correlation.clone(),
                    parameters: value
                        .parameters
                        .clone()
                        .map(serde_json::Value::Object)
                        .unwrap_or(serde_json::Value::Null),
                    stage_local: value.stage_local,
                },
                rid: value.rid.clone(),
                http_worker_ipc: value.http_worker_ipc.clone(),
            };
            identity.validate()?;
            return Ok(identity);
        }
        let parameters = crate::value::capture(&request.getattr("parameters")?)?;
        if !parameters.is_null() && !parameters.is_object() {
            return Err(PyValueError::new_err(
                "native RPC parameters require an object",
            ));
        }
        let identity = Self {
            request: Identity {
                order,
                method: request.getattr("method")?.extract()?,
                correlation: request.getattr("rpc_correlation")?.extract()?,
                parameters,
                stage_local: request.getattr("rpc_stage_local")?.extract()?,
            },
            rid: request.getattr("rid")?.extract()?,
            http_worker_ipc: request.getattr("http_worker_ipc")?.extract()?,
        };
        identity.validate()?;
        Ok(identity)
    }
    fn validate(&self) -> PyResult<()> {
        let identity = self;
        if identity.request.method.is_empty()
            || identity
                .request
                .correlation
                .as_ref()
                .is_some_and(|value| value.len() != 8)
            || (identity.request.stage_local && identity.request.correlation.is_none())
        {
            return Err(PyValueError::new_err(
                "native RPC request identity or correlated execution scope is invalid",
            ));
        }
        Ok(())
    }
    fn route(&self) -> omni_flow_llm_engine::control_transport::Request {
        omni_flow_llm_engine::control_transport::Request {
            rid: self.rid.clone(),
            http_worker_ipc: self.http_worker_ipc.clone(),
            method: self.request.method.clone(),
            parameters: self.request.parameters.as_object().cloned(),
            correlation: self.request.correlation.clone(),
            stage_local: self.request.stage_local,
        }
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Preflight {
    version: u32,
    identity: Option<DispatchIdentity>,
    operation: Option<String>,
    error: Option<String>,
    unknown: Option<String>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StartupFrame {
    version: u32,
    scope: String,
    declarations: BTreeMap<String, String>,
    errors: Vec<String>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AcceptedFrame {
    order: u64,
    failure: Option<String>,
}
fn check_preflight(
    local: &Preflight,
    peers: &[Preflight],
    members: usize,
) -> Result<Vec<String>, String> {
    if peers.len() != members
        || peers.iter().any(|peer| {
            peer.version != 1
                || peer.identity != local.identity
                || peer.operation != local.operation
        })
    {
        return Err(
            "native RPC binding, complete request identity or ordered cohort differs".into(),
        );
    }
    let unknown = peers
        .iter()
        .filter_map(|peer| peer.unknown.as_deref())
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        return Err(format!(
            "native RPC preflight owner unconfirmed: {}",
            unknown.join("; ")
        ));
    }
    if local.identity.is_none() {
        return Err("native RPC request identity was not captured on the original cohort".into());
    }
    Ok(peers.iter().filter_map(|peer| peer.error.clone()).collect())
}

impl NativeRpcCompletions {
    /// Shutdown alone may exclude its exact synchronous dispatch-stack Entry.
    /// Ordinary pending() includes it. Thread identity and unique Invoking
    /// checks prevent another callback from borrowing this exception.
    pub(crate) fn pending_outside_dispatch_owned(&self) -> PyResult<bool> {
        self.check()?;
        let state = self.state.lock().unwrap();
        let invoking = state.entries.iter().filter(|entry| entry.invoking).count();
        if invoking > 1 {
            return Err(NativeRpcUnconfirmed::new_err(
                "RPC dispatch stack is reentrant",
            ));
        }
        Ok(state.entries.iter().any(|entry| !entry.invoking))
    }
    fn retain_dispatch_entry(
        &self,
        request: Py<PyAny>,
        identity: &DispatchIdentity,
        completion: Option<RetainedCompletion>,
        invoking: bool,
    ) -> PyResult<()> {
        let mut state = self.state.lock().unwrap();
        if state.closed
            || state
                .entries
                .iter()
                .any(|entry| entry.invoking || entry.identity.order == identity.request.order)
        {
            return Err(NativeRpcUnconfirmed::new_err(
                "native RPC dispatch admission is closed, duplicate or reentrant",
            ));
        }
        state.entries.push(Entry {
            identity: identity.request.clone(),
            request,
            completion,
            business_task: None,
            invoking,
            delivering: false,
            transport_accepted: false,
            route: identity.route(),
            delivery: None,
            delivery_failure: None,
            delivery_notify: None,
        });
        Ok(())
    }
}

impl NativeRpcCompletions {
    /// Diagnostic only: original FIFO entries/retained receipts, observable
    /// after poison. Counts are NEVER completion, ACK or release permission.
    pub(super) fn retained_admission_counts_owned(&self) -> PyResult<(usize, usize)> {
        if self.pid != std::process::id() || self.thread != std::thread::current().id() {
            return Err(PyRuntimeError::new_err(
                "RPC diagnostics belong to the original scheduler thread/process",
            ));
        }
        let state = self.state.lock().unwrap();
        Ok((
            state.entries.len(),
            state
                .entries
                .iter()
                .filter(|entry| entry.completion.is_some())
                .count(),
        ))
    }

    pub(super) fn declare_native_endpoint_owned(&self, name: String, operation: String) -> PyResult<()> {
        self.check()?;
        let mut state = self.state.lock().unwrap();
        if name.is_empty()
            || operation.is_empty()
            || state.closed
            || state.native_bindings.is_some()
            || !state.entries.is_empty()
        {
            return Err(PyValueError::new_err(
                "native RPC declarations require open startup before endpoint admission",
            ));
        }
        if state.declarations.contains_key(&name) {
            return Err(PyValueError::new_err(
                "native RPC endpoint was declared twice",
            ));
        }
        state.declarations.insert(name, operation);
        Ok(())
    }
    pub(super) fn bind_native_endpoints_owned(
        &self,
        py: Python<'_>,
        scheduler: &Bound<'_, PyAny>,
        stage_scope: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.check()?;
        let expected_scope = py
            .import("sglang.srt.integration.rpc")?
            .getattr("RpcExecutionScope")?
            .getattr("STAGE_LOCAL")?;
        let scope_valid = stage_scope.is(&expected_scope);
        let declarations = {
            let state = self.state.lock().unwrap();
            if state.closed || state.native_bindings.is_some() || !state.entries.is_empty() {
                return Err(PyValueError::new_err(
                    "native RPC bindings must freeze once before admission",
                ));
            }
            state.declarations.clone()
        };
        let mut bindings = BTreeMap::new();
        let mut errors = Vec::new();
        if !scope_valid {
            errors.push("native RPC binding requires the original stage-local scope enum".into());
        }
        for (name, operation) in &declarations {
            let actual = static_binding::declared(py, scheduler, name.as_str())
                .and_then(|actual| BoundEndpoint::capture(py, actual, operation, stage_scope));
            match actual {
                Ok(actual) => {
                    bindings.insert(name.clone(), actual);
                }
                Err(error) => errors.push(format!("{name}: {error}")),
            }
        }
        let frame = StartupFrame {
            version: 1,
            scope: "stage_local".into(),
            declarations,
            errors,
        };
        let peers = self.exchange(
            py,
            "rpc.dispatch.startup-bindings",
            serde_json::to_value(&frame).map_err(|e| self.poison(e.to_string()))?,
        )?;
        let peers = peers
            .into_iter()
            .map(serde_json::from_value::<StartupFrame>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| self.poison(e.to_string()))?;
        if peers.is_empty()
            || peers.len() != self.members
            || peers.iter().any(|peer| {
                peer.version != 1
                    || peer.scope != "stage_local"
                    || peer.declarations != frame.declarations
            })
        {
            return Err(
                self.poison("native RPC startup endpoint declarations differ between ranks".into())
            );
        }
        let errors = peers
            .iter()
            .flat_map(|peer| peer.errors.iter())
            .map(String::as_str)
            .collect::<Vec<_>>();
        if !errors.is_empty() {
            return Err(self.poison(format!(
                "native RPC actual startup bindings rejected: {}",
                errors.join("; ")
            )));
        }
        let mut state = self.state.lock().unwrap();
        if state.native_bindings.is_some() || state.closed || !state.entries.is_empty() {
            return Err(NativeRpcUnconfirmed::new_err(
                "native RPC owner changed during startup agreement",
            ));
        }
        state.native_bindings = Some(bindings);
        Ok(())
    }
    /// Return true only if the original owner handled a declared native call.
    /// Every rank traverses the same preflight, including a locally missing
    /// binding. Undeclared business callbacks may use their separate ABI only
    /// after all ranks agree that this is not a typed resource endpoint.
    pub(super) fn dispatch_native_owned(
        &self,
        py: Python<'_>,
        scheduler: &Bound<'_, PyAny>,
        request: Py<PyAny>,
    ) -> PyResult<bool> {
        self.check()?;
        // An undeclared numerical/business ABI may carry non-JSON tensor
        // parameters (ordinary SG/pickle callers). Agree KIND first without
        // projecting such parameters into framework metadata. Only a declared
        // native resource call enters the full owned parameter preflight.
        let header = Header::capture(request.bind(py));
        let (operation, boundings) = {
            let state = self.state.lock().unwrap();
            if state.closed || state.entries.iter().any(|entry| entry.invoking) {
                return Err(NativeRpcUnconfirmed::new_err(
                    "native RPC dispatch is closed or reentrant",
                ));
            }
            let bindings = state.native_bindings.as_ref().ok_or_else(|| {
                PyRuntimeError::new_err("native RPC startup bindings were not frozen")
            })?;
            let operation = header
                .as_ref()
                .ok()
                .and_then(|value| state.declarations.get(&value.method))
                .cloned();
            (
                operation,
                bindings
                    .values()
                    .map(|value| value.clone_ref(py))
                    .collect::<Vec<_>>(),
            )
        };
        // No Python attribute/descriptor access or endpoint invocation while
        // holding the original FIFO mutex.
        let shutdown = boundings
            .iter()
            .filter(|value| matches!(value.kind, Kind::Shutdown))
            .any(|value| {
                value
                    .actual
                    .bind(py)
                    .extract::<PyRef<'_, NativeWorkerShutdownEndpoint>>()
                    .is_ok_and(|endpoint| endpoint.started_owned())
            });
        let undeclared = if operation.is_none() {
            match header.as_ref() {
                Ok(value) => static_binding::inspect(py, scheduler, &value.method).and_then(|actual| match actual {
                    static_binding::Attribute::Plain(actual) => Ok(
                        actual.extract::<PyRef<'_, NativeSessionManagementEndpoint>>().is_ok()
                        || actual.extract::<PyRef<'_, NativeWorkerShutdownEndpoint>>().is_ok()
                        || actual.extract::<PyRef<'_, NativeExternalReleaseEndpoint>>().is_ok()
                        || actual.extract::<PyRef<'_, NativeExternalWorkerEndpoint>>().is_ok()),
                    static_binding::Attribute::Missing | static_binding::Attribute::Function => Ok(false),
                    static_binding::Attribute::Descriptor => Err(PyValueError::new_err(
                        "undeclared dynamic RPC descriptor cannot establish a numerical-only binding")),
                }),
                Err(_) => Ok(false),
            }
        } else {
            Ok(false)
        };
        let kind = KindFrame {
            version: 1,
            header: header.as_ref().ok().cloned(),
            operation,
            shutdown,
            undeclared_native: undeclared.as_ref().copied().unwrap_or(false),
            error: header
                .as_ref()
                .err()
                .or_else(|| undeclared.as_ref().err())
                .map(ToString::to_string),
        };
        let kinds = self.exchange(
            py,
            "rpc.dispatch.kind",
            serde_json::to_value(&kind).map_err(|e| self.poison(e.to_string()))?,
        )?;
        let kinds = kinds
            .into_iter()
            .map(serde_json::from_value::<KindFrame>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| self.poison(e.to_string()))?;
        if kinds.len() != self.members
            || kinds.iter().any(|peer| {
                peer.version != 1
                    || peer.header != kind.header
                    || peer.operation != kind.operation
                    || peer.shutdown != kind.shutdown
                    || peer.undeclared_native != kind.undeclared_native
                    || peer.error.is_some()
            })
        {
            return Err(self.poison(
                "native RPC dispatch kind, original header or owner scope differs".into(),
            ));
        }
        if kind.operation.is_none() && !kind.shutdown && !kind.undeclared_native {
            return Ok(false);
        }
        let order = self.next_order.fetch_add(1, Ordering::Relaxed);
        let identity = DispatchIdentity::capture(request.bind(py), order);
        let mut error = identity.as_ref().err().map(ToString::to_string);
        let (endpoint, operation, shutdown) = {
            let state = self.state.lock().unwrap();
            if state.closed {
                return Err(NativeRpcUnconfirmed::new_err(
                    "native RPC completion owner is closed",
                ));
            }
            if state.entries.iter().any(|entry| entry.invoking) {
                return Err(NativeRpcUnconfirmed::new_err(
                    "native RPC dispatch cannot reenter an active endpoint",
                ));
            }
            let bindings = state.native_bindings.as_ref().ok_or_else(|| {
                PyRuntimeError::new_err("native RPC startup bindings were not frozen")
            })?;
            let name = identity
                .as_ref()
                .ok()
                .map(|value| value.request.method.as_str())
                .unwrap_or("");
            let operation = state.declarations.get(name).cloned();
            (
                bindings.get(name).map(|value| value.clone_ref(py)),
                operation,
                bindings
                    .values()
                    .filter(|value| matches!(value.kind, Kind::Shutdown))
                    .map(|value| value.clone_ref(py))
                    .collect::<Vec<_>>(),
            )
        };
        if shutdown.iter().any(|value| {
            value
                .actual
                .bind(py)
                .extract::<PyRef<'_, NativeWorkerShutdownEndpoint>>()
                .is_ok_and(|endpoint| endpoint.started_owned())
        }) && !endpoint
            .as_ref()
            .is_some_and(|value| matches!(value.kind, Kind::Shutdown))
        {
            error = Some("worker has entered terminal resource shutdown".into());
        }
        if operation.is_none() && kind.undeclared_native {
            error = Some("typed native endpoint was not declared at startup".into());
        }
        let mut prepared = None;
        let mut local_rejection = None;
        let mut unknown = None;
        if let Some(endpoint) = &endpoint {
            let checked = (|| -> Result<Prepared, ValidationFailure> {
                let identity = identity.as_ref().map_err(|_| {
                    ValidationFailure::Unknown(PyValueError::new_err(
                        "native RPC request identity absent",
                    ))
                })?;
                if !identity.request.stage_local {
                    return Err(ValidationFailure::Settled(PyValueError::new_err(
                        "typed native RPC requires correlated stage-local execution",
                    )));
                }
                let actual =
                    static_binding::declared(py, scheduler, identity.request.method.as_str())
                        .map_err(ValidationFailure::Settled)?;
                if !actual.is(endpoint.actual.bind(py)) {
                    return Err(ValidationFailure::Settled(PyValueError::new_err(
                        "actual native RPC binding changed after startup",
                    )));
                }
                let empty = serde_json::json!({});
                let parameters = if identity.request.parameters.is_null() {
                    &empty
                } else {
                    &identity.request.parameters
                };
                endpoint.validate(py, parameters)
            })();
            match checked {
                Ok(value) => prepared = Some(value),
                Err(ValidationFailure::Settled(failure)) => {
                    error = Some(failure.to_string());
                    local_rejection = Some(failure);
                }
                Err(ValidationFailure::Unknown(failure)) => unknown = Some(failure.to_string()),
            }
        } else if operation.is_some() {
            error = Some("declared native RPC endpoint is missing".into());
        }
        let local = Preflight {
            version: 1,
            identity: identity.as_ref().ok().cloned(),
            operation,
            error,
            unknown,
        };
        let peers = self.exchange(
            py,
            "rpc.dispatch.preflight",
            serde_json::to_value(&local).map_err(|e| self.poison(e.to_string()))?,
        )?;
        let peers = peers
            .into_iter()
            .map(serde_json::from_value::<Preflight>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| self.poison(e.to_string()))?;
        let errors =
            check_preflight(&local, &peers, self.members).map_err(|error| self.poison(error))?;
        let identity = identity.map_err(|error| self.poison(error.to_string()))?;
        if !errors.is_empty() {
            // Every peer has rejected before the first endpoint effect. Its
            // settled diagnostic still travels on the ORIGINAL response FIFO.
            let rejection = PyValueError::new_err(errors.join("; "));
            if let Some(original) = local_rejection {
                rejection.set_cause(py, Some(original));
            }
            let receipt = NativeEndpointCompletion::rejected_before_submission(py, rejection);
            self.retain_dispatch_entry(
                request,
                &identity,
                Some(RetainedCompletion::Native(Arc::new(receipt))),
                false,
            )?;
            return Ok(true);
        }
        if local.operation.is_none() {
            return Ok(false);
        }
        let admission = self.retain_dispatch_entry(request, &identity, None, true);
        let admitted=self.exchange(py,"rpc.dispatch.admission",serde_json::json!({"order":order,"failure":admission.as_ref().err().map(ToString::to_string)}))?;
        let admitted = admitted
            .into_iter()
            .map(serde_json::from_value::<AcceptedFrame>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| self.poison(e.to_string()))?;
        if admitted.len() != self.members
            || admitted
                .iter()
                .any(|peer| peer.order != order || peer.failure.is_some())
        {
            return Err(self.poison(format!(
                "native RPC original admission rejected: {}",
                serde_json::to_value(&admitted).unwrap_or(serde_json::Value::Null)
            )));
        }
        admission?;
        let invoked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            endpoint
                .ok_or_else(|| {
                    PyRuntimeError::new_err("native RPC endpoint absent after preflight")
                })?
                .invoke(
                    py,
                    prepared.ok_or_else(|| {
                        PyRuntimeError::new_err("native RPC parameters absent after preflight")
                    })?,
                )
        }));
        let result = match invoked {
            Ok(value) => value,
            Err(_) => Err(NativeRpcUnconfirmed::new_err(
                "native endpoint panicked after dispatch admission",
            )),
        };
        let failure = result.as_ref().err().map(ToString::to_string);
        {
            let mut state = self.state.lock().unwrap();
            let entry = state
                .entries
                .iter_mut()
                .find(|entry| entry.identity.order == order)
                .ok_or_else(|| {
                    NativeRpcUnconfirmed::new_err(
                        "original RPC admission disappeared during endpoint execution",
                    )
                })?;
            entry.invoking = false;
            if let Ok(receipt) = result {
                entry.completion = Some(RetainedCompletion::Native(Arc::new(receipt)));
            }
        }
        // Accepted receipts are retained BEFORE this collective. Any failure
        // now is Unknown and poisons the same owner without removing Entry.
        let accepted = self.exchange(
            py,
            "rpc.dispatch.accepted",
            serde_json::json!({"order":order,"failure":failure}),
        )?;
        let accepted = accepted
            .into_iter()
            .map(serde_json::from_value::<AcceptedFrame>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| self.poison(e.to_string()))?;
        if accepted.len() != self.members
            || accepted
                .iter()
                .any(|peer| peer.order != order || peer.failure.is_some())
        {
            return Err(self.poison(format!(
                "native RPC endpoint acceptance unconfirmed: {}",
                serde_json::to_value(&accepted).unwrap_or(serde_json::Value::Null)
            )));
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn preflight(operation: Option<&str>) -> Preflight {
        Preflight {
            version: 1,
            operation: operation.map(str::to_owned),
            error: None,
            unknown: None,
            identity: Some(DispatchIdentity {
                request: Identity {
                    order: 4,
                    method: "release".into(),
                    correlation: Some(vec![0; 8]),
                    parameters: serde_json::json!({"ticket":"original"}),
                    stage_local: true,
                },
                rid: Some("request".into()),
                http_worker_ipc: None,
            }),
        }
    }
    #[test]
    fn complete_contract_agreement_precedes_native_invocation() {
        let local = preflight(Some("session.release_writer"));
        let mut changed = local.clone();
        changed.operation = Some("session.drain".into());
        assert!(check_preflight(&local, &[local.clone(), changed], 2).is_err());
        let mut changed = local.clone();
        changed.identity.as_mut().unwrap().request.parameters =
            serde_json::json!({"ticket":"other"});
        assert!(check_preflight(&local, &[local.clone(), changed], 2).is_err());
        let mut changed = local.clone();
        changed.identity.as_mut().unwrap().rid = Some("other-request".into());
        assert!(check_preflight(&local, &[local.clone(), changed], 2).is_err());
        assert!(check_preflight(&local, &[local.clone()], 2).is_err());
        let mut unsafe_owner = local.clone();
        unsafe_owner.unknown = Some("inherited native owner".into());
        assert!(check_preflight(&local, &[local.clone(), unsafe_owner], 2).is_err());
        let mut rejected = local.clone();
        rejected.error = Some("pure local parameter refusal".into());
        assert_eq!(
            check_preflight(&local, &[local.clone(), rejected], 2).unwrap(),
            vec!["pure local parameter refusal"]
        );
    }
    #[test]
    fn external_worker_busy_is_settled_only_in_read_only_preflight() {
        use omni_flow_data_flow_v2::DataFlowError;
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|_| {
            assert!(matches!(pure_external_worker_validation_failure(
                DataFlowError::Busy("original holder is active".into())), ValidationFailure::Settled(_)));
            assert!(matches!(pure_native_validation_failure(
                DataFlowError::Busy("not the worker read-only validator".into())), ValidationFailure::Unknown(_)));
            for error in [DataFlowError::Quarantined("unknown original holder".into()),
                DataFlowError::Stale("original owner missing".into())] {
                assert!(matches!(pure_external_worker_validation_failure(error), ValidationFailure::Unknown(_)));
            }
        });
    }
    #[test]
    fn only_unanimous_undeclared_kind_may_enter_business_abi() {
        let business = preflight(None);
        assert!(check_preflight(
            &business,
            &[business.clone(), preflight(Some("worker.prepare_shutdown"))],
            2
        )
        .is_err());
        assert!(
            check_preflight(&business, &[business.clone(), business.clone()], 2)
                .unwrap()
                .is_empty()
        );
    }
}
