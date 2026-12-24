//! The SDK may decorate registered callbacks; execution and ownership stay native.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::{
    execution::GraphCallContext,
    transport::{registry::HandlerSet, MessageFamily},
    Result,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

#[pyclass(module = "omni_flow.control_flow._native")]
pub(crate) struct NativeRegisteredHandlers {
    pub(crate) handlers: HandlerSet,
    pub(crate) context: Option<Arc<GraphCallContext>>,
}
#[pymethods]
impl NativeRegisteredHandlers {
    #[getter]
    fn _native_owner_identity(&self) -> u64 {
        self.handlers.owner_identity
    }
    fn mark_resource_activity(&self) {
        if let Some(context) = &self.context {
            context.mark_resource_activity();
        }
    }
    #[getter]
    fn families(&self) -> Vec<String> {
        self.handlers
            .handlers
            .keys()
            .chain(self.handlers.async_handlers.keys())
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .map(|family| {
                serde_json::to_value(family)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect()
    }
    #[pyo3(signature=(event_loop,port,family,event,work=None))]
    fn invoke_async(
        &self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        family: &str, event: &Bound<'_, PyAny>, work: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let family: MessageFamily = serde_json::from_value(Value::String(family.into()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let event = crate::python_runtime_codec::event_from_python(event)?;
        let asynchronous = self.handlers.async_handlers.get(&family).cloned();
        let synchronous = self.handlers.handlers.get(&family).cloned();
        if asynchronous.is_none() && synchronous.is_none() {
            return Err(PyValueError::new_err("unregistered native callback family"));
        }
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py, event_loop, port,
            async move {
                if let Some(handler) = asynchronous {handler(event,work).await}
                else {synchronous.unwrap()(&event,work.as_deref())}
            },
            |value,py|crate::python_payload::to_py(py,&value),
            |error|PyRuntimeError::new_err(error.to_string()),||Ok(()),
        )
    }
    #[pyo3(signature=(family,event,work=None))]
    fn invoke(
        &self,
        py: Python<'_>,
        family: &str,
        event: &Bound<'_, PyAny>,
        work: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let family: MessageFamily = serde_json::from_value(Value::String(family.into()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let event = crate::python_runtime_codec::event_from_python(event)?;
        let handler = self
            .handlers
            .handlers
            .get(&family)
            .ok_or_else(|| PyValueError::new_err("unregistered native callback family"))?;
        let result = py
            .without_gil(|| handler(&event, work))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        crate::python_payload::to_py(py, &result)
    }
}

pub(crate) fn install(
    adapter: &crate::transport::engine_adapter::EngineTransport,
    engine: crate::execution::WeakControlFlowEngine,
    callback: Py<PyAny>,
) {
    adapter.set_registration_hook(hook(engine, callback));
}

pub(crate) fn hook(
    engine: crate::execution::WeakControlFlowEngine,
    callback: Py<PyAny>,
) -> crate::transport::engine_adapter::RegistrationHook {
    Arc::new(move |_registry, request, node, handlers, generation| {
        let context = engine
            .upgrade()
            .and_then(|engine| engine.context_for_request(request));
        omni_native_runtime::bindings::python::with_python(|py| -> PyResult<()> {
            let holder = Py::new(py, NativeRegisteredHandlers { handlers, context })?;
            callback.call1(
                py,
                (
                    crate::python_roles::PythonRequestKey {
                        request: request.clone(),
                    },
                    node,
                    holder,
                    generation,
                ),
            )?;
            Ok(())
        })
        .map_err(crate::python_public_transport::transport_callback_error)
    })
}

pub(crate) fn decorate(handlers: &mut HandlerSet, native: &NativeRegisteredHandlers) -> Result<()> {
    handlers.owner_identity = native.handlers.owner_identity;
    handlers.requires_work = native.handlers.requires_work;
    handlers.delivery_begin = native.handlers.delivery_begin.clone();
    handlers.delivery_end = native.handlers.delivery_end.clone();
    handlers.async_delivery_begin = native.handlers.async_delivery_begin.clone();
    handlers.async_delivery_end = native.handlers.async_delivery_end.clone();
    if let Some(context) = native.context.as_ref().filter(|_| {
        handlers.handlers.contains_key(&MessageFamily::Data)
            || handlers.async_handlers.contains_key(&MessageFamily::Data)
    }) {
        let guards = Arc::new(Mutex::new(HashMap::<
            String,
            Arc<crate::execution::engine::inbound::InboundActivity>,
        >::new()));
        let context = context.clone();
        let active = guards.clone();
        handlers.delivery_begin = None;
        handlers.delivery_end = None;
        handlers.async_delivery_begin = Some(Arc::new(move |event, _| {
            let context = context.clone();
            let active = active.clone();
            Box::pin(async move {
                if !matches!(event, crate::protocol::Event::DataEvent(_)) {
                    return Ok(());
                }
                let (guard, admission) = context.begin_inbound("inbound")?;
                admission.await?;
                active.lock().unwrap().insert(event.delivery_key(), guard);
                Ok(())
            })
        }));
        handlers.async_delivery_end = Some(Arc::new(move |event, _| {
            let guards = guards.clone();
            Box::pin(async move {
                let guard = guards.lock().unwrap().remove(&event.delivery_key());
                if let Some(guard) = guard {
                    guard.finish()?;
                }
                Ok(())
            })
        }));
    }
    Ok(())
}
