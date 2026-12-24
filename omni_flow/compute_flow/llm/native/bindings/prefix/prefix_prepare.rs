//! Continue a held sequence snapshot through policy, activation and allocation.
//! All IO stays native. Only actual policy/DTO adaptation enters the caller's
//! business executor; intermediate stages never resume the Python owner loop.
use crate::{
    allocation_result::AllocationResult,
    client::{error, Client},
    kv_sequence::{KvInput, KvLease, KvStatic},
};

use omni_native_runtime::bindings::{business_abi::Executor, dispatch::{DispatchSender, NativeDispatchPort}};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBool, PyTuple},
};
use std::sync::Arc;
#[path="kv_prepare.rs"]
mod kv_prepare;
#[path="prepare_many.rs"]
mod prepare_many;
#[path="prepare_callback.rs"]
mod prepare_callback;

enum Source {
    Input(Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvInput>),
    Static(Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvStatic>),
}

pub(crate) struct Calls {
    executor: Option<Arc<Executor>>,
    owners: Arc<Py<PyAny>>,
    invoke: Arc<Py<PyAny>>,
    dispatcher: Option<DispatchSender>,
    context: Arc<Py<PyAny>>,
    scope: Option<Arc<Py<PyAny>>>,
}
impl Calls {
    pub(crate) fn capture(py: Python<'_>, executor: Option<&Bound<'_, PyAny>>, owners: Option<Py<PyAny>>, dispatcher: Option<&NativeDispatchPort>, scope: Option<Py<PyAny>>)
        -> PyResult<Self>
    {
        Ok(Self {
            executor: executor.map(Executor::import).transpose()?,
            scope: scope.map(Arc::new),
            dispatcher: dispatcher.map(NativeDispatchPort::sender).transpose()?,
            context: Arc::new(if dispatcher.is_some() {py.import("contextvars")?.call_method0("copy_context")?.unbind()} else {py.None()}),
            invoke: Arc::new(if owners.as_ref().is_some_and(|owners|!owners.bind(py).is_none()) {
                py.import("omni_flow.utils.native_runtime.gates")?.getattr("invoke_with_ownership")?.unbind()
            } else {py.None()}),
            owners: Arc::new(owners.unwrap_or_else(|| py.None())),
        })
    }

    pub(crate) async fn call(&self, callback: Py<PyAny>, args: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        let owners = self.owners.clone();
            let dispatcher = self.dispatcher.as_ref().ok_or_else(||
                PyRuntimeError::new_err("async prefix callback requires its owner dispatcher"))?;
            let context = self.context.clone();
            dispatcher.call_async(move |py| {
                py.import("omni_flow.utils.native_runtime.calls")?
                    .getattr("invoke_owned_async_in_context")?
                    .call1((context.bind(py), owners.bind(py), callback, PyTuple::new(py, args)?))
                    .map(Bound::unbind)
            }, |_, value| value).map_err(PyRuntimeError::new_err)?.result.await
                .ok_or_else(|| crate::client::NativeQuarantined::new_err("prefix callback completion was lost"))?
    }

    async fn run<T, F>(&self, body: F) -> PyResult<T>
    where
        T: Send + 'static,
        F: for<'py> FnOnce(Python<'py>) -> PyResult<T> + Send + 'static,
    {
        let scope = self.scope.clone();
        let body = move |py: Python<'_>| {
            let scope = scope.map(|factory| factory.call0(py)).transpose()?;
            if let Some(scope) = &scope { scope.call_method0(py, "__enter__")?; }
            let result = body(py);
            if let Some(scope) = scope {
                scope.call_method1(py, "__exit__", (py.None(), py.None(), py.None()))?;
            }
            result
        };
        match &self.executor {
            Some(executor) => executor.call(body).await
                .ok_or_else(|| crate::client::NativeQuarantined::new_err("prefix compute callback completion was lost"))?,
            None => omni_native_runtime::bindings::python::with_python(body),
        }
    }
}

fn invoke(
    py: Python<'_>, helper: &Py<PyAny>, owners: &Py<PyAny>,
    callback: &Bound<'_, PyAny>, args: impl IntoIterator<Item = Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let args = PyTuple::new(py, args.into_iter().collect::<Vec<_>>())?;
    if owners.bind(py).is_none() {
        Ok(callback.call1(args)?.unbind())
    } else {
        Ok(helper.bind(py).call1((owners, callback, args))?.unbind())
    }
}

struct Plan {
    source: Source,
    checkpoint: Option<omni_flow_data_flow_v2::sdk::checkpoint::CheckpointRestorePlan>,
    client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    numeric: u64,
    session: String,
    service: String,
    request: Arc<Py<PyAny>>,
    prepared: Py<PyAny>,
    select: Option<Py<PyAny>>,
    before: Option<Py<PyAny>>,
    clip: Option<Py<PyAny>>,
    calls: Calls,
}

fn count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err("allocation count must be an integer"));
    }
    value.extract::<usize>().map_err(|_| PyValueError::new_err("invalid allocation count"))
}

impl Plan {
    fn capture(
        py: Python<'_>, client: &Client, numeric: u64, session: String, service: String,
        request: Py<PyAny>, prepared: Py<PyAny>, clip: Option<Py<PyAny>>,
        executor: Option<&Bound<'_, PyAny>>, callback_owners: Option<Py<PyAny>>,
        dispatcher: Option<&NativeDispatchPort>, callback_scope: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let lease = prepared.bind(py).getattr("lease")?;
        let source = if let Ok(value) = lease.extract::<PyRef<'_, KvInput>>() {
            Source::Input(value.inner.clone())
        } else {
            Source::Static(lease.extract::<PyRef<'_, KvStatic>>()?.inner.clone())
        };
        let is_async = py.import("omni_flow.utils.native_runtime.callbacks")?.getattr("is_async_callable")?;
        let select=request.bind(py).getattr("select_prefix")?;
        let select=if select.is_none() {None} else {Some(select.unbind())};
        if let Some(select)=&select {
            if !is_async.call1((select.bind(py),))?.is_truthy()? {
                return Err(PyValueError::new_err("select_prefix must be an asynchronous business override"));
            }
        }
        if let Ok(hook)=request.bind(py).getattr("resource_demands_for_snapshot") {
            if !hook.is_none() && is_async.call1((&hook,))?.is_truthy()? {
                return Err(PyValueError::new_err("resource demand calculation must be synchronous pure computation"));
            }
        }
        let before = request.bind(py).getattr("before_allocate")?;
        let before = if before.is_none() { None } else {
            if !is_async.call1((&before,))?.is_truthy()? {
                return Err(PyValueError::new_err("before_allocate must be an asynchronous business override"));
            }
            Some(before.unbind())
        };
        if dispatcher.is_none() && (select.is_some() || before.is_some()) {
            return Err(PyRuntimeError::new_err("async prefix callback requires its owner dispatcher"));
        }
        let demand_hook=request.bind(py).getattr("resource_demands_for_snapshot").ok().is_some_and(|hook|!hook.is_none());
        if executor.is_none() && demand_hook {
            return Err(PyRuntimeError::new_err("synchronous policy requires its native business executor"));
        }
        let checkpoint=request.bind(py).getattr("checkpoint_restore_plan")?;
        let checkpoint=if checkpoint.is_none() {None} else {
            let declaration=checkpoint.extract::<String>()?;
            if declaration.len()>1024*1024 {return Err(PyValueError::new_err("checkpoint schema bound"));}
            Some(serde_json::from_str(&declaration).map_err(|e|PyValueError::new_err(format!("checkpoint schema: {e}")))?)
        };
        Ok(Self {
            checkpoint, before,
            source, client: client.inner.clone(), numeric, session, service,
            request: Arc::new(request), prepared, select, clip,
            calls: Calls::capture(py, executor, callback_owners, dispatcher, callback_scope)?,
        })
    }

    async fn run(self) -> PyResult<(Py<PyAny>, Option<KvLease>, Option<AllocationResult>)> {
        let request = self.request.clone();
        let select = self.select;
        let prepared = self.prepared;
        let selected_prefix = if let Some(select)=select {
            let args = omni_native_runtime::bindings::python::with_python(|py| vec![prepared.clone_ref(py)]);
            Some(self.calls.call(select, args).await?)
        } else { None };
        let (prepared, active, prefix) = self.calls.run(move |py| {
            let selected = selected_prefix;
            let prefix=match &selected {
                Some(prefix)=>count(prefix.bind(py)).map_err(|_|PyValueError::new_err("model selected an unheld KV prefix"))?,
                None=>count(&prepared.bind(py).getattr("prefix_len")?)?,
            };
            if prefix>count(&prepared.bind(py).getattr("kv_hit_len")?)? {
                return Err(PyValueError::new_err("model selected an unheld KV prefix"));
            }
            let prepared=if selected.is_some() {
                let kwargs=pyo3::types::PyDict::new(py);kwargs.set_item("prefix_len",prefix)?;
                py.import("dataclasses")?.getattr("replace")?.call((prepared,),Some(&kwargs))?.unbind()
            } else {prepared};
            let purpose = request.bind(py).getattr("purpose")?.extract::<String>()?;
            Ok((prepared, matches!(purpose.as_str(), "generate" | "allocation" | "diffusion"), prefix))
        }).await?;
        if active {
            self.client.ensure_session_service_async(self.numeric, &self.session, &self.service)
                .await.map_err(error)?;
        }

        let (prepared,prefix,checkpoint)=if let Some(checkpoint)=self.checkpoint.as_ref().filter(|_|active) {
            let lookahead=checkpoint.fields.iter().map(|field|field.lookahead).max().unwrap_or(0);
            if lookahead>1_048_576 {return Err(PyValueError::new_err("checkpoint lookahead bound"));}
            let hashes=match &self.source {
                Source::Input(input)=>input.checkpoint_hash_rows(prefix,lookahead as usize).map_err(error)?,
                Source::Static(_)=>return Err(PyValueError::new_err("checkpoint restore requires content-bound input")),
            };
            let restore=checkpoint.prepare(&self.client,self.numeric,&self.session,prefix,hashes).await.map_err(error)?;
            let end=restore.receipt()["end"].as_u64().filter(|end|*end<=prefix as u64)
                .ok_or_else(||PyValueError::new_err("checkpoint selected prefix"))? as usize;
            let receipt=restore.receipt().clone();
            let prepared=self.calls.run(move |py| {
                let kwargs=pyo3::types::PyDict::new(py);
                kwargs.set_item("prefix_len",end)?;
                kwargs.set_item("checkpoint_restore",crate::value::project(py,&receipt)?)?;
                Ok(py.import("dataclasses")?.getattr("replace")?.call((prepared,),Some(&kwargs))?.unbind())
            }).await?;
            (prepared,end,Some(restore))
        } else {(prepared,prefix,None)};
        let prepared = Arc::new(prepared);
        let selected = prepared.clone();
        let request = self.request;
        if let Some(before)=self.before {
            let args = omni_native_runtime::bindings::python::with_python(|py| vec![selected.clone_ref(py)]);
            self.calls.call(before, args).await?;
        }
        let owners = self.calls.owners.clone();
        let helper = self.calls.invoke.clone();
        let clip = self.clip;
        let geometry = self.calls.run(move |py| {
            let req = request.bind(py);
            let p = selected.bind(py);
            let history = req.getattr("history")?.is_truthy()?;
            if !req.getattr("kv")?.is_truthy()? || (history && !active) {
                return Ok(None);
            }
            let total = count(&p.getattr("total_len")?)?;
            let explicit = req.getattr("kv_output_len")?;
            let budget = if !explicit.is_none() {
                count(&explicit)?
            } else {
                let default = if history {
                    count(&p.getattr("remaining_budget")?)?
                } else {
                    let reserve = req.getattr("history_output_len")?;
                    if reserve.is_none() { 0 } else { count(&reserve)? }
                };
                // Reservation capacity may exceed the generation budget. It
                // does not change sampling or the publication/output lengths.
                let metadata = req.getattr("metadata")?;
                if metadata.is_none() {
                    default
                } else {
                    count(&metadata.call_method1("get", ("allocation_output_tokens", default))?)?
                }
            };
            // Materialized staged inputs already belong to the held snapshot.
            let extra = if history && !req.getattr("input_tensors")?.is_truthy()? {
                count(&req.getattr("extend_len")?)?
            } else { 0 };
            let total = total.checked_add(extra).and_then(|n| n.checked_add(budget))
                .ok_or_else(|| PyValueError::new_err("allocation length overflow"))?;
            let source = match clip {
                Some(clip) if !clip.bind(py).is_none() => {
                    let c = clip.bind(py);
                    let size = count(&c.get_item("page_size")?)?;
                    if size == 0 {
                        return Err(PyValueError::new_err("clip page size must be positive"));
                    }
                    let raw = count(&c.get_item("raw_hit")?)?;
                    if prefix % size != 0 && prefix <= count(&c.get_item("clip_len")?)? && prefix > raw {
                        Some(c.get_item("page_id")?.extract::<u64>()?)
                    } else { None }
                }
                _ => None,
            };
            let mut demands=Vec::new();
            let declared=req.getattr("resource_demands").ok();
            let hook=req.getattr("resource_demands_for_snapshot").ok().filter(|hook|!hook.is_none());
            let values=if let Some(hook)=hook {
                if declared.as_ref().is_some_and(|values|!values.is_none() && values.is_truthy().unwrap_or(true)) {
                    return Err(PyValueError::new_err("static and snapshot resource demands are mutually exclusive"));
                }
                let result=invoke(py,&helper,&owners,&hook,[selected.clone_ref(py)])?.into_bound(py);
                if !result.is_instance_of::<PyTuple>() {
                    return Err(PyValueError::new_err("resource demand calculation must return a tuple"));
                }
                Some(result)
            } else {declared};
            if let Some(values)=values.filter(|values|!values.is_none()) {
                if !values.is_instance_of::<PyTuple>() {
                    return Err(PyValueError::new_err("resource demand calculation must return a tuple"));
                }
                for value in values.try_iter()? {
                    let value=value?;
                    demands.push(omni_flow_data_flow_v2::sdk::kv_sequence::ResourceDemand {
                        group_id:value.getattr("group_id")?.extract::<String>()?,
                        resident_slots:count(&value.getattr("resident_slots")?)?,
                        workspace_slots:count(&value.getattr("workspace_slots")?)?,
                    });
                }
            }
            Ok(Some((total, source, demands)))
        }).await?;
        let (lease, result) = match geometry {
            None => (None, None),
            Some((total, clip, demands)) => match self.source {
                Source::Input(input) => {
                    let (lease, result) = crate::kv_sequence::finish_plan(
                        input.finish_alloc_checkpoint_async(prefix, total, &demands, checkpoint.as_ref()).await.map_err(error)?,
                    ).await.map_err(error)?;
                    (Some(KvLease { inner: lease }), Some(result))
                }
                Source::Static(input) => {
                    let (lease, result) = crate::kv_sequence::finish_plan(
                        input.finish_alloc_resources_async(prefix, &demands).await.map_err(error)?,
                    ).await.map_err(error)?;
                    (Some(KvLease { inner: lease }), Some(result))
                }
            },
        };
        let prepared = Arc::try_unwrap(prepared)
            .map_err(|_| PyRuntimeError::new_err("prefix callback still owns result"))?;
        Ok((prepared, lease, result))
    }
}

// Register accepted allocations before the owned Future completes, including
// observer cancellation. The original provider registry remains the owner.
fn finish_result(py:Python<'_>,registry:&crate::sequence_provider_state::ProviderState,
    key:(String,String),result:(Py<PyAny>,Option<KvLease>,Option<AllocationResult>))->PyResult<Py<PyAny>> {
    let (prepared,lease,allocation)=result;
    let kwargs=pyo3::types::PyDict::new(py);
    if let Some(lease)=lease {
        let lease=Py::new(py,lease)?.into_any();
        registry.remember(py,key,lease.clone_ref(py))?;
        kwargs.set_item("lease",lease)?;
    }
    if let Some((slots,ranks,pools))=allocation {
        if let Some((read,cow,private))=slots {
            let assignment=py.import("omni_flow.data_flow.client.protocol.allocation")?
                .getattr("PageSlotAssignment")?.call1((PyTuple::new(py,read)?,cow,PyTuple::new(py,private)?))?;
            kwargs.set_item("assignment",assignment)?;
            kwargs.set_item("allocation_layout","token_pages")?;
            kwargs.set_item("slots_by_rank",ranks)?;
        } else {
            kwargs.set_item("assignment",py.None())?;
            kwargs.set_item("allocation_layout","opaque_slots")?;
            kwargs.set_item("slots_by_rank",py.None())?;
        }
        kwargs.set_item("slots_by_pool",pools)?;
    }
    if kwargs.is_empty() {Ok(prepared)} else {
        Ok(py.import("dataclasses")?.getattr("replace")?.call((prepared,),Some(&kwargs))?.unbind())
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    kv_prepare::register(module)?;
    prepare_many::register(module)?;
    prepare_callback::register(module)?;
    Ok(())
}

/// Explicit async business overrides share the same owned callback/fence path.
#[pyfunction]
#[pyo3(signature=(callback,arguments,event_loop,port,executor=None,callback_owners=None,dispatcher=None,callback_scope=None))]
pub(crate) fn complete_callbacks_async(py:Python<'_>,callback:Py<PyAny>,arguments:Vec<Vec<Py<PyAny>>>,
    event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    executor:Option<&Bound<'_,PyAny>>,callback_owners:Option<Py<PyAny>>,dispatcher:Option<&NativeDispatchPort>,callback_scope:Option<Py<PyAny>>)->PyResult<Py<PyAny>> {
    if !py.import("omni_flow.utils.native_runtime.callbacks")?.getattr("is_async_callable")?.call1((callback.bind(py),))?.is_truthy()? {
        return Err(PyValueError::new_err("completion override must be asynchronous"));
    }
    let calls=Calls::capture(py,executor,callback_owners,dispatcher,callback_scope)?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        let mut failures=vec![];
        for arguments in arguments {
            let callback=omni_native_runtime::bindings::python::with_python(|py|callback.clone_ref(py));
            if let Err(error)=calls.call(callback,arguments).await {failures.push(error);}
        }
        crate::sequence_cleanup::combined("business completion failed",failures)
    },|(),py|Ok(py.None()),|error|error,||Ok(()))
}
