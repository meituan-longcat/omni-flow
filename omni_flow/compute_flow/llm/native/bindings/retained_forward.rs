//! Imported request writers retain the original native grant owners. Step guards
//! only exclude concurrent compute; terminal release still records and joins IO.
use crate::{client::{Client,NativeBusy},forward,grant::NativeGrant};
use omni_native_runtime::{io::StateMutex as Mutex, task::block_on};
use omni_native_runtime::bindings::{python::PythonBoundary as _};
use pyo3::{prelude::*,exceptions::{PyValueError}};
use std::{collections::{BTreeMap,BTreeSet},sync::Arc};
use omni_flow_data_flow_v2::{service::protocol::ProducerAttach, types::{DataFlowError, Result as NativeResult}};

#[path="../../backends/sglang/native/external_forward_endpoint.rs"]
pub(crate) mod external_endpoint;
#[path="../../backends/sglang/native/request_binding.rs"]
pub(crate) mod request_binding;
#[path="../../backends/sglang/native/request_state.rs"]
pub(crate) mod request_state;
#[path="../../backends/sglang/native/request_workers.rs"]
pub(crate) mod request_workers;
#[path="../../backends/sglang/native/request_preparation.rs"]
pub(crate) mod request_preparation;

#[derive(Clone,Copy,PartialEq,Eq)]
struct Binding {ordinal:u32,host:bool,stream:u64,read_only:bool}
struct Entry {
    incarnation: Arc<()>,
    binding: Binding,
    grant: Option<NativeGrant>,
    busy: bool,
    preparing: bool,
    retiring: bool,
    forward_keys: Option<Vec<String>>,
    compute_payload: Option<Py<PyAny>>,
    external_prepared: Option<Arc<external_endpoint::PreparedWorkspaceGeometry>>,
    request_state: Option<Arc<request_state::PreparedRequestState>>,
}
#[derive(Default)]
pub(crate) struct Registry {pub(crate) compute_observers:Mutex<std::collections::HashMap<std::thread::ThreadId,std::sync::Weak<crate::compute_control::Owner>>>,pub(crate) workers:Mutex<BTreeMap<(String,u32),crate::forward_handoff::WorkerGuard>>,entries:Mutex<BTreeMap<String,Entry>>,pub(crate) changed:omni_native_runtime::io::Notify,
    // Read/write ONLY while holding entries. The atomic provides interior
    // mutability, not a second admission decision outside the original lock.
    admission_sealed:std::sync::atomic::AtomicBool,
    shutdown_receipt:Mutex<Option<Arc<crate::endpoint_completion::NativeEndpointCompletion>>>,
}
#[pyclass]
pub struct RetainedForwardStep {registry:Arc<Registry>,keys:Vec<String>,active:bool}
impl RetainedForwardStep {
    pub(crate) fn completion_grants(&self)->PyResult<Vec<(NativeGrant,bool,u64)>> {
        use omni_flow_data_flow_v2::types::{DataFlowError,Result as NativeResult};
        // Keep original Registry → grant lock order. Native failures leave both
        // guards before their Python exception projection is materialized.
        let result=(||->NativeResult<_> {
            if !self.active {return Err(DataFlowError::Invalid("retained compute use has finished".into()));}
            let entries=self.registry.entries.lock();
            let mut grants=Vec::with_capacity(self.keys.len());
            for key in &self.keys {
                let entry=entries.get(key).ok_or_else(||DataFlowError::Invalid("prepared forward grant was retired".into()))?;
                if !entry.busy || entry.preparing {return Err(DataFlowError::Busy("retained compute claim is not active".into()));}
                let grant=entry.grant.clone().ok_or_else(||DataFlowError::Invalid("retained forward import did not complete".into()))?;
                grants.push((grant,entry.binding.host,entry.binding.stream));
            }
            // These Arcs clone original entries, which stay retained under the
            // Registry lock even if a local projection validation fails.
            for (grant,_,_) in &grants {grant.begin_retained_compute_owned()?;}
            Ok(grants)
        })();
        result.map_err(crate::client::error)
    }
    pub(crate) fn release_endpoint_completion(&mut self) {self.release();}
    pub(crate) fn seal_endpoint_failure(&self) {
        // Dropping an uncertain endpoint must not permit the next numerical
        // claim. The original registry/grant remains terminal authority; its
        // existing retire path still has to establish the physical fence.
        if self.active {
            let mut entries=self.registry.entries.lock();
            for key in &self.keys {if let Some(entry)=entries.get_mut(key) {entry.retiring=true;}}
        }
    }
    fn release(&mut self) {
        if self.active {
            let mut entries=self.registry.entries.lock();
            for key in &self.keys {if let Some(entry)=entries.get_mut(key) {entry.busy=false;entry.preparing=false;}}
            self.active=false;
            self.registry.changed.notify_waiters();
        }
    }
}
impl Drop for RetainedForwardStep {fn drop(&mut self) {self.release();}}
#[pymethods]
impl RetainedForwardStep {fn finish(&mut self,py:Python<'_>) {py.without_gil(||self.release());}}
fn selected(capabilities:&str,rank:Option<u32>)->PyResult<(Vec<ProducerAttach>,Vec<String>)> {
    selected_owned(capabilities,rank).map_err(crate::client::error)
}
fn selected_owned(capabilities:&str,rank:Option<u32>)->NativeResult<(Vec<ProducerAttach>,Vec<String>)> {
    let values:Vec<serde_json::Value>=serde_json::from_str(capabilities)?;
    let caps=forward::select_owned(values,rank)?;
    let keys=caps.iter().map(serde_json::to_string).collect::<Result<Vec<_>,_>>()?;
    if keys.iter().collect::<BTreeSet<_>>().len()!=keys.len() {
        return Err(DataFlowError::Invalid("duplicate retained forward capability".into()));
    }
    Ok((caps,keys))
}
/// Parameters for independent mappings of an already prepared request.
/// The existing registry remains their only native owner.
pub(crate) type WorkspaceBinding = (String,u32,bool,u64,bool);
pub(crate) struct WorkspacePreparation {
    registry: Arc<Registry>,
    step: RetainedForwardStep,
    missing: Vec<(String, ProducerAttach)>,
    workspace: bool,
    context: forward::Attach,
    created: Vec<(String, Arc<()>)>,
}
impl WorkspacePreparation {
    pub(crate) async fn run(self) -> PyResult<()> {
        self.run_owned().await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) async fn run_owned(self) -> Result<(),crate::sequence_cleanup::Failure> {
        let mut prepared = self.run_prepared_owned().await?;
        prepared.release();
        Ok(())
    }
    /// A native transaction may still need to mount immutable geometry after
    /// import. Keep the SAME preparing exclusions until that mount completes.
    pub(crate) async fn run_prepared_owned(self)->Result<RetainedForwardStep,crate::sequence_cleanup::Failure> {
        self.registry.prepare_owned(self.step,self.missing,self.workspace,self.context).await
    }
}
pub(crate) fn reserve_workspaces(
    registry:&Arc<Registry>, client:&Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    completions:&Arc<crate::completion::Worker>, bindings:Vec<WorkspaceBinding>,
)->PyResult<Vec<WorkspacePreparation>> {
    reserve_workspaces_owned(registry,client,completions,bindings).map_err(crate::client::error)
}
pub(crate) fn reserve_workspaces_owned(
    registry: &Arc<Registry>,
    client: &Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    completions: &Arc<crate::completion::Worker>,
    bindings: Vec<WorkspaceBinding>,
) -> NativeResult<Vec<WorkspacePreparation>> {
    if bindings.len() > 256 {
        return Err(DataFlowError::Invalid("workspace preparation batch bounds".into()));
    }
    // Parse the entire batch before installing reservations. Step destructors
    // roll back unstarted reservations if a later binding conflicts.
    let parsed = bindings
        .into_iter()
        .map(|(wire, ordinal, host, stream, read_only)| {
            let (caps, keys) = selected_owned(&wire, None)?;
            if host && stream != 0 {
                return Err(DataFlowError::Invalid(
                    "host forward cannot bind a CUDA stream".into(),
                ));
            }
            Ok((
                caps,
                keys,
                Binding {
                    ordinal,
                    host,
                    stream,
                    read_only,
                },
            ))
        })
        .collect::<NativeResult<Vec<_>>>()?;
    let mut result = Vec::with_capacity(parsed.len());
    for (caps, keys, binding) in parsed {
        let mut created = Vec::new();
        let reservation = registry.reserve_tracked_owned(caps, keys, binding, &mut created);
        let (step, missing) = match reservation {
            Ok(value) => value,
            Err(error) => {
                let created = result
                    .iter()
                    .flat_map(|preparation: &WorkspacePreparation| preparation.created.clone())
                    .collect();
                drop(result); // release only this unstarted batch's exclusions
                registry.rollback_unstarted(created);
                return Err(error);
            }
        };
        let context = forward::Attach::new(
            client.clone(),
            completions.clone(),
            binding.ordinal,
            binding.host,
        )
        .with_read_only(binding.read_only);
        result.push(WorkspacePreparation {
            registry: registry.clone(),
            step,
            missing,
            workspace: !binding.read_only,
            context,
            created,
        });
    }
    Ok(result)
}
pub(crate) async fn prepare_workspaces(preparations:Vec<WorkspacePreparation>)->PyResult<()> {
    let outcomes=prepare_workspace_outcomes(preparations).await;
    // Do not short-circuit live sibling IO on the first failure.
    for outcome in outcomes {outcome?;}Ok(())
}
pub(crate) async fn prepare_workspace_outcomes(preparations:Vec<WorkspacePreparation>)->Vec<PyResult<()>> {
    omni_native_runtime::task::collect_bounded(preparations.into_iter().map(WorkspacePreparation::run),
        std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await
}

/// Retire unused reader exports through their original MM owner, after all
/// imported views have physically drained. Shared by explicit and batched close.
pub(crate) async fn release_readers(client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,caps:Vec<ProducerAttach>)->Result<(),omni_flow_data_flow_v2::DataFlowError> {
    release_readers_owned(client,caps).await.map_err(crate::sequence_cleanup::Failure::into_native)
}
pub(crate) async fn release_readers_owned(client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,caps:Vec<ProducerAttach>)
    ->Result<(),crate::sequence_cleanup::Failure> {
    let mut groups=BTreeMap::new();
    for cap in caps {groups.entry((cap.owner.epoch,cap.owner.id,cap.request))
        .or_insert_with(BTreeSet::new).insert(cap.operation);}
    let results=omni_native_runtime::task::collect_bounded(groups.into_iter().map(|((epoch,id,request),operations)| {
        let client=client.clone();async move {client.release_native_readers_async(
            omni_flow_data_flow_v2::lifecycle::OwnerToken {epoch,id},request,&operations.into_iter().collect::<Vec<_>>()).await}
    }),std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await;
    crate::sequence_cleanup::Failure::combine("native reader release failed",results.into_iter().filter_map(Result::err).map(Into::into).collect(),false)
}

/// A compute consumer's borrowed handles. The original guards/registry remain
/// the resource authorities; this only batches their existing drain methods.
pub(crate) struct ComputeBorrow {
    compute:Vec<crate::completion::NativeComputeCompletion>,
    batches:Vec<crate::grant::NativeGrantBatch>,
    waits:Vec<(crate::forward_handoff::WorkerGuard,bool)>,
    activations:Vec<crate::forward_handoff::WorkerActivation>,
    checkpoints:Vec<NativeGrant>,
    private:Vec<crate::forward_handoff::WorkerGuard>,
    claims:Vec<Py<PreparedTensorAccess>>,
    keys:Vec<String>,
    readers:Vec<ProducerAttach>,
    closes:Vec<crate::forward_handoff::WorkerGuard>,
}
pub(crate) struct BorrowOutcome {pub(crate) errors:Vec<PyErr>,pub(crate) cancelled:bool,pub(crate) publication_errors:Vec<String>}
impl BorrowOutcome {
    fn new()->Self {Self {errors:vec![],cancelled:false,publication_errors:vec![]}}
    fn record_drain(&mut self,result:PyResult<bool>) {
        match result {
            Ok(cancelled)=>self.cancelled |= cancelled,
            Err(error)=>self.errors.push(error),
        }
    }
    fn classify_private(&mut self,failure:PyErr) {
        use crate::client::{NativeCancelled,NativeOperationFailed};
        let kind=omni_native_runtime::bindings::python::with_python(|py| {
            if failure.is_instance_of::<NativeCancelled>(py) {1}
            else if failure.is_instance_of::<NativeOperationFailed>(py) {2}else{0}
        });
        match kind {1=>self.cancelled=true,2=>self.publication_errors.push(failure.to_string()),_=>self.errors.push(failure)}
    }
}
impl ComputeBorrow {
    pub(crate) fn capture(py:Python<'_>,value:&Bound<'_,pyo3::types::PyDict>)->PyResult<Self> {
        let get=|name:&str|value.get_item(name)?.ok_or_else(||PyValueError::new_err(format!("compute drain field absent: {name}")));
        let capabilities=get("capabilities")?.extract::<Vec<String>>()?;
        let mut keys=Vec::new();
        for wire in capabilities {
            if serde_json::from_str::<Vec<serde_json::Value>>(&wire).map_err(|e|PyValueError::new_err(e.to_string()))?.is_empty(){continue;}
            keys.extend(selected(&wire,None)?.1);
        }
        keys.sort();keys.dedup();
        let _=py;
        Ok(Self {compute:get("compute")?.extract()?,batches:get("batches")?.extract()?,
            waits:get("waits")?.extract()?,activations:get("activations")?.extract()?,
            checkpoints:get("checkpoints")?.extract()?,private:get("private")?.extract()?,
            claims:get("claims")?.extract()?,keys,
            readers:value.get_item("readers")?.map(|caps| {
                let wire=caps.extract::<String>()?;serde_json::from_str(&wire).map_err(|error|PyValueError::new_err(error.to_string()))
            }).transpose()?.unwrap_or_default(),
            closes:get("closes")?.extract()?})
    }
    pub(crate) async fn finish(self,registry:Arc<Registry>,client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>)->BorrowOutcome {
        use std::{future::Future,pin::Pin};
        type Work=Pin<Box<dyn Future<Output=PyResult<bool>>+Send>>;
        static NEXT_DRAIN:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(1);
        let diagnostic=std::env::var("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref()==Ok("1");
        let id=if diagnostic {NEXT_DRAIN.fetch_add(1,std::sync::atomic::Ordering::Relaxed)}else{0};
        let mark=|phase:&str| {if diagnostic {eprintln!("[detail.compute.drain] pid={} drain={} phase={}",std::process::id(),id,phase);}};
        if diagnostic {eprintln!("[detail.compute.drain] pid={} drain={} phase=begin compute={} batches={} waits={} activations={} checkpoints={} private={} claims={} keys={} closes={}",
            std::process::id(),id,self.compute.len(),self.batches.len(),self.waits.len(),self.activations.len(),self.checkpoints.len(),self.private.len(),self.claims.len(),self.keys.len(),self.closes.len());}
        let mut work:Vec<Work>=vec![];
        for receipt in self.compute {work.push(Box::pin(async move {receipt.wait().await.map(|()|false)}));}
        for batch in self.batches {work.push(Box::pin(async move {
            crate::sequence_cleanup::combined("compute grant drain failed",batch.close_owned().await).map(|()|false)
        }));}
        for (guard,close) in self.waits {work.push(Box::pin(async move {guard.drain_owned(close).await}));}
        for activation in self.activations {work.push(Box::pin(async move {activation.wait_owned().await.map(|()|false)}));}
        for grant in self.checkpoints {work.push(Box::pin(async move {grant.wait_checkpoint_native(false).await.map(|()|false)}));}
        let mut outcome=BorrowOutcome::new();
        for result in omni_native_runtime::task::collect_bounded(work,
            std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await
        {outcome.record_drain(result);}
        mark("fences_returned");
        // An unknown physical fence must not authorize dropping compute claims
        // or retiring workspace mappings on an unrelated stream.
        if !outcome.errors.is_empty(){return outcome;}
        for result in omni_native_runtime::task::collect_bounded(self.private.into_iter().map(|guard|async move {
            guard.finish_private_owned().await
        }),std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await {
            if let Err(error)=result {outcome.classify_private(error);}
        }
        if !outcome.errors.is_empty(){return outcome;}
        // Pure local PyO3 borrows only. No Python method or MM IO runs while
        // holding the GIL; physical waits above and below are native Futures.
        let released=omni_native_runtime::bindings::python::with_python(|py| {
            for claim in &self.claims {claim.try_borrow_mut(py)?.step.release();}
            Ok::<_,PyErr>(())
        });
        if let Err(error)=released {outcome.errors.push(error);return outcome;}
        mark("workspace_begin");
        match registry.finish_prepared(self.keys).await {
            Err(error)=>outcome.errors.push(error),
            Ok(())=>if let Err(error)=release_readers(client,self.readers).await {outcome.errors.push(crate::client::error(error));},
        }
        mark("workspace_returned");
        for result in omni_native_runtime::task::collect_bounded(self.closes.into_iter().map(|guard|async move {
            guard.drain_owned(true).await
        }),std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await {
            outcome.record_drain(result);
        }
        mark("completed");
        outcome
    }
}
enum PreparationPart {Views(crate::forward::PreparedViews),Prepared(PyResult<()>)}
type PreparationWork=std::pin::Pin<Box<dyn std::future::Future<Output=PreparationPart>+Send>>;
// Public SDK batch bindings used by the remaining direct native fixtures.
// The production generation Owner never enters this Python projection API.
pub(crate) struct ComputePreparation {device:Py<PyAny>,work:PyResult<Vec<PreparationWork>>}
pub(crate) struct PreparedComputeRow(Py<PyAny>,crate::forward::PreparedViews,Vec<PyErr>,(f64,f64));
pub(crate) fn prepared_row_to_python(py:Python<'_>,row:PreparedComputeRow)->PyResult<Py<PyAny>> {
    prepare_to_python(py,row.0,row.1,row.2,row.3)
}
pub(crate) fn prepare_to_python(py:Python<'_>,device:Py<PyAny>,views:crate::forward::PreparedViews,errors:Vec<PyErr>,timing:(f64,f64))->PyResult<Py<PyAny>> {
    let views=forward::views_to_python(py,device,false,views)?;
    let errors=errors.into_iter().map(|error|error.into_value(py).into_any()).collect::<Vec<_>>();
    Ok((views,errors,timing).into_pyobject(py)?.into_any().unbind())
}
impl ComputePreparation {
    pub(crate) fn capture(client:&Client,py:Python<'_>,value:&Bound<'_,pyo3::types::PyDict>)->PyResult<Self> {
        let get=|name:&str|value.get_item(name)?.ok_or_else(||PyValueError::new_err(format!("compute preparation field absent: {name}")));
        let device=get("device")?.unbind();
        let work=(||->PyResult<Vec<PreparationWork>> {
            let guards=get("guards")?.extract::<Vec<crate::forward_handoff::WorkerGuard>>()?;
            let bindings=get("bindings")?.extract::<Vec<WorkspaceBinding>>()?;
            let capabilities=get("activation_capabilities")?.extract::<Vec<String>>()?;
            let rank=get("rank")?.extract::<u32>()?;
            let ordinal=get("ordinal")?.extract::<u32>()?;
            let host=get("host")?.extract::<bool>()?;
            let stream=get("stream")?.extract::<u64>()?;
            let preparations=py.without_gil(||reserve_workspaces(&client.retained_forwards,&client.inner,&client.completions,bindings))?;
            let context=forward::Attach::new(client.inner.clone(),client.completions.clone(),ordinal,host);
            let mut work:Vec<PreparationWork>=vec![Box::pin(async move {
                match forward::prepare_capability_views(context,capabilities,rank,host,stream).await {
                    Ok(views)=>PreparationPart::Views(views),Err(error)=>PreparationPart::Prepared(Err(error)),
                }
            })];
            for guard in guards {work.push(Box::pin(async move {PreparationPart::Prepared(guard.prepare_owned().await)}));}
            for preparation in preparations {work.push(Box::pin(async move {PreparationPart::Prepared(preparation.run().await)}));}
            Ok(work)
        })();
        Ok(Self {device,work})
    }
    pub(crate) async fn run(self)->PyResult<PreparedComputeRow> {
        let Self {device,work}=self;
        let trace=std::env::var("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Ok("1");
        let clock=||if trace {omni_flow_data_flow_v2::service::observability::monotonic_ns() as f64/1e9}else{0.};
        let began=clock();
        let (mut views,mut errors)=(vec![],vec![]);
        match work {
            Err(error)=>errors.push(error),
            Ok(work)=>for part in omni_native_runtime::task::collect_bounded(work,
                std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await {
                match part {PreparationPart::Views(value)=>views=value,PreparationPart::Prepared(Err(error))=>errors.push(error),PreparationPart::Prepared(Ok(()))=>{}}
            },
        }
        Ok(PreparedComputeRow(device,views,errors,(began,clock())))
    }

}
impl Client {
    /// Batch submission with independent native completions. A slow row does
    /// not hold ready peers behind a Python coroutine or batch barrier.
    pub(crate) fn submit_compute_preparations_impl(&self,py:Python<'_>,rows:Vec<Py<pyo3::types::PyDict>>)->PyResult<Vec<Py<PyAny>>> {
        self.inner.owner().map_err(crate::client::error)?;
        if rows.len()>4096 {return Err(PyValueError::new_err("compute preparation batch bounds"));}
        let rows=rows.iter().map(|row|ComputePreparation::capture(self,py,row.bind(py))).collect::<PyResult<Vec<_>>>()?;
        rows.into_iter().map(|preparation| {
            omni_native_runtime::bindings::future::owned_future_to_python(py,preparation.run(),
                |row,py|prepared_row_to_python(py,row),|error:PyErr|error)
        }).collect()
    }
    pub(crate) fn prepare_compute_borrows_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        rows:Vec<Py<pyo3::types::PyDict>>)->PyResult<Py<PyAny>> {
        self.inner.owner().map_err(crate::client::error)?;
        if rows.len()>4096 {return Err(PyValueError::new_err("compute preparation batch bounds"));}
        let rows=rows.iter().map(|row|ComputePreparation::capture(self,py,row.bind(py))).collect::<PyResult<Vec<_>>>()?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let outcomes=omni_native_runtime::task::collect_bounded(rows.into_iter().map(ComputePreparation::run),
                std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await;
            outcomes.into_iter().collect::<PyResult<Vec<_>>>()
        },|rows,py| {
            let values=rows.into_iter().map(|row|prepared_row_to_python(py,row)).collect::<PyResult<Vec<_>>>()?;
            Ok(values.into_pyobject(py)?.into_any().unbind())
        },|error:PyErr|error,||Ok(()))
    }
    pub(crate) fn finish_compute_borrows_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        rows:Vec<Py<pyo3::types::PyDict>>)->PyResult<Py<PyAny>> {
        self.inner.owner().map_err(crate::client::error)?;
        if rows.len()>4096 {return Err(PyValueError::new_err("compute drain batch bounds"));}
        let rows=rows.iter().map(|row|ComputeBorrow::capture(py,row.bind(py))).collect::<Vec<_>>();
        let registry=self.retained_forwards.clone();let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            Ok::<_,PyErr>(omni_native_runtime::task::collect_bounded(rows.into_iter().map(|row| {
                let registry=registry.clone();let client=client.clone();async move {match row {
                    Ok(row)=>row.finish(registry,client).await,
                    Err(error)=>BorrowOutcome {errors:vec![error],cancelled:false,publication_errors:vec![]},
                }}
            }),std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await)
        },|rows,py| {
            let values=rows.into_iter().map(|row|(row.errors.into_iter().map(|error|error.into_value(py).into_any()).collect::<Vec<_>>(),
                row.cancelled,row.publication_errors)).collect::<Vec<_>>();
            Ok(values.into_pyobject(py)?.into_any().unbind())
        },|error:PyErr|error,||Ok(()))
    }
    pub(crate) fn begin_retained_forward_impl(&self,py:Python<'_>,capabilities:&str,rank:u32,ordinal:u32,host:bool,stream:u64)->PyResult<RetainedForwardStep> {
        self.inner.owner().map_err(crate::client::error)?;
        self.begin_bound_forward(py,capabilities,Some(rank),ordinal,host,stream,false)
    }
    // Compute exclusion over previously prepared grants; never imports or waits for IO.
    pub(crate) fn claim_retained_forward_impl(&self,py:Python<'_>,capabilities:&str,rank:u32,ordinal:u32,host:bool,stream:u64)->PyResult<RetainedForwardStep> {
        self.inner.owner().map_err(crate::client::error)?;
        let (_,keys)=selected(capabilities,Some(rank))?;
        let binding=Binding {ordinal,host,stream,read_only:false};
        py.without_gil(|| {
            let mut entries=self.retained_forwards.entries.lock();
            self.retained_forwards.ensure_admission_locked(&entries).map_err(crate::client::error)?;
            for key in &keys {
                let entry=entries.get(key).ok_or_else(||PyValueError::new_err("retained forward must be prepared before compute"))?;
                if entry.busy || entry.retiring {return Err(NativeBusy::new_err("retained forward is active or retiring"));}
                if entry.binding!=binding || entry.grant.is_none() {return Err(PyValueError::new_err("retained forward binding does not match prepared grants"));}
            }
            for key in &keys {entries.get_mut(key).unwrap().busy=true;}
            Ok(RetainedForwardStep {registry:self.retained_forwards.clone(),keys,active:true})
        })
    }
    fn begin_bound_forward(&self,py:Python<'_>,capabilities:&str,rank:Option<u32>,ordinal:u32,host:bool,stream:u64,workspace:bool)->PyResult<RetainedForwardStep> {
        let (caps,keys)=selected(capabilities,rank)?;
        let binding=Binding {ordinal,host,stream,read_only:false};
        if host && stream!=0 {return Err(PyValueError::new_err("host forward cannot bind a CUDA stream"));}
        let context=self.forward_context(ordinal,host,false);
        py.without_gil(||block_on(self.retained_forwards.begin(caps,keys,binding,workspace,context)))
    }

    /// A complete restore transaction over the original imported capabilities.
    /// Only tensor projection needs the GIL. Imports, copies and retirement run
    /// as Rust futures; every claimed grant survives through physical copy IO.
    pub(crate) fn join_workspace_restore_impl(&self,py:Python<'_>,
        groups:Vec<(String,Vec<crate::grant::TensorSegmentBinding>)>)->PyResult<()> {
        if groups.is_empty() || groups.len()>256 {
            return Err(PyValueError::new_err("workspace restore group bounds"));
        }
        let caps=groups.iter().map(|(wire,_)|serde_json::from_str::<ProducerAttach>(wire)
            .map_err(|e|PyValueError::new_err(e.to_string()))).collect::<PyResult<Vec<_>>>()?;
        let wire=serde_json::to_string(&caps).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let (_,keys)=selected(&wire,None)?;
        let preparations=py.without_gil(||reserve_workspaces(&self.retained_forwards,
            &self.inner,&self.completions,vec![(wire,0,true,0,true)]))?;
        py.without_gil(||block_on(async move {
            let mut claims=Vec::new();
            let result=async {
                prepare_workspaces(preparations).await?;
                for (capability,bindings) in groups {
                    let copies=Python::with_gil(|py| {
                        let claim=self.claim_workspace_grant_impl(py,&capability,0,true,0,true)?;
                        let grant=claim.grant.clone();
                        claims.push(claim);
                        crate::grant::PreparedSegmentCopy::restore(py,grant,bindings)
                    })?;
                    copies.run().await?;
                }
                Ok(())
            }.await;
            // Drop compute exclusions only after every started copy has joined.
            drop(claims);
            let retired=self.retained_forwards.finish_prepared(keys).await;
            // A failed physical retirement must not be hidden by a copy error.
            retired?;
            result
        }))
    }

    pub(crate) fn prepare_workspace_grants_impl(&self,py:Python<'_>,capabilities:&str,ordinal:u32,host:bool,stream:u64)->PyResult<()> {
        self.inner.owner().map_err(crate::client::error)?;
        let mut prepared=self.begin_bound_forward(py,capabilities,None,ordinal,host,stream,true)?;
        py.without_gil(||prepared.release());Ok(())
    }
    pub(crate) fn prepare_workspace_grants_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str,ordinal:u32,host:bool,stream:u64,read_only:bool)->PyResult<Py<PyAny>> {
        self.inner.owner().map_err(crate::client::error)?;
        let (caps,keys)=selected(capabilities,None)?;
        if host && stream!=0 {return Err(PyValueError::new_err("host forward cannot bind a CUDA stream"));}
        let registry=self.retained_forwards.clone();let context=self.forward_context(ordinal,host,read_only);
        let (step,missing)=py.without_gil(||registry.reserve(caps,keys,Binding {ordinal,host,stream,read_only}))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let mut prepared=registry.prepare(step,missing,!read_only,context).await?;
            prepared.release();Ok(())
        },|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    pub(crate) fn submit_finish_workspace_grants_impl(&self,py:Python<'_>,capabilities:&str)->PyResult<Py<PyAny>> {
        let (_,keys)=selected(capabilities,None)?;
        let registry=self.retained_forwards.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,
            async move {registry.finish_prepared(keys).await},|(),py|Ok(py.None()),|e:PyErr|e)
    }
    pub(crate) fn finish_workspace_grants_owned(&self,capabilities:&str)->NativeResult<std::pin::Pin<Box<dyn std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send>>> {
        let (_,keys)=selected_owned(capabilities,None)?;
        let registry=self.retained_forwards.clone();
        Ok(Box::pin(async move {registry.finish_prepared_owned(keys).await}))
    }
    pub(crate) fn finish_workspace_and_retained_owned(&self,workspace_caps:&str,kv_caps:&str,rank:u32)->NativeResult<std::pin::Pin<Box<dyn std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send>>> {
        let (_,mut keys)=selected_owned(workspace_caps,None)?;
        let (_,kv_keys)=selected_owned(kv_caps,Some(rank))?;
        for key in kv_keys {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        let registry=self.retained_forwards.clone();
        Ok(Box::pin(async move {registry.finish_prepared_owned(keys).await}))
    }
    pub(crate) fn finish_workspace_grants_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str)->PyResult<Py<PyAny>> {
        let (_,keys)=selected(capabilities,None)?;
        let registry=self.retained_forwards.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {registry.finish_prepared(keys).await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    // Request admission retains successful imports in the original registry
    // before a Python observer can be cancelled. It returns no claim requiring
    // a later Python destructor to release compute exclusion.
    pub(crate) fn prepare_retained_forward_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str,rank:u32,ordinal:u32,host:bool,stream:u64)->PyResult<Py<PyAny>> {
        self.inner.owner().map_err(crate::client::error)?;
        let (caps,keys)=selected(capabilities,Some(rank))?;
        if host && stream!=0 {return Err(PyValueError::new_err("host forward cannot bind a CUDA stream"));}
        let registry=self.retained_forwards.clone();let context=self.forward_context(ordinal,host,false);
        let (step,missing)=py.without_gil(||registry.reserve(caps,keys,Binding {ordinal,host,stream,read_only:false}))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            // Retained compute regions need repeatable original-grant events.
            // Prepare them during native asynchronous admission, before any
            // numerical callback; completion only records/joins these events.
            let mut prepared=registry.prepare(step,missing,true,context).await?;
            prepared.release();Ok(())
        },|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    /// Same rank selection and complete sibling drain as the async SDK API;
    /// constructing this owned Future performs no IO or Registry mutation.
    pub(crate) fn finish_retained_forward_owned(&self,capabilities:&str,rank:u32)->NativeResult<std::pin::Pin<Box<dyn std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send>>> {
        let (_,keys)=selected_owned(capabilities,Some(rank))?;
        let registry=self.retained_forwards.clone();
        Ok(Box::pin(async move {registry.finish_prepared_owned(keys).await}))
    }
    pub(crate) fn finish_retained_forward_async_impl(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str,rank:u32)->PyResult<Py<PyAny>> {
        let (_,keys)=selected(capabilities,Some(rank))?;
        let registry=self.retained_forwards.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {registry.finish_prepared(keys).await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    /// Bind already imported KV writers to an already imported workspace.
    /// This stores immutable lookup keys in the canonical grant registry; it
    /// creates no resource owner, authorization cache, or alternate lifetime.
    pub(crate) fn bind_workspace_forward_impl(&self,py:Python<'_>,capability:&str,capabilities:&str,rank:u32)->PyResult<()> {
        self.inner.owner().map_err(crate::client::error)?;
        let cap:ProducerAttach=serde_json::from_str(capability).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let key=serde_json::to_string(&cap).unwrap();
        // A tensor workspace may accompany engine-owned KV (or no KV).
        // Nonempty external writers still require this rank's capabilities.
        let caps:Vec<serde_json::Value>=serde_json::from_str(capabilities)
            .map_err(|e|PyValueError::new_err(e.to_string()))?;
        let keys=if caps.is_empty() {Vec::new()} else {selected(capabilities,Some(rank))?.1};
        py.without_gil(|| {
            let mut entries=self.retained_forwards.entries.lock();
            self.retained_forwards.ensure_admission_locked(&entries).map_err(crate::client::error)?;
            let anchor=entries.get(&key).ok_or_else(||PyValueError::new_err("workspace must be prepared before binding"))?;
            if anchor.request_state.is_some() || anchor.external_prepared.is_some() {return Err(PyValueError::new_err("typed workspace cannot acquire a legacy forward binding"));}
            if anchor.busy || anchor.retiring {return Err(NativeBusy::new_err("workspace is active or retiring"));}
            let binding=anchor.binding;
            if anchor.grant.is_none() || keys.contains(&key) {return Err(PyValueError::new_err("workspace requires distinct prepared forward grants"));}
            for key in &keys {
                let entry=entries.get(key).ok_or_else(||PyValueError::new_err("forward grant must be prepared before binding"))?;
                if entry.busy || entry.retiring {return Err(NativeBusy::new_err("forward grant is active or retiring"));}
                if entry.binding!=binding || entry.grant.is_none() {return Err(PyValueError::new_err("forward grant binding does not match workspace"));}
            }
            let anchor=entries.get_mut(&key).unwrap();
            if let Some(previous)=&anchor.forward_keys {
                if previous!=&keys {return Err(PyValueError::new_err("prepared forward binding is immutable"));}
            } else {anchor.forward_keys=Some(keys);}
            Ok(())
        })
    }
    /// Attach prepared framework computation inputs to the canonical workspace.
    /// The opaque payload must contain only independently owned compute tensors,
    /// never DLPack views of this workspace. The adapter supplies this once,
    /// outside the iterative program; native retirement owns its lifetime.
    pub(crate) fn bind_workspace_compute_impl(&self,py:Python<'_>,capability:&str,payload:Py<PyAny>)->PyResult<()> {
        self.inner.owner().map_err(crate::client::error)?;
        let cap:ProducerAttach=serde_json::from_str(capability).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let key=serde_json::to_string(&cap).unwrap();
        let mut entries=self.retained_forwards.entries.lock();
            self.retained_forwards.ensure_admission_locked(&entries).map_err(crate::client::error)?;
        let entry=entries.get_mut(&key).ok_or_else(||PyValueError::new_err("workspace must be prepared before compute binding"))?;
        if entry.request_state.is_some() || entry.external_prepared.is_some() {return Err(PyValueError::new_err("typed workspace cannot acquire a legacy compute payload"));}
        if entry.busy || entry.retiring {return Err(NativeBusy::new_err("workspace is active or retiring"));}
        if entry.grant.is_none() || entry.compute_payload.is_some() || payload.is_none(py) {
            return Err(PyValueError::new_err("workspace compute binding requires a unique nonempty payload"));
        }
        entry.compute_payload=Some(payload);
        Ok(())
    }
    /// Pure local claim of the original owners. No JSON array reconstruction,
    /// MM import or per-grant authorization occurs inside the compute loop.
    pub(crate) fn claim_workspace_forward_impl(&self,py:Python<'_>,capability:&str,ordinal:u32,host:bool,stream:u64)->PyResult<RetainedForwardStep> {
        self.inner.owner().map_err(crate::client::error)?;
        let cap:ProducerAttach=serde_json::from_str(capability).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let key=serde_json::to_string(&cap).unwrap();
        py.without_gil(|| {
            let mut entries=self.retained_forwards.entries.lock();
            self.retained_forwards.ensure_admission_locked(&entries).map_err(crate::client::error)?;
            let anchor=entries.get(&key).ok_or_else(||PyValueError::new_err("workspace has not been prepared or was retired"))?;
            let binding=Binding {ordinal,host,stream,read_only:false};
            // The tensor participant may already be claimed by this compute
            // frame. Its separate KV exclusion is checked below.
            if anchor.retiring || anchor.binding!=binding {return Err(PyValueError::new_err("workspace binding changed or is retiring"));}
            let keys=anchor.forward_keys.clone().ok_or_else(||PyValueError::new_err("workspace forward must be bound before compute"))?;
            for key in &keys {
                let entry=entries.get(key).ok_or_else(||PyValueError::new_err("prepared forward grant was retired"))?;
                if entry.busy || entry.retiring {return Err(NativeBusy::new_err("prepared forward is active or retiring"));}
                if entry.binding!=binding || entry.grant.is_none() {return Err(PyValueError::new_err("prepared forward binding changed"));}
            }
            for key in &keys {entries.get_mut(key).unwrap().busy=true;}
            Ok(RetainedForwardStep {registry:self.retained_forwards.clone(),keys,active:true})
        })
    }
    pub(crate) fn claim_workspace_grant_impl(&self,py:Python<'_>,capability:&str,ordinal:u32,host:bool,stream:u64,read_only:bool)->PyResult<PreparedTensorAccess> {
        let cap:ProducerAttach=serde_json::from_str(capability).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(|| self.retained_forwards.claim_prepared(cap,
            request_binding::ResolvedWorkspaceBinding {ordinal,host,stream,read_only}))
    }
    pub(crate) fn finish_workspace_grants_impl(&self,py:Python<'_>,capabilities:&str)->PyResult<()> {
        let (_,keys)=selected(capabilities,None)?;
        py.without_gil(||block_on(self.retained_forwards.finish_owned(keys)))
            .map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) fn finish_retained_forward_impl(&self,py:Python<'_>,capabilities:&str,rank:u32)->PyResult<()> {
        self.inner.owner().map_err(crate::client::error)?;
        let (_,keys)=selected(capabilities,Some(rank))?;
        py.without_gil(||block_on(self.retained_forwards.finish_owned(keys)))
            .map_err(crate::sequence_cleanup::Failure::into_python)
    }
}
impl Registry {
    fn ensure_admission_locked(&self,_entries:&BTreeMap<String,Entry>)->NativeResult<()> {
        if self.admission_sealed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(DataFlowError::Busy("retained registry admission is sealed for shutdown".into()));
        }
        Ok(())
    }
    /// Writer registration holds this original entries guard until insertion
    /// in workers; shutdown cannot seal between that check and the insertion.
    pub(crate) fn admit_registration_owned(&self)->NativeResult<impl Drop + '_> {
        let entries=self.entries.lock();
        self.ensure_admission_locked(&entries)?;
        Ok(entries)
    }
    /// Seal under the SAME lock as reserve/claim/worker registration. A second
    /// shutdown observes the same native receipt, including its original error.
    /// No Python observer or transport EOF can manufacture a successful fence.
    pub(crate) fn shutdown_owned(self:&Arc<Self>)->PyResult<Arc<crate::endpoint_completion::NativeEndpointCompletion>> {
        self.shutdown_with(|owner|crate::endpoint_completion::NativeEndpointCompletion::submit_owned(async move {
            owner.drain_sealed_owned().await
        }).map(Arc::new))
    }
    fn shutdown_with(self:&Arc<Self>,submit:impl FnOnce(Arc<Self>)->PyResult<Arc<crate::endpoint_completion::NativeEndpointCompletion>>)
        ->PyResult<Arc<crate::endpoint_completion::NativeEndpointCompletion>> {
        let mut receipt=self.shutdown_receipt.lock();
        if let Some(receipt)=receipt.as_ref() {return Ok(receipt.clone());}
        {
            let _entries=self.entries.lock();
            self.admission_sealed.store(true,std::sync::atomic::Ordering::Relaxed);
        }
        let submitted=submit(self.clone())?;
        *receipt=Some(submitted.clone());
        // Submission failure leaves admission sealed but no false receipt;
        // another shutdown retries submission of the original drain.
        drop(receipt);
        Ok(submitted)
    }
    async fn drain_sealed_owned(self:&Arc<Self>)->Result<(),crate::sequence_cleanup::Failure> {
        let keys=self.entries.lock().keys().cloned().collect::<Vec<_>>();
        // This waits accepted preparation, then joins the grants' real native
        // IO fences. A mounted Unknown frame rejects before any retirement.
        self.finish_prepared_owned(keys).await?;
        self.ensure_drained_for_shutdown()?;
        Ok(())
    }
    pub(crate) fn ensure_drained_for_shutdown(&self)->NativeResult<()> {
        // Check the original ledgers without waiting on IO while attached to
        // the numerical thread. Held state between activations is still live.
        let entries=self.entries.try_lock().ok_or_else(||DataFlowError::Busy("retained workspace ledger is active".into()))?;
        if !entries.is_empty() {return Err(DataFlowError::Busy("worker shutdown requires released retained workspaces".into()));}
        drop(entries);
        let workers=self.workers.try_lock().ok_or_else(||DataFlowError::Busy("retained worker ledger is active".into()))?;
        if !workers.is_empty() {return Err(DataFlowError::Busy("worker shutdown requires released retained writers".into()));}
        Ok(())
    }
    fn reserve(
        self: &Arc<Self>,
        caps: Vec<ProducerAttach>,
        keys: Vec<String>,
        binding: Binding,
    ) -> PyResult<(RetainedForwardStep, Vec<(String, ProducerAttach)>)> {
        self.reserve_tracked(caps, keys, binding, &mut Vec::new())
    }
    fn reserve_tracked(
        self: &Arc<Self>, caps: Vec<ProducerAttach>, keys: Vec<String>, binding: Binding,
        created: &mut Vec<(String, Arc<()>)>,
    ) -> PyResult<(RetainedForwardStep, Vec<(String, ProducerAttach)>)> {
        self.reserve_tracked_owned(caps, keys, binding, created).map_err(crate::client::error)
    }
    fn reserve_tracked_owned(
        self: &Arc<Self>,
        caps: Vec<ProducerAttach>,
        keys: Vec<String>,
        binding: Binding,
        created: &mut Vec<(String, Arc<()>)>,
    ) -> NativeResult<(RetainedForwardStep, Vec<(String, ProducerAttach)>)> {
        let missing = {
            let mut entries = self.entries.lock();
            self.ensure_admission_locked(&entries)?;
            for key in &keys {
                if let Some(entry) = entries.get(key) {
                    if entry.busy || entry.retiring {
                        return Err(DataFlowError::Busy(
                            "retained forward is active or retiring".into(),
                        ));
                    }
                    if entry.binding != binding {
                        return Err(DataFlowError::Invalid(
                            "retained forward device or CUDA stream changed".into(),
                        ));
                    }
                }
            }
            let mut missing = Vec::new();
            for (key, cap) in keys.iter().zip(caps) {
                let entry = entries.entry(key.clone()).or_insert_with(|| {
                    let incarnation = Arc::new(());
                    created.push((key.clone(), incarnation.clone()));
                    Entry {
                        incarnation,
                        binding,
                        grant: None,
                        busy: false,
                        preparing: false,
                        retiring: false,
                        forward_keys: None,
                        compute_payload: None,
                        external_prepared: None,
                        request_state: None,
                    }
                });
                entry.busy = true;
                entry.preparing = true;
                if entry.grant.is_none() {
                    missing.push((key.clone(), cap));
                }
            }
            missing
        };
        let step = RetainedForwardStep {
            registry: self.clone(),
            keys,
            active: true,
        };
        Ok((step, missing))
    }
    /// Undo only exact new metadata entries from an unpolled reservation.
    /// Existing entries, replacements and any accepted/imported IO remain owned
    /// by the original Registry; this is never a physical cleanup operation.
    fn rollback_unstarted(&self, created: Vec<(String, Arc<()>)>) {
        let removed = {
            let mut entries = self.entries.lock();
            let mut removed = Vec::new();
            for (key, incarnation) in created {
                let empty = entries.get(&key).is_some_and(|entry| {
                    Arc::ptr_eq(&entry.incarnation, &incarnation)
                        && !entry.busy
                        && !entry.preparing
                        && !entry.retiring
                        && entry.grant.is_none()
                        && entry.forward_keys.is_none()
                        && entry.compute_payload.is_none()
                        && entry.external_prepared.is_none()
                        && entry.request_state.is_none()
                });
                if empty {
                    removed.extend(entries.remove(&key));
                }
            }
            removed
        };
        drop(removed);
    }
    async fn begin(self:&Arc<Self>,caps:Vec<ProducerAttach>,keys:Vec<String>,binding:Binding,workspace:bool,context:forward::Attach)->PyResult<RetainedForwardStep> {
        let (step,missing)=self.reserve(caps,keys,binding)?;
        self.prepare(step,missing,workspace,context).await
    }
    async fn prepare(&self, step:RetainedForwardStep, missing:Vec<(String,ProducerAttach)>, workspace:bool, context:forward::Attach)->PyResult<RetainedForwardStep> {
        self.prepare_owned(step,missing,workspace,context).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    async fn prepare_owned(&self,step:RetainedForwardStep,missing:Vec<(String,ProducerAttach)>,workspace:bool,context:forward::Attach)->Result<RetainedForwardStep,crate::sequence_cleanup::Failure> {
        let (new_keys,new_caps):(Vec<_>,Vec<_>)=missing.into_iter().unzip();
        let results=context.selected_with_error(new_caps,std::convert::identity).await;
        let mut failures=Vec::new();
        {
            let mut entries=self.entries.lock();
            for (key,result) in new_keys.into_iter().zip(results) {
                match result {
                    Ok(grant)=>entries.get_mut(&key).unwrap().grant=Some(grant),
                    Err(error)=>failures.push(error.into()),
                }
            }
            for key in &step.keys {
                if let Some(grant)=&entries[key].grant {
                    if workspace {
                        if let Err(error)=grant.prepare_checkpoints_owned() {failures.push(error.into());}
                    }
                    if let Err(error)=grant.authorize_owned() {failures.push(error.into());}
                }
            }
        }
        // All accepted imports stay on their exact original Entries on error.
        crate::sequence_cleanup::Failure::combine("workspace preparation failed",failures,false)?;
        Ok(step)
    }
    async fn finish_prepared(self:&Arc<Self>,keys:Vec<String>)->PyResult<()> {
        self.finish_prepared_owned(keys).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    async fn finish_prepared_owned(self:&Arc<Self>,keys:Vec<String>)->Result<(),crate::sequence_cleanup::Failure> {
        // A cancelled Python observer can arrive before native preparation
        // finishes. Wait only for that owned IO, never for an active compute
        // claim (which remains an explicit caller error in finish()).
        loop {
            let changed=self.changed.notified();
            let mut changed=std::pin::pin!(changed);
            changed.as_mut().enable();
            let preparing={let entries=self.entries.lock();keys.iter().any(|key|entries.get(key).is_some_and(|entry|entry.preparing))};
            if !preparing {break;}
            changed.await;
        }
        self.finish_owned(keys).await
    }
    async fn finish_owned(self:&Arc<Self>,keys:Vec<String>)->Result<(),crate::sequence_cleanup::Failure> {
        let grants={
            let mut entries=self.entries.lock();
            for key in &keys {if entries.get(key).is_some_and(|e|e.busy || e.forward_keys.as_ref().is_some_and(|keys|keys.iter().any(|key|entries.get(key).is_some_and(|e|e.busy)))) {
                return Err(DataFlowError::Busy("cannot retire an active compute step".into()).into());
            }}
            // A locally completed kernel is insufficient: the original
            // framed transport must finish all-rank agreement before its
            // projection can be detached. Unknown cannot be dropped/ACKed.
            for key in &keys {if let Some(geometry)=entries.get(key).and_then(|entry|entry.external_prepared.as_ref()) {
                geometry.ensure_frame_retirement_owned()?;
            }}
            let mut grants=Vec::new();
            for key in &keys {if let Some(entry)=entries.get_mut(key) {
                entry.busy=true;entry.retiring=true;
                grants.push((key.clone(),entry.grant.clone(),entry.binding));
            }}
            grants
        };
        if grants.is_empty() {
            return Ok(());
        }
        let grant_keys:Vec<String>=grants.iter().map(|(key,_,_)|key.clone()).collect();
        let owner=self.clone();
        let (resolver,completion)=omni_native_runtime::promise::promise();
        // Detach grant retirement onto a background task so cancelling/dropping
        // the caller Future never leaves entry.busy=true wedged forever.
        omni_native_runtime::task::Task::spawn_background(async move {
            let outcome=omni_native_runtime::task::catch_unwind(async {
                let mut failures=Vec::new();
                // Independent grants carry their own recorded stream and physical fence.
                // Join every result before reporting failure; no sibling IO is abandoned.
                let results=omni_native_runtime::task::collect_bounded(grants.into_iter().map(|(key,grant,binding)|async move {
                    let result=match grant {Some(grant)=>grant.retire_retained_owned(binding.host,binding.stream).await,None=>Ok(())};
                    (key,result)
                }),std::num::NonZeroUsize::new(4).unwrap()).await;
                for (key,result) in results {
                    let (removed,retired_grant)={
                        let mut entries=owner.entries.lock();
                        match result {
                            Ok(())=> {
                                // Keep a mounted request's existing Registry anchor
                                // until its whole terminal cohort has really drained.
                                if entries.get(&key).is_some_and(|entry|entry.request_state.is_some()) {
                                    if let Some(entry)=entries.get_mut(&key) {
                                        entry.busy=false;
                                        (None,entry.grant.take())
                                    } else {
                                        (None,None)
                                    }
                                }else{(entries.remove(&key),None)}
                            },
                            Err(error)=> {
                                if let Some(entry)=entries.get_mut(&key) {
                                    entry.busy=false;
                                }
                                failures.push(error.into());
                                (None,None)
                            },
                        }
                    };
                    // compute_payload/Python and grant finalizers run outside the lock.
                    drop(removed);drop(retired_grant);
                }
                crate::sequence_cleanup::Failure::combine("workspace retirement failed",failures,false)
            }).await;
            let final_result=match outcome {
                Ok(res)=>res,
                Err(_)=>{
                    let mut entries=owner.entries.lock();
                    for key in &grant_keys {
                        if let Some(entry)=entries.get_mut(key) {
                            entry.busy=false;
                        }
                    }
                    Err(DataFlowError::Quarantined("workspace retirement panicked".into()).into())
                }
            };
            owner.changed.notify_waiters();
            resolver.resolve(final_result);
        });
        completion.await.unwrap_or_else(|| {
            Err(DataFlowError::Quarantined("workspace retirement task disappeared".into()).into())
        })
    }
}

/// One compute use of an already-imported workspace. Claim never performs IO
/// or imports a missing grant. Terminal release rejects an active claim.
#[pyclass]
pub struct PreparedTensorAccess {step:RetainedForwardStep,grant:NativeGrant}
impl PreparedTensorAccess {
    pub(crate) fn check_endpoint_completion(&self,grant:&NativeGrant)->PyResult<()> {
        if !self.step.active {return Err(PyValueError::new_err("workspace compute use has finished"));}
        if !self.grant.endpoint_same_owner(grant) {return Err(PyValueError::new_err("workspace completion grant changed"));}
        let entries=self.step.registry.entries.lock();
        if !entries.contains_key(&self.step.keys[0]) {return Err(PyValueError::new_err("workspace was retired"));}
        Ok(())
    }
    pub(crate) fn seal_endpoint_failure(&self) {self.step.seal_endpoint_failure();}
    pub(crate) fn take_endpoint_completion(&mut self)->PyResult<(RetainedForwardStep,NativeGrant,bool)> {
        if !self.step.active {return Err(PyValueError::new_err("workspace compute use has finished"));}
        let host={
            let entries=self.step.registry.entries.lock();
            entries.get(&self.step.keys[0]).ok_or_else(||PyValueError::new_err("workspace was retired"))?.binding.host
        };
        // Move the only active exclusion. Python aliases become inactive;
        // cloning its grant Arc alone cannot release or duplicate this step.
        let empty=RetainedForwardStep {registry:self.step.registry.clone(),keys:vec![],active:false};
        Ok((std::mem::replace(&mut self.step,empty),self.grant.clone(),host))
    }
}
#[pymethods]
impl PreparedTensorAccess {
    #[getter] pub(crate) fn grant(&self)->PyResult<NativeGrant> {
        if !self.step.active {return Err(PyValueError::new_err("workspace compute use has finished"));}
        Ok(self.grant.clone())
    }
    #[getter] pub(crate) fn compute_payload(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if !self.step.active {return Err(PyValueError::new_err("workspace compute use has finished"));}
        let entries=self.step.registry.entries.lock();
        let entry=entries.get(&self.step.keys[0]).ok_or_else(||PyValueError::new_err("workspace was retired"))?;
        entry.compute_payload.as_ref().map(|payload|payload.clone_ref(py))
            .ok_or_else(||PyValueError::new_err("workspace compute layout was not prepared"))
    }
    fn finish(&mut self,py:Python<'_>) {py.without_gil(||self.step.release());}
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;
    #[test]
    fn simultaneous_shutdown_observers_share_original_native_receipt() {
        let registry=Arc::new(Registry::default());
        let gate=Arc::new(std::sync::Barrier::new(3));
        let observers=(0..2).map(|_| {
            let registry=registry.clone();let gate=gate.clone();
            std::thread::spawn(move ||{gate.wait();registry.shutdown_owned().unwrap()})
        }).collect::<Vec<_>>();
        gate.wait();
        let mut replies=observers.into_iter().map(|observer|observer.join().unwrap());
        let first=replies.next().unwrap();let second=replies.next().unwrap();
        assert!(Arc::ptr_eq(&first,&second));
        let outcome=block_on(first.observe_owned()).unwrap();
        assert!(!outcome.unconfirmed_owned());outcome.result_owned().unwrap();
        assert!(registry.admit_registration_owned().is_err());
        assert!(registry.reserve_tracked_owned(vec![],vec![],Binding {
            ordinal:0,host:true,stream:0,read_only:false},&mut vec![]).is_err());
    }
    #[test]
    fn rejected_shutdown_submission_stays_sealed_and_retry_has_no_false_receipt() {
        let registry=Arc::new(Registry::default());
        let rejected=registry.shutdown_with(|_|Err(PyValueError::new_err("native submission rejected")));
        assert!(rejected.is_err());
        assert!(registry.shutdown_receipt.lock().is_none());
        assert!(registry.admit_registration_owned().is_err());
        let receipt=registry.shutdown_owned().unwrap();
        block_on(receipt.observe_owned()).unwrap().result_owned().unwrap();
        assert!(Arc::ptr_eq(&receipt,&registry.shutdown_owned().unwrap()));
    }
    #[test]
    fn accepted_preparation_remains_in_sealed_drain_until_exact_exclusion_finishes() {
        let registry=Arc::new(Registry::default());let key="accepted-before-seal".to_string();
        registry.entries.lock().insert(key.clone(),Entry {incarnation:Arc::new(()),
            binding:Binding {ordinal:0,host:true,stream:0,read_only:false},grant:None,
            busy:true,preparing:true,retiring:false,forward_keys:None,compute_payload:None,
            external_prepared:None,request_state:None});
        let mut preparation=RetainedForwardStep {registry:registry.clone(),keys:vec![key.clone()],active:true};
        let shutdown=registry.shutdown_owned().unwrap();
        // The original exclusion may complete after sealing; a fresh claim
        // cannot enter meanwhile. The native drain waits that exact exclusion.
        assert!(registry.admit_registration_owned().is_err());
        assert!(registry.entries.lock().contains_key(&key));
        preparation.release();
        block_on(shutdown.observe_owned()).unwrap().result_owned().unwrap();
        assert!(registry.entries.lock().is_empty());
    }
}
