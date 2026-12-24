//! Role-level graph ownership, shared by native ingress and Python SDK adapters.
//! A cancellation receipt is distinct from physical engine/resource drain.
use crate::execution::ControlFlowEngine;
use crate::protocol::RequestKey;
use crate::roles::{cancel_coordinator::{clamp_cancel_drain_timeout_s, CancelSpec}, hooks::ActiveCancelInterfaces,
    lease_boundary::RoleLeaseBoundary, service::RoleAdmission};
use crate::support::promise::Promise;
use crate::{Error, Result};
use omni_flow_data_flow_v2::sdk::bridge::ClientBridge;
use std::sync::{Arc, Mutex};

pub(crate) struct CancelCallbackHold(Vec<Arc<crate::execution::GraphCallContext>>);
impl CancelCallbackHold {
    pub(crate) fn has_contexts(&self) -> bool { !self.0.is_empty() }
    pub(crate) fn generations(&self) -> Vec<String> {
        let mut generations = self.0.iter().map(|context|context.physical_generation().to_owned()).collect::<Vec<_>>();
        generations.sort();generations.dedup();generations
    }
    /// Capture physical receipts from the exact contexts held before the hook.
    /// Called after the hook's real completion while its hold still protects
    /// these generations. Never look them up again using an external name.
    pub(crate) fn physical_drain(&self, reason: &str) -> OriginFuture<()> {
        let owners = self.0.clone();
        let completions = owners.iter().map(|context| {
            context.cancel(reason);
            if context.is_remote() { context.close_remote_physical() }
            else { context.wait_drained() }
        }).collect::<Vec<_>>();
        Box::pin(async move {
            let _owners = owners;
            let mut failures = vec![];
            for completion in completions {
                match completion.await {
                    Some(Ok(())) => {},
                    Some(Err(error)) => failures.push(error.to_string()),
                    None => failures.push("original endpoint drain owner stopped".into()),
                }
            }
            if failures.is_empty() { Ok(()) }
            else { Err(Error::Runtime(failures.join("; "))) }
        })
    }
}
impl Drop for CancelCallbackHold {
    fn drop(&mut self) {
        for context in &self.0 {
            context.release_cancel_callback();
        }
    }
}

#[derive(Default)]
struct EngineBindings {engines:Vec<ControlFlowEngine>,native_borrows:usize}
struct NativeEngineBindings {owner:Arc<Mutex<EngineBindings>>}
impl Drop for NativeEngineBindings {fn drop(&mut self) {self.owner.lock().unwrap().native_borrows-=1;}}
#[derive(Clone)]
pub struct LocalGraphControl {
    pub admission: RoleAdmission,
    pub active: ActiveCancelInterfaces,
    pub leases: RoleLeaseBoundary,
    pub client: Option<ClientBridge>,
    engines: Arc<Mutex<EngineBindings>>,
    _native_engine_bindings:Option<Arc<NativeEngineBindings>>,
    pub fence_adapter: Option<Arc<dyn Fn(RequestKey,String)->OriginFuture<()> + Send + Sync>>,
    native_only: bool,
}
impl LocalGraphControl {
    pub fn native_snapshot(&self) -> Result<Self> {
        if self.native_only {return Ok(self.clone());}
        if self.fence_adapter.is_some() { return Err(Error::Protocol("native cancellation cannot export an unverified fence adapter".into())); }
        self.active.execution_contract().require_native_framework("native cancel membership", false).map_err(Error::Protocol)?;
        if let Some(client) = &self.client { client.require_native_framework("native cancel resources", false).map_err(Error::Protocol)?; }
        let leases=self.leases.native_snapshot()?;
        let guard={let mut bindings=self.engines.lock().unwrap();bindings.native_borrows+=1;
            Arc::new(NativeEngineBindings {owner:self.engines.clone()})};
        Ok(Self { admission: self.admission.clone(), active: self.active.clone(), leases,
            client: self.client.clone(), engines:self.engines.clone(),_native_engine_bindings:Some(guard),
            fence_adapter: None, native_only: true })
    }
    pub fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        use omni_native_runtime::service_abi::ExecutionContract;
        let mut effects = if self.native_only { ExecutionContract::NATIVE } else { ExecutionContract::UNVERIFIED };
        effects = effects.union(self.leases.execution_contract()).union(self.active.execution_contract());
        if self.fence_adapter.is_some() { effects = effects.union(ExecutionContract::UNVERIFIED); }
        if let Some(client) = &self.client { effects = effects.union(client.execution_contract()); }
        effects
    }
    fn validate_native_request(&self, request: &RequestKey) -> Result<()> {
        if !self.native_only { return Ok(()); }
        self.leases.validate_native_request(request)?;
        let engines = self.engines.lock().unwrap().engines.clone();
        if engines.iter().filter_map(|engine|engine.context_for_request(request)).any(|context|!context.is_native_execution()) {
            return Err(Error::Protocol("native cancellation cannot execute cleanup for a mixed SDK request scope".into()));
        }
        Ok(())
    }
    pub fn new(admission: RoleAdmission, active: ActiveCancelInterfaces,
               leases: RoleLeaseBoundary, client: Option<ClientBridge>) -> Self {
        Self { admission, active, leases, client, engines: Arc::new(Mutex::new(EngineBindings::default())), _native_engine_bindings:None, fence_adapter:None, native_only:false }
    }
    pub fn add_engine(&self, engine: ControlFlowEngine)->Result<()> {
        let mut bindings=self.engines.lock().unwrap();
        if bindings.engines.iter().any(|current|current.same_owner(&engine)) {return Ok(());}
        if bindings.native_borrows>0 {return Err(Error::Protocol("native graph export freezes local engine bindings".into()));}
        bindings.engines.push(engine);Ok(())
    }
    pub fn native_scope(&self,request:&RequestKey)->Result<Vec<crate::execution::engine::NativeEngineScope>> {
        if !self.native_only {return Err(Error::Protocol("native request scope requires an exported graph binding".into()));}
        let engines=self.engines.lock().unwrap().engines.clone();
        engines.iter().map(|engine|engine.native_request_scope(request)).collect()
    }
    pub fn requests(&self, session: &str, gc: Option<&str>) -> Vec<RequestKey> {
        let mut requests = self.admission.request_keys(session, gc);
        requests.extend(self.active.requests(session, gc));
        requests.sort_by(|a,b| a.gc_id().cmp(b.gc_id()));
        requests.dedup();
        requests
    }
    /// Seal new business admission without interrupting an existing forward.
    /// Cancellation hooks may need its live business state before physical abort.
    pub fn fence_admission(&self, request: &RequestKey, reason: &str) {
        self.active.mark_cancelled_reason(request, reason);
        self.admission.cancel_pending(request);
    }
    pub(crate) fn hold_cancel_callback(&self, request: &RequestKey) -> Result<CancelCallbackHold> {
        self.validate_native_request(request)?;
        let mut hold = CancelCallbackHold(Vec::new());
        let engines = self.engines.lock().unwrap().engines.clone();
        for engine in engines {
            if let Some(context) = engine.context_for_request(request) {
                if context.retain_cancel_callback()? { hold.0.push(context); }
            }
        }
        Ok(hold)
    }
    /// A registered business hook can retain state between activations. Run it
    /// even with empty membership, then fence the original physical resources.
    pub async fn invoke_cancel_hook(&self, binding:&crate::extensions::CancelBinding,
        context:&crate::roles::cancellation::InterfaceCancelContext,
        timeout:std::time::Duration)->Result<crate::roles::cancellation::HookResult> {
        // Keep the engine outcome and resources open while the business hook
        // aborts its backend. A resulting backend exception must not settle the
        // request before the explicit cancellation reason is fenced below.
        let _hold = self.hold_cancel_callback(&context.request)?;
        self.fence_admission(&context.request,&context.reason);
        if binding.callback.cancel_forward_before_cleanup() {
            // Join-capable native cleanup must not wait for an output ACK from
            // a forward that has not been signalled. The callback hold above
            // keeps resource retirement behind its actual completion.
            self.cancel_forward(&context.request,&context.reason);
        }
        let result=binding.invoke(self.active.context(context),timeout).await;
        // Hook failure does not waive the MM fence. Default business hooks
        // still run before forward cancellation, preserving their live state.
        let fence_result = self.fence(&context.request,&context.reason).await;
        match (result, fence_result) {
            (Ok(hook), Ok(())) => Ok(hook),
            (Err(hook_err), Ok(())) => Err(hook_err),
            (Ok(_), Err(fence_err)) => Err(fence_err),
            (Err(hook_err), Err(fence_err)) => Err(Error::Runtime(format!(
                "{hook_err}; fence failed: {fence_err}"
            ))),
        }
    }
    fn cancel_forward(&self,request:&RequestKey,reason:&str) {
        let engines = self.engines.lock().unwrap().engines.clone();
        for engine in engines {
            if let Some(context) = engine.context_for_request(request) {
                if self.native_only && !context.is_native_execution() {continue;}
                context.cancel(reason);
            }
        }
    }
    pub async fn fence(&self, request: &RequestKey, reason: &str) -> Result<()> {
        self.validate_native_request(request)?;
        // Business admission observes the cancellation marker immediately. Fix
        // the graph outcome first, before that observer or resource IO can
        // complete an activation with a cancellation exception. Physical drain
        // still belongs to cancel()/the graph owner and is joined below.
        // Stop MM capacity waits here; completed data keeps its publication
        // authority until the original compute/resource finalizers retire it.
        self.cancel_forward(request,reason);
        self.fence_admission(request, reason);
        if let Some(client) = &self.client {
            client.interrupt_capacity_waits(request.gc_id(), Some(request.session_id())).await
                .map_err(|error| Error::Runtime(error.to_string()))?;
        } else if let Some(adapter)=&self.fence_adapter {
            adapter(request.clone(),reason.into()).await?;
        }
        Ok(())
    }
    pub async fn cancel(&self, spec: CancelSpec) -> Result<()> {
        let mut requests = self.requests(&spec.session_id, spec.gc_id.as_deref());
        if requests.is_empty() {
            if let Some(gc) = &spec.gc_id { requests.push(RequestKey::new(&spec.session_id, gc)?); }
        }
        // Freeze context/lease owners before fencing. No native lock crosses IO.
        let engines = self.engines.lock().unwrap().engines.clone();
        let mut contexts = Vec::new();
        let mut leases = Vec::new();
        let mut errors = Vec::new();
        for request in &requests {
            if let Err(error) = self.validate_native_request(request) {
                // Do not enter an ordinary SDK callback. Continue draining all
                // scopes admitted by this native view before reporting mixed mode.
                errors.push(error.to_string());
                continue;
            }
            let uncommitted = !self.admission.context_committed(request);
            if let Err(error) = self.fence(request, &spec.reason).await { errors.push(error.to_string()); }
            if uncommitted { leases.push(self.leases.finish(request)); }
            for engine in &engines {
                if let Some(context) = engine.context_for_request(request) {
                    if self.native_only && !context.is_native_execution() {continue;}
                    context.cancel(&spec.reason);
                    // Remote contexts retain their reducer until retirement.
                    // Cancellation alone only schedules the idle TTL; joining
                    // wait_drained would otherwise wait that timer (30 s).
                    contexts.push(if context.is_remote() {
                        context.close_remote_physical()
                    } else {
                        context.wait_drained()
                    });
                }
            }
        }
        if spec.wait {
            let budget_s = clamp_cancel_drain_timeout_s(spec.timeout_s);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(budget_s);
            drain_bounded(contexts, deadline, budget_s, "engine drain", &mut errors).await;
            drain_bounded(leases, deadline, budget_s, "lease drain", &mut errors).await;
        }
        if errors.is_empty() { Ok(()) } else { Err(Error::Runtime(errors.join("; "))) }
    }
}

async fn drain_bounded(
    promises: Vec<Promise<Result<()>>>,
    deadline: std::time::Instant,
    budget_s: f64,
    label: &str,
    errors: &mut Vec<String>,
) {
    for mut completion in promises {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            errors.push(format!("{label} timed out after {budget_s:.1}s"));
            break;
        }
        let outcome = match omni_native_runtime::io::timeout_future(remaining, &mut completion) {
            Ok(timed) => match timed.await {
                Ok(result) => result,
                Err(_) => {
                    errors.push(format!("{label} timed out after {budget_s:.1}s"));
                    continue;
                }
            },
            Err(_) => completion.await,
        };
        match outcome {
            Some(Ok(())) => {}
            Some(Err(error)) => errors.push(error.to_string()),
            None => errors.push(format!("{label} owner stopped")),
        }
    }
}

use crate::execution::{GraphCallHandle, invocation::CancellationToken};
use crate::runtime::models::Fields;
use crate::roles::{cancel_coordinator::CancelCoordinator, resources::RequestResourceCoordinator};
use std::{future::Future, pin::Pin};
pub type OriginFuture<T> = Pin<Box<dyn Future<Output=Result<T>> + Send>>;

/// Only actual payload/provider boundaries are embedding-specific. Ordering,
/// cancellation, admission and physical rollback are owned by GraphStartPlan.
pub trait OriginBinding: Send + Sync + 'static {
    fn verify(&self) -> OriginFuture<()>;
    /// Explicit native/worker setup runs before any source activation. This is
    /// part of the original engine initialization and rollback fence.
    fn context_setup(&self) -> Option<crate::execution::engine::ContextInitialization> { None }
    /// True when `prepare()` already executed the request's async initialization
    /// (such as native MM `begin_request`), avoiding duplicate initialization.
    fn request_initialized_in_prepare(&self) -> bool { false }
    fn execution_transport(&self) -> Option<Arc<dyn crate::execution::ExecutionTransport>> { None }
    fn native_execution(&self) -> Option<Arc<crate::execution::engine::NativeExecutionBindings>> { None }
    fn register(&self, request: RequestKey, remove: bool) -> OriginFuture<()>;
    fn prepare(&self, request: RequestKey, cancel: CancellationToken) -> OriginFuture<(Vec<Fields>, Fields)>;
    fn rollback(&self, request: RequestKey) -> OriginFuture<()>;
    /// Pure native observation of this start's physical rollback, after the
    /// original Context, provider and registry operations have all joined.
    /// Business startup failure is independent of this cleanup receipt.
    fn cleanup_observed(&self, _receipt: Result<()>) {}
}
#[derive(Clone)]
pub struct GraphStartPlan {
    pub graph_id: String,
    pub graph_call: String,
    pub engine: ControlFlowEngine,
    pub local: LocalGraphControl,
    pub resources: RequestResourceCoordinator,
    pub cancellation: CancelCoordinator,
    pub serialization: Option<Arc<super::session_serial::SessionSerial>>,
    pub probe: Option<(Arc<dyn crate::roles::service::admission_probe::AdmissionProbe>,std::time::Duration)>,
}
pub fn cancelled_error() -> Error {
    Error::Business { exception_type: "CancelledError".into(),
        message: "graph call cancelled before admission completed".into(), traceback: String::new() }
}
fn check_cancelled(token:&CancellationToken) -> Result<()> {
    if token.is_cancelled() { Err(cancelled_error()) } else { Ok(()) }
}
impl GraphStartPlan {
    /// This future must be spawned as an owned operation by the caller. An
    /// observer may request cancellation but may not drop the physical body.
    pub async fn start(&self, request:RequestKey, token:CancellationToken,
        binding:Arc<dyn OriginBinding>, cancel_pre_call:bool) -> Result<GraphCallHandle> {
        self.start_captured(request,token,binding,cancel_pre_call,Arc::new(Mutex::new(None))).await
    }
    /// The ticket and initialization share the original context capture. A
    /// pending start must never resolve a predecessor by its external name.
    pub(crate) async fn start_captured(&self, request:RequestKey, token:CancellationToken,
        binding:Arc<dyn OriginBinding>, cancel_pre_call:bool,
        engine_owner:Arc<Mutex<Option<Arc<crate::execution::GraphCallContext>>>>) -> Result<GraphCallHandle> {
        let diagnostic=crate::observability::first_output::FirstOutput::new("origin",&request);
        let mut reservation = None;
        let mut serial_guard = None;
        let mut registration_attempted = false;
        // This only distinguishes the pre-admission window, where prepare has
        // not run and this start owns no MM work. It is not an MM-generation
        // receipt; admitted preparation retains its existing physical fence.
        let reservation_owned=Arc::new(std::sync::atomic::AtomicBool::new(false));
        let admitted = self.local.admission.clone();
        let key = request.clone();
        let reserved=reservation_owned.clone();
        let _cancel_admission = token.subscribe(Arc::new(move || {
            if reserved.load(std::sync::atomic::Ordering::Acquire) {admitted.cancel_pending(&key);}
        }));
        let result = {
        let body = crate::support::task::catch_result(async {
            check_cancelled(&token)?;
            binding.verify().await?;
            diagnostic.mark("verified");
            check_cancelled(&token)?;
            if cancel_pre_call {
                for prior in self.local.admission.prior_requests(&request) {
                    let receipt=self.cancellation.cancel(CancelSpec {release_session:false,
                        session_id:prior.session_id().into(), gc_id:Some(prior.gc_id().into()),
                        cancel_id:crate::roles::service::new_gc_id("cancel",prior.session_id())?,
                        reason:"cancel_pre_call".into(), timeout_s:30., wait:true,
                    }).await?;
                    receipt.checked_drained_targets()?;
                    check_cancelled(&token)?;
                }
            }
            if let Some(serialization) = &self.serialization {
                serial_guard = Some(serialization.acquire(request.session_id(), &token).await?);
                check_cancelled(&token)?;
            }
            let (owned, ready) = if let Some((probe,interval))=&self.probe {
                self.local.admission.admit_with_probe_reserved(request.clone(),self.graph_id.clone(),probe.clone(),*interval)
            } else {self.local.admission.admit_reserved(request.clone(),self.graph_id.clone())};
            reservation = owned;
            reservation_owned.store(reservation.is_some(),std::sync::atomic::Ordering::Release);
            // Cancellation can precede insertion into the admission ledger.
            if reservation.is_some() && token.is_cancelled() { self.local.admission.cancel_pending(&request); }
            ready.await.ok_or_else(||Error::Runtime("origin admission owner stopped".into()))??;
            check_cancelled(&token)?;
            diagnostic.mark("admitted");
            registration_attempted = true;
            binding.register(request.clone(),false).await?;
            self.local.active.observe_active(&request);
            diagnostic.mark("registered");
            check_cancelled(&token)?;
            // This is an observation, unlike provider/MM owned preparation.
            tokio::select! {biased;
                _ = token.when_cancelled() => return Err(cancelled_error()),
                value = self.resources.wait_session_releases(request.session_id()) => value?,
            }
            let (inputs,meta) = binding.prepare(request.clone(),token.clone()).await?;
            diagnostic.mark("prepared");
            check_cancelled(&token)?;
            let handle = self.engine.start_graph_call_prepared_owned(request.clone(),&self.graph_call,
                inputs,meta,true,crate::execution::engine::ContextSetup {
                    retain_results: true,
                    skip_async_initializer: binding.request_initialized_in_prepare(),
                    execution_transport: binding.execution_transport(),
                    native_execution: binding.native_execution(),
                    callback: binding.context_setup(),
                },Some(engine_owner.clone())).await?;
            diagnostic.mark("engine_started");
            let context = handle.context.clone();
            let _cancel_context = token.subscribe(Arc::new(move ||context.cancel("origin start cancelled")));
            if !handle.wait_started().await || token.is_cancelled() { return Err(cancelled_error()); }
            diagnostic.mark("source_started");
            Ok(handle)
        },"origin binding panicked");
        tokio::pin!(body);
        tokio::select! {biased;
            result = &mut body => result,
            _ = token.when_cancelled() => {
                // Wake pending MM/provider operations, then join their physical
                // future. A lost observer never releases capacity early.
                // Fence completion may depend on the initializer advancing.
                // Keep both physical futures polled under the existing owner.
                let fence=async {
                    if reservation_owned.load(std::sync::atomic::Ordering::Acquire) {
                        self.local.fence(&request,"origin start cancelled").await
                    } else {Ok(())}
                };
                let (fence, finished) = tokio::join!(biased; fence, body.as_mut());
                match (finished, fence) {
                    (_,Err(error)) => Err(error),
                    (Ok(handle),Ok(())) => {handle.request_cancel("origin start cancelled");Err(cancelled_error())},
                    (Err(error),Ok(())) => Err(error),
                }
            }
        }
        };
        match result {
            Ok(handle) => {
                if let Some(guard) = serial_guard.take() {
                    let physical = handle.clone();
                    crate::support::task::Task::spawn_background(async move {
                        let _ = physical.wait_physical().await;
                        drop(guard);
                    });
                }
                Ok(handle)
            },
            Err(original) => {
                let mut errors = Vec::new();
                let context = engine_owner.lock().unwrap().take();
                let mut engine_owned_cleanup = false;
                if let Some(context) = context {
                    engine_owned_cleanup = context.owns_initialization_cleanup();
                    // An aborted initializer already transferred cleanup to
                    // its rollback owner. Re-entering graph cancellation would
                    // publish into an execution context that has been removed.
                    if let Err(error) = drain_graph_context(context, "origin initialization failed").await {
                        errors.push(error.to_string());
                    }
                }
                if !engine_owned_cleanup && reservation.is_some() {
                    if let Err(error)=crate::support::task::catch_result(async {binding.rollback(request.clone()).await},"origin rollback panicked").await {errors.push(error.to_string());}
                }
                if let Some(grant)=reservation {
                    if errors.is_empty() {self.local.admission.abort_uncommitted_owned(&request,Some(grant.generation));}
                    else {self.resources.quarantine(&request,errors.join("; "));}
                }
                if registration_attempted {
                    if let Err(error)=crate::support::task::catch_result(async {binding.register(request.clone(),true).await},"origin unregister panicked").await {errors.push(error.to_string());}
                }
                drop(serial_guard.take());
                drop(_cancel_admission);
                let physical=if errors.is_empty() {Ok(())} else {Err(Error::Runtime(errors.join("; ")))};
                // This is a native receipt observer, never a Python callback
                // or another owner. A broken observer must not erase the
                // causal business/cleanup errors or fabricate success.
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(||binding.cleanup_observed(physical))).is_err() {
                    errors.push("origin cleanup observer panicked".into());
                }
                // Cleanup may fence admission and cancel the same origin token.
                // That physical rollback signal must not replace the causal
                // startup error. Requested cancellation already arrives as a
                // typed cancellation result from the body above.
                if errors.is_empty() {Err(original)}
                else {Err(Error::Runtime(format!("{original}; origin rollback: {}",errors.join("; "))))}
            }
        }
    }
}

/// Actual user result/notification callbacks; no Python consumer task owns
/// timeout, ACK, filtering or the terminal physical fence.
pub trait ResultBinding: Send + Sync + 'static {
    fn result(&self, envelope:crate::protocol::ResultEnvelope, cancel:CancellationToken)->OriginFuture<bool>;
    fn cancelled(&self)->OriginFuture<()>;
}
pub async fn consume_graph(handle:GraphCallHandle, token:CancellationToken,
    binding:Arc<dyn ResultBinding>, timeout:Option<std::time::Duration>)->Result<()> {
    use crate::roles::models::ResultStreamGuard;
    let mut cancelled=false;
    let result = {
    let body=async {
        let mut guard=ResultStreamGuard::default();
        let mut index=0;
        let mut interrupted=false;
        // Reuse one loop-scoped child token for non-terminal frames instead of
        // allocating a fresh CancellationToken and two subscriptions per frame.
        let non_terminal_token=CancellationToken::default();
        let observer_signal=non_terminal_token.clone();
        let _observer_cancel=token.subscribe(Arc::new(move ||observer_signal.cancel()));
        let graph_signal=non_terminal_token.clone();
        let _graph_cancel=handle.context.cancellation_token().subscribe(Arc::new(move ||graph_signal.cancel()));
        loop {
            handle.context.acknowledge_results(index)?;
            let next=tokio::select! {biased;
                _=token.when_cancelled()=>{cancelled=true;interrupted=true;break;},
                next=handle.next_result(index)=>next.ok_or_else(||Error::Runtime("graph result owner stopped".into()))?,
            };
            let Some(envelope)=next else {break;};
            guard.observe(envelope.kind)?;
            // Cancellation is a typed terminal outcome. Observe/ACK its frame
            // here, then notify the cancellation callback only after the same
            // physical drain used by explicit client interruption.
            if envelope.kind == crate::protocol::ResultKind::Error
                && envelope.data.get("cancelled") == Some(&serde_json::Value::Bool(true)) {
                cancelled=true;
                index+=1;
                continue;
            }
            let terminal=envelope.kind == crate::protocol::ResultKind::SystemFinish;
            if ResultStreamGuard::allow_after_cancel(envelope.kind,cancelled) {
                // A distributed cancel must also interrupt a running business
                // result callback. Keep the stream observer token separate so
                // terminal frames remain observable after graph cancellation.
                let callback_token=if matches!(envelope.kind, crate::protocol::ResultKind::Error | crate::protocol::ResultKind::SystemFinish) {
                    token.clone()
                } else {
                    non_terminal_token.clone()
                };
                match crate::support::task::catch_result(async {binding.result(envelope,callback_token).await},"graph result callback panicked").await {
                    Ok(false) if !terminal=>{cancelled=true;handle.request_cancel("on_result returned false");},
                    Ok(_)=>{},
                    Err(error)=>{
                        let disconnected=matches!(&error, Error::Settled | Error::RpcTimeout(_) | Error::RpcConnection(_)
                            | Error::Sdk {rpc:true,uncertain:false,pending_delivery:false,..}) || matches!(&error,Error::Business {exception_type,..}
                            if ["CancelledError","TimeoutError","ConnectionError","ConnectionResetError","BrokenPipeError"].contains(&exception_type.as_str()));
                        if token.is_cancelled()||disconnected {cancelled=true;interrupted=true;break;}
                        return Err(error);
                    }
                }
            }
            index+=1;
        }
        if interrupted {Ok(())} else {guard.finish()}
    };
    tokio::pin!(body);
    if let Some(timeout)=timeout {
        tokio::select! {biased;
            result=&mut body=>result,
            timer=omni_native_runtime::io::deadline_future(timeout)=>{
                token.cancel();
                handle.request_cancel("graph consumer timeout");
                let result=body.as_mut().await;
                match timer {Ok(())=>result,Err(e)=>Err(Error::Runtime(e.to_string()))}
            }
        }
    } else {body.as_mut().await}
    };
    // The callback body has physically exited before abandoning retained views.
    if cancelled || result.is_err() {handle.request_cancel("graph result consumer stopped");}
    handle.context.close_result_consumer();
    let drained=handle.context.wait_drained().await.ok_or_else(||Error::Runtime("graph drain owner stopped".into()))?;
    // All error paths still join drain. Keep both failures rather than hiding
    // an uncertain release behind a user callback exception.
    let notified=if cancelled {crate::support::task::catch_result(async {binding.cancelled().await},"graph cancel callback panicked").await} else {Ok(())};
    match (result,drained,notified) {
        (Ok(()),Ok(()),Ok(()))=>Ok(()),
        (Err(error),Ok(()),Ok(()))=>Err(error),
        (result,drained,notified)=>Err(Error::Runtime(format!("graph consumption: {result:?}; drain: {drained:?}; cancel callback: {notified:?}"))),
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
pub(crate) async fn drain_graph_context(
    context: Arc<crate::execution::GraphCallContext>,
    reason: &str,
) -> Result<()> {
    if !context.initialization_failed() {
        context.cancel(reason);
        context.close_result_consumer();
    }
    match context.wait_drained().await {
        Some(Ok(())) => Ok(()),
        Some(Err(error)) => Err(error),
        None => Err(Error::Runtime("origin engine drain owner stopped".into())),
    }
}
