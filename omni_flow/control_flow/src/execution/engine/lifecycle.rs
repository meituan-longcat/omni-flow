//! Engine lifecycle operations; shared state is declared in engine.rs.
use super::*;

impl ControlFlowEngine {
    pub fn same_owner(&self,other:&Self)->bool {Arc::ptr_eq(&self.inner,&other.inner)}
    pub fn compiled_graph(&self) -> Arc<CompiledGraph> { self.inner.plan.clone() }
    pub fn native_request_scope(&self,request:&RequestKey)->Result<NativeEngineScope> {
        let mut state=self.inner.state.write().unwrap();
        if !state.accepting {return Err(Error::Runtime("control-flow engine is shut down".into()));}
        if state.contexts.get(request).is_some_and(|context|!context.is_native_execution())
            || state.initialization_rollbacks.values().any(|context|&context.request==request && !context.is_native_execution()) {
            return Err(Error::Protocol("native request scope conflicts with an ordinary SDK context".into()));
        }
        *state.native_scopes.entry(request.clone()).or_default()+=1;
        Ok(NativeEngineScope {owner:Arc::downgrade(&self.inner),request:request.clone()})
    }

    /// Capture executable providers for an explicit native view. Ordinary SDK
    /// callbacks stay independent; diagnostics are shared and remain frozen
    /// until the last captured view is released.
    pub fn native_execution_snapshot(&self) -> Result<Arc<NativeExecutionBindings>> {
        let (initializer, asynchronous, diagnostic, has_probe, has_inbound, inbound_export, diagnostic_guard) = {
            let mut state = self.inner.state.write().unwrap();
            state.native_diagnostic_borrows+=1;
            (self.inner.context_initializer_export.lock().unwrap().clone(),
             self.inner.async_context_initializer_export.lock().unwrap().clone(),
             *self.inner.diagnostic_effects.lock().unwrap(),
             self.inner.cancel_probe.lock().unwrap().is_some(), self.inner.inbound_materializer.lock().unwrap().is_some(),
             self.inner.inbound_export.lock().unwrap().clone(),NativeDiagnosticBinding {owner:Arc::downgrade(&self.inner)})
        };
        diagnostic.require_native_framework("native graph diagnostics", false).map_err(Error::Protocol)?;
        if has_probe { return Err(Error::Protocol("native execution requires an exported cancel probe".into())); }
        let mut effects = ExecutionContract::NATIVE;
        // Capture the payload providers before resource/lifecycle factories.
        // Their configuration lease prevents a concurrent provider replacement
        // from pairing new input ownership with an older cleanup snapshot.
        let inbound=if has_inbound {
            let export=inbound_export.ok_or_else(||Error::Protocol("native execution requires an exported inbound binding".into()))?;
            let (callback,contract)=export()?;
            contract.require_native_framework("native input providers",false).map_err(Error::Protocol)?;
            effects=effects.union(contract);Some(callback)
        }else{None};
        let initializer = initializer.map(|factory|factory()).transpose()?.map(|(callback, contract)| {
            effects = effects.union(contract); callback
        });
        let async_initializer = asynchronous.map(|factory|factory()).transpose()?.map(|(callback, contract)| {
            effects = effects.union(contract); callback
        });
        effects.require_native_framework("native graph initializers", false).map_err(Error::Protocol)?;
        let forwards = self.inner.forwards.native_snapshot()?;
        effects = effects.union(forwards.execution_contract());
        let transport = self.native_transport_snapshot()?;
        if let Some(transport) = &transport { effects = effects.union(transport.execution_contract()); }
        effects.require_native_framework("native graph execution bindings", true).map_err(Error::Protocol)?;
        Ok(Arc::new(NativeExecutionBindings { _diagnostic:diagnostic_guard,initializer, async_initializer, inbound, transport, forwards, effects }))
    }
    pub fn native_transport_snapshot(&self) -> Result<Option<Arc<dyn ExecutionTransport>>> {
        self.inner.transport.clone().map(|transport| transport.native_snapshot()).transpose()
    }
    pub fn seal_execution_contract(&self) -> ExecutionContract {
        self.inner.state.write().unwrap().bindings_sealed = true;
        self.inner.forwards.seal_execution_contract();
        self.execution_contract()
    }
    pub fn execution_contract(&self) -> ExecutionContract {
        let mut effects = {
            let state = self.inner.state.read().unwrap();
            let mut effects = if state.bindings_sealed { ExecutionContract::NATIVE } else { ExecutionContract::UNVERIFIED };
            effects = effects.union(*self.inner.context_initializer_effects.lock().unwrap())
                .union(*self.inner.diagnostic_effects.lock().unwrap());
            if let Some((_, contract)) = &*self.inner.async_context_initializer.lock().unwrap() { effects = effects.union(*contract); }
            // Bare extension callbacks carry no implementation evidence.
            if self.inner.cancel_probe.lock().unwrap().is_some() || self.inner.inbound_materializer.lock().unwrap().is_some() {
                effects = effects.union(ExecutionContract::UNVERIFIED);
            }
            effects
        };
        // Do not invoke provider/user contracts under engine or registry locks.
        effects = effects.union(self.inner.forwards.execution_contract());
        if let Some(transport) = &self.inner.transport { effects = effects.union(transport.execution_contract()); }
        effects
    }
    pub fn max_work_items(&self) -> usize {
        self.inner
            .work_limit
            .load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn set_max_work_items(&self, limit: usize) -> Result<()> {
        if limit == 0 {
            return Err(Error::Protocol("max_work_items must be positive".into()));
        }
        self.inner
            .work_limit
            .store(limit, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub fn scheduler(&self) -> crate::support::gc_scheduler::GCScheduler {
        self.inner.scheduler.lock().unwrap().clone()
    }
    pub fn set_scheduler(
        &self,
        scheduler: crate::support::gc_scheduler::GCScheduler,
    ) -> Result<()> {
        if self.context_count() != 0 {
            return Err(Error::Runtime(
                "scheduler must be configured before requests".into(),
            ));
        }
        let previous = std::mem::replace(&mut *self.inner.scheduler.lock().unwrap(), scheduler);
        drop(previous);
        Ok(())
    }
    pub fn set_cancel_probe(
        &self,
        probe: Arc<dyn Fn(&RequestKey) -> Result<bool> + Send + Sync>,
    ) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if state.bindings_sealed || !state.contexts.is_empty() {
            return Err(Error::Runtime(
                "cancel probe must be configured before requests".into(),
            ));
        }
        let previous = self.inner.cancel_probe.lock().unwrap().replace(CancelProbe::Sync(probe));
        drop(state);
        drop(previous);
        Ok(())
    }
    pub fn set_async_cancel_probe(&self, probe: AsyncCancelProbe) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if state.bindings_sealed || !state.contexts.is_empty() {
            return Err(Error::Runtime("cancel probe must be configured before requests".into()));
        }
        let previous = self.inner.cancel_probe.lock().unwrap().replace(CancelProbe::Async(probe));
        drop(state);
        drop(previous);
        Ok(())
    }
    pub fn initialization_flights(&self) -> Value {
        let contexts = self
            .inner
            .state
            .read()
            .unwrap()
            .contexts
            .values()
            .cloned()
            .collect::<Vec<_>>();
        Value::Array(
            contexts
                .into_iter()
                .filter_map(|context| {
                    (!context.initialization.0.lock().unwrap().done).then(|| {
                        json!({
                            "request":context.request,"owner":Arc::as_ptr(&context) as usize
                        })
                    })
                })
                .collect(),
        )
    }
    pub fn snapshot(&self) -> Value {
        let (contexts, initialization_rollbacks, sessions, accepting) = {
            let state = self.inner.state.read().unwrap();
            (
                state.contexts.values().cloned().collect::<Vec<_>>(),
                state.initialization_rollbacks.len(),
                state.sessions.len(),
                state.accepting,
            )
        };
        let details=contexts.iter().map(|context|{let state=context.state.lock().unwrap();json!({"request":context.request,"remote":context.remote,"active_activations":state.pending_activations,"pending_activations":state.pending_activations,"open_leases":state.open_leases.len(),"sealing_leases":state.sealing_leases.len(),"work_inputs":state.work_inputs.len(),"work_outputs":state.work_outputs.len(),"pending_work":state.work.pending().len(),"unknown_closed_work":state.work.unknown_closed().len(),"remote_flushing":state.remote_flushing,"resource_releasing":state.idle_releasing,"resource_uncertain":state.resource_uncertain,"activity":state.lifecycle.activity.counts(),"finished":state.finished,"drained":state.drained})}).collect::<Vec<_>>();
        let runtimes = self.inner.runtimes.values().map(|runtime| runtime.snapshot()).collect::<Vec<_>>();
        let sum = |name: &str, values: &[Value]| {
            values
                .iter()
                .map(|value| value.get(name).and_then(Value::as_u64).unwrap_or_default())
                .sum::<u64>()
        };
        json!({"first_output_diagnostics":crate::observability::first_output::snapshot(),"rpc_worker_diagnostics":crate::transport::rpc::worker_profile::snapshot(),"contexts":contexts.len(),"runtime_count":runtimes.len(),"sessions":sessions,"accepting":accepting,"active_activations":sum("active_activations",&details),"pending_activations":sum("pending_activations",&details),"open_leases":sum("open_leases",&details),"remote_work":sum("work_inputs",&details)+sum("work_outputs",&details),"pending_work":sum("pending_work",&details),"cleanup_indexes":{"initialization_rollbacks":initialization_rollbacks,"runtime_requests":sum("runtime_requests",&runtimes),"prefix_requests":sum("prefix_requests",&runtimes),"abc_requests":sum("abc_requests",&runtimes),"order_requests":sum("order_requests",&runtimes)},"context_details":details,"runtimes":runtimes})
    }
    /// Bind once before requests; all nodes of one interface reuse its workers.
    pub fn interface_execution_domain(&self, interface: &str, workers: Option<usize>)
        -> Result<omni_native_runtime::execution_domain::ExecutionDomain> {
        if interface.is_empty() {return Err(Error::Runtime("interface execution name is empty".into()));}
        let count=workers.unwrap_or(self.inner.options.worker_count);
        if count==0 {return Err(Error::Runtime("interface worker_count must be positive".into()));}
        let state=self.inner.state.write().unwrap();
        if state.bindings_sealed || !state.contexts.is_empty() {
            return Err(Error::Runtime("interface workers must be configured before requests".into()));
        }
        let mut pools=self.inner.interface_pools.lock().unwrap();
        let pool=if let Some((count,pool))=pools.get(interface) {
            if *count!=workers {return Err(Error::Runtime("conflicting worker_count for one interface".into()));}
            pool.clone()
        } else {
            let pool=if workers.is_some() {Arc::new(WorkerPool::new(count,"interface-forward")?)}
                else {self.inner.pool.clone()};
            pools.insert(interface.to_owned(),(workers,pool.clone()));pool
        };
        drop(pools);drop(state);
        // The engine owns shutdown; tasks retain only a weak admission handle.
        let pool=Arc::downgrade(&pool);
        Ok(omni_native_runtime::execution_domain::ExecutionDomain::with_priority(move |job,resumed| {
            pool.upgrade().ok_or_else(||"interface worker owner stopped".to_owned())?
                .submit_poll(job,resumed).map_err(|error|error.to_string())
        }))
    }
    pub(crate) fn submit_forward_start(&self, job:Box<dyn FnOnce() + Send>)->Result<()> {
        self.inner.pool.submit(job)
    }
    pub fn downgrade(&self) -> WeakControlFlowEngine {
        WeakControlFlowEngine {
            inner: Arc::downgrade(&self.inner),
        }
    }
    pub fn set_context_initializer(&self, initializer: ContextInitializer) -> Result<()> {
        self.replace_context_initialization(ContextInitialization::Worker(initializer))
    }
    /// Register bounded, nonblocking native work. This callback must not wait
    /// for IO, acquire the GIL, or require a particular worker thread. Actual
    /// user callbacks must be dispatched through their existing bridge owner.
    pub fn set_native_context_initializer(&self, initializer: ContextInitializer) -> Result<()> {
        self.replace_context_initialization(ContextInitialization::Native(initializer))
    }
    pub fn set_native_context_initializer_with_contract(&self, initializer: ContextInitializer, effects: ExecutionContract) -> Result<()> {
        self.replace_context_initialization_with_contract(ContextInitialization::Native(initializer), effects)
    }
    pub(super) fn replace_context_initialization(&self, initializer: ContextInitialization) -> Result<()> {
        self.replace_context_initialization_with_contract(initializer, ExecutionContract::UNVERIFIED)
    }
    pub fn set_native_context_initializer_with_export(&self, initializer: ContextInitializer, effects: ExecutionContract, export: NativeContextInitializerFactory) -> Result<()> {
        self.replace_context_initialization_with_export(ContextInitialization::Native(initializer), effects,
            Arc::new(move ||export().map(|(callback, effects)|(ContextInitialization::Native(callback), effects))))
    }
    fn replace_context_initialization_with_contract(&self, initializer: ContextInitialization, effects: ExecutionContract) -> Result<()> {
        let native = initializer.clone();
        self.replace_context_initialization_with_export(initializer, effects, Arc::new(move ||Ok((native.clone(), effects))))
    }
    fn replace_context_initialization_with_export(&self, initializer: ContextInitialization, effects: ExecutionContract, export: ContextInitializerExport) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if state.bindings_sealed || !state.contexts.is_empty() {
            return Err(Error::Runtime(
                "context initializer must be configured before starting requests".into(),
            ));
        }
        let previous = self
            .inner
            .context_initializer
            .lock()
            .unwrap()
            .replace(initializer);
        *self.inner.context_initializer_effects.lock().unwrap() = effects;
        let previous_export = self.inner.context_initializer_export.lock().unwrap().replace(export);
        drop(state);
        drop(previous);
        drop(previous_export);
        Ok(())
    }
    pub fn add_context_initializer(&self, initializer: ContextInitializer) -> Result<()> {
        self.append_context_initialization(ContextInitialization::Worker(initializer))
    }
    /// Append native work with the same contract as set_native_context_initializer.
    /// Any synchronous extension in the chain keeps the entire chain on one worker.
    pub fn add_native_context_initializer(&self, initializer: ContextInitializer) -> Result<()> {
        self.append_context_initialization(ContextInitialization::Native(initializer))
    }
    pub fn add_native_context_initializer_with_contract(&self, initializer: ContextInitializer, effects: ExecutionContract) -> Result<()> {
        self.append_context_initialization_with_contract(ContextInitialization::Native(initializer), effects)
    }
    pub(super) fn append_context_initialization(&self, initializer: ContextInitialization) -> Result<()> {
        self.append_context_initialization_with_contract(initializer, ExecutionContract::UNVERIFIED)
    }
    pub fn add_native_context_initializer_with_export(&self, initializer: ContextInitializer, effects: ExecutionContract, export: NativeContextInitializerFactory) -> Result<()> {
        self.append_context_initialization_with_export(ContextInitialization::Native(initializer), effects,
            Arc::new(move ||export().map(|(callback, effects)|(ContextInitialization::Native(callback), effects))))
    }
    fn append_context_initialization_with_contract(&self, initializer: ContextInitialization, effects: ExecutionContract) -> Result<()> {
        let native = initializer.clone();
        self.append_context_initialization_with_export(initializer, effects, Arc::new(move ||Ok((native.clone(), effects))))
    }
    fn append_context_initialization_with_export(&self, initializer: ContextInitialization, effects: ExecutionContract, export: ContextInitializerExport) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if state.bindings_sealed || !state.contexts.is_empty() {
            return Err(Error::Runtime(
                "context initializer must be configured before starting requests".into(),
            ));
        }
        let mut exports = self.inner.context_initializer_export.lock().unwrap();
        *exports = Some(match exports.take() {
            Some(previous) => Arc::new(move || {
                let (first, first_effects) = previous()?;
                let (next, next_effects) = export()?;
                Ok((first.and_then(next), first_effects.union(next_effects)))
            }) as ContextInitializerExport,
            None => export,
        });
        let mut all_effects = self.inner.context_initializer_effects.lock().unwrap();
        *all_effects = all_effects.union(effects);
        let mut owner = self.inner.context_initializer.lock().unwrap();
        *owner = Some(match owner.take() {
            Some(previous) => previous.and_then(initializer),
            None => initializer,
        });
        Ok(())
    }
    pub fn set_async_context_initializer(&self, initializer: AsyncContextInitializer) -> Result<()> {
        self.set_async_context_initializer_with_contract(initializer, ExecutionContract::UNVERIFIED)
    }
    pub fn set_async_context_initializer_with_contract(&self, initializer: AsyncContextInitializer, effects: ExecutionContract) -> Result<()> {
        let native = initializer.clone();
        self.set_async_context_initializer_with_export(initializer, effects, Arc::new(move ||Ok((native.clone(), effects))))
    }
    pub fn set_async_context_initializer_with_export(&self, initializer: AsyncContextInitializer, effects: ExecutionContract, export: NativeAsyncContextInitializerFactory) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if state.bindings_sealed || !state.contexts.is_empty() {
            return Err(Error::Runtime("context initializer must be configured before starting requests".into()));
        }
        let previous = self.inner.async_context_initializer.lock().unwrap().replace((initializer, effects));
        let previous_export = self.inner.async_context_initializer_export.lock().unwrap().replace(export);
        drop(state);
        drop(previous);
        drop(previous_export);
        Ok(())
    }
    pub(super) async fn initialize_context_async(&self, context: &Arc<GraphCallContext>, setup: ContextSetup) -> Result<()> {
        let diagnostic=crate::observability::first_output::FirstOutput::new(if context.remote {"context_remote"}else{"context_origin"},&context.request);
        // Bounded native registration stays in this physical owner. A chain
        // containing a synchronous extension retains its single worker hop.
        let initializer = context.native_execution.as_ref().map(|bindings|bindings.initializer.clone())
            .unwrap_or_else(||self.inner.context_initializer.lock().unwrap().clone());
        if let Some(initializer) = initializer {
            if initializer.is_native() {
                let result = initializer.run(context);
                result?;
            } else {
                let owned = context.clone();
                let (ready, done) = promise();
                self.inner.control_pool.submit(Box::new(move || {
                    let result = initializer.run(&owned);
                    ready.resolve(result);
                }))?;
                done.await.ok_or_else(||Error::Runtime("context initializer worker stopped".into()))??;
            }
        }
        diagnostic.mark("native_initialized");
        if !setup.skip_async_initializer {
            let asynchronous = context.native_execution.as_ref().map(|bindings|bindings.async_initializer.clone().map(|callback|(callback, bindings.effects)))
                .unwrap_or_else(||self.inner.async_context_initializer.lock().unwrap().clone());
            if let Some((initialize, _)) = asynchronous {
                crate::support::task::catch_result(async {initialize(context.clone()).await}, "async context initializer panicked").await?;
            }
        }
        diagnostic.mark("async_initialized");
        let Some(operation) = self.context_setup_operation(context, setup)? else { return Ok(()); };
        if operation.is_native() {
            let result=operation.run(context);diagnostic.mark("native_registered");return result;
        }
        let context = context.clone();
        let (ready, done) = promise();
        self.inner.control_pool.submit(Box::new(move || {
            ready.resolve(operation.run(&context));
        }))?;
        done.await.ok_or_else(||Error::Runtime("context setup worker stopped".into()))?
    }
    pub(super) fn context_setup_operation(&self, context: &Arc<GraphCallContext>, setup: ContextSetup) -> Result<Option<ContextInitialization>> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Option<ContextInitialization>> {
            if let Some(callback) = setup.callback {
                if let ContextInitialization::Worker(callback) = callback {
                    // Business setup can install transport hooks. Its complete
                    // chain retains the existing single-worker affinity.
                    let engine = self.clone();
                    return Ok(Some(ContextInitialization::Worker(Arc::new(move |context| {
                        if setup.retain_results { context.retain_results_until_consumed()?; }
                        callback(context)?;
                        if let Some(transport) = &context.execution_transport(&engine.inner) {
                            transport.clone().context_registration(engine.inner.options.graph_id.clone()).run(context)?;
                        }
                        Ok(())
                    }))));
                }
                // Native setup is explicitly allowed on this original owner.
                // Snapshot transport afterwards and keep its actual execution
                // variant: a native callback cannot reclassify Worker hooks.
                if setup.retain_results { context.retain_results_until_consumed()?; }
                callback.run(context)?;
                return Ok(context.execution_transport(&self.inner).as_ref().map(|transport|
                    transport.clone().context_registration(self.inner.options.graph_id.clone())));
            }
            let mut operation = setup.retain_results.then(|| ContextInitialization::Native(
                Arc::new(|context: &Arc<GraphCallContext>| context.retain_results_until_consumed()) as ContextInitializer));
            if let Some(transport) = &context.execution_transport(&self.inner) {
                let registration = transport.clone().context_registration(self.inner.options.graph_id.clone());
                operation = Some(match operation {
                    Some(previous) => previous.and_then(registration), None => registration,
                });
            }
            Ok(operation)
        })).map_err(|_| Error::Runtime("context setup snapshot panicked".into()))?
    }
    pub(super) fn finish_context_setup(&self, context: &Arc<GraphCallContext>, setup: ContextSetup) -> Result<()> {
        match self.context_setup_operation(context, setup)? {
            Some(operation) => operation.run(context),
            None => Ok(()),
        }
    }
    pub fn set_inbound_materializer(&self, materializer: InboundMaterializer) -> Result<()> {
        self.install_inbound_boundary(InboundBoundary::Sync(materializer))
    }
    pub fn set_async_inbound_materializer(&self, materializer: AsyncInboundMaterializer) -> Result<()> {
        self.install_inbound_boundary(InboundBoundary::Async(materializer))
    }
    pub fn set_async_inbound_materializer_with_export(&self,materializer:AsyncInboundMaterializer,export:NativeInboundFactory)->Result<()> {
        self.install_inbound_boundary_with_export(InboundBoundary::Async(materializer),Some(export))
    }
    pub(super) fn install_inbound_boundary(&self, materializer: InboundBoundary) -> Result<()> {
        self.install_inbound_boundary_with_export(materializer,None)
    }
    fn install_inbound_boundary_with_export(&self, materializer: InboundBoundary,export:Option<NativeInboundFactory>) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if state.bindings_sealed || !state.contexts.is_empty() {
            return Err(Error::Runtime(
                "inbound materializer must be configured before starting requests".into(),
            ));
        }
        let previous = self
            .inner
            .inbound_materializer
            .lock()
            .unwrap()
            .replace(materializer);
        self.inner
            .has_inbound_materializer
            .store(true, Ordering::Release);
        let previous_export=std::mem::replace(&mut *self.inner.inbound_export.lock().unwrap(),export);
        drop(state);
        drop(previous);drop(previous_export);
        Ok(())
    }
    pub fn set_runtime_diagnostics(
        &self,
        sink: crate::runtime::diagnostics::DiagnosticSink,
    ) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if state.bindings_sealed || state.native_diagnostic_borrows>0 || !state.contexts.is_empty() {
            return Err(Error::Runtime(
                "runtime diagnostics must be configured before starting requests".into(),
            ));
        }
        *self.inner.diagnostic_effects.lock().unwrap() = ExecutionContract::UNVERIFIED;
        let previous = self
            .inner
            .runtimes
            .values()
            .flat_map(|runtime| runtime.iter())
            .map(|runtime| {
                runtime
                    .lock()
                    .unwrap()
                    .diagnostic_sink
                    .replace(sink.clone())
            })
            .collect::<Vec<_>>();
        drop(state);
        drop(previous);
        Ok(())
    }
    pub fn set_timeline_recorder(&self, recorder: TimelineRecorder) -> Result<()> {
        let state = self.inner.state.write().unwrap();
        if !state.contexts.is_empty() {
            return Err(Error::Runtime(
                "timeline recorder must be configured before starting requests".into(),
            ));
        }
        *self.inner.timeline.lock().unwrap() = Some(recorder);
        Ok(())
    }
    pub fn set_downstream_wait_counter(&self, counter: Arc<std::sync::atomic::AtomicUsize>) {
        *self.inner.downstream_wait_counter.lock().unwrap() = Some(counter);
    }
    pub(super) fn initialize_context(&self, context: &Arc<GraphCallContext>) -> Result<()> {
        let initializer = context.native_execution.as_ref().map(|bindings|bindings.initializer.clone())
            .unwrap_or_else(||self.inner.context_initializer.lock().unwrap().clone());
        initializer.map_or(Ok(()), |initializer| initializer.run(context))
    }
    pub fn new(
        plan: Arc<CompiledGraph>,
        forwards: ForwardRegistry,
        options: EngineOptions,
        transport: Option<Arc<dyn ExecutionTransport>>,
    ) -> Result<Self> {
        if options.graph_id.is_empty()
            || options.worker_count == 0
            || options.max_pending_activations == 0
            || options.max_pending_controls == 0
            || options.max_work_items == 0
        {
            return Err(Error::Runtime(
                "graph id and execution admission limits must be positive".into(),
            ));
        }
        let mut routes: AHashMap<String, Vec<Route>> = AHashMap::new();
        for group in plan.groups.values() {
            for slot in &group.slots {
                let group_id = if group.kind == GroupKind::Abc {
                    slot.source_group.clone()
                } else {
                    group.port.group_id.clone()
                };
                let required_source_fields: Vec<String> = if group.kind == GroupKind::Direct
                    && !group.required_fields.is_empty()
                {
                    let mut required_sources = Vec::with_capacity(group.required_fields.len());
                    let mut all_covered = true;
                    for req in &group.required_fields {
                        if let Some(field) =
                            slot.fields.iter().find(|field| field.target_field == *req)
                        {
                            required_sources.push(field.source_field.clone());
                        } else {
                            all_covered = false;
                            break;
                        }
                    }
                    if all_covered {
                        required_sources
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                let fields = Canonical::Tuple(
                    slot.fields
                        .iter()
                        .map(|field| {
                            Canonical::Tuple(vec![
                                field.source_field.as_str().into(),
                                field.target_field.as_str().into(),
                            ])
                        })
                        .collect(),
                );
                let route_id = deterministic_id(
                    "compiled-route",
                    vec![
                        slot.source_node.as_str().into(),
                        group.port.node_key.as_str().into(),
                        group_id.as_str().into(),
                        slot.slot_id.as_str().into(),
                        fields,
                    ],
                )?;
                routes
                    .entry(slot.source_node.clone())
                    .or_default()
                    .push(Route {
                        delivery_suffix_zero: crate::protocol::ids::DeliverySuffix::new_zero(
                            &route_id,
                            &group.port.node_key,
                            &group_id,
                            &slot.slot_id,
                        ),
                        route_id,
                        target_node: group.port.node_key.clone(),
                        group_id: group_id.clone(),
                        slot_id: slot.slot_id.clone(),
                        mapping: slot
                            .fields
                            .iter()
                            .map(|field| (field.source_field.clone(), field.target_field.clone()))
                            .collect(),
                        required_source_fields,
                        move_fields: Vec::new(),
                        entries: Vec::new(),
                        all_identity_move: false,
                        lane: format!("{}->{}#{}", slot.source_node, group.port.node_key, group_id),
                        parallel_group_ids: Value::Array(Vec::new()),
                        has_parallel_group_ids: false,
                    });
            }
        }
        for values in routes.values_mut() {
            values.sort_by(|a, b| {
                (&a.target_node, &a.group_id, &a.slot_id, &a.route_id).cmp(&(
                    &b.target_node,
                    &b.group_id,
                    &b.slot_id,
                    &b.route_id,
                ))
            });
            compile_route_ownership(values);
        }
        let runtimes = plan
            .nodes()
            .into_iter()
            .map(|node| {
                let mut runtime = NodeRuntime::new(plan.clone(), Some(node.clone()));
                runtime.require_sink_for_diagnostics = true;
                // Reducer work is request-isolated. A bounded set of mutexes
                // permits native ingress/completion workers to make progress
                // without changing business worker or admission capacities.
                (
                    node,
                    super::super::coordinator::NodeRuntimePartitions::new(
                        runtime,
                        crate::hyperparams::engine::NODE_RUNTIME_PARTITIONS,
                    ),
                )
            })
            .collect();
        let pool = Arc::new(WorkerPool::new_lazy(options.worker_count, "forward")?);
        // Lifecycle work must progress while every business worker is busy.
        // Its independent queue has no business-admission capacity boundary.
        // Lazy initialization keeps pure-native graphs at zero idle worker threads.
        let control_pool = WorkerPool::new_lazy(options.worker_count, "control")?;
        let tail_pool = WorkerPool::new_lazy(options.worker_count, "tail")?;
        let mut anchored_prefix_groups: AHashMap<String, Vec<(GroupPlan, String, String)>> =
            AHashMap::new();
        for group in plan.groups.values() {
            if group.kind == GroupKind::PrefixJoin {
                if let Some(scope) = &group.join_scope {
                    let scope_key = scope.sink_port.key();
                    let port_key = group.port.key();
                    anchored_prefix_groups
                        .entry(scope.anchor_port.node_key.clone())
                        .or_default()
                        .push((group.clone(), scope_key, port_key));
                }
            }
        }
        Ok(Self {
            inner: Arc::new(EngineInner {
                plan,
                forwards,
                work_limit: std::sync::atomic::AtomicUsize::new(options.max_work_items),
                options,
                transport,
                routes,
                anchored_prefix_groups,
                runtimes,
                accepting: AtomicBool::new(true),
                state: std::sync::RwLock::new(EngineState {
                    native_diagnostic_borrows:0,
                    native_scopes:HashMap::new(),
                    contexts: HashMap::new(),
                    initialization_rollbacks: HashMap::new(),
                    sessions: HashMap::new(),
                    accepting: true,
                    bindings_sealed: false,
                }),
                context_shards: std::array::from_fn(|_| parking_lot::RwLock::new(AHashMap::new())),
                pool,
                interface_pools: Mutex::new(HashMap::new()),
                control_pool,
                tail_pool,
                context_initializer: Mutex::new(None),
                context_initializer_effects: Mutex::new(ExecutionContract::NATIVE),
                context_initializer_export: Mutex::new(None),
                async_context_initializer: Mutex::new(None),
                async_context_initializer_export: Mutex::new(None),
                scheduler: Mutex::new(crate::support::gc_scheduler::GCScheduler::new()),
                cancel_probe: Mutex::new(None),
                inbound_materializer: Mutex::new(None),
                has_inbound_materializer: AtomicBool::new(false),
                inbound_export:Mutex::new(None),
                timeline: Mutex::new(None),
                diagnostic_effects: Mutex::new(ExecutionContract::NATIVE),
                downstream_wait_counter: Mutex::new(None),
            }),
        })
    }
    pub fn start_graph_call(
        &self,
        request: RequestKey,
        graph_call: &str,
        inputs: Fields,
        user_meta: Fields,
    ) -> Result<GraphCallHandle> {
        self.start_graph_call_prepared(request, graph_call, vec![inputs], user_meta, true, None)
    }
    pub fn start_graph_call_frames(
        &self,
        request: RequestKey,
        graph_call: &str,
        inputs: Vec<Fields>,
        user_meta: Fields,
    ) -> Result<GraphCallHandle> {
        self.start_graph_call_prepared(request, graph_call, inputs, user_meta, false, None)
    }
    pub fn start_graph_call_prepared(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, setup: Option<ContextInitializer>,
    ) -> Result<GraphCallHandle> {
        self.start_graph_call_with_setup(request, graph_call, inputs, user_meta, rename_source_inputs, setup.into())
    }
    pub(crate) fn start_graph_call_with_setup(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, setup: ContextSetup,
    ) -> Result<GraphCallHandle> {
        crate::support::task::block_on(self.start_graph_call_prepared_body(
            request, graph_call, inputs, user_meta, rename_source_inputs, setup, false, None))
    }
    pub(super) fn reserve_origin_context(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, execution_transport: Option<Arc<dyn ExecutionTransport>>, native_execution: Option<Arc<NativeExecutionBindings>>,
    ) -> Result<(Arc<GraphCallContext>, bool)> {
        let graph_call = self.resolve_graph_call(graph_call)?;
        let context = {
            let mut state = self.inner.state.write().unwrap();
            if !state.accepting {
                return Err(Error::Runtime("control-flow engine is shut down".into()));
            }
            if state.native_scopes.contains_key(&request) && native_execution.is_none() {
                return Err(Error::Protocol("ordinary context cannot enter an active native request scope".into()));
            }
            if let Some(context) = state.contexts.get(&request) {
                if context.graph_call != graph_call {
                    return Err(Error::Runtime(
                        "request context specification conflicts with single-flight owner".into(),
                    ));
                }
                let same = match (&context.execution_transport, &execution_transport) {
                    (None, None) => true,
                    (Some(current), Some(requested)) => Arc::ptr_eq(current, requested),
                    _ => false,
                };
                let same_native = match (&context.native_execution, &native_execution) {
                    (None, None) => true, (Some(current),Some(requested)) => Arc::ptr_eq(current, requested), _ => false,
                };
                if !same || !same_native { return Err(Error::Protocol("request execution binding conflicts with its original owner".into())); }
                let context = context.clone();
                drop(state);
                return Ok((context, false));
            }
            let owned = self.inner.plan.nodes().into_iter().filter(|node| {
                self.inner
                    .options
                    .local_role
                    .as_ref()
                    .map_or(true, |role| node.split('.').next() == Some(role.as_str()))
                    || node == &graph_call
            });
            let coordinators = owned
                .map(|node| {
                    (
                        node.clone(),
                        NodeExecutionCoordinator {
                            request: request.clone(),
                            node_key: node.clone(),
                            runtime: self.inner.runtimes[&node].for_request(&request),
                        },
                    )
                })
                .collect();
            let context = Arc::new(GraphCallContext {
                execution_constraints:Mutex::new(Vec::new()),
                execution_transport,
                native_execution,
                timeline: self
                    .inner
                    .timeline
                    .lock()
                    .unwrap()
                    .clone()
                    .map(TimelineContext::new),
                engine: Arc::downgrade(&self.inner),
                request: request.clone(),
                result_id_prefix: std::sync::OnceLock::new(),
                lease_id_prefix: std::sync::OnceLock::new(),
                execution_work_prefix: std::sync::OnceLock::new(),
                graph_call,
                remote: false,
                work_instance: fresh_work_instance(),
                initialization: (
                    Mutex::new(Initialization {
                        transport_ready: false,
                        done: false,
                        error: None,
                        waiters: vec![],
                    }),
                    Condvar::new(),
                ),
                state: Mutex::new(ContextState {
                    lifecycle: GraphLifecycle::new(request.clone()),
                    work: WorkLedger::new(
                        "source",
                        self.max_work_items(),
                        self.max_work_items().saturating_mul(4),
                    )?,
                    serial: 0,
                    sys_prompt_hash: crate::discovery::prefix_affinity::extract_system_prompt_hash_from_source_inputs(&inputs),
                    route_hints: None,
                    inputs: Some(inputs),
                    rename_source_inputs,
                    user_meta,
                    pending_activations: 0,
                    sink_activations: VecDeque::new(),
                    sink_running: false,
                    idle_releaser: None,
                    retain_results: false,
                    consumed_results: 0,
                    resource_epoch: 0,
                    resource_free_waits: AHashSet::new(),
                    idle_attempted: None,
                    idle_releasing: false,
                    idle_release_result: None,
                    inbound_delivery_depth: 0,
                    resource_release_waiters: vec![],
                    work_incomplete: false,
                    work_incomplete_waiters: Vec::new(),
                    work_aborted: false,
                    work_aborted_waiters: vec![],
                    work_idle_waiters: vec![],
                    resource_uncertain: false,
                    uncertain_callbacks: Vec::new(),
                    started: false,
                    source_scheduled: false,
                    source_drained: false,
                    source_waiters: vec![],
                    activation_waiters: vec![],
                    finishing: false,
                    finished: false,
                    tail_ready: false,
                    tail_running: false,
                    drained: false,
                    heavy_state_drained: false,
                    #[cfg(test)]
                    tail_discard_hook: None,
                    #[cfg(test)]
                    tail_heavy_hook: None,
                    lane_tails: AHashMap::new(),
                    logical_order_tails: AHashMap::new(),
                    occurrence_base_prefixes: AHashMap::new(),
                    open_leases: AHashMap::new(),
                    sealed_leases: AHashSet::new(),
                    sealing_leases: AHashMap::new(),
                    children: AHashMap::new(),
                    started_waiters: vec![],
                    finished_waiters: vec![],
                    result_waiters: vec![],
                    result_consumption_waiters: vec![],
                    drained_waiters: vec![],
                    heavy_drained_waiters: vec![],
                    finalizers: vec![],
                    finalizer_flight: None,
                    remote_retire_flight: None,
                    cleanup_errors: vec![],
                    work_inputs: AHashSet::new(),
                    work_outputs: AHashSet::new(),
                    failed_work_batches: vec![],
                    work_announcements: AHashMap::new(),
                    sent_remote_targets: AHashSet::new(),
                    remote_flushing: false,
                    remote_idle_waiters: vec![],
                    registration_pending: true,
                    initialization_failed: false,
                    initialization_cleanup_owned: false,
                    started_coordinators: AHashSet::new(),
                }),
                coordinators,
                cancellation: CancellationToken::default(),
                closing: AtomicBool::new(false),
                retirement: Mutex::new(Default::default()),
            });
            state.contexts.insert(request.clone(), context.clone());
            self.inner.index_context(&request, &context);
            let queue = state
                .sessions
                .entry(request.session_id().into())
                .or_default();
            queue.push_back(request.clone());
            context
        };
        Ok((context, true))

    }
    pub async fn start_graph_call_prepared_async(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, setup: Option<ContextInitializer>,
    ) -> Result<GraphCallHandle> {
        self.start_graph_call_prepared_observed_async(request, graph_call, inputs, user_meta,
            rename_source_inputs, setup, None).await
    }
    pub(crate) async fn start_graph_call_prepared_observed_async(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, setup: Option<ContextInitializer>,
        owner: Option<Arc<Mutex<Option<Arc<GraphCallContext>>>>>,
    ) -> Result<GraphCallHandle> {
        self.start_graph_call_with_setup_async(request, graph_call, inputs, user_meta,
            rename_source_inputs, setup.into(), owner).await
    }
    pub(crate) async fn start_graph_call_with_setup_async(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, setup: ContextSetup,
        owner: Option<Arc<Mutex<Option<Arc<GraphCallContext>>>>>,
    ) -> Result<GraphCallHandle> {
        let engine=self.clone();let graph_call=graph_call.to_owned();
        let (ready,done)=promise();
        crate::support::task::Task::spawn_background(async move {
            ready.resolve(engine.start_graph_call_prepared_body(
                request,&graph_call,inputs,user_meta,rename_source_inputs,setup,true,owner).await);
        });
        done.await.ok_or_else(||Error::Runtime("origin initialization owner stopped".into()))?
    }
    /// The caller already owns this future through physical completion. Only
    /// GraphStartPlan's owned start/rollback body uses this entry point; public
    /// SDK observers retain their detached initialization task above.
    pub(crate) async fn start_graph_call_prepared_owned(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, setup: ContextSetup,
        owner: Option<Arc<Mutex<Option<Arc<GraphCallContext>>>>>,
    ) -> Result<GraphCallHandle> {
        self.start_graph_call_prepared_body(request, graph_call, inputs, user_meta,
            rename_source_inputs, setup, true, owner).await
    }
    pub(super) async fn start_graph_call_prepared_body(
        &self, request: RequestKey, graph_call: &str, inputs: Vec<Fields>,
        user_meta: Fields, rename_source_inputs: bool, setup: ContextSetup, worker_hooks: bool,
        origin_owner: Option<Arc<Mutex<Option<Arc<GraphCallContext>>>>>,
    ) -> Result<GraphCallHandle> {
        let (context, owner) = self.reserve_origin_context(request.clone(),graph_call,inputs,user_meta,rename_source_inputs,
            setup.native_execution.as_ref().and_then(|bindings|bindings.transport.clone()).or_else(||setup.execution_transport.clone()),
            setup.native_execution.clone())?;
        if let Some(origin_owner) = origin_owner { *origin_owner.lock().unwrap() = Some(context.clone()); }
        if !owner {
            context.initialized_future().await.ok_or_else(||Error::Runtime("context initializer owner stopped".into()))??;
            return Ok(GraphCallHandle {request,context});
        }
        let initialized = if worker_hooks {
            self.initialize_context_async(&context, setup).await
        } else {
            // Explicit synchronous SDK startup preserves the caller thread for
            // bounded registration hooks. Sending them to a worker can wait
            // on this same caller's event loop and deadlock.
            self.initialize_context(&context).and_then(|()| {
                if !setup.skip_async_initializer {
                    let asynchronous=context.native_execution.as_ref().map(|bindings|bindings.async_initializer.clone().map(|callback|(callback, bindings.effects)))
                        .unwrap_or_else(||self.inner.async_context_initializer.lock().unwrap().clone());
                    if let Some((initialize, _))=asynchronous {
                        crate::support::task::block_on(initialize(context.clone()))?;
                    }
                }
                self.finish_context_setup(&context,setup)
            })
        };
        if let Err(error) = &initialized {
            context.abort_initialization();
            context.finish_initialization(&initialized);
            return Err(error.clone());
        }
        context.finish_initialization(&initialized);
        context.state.lock().unwrap().registration_pending = false;
        // Cancellation may have closed the source while initialization owned
        // the registration fence. Re-evaluate completion after releasing it.
        context.maybe_finish();
        let scheduler = self.scheduler();
        if scheduler.try_admit_immediate(context.request.session_id(), context.request.gc_id()) {
            if let Err(error) = context.schedule_source() {
                let failed = context.clone();
                crate::support::task::Task::spawn_background(async move {
                    failed.fail_error_async(error).await;
                });
            }
            if context.state.lock().unwrap().finished {
                scheduler.on_gc_finished(context.request.session_id(), context.request.gc_id());
            }
        } else {
            let waiting = context.clone();
            crate::support::task::Task::spawn(async move {
                let admitted = scheduler
                    .admit(waiting.request.session_id(), waiting.request.gc_id())
                    .await;
                if !admitted {
                    waiting.cancel("cancelled before FIFO admission");
                    return;
                }
                if let Err(error) = waiting.schedule_source() {
                    waiting.fail_error_async(error).await;
                }
                let finished = waiting.state.lock().unwrap().finished;
                if finished {
                    scheduler.on_gc_finished(waiting.request.session_id(), waiting.request.gc_id());
                }
            });
        }
        Ok(GraphCallHandle { request, context })
    }
    pub fn context_for_request(&self, request: &RequestKey) -> Option<Arc<GraphCallContext>> {
        self.inner.lookup_context(request)
    }
    pub(crate) fn contexts(&self) -> Vec<Arc<GraphCallContext>> {
        self.inner
            .state
            .read()
            .unwrap()
            .contexts
            .values()
            .cloned()
            .collect()
    }
    pub fn context_count(&self) -> usize {
        self.inner.state.read().unwrap().contexts.len()
    }
    pub fn routes_from(&self, source: &str) -> Vec<Value> {
        self.inner
            .routes
            .get(source)
            .into_iter()
            .flatten()
            .map(|route| {
                json!({
                    "route_id":route.route_id,"source_node":source,"target_node":route.target_node,
                    "group_id":route.group_id,"slot_id":route.slot_id,"field_mapping":route.mapping,
                    "order_lane_id":route.lane,
                })
            })
            .collect()
    }
    pub fn runtime_count(&self) -> usize {
        self.inner.runtimes.len()
    }
    pub fn attach_remote_graph_call(
        &self,
        request: RequestKey,
        graph_call: &str,
        user_meta: Fields,
    ) -> Result<Arc<GraphCallContext>> {
        self.attach_remote_graph_call_prepared(request, graph_call, user_meta, None, true)
    }
    pub fn attach_remote_graph_call_prepared(
        &self, request: RequestKey, graph_call: &str, user_meta: Fields,
        setup: Option<ContextInitializer>, require_transport: bool,
    ) -> Result<Arc<GraphCallContext>> {
        crate::support::task::block_on(self.attach_remote_graph_call_prepared_async(
            request,graph_call,user_meta,setup,require_transport))
    }
    pub(super) fn reserve_remote_context(
        &self, request: RequestKey, graph_call: &str, user_meta: Fields, require_transport: bool,
    ) -> Result<(Arc<GraphCallContext>,bool)> {
        if require_transport && self.inner.transport.is_none() {
            return Err(Error::Runtime(
                "remote context requires an execution transport".into(),
            ));
        }
        let graph_call = self.resolve_graph_call(graph_call)?;
        let mut state = self.inner.state.write().unwrap();
        if !state.accepting {
            return Err(Error::Runtime("control-flow engine is shut down".into()));
        }
        if state.native_scopes.contains_key(&request) {
            return Err(Error::Protocol("ordinary remote bootstrap cannot enter an active native request scope".into()));
        }
        if let Some(context) = state.contexts.get(&request) {
            if !context.remote || context.graph_call != graph_call {
                return Err(Error::Runtime(
                    "remote request context specification conflicts".into(),
                ));
            }
            let context = context.clone();
            drop(state);
            return Ok((context, false));
        }
        let owned = self.inner.plan.nodes().into_iter().filter(|node| {
            self.inner
                .options
                .local_role
                .as_ref()
                .map_or(true, |role| node.split('.').next() == Some(role.as_str()))
        });
        let coordinators = owned
            .map(|node| {
                (
                    node.clone(),
                    NodeExecutionCoordinator {
                        request: request.clone(),
                        node_key: node.clone(),
                        runtime: self.inner.runtimes[&node].for_request(&request),
                    },
                )
            })
            .collect();
        let mut lifecycle = GraphLifecycle::new(request.clone());
        lifecycle.close_source();
        let mut work = WorkLedger::new(
            "source",
            self.max_work_items(),
            self.max_work_items().saturating_mul(4),
        )?;
        work.apply("remote-source", vec![], vec!["source".into()])?;
        let context = Arc::new(GraphCallContext {
                execution_constraints:Mutex::new(Vec::new()),
            execution_transport: None,
            native_execution: None,
            timeline: self
                .inner
                .timeline
                .lock()
                .unwrap()
                .clone()
                .map(TimelineContext::new),
            engine: Arc::downgrade(&self.inner),
            request: request.clone(),
            result_id_prefix: std::sync::OnceLock::new(),
            lease_id_prefix: std::sync::OnceLock::new(),
                    execution_work_prefix: std::sync::OnceLock::new(),
            graph_call,
            remote: true,
            work_instance: fresh_work_instance(),
            initialization: (
                Mutex::new(Initialization {
                    transport_ready: false,
                    done: false,
                    error: None,
                    waiters: vec![],
                }),
                Condvar::new(),
            ),
            coordinators,
            state: Mutex::new(ContextState {
                lifecycle,
                work,
                serial: 0,
                sys_prompt_hash: None,
                route_hints: None,
                inputs: None,
                rename_source_inputs: false,
                user_meta,
                pending_activations: 0,
                sink_activations: VecDeque::new(),
                sink_running: false,
                idle_releaser: None,
                    retain_results: false,
                    consumed_results: 0,
                resource_epoch: 0,
                resource_free_waits: AHashSet::new(),
                idle_attempted: None,
                idle_releasing: false,
                idle_release_result: None,
                inbound_delivery_depth: 0,
                resource_release_waiters: vec![],
                work_incomplete: false,
                work_incomplete_waiters: Vec::new(),
                work_aborted: false,
                work_aborted_waiters: vec![],
                work_idle_waiters: vec![],
                resource_uncertain: false,
                uncertain_callbacks: Vec::new(),
                started: true,
                source_scheduled: true,
                source_drained: true,
                source_waiters: vec![],
                activation_waiters: vec![],
                finishing: false,
                finished: false,
                tail_ready: false,
                tail_running: false,
                drained: false,
                heavy_state_drained: false,
                #[cfg(test)]
                tail_discard_hook: None,
                #[cfg(test)]
                tail_heavy_hook: None,
                lane_tails: AHashMap::new(),
                logical_order_tails: AHashMap::new(),
                occurrence_base_prefixes: AHashMap::new(),
                open_leases: AHashMap::new(),
                sealed_leases: AHashSet::new(),
                sealing_leases: AHashMap::new(),
                children: AHashMap::new(),
                started_waiters: vec![],
                finished_waiters: vec![],
                result_waiters: vec![],
                result_consumption_waiters: vec![],
                drained_waiters: vec![],
                heavy_drained_waiters: vec![],
                finalizers: vec![],
                finalizer_flight: None,
                remote_retire_flight: None,
                cleanup_errors: vec![],
                work_inputs: AHashSet::new(),
                work_outputs: AHashSet::new(),
                failed_work_batches: vec![],
                work_announcements: AHashMap::new(),
                sent_remote_targets: AHashSet::new(),
                remote_flushing: false,
                remote_idle_waiters: vec![],
                registration_pending: false,
                initialization_failed: false,
                initialization_cleanup_owned: false,
                started_coordinators: AHashSet::new(),
            }),
            cancellation: CancellationToken::default(),
            closing: AtomicBool::new(false),
            retirement: Mutex::new(Default::default()),
        });
        state.contexts.insert(request.clone(), context.clone());
        self.inner.index_context(&request, &context);
        drop(state);
        Ok((context, true))
    }
    pub async fn attach_remote_graph_call_prepared_async(
        &self, request: RequestKey, graph_call: &str, user_meta: Fields,
        setup: Option<ContextInitializer>, require_transport: bool,
    ) -> Result<Arc<GraphCallContext>> {
        let engine=self.clone();let graph_call=graph_call.to_owned();
        let diagnostic=crate::observability::first_output::FirstOutput::new("remote_attach",&request);
        let (ready,done)=promise();
        diagnostic.mark("queued");
        crate::support::task::Task::spawn(async move {
            diagnostic.mark("owner_polled");
            ready.resolve(engine.attach_remote_graph_call_prepared_body(
                request,&graph_call,user_meta,setup,require_transport).await);
        });
        done.await.ok_or_else(||Error::Runtime("remote initialization owner stopped".into()))?
    }
    pub(super) async fn attach_remote_graph_call_prepared_body(
        &self, request: RequestKey, graph_call: &str, user_meta: Fields,
        setup: Option<ContextInitializer>, require_transport: bool,
    ) -> Result<Arc<GraphCallContext>> {
        let (context,owner)=self.reserve_remote_context(request,graph_call,user_meta,require_transport)?;
        if !owner {
            context.initialized_future().await.ok_or_else(||Error::Runtime("context initializer owner stopped".into()))??;
            return Ok(context);
        }
        let initialized=self.initialize_context_async(&context,setup.into()).await;
        if let Err(error) = &initialized {
            context.abort_initialization();
            context.finish_initialization(&initialized);
            return Err(error.clone());
        }
        context.finish_initialization(&initialized);
        Ok(context)
    }
    pub fn bootstrap_remote_handler(
        &self,
        request: RequestKey,
        node: &str,
        graph_id: &str,
        user_meta: Fields,
    ) -> Result<Arc<GraphCallContext>> {
        self.bootstrap_remote_handler_prepared(request, node, graph_id, None, user_meta, None, true)
    }
    pub fn bootstrap_remote_handler_prepared(
        &self,
        request: RequestKey,
        node: &str,
        graph_id: &str,
        graph_call: Option<&str>,
        user_meta: Fields,
        setup: Option<ContextInitializer>,
        require_transport: bool,
    ) -> Result<Arc<GraphCallContext>> {
        crate::support::task::block_on(self.bootstrap_remote_handler_prepared_async(
            request,node,graph_id,graph_call,user_meta,setup,require_transport))
    }
    pub async fn bootstrap_remote_handler_prepared_async(
        &self,
        request: RequestKey,
        node: &str,
        graph_id: &str,
        graph_call: Option<&str>,
        user_meta: Fields,
        setup: Option<ContextInitializer>,
        require_transport: bool,
    ) -> Result<Arc<GraphCallContext>> {
        if graph_id != self.inner.options.graph_id {
            return Err(Error::Runtime(
                "request graph_id does not match engine".into(),
            ));
        }
        if !self.inner.plan.nodes().contains(node) {
            return Err(Error::Runtime(format!(
                "target node {node:?} is not in compiled graph"
            )));
        }
        let role = self.inner.options.local_role.as_ref().ok_or_else(|| {
            Error::Runtime("remote attach requires an explicit local_role".into())
        })?;
        if node.split('.').next() != Some(role.as_str()) {
            return Err(Error::Runtime(
                "target node is not owned by local role".into(),
            ));
        }
        if graph_call.is_none() && self.inner.plan.graph_call_nodes.len() != 1 {
            return Err(Error::Runtime(
                "remote attach requires an explicit graph_call for multi-call graphs".into(),
            ));
        }
        let graph_call =
            graph_call.unwrap_or_else(|| self.inner.plan.graph_call_nodes.keys().next().unwrap());
        self.attach_remote_graph_call_prepared_async(
            request,
            graph_call,
            user_meta,
            setup,
            require_transport,
        ).await
    }
    pub fn receive_owned(&self, event: Event, target: &str, work_id: &str) -> Result<()> {
        let context = self
            .context_for_request(event.request())
            .ok_or_else(|| Error::Runtime("delivery request has no execution context".into()))?;
        let result = context.receive_with_work(event, target, Some(work_id));
        context.maybe_finish();
        result
    }
    pub async fn receive_owned_async(&self,event:Event,target:&str,work_id:Option<&str>)->Result<()> {
        let context=self.context_for_request(event.request())
            .ok_or_else(||Error::Runtime("delivery request has no execution context".into()))?;
        let result=context.receive_with_work_async(event,target,work_id,false).await;
        result
    }
    /// A remote producer retains its output through the original consumer's
    /// physical callback, rather than only through insertion into this queue.
    pub async fn receive_result_async(&self, event: ResultEnvelope) -> Result<ResultEnvelope> {
        let context = self.context_for_request(&event.request)
            .ok_or_else(|| Error::Runtime("result request has no execution context".into()))?;
        let retain = matches!(event.kind, ResultKind::Wait | ResultKind::BusinessFinish);
        let result = self.receive_result_for_context(&context, event)?;
        if retain {
            context.wait_result_consumed(&result.result_id).await
                .ok_or_else(|| Error::Runtime("result consumption owner stopped".into()))?;
        }
        Ok(result)
    }
    pub fn receive_result(&self, event: ResultEnvelope) -> Result<ResultEnvelope> {
        let context = self
            .context_for_request(&event.request)
            .ok_or_else(|| Error::Runtime("result request has no execution context".into()))?;
        self.receive_result_for_context(&context, event)
    }
    fn receive_result_for_context(
        &self,
        context: &Arc<GraphCallContext>,
        event: ResultEnvelope,
    ) -> Result<ResultEnvelope> {
        let diagnostic = crate::observability::first_output::FirstOutput::once("result_receive", &event.request);
        if context.remote {
            return Err(Error::Runtime(
                "remote context cannot own graph results".into(),
            ));
        }
        if event.kind == ResultKind::SystemFinish {
            let result = context
                .state
                .lock()
                .unwrap()
                .lifecycle
                .results
                .commit_finish(event)?;
            context.notify_results();
            return Ok(result);
        }
        if event.kind == ResultKind::Error {
            let reserved = context.state.lock().unwrap().lifecycle.settled().cloned();
            if let Some(reserved) =
                reserved.filter(|reserved| reserved.terminal_result.result_id == event.result_id)
            {
                if reserved.terminal_result != event {
                    return Err(Error::Protocol(
                        "terminal ERROR reservation conflicts".into(),
                    ));
                }
                let result = context
                    .state
                    .lock()
                    .unwrap()
                    .lifecycle
                    .results
                    .commit_terminal_error(event)?;
                context.notify_results();
                return Ok(result);
            }
            let reason = event.error.clone().unwrap_or_else(|| "graph failed".into());
            if event.data.get("remote_resource_drain_unconfirmed") == Some(&Value::Bool(true)) {
                context.mark_work_incomplete(reason.clone());
            }
            if event.data.get("cancelled") == Some(&Value::Bool(true)) {
                context.observe_cancel(&reason);
                return Ok(event);
            }
            {
                context
                    .state
                    .lock()
                    .unwrap()
                    .lifecycle
                    .fail(reason.clone(), Some(event.data.as_ref().clone()));
            }
            context.install_fence(TerminalStatus::Failed, reason);
            context.maybe_finish();
            return Ok(event);
        }
        let result = {
            let mut state=context.state.lock().unwrap();
            if let Some(accepted) = state.lifecycle.results.accepted_result(&event)? {
                return Ok(accepted);
            }
            // A result can already be in flight when cancellation fences its
            // consumer. Acknowledge the discarded business payload, without
            // publishing it or claiming that its producer has drained.
            if matches!(state.lifecycle.activity.terminal(),
                Some(TerminalStatus::Cancelled | TerminalStatus::Failed)) {
                return Ok(event);
            }
            if !context.allows_business() {return Err(Error::Settled);}
            state.lifecycle.results.accept(event, false)?
        };
        diagnostic.mark("result_accepted");
        context.notify_results();
        diagnostic.mark("waiters_notified");
        Ok(result)
    }
    pub fn retire_remote_graph_call(&self, request: &RequestKey) -> Result<()> {
        let Some(context) = self.context_for_request(request) else {
            return Ok(());
        };
        self.retire_remote_context(&context)
    }
    pub(super) fn retire_remote_context(&self, context: &Arc<GraphCallContext>) -> Result<()> {
        context.wait_initialized()?;
        let (flight, owner) = Self::claim_remote_finalization(&context)?;
        if owner {
            crate::support::task::block_on(self.finish_remote_finalization(&context, &flight))
        } else {
            flight.wait()
        }
    }
    /// Async observers do not occupy a Future worker while another physical
    /// retirement executes SDK finalizers on the fixed cleanup executor.
    pub async fn retire_remote_graph_call_async(&self, request: &RequestKey) -> Result<()> {
        let Some(context) = self.context_for_request(request) else {
            return Ok(());
        };
        self.retire_remote_context_async(context).await
    }
    pub(crate) async fn retire_remote_context_async(
        &self,
        context: Arc<GraphCallContext>,
    ) -> Result<()> {
        context
            .initialized_future()
            .await
            .ok_or_else(|| Error::Runtime("context initialization owner stopped".into()))??;
        let (flight, owner) = Self::claim_remote_finalization(&context)?;
        if owner {
            let engine = self.clone();
            let owned_context = context.clone();
            let completion = flight.clone();
            if let Err(error) = crate::support::task::Task::try_spawn_background(async move {
                let _ = engine.finish_remote_finalization(&owned_context, &completion).await;
            }) {
                context.state.lock().unwrap().remote_retire_flight = None;
                flight.complete(Err(Error::Runtime(error.into())));
            }
        }
        flight
            .future()
            .await
            .unwrap_or_else(|| Err(Error::Runtime("physical retirement owner stopped".into())))
    }
    pub(super) fn claim_remote_finalization(
        context: &Arc<GraphCallContext>,
    ) -> Result<(Arc<FinalizationFlight>, bool)> {
        if !context.remote {
            return Err(Error::Runtime(
                "cannot remotely retire an origin context".into(),
            ));
        }
        {
            let mut state = context.state.lock().unwrap();
            if let Some(flight) = &state.remote_retire_flight {
                return Ok((flight.clone(), false));
            }
            if state.drained {
                let flight = Arc::new(FinalizationFlight::new());
                let result = GraphCallContext::cleanup_result(&state);
                drop(state);
                flight.complete(result);
                return Ok((flight, false));
            }
            if !state.lifecycle.activity.idle()
                || state.idle_releasing
                || !state.work_incomplete
                    && (!state.work_inputs.is_empty() || !state.work_outputs.is_empty())
            {
                return Err(Error::Runtime(
                    "cannot retire remote context before physical work drain".into(),
                ));
            }
            let flight = Arc::new(FinalizationFlight::new());
            state.remote_retire_flight = Some(flight.clone());
            Ok((flight, true))
        }
    }
    pub(super) async fn finish_remote_finalization(
        &self,
        context: &Arc<GraphCallContext>,
        flight: &Arc<FinalizationFlight>,
    ) -> Result<()> {
        let result = crate::support::task::catch_result(
            self.retire_remote_finalization_body(context), "remote retirement panicked",
        ).await;
        {
            let mut state = context.state.lock().unwrap();
            // An eligibility/discard failure is not completed retirement.
            // Joiners receive this error; a later caller may retry safely.
            if !state.drained
                && state.cleanup_errors.is_empty()
                && state
                    .remote_retire_flight
                    .as_ref()
                    .is_some_and(|current| Arc::ptr_eq(current, flight))
            {
                state.remote_retire_flight = None;
            }
        }
        flight.complete(result.clone());
        result
    }
    pub(super) async fn retire_remote_finalization_body(&self, context: &Arc<GraphCallContext>) -> Result<()> {
        let request = &context.request;
        context.closing.store(true, Ordering::Release);
        for coordinator in context.coordinators.values() {
            let mut runtime = coordinator.runtime.lock().unwrap();
            runtime.discard_request(request)?;
            runtime.release_request_tombstone(request);
        }
        context.mark_heavy_drained();
        context.run_tail_finalizers_async().await;
        // A generic finalizer error cannot prove its physical resource fence.
        // Keep the original context and completed failure flight quarantined;
        // retries must never recreate finalizers or acknowledge missing owners.
        GraphCallContext::cleanup_result(&context.state.lock().unwrap())?;
        if let Some(timeline) = &context.timeline {
            timeline.clear();
        }
        {
            let mut state = self.inner.state.write().unwrap();
            if state
                .contexts
                .get(request)
                .is_some_and(|current| Arc::ptr_eq(current, context))
            {
                state.contexts.remove(request);
                self.inner.unindex_context_if(request, context);
            }
        }
        let (waiters, releaser, uncertain, result) = {
            let mut state = context.state.lock().unwrap();
            state.drained = true;
            (
                std::mem::take(&mut state.drained_waiters),
                state.idle_releaser.take(),
                std::mem::take(&mut state.uncertain_callbacks),
                GraphCallContext::cleanup_result(&state),
            )
        };
        drop(releaser);
        drop(uncertain);
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        result
    }
    pub async fn retire_remote_graph_call_when_idle(&self, request: &RequestKey) -> Result<()> {
        if let Some(context) = self.context_for_request(request) {
            context.wait_remote_idle().await;
            return self.retire_remote_context_async(context).await;
        }
        Ok(())
    }
    pub fn receive(&self, event: Event, target: &str) -> Result<()> {
        let context = self
            .context_for_request(event.request())
            .ok_or_else(|| Error::Runtime("delivery request has no execution context".into()))?;
        context.receive(event, target)
    }
    pub fn receive_work(&self, batch: WorkBatch) -> Result<()> {
        crate::support::task::block_on(self.receive_work_async(batch))
    }
    pub async fn receive_work_async(&self, batch: WorkBatch) -> Result<()> {
        let context = self
            .context_for_request(&batch.request)
            .ok_or_else(|| Error::Runtime("work request has no execution context".into()))?;
        self.receive_context_work_async(context, batch).await
    }
    pub(crate) async fn receive_context_work_async(
        &self, context: Arc<GraphCallContext>, batch: WorkBatch,
    ) -> Result<()> {
        if let Some(status) = batch.terminal_status {
            match status {
                TerminalStatus::Cancelled => context.cancel(&batch.reason),
                TerminalStatus::Failed => context.fail_payload_async(batch.reason, None).await,
                TerminalStatus::Succeeded => {}
            }
            if context.remote {
                // A completed MM release failure remains visible until an
                // explicit fence retries it. It is not unknown DATA ownership.
                context.retry_idle_release();
                context
                    .wait_resource_release()
                    .await
                    .ok_or_else(|| Error::Runtime("remote MM release owner stopped".into()))??;
                context.retry_remote_work_after_release();
                context.maybe_finish();
                context.wait_remote_idle().await;
                // The fence may arrive while business activity still owns
                // the resource epoch. In that case the first observation
                // precedes the idle release entirely. Join its final result
                // after the physical Work flush has completed as well.
                context
                    .wait_resource_release()
                    .await
                    .ok_or_else(|| Error::Runtime("remote MM release owner stopped".into()))??;
                return GraphCallContext::cleanup_result(&context.state.lock().unwrap());
            }
            return Ok(());
        }
        let has_opened = !batch.opened.is_empty();
        let terminal = {
            let mut state = context.state.lock().unwrap();
            state
                .work
                .apply(&batch.message_id, batch.opened, batch.closed)?;
            state.lifecycle.activity.terminal().map(|status| {
                (
                    status,
                    state
                        .lifecycle
                        .terminal_error()
                        .unwrap_or_default()
                        .to_owned(),
                )
            })
        };
        if has_opened && !context.remote {
            if let Some((status, reason)) = terminal {
                context.schedule_remote_fence(status, reason);
            }
        }
        context.maybe_finish();
        Ok(())
    }
    pub fn cancel_gc(&self, request: &RequestKey, reason: &str) -> bool {
        let scheduler = self.scheduler();
        let queued = scheduler.cancel(request.session_id(), Some(request.gc_id()));
        if let Some(context) = self.context_for_request(request) {
            context.cancel(reason);
            true
        } else {
            scheduler.on_gc_finished(request.session_id(), request.gc_id());
            !queued.is_empty()
        }
    }
    pub fn cancel_session(&self, session: &str, reason: &str) -> Vec<RequestKey> {
        let scheduler = self.scheduler();
        let mut requests = scheduler
            .gc_ids_for_session(session)
            .into_iter()
            .map(|gc| RequestKey::new(session, gc))
            .collect::<Result<Vec<_>>>()
            .unwrap_or_default();
        let contexts = self
            .inner
            .state
            .read()
            .unwrap()
            .contexts
            .values()
            .filter(|context| context.request.session_id() == session)
            .cloned()
            .collect::<Vec<_>>();
        for context in contexts {
            if !requests.contains(&context.request) {
                requests.push(context.request.clone());
            }
        }
        for request in &requests {
            self.cancel_gc(request, reason);
        }
        requests
    }
    pub async fn close(&self) -> Result<()> {
        let contexts = {
            let mut state = self.inner.state.write().unwrap();
            state.accepting = false;
            self.inner.accepting.store(false, Ordering::Release);
            state
                .contexts
                .values()
                .chain(state.initialization_rollbacks.values())
                .cloned()
                .collect::<Vec<_>>()
        };
        for context in &contexts {
            if !context.state.lock().unwrap().initialization_failed {
                context.cancel("control-flow engine shutdown");
            }
        }
        // Cancellation can unblock an initializer's SDK work, but cleanup
        // must not overtake finalizer registration or failure rollback.
        for context in &contexts {
            let _ = context.initialized_future().await;
        }
        let mut errors = vec![];
        let contexts = contexts
            .into_iter()
            .map(|context| {
                let close = (context.remote
                    && !context.state.lock().unwrap().initialization_failed)
                    .then(|| context.close_remote_physical());
                (context, close)
            })
            .collect::<Vec<_>>();
        for (context, close) in contexts {
            let outcome = match close {
                Some(close) => close.await,
                None => context.wait_drained().await,
            };
            if let Some(Err(error)) = outcome {
                errors.push(error.to_string());
            }
        }
        self.inner.forwards.clear();
        for runtime in self.inner.runtimes.values().flat_map(|runtime| runtime.iter()) {
            runtime.lock().unwrap().close();
        }
        let cancel_probe = self.inner.cancel_probe.lock().unwrap().take();
        drop(cancel_probe);
        let initializer = self.inner.context_initializer.lock().unwrap().take();
        drop(initializer);
        let initializer = self.inner.async_context_initializer.lock().unwrap().take();
        drop(initializer);
        let materializer = self.inner.inbound_materializer.lock().unwrap().take();
        self.inner
            .has_inbound_materializer
            .store(false, Ordering::Release);
        let inbound_export = self.inner.inbound_export.lock().unwrap().take();
        drop((materializer,inbound_export));
        if errors.is_empty() {
            Ok(())
        } else {
            Err(Error::Runtime(errors.join("; ")))
        }
    }
    /// A component may tear down its callback transport only after this
    /// engine's original physical drain succeeds. The caller retains its own
    /// callback owner; no request or resource lifecycle is duplicated here.
    pub async fn close_with(&self, tail:omni_native_runtime::close_service::Close)->Result<()> {
        self.close().await?;
        crate::roles::shutdown::run_close(&tail).await.map_err(Error::Runtime)
    }
    pub(super) fn resolve_graph_call(&self, value: &str) -> Result<String> {
        if self.inner.plan.graph_call_nodes.contains_key(value) {
            return Ok(value.into());
        }
        let candidates: Vec<_> = self
            .inner
            .plan
            .graph_call_nodes
            .iter()
            .filter(|(key, node)| node.call_name == value || key.ends_with(&format!(".{value}")))
            .map(|(key, _)| key.clone())
            .collect();
        if candidates.len() != 1 {
            return Err(Error::Runtime(format!(
                "graph call {value:?} is not uniquely defined: {candidates:?}"
            )));
        }
        Ok(candidates[0].clone())
    }
}
