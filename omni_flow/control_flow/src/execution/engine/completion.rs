//! Graph context completion; state remains owned by engine::GraphCallContext.
use super::*;

impl GraphCallContext {
    pub fn make_result_event(
        &self,
        kind: ResultKind,
        data: Fields,
        identity: Vec<Canonical>,
        error: Option<String>,
    ) -> Result<ResultEnvelope> {
        let kind_name =
            serde_json::to_value(kind).map_err(|error| Error::Protocol(error.to_string()))?;
        let mut parts = vec![
            self.request.canonical(),
            kind_name
                .as_str()
                .ok_or_else(|| Error::Protocol("result kind must serialize as text".into()))?
                .into(),
        ];
        parts.extend(identity);
        let identity = deterministic_id("result-event", parts)?;
        let sequence = u64::from_str_radix(&identity[..16], 16)
            .map_err(|error| Error::Protocol(error.to_string()))?;
        make_result(self.request.clone(), sequence, kind, data, error)
    }


    /// Await physical completion without a transport worker fallback.
    pub async fn send_result_async(self: &Arc<Self>, event: ResultEnvelope) -> Result<()> {
        if event.request != self.request {return Err(Error::Protocol("result request does not match sender".into()));}
        let engine=self.engine()?;
        if let Some(transport)=&self.execution_transport(&engine) {
            transport.clone().start_publish_result(event).await
        } else {ControlFlowEngine {inner:engine}.receive_result_async(event).await.map(|_|())}
    }

    pub fn fail(self: &Arc<Self>, error: String) {
        crate::support::task::block_on(self.fail_payload_async(error, None));
    }
    pub(crate) fn fail_error(self: &Arc<Self>, error: &Error) {
        crate::support::task::block_on(self.fail_error_async(error.clone()));
    }
    pub(crate) async fn fail_error_async(self: &Arc<Self>, error: Error) {
        let payload=match &error {Error::Business{exception_type,message,traceback}=>Some(json!({"exception_type":exception_type,"message":message,"traceback":traceback,"error_msg":error.to_string()}).as_object().unwrap().clone()),_=>None};
        self.fail_payload_async(error.to_string(), payload).await;
    }
    pub(super) async fn fail_payload_async(self: &Arc<Self>, error: String, payload: Option<Fields>) {
        let cancelled = payload.as_ref().and_then(|p|p.get("exception_type"))
            .and_then(Value::as_str) == Some("CancelledError");
        let status = if cancelled {TerminalStatus::Cancelled} else {TerminalStatus::Failed};
        let fence = {
            let mut state = self.state.lock().unwrap();
            let changed = if cancelled {state.lifecycle.observe_cancel(error.clone())}
                else {state.lifecycle.fail(error.clone(), payload.clone())};
            changed.then(|| {
                // Failure and cancellation can each transition once. Reserve
                // before publishing terminal state to concurrent idle checks.
                state.lifecycle.activity.acquire("fence-admission", 1)
                    .expect("at most two terminal fence admissions");
                FenceAdmission(self.clone())
            })
        };
        if let Some(_fence) = fence {
            if self.remote {
                if let Ok(engine) = self.engine() {
                    if self.execution_transport(&engine).is_some() {
                        let mut payload = payload.unwrap_or_else(|| {
                            json!({"error_msg":error}).as_object().unwrap().clone()
                        });
                        if cancelled {payload.insert("cancelled".into(), Value::Bool(true));}
                        if self.state.lock().unwrap().resource_uncertain {
                            payload.insert(
                                "remote_resource_drain_unconfirmed".into(),
                                Value::Bool(true),
                            );
                        }
                        let traceback = payload
                            .get("traceback")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let result = self.make_result_event(
                            ResultKind::Error,
                            payload,
                            vec![
                                "failure-candidate".into(),
                                // Distinct participants may report the same error concurrently.
                                // Keep each physical publication owned by its context incarnation.
                                self.work_instance.as_str().into(),
                                error.as_str().into(),
                                traceback.into(),
                            ],
                            Some(error.clone()),
                        );
                        if let Ok(result) = result {
                            if let Err(error) = self.send_result_async(result).await {
                                self.state
                                    .lock()
                                    .unwrap()
                                    .cleanup_errors
                                    .push(error.to_string());
                            }
                        }
                    }
                }
            }
            self.install_fence(status, error);
        }
        self.maybe_finish();
    }
    pub fn cancel(self: &Arc<Self>, reason: &str) {
        self.cancel_impl(reason, false);
    }
    pub(super) fn observe_cancel(self: &Arc<Self>, reason: &str) {
        self.cancel_impl(reason, true);
    }
    fn cancel_impl(self: &Arc<Self>, reason: &str, observed: bool) {
        let fence = {
            let mut state = self.state.lock().unwrap();
            // Remote finalization is claimed under this lock only after all
            // admitted business and MM release have physically drained. Its
            // terminal resource owner may already have retired the gate while
            // an SDK finalizer is still running. A late shutdown must join that
            // owner, not create a new idle-release epoch on the retired gate.
            // Idle contexts between activations have no finalization flight
            // and still execute the normal cancellation fence below.
            if self.remote && state.remote_retire_flight.is_some() {
                return;
            }
            let changed = if observed {
                state.lifecycle.observe_cancel(reason.into())
            } else {
                state.lifecycle.cancel(reason.into())
            };
            changed.then(|| {
                state.lifecycle.activity.acquire("fence-admission", 1)
                    .expect("at most two terminal fence admissions");
                FenceAdmission(self.clone())
            })
        };
        if fence.is_some() {
            self.install_fence(TerminalStatus::Cancelled, reason.into());
        }
        let queued = {
            let mut state = self.state.lock().unwrap();
            if !state.source_scheduled {
                state.source_scheduled = true;
                state.lifecycle.close_source();
                let _ = Self::record_work(&mut state, vec![], vec!["source".into()]);
                true
            } else {
                false
            }
        };
        if queued {
            self.notify_source_drained();
        }
        drop(fence);
        self.maybe_finish();
    }
    pub(super) fn install_fence(self: &Arc<Self>, status: TerminalStatus, reason: String) {
        // A rejected DATA admission can still own MM allocation waiters.
        // Its control-only participant must complete physical release before
        // acknowledging the fence, just as an admitted business participant.
        self.mark_resource_activity();
        let transport_ready = self.initialization.0.lock().unwrap().transport_ready;
        if transport_ready { self.publish_transport_status(status); }
        self.signal_work_aborted();
        self.cancellation.cancel();
        let outcome = if status == TerminalStatus::Failed {
            ActivationOutcome::Failed
        } else {
            ActivationOutcome::Cancelled
        };
        for coordinator in self.coordinators.values() {
            coordinator.fence(outcome, reason.clone());
        }
        if !self.remote {
            self.schedule_remote_fence(status, reason);
        }
    }
    pub(super) fn schedule_remote_fence(self: &Arc<Self>, status: TerminalStatus, reason: String) {
        let Ok(engine) = self.engine() else {
            return;
        };
        let Some(transport) = self.execution_transport(&engine).clone() else {
            return;
        };
        {
            let mut state = self.state.lock().unwrap();
            if state.finishing {
                return;
            }
            if let Err(error) = state.lifecycle.activity.acquire("remote-fence", 1) {
                state.cleanup_errors.push(error.to_string());
                return;
            }
        }
        let context = self.clone();
        let owner = engine.clone();
        let registered = {
            let state = self.initialization.0.lock().unwrap();
            state.done && state.transport_ready
        };
        let waiting = context.clone();
        let started = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if registered {
                // Preserve native nonblocking submission on the caller thread
                // once setup has completed; only pending setup needs a waiter.
                transport.start_fence(self.request.clone(), status, reason)
            } else {
                Box::pin(async move {
                    match waiting.initialized_future().await {
                        Some(Ok(())) => transport.start_fence(waiting.request.clone(), status, reason).await,
                        // Failed setup retains its original rollback/physical
                        // owner; no admitted graph exists to broadcast into.
                        Some(Err(_)) => Ok(()),
                        None => Err(Error::Runtime("context initialization owner stopped".into())),
                    }
                }) as crate::execution::registry::ForwardFuture
            }
        }));
        match started {
            Ok(operation) => {
                crate::support::task::Task::spawn_background(async move {
                    let result = crate::support::task::catch_result(operation, "remote fence panicked").await;
                    if let Err(error) = result { context.mark_work_incomplete(error.to_string()); }
                    context.finish_remote_fence();
                    drop(owner);
                });
            }
            Err(_) => {
                self.mark_work_incomplete("remote fence panicked".into());
                self.finish_remote_fence();
            }
        }
    }
    pub(super) fn publish_transport_status(&self, status: TerminalStatus) {
        if let Ok(engine) = self.engine() {
            if let Some(transport) = &self.execution_transport(&engine) {
                if let Err(error) = transport.publish_terminal_status(&self.request, status) {
                    self.state.lock().unwrap().cleanup_errors.push(error.to_string());
                }
            }
        }
    }
    pub(super) fn finish_remote_fence(self: &Arc<Self>) {
        let _ = self
            .state
            .lock()
            .unwrap()
            .lifecycle
            .activity
            .release("remote-fence", 1);
        self.maybe_finish();
    }
    pub(super) fn maybe_finish(self: &Arc<Self>) {
        let (work_waiters_empty, remote_waiters_empty, activity_idle, can_idle_release) = {
            let state = self.state.lock().unwrap();
            (
                state.work_idle_waiters.is_empty(),
                state.remote_idle_waiters.is_empty(),
                state.lifecycle.activity.idle(),
                state.can_attempt_idle_release(),
            )
        };
        if !work_waiters_empty {
            self.notify_work_idle();
        }
        if can_idle_release {
            self.maybe_release_idle();
        }
        if !activity_idle && !can_idle_release {
            return;
        }
        if self.remote {
            if !remote_waiters_empty {
                self.notify_remote_idle();
            }
            // A partial join retains its allocation, but already processed
            // ingress must still close its causal Work at the owner. Resource
            // release and idle retirement separately check retained inputs.
            let engine = self.engine().ok();
            let engine_closed = engine
                .as_ref()
                .is_some_and(|engine| !engine.accepting.load(Ordering::Acquire));
            let flush = {
                let mut state = self.state.lock().unwrap();
                if state.lifecycle.activity.idle()
                    && !state.remote_flushing
                    && !state.work_incomplete
                    && (!state.idle_releasing || state.lifecycle.activity.terminal().is_none())
                    && (!state.work_inputs.is_empty()
                        || !state.work_outputs.is_empty()
                        || engine_closed)
                {
                    state.remote_flushing = true;
                    true
                } else {
                    false
                }
            };
            if !flush {
                self.schedule_remote_retirement();
            }
            if flush {
                if let Some(engine) = engine {
                    let context = self.clone();
                    let owner = engine.clone();
                    if let Err(error) = crate::support::task::Task::try_spawn_background(async move {
                        context.flush_remote_work_async().await;
                        drop(owner);
                    }) {
                        let mut state = self.state.lock().unwrap();
                        state.remote_flushing = false;
                        state.cleanup_errors.push(error.to_string());
                    }
                } else {
                    self.state.lock().unwrap().remote_flushing = false;
                }
            }
            return;
        }
        let finish = {
            let mut state = self.state.lock().unwrap();
            if state.lifecycle.activity.idle() && !state.work_inputs.is_empty() {
                let closed = state.work_inputs.drain().collect();
                if let Err(error) = Self::record_work(&mut state, vec![], closed) {
                    state.lifecycle.fail(error.to_string(), None);
                }
            }
            if !state.registration_pending
                && !(state.retain_results && state.consumed_results<state.lifecycle.results.results().len())
                && !state.finishing
                && state.lifecycle.activity.idle()
                && (state.work.idle()
                    || state.work_incomplete && state.lifecycle.activity.terminal().is_some())
            {
                state.finishing = true;
                true
            } else {
                false
            }
        };
        if finish {
            self.closing.store(true, Ordering::Release);
            let context = self.clone();
            if let Ok(engine) = self.engine() {
                let owner = engine.clone();
                if let Err(error) = crate::support::task::Task::try_spawn_background(async move {
                    context.finish_body().await;
                    drop(owner);
                }) {
                    let mut state = self.state.lock().unwrap();
                    state.finishing = false;
                    self.closing.store(false, Ordering::Release);
                    state.cleanup_errors.push(error.to_string());
                }
            } else {
                let mut state = self.state.lock().unwrap();
                state.finishing = false;
                self.closing.store(false, Ordering::Release);
            }
        }
    }
    pub(super) fn retry_remote_work_after_release(self: &Arc<Self>) {
        let Ok(engine) = self.engine() else {
            return;
        };
        {
            let mut state = self.state.lock().unwrap();
            if !state.work_incomplete
                || state.resource_uncertain
                || state.remote_flushing
                || !state.lifecycle.activity.idle()
                || state.work_inputs.is_empty() && state.work_outputs.is_empty()
            {
                return;
            }
            state.remote_flushing = true;
        }
        let context = self.clone();
        let owner = engine.clone();
        if let Err(error) = crate::support::task::Task::try_spawn_background(async move {
            context.flush_remote_work_async().await;
            drop(owner);
        }) {
            let mut state = self.state.lock().unwrap();
            state.remote_flushing = false;
            state.cleanup_errors.push(error.to_string());
        }
    }
    #[cfg(test)]
    pub(super) fn flush_remote_work(self: &Arc<Self>) {
        crate::support::task::block_on(self.flush_remote_work_async());
    }
    pub(super) async fn flush_remote_work_async(self: &Arc<Self>) {
        let Ok(engine) = self.engine() else {
            return;
        };
        loop {
            let batch = {
                let mut state = self.state.lock().unwrap();
                if !state.lifecycle.activity.idle() {
                    state.remote_flushing = false;
                    return;
                }
                if let Some(batch) = state.failed_work_batches.first().cloned() {
                    for identity in &batch.opened {
                        state.work_outputs.remove(identity);
                    }
                    for identity in &batch.closed {
                        state.work_inputs.remove(identity);
                    }
                    Some(batch)
                } else if state.work_outputs.is_empty() && state.work_inputs.is_empty() {
                    None
                } else {
                    let opened = state.work_outputs.drain().collect::<Vec<_>>();
                    let closed = state.work_inputs.drain().collect::<Vec<_>>();
                    let work_prefix = self.execution_work_prefix.get_or_init(|| {
                        crate::protocol::ids::ExecutionWorkPrefix::new(
                            &self.request,
                            engine.options.local_role.as_deref().unwrap_or(""),
                            &self.work_instance,
                        )
                    });
                    let message_id = work_prefix.finish_serial(state.serial);
                    state.serial += 1;
                    Some(WorkBatch {
                        request: self.request.clone(),
                        message_id,
                        opened,
                        closed,
                        terminal_status: None,
                        reason: String::new(),
                    })
                }
            };
            let Some(batch) = batch else {
                break;
            };
            if self
                .state
                .lock()
                .unwrap()
                .lifecycle
                .activity
                .terminal()
                .is_some()
            {
                let release = self
                    .wait_resource_release()
                    .await
                    .unwrap_or_else(|| {
                        Err(Error::Runtime("remote MM release owner stopped".into()))
                    });
                if release.is_err() {
                    // Freeze the unsent batch too. A later successful MM retry
                    // publishes this exact envelope, while the pending identities
                    // remain available to physical-ownership diagnostics.
                    self.retain_failed_work_batch(batch);
                    self.signal_work_incomplete(None);
                    self.state.lock().unwrap().remote_flushing = false;
                    self.notify_remote_idle();
                    self.schedule_remote_retirement();
                    return;
                }
            }
            let result = if let Some(transport) = &self.execution_transport(&engine) {
                transport.clone().start_publish_work(batch.clone()).await
            } else {Err(Error::Runtime("remote context has no work owner transport".into()))};
            if let Err(error) = result {
                let origin_already_cancelled = self
                    .execution_transport(&engine)
                    .is_some_and(|t| t.is_delivery_rejected(&error))
                    && self
                        .state
                        .lock()
                        .unwrap()
                        .lifecycle
                        .activity
                        .terminal()
                        == Some(TerminalStatus::Cancelled);
                if origin_already_cancelled {
                    // The origin definitively rejected our late flush because the request
                    // is already terminal/cancelled while this participant is also cancelled.
                    // Avoid quarantining local resource release on an already-closed request.
                    self.state.lock().unwrap().remote_flushing = false;
                    self.notify_remote_idle();
                    self.schedule_remote_retirement();
                    return;
                }
                self.retain_failed_work_batch(batch);
                self.mark_work_incomplete(error.to_string());
                // The owner may have accepted a timed-out control batch. Keep
                // its identities for diagnostics and report an uncertain
                // drain instead of silently waiting forever or closing work.
                // Keep the physical flush flight live through failure
                // publication; an orphan timer must not retire its owner
                // between the failed Work ACK and the owner's ERROR ACK.
                self.fail_payload_async(format!("remote work settlement failed: {error}"), None).await;
                self.state.lock().unwrap().remote_flushing = false;
                self.notify_remote_idle();
                self.schedule_remote_retirement();
                return;
            }
            self.state
                .lock()
                .unwrap()
                .failed_work_batches
                .retain(|failed| failed.message_id != batch.message_id);
        }
        {
            self.state.lock().unwrap().remote_flushing = false;
        }
        self.schedule_remote_retirement();
        self.notify_remote_idle();
        if !engine.accepting.load(Ordering::Acquire) {
            let context = self.clone();
            // Delegate to the single retirement owner rather than racing
            // `retire_remote_context_async` against an active `close_remote_physical`
            // flight that may currently hold `idle_releasing`.
            if !context.retirement_active() {
                let _ = context.close_remote_physical();
            }
        } else {
            self.maybe_finish();
        }
    }
    pub(super) fn retain_failed_work_batch(&self, batch: WorkBatch) {
        let mut state = self.state.lock().unwrap();
        state.work_outputs.extend(batch.opened.iter().cloned());
        state.work_inputs.extend(batch.closed.iter().cloned());
        if !state
            .failed_work_batches
            .iter()
            .any(|existing| existing.message_id == batch.message_id)
        {
            state.failed_work_batches.push(batch);
        }
    }

    pub(super) async fn finish_body(self: &Arc<Self>) {
        let Ok(engine) = self.engine() else {
            return;
        };
        if let Some(transport) = &self.execution_transport(&engine) {
            let result = crate::support::task::catch_result(transport.clone().start_flush(self.request.clone()), "transport flush panicked").await;
            if let Err(error) = result {
                self.state
                    .lock()
                    .unwrap()
                    .lifecycle
                    .fail(format!("pre-finish transport flush failed: {error}"), None);
            }
        }
        let status = self
            .state
            .lock()
            .unwrap()
            .lifecycle
            .activity
            .terminal()
            .unwrap_or(TerminalStatus::Succeeded);
        if let Some(transport) = &self.execution_transport(&engine) {
            let result = crate::support::task::catch_result(transport.clone().start_begin_closing(self.request.clone(), status), "transport closing panicked").await;
            if let Err(error) = result {
                self.state
                    .lock()
                    .unwrap()
                    .lifecycle
                    .fail(format!("transport closing failed: {error}"), None);
            }
        }
        let frozen = {
            let mut state = self.state.lock().unwrap();
            if !state.lifecycle.activity.idle() {
                state.finishing = false;
                self.closing.store(false, Ordering::Release);
                return;
            }
            state.lifecycle.results.begin_closing();
            match state.lifecycle.freeze_settled() {
                Ok(settled) => settled.terminal_result,
                Err(error) => {
                    state.cleanup_errors.push(error.to_string());
                    return;
                }
            }
        };
        let terminal_status = frozen.terminal_status.unwrap_or(status);
        if let Err(error) = self.send_result_async(frozen).await {
            self.state
                .lock()
                .unwrap()
                .cleanup_errors
                .push(error.to_string());
        }
        if let Some(transport) = &self.execution_transport(&engine) {
            let result = crate::support::task::catch_result(transport.clone().start_mark_terminal(self.request.clone(), terminal_status), "terminal marking panicked").await;
            if let Err(error) = result {
                self.state
                    .lock()
                    .unwrap()
                    .cleanup_errors
                    .push(error.to_string());
            }
        }
        let (result, finished_waiters, started_waiters) = {
            let mut state = self.state.lock().unwrap();
            state.finished = true;
            // Streaming consumers already observe the retained result store.
            // Only terminal waiters need a separate snapshot at this point.
            let result = if state.finished_waiters.is_empty() {
                Vec::new()
            } else {
                state.lifecycle.results.results().to_vec()
            };
            (
                result,
                std::mem::take(&mut state.finished_waiters),
                std::mem::take(&mut state.started_waiters),
            )
        };
        {
            let mut state = engine.state.write().unwrap();
            if let Some(queue) = state.sessions.get_mut(self.request.session_id()) {
                queue.retain(|request| request != &self.request);
                if queue.is_empty() {
                    state.sessions.remove(self.request.session_id());
                }
            }
        }
        let scheduler = engine.scheduler.lock().unwrap().clone();
        scheduler.on_gc_finished(self.request.session_id(), self.request.gc_id());
        for waiter in finished_waiters {
            waiter.resolve(result.clone());
        }
        self.notify_results();
        for waiter in started_waiters {
            waiter.resolve(false);
        }
        self.state.lock().unwrap().tail_ready = true;
        self.maybe_finish_tail();
    }
    pub(super) fn maybe_finish_tail(self: &Arc<Self>) {
        let Ok(engine) = self.engine() else {
            return;
        };
        {
            let mut state = self.state.lock().unwrap();
            if !state.tail_ready || state.drained || state.tail_running || state.idle_releasing {
                return;
            }
            state.tail_running = true;
        }
        let context = self.clone();
        let owner = engine.clone();
        if let Err(error) = crate::support::task::Task::try_spawn_background(async move {
            context.finish_tail().await;
            drop(owner);
        }) {
            let mut state = self.state.lock().unwrap();
            state.tail_running = false;
            state.cleanup_errors.push(error.to_string());
        }
    }
    pub(super) fn abort_initialization(self: &Arc<Self>) {
        let Ok(engine) = self.engine() else {
            return;
        };
        {
            let mut state = self.state.lock().unwrap();
            state.initialization_failed = true;
            state.registration_pending = false;
            state.lifecycle.close_source();
            state.finished = true;
        }
        {
            let mut state = engine.state.write().unwrap();
            state
                .initialization_rollbacks
                .insert(Arc::as_ptr(self) as usize, self.clone());
            if state
                .contexts
                .get(&self.request)
                .is_some_and(|context| Arc::ptr_eq(context, self))
            {
                state.contexts.remove(&self.request);
                engine.unindex_context_if(&self.request, self);
            }
            if let Some(queue) = state.sessions.get_mut(self.request.session_id()) {
                queue.retain(|request| request != &self.request);
                if queue.is_empty() {
                    state.sessions.remove(self.request.session_id());
                }
            }
        }
        if let Some(transport) = &self.execution_transport(&engine) {
            if let Err(error) = transport.abort_registration(self) {
                self.state
                    .lock()
                    .unwrap()
                    .cleanup_errors
                    .push(error.to_string());
            }
        }
        {
            let mut state = self.state.lock().unwrap();
            state.tail_ready = true;
        }
        // The source and ingress have never been admitted. Resource cleanup
        // retains its physical owner on the tail executor, without publishing
        // an ERROR or installing a terminal tombstone for an unstarted call.
        self.maybe_finish_tail();
    }
    pub(super) async fn finish_tail(self: &Arc<Self>) {
        let Ok(engine) = self.engine() else {
            return;
        };
        let initialization_failed = self.state.lock().unwrap().initialization_failed;
        let mut coordinators = self
            .coordinators
            .values()
            .filter(|_| !initialization_failed)
            .collect::<Vec<_>>();
        coordinators.sort_unstable_by(|left, right| left.node_key.cmp(&right.node_key));
        for coordinator in coordinators {
            #[cfg(test)]
            tail_contract_tests::before_discard(self, &coordinator.node_key);
            let mut runtime = coordinator.runtime.lock().unwrap();
            let result = runtime.discard_request(&self.request);
            runtime.release_request_tombstone(&self.request);
            drop(runtime);
            #[cfg(test)]
            let result = result
                .and_then(|_| tail_contract_tests::after_discard(self, &coordinator.node_key));
            if let Err(error) = result {
                self.state
                    .lock()
                    .unwrap()
                    .cleanup_errors
                    .push(error.to_string());
            }
        }
        if let Some(transport) = self.execution_transport(&engine).as_ref().filter(|_| !initialization_failed) {
            if let Err(error) = transport.discard_request_handlers(&self.request) {
                self.state
                    .lock()
                    .unwrap()
                    .cleanup_errors
                    .push(error.to_string());
            }
        }
        #[cfg(test)]
        tail_contract_tests::before_heavy_drained(self);
        self.mark_heavy_drained();
        self.run_tail_finalizers_async().await;
        if let Some(transport) = self.execution_transport(&engine).as_ref().filter(|_| !initialization_failed) {
            if let Err(error) = transport.cleanup_request(&self.request) {
                self.state
                    .lock()
                    .unwrap()
                    .cleanup_errors
                    .push(error.to_string());
            }
        }
        if let Some(timeline) = &self.timeline {
            timeline.clear();
        }
        {
            let mut state = engine.state.write().unwrap();
            state
                .initialization_rollbacks
                .remove(&(Arc::as_ptr(self) as usize));
            if state
                .contexts
                .get(&self.request)
                .is_some_and(|current| Arc::ptr_eq(current, self))
            {
                state.contexts.remove(&self.request);
                engine.unindex_context_if(&self.request, self);
            }
        }
        let (waiters, releaser, uncertain) = {
            let mut state = self.state.lock().unwrap();
            state.inputs = None;
            state.started_coordinators.clear();
            state.lane_tails.clear();
            state.logical_order_tails.clear();
            state.open_leases.clear();
            state.sealed_leases.clear();
            state.sealing_leases.clear();
            state.children.clear();
            state.tail_running = false;
            state.drained = true;
            (
                std::mem::take(&mut state.drained_waiters),
                state.idle_releaser.take(),
                std::mem::take(&mut state.uncertain_callbacks),
            )
        };
        drop(releaser);
        drop(uncertain);
        for waiter in waiters {
            let result = Self::cleanup_result(&self.state.lock().unwrap());
            waiter.resolve(result);
        }
    }
}

// Covers synchronous cancellation callback admission as well as native fence
// registration. Cleanup jobs take their own activity before this guard retires.
struct FenceAdmission(Arc<GraphCallContext>);
impl Drop for FenceAdmission {
    fn drop(&mut self) {
        if let Err(error) = self.0.release_activity("fence-admission") {
            self.0.state.lock().unwrap().cleanup_errors.push(error.to_string());
        }
    }
}
