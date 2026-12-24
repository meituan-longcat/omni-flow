//! Engine context operations; shared state is declared in engine.rs.
use super::*;

impl GraphCallContext {
    pub(crate) fn retain_execution_constraint(&self,guard:Box<dyn Send+Sync>) {self.execution_constraints.lock().unwrap().push(guard);}

    pub fn is_native_execution(&self) -> bool { self.native_execution.is_some() }
    pub(super) fn forwards(&self, engine: &EngineInner) -> ForwardRegistry {
        self.native_execution.as_ref().map_or_else(||engine.forwards.clone(), |bindings|bindings.forwards.clone())
    }
    pub(super) fn execution_transport(&self, engine: &EngineInner) -> Option<Arc<dyn ExecutionTransport>> {
        self.execution_transport.clone().or_else(|| engine.transport.clone())
    }
    /// Identity of this original physical Work generation, not its external name.
    pub(crate) fn physical_generation(&self) -> &str { &self.work_instance }
    /// A native preflight can reject this input before acquiring any reader.
    /// This proves only the delivery boundary: the original request owner must
    /// still join partial global IO and actual business/resource finalizers.
    pub(crate) fn reject_unacquired_input(self:&Arc<Self>, request:&RequestKey, delivery:&str, target:&str, reason:String)->Error {
        let live=self.engine().ok().and_then(|engine|engine.lookup_context(&self.request));
        if request!=&self.request || delivery.is_empty()
            || !self.coordinators.contains_key(target)
            || !live.is_some_and(|context|Arc::ptr_eq(&context,self)) {
            return Error::Runtime("unacquired input proof does not match the live context generation".into());
        }
        Error::DeliveryRejected(format!("input reader not acquired: {reason}"))
    }

    /// Explicit paired contract: this activation holds no temporary tensors,
    /// input mappings or pending MM IO while waiting for external input. Its
    /// activity remains live for cancellation and physical graph drain.
    pub fn begin_resource_free_wait(self: &Arc<Self>, node: &str, activation: &str) -> Result<()> {
        let coordinator = self.coordinators.get(node).ok_or_else(|| Error::Runtime("unknown wait node".into()))?;
        let runtime = coordinator.runtime.lock().unwrap();
        if !runtime.running_activations().any(|item| item.activation_id == activation) {
            return Err(Error::Runtime("resource-free wait requires a running activation".into()));
        }
        {
            let mut state = self.state.lock().unwrap();
            if !state.resource_free_waits.insert(activation.into()) {
                return Err(Error::Runtime("nested resource-free wait".into()));
            }
        }
        drop(runtime);
        self.maybe_release_idle();
        Ok(())
    }
    /// Restore the resource holder before observing the old epoch's fence;
    /// no new idle release can race the business continuation.
    pub fn end_resource_free_wait(&self, activation: &str) -> Result<Promise<Result<()>>> {
        {
            let mut state = self.state.lock().unwrap();
            if !state.resource_free_waits.remove(activation) {
                return Err(Error::Runtime("unpaired resource-free wait".into()));
            }
        }
        Ok(self.wait_resource_release())
    }

    /// Called only after the embedding has installed the physical finalizer
    /// responsible for resources prepared before context construction.
    pub(crate) fn claim_initialization_cleanup(&self) {
        self.state.lock().unwrap().initialization_cleanup_owned = true;
    }
    pub(crate) fn owns_initialization_cleanup(&self) -> bool {
        self.state.lock().unwrap().initialization_cleanup_owned
    }

    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }
    pub fn register_resource_uncertain(&self, callback: ResourceUncertain) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.finishing {
            return Err(Error::Settled);
        }
        state.uncertain_callbacks.push(callback);
        Ok(())
    }
    pub(super) fn mark_work_incomplete(&self, reason: String) {
        self.signal_work_incomplete(Some(reason));
    }
    pub fn signal_work_incomplete(&self, reason: Option<String>) {
        let (callback, waiters) = {
            let mut state = self.state.lock().unwrap();
            state.work_incomplete = true;
            let callback =
                if let Some(reason) = reason.as_ref().filter(|_| !state.resource_uncertain) {
                    state.resource_uncertain = true;
                    state
                        .cleanup_errors
                        .push(format!("remote resource drain unconfirmed: {reason}"));
                    state.uncertain_callbacks.clone()
                } else {
                    Vec::new()
                };
            (callback, std::mem::take(&mut state.work_incomplete_waiters))
        };
        for callback in callback {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                callback(reason.clone().expect("quarantine callbacks require a reason"))))
                .unwrap_or_else(|_| Err(Error::Runtime("resource quarantine callback panicked".into())));
            if let Err(error) = result {
                self.state
                    .lock()
                    .unwrap()
                    .cleanup_errors
                    .push(error.to_string());
            }
        }
        for waiter in waiters {
            waiter.resolve(());
        }
        self.notify_work_idle();
    }
    pub fn signal_work_aborted(&self) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            state.work_aborted = true;
            std::mem::take(&mut state.work_aborted_waiters)
        };
        for waiter in waiters {
            waiter.resolve(());
        }
        self.notify_work_idle();
    }
    pub fn wait_work_aborted(&self) -> Promise<()> {
        let (ready, future) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if !state.work_aborted {
                state.work_aborted_waiters.push(ready);
                return future;
            }
        }
        ready.resolve(());
        future
    }
    pub fn replace_work_ledger(&self, ledger: WorkLedger) {
        self.state.lock().unwrap().work = ledger;
        self.notify_work_idle();
    }
    pub fn work_snapshot(&self) -> Value {
        self.state.lock().unwrap().work.snapshot()
    }
    pub fn apply_work(
        &self,
        record: &str,
        opened: Vec<String>,
        closed: Vec<String>,
    ) -> Result<bool> {
        let result = self
            .state
            .lock()
            .unwrap()
            .work
            .apply(record, opened, closed);
        self.notify_work_idle();
        result
    }
    pub fn wait_work_idle(&self, incomplete: bool) -> Promise<()> {
        let (ready, future) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if !state.work.idle()
                && !(if incomplete {
                    state.work_incomplete
                } else {
                    state.work_aborted
                })
            {
                state.work_idle_waiters.push((incomplete, ready));
                return future;
            }
        }
        ready.resolve(());
        future
    }
    pub(super) fn notify_work_idle(&self) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            let mut pending = vec![];
            let mut ready = vec![];
            for (incomplete, waiter) in std::mem::take(&mut state.work_idle_waiters) {
                if state.work.idle()
                    || if incomplete {
                        state.work_incomplete
                    } else {
                        state.work_aborted
                    }
                {
                    ready.push(waiter);
                } else {
                    pending.push((incomplete, waiter));
                }
            }
            state.work_idle_waiters = pending;
            ready
        };
        for waiter in waiters {
            waiter.resolve(());
        }
    }
    pub fn signal_finished(&self) {
        let (result, waiters) = {
            let mut state = self.state.lock().unwrap();
            state.finished = true;
            (
                state.lifecycle.results.results().to_vec(),
                std::mem::take(&mut state.finished_waiters),
            )
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        self.notify_results();
    }
    pub fn reserve_control(self: &Arc<Self>) -> Result<()> {
        let limit = self.engine()?.options.max_pending_controls;
        let result = {
            let mut state = self.state.lock().unwrap();
            if state
                .lifecycle
                .activity
                .counts()
                .get("control")
                .copied()
                .unwrap_or(0)
                >= limit as u64
            {
                Err(Error::Capacity(
                    "request control-action admission capacity exceeded".into(),
                ))
            } else {
                state.lifecycle.activity.acquire("control", 1)
            }
        };
        if let Err(failure) = &result {
            self.fail(failure.to_string());
        }
        result
    }
    pub(crate) fn retain_cancel_callback(&self) -> Result<bool> {
        let mut state = self.state.lock().unwrap();
        if state.finishing || state.drained || state.remote_retire_flight.is_some() {
            return Ok(false);
        }
        state.lifecycle.activity.acquire("cancel-hook", 1)?;
        drop(state);
        self.cancel_retirement_deadlines();
        Ok(true)
    }
    pub(crate) fn release_cancel_callback(self: &Arc<Self>) {
        if let Err(error) = self.release_activity("cancel-hook") {
            self.state.lock().unwrap().cleanup_errors.push(error.to_string());
        }
    }
    pub(crate) fn record_cleanup_error(&self, error: Error) {
        self.state.lock().unwrap().cleanup_errors.push(error.to_string());
    }
    pub fn release_control(self: &Arc<Self>) {
        let result = self
            .state
            .lock()
            .unwrap()
            .lifecycle
            .activity
            .release("control", 1);
        if let Err(failure) = result {
            self.fail(failure.to_string());
        }
        self.maybe_finish();
    }
    pub fn is_remote(&self) -> bool {
        self.remote
    }
    pub(crate) fn wait_work_incomplete(&self) -> Promise<()> {
        let (ready, future) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if !state.work_incomplete {
                state.work_incomplete_waiters.push(ready);
                return future;
            }
        }
        ready.resolve(());
        future
    }
    pub fn is_origin(&self) -> bool {
        !self.remote
    }
    /// Opt in before scheduling the source. Each published result owns its
    /// local resources until the sequential consumer requests the next index.
    pub fn retain_results_until_consumed(&self) -> Result<()> {
        let mut state=self.state.lock().unwrap();
        if state.started || state.finishing || self.remote {
            return Err(Error::Runtime("result retention must be set before origin execution".into()));
        }
        state.retain_results=true;
        Ok(())
    }
    pub fn acknowledge_results(self: &Arc<Self>, count: usize) -> Result<()> {
        let (ready, complete) = {
            let mut state=self.state.lock().unwrap();
            if !state.retain_results {return Ok(());}
            if count>state.lifecycle.results.results().len() || count<state.consumed_results {
                return Err(Error::Protocol("invalid sequential result acknowledgement".into()));
            }
            if count==state.consumed_results {return Ok(());}
            state.consumed_results=count;
            let (ready, pending): (Vec<_>, Vec<_>) = std::mem::take(&mut state.result_consumption_waiters)
                .into_iter().partition(|(required, _)| *required <= count);
            state.result_consumption_waiters = pending;
            (ready, count == state.lifecycle.results.results().len())
        };
        for (_, waiter) in ready { waiter.resolve(()); }
        if complete { self.maybe_finish(); }
        Ok(())
    }
    pub(super) fn wait_result_consumed(&self, result_id: &str) -> Promise<()> {
        let (ready, pending) = promise();
        let mut state = self.state.lock().unwrap();
        if state.retain_results {
            // A fenced late result is discarded without exposing its data.
            // A duplicate already queued result shares the same consumer index.
            if let Some(index) = state.lifecycle.results.index_of(result_id) {
                if state.consumed_results <= index {
                    state.result_consumption_waiters.push((index + 1, ready));
                    return pending;
                }
            }
        }
        drop(state);
        ready.resolve(());
        pending
    }
    /// The caller has finished its callback/iterator before abandoning queued
    /// results. Cancellation intent alone must never release an active borrow.
    pub fn close_result_consumer(self: &Arc<Self>) {
        let waiters = {
            let mut state=self.state.lock().unwrap();
            if !state.retain_results {return;}
            state.retain_results=false;
            std::mem::take(&mut state.result_consumption_waiters)
        };
        for (_, waiter) in waiters { waiter.resolve(()); }
        self.maybe_finish();
    }
    pub fn register_idle_releaser(&self, releaser: IdleReleaser) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.finishing {
            return Err(Error::Settled);
        }
        let previous = state.idle_releaser.replace(releaser);
        drop(state);
        drop(previous);
        Ok(())
    }
    pub(crate) fn mark_resource_activity(&self) {
        self.cancel_retirement_deadlines();
        self.state.lock().unwrap().resource_epoch += 1;
    }
    /// Retry only a completed failure, and only at an explicit SDK/fence
    /// boundary. Automatic idle transitions never spin on a failing MM call.
    pub(crate) fn retry_idle_release(self: &Arc<Self>) {
        {
            let mut state = self.state.lock().unwrap();
            if !state.idle_releasing
                && state
                    .idle_release_result
                    .as_ref()
                    .is_some_and(Result::is_err)
            {
                state.idle_attempted = None;
            }
        }
        self.maybe_release_idle();
    }
    pub(crate) fn maybe_release_idle(self: &Arc<Self>) {
        // Reject active/borrowed/already-attempted epochs without contending
        // on every reducer. Drop this guard before acquiring coordinator locks;
        // the check after the scan remains authoritative against concurrent work.
        {
            let state = self.state.lock().unwrap();
            if !state.can_attempt_idle_release() {
                return;
            }
        }
        if self.coordinators.values().any(|coordinator| {
            coordinator
                .runtime
                .lock()
                .unwrap()
                .retains_request_data(&self.request)
        }) {
            return;
        }
        let release = {
            let mut state = self.state.lock().unwrap();
            if !state.can_attempt_idle_release() {
                return;
            }
            let Some(releaser) = state.idle_releaser.clone() else {
                return;
            };
            let epoch = state.resource_epoch;
            state.idle_attempted = Some(epoch);
            state.idle_releasing = true;
            state.idle_release_result = None;
            (releaser, epoch)
        };
        let context = self.clone();
        let epoch = release.1;
        let completion = Box::new(move |result| context.complete_idle_release(epoch, result));
        if let Err(error) = (release.0)(completion) {
            self.complete_idle_release(epoch, Err(error));
        }
    }
    pub(super) fn complete_idle_release(self: &Arc<Self>, epoch: u64, result: Result<()>) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            if !state.idle_releasing || state.idle_attempted != Some(epoch) {
                return;
            }
            state.idle_releasing = false;
            state.idle_release_result = Some(result.clone());
            std::mem::take(&mut state.resource_release_waiters)
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        // A known completed MM failure is the current epoch's diagnostic.
        // Keep it in idle_release_result for waiters and explicit retries;
        // it neither invents a graph failure nor permanently quarantines the
        // request. DATA/Work acknowledgement uncertainty is handled elsewhere.
        self.maybe_finish();
        self.maybe_finish_tail();
    }
    /// Only the previous MM epoch is awaited. The caller already owns its
    /// delivery activity, so waiting for whole-context idle would deadlock.
    pub fn wait_resource_release(&self) -> Promise<Result<()>> {
        let (ready, future) = promise();
        let result = {
            let mut state = self.state.lock().unwrap();
            if state.idle_releasing {
                state.resource_release_waiters.push(ready);
                return future;
            }
            state.idle_release_result.clone().unwrap_or(Ok(()))
        };
        ready.resolve(result);
        future
    }
    #[cfg(test)]
    pub(super) fn run_tail_finalizers(&self) {
        crate::support::task::block_on(self.run_tail_finalizers_async());
    }
    pub(super) async fn run_tail_finalizers_async(&self) {
        let (flight, finalizers) = {
            let mut state = self.state.lock().unwrap();
            if let Some(flight) = &state.finalizer_flight {
                (flight.clone(), None)
            } else {
                let flight = Arc::new(FinalizationFlight::new());
                state.finalizer_flight = Some(flight.clone());
                if let Some(Err(error)) = &state.idle_release_result {
                    let message = format!("idle resource release unconfirmed: {error}");
                    state.cleanup_errors.push(message);
                }
                (flight, Some(std::mem::take(&mut state.finalizers)))
            }
        };
        let Some(finalizers) = finalizers else {
            let _ = flight.future().await;
            return;
        };
        for finalizer in finalizers {
            let result = match finalizer {
                TailFinalizer::Async(finalizer) => crate::support::task::catch_result(
                    async move {finalizer().await}, "request finalizer panicked",
                ).await,
                TailFinalizer::Sync(finalizer) => {
                    // Only explicitly synchronous callbacks occupy cleanup
                    // workers. Native resource waits use the async variant.
                    let (ready, done) = promise();
                    match self.engine().and_then(|engine| engine.tail_pool.submit(Box::new(move || {
                        ready.resolve(std::panic::catch_unwind(std::panic::AssertUnwindSafe(finalizer))
                            .unwrap_or_else(|_| Err(Error::Runtime("request finalizer panicked".into()))));
                    }))) {
                        Ok(()) => done.await.unwrap_or_else(||Err(Error::Runtime("finalizer worker stopped".into()))),
                        Err(error) => Err(error),
                    }
                }
            };
            if let Err(error) = result {
                self.state.lock().unwrap().cleanup_errors.push(error.to_string());
            }
        }
        flight.complete(Ok(()));
    }
    pub(super) fn wait_initialized(&self) -> Result<()> {
        let (mutex, changed) = &self.initialization;
        let mut state = mutex.lock().unwrap();
        while !state.done {
            state = changed.wait(state).unwrap();
        }
        if let Some(error) = &state.error {
            Err(error.clone())
        } else {
            Ok(())
        }
    }
    pub(super) fn finish_initialization(&self, result: &Result<()>) {
        let (mutex, changed) = &self.initialization;
        // The lifecycle already owns cancellation/failure. Replay that outcome
        // only after setup has bound the real transport request, before waking
        // the original initialization Future. No callback runs under this lock.
        mutex.lock().unwrap().transport_ready = result.is_ok();
        if result.is_ok() {
            let status = self.state.lock().unwrap().lifecycle.activity.terminal();
            if let Some(status) = status { self.publish_transport_status(status); }
        }
        let mut state = mutex.lock().unwrap();
        state.done = true;
        state.error = result.as_ref().err().cloned();
        let waiters = std::mem::take(&mut state.waiters);
        drop(state);
        changed.notify_all();
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
    }
    pub(super) fn initialized_future(&self) -> Promise<Result<()>> {
        let (ready, future) = promise();
        let result = {
            let mut state = self.initialization.0.lock().unwrap();
            if state.done {
                Some(state.error.clone().map_or(Ok(()), Err))
            } else {
                state.waiters.push(ready);
                #[cfg(test)]
                self.initialization.1.notify_all();
                return future;
            }
        };
        ready.resolve(result.unwrap());
        future
    }
    pub(super) fn engine(&self) -> Result<Arc<EngineInner>> {
        self.engine
            .upgrade()
            .ok_or_else(|| Error::Runtime("execution engine has been released".into()))
    }
    pub fn allows_business(&self) -> bool {
        !self.cancellation.is_cancelled() && !self.closing.load(Ordering::Acquire)
    }
    pub fn results(&self) -> Vec<ResultEnvelope> {
        self.state
            .lock()
            .unwrap()
            .lifecycle
            .results
            .results()
            .to_vec()
    }
    /// Copy only metadata; SDK consumers need no full diagnostic snapshot.
    pub(crate) fn user_meta(&self) -> Fields {
        self.state.lock().unwrap().user_meta.clone()
    }

    /// Read the actual request owner, including already-retired handles.
    pub fn diagnostic_state(&self) -> Value {
        let retirement = self.retirement_diagnostic();
        let retained = self
            .coordinators
            .values()
            .filter_map(|coordinator| {
                coordinator
                    .runtime
                    .lock()
                    .unwrap()
                    .retains_request_data(&self.request)
                    .then(|| coordinator.node_key.clone())
            })
            .collect::<Vec<_>>();
        let state = self.state.lock().unwrap();
        json!({"request":self.request,"graph_call":self.graph_call,"remote":self.remote,
            "user_meta":state.user_meta,"started":state.started,"finished":state.finished,"drained":state.drained,"heavy_state_drained":state.heavy_state_drained,"source_drained":state.source_drained,"pending_activations":state.pending_activations,
            "allows_business":self.allows_business(),"closing":self.closing.load(Ordering::Acquire),"started_coordinators":state.started_coordinators,
            "open_leases":state.open_leases,"activity":state.lifecycle.activity.counts(),
            "terminal":state.lifecycle.activity.terminal(),"result_state":format!("{:?}",state.lifecycle.results.state()).to_uppercase(),
            "results_finished":state.lifecycle.results.finished(),"work_aborted":state.work_aborted,"work_incomplete":state.work_incomplete,"resource_uncertain":state.resource_uncertain,
            "resource_free_waits":state.resource_free_waits,"idle_releasing":state.idle_releasing,"remote_flushing":state.remote_flushing,
            "idle_release_error":state.idle_release_result.as_ref().and_then(|result|result.as_ref().err()).map(ToString::to_string),
            "unconsumed_results":if state.retain_results {state.lifecycle.results.results().len().saturating_sub(state.consumed_results)} else {0},
            "idle_release_pending":state.resource_epoch>0 && !(state.idle_attempted==Some(state.resource_epoch)&&state.idle_release_result.as_ref().is_some_and(Result::is_ok)),
            "retirement":retirement,
            "work_inputs":state.work_inputs,"work_outputs":state.work_outputs,"retaining_nodes":retained,
            "failed_work_batches":state.failed_work_batches,
            "work_quiescent":state.lifecycle.activity.counts().is_empty(),
            "locally_quiescent":state.lifecycle.activity.counts().is_empty()&&retained.is_empty(),
            "inbound_delivery_depth":state.inbound_delivery_depth})
    }
    /// Failed setup is owned by its existing initialization rollback flight.
    pub(crate) fn initialization_failed(&self) -> bool {
        self.state.lock().unwrap().initialization_failed
    }
    pub fn is_started(&self) -> bool {
        self.state.lock().unwrap().started
    }
    pub fn is_finished(&self) -> bool {
        self.state.lock().unwrap().finished
    }
    pub fn active_activations(&self) -> usize {
        self.state.lock().unwrap().pending_activations
    }
    pub fn open_lease_count(&self) -> usize {
        self.state.lock().unwrap().open_leases.len()
    }
    pub fn wait_remote_idle(&self) -> Promise<()> {
        let (ready, future) = promise();
        let idle = {
            let mut state = self.state.lock().unwrap();
            if state.lifecycle.activity.idle()
                && !state.idle_releasing
                && !state.remote_flushing
                && (state.work_incomplete
                    || state.work_inputs.is_empty() && state.work_outputs.is_empty())
            {
                true
            } else {
                state.remote_idle_waiters.push(ready);
                return future;
            }
        };
        if idle {
            ready.resolve(());
        }
        future
    }
    pub(super) fn notify_remote_idle(&self) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            if state.lifecycle.activity.idle()
                && !state.idle_releasing
                && !state.remote_flushing
                && (state.work_incomplete
                    || state.work_inputs.is_empty() && state.work_outputs.is_empty())
            {
                std::mem::take(&mut state.remote_idle_waiters)
            } else {
                vec![]
            }
        };
        for waiter in waiters {
            waiter.resolve(());
        }
    }
    pub fn wait_result(&self, index: usize) -> Promise<Option<ResultEnvelope>> {
        let (ready, future) = promise();
        let result = {
            let mut state = self.state.lock().unwrap();
            if let Some(value) = state.lifecycle.results.results().get(index) {
                Some(Some(value.clone()))
            } else if state.finished {
                Some(None)
            } else {
                state.result_waiters.push((index, ready));
                return future;
            }
        };
        ready.resolve(result.unwrap());
        future
    }
    pub(super) fn notify_results(&self) {
        let completions = {
            let mut state = self.state.lock().unwrap();
            let mut retained = vec![];
            let mut ready = vec![];
            for (index, waiter) in std::mem::take(&mut state.result_waiters) {
                if let Some(result) = state.lifecycle.results.results().get(index) {
                    ready.push((waiter, Some(result.clone())));
                } else if state.finished {
                    ready.push((waiter, None));
                } else {
                    retained.push((index, waiter));
                }
            }
            state.result_waiters = retained;
            ready
        };
        for (waiter, result) in completions {
            waiter.resolve(result);
        }
    }
    pub(super) fn notify_source_drained(&self) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            state.source_drained = true;
            std::mem::take(&mut state.source_waiters)
        };
        for waiter in waiters {
            waiter.resolve(());
        }
        self.notify_activations();
    }
    pub(super) fn notify_activations(&self) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            if state.pending_activations != 0
                || state
                    .lifecycle
                    .activity
                    .counts()
                    .get("activation")
                    .copied()
                    .unwrap_or(0)
                    != 0
            {
                return;
            }
            std::mem::take(&mut state.activation_waiters)
        };
        for waiter in waiters {
            waiter.resolve(());
        }
    }
    pub fn wait_source_drained(&self) -> Promise<()> {
        let (ready, future) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if !state.source_drained {
                state.source_waiters.push(ready);
                return future;
            }
        }
        ready.resolve(());
        future
    }
    pub fn wait_activations(&self) -> Promise<()> {
        let (ready, future) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if state.pending_activations != 0
                || state
                    .lifecycle
                    .activity
                    .counts()
                    .get("activation")
                    .copied()
                    .unwrap_or(0)
                    != 0
            {
                state.activation_waiters.push(ready);
                return future;
            }
        }
        ready.resolve(());
        future
    }
    pub fn wait_finished(&self) -> Promise<Vec<ResultEnvelope>> {
        let (ready, future) = promise();
        let result = {
            let mut state = self.state.lock().unwrap();
            if state.finished {
                Some(state.lifecycle.results.results().to_vec())
            } else {
                state.finished_waiters.push(ready);
                return future;
            }
        };
        if let Some(result) = result {
            ready.resolve(result);
        }
        future
    }
    pub(super) fn mark_heavy_drained(&self) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            state.inputs = None;
            state.started_coordinators.clear();
            state.lane_tails.clear();
            state.logical_order_tails.clear();
            state.open_leases.clear();
            state.sealed_leases.clear();
            state.sealing_leases.clear();
            state.children.clear();
            state.heavy_state_drained = true;
            std::mem::take(&mut state.heavy_drained_waiters)
        };
        for waiter in waiters {
            waiter.resolve(());
        }
    }
    pub fn wait_heavy_drained(&self) -> Promise<()> {
        let (ready, future) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if !state.heavy_state_drained {
                state.heavy_drained_waiters.push(ready);
                return future;
            }
        }
        ready.resolve(());
        future
    }
    pub fn wait_drained(&self) -> Promise<Result<()>> {
        let (ready, future) = promise();
        let result = {
            let mut state = self.state.lock().unwrap();
            if state.drained {
                Some(Self::cleanup_result(&state))
            } else {
                state.drained_waiters.push(ready);
                return future;
            }
        };
        if let Some(result) = result {
            ready.resolve(result);
        }
        future
    }
    pub fn wait_started(&self) -> Promise<bool> {
        let (ready, future) = promise();
        let result = {
            let mut state = self.state.lock().unwrap();
            if state.started {
                Some(true)
            } else if state.finished {
                Some(false)
            } else {
                state.started_waiters.push(ready);
                return future;
            }
        };
        ready.resolve(result.unwrap());
        future
    }
    pub(super) fn cleanup_result(state: &ContextState) -> Result<()> {
        if state.cleanup_errors.is_empty() {
            Ok(())
        } else {
            Err(Error::Runtime(format!(
                "request cleanup failed: {}",
                state.cleanup_errors.join("; ")
            )))
        }
    }
    pub fn register_finalizer(&self, finalizer: Finalizer) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.finishing || state.drained || self.closing.load(Ordering::Acquire) {
            return Err(Error::Settled);
        }
        state.finalizers.push(TailFinalizer::Sync(finalizer));
        Ok(())
    }
    pub fn register_async_finalizer(&self, finalizer: AsyncFinalizer) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.finishing || state.drained || self.closing.load(Ordering::Acquire) {
            return Err(Error::Settled);
        }
        state.finalizers.push(TailFinalizer::Async(finalizer));
        Ok(())
    }
    pub(super) fn record_work(
        state: &mut ContextState,
        opened: Vec<String>,
        closed: Vec<String>,
    ) -> Result<()> {
        let serial = state.serial;
        state.serial += 1;
        if opened.len() == 1 && closed.is_empty() {
            state.work.apply_local_open(serial, opened.into_iter().next().unwrap())?;
        } else if opened.is_empty() && closed.len() == 1 {
            state.work.apply_local_close(serial, closed.into_iter().next().unwrap())?;
        } else {
            let id = format!("local-{serial}");
            state.work.apply(&id, opened, closed)?;
        }
        Ok(())
    }
    pub(super) fn record_work_open(state: &mut ContextState, work_id: String) -> Result<()> {
        let serial = state.serial;
        state.serial += 1;
        state.work.apply_local_open(serial, work_id)?;
        Ok(())
    }
    pub(super) fn record_work_close(state: &mut ContextState, work_id: String) -> Result<()> {
        let serial = state.serial;
        state.serial += 1;
        state.work.apply_local_close(serial, work_id)?;
        Ok(())
    }

}
