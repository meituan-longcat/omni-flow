//! Retirement fences native ingress before discarding a remote reducer epoch.
use super::*;
use crate::support::deadline::{self, Registration};
use std::time::{Duration, Instant};

#[cfg(test)]
#[path = "tests/remote_retirement_tests.rs"]
mod tests;

#[derive(Default)]
struct DeadlineSlot {
    registration: Option<Registration>,
    /// Monotonic fire instant of the currently registered deadline callback.
    scheduled_at: Option<Instant>,
    /// Logical arming state for the current idle epoch (cleared on activity).
    armed: bool,
    /// Exact desired deadline for the current armed epoch.
    desired_at: Option<Instant>,
    epoch: u64,
}
impl DeadlineSlot {
    fn disarm(&mut self) {
        self.armed = false;
        self.desired_at = None;
    }
    fn clear(&mut self) {
        self.armed = false;
        self.desired_at = None;
        self.scheduled_at = None;
        self.registration.take();
    }
}

#[derive(Default)]
pub(super) struct Retirement {
    idle: DeadlineSlot,
    hard: DeadlineSlot,
    epoch: u64,
    active: bool,
    close_requested: Option<RetirementMode>,
    close_waiters: Vec<Resolver<Result<()>>>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum RetirementMode {
    Idle,
    Hard,
    Explicit,
    Completed,
}
impl GraphCallContext {
    fn retirement_idle(&self, hard: bool) -> bool {
        if !self.remote || self.closing.load(Ordering::Acquire) {
            return false;
        }
        let state = self.state.lock().unwrap();
        if state.drained
            || !state.lifecycle.activity.counts().is_empty()
            || state.idle_releasing
            || state.remote_flushing
        {
            return false;
        }
        drop(state);
        hard || !self.coordinators.values().any(|coordinator| {
            coordinator
                .runtime
                .lock()
                .unwrap()
                .retains_request_data(&self.request)
        })
    }
    pub(crate) fn cancel_retirement_deadlines(&self) {
        if !self.remote {
            return;
        }
        let mut retirement = self.retirement.lock().unwrap();
        retirement.epoch = retirement.epoch.wrapping_add(1);
        retirement.idle.disarm();
        retirement.hard.disarm();
    }
    pub(crate) fn cancel_retirement_deadline(&self, hard: bool) {
        let mut state = self.retirement.lock().unwrap();
        if hard {
            state.hard.clear();
        } else {
            state.idle.clear();
        }
    }
    pub(crate) fn schedule_remote_retirement(self: &Arc<Self>) {
        if !self.remote {
            return;
        }
        if self.closing.load(Ordering::Acquire) {
            return;
        }
        {
            let state = self.state.lock().unwrap();
            if state.drained
                || !state.lifecycle.activity.counts().is_empty()
                || state.idle_releasing
                || state.remote_flushing
            {
                return;
            }
        }
        let (need_idle, need_hard) = {
            let retirement = self.retirement.lock().unwrap();
            if retirement.active || (retirement.idle.armed && retirement.hard.armed) {
                return;
            }
            (!retirement.idle.armed, !retirement.hard.armed)
        };
        let retains_data = if need_idle {
            self.coordinators.values().any(|coordinator| {
                coordinator
                    .runtime
                    .lock()
                    .unwrap()
                    .retains_request_data(&self.request)
            })
        } else {
            false
        };
        for hard in [false, true] {
            if (!hard && (!need_idle || retains_data)) || (hard && !need_hard) {
                continue;
            }
            #[cfg(test)]
            if let Some((idle, orphan)) = self
                .engine()
                .ok()
                .and_then(|engine| engine.options.retirement_ttls)
            {
                let delay = if hard { orphan } else { idle };
                if !hard || !delay.is_zero() {
                    self.arm_retirement_checked(hard, delay);
                }
                continue;
            }
            let (name, default) = if hard {
                (
                    "__OMNI_FLOW_REMOTE_CONTEXT_HARD_ORPHAN_TTL_SEC__",
                    crate::hyperparams::engine::REMOTE_CONTEXT_HARD_ORPHAN_TTL_SEC,
                )
            } else {
                (
                    "__OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__",
                    crate::hyperparams::engine::REMOTE_CONTEXT_IDLE_TTL_SEC,
                )
            };
            let seconds = std::env::var_os(name)
                .and_then(|value| value.into_string().ok())
                .and_then(|value| value.parse::<f64>().ok())
                .unwrap_or(default)
                .max(0.0);
            if !seconds.is_finite() || hard && seconds == 0.0 {
                continue;
            }
            let Ok(delay) = crate::support::deadline::duration_from_seconds(seconds) else {
                continue;
            };
            self.arm_retirement_checked(hard, delay);
        }
    }
    pub(super) fn retirement_active(&self) -> bool {
        self.retirement.lock().unwrap().active
    }
    pub(super) fn retirement_diagnostic(&self) -> Value {
        let state = self.retirement.lock().unwrap();
        json!({"idle_armed":state.idle.armed,"hard_armed":state.hard.armed,"active":state.active})
    }
    fn arm_retirement(self: &Arc<Self>, hard: bool, delay: Duration) {
        if !self.retirement_idle(hard) {
            return;
        }
        self.arm_retirement_checked(hard, delay);
    }
    fn arm_retirement_checked(self: &Arc<Self>, hard: bool, delay: Duration) {
        let now = Instant::now();
        let desired_at = now.checked_add(delay);
        let mut retirement = self.retirement.lock().unwrap();
        let active = retirement.active;
        let epoch = retirement.epoch;
        let slot = if hard {
            &mut retirement.hard
        } else {
            &mut retirement.idle
        };
        if active || slot.armed {
            return;
        }
        // Reuse an already-registered deadline when it is guaranteed to wake on
        // or before the new desired deadline; if it wakes early while still
        // idle, the callback re-arms for the remaining slice.
        if slot.registration.is_some() {
            let reusable = match (slot.scheduled_at, desired_at) {
                (Some(scheduled), Some(desired)) => scheduled <= desired,
                (Some(_), None) => true,
                _ => false,
            };
            if reusable {
                slot.armed = true;
                slot.desired_at = desired_at;
                slot.epoch = epoch;
                return;
            }
        }
        slot.armed = true;
        slot.desired_at = desired_at;
        slot.epoch = epoch;
        slot.scheduled_at = desired_at;
        let scheduled_at = desired_at;
        let weak = Arc::downgrade(self);
        let registration = deadline::schedule(delay, move || {
            let Some(context) = weak.upgrade() else {
                return;
            };
            let (fire_epoch, rearm_delay) = {
                let mut retirement = context.retirement.lock().unwrap();
                let active = retirement.active;
                let ret_epoch = retirement.epoch;
                let slot = if hard {
                    &mut retirement.hard
                } else {
                    &mut retirement.idle
                };
                // Ignore callbacks belonging to an overwritten registration.
                if slot.scheduled_at != scheduled_at {
                    return;
                }
                slot.registration.take();
                slot.scheduled_at = None;
                if !slot.armed || active {
                    return;
                }
                let current_epoch = slot.epoch;
                if ret_epoch != current_epoch {
                    slot.disarm();
                    return;
                }
                if let Some(desired) = slot.desired_at {
                    let now = Instant::now();
                    if desired > now {
                        let remaining = desired.saturating_duration_since(now);
                        slot.armed = false;
                        (None, Some(remaining))
                    } else {
                        slot.disarm();
                        (Some(current_epoch), None)
                    }
                } else {
                    slot.disarm();
                    (Some(current_epoch), None)
                }
            };
            if let Some(remaining) = rearm_delay {
                context.arm_retirement(hard, remaining);
                return;
            }
            let Some(fire_epoch) = fire_epoch else {
                return;
            };
            let Ok(engine) = context.engine() else {
                return;
            };
            let owner = engine.clone();
            // Retirement can join an admitted DATA handler. Keep its physical
            // wait off the control pool that publishes the handler's Work ACK.
            let _ = engine.tail_pool.submit(Box::new(move || {
                crate::support::task::Task::spawn_background(async move {
                if let Err(error) = context.retire_remote_idle_epoch(hard, Some(fire_epoch)).await {
                    context
                        .state
                        .lock()
                        .unwrap()
                        .cleanup_errors
                        .push(error.to_string());
                }
                drop(owner);
                });
            }));
        });
        match registration {
            Ok(registration) => {
                let slot = if hard {
                    &mut retirement.hard
                } else {
                    &mut retirement.idle
                };
                slot.registration = Some(registration);
            }
            Err(error) => {
                let slot = if hard {
                    &mut retirement.hard
                } else {
                    &mut retirement.idle
                };
                slot.clear();
                drop(retirement);
                self.state
                    .lock()
                    .unwrap()
                    .cleanup_errors
                    .push(error.to_string());
            }
        }
    }
    /// Explicit callers share one physical retirement owner. Dropping a
    /// caller's future does not cancel admitted DATA, MM release or finalizers.
    pub(crate) fn close_remote_physical(self: &Arc<Self>) -> Promise<Result<()>> {
        self.close_remote_owned(RetirementMode::Explicit)
    }
    /// The graph owner has settled all causal Work. Retire the participant's
    /// original resources without converting successful business into cancel.
    pub(crate) fn complete_remote_physical(self: &Arc<Self>) -> Promise<Result<()>> {
        self.close_remote_owned(RetirementMode::Completed)
    }
    fn close_remote_owned(self: &Arc<Self>, mode: RetirementMode) -> Promise<Result<()>> {
        let (ready, future) = promise();
        if !self.remote {
            ready.resolve(Err(Error::Runtime(
                "cannot remotely close an origin context".into(),
            )));
            return future;
        }
        {
            let state = self.state.lock().unwrap();
            if state.drained {
                ready.resolve(Self::cleanup_result(&state));
                return future;
            }
            if !state.cleanup_errors.is_empty() {
                if let Some(flight) = &state.remote_retire_flight {
                    // Join even an in-progress failed finalizer tail. No new
                    // retirement lease or callback is created by a retry.
                    return flight.future();
                }
            }
        }
        let (launch, escalate) = {
            let mut retirement = self.retirement.lock().unwrap();
            let escalate = mode == RetirementMode::Explicit && retirement.active
                && retirement.close_requested == Some(RetirementMode::Completed);
            if retirement.close_requested != Some(RetirementMode::Explicit) {
                retirement.close_requested = Some(mode);
            }
            retirement.close_waiters.push(ready);
            retirement.idle.clear();
            retirement.hard.clear();
            if retirement.active {
                (false, escalate)
            } else {
                retirement.active = true;
                (true, false)
            }
        };
        // A graceful owner may be waiting on business that only cancellation
        // can unblock. Wake that same owner; do not launch a second drain or
        // drop the finalizer/physical IO obligation.
        if escalate {self.cancellation.cancel();}
        if launch {
            let result = self.engine().and_then(|engine| {
                let context = self.clone();
                let owner = engine.clone();
                engine.tail_pool.submit(Box::new(move || {
                    crate::support::task::Task::spawn_background(async move {
                        let _ = context.run_retirement_claimed(mode).await;
                        drop(owner);
                    });
                }))
            });
            if let Err(error) = result {
                let _ = self.complete_retirement(Err(error));
            }
        }
        future
    }
    /// Native caller-independent retirement. The existing tail owner joins
    /// synchronous custom finalizers; no Python SDK worker waits on that owner.
    pub(crate) fn retire_remote_idle_future(self: &Arc<Self>, hard: bool) -> Result<Promise<Result<()>>> {
        let (ready, future) = promise();
        let context = self.clone();
        let engine = self.engine()?;
        let owner = engine.clone();
        engine.tail_pool.submit(Box::new(move || {
            crate::support::task::Task::spawn_background(async move {
                ready.resolve(context.retire_remote_idle_epoch(hard, None).await);
                drop(owner);
            });
        }))?;
        Ok(future)
    }
    #[cfg(test)]
    pub(crate) fn retire_remote_idle(self: &Arc<Self>, hard: bool) -> Result<()> {
        crate::support::task::block_on(self.retire_remote_idle_epoch(hard, None))
    }
    async fn retire_remote_idle_epoch(self: &Arc<Self>, hard: bool, expected: Option<u64>) -> Result<()> {
        if !self.retirement_idle(hard) {
            return Ok(());
        }
        {
            let mut retirement = self.retirement.lock().unwrap();
            if retirement.active || expected.is_some_and(|epoch| epoch != retirement.epoch) {
                return Ok(());
            }
            retirement.active = true;
            retirement.idle.clear();
            retirement.hard.clear();
        }
        self.run_retirement_claimed(if hard {
            RetirementMode::Hard
        } else {
            RetirementMode::Idle
        }).await
    }
    fn complete_retirement(self: &Arc<Self>, result: Result<()>) -> Result<()> {
        let waiters = {
            let mut retirement = self.retirement.lock().unwrap();
            retirement.active = false;
            retirement.close_requested = None;
            std::mem::take(&mut retirement.close_waiters)
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        self.schedule_remote_retirement();
        result
    }
    async fn run_retirement_claimed(self: &Arc<Self>, mut mode: RetirementMode) -> Result<()> {
        loop {
            let result = crate::support::task::catch_result(
                self.retire_remote_claimed(mode), "remote retirement callback panicked",
            ).await;
            let drained = self.state.lock().unwrap().drained;
            // An explicit close racing an idle flight must join its finalizers.
            // If new ingress invalidated the idle attempt, the same owner
            // performs the explicit close rather than leaving a caller parked.
            let waiters = {
                let mut retirement = self.retirement.lock().unwrap();
                if retirement.close_requested.is_some()
                    && !matches!(mode, RetirementMode::Explicit | RetirementMode::Completed)
                    && result.is_ok()
                    && !drained
                {
                    None
                } else {
                    // The decision and release of the owner are one atomic
                    // handoff. A new close cannot join an aborted idle attempt
                    // after its continuation check and get a false success.
                    retirement.active = false;
                    retirement.close_requested = None;
                    Some(std::mem::take(&mut retirement.close_waiters))
                }
            };
            let Some(waiters) = waiters else {
                mode = self.retirement.lock().unwrap().close_requested.unwrap();
                continue;
            };
            for waiter in waiters {
                waiter.resolve(result.clone());
            }
            self.schedule_remote_retirement();
            return result;
        }
    }
    async fn retire_remote_claimed(self: &Arc<Self>, mode: RetirementMode) -> Result<()> {
        let hard = mode == RetirementMode::Hard;
        let mut explicit = mode == RetirementMode::Explicit;
        let mut completed = mode == RetirementMode::Completed;
        let engine = self.engine()?;
        let transport = self.execution_transport(&engine).clone();
        let lease = match transport
            .as_ref()
            .map(|transport| transport.begin_remote_retirement(&self.request))
            .transpose()
        {
            Ok(lease) => lease.flatten(),
            Err(error) => return Err(error),
        };
        let admitted = if let Some(transport) = &transport {
            transport.clone().start_flush_remote_retirement(self.request.clone()).await
        } else {Ok(())};
        if admitted.is_err() || !explicit && !completed && !self.retirement_idle(hard) {
            if let Some(transport) = &transport {
                transport.abort_remote_retirement(&self.request, lease.as_ref());
            }
            return admitted.map(|_| ());
        }
        self.closing.store(true, Ordering::Release);
        if completed {
            // The ingress lease rejects new DATA while admitted handlers,
            // their Work ACKs and the existing MM release finish normally.
            tokio::select! {
                _ = self.wait_remote_idle() => {},
                _ = self.cancellation.when_cancelled() => {},
            }
            if self.cancellation.is_cancelled() {
                explicit = true;
                completed = false;
            }
        }
        let unresolved = {
            let state = self.state.lock().unwrap();
            !state.work_inputs.is_empty() || !state.work_outputs.is_empty()
        };
        if completed && unresolved {
            return Err(Error::Runtime("completed graph still has unsettled remote work".into()));
        }
        let reason = if explicit {
            "remote context closed with unsettled work"
        } else {
            "remote context hard-orphan TTL expired"
        };
        if hard {
            // Force a release epoch for allocations retained by a partial
            // bucket, without inventing a late graph error for settled Work.
            self.mark_resource_activity();
            if unresolved {
                self.fail_payload_async(reason.into(), None).await;
            } else {
                for coordinator in self.coordinators.values() {
                    coordinator.fence(ActivationOutcome::Cancelled, reason.into());
                }
            }
        }
        if explicit {
            if unresolved {
                self.fail_payload_async(reason.into(), None).await;
            }
            self.cancellation.cancel();
            for coordinator in self.coordinators.values() {
                coordinator.fence(ActivationOutcome::Cancelled, reason.into());
            }
            self.maybe_finish();
            // Admitted causal work and its ACK remain allowed through the
            // ingress lease. Joining physical actors precedes reducer removal.
            self.wait_remote_idle().await;
        }
        for coordinator in self.coordinators.values() {
            coordinator
                .runtime
                .lock()
                .unwrap()
                .discard_request(&self.request)?;
        }
        self.mark_heavy_drained();
        self.maybe_release_idle();
        let released = self
            .wait_resource_release()
            .await
            .ok_or_else(|| Error::Runtime("remote retirement release stopped".into()))?;
        // Hard retirement cannot claim physical release after an unconfirmed
        // MM outcome. Its ingress fence and native owner remain quarantined.
        if hard {
            released.clone()?;
        }
        if unresolved {
            self.maybe_finish();
            self.wait_remote_idle().await;
        }
        // Record this exact release observation before finalization, even if
        // a previous finalizer flight has already run. A retirement CAS is a
        // physical completion proof only when this release also succeeded.
        if let Err(error) = &released {
            let mut state = self.state.lock().unwrap();
            let detail = format!("remote resource release unconfirmed: {error}");
            if !state.cleanup_errors.contains(&detail) { state.cleanup_errors.push(detail); }
        }
        // Leave the engine map before reopening the transport generation. A
        // packet that retries after that CAS must attach a fresh incarnation.
        let retired = ControlFlowEngine { inner: engine }.retire_remote_context_async(self.clone()).await;
        // Failed finalizers retain the original ingress fence and owner.
        retired.clone()?;
        released.clone()?;
        let finished = transport
            .as_ref()
            .map(|transport| transport.finish_remote_retirement(&self.request, lease.as_ref()))
            .transpose();
        let retired = retired.and(finished.map(|_| ()));
        // Legacy explicit close is best effort for a known MM release error;
        // it does not turn that failure into unknown DATA ownership.
        if explicit && mode != RetirementMode::Completed {
            retired
        } else {
            retired.and(released)
        }
    }
}
