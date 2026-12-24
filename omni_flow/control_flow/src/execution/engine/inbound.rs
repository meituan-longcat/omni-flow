//! Request-local inbound admission across an earlier physical MM epoch.
//! Cancelling an admission observer releases its activity, while the shared
//! release completion continues independently and wakes other observers.
use super::{Error, GraphCallContext, Promise, Result};
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};

#[derive(Default)]
struct InboundState {
    admitted: bool,
    finished: bool,
}
pub(crate) struct InboundActivity {
    context: Arc<GraphCallContext>,
    kind: &'static str,
    state: Mutex<InboundState>,
}
pub(crate) struct InboundAdmission {
    activity: Arc<InboundActivity>,
    epoch: Option<Promise<Result<()>>>,
    immediate_result: Option<Result<()>>,
    complete: bool,
    fail_on_error: bool,
}
impl InboundActivity {
    pub(crate) fn finish(&self) -> Result<()> {
        let admitted = {
            let mut state = self.state.lock().unwrap();
            if state.finished {
                return Ok(());
            }
            state.finished = true;
            state.admitted
        };
        {
            let mut state = self.context.state.lock().unwrap();
            if admitted && self.kind == "inbound" {
                state.inbound_delivery_depth = state
                    .inbound_delivery_depth
                    .checked_sub(1)
                    .ok_or_else(|| Error::Runtime("inbound delivery depth underflow".into()))?;
            }
            state.lifecycle.activity.release(self.kind, 1)?;
        }
        self.context.maybe_finish();
        Ok(())
    }
    fn admit(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.finished {
            return Err(Error::Settled);
        }
        if !state.admitted {
            if self.kind == "inbound" {
                let mut context = self.context.state.lock().unwrap();
                context.inbound_delivery_depth = context
                    .inbound_delivery_depth
                    .checked_add(1)
                    .ok_or_else(|| Error::Capacity("inbound delivery depth overflow".into()))?;
            }
            state.admitted = true;
        }
        Ok(())
    }
}
impl Drop for InboundActivity {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}
impl Future for InboundAdmission {
    type Output = Result<()>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let resolved = if let Some(result) = self.immediate_result.take() {
            result
        } else if let Some(epoch) = self.epoch.as_mut() {
            match Pin::new(epoch).poll(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(result) => result
                    .unwrap_or_else(|| Err(Error::Runtime("MM release observer closed".into()))),
            }
        } else {
            Ok(())
        };
        let result = resolved.and_then(|()| self.activity.admit());
        self.complete = result.is_ok();
        if let Err(error) = &result {
            // The observer still owns its activity here. Fix the
            // failure before its last reservation can publish success.
            if self.fail_on_error {
                self.activity.context.fail_error(error);
            }
            let _ = self.activity.finish();
        }
        Poll::Ready(result)
    }
}
impl Drop for InboundAdmission {
    fn drop(&mut self) {
        if !self.complete {
            let _ = self.activity.finish();
        }
    }
}
pub(super) struct DeliveryGuard {
    context: Arc<GraphCallContext>,
    kind: &'static str,
    finished: bool,
}
impl DeliveryGuard {
    pub(super) fn finish(mut self) -> Result<()> {
        self.finish_ref()
    }
    fn finish_ref(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        {
            let mut state = self.context.state.lock().unwrap();
            state.lifecycle.activity.release(self.kind, 1)?;
        }
        self.context.maybe_finish();
        Ok(())
    }
}
impl Drop for DeliveryGuard {
    fn drop(&mut self) {
        let _ = self.finish_ref();
    }
}

pub(super) enum DeliveryLease {
    Immediate {
        guard: DeliveryGuard,
        result: Result<()>,
    },
    Async {
        activity: Arc<InboundActivity>,
        admission: InboundAdmission,
    },
}
impl DeliveryLease {
    pub(super) async fn admit(self) -> Result<DeliveryRelease> {
        match self {
            Self::Immediate { guard, result } => {
                if let Err(error) = result {
                    guard.context.fail_error(&error);
                    let _ = guard.finish();
                    return Err(error);
                }
                Ok(DeliveryRelease::Immediate(guard))
            }
            Self::Async {
                activity,
                admission,
            } => {
                admission.await?;
                Ok(DeliveryRelease::Async(activity))
            }
        }
    }
}
pub(super) enum DeliveryRelease {
    Immediate(DeliveryGuard),
    Async(Arc<InboundActivity>),
}
impl DeliveryRelease {
    pub(super) fn finish(self) -> Result<()> {
        match self {
            Self::Immediate(guard) => guard.finish(),
            Self::Async(activity) => activity.finish(),
        }
    }
}

impl GraphCallContext {
    pub(crate) fn begin_inbound(
        self: &Arc<Self>,
        kind: &'static str,
    ) -> Result<(Arc<InboundActivity>, InboundAdmission)> {
        self.begin_activity(kind, true)
    }
    /// The historical SDK helper raises its epoch failure to its caller;
    /// the business receiver, when present, owns reporting the graph failure.
    pub(crate) fn begin_inbound_observer(
        self: &Arc<Self>,
        kind: &'static str,
    ) -> Result<(Arc<InboundActivity>, InboundAdmission)> {
        let (activity, mut admission) = self.begin_activity(kind, true)?;
        admission.fail_on_error = false;
        Ok((activity, admission))
    }
    pub(super) fn begin_activity(
        self: &Arc<Self>,
        kind: &'static str,
        wait_epoch: bool,
    ) -> Result<(Arc<InboundActivity>, InboundAdmission)> {
        self.begin_activity_with_work(kind, wait_epoch, None)
    }
    pub(super) fn begin_activity_with_work(
        self: &Arc<Self>,
        kind: &'static str,
        wait_epoch: bool,
        work_id: Option<&str>,
    ) -> Result<(Arc<InboundActivity>, InboundAdmission)> {
        self.begin_activity_with_work_and_target(kind, wait_epoch, work_id, None)
    }
    pub(super) fn begin_activity_with_work_and_target(
        self: &Arc<Self>,
        kind: &'static str,
        wait_epoch: bool,
        work_id: Option<&str>,
        started_target: Option<&str>,
    ) -> Result<(Arc<InboundActivity>, InboundAdmission)> {
        let (epoch, immediate_result) = {
            let mut state = self.state.lock().unwrap();
            state.lifecycle.activity.acquire(kind, 1)?;
            if let Some(work_id) = work_id {
                state.work_inputs.insert(work_id.into());
            }
            if let Some(target) = started_target {
                if !state.started_coordinators.contains(target) {
                    state.started_coordinators.insert(target.to_owned());
                }
            }
            if wait_epoch {
                if state.idle_releasing {
                    let (ready, future) = super::promise();
                    state.resource_release_waiters.push(ready);
                    (Some(future), None)
                } else {
                    (None, Some(state.idle_release_result.clone().unwrap_or(Ok(()))))
                }
            } else {
                (None, Some(Ok(())))
            }
        };
        self.cancel_retirement_deadlines();
        let activity = Arc::new(InboundActivity {
            context: self.clone(),
            kind,
            state: Mutex::new(InboundState::default()),
        });
        let admission = InboundAdmission {
            activity: activity.clone(),
            epoch,
            immediate_result,
            complete: false,
            fail_on_error: true,
        };
        Ok((activity, admission))
    }
}

impl GraphCallContext {
    pub(crate) fn acquire_activity(&self, kind: &str) -> Result<()> {
        self.state
            .lock()
            .unwrap()
            .lifecycle
            .activity
            .acquire(kind, 1)?;
        self.cancel_retirement_deadlines();
        Ok(())
    }
    pub(crate) fn release_activity(self: &Arc<Self>, kind: &str) -> Result<()> {
        self.state
            .lock()
            .unwrap()
            .lifecycle
            .activity
            .release(kind, 1)?;
        self.maybe_finish();
        Ok(())
    }
    pub(crate) fn record_inbound_work(&self, work: Option<&str>) {
        if let Some(work) = work {
            self.state.lock().unwrap().work_inputs.insert(work.into());
        }
    }
    /// Zero-allocation fast path for delivery ingress when no MM release epoch
    /// is active (the common case). Falls back to `InboundActivity`/`InboundAdmission`
    /// whenever `idle_releasing` requires awaiting an epoch waiter.
    pub(super) fn begin_delivery_lease(
        self: &Arc<Self>,
        wait_epoch: bool,
        work_id: Option<&str>,
        started_target: Option<&str>,
    ) -> Result<DeliveryLease> {
        let kind = "delivery";
        let (epoch, immediate_result) = {
            let mut state = self.state.lock().unwrap();
            state.lifecycle.activity.acquire(kind, 1)?;
            if let Some(work_id) = work_id {
                state.work_inputs.insert(work_id.into());
            }
            if let Some(target) = started_target {
                if !state.started_coordinators.contains(target) {
                    state.started_coordinators.insert(target.to_owned());
                }
            }
            if wait_epoch {
                if state.idle_releasing {
                    let (ready, future) = super::promise();
                    state.resource_release_waiters.push(ready);
                    (Some(future), None)
                } else {
                    (None, Some(state.idle_release_result.clone().unwrap_or(Ok(()))))
                }
            } else {
                (None, Some(Ok(())))
            }
        };
        self.cancel_retirement_deadlines();
        if let Some(result) = immediate_result {
            return Ok(DeliveryLease::Immediate {
                guard: DeliveryGuard {
                    context: self.clone(),
                    kind,
                    finished: false,
                },
                result,
            });
        }
        let activity = Arc::new(InboundActivity {
            context: self.clone(),
            kind,
            state: Mutex::new(InboundState::default()),
        });
        let admission = InboundAdmission {
            activity: activity.clone(),
            epoch,
            immediate_result: None,
            complete: false,
            fail_on_error: true,
        };
        Ok(DeliveryLease::Async {
            activity,
            admission,
        })
    }
}
