//! Explicit SDK admission policy, driven by native retries and physical owners.
//! These reservations never enter the default limiter pump: every retry must
//! call the original custom hook, even when the limiter has unused capacity.
use super::*;
use crate::execution::invocation::CancellationToken;
use crate::support::{deadline, task::Task};
use std::{future::Future, pin::Pin, task::Poll, time::Duration};

pub enum ProbeOutcome {
    Granted(Arc<RequestCountLease>),
    /// The old override's successful return value was ignored. Its actual
    /// limiter lease, when present, still belongs to this reservation.
    Completed,
    Busy {
        reason: String,
        capacity: Value,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };
    struct Probe<F>(F);
    impl<F> AdmissionProbe for Probe<F>
    where
        F: Fn(
                &RequestKey,
                &CancellationToken,
            ) -> Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
            + Send
            + Sync
            + 'static,
    {
        fn attempt(
            &self,
            request: &RequestKey,
            cancel: &CancellationToken,
        ) -> Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>> {
            (self.0)(request, cancel)
        }
    }
    fn request() -> RequestKey {
        RequestKey::new("session", "graphcall").unwrap()
    }
    fn receive(future: Promise<Result<AdmissionGrant>>) -> Result<AdmissionGrant> {
        let (send, wait) = mpsc::channel();
        Task::spawn_background(async move {
            send.send(future.await.unwrap()).unwrap();
        });
        wait.recv_timeout(Duration::from_secs(2)).unwrap()
    }
    fn drained(role: &RoleAdmission) {
        let until = std::time::Instant::now() + Duration::from_secs(2);
        while role.retained_count() != 0 {
            assert!(
                std::time::Instant::now() < until,
                "physical admission owner did not drain"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(role.active_request_count(), 0);
        assert_eq!(role.active_session_count(), 0);
        assert_eq!(role.pending_count(), 0);
    }
    #[test]
    fn custom_busy_retries_actual_hook_even_when_native_slot_is_free() {
        let role = RoleAdmission::new(1, 1, true);
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let limiter = role.running_limiter();
        let probe = Arc::new(Probe(move |request: &RequestKey, _: &CancellationToken| {
            let outcome = if count.fetch_add(1, Ordering::AcqRel) == 0 {
                ProbeOutcome::Busy {
                    reason: "custom_busy".into(),
                    capacity: Value::Null,
                }
            } else {
                ProbeOutcome::Granted(limiter.try_acquire(request).unwrap())
            };
            Box::pin(async move { Ok(outcome) })
                as Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
        }));
        let (_, future) = role.admit_with_probe_reserved(
            request(),
            "graph".into(),
            probe,
            Duration::from_millis(1),
        );
        let grant = receive(future).unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 2);
        assert_eq!(role.active_request_count(), 1);
        role.release(&grant.request, grant.generation);
        drained(&role);
    }
    #[test]
    fn always_busy_cancellation_wakes_sixty_second_native_retry_without_business() {
        let role = RoleAdmission::new(1, 1, true);
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let (started, wait) = mpsc::channel();
        let probe = Arc::new(Probe(move |_: &RequestKey, _: &CancellationToken| {
            count.fetch_add(1, Ordering::AcqRel);
            started.send(()).unwrap();
            Box::pin(async {
                Ok(ProbeOutcome::Busy {
                    reason: "always_busy".into(),
                    capacity: Value::Null,
                })
            }) as Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
        }));
        let (_, future) = role.admit_with_probe_reserved(
            request(),
            "graph".into(),
            probe,
            Duration::from_secs(60),
        );
        wait.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(role.pending_count(), 1);
        assert!(role.cancel_pending(&request()));
        assert!(receive(future).is_err());
        drained(&role);
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }
    #[test]
    fn executing_callback_cancel_keeps_generation_and_actual_lease_until_return() {
        let role = RoleAdmission::new(1, 1, true);
        let limiter = role.running_limiter();
        let (ready, callback) = promise();
        let callback = Arc::new(Mutex::new(Some(callback)));
        let (started, wait) = mpsc::channel();
        let probe = Arc::new(Probe(move |request: &RequestKey, _: &CancellationToken| {
            let lease = limiter.try_acquire(request).unwrap();
            started.send(lease.clone()).unwrap();
            let callback = callback.lock().unwrap().take().unwrap();
            Box::pin(async move {
                callback.await.unwrap();
                Ok(ProbeOutcome::Granted(lease))
            }) as Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
        }));
        let (_, future) = role.admit_with_probe_reserved(
            request(),
            "graph".into(),
            probe,
            Duration::from_secs(60),
        );
        let lease = wait.recv_timeout(Duration::from_secs(2)).unwrap();
        let released = Arc::new(AtomicUsize::new(0));
        let observer = released.clone();
        lease.on_release(move || {
            observer.fetch_add(1, Ordering::AcqRel);
        });
        assert!(role.cancel_pending(&request()));
        assert!(receive(future).is_err());
        assert_eq!(
            (
                role.retained_count(),
                role.active_session_count(),
                role.active_request_count()
            ),
            (1, 1, 1)
        );
        let duplicate = role.admit(request(), "graph".into());
        assert!(receive(duplicate)
            .unwrap_err()
            .to_string()
            .contains("duplicate"));
        ready.resolve(());
        drained(&role);
        assert!(lease.is_released());
        assert_eq!(released.load(Ordering::Acquire), 1);
        assert!(!lease.release());
    }
    #[test]
    fn hook_error_after_acquire_rolls_back_unreturned_actual_running_lease() {
        let role = RoleAdmission::new(1, 1, true);
        let limiter = role.running_limiter();
        let (started, wait) = mpsc::channel();
        let probe = Arc::new(Probe(move |request: &RequestKey, _: &CancellationToken| {
            let lease = limiter.try_acquire(request).unwrap();
            started.send(lease).unwrap();
            Box::pin(async { Err(Error::Runtime("original custom hook failure".into())) })
                as Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
        }));
        let (_, future) = role.admit_with_probe_reserved(
            request(),
            "graph".into(),
            probe,
            Duration::from_secs(60),
        );
        let lease = wait.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            receive(future).unwrap_err(),
            Error::Runtime("original custom hook failure".into())
        );
        drained(&role);
        assert!(lease.is_released());
    }
    #[test]
    fn close_cancels_custom_reservations_outside_default_fifo_pump() {
        let role = RoleAdmission::new(1, 1, true);
        let (started, wait) = mpsc::channel();
        let probe = Arc::new(Probe(move |_: &RequestKey, _: &CancellationToken| {
            started.send(()).unwrap();
            Box::pin(async {
                Ok(ProbeOutcome::Busy {
                    reason: "busy".into(),
                    capacity: Value::Null,
                })
            }) as Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
        }));
        let (_, future) = role.admit_with_probe_reserved(
            request(),
            "graph".into(),
            probe,
            Duration::from_secs(60),
        );
        wait.recv_timeout(Duration::from_secs(2)).unwrap();
        role.close_admission();
        assert!(receive(future).is_err());
        drained(&role);
        role.mark_stopped().unwrap();
    }
    #[test]
    fn successful_ignored_return_adopts_only_the_actual_reservation_lease() {
        let role = RoleAdmission::new(1, 1, true);
        let limiter = role.running_limiter();
        let (send, wait) = mpsc::channel();
        let probe = Arc::new(Probe(move |request: &RequestKey, _: &CancellationToken| {
            send.send(limiter.try_acquire(request).unwrap()).unwrap();
            Box::pin(async { Ok(ProbeOutcome::Completed) })
                as Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
        }));
        let (_, future) = role.admit_with_probe_reserved(
            request(),
            "graph".into(),
            probe,
            Duration::from_secs(60),
        );
        let lease = wait.recv_timeout(Duration::from_secs(2)).unwrap();
        let grant = receive(future).unwrap();
        assert_eq!(
            (role.active_request_count(), role.active_session_count()),
            (1, 1)
        );
        assert!(role.release(&grant.request, grant.generation));
        drained(&role);
        assert!(lease.is_released());
    }
    #[test]
    fn explicit_override_without_native_running_lease_keeps_legacy_admission() {
        let role = RoleAdmission::new(1, 1, true);
        let probe = Arc::new(Probe(|_: &RequestKey, _: &CancellationToken| {
            Box::pin(async { Ok(ProbeOutcome::Completed) })
                as Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>
        }));
        let (_, future) = role.admit_with_probe_reserved(
            request(),
            "graph".into(),
            probe,
            Duration::from_secs(60),
        );
        let grant = receive(future).unwrap();
        assert_eq!(
            (
                role.active_request_count(),
                role.active_session_count(),
                role.retained_count()
            ),
            (0, 1, 1)
        );
        let reused = role.try_admit(&grant.request, "graph").unwrap();
        assert_eq!(reused.generation, grant.generation);
        assert_eq!(role.active_request_count(), 0);
        role.release(&grant.request, grant.generation);
        drained(&role);
    }
}
pub trait AdmissionProbe: Send + Sync + 'static {
    /// Cancellation may prevent a queued callback from running. A callback
    /// already executing must still return its actual lease/error before this
    /// future completes; the native physical owner remains live until then.
    fn attempt(
        &self,
        request: &RequestKey,
        cancellation: &CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>>;
    fn warning_policy(&self) -> (Duration, Duration) {
        (Duration::from_secs(5), Duration::from_secs(5))
    }
    fn busy_warning(&self, _waited: Duration, _reason: &str, _capacity: &Value) -> Result<()> {
        Ok(())
    }
}
pub(super) struct ProbeControl {
    cancellation: CancellationToken,
}
impl ProbeControl {
    pub(super) fn cancel(&self) {
        self.cancellation.cancel();
    }
}

impl RoleAdmission {
    pub fn admit_with_probe_reserved(
        &self,
        request: RequestKey,
        graph_id: String,
        probe: Arc<dyn AdmissionProbe>,
        retry: Duration,
    ) -> (Option<AdmissionGrant>, Promise<Result<AdmissionGrant>>) {
        let (resolver, future) = promise();
        let reservation = {
            let mut state = self.state.lock().unwrap();
            if !state.accepting {
                drop(state);
                resolver.resolve(Err(Error::Runtime(
                    "role is not accepting graph calls".into(),
                )));
                return (None, future);
            }
            if state.records.contains_key(&request) {
                drop(state);
                resolver.resolve(Err(Error::Runtime("duplicate active RequestKey".into())));
                return (None, future);
            }
            let Some(session) = self.session_limiter.try_acquire(&request) else {
                drop(state);
                resolver.resolve(Err(Error::Capacity(
                    "session request count limit reached".into(),
                )));
                return (None, future);
            };
            state.generation += 1;
            let grant = AdmissionGrant {
                request: request.clone(),
                graph_id,
                generation: state.generation,
            };
            let control = Arc::new(ProbeControl {
                cancellation: CancellationToken::default(),
            });
            state.records.insert(
                request.clone(),
                Record {
                    routed_dps: Default::default(),
                    grant: grant.clone(),
                    session: Some(session),
                    running: None,
                    waiting: Some(resolver),
                    inbound_refs: 0,
                    context_committed: false,
                    data_admitted: false,
                    hook_admitted: false,
                    probe: Some(control.clone()),
                },
            );
            (grant, control)
        };
        let (grant, control) = reservation;
        let admission = self.clone();
        let physical_grant = grant.clone();
        Task::spawn_background(async move {
            let result = crate::support::task::catch_result(
                async {
                    let mut cancelled = Box::pin(control.cancellation.when_cancelled());
                    let started = std::time::Instant::now();
                    let (after, interval) = probe.warning_policy();
                    let mut next_warning = after;
                    loop {
                        if control.cancellation.is_cancelled() {
                            return Err(Error::Runtime(
                                "request cancelled before admission".into(),
                            ));
                        }
                        let outcome = probe.attempt(&request, &control.cancellation).await?;
                        if control.cancellation.is_cancelled() {
                            if let ProbeOutcome::Granted(lease) = outcome {
                                if lease.request_key == request
                                    && admission.running_limiter.owns(&lease)
                                {
                                    lease.release();
                                }
                            }
                            return Err(Error::Runtime(
                                "request cancelled before admission".into(),
                            ));
                        }
                        match outcome {
                            ProbeOutcome::Granted(lease) => return Ok(Some(lease)),
                            ProbeOutcome::Completed => {
                                return Ok(admission.running_limiter.current_lease(&request))
                            }
                            ProbeOutcome::Busy { reason, capacity } => {
                                let waited = started.elapsed();
                                if waited >= next_warning {
                                    probe.busy_warning(waited, &reason, &capacity)?;
                                    next_warning = waited.saturating_add(interval);
                                }
                                let (ready, delay) = promise();
                                let timer = deadline::schedule(retry, move || {
                                    ready.resolve(());
                                })?;
                                let mut delay = Box::pin(delay);
                                std::future::poll_fn(|cx| {
                                    if cancelled.as_mut().poll(cx).is_ready() {
                                        Poll::Ready(())
                                    } else if delay.as_mut().poll(cx).is_ready() {
                                        Poll::Ready(())
                                    } else {
                                        Poll::Pending
                                    }
                                })
                                .await;
                                drop(timer);
                            }
                        }
                    }
                },
                "custom admission hook panicked",
            )
            .await;
            admission.complete_probe(&physical_grant, result);
        });
        (Some(grant), future)
    }
    /// Publish cancellation without retiring a callback still physically
    /// running. This blocks same-key reincarnation until its owner drains.
    pub(super) fn cancel_probe(
        &self,
        request: &RequestKey,
        generation: Option<u64>,
        message: &str,
    ) -> bool {
        let cancelled = {
            let mut state = self.state.lock().unwrap();
            state
                .records
                .get_mut(request)
                .filter(|record| {
                    generation.is_none_or(|generation| record.grant.generation == generation)
                })
                .and_then(|record| {
                    record
                        .probe
                        .clone()
                        .map(|probe| (probe, record.waiting.take()))
                })
        };
        let Some((probe, waiting)) = cancelled else {
            return false;
        };
        // SDK cancellation callbacks and native promise wakeups are lock-free
        // with respect to the admission state.
        probe.cancel();
        if let Some(waiting) = waiting {
            waiting.resolve(Err(Error::Runtime(message.into())));
        }
        true
    }
    fn complete_probe(
        &self,
        grant: &AdmissionGrant,
        result: Result<Option<Arc<RequestCountLease>>>,
    ) {
        let (waiting, outcome, resolved) = {
            let mut state = self.state.lock().unwrap();
            let current = state
                .records
                .get(&grant.request)
                .filter(|record| record.grant.generation == grant.generation);
            let cancelled = current
                .and_then(|record| record.probe.as_ref())
                .is_none_or(|probe| probe.cancellation.is_cancelled());
            let result = match result {
                Ok(lease) if cancelled => {
                    if let Some(lease) = lease {
                        if lease.request_key == grant.request && self.running_limiter.owns(&lease) {
                            lease.release();
                        }
                    }
                    Err(Error::Runtime("request cancelled before admission".into()))
                }
                Ok(Some(lease))
                    if lease.request_key != grant.request
                        || !self.running_limiter.owns(&lease)
                        || lease.is_released() =>
                {
                    Err(Error::Protocol(
                        "running lease does not belong to this role request".into(),
                    ))
                }
                other => other,
            };
            if !state
                .records
                .get(&grant.request)
                .is_some_and(|record| record.grant.generation == grant.generation)
            {
                return;
            }
            match result {
                Ok(lease) => {
                    let record = state.records.get_mut(&grant.request).unwrap();
                    record.running = lease;
                    record.hook_admitted = true;
                    record.probe = None;
                    (record.waiting.take(), Ok(record.grant.clone()), Vec::new())
                }
                Err(error) => {
                    let record = state.records.remove(&grant.request).unwrap();
                    if let Some(session) = record.session {
                        session.release();
                    }
                    if let Some(running) = record.running {
                        running.release();
                    }
                    // A synchronous override can acquire via its native
                    // limiter and then raise before returning the typed lease.
                    // This generation remains the sole request owner until
                    // this physical callback finishes, so by-key rollback is
                    // safe here and must release that otherwise hidden lease.
                    self.running_limiter.release(&grant.request);
                    (record.waiting, Err(error), self.pump_locked(&mut state))
                }
            }
        };
        if let Some(waiting) = waiting {
            waiting.resolve(outcome);
        }
        for (waiting, grant) in resolved {
            waiting.resolve(Ok(grant));
        }
    }
}
