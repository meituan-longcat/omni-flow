mod domain {
    use super::*;
    use std::time::Duration;

    const PREPARE: usize = 1 << 0;
    const NEXT: usize = 1 << 1;
    const RECEIPTS: usize = 1 << 2;
    const IDS: usize = 1 << 3;
    const CONSUME: usize = 1 << 4;
    const DEFERRED: usize = 1 << 5;
    const STOP: usize = 1 << 6;
    const CANCEL: usize = 1 << 7;
    const FINISH: usize = 1 << 8;

    struct Checks {
        seen: AtomicUsize,
        cancelled: Signal,
        dropped: Signal,
    }
    impl Default for Checks {
        fn default() -> Self {
            Self {
                seen: AtomicUsize::new(0),
                cancelled: Signal::new(),
                dropped: Signal::new(),
            }
        }
    }
    struct Checked<L> {
        inner: Arc<L>,
        checks: Arc<Checks>,
    }
    impl<L> Checked<L> {
        fn record(&self, stage: usize) {
            let current = std::thread::current();
            assert!(
                current.name().is_some_and(|name| name.starts_with("bridge-future-")),
                "lifecycle stage {stage} ran outside continuation workers: {:?}",
                current.name(),
            );
            assert!(tokio::runtime::Handle::try_current().is_err());
            self.checks.seen.fetch_or(stage, Ordering::SeqCst);
        }
        async fn observed<T: Send>(
            &self,
            stage: usize,
            operation: impl Future<Output = T> + Send,
        ) -> T
        where
            L: Send + Sync,
        {
            self.record(stage);
            let outcome = operation.await;
            self.record(stage);
            outcome
        }
    }
    impl<L> Drop for Checked<L> {
        fn drop(&mut self) {
            self.checks.dropped.trigger();
        }
    }
    impl<L: Lifecycle> Lifecycle for Checked<L> {
        fn cancellation(&self) -> Option<Cancellation> {
            // Startup signal capture intentionally remains on the caller.
            self.inner.cancellation()
        }
        async fn prepare(&self, lease: &Arc<Lease>) -> Result<Prepared> {
            self.record(PREPARE);
            // Exercise the real timer adapter from a thread without a Tokio
            // context, then verify IO completion resumes the original domain.
            omni_native_runtime::io::sleep(Duration::from_millis(1))
                .await
                .map_err(DataFlowError::Io)?;
            self.observed(PREPARE, async { self.inner.prepare(lease).await }).await
        }
        async fn prepare_next(&self, lease: &Arc<Lease>) -> Result<Option<Prepared>> {
            self.observed(NEXT, async { self.inner.prepare_next(lease).await }).await
        }
        async fn completed_rows(&self, output: &TokenOutput) -> Result<Option<usize>> {
            self.observed(RECEIPTS, async { self.inner.completed_rows(output).await }).await
        }
        async fn completed_ids(&self, output: &TokenOutput, start: usize, count: usize) -> Result<CompletedIds> {
            self.observed(IDS, async { self.inner.completed_ids(output, start, count).await }).await
        }
        async fn consume(&self, frame: GenerationFrame) -> Result<()> {
            self.observed(CONSUME, async { self.inner.consume(frame).await }).await
        }
        async fn consume_deferred(&self, frame: Deferred) -> Result<()> {
            self.observed(DEFERRED, async { self.inner.consume_deferred(frame).await }).await
        }
        async fn stop_after_output(&self) -> bool {
            self.observed(STOP, async { self.inner.stop_after_output().await }).await
        }
        async fn cancel(&self) -> Result<()> {
            let outcome = self.observed(CANCEL, async { self.inner.cancel().await }).await;
            self.checks.cancelled.trigger();
            outcome
        }
        async fn finish(&self, cancelled: bool) -> Result<()> {
            self.observed(FINISH, async { self.inner.finish(cancelled).await }).await
        }
    }

    fn probe() -> Probe {
        Probe {
            consume_enter: Signal::new(),
            consume_release: Signal::new(),
            finish_enter: Signal::new(),
            finish_release: Signal::new(),
            cancel_calls: AtomicUsize::new(0),
            observed_rows: AtomicUsize::new(0),
            fail_finish: false,
        }
    }
    fn terminal_engine(label: &str) -> (Arc<TokenEngine>, std::thread::JoinHandle<()>) {
        let root = format!("/tmp/generate-domain-{}-{label}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let peer = std::thread::spawn(move || {
            let request = intake.recv_bytes(0).unwrap();
            let request = rmpv::decode::read_value(&mut request.as_slice()).unwrap();
            assert_eq!(request.as_array().unwrap()[0].as_str(), Some("TokenizedGenerateReqInput"));
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &crate::tests::batch(&["req"], true)).unwrap();
            sender.send(bytes, 0).unwrap();
        });
        let engine = Arc::new(TokenEngine::bind(&input, &output, 4, true, 1).unwrap());
        (engine, peer)
    }
    fn scenario(future: impl Future<Output = ()> + Send + 'static) {
        assert!(omni_native_runtime::task::block_on(omni_native_runtime::io::observe(
            future,
            Some(Duration::from_secs(10)),
        )).unwrap().is_some());
    }

    #[test]
    fn lifecycle_and_timer_resumption_use_continuations_with_real_scheduler_io() {
        let (engine, peer) = terminal_engine("all-stages");
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let lifecycle = Arc::new(SequentialProbe {
            base: probe(),
            next_enter: Signal::new(), next_release: Signal::new(),
            next_calls: AtomicUsize::new(0), finish_calls: AtomicUsize::new(0),
            fail_next: false, deferred_first: true,
        });
        lifecycle.base.consume_release.trigger();
        let checks = Arc::new(Checks::default());
        let checked = Arc::new(Checked { inner: lifecycle.clone(), checks: checks.clone() });
        let operation = owner.start("s".into(), "req".into(), checked).unwrap();
        scenario(async move {
            lifecycle.next_enter.wait().await;
            assert!(!lifecycle.base.finish_enter.is_set());
            lifecycle.next_release.trigger();
            lifecycle.base.finish_enter.wait().await;
            assert!(operation.receipt.observe(false).await.unwrap().is_none());
            assert!(admission.try_acquire("s", "next").unwrap().is_none());
            lifecycle.base.finish_release.trigger();
            operation.join().await.unwrap();
            assert_eq!(checks.seen.load(Ordering::SeqCst),
                PREPARE | NEXT | RECEIPTS | IDS | CONSUME | DEFERRED | STOP | FINISH);
            assert_eq!(lifecycle.finish_calls.load(Ordering::SeqCst), 1);
            admission.begin_framework_release("s", "req").await.unwrap().unwrap();
            assert!(admission.framework_done("s", "req").unwrap());
            engine.close().await.unwrap();
        });
        peer.join().unwrap();
    }

    #[test]
    fn dropping_operation_keeps_lifecycle_until_physical_finish_on_continuations() {
        let (engine, peer) = terminal_engine("observer-drop");
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let lifecycle = Arc::new(probe());
        lifecycle.consume_release.trigger();
        let checks = Arc::new(Checks::default());
        let checked = Arc::new(Checked { inner: lifecycle.clone(), checks: checks.clone() });
        let retained = Arc::downgrade(&checked);
        let operation = owner.start("s".into(), "req".into(), checked).unwrap();
        let receipt = operation.receipt.clone();
        scenario(async move {
            lifecycle.finish_enter.wait().await;
            drop(operation);
            checks.cancelled.wait().await;
            assert_eq!(lifecycle.cancel_calls.load(Ordering::SeqCst), 1);
            assert!(retained.upgrade().is_some());
            assert!(!checks.dropped.is_set());
            assert!(receipt.observe(false).await.unwrap().is_none());
            assert!(admission.try_acquire("s", "next").unwrap().is_none());
            lifecycle.finish_release.trigger();
            let failure = receipt.observe(true).await.unwrap().unwrap().unwrap_err();
            assert!(!failure.quarantined);
            assert!(failure.errors.iter().any(|error| matches!(error.as_ref(), DataFlowError::Cancelled)));
            checks.dropped.wait().await;
            assert!(retained.upgrade().is_none());
            assert_eq!(checks.seen.load(Ordering::SeqCst) & (PREPARE | CONSUME | CANCEL | FINISH),
                PREPARE | CONSUME | CANCEL | FINISH);
            admission.begin_framework_release("s", "req").await.unwrap().unwrap();
            assert!(admission.framework_done("s", "req").unwrap());
            assert!(admission.try_acquire("s", "next").unwrap().is_some());
            engine.close().await.unwrap();
        });
        peer.join().unwrap();
    }
}
