use super::*;

#[test]
fn native_generation_drains_output_before_eof() {
    omni_native_runtime::task::block_on(async {
        let mut generation = Generation::from_native(2, |emit, _| async move {
            for row in 0..2 {
                emit.send(TokenOutput { batch: Arc::new(Value::Nil), row, terminal: row == 1 }).await?;
            }
            Ok(())
        }).unwrap();
        assert_eq!(generation.next().await.unwrap().unwrap().row, 0);
        assert_eq!(generation.next().await.unwrap().unwrap().row, 1);
        assert!(generation.next().await.is_none());
        assert!((&mut generation.completion).await.unwrap().is_ok());
    });
}

#[test]
fn dropped_native_observer_does_not_drop_physical_runner() {
    omni_native_runtime::task::block_on(async {
        let (entered, running) = promise();
        let (release, physical) = promise();
        let (finished, drained) = promise();
        let generation = Generation::from_native(1, move |_, cancel| async move {
            cancel.cancelled().await;
            entered.resolve(());
            physical.await.expect("original physical fence");
            finished.resolve(());
            Ok(())
        }).unwrap();
        drop(generation);
        running.await.unwrap();
        // Only this original physical completion allows the runner to finish.
        release.resolve(());
        drained.await.unwrap();
    });
}

#[test]
fn native_failure_does_not_become_successful_terminal() {
    omni_native_runtime::task::block_on(async {
        let mut generation = Generation::from_native(1, |_, _| async {
            Err(io::Error::other("physical completion unconfirmed"))
        }).unwrap();
        assert!(generation.next().await.is_none());
        assert!(generation.output_uncertain());
        assert!((&mut generation.completion).await.unwrap().is_err());
    });
}

#[test]
fn native_generation_rejects_zero_response_capacity() {
    assert!(Generation::from_native(0, |_, _| async { Ok(()) }).is_err());
}

#[test]
fn local_control_rejects_missing_or_duplicate_participants() {
    struct Local(Vec<u64>);
    impl control::LocalControl for Local {
        fn request(&self, _: Vec<u8>, _: Option<Vec<u64>>) ->
            std::pin::Pin<Box<dyn std::future::Future<Output=Result<Vec<(u64,Vec<u8>)>,String>> + Send>> {
            let replies = self.0.iter().map(|id| (*id, vec![])).collect();
            Box::pin(async move { Ok(replies) })
        }
    }
    omni_native_runtime::task::block_on(async {
        for replies in [vec![0], vec![0,0], vec![0,2]] {
            let transport = control::ControlTransport::Local(Arc::new(Local(replies)));
            assert!(transport.request_group(vec![], vec![0,1]).await.is_err());
        }
        let transport = control::ControlTransport::Local(Arc::new(Local(vec![1,0])));
        assert_eq!(transport.request_group(vec![], vec![0,1]).await.unwrap().len(),2);
        assert!(transport.same_owner(&transport.clone()));
    });
}

#[test]
fn panicked_native_runner_notifies_uncertain_completion() {
    omni_native_runtime::task::block_on(async {
        let mut generation = Generation::from_native(1, |_, _| async {
            panic!("numerical body panic");
            #[allow(unreachable_code)]
            Ok(())
        }).unwrap();
        assert!(generation.next().await.is_none());
        assert!(generation.output_uncertain());
        assert!((&mut generation.completion).await.unwrap().is_err());
    });
}
