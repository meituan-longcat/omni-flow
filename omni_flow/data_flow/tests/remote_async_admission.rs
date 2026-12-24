#[cfg(test)]
mod async_admission_tests {
    use omni_flow_data_flow_v2::{service::remote::*,types::DataFlowError};
    use std::{sync::{Arc,atomic::{AtomicUsize,Ordering}},time::Duration};
    use omni_native_runtime::{task::block_on, promise::promise};
    use std::{future::Future,sync::{mpsc,Mutex},task::{Context,Poll,Waker}};
    fn config(key:&str)->RemoteConfig {
        std::env::set_var(key,"remote-async-loopback-secret-0000000000000000");
        RemoteConfig {bind:"127.0.0.1:0".parse().unwrap(),namespace:"async-test".into(),token_env:key.into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],
            max_connections:1,handshake_ms:2000,staging_pool:None,preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1024}
    }
    fn request()->PreloadRequest {PreloadRequest {
        namespace:"async-test".into(),token:"remote-async-loopback-secret-0000000000000000".into(),provider:"127.0.0.1:1".into(),epoch:1,
        preload:PreloadSelector {install:None,batch:None,session:"session".into(),target:omni_flow_data_flow_v2::global_param::transfers::PreloadTarget {placement:Default::default(),direction:Default::default(),
            role:"worker".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["state".into()],revision:"v1".into()}},
    }}
    fn admission()->PreloadAdmission {PreloadAdmission {owner:omni_flow_data_flow_v2::lifecycle::OwnerToken {epoch:1,id:1},request:1,operation:1}}
    #[test]
    fn saturated_handshake_reports_busy_and_cancelled_shutdown_observer_does_not_lose_drain() {
        let key="DFV2_ASYNC_BUSY_SECRET";
        let (release,wait)=promise();let wait=Arc::new(Mutex::new(Some(wait)));
        let (entered_tx,entered)=mpsc::channel();
        let handler:Arc<PreloadHandler>=Arc::new(move |_,channel,permit| {
            let wait=wait.lock().unwrap().take().expect("only admitted handshake may enter");let entered=entered_tx.clone();
            Box::pin(async move {let (_channel,_permit)=(channel,permit);entered.send(()).unwrap();wait.await.ok_or(DataFlowError::Stopping)?;Ok(admission())})
        });
        let server=RemoteServer::start_with_handlers(config(key),"127.0.0.1:1".into(),1,
            Arc::new(|_,_|Box::pin(async {panic!("preload must not export data")})),Some(handler),None).unwrap();
        let address=server.address();
        let observer=omni_native_runtime::io::submit(async move {connect_preload(address,&request(),Duration::from_secs(5)).await}).unwrap();
        entered.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(block_on(connect_preload(address,&request(),Duration::from_secs(1))),Err(DataFlowError::RemoteBusy(_))),"full handshake returns explicit Busy, never EOF");
        let mut shutdown=Box::pin(server.shutdown());
        assert!(matches!(shutdown.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        drop(shutdown);drop(observer); // Neither observer owns accepted work.
        release.resolve(());
        block_on(server.shutdown()).unwrap();block_on(server.shutdown()).unwrap();
        std::env::remove_var(key);
    }
    #[test]
    fn persistent_preload_permit_prevents_readmission_until_original_owner_releases() {
        let key="DFV2_ASYNC_PRELOAD_PERMIT_SECRET";
        let held=Arc::new(Mutex::new(None));let retained=held.clone();let calls=Arc::new(AtomicUsize::new(0));let entered=calls.clone();
        let handler:Arc<PreloadHandler>=Arc::new(move |_,channel,permit| {
            let held=retained.clone();let calls=entered.clone();
            Box::pin(async move {calls.fetch_add(1,Ordering::SeqCst);*held.lock().unwrap()=Some((channel,permit));Ok(admission())})
        });
        let server=RemoteServer::start_with_handlers(config(key),"127.0.0.1:1".into(),1,
            Arc::new(|_,_|Box::pin(async {panic!("preload must not export data")})),Some(handler),None).unwrap();
        let (_,first)=block_on(connect_preload(server.address(),&request(),Duration::from_secs(1))).unwrap();
        assert!(matches!(block_on(connect_preload(server.address(),&request(),Duration::from_secs(1))),Err(DataFlowError::RemoteBusy(_))));
        assert_eq!(calls.load(Ordering::SeqCst),1,"handshake completion must not release persistent admission");
        drop(first);assert_eq!(calls.load(Ordering::SeqCst),1);
        held.lock().unwrap().take();
        let (_,second)=block_on(connect_preload(server.address(),&request(),Duration::from_secs(1))).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst),2);drop(second);held.lock().unwrap().take();
        block_on(server.shutdown()).unwrap();std::env::remove_var(key);
    }
    #[test]
    fn handler_panic_returns_failure_and_shutdown_never_claims_success() {
        let key="DFV2_ASYNC_PANIC_SECRET";
        let server=RemoteServer::start_with_handlers(config(key),"127.0.0.1:1".into(),1,
            Arc::new(|_,_|Box::pin(async {panic!("not a read")})),
            Some(Arc::new(|_,_,_|Box::pin(async {panic!("injected handshake panic")}))),None).unwrap();
        assert!(matches!(block_on(connect_preload(server.address(),&request(),Duration::from_secs(1))),Err(DataFlowError::Transfer(message)) if message.contains("unwound")));
        assert!(matches!(block_on(server.shutdown()),Err(DataFlowError::Quarantined(_))));
        assert!(matches!(block_on(server.shutdown()),Err(DataFlowError::Quarantined(_))),"cached failure cannot turn into a successful repeated shutdown");
        std::env::remove_var(key);
    }
    #[test]
    fn malformed_publication_install_never_reaches_target_owner_admission() {
        use omni_flow_data_flow_v2::global_param::transfers::{PreloadSourceMember,PreloadSourceAssignment};
        let key="DFV2_ASYNC_INSTALL_SECRET";
        let calls=Arc::new(AtomicUsize::new(0));let admitted=calls.clone();
        let mut config=config(key);config.max_connections=8;
        let server=RemoteServer::start_with_handlers(config,"127.0.0.1:1".into(),1,
            Arc::new(|_,_|Box::pin(async {panic!("not a data request")})),
            Some(Arc::new(move |_,_,_| {let calls=admitted.clone();Box::pin(async move {
                calls.fetch_add(1,Ordering::SeqCst);Ok(admission())
            })})),None).unwrap();
        let member=PreloadSourceMember {participant:"original-group".into(),provider:"source".into(),epoch:1};
        let install=PreloadBatchInstall {member:member.clone(),members:vec![PreloadSourceAssignment {source:member.clone(),pages:vec![]}]};
        for invalid in 0..4 {
            let mut request=request();let mut changed=install.clone();
            match invalid {
                0=>changed.members.push(changed.members[0].clone()),
                1=>changed.member.participant="undeclared".into(),
                2=>{changed.member.epoch=0;changed.members[0].source.epoch=0;},
                _=>request.preload.batch=Some(PreloadBatchAttachment {receiver:admission(),member:member.clone()}),
            }
            request.preload.install=Some(changed);
            assert!(matches!(block_on(connect_preload(server.address(),&request,Duration::from_secs(1))),Err(DataFlowError::Transfer(_))));
            assert_eq!(calls.load(Ordering::SeqCst),0,"invalid roster reached target ownership admission");
        }
        let mut valid=request();valid.preload.install=Some(install);
        block_on(connect_preload(server.address(),&valid,Duration::from_secs(1))).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst),1);
        let mut oversized=request();
        let page_count=(omni_flow_data_flow_v2::global_param::limits::REMOTE_REQUEST_FRAME_BYTES/64).max(80_000) as u64;
        oversized.preload.install=Some(PreloadBatchInstall {member:member.clone(),members:vec![PreloadSourceAssignment {
            source:member,pages:(0..page_count).map(|page_id|omni_flow_data_flow_v2::global_param::replicas::PageIdentity {
                parameter:"state".into(),revision:"v1".into(),schema:"s".into(),component:"kv".into(),page_id}).collect()}]});
        assert!(serde_json::to_vec(&oversized).unwrap().len()>omni_flow_data_flow_v2::global_param::limits::REMOTE_REQUEST_FRAME_BYTES);
        assert!(matches!(block_on(connect_preload(server.address(),&oversized,Duration::from_secs(1))),
            Err(DataFlowError::Invalid(message)) if message.contains("handshake frame bound")));
        assert_eq!(calls.load(Ordering::SeqCst),1,"oversized manifest must not reach target ownership admission or fall back to streaming");
        block_on(server.shutdown()).unwrap();std::env::remove_var(key);
    }

}
