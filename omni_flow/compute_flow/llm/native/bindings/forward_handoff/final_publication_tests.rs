//! Requires the service_process fixture's real Host daemon, never fake grants.
use super::*;
#[test]
#[ignore="requires OMNI_FLOW_FINAL_FENCE_SOCKET pointing at dedicated real Host fixture"]
fn final_host_child_replay_and_registry_release() {
    use omni_flow_data_flow_v2::sdk::{resource_prepare::{prepare_async,PrepareRequest,ResourcePrepareSource,ResourcePrefixPolicy},RpcLimits};
    use omni_flow_data_flow_v2::service::resource_prepare::ResourcePublicationContext;
    let socket=std::env::var("OMNI_FLOW_FINAL_FENCE_SOCKET").expect("real daemon socket required");
    let client=Arc::new(RpcClient::connect(std::path::Path::new(&socket),RpcLimits::default()).unwrap());
    omni_native_runtime::task::block_on(async {
        let name="worker-final-host";
        let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
        let operation=client.next_operation_id(request).unwrap();
        let prepared=prepare_async(client.clone(),request,PrepareRequest {
            kv_options:None,existing_allocations:vec![],
            publication_context:Some(ResourcePublicationContext::Create {operation}),
            session:None,demand_policy:None,serving:None,
            source:ResourcePrepareSource::NewInput {page_ids:vec![],total_len:0,kv_end:0},
            kv:Some(omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig {
                resource:"cache".into(),component:"kv".into(),pool:Some("host".into()),
                rank:Some(omni_flow_data_flow_v2::global_param::request_refs::RankComponent {rank:0,component:0}),
                content_lookahead:0,components:vec![],independent_groups:false,resource_groups:vec![],
            }),
            allocate_kv:true,page_size:4,allocation_budget:4,prefix:ResourcePrefixPolicy::MaxAvailable {limit:None,min_forward_rows:0},
            demands:vec![],
        }).await.unwrap();
        let context=prepared.publication_context.as_ref().unwrap().lane(0).unwrap();
        let lease=prepared.kv.as_ref().unwrap().clone();
        let slots=lease.allocation_assignment().unwrap().private_slots;
        assert!(!slots.is_empty());
        let master=NativeProducerGuard::new(client.clone(),OwnedLease::Kv(lease.clone()),slots.clone(),"host".into());
        master.prepare().await.unwrap();
        let (authority,ticket,capabilities)=master.handoff().await.unwrap();
        let registry=Arc::new(crate::retained_forward::Registry::default());
        let factory=WorkerFactory {registry:registry.clone(),client:client.clone(),
            completions:Arc::new(crate::completion::Worker::default()),streams:None,pool_owner:None};
        let guard=factory.create_owned(authority,ticket,capabilities,vec!["host".into()],0,0,true,false,true).unwrap();
        guard.prepare_native().await.unwrap();
        guard.prepare_checkpoints_owned().unwrap();
        guard.retain_owned().unwrap();
        guard.bind_span_owned(0,4,slots.clone()).unwrap();
        let activation=guard.begin_activation_owned(0).unwrap();
        let plan=master.plan_context_completion(vec![slots[0]]).await.unwrap();
        // No completed flag is injected: the original Host checkpoint runs.
        activation.record_checkpoint_owned(3).unwrap();
        activation.wait_native().await.unwrap();
        guard.final_publication_owned(context.clone(),plan.clone()).unwrap().await.unwrap();
        let count=guard.inner.state.lock().publication_receipts.len();
        assert_eq!(count,1);
        guard.final_publication_owned(context.clone(),plan.clone()).unwrap().await.unwrap();
        assert_eq!(guard.inner.state.lock().publication_receipts.len(),count);
        let mut changed=context.clone();changed.context+=1;
        assert!(guard.final_publication_owned(changed,plan).unwrap().await.is_err());
        // The writer is deliberately nonheld at the business level; its
        // context registration still requires the original worker release.
        guard.record_completion_owned().unwrap();
        guard.drain_native(false).await.unwrap();
        guard.drain_native(true).await.unwrap();
        assert!(registry.workers.lock().is_empty());
        // Cancellation arrives after the child submission and physical ACK.
        // Original MM cancellation retires the unsealed child before allocation release.
        client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request",
            "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
        master.close(true).await.unwrap();
        lease.close_async().await.unwrap();
        let retired=client.finish_named_request_async(name,Some(name),true).await.unwrap();
        assert!(retired["released"]==true || retired["already_closed"]==true);
        let health=client.call_async(json!({"method":"health"})).await.unwrap();
        for key in ["global_held_references","global_private_reserved_pages","global_private_quarantined_pages","transfer_quarantined_bytes"] {
            assert_eq!(health[key].as_u64(),Some(0),"{key}: {health}");
        }
    });
}

#[test]
#[ignore="requires OMNI_FLOW_FINAL_FENCE_SOCKET pointing at dedicated real Host fixture"]
fn held_host_rounds_join_accepted_submission_before_one_final_barrier() {
    async fn stage<T>(label:&str,future:impl std::future::Future<Output=T>)->T {
        eprintln!("held Host stage begin: {label}");
        // The process fixture owns the outer timeout. Retain this original
        // Future until completion; a local timeout must not drop its IO owner.
        let result=future.await;
        eprintln!("held Host stage done: {label}");result
    }
    pyo3::prepare_freethreaded_python();
    use omni_flow_data_flow_v2::sdk::{resource_prepare::{prepare_async,PrepareRequest,ResourcePrepareSource,ResourcePrefixPolicy},RpcLimits};
    use omni_flow_data_flow_v2::service::resource_prepare::ResourcePublicationContext;
    let socket=std::env::var("OMNI_FLOW_FINAL_FENCE_SOCKET").expect("real daemon socket required");
    let client=Arc::new(RpcClient::connect(std::path::Path::new(&socket),RpcLimits::default()).unwrap());
    omni_native_runtime::task::block_on(async {
        let name="worker-round-delayed-host";
        let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
        let operation=client.next_operation_id(request).unwrap();
        let prepared=stage("resource prepare",prepare_async(client.clone(),request,PrepareRequest {
            kv_options:None,existing_allocations:vec![],
            publication_context:Some(ResourcePublicationContext::Create {operation}),
            session:None,demand_policy:None,serving:None,
            source:ResourcePrepareSource::NewInput {page_ids:vec![],total_len:0,kv_end:0},
            kv:Some(omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig {
                resource:"cache".into(),component:"kv".into(),pool:Some("host".into()),
                rank:Some(omni_flow_data_flow_v2::global_param::request_refs::RankComponent {rank:0,component:0}),
                content_lookahead:0,components:vec![],independent_groups:false,resource_groups:vec![],
            }),
            allocate_kv:true,page_size:4,allocation_budget:8,prefix:ResourcePrefixPolicy::MaxAvailable {limit:None,min_forward_rows:0},
            demands:vec![],
        })).await.unwrap();
        let context=prepared.publication_context.as_ref().unwrap().lane(0).unwrap();
        let lease=prepared.kv.as_ref().unwrap().clone();
        let slots=lease.allocation_assignment().unwrap().private_slots;
        assert!(!slots.is_empty());
        let master=NativeProducerGuard::new(client.clone(),OwnedLease::Kv(lease.clone()),slots.clone(),"host".into());
        stage("master prepare",master.prepare()).await.unwrap();
        let (authority,ticket,capabilities)=stage("master handoff",master.handoff()).await.unwrap();
        let registry=Arc::new(crate::retained_forward::Registry::default());
        let factory=WorkerFactory {registry:registry.clone(),client:client.clone(),
            completions:Arc::new(crate::completion::Worker::default()),streams:None,pool_owner:None};
        let guard=factory.create_owned(authority,ticket,capabilities,vec!["host".into()],0,0,true,false,true).unwrap();
        stage("worker prepare",guard.prepare_native()).await.unwrap();
        guard.prepare_checkpoints_owned().unwrap();
        guard.retain_owned().unwrap();
        guard.bind_span_owned(0,8,slots.clone()).unwrap();
        assert_eq!(slots.len(),2);
        let native_context=prepared.publication_context.as_ref().unwrap();
        for round in 0..2usize {
            eprintln!("held Host round {round}: activation and mount");
            let start=round*4;let end=start+4;
            let activation=guard.begin_activation_owned(start).unwrap();
            let info=json!({"prefill_len":0,"native_publication_context":native_context.worker_handoff().unwrap()});
            let plan=crate::request_plan::RequestPlan::parse(info.as_object().unwrap(),&crate::request_plan::WorkerBinding {
                rank:0,page_size:4,kv_pools:vec![],kv_enabled:false,tp_size:1,attn_tp_size:1,default_cuda_ordinal:0,
            }).unwrap();
            let request_state=crate::retained_forward::request_state::PreparedRequestState::new(&registry,Arc::new(plan));
            guard.mount_request_owned(&request_state,Some(&activation)).unwrap();
            let publication=stage(&format!("round {round} plan child"),master.plan_context_completion(vec![slots[round]])).await.unwrap();
            let descriptor=serde_json::to_string(&publication).unwrap();
            let (release,pending)=omni_native_runtime::promise::promise::<()>();
            guard.submit_publication_completion_after_owned(Some((&request_state,Some(&activation))),&descriptor,None,None,
                async move {assert_eq!(pending.await,Some(()));}).unwrap();
            // This is the real registered receipt, before plan.submit is allowed
            // to run. Closing must capture it even if its task was not polled.
            assert_eq!(guard.inner.state.lock().publication_receipts.len(),1);
            let mut terminal=guard.close_request_publication_submissions_owned(&request_state,Some(&activation)).unwrap();
            std::future::poll_fn(|cx| {
                assert!(std::future::Future::poll(terminal.as_mut(),cx).is_pending(),"terminal skipped an accepted pre-submit receipt");
                std::task::Poll::Ready(())
            }).await;
            let late=stage(&format!("round {round} plan child"),master.plan_context_completion(vec![slots[round]])).await.unwrap();
            assert!(guard.submit_request_publication_completion_owned(&request_state,Some(&activation),
                &serde_json::to_string(&late).unwrap(),None).is_err());
            eprintln!("held Host round {round}: release accepted submission gate");
            assert!(release.resolve(()));
            stage(&format!("round {round} submission closure"),terminal).await.unwrap(); // actual MM child submit + Host attach + D
            activation.record_checkpoint_owned(end).unwrap();
            stage(&format!("round {round} activation checkpoint"),activation.wait_native()).await.unwrap();
            let published=stage(&format!("round {round} content submit"),lease.publish_token_context_async(context.clone(),vec![slots[round]],vec![701+round as u64],start,end)).await.unwrap();
            assert!(matches!(stage(&format!("round {round} group observe"),published.observe_batch(&lease,true,1)).await.unwrap(),std::task::Poll::Ready(())));
            // The empty numerical projection owns no extra compute IO. Its
            // real worker checkpoint and every accepted submission joined above.
            let mut projection=stage(&format!("round {round} terminal projection"),request_state.take_terminal_projection_owned()).await.unwrap();
            Python::with_gil(|py|projection.clear_compute_views_owned(py)).unwrap();
            projection.release_claims_after_fence_owned().unwrap();
            projection.retirement_confirmed_owned().unwrap();
            guard.unmount_request_owned(&request_state,Some(&activation)).unwrap();
            assert!(guard.inner.state.lock().request_mount.is_none());
            // No lane seal RPC occurs here: round two must still admit work.
        }
        guard.record_completion_owned().unwrap();
        stage("final worker drain",guard.drain_native(false)).await.unwrap();
        stage("final worker close",guard.drain_native(true)).await.unwrap();
        let expected=native_context.declaration().lanes.iter().find(|lane|lane.lane==0).unwrap().domains.iter()
            .cloned().map(|domain|omni_flow_data_flow_v2::global_param::transfers::PublicationRange {domain,start:0,end:8}).collect();
        assert!(stage("final MM context",native_context.finish_async(expected,false)).await.unwrap().published);
        assert!(registry.workers.lock().is_empty());
        // The long-lived Request parent owns private writes, not content.
        // Match production retirement: seal that original parent only after
        // its worker fence and all context publications have completed.
        stage("master private retirement",master.retire_private()).await.unwrap();
        stage("lease close",lease.close_async()).await.unwrap();
        stage("request retirement",client.finish_named_request_async(name,Some(name),false)).await.unwrap();
    });
}
