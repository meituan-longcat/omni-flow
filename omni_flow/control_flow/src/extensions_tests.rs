use super::*;
use crate::support::{task::Task, promise::promise};
use std::sync::atomic::{AtomicUsize, Ordering};
use serde_json::json;
fn spawn<T:Send+'static>(future:impl std::future::Future<Output=T>+Send+'static)->std::sync::mpsc::Receiver<T> {
    let (tx,rx)=std::sync::mpsc::channel();Task::spawn(async move {let _=tx.send(future.await);});rx
}
fn context()->InterfaceCancelContext { InterfaceCancelContext {release_session:false,request:crate::protocol::RequestKey::new("s","g").unwrap(),cancel_id:"c".into(),reason:"stop".into(),role:"worker".into(),interface_name:"run".into(),node_keys:vec![],activation_ids:vec![],dp_indices:vec![]} }
fn invocation()->ForwardInvocation {ForwardInvocation {request:context().request,node_key:"worker.interface.run".into(),activation_id:"a".into(),group_id:"g".into(),user_meta:Default::default(),config:Default::default(),activation_count_fields:vec![],passthrough_fields:vec![],base_path:vec![],cancellation:Default::default()} }
fn business_dispatch()->BusinessDispatch {
    let pool=Arc::new(crate::support::worker::WorkerPool::new(1,"role-test-business").unwrap());
    Arc::new(move |job|pool.submit(job))
}
struct Identity;
impl Transform for Identity {fn transform(&self,value:Value)->Result<Value>{Ok(value)}}
#[test]
fn registry_rejects_unknown_and_duplicate_and_invokes_factory_outside_lock() {
    let registry=Arc::new(Registry::default());
    assert!(registry.resolve("missing",Value::Null).is_err());
    let nested=registry.clone();
    registry.register("transform",Arc::new(move |_| {
        nested.register("nested",Arc::new(|_|Ok(Implementation::Transform(Arc::new(Identity)))))?;
        Ok(Implementation::Transform(Arc::new(Identity)))
    })).unwrap();
    assert!(registry.register("transform",Arc::new(|_|unreachable!())).is_err());
    let implementation=registry.resolve("transform",Value::Null).unwrap();
    assert_eq!(implementation.kind(),"transform");
    let Implementation::Transform(value)=implementation else {panic!()};
    assert_eq!(value.transform(json!({"audio":[1,2]})).unwrap(),json!({"audio":[1,2]}));
    assert!(registry.resolve("nested",Value::Null).is_ok());
}
#[derive(Default)]
struct AsyncForward {started:Arc<AtomicUsize>}
impl Forward for AsyncForward {

    fn start(&self,_:ActivationPayload,invocation:&ForwardInvocation,_:&mut(dyn FnMut(Fields)->Result<()>+Send),emit:AsyncEmit)->Result<ForwardFuture> {
        assert!(std::thread::current().name().unwrap_or("").starts_with("control-flow-role-test-business"));
        self.started.store(1,Ordering::SeqCst);
        let token=invocation.cancellation.clone();
        Ok(Box::pin(async move {token.when_cancelled().await;emit(json!({"closed":true}).as_object().unwrap().clone()).await}))
    }
}
#[test]
fn native_forward_membership_spans_async_cleanup_and_emission_ack() {
    let active=ActiveCancelInterfaces::new("worker",None);let invocation=invocation();
    let started=Arc::new(AtomicUsize::new(0));
    let forward=RoleForward {callbacks_contract:ExecutionContract::UNVERIFIED,forward:Arc::new(AsyncForward {started:started.clone()}),active:active.clone(),interface:"run".into(),has_cancel:true,dispatch:business_dispatch(),fence:Arc::new(|_|{})};
    let (release,ack)=promise();let emitted=Arc::new(AtomicUsize::new(0));let count=emitted.clone();
    let ack=Arc::new(std::sync::Mutex::new(Some(ack)));
    let future=forward.start(ActivationPayload::Mapping(Default::default()),&invocation,&mut |_|Ok(()),Arc::new(move |_| {
        count.fetch_add(1,Ordering::SeqCst);let ack=ack.lock().unwrap().take().unwrap();Box::pin(async move {ack.await;Ok(())})
    })).unwrap();
    let task=spawn(future);
    let deadline=std::time::Instant::now()+Duration::from_secs(3);
    while started.load(Ordering::SeqCst)==0 {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
    invocation.cancellation.cancel();
    let deadline=std::time::Instant::now()+Duration::from_secs(3);
    while emitted.load(Ordering::SeqCst)==0 {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
    assert_eq!(active.member_count(),1);release.resolve(());
    task.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();assert_eq!(active.member_count(),0);
}
#[test]
fn native_forward_precancel_does_not_run_business_or_leak_membership() {
    let active=ActiveCancelInterfaces::new("worker",None);let invocation=invocation();active.mark_cancelled(&invocation.request);
    let forward=RoleForward {callbacks_contract:ExecutionContract::UNVERIFIED,forward:Arc::new(AsyncForward::default()),active:active.clone(),interface:"run".into(),has_cancel:true,dispatch:business_dispatch(),fence:Arc::new(|_|{})};
    let future=forward.start(ActivationPayload::Mapping(Default::default()),&invocation,&mut |_|Ok(()),Arc::new(|_|Box::pin(async {Ok(())}))).unwrap();
    assert!(matches!(spawn(future).recv_timeout(Duration::from_secs(3)).unwrap(),Err(Error::Settled)));
    assert_eq!(active.member_count(),0);assert!(invocation.cancellation.is_cancelled());
}
#[test]
fn native_forward_queued_start_rechecks_cancellation_before_business() {
    let active=ActiveCancelInterfaces::new("worker",None);let invocation=invocation();
    let queued=Arc::new(std::sync::Mutex::new(None));let slot=queued.clone();
    let (entered,entry)=std::sync::mpsc::channel();
    let started=Arc::new(AtomicUsize::new(0));
    let forward=RoleForward {callbacks_contract:ExecutionContract::UNVERIFIED,forward:Arc::new(AsyncForward {started:started.clone()}),
        active:active.clone(),interface:"run".into(),has_cancel:true,fence:Arc::new(|_|{}),
        dispatch:Arc::new(move |job|{*slot.lock().unwrap()=Some(job);entered.send(()).unwrap();Ok(())})};
    let future=forward.start(ActivationPayload::Mapping(Default::default()),&invocation,
        &mut |_|Ok(()),Arc::new(|_|Box::pin(async {Ok(())}))).unwrap();
    let task=spawn(future);entry.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(active.member_count(),1);invocation.cancellation.cancel();
    queued.lock().unwrap().take().unwrap()();
    assert!(matches!(task.recv_timeout(Duration::from_secs(3)).unwrap(),Err(Error::Settled)));
    assert_eq!(started.load(Ordering::SeqCst),0);assert_eq!(active.member_count(),0);
}
struct Hook {calls:Arc<AtomicUsize>,closed:Arc<AtomicUsize>,panic:bool}
impl Cancel for Hook {fn cancel(&self,_:InterfaceCancelContext,token:CancellationToken)->OriginFuture<()> {
    self.calls.fetch_add(1,Ordering::SeqCst);if self.panic {panic!("test callback panic");}
    let closed=self.closed.clone();Box::pin(async move {token.when_cancelled().await;omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();closed.fetch_add(1,Ordering::SeqCst);Ok(())})
}}
#[test]
fn native_hook_timeout_joins_cleanup_and_observer_drop_does_not_duplicate() {
    let calls=Arc::new(AtomicUsize::new(0));let closed=Arc::new(AtomicUsize::new(0));
    let binding=CancelBinding::new(Arc::new(Hook {calls:calls.clone(),closed:closed.clone(),panic:false}));
    let first=binding.invoke(context(),Duration::from_millis(10));drop(first);
    let second=binding.invoke(context(),Duration::from_secs(1));
    let result=spawn(second).recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    assert_eq!(result.outcome,HookOutcome::TimedOut);assert_eq!(calls.load(Ordering::SeqCst),1);assert_eq!(closed.load(Ordering::SeqCst),1);
    let cached=spawn(binding.invoke(context(),Duration::from_secs(1))).recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    assert_eq!(cached,result);assert_eq!(binding.flights.running_count(),0);
}
#[test]
fn native_hook_panic_settles_all_waiters() {
    let binding=CancelBinding::new(Arc::new(Hook {calls:Default::default(),closed:Default::default(),panic:true}));
    let a=binding.invoke(context(),Duration::from_secs(1));let b=binding.invoke(context(),Duration::from_secs(1));
    let result=spawn(a).recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    assert_eq!(result.outcome,HookOutcome::Failed);
    assert_eq!(spawn(b).recv_timeout(Duration::from_secs(3)).unwrap().unwrap(),result);
    assert_eq!(binding.flights.running_count(),0);
}
#[test]
fn dropped_graph_observer_preserves_physical_owner_and_does_not_cancel_siblings() {
    let parent=tokio_util::sync::CancellationToken::new();let sibling=parent.child_token();
    let (entered,started)=std::sync::mpsc::channel();let (cleaning,cleanup)=std::sync::mpsc::channel();
    let (release,gate)=promise();let (done,finished)=std::sync::mpsc::channel();
    let future=owned_call(parent.clone(),move |token|Box::pin(async move {
        entered.send(()).unwrap();token.cancelled().await;cleaning.send(()).unwrap();gate.await;
        done.send(()).unwrap();Ok(())
    }));
    started.recv_timeout(Duration::from_secs(3)).unwrap();drop(future);
    cleanup.recv_timeout(Duration::from_secs(3)).unwrap();
    assert!(finished.try_recv().is_err());assert!(!parent.is_cancelled());assert!(!sibling.is_cancelled());
    release.resolve(());finished.recv_timeout(Duration::from_secs(3)).unwrap();
}
#[test]
fn completed_graph_observer_does_not_signal_request_cancellation() {
    let token=tokio_util::sync::CancellationToken::new();let (tx,rx)=std::sync::mpsc::channel();
    let result=spawn(owned_call(token.clone(),move |child|Box::pin(async move {tx.send(child).unwrap();Ok(7)})))
        .recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    assert_eq!(result,7);assert!(!token.is_cancelled());assert!(!rx.recv_timeout(Duration::from_secs(3)).unwrap().is_cancelled());
}
#[test]
fn rust_role_keeps_original_mm_service_alive_and_calls_it_without_python() {
    use omni_native_runtime::service_abi::{ExportedService,NativeService,Service,ServiceFuture};
    struct MM {calls:Arc<AtomicUsize>,drops:Arc<AtomicUsize>}
    impl Service for MM {
        fn call(&self,bytes:Vec<u8>)->ServiceFuture {
            let command:Value=serde_json::from_slice(&bytes).unwrap();
            assert_eq!(command,json!({"action":"begin","name":"g","session":"s"}));
            self.calls.fetch_add(1,Ordering::SeqCst);
            Box::pin(async {serde_json::to_vec(&omni_flow_data_flow_v2::protocol::Response::ok(json!(42))).unwrap()})
        }
    }
    impl Drop for MM {fn drop(&mut self){self.drops.fetch_add(1,Ordering::SeqCst);}}
    struct MMForward(omni_flow_data_flow_v2::sdk::bridge::ClientBridge);
    impl Forward for MMForward {

        fn start(&self,_:ActivationPayload,invocation:&ForwardInvocation,_:&mut(dyn FnMut(Fields)->Result<()>+Send),emit:AsyncEmit)->Result<ForwardFuture> {
            let mm=self.0.clone();let request=invocation.request.clone();
            Ok(Box::pin(async move {
                let id=mm.begin(request.gc_id(),Some(request.session_id())).await.map_err(|error|Error::Runtime(error.to_string()))?;
                emit(json!({"id":id}).as_object().unwrap().clone()).await
            }))
        }
    }
    let calls=Arc::new(AtomicUsize::new(0));let drops=Arc::new(AtomicUsize::new(0));
    let exported=ExportedService::new(Arc::new(MM {calls:calls.clone(),drops:drops.clone()}));
    // Provider code is statically linked into this test binary; import retains
    // the live owner, so dropping the exported handle is safe after import.
    let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
    let context=Context {memory:Some(omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new(service)),..Default::default()};
    drop(exported);assert_eq!(drops.load(Ordering::SeqCst),0);
    let registry=Registry::default();registry.register_with_context("role.native",Arc::new(|_,context| {
        Ok(Implementation::Forward(Arc::new(MMForward(context.memory.ok_or_else(||Error::Protocol("MM required".into()))?))))
    })).unwrap();
    let Implementation::Forward(forward)=registry.resolve_with_context("role.native",Value::Null,context).unwrap() else{panic!()};
    let output=Arc::new(std::sync::Mutex::new(vec![]));let results=output.clone();
    let future=forward.start(ActivationPayload::Mapping(Default::default()),&invocation(),&mut |_|Ok(()),Arc::new(move |fields| {
        results.lock().unwrap().push(fields);Box::pin(async {Ok(())})
    })).unwrap();
    spawn(future).recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst),1);assert_eq!(output.lock().unwrap()[0]["id"],json!(42));
    drop(forward);assert_eq!(drops.load(Ordering::SeqCst),1);
}

#[test]
fn typed_role_forward_propagates_forward_and_registry_effects() {
    struct Declared(ExecutionContract);
    impl Forward for Declared {
        fn execution_contract(&self) -> ExecutionContract { self.0 }
        fn start(&self, _:ActivationPayload, _:&ForwardInvocation,
            _:&mut(dyn FnMut(Fields)->Result<()>+Send), _:AsyncEmit)->Result<ForwardFuture> {
            Ok(Box::pin(async {Ok(())}))
        }
    }
    struct Registry(ExecutionContract);
    impl crate::roles::hooks::CancelEndpointRegistry for Registry {
        fn execution_contract(&self) -> ExecutionContract { self.0 }
        fn register(&self, _:&crate::protocol::RequestKey, _:&str)->Result<bool> {Ok(false)}
        fn is_cancelled(&self, _:&crate::protocol::RequestKey)->Result<bool> {Ok(false)}
    }
    let mut graph=crate::graph::StructuredGraph::default();
    graph.add_graph_call(crate::graph::Node::graph_call("entry","run",
        vec![vec![crate::graph::Dependency::external("input")]]));
    let engine=crate::execution::ControlFlowEngine::new(
        Arc::new(crate::graph::compile_graph(&graph).unwrap()),crate::execution::ForwardRegistry::new(),
        crate::execution::EngineOptions::default(),None).unwrap();
    for forward_effects in [ExecutionContract::NATIVE,ExecutionContract::MODEL_COMPUTE,ExecutionContract::PYTHON_RUNTIME,ExecutionContract::UNVERIFIED] {
        for registry_effects in [ExecutionContract::NATIVE,ExecutionContract::PYTHON_RUNTIME,ExecutionContract::UNVERIFIED] {
            let active=ActiveCancelInterfaces::new("worker",Some(Arc::new(Registry(registry_effects))));
            let forward=RoleForward::for_engine(Arc::new(Declared(forward_effects)),active,"run".into(),true,&engine);
            assert_eq!(forward.execution_contract(),forward_effects.union(registry_effects));
        }
    }
    let arbitrary=RoleForward::with_callbacks(Arc::new(Declared(ExecutionContract::NATIVE)),
        ActiveCancelInterfaces::new("worker",None),"run".into(),false,business_dispatch(),Arc::new(|_|{}));
    assert_eq!(arbitrary.execution_contract(),ExecutionContract::UNVERIFIED);
    spawn(async move { engine.close().await }).recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
}

struct GraphCapability {
    effects:ExecutionContract,
    exported:Option<ExecutionContract>,
    owner:Arc<AtomicUsize>,
}
impl GraphClient for GraphCapability {
    fn execution_contract(&self)->ExecutionContract {self.effects}
    fn native_snapshot(&self)->Result<Arc<dyn GraphClient>> {
        let effects=self.exported.ok_or_else(||Error::Protocol("no native export".into()))?;
        Ok(Arc::new(Self {effects,exported:None,owner:self.owner.clone()}))
    }
    fn call(&self,_:GraphRequest,_:Arc<dyn crate::roles::graph_call::ResultBinding>)->OriginFuture<()> {
        let owner=self.owner.clone();Box::pin(async move {owner.fetch_add(1,Ordering::SeqCst);Ok(())})
    }
    fn cancel(&self,_:crate::roles::cancel_coordinator::CancelSpec)->OriginFuture<crate::roles::cancellation::CancelReceipt> {
        unreachable!()
    }
}
#[test]
fn native_graph_capability_keeps_native_identity_and_rejects_unknown_or_python_exports() {
    let owner=Arc::new(AtomicUsize::new(0));
    let native:Arc<dyn GraphClient>=Arc::new(GraphCapability {effects:ExecutionContract::NATIVE,exported:None,owner:owner.clone()});
    assert!(Arc::ptr_eq(&native,&native_graph_client(native.clone()).unwrap()));
    for exported in [None,Some(ExecutionContract::PYTHON_RUNTIME),Some(ExecutionContract::UNVERIFIED)] {
        let client:Arc<dyn GraphClient>=Arc::new(GraphCapability {effects:ExecutionContract::UNVERIFIED,exported,owner:owner.clone()});
        assert!(native_graph_client(client).is_err());
    }
    assert_eq!(owner.load(Ordering::SeqCst),0,"export validation must not execute a request");
}
#[test]
fn native_graph_export_uses_the_original_request_owner() {
    struct Consumer;
    impl crate::roles::graph_call::ResultBinding for Consumer {
        fn result(&self,_:crate::protocol::ResultEnvelope,_:crate::execution::invocation::CancellationToken)->OriginFuture<bool> {Box::pin(async {Ok(true)})}
        fn cancelled(&self)->OriginFuture<()> {Box::pin(async {Ok(())})}
    }
    let owner=Arc::new(AtomicUsize::new(0));
    let original:Arc<dyn GraphClient>=Arc::new(GraphCapability {effects:ExecutionContract::UNVERIFIED,exported:Some(ExecutionContract::NATIVE),owner:owner.clone()});
    let view=native_graph_client(original.clone()).unwrap();
    assert!(!Arc::ptr_eq(&original,&view));
    let request=||GraphRequest {request:crate::protocol::RequestKey::new("shared-owner","call").unwrap(),inputs:Default::default(),metadata:Default::default(),cancel_pre_call:false,timeout:None,cancellation:Default::default()};
    crate::support::task::block_on(view.call(request(),Arc::new(Consumer))).unwrap();
    crate::support::task::block_on(original.call(request(),Arc::new(Consumer))).unwrap();
    assert_eq!(owner.load(Ordering::SeqCst),2);
}
