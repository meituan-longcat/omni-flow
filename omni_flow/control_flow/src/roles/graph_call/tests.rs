use super::*;
use crate::execution::{EngineOptions, ForwardRegistry};
use crate::execution::invocation::ForwardInvocation;
use crate::graph::{compile_graph, Dependency, Node, StructuredGraph};
use crate::roles::cancel_coordinator::{CancelDriver, CancelFuture, CancelRemote, CancelEndpoint};
use crate::roles::cancellation::{HookResult, HookOutcome, InterfaceCancelContext};
use crate::roles::resources::ResourceRelease;
use crate::runtime::models::ActivationPayload;
use crate::support::promise::{promise, Promise};
use serde_json::{json, Value};
use std::sync::{mpsc, atomic::{AtomicUsize, Ordering}};
use std::time::{Duration, Instant};
use std::task::{Context, Poll, Wake, Waker};

fn wait<F:Future>(future:F)->F::Output {
    struct Notify(std::thread::Thread);
    impl Wake for Notify {fn wake(self:Arc<Self>){self.0.unpark();}}
    let waker=Waker::from(Arc::new(Notify(std::thread::current())));
    let mut context=Context::from_waker(&waker);let mut future=std::pin::pin!(future);
    let deadline=Instant::now()+Duration::from_secs(4);
    loop {
        if let Poll::Ready(value)=future.as_mut().poll(&mut context){return value;}
        let remaining=deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(),"native graph owner timed out");
        std::thread::park_timeout(remaining);
    }
}
fn fields(v:Value)->Fields {v.as_object().unwrap().clone()}
fn request(gc:&str)->RequestKey {RequestKey::new("session",gc).unwrap()}
#[test]
fn registered_hook_between_activations_precedes_physical_fence_even_on_failure() {
    struct ResidentHook(Arc<AtomicUsize>,bool);
    impl crate::extensions::Cancel for ResidentHook {
        fn cancel(&self,context:InterfaceCancelContext,_:crate::execution::invocation::CancellationToken)->OriginFuture<()> {
            assert!(context.activation_ids.is_empty());
            assert_eq!(self.0.fetch_add(1,Ordering::SeqCst),0);
            let fail=self.1;
            Box::pin(async move {if fail {Err(Error::Runtime("resident cleanup failed".into()))} else {Ok(())}})
        }
    }
    for fail in [false,true] {
        let request=request(if fail {"failed"} else {"clean"});
        let active=ActiveCancelInterfaces::new("worker",None);
        let member=crate::roles::hooks::CancelInterfaceMember {
            node_key:"worker.interface.run".into(),activation_id:"previous".into(),dp_idx:None,
        };
        let admission=active.enter(&request,"run",true,member,false).unwrap();
        active.leave(&request,"run",admission.token);
        assert!(!active.contains(&request,"run"));
        let mut local=LocalGraphControl::new(RoleAdmission::new(2,0,false),active,
            RoleLeaseBoundary::new().unwrap(),None);
        let order=Arc::new(AtomicUsize::new(0));let fenced=order.clone();
        local.fence_adapter=Some(Arc::new(move |_,_| {
            assert_eq!(fenced.fetch_add(1,Ordering::SeqCst),1,"physical abort ran before resident hook");
            Box::pin(async {Ok(())})
        }));
        let binding=crate::extensions::CancelBinding::new(Arc::new(ResidentHook(order.clone(),fail)));
        let context=InterfaceCancelContext {request,cancel_id:"cancel".into(),reason:"stop".into(),
            role:"worker".into(),interface_name:"run".into(),release_session:false,
            node_keys:vec![],activation_ids:vec![],dp_indices:vec![]};
        let result=wait(local.invoke_cancel_hook(&binding,&context,Duration::from_secs(1))).unwrap();
        assert_eq!(result.outcome,if fail {HookOutcome::Failed} else {HookOutcome::Succeeded});
        assert_eq!(order.load(Ordering::SeqCst),2);
    }
}
#[test]
fn joining_cancel_hook_signals_forward_before_cleanup_but_holds_resources() {
    struct JoiningHook(Arc<crate::execution::GraphCallContext>);
    impl crate::extensions::Cancel for JoiningHook {
        fn cancel_forward_before_cleanup(&self)->bool {true}
        fn cancel(&self,_:InterfaceCancelContext,_:crate::execution::invocation::CancellationToken)->OriginFuture<()> {
            let context=self.0.clone();
            Box::pin(async move {
                context.cancellation_token().when_cancelled().await;
                assert!(!context.wait_drained().is_ready(),"resources retired before native cleanup");
                Ok(())
            })
        }
    }
    let plan=plan();let key=request("joining-hook");
    let handle=wait(plan.start(key.clone(),CancellationToken::default(),Arc::new(Binding::default()),false)).unwrap();
    let context=plan.engine.context_for_request(&key).unwrap();
    let binding=crate::extensions::CancelBinding::new(Arc::new(JoiningHook(context.clone())));
    let invocation=InterfaceCancelContext {request:key,cancel_id:"close".into(),reason:"disconnect".into(),
        role:"worker".into(),interface_name:"echo".into(),release_session:true,
        node_keys:vec![],activation_ids:vec![],dp_indices:vec![]};
    let result=wait(plan.local.invoke_cancel_hook(&binding,&invocation,Duration::from_secs(1))).unwrap();
    assert_eq!(result.outcome,HookOutcome::Succeeded);
    context.close_result_consumer();wait(context.wait_drained()).unwrap().unwrap();
    drop(handle);close(plan);
}
struct Release;
impl ResourceRelease for Release {
    fn begin_release(&self,_:&RequestKey,_:u64,_:crate::roles::resources::ReleasePhase)->Result<crate::roles::resources::ResourceReleaseFuture>{Ok(Box::pin(async {Ok(())}))}
}
struct Driver(LocalGraphControl);
impl CancelDriver for Driver {
    fn local_requests(&self,s:&str,g:Option<&str>)->Result<Vec<RequestKey>>{Ok(self.0.requests(s,g))}
    fn local_hook(&self,_:InterfaceCancelContext)->CancelFuture<HookResult>{Box::pin(async {Ok(HookResult {outcome:HookOutcome::NotConfigured,detail:String::new()})})}
    fn cancel_local(&self,spec:CancelSpec)->CancelFuture<()>{let local=self.0.clone();Box::pin(async move {local.cancel(spec).await})}
}
struct Remote;
impl CancelRemote for Remote {
    fn call<'a>(&'a self,_:&'a CancelEndpoint,_:&'a CancelSpec,_:Option<&'a crate::roles::cancellation::EndpointDrainTicket>)->crate::roles::cancel_coordinator::CancelIo<'a,Value>{panic!("unexpected remote request")}
}
fn plan()->GraphStartPlan {plan_with_failure(false)}
fn plan_with_failure(fail:bool)->GraphStartPlan {plan_with_initialization(fail,false)}
fn plan_with_initialization(fail:bool,native:bool)->GraphStartPlan {
    plan_with_forward_error(fail.then(||Error::Runtime("original model failure".into())),native)
}
fn plan_with_forward_error(failure:Option<Error>,native:bool)->GraphStartPlan {
    plan_with_forward_observer(failure,native,None)
}
fn plan_with_forward_observer(failure:Option<Error>,native:bool,forwards:Option<Arc<AtomicUsize>>)->GraphStartPlan {
    let mut graph=StructuredGraph::default();
    let mut root=Node::graph_call("entry","run",vec![vec![Dependency::external("input")]]);
    root.wait_outputs_or=vec![vec![Dependency::new("worker.interface.echo","answer","answer")]];
    graph.add_graph_call(root);
    graph.add_interface(Node::interface("worker","echo",vec![vec![Dependency::new("entry.graph_call.run","input","input")]]));
    let registry=ForwardRegistry::new();
    registry.register("worker.interface.echo",Arc::new(move |input:ActivationPayload,_:&ForwardInvocation,emit:&mut(dyn FnMut(Fields)->Result<()>+Send)|{
        if let Some(forwards)=&forwards {forwards.fetch_add(1,Ordering::SeqCst);}
        if let Some(error)=&failure {return Err(error.clone());}
        emit(fields(json!({"answer":input.flat()["input"]})))
    })).unwrap();
    let engine=ControlFlowEngine::new(Arc::new(compile_graph(&graph).unwrap()),registry,EngineOptions::default(),None).unwrap();
    let admission=RoleAdmission::new(1,8,true);admission.open().unwrap();
    let owner=admission.clone();
    let initializer: crate::execution::engine::ContextInitializer=Arc::new(move |context| {
        let grant=owner.try_admit(&context.request,"graph")?;
        owner.commit_context(&context.request,grant.generation)?;
        let owner=owner.clone();let request=context.request.clone();
        context.register_finalizer(Box::new(move ||{owner.release(&request,grant.generation);Ok(())}))?;
        context.claim_initialization_cleanup();
        Ok(())
    });
    if native {engine.add_native_context_initializer(initializer).unwrap();}
    else {engine.add_context_initializer(initializer).unwrap();}
    let local=LocalGraphControl::new(admission,ActiveCancelInterfaces::new("entry",None),RoleLeaseBoundary::new().unwrap(),None);
    local.add_engine(engine.clone()).unwrap();
    let cancellation=CancelCoordinator::new("entry".into(),"local".into(),0,None,Arc::new(Driver(local.clone())),Arc::new(Remote)).unwrap();
    GraphStartPlan {serialization:None,graph_id:"graph".into(),graph_call:"run".into(),engine,local,
        resources:RequestResourceCoordinator::new(Arc::new(Release)).unwrap(),cancellation,probe:None}
}
#[derive(Default)]
struct Binding {
    calls:Arc<Mutex<Vec<&'static str>>>,fail:Option<&'static str>,rollback_failure:bool,
    remove_failure:bool,cleanup:Option<mpsc::Sender<Result<()>>>,
    entered:Option<mpsc::Sender<()>>,release:Mutex<Option<Promise<()>>>,
}
impl OriginBinding for Binding {
    fn cleanup_observed(&self,receipt:Result<()>) {if let Some(observer)=&self.cleanup {let _=observer.send(receipt);}}
    fn verify(&self)->OriginFuture<()> {let calls=self.calls.clone();Box::pin(async move {calls.lock().unwrap().push("verify");Ok(())})}
    fn register(&self,_:RequestKey,remove:bool)->OriginFuture<()> {
        let calls=self.calls.clone();let fail=(self.fail==Some("register")&&!remove)||(remove&&self.remove_failure);
        Box::pin(async move {calls.lock().unwrap().push(if remove{"remove"}else{"register"});
            if fail{Err(Error::Runtime("register failed".into()))}else{Ok(())}})
    }
    fn prepare(&self,_:RequestKey,_:CancellationToken)->OriginFuture<(Vec<Fields>,Fields)> {
        let calls=self.calls.clone();let fail=self.fail==Some("prepare");let entered=self.entered.clone();
        let release=self.release.lock().unwrap().take();
        Box::pin(async move {calls.lock().unwrap().push("prepare");if let Some(entered)=entered{entered.send(()).unwrap();}
            if let Some(release)=release{release.await;}
            if fail{Err(Error::Runtime("prepare failed".into()))}else{Ok((vec![fields(json!({"input":7}))],Fields::new()))}})
    }
    fn rollback(&self,_:RequestKey)->OriginFuture<()> {
        let calls=self.calls.clone();let fail=self.rollback_failure;
        Box::pin(async move {calls.lock().unwrap().push("rollback");if fail{Err(Error::Runtime("rollback failed".into()))}else{Ok(())}})
    }
}
fn close(plan:GraphStartPlan){wait(plan.engine.close()).unwrap();plan.cancellation.stop().unwrap();}
#[test]
fn bound_owner_and_pending_successor_share_exact_control_ledger_without_early_forward_cancel() {
    struct OwnerBinding {inner:Binding,active:ActiveCancelInterfaces,request:RequestKey,id:u64}
    impl OriginBinding for OwnerBinding {
        fn verify(&self)->OriginFuture<()> {self.inner.verify()}
        fn register(&self,request:RequestKey,remove:bool)->OriginFuture<()> {self.inner.register(request,remove)}
        fn prepare(&self,request:RequestKey,cancel:CancellationToken)->OriginFuture<(Vec<Fields>,Fields)> {self.inner.prepare(request,cancel)}
        fn rollback(&self,request:RequestKey)->OriginFuture<()> {self.inner.rollback(request)}
        fn context_setup(&self)->Option<crate::execution::engine::ContextInitialization> {
            let active=self.active.clone();let request=self.request.clone();let id=self.id;
            Some(crate::execution::engine::ContextInitialization::Native(Arc::new(move |context|
                active.bind_control_context(&request,id,context.clone()))))
        }
    }
    let plan=plan();let request=request("bound-and-pending");let active=plan.local.active.clone();
    let (old,old_start)=active.begin_control(&request).unwrap();
    let generation=active.bind_control_generation(&request,old,"boot").unwrap();
    let binding=Arc::new(OwnerBinding{inner:Binding::default(),active:active.clone(),request:request.clone(),id:old});
    let handle=wait(plan.start(request.clone(),old_start.clone(),binding,false)).unwrap();
    active.finish_control_start(&request,old).unwrap();
    assert!(!handle.context.wait_drained().is_ready(),"original result consumer still owns physical cleanup");
    let (pending,pending_start)=active.begin_control(&request).unwrap();
    assert!(active.begin_control(&request).is_err(),"a second startup pending must remain rejected");
    assert!(active.finish_control_start(&request,pending).is_err(),"pending reservation is not an installed context");
    let replacement=active.bind_control_generation(&request,pending,"boot").unwrap();
    assert_ne!(generation,replacement);assert_eq!(active.control_count(),2);
    let waits=active.wait_controls(request.session_id(),Some(request.gc_id()));
    active.mark_cancelled(&request);
    assert!(pending_start.is_cancelled());
    assert!(!old_start.is_cancelled(),"admission-only mark signalled a bound startup token");
    assert!(!handle.context.cancellation_token().is_cancelled(),"admission-only mark bypassed actual business cancel policy");
    assert!(waits.iter().all(|wait|!wait.is_ready()));
    handle.context.close_result_consumer();wait(handle.wait());wait(handle.drain()).unwrap();
    active.complete_control(&request,old);
    assert_eq!(waits.iter().filter(|wait|wait.is_ready()).count(),1);
    assert!(active.owner_token(&request,&generation).is_none());
    assert!(active.owner_token(&request,&replacement).is_some());
    active.complete_control(&request,old);assert_eq!(active.control_count(),1);
    active.complete_control(&request,pending);
    assert!(waits.iter().all(|wait|wait.is_ready()));assert_eq!(active.control_count(),0);
    close(plan);
}
#[test]
fn original_mm_scope_binds_only_exact_live_control_and_provider() {
    use omni_flow_data_flow_v2::sdk::bridge::{ClientBridge,ClientCapabilities};
    use omni_native_runtime::service_abi::{ExportedService,NativeService,Service,ServiceFuture};
    struct Provider;
    impl Service for Provider {
        fn call(&self,bytes:Vec<u8>)->ServiceFuture {
            let request:Value=serde_json::from_slice(&bytes).unwrap();
            let data=if request["action"]=="capabilities" {serde_json::to_value(ClientCapabilities::named_generations()).unwrap()} else {json!(17)};
            Box::pin(async move {serde_json::to_vec(&omni_flow_data_flow_v2::protocol::Response::ok(data)).unwrap()})
        }
    }
    let provider=|| {
        let exported=ExportedService::new(Arc::new(Provider));
        ClientBridge::new(unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap())
    };
    let active=ActiveCancelInterfaces::new("entry",None);let request=request("scope");
    let (old,_)=active.begin_control(&request).unwrap();
    let binding=wait(provider().request_binding()).unwrap();
    let scope=wait(binding.begin(request.gc_id(),Some(request.session_id()))).unwrap();
    assert!(active.bind_control_scope(&request,old+1,scope.clone()).is_err());
    let wrong=wait(binding.begin("different",Some(request.session_id()))).unwrap();
    assert!(active.bind_control_scope(&request,old,wrong).is_err());
    active.bind_control_scope(&request,old,scope.clone()).unwrap();
    active.bind_control_scope(&request,old,scope.clone()).unwrap();
    assert!(active.control_scope(&request,old).unwrap().same_owner(&scope));
    let foreign=wait(wait(provider().request_binding()).unwrap().begin(request.gc_id(),Some(request.session_id()))).unwrap();
    assert!(active.bind_control_scope(&request,old,foreign).is_err(),"same numeric receipt from another provider is not the original owner");
    active.complete_control(&request,old);
    let (next,_)=active.begin_control(&request).unwrap();assert_ne!(old,next);
    assert!(active.bind_control_scope(&request,old,scope).is_err(),"late scope cannot bind successor");
    assert!(active.control_scope(&request,next).is_none());active.complete_control(&request,next);
}
#[test]
fn control_removal_is_not_physical_completion_and_observers_keep_original_receipt() {
    use omni_native_runtime::io::receipt::Receipt;
    let active=ActiveCancelInterfaces::new("entry",None);let key=request("physical");
    let (id,_)=active.begin_control(&key).unwrap();let (producer,pending)=promise();
    active.bind_control_physical(&key,id,Receipt::new(pending)).unwrap();
    let original=active.control_physical(&key,id).unwrap();
    let mut abandoned=Box::pin(original.observe(true));assert!(abandoned.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());drop(abandoned);
    active.complete_control(&key,id);assert_eq!(active.control_count(),0);
    assert!(wait(original.observe(false)).unwrap().is_none(),"control count zero cannot synthesize a drain result");
    let (next,_)=active.begin_control(&key).unwrap();let (next_producer,next_pending)=promise();
    active.bind_control_physical(&key,next,Receipt::new(next_pending)).unwrap();
    assert!(active.control_physical(&key,id).is_none());
    producer.resolve(Err(Error::Runtime("original physical failure".into())));
    for _ in 0..3 {assert!(wait(original.observe(true)).unwrap().unwrap().is_err());}
    let successor=active.control_physical(&key,next).unwrap();
    assert!(wait(successor.observe(false)).unwrap().is_none(),"old completion cannot settle successor");
    drop(next_producer);assert!(wait(successor.observe(true)).is_err(),"producer stopped is unknown, not drained");
    active.complete_control(&key,next);
}
#[test]
fn failed_prepare_observes_rollback_and_unregister_separately_from_original_error() {
    for (rollback_failure,remove_failure) in [(false,false),(true,false),(false,true)] {
        let plan=plan();let (sent,observed)=mpsc::channel();
        let binding=Arc::new(Binding{fail:Some("prepare"),rollback_failure,remove_failure,cleanup:Some(sent),..Default::default()});
        let calls=binding.calls.clone();
        let error=wait(plan.start(request("failed-prepare-physical"),CancellationToken::default(),binding,false)).err().unwrap();
        assert!(error.to_string().contains("prepare failed"),"cleanup replaced original error: {error}");
        let cleanup=observed.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(cleanup.is_err(),rollback_failure||remove_failure);
        assert_eq!(&*calls.lock().unwrap(),&["verify","register","prepare","rollback","remove"]);
        close(plan);
    }
}
#[test]
fn precancel_has_no_registration_or_preparation_side_effects() {
    let plan=plan();let binding=Arc::new(Binding::default());let token=CancellationToken::default();token.cancel();
    assert!(wait(plan.start(request("before"),token,binding.clone(),false)).is_err());
    assert!(binding.calls.lock().unwrap().is_empty());close(plan);
}
#[test]
fn startup_failure_joins_rollback_and_removes_attempted_registration() {
    for phase in ["register","prepare"] {
        let plan=plan();let binding=Arc::new(Binding {fail:Some(phase),..Default::default()});
        assert!(wait(plan.start(request(phase),CancellationToken::default(),binding.clone(),false)).is_err());
        let calls=binding.calls.lock().unwrap().clone();
        assert_eq!(&calls[calls.len()-2..],&["rollback","remove"]);
        assert!(plan.local.admission.request_keys("session",None).is_empty());close(plan);
    }
}
#[test]
fn rollback_failure_is_reported_and_quarantines_reserved_request() {
    let plan=plan();let binding=Arc::new(Binding {fail:Some("prepare"),rollback_failure:true,..Default::default()});
    let error=match wait(plan.start(request("bad"),CancellationToken::default(),binding,false)){Err(e)=>e,Ok(_)=>panic!("startup succeeded")};
    assert!(error.to_string().contains("prepare failed")&&error.to_string().contains("rollback failed"));
    assert!(plan.resources.quarantine_reason(&request("bad")).is_some());
    plan.cancellation.stop().unwrap();
}
#[test]
fn cancellation_joins_owned_preparation_before_releasing_admission() {
    let mut plan=plan();let token=CancellationToken::default();let (entered,started)=mpsc::channel();let (release,gate)=promise();
    let (fenced,fence)=mpsc::channel();
    plan.local.fence_adapter=Some(Arc::new(move |_,_| {fenced.send(()).unwrap();Box::pin(async {Ok(())})}));
    let binding=Arc::new(Binding {entered:Some(entered),release:Mutex::new(Some(gate)),..Default::default()});
    let owner=plan.clone();let cancel=token.clone();let (done,result)=mpsc::channel();
    std::thread::spawn(move ||{done.send(wait(owner.start(request("pending"),cancel,binding,false)).is_err()).unwrap();});
    started.recv_timeout(Duration::from_secs(2)).unwrap();token.cancel();
    fence.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(plan.engine.context_for_request(&request("pending")).is_none());
    assert!(result.recv_timeout(Duration::from_millis(20)).is_err());
    assert!(!plan.local.admission.request_keys("session",None).is_empty());
    release.resolve(());assert!(result.recv_timeout(Duration::from_secs(2)).unwrap());
    assert!(plan.local.admission.request_keys("session",None).is_empty());close(plan);
}
#[test]
fn origin_joins_native_context_initialization_on_cancel_and_failure() {
    for cancelled in [false,true] {
        let forwards=Arc::new(AtomicUsize::new(0));
        let plan=plan_with_forward_observer(None,true,Some(forwards.clone()));
        let (entered,started)=mpsc::channel();let (release,pending)=promise();
        let pending=Arc::new(Mutex::new(Some(pending)));
        let exited=Arc::new(AtomicUsize::new(0));let observed_exit=exited.clone();
        plan.engine.set_async_context_initializer(Arc::new(move |_| {
            let pending=pending.lock().unwrap().take().unwrap();
            let entered=entered.clone();let exited=observed_exit.clone();
            Box::pin(async move {
                entered.send(()).unwrap();pending.await;
                exited.store(1,Ordering::SeqCst);
                if cancelled {Ok(())}else{Err(Error::Runtime("native initializer failed".into()))}
            })
        })).unwrap();
        let binding=Arc::new(Binding::default());let calls=binding.calls.clone();
        let token=CancellationToken::default();let cancel=token.clone();
        let owner=plan.clone();let (done,result)=mpsc::channel();
        let thread=std::thread::spawn(move || {
            done.send(wait(owner.start(request("native-init"),token,binding,false))
                .err().expect("failed/cancelled initialization returned a handle")).unwrap();
        });
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        if cancelled {cancel.cancel();}
        assert!(result.recv_timeout(Duration::from_millis(20)).is_err());
        assert_eq!(exited.load(Ordering::SeqCst),0);
        assert!(!plan.local.admission.request_keys("session",None).is_empty());
        release.resolve(());
        let error=result.recv_timeout(Duration::from_secs(2)).unwrap();
        if !cancelled {assert!(error.to_string().contains("native initializer failed"),"{error}");}
        thread.join().unwrap();
        assert_eq!(exited.load(Ordering::SeqCst),1);
        assert_eq!(forwards.load(Ordering::SeqCst),0);
        assert!(plan.local.admission.request_keys("session",None).is_empty());
        assert!(plan.engine.context_for_request(&request("native-init")).is_none());
        // The engine owns cleanup after its initializer claims it. Do not
        // re-enter the pre-engine rollback path or lose registry retirement.
        assert_eq!(&*calls.lock().unwrap(),&["verify","register","prepare","remove"]);
        close(plan);
    }
}

struct Consumer {
    mode:&'static str, calls:Arc<AtomicUsize>,notifications:Arc<AtomicUsize>,
    entered:Option<mpsc::Sender<()>>,release:Mutex<Option<Promise<()>>>,
}
impl ResultBinding for Consumer {
    fn result(&self,envelope:crate::protocol::ResultEnvelope,token:CancellationToken)->OriginFuture<bool> {
        let mode=self.mode;let calls=self.calls.clone();let entered=self.entered.clone();
        let release=if envelope.kind==crate::protocol::ResultKind::Wait {self.release.lock().unwrap().take()} else {None};
        Box::pin(async move {
            calls.fetch_add(1,Ordering::Relaxed);
            if envelope.kind!=crate::protocol::ResultKind::Wait{return Ok(true);}
            assert_eq!(envelope.data["answer"],json!(7));
            match mode {
                "panic"=>panic!("result consumer panic"),
                "false"=>Ok(false),"error"=>Err(Error::Runtime("callback failed".into())),
                "wait"=>{if let Some(entered)=entered{entered.send(()).unwrap();}token.when_cancelled().await;if let Some(release)=release{release.await;}Ok(true)},
                _=>Ok(true),
            }
        })
    }
    fn cancelled(&self)->OriginFuture<()> {let notices=self.notifications.clone();Box::pin(async move {notices.fetch_add(1,Ordering::Relaxed);Ok(())})}
}
#[test]
fn typed_cancel_notifies_consumer_only_after_original_drain() {
    let plan=plan_with_forward_error(Some(cancelled_error()),false);
    let token=CancellationToken::default();
    let handle=wait(plan.start(request("typed-consumer"),token.clone(),Arc::new(Binding::default()),false)).unwrap();
    let consumer=Arc::new(Consumer {mode:"normal",calls:Arc::new(AtomicUsize::new(0)),
        notifications:Arc::new(AtomicUsize::new(0)),entered:None,release:Mutex::new(None)});
    wait(consume_graph(handle,token,consumer.clone(),None)).unwrap();
    assert_eq!(consumer.calls.load(Ordering::Relaxed),0,"typed cancellation reached business failure callback");
    assert_eq!(consumer.notifications.load(Ordering::Relaxed),1);
    assert!(plan.local.admission.request_keys("session",None).is_empty());
    close(plan);
}

#[test]
fn consumer_success_false_and_failure_have_one_physical_terminal_owner() {
    for mode in ["success","false","error","panic"] {
        let plan=plan();let token=CancellationToken::default();
        let handle=wait(plan.start(request(mode),token.clone(),Arc::new(Binding::default()),false)).unwrap();
        let consumer=Arc::new(Consumer {mode,calls:Arc::new(AtomicUsize::new(0)),notifications:Arc::new(AtomicUsize::new(0)),entered:None,release:Mutex::new(None)});
        let result=wait(consume_graph(handle,token,consumer.clone(),None));
        assert_eq!(result.is_err(),matches!(mode,"error"|"panic"));
        assert_eq!(consumer.notifications.load(Ordering::Relaxed),usize::from(mode=="false"));
        assert!(plan.local.admission.request_keys("session",None).is_empty());close(plan);
    }
}
#[test]
fn timeout_waits_for_callback_physical_exit_before_notifying() {
    let plan=plan();let token=CancellationToken::default();
    let handle=wait(plan.start(request("timeout"),token.clone(),Arc::new(Binding::default()),false)).unwrap();
    // Exercise timeout during the callback, not a scheduling race before the
    // graph has produced its first result under concurrent test load.
    assert_eq!(wait(handle.next_result(0)).unwrap().unwrap().kind, crate::protocol::ResultKind::Wait);
    let (entered,started)=mpsc::channel();let (release,gate)=promise();
    let consumer=Arc::new(Consumer {mode:"wait",calls:Arc::new(AtomicUsize::new(0)),notifications:Arc::new(AtomicUsize::new(0)),entered:Some(entered),release:Mutex::new(Some(gate))});
    let binding=consumer.clone();let (done,result)=mpsc::channel();
    std::thread::spawn(move ||{done.send(wait(consume_graph(handle,token,binding,Some(Duration::from_millis(20))))).unwrap();});
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(result.recv_timeout(Duration::from_millis(50)).is_err());
    assert_eq!(consumer.notifications.load(Ordering::Relaxed),0);
    release.resolve(());result.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
    assert_eq!(consumer.notifications.load(Ordering::Relaxed),1);close(plan);
}

#[test]
fn distributed_cancel_interrupts_callback_but_joins_its_physical_exit() {
    let plan=plan();let token=CancellationToken::default();
    let handle=wait(plan.start(request("distributed"),token.clone(),Arc::new(Binding::default()),false)).unwrap();
    let context=handle.context.clone();
    let (entered,started)=mpsc::channel();let (release,gate)=promise();
    let consumer=Arc::new(Consumer {mode:"wait",calls:Arc::new(AtomicUsize::new(0)),notifications:Arc::new(AtomicUsize::new(0)),entered:Some(entered),release:Mutex::new(Some(gate))});
    let (done,result)=mpsc::channel();
    std::thread::spawn(move ||{done.send(wait(consume_graph(handle,token,consumer,None))).unwrap();});
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    context.cancel("distributed cancellation");
    assert!(result.recv_timeout(Duration::from_millis(20)).is_err());
    release.resolve(());
    result.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
    assert!(plan.local.admission.request_keys("session",None).is_empty());close(plan);
}

#[test]
fn failed_engine_initialization_joins_removed_context_without_a_second_rollback() {
    let plan=plan();
    let (release,gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));
    let (entered,started)=mpsc::channel();
    plan.engine.add_context_initializer(Arc::new(move |context| {
        let gate=gate.lock().unwrap().take().unwrap();let entered=entered.clone();
        context.register_async_finalizer(Box::new(move ||Box::pin(async move {
            entered.send(()).unwrap();gate.await;Ok(())
        })))?;
        Err(Error::Runtime("initializer failed after cleanup transfer".into()))
    })).unwrap();
    let binding=Arc::new(Binding::default());let calls=binding.calls.clone();
    let owner=plan.clone();let (done,result)=mpsc::channel();
    std::thread::spawn(move ||{
        done.send(wait(owner.start(request("initializer"),CancellationToken::default(),binding,false)).is_err()).unwrap();
    });
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(plan.engine.context_for_request(&request("initializer")).is_none());
    assert!(result.recv_timeout(Duration::from_millis(20)).is_err());
    assert!(!calls.lock().unwrap().contains(&"rollback"));
    release.resolve(());
    assert!(result.recv_timeout(Duration::from_secs(2)).unwrap());
    assert_eq!(&*calls.lock().unwrap(),&["verify","register","prepare","remove"]);
    assert!(plan.local.admission.request_keys("session",None).is_empty());close(plan);
}


#[test]
fn graph_failure_does_not_cancel_its_error_notification() {
    struct FailureConsumer(Arc<AtomicUsize>);
    impl ResultBinding for FailureConsumer {
        fn result(&self,envelope:crate::protocol::ResultEnvelope,token:CancellationToken)->OriginFuture<bool> {
            let seen=self.0.clone();
            Box::pin(async move {
                if envelope.kind==crate::protocol::ResultKind::Error {
                    assert!(!token.is_cancelled(), "graph cancellation suppressed its own error");
                    assert!(format!("{:?}",envelope.error).contains("original model failure"));
                    seen.fetch_add(1,Ordering::Relaxed);
                }
                Ok(true)
            })
        }
        fn cancelled(&self)->OriginFuture<()> {Box::pin(async {Ok(())})}
    }
    let plan=plan_with_failure(true);
    let token=CancellationToken::default();
    let handle=wait(plan.start(request("model-failure"),token.clone(),Arc::new(Binding::default()),false)).unwrap();
    let errors=Arc::new(AtomicUsize::new(0));
    let _=wait(consume_graph(handle,token,Arc::new(FailureConsumer(errors.clone())),None));
    assert_eq!(errors.load(Ordering::Relaxed),1);
    close(plan);
}

#[test]
fn cancellation_marks_graph_before_entering_resource_fence() {
    let mut plan=plan();
    let (release,gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));
    let (entered,started)=mpsc::channel();
    plan.engine.set_async_context_initializer(Arc::new(move |context| {
        let gate=gate.lock().unwrap().take().unwrap();let entered=entered.clone();
        Box::pin(async move {entered.send(context).unwrap();gate.await;Ok(())})
    })).unwrap();
    let owner=plan.clone();
    let thread=std::thread::spawn(move ||wait(owner.start(
        request("cancel-order"),CancellationToken::default(),Arc::new(Binding::default()),false)));
    let context=started.recv_timeout(Duration::from_secs(2)).unwrap();
    let observed=Arc::new(AtomicUsize::new(0));let recorded=observed.clone();
    plan.local.fence_adapter=Some(Arc::new(move |_,_| {
        let cancelled=context.cancellation_token().is_cancelled();let recorded=recorded.clone();
        Box::pin(async move {recorded.store(if cancelled {2}else{1},Ordering::SeqCst);Ok(())})
    }));
    wait(plan.local.fence(&request("cancel-order"),"explicit interruption")).unwrap();
    release.resolve(());
    let _=thread.join().unwrap();
    close(plan);
    assert_eq!(observed.load(Ordering::SeqCst),2,
        "resource cancellation must not race ahead of graph cancellation state");
}

#[test]
fn cancellation_fence_can_wait_for_initializer_physical_progress() {
    let mut plan=plan();
    let (release, gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));
    let (completed, completion)=promise();let completed=Arc::new(Mutex::new(Some(completed)));
    let completion=Arc::new(Mutex::new(Some(completion)));
    let (entered,started)=mpsc::channel();
    plan.engine.set_async_context_initializer(Arc::new(move |_| {
        let gate=gate.lock().unwrap().take().unwrap();
        let completed=completed.lock().unwrap().take().unwrap();let entered=entered.clone();
        Box::pin(async move {entered.send(()).unwrap();gate.await;completed.resolve(());Ok(())})
    })).unwrap();
    let (fence_entered,fence_started)=mpsc::channel();
    plan.local.fence_adapter=Some(Arc::new(move |_,_| {
        let completion=completion.lock().unwrap().take().unwrap();let entered=fence_entered.clone();
        Box::pin(async move {entered.send(()).unwrap();completion.await;Ok(())})
    }));
    let (control_id, cancel)=plan.local.active.begin_control(&request("fenced-init")).unwrap();
    let owner=plan.clone();let (done,result)=mpsc::channel();
    let thread=std::thread::spawn(move || {
        done.send(wait(owner.start(request("fenced-init"),cancel,Arc::new(Binding::default()),false)).is_err()).unwrap();
    });
    started.recv_timeout(Duration::from_secs(2)).unwrap();plan.local.active.mark_cancelled_reason(&request("fenced-init"),"test cancellation");
    fence_started.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(result.recv_timeout(Duration::from_millis(20)).is_err());
    release.resolve(());
    assert!(result.recv_timeout(Duration::from_secs(2)).unwrap());
    thread.join().unwrap();
    plan.local.active.complete_control(&request("fenced-init"),control_id);
    assert!(plan.local.admission.request_keys("session",None).is_empty());
    close(plan);
}

#[test]
fn cancelling_start_queued_before_admission_never_fences_predecessor_mm() {
    let mut plan=plan();
    let serial=Arc::new(crate::roles::session_serial::SessionSerial::default());
    let predecessor=wait(serial.acquire("session",&CancellationToken::default())).unwrap();
    plan.serialization=Some(serial);
    let fences=Arc::new(AtomicUsize::new(0));let observed=fences.clone();
    plan.local.fence_adapter=Some(Arc::new(move |_,_| {
        observed.fetch_add(1,Ordering::SeqCst);Box::pin(async {Ok(())})
    }));
    // Also retain a predecessor's pending admission under this external key.
    // The queued ticket's token callback must not cancel that record either.
    let running=plan.local.admission.try_admit(&request("running"),"graph").unwrap();
    let (original,original_ready)=plan.local.admission.admit_reserved(request("queued"),"graph".into());
    let original=original.unwrap();assert!(!original_ready.is_ready());
    let binding=Arc::new(Binding::default());let cancel=CancellationToken::default();
    let mut pending=Box::pin(plan.start(request("queued"),cancel.clone(),binding.clone(),false));
    assert!(pending.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
    assert_eq!(*binding.calls.lock().unwrap(),vec!["verify"]);
    cancel.cancel();
    assert!(wait(pending).is_err());
    assert_eq!(fences.load(Ordering::SeqCst),0,"unadmitted ticket fenced a predecessor");
    assert!(!original_ready.is_ready(),"queued ticket cancelled its predecessor admission");
    assert_eq!(plan.local.admission.request_keys("session",None).len(),2);
    assert_eq!(*binding.calls.lock().unwrap(),vec!["verify"]);
    plan.local.admission.abort_uncommitted_owned(&request("queued"),Some(original.generation));
    assert!(wait(original_ready).unwrap().is_err());
    plan.local.admission.release(&running.request,running.generation);
    drop(predecessor);close(plan);
}

#[test]
fn native_initialization_and_mixed_extensions_preserve_order_and_worker_contract() {
    for mixed in [false, true] {
        let plan=plan_with_initialization(false,true);
        let caller=std::thread::current().id();
        let calls=Arc::new(Mutex::new(Vec::new()));
        for (label,worker) in [("native-first",false),("extension-one",mixed),("extension-two",mixed),("native-last",false)] {
            let calls=calls.clone();
            let callback: crate::execution::engine::ContextInitializer=Arc::new(move |_| {
                calls.lock().unwrap().push((label,std::thread::current().id()));Ok(())
            });
            if worker {plan.engine.add_context_initializer(callback).unwrap();}
            else {plan.engine.add_native_context_initializer(callback).unwrap();}
        }
        let observed=calls.clone();
        plan.engine.set_async_context_initializer(Arc::new(move |_| {
            observed.lock().unwrap().push(("async",std::thread::current().id()));
            Box::pin(async {Ok(())})
        })).unwrap();
        let handle=wait(plan.start(request("dispatch"),CancellationToken::default(),Arc::new(Binding::default()),false)).unwrap();
        let records=calls.lock().unwrap().clone();
        assert_eq!(records.iter().map(|v|v.0).collect::<Vec<_>>(),vec!["native-first","extension-one","extension-two","native-last","async"]);
        assert_eq!(records[4].1,caller);
        for record in &records[..4] {
            assert_eq!(record.1,records[0].1,"one ordered chain must retain one thread");
            assert_eq!(record.1==caller,!mixed,"only explicitly native chains may run inline");
        }
        let context=plan.engine.context_for_request(&request("dispatch")).unwrap();
        context.close_result_consumer();
        wait(context.wait_drained()).unwrap().unwrap();
        drop(handle);
        assert!(plan.local.admission.request_keys("session",None).is_empty());
        close(plan);
    }
}
#[test]
fn native_initializer_failure_and_panic_skip_later_hooks_and_drain() {
    for panics in [false,true] {
        let plan=plan_with_initialization(false,true);
        plan.engine.add_native_context_initializer(Arc::new(move |_| {
            if panics {panic!("native initializer failed");}
            Err(Error::Runtime("native initializer failed".into()))
        })).unwrap();
        let later=Arc::new(AtomicUsize::new(0));let seen=later.clone();
        plan.engine.add_native_context_initializer(Arc::new(move |_| {seen.fetch_add(1,Ordering::SeqCst);Ok(())})).unwrap();
        let result=wait(plan.start(request("failed-native"),CancellationToken::default(),Arc::new(Binding::default()),false));
        assert!(result.is_err());assert_eq!(later.load(Ordering::SeqCst),0);
        assert!(plan.local.admission.request_keys("session",None).is_empty());
        close(plan);
    }
}

#[test]
fn initializer_error_survives_cleanup_cancellation_after_physical_drain() {
    for fail_release in [false,true] {
        let plan=plan();let token=CancellationToken::default();let cancel=token.clone();
        let (release,gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));
        let (entered,started)=mpsc::channel();
        plan.engine.add_context_initializer(Arc::new(move |context| {
            let gate=gate.lock().unwrap().take().unwrap();
            let cancel=cancel.clone();let entered=entered.clone();
            context.register_async_finalizer(Box::new(move ||Box::pin(async move {
                entered.send(()).unwrap();gate.await;cancel.cancel();
                if fail_release {Err(Error::Runtime("physical cleanup failed".into()))} else {Ok(())}
            })))?;
            Err(Error::Business {exception_type:"ValueError".into(),
                message:"primary resource initializer failed".into(),traceback:String::new()})
        })).unwrap();
        let (cleanup_sent,cleanup_observed)=mpsc::channel();
        let binding=Arc::new(Binding{cleanup:Some(cleanup_sent),..Default::default()});let calls=binding.calls.clone();
        let key=request("failed-init-cancelled-cleanup");let owned_key=key.clone();
        let owner=plan.clone();let (done,result)=mpsc::channel();let observer=token.clone();
        let thread=std::thread::spawn(move ||{
            let outcome=wait(owner.start(owned_key,observer,binding,false));
            done.send(outcome.err().expect("failed initialization returned a graph handle")).unwrap();
        });
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(result.recv_timeout(Duration::from_millis(20)).is_err(),
            "startup error escaped before original physical cleanup");
        assert!(cleanup_observed.try_recv().is_err(),"physical receipt escaped blocked finally");
        release.resolve(());
        let error=result.recv_timeout(Duration::from_secs(2)).unwrap();thread.join().unwrap();
        let physical=cleanup_observed.recv_timeout(Duration::from_secs(1)).unwrap();assert_eq!(physical.is_err(),fail_release);
        assert!(token.is_cancelled(),"cleanup did not exercise the late cancellation signal");
        if fail_release {
            assert!(matches!(error,Error::Runtime(_)),"cleanup failure lost aggregation: {error:?}");
            let message=error.to_string();
            assert!(message.contains("primary resource initializer failed") && message.contains("physical cleanup failed"),
                "original or physical cleanup error was lost: {message}");
        } else {
            assert!(matches!(error,Error::Business {ref exception_type,ref message,..}
                if exception_type=="ValueError" && message=="primary resource initializer failed"),
                "cleanup replaced the original typed error: {error:?}");
        }
        assert!(!error.to_string().contains("result request has no execution context"),
            "aborted initialization re-entered normal result publication");
        assert_eq!(plan.resources.quarantine_reason(&key).is_some(),fail_release);
        assert_eq!(&*calls.lock().unwrap(),&["verify","register","prepare","remove"]);
        assert!(plan.local.admission.request_keys("session",None).is_empty());close(plan);
    }
}

#[test]
fn native_local_view_freezes_engine_configuration_and_rolls_back_partial_scope_admission() {
    let first=plan();let second=plan();
    let (entered,ready)=mpsc::channel();let (release,pending)=mpsc::channel();let pending=Arc::new(Mutex::new(pending));
    second.engine.add_native_context_initializer(Arc::new(move |_| {entered.send(()).unwrap();pending.lock().unwrap().recv().unwrap();Ok(())})).unwrap();
    first.local.add_engine(second.engine.clone()).unwrap();
    let view=first.local.native_snapshot().unwrap();
    assert!(Arc::ptr_eq(&first.local.engines,&view.engines));
    first.local.add_engine(first.engine.clone()).unwrap();
    let third=plan();
    assert!(first.local.add_engine(third.engine.clone()).is_err());
    // Ordinary context on the second owner makes the whole native request scope
    // fail; the first owner's earlier acquired guard must be rolled back.
    let request=request("scope-rollback");let owner=second.engine.clone();let key=request.clone();
    let started=std::thread::spawn(move ||owner.start_graph_call(key,"run",fields(json!({"input":1})),Fields::new()));
    ready.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(view.native_scope(&request).is_err());
    let first_handle=first.engine.start_graph_call(request.clone(),"run",fields(json!({"input":1})),Fields::new()).expect("partial native scope acquisition leaked its first engine gate");
    release.send(()).unwrap();let handle=started.join().unwrap().unwrap();
    wait(handle.wait_physical()).unwrap();wait(first_handle.wait_physical()).unwrap();
    drop(view);
    first.local.add_engine(third.engine.clone()).unwrap();
    close(first);close(second);close(third);
}
