//! Result ACKs protect the original producer through physical consumer exit.
use super::*;
use crate::graph::{compiler::compile_graph, model::{Dependency,Node,StructuredGraph}};
use crate::transport::{engine_adapter::EngineTransport, network::NativeTransport, registry::HandlerRegistry, Endpoint};
use crate::roles::graph_call::{consume_graph, ResultBinding};
use crate::roles::graph_call::OriginFuture;
use crate::support::promise::{promise,Promise};
use std::{sync::mpsc, task::{Wake,Waker}, time::Duration};

struct Noop;
impl Wake for Noop {fn wake(self:Arc<Self>) {}}
fn pending<F:Future<Output=Result<T>>,T>(value:Pin<&mut F>)->bool {
    match value.poll(&mut Context::from_waker(&Waker::from(Arc::new(Noop)))) {
        Poll::Pending=>true,Poll::Ready(Ok(_))=>false,Poll::Ready(Err(error))=>panic!("unexpected result error: {error}")
    }
}
struct Fixture {engine:ControlFlowEngine, context:Arc<GraphCallContext>, handle:GraphCallHandle,
    adapter:Arc<EngineTransport>}
impl Fixture {
    fn new(retain:bool) -> Self {
        let mut graph=StructuredGraph::default();
        graph.add_graph_call(Node::graph_call("entry","run",vec![vec![Dependency::external("input")]]));
        let plan=Arc::new(compile_graph(&graph).unwrap());
        let engine=ControlFlowEngine::new(plan.clone(),ForwardRegistry::new(),EngineOptions::default(),None).unwrap();
        let setup:ContextInitializer=Arc::new(move |context| {
            if retain {context.retain_results_until_consumed()?;}
            context.acquire_activity("original-producer")?;
            // Deterministically hold the real origin before source scheduling.
            let mut state=context.state.lock().unwrap();
            state.source_scheduled=true;state.source_drained=true;state.started=true;state.inputs=None;
            state.lifecycle.close_source();
            GraphCallContext::record_work(&mut state,vec![],vec!["source".into()])?;Ok(())
        });
        let handle=engine.start_graph_call_prepared(RequestKey::new("ack","request").unwrap(),
            "entry.graph_call.run",vec![],Fields::new(),false,Some(setup)).unwrap();
        let context=handle.context.clone();
        let endpoint=Endpoint {role:"entry".into(),instance_id:"entry".into(),boot_id:"boot".into(),
            ip:"127.0.0.1".into(),port:1.into(),ipc_path:String::new(),dp_idx:None};
        let network=Arc::new(NativeTransport::new(endpoint,Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
            Arc::new(|_,_|Err(Error::Runtime("unexpected route lookup".into()))),Duration::from_secs(1)).unwrap());
        let adapter=EngineTransport::new(network,"ack-graph".into(),&plan,"entry");
        adapter.attach(&engine);adapter.register_origin(&context.request).unwrap();
        Self {engine,context,handle,adapter}
    }
    fn event(&self,kind:ResultKind)->ResultEnvelope {
        self.context.make_result_event(kind,Fields::new(),vec![],None).unwrap()
    }
    fn close(self) {
        self.context.close_result_consumer();self.context.cancel("fixture complete");
        self.context.release_activity("original-producer").unwrap();
        crate::support::task::block_on(omni_native_runtime::io::observe(
            self.context.wait_drained(),Some(Duration::from_secs(3)))).unwrap()
            .expect("fixture physical drain timed out").unwrap().unwrap();
        crate::support::task::block_on(self.engine.close()).unwrap();
    }
}
struct Consumer {entered:mpsc::Sender<()>, gate:Mutex<Option<Promise<()>>>, error:bool}
impl ResultBinding for Consumer {
    fn result(&self,envelope:ResultEnvelope,_:CancellationToken)->OriginFuture<bool> {
        let gate=if envelope.kind==ResultKind::Wait {self.gate.lock().unwrap().take()}else{None};
        let entered=self.entered.clone();let error=self.error;
        Box::pin(async move {
            if let Some(gate)=gate {entered.send(()).unwrap();gate.await;
                if error {return Err(Error::Runtime("physical consumer failure".into()));}
                return Ok(false);
            } Ok(true)
        })
    }
    fn cancelled(&self)->OriginFuture<()> {Box::pin(async{Ok(())})}
}
#[test]
fn transport_result_ack_joins_actual_consumer_success_error_and_cancel() {
    for mode in ["return_false","error","cancel"] {
        let fixture=Fixture::new(true);
        let event=fixture.event(ResultKind::Wait);let handlers=fixture.adapter.network.handlers.clone();
        let (ack_tx,ack_rx)=mpsc::channel();
        let sending=std::thread::spawn(move ||ack_tx.send(crate::support::task::block_on(
            handlers.dispatch_scoped_async(&Event::ResultEnvelope(event),"__result_owner__","ack-graph",None,None,0))).unwrap());
        let (entered,started)=mpsc::channel();let (open,gate)=promise();
        let consumer=Arc::new(Consumer {entered,gate:Mutex::new(Some(gate)),error:mode=="error"});
        let handle=fixture.handle.clone();let token=CancellationToken::default();let cancel=token.clone();
        let (done_tx,done_rx)=mpsc::channel();
        let consuming=std::thread::spawn(move ||done_tx.send(crate::support::task::block_on(
            consume_graph(handle,token,consumer,None))).unwrap());
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        if mode=="cancel" {cancel.cancel();fixture.context.cancel("active consumer cancelled");}
        let premature_ack=ack_rx.recv_timeout(Duration::from_millis(30)).ok();
        assert!(!fixture.context.wait_drained().is_ready(),"producer fence cannot be replaced by ACK");
        open.resolve(());
        if premature_ack.is_none() {ack_rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();}
        fixture.context.release_activity("original-producer").unwrap();
        let consumed=done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(consumed.is_err(),mode=="error");
        consuming.join().unwrap();sending.join().unwrap();
        crate::support::task::block_on(fixture.engine.close()).unwrap();
        assert!(premature_ack.is_none(),"{mode}: Result handler ACK bypassed active physical consumer");
    }
}
#[test]
fn local_result_send_retains_producer_until_consumer_ack() {
    let fixture=Fixture::new(true);
    let event=fixture.event(ResultKind::Wait);
    let mut sending=Box::pin(fixture.context.send_result_async(event));
    assert!(pending(sending.as_mut()),"local send bypassed the result consumption receipt");
    fixture.context.acknowledge_results(1).unwrap();
    assert!(!pending(sending.as_mut()));
    drop(sending);
    fixture.close();
}
#[test]
fn result_ack_advances_only_consumed_indexes_and_abandon_closes_remaining() {
    let fixture=Fixture::new(true);
    let wait=fixture.event(ResultKind::Wait);let finish=fixture.event(ResultKind::BusinessFinish);
    let mut first=Box::pin(fixture.engine.receive_result_async(wait));
    let mut second=Box::pin(fixture.engine.receive_result_async(finish));
    assert!(pending(first.as_mut()));assert!(pending(second.as_mut()));
    fixture.context.acknowledge_results(1).unwrap();
    assert!(!pending(first.as_mut()));assert!(pending(second.as_mut()));
    fixture.context.close_result_consumer();assert!(!pending(second.as_mut()));
    drop(first);drop(second);fixture.close();
}
#[test]
fn cancelled_duplicate_result_ack_keeps_original_accepted_consumer_receipt() {
    let fixture=Fixture::new(true);let event=fixture.event(ResultKind::Wait);
    let mut original=Box::pin(fixture.engine.receive_result_async(event.clone()));
    assert!(pending(original.as_mut()));
    assert_ne!(event.result_id,fixture.context.results()[0].result_id,"test must exercise original-to-public result identity mapping");
    fixture.context.cancel("cancel while original result is borrowed");
    let mut duplicate=Box::pin(fixture.engine.receive_result_async(event));
    let duplicate_pending=pending(duplicate.as_mut());
    assert!(!fixture.context.wait_drained().is_ready());
    fixture.context.close_result_consumer();
    assert!(!pending(original.as_mut()));
    if duplicate_pending {assert!(!pending(duplicate.as_mut()));}
    drop(original);drop(duplicate);fixture.close();
    assert!(duplicate_pending,"cancelled duplicate ACK bypassed original accepted result receipt");
}
#[test]
fn ordinary_result_handler_without_retention_acknowledges_immediately() {
    let fixture=Fixture::new(false);
    for kind in [ResultKind::Wait,ResultKind::BusinessFinish] {
        let event=fixture.event(kind);
        crate::support::task::block_on(fixture.adapter.network.handlers.dispatch_scoped_async(
            &Event::ResultEnvelope(event),"__result_owner__","ack-graph",None,None,0)).unwrap();
    }
    fixture.close();
}
struct AcceptAll(Arc<Mutex<Vec<ResultKind>>>);
impl ResultBinding for AcceptAll {
    fn result(&self,envelope:ResultEnvelope,_:CancellationToken)->OriginFuture<bool> {
        self.0.lock().unwrap().push(envelope.kind);Box::pin(async{Ok(true)})
    }
    fn cancelled(&self)->OriginFuture<()> {Box::pin(async{Err(Error::Runtime("unexpected terminal self-wait".into()))})}
}
#[test]
fn original_engine_transport_system_finish_does_not_wait_for_its_own_consumer() {
    let mut graph=StructuredGraph::default();
    graph.add_graph_call(Node::graph_call("entry","run",vec![vec![Dependency::external("input")]]));
    let plan=Arc::new(compile_graph(&graph).unwrap());
    let endpoint=Endpoint {role:"entry".into(),instance_id:"entry".into(),boot_id:"boot".into(),
        ip:"127.0.0.1".into(),port:1.into(),ipc_path:String::new(),dp_idx:None};
    let network=Arc::new(NativeTransport::new(endpoint,Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_,_|Err(Error::Runtime("unexpected route lookup".into()))),Duration::from_secs(1)).unwrap());
    let adapter=EngineTransport::new(network,"terminal-ack".into(),&plan,"entry");
    let engine=ControlFlowEngine::new(plan,ForwardRegistry::new(),EngineOptions {graph_id:"terminal-ack".into(),..Default::default()},Some(adapter.clone())).unwrap();
    adapter.attach(&engine);
    let setup:ContextInitializer=Arc::new(|context|context.retain_results_until_consumed());
    let handle=engine.start_graph_call_prepared(RequestKey::new("ack","terminal").unwrap(),
        "entry.graph_call.run",vec![serde_json::json!({"input":1}).as_object().unwrap().clone()],Fields::new(),false,Some(setup)).unwrap();
    let observed=Arc::new(Mutex::new(Vec::new()));
    crate::support::task::block_on(consume_graph(handle,CancellationToken::default(),Arc::new(AcceptAll(observed.clone())),Some(Duration::from_secs(3)))).unwrap();
    assert!(observed.lock().unwrap().contains(&ResultKind::SystemFinish));
    crate::support::task::block_on(engine.close()).unwrap();
}
