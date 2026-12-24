//! Exercise the actual Control -> service ABI -> GenerateOwner -> ZMQ path.
//! This test links without the Python feature. Its synthetic resource lifecycle
//! tests ordering only; it does not stand in for real MM or model CI.
use super::*;
use omni_flow_llm_engine::{self as llm, admission::{Admission, Lease},
    generate::{GenerateOwner, Lifecycle, Prepared, Scheduled, Deferred},
    graph_service::{Factory, GenerateService, GraphOutput, Start},
    output::GenerationFrame, TokenEngine, TokenOutput, TokenRequest};
use omni_flow_data_flow_v2::Result as DataResult;
use omni_native_runtime::{promise::promise, service_abi::ExportedService};
use std::{sync::{Mutex,atomic::{AtomicUsize,Ordering}},time::Duration};

#[derive(Default)]
struct Signal {set:std::sync::atomic::AtomicBool,notify:omni_native_runtime::io::Notify}
impl Signal {
    fn trigger(&self){self.set.store(true,Ordering::Release);self.notify.notify_waiters();}
    fn is_set(&self)->bool {self.set.load(Ordering::Acquire)}
    async fn wait(&self){loop {
        let notified=self.notify.notified();let mut notified=std::pin::pin!(notified);
        notified.as_mut().enable();if self.is_set(){return;}notified.await;
    }}
}
#[derive(Default)]
struct Gates { emitted:Signal, ack:Signal, finishing:Signal, release:Signal,
    cancelled:AtomicUsize, consumed:AtomicUsize, dropped:AtomicUsize }
struct Run {output:Arc<GraphOutput>, gates:Arc<Gates>}
impl Drop for Run {fn drop(&mut self){self.gates.dropped.fetch_add(1,Ordering::SeqCst);}}
impl Lifecycle for Run {
    async fn prepare(&self,_:&Arc<Lease>)->DataResult<Prepared> {
        assert!(omni_native_runtime::execution_domain::ExecutionDomain::current().is_some());
        omni_native_runtime::task::submit_business_cpu(|| {
            assert!(std::thread::current().name().unwrap().starts_with("control-flow-actual-generation-"));
        }).unwrap().await.unwrap();
        // IO resumption must retain the ability to dispatch business work.
        assert!(omni_native_runtime::execution_domain::ExecutionDomain::current().is_some());
        Ok(Prepared::Scheduled(Scheduled {
            request:TokenRequest { sampling_state:None,input_token_domain: Default::default(),rid:"g".into(),input_ids:vec![1,2],max_new_tokens:2,
                sampling_params:serde_json::from_value(serde_json::json!({"temperature":0.0})).unwrap(),
                vocab_size:10,context_len:16,routed_dp_rank:Some(0),routing_key:None,options:None},
            boundaries:llm::accounting::Boundaries {prefill:2,page_size:2,verified_kv:0,
                lookahead:0,intermediate:false,prefill_role:false,prefill_only:false,suppress_sample:false},
        }))
    }
    async fn completed_rows(&self,_:&TokenOutput)->DataResult<Option<usize>> {Ok(None)}
    async fn consume(&self,frame:GenerationFrame)->DataResult<()> {
        assert_eq!(frame.token_ids,[3]);
        assert_eq!(frame.boundaries.output_start,0);
        assert_eq!(frame.boundaries.output_count,1);
        self.gates.consumed.fetch_add(1,Ordering::SeqCst);
        self.output.emit(serde_json::json!({"output_ids":frame.token_ids,"finish":frame.source.terminal})
            .as_object().unwrap().clone()).await
    }
    async fn consume_deferred(&self,_:Deferred)->DataResult<()> {panic!("scheduled path must not defer")}
    async fn cancel(&self)->DataResult<()> {self.gates.cancelled.fetch_add(1,Ordering::SeqCst);Ok(())}
    async fn finish(&self,_:bool)->DataResult<()> {
        self.gates.finishing.trigger();self.gates.release.wait().await;Ok(())
    }
}
struct Build(Arc<Gates>);
impl Factory for Build {
    const NONBLOCKING_FUTURE:bool=true;
    const GROUPED_INPUTS:bool=true;
    type Input=ActivationPayload;
    type Invocation=Invocation;
    type Lifecycle=Run;
    fn capture(&self,input:ActivationPayload,invocation:Invocation,output:Arc<GraphOutput>)->DataResult<Start<Run>> {
        assert!(omni_native_runtime::execution_domain::ExecutionDomain::current().is_some(),
            "Control -> detached forward -> service ABI -> Generate factory lost its domain");
        assert!(matches!(input,ActivationPayload::Grouped(_)));
        assert_eq!(invocation.node_key,"worker.generate");
        assert_eq!(invocation.request,crate::protocol::RequestKey::new("s","g").unwrap());
        Ok(Start {session:"s".into(),request:"g".into(),lifecycle:Arc::new(Run {output,gates:self.0.clone()})})
    }
}
fn terminal_batch()->Vec<u8> {
    use rmpv::Value as V;
    let mut columns=vec![V::Nil;53];
    columns[0]="BatchTokenIDOutput".into();
    columns[1]=V::Array(vec!["g".into()]);
    columns[3]=V::Array(vec![V::Map(vec![("type".into(),"length".into()),("length".into(),1.into())])]);
    let mut ids=vec![0,0,0,2,0xa1,b'i'];ids.extend(3i32.to_ne_bytes());
    columns[4]=V::Ext(1,ids.clone());
    columns[5]=V::Array(vec![0.into(),1.into()]);
    columns[6]=V::Array(vec![0.into()]);
    columns[7]=V::Array(vec![0.into()]);
    columns[8]=V::Array(vec![1.into()]);
    columns[35]=V::Array(vec![2.into()]);
    columns[36]=V::Array(vec![0.into()]);
    let mut bytes=vec![];rmpv::encode::write_value(&mut bytes,&V::Array(columns)).unwrap();bytes
}
#[test]
fn control_calls_rust_generate_and_keeps_ack_cancel_and_physical_join() {
    for mode in 0..3 {
        let root=format!("/tmp/control-generate-{}-{mode}",std::process::id());
        let ingress=format!("ipc://{root}-in");let egress=format!("ipc://{root}-out");
        let engine=Arc::new(TokenEngine::bind(&ingress,&egress,4,true,1).unwrap());
        let peer=std::thread::spawn(move || {
            let ctx=zmq::Context::new();let intake=ctx.socket(zmq::PULL).unwrap();
            intake.set_rcvtimeo(5000).unwrap();intake.connect(&ingress).unwrap();
            let sender=ctx.socket(zmq::PUSH).unwrap();sender.set_sndtimeo(5000).unwrap();sender.connect(&egress).unwrap();
            let request=intake.recv_bytes(0).unwrap();
            let request=rmpv::decode::read_value(&mut request.as_slice()).unwrap();
            assert_eq!(request.as_array().unwrap()[0].as_str(),Some("TokenizedGenerateReqInput"));
            sender.send(terminal_batch(),0).unwrap();
        });
        let gates=Arc::new(Gates::default());
        let admission=Admission::default();
        let release_export=ExportedService::new(Arc::new(llm::framework_release::FrameworkRelease::new(admission.clone())));
        let release_native=unsafe {NativeService::import(release_export.table(),Arc::new(()))}.unwrap();
        let resource_fence=crate::extensions::compute_release::ComputeRelease::bind(release_native).unwrap();
        let exported=ExportedService::new(Arc::new(GenerateService::new(
            GenerateOwner::new(engine.clone(),admission.clone()),Build(gates.clone()))));
        let native=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let pool=Arc::new(crate::support::worker::WorkerPool::new(2,"actual-generation").unwrap());
        let domain=omni_native_runtime::execution_domain::ExecutionDomain::new(move |job|
            pool.submit(job).map_err(|error|error.to_string()));
        let forward=crate::extensions::DomainForward {
            forward:Arc::new(ServiceForward::bind(native).unwrap()),domain,
        };
        let frames=Arc::new(Mutex::new(Vec::new()));
        let output=frames.clone();let emitter_gates=gates.clone();
        let emit:AsyncEmit=Arc::new(move |fields| {
            output.lock().unwrap().push(fields);let gates=emitter_gates.clone();
            Box::pin(async move {
                gates.emitted.trigger();gates.ack.wait().await;
                if mode==2 {Err(Error::Runtime("graph output rejected".into()))}else{Ok(())}
            })
        });
        let invocation=ForwardInvocation {request:crate::protocol::RequestKey::new("s","g").unwrap(),
            node_key:"worker.generate".into(),activation_id:"a".into(),group_id:"group".into(),
            user_meta:Fields::new(),config:Fields::new(),activation_count_fields:vec![],passthrough_fields:vec![],base_path:vec![],cancellation:Default::default()};
        let future=forward.start(ActivationPayload::Grouped(Default::default()),&invocation,&mut |_|Ok(()),emit).unwrap();
        let (finished,done)=promise();
        crate::support::task::Task::spawn(async move {finished.resolve(future.await);});
        omni_native_runtime::io::submit(async move {
            tokio::time::timeout(Duration::from_secs(10),async {
                gates.emitted.wait().await;
                assert!(!gates.finishing.is_set(),"output must await actual graph ACK");
                assert!(!done.is_ready());
                if mode==1 {invocation.cancellation.cancel();}
                gates.ack.trigger();gates.finishing.wait().await;
                assert!(!done.is_ready(),"scheduler terminal is not resource completion");
                assert_eq!(gates.dropped.load(Ordering::SeqCst),0);
                gates.release.trigger();
                assert_eq!(done.await.unwrap().is_ok(),mode==0);
                assert_eq!(gates.consumed.load(Ordering::SeqCst),1);
                assert_eq!(gates.dropped.load(Ordering::SeqCst),if mode==2 {0}else{1},
                    "only confirmed Join/Retire may drop the original lifecycle");
                let request=crate::protocol::RequestKey::new("s","g").unwrap();
                assert!(admission.try_acquire("s","next").unwrap().is_none(),"graph Retire cannot stand in for Tmp release");
                if mode==2 {
                    assert!(resource_fence.begin(&request).await.is_err(),"uncertain output must block resource release");
                } else {
                    let ticket=resource_fence.begin(&request).await.unwrap();
                    drop(ticket); // Failed cleanup/observer cancellation cannot reopen admission.
                    assert!(admission.try_acquire("s","next").unwrap().is_none());
                    let ticket=resource_fence.begin(&request).await.unwrap();
                    ticket.complete().await.unwrap();
                    assert!(admission.try_acquire("s","next").unwrap().is_some());
                }
                assert_eq!(frames.lock().unwrap()[0]["output_ids"],serde_json::json!([3]));
                if mode!=0 {assert!(gates.cancelled.load(Ordering::SeqCst)>0);}
                engine.close().await.unwrap();
            }).await.expect("direct native generate path timed out");
        }).unwrap().blocking_wait().unwrap();
        peer.join().unwrap();
    }
}
