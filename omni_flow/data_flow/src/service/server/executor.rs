#[path="executor_timing.rs"]
mod timing;
use crate::{protocol::Response, service::{config::ServiceConfig, protocol::ServiceRequest, runtime::ServiceRuntime},
    types::{DataFlowError, Result}};
use crossbeam_channel::{Receiver, Sender};
use serde_json::Value;
use std::{io::Write, os::unix::net::UnixStream, sync::Arc, thread::{self, JoinHandle}};

type NativeDispatch = std::pin::Pin<Box<dyn std::future::Future<Output=Result<super::super::protocol::NativeReply>>+Send>>;
pub(super) type ObservationDispatch = std::pin::Pin<Box<dyn std::future::Future<Output=Result<super::super::protocol::ObservationReply>> + Send>>;
pub(super) type Dispatch = std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>> + Send>>;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Lane { Control, Data, Producer, Observation }
pub(super) trait Handler: Send + Sync + 'static {
    fn dispatch(self:Arc<Self>, request: ServiceRequest) -> Dispatch;
    fn dispatch_observation(self:Arc<Self>, request: ServiceRequest) -> ObservationDispatch {
        Box::pin(async move { self.dispatch(request).await.map(super::super::protocol::ObservationReply::Fields) })
    }
    fn stopping(&self) -> bool;
    fn observe_tensor_producer(self:Arc<Self>,_owner:crate::lifecycle::OwnerToken,_request:u64,_operation:u64,_wait_ms:u64)
        -> std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>> + Send>> {
        Box::pin(async {Err(DataFlowError::Invalid("tensor producer observation unavailable".into()))})
    }
    fn observe_operations(self:Arc<Self>, _owner:crate::lifecycle::OwnerToken, _request:u64, _operations:Vec<u64>, _wait_ms:Option<u64>, _native_completion:bool)
        -> ObservationDispatch {
        Box::pin(async {Err(DataFlowError::Invalid("operation observation unavailable".into()))})
    }
    fn observe_request_release(self:Arc<Self>, _owner:crate::lifecycle::OwnerToken, _request:u64, _wait_ms:u64)
        -> std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>> + Send>> {
        Box::pin(async {Err(DataFlowError::Invalid("request release observation unavailable".into()))})
    }
    fn endpoint(&self)->&str;
    fn open_owner(&self) -> Result<crate::global_param::transfers::OwnerToken>;
    fn close_owner(&self, owner: crate::global_param::transfers::OwnerToken) -> Result<()>;
    fn maintenance(self:Arc<Self>)->std::pin::Pin<Box<dyn std::future::Future<Output=()>+Send>> {Box::pin(async {})}
    fn maintenance_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {None}
    fn observe_rpc(&self,_frame:&[u8])->Option<super::super::observability::DispatchSpan> {None}
    fn attach_producer(self:Arc<Self>, _frame:Vec<u8>, _channel:UnixStream)->NativeDispatch {
        Box::pin(async {Err(DataFlowError::Invalid("native producer unavailable".into()))})
    }
}
impl Handler for ServiceRuntime {
    fn endpoint(&self)->&str {&self.config.endpoint}
    fn observe_tensor_producer(self:Arc<Self>,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,wait_ms:u64)
        -> std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>> + Send>> {
        Box::pin(async move {ServiceRuntime::observe_tensor_producer(&self,owner,request,operation,wait_ms).await})
    }
    fn observe_request_release(self:Arc<Self>, owner:crate::lifecycle::OwnerToken, request:u64, wait_ms:u64)
        -> std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>> + Send>> {
        Box::pin(async move {ServiceRuntime::observe_request_release(&self,owner,request,wait_ms).await})
    }
    fn observe_operations(self:Arc<Self>, owner:crate::lifecycle::OwnerToken, request:u64, operations:Vec<u64>, wait_ms:Option<u64>, native_completion:bool)
        -> ObservationDispatch {
        Box::pin(async move {ServiceRuntime::observe_operations(&self,owner,request,operations,wait_ms,native_completion).await})
    }
    fn dispatch(self:Arc<Self>, request: ServiceRequest) -> Dispatch { Box::pin(async move { ServiceRuntime::dispatch(&self,request).await }) }
    fn dispatch_observation(self:Arc<Self>, request: ServiceRequest) -> ObservationDispatch {
        Box::pin(async move {
            match request {
                ServiceRequest::Transfer { request: super::super::transfers::TransferRequest::PrepareResources { owner, request, prepare } } => {
                    Ok(super::super::protocol::ObservationReply::Operations {
                        operations: ServiceRuntime::prepare_resources_operations(&self, owner, request, prepare).await?,
                    })
                }
                other => ServiceRuntime::dispatch(&self, other).await.map(super::super::protocol::ObservationReply::Fields),
            }
        })
    }
    fn stopping(&self) -> bool { self.stopping() }
    fn maintenance(self:Arc<Self>)->std::pin::Pin<Box<dyn std::future::Future<Output=()>+Send>> {Box::pin(async move {ServiceRuntime::maintenance(&self);})}
    fn maintenance_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.maintenance_events()}
    fn observe_rpc(&self,frame:&[u8])->Option<super::super::observability::DispatchSpan> {self.observe_rpc(frame)}
    fn open_owner(&self) -> Result<crate::global_param::transfers::OwnerToken> { self.open_owner() }
    fn close_owner(&self, owner: crate::global_param::transfers::OwnerToken) -> Result<()> { self.close_owner(owner) }
    fn attach_producer(self:Arc<Self>,frame:Vec<u8>,channel:UnixStream)->NativeDispatch {Box::pin(async move {ServiceRuntime::attach_producer(&self,&frame,channel).await})}
}
#[derive(Debug)]
struct Work { id: u64, timing:Option<(std::time::Instant,u64)>, frame: Vec<u8>, channel:Option<UnixStream>, observation:Option<omni_native_runtime::io::OwnedSemaphorePermit> }
pub(super) struct Completion { pub id: u64, pub bytes: Vec<u8>, pub handoff:bool, pub fds:Vec<std::fs::File>, _observation:Option<omni_native_runtime::io::OwnedSemaphorePermit> }
pub(super) struct Executor {
    senders: Vec<Sender<Work>>, pub completed: Receiver<Completion>, workers: Vec<JoinHandle<()>>,
    admission:[Arc<omni_native_runtime::io::Semaphore>;3],
    capacities:[usize;3],
    maintenance:Arc<std::sync::atomic::AtomicBool>,
    notify:Arc<UnixStream>,
    rpc_timing:bool,
}
impl Executor {
    pub fn new<H: Handler>(handler: Arc<H>, notify: Arc<UnixStream>, config: &ServiceConfig) -> Result<Self> {
        let (done, completed) = crossbeam_channel::bounded(2 * config.max_connections + config.max_control_connections);
        let mut this = Self { senders: Vec::new(), completed, workers: Vec::new(),
            admission:[config.max_control_connections,config.max_connections,config.max_connections]
                .map(|n|Arc::new(omni_native_runtime::io::Semaphore::new(n))),
            capacities:[config.max_control_connections,config.max_connections,config.max_connections],
            maintenance:Arc::new(std::sync::atomic::AtomicBool::new(false)),notify:notify.clone(),
            rpc_timing:std::env::var("OMNI_FLOW_MM_RPC_DIAGNOSTICS").as_deref()==Ok("1") };
        for (lane, capacity, workers) in [(Lane::Control, config.max_control_connections, config.control_workers),
            (Lane::Data, 2 * config.max_connections, config.workers)] {
            let (sender, receiver) = crossbeam_channel::bounded::<Work>(capacity);
            this.senders.push(sender);
            for index in 0..workers {
                let receiver = receiver.clone(); let done = done.clone(); let notify = notify.clone(); let handler = handler.clone();
                let label = match lane {Lane::Control=>"control",Lane::Observation=>"observe",_=>"data"};
                this.workers.push(thread::Builder::new().name(format!("dfv2-rpc-{label}-{index}")).spawn(move || {
                    for work in receiver {
                        let mut trace=work.timing.map(|(start,mono)|timing::Trace::new(start,mono,&work.frame));
                        let completion=CompletionGuard {done:done.clone(),notify:notify.clone(),id:work.id,permit:work.observation,pending:true};
                        let producer=work.channel.is_some();
                        let prepared=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let observation=handler.observe_rpc(&work.frame);
                        let future:NativeDispatch = if handler.stopping() {
                            Box::pin(async {Err(DataFlowError::Stopping)})
                        } else if let Some(channel)=work.channel {
                            handler.clone().attach_producer(work.frame,channel)
                        } else {
                            let request=serde_json::from_slice::<ServiceRequest>(&work.frame).map_err(DataFlowError::Protocol);
                            let handler=handler.clone();
                            Box::pin(async move {
                                let request=request?;
                                if lane == Lane::Control && !request.is_control() {
                                    return Err(DataFlowError::Invalid("data operation forbidden on control socket".into()));
                                }
                                let data=handler.dispatch(request).await?;
                                Ok(super::super::protocol::NativeReply {data,fds:Vec::new()})
                            })
                        };
                            (future,observation)
                        }));
                        let (future,mut observation)=match prepared {
                            Ok(prepared)=>prepared,
                            Err(_)=>{completion.finish(Err(DataFlowError::Quarantined("RPC preparation panicked".into())),false,Vec::new());continue;},
                        };
                        if let Some(trace)=&mut trace {trace.prepared();}
                        // The bounded RPC worker already owns this request's CPU
                        // preparation. Poll once here before handing suspended IO
                        // to the existing native continuation runtime. No worker
                        // waits for a resource; control keeps its separate lane.
                        omni_native_runtime::task::Task::spawn(async move {
                            let mut trace=trace;if let Some(trace)=&mut trace {trace.start();}
                            let result=omni_native_runtime::task::catch_unwind(future).await
                                .unwrap_or_else(|_|Err(DataFlowError::Quarantined("RPC continuation panicked".into())));
                            let handoff=producer && result.is_ok();
                            let mut fds=Vec::new();
                            let result=result.map(|reply| {fds=reply.fds;reply.data});
                            if let Some(span)=&mut observation {span.success(result.is_ok());}drop(observation);
                            drop(trace);completion.finish(result,handoff,fds);
                        });
                    }
                })?);
            }
        }
        Ok(this)
    }
    pub fn maintain<H:Handler>(&self,handler:Arc<H>) {
        use std::sync::atomic::Ordering;
        if self.maintenance.compare_exchange(false,true,Ordering::AcqRel,Ordering::Acquire).is_err() {return;}
        struct Running {active:Arc<std::sync::atomic::AtomicBool>,notify:Arc<UnixStream>}
        impl Drop for Running {fn drop(&mut self) {
            self.active.store(false,Ordering::Release);
            loop {match (&*self.notify).write(&[1]) {Err(e) if e.kind()==std::io::ErrorKind::Interrupted=>continue,_=>break}}
        }}
        let running=Running {active:self.maintenance.clone(),notify:self.notify.clone()};
        let _=omni_native_runtime::task::Task::try_spawn_background(async move {
            let _running=running;
            handler.maintenance().await;
        });
    }
    pub fn pending(&self)->bool {
        self.maintenance.load(std::sync::atomic::Ordering::Acquire) || self.admission.iter().zip(self.capacities).any(|(permits,capacity)|permits.available_permits()!=capacity)
    }
    pub fn submit(&self, id: u64, lane: Lane, frame: Vec<u8>, channel:Option<UnixStream>) -> Result<()> {
        // A disconnected socket does not end its accepted operation. Hold
        // admission through completion consumption so reconnect churn cannot
        // create unbounded tasks or overflow the shared completion queue.
        if lane==Lane::Observation {return Err(DataFlowError::Invalid("observations require multiplex transport".into()));}
        // Producer attachment completes previously accepted Data work. Reserve
        // its admission independently, while sharing the same worker queue.
        let budget=match lane {Lane::Control=>0,Lane::Producer=>2,_=>1};
        let observation=Some(self.admission[budget].clone().try_acquire_owned()
            .map_err(|_|DataFlowError::Busy("RPC capacity; request was not admitted".into()))?);
        self.senders[usize::from(lane!=Lane::Control)]
            .try_send(Work { id, timing:self.rpc_timing.then(||(std::time::Instant::now(),crate::service::observability::monotonic_ns())), frame, channel, observation })
            .map_err(|_| DataFlowError::Busy("executor unavailable; request was not admitted".into()))
    }
}
impl Drop for Executor {
    fn drop(&mut self) {
        self.senders.clear();
        for worker in self.workers.drain(..) { let _ = worker.join(); }
    }
}

/// Each admitted call owns exactly one terminal response, even if native task
/// admission fails or the continuation unwinds before producing a reply.
struct CompletionGuard {
    done:Sender<Completion>,notify:Arc<UnixStream>,id:u64,
    permit:Option<omni_native_runtime::io::OwnedSemaphorePermit>,pending:bool,
}
impl CompletionGuard {
    fn finish(mut self,result:Result<Value>,handoff:bool,fds:Vec<std::fs::File>) {
        self.pending=false;
        complete_native(&self.done,&self.notify,self.id,result,self.permit.take(),handoff,fds);
    }
}
impl Drop for CompletionGuard {
    fn drop(&mut self) {
        if self.pending {
            self.pending=false;
            complete_native(&self.done,&self.notify,self.id,Err(DataFlowError::Quarantined("RPC continuation did not complete".into())),self.permit.take(),false,Vec::new());
        }
    }
}

fn complete_native(done:&Sender<Completion>,notify:&UnixStream,id:u64,result:Result<Value>,observation:Option<omni_native_runtime::io::OwnedSemaphorePermit>,handoff:bool,fds:Vec<std::fs::File>) {
    let response=result.map(Response::ok).unwrap_or_else(|e|Response::error(&e));
    let mut bytes=serde_json::to_vec(&response).expect("JSON response");bytes.push(b'\n');
    // One completion per admitted connection; total queue capacity covers all
    // three lanes. Never park the shared IO runtime on a completion queue.
    if done.try_send(Completion {id,bytes,handoff,fds,_observation:observation}).is_ok() {
        loop {match (&*notify).write(&[1]) {Err(e) if e.kind()==std::io::ErrorKind::Interrupted=>continue,_=>break}}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Ready;
    impl Handler for Ready {
        fn endpoint(&self)->&str {"test-mm"}
        fn dispatch(self:Arc<Self>,_:ServiceRequest)->Dispatch {Box::pin(async {Ok(Value::Null)})}
        fn stopping(&self)->bool {false}
        fn open_owner(&self)->Result<crate::lifecycle::OwnerToken> {Ok(crate::lifecycle::OwnerToken {epoch:1,id:1})}
        fn close_owner(&self,_:crate::lifecycle::OwnerToken)->Result<()> {Ok(())}
        fn observe_operations(self:Arc<Self>,_:crate::lifecycle::OwnerToken,_:u64,_:Vec<u64>,_:Option<u64>,_:bool)
            ->ObservationDispatch {
            Box::pin(async {Ok(super::super::super::protocol::ObservationReply::Fields(Value::Null))})
        }
    }
    #[test]
    fn producer_admission_survives_full_data_budget_and_remains_bounded() {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.max_connections=1;config.workers=1;config.control_workers=1;
        let (notify,_peer)=UnixStream::pair().unwrap();
        let executor=Executor::new(Arc::new(Ready),Arc::new(notify),&config).unwrap();
        executor.submit(1,Lane::Data,b"{}".to_vec(),None).unwrap();
        // Completion still owns its permit until consumed, even if it is ready.
        executor.submit(2,Lane::Producer,b"{}".to_vec(),None).unwrap();
        assert!(executor.submit(3,Lane::Data,b"{}".to_vec(),None).is_err());
        assert!(executor.submit(4,Lane::Producer,b"{}".to_vec(),None).is_err());
        let first=executor.completed.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        let second=executor.completed.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert_ne!(first.id,second.id);
        drop((first,second));
        assert!(!executor.pending());
    }
    #[test]
    fn lost_continuation_reports_failure_and_keeps_admission_until_consumed() {
        let (notify,_peer)=UnixStream::pair().unwrap();
        let (done,completed)=crossbeam_channel::bounded(1);
        let permits=Arc::new(omni_native_runtime::io::Semaphore::new(1));
        let guard=CompletionGuard {done,notify:Arc::new(notify),id:77,
            permit:Some(permits.clone().try_acquire_owned().unwrap()),pending:true};
        // The rejected/cancelled Task owns the guard even before its first poll.
        let work=async move {guard.finish(Ok(Value::Null),false,Vec::new());};
        drop(work);
        assert_eq!(permits.available_permits(),0);
        let reply=completed.try_recv().unwrap();assert_eq!(reply.id,77);
        let json:Value=serde_json::from_slice(&reply.bytes).unwrap();
        assert_eq!(json["status"],"error");assert_eq!(json["kind"],"quarantined");
        drop(reply);assert_eq!(permits.available_permits(),1);
        assert!(completed.try_recv().is_err());
    }
    #[test]
    fn observation_cannot_use_the_serial_executor() {
        let config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        let (notify,_reader)=UnixStream::pair().unwrap();notify.set_nonblocking(true).unwrap();
        let executor=Executor::new(Arc::new(Ready),Arc::new(notify),&config).unwrap();
        assert!(matches!(executor.submit(1,Lane::Observation,Vec::new(),None),Err(DataFlowError::Invalid(_))));
        assert!(!executor.pending());
    }
    struct Suspended {entered:std::sync::mpsc::Sender<omni_native_runtime::promise::Resolver<()>>}
    impl Handler for Suspended {
        fn endpoint(&self)->&str {"test-mm"}
        fn dispatch(self:Arc<Self>,request:ServiceRequest)->Dispatch {
            Box::pin(async move {
                if matches!(request,ServiceRequest::Health) {return Ok(Value::Bool(true));}
                let (done,wait)=omni_native_runtime::promise::promise();
                self.entered.send(done).unwrap();
                wait.await.ok_or(DataFlowError::Stopping)?;
                Ok(Value::Null)
            })
        }
        fn maintenance(self:Arc<Self>)->std::pin::Pin<Box<dyn std::future::Future<Output=()>+Send>> {
            Box::pin(async move {
                let (done,wait)=omni_native_runtime::promise::promise();
                self.entered.send(done).unwrap();let _=wait.await;
            })
        }
        fn stopping(&self)->bool {false}
        fn open_owner(&self)->Result<crate::lifecycle::OwnerToken> {unreachable!()}
        fn close_owner(&self,_:crate::lifecycle::OwnerToken)->Result<()> {unreachable!()}
    }
    #[test]
    fn pending_io_yields_the_only_rpc_worker_and_keeps_admission_until_consumption() {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.max_connections=64;config.workers=1;config.control_workers=1;
        let (notify,_reader)=UnixStream::pair().unwrap();notify.set_nonblocking(true).unwrap();
        let (entered,receiver)=std::sync::mpsc::channel();
        let handler=Arc::new(Suspended {entered});
        let executor=Executor::new(handler,Arc::new(notify),&config).unwrap();
        let mut resolvers=Vec::new();
        for id in 0..64 {
            executor.submit(id,Lane::Data,br#"{"method":"shutdown"}"#.to_vec(),None).unwrap();
            // Every IO begins while ALL prior IOs remain pending, despite a
            // single parsing worker and fewer shared Future workers than IOs.
            resolvers.push(receiver.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
        }
        assert!(executor.pending());
        assert!(matches!(executor.submit(64,Lane::Data,br#"{"method":"health"}"#.to_vec(),None),Err(DataFlowError::Busy(_))));
        executor.submit(65,Lane::Control,br#"{"method":"health"}"#.to_vec(),None).unwrap();
        assert_eq!(executor.completed.recv_timeout(std::time::Duration::from_secs(5)).unwrap().id,65);
        for resolver in resolvers {resolver.resolve(());}
        let replies=(0..64).map(|_|executor.completed.recv_timeout(std::time::Duration::from_secs(5)).unwrap()).collect::<Vec<_>>();
        assert!(executor.pending());
        assert!(matches!(executor.submit(66,Lane::Data,br#"{"method":"health"}"#.to_vec(),None),Err(DataFlowError::Busy(_))));
        drop(replies);assert!(!executor.pending());
    }
    #[test]
    fn maintenance_coalesces_while_pending_without_blocking_rpc() {
        let config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        let (notify,_reader)=UnixStream::pair().unwrap();notify.set_nonblocking(true).unwrap();
        let (entered,receiver)=std::sync::mpsc::channel();let handler=Arc::new(Suspended {entered});
        let executor=Executor::new(handler.clone(),Arc::new(notify),&config).unwrap();
        executor.maintain(handler.clone());
        let done=receiver.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        for _ in 0..100 {executor.maintain(handler.clone());}
        assert!(receiver.try_recv().is_err());
        executor.submit(1,Lane::Control,br#"{"method":"health"}"#.to_vec(),None).unwrap();
        assert_eq!(executor.completed.recv_timeout(std::time::Duration::from_secs(5)).unwrap().id,1);
        assert!(executor.pending());done.resolve(());
        let end=std::time::Instant::now()+std::time::Duration::from_secs(5);
        while executor.pending() {assert!(std::time::Instant::now()<end);std::thread::yield_now();}
    }

    struct PanicPrepare {attach:bool,remaining:std::sync::atomic::AtomicBool}
    impl Handler for PanicPrepare {
        fn endpoint(&self)->&str {"test-mm"}
        fn dispatch(self:Arc<Self>,_:ServiceRequest)->Dispatch {Box::pin(async {Ok(Value::Null)})}
        fn stopping(&self)->bool {false}
        fn observe_rpc(&self,_:&[u8])->Option<super::super::super::observability::DispatchSpan> {
            if !self.attach && self.remaining.swap(false,std::sync::atomic::Ordering::AcqRel) {panic!("injected synchronous observation panic")}
            None
        }
        fn attach_producer(self:Arc<Self>,_:Vec<u8>,_:UnixStream)->NativeDispatch {panic!("injected synchronous producer factory panic")}
        fn open_owner(&self)->Result<crate::lifecycle::OwnerToken> {unreachable!()}
        fn close_owner(&self,_:crate::lifecycle::OwnerToken)->Result<()> {unreachable!()}
    }
    fn assert_prepare_panic_completes(attach:bool) {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.max_connections=1;config.workers=1;config.control_workers=1;
        let (notify,_reader)=UnixStream::pair().unwrap();notify.set_nonblocking(true).unwrap();
        let executor=Executor::new(Arc::new(PanicPrepare {attach,remaining:std::sync::atomic::AtomicBool::new(true)}),Arc::new(notify),&config).unwrap();
        let (producer,_peer)=UnixStream::pair().unwrap();
        executor.submit(1,Lane::Data,br#"{"method":"health"}"#.to_vec(),attach.then_some(producer)).unwrap();
        let reply=executor.completed.recv_timeout(std::time::Duration::from_millis(250));
        assert!(reply.is_ok(),"accepted request lost its terminal completion; pending={}",executor.pending());
        let reply=reply.unwrap();assert_eq!(reply.id,1);assert!(!reply.handoff);drop(reply);
        executor.submit(2,Lane::Data,br#"{"method":"health"}"#.to_vec(),None).unwrap();
        assert_eq!(executor.completed.recv_timeout(std::time::Duration::from_secs(1)).unwrap().id,2,"same parsing worker must survive factory panic");
    }

    #[test] fn synchronous_prepare_panic_must_produce_terminal_response() {assert_prepare_panic_completes(false);}
    #[test] fn synchronous_producer_factory_panic_must_produce_terminal_response() {assert_prepare_panic_completes(true);}

    struct CommittedThenPanic {
        entered:std::sync::mpsc::Sender<omni_native_runtime::promise::Resolver<()>>,
        mutations:std::sync::atomic::AtomicUsize,
    }
    impl CommittedThenPanic {
        async fn execute(self:Arc<Self>)->Result<Value> {
            if self.mutations.fetch_add(1,std::sync::atomic::Ordering::AcqRel)==0 {
                let (resume,wait)=omni_native_runtime::promise::promise();
                self.entered.send(resume).unwrap();
                wait.await.unwrap();
                panic!("injected continuation panic after a mutation");
            }
            Ok(Value::Null)
        }
    }
    impl Handler for CommittedThenPanic {
        fn endpoint(&self)->&str {"test-mm"}
        fn dispatch(self:Arc<Self>,_:ServiceRequest)->Dispatch {Box::pin(self.execute())}
        fn attach_producer(self:Arc<Self>,_:Vec<u8>,_:UnixStream)->NativeDispatch {
            Box::pin(async move {Ok(super::super::super::protocol::NativeReply {data:self.execute().await?,fds:Vec::new()})})
        }
        fn stopping(&self)->bool {false}
        fn open_owner(&self)->Result<crate::lifecycle::OwnerToken> {unreachable!()}
        fn close_owner(&self,_:crate::lifecycle::OwnerToken)->Result<()> {unreachable!()}
    }
    #[test]
    fn continuation_panic_after_mutation_is_quarantined_and_retains_admission_until_consumed() {
        for lane in [Lane::Control,Lane::Data,Lane::Producer] {
            let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
            config.max_connections=1;config.max_control_connections=1;config.workers=1;config.control_workers=1;
            let (notify,_reader)=UnixStream::pair().unwrap();notify.set_nonblocking(true).unwrap();
            let (entered,receiver)=std::sync::mpsc::channel();
            let handler=Arc::new(CommittedThenPanic {entered,mutations:std::sync::atomic::AtomicUsize::new(0)});
            let executor=Executor::new(handler.clone(),Arc::new(notify),&config).unwrap();
            let (producer,_peer)=UnixStream::pair().unwrap();
            executor.submit(1,lane,br#"{"method":"health"}"#.to_vec(),(lane==Lane::Producer).then_some(producer)).unwrap();
            let resume=receiver.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
            assert_eq!(handler.mutations.load(std::sync::atomic::Ordering::Acquire),1);
            assert!(executor.completed.try_recv().is_err());resume.resolve(());
            let reply=executor.completed.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
            let json:Value=serde_json::from_slice(&reply.bytes).unwrap();
            assert_eq!(json["status"],"error");assert_eq!(json["kind"],"quarantined");assert!(!reply.handoff);
            assert!(matches!(executor.submit(2,lane,br#"{"method":"health"}"#.to_vec(),None),Err(DataFlowError::Busy(_))));
            drop(reply);
            executor.submit(2,lane,br#"{"method":"health"}"#.to_vec(),None).unwrap();
            let reply=executor.completed.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
            assert_eq!(reply.id,2);let json:Value=serde_json::from_slice(&reply.bytes).unwrap();assert_eq!(json["status"],"ok");drop(reply);
            assert!(executor.completed.try_recv().is_err());
        }
    }
}
