use super::*;
use crate::protocol::TerminalStatus;
use crate::transport::registry::HandlerSet;
use std::{future::Future, pin::Pin, task::{Context, Poll}, sync::atomic::{AtomicBool, AtomicUsize, Ordering}};

fn network() -> Arc<NativeTransport> {
    Arc::new(NativeTransport::new(
        Endpoint { role:"receiver".into(),instance_id:"receiver".into(),boot_id:"boot".into(),
            ip:"127.0.0.1".into(),port:1.into(),ipc_path:String::new(),dp_idx:None },
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_,_|Err(Error::Runtime("unused resolver".into()))),Duration::from_secs(1),
    ).unwrap())
}

// Cancellation races an admitted input operation. Neither a transport ACK nor
// Work closure may precede its physical completion, including native-only IO.
fn cancelled_input(local:bool, cancel:bool, failure:Error) -> Result<()> {
    let network=network();
    assert!(network.sdk_boundary.lock().unwrap().0.is_none());
    let request=RequestKey::new("session","request").unwrap();
    network.bind_request(&request,"graph",network.local_endpoint.clone()).unwrap();
    network.handlers.bind_graph(&request,"graph",None).unwrap();
    let id=crate::protocol::ids::event_id("source","source",0u64);
    let delivery=crate::protocol::ids::delivery_id(&id,"route","consumer","input","slot",0u64);
    let path=vec![crate::protocol::PathToken::new("source","source",0u64,&id).unwrap()];
    let event:Event=serde_json::from_value(json!({"message_type":"data_event",
        "request":{"session_id":"session","gc_id":"request"},"event_id":id,"delivery_id":delivery,
        "activation_id":"source","source_node":"source","target_node":"consumer",
        "route_id":"route","group_id":"input","slot_id":"slot","path":path,"payload":{},
        "order_lane_id":"lane","predecessor_delivery_id":null,"order_event_id":null,
        "broadcast_ordinal":0,"lease_id":null,"user_meta":{},"framework_meta":{}})).unwrap();
    event.validate().unwrap();
    let entered=Arc::new(AtomicBool::new(false));
    let consumed=Arc::new(AtomicUsize::new(0));
    let ended=Arc::new(AtomicUsize::new(0));
    let closures=Arc::new(Mutex::new(Vec::new()));
    let (physical_done,physical_wait)=tokio::sync::oneshot::channel();
    let physical_wait=Arc::new(Mutex::new(Some(physical_wait)));
    let mut consumer=HandlerSet {requires_work:true,..Default::default()};
    consumer.async_materialize=Some(Arc::new({
        let entered=entered.clone();
        move |_| {
            let wait=physical_wait.lock().unwrap().take().unwrap();
            let entered=entered.clone();let failure=failure.clone();
            Box::pin(async move {entered.store(true,Ordering::Release);wait.await.unwrap();Err(failure)})
        }
    }));
    consumer.handlers.insert(MessageFamily::Data,Arc::new({let consumed=consumed.clone();move |_,_| {
        consumed.fetch_add(1,Ordering::AcqRel);Ok(Value::Null)
    }}));
    consumer.delivery_begin=Some(Arc::new(|_,_|Ok(())));
    consumer.delivery_end=Some(Arc::new({let ended=ended.clone();move |_,_| {
        ended.fetch_add(1,Ordering::AcqRel);Ok(())
    }}));
    network.handlers.register(&request,"consumer",consumer,None).unwrap();
    let mut owner=HandlerSet::default();
    owner.handlers.insert(MessageFamily::Work,Arc::new({let closures=closures.clone();move |event,_| {
        let Event::WorkBatch(batch)=event else {panic!("expected Work closure")};
        assert!(batch.opened.is_empty());closures.lock().unwrap().extend(batch.closed.clone());Ok(Value::Null)
    }}));
    network.handlers.register(&request,"__work_owner__",owner,None).unwrap();
    let mut operation:TransportFuture<'_,()>=if local {
        Box::pin(dispatch_owned_scoped_async(&network.handlers,&event,"consumer","graph",Some("input-work"),
            &network.local_endpoint,&network.local_endpoint,Duration::from_secs(1),None,0,None,false))
    } else {
        Box::pin(network.dispatch_to_async(&event,"consumer","graph",Some("input-work"),Some(&network.local_endpoint),None))
    };
    let mut cx=Context::from_waker(std::task::Waker::noop());
    assert!(matches!(Pin::new(&mut operation).poll(&mut cx),Poll::Pending));
    assert!(entered.load(Ordering::Acquire));
    if cancel {network.handlers.mark_participant_status(&request,TerminalStatus::Cancelled).unwrap();}
    assert!(matches!(Pin::new(&mut operation).poll(&mut cx),Poll::Pending));
    assert_eq!(ended.load(Ordering::Acquire),0);
    assert!(closures.lock().unwrap().is_empty(),"cancel intent cannot close physical input Work");
    physical_done.send(()).unwrap();
    let result=crate::support::task::block_on(operation);
    assert_eq!(ended.load(Ordering::Acquire),1);
    assert_eq!(consumed.load(Ordering::Acquire),0);
    if result.is_ok() {assert_eq!(*closures.lock().unwrap(),["input-work"]);}
    else {assert!(closures.lock().unwrap().is_empty(),"unknown failure cannot acknowledge Work");}
    result
}

#[test]
fn native_cancelled_data_waits_for_io_and_settles_work() {
    for local in [false,true] {cancelled_input(local,true,Error::Settled).unwrap();}
}

#[test]
fn native_input_without_cancel_or_with_unknown_failure_is_not_acknowledged() {
    for local in [false,true] {
        assert!(matches!(cancelled_input(local,false,Error::Settled),Err(Error::Settled)));
        assert!(matches!(cancelled_input(local,true,Error::Runtime("physical IO unconfirmed".into())),Err(Error::Runtime(_))));
    }
}
