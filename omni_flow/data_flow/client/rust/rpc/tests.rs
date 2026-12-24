use std::time::Instant;
use super::*;
use crate::service::protocol::owner_socket;
use std::{io::{BufRead, BufReader, Read, Write}, os::unix::net::UnixListener, sync::{Arc, mpsc}, thread};
use serde_json::json;

#[test]
fn trace_captures_exact_single_operation_identity() {
    let operation=u64::MAX-1;
    for request in [json!({"method":"tmp","request":{"operation":"submit_tensor",
        "operation_id":operation,"request":7,"owner":{"epoch":11,"id":13}}}),
        json!({"method":"observe_tensor_producer","operation":operation,
        "request":7,"owner":{"epoch":11,"id":13}}),
        json!({"method":"transfer","request":{"operation":"release_native_producer",
        "producer_operation":operation,"request":7,"owner":{"epoch":11,"id":13}}})] {
        let trace=RpcTrace::capture(&request);
        assert_eq!((trace.request,trace.owner_epoch,trace.owner_id),(7,11,13));
        assert_eq!(trace.operation_id,operation.to_string());
    }
    let trace=RpcTrace::capture(&json!({"method":"tmp","request":{
        "operation":"retire_operations","operations":[3,5]}}));
    assert_eq!(trace.operation,"retire_operations");
    assert_eq!(trace.operation_id,"null","a set of receipts has no single operation identity");
}

fn owner(socket: &Path) -> thread::JoinHandle<()> {
    let listener = UnixListener::bind(owner_socket(socket)).unwrap();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    })
}

#[test]
fn async_child_admission_parent_cancel_orders_after_atomic_registration() {
    child_admission_cancel(false,false);
}
#[test]
fn named_child_batch_cancel_orders_after_atomic_registration() {
    child_admission_cancel(true,false);
}
#[test]
fn dropped_named_child_batch_observer_does_not_strand_parent_cleanup() {
    child_admission_cancel(true,true);
}
#[test]
fn dropped_child_admission_observer_does_not_strand_parent_cleanup() {
    child_admission_cancel(false,true);
}
fn child_admission_cancel(batch:bool,drop_observer:bool) {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner_thread=owner(&socket);
    let data=UnixListener::bind(&socket).unwrap();let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let (started,seen)=mpsc::channel();let (release,proceed)=mpsc::channel();
    let server=thread::spawn(move || {
        let (mut stream,_)=data.accept().unwrap();
        assert_eq!(line(&mut stream)["request"]["operation"],"begin_request");
        stream.write_all(b"{\"status\":\"ok\",\"data\":{}}\n").unwrap();
        let request=line(&mut stream);assert_eq!(request["request"]["operation"],if batch {"begin_request_child_batch"} else {"begin_request_children"});
        assert_eq!(request["request"]["parent"],1);
        assert_eq!(request["request"]["children"].as_array().unwrap().len(),2);
        started.send(()).unwrap();proceed.recv_timeout(Duration::from_secs(3)).unwrap();
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"batch\":7,\"requests\":[2,3]}}\n").unwrap();
        let (mut cancel,_)=control.accept().unwrap();
        assert_eq!(line(&mut cancel)["request"]["operation"],"cancel_request");
        cancel.write_all(b"{\"status\":\"ok\",\"data\":{\"cancelled\":true}}\n").unwrap();
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
    client.begin_named_request("parent",Some("session")).unwrap();
    let (done,result)=mpsc::channel();let child_client=client.clone();
    omni_native_runtime::task::Task::spawn_background(async move {
        let mut admission:std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>>=if batch {
            Box::pin(child_client.begin_named_child_batch_async("parent",Some("session"),7,vec!["session".into();2]))
        } else {
            Box::pin(child_client.begin_named_children_async("parent",Some("session"),2))
        };
        let result=if drop_observer {
            std::future::poll_fn(|cx| {
                assert!(admission.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            }).await;
            drop(admission);Ok(Value::Null)
        } else {admission.await};
        done.send(result).unwrap();
    });
    seen.recv_timeout(Duration::from_secs(2)).unwrap();
    let (cancelled,cancel_done)=mpsc::channel();let cancel=client.clone();
    omni_native_runtime::task::Task::spawn_background(async move {
        cancelled.send(cancel.cancel_named_request_async("parent",Some("session")).await).unwrap();
    });
    let deadline=Instant::now()+Duration::from_secs(2);
    while client.resolve_named_request("parent",Some("session")).is_ok() {
        assert!(Instant::now()<deadline);thread::yield_now();
    }
    assert!(cancel_done.try_recv().is_err());
    release.send(()).unwrap();
    let result=result.recv_timeout(Duration::from_secs(2)).unwrap();
    if drop_observer {assert!(result.is_ok());} else {assert!(matches!(result,Err(DataFlowError::Cancelled)));}
    assert_eq!(cancel_done.recv_timeout(Duration::from_secs(2)).unwrap().unwrap()["cancelled"],true);
    let children=client.named_request_children("parent",Some("session")).unwrap();
    for child in children.as_array().unwrap() {
        assert!(client.resolve_named_request(child["name"].as_str().unwrap(),child["session"].as_str()).is_err());
    }
    client.close();server.join().unwrap();owner_thread.join().unwrap();
}
fn read_request() -> Value {json!({"method":"read","resource":"r","component":"c","page_id":1,"pool":"p"})}

#[test]
fn cancelled_subscriber_admission_is_not_replayed_and_original_request_drains() {
    subscriber_admission_retirement(false,false);
}

#[test]
fn retired_subscriber_admission_rejects_late_ack_and_queued_activation() {
    subscriber_admission_retirement(true,false);
}

#[test]
fn retired_subscriber_waiter_cannot_consume_reopened_request_generation() {
    subscriber_admission_retirement(true,true);
}

fn subscriber_admission_retirement(keep_waiters:bool,reopen:bool) {
    use std::future::Future;
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner_thread=owner(&socket);
    let data=UnixListener::bind(&socket).unwrap();let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let submitted=Arc::new(AtomicBool::new(false));let received=submitted.clone();
    let (release,proceed)=mpsc::channel();
    let server=thread::spawn(move || {
        let (mut stream,_)=data.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        assert_eq!(line(&mut stream)["request"]["operation"],"begin_request");
        stream.write_all(b"{\"status\":\"ok\",\"data\":{}}\n").unwrap();
        let request=line(&mut stream);
        assert_eq!(request["request"]["operation"],"submit_preload");
        assert_eq!(request["request"]["request"],1);
        received.store(true,Ordering::Release);
        proceed.recv_timeout(Duration::from_secs(5)).unwrap();
        // Submission ACK was withheld until the original request was released.
        let _=stream.write_all(b"{\"status\":\"ok\",\"data\":{}}\n");
        if reopen {
            let request=line(&mut stream);
            assert_eq!(request["request"]["operation"],"begin_request");
            assert_eq!(request["request"]["request"],2);
            stream.write_all(b"{\"status\":\"ok\",\"data\":{}}\n").unwrap();
        }
    });
    let cleanup=thread::spawn(move || {
        let (mut stream,_)=control.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        for id in 1..=if reopen {2} else {1} {
            let request=line(&mut stream);
            assert_eq!(request["request"]["operation"],"release_request");
            assert_eq!(request["request"]["request"],id);
            stream.write_all(b"{\"status\":\"ok\",\"data\":{\"released\":true}}\n").unwrap();
            if id==1 {release.send(()).unwrap();}
        }
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
    client.begin_named_request("graph",Some("session")).unwrap();
    let subscribers=json!({"cache":[{"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":1234}}]});
    omni_native_runtime::task::block_on(async {
        let mut pending=Box::pin(client.preload_named_subscribers("graph","session","fixture","v1","",subscribers.clone()));
        let until=Instant::now()+Duration::from_secs(3);
        loop {
            std::future::poll_fn(|cx| {
                assert!(pending.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            }).await;
            if submitted.load(Ordering::Acquire) {break;}
            assert!(Instant::now()<until,"preload never reached MM");
            omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
        }
        if keep_waiters {
            let mut queued=Box::pin(client.preload_named_subscribers("graph","session","fixture","v1","",subscribers));
            std::future::poll_fn(|cx| {
                assert!(queued.as_mut().poll(cx).is_pending(),"second activation must join pending admission");
                std::task::Poll::Ready(())
            }).await;
            client.finish_named_request_async("graph",Some("session"),true).await.unwrap();
            assert!(matches!(pending.await,Err(DataFlowError::NotFound(_)|DataFlowError::Stale(_))),"late ACK cannot resurrect retired activation");
            if reopen {assert_eq!(client.begin_named_request_async("graph",Some("session")).await.unwrap(),2);}
            assert!(matches!(queued.await,Err(DataFlowError::NotFound(_)|DataFlowError::Stale(_))),"queued activation cannot consume retired admission");
            assert!(!client.operation_sequences.lock().contains_key(&1),"no operation issuer may be recreated after retirement");
            if reopen {
                assert_eq!(client.resolve_named_request("graph",Some("session")).unwrap(),2);
                assert!(!client.operation_sequences.lock().contains_key(&2),"old waiter cannot submit into a new generation");
                client.finish_named_request_async("graph",Some("session"),false).await.unwrap();
            }
            return;
        }
        drop(pending);
        // A retry must resolve locally, without issuing another operation ID or RPC.
        let mut retry=Box::pin(client.preload_named_subscribers("graph","session","fixture","v1","",subscribers));
        std::future::poll_fn(|cx| {
            match retry.as_mut().poll(cx) {
                std::task::Poll::Ready(Err(DataFlowError::Transfer(message)))=>assert!(message.contains("unconfirmed")),
                other=>panic!("ambiguous preload must not replay: {other:?}"),
            }
            std::task::Poll::Ready(())
        }).await;
        assert_eq!(client.next_operation_id(1).unwrap(),(1u64<<63)+1);
        client.finish_named_request_async("graph",Some("session"),true).await.unwrap();
        assert_eq!(client.cleanup_named_request_id("graph",Some("session")).unwrap(),None);
    });
    client.close();server.join().unwrap();cleanup.join().unwrap();owner_thread.join().unwrap();
}

#[test]
fn request_local_operations_do_not_fragment_under_interleaved_names_and_requests() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner=owner(&socket);
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
    let base=1u64<<63;
    thread::scope(|threads| {
        for request in 1..=8 {
            let client=client.clone();threads.spawn(move || {
                for index in 0..600 {
                    assert_eq!(client.next_operation_id(request).unwrap(),base+index);
                    assert!(client.next_id().unwrap()<base,"names must not consume request IDs");
                }
                let delegated=client.reserve_request_operation_ids(request,4096).unwrap();
                assert_eq!(delegated,base+600);
                assert_eq!(client.next_operation_id(request).unwrap(),delegated+4096);
            });
        }
    });
    let values=std::sync::Mutex::new(Vec::new());
    thread::scope(|threads| {for _ in 0..8 {let client=&client;let values=&values;
        threads.spawn(move || {for _ in 0..100 {values.lock().unwrap().push(client.next_operation_id(9).unwrap());}});
    }});
    let mut values=values.into_inner().unwrap();values.sort_unstable();
    assert_eq!(values,(base..base+800).collect::<Vec<_>>());
    assert!(client.next_operation_id(0).is_err());
    assert!(client.reserve_request_operation_ids(9,0).is_err());
    client.sequence.store(base-1,Ordering::Release);
    assert_eq!(client.next_id().unwrap(),base-1);assert!(client.next_id().is_err());
    client.operation_sequences.lock().get(&9).unwrap().store(u64::MAX,Ordering::Release);
    assert!(client.next_operation_id(9).is_err());
    client.close();owner.join().unwrap();
}

#[test]
fn operation_issuer_is_removed_only_after_original_request_release_ack() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner_thread=owner(&socket);
    let listener=UnixListener::bind(control_socket(&socket)).unwrap();
    let server=thread::spawn(move || {
        let (mut stream,_)=listener.accept().unwrap();
        assert_eq!(line(&mut stream)["request"]["request"],7);
        stream.write_all(b"{\"status\":\"error\",\"kind\":\"busy\",\"message\":\"live grant\"}\n").unwrap();
        assert_eq!(line(&mut stream)["request"]["request"],7);
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"released\":true}}\n").unwrap();
    });
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    let first=client.next_operation_id(7).unwrap();
    let release=||json!({"method":"transfer","request":{"operation":"release_request","owner":client.owner().unwrap(),"request":7}});
    assert!(client.call(release()).is_err());assert_eq!(client.next_operation_id(7).unwrap(),first+1);
    client.call(release()).unwrap();assert!(!client.operation_sequences.lock().contains_key(&7));
    client.close();server.join().unwrap();owner_thread.join().unwrap();
}
fn line(stream: &mut std::os::unix::net::UnixStream) -> Value {
    let mut text = String::new(); BufReader::new(stream).read_line(&mut text).unwrap();
    serde_json::from_str(&text).unwrap()
}

#[test]
fn malformed_release_ack_preserves_operation_identity_and_is_not_retried() {
    for data in [json!(null), json!({}), json!({"released":"true"}), json!({"released":1})] {
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner=owner(&socket);
        let listener=UnixListener::bind(control_socket(&socket)).unwrap();
        let server=thread::spawn(move || {
            let (mut stream,_)=listener.accept().unwrap();
            assert_eq!(line(&mut stream)["request"]["request"],7);
            let mut reply=serde_json::to_vec(&json!({"status":"ok","data":data})).unwrap();
            reply.push(b'\n');stream.write_all(&reply).unwrap();
            // Invalid completion evidence must discard this connection, not
            // replay the mutation or return it to the idle pool.
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
        let first=client.next_operation_id(7).unwrap();
        let result=client.call(json!({"method":"transfer","request":{
            "operation":"release_request","owner":client.owner().unwrap(),"request":7}}));
        assert!(matches!(result,Err(DataFlowError::Invalid(_))),"{result:?}");
        assert_eq!(client.next_operation_id(7).unwrap(),first+1);
        assert!(client.control.idle_count()==0);
        client.close();server.join().unwrap();owner.join().unwrap();
    }
}

#[test]
fn asynchronous_release_ack_is_accepted_without_waiting_for_io() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner=owner(&socket);
    let listener=UnixListener::bind(control_socket(&socket)).unwrap();
    let server=thread::spawn(move || {
        let (mut stream,_)=listener.accept().unwrap();
        assert_eq!(line(&mut stream)["request"]["request"],7);
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"released\":false}}\n").unwrap();
    });
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    client.next_operation_id(7).unwrap();
    assert_eq!(client.call(json!({"method":"transfer","request":{
        "operation":"release_request","owner":client.owner().unwrap(),"request":7}})).unwrap(),json!({"released":false}));
    // MM retains the cancelled request until its real fences finish; local
    // issuance may retire on this valid receipt without delaying the caller.
    assert!(!client.operation_sequences.lock().contains_key(&7));
    client.close();server.join().unwrap();owner.join().unwrap();
}

#[test]
fn persistent_connections_reuse_only_complete_frames_and_preserve_error_kinds() {
    let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("mm"); let owner = owner(&socket);
    let listener = UnixListener::bind(&socket).unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(line(&mut stream), read_request());
        stream.write_all(b"{\"status\":\"error\",\"kind\":\"metadata\",\"message\":\"corrupt schema\"}\n").unwrap();
        assert_eq!(line(&mut stream), read_request());
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"bytes\":[1,2]}}\n").unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    });
    let client = RpcClient::connect(&socket, RpcLimits::default()).unwrap();
    assert!(matches!(client.call(read_request()), Err(DataFlowError::Metadata(_))));
    assert_eq!(client.call(read_request()).unwrap(), json!({"bytes":[1,2]}));
    client.close(); assert!(client.owner().is_err()); assert!(client.call(read_request()).is_err());
    server.join().unwrap(); owner.join().unwrap();
}

#[test]
fn aged_idle_connection_is_replaced_before_sending_a_request() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner=owner(&socket);
    let listener=UnixListener::bind(&socket).unwrap();
    let server=thread::spawn(move || {
        let (mut first,_)=listener.accept().unwrap();
        assert_eq!(line(&mut first),read_request());
        first.write_all(b"{\"status\":\"ok\",\"data\":1}\n").unwrap();
        first.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        assert_eq!(first.read(&mut [0]).unwrap(),0,"aged socket must be closed before reuse");
        let (mut second,_)=listener.accept().unwrap();
        assert_eq!(line(&mut second),read_request());
        second.write_all(b"{\"status\":\"ok\",\"data\":2}\n").unwrap();
    });
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    assert_eq!(client.call(read_request()).unwrap(),json!(1));
    thread::sleep(Duration::from_millis(1100));
    assert_eq!(client.call(read_request()).unwrap(),json!(2));
    client.close();server.join().unwrap();owner.join().unwrap();
}

#[test]
fn remote_admission_busy_roundtrips_without_becoming_local_busy() {
    let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("mm"); let owner = owner(&socket);
    let listener = UnixListener::bind(&socket).unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        for error in [DataFlowError::RemoteBusy("peer capacity".into()), DataFlowError::Busy("local producer".into())] {
            assert_eq!(line(&mut stream), read_request());
            let mut frame = serde_json::to_vec(&crate::protocol::Response::error(&error)).unwrap();
            frame.push(b'\n'); stream.write_all(&frame).unwrap();
        }
    });
    let client = RpcClient::connect(&socket, RpcLimits::default()).unwrap();
    assert!(matches!(client.call(read_request()), Err(DataFlowError::RemoteBusy(_))));
    assert!(matches!(client.call(read_request()), Err(DataFlowError::Busy(_))));
    client.close(); server.join().unwrap(); owner.join().unwrap();
}

#[test]
fn ambiguous_response_is_not_retried_and_connection_is_discarded() {
    let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("mm"); let owner = owner(&socket);
    let listener = UnixListener::bind(&socket).unwrap();
    let server = thread::spawn(move || {
        let (mut first, _) = listener.accept().unwrap(); line(&mut first);
        first.write_all(b"{\"status\":\"ok\",\"data\":").unwrap(); drop(first);
        let (mut next, _) = listener.accept().unwrap(); line(&mut next);
        next.write_all(b"{\"status\":\"ok\",\"data\":2}\n").unwrap();
    });
    let client = RpcClient::connect(&socket, RpcLimits::default()).unwrap();
    assert!(matches!(client.call(read_request()), Err(DataFlowError::Io(_))));
    assert_eq!(client.call(read_request()).unwrap(), json!(2));
    client.close(); server.join().unwrap(); owner.join().unwrap();
}

#[test]
fn control_capacity_is_independent_and_close_wakes_data_waiters() {
    let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("mm"); let owner = owner(&socket);
    let data = UnixListener::bind(&socket).unwrap(); let control = UnixListener::bind(control_socket(&socket)).unwrap();
    let (entered_tx, entered_rx) = mpsc::channel(); let (drain_tx, drain_rx) = mpsc::channel();
    let data_server = thread::spawn(move || {
        let (mut stream, _) = data.accept().unwrap(); line(&mut stream); entered_tx.send(()).unwrap();
        drain_rx.recv().unwrap(); stream.write_all(b"{\"status\":\"ok\",\"data\":true}\n").unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0, "close cannot return an active connection into the idle pool");
    });
    let control_server = thread::spawn(move || {
        let (mut stream, _) = control.accept().unwrap(); assert_eq!(line(&mut stream)["method"], "health");
        stream.write_all(b"{\"status\":\"ok\",\"data\":true}\n").unwrap();
        assert_eq!(line(&mut stream)["request"]["operation"], "retire_native_operations");
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"reclaimed\":1}}\n").unwrap();
    });
    let client = Arc::new(RpcClient::connect(&socket, RpcLimits {data_connections:1,..RpcLimits::default()}).unwrap());
    let active = {let client = client.clone(); thread::spawn(move || client.call(read_request()))};
    entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let waiting = {let client = client.clone(); thread::spawn(move || client.call(read_request()))};
    assert_eq!(client.call(json!({"method":"health"})).unwrap(), json!(true));
    assert_eq!(client.call(json!({"method":"transfer","request":{"operation":"retire_native_operations",
        "owner":client.owner().unwrap(),"request":1,"operations":[9]}})).unwrap(),json!({"reclaimed":1}));
    client.close(); assert!(matches!(waiting.join().unwrap(), Err(DataFlowError::Stopping)));
    drain_tx.send(()).unwrap(); assert_eq!(active.join().unwrap().unwrap(), json!(true));
    assert!(client.data.idle_count()==0);
    data_server.join().unwrap(); control_server.join().unwrap(); owner.join().unwrap();
}

#[test]
fn borrowed_route_preserves_nested_validation_and_wire_values() {
    let requests = [
        read_request(),
        json!({"method":"transfer","request":{"operation":"release_request","owner":{"epoch":1,"id":1},"request":7}}),
        json!({"method":"initialize","resource":"资源\\r","component":"c","page_id":u64::MAX,"pool":"p","bytes":[0,255]}),
        json!({"method":"health","extra":true}),
        json!({"method":"transfer","request":{"operation":"release_request","owner":{"epoch":1,"id":1},"request":"7"}}),
        json!({"method":"initialize","resource":"r","component":"c","page_id":1,"pool":"p","bytes":[256]}),
    ];
    for request in requests {
        let original = serde_json::to_vec(&request).unwrap();
        let old = serde_json::from_value::<ServiceRequest>(request.clone());
        let new = ServiceRequest::deserialize(&request);
        match (old,new) {
            (Ok(a),Ok(b)) => assert_eq!(a.is_control(),b.is_control()),
            (Err(a),Err(b)) => assert_eq!(a.to_string(),b.to_string()),
            _ => panic!("routing validation changed: {request}"),
        }
        assert_eq!(serde_json::to_vec(&request).unwrap(),original);
    }
}

#[test]
fn fragmented_large_reply_and_delimiter_only_read_preserve_connection() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner=owner(&socket);
    let listener=UnixListener::bind(&socket).unwrap();
    let data="界".repeat(32768);
    let expected=data.clone();
    let server=thread::spawn(move || {
        let (mut stream,_)=listener.accept().unwrap();
        assert_eq!(line(&mut stream),read_request());
        let reply=serde_json::to_vec(&json!({"status":"ok","data":data})).unwrap();
        for chunk in reply.chunks(8191) {stream.write_all(chunk).unwrap();}
        stream.write_all(b"\n").unwrap();
        assert_eq!(line(&mut stream),read_request());
        stream.write_all(b"{\"status\":\"ok\",\"data\":null}\n").unwrap();
    });
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    assert_eq!(client.call(read_request()).unwrap(),json!(expected));
    assert_eq!(client.call(read_request()).unwrap(),Value::Null);
    client.close();server.join().unwrap();owner.join().unwrap();
}

#[test]
#[ignore = "explicit release-mode request routing benchmark"]
fn benchmark_borrowed_route() {
    use std::hint::black_box;
    let request=json!({"method":"initialize","resource":"r","component":"c","page_id":1,"pool":"p","bytes":vec![123u8;131072]});
    for sample in 0..20 {
        let mut times=[0u128;2];
        for variant in [sample%2,1-sample%2] {
            let start=Instant::now();
            for _ in 0..10 {
                let route=if variant==0 {serde_json::from_value::<ServiceRequest>(black_box(request.clone())).unwrap()}
                    else {ServiceRequest::deserialize(black_box(&request)).unwrap()};
                black_box(route);
            }
            times[variant]=start.elapsed().as_nanos()/10;
        }
        println!("route_sample={sample} clone_ns={} borrowed_ns={}",times[0],times[1]);
    }
}

#[test]
fn async_named_admission_c32_cancellation_waits_for_begin_without_blocking_workers() {
    named_admission_cancellation(false);
}
#[test]
fn dropped_named_admission_observer_c32_cancellation_still_drains() {
    named_admission_cancellation(true);
}
fn named_admission_cancellation(drop_first:bool) {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner=owner(&socket);
    let data=UnixListener::bind(&socket).unwrap();let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let (started,begin_seen)=mpsc::channel();let (release,proceed)=mpsc::channel();
    let server=thread::spawn(move || {
        let (mut stream,_)=data.accept().unwrap();
        let begin=line(&mut stream);assert_eq!(begin["request"]["operation"],"begin_request");
        started.send(()).unwrap();proceed.recv_timeout(Duration::from_secs(3)).unwrap();
        stream.write_all(b"{\"status\":\"ok\",\"data\":{}}\n").unwrap();
        let (mut cancel,_)=control.accept().unwrap();
        assert_eq!(line(&mut cancel)["request"]["operation"],"cancel_request");
        cancel.write_all(b"{\"status\":\"ok\",\"data\":{\"cancelled\":true}}\n").unwrap();
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
    let (finished,results)=mpsc::channel();
    let first=client.clone();let first_done=finished.clone();
    let (drop_signal,drop_wait)=omni_native_runtime::promise::promise();
    omni_native_runtime::task::Task::spawn_background(async move {
        use std::future::Future;
        let mut admission=Box::pin(first.begin_named_request_async("request",Some("session")));
        let mut drop_wait=Box::pin(drop_wait);
        let result=std::future::poll_fn(|cx| {
            if drop_first && drop_wait.as_mut().poll(cx).is_ready() {
                return std::task::Poll::Ready(Ok(0));
            }
            admission.as_mut().poll(cx)
        }).await;
        drop(admission);
        first_done.send(result).unwrap();
    });
    begin_seen.recv_timeout(Duration::from_secs(2)).unwrap();
    if drop_first {
        // Drop only after the daemon has accepted the original wire request.
        drop_signal.resolve(());
        assert_eq!(results.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),0);
    }
    for _ in 0..31 {
        let client=client.clone();let finished=finished.clone();
        omni_native_runtime::task::Task::spawn_background(async move {
            finished.send(client.begin_named_request_async("request",Some("session")).await).unwrap();
        });
    }
    let (cancelled,cancel_done)=mpsc::channel();let cancel=client.clone();
    omni_native_runtime::task::Task::spawn_background(async move {
        cancelled.send(cancel.cancel_named_request_async("request",Some("session")).await).unwrap();
    });
    // The other 31 callers observe the local fence before the first RPC replies.
    for _ in 0..31 {assert!(matches!(results.recv_timeout(Duration::from_secs(2)).unwrap(),Err(DataFlowError::Stale(_))));}
    assert!(cancel_done.try_recv().is_err());
    assert!(matches!(client.resolve_named_request("request",Some("session")),Err(DataFlowError::Cancelled)));
    assert!(matches!(client.resolve_named_request("unknown",Some("session")),Err(DataFlowError::NotFound(_))));
    release.send(()).unwrap();
    if !drop_first {assert_eq!(results.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),1);}
    assert_eq!(cancel_done.recv_timeout(Duration::from_secs(2)).unwrap().unwrap()["cancelled"],true);
    assert!(matches!(client.resolve_named_request("request",Some("session")),Err(DataFlowError::Cancelled)));
    client.close();server.join().unwrap();owner.join().unwrap();
}


#[test]
fn startup_registration_waits_for_completion_beyond_framing_deadline() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner_thread=owner(&socket);
    let listener=UnixListener::bind(&socket).unwrap();
    let server=thread::spawn(move || {
        let (mut stream,_)=listener.accept().unwrap();
        assert_eq!(line(&mut stream)["method"],"register");
        thread::sleep(Duration::from_millis(250));
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"registered\":true}}\n").unwrap();
    });
    let client=RpcClient::connect(&socket,RpcLimits {framing_timeout:Duration::from_millis(100),..RpcLimits::default()}).unwrap();
    let response=client.call(json!({"method":"register","request":{"owner":client.owner().unwrap(),"request":1,
        "resources":[],"pools":[{"config":{"name":"host","slots":1,"page_bytes":64,"storage":{"medium":"host"}},"domain":"global"}]}})).unwrap();
    assert_eq!(response["registered"],true);
    client.close();server.join().unwrap();owner_thread.join().unwrap();
}

#[test]
fn startup_registration_silent_peer_reports_ambiguous_deadline() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner_thread=owner(&socket);
    let listener=UnixListener::bind(&socket).unwrap();
    let server=thread::spawn(move || {
        let (mut stream,_)=listener.accept().unwrap();assert_eq!(line(&mut stream)["method"],"register");
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut eof=String::new();assert_eq!(BufReader::new(&mut stream).read_line(&mut eof).unwrap(),0);
    });
    let client=RpcClient::connect(&socket,RpcLimits {framing_timeout:Duration::from_millis(50),
        registration_timeout:Duration::from_millis(150),..RpcLimits::default()}).unwrap();
    let error=client.call(json!({"method":"register","request":{"owner":client.owner().unwrap(),"request":1,
        "resources":[],"pools":[{"config":{"name":"host","slots":1,"page_bytes":64,"storage":{"medium":"host"}},"domain":"global"}]}})).unwrap_err();
    assert!(error.to_string().contains("submission may be ambiguous"));
    assert!(error.to_string().contains("physical completion is not confirmed"));
    client.close();server.join().unwrap();owner_thread.join().unwrap();
}

#[test]
fn named_release_preserves_explicit_cancel_only_until_physical_retirement() {
    for cancel in [false,true] {
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner=owner(&socket);
        let data=UnixListener::bind(&socket).unwrap();let control=UnixListener::bind(control_socket(&socket)).unwrap();
        let (started,release_seen)=mpsc::channel();let (release,proceed)=mpsc::channel();
        let server=thread::spawn(move || {
            let (mut stream,_)=data.accept().unwrap();
            assert_eq!(line(&mut stream)["request"]["operation"],"begin_request");
            stream.write_all(b"{\"status\":\"ok\",\"data\":{}}\n").unwrap();
            let (mut stream,_)=control.accept().unwrap();
            assert_eq!(line(&mut stream)["request"]["operation"],"release_request");
            started.send(()).unwrap();proceed.recv_timeout(Duration::from_secs(3)).unwrap();
            stream.write_all(b"{\"status\":\"ok\",\"data\":{\"released\":true}}\n").unwrap();
        });
        let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
        let id=client.begin_named_request("request",Some("session")).unwrap();
        assert_eq!(client.resolve_named_request("request",Some("session")).unwrap(),id);
        let (finished,done)=mpsc::channel();let retiring=client.clone();
        omni_native_runtime::task::Task::spawn_background(async move {
            finished.send(retiring.end_named_request_async("request",Some("session"),cancel).await).unwrap();
        });
        release_seen.recv_timeout(Duration::from_secs(2)).unwrap();
        let failure=client.resolve_named_request("request",Some("session")).unwrap_err();
        if cancel {assert!(matches!(failure,DataFlowError::Cancelled));}
        else {assert!(matches!(failure,DataFlowError::NotFound(_)));}
        assert_eq!(client.cleanup_named_request_id("request",Some("session")).unwrap(),Some(id));
        assert!(done.try_recv().is_err());
        release.send(()).unwrap();
        assert_eq!(done.recv_timeout(Duration::from_secs(2)).unwrap().unwrap()["released"],true);
        assert!(matches!(client.resolve_named_request("request",Some("session")),Err(DataFlowError::NotFound(_))));
        assert_eq!(client.cleanup_named_request_id("request",Some("session")).unwrap(),None);
        client.close();server.join().unwrap();owner.join().unwrap();
    }
}

#[test]
fn wait_disconnect_distinguishes_original_peer_loss_from_local_close() {
    for local_close in [false,true] {
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let listener=UnixListener::bind(owner_socket(&socket)).unwrap();
        let (release,proceed)=mpsc::channel();
        let server=thread::spawn(move || {
            let (mut stream,_)=listener.accept().unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            proceed.recv_timeout(Duration::from_secs(5)).unwrap();
            drop(stream);
        });
        let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
        let waiter=client.clone();let (done,result)=mpsc::channel();
        omni_native_runtime::task::Task::spawn_background(async move {
            done.send(waiter.wait_disconnect_async().await).unwrap();
        });
        // Unrelated failed request IO cannot complete the owner observer.
        assert!(client.call(json!({"method":"health"})).is_err());
        assert!(result.try_recv().is_err());
        if local_close {client.close();}
        else {release.send(()).unwrap();}
        assert_eq!(result.recv_timeout(Duration::from_secs(3)).unwrap().unwrap(),!local_close);
        if local_close {
            assert!(!omni_native_runtime::task::block_on(client.wait_disconnect_async()).unwrap());
            release.send(()).unwrap();
        }
        client.close();server.join().unwrap();
    }
}

#[test]
fn multiplex_observations_preserve_pending_receipts_and_original_identity() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner_thread=owner(&socket);
    let data=UnixListener::bind(&socket).unwrap();
    let observations=UnixListener::bind(observation_socket(&socket)).unwrap();
    let data_server=thread::spawn(move || {
        let (mut stream,_)=data.accept().unwrap();
        let request=line(&mut stream);
        assert_eq!(request["request"]["operation"],"producer_layout");
        stream.write_all(b"{\"status\":\"error\",\"kind\":\"busy\",\"message\":\"pending allocation\"}\n").unwrap();
    });
    let server=thread::spawn(move || {
        // All snapshots share the native multiplex connection.
        let mut peer=crate::sdk::observation_test_peer::Peer::accept(observations);

        for method in ["observe_operations","observe_request_release","observe_tensor_producer"] {
            for ready in [false,true] {
                let request=peer.request();
                assert_eq!(request["method"],method);
                let expected_wait_ms = if method == "observe_request_release" { 1000 } else { 0 };
                assert_eq!(request["wait_ms"],expected_wait_ms);
                assert_eq!(request["owner"],json!({"epoch":1,"id":1}));
                assert_eq!(request["request"],7);
                let data=match method {
                    "observe_operations"=>{
                        assert_eq!(request["operations"],json!([9]));
                        assert_eq!(request["native_completion"],false);
                        json!({"operations":[{"operation":9,"status":if ready {json!({"state":"native_read","cancel_requested":false})} else {json!({"state":"queued"})}}]})
                    },
                    "observe_request_release"=>json!({"released":ready}),
                    _=>{
                        assert_eq!(request["operation"],9);
                        if ready {json!({"views":[{"slot":3}]})} else {json!({"views":null})}
                    },
                };
                peer.reply(json!({"status":"ok","data":data}));
            }
        }
    });
    let client=RpcClient::connect(&socket,RpcLimits {data_connections:1,..RpcLimits::default()}).unwrap();
    let token=client.owner().unwrap();
    omni_native_runtime::task::block_on(async {
        // A pending snapshot remains pending. Re-observation targets
        // exactly the original ledger entry, without replaying its mutation.
        let mut pending=client.observe_operations_async(token,7,&[9]).await.unwrap();
        assert!(crate::sdk::operations::operation_status(&mut pending,9).unwrap().is_pending());
        let mut ready=client.observe_operations_async(token,7,&[9]).await.unwrap();
        assert!(crate::sdk::operations::operation_status(&mut ready,9).unwrap().is_ready());
        assert_eq!(client.observe_request_release_async(token,7).await.unwrap()["released"],false);
        assert_eq!(client.observe_request_release_async(token,7).await.unwrap()["released"],true);
        assert_eq!(client.tensor_producer_layout_async(token,7,9).await.unwrap()["views"],json!([{"slot":3}]));
    });
    client.close();server.join().unwrap();data_server.join().unwrap();owner_thread.join().unwrap();
}

#[test]
fn malformed_observation_reply_closes_original_channel_without_reconnect() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");let owner_thread=owner(&socket);
    let listener=UnixListener::bind(observation_socket(&socket)).unwrap();
    let retained_listener=listener.try_clone().unwrap();
    let (closed,closed_seen)=mpsc::channel();let (checked,check_done)=mpsc::channel();
    let server=thread::spawn(move || {
        let mut peer=crate::sdk::observation_test_peer::Peer::accept(listener);
        let request=peer.request();
        assert_eq!(request["method"],"observe_operations");
        assert_eq!(request["request"],7);assert_eq!(request["operations"],json!([9]));
        // The native frame is valid, but its domain reply variant is invalid.
        peer.reply(json!({"status":"unknown_reply_variant","data":{}}));
        assert!(peer.request_optional().is_none(),"malformed domain reply must close its original channel");
        closed.send(()).unwrap();
        check_done.recv_timeout(Duration::from_secs(5)).unwrap();
        retained_listener.set_nonblocking(true).unwrap();
        assert!(matches!(retained_listener.accept(),Err(error) if error.kind()==std::io::ErrorKind::WouldBlock),
            "failed observation channel must not reconnect or replay");
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
    let token=client.owner().unwrap();
    let error=omni_native_runtime::task::block_on(client.observe_operations_async(token,7,&[9])).unwrap_err();
    assert!(matches!(error,DataFlowError::Protocol(_)),"{error:?}");
    closed_seen.recv_timeout(Duration::from_secs(5)).unwrap();
    let retry=client.clone();
    let result=omni_native_runtime::task::block_on(omni_native_runtime::io::submit(async move {
        omni_native_runtime::io::timeout(Duration::from_secs(2),retry.observe_operations_async(token,7,&[9])).await
    }).unwrap()).unwrap();
    assert!(result.expect("retry must fail locally without awaiting a new peer").is_err());
    checked.send(()).unwrap();
    client.close();server.join().unwrap();owner_thread.join().unwrap();
}

#[test]
fn rpc_progress_rejects_invalid_request_before_transport_submission() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner_thread=owner(&socket);
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    // The existing unit Health variant accepts unused fields; preserve that
    // wire compatibility instead of using a valid request as a rejection case.
    assert!(ServiceRequest::deserialize(&json!({"method":"health","extra":true})).is_ok());
    let invalid=json!({"method":"__invalid_rpc_method__"});
    assert!(ServiceRequest::deserialize(&invalid).is_err());
    let result=omni_native_runtime::task::block_on(client.call_observed_async(invalid));
    assert_eq!(result.progress,RpcCallProgress::NotSubmitted);
    assert!(result.result.is_err());
    client.close();owner_thread.join().unwrap();
}

#[test]
fn rpc_progress_distinguishes_lost_reply_from_decoded_server_error() {
    // A decoded server error is transport evidence only; it is deliberately
    // not named Settled/Drained and cannot authorize resource retirement.
    for (reply,expected,success) in [
        (None,RpcCallProgress::Submitted,false),
        (Some(b"not-json\n".as_slice()),RpcCallProgress::Submitted,false),
        (Some(b"{\"status\":\"error\",\"kind\":\"invalid\",\"message\":\"rejected\"}\n".as_slice()),RpcCallProgress::ReplyDecoded,false),
        (Some(b"{\"status\":\"ok\",\"data\":7}\n".as_slice()),RpcCallProgress::ReplyDecoded,true),
    ] {
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let owner_thread=owner(&socket);
        let data=UnixListener::bind(&socket).unwrap();
        let server=thread::spawn(move || {
            let (mut stream,_)=data.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            assert_eq!(line(&mut stream),read_request());
            if let Some(reply)=reply {stream.write_all(reply).unwrap();}
        });
        let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
        let result=omni_native_runtime::task::block_on(client.call_observed_async(read_request()));
        assert_eq!(result.progress,expected);
        assert_eq!(result.result.is_ok(),success);
        client.close();server.join().unwrap();owner_thread.join().unwrap();
    }
}

#[test]
fn unbounded_async_transfer_waits_route_to_multiplex_observation_lane() {
    for op in [
        "prepare_resources",
        "prepare_checkpoint_resources",
        "acquire_checkpoint_staging",
        "next_checkpoint_staging",
        "wait_serving_drained",
    ] {
        let req = json!({
            "method": "transfer",
            "request": {
                "operation": op,
                "owner": {"epoch": 1, "id": 1},
                "request": 1,
            }
        });
        let route = fast_route(&req).expect("expected fast_route match");
        assert!(route.observation, "{op} must route to observation lane");
        assert!(!route.control, "{op} must not consume control lane");
    }
}

#[path="control_lane_tests.rs"]
mod control_lane_tests;
