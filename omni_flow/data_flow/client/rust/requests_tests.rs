use super::*;
use crate::service::protocol::{owner_socket,control_socket,observation_socket};
use super::super::RpcLimits;
use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,
    sync::{Arc,atomic::{AtomicUsize,Ordering}},thread,time::Duration};

fn admitted(id:u64)->NamedRequest {
    NamedRequest {id,ready:true,closing:false,pending:false,cancelled:false,publication_owner:None,
        release_started:false,release_submitted:false,children:Vec::new(),children_sealed:false,ephemeral_child_high:None,ephemeral_parent:None,child_batches:Default::default(),preloads:Default::default(),peer_subscribers:Default::default(),early_kv_prefetch:None}
}

#[test]
fn lost_release_ack_joins_original_retirement_without_replaying_mutation() {
    for submit_only_first in [false,true] {
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
        let control=UnixListener::bind(control_socket(&socket)).unwrap();
        let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
        let owner_thread=thread::spawn(move|| {
            let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let release_thread=thread::spawn(move|| {
            let (stream,_)=control.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut line=String::new();BufReader::new(stream).read_line(&mut line).unwrap();
            let wire:Value=serde_json::from_str(&line).unwrap();
            assert_eq!(wire["request"]["operation"],"release_request");
            assert_eq!(wire["request"]["request"],7);
            // Model an executed release whose reply is lost. No second mutation
            // is served; all following calls must use the observation channel.
        });
        let observed=Arc::new(AtomicUsize::new(0));let count=observed.clone();
        let observation_thread=thread::spawn(move|| {
            let mut peer=crate::sdk::observation_test_peer::Peer::accept(observation);

            for released in [false,true,true] {
                let wire=peer.request();
                assert_eq!(wire["method"],"observe_request_release");assert_eq!(wire["request"],7);
                count.fetch_add(1,Ordering::Release);
                peer.reply(json!({"status":"ok","data":{"released":released}}));
            }
        });
        let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
        let identity=key("request",Some("session")).unwrap();
        client.requests.lock().insert(identity.clone(),admitted(7));
        omni_native_runtime::task::block_on(async {
            if submit_only_first {
                assert!(client.end_named_request_async("request",Some("session"),false).await.is_err());
                assert_eq!(observed.load(Ordering::Acquire),0);
                assert!(client.requests.lock()[&identity].release_started);
                assert_eq!(client.finish_named_request_async("request",Some("session"),false).await.unwrap()["released"],true);
            } else {
                assert!(client.finish_named_request_async("request",Some("session"),false).await.is_err());
            }
            assert_eq!(observed.load(Ordering::Acquire),2);
            assert_eq!(client.cleanup_named_request_id("request",Some("session")).unwrap(),None);
            assert_eq!(client.finish_named_request_async("request",Some("session"),false).await.unwrap()["already_closed"],true);
            // A delayed operation with the old captured identity cannot mark or
            // release a successor, even when the external names are identical.
            client.requests.lock().insert(identity.clone(),admitted(8));
            assert_eq!(client.finish_named_request_generation_async("request",Some("session"),7,true).await.unwrap()["already_closed"],true);
            assert_eq!(client.release_named_generation_async(&identity,client.owner().unwrap(),7).await.unwrap()["released"],true);
            let requests=client.requests.lock();let successor=&requests[&identity];
            assert!(!successor.closing && !successor.release_started);
        });
        client.close();owner_thread.join().unwrap();release_thread.join().unwrap();observation_thread.join().unwrap();
    }
}

#[test]
fn decoded_release_rejection_preserves_original_error_and_allows_retry() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
    let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let owner_thread=thread::spawn(move|| {
        let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let release_thread=thread::spawn(move|| {
        let (mut stream,_)=control.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut reader=BufReader::new(stream.try_clone().unwrap());
        let mut first=String::new();reader.read_line(&mut first).unwrap();
        let wire1:Value=serde_json::from_str(&first).unwrap();
        assert_eq!(wire1["request"]["operation"],"release_request");
        assert_eq!(wire1["request"]["verify_global_integrity"],true);
        writeln!(stream,"{}",json!({"status":"error","kind":"busy","message":"request has unretired global_param producer"})).unwrap();
        let mut second=String::new();reader.read_line(&mut second).unwrap();
        let wire2:Value=serde_json::from_str(&second).unwrap();
        assert_eq!(wire2["request"]["operation"],"release_request");
        assert_eq!(wire2["request"]["request"],7);
        writeln!(stream,"{}",json!({"status":"ok","data":{"released":true}})).unwrap();
    });
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    let identity=key("request",Some("session")).unwrap();
    client.requests.lock().insert(identity.clone(),admitted(7));
    omni_native_runtime::task::block_on(async {
        let err=client.finish_named_request_with_integrity_async("request",Some("session"),false,true).await.unwrap_err();
        assert!(matches!(err,DataFlowError::Busy(ref message) if message.contains("unretired global_param producer")),"unexpected error: {err:?}");
        assert!(!client.requests.lock()[&identity].release_started,"decoded rejection must clear release_started for retry");
        assert_eq!(client.finish_named_request_with_integrity_async("request",Some("session"),false,true).await.unwrap()["released"],true);
        assert_eq!(client.cleanup_named_request_id("request",Some("session")).unwrap(),None);
    });
    client.close();owner_thread.join().unwrap();release_thread.join().unwrap();
}

#[test]
fn concurrent_finish_waits_for_inflight_release_submission_instead_of_observing_unsubmitted() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
    let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let owner_thread=thread::spawn(move|| {
        let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let release_entered=Arc::new(std::sync::Barrier::new(2));
    let release_continue=Arc::new(std::sync::Barrier::new(2));
    let entered_peer=release_entered.clone();
    let continue_peer=release_continue.clone();
    let control_thread=thread::spawn(move|| {
        let (mut stream,_)=control.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut reader=BufReader::new(stream.try_clone().unwrap());
        let mut line=String::new();reader.read_line(&mut line).unwrap();
        let wire:Value=serde_json::from_str(&line).unwrap();
        assert_eq!(wire["request"]["operation"],"release_request");
        // Hold release_request in-flight (simulating async preload integrity wait
        // before MM sets record.releasing = true). A concurrent caller must wait
        // locally instead of sending observe_request_release prematurely.
        entered_peer.wait();
        continue_peer.wait();
        writeln!(stream,"{}",json!({"status":"ok","data":{"released":true}})).unwrap();
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
    let identity=key("request",Some("session")).unwrap();
    client.requests.lock().insert(identity,admitted(7));
    let first_client=client.clone();
    let first=thread::spawn(move|| {
        omni_native_runtime::task::block_on(first_client.finish_named_request_with_integrity_async("request",Some("session"),false,true)).unwrap()
    });
    release_entered.wait();
    let second_client=client.clone();
    let second=thread::spawn(move|| {
        omni_native_runtime::task::block_on(second_client.finish_named_request_with_integrity_async("request",Some("session"),false,true)).unwrap()
    });
    thread::sleep(Duration::from_millis(50));
    assert!(!second.is_finished(),"concurrent finish must wait while release_request is still in flight");
    release_continue.wait();
    assert_eq!(first.join().unwrap()["released"],true);
    assert_eq!(second.join().unwrap()["released"],true);
    client.close();owner_thread.join().unwrap();control_thread.join().unwrap();
}

#[test]
fn closing_waiter_does_not_fence_a_same_name_successor_or_its_children() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
    let owner_thread=thread::spawn(move|| {
        let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    let identity=key("request",Some("session")).unwrap();
    let child=key("child",Some("child-session")).unwrap();
    let mut original=admitted(7);original.ready=false;original.pending=true;
    client.requests.lock().insert(identity.clone(),original);
    let mut waiter=Box::pin(client.closing_named_request_id_async("request",Some("session"),true));
    let mut context=std::task::Context::from_waker(std::task::Waker::noop());
    assert!(std::future::Future::poll(waiter.as_mut(),&mut context).is_pending());
    // Admission completes, another cleanup observer retires the old generation,
    // and a caller admits a successor before this waiter is scheduled again.
    let mut successor=admitted(8);successor.children.push(child.clone());
    client.requests.lock().insert(identity.clone(),successor);
    client.requests.lock().insert(child.clone(),admitted(9));
    client.requests_changed.notify_waiters();
    assert!(matches!(std::future::Future::poll(waiter.as_mut(),&mut context),
        std::task::Poll::Ready(Ok(None))));
    let requests=client.requests.lock();
    assert!(!requests[&identity].closing && !requests[&identity].cancelled);
    assert!(!requests[&child].closing && !requests[&child].cancelled);
    drop(requests);drop(waiter);client.close();owner_thread.join().unwrap();
}

#[test]
fn delayed_family_cleanup_cannot_cancel_a_reused_child_alias() {
    for cancel in [false,true] {
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
        let owner_thread=thread::spawn(move|| {
            let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
        let parent=key("parent",Some("session")).unwrap();
        let first=key("first",Some("child-session")).unwrap();
        let second=key("second",Some("child-session")).unwrap();
        let mut family=admitted(6);family.children=vec![first.clone(),second.clone()];
        family.child_batches.insert(1,vec![(7,"first".into(),"child-session".into()),(8,"second".into(),"child-session".into())]);
        let mut preparing=admitted(7);preparing.pending=true;
        {
            let mut requests=client.requests.lock();
            requests.insert(parent.clone(),family);
            requests.insert(first.clone(),preparing);
            requests.insert(second.clone(),admitted(8));
        }
        let mut cleanup=Box::pin(client.finish_named_children_async("parent",Some("session"),cancel));
        let mut context=std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(cleanup.as_mut(),&mut context).is_pending());
        assert!(matches!(omni_native_runtime::task::block_on(client.begin_named_child_batch_owned(
            "parent",Some("session"),2,vec!["session".into();1])),Err(DataFlowError::Stale(_))),
            "a late batch must not escape the cleanup snapshot");
        assert_eq!(client.requests.lock()[&parent].children.len(),2);
        assert_eq!(client.resolve_named_request("parent",Some("session")).unwrap(),6,
            "finishing children must not fence ordinary parent work");
        // Another observer has physically retired the original parent and its
        // family. The old cleanup is still parked on the first child; the old
        // second alias is now available for an unrelated, newly admitted scope.
        {
            let mut requests=client.requests.lock();
            remove_family(&mut requests,&parent,6);
            let mut successor=admitted(9);successor.pending=true;
            requests.insert(second.clone(),successor);
        }
        client.requests_changed.notify_waiters();
        let outcome=std::future::Future::poll(cleanup.as_mut(),&mut context);
        let requests=client.requests.lock();
        assert!(!requests[&second].closing && !requests[&second].cancelled,
            "old family cleanup fenced the successor of a retired child");
        assert!(matches!(outcome,std::task::Poll::Ready(Ok(()))));
        drop(requests);drop(cleanup);client.close();owner_thread.join().unwrap();
    }
}

#[test]
fn unnamed_release_ack_loss_still_observes_physical_retirement() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
    let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
    let owner_thread=thread::spawn(move|| {
        let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let release_thread=thread::spawn(move|| {
        let (stream,_)=control.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut line=String::new();BufReader::new(stream).read_line(&mut line).unwrap();
        let wire:Value=serde_json::from_str(&line).unwrap();
        assert_eq!(wire["request"]["operation"],"release_request");
        assert_eq!(wire["request"]["request"],7);
        // The accepted release has no ACK. Retirement can only be established
        // by the observation channel; the release mutation is never replayed.
    });
    let observed=Arc::new(AtomicUsize::new(0));let count=observed.clone();
    let observation_thread=thread::spawn(move|| {
        let mut peer=crate::sdk::observation_test_peer::Peer::accept(observation);

        for released in [false,true] {
            let wire=peer.request();
            assert_eq!(wire["method"],"observe_request_release");
            assert_eq!(wire["owner"],json!({"epoch":1,"id":1}));
            assert_eq!(wire["request"],7);
            count.fetch_add(1,Ordering::Release);
            peer.reply(json!({"status":"ok","data":{"released":released}}));
        }
    });
    let client=RpcClient::connect(&socket,RpcLimits::default()).unwrap();
    assert!(omni_native_runtime::task::block_on(client.release_request_and_wait_async(7)).is_err(),
        "physical completion must not erase the lost mutation ACK error");
    assert_eq!(observed.load(Ordering::Acquire),2,"release returned before observing original retirement");
    client.close();owner_thread.join().unwrap();release_thread.join().unwrap();observation_thread.join().unwrap();
}

#[test]
fn preload_destinations_submit_together_and_failure_signals_original_request_before_join() {
    use std::sync::atomic::AtomicBool;
    fn wait(flag:&AtomicBool) {
        let deadline=std::time::Instant::now()+Duration::from_secs(5);
        while !flag.load(Ordering::Acquire) {
            assert!(std::time::Instant::now()<deadline,"preload sibling/cancel did not progress");
            thread::sleep(Duration::from_millis(1));
        }
    }
    fn accept(listener:&UnixListener)->std::os::unix::net::UnixStream {
        listener.set_nonblocking(true).unwrap();
        let deadline=std::time::Instant::now()+Duration::from_secs(5);
        loop {match listener.accept() {
            Ok((stream,_))=>{stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();return stream},
            Err(error) if error.kind()==std::io::ErrorKind::WouldBlock=>{
                assert!(std::time::Instant::now()<deadline,"preload connection missing");
                thread::sleep(Duration::from_millis(1));
            },Err(error)=>panic!("{error}"),
        }}
    }
    for (lost_cancel_ack,operation_failure) in [(false,false),(true,false),(false,true),(true,true)] {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
    let data=UnixListener::bind(&socket).unwrap();
    let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let owner_thread=thread::spawn(move|| {
        let mut stream=accept(&owner);
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let entered=Arc::new(AtomicBool::new(false));let cancelled=Arc::new(AtomicBool::new(false));
    let signal=cancelled.clone();
    let control_thread=thread::spawn(move|| {
        let mut stream=accept(&control);let mut line=String::new();
        BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
        let wire:Value=serde_json::from_str(&line).unwrap();
        assert_eq!(wire["request"]["operation"],"cancel_request");
        assert_eq!(wire["request"]["request"],7);
        signal.store(true,Ordering::Release);
        if !lost_cancel_ack {writeln!(stream,"{}",json!({"status":"ok","data":{"cancelled":true}})).unwrap();}
    });
    let (started,signal)=(entered.clone(),cancelled.clone());
    let data_thread=thread::spawn(move|| {
        let mut peers=Vec::new();
        for _ in 0..2 {
            let mut stream=accept(&data);let (started,signal)=(started.clone(),signal.clone());
            peers.push(thread::spawn(move|| {
                let mut line=String::new();BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
                let wire:Value=serde_json::from_str(&line).unwrap();
                assert_eq!(wire["request"]["operation"],"submit_preload");
                assert_eq!(wire["request"]["request"],7);
                let reply=if wire["request"]["target"]["endpoint"]=="127.0.0.1:1234" {
                    wait(&started);
                    if operation_failure {
                        json!({"status":"ok","data":{"operations":[{"operation":wire["request"]["preload_operation"],
                            "status":{"state":"failed","quarantined":false,"error":"injected destination rejection"}}]}})
                    } else {json!({"status":"error","kind":"invalid","message":"injected destination rejection"})}
                } else {
                    started.store(true,Ordering::Release);wait(&signal);
                    json!({"status":"ok","data":{"operations":[{"operation":wire["request"]["preload_operation"],"status":{"state":"queued"}}]}})
                };
                writeln!(stream,"{reply}").unwrap();
            }));
        }
        for peer in peers {peer.join().unwrap();}
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits {data_connections:2,..RpcLimits::default()}).unwrap());
    client.requests.lock().insert(key("request",Some("session")).unwrap(),admitted(7));
    let subscribers=json!({"kv":[
        {"role":"target","memory_manager":{"ip":"127.0.0.1","port":1234}},
        {"role":"target","memory_manager":{"ip":"127.0.0.1","port":1235}}]});
    let error=omni_native_runtime::task::block_on(client.preload_named_subscribers(
        "request","session","model","v1","",subscribers)).unwrap_err();
    assert!(error.to_string().contains("injected destination rejection"),"{error}");
    assert_eq!(error.to_string().contains("preload cancellation unconfirmed"),lost_cancel_ack);
    assert!(entered.load(Ordering::Acquire) && cancelled.load(Ordering::Acquire));
    // Cancellation is not retirement: cleanup must still find the same owner.
    assert_eq!(client.cleanup_named_request_id("request",Some("session")).unwrap(),Some(7));
    assert!(client.requests.lock()[&key("request",Some("session")).unwrap()].cancelled);
    client.close();owner_thread.join().unwrap();control_thread.join().unwrap();data_thread.join().unwrap();
    }
}

#[test]
fn preload_routing_groups_parameters_but_preserves_physical_placement() {
    let endpoint=json!({"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":2345}});
    let mut cold=endpoint.clone();cold["preload_placement"]=json!("below_l1");
    let routing=json!({"b":[endpoint.clone(),endpoint.clone()],"a":[endpoint.clone(),cold]});
    let targets=preload_subscriber_targets(&routing,"fixture","v1","").unwrap();
    assert_eq!(targets.len(),2);
    let highest=targets.iter().find(|(_,target)|target.placement==crate::global_param::transfers::PreloadPlacement::Highest).unwrap();
    assert_eq!(highest.1.parameters,vec!["fixture:a","fixture:b"]);
    let cold=targets.iter().find(|(_,target)|target.placement==crate::global_param::transfers::PreloadPlacement::BelowL1).unwrap();
    assert_eq!(cold.1.parameters,vec!["fixture:a"]);
    assert_eq!(preload_subscriber_targets(&json!({"a":[endpoint.clone()],"b":[endpoint.clone()]}),"fixture","v1","").unwrap(),
        preload_subscriber_targets(&json!({"b":[endpoint.clone()],"a":[endpoint]}),"fixture","v1","").unwrap());
    let same_endpoint=preload_subscriber_targets(&routing,"fixture","v1","127.0.0.1:2345").unwrap();
    assert_eq!(same_endpoint.len(),1);
    assert_eq!(same_endpoint[0].1.placement,crate::global_param::transfers::PreloadPlacement::BelowL1);
    assert_eq!(same_endpoint[0].1.direction,crate::global_param::transfers::PreloadDirection::Reverse);
    assert!(!same_endpoint[0].1.supports_staged_transfer());
}

#[test]
fn preload_routing_preserves_direction_and_enables_staged_only_for_forward_highest() {
    use crate::global_param::transfers::{PreloadDirection,PreloadPlacement};
    let forward=json!({"role":"decode","memory_manager":{"ip":"127.0.0.1","port":2345},"preload_placement":"highest","preload_direction":"forward"});
    let reverse=json!({"role":"prefill","memory_manager":{"ip":"127.0.0.1","port":2346},"preload_placement":"below_l1","preload_direction":"reverse"});
    let peer=json!({"role":"sibling","memory_manager":{"ip":"127.0.0.1","port":2347},"preload_placement":"highest","preload_direction":"peer"});
    let routing=json!({"kv_cache":[forward,reverse,peer]});
    let targets=preload_subscriber_targets(&routing,"model","v1","").unwrap();
    assert_eq!(targets.len(),3);
    let f=targets.iter().find(|(_,t)|t.role=="decode").unwrap();
    assert_eq!(f.1.direction,PreloadDirection::Forward);
    assert_eq!(f.1.placement,PreloadPlacement::Highest);
    assert!(f.1.supports_staged_transfer());
    let r=targets.iter().find(|(_,t)|t.role=="prefill").unwrap();
    assert_eq!(r.1.direction,PreloadDirection::Reverse);
    assert_eq!(r.1.placement,PreloadPlacement::BelowL1);
    assert!(!r.1.supports_staged_transfer());
    let p=targets.iter().find(|(_,t)|t.role=="sibling").unwrap();
    assert_eq!(p.1.direction,PreloadDirection::Peer);
    assert_eq!(p.1.placement,PreloadPlacement::Highest);
    assert!(!p.1.supports_staged_transfer());
}

#[test]
fn notify_staged_preload_wave_roundtrips_transfer_rpc_wire_contract() {
    use crate::global_param::metadata::redis::PublishedReplica;
    use crate::global_param::replicas::PageIdentity;
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("mm");
    let owner = UnixListener::bind(owner_socket(&socket)).unwrap();
    let owner_thread = thread::spawn(move || {
        let (mut stream, _) = owner.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(
            stream,
            "{}",
            json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})
        )
        .unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    });
    let data = UnixListener::bind(&socket).unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = data.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut line = String::new();
        BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
        let wire: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(wire["method"], "transfer");
        assert_eq!(wire["request"]["operation"], "notify_staged_preload_wave");
        assert_eq!(wire["request"]["request"], 42);
        assert_eq!(wire["request"]["stream_id"], 9);
        assert_eq!(wire["request"]["stage_id"], 1);
        assert_eq!(wire["request"]["total_stages"], 4);
        assert_eq!(wire["request"]["commit"], false);
        assert_eq!(wire["request"]["abort"], false);
        assert_eq!(wire["request"]["pages"].as_array().unwrap().len(), 1);
        writeln!(stream, "{}", json!({"status":"ok","data":{"delivered":2}})).unwrap();
        let mut byte = [0];
        assert_eq!(stream.read(&mut byte).unwrap(), 0);
    });
    let client = Arc::new(RpcClient::connect(&socket, RpcLimits { data_connections: 1, ..RpcLimits::default() }).unwrap());
    let page = PageIdentity {
        parameter: "model:kv_cache".into(),
        revision: "v1".into(),
        schema: "s".into(),
        component: "layer.1.k".into(),
        page_id: 7,
    };
    let replica = PublishedReplica {
        id: "r1".into(),
        provider: "127.0.0.1:9001".into(),
        epoch: "1".into(),
        layout: "whole".into(),
        generation: "1".into(),
        slot: "0".into(),
        bytes: "4096".into(),
        state: "ready".into(),
    };
    let sources = vec![vec![replica]];
    let delivered = omni_native_runtime::task::block_on(
        client.notify_staged_preload_wave_async(42, 9, 1, 4, false, false, &[page], &sources),
    )
    .unwrap();
    assert_eq!(delivered, 2);
    client.close();
    owner_thread.join().unwrap();
    server.join().unwrap();
}

#[test]
fn preload_routing_bounds_group_coverage_and_validates_every_route() {
    let endpoint=json!({"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":2345}});
    let routing=Value::Object((0..130).map(|i|(format!("p{i:03}"),json!([endpoint.clone()]))).collect());
    let targets=preload_subscriber_targets(&routing,"fixture","v1","").unwrap();
    assert_eq!(targets.iter().map(|(_,t)|t.parameters.len()).collect::<Vec<_>>(),vec![64,64,2]);
    let parameters=targets.iter().flat_map(|(_,t)|&t.parameters).collect::<std::collections::BTreeSet<_>>();
    assert_eq!(parameters.len(),130);
    let invalid=json!({"a":[endpoint],"z":[{"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":0}}]});
    assert!(preload_subscriber_targets(&invalid,"fixture","v1","").is_err());
}

#[test]
fn grouped_preload_admission_replays_and_additions_keep_original_targets() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
    let owner_thread=thread::spawn(move|| {
        let (mut stream,_)=owner.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let data=UnixListener::bind(&socket).unwrap();
    let server=thread::spawn(move|| {
        let (mut stream,_)=data.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        for expected in [json!(["fixture:a","fixture:b"]),json!(["fixture:a","fixture:b","fixture:c"])] {
            let mut line=String::new();BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
            let wire:Value=serde_json::from_str(&line).unwrap();
            assert_eq!(wire["request"]["target"]["parameters"],expected);
            writeln!(stream,"{}",json!({"status":"ok","data":{"operations":[{"operation":wire["request"]["preload_operation"],"status":{"state":"queued"}}]}})).unwrap();
        }
        let mut byte=[0];assert_eq!(stream.read(&mut byte).unwrap(),0);
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits {data_connections:1,..RpcLimits::default()}).unwrap());
    let identity=key("request",Some("session")).unwrap();client.requests.lock().insert(identity.clone(),admitted(7));
    let endpoint=json!({"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":2345}});
    let first=json!({"a":[endpoint.clone()],"b":[endpoint.clone()]});
    omni_native_runtime::task::block_on(async {
        client.preload_named_subscribers("request","session","fixture","v1","",first.clone()).await.unwrap();
        client.preload_named_subscribers("request","session","fixture","v1","",first).await.unwrap();
        assert_eq!(client.requests.lock()[&identity].preloads.try_lock().unwrap().len(),1);
        let added=json!({"a":[endpoint.clone()],"b":[endpoint.clone()],"c":[endpoint.clone()]});
        client.preload_named_subscribers("request","session","fixture","v1","",added).await.unwrap();
        assert_eq!(client.requests.lock()[&identity].preloads.try_lock().unwrap().len(),2);
        // Mixed invalid routes fail before any submission; existing admissions
        // and their request owner stay intact.
        let invalid=json!({"a":[endpoint.clone()],"z":[{"role":"consumer","memory_manager":{"ip":"bad","port":2345}}]});
        assert!(client.preload_named_subscribers("request","session","fixture","v1","",invalid).await.is_err());
        assert!(!client.requests.lock()[&identity].cancelled);
        let preloads=client.requests.lock()[&identity].preloads.clone();
        {let mut records=preloads.lock().await;for i in 2..4096 {records.insert(format!("record-{i}"),Ok(()));}}
        let extra=json!({"d":[endpoint]});
        assert!(matches!(client.preload_named_subscribers("request","session","fixture","v1","",extra).await,Err(DataFlowError::Exhausted(_))));
    });
    client.close();server.join().unwrap();owner_thread.join().unwrap();
}

#[test]
fn grouped_preload_routing_keeps_role_endpoint_and_revision_identity() {
    let first=json!({"role":"left","memory_manager":{"ip":"127.0.0.1","port":2345}});
    let mut role=first.clone();role["role"]=json!("right");
    let mut endpoint=first.clone();endpoint["memory_manager"]["port"]=json!(2346);
    let routing=json!({"a":[first,role,endpoint]});
    let old=preload_subscriber_targets(&routing,"fixture","v1","").unwrap();
    let new=preload_subscriber_targets(&routing,"fixture","v2","").unwrap();
    assert_eq!(old.len(),3);assert_eq!(new.len(),3);
    assert!(old.iter().all(|(identity,_)|new.iter().all(|(other,_)|identity!=other)));
}

#[test]
fn ephemeral_named_family_projection_reclaims_only_after_original_retirement() {
    let parent=("parent".to_owned(),Some("session".to_owned()));
    let mut requests=std::collections::HashMap::new();requests.insert(parent.clone(),admitted(1));
    for batch in 1..1000 {
        let a=(format!("a-{batch}"),Some("session".to_owned()));let b=(format!("b-{batch}"),Some("session".to_owned()));
        let ai=batch*2;let bi=ai+1;
        let p=requests.get_mut(&parent).unwrap();p.ephemeral_child_high=Some(batch);p.children=vec![a.clone(),b.clone()];
        p.child_batches.insert(batch,vec![(ai,a.0.clone(),"session".into()),(bi,b.0.clone(),"session".into())]);
        let mut first=admitted(ai);first.ephemeral_parent=Some((parent.clone(),batch));
        let mut second=admitted(bi);second.ephemeral_parent=Some((parent.clone(),batch));
        requests.insert(a.clone(),first);requests.insert(b.clone(),second);
        // Stale release of a different generation cannot consume membership.
        remove_family(&mut requests,&a,ai+10000);assert_eq!(requests[&parent].children.len(),2);
        remove_family(&mut requests,&a,ai);assert_eq!(requests[&parent].children,vec![b.clone()]);
        assert!(requests[&parent].child_batches.contains_key(&batch));
        remove_family(&mut requests,&b,bi);
        assert!(requests[&parent].children.is_empty());assert!(requests[&parent].child_batches.is_empty());
        assert_eq!(requests[&parent].ephemeral_child_high,Some(batch));assert_eq!(requests.len(),1);
    }
}
#[test]
fn persistent_named_family_keeps_retired_exact_batch_roster() {
    let parent=("parent".to_owned(),Some("session".to_owned()));let child=("child".to_owned(),Some("session".to_owned()));
    let mut p=admitted(1);p.children=vec![child.clone()];p.child_batches.insert(2,vec![(3,"child".into(),"session".into())]);
    let mut requests=std::collections::HashMap::from([(parent.clone(),p),(child.clone(),admitted(3))]);
    remove_family(&mut requests,&child,3);
    assert_eq!(requests[&parent].children,vec![child]);assert!(requests[&parent].child_batches.contains_key(&2));
}
