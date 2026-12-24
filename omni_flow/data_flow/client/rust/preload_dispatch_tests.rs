//! A failed source must revoke a sibling whose submission has not replied yet.
use super::*;
use crate::service::protocol::{owner_socket,control_socket,observation_socket};
use super::super::RpcLimits;
use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,
    sync::atomic::{AtomicBool,Ordering},thread,time::Duration};

fn wait_flag(flag:&AtomicBool,message:&str) {
    let deadline=std::time::Instant::now()+Duration::from_secs(5);
    while !flag.load(Ordering::Acquire) {
        assert!(std::time::Instant::now()<deadline,"{message}");
        thread::sleep(Duration::from_millis(1));
    }
}
fn wire(stream:&std::os::unix::net::UnixStream)->Value {
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut line=String::new();
    assert!(BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap()>0);
    serde_json::from_str(&line).unwrap()
}

#[test]
fn first_source_failure_revokes_all_children_before_joining_stalled_submit() {
    exercise_first_failure(false);
}

#[test]
fn source_observation_failure_revokes_batch_before_joining_stalled_peer() {
    exercise_first_failure(true);
}

fn exercise_first_failure(observing:bool) {
    let directories=(0..3).map(|_|tempfile::tempdir().unwrap()).collect::<Vec<_>>();
    let entered=Arc::new(AtomicBool::new(false));
    let receiver_observed=Arc::new(AtomicBool::new(false));
    let revoked=(0..3).map(|_|Arc::new(AtomicBool::new(false))).collect::<Vec<_>>();
    let mut clients=Vec::new();let mut threads=Vec::new();
    for (index,dir) in directories.iter().enumerate() {
        let socket=dir.path().join("mm");
        let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
        let data=UnixListener::bind(&socket).unwrap();
        let control=UnixListener::bind(control_socket(&socket)).unwrap();
        let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
        threads.push(thread::spawn(move|| {
            let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        }));
        let (submit_entered,source_revoked)=(entered.clone(),revoked[index].clone());
        threads.push(thread::spawn(move|| {
            let entered=submit_entered;
            if observing {return;}
            let (mut stream,_)=data.accept().unwrap();let request=wire(&stream);
            let reply=if index==0 {
                assert_eq!(request["request"]["operation"],"install_preload_batch");
                json!({"receiver":{"owner":request["request"]["owner"],"request":2,
                    "operation":request["request"]["preload_operation"]}})
            } else {
                assert_eq!(request["request"]["operation"],"submit_preload_batch_source");
                if index==1 {wait_flag(&entered,"sibling submit never reached MM");}
                else {
                    entered.store(true,Ordering::Release);
                    wait_flag(&source_revoked,"failed source did not revoke a sibling with a pending ACK");
                }
                // The failed source returns an invalid ACK. Its peer withholds
                // the ACK until its own original child is revoked, not merely
                // until the receiver is closed.
                json!({})
            };
            writeln!(stream,"{}",json!({"status":"ok","data":reply})).unwrap();
        }));
        let signal=revoked[index].clone();
        threads.push(thread::spawn(move|| {
            let (mut stream,_)=control.accept().unwrap();let request=wire(&stream);
            assert_eq!(request["request"]["operation"],"release_request");
            assert_eq!(request["request"]["request"],2);
            assert_eq!(request["request"]["child"]["parent"],1);
            signal.store(true,Ordering::Release);
            writeln!(stream,"{}",json!({"status":"ok","data":{"released":false}})).unwrap();
        }));
        let (entered,source_revoked)=(entered.clone(),revoked[index].clone());
        let receiver_observed=receiver_observed.clone();
        threads.push(thread::spawn(move|| {
            let mut peer=crate::sdk::observation_test_peer::Peer::accept(observation);
            if observing {
                let request=peer.request();assert_eq!(request["method"],"observe_operations");
                if index==0 {
                    assert!(request.get("wait_ms").is_some_and(Value::is_null),"live receiver check must request an immediate snapshot");
                    receiver_observed.store(true,Ordering::Release);
                }
                if index==1 {
                    wait_flag(&entered,"peer observation never reached MM");
                    // This case tests revocation of already-started observers.
                    // Without this barrier the receiver may validly be closed
                    // before its first observation reaches the mock server.
                    wait_flag(&receiver_observed,"receiver observation never reached MM");
                }
                if index==2 {
                    entered.store(true,Ordering::Release);
                    wait_flag(&source_revoked,"failed source observation did not revoke stalled peer");
                }
                let reply=json!({"operations":[{"operation":request["operations"][0],
                    "status":if index==1 {json!({"state":"failed","quarantined":false,"error":"connection refused before attachment"})}
                        else {json!({"state":"running"})}}]});
                peer.reply(json!({"status":"ok","data":reply}));
            }
            let request=peer.request();
            assert_eq!(request["method"],"observe_request_release");assert_eq!(request["request"],2);
            peer.reply(json!({"status":"ok","data":{"released":true}}));
        }));
        // Both observations share a multiplex connection; the independent
        // control connection must revoke the stalled operation first.
        let limits=RpcLimits {data_connections:1,..RpcLimits::default()};
        clients.push(Arc::new(RpcClient::connect(&socket,limits).unwrap()));
    }
    let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"target".into(),endpoint:"127.0.0.1:1234".into(),parameters:vec!["kv".into()],revision:"v1".into()};
    let assignments=(0..2).map(|index|PreloadSourceAssignment {
        source:crate::global_param::transfers::PreloadSourceMember {
            participant:format!("source-{index}"),provider:format!("127.0.0.1:{}",1235+index),epoch:1},
        pages:vec![]}).collect::<Vec<_>>();
    let batch=NativePreloadBatch::prepare_child(clients[0].clone(),1,2,"session".into(),target.clone(),assignments.clone()).unwrap();
    let sources=assignments.into_iter().enumerate().map(|(index,assignment)|
        NativePreloadBatchSource::prepare_child(clients[index+1].clone(),1,2,"session".into(),
            target.clone(),batch.admission(),assignment).unwrap()).collect::<Vec<_>>();
    omni_native_runtime::task::block_on(async {
        if observing {assert!(batch.check_sources_async(&sources).await.is_err());}
        else {assert!(batch.install_and_submit_sources_async(&sources).await.is_err());}
        assert!(revoked.iter().all(|flag|flag.load(Ordering::Acquire)));
        assert!(batch.inner.closed.lock().is_some());
        assert!(sources.iter().all(|source|source.inner.closed.lock().is_some()));
        assert!(batch.install_async().await.is_err());
        for source in &sources {assert!(source.submit_async().await.is_err());}
    });
    for client in clients {client.close();}
    for thread in threads {thread.join().unwrap();}
}

#[test]
fn subscription_admission_requires_original_pending_operation_receipt() {
    let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
    let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
    let data=UnixListener::bind(&socket).unwrap();
    let owner_thread=thread::spawn(move|| {
        let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let data_thread=thread::spawn(move|| {
        let (mut stream,_)=data.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut reader=BufReader::new(stream.try_clone().unwrap());
        for case in 0..7 {
            let mut line=String::new();reader.read_line(&mut line).unwrap();
            let wire:Value=serde_json::from_str(&line).unwrap();
            assert_eq!(wire["request"]["operation"],"submit_preload");
            let operation=wire["request"]["preload_operation"].as_u64().unwrap();
            let status=match case {
                0=>json!({"state":"failed","quarantined":false,"error":"preload admission rejected"}),
                1=>json!({"state":"cancelled"}),
                2=>json!({"state":"new_unknown_phase"}),
                3=>json!({"state":"native_read","cancel_requested":false}),
                _=>json!({"state":"queued"}),
            };
            let rows=if case==4 {vec![]} else {vec![json!({"operation":if case==5 {operation+1} else {operation},"status":status})]};
            writeln!(stream,"{}",json!({"status":"ok","data":{"operations":rows}})).unwrap();
        }
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
    let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"target".into(),endpoint:"127.0.0.1:1234".into(),parameters:vec!["kv".into()],revision:"v1".into()};
    let outcomes=omni_native_runtime::task::block_on(async {
        let mut outcomes=Vec::new();
        for _ in 0..7 {outcomes.push(NativePreload::new_async(client.clone(),"session".into(),1,target.clone()).await.is_ok());}
        outcomes
    });
    client.close();owner_thread.join().unwrap();data_thread.join().unwrap();
    assert_eq!(outcomes,vec![false,false,false,false,false,false,true],
        "transport success must not stand in for the original preload admission receipt");
}
