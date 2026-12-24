#![cfg(unix)]
use omni_flow_control::transport::rpc::{self, Encoding, RpcServer};
use serde_json::json;
use std::sync::{Arc, Barrier};
use std::time::Duration;

#[test]
fn native_tcp_rpc_uses_parallel_workers_and_owned_dealers() {
    let barrier = Arc::new(Barrier::new(4));
    let entered = barrier.clone();
    let mut server = RpcServer::start(
        "tcp://127.0.0.1:*",
        Encoding::Json,
        4,
        32,
        Arc::new(move |path, data| {
            assert_eq!(path, "/parallel");
            entered.wait();
            Ok(json!({"echo":data}))
        }),
    )
    .unwrap();
    let endpoint = server.endpoint().to_owned();
    let clients: Vec<_> = (0..4)
        .map(|i| {
            let endpoint = endpoint.clone();
            std::thread::spawn(move || {
                let value = rpc::request(
                    &endpoint,
                    "/parallel",
                    json!({"id":i}),
                    Duration::from_secs(5),
                    Encoding::Json,
                )
                .unwrap();
                rpc::close_thread_clients();
                value
            })
        })
        .collect();
    for (i, client) in clients.into_iter().enumerate() {
        assert_eq!(client.join().unwrap(), json!({"echo":{"id":i}}));
    }
    server.stop();
    server.stop();
}
#[test]
fn native_ipc_msgpack_retains_nested_scalars() {
    let path = format!("/tmp/omni-flow-rust-rpc-{}.sock", std::process::id());
    let endpoint = format!("ipc://{path}");
    let mut server = RpcServer::start(
        &endpoint,
        Encoding::MessagePack,
        2,
        8,
        Arc::new(|_, data| Ok(data)),
    )
    .unwrap();
    let value = json!({"中文":[1,true,null,1.25,{"negative":-7}]});
    assert_eq!(
        rpc::request(
            &endpoint,
            "/echo",
            value.clone(),
            Duration::from_secs(3),
            Encoding::MessagePack
        )
        .unwrap(),
        value
    );
    rpc::close_thread_clients();
    server.stop();
    let _ = std::fs::remove_file(path);
}
#[test]
fn timed_out_dealer_is_discarded_and_late_reply_does_not_satisfy_retry() {
    let mut server = RpcServer::start(
        "tcp://127.0.0.1:*",
        Encoding::Json,
        2,
        16,
        Arc::new(|_, data| {
            if data == json!("slow") {
                std::thread::sleep(Duration::from_millis(100));
            }
            Ok(data)
        }),
    )
    .unwrap();
    assert!(rpc::request(
        server.endpoint(),
        "/echo",
        json!("slow"),
        Duration::from_millis(10),
        Encoding::Json
    )
    .is_err());
    assert_eq!(
        rpc::request(
            server.endpoint(),
            "/echo",
            json!("fast"),
            Duration::from_secs(2),
            Encoding::Json
        )
        .unwrap(),
        json!("fast")
    );
    rpc::close_thread_clients();
    server.stop();
}
#[test]
fn codecs_reject_nonfinite_and_unsupported_binary_values() {
    assert!(Encoding::MessagePack.decode(&[0xc4, 1, 42]).is_err());
    let encoded = Encoding::MessagePack
        .encode(&json!({"a":[0,18446744073709551615u64]}))
        .unwrap();
    assert_eq!(
        Encoding::MessagePack.decode(&encoded).unwrap(),
        json!({"a":[0,18446744073709551615u64]})
    );
}

#[test]
fn deferred_reply_does_not_hold_worker_and_completed_handle_does_not_block_stop() {
    use std::sync::mpsc;
    let (send, receive) = mpsc::channel();
    let mut server = RpcServer::start_deferred(
        "tcp://127.0.0.1:*",
        Encoding::Json,
        1,
        2,
        Arc::new(move |path, value, reply| {
            if path == "/deferred" {
                send.send(reply).unwrap();
                Ok(())
            } else {
                reply.complete(value)
            }
        }),
    )
    .unwrap();
    let address = server.endpoint().to_owned();
    let pending = std::thread::spawn(move || {
        rpc::request(
            &address,
            "/deferred",
            json!({}),
            Duration::from_secs(3),
            Encoding::Json,
        )
    });
    let reply = receive.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        rpc::request(
            server.endpoint(),
            "/immediate",
            json!({"alive":true}),
            Duration::from_secs(1),
            Encoding::Json
        )
        .unwrap(),
        json!({"alive":true})
    );
    reply.complete(json!({"finished":true})).unwrap();
    assert!(reply.complete(json!({})).is_err());
    assert_eq!(pending.join().unwrap().unwrap(), json!({"finished":true}));
    server.stop();
    drop(reply);
}

#[test]
fn native_future_releases_ingress_worker_but_keeps_shutdown_fence() {
    use std::sync::{mpsc, Mutex};
    let (release, pending) = omni_native_runtime::promise::promise();
    let pending = Mutex::new(Some(pending));
    let (entered, received) = mpsc::channel();
    let mut server = RpcServer::start_deferred(
        "tcp://127.0.0.1:*", Encoding::Json, 1, 4,
        Arc::new(move |path, value, reply| {
            if path == "/waiting" {
                let pending = pending.lock().unwrap().take().unwrap();
                reply.complete_future(async move { pending.await.unwrap() });
                entered.send(()).unwrap();
            } else if path == "/panic" {
                reply.complete_future(async { panic!("test native receive failure") });
            } else {
                reply.complete(value)?;
            }
            Ok(())
        }),
    ).unwrap();
    let endpoint = server.endpoint().to_owned();
    let address = endpoint.clone();
    let request = std::thread::spawn(move || {
        let result = rpc::request(&address, "/waiting", json!({}), Duration::from_secs(5), Encoding::Json);
        rpc::close_thread_clients();
        result
    });
    received.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(rpc::request(&endpoint, "/immediate", json!("ready"), Duration::from_secs(1), Encoding::Json).unwrap(), json!("ready"));
    let error = rpc::request(&endpoint, "/panic", json!({}), Duration::from_secs(1), Encoding::Json).unwrap();
    assert_eq!(error["success"], false);
    assert!(error["error"].as_str().unwrap().contains("RPC handler panicked"));
    rpc::close_thread_clients();
    let (closed, stopped) = mpsc::channel();
    let closer = std::thread::spawn(move || { server.stop(); closed.send(()).unwrap(); });
    assert!(stopped.recv_timeout(Duration::from_millis(50)).is_err());
    release.resolve(Ok(json!("drained")));
    assert_eq!(request.join().unwrap().unwrap(), json!("drained"));
    stopped.recv_timeout(Duration::from_secs(2)).unwrap();
    closer.join().unwrap();
}

#[test]
fn progress_is_not_completion_and_cancelled_observer_retains_physical_shutdown() {
    use omni_native_runtime::{task::block_on, promise::promise};
    use std::sync::{Mutex, mpsc};
    // On assertion failure unblock the accepted body before RpcServer::drop
    // joins it. Otherwise the test hides its real failure behind destructor drain.
    struct ReleaseOnDrop(Option<omni_native_runtime::promise::Resolver<()>>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {if let Some(release)=self.0.take() {release.resolve(());}}
    }
    for (encoding,native) in [(Encoding::Json,false),(Encoding::Json,true),(Encoding::MessagePack,false),(Encoding::MessagePack,true)] {
        let (release, done) = promise::<()>();
        let gate = Arc::new(Mutex::new(Some(done)));
        let mut server = RpcServer::start_deferred(
            "tcp://127.0.0.1:*", encoding, 1, 4,
            Arc::new(move |_, _, reply| {
                let done = gate.lock().unwrap().take().unwrap();
                let operation = async move {
                    done.await.unwrap();
                    Ok(json!({"physically_done":true}))
                };
                if native {reply.complete_native_future(operation);} else {reply.complete_future(operation);}
                Ok(())
            }),
        ).unwrap();
        let mut release = ReleaseOnDrop(Some(release));
        block_on(async {
            let call = Box::pin(rpc::request_physical_async(server.endpoint(), "/owned",
                json!({}), Duration::from_millis(100), encoding));
            let elapsed = Box::pin(omni_native_runtime::io::sleep(Duration::from_millis(350)));
            match futures_util::future::select(call, elapsed).await {
                futures_util::future::Either::Left((result, _)) => panic!("early physical completion ({encoding:?}, native={native}): {result:?}"),
                futures_util::future::Either::Right((_, observer)) => drop(observer),
            }
        });
        let (stopped, observing) = mpsc::channel();
        let shutdown = std::thread::spawn(move || { server.stop(); stopped.send(()).unwrap(); });
        assert!(observing.recv_timeout(Duration::from_millis(30)).is_err(),
            "observer cancellation released physical ingress ownership");
        release.0.take().unwrap().resolve(());
        observing.recv_timeout(Duration::from_secs(3)).unwrap();
        shutdown.join().unwrap();
    }
}

#[test]
fn mismatched_progress_cannot_complete_an_owned_request() {
    use omni_native_runtime::task::block_on;
    let mut server = RpcServer::start_deferred(
        "tcp://127.0.0.1:*", Encoding::Json, 1, 4,
        Arc::new(|_, _, reply| reply.complete(json!({"__rpc_progress_v1__":"wrong-token"}))),
    ).unwrap();
    assert!(matches!(block_on(rpc::request_physical_async(server.endpoint(), "/owned",
        json!({}), Duration::from_secs(1), Encoding::Json)), Err(omni_flow_control::Error::Protocol(_))));
    server.stop();
}

#[test]
fn eager_native_future_first_poll_uses_ingress_and_pending_keeps_physical_fence() {
    use std::sync::{mpsc, Mutex};
    let (release, pending) = omni_native_runtime::promise::promise();
    let pending = Mutex::new(Some(pending));
    let (entered, received) = mpsc::channel();
    let mut server = RpcServer::start_deferred(
        "tcp://127.0.0.1:*", Encoding::Json, 1, 4,
        Arc::new(move |path, value, reply| {
            if path == "/waiting" {
                let pending = pending.lock().unwrap().take().unwrap();
                let caller=std::thread::current().id();let entered=entered.clone();
                reply.complete_native_future(async move {
                    entered.send(std::thread::current().id()==caller).unwrap();
                    pending.await.unwrap()
                });
            } else if path == "/panic" {
                reply.complete_native_future(async {panic!("native receiver panic");});
            } else {reply.complete(value)?;}
            Ok(())
        }),
    ).unwrap();
    let endpoint=server.endpoint().to_owned();let address=endpoint.clone();
    let request=std::thread::spawn(move || {
        let result=rpc::request(&address,"/waiting",json!({}),Duration::from_secs(5),Encoding::Json);
        rpc::close_thread_clients();result
    });
    assert!(received.recv_timeout(Duration::from_secs(2)).unwrap());
    assert_eq!(rpc::request(&endpoint,"/immediate",json!("ready"),Duration::from_secs(1),Encoding::Json).unwrap(),json!("ready"));
    let error=rpc::request(&endpoint,"/panic",json!({}),Duration::from_secs(1),Encoding::Json).unwrap();
    assert_eq!(error["success"],false);
    assert!(error["error"].as_str().unwrap().contains("RPC handler panicked"));
    rpc::close_thread_clients();
    let (closed,stopped)=mpsc::channel();
    let closer=std::thread::spawn(move ||{server.stop();closed.send(()).unwrap();});
    assert!(stopped.recv_timeout(Duration::from_millis(50)).is_err());
    release.resolve(Ok(json!("drained")));
    assert_eq!(request.join().unwrap().unwrap(),json!("drained"));
    stopped.recv_timeout(Duration::from_secs(2)).unwrap();closer.join().unwrap();
}
