use omni_flow_control::{
    protocol::{codec::event_from_wire, Event},
    transport::{
        network::NativeTransport,
        registry::{HandlerRegistry, HandlerSet},
            rpc::{Encoding, RpcServer},
        Endpoint, MessageFamily,
    },
    Error,
};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
fn endpoint(id: &str, port: u16) -> Endpoint {
    Endpoint {
        role: id.into(),
        instance_id: id.into(),
        boot_id: format!("boot-{id}"),
        ip: "127.0.0.1".into(),
        port: port.into(),
        ipc_path: String::new(),
        dp_idx: Some(0.into()),
    }
}
#[test]
fn result_owner_can_be_bound_before_graph_and_remains_immutable() {
    let request = omni_flow_control::protocol::RequestKey::new("session", "owner-first").unwrap();
    let network = NativeTransport::new(
        endpoint("worker", 0),
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_, _| Err(Error::Runtime("unused".into()))),
        Duration::from_secs(1),
    )
    .unwrap();
    let owner = endpoint("owner", 1);
    network.bind_result_owner(&request, owner.clone()).unwrap();
    assert_eq!(network.result_owner(&request).unwrap(), owner);
    assert!(network.handlers.graph_id(&request).is_none());
    assert!(network
        .bind_request(&request, "graph", endpoint("other", 2))
        .is_err());
    assert!(network.handlers.graph_id(&request).is_none());
    network
        .bind_request(&request, "graph", owner.clone())
        .unwrap();
    assert_eq!(
        network.handlers.graph_id(&request).as_deref(),
        Some("graph")
    );
    network.cleanup_request(&request).unwrap();
    assert_eq!(network.result_owner(&request).unwrap(), owner);
    assert!(network
        .bind_result_owner(&request, endpoint("other", 2))
        .is_err());
}
#[test]
fn native_transport_has_no_result_cache_and_rejects_boot_or_origin_change() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    let event = fixture["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|wire| event_from_wire(wire).unwrap())
        .find(|event| matches!(event, Event::DataEvent(_)))
        .unwrap();
    let registry =
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    let count = Arc::new(AtomicUsize::new(0));
    let called = count.clone();
    let mut handlers = HandlerSet::default();
    handlers.requires_work = true;
    handlers.handlers.insert(
        MessageFamily::Data,
        Arc::new(move |_, work| {
            assert_eq!(work, Some("delivery"));
            called.fetch_add(1, Ordering::SeqCst);
            Ok(json!(null))
        }),
    );
    registry
        .register(event.request(), "node", handlers, None)
        .unwrap();
    let receiver = Arc::new(
        NativeTransport::new(
            endpoint("receiver", 0),
            registry,
            Arc::new(|_, _| Err(Error::Runtime("unused".into()))),
            Duration::from_secs(3),
        )
        .unwrap(),
    );
    let transport = receiver.clone();
    let mut server = RpcServer::start(
        "tcp://127.0.0.1:*",
        Encoding::Json,
        4,
        16,
        Arc::new(move |path, value| transport.receive(path, &value)),
    )
    .unwrap();
    let port = server
        .endpoint()
        .rsplit(':')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let sender = NativeTransport::new(
        endpoint("sender", 0),
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_, _| Err(Error::Runtime("unused".into()))),
        Duration::from_secs(3),
    )
    .unwrap();
    sender
        .bind_request(event.request(), "graph", endpoint("sender", 0))
        .unwrap();
    let destination = endpoint("receiver", port);
    sender
        .send(&event, "node", &destination, Some("delivery"))
        .unwrap();
    sender
        .send(&event, "node", &destination, Some("delivery"))
        .unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 2);
    let mut obsolete = destination.clone();
    obsolete.boot_id = "old".into();
    assert!(sender
        .send(&event, "node", &obsolete, Some("delivery"))
        .is_err());
    assert!(receiver
        .bind_request(event.request(), "graph", endpoint("other", 0))
        .is_err());
    server.stop();
}

#[test]
fn tcp_pre_handler_rejection_is_distinct_from_uncertain_handler_failure() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    let event = fixture["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|wire| event_from_wire(wire).unwrap())
        .find(|event| matches!(event, Event::DataEvent(_)))
        .unwrap();
    let registry =
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(
        MessageFamily::Data,
        Arc::new(|_, _| {
            Err(Error::Runtime(
                "reader admitted before callback failed".into(),
            ))
        }),
    );
    registry
        .register(event.request(), "reader", handlers, None)
        .unwrap();
    let receiver = Arc::new(
        NativeTransport::new(
            endpoint("rejector", 0),
            registry,
            Arc::new(|_, _| Err(Error::Runtime("unused".into()))),
            Duration::from_secs(3),
        )
        .unwrap(),
    );
    let transport = receiver.clone();
    let mut server = RpcServer::start(
        "tcp://127.0.0.1:*",
        Encoding::Json,
        4,
        16,
        Arc::new(move |path, value| transport.receive(path, &value)),
    )
    .unwrap();
    let port = server
        .endpoint()
        .rsplit(':')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let sender = NativeTransport::new(
        endpoint("sender", 0),
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_, _| Err(Error::Runtime("unused".into()))),
        Duration::from_secs(3),
    )
    .unwrap();
    sender
        .bind_request(event.request(), "graph", endpoint("sender", 0))
        .unwrap();
    let destination = endpoint("rejector", port);
    assert!(matches!(
        sender.send(&event, "unknown", &destination, Some("unknown-work")),
        Err(Error::DeliveryRejected(_))
    ));
    assert!(matches!(
        sender.send(&event, "reader", &destination, Some("reader-work")),
        Err(Error::Runtime(_))
    ));
    server.stop();
}

#[test]
fn downstream_work_announcements_extend_owner_cleanup_peers() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    let event = fixture["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|wire| event_from_wire(wire).unwrap())
        .find(|event| matches!(event, Event::DataEvent(_)))
        .unwrap();
    let network = NativeTransport::new(
        endpoint("owner", 1),
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_, _| Err(Error::Runtime("no owner route to downstream".into()))),
        Duration::from_secs(3),
    )
    .unwrap();
    network
        .bind_request(event.request(), "graph", endpoint("owner", 1))
        .unwrap();
    let downstream = endpoint("downstream", 2);
    let address = serde_json::to_string(&downstream).unwrap();
    let work = json!([
        "downstream.interface.run",
        address,
        "worker-instance",
        "message"
    ])
    .to_string();
    network
        .register_work_destinations(event.request(), &[work])
        .unwrap();
    assert_eq!(network.peers(event.request()), vec![downstream]);
    network.cleanup_request(event.request()).unwrap();
    assert!(network.peers(event.request()).is_empty());
}

#[test]
fn work_destination_index_preserves_node_process_identity_and_request_cleanup() {
    let request = omni_flow_control::protocol::RequestKey::new("session", "indexed-work").unwrap();
    let other = omni_flow_control::protocol::RequestKey::new("session", "other-work").unwrap();
    let downstream = endpoint("downstream", 2);
    let resolved = downstream.clone();
    let network = NativeTransport::new(
        endpoint("owner", 1),
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(move |_, _| Ok(resolved.clone())),
        Duration::from_secs(3),
    )
    .unwrap();
    network
        .bind_request(&request, "graph", endpoint("owner", 1))
        .unwrap();
    network
        .bind_request(&other, "graph", endpoint("owner", 1))
        .unwrap();
    let first_node = "worker.interface.\"quoted\\节点";
    let second_node = "worker.interface.other";
    let mut restarted = downstream.clone();
    restarted.boot_id = "restarted-boot".into();
    let announcement = |node: &str, endpoint: &Endpoint, message: &str| {
        json!([
            node,
            serde_json::to_string(endpoint).unwrap(),
            "worker-instance",
            message
        ])
        .to_string()
    };
    network
        .register_work_destinations(
            &request,
            &[
                announcement(first_node, &downstream, "first"),
                announcement(first_node, &downstream, "duplicate-process"),
                announcement(second_node, &downstream, "second-node"),
                announcement(first_node, &restarted, "new-boot"),
            ],
        )
        .unwrap();
    network
        .register_work_destinations(&other, &[announcement(first_node, &downstream, "other")])
        .unwrap();
    assert_eq!(network.work_destinations(&request).len(), 3);
    assert_eq!(network.peers(&request).len(), 3);

    network.resolve(&request, first_node).unwrap();
    network
        .resolve(&request, "worker.interface.routed")
        .unwrap();
    let mut destinations = network.work_destinations(&request);
    destinations.sort_by_key(|(node, endpoint)| (node.clone(), endpoint.process_key()));
    let mut expected = vec![
        (first_node.to_owned(), downstream.clone()),
        (first_node.to_owned(), restarted),
        (second_node.to_owned(), downstream.clone()),
        ("worker.interface.routed".to_owned(), downstream),
    ];
    expected.sort_by_key(|(node, endpoint)| (node.clone(), endpoint.process_key()));
    assert_eq!(destinations, expected);
    // Announcements retain one peer per node/process; cached routes add one
    // peer per process independently, including an already announced process.
    assert_eq!(network.peers(&request).len(), 4);

    network.cleanup_request(&request).unwrap();
    assert!(network.work_destinations(&request).is_empty());
    assert!(network.peers(&request).is_empty());
    assert_eq!(network.work_destinations(&other).len(), 1);
    network.drop_live_binding(&other);
    assert!(network.work_destinations(&other).is_empty());
    assert!(network.peers(&other).is_empty());
}

#[test]
fn local_data_timeout_preserves_reader_and_outbound_drain_until_physical_completion() {
    use std::sync::{mpsc, Mutex};
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    let event = fixture["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|wire| event_from_wire(wire).unwrap())
        .find(|event| matches!(event, Event::DataEvent(_)))
        .unwrap();
    let registry =
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    let (started, entered) = mpsc::channel();
    let (release, physical) = mpsc::channel();
    let physical = Mutex::new(physical);
    let called = Arc::new(AtomicUsize::new(0));
    let count = called.clone();
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(
        MessageFamily::Data,
        Arc::new(move |_, _| {
            if count.fetch_add(1, Ordering::SeqCst) == 0 {
                started.send(()).unwrap();
                physical.lock().unwrap().recv().unwrap();
            }
            Ok(Value::Null)
        }),
    );
    registry
        .register(event.request(), "local.interface.run", handlers, None)
        .unwrap();
    let local = endpoint("local", 1);
    let transport = Arc::new(
        NativeTransport::new(
            local.clone(),
            registry,
            Arc::new(|_, _| Err(Error::Runtime("unused".into()))),
            Duration::from_secs(2),
        )
        .unwrap(),
    );
    transport
        .configure_delivery(
            "local",
            &json!({"data_delivery":{"timeout_s":0.01}}),
            &json!({}),
        )
        .unwrap();
    transport
        .bind_request(event.request(), "graph", local.clone())
        .unwrap();
    assert!(matches!(
        transport.send(&event, "local.interface.run", &local, Some("physical-work")),
        Err(Error::RpcTimeout(_))
    ));
    entered.recv_timeout(Duration::from_secs(1)).unwrap();
    assert!(matches!(
        transport.send(&event, "local.interface.run", &local, Some("physical-work")),
        Err(Error::Protocol(_))
    ));
    assert_eq!(called.load(Ordering::SeqCst), 1);
    let (flushed, drained) = mpsc::channel();
    let network = transport.clone();
    let request = event.request().clone();
    let waiter = std::thread::spawn(move || {
        network.flush(&request);
        flushed.send(()).unwrap();
    });
    assert!(drained.recv_timeout(Duration::from_millis(10)).is_err());
    release.send(()).unwrap();
    drained.recv_timeout(Duration::from_secs(1)).unwrap();
    waiter.join().unwrap();
    transport
        .send(&event, "local.interface.run", &local, Some("physical-work"))
        .unwrap();
    assert_eq!(called.load(Ordering::SeqCst), 2);
    assert_eq!(transport.snapshot()["outbound_calls"], 0);
}

#[test]
fn two_native_engines_execute_over_tcp_and_retire_remote_work() {
    native_engines_over_tcp(false);
}
#[test]
fn two_graph_calls_share_native_tcp_worker_and_retire_independently() {
    native_engines_over_tcp(true);
}
fn native_engines_over_tcp(multi_call: bool) {
    use omni_flow_control::{
        execution::{
            invocation::ForwardInvocation, ControlFlowEngine, EngineOptions, ForwardRegistry,
        },
        graph::{
            compiler::compile_graph,
            model::{Dependency, Node, StructuredGraph},
        },
        protocol::RequestKey,
        runtime::models::{ActivationPayload, Fields},
        transport::engine_adapter::EngineTransport,
    };
    use std::{
        future::Future,
        sync::{Condvar, Mutex},
        task::{Context, Poll, Wake, Waker},
    };
    struct Notify(Mutex<bool>, Condvar);
    impl Wake for Notify {
        fn wake(self: Arc<Self>) {
            *self.0.lock().unwrap() = true;
            self.1.notify_all();
        }
    }
    fn wait<F: Future>(future: F) -> F::Output {
        let wake = Arc::new(Notify(Mutex::new(false), Condvar::new()));
        let waker = Waker::from(wake.clone());
        let mut cx = Context::from_waker(&waker);
        let mut future = Box::pin(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
                return value;
            }
            let mut notified = wake.0.lock().unwrap();
            while !*notified {
                let (next, timeout) = wake
                    .1
                    .wait_timeout(notified, Duration::from_secs(10))
                    .unwrap();
                notified = next;
                assert!(
                    !timeout.timed_out(),
                    "native network engine failed to drain"
                );
            }
            *notified = false;
        }
    }
    let mut graph = StructuredGraph::default();
    let mut source = Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
    source.wait_outputs_or = vec![vec![Dependency::new(
        "worker.interface.double",
        "answer",
        "answer",
    )]];
    graph.add_graph_call(source);
    if multi_call {
        let mut second = Node::graph_call("entry", "inspect", vec![vec![Dependency::external("input")]]);
        second.wait_outputs_or = vec![vec![Dependency::new("worker.interface.double", "answer", "answer")]];
        graph.add_graph_call(second);
    }
    let mut dependencies = vec![vec![Dependency::new("entry.graph_call.run", "input", "input")]];
    if multi_call { dependencies.push(vec![Dependency::new("entry.graph_call.inspect", "input", "input")]); }
    graph.add_interface(Node::interface(
        "worker",
        "double",
        dependencies,
    ));
    let plan = Arc::new(compile_graph(&graph).unwrap());
    let endpoints = Arc::new(Mutex::new(
        std::collections::HashMap::<String, Endpoint>::new(),
    ));
    let mut servers = vec![];
    let mut engines = vec![];
    let mut adapters = vec![];
    let (entered, received) = std::sync::mpsc::channel();
    for role in ["entry", "worker"] {
        let holder: Arc<Mutex<Option<Arc<NativeTransport>>>> = Arc::new(Mutex::new(None));
        let target = holder.clone();
        let server = RpcServer::start(
            "tcp://127.0.0.1:*",
            Encoding::Json,
            8,
            128,
            Arc::new(move |path, value| {
                let transport = target.lock().unwrap().clone().unwrap();
                transport.receive(path, &value)
            }),
        )
        .unwrap();
        let port = server
            .endpoint()
            .rsplit(':')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let local = endpoint(role, port);
        endpoints.lock().unwrap().insert(role.into(), local.clone());
        let routes = endpoints.clone();
        let network = Arc::new(
            NativeTransport::new(
                local,
                Arc::new(
                    HandlerRegistry::new(Duration::from_secs(60)).unwrap(),
                ),
                Arc::new(move |_, node| {
                    routes
                        .lock()
                        .unwrap()
                        .get(node.split('.').next().unwrap())
                        .cloned()
                        .ok_or_else(|| Error::Runtime("missing role".into()))
                }),
                Duration::from_secs(5),
            )
            .unwrap(),
        );
        *holder.lock().unwrap() = Some(network.clone());
        let adapter = EngineTransport::new(network, "default".into(), &plan, role);
        let forwards = ForwardRegistry::new();
        let entered = entered.clone();
        forwards
            .register(
                "worker.interface.double",
                Arc::new(
                    move |input: ActivationPayload,
                          invocation: &ForwardInvocation,
                          emit: &mut (dyn FnMut(Fields) -> omni_flow_control::Result<()>
                                    + Send)| {
                        let input = input.flat()["input"].as_i64().unwrap();
                        if input == -1 {
                            entered.send(()).unwrap();
                            invocation.cancellation.when_cancelled().blocking_wait();
                            return Ok(());
                        }
                        if input == -2 {
                            return Err(Error::Runtime("native TCP callback failed".into()));
                        }
                        if input == -3 {
                            return Err(Error::Business {exception_type:"CancelledError".into(),
                                message:"native admission cancelled".into(),traceback:String::new()});
                        }
                        emit(json!({"answer":input*2}).as_object().unwrap().clone())
                    },
                ),
            )
            .unwrap();
        let engine = ControlFlowEngine::new(
            plan.clone(),
            forwards,
            EngineOptions {
                local_role: Some(role.into()),
                worker_count: 8,
                ..Default::default()
            },
            Some(adapter.clone()),
        )
        .unwrap();
        adapter.attach(&engine);
        engines.push(engine);
        adapters.push(adapter);
        servers.push(server);
    }
    let handles: Vec<_> = (0..16)
        .map(|index| {
            engines[0]
                .start_graph_call(
                    RequestKey::new(format!("session-{index}"), "g").unwrap(),
                    if multi_call && index % 2 == 1 { "inspect" } else { "run" },
                    json!({"input":index}).as_object().unwrap().clone(),
                    Fields::new(),
                )
                .unwrap()
        })
        .collect();
    for (index, handle) in handles.into_iter().enumerate() {
        let results = wait(handle.drain()).unwrap();
        assert_eq!(results[0].data["answer"], json!(index * 2));
        assert_eq!(results.len(), 2);
        assert!(engines[1].context_for_request(
            &RequestKey::new(format!("session-{index}"), "g").unwrap()).is_none(),
            "successful origin drain must retire remote native resources without waiting for the idle TTL");
    }
    let cancel = engines[0]
        .start_graph_call(
            RequestKey::new("cancel-session", "g").unwrap(),
            if multi_call { "inspect" } else { "run" },
            json!({"input":-1}).as_object().unwrap().clone(),
            Fields::new(),
        )
        .unwrap();
    received.recv_timeout(Duration::from_secs(2)).unwrap();
    engines[0].cancel_gc(
        &RequestKey::new("cancel-session", "g").unwrap(),
        "cancel over TCP",
    );
    let cancelled = wait(cancel.drain()).unwrap();
    assert_eq!(cancelled.last().unwrap().data["cancelled"], json!(true));
    let failure = engines[0]
        .start_graph_call(
            RequestKey::new("fail-session", "g").unwrap(),
            if multi_call { "inspect" } else { "run" },
            json!({"input":-2}).as_object().unwrap().clone(),
            Fields::new(),
        )
        .unwrap();
    let failed = wait(failure.drain()).unwrap();
    assert_eq!(
        failed.last().unwrap().kind,
        omni_flow_control::protocol::ResultKind::Error
    );
    assert_ne!(failed.last().unwrap().data.get("cancelled"),Some(&json!(true)));
    let request=RequestKey::new("typed-cancel-session","g").unwrap();
    let typed=engines[0].start_graph_call(request.clone(),if multi_call {"inspect"} else {"run"},
        json!({"input":-3}).as_object().unwrap().clone(),Fields::new()).unwrap();
    let cancelled=wait(typed.drain()).unwrap();
    assert_eq!(cancelled.last().unwrap().data.get("cancelled"),Some(&json!(true)));
    assert!(engines[1].context_for_request(&request).is_none(),
        "typed cancellation must join the original remote resource retirement");
    // Engine close must also leave every transport cleanup index empty.
    for engine in &engines {
        wait(engine.close()).unwrap();
    }
    for engine in &engines {
        let snapshot = engine.snapshot();
        assert_eq!(snapshot["contexts"], json!(0));
        for count in snapshot["cleanup_indexes"].as_object().unwrap().values() {
            assert_eq!(count, &json!(0));
        }
    }
    for mut server in servers {
        server.stop();
    }
}

#[test]
fn late_cancel_fence_and_business_results_after_retirement_have_valid_wire_ack() {
    use omni_flow_control::protocol::{RequestKey, WorkBatch, TerminalStatus, ResultKind, make_result, make_system_finish};
    let request=RequestKey::new("session","retired-fence").unwrap();
    let handlers=Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    handlers.bind_graph(&request,"graph",None).unwrap();
    handlers.mark_terminal_status(&request,TerminalStatus::Cancelled).unwrap();
    let lease=handlers.begin_retiring(&request).unwrap();
    handlers.retire_request_cas(&request,Some(&lease)).unwrap();
    let receiver=Arc::new(NativeTransport::new(endpoint("receiver",0),handlers,
        Arc::new(|_,_|Err(Error::Runtime("must not route".into()))),Duration::from_secs(3)).unwrap());
    let transport=receiver.clone();
    let mut server=RpcServer::start("tcp://127.0.0.1:*",Encoding::Json,4,16,
        Arc::new(move |path,value|transport.receive(path,&value))).unwrap();
    let port=server.endpoint().rsplit(':').next().unwrap().parse().unwrap();
    let sender=NativeTransport::new(endpoint("sender",0),
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_,_|Err(Error::Runtime("must not route".into()))),Duration::from_secs(3)).unwrap();
    sender.bind_request(&request,"graph",endpoint("sender",0)).unwrap();
    let event=Event::WorkBatch(WorkBatch {request:request.clone(),message_id:"cancel-fence".into(),
        opened:vec![],closed:vec![],terminal_status:Some(TerminalStatus::Cancelled),reason:"cancel".into()});
    for _ in 0..2 {sender.send(&event,"node",&endpoint("receiver",port),None).unwrap();}
    for kind in [ResultKind::Wait,ResultKind::BusinessFinish] {
        let event=Event::ResultEnvelope(make_result(request.clone(),1,kind,serde_json::Map::new(),None).unwrap());
        for _ in 0..2 {sender.send(&event,"__result_owner__",&endpoint("receiver",port),None).unwrap();}
    }
    let conflict=Event::ResultEnvelope(make_system_finish(request.clone(),2,TerminalStatus::Succeeded,None).unwrap());
    assert!(sender.send(&conflict,"__result_owner__",&endpoint("receiver",port),None).is_err());
    assert!(receiver.handlers.graph_id(&request).is_none());
    assert!(receiver.handlers.is_terminal(&request));
    server.stop();
}

#[test]
fn field_routed_stream_crosses_two_replicas_and_drains() {field_routed_stream(false);}

#[test]
fn field_routing_does_not_bypass_selection_for_a_local_coordinator() {field_routed_stream(true);}

fn field_routed_stream(colocated:bool) {
    use omni_flow_control::{
        execution::{
            invocation::ForwardInvocation, ControlFlowEngine, EngineOptions, ForwardRegistry,
        },
        graph::{
            compiler::compile_graph,
            model::{Dependency, Node, StructuredGraph},
        },
        protocol::RequestKey,
        runtime::models::{ActivationPayload, Fields},
        transport::engine_adapter::EngineTransport,
    };
    use std::{
        future::Future,
        sync::{Condvar, Mutex},
        task::{Context, Poll, Wake, Waker},
    };
    struct Notify(Mutex<bool>, Condvar);
    impl Wake for Notify {
        fn wake(self: Arc<Self>) {
            *self.0.lock().unwrap() = true;
            self.1.notify_all();
        }
    }
    fn wait<F: Future>(future: F) -> F::Output {
        let wake = Arc::new(Notify(Mutex::new(false), Condvar::new()));
        let waker = Waker::from(wake.clone());
        let mut cx = Context::from_waker(&waker);
        let mut future = Box::pin(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
                return value;
            }
            let mut notified = wake.0.lock().unwrap();
            while !*notified {
                let (next, timeout) = wake
                    .1
                    .wait_timeout(notified, Duration::from_secs(10))
                    .unwrap();
                notified = next;
                assert!(
                    !timeout.timed_out(),
                    "native network engine failed to drain"
                );
            }
            *notified = false;
        }
    }
    let mut graph = StructuredGraph::default();
    let mut source = Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
    source.wait_outputs_or = vec![vec![Dependency::new("worker.interface.encode", "answer", "answer")]];
    graph.add_graph_call(source);
    graph.add_interface(Node::interface("entry", "frames", vec![vec![Dependency::new("entry.graph_call.run", "input", "input")]]));
    let mut encoder = Node::interface("worker", "encode", vec![vec![Dependency::new("entry.interface.frames", "hash_id", "hash_id")]]);
    encoder.load_balance = Some(omni_flow_control::graph::model::StrategyInfo {
        name: "KeyedLoadBalance".into(), details: [("input_key_name".into(), json!("hash_id"))].into_iter().collect(),
    });
    graph.add_interface(encoder);
    let plan = Arc::new(compile_graph(&graph).unwrap());
    let endpoints = Arc::new(Mutex::new(std::collections::HashMap::<String, Endpoint>::new()));
    let mut servers = vec![];
    let mut engines = vec![];
    let observed = Arc::new(Mutex::new(vec![]));
    for (id, role) in [("entry", "entry"), ("worker0", "worker"), ("worker1", "worker")] {
        let holder: Arc<Mutex<Option<Arc<NativeTransport>>>> = Arc::new(Mutex::new(None));
        let target = holder.clone();
        let server = RpcServer::start("tcp://127.0.0.1:*", Encoding::Json, 8, 128,
            Arc::new(move |path, value| target.lock().unwrap().clone().unwrap().receive(path, &value))).unwrap();
        let port = server.endpoint().rsplit(':').next().unwrap().parse().unwrap();
        let mut local = endpoint(id, port);
        local.role = role.into();
        local.dp_idx = match id { "worker0" => Some(0.into()), "worker1" => Some(1.into()), _ => None };
        endpoints.lock().unwrap().insert(id.into(), local.clone());
        let routes = endpoints.clone();
        let network = Arc::new(NativeTransport::new_with_inputs(local,
            Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
            Arc::new(move |_, node, inputs| {
                let routes = routes.clone();
                Box::pin(async move {
                    let id = if node.starts_with("worker.") {
                        format!("worker{}", inputs.and_then(|v| v["hash_id"].as_i64()).unwrap_or(0) % 2)
                    } else { "entry".into() };
                    routes.lock().unwrap().get(&id).cloned().ok_or_else(|| Error::Runtime("missing role".into()))
                })
            }), ["worker.interface.encode".into()].into_iter().collect(), Duration::from_secs(5)).unwrap());
        *holder.lock().unwrap() = Some(network.clone());
        let adapter = EngineTransport::new(network, "default".into(), &plan, role);
        let forwards = ForwardRegistry::new();
        forwards.register("entry.interface.frames", Arc::new(
            |_: ActivationPayload, _: &ForwardInvocation, emit: &mut (dyn FnMut(Fields) -> omni_flow_control::Result<()> + Send)| {
                for hash in 0..6 { emit(json!({"hash_id":hash}).as_object().unwrap().clone())?; }
                Ok(())
            })).unwrap();
        let seen = observed.clone();
        forwards.register("worker.interface.encode", Arc::new(
            move |input: ActivationPayload, invocation: &ForwardInvocation, emit: &mut (dyn FnMut(Fields) -> omni_flow_control::Result<()> + Send)| {
                let hash = input.flat()["hash_id"].as_i64().unwrap();
                assert_eq!(invocation.user_meta.get("dp_room"), Some(&json!(hash % 2)),
                    "each remote frame must use its selected replica, not the request default");
                seen.lock().unwrap().push((id, hash));
                emit(json!({"answer":hash}).as_object().unwrap().clone())
            })).unwrap();
        let engine = ControlFlowEngine::new(plan.clone(), forwards,
            EngineOptions { local_role: if colocated && id=="entry" {None}else{Some(role.into())}, worker_count: 8, ..Default::default() }, Some(adapter.clone())).unwrap();
        adapter.attach(&engine);
        engines.push(engine);
        servers.push(server);
    }
    let handle = engines[0].start_graph_call(RequestKey::new("s", "g").unwrap(), "run",
        json!({"input":1}).as_object().unwrap().clone(), json!({"dp_room":0}).as_object().unwrap().clone()).unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 7, "{results:?}");
    let mut actual = observed.lock().unwrap().clone();
    actual.sort();
    assert_eq!(actual, vec![("worker0",0),("worker0",2),("worker0",4),("worker1",1),("worker1",3),("worker1",5)]);
    for engine in &engines { wait(engine.close()).unwrap(); }
    for engine in &engines { assert_eq!(engine.snapshot()["contexts"], json!(0)); }
    for mut server in servers { server.stop(); }
}

#[test]
fn cleanup_rpc_retries_preserve_the_original_physical_outcome() {
    use omni_flow_control::{
        execution::{ControlFlowEngine, EngineOptions, ForwardRegistry},
        graph::{compiler::compile_graph, model::{Dependency, Node, StructuredGraph}},
        protocol::RequestKey,
        runtime::models::Fields,
        transport::{engine_adapter::EngineTransport, rpc},
    };
    use std::sync::Mutex;
    for failed in [true, false] {
        let mut graph = StructuredGraph::default();
        graph.add_graph_call(Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]));
        graph.add_interface(Node::interface("worker", "encode", vec![vec![Dependency::new("entry.graph_call.run", "input", "input")]]));
        let plan = Arc::new(compile_graph(&graph).unwrap());
        let holder: Arc<Mutex<Option<Arc<NativeTransport>>>> = Arc::new(Mutex::new(None));
        let target = holder.clone();
        let server = RpcServer::start("tcp://127.0.0.1:*", Encoding::Json, 4, 32,
            Arc::new(move |path, value| target.lock().unwrap().clone().unwrap().receive(path, &value))).unwrap();
        let port = server.endpoint().rsplit(':').next().unwrap().parse().unwrap();
        let local = endpoint("worker", port);
        let registry = Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
        registry.set_clock_value(0.0).unwrap();
        let network = Arc::new(NativeTransport::new(local.clone(), registry.clone(),
            Arc::new(|_, _| Err(Error::Runtime("unused routing".into()))), Duration::from_secs(3)).unwrap());
        *holder.lock().unwrap() = Some(network.clone());
        let adapter = EngineTransport::new(network.clone(), "default".into(), &plan, "worker");
        let engine = ControlFlowEngine::new(plan, ForwardRegistry::new(),
            EngineOptions { local_role: Some("worker".into()), ..Default::default() }, Some(adapter.clone())).unwrap();
        adapter.attach(&engine);
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        engine.set_native_context_initializer(Arc::new(move |context| {
            let count = count.clone();
            context.register_finalizer(Box::new(move || {
                count.fetch_add(1, Ordering::SeqCst);
                if failed { Err(Error::Runtime("physical cleanup unconfirmed".into())) } else { Ok(()) }
            }))
        })).unwrap();
        let key = RequestKey::new("cleanup-session", if failed {"failed"} else {"confirmed"}).unwrap();
        network.bind_request(&key, "default", local.clone()).unwrap();
        let context = engine.bootstrap_remote_handler(key.clone(), "worker.interface.encode", "default", Fields::new()).unwrap();
        let wire = json!({"request":key,"graph_id":"default","target_boot_id":local.boot_id});
        for attempt in 0..2 {
            let reply = rpc::request(server.endpoint(), "/_control_flow_cleanup_", wire.clone(), Duration::from_secs(3), Encoding::Json);
            if failed {
                assert!(!matches!(&reply, Ok(value) if value == &json!({})), "cleanup attempt {attempt} acknowledged an unconfirmed physical fence: {reply:?}");
            } else {
                assert_eq!(reply.unwrap(), json!({}));
            }
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1, "retry must join the original finalizer");
        if failed {
            assert!(engine.context_for_request(&key).is_some(), "unconfirmed cleanup must retain the original owner");
            assert!(!registry.is_terminal(&key));
        } else {
            assert!(engine.context_for_request(&key).is_none());
        }
        registry.set_clock_value(61.0).unwrap();
        let expired = rpc::request(server.endpoint(), "/_control_flow_cleanup_", wire.clone(), Duration::from_secs(3), Encoding::Json);
        assert!(!matches!(&expired, Ok(value) if value == &json!({})), "expired proof or failed owner cannot acknowledge cleanup: {expired:?}");
        if failed { assert!(engine.context_for_request(&key).is_some()); }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        drop(context);
        // A terminal/cancel marker alone is not physical cleanup evidence.
        let missing = RequestKey::new("cleanup-session", "missing").unwrap();
        registry.mark_terminal(&missing, None).unwrap();
        let reply = rpc::request(server.endpoint(), "/_control_flow_cleanup_",
            json!({"request":missing,"graph_id":"default","target_boot_id":local.boot_id}),
            Duration::from_secs(3), Encoding::Json);
        assert!(!matches!(&reply, Ok(value) if value == &json!({})), "logical terminal must not be a physical cleanup ACK");
    }
}

#[test]
fn work_destination_tuple_keeps_opaque_and_invalid_batch_boundaries() {
    use omni_flow_control::protocol::RequestKey;
    let request = RequestKey::new("tuple-test", "call").unwrap();
    let network = NativeTransport::new(
        endpoint("owner", 1),
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        Arc::new(|_, _| Err(Error::Runtime("unused route".into()))),
        Duration::from_secs(1),
    ).unwrap();
    let target = endpoint("worker", 2);
    let address = serde_json::to_string(&target).unwrap();
    let node = "worker.\\\"quoted\\\\节点";
    let valid = json!([node, address, {"ignored":[1,true,null]}, ["other"]]).to_string();
    let opaque = vec![
        "opaque".into(), "[1,2,3,4]".into(), "{}".into(),
        json!([node,address,"only-three"]).to_string(),
        json!([node,address,1,2,3]).to_string(),
        json!(["", "bad-address",1,2]).to_string(),
        format!("[\\\"node\\\",{},0,",serde_json::to_string(&address).unwrap()),
    ];
    network.register_work_destinations(&request, &opaque).unwrap();
    assert!(network.work_destinations(&request).is_empty());
    let prefix = format!("[{},{},", serde_json::to_string(node).unwrap(), serde_json::to_string(&address).unwrap());
    let oversized_number = format!("{prefix}1e400,null]");
    let deep_tail = format!("{prefix}{}0{},null]", "[".repeat(128), "]".repeat(128));
    // The workspace enables arbitrary_precision, so large JSON numbers remain valid.
    assert!(serde_json::from_str::<serde_json::Value>(&oversized_number).is_ok());
    network.register_work_destinations(&request, &[oversized_number]).unwrap();
    assert_eq!(network.work_destinations(&request), vec![(node.to_owned(), target.clone())]);
    network.drop_live_binding(&request);
    for rejected in [deep_tail] {
        assert!(serde_json::from_str::<serde_json::Value>(&rejected).is_err());
        network.register_work_destinations(&request, &[rejected]).unwrap();
        assert!(network.work_destinations(&request).is_empty(), "tail validation must match the existing JSON limits");
    }
    let invalid = json!(["next", "not-endpoint-json",null,null]).to_string();
    assert!(network.register_work_destinations(&request, &[valid.clone(),invalid]).is_err());
    assert!(network.work_destinations(&request).is_empty(), "failed batch must not publish earlier destinations");
    network.register_work_destinations(&request, &[valid.clone(), valid]).unwrap();
    assert_eq!(network.work_destinations(&request),vec![(node.to_owned(),target)]);
}
