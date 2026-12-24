use omni_flow_control::graph::model::StrategyInfo;
use omni_flow_control::graph::{compile_graph, Dependency, Node, StructuredGraph};
use omni_flow_control::protocol::events::{Event, LeaseOutcome};
use omni_flow_control::protocol::ids::RequestKey;
use omni_flow_control::runtime::deterministic::{
    once_handler, stream_handler, DeterministicEngine, ForwardFrames,
};
use omni_flow_control::runtime::forward::ForwardRunner;
use omni_flow_control::runtime::models::Fields;
use omni_flow_control::Error;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

fn fields(value: Value) -> Fields {
    value.as_object().unwrap().clone()
}
fn make_engine(streaming: bool, empty: bool) -> DeterministicEngine {
    let mut graph = StructuredGraph::default();
    graph.add_graph_call(Node::graph_call(
        "entry",
        "start",
        vec![vec![Dependency::external("request")]],
    ));
    graph.add_interface(Node::interface(
        "worker",
        "echo",
        vec![vec![Dependency::new(
            "entry.graph_call.start",
            "request",
            "request",
        )]],
    ));
    let mut sink_node = Node::interface(
        "worker",
        "sink",
        vec![vec![Dependency::new(
            "worker.interface.echo",
            "value",
            "value",
        )]],
    );
    if streaming {
        sink_node.load_balance = Some(StrategyInfo {
            name: "SessionLoadBalance".into(),
            details: [("keep_sequential_order".into(), json!(true))].into(),
        });
    }
    graph.add_interface(sink_node);
    let echo = if empty {
        stream_handler(|_| Ok(Box::new(std::iter::empty()) as ForwardFrames))
    } else if streaming {
        stream_handler(move |_| {
            Ok(Box::new(
                [
                    Ok(fields(json!({"value":0}))),
                    Ok(fields(json!({"value":1}))),
                    Ok(fields(json!({"value":2}))),
                ]
                .into_iter(),
            ) as ForwardFrames)
        })
    } else {
        once_handler(|payload| Ok(fields(json!({"value":payload.flat()["request"]}))))
    };
    let sink = once_handler(|_| Ok(Fields::new()));
    DeterministicEngine::new(
        Arc::new(compile_graph(&graph).unwrap()),
        [
            ("worker.interface.echo".into(), echo),
            ("worker.interface.sink".into(), sink),
        ]
        .into(),
    )
}
fn seed(engine: &mut DeterministicEngine) {
    let routes = engine.routes_from("entry.graph_call.start").unwrap();
    let mut runner = ForwardRunner::new(
        RequestKey::new("session", "call").unwrap(),
        "root-activation".into(),
        "entry.graph_call.start".into(),
        vec![],
        routes,
        HashMap::new(),
        None,
    );
    runner
        .push_yield(&fields(json!({"request":7})), |event| {
            engine.transport.send(event);
            Ok(())
        })
        .unwrap();
    runner
        .finish(LeaseOutcome::Success, None, |_| {
            panic!("nonempty source emits no terminal")
        })
        .unwrap();
}

#[test]
fn standalone_graph_executes_through_native_reducer_and_routes_without_python() {
    let mut engine = make_engine(false, false);
    seed(&mut engine);
    engine.deliver_all(false).unwrap();
    assert_eq!(engine.actions.len(), 1);
    engine.run_ready().unwrap();
    assert_eq!(engine.completed.len(), 1);
    assert_eq!(engine.transport.pending.len(), 1);
    engine.deliver_all(false).unwrap();
    assert_eq!(engine.actions[0].payload.flat()["value"], json!(7));
    engine.run_ready().unwrap();
    assert_eq!(engine.completed.len(), 2);
    assert!(engine.runtime.running_activations().next().is_none());
    engine
        .runtime
        .discard_request(&RequestKey::new("session", "call").unwrap())
        .unwrap();
    engine.close();
    assert!(engine
        .receive(engine.transport.delivered[0].clone())
        .is_err());
}

#[test]
fn reverse_stream_preserves_explicit_predecessor_order() {
    let mut engine = make_engine(true, false);
    seed(&mut engine);
    engine.deliver_all(false).unwrap();
    engine.run_ready().unwrap();
    assert_eq!(engine.transport.pending.len(), 3);
    engine.deliver_all(true).unwrap();
    assert_eq!(
        engine
            .actions
            .iter()
            .map(|action| action.payload.flat()["value"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [0]
    );
    engine.run_ready().unwrap();
    assert_eq!(engine.completed.len(), 4);
    assert_eq!(
        engine
            .completed
            .iter()
            .skip(1)
            .map(|action| action.payload.flat()["value"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn empty_forward_emits_terminal_settlement_and_skips_downstream() {
    let mut engine = make_engine(false, true);
    seed(&mut engine);
    engine.deliver_all(false).unwrap();
    engine.run_ready().unwrap();
    assert!(matches!(
        engine.transport.pending[0],
        Event::ActivationTerminalSettlement(_)
    ));
    engine.deliver_all(false).unwrap();
    assert!(engine.actions.is_empty());
    assert_eq!(engine.completed.len(), 1);
}

#[test]
fn streaming_error_keeps_already_emitted_frames_and_settles_source() {
    let mut engine = make_engine(false, false);
    engine.handlers.insert(
        "worker.interface.echo".into(),
        stream_handler(|_| {
            Ok(Box::new(
                [
                    Ok(fields(json!({"value":1}))),
                    Err(Error::Runtime("business failed".into())),
                    Ok(fields(json!({"value":2}))),
                ]
                .into_iter(),
            ) as ForwardFrames)
        }),
    );
    seed(&mut engine);
    engine.deliver_all(false).unwrap();
    let action = engine.actions.pop_front().unwrap();
    let result = engine.execute(action).unwrap();
    assert_eq!(result.yield_count, 1);
    assert_eq!(result.outcome, LeaseOutcome::Failed);
    assert!(result.error.unwrap().contains("business failed"));
    assert_eq!(engine.transport.pending.len(), 1);
    engine.deliver_all(false).unwrap();
    assert_eq!(engine.actions[0].payload.flat()["value"], json!(1));
    engine.run_ready().unwrap();
    assert_eq!(engine.completed.len(), 2);
}

#[test]
fn slb_empty_anchor_settles_without_creating_a_logical_yield() {
    let mut engine = make_engine(true, true);
    seed(&mut engine);
    engine.deliver_all(false).unwrap();
    engine.run_ready().unwrap();
    engine.deliver_all(false).unwrap();
    assert!(engine.actions.is_empty());
    engine.runtime.discard_request(&RequestKey::new("session", "call").unwrap()).unwrap();
    engine.close();
}
