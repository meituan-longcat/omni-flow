use super::*;
use crate::graph::{compiler::compile_graph,model::{StructuredGraph,Node,Dependency}};
use omni_native_runtime::{execution_domain::ExecutionDomain,task};
use std::time::Duration;
#[test]
fn configured_interface_capacity_is_independent_and_conflicts_are_rejected() {
    let mut graph=StructuredGraph::default();
    graph.add_graph_call(Node::graph_call("entry","run",vec![vec![Dependency::external("input")]]));
    let engine=ControlFlowEngine::new(Arc::new(compile_graph(&graph).unwrap()),ForwardRegistry::new(),
        EngineOptions {worker_count:2,..Default::default()},None).unwrap();
    assert!(engine.interface_execution_domain("parse",Some(0)).is_err());
    let parse=engine.interface_execution_domain("parse",Some(1)).unwrap();
    assert!(engine.interface_execution_domain("parse",Some(2)).is_err());
    let same=engine.interface_execution_domain("parse",Some(1)).unwrap();
    let generate=engine.interface_execution_domain("generate",Some(2)).unwrap();
    let (release,wait)=mpsc::channel();let (entered,ready)=mpsc::channel();
    let busy={let _scope=ExecutionDomain::enter(Some(parse));task::submit_business_cpu(move || {
        entered.send(()).unwrap();wait.recv_timeout(Duration::from_secs(5)).unwrap();
    }).unwrap()};
    ready.recv_timeout(Duration::from_secs(5)).unwrap();
    let queued={let _scope=ExecutionDomain::enter(Some(same));task::submit_business_cpu(||3).unwrap()};
    let (done,progress)=mpsc::channel();
    let parallel={let _scope=ExecutionDomain::enter(Some(generate));task::submit_business_cpu(move ||done.send(()).unwrap()).unwrap()};
    let progressed=progress.recv_timeout(Duration::from_secs(5));
    release.send(()).unwrap();busy.blocking_wait().unwrap();parallel.blocking_wait().unwrap();
    assert!(progressed.is_ok());assert_eq!(queued.blocking_wait(),Some(3));
    assert_eq!(engine.inner.interface_pools.lock().unwrap().len(),2);
}
