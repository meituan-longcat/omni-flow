use indexmap::IndexMap;
use omni_flow_control::graph::collection::{
    bound_global_parameters, reachable_global_param_groups, reachable_nodes_for_graph_call,
};
use omni_flow_control::graph::model::{Dependency, Node, StrategyInfo, StructuredGraph};
use serde_json::{json, Value};

#[test]
fn actual_python_global_parameter_metadata_matches_native_queries() {
    let fixtures: Vec<Value> =
        serde_json::from_str(include_str!("graph_fixtures/gp_metadata.json")).unwrap();
    assert_eq!(fixtures.len(), 67);
    let mut reachability_queries = 0;
    let mut bound_queries = 0;
    for fixture in fixtures {
        let graph: StructuredGraph = serde_json::from_value(fixture["graph"].clone()).unwrap();
        for query in fixture["reachable"].as_array().unwrap() {
            let role = query["role"].as_str().unwrap();
            let interface = query["interface"].as_str().unwrap();
            assert_eq!(
                serde_json::to_value(reachable_global_param_groups(&graph, role, interface))
                    .unwrap(),
                query["groups"],
                "{} {role}.{interface}",
                fixture["source"]
            );
            assert_eq!(
                serde_json::to_value(reachable_nodes_for_graph_call(&graph, role, interface))
                    .unwrap(),
                query["nodes"],
                "{} {role}.{interface}",
                fixture["source"]
            );
            reachability_queries += 1;
        }
        let graphs: IndexMap<_, _> = [("fixture".into(), graph)].into();
        for query in fixture["bound"].as_array().unwrap() {
            let role = query["role"].as_str().unwrap();
            let actual = bound_global_parameters(&graphs, role);
            if query.get("error").is_some() {
                assert!(
                    actual.is_err(),
                    "{} {role} Python rejects this role binding",
                    fixture["source"]
                );
            } else {
                    let mut expected = query["expected"].clone();
                    if let Some(obj) = expected.as_object_mut() {
                        obj.remove("recomputability");
                    }
                assert_eq!(
                    serde_json::to_value(actual.unwrap()).unwrap(),
                        expected,
                    "{} {role}",
                    fixture["source"]
                );
            }
            bound_queries += 1;
        }
    }
    assert_eq!(reachability_queries, 386);
    assert_eq!(bound_queries, 241);
}

#[test]
fn global_parameter_refs_use_definition_capabilities_and_wait_only_edges_stay_unreachable() {
    let gp = |name: &str, equivalent: &str, is_ref: bool| {
        json!({"name":name,
        "params":{"name":name,"equivalent":equivalent,"is_ref":is_ref}})
    };
    let mut definition = StructuredGraph::default();
    definition
        .global_parameters
        .push(gp("pages", "kv_cache", false));
    let mut graph = StructuredGraph::default();
    graph
        .global_parameters
        .push(gp("pages", "pages", true));
    let mut call = Node::graph_call("entry", "run", vec![]);
    call.wait_outputs_or = vec![vec![Dependency::new(
        "unrelated.interface.only_wait",
        "value",
        "value",
    )]];
    graph.add_graph_call(call);
    let mut decode = Node::interface(
        "decode",
        "run",
        vec![vec![Dependency::new(
            "entry.graph_call.run",
            "data",
            "data",
        )]],
    );
    decode
        .global_parameters
        .push(gp("pages", "pages", true));
    decode.load_balance = Some(StrategyInfo {
        name: "KeyedLoadBalance".into(),
        details: [("keep_sequential_order".into(), json!(false))].into(),
    });
    graph.add_interface(decode);
    let mut unrelated = Node::interface("unrelated", "only_wait", vec![]);
    unrelated
        .global_parameters
        .push(gp("unreachable", "unreachable", false));
    graph.add_interface(unrelated);
    assert_eq!(
        reachable_global_param_groups(&graph, "entry", "run"),
        vec![(vec!["pages".to_owned()], vec!["decode".to_owned()])]
    );
    assert_eq!(
        reachable_nodes_for_graph_call(&graph, "entry", "run").1,
        vec![]
    );
    assert_eq!(
        reachable_global_param_groups(&graph, "missing", "run"),
        vec![]
    );
    let graphs = [
        ("definition".into(), definition),
        ("reference".into(), graph),
    ]
    .into();
    let bound = bound_global_parameters(&graphs, "decode").unwrap();
    assert_eq!(bound.equivalents["kv_cache"], "pages");
}
