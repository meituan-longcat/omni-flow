use indexmap::IndexMap;
use omni_flow_control::graph::collection::{
    assemble_graphs, build_name_to_gid, derive_graph_id, extract_role_flags, merge_role_flags,
    validate_graphs,
};
use omni_flow_control::graph::{Node, StructuredGraph};
use serde_json::json;

fn graph(role: &str, call: &str) -> StructuredGraph {
    let mut graph = StructuredGraph::default();
    graph.roles.push(role.into());
    graph.role_launch_orders.insert(role.into(), 1.into());
    graph.role_needs_kv_pool_barrier.insert(role.into(), true);
    graph.add_graph_call(Node::graph_call(role, call, vec![]));
    graph
}
#[test]
fn graph_ids_follow_first_graph_call_and_paths_only_supply_fallback() {
    let mut graph = graph("entry", "first");
    graph.add_graph_call(Node::graph_call("other", "second", vec![]));
    assert_eq!(derive_graph_id(&graph, "/some/unrelated.py"), "first");
    assert_eq!(
        derive_graph_id(&StructuredGraph::default(), "/some/fallback.py"),
        "fallback"
    );
    assert_eq!(derive_graph_id(&StructuredGraph::default(), ""), "graph");
    let graphs: IndexMap<_, _> = [("first".into(), graph)].into();
    assert_eq!(
        build_name_to_gid(&graphs),
        [
            ("first".into(), "first".to_string()),
            ("second".into(), "first".to_string())
        ]
        .into()
    );
}
#[test]
fn role_and_global_parameter_refs_require_unique_definitions_across_graphs() {
    let mut defined = graph("worker", "define");
    defined
        .global_parameters
        .push(json!({"name":"cache","params":{"name":"cache","equivalent":"kv_cache"}}));
    let mut reference = graph("entry", "ref");
    reference.ref_role_names.insert("worker".into());
    reference.ref_global_parameter_names.insert("cache".into());
    reference
        .global_parameters
        .push(json!({"name":"cache","params":{"name":"cache","is_ref":true}}));
    let mut graphs: IndexMap<_, _> = [
        ("define".into(), defined.clone()),
        ("ref".into(), reference.clone()),
    ]
    .into();
    assert!(validate_graphs(&graphs).is_ok());
    graphs["ref"]
        .role_launch_orders
        .insert("worker".into(), 1.into());
    assert!(validate_graphs(&graphs)
        .unwrap_err()
        .to_string()
        .contains("defined in multiple graphs"));
    graphs["ref"] = reference.clone();
    graphs["ref"].ref_role_names.insert("missing".into());
    assert!(validate_graphs(&graphs)
        .unwrap_err()
        .to_string()
        .contains("without a matching Role definition"));
    graphs["ref"] = reference.clone();
    graphs["ref"].global_parameters[0]["params"]["is_ref"] = json!(false);
    assert!(validate_graphs(&graphs)
        .unwrap_err()
        .to_string()
        .contains("GlobalParameters"));
    let single: IndexMap<_, _> = [("ref".into(), reference)].into();
    assert!(validate_graphs(&single)
        .unwrap_err()
        .to_string()
        .contains("[graph-ref]"));
}
#[test]
fn shared_interface_is_allowed_and_graph_call_names_are_unique() {
    let mut a = graph("a", "left");
    let mut b = graph("b", "right");
    a.add_interface(Node::interface("shared", "run", vec![]));
    b.add_interface(Node::interface("shared", "run", vec![]));
    let graphs = assemble_graphs(
        vec![
            ("left.py".into(), a.clone()),
            ("right.py".into(), b.clone()),
        ],
        "role",
    )
    .unwrap();
    assert!(validate_graphs(&graphs).is_ok());
    assert!(assemble_graphs(vec![], "role")
        .unwrap_err()
        .to_string()
        .contains("graph_path is empty"));
    b.add_graph_call(Node::graph_call("b", "left", vec![]));
    let duplicate: IndexMap<_, _> = [("left".into(), a.clone()), ("right".into(), b)].into();
    assert!(validate_graphs(&duplicate)
        .unwrap_err()
        .to_string()
        .contains("duplicate graph_call name"));
    assert!(
        assemble_graphs(vec![("a.py".into(), a.clone()), ("b.py".into(), a)], "role")
            .unwrap_err()
            .to_string()
            .contains("graph_id collision")
    );
}
#[test]
fn startup_flags_keep_resource_identity_and_merge_resources_without_changing_flags() {
    let mut a = graph("worker", "a");
    let mut node = Node::interface("worker", "run", vec![]);
    node.global_parameters
        .push(json!({"name":"cache_a","params":{"name":"physical_a","equivalent":"kv_cache"}}));
    node.global_parameters
        .push(json!({"name":"noise","params":{"name":"noise","equivalent":"audio_cache"}}));
    a.add_interface(node.clone());
    let flags = extract_role_flags(&a);
    assert_eq!(
        flags["worker"].kv_pool_resources,
        ["physical_a".into()].into()
    );
    let mut b = graph("worker", "b");
    node.global_parameters[0]["params"]["name"] = json!("physical_b");
    b.add_interface(node);
    let mut graphs: IndexMap<_, _> = [("a".into(), a), ("b".into(), b)].into();
    assert_eq!(
        merge_role_flags(&graphs).unwrap()["worker"].kv_pool_resources,
        ["physical_a".into(), "physical_b".into()].into()
    );
    graphs["b"]
        .role_launch_orders
        .insert("worker".into(), 2.into());
    assert!(merge_role_flags(&graphs).is_err());
}

#[test]
fn recorded_graphs_and_startup_flags_preserve_unbounded_launch_orders() {
    use omni_flow_control::graph::parser::{build_structured_graph, RecordedGraph};
    use omni_flow_control::roles::startup::StartupBarrier;

    let early: serde_json::Number = "-1208925819614629174706176".parse().unwrap();
    let worker: serde_json::Number = "1208925819614629174706176".parse().unwrap();
    let later: serde_json::Number = "1208925819614629174706177".parse().unwrap();
    let records: RecordedGraph = serde_json::from_value(json!({
        "declared_roles":["early","worker","later"],
        "roles":[
            {"name":"early","launch_order":early},
            {"name":"worker","launch_order":worker},
            {"name":"later","launch_order":later}
        ]
    }))
    .unwrap();
    let graph = build_structured_graph(&records).unwrap();
    assert_eq!(graph.role_launch_orders["early"], early);
    assert_eq!(graph.role_launch_orders["worker"], worker);
    assert_eq!(graph.role_launch_orders["later"], later);
    let flags = extract_role_flags(&graph);
    assert_eq!(flags["early"].launch_order, early);
    assert_eq!(flags["worker"].launch_order, worker);
    assert_eq!(flags["later"].launch_order, later);
    let encoded = serde_json::to_value(&graph).unwrap();
    let barrier = StartupBarrier::from_graphs("later", &json!([encoded]), &json!({})).unwrap();
    assert_eq!(
        barrier
            .expected
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec!["early", "worker"]
    );
    let graphs: IndexMap<_, _> = [
        ("first".into(), graph.clone()),
        ("second".into(), graph.clone()),
    ]
    .into();
    assert_eq!(
        merge_role_flags(&graphs).unwrap()["later"].launch_order,
        later
    );
    let mut changed = graphs;
    changed["second"]
        .role_launch_orders
        .insert("worker".into(), later);
    assert!(merge_role_flags(&changed).is_err());
}
