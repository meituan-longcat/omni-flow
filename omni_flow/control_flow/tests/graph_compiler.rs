use indexmap::IndexMap;
use omni_flow_control::graph::compiler::{
    CompileError, CountTerm, CountThreshold, GroupKind, ABC_MERGE_GROUP,
};
use omni_flow_control::graph::model::StrategyInfo;
use omni_flow_control::graph::{
    build_structured_graph, compile_graph, validate_static_plan, Dependency, Node, RecordedGraph,
    StructuredGraph,
};
use omni_flow_control::protocol::ids::PathToken;
use serde_json::{json, Value};

fn interface(name: &str, groups: Vec<Vec<Dependency>>) -> Node {
    Node::interface("worker", name, groups)
}
fn n(name: &str) -> String {
    format!("worker.interface.{name}")
}
fn g() -> &'static str {
    "entry.graph_call.start"
}
fn dep(source: &str, output: &str, target: &str) -> Dependency {
    Dependency::new(source, output, target)
}
fn start() -> Node {
    Node::graph_call(
        "entry",
        "start",
        vec![vec![Dependency::external("request")]],
    )
}
fn graph(nodes: Vec<Node>) -> StructuredGraph {
    let mut graph = StructuredGraph::default();
    for node in nodes {
        if node.call_name.is_empty() {
            graph.add_interface(node);
        } else {
            graph.add_graph_call(node);
        }
    }
    graph
}
fn diamond() -> StructuredGraph {
    graph(vec![
        start(),
        interface("left", vec![vec![dep(g(), "request", "request")]]),
        interface("right", vec![vec![dep(g(), "request", "request")]]),
        interface(
            "join",
            vec![vec![dep(&n("left"), "x", "x"), dep(&n("right"), "y", "y")]],
        ),
    ])
}

#[test]
fn production_graphs_match_frozen_python_compiler() {
    let fixtures: Vec<Value> =
        serde_json::from_str(include_str!("graph_fixtures/production.json")).unwrap();
    let mut compared = 0;
    for entry in fixtures {
        let Some(spec) = entry.get("graph") else {
            continue;
        };
        let graph: StructuredGraph = serde_json::from_value(spec.clone())
            .unwrap_or_else(|error| panic!("{}: {error}", entry["source"]));
        let compiled = compile_graph(&graph);
        if let Some(expected_error) = entry.get("compile_error") {
            let error = compiled.unwrap_err();
            assert_eq!(
                error.kind(),
                expected_error.as_str().unwrap(),
                "{}",
                entry["source"]
            );
        } else {
            let plan = compiled.unwrap_or_else(|error| panic!("{}: {error}", entry["source"]));
            assert!(
                validate_static_plan(&plan).is_empty(),
                "{}",
                entry["source"]
            );
            let mut actual = serde_json::to_value(&plan).unwrap();
            actual.as_object_mut().unwrap().remove("interface_nodes");
            actual.as_object_mut().unwrap().remove("parameter_subscriber_roles");
            actual.as_object_mut().unwrap().remove("graph_call_nodes");
            assert_eq!(actual, entry["expected"], "{}", entry["source"]);
            let roundtrip: omni_flow_control::graph::CompiledGraph =
                serde_json::from_value(serde_json::to_value(&plan).unwrap()).unwrap();
            assert_eq!(roundtrip, plan);
        }
        compared += 1;
    }
    assert_eq!(compared, 67, "production inventory unexpectedly changed");
}

#[test]
fn native_record_parser_and_compiler_match_actual_python_graphs() {
    let baseline: Vec<Value> =
        serde_json::from_str(include_str!("graph_fixtures/production.json")).unwrap();
    let records: Vec<Value> =
        serde_json::from_str(include_str!("graph_fixtures/production_records.json")).unwrap();
    assert_eq!(records.len(), baseline.len());
    let mut compared = 0;
    for (entry, original) in records.iter().zip(&baseline) {
        assert_eq!(entry["source"], original["source"]);
        let raw: RecordedGraph =
            serde_json::from_value(entry["records"].clone()).unwrap_or_else(|error| {
                panic!(
                    "{}: {error} ({})",
                    entry["source"],
                    entry.get("error_message").unwrap_or(&Value::Null)
                )
            });
        let graph = build_structured_graph(&raw)
            .unwrap_or_else(|error| panic!("{}: {error}", entry["source"]));
        assert_eq!(
            serde_json::to_value(omni_flow_control::graph::collection::extract_role_flags(
                &graph
            ))
            .unwrap(),
            original["role_flags"],
            "{} role startup flags",
            entry["source"]
        );
        for (name, node) in &graph.interface_nodes {
            assert_eq!(
                serde_json::to_value(&node.diamond_sources).unwrap(),
                original["graph"]["interface_nodes"][name]["diamond_sources"],
                "{} diamond metadata for {name}",
                entry["source"]
            );
        }
        for (name, node) in &graph.graph_call_nodes {
            assert_eq!(
                serde_json::to_value(&node.diamond_sources).unwrap(),
                original["graph"]["graph_call_nodes"][name]["diamond_sources"],
                "{} diamond metadata for {name}",
                entry["source"]
            );
        }
        let plan =
            compile_graph(&graph).unwrap_or_else(|error| panic!("{}: {error}", entry["source"]));
        let mut actual = serde_json::to_value(&plan).unwrap();
        actual.as_object_mut().unwrap().remove("interface_nodes");
            actual.as_object_mut().unwrap().remove("parameter_subscriber_roles");
        actual.as_object_mut().unwrap().remove("graph_call_nodes");
        assert_eq!(actual, original["expected"], "{}", entry["source"]);
        assert!(validate_static_plan(&plan).is_empty());
        compared += 1;
    }
    assert_eq!(compared, 67);
}

#[test]
fn diamond_anchor_is_rightmost_and_route_rejects_wrong_provider() {
    let plan = compile_graph(&diamond()).unwrap();
    let join = plan.group_plan(&n("join"), "input_0").unwrap();
    assert_eq!(join.kind, GroupKind::PrefixJoin);
    assert_eq!(join.join_scope.as_ref().unwrap().anchor_port.node_key, g());
    let slot = join
        .slots
        .iter()
        .find(|slot| slot.source_node == n("left"))
        .unwrap();
    assert_eq!(slot.target_slice, [g().into(), n("left")].into());
    let matcher = slot.route_matcher.as_ref().unwrap();
    let path: Vec<_> = [g().into(), n("left"), g().into(), n("left")]
        .into_iter()
        .enumerate()
        .map(|(ordinal, node)| {
            PathToken::new(
                node,
                format!("activation-{ordinal}"),
                ordinal as u64,
                format!("event-{ordinal}"),
            )
            .unwrap()
        })
        .collect();
    assert_eq!(matcher.locate_anchor(&path, None).unwrap(), 2);
    assert_eq!(matcher.occurrence_prefix(&path, None).unwrap(), path[..3]);
    assert!(matcher.matches(&path, Some("")));
    assert!(!matcher.matches(&path, Some(&n("right"))));
    assert!(!matcher.matches(&path[3..], None));
}

#[test]
fn consumer_devices_are_validated_per_original_abc_facet() {
    let mut sink = interface(
        "join",
        vec![vec![dep(g(), "x", "value")], vec![dep(g(), "y", "value")]],
    );
    sink.inputs_or[0][0].device = "accelerator".into();
    sink.activate_by_count.insert("value".into(), json!(1));
    let plan = compile_graph(&graph(vec![start(), sink.clone()])).unwrap();
    assert_eq!(
        plan.input_devices(&n("join"), "input_0")["value"],
        "accelerator"
    );
    assert_eq!(plan.input_devices(&n("join"), "input_1")["value"], "auto");
    assert!(plan.input_devices(&n("join"), ABC_MERGE_GROUP).is_empty());
    sink.inputs_or[0][0].device = "cuda:0".into();
    assert!(compile_graph(&graph(vec![start(), sink.clone()]))
        .unwrap_err()
        .to_string()
        .contains("invalid device"));
    sink.inputs_or[0][0].device = "cpu".into();
    let mut duplicate = sink.inputs_or[0][0].clone();
    duplicate.device = "accelerator".into();
    sink.inputs_or[0].push(duplicate);
    assert!(compile_graph(&graph(vec![start(), sink]))
        .unwrap_err()
        .to_string()
        .contains("conflicting input devices"));
}

#[test]
fn dynamic_counts_preserve_nested_sum_static_sum_and_arbitrary_precision() {
    let huge: Value = serde_json::from_str("18446744073709551616").unwrap();
    let mut sink = interface(
        "merge",
        vec![vec![dep(g(), "value", "value"), dep(g(), "count", "count")]],
    );
    sink.activate_by_count.insert(
        "value".into(),
        json!([1, [{"local_name":"worker.interface.count.count"}, 2], []]),
    );
    sink.activate_by_count
        .insert("count".into(), Value::Array(vec![huge.clone(), json!(3)]));
    let plan = compile_graph(&graph(vec![start(), sink.clone()])).unwrap();
    let abc = plan.group_plan(&n("merge"), ABC_MERGE_GROUP).unwrap();
    assert_eq!(
        abc.count_thresholds["value"],
        CountThreshold::Sum(vec![
            CountTerm::Static(1),
            CountTerm::Dynamic("count".into()),
            CountTerm::Static(2),
            CountTerm::Static(0)
        ])
    );
    assert_eq!(
        abc.count_thresholds["count"],
        CountThreshold::BigStatic("18446744073709551619".into())
    );
    assert_eq!(
        plan.field_dynamic_count(&n("merge"))["value"],
        json!(["count"])
    );
    let serialized = serde_json::to_string(&abc.count_thresholds).unwrap();
    assert!(serialized.contains("18446744073709551619"));
    assert!(!serialized.contains("\"18446744073709551619\""));
    sink.activate_by_count.insert("value".into(), json!(-1));
    assert!(compile_graph(&graph(vec![start(), sink.clone()]))
        .unwrap_err()
        .to_string()
        .contains("threshold must be >= 0"));
    sink.activate_by_count.insert("value".into(), json!(true));
    assert!(compile_graph(&graph(vec![start(), sink.clone()]))
        .unwrap_err()
        .to_string()
        .contains("no field identity"));
    sink.activate_by_count.clear();
    sink.activate_by_count.insert("absent".into(), json!(1));
    assert!(compile_graph(&graph(vec![start(), sink]))
        .unwrap_err()
        .to_string()
        .contains("not present in inputs_or"));
}

#[test]
fn independent_roots_dead_cycles_live_cycle_joins_and_abc_fold_reject() {
    let mut independent = diamond();
    independent.add_graph_call(Node::graph_call(
        "entry",
        "second",
        vec![vec![Dependency::external("other")]],
    ));
    independent
        .interface_nodes
        .get_mut(&n("right"))
        .unwrap()
        .inputs_or[0][0]
        .source = "entry.graph_call.second".into();
    assert!(matches!(
        compile_graph(&independent),
        Err(CompileError::AmbiguousJoinScope(_))
    ));
    let dead = graph(vec![
        interface("a", vec![vec![dep(&n("b"), "value", "value")]]),
        interface("b", vec![vec![dep(&n("a"), "value", "value")]]),
    ]);
    assert!(matches!(
        compile_graph(&dead),
        Err(CompileError::DeadStronglyConnectedComponent(_))
    ));
    let mut live = dead;
    live.add_graph_call(start());
    live.interface_nodes
        .get_mut(&n("a"))
        .unwrap()
        .inputs_or
        .push(vec![dep(g(), "request", "request")]);
    let plan = compile_graph(&live).unwrap();
    assert_eq!(plan.component_of[&n("a")], plan.component_of[&n("b")]);
    let mut cyclic_join = diamond();
    cyclic_join
        .interface_nodes
        .get_mut(&n("left"))
        .unwrap()
        .inputs_or
        .push(vec![dep(&n("join"), "feedback", "feedback")]);
    cyclic_join
        .interface_nodes
        .get_mut(&n("right"))
        .unwrap()
        .inputs_or[0][0]
        .source = n("left");
    assert!(matches!(
        compile_graph(&cyclic_join),
        Err(CompileError::AmbiguousJoinScope(_))
    ));
    let mut folded = diamond();
    folded
        .interface_nodes
        .get_mut(&n("join"))
        .unwrap()
        .activate_by_count
        .extend([("x".into(), json!(1)), ("y".into(), json!(1))]);
    folded.add_interface(interface(
        "downstream",
        vec![vec![
            dep(&n("join"), "result", "result"),
            dep(&n("right"), "y", "y"),
        ]],
    ));
    assert!(matches!(
        compile_graph(&folded),
        Err(CompileError::FoldedPathAnchor(_))
    ));
}

#[test]
fn slb_groups_share_logical_occurrence_lane_and_metadata_is_retained() {
    let mut graph = diamond();
    let sink = graph.interface_nodes.get_mut(&n("join")).unwrap();
    sink.inputs_or.push(sink.inputs_or[0].clone());
    sink.load_balance = Some(StrategyInfo {
        name: "SessionLoadBalance".into(),
        details: [("keep_sequential_order".into(), json!(true))].into(),
    });
    sink.input_name_map.insert("x".into(), "value".into());
    sink.output_name_map
        .insert("result".into(), "output".into());
    sink.config.insert("temperature".into(), json!(0.0));
    sink.passthrough_keys.insert(
        "trace".into(),
        [("return_none_if_missing".into(), json!(true))].into(),
    );
    sink.batching_strategy = Some(StrategyInfo {
        name: "BatchingStrategy.DynamicBatching".into(),
        details: IndexMap::new(),
    });
    let plan = compile_graph(&graph).unwrap();
    assert!(plan.is_slb(&n("join")));
    assert_eq!(plan.input_name_map(&n("join"))["x"], "value");
    assert_eq!(plan.output_name_map(&n("join"))["result"], "output");
    assert_eq!(plan.config_for(&n("join"))["temperature"], json!(0.0));
    assert_eq!(plan.batching_strategy(&n("join")), "DynamicBatching");
    for group in ["input_0", "input_1"] {
        let group = plan.group_plan(&n("join"), group).unwrap();
        assert_eq!(
            group.order_lane_id.as_deref(),
            Some("PREFIX::entry.graph_call.start->worker.interface.join")
        );
        assert_eq!(group.order_expected_groups, ["input_0", "input_1"]);
    }
    assert!(validate_static_plan(&plan).is_empty());
}

#[test]
fn keyed_routing_requires_field_in_every_alternative_before_abc_merge() {
    for abc in [false, true] {
        let mut sink = interface("encode", vec![
            vec![dep(g(), "image", "image"), dep(g(), "hash", "hash_id")],
            vec![dep(g(), "video", "video")],
        ]);
        sink.load_balance = Some(StrategyInfo { name: "KeyedLoadBalance".into(),
            details: IndexMap::from([("input_key_name".into(), json!("hash_id"))]) });
        if abc { sink.activate_by_count.insert("image".into(), json!(1)); }
        let error = compile_graph(&graph(vec![start(), sink.clone()])).unwrap_err().to_string();
        assert!(error.contains("inputs_or[1]") && error.contains("hash_id"), "{error}");
        sink.inputs_or[1].push(dep(g(), "hash", "hash_id"));
        assert!(compile_graph(&graph(vec![start(), sink])).is_ok());
    }
}

#[test]
fn keyed_routing_uses_local_name_and_rejects_invalid_configuration() {
    for key in [json!(""), json!("  "), json!(42), json!("original_hash")] {
        let mut sink = interface("encode", vec![vec![dep(g(), "original_hash", "hash_id")]]);
        sink.load_balance = Some(StrategyInfo { name: "KeyedLoadBalance".into(),
            details: IndexMap::from([("input_key_name".into(), key)]) });
        assert!(compile_graph(&graph(vec![start(), sink])).is_err());
    }
    let mut sink = interface("encode", vec![vec![dep(g(), "original_hash", "hash_id")]]);
    sink.load_balance = Some(StrategyInfo { name: "KeyedLoadBalance".into(),
        details: IndexMap::from([("input_key_name".into(), json!("hash_id"))]) });
    assert!(compile_graph(&graph(vec![start(), sink])).is_ok());
}

#[test]
fn global_parameter_subscriber_roster_is_complete_and_validated() {
    use omni_flow_control::graph::collection::validate_graphs;
    let mut worker=interface("consume",vec![vec![dep(g(),"request","request")]]);
    worker.global_parameters=vec![json!({"name":"history","params":{"is_ref":true}})];
    let mut graph=graph(vec![start(),worker]);
    graph.global_parameters=vec![json!({"name":"history","params":{"subscribers":["worker","entry"]}})];
    let plan=compile_graph(&graph).unwrap();
    assert_eq!(plan.parameter_subscriber_roles["history"].len(),2);
    // The complete potential roster must not expand actual call-scoped owners.
    assert_eq!(
        omni_flow_control::graph::collection::reachable_global_param_groups(&graph, "entry", "start"),
        vec![(vec!["history".to_owned()], vec!["worker".to_owned()])],
    );
    validate_graphs(&IndexMap::from([("g".into(),graph.clone())])).unwrap();
    graph.global_parameters[0]["params"]["subscribers"]=json!(["entry"]);
    assert!(compile_graph(&graph).unwrap_err().to_string().contains("omit"));
    graph.global_parameters[0]["params"]["subscribers"]=json!(["worker","missing"]);
    assert!(validate_graphs(&IndexMap::from([("g".into(),graph)])).unwrap_err().to_string().contains("unknown subscriber"));
}

#[test]
fn first_global_parameter_declaration_is_inherited_across_graph_references() {
    use omni_flow_control::graph::collection::assemble_graphs;
    let mut first=StructuredGraph::default();
    first.add_graph_call(Node::graph_call("entry","first",vec![vec![Dependency::external("x")]]));
    let mut produce=Node::interface("prefill","run",vec![vec![dep("entry.graph_call.first","x","x")]]);
    produce.global_parameters=vec![json!({"name":"history","params":{"is_ref":true}})];
    first.add_interface(produce);
    first.global_parameters=vec![json!({"name":"history","params":{"subscribers":["prefill","decode"]}})];
    let mut second=StructuredGraph::default();
    second.add_graph_call(Node::graph_call("entry","second",vec![vec![Dependency::external("x")]]));
    let mut consume=Node::interface("decode","run",vec![vec![dep("entry.graph_call.second","x","x")]]);
    consume.global_parameters=vec![json!({"name":"history","params":{"is_ref":true}})];
    second.add_interface(consume);
    second.global_parameters=vec![json!({"name":"history","params":{"is_ref":true}})];
    second.ref_global_parameter_names.insert("history".into());
    let graphs=assemble_graphs(vec![("first.py".into(),first),("second.py".into(),second)],"entry").unwrap();
    for graph in graphs.values() {
        let plan=compile_graph(graph).unwrap();
        assert_eq!(plan.parameter_subscriber_roles["history"], ["prefill".into(),"decode".into()].into());
    }
}

#[test]
fn ordered_input_affinity_is_rejected_before_execution() {
    let mut sink = interface("encode", vec![vec![dep(g(), "hash", "hash_id")]]);
    sink.load_balance = Some(StrategyInfo { name: "KeyedLoadBalance".into(),
        details: IndexMap::from([("input_key_name".into(), json!("hash_id")),
            ("keep_sequential_order".into(), json!(true))]) });
    let error=compile_graph(&graph(vec![start(),sink])).unwrap_err().to_string();
    assert!(error.contains("session-wide sequential order"),"{error}");
}

#[test]
fn preload_direction_is_parameter_scoped_and_feedback_stays_highest() {
    let mut p=Node::interface("producer","run",vec![vec![dep(g(),"request","request")]]);
    let mut d=Node::interface("consumer","run",vec![vec![dep("producer.interface.run","x","x")]]);
    p.global_parameters=vec![json!({"name":"cache"})];
    d.global_parameters=vec![json!({"name":"cache"})];
    let plan=compile_graph(&graph(vec![start(),p.clone(),d.clone()])).unwrap();
    assert_eq!(plan.parameter_preload_placements("producer.interface.run","cache")["consumer"],"highest");
    assert_eq!(plan.parameter_preload_placements("consumer.interface.run","cache")["producer"],"below_l1");
    assert!(plan.parameter_preload_placements("consumer.interface.run","unrelated").is_empty());
    assert_eq!(plan.parameter_preload_directions("producer.interface.run","cache")["consumer"],"forward");
    assert_eq!(plan.parameter_preload_directions("consumer.interface.run","cache")["producer"],"reverse");
    assert!(plan.parameter_preload_directions("consumer.interface.run","unrelated").is_empty());
    // Add a feedback activation: both consumers now belong to one SCC.
    p.inputs_or.push(vec![dep("consumer.interface.run","x","request")]);
    let plan=compile_graph(&graph(vec![start(),p,d])).unwrap();
    assert_eq!(plan.parameter_preload_placements("producer.interface.run","cache")["consumer"],"highest");
    assert_eq!(plan.parameter_preload_placements("consumer.interface.run","cache")["producer"],"highest");
    assert_eq!(plan.parameter_preload_directions("producer.interface.run","cache")["consumer"],"peer");
    assert_eq!(plan.parameter_preload_directions("consumer.interface.run","cache")["producer"],"peer");
}

#[test]
fn preload_role_with_both_ancestor_and_descendant_occurrences_keeps_l1() {
    let gp=vec![json!({"name":"state"})];
    let mut first=Node::interface("reused","first",vec![vec![dep(g(),"request","request")]]);first.global_parameters=gp.clone();
    let mut middle=Node::interface("middle","run",vec![vec![dep("reused.interface.first","x","x")]]);middle.global_parameters=gp.clone();
    let mut last=Node::interface("reused","last",vec![vec![dep("middle.interface.run","x","x")]]);last.global_parameters=gp;
    let plan=compile_graph(&graph(vec![start(),first,middle,last])).unwrap();
    assert_eq!(plan.parameter_preload_placements("middle.interface.run","state")["reused"],"highest");
    assert_eq!(plan.parameter_preload_directions("middle.interface.run","state")["reused"],"forward");
}

#[test]
fn unrelated_parameter_feedback_does_not_make_cache_cyclic() {
    let mut p=Node::interface("producer","run",vec![vec![dep(g(),"request","request")],vec![dep("relay.interface.run","x","request")]]);
    let mut d=Node::interface("consumer","run",vec![vec![dep("producer.interface.run","x","x")]]);
    let mut relay=Node::interface("relay","run",vec![vec![dep("consumer.interface.run","x","x")]]);
    p.global_parameters=vec![json!({"name":"cache"}),json!({"name":"other"})];
    d.global_parameters=vec![json!({"name":"cache"}),json!({"name":"other"})];
    relay.global_parameters=vec![json!({"name":"other"})];
    let plan=compile_graph(&graph(vec![start(),p,d,relay])).unwrap();
    assert_eq!(plan.parameter_preload_placements("consumer.interface.run","cache")["producer"],"below_l1");
    assert_eq!(plan.parameter_preload_placements("consumer.interface.run","other")["producer"],"highest");
    assert_eq!(plan.parameter_preload_directions("producer.interface.run","cache")["consumer"],"forward");
    assert_eq!(plan.parameter_preload_directions("consumer.interface.run","cache")["producer"],"reverse");
    assert_eq!(plan.parameter_preload_directions("consumer.interface.run","other")["producer"],"peer");
}

#[test]
fn non_causal_disjoint_siblings_publish_below_l1_while_downstream_stays_highest() {
    let gp = vec![json!({"name": "kv_cache"})];
    let mut branch_a = Node::interface("branch_a", "run", vec![vec![dep(g(), "request", "request")]]);
    branch_a.global_parameters = gp.clone();
    let mut branch_b = Node::interface("branch_b", "run", vec![vec![dep(g(), "request", "request")]]);
    branch_b.global_parameters = gp.clone();
    let mut downstream = Node::interface(
        "downstream",
        "run",
        vec![
            vec![dep("branch_a.interface.run", "x", "x")],
            vec![dep("branch_b.interface.run", "x", "x")],
        ],
    );
    downstream.global_parameters = gp;
    let plan = compile_graph(&graph(vec![start(), branch_a, branch_b, downstream])).unwrap();
    assert_eq!(plan.parameter_preload_directions("branch_b.interface.run", "kv_cache")["branch_a"], "peer");
    assert_eq!(plan.parameter_preload_placements("branch_b.interface.run", "kv_cache")["branch_a"], "below_l1");
    assert_eq!(plan.parameter_preload_directions("branch_a.interface.run", "kv_cache")["branch_b"], "peer");
    assert_eq!(plan.parameter_preload_placements("branch_a.interface.run", "kv_cache")["branch_b"], "below_l1");
    assert_eq!(plan.parameter_preload_directions("branch_b.interface.run", "kv_cache")["downstream"], "forward");
    assert_eq!(plan.parameter_preload_placements("branch_b.interface.run", "kv_cache")["downstream"], "highest");
    assert_eq!(plan.parameter_preload_directions("downstream.interface.run", "kv_cache")["branch_a"], "reverse");
    assert_eq!(plan.parameter_preload_placements("downstream.interface.run", "kv_cache")["branch_a"], "below_l1");
    assert_eq!(plan.parameter_preload_directions("downstream.interface.run", "kv_cache")["branch_b"], "reverse");
    assert_eq!(plan.parameter_preload_placements("downstream.interface.run", "kv_cache")["branch_b"], "below_l1");
    assert_eq!(plan.parameter_preload_placements("branch_a.interface.run", "kv_cache")["branch_a"], "highest");
}

#[test]
fn explicit_global_parameter_topology_declares_per_role_upstream_and_downstream() {
    let gp = vec![json!({
        "name": "kv_cache",
        "params": {
            "topology": {
                "short_p": { "upstream": [], "downstream": ["dec"] },
                "long_p":  { "upstream": [], "downstream": ["dec"] },
                "dec":     { "upstream": ["short_p", "long_p"], "downstream": [] }
            }
        }
    })];
    let mut short_p = Node::interface("short_p", "run", vec![vec![dep(g(), "request", "request")]]);
    let mut long_p = Node::interface("long_p", "run", vec![vec![dep(g(), "request", "request")]]);
    let mut dec = Node::interface(
        "dec",
        "run",
        vec![
            vec![dep("short_p.interface.run", "x", "x")],
            vec![dep("long_p.interface.run", "x", "x")],
        ],
    );
    short_p.global_parameters = gp.clone();
    long_p.global_parameters = gp.clone();
    dec.global_parameters = gp;
    let plan = compile_graph(&graph(vec![start(), short_p, long_p, dec])).unwrap();

    // Short/long siblings no longer leak into each other as peers when explicit topology is declared.
    let short_rel = plan.parameter_subscription_relations("short_p.interface.run", "kv_cache");
    assert!(short_rel.upstream.is_empty());
    assert!(short_rel.peers.is_empty());
    assert_eq!(
        short_rel.downstream,
        std::collections::BTreeSet::from(["dec".to_string()])
    );
    assert_eq!(plan.parameter_preload_directions("short_p.interface.run", "kv_cache").len(), 1);
    assert_eq!(plan.parameter_preload_directions("short_p.interface.run", "kv_cache")["dec"], "forward");
    assert_eq!(plan.parameter_preload_placements("short_p.interface.run", "kv_cache")["dec"], "highest");

    let dec_rel = plan.parameter_subscription_relations("dec.interface.run", "kv_cache");
    assert_eq!(
        dec_rel.upstream,
        std::collections::BTreeSet::from(["short_p".to_string(), "long_p".to_string()])
    );
    assert!(dec_rel.downstream.is_empty());
    assert_eq!(plan.parameter_preload_directions("dec.interface.run", "kv_cache")["short_p"], "reverse");
    assert_eq!(plan.parameter_preload_placements("dec.interface.run", "kv_cache")["long_p"], "below_l1");
}

#[test]
fn recorded_input_defaults_are_versioned_without_overriding_explicit_devices() {
    let fixture:Vec<Value>=serde_json::from_str(include_str!("graph_fixtures/production_records.json")).unwrap();
    let raw=fixture.iter().find(|entry|entry["records"]["roles"].as_array().is_some_and(|roles|
        roles.iter().any(|role|role["calls"].as_array().is_some_and(|calls|!calls.is_empty())))).unwrap()["records"].clone();
    for version in [None,Some(1),Some(2)] {
        let mut records:RecordedGraph=serde_json::from_value(raw.clone()).unwrap();records.record_version=version;
        let graph=build_structured_graph(&records).unwrap();
        let expected=if version==Some(2) {"auto"} else {"cpu"};
        let mut defaults=0;
        for node in graph.interface_nodes.values().chain(graph.graph_call_nodes.values()) {
            for dependency in node.inputs_or.iter().flatten() {
                if dependency.device!="accelerator" {assert_eq!(dependency.device,expected);defaults+=1;}
            }
        }
        assert!(defaults>0);
        // Explicit attributes remain authoritative, including explicit auto
        // in a legacy record and explicit CPU in a current record.
        for device in ["cpu","accelerator","auto"] {
            let mut explicit_records=records.clone();
            for role in &mut explicit_records.roles {
                for call in &mut role.calls {
                    for key in ["inputs","inputs_or"] {
                        if let Some(value)=call.kwargs.get_mut(key) {
                            fn annotate(value:&mut Value,device:&str) {
                                if let Value::Array(values)=value {for value in values {annotate(value,device);}}
                                else {*value=json!({"kind":"attribute","device":device,"value":value.clone()});}
                            }
                            annotate(value,device);
                        }
                    }
                }
            }
            let explicit=build_structured_graph(&explicit_records).unwrap();
            assert!(explicit.interface_nodes.values().chain(explicit.graph_call_nodes.values())
                .flat_map(|node|node.inputs_or.iter().flatten()).all(|dep|dep.device==device));
        }
    }
    for version in [0,3,u32::MAX] {
        let mut records:RecordedGraph=serde_json::from_value(raw.clone()).unwrap();records.record_version=Some(version);
        assert!(build_structured_graph(&records).unwrap_err().to_string().contains("unsupported graph record version"));
    }
}

#[test]
fn inputs_or_alternative_branch_role_is_optional_for_graph_satisfiability() {
    use std::collections::BTreeSet;
    let mut origin = start();
    origin.wait_outputs_or = vec![vec![dep("llm.interface.generate", "out", "out")]];
    let structured = graph(vec![
        origin,
        Node::interface("entry", "cache_route", vec![vec![dep(g(), "request", "request")]]),
        Node::interface(
            "llm_prefill",
            "generate",
            vec![vec![
                dep("entry.interface.cache_route", "to_short", "to_short"),
                dep("entry.interface.cache_route", "tokens", "tokens"),
            ]],
        ),
        Node::interface(
            "llm_prefill_long",
            "generate",
            vec![vec![
                dep("entry.interface.cache_route", "to_long", "to_long"),
                dep("entry.interface.cache_route", "tokens", "tokens"),
            ]],
        ),
        Node::interface(
            "llm",
            "generate",
            vec![
                vec![dep("llm_prefill.interface.generate", "handoff", "handoff")],
                vec![dep("llm_prefill_long.interface.generate", "handoff", "handoff")],
            ],
        ),
    ]);
    let compiled = compile_graph(&structured).unwrap();
    let only_short: BTreeSet<String> =
        ["entry", "llm_prefill", "llm"].into_iter().map(str::to_owned).collect();
    assert!(compiled.is_satisfiable_with_roles(&only_short));
    let no_prefill: BTreeSet<String> =
        ["entry", "llm"].into_iter().map(str::to_owned).collect();
    assert!(!compiled.is_satisfiable_with_roles(&no_prefill));
    let no_decode: BTreeSet<String> =
        ["entry", "llm_prefill"].into_iter().map(str::to_owned).collect();
    assert!(!compiled.is_satisfiable_with_roles(&no_decode));
}
