use omni_flow_control::graph::{topology, StructuredGraph};
use serde_json::Value;

#[test]
fn existing_python_public_topology_semantics_match_all_frozen_graphs() {
    let fixtures: Vec<Value> =
        serde_json::from_str(include_str!("graph_fixtures/topology.json")).unwrap();
    assert_eq!(fixtures.len(), 67);
    for fixture in fixtures {
        let graph: StructuredGraph = serde_json::from_value(fixture["graph"].clone()).unwrap();
        for query in fixture["downstream"].as_array().unwrap() {
            let actual = topology::analyze_downstream(
                &graph,
                query["role"].as_str().unwrap(),
                query["interface"].as_str().unwrap(),
                &serde_json::from_value::<Vec<String>>(query["output_keys"].clone()).unwrap(),
                query["parents"].as_array().unwrap(),
                &query["root_path"],
                query["active_graph_call_name"].as_str(),
            );
            assert_eq!(
                actual, query["expected"],
                "source={}, role={}, interface={}, output={}",
                fixture["source"], query["role"], query["interface"], query["output_keys"]
            );
        }
        let query = &fixture["reachable"];
        assert_eq!(
            serde_json::to_value(topology::target_reachable(
                &graph,
                query["next"].as_array().unwrap(),
                query["target"].as_array().unwrap()
            ))
            .unwrap(),
            query["expected"],
            "{}",
            fixture["source"]
        );
    }
}
