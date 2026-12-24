//! Capture generation filtering and causal identity for local compute workers.
use super::{unique_hex, SpanKey};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ComputeLink {
    pub key: Option<SpanKey>,
    pub recorder_id: Option<u64>,
    pub epoch: Option<u64>,
}

pub fn merge_link_indices(groups: &[Vec<ComputeLink>]) -> Vec<(usize, usize)> {
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for (group_index, group) in groups.iter().enumerate() {
        for (link_index, link) in group.iter().enumerate() {
            if seen.insert(link.clone()) {
                result.push((group_index, link_index));
            }
        }
    }
    result
}

pub fn scope_plan(
    links: &[ComputeLink],
    recorder_id: Option<u64>,
    epoch: Option<u64>,
    role: &str,
    name: &str,
    shared: bool,
) -> Value {
    let selected: Vec<_> = links
        .iter()
        .enumerate()
        .filter(|(_, link)| match recorder_id {
            Some(id) => link.recorder_id == Some(id) && link.epoch == epoch,
            None => link.recorder_id.is_none(),
        })
        .map(|(i, _)| i)
        .collect();
    if selected.is_empty() || recorder_id.is_none() {
        return json!({"selected": selected, "key": null, "attrs": null});
    }
    let parents: Vec<_> = selected
        .iter()
        .filter_map(|i| links[*i].key.as_ref())
        .collect();
    let requests: HashSet<_> = parents.iter().map(|p| (&p.session_id, &p.gc_id)).collect();
    let shared = shared || requests.len() != 1;
    let (session, gc) = if shared {
        ("__compute_batch__".into(), unique_hex())
    } else {
        let (session, gc) = requests.into_iter().next().unwrap();
        (session.clone(), gc.clone())
    };
    let key = SpanKey {
        session_id: session,
        gc_id: gc,
        role: role.into(),
        node: format!("compute/{name}"),
        activation_id: unique_hex(),
        or_group: String::new(),
    };
    json!({
        "selected": selected,
        "key": key,
        "attrs": {
            "shared_work": shared,
            "clock": "cpu_monotonic",
            "request_links": parents.into_iter().map(|p| json!({"parent_span": p})).collect::<Vec<_>>(),
        },
    })
}
