use super::{Index, PathToken};
use ahash::AHashMap;
use smallvec::SmallVec;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathOrder {
    Before,
    After,
    Equivalent,
    Incomparable,
}

pub fn longest_common_prefix<'a>(
    paths: impl IntoIterator<Item = &'a [PathToken]>,
) -> &'a [PathToken] {
    let mut paths = paths.into_iter();
    let Some(mut prefix) = paths.next() else {
        return &[];
    };
    for path in paths {
        let count = prefix.iter().zip(path).take_while(|(a, b)| a == b).count();
        prefix = &prefix[..count];
        if prefix.is_empty() {
            break;
        }
    }
    prefix
}

pub fn compare_paths(left: &[PathToken], right: &[PathToken]) -> PathOrder {
    if left.len() != right.len()
        || left
            .iter()
            .zip(right)
            .any(|(a, b)| a.node_key() != b.node_key())
    {
        return PathOrder::Incomparable;
    }
    match left
        .iter()
        .map(PathToken::yield_ordinal)
        .cmp(right.iter().map(PathToken::yield_ordinal))
    {
        Ordering::Less => PathOrder::Before,
        Ordering::Equal => PathOrder::Equivalent,
        Ordering::Greater => PathOrder::After,
    }
}

/// Return input positions in stable topological order. All equal-ordinal items
/// in a shape must complete before that shape's next layer becomes ready.
/// O(n log n) storage/work, rather than materializing O(n²) precedence edges.
pub fn stable_topological_order(paths: &[(&[PathToken], u64)]) -> Vec<usize> {
    if paths.len() <= 1 {
        return (0..paths.len()).collect();
    }
    let first_path = paths[0].0;
    let path_len = first_path.len();
    let mut all_u64 = true;
    let mut single_shape = true;
    for &(p, _) in paths {
        if p.len() != path_len {
            single_shape = false;
        }
        for (idx, tok) in p.iter().enumerate() {
            if tok.yield_ordinal().as_u64().is_none() {
                all_u64 = false;
                break;
            }
            if single_shape && tok.node_key() != first_path[idx].node_key() {
                single_shape = false;
            }
        }
        if !all_u64 {
            break;
        }
    }
    if all_u64 && single_shape {
        let mut result: Vec<usize> = (0..paths.len()).collect();
        result.sort_unstable_by(|&a, &b| {
            let (pa, arr_a) = paths[a];
            let (pb, arr_b) = paths[b];
            for (ta, tb) in pa.iter().zip(pb) {
                let ord = ta
                    .yield_ordinal()
                    .as_u64()
                    .unwrap()
                    .cmp(&tb.yield_ordinal().as_u64().unwrap());
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            arr_a.cmp(&arr_b).then_with(|| a.cmp(&b))
        });
        return result;
    }
    if all_u64 {
        let mut shape_to_group: AHashMap<SmallVec<[&str; 4]>, usize> = AHashMap::with_capacity(4);
        let mut groups: Vec<Vec<(SmallVec<[u64; 4]>, u64, usize)>> = Vec::with_capacity(4);
        for (i, &(path, arrival)) in paths.iter().enumerate() {
            let mut shape: SmallVec<[&str; 4]> = SmallVec::with_capacity(path.len());
            let mut ordinals: SmallVec<[u64; 4]> = SmallVec::with_capacity(path.len());
            for tok in path {
                shape.push(tok.node_key());
                ordinals.push(tok.yield_ordinal().as_u64().unwrap());
            }
            let group_id = match shape_to_group.get(&shape) {
                Some(&id) => id,
                None => {
                    let id = groups.len();
                    shape_to_group.insert(shape, id);
                    groups.push(Vec::new());
                    id
                }
            };
            groups[group_id].push((ordinals, arrival, i));
        }
        let mut cursors: SmallVec<[usize; 8]> = SmallVec::with_capacity(groups.len());
        let mut remaining: SmallVec<[usize; 8]> = SmallVec::with_capacity(groups.len());
        let mut ready = BinaryHeap::with_capacity(paths.len());
        for (group_id, items) in groups.iter_mut().enumerate() {
            items.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
            let first_ord = &items[0].0;
            let mut end = 1;
            while end < items.len() && items[end].0 == *first_ord {
                end += 1;
            }
            for item in &items[..end] {
                ready.push(Reverse((item.1, item.2, group_id)));
            }
            cursors.push(end);
            remaining.push(end);
        }
        let mut result = Vec::with_capacity(paths.len());
        while let Some(Reverse((_, i, group_id))) = ready.pop() {
            result.push(i);
            remaining[group_id] -= 1;
            if remaining[group_id] == 0 {
                let start = cursors[group_id];
                let items = &groups[group_id];
                if start < items.len() {
                    let layer_ord = &items[start].0;
                    let mut end = start + 1;
                    while end < items.len() && items[end].0 == *layer_ord {
                        end += 1;
                    }
                    for item in &items[start..end] {
                        ready.push(Reverse((item.1, item.2, group_id)));
                    }
                    cursors[group_id] = end;
                    remaining[group_id] = end - start;
                }
            }
        }
        return result;
    }
    type Layers = BTreeMap<Vec<Index>, Vec<usize>>;
    let mut groups: HashMap<Vec<&str>, Layers> = HashMap::new();
    for (i, (path, _)) in paths.iter().enumerate() {
        let shape = path.iter().map(|t| t.node_key()).collect();
        let ordinals = path.iter().map(|t| t.yield_ordinal().clone()).collect();
        groups
            .entry(shape)
            .or_default()
            .entry(ordinals)
            .or_default()
            .push(i);
    }
    let groups: Vec<Vec<Vec<usize>>> = groups
        .into_values()
        .map(|layers| layers.into_values().collect())
        .collect();
    let mut remaining: Vec<Vec<usize>> = groups
        .iter()
        .map(|layers| layers.iter().map(Vec::len).collect())
        .collect();
    let mut ready = BinaryHeap::new();
    for (group, layers) in groups.iter().enumerate() {
        for &i in &layers[0] {
            ready.push(Reverse((paths[i].1, i, group, 0)));
        }
    }
    let mut result = Vec::with_capacity(paths.len());
    while let Some(Reverse((_, i, group, layer))) = ready.pop() {
        result.push(i);
        remaining[group][layer] -= 1;
        if remaining[group][layer] == 0 && layer + 1 < groups[group].len() {
            for &j in &groups[group][layer + 1] {
                ready.push(Reverse((paths[j].1, j, group, layer + 1)));
            }
        }
    }
    result
}
