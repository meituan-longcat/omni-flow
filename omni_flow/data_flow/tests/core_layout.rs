use omni_flow_data_flow_v2::core::layout::*;
use std::collections::{BTreeMap, BTreeSet};

fn limits() -> LayoutLimits {
    LayoutLimits { max_atoms: 16384, max_shards: 128, max_page_bytes: 1 << 24,
        max_copy_steps: 1 << 20, max_batch_pages: 32, max_batch_bytes: 1 << 28 }
}
fn axis(names: &[&str]) -> Vec<String> { names.iter().map(|s| s.to_string()).collect() }
fn layout(heads: &[&str]) -> LayoutSpec {
    LayoutSpec { version: 2, sub_axes: vec![axis(&["kv"])], slice_axes: vec![axis(heads)],
        tensor: TensorSchema { page_size: 3, mid_shape: vec![2], post_shape: vec![2],
            dtype: DType::F32, dummy_prefix_rows: 0, sliding_window: None },
        codec: Codec::L1Block {} }
}
fn shard(id: &str, spec: LayoutSpec) -> ShardSpec {
    ShardSpec { id: id.into(), layout: spec, replica_group: None,
        peer: Some(Peer { endpoint: "node-a".into(), boot_epoch: 1 }) }
}
fn tuples(axes: &[Vec<String>]) -> Vec<Vec<String>> {
    let mut result = vec![vec![]];
    for axis in axes {
        result = result.iter().flat_map(|p| axis.iter().map(move |s| {
            let mut p = p.clone(); p.push(s.clone()); p
        })).collect();
    }
    result
}
// Independent reference encoder: emit sequential storage bytes in codec loop
// order, never call production offsets or use a reshard plan as the oracle.
fn data(spec: &LayoutSpec, bias: u64) -> Vec<u8> {
    // Distinct typed groups may have identical labels and byte widths. Their
    // fixtures must still differ so cross-dtype source aliasing is detectable.
    let bias = bias + spec.tensor.dtype as u64 * 97;
    fn row(out: &mut Vec<u8>, atom: &Atom, t: u64, m: u64, width: u64, bias: u64) {
        let mut seed = bias + 17;
        for label in atom.sub.iter().chain(&atom.slice) {
            for c in label.bytes() { seed = (seed * 31 + c as u64) % 65521; }
            seed = (seed * 17 + 3) % 65521;
        }
        for p in 0..width { out.push(((seed + t * 23 + m * 37 + p * 43) % 251) as u8); }
    }
    let mut output = Vec::new();
    let mid: u64 = spec.tensor.mid_shape.iter().product();
    let width = spec.tensor.post_shape.iter().product::<u64>() * spec.tensor.dtype.bytes();
    match &spec.codec {
        Codec::L1Block {} => {
            for sub in tuples(&spec.sub_axes) {
                for t in 0..spec.tensor.page_size {
                    for m in 0..mid {
                        for slice in tuples(&spec.slice_axes) {
                            row(&mut output, &Atom { sub: sub.clone(), slice }, t, m, width, bias);
                        }
                    }
                }
            }
        }
        Codec::Universal { atom_order } => {
            for atom in atom_order {
                for m in 0..mid {
                    for t in 0..spec.tensor.page_size { row(&mut output, atom, t, m, width, bias); }
                }
            }
        }
        Codec::OpaqueBlock {} => unreachable!("test helper only covers L1Block and Universal codecs"),
    }
    output
}
fn run(sources: Vec<ShardSpec>, targets: Vec<ShardSpec>) -> Vec<TargetRoute> {
    let plan = ReshardPlan::build(sources.clone(), targets.clone(), limits()).unwrap();
    let available = sources.iter().map(|s| s.id.clone()).collect();
    let bound = plan.bind_sources(&available).unwrap();
    let input: BTreeMap<_, _> = sources.iter().map(|s| (s.id.clone(), data(&s.layout, 0))).collect();
    let required: BTreeSet<_> = bound.routes().flat_map(|r| r.sources.iter().cloned()).collect();
    let inputs: BTreeMap<_, _> = input.iter().filter(|(id, _)| required.contains(*id))
        .map(|(id, bytes)| (id.clone(), bytes.as_slice())).collect();
    let mut output: BTreeMap<_, _> = targets.iter().map(|s| (s.id.clone(), vec![255u8; s.layout.compile(limits()).unwrap().bytes() as usize])).collect();
    let mut outputs: BTreeMap<_, _> = output.iter_mut().map(|(id, bytes)| (id.clone(), bytes.as_mut_slice())).collect();
    bound.execute_host(&inputs, &mut outputs).unwrap();
    for target in &targets { assert_eq!(output[&target.id], data(&target.layout, 0), "target {}", target.id); }
    bound.routes().cloned().collect()
}

#[test]
fn tp1_to_n_reorders_noncontiguous_labels_on_sender() {
    let routes = run(vec![shard("s", layout(&["h2", "h0", "h3", "h1"]))],
        vec![shard("z", layout(&["h3", "h1"])), shard("a", layout(&["h0", "h2"]))]);
    assert!(routes.iter().all(|r| matches!(r.placement, Placement::Sender { .. })));
}

#[test]
fn tp_n_to_1_gathers_on_receiver() {
    let routes = run(vec![shard("b", layout(&["h3", "h1"])), shard("a", layout(&["h0", "h2"]))],
        vec![shard("d", layout(&["h2", "h0", "h3", "h1"]))]);
    assert_eq!(routes[0].placement, Placement::Receiver);
    assert_eq!(routes[0].sources, vec!["a", "b"]);
}

#[test]
fn same_tp_reorder_is_not_direct_copy() {
    let routes = run(vec![shard("a", layout(&["h0", "h1"])), shard("b", layout(&["h2", "h3"]))],
        vec![shard("c", layout(&["h3", "h1"])), shard("d", layout(&["h2", "h0"]))]);
    assert!(routes.iter().all(|r| r.placement == Placement::Receiver));
}

#[test]
fn exact_shards_copy_direct_without_a_known_peer() {
    let mut source = shard("s", layout(&["h1", "h0"])); source.peer = None;
    let routes = run(vec![source.clone()], vec![shard("d", source.layout)]);
    assert_eq!(routes[0].placement, Placement::Direct);
}

#[test]
fn multi_axis_sub_slice_and_mid_post_permutation_preserves_every_byte() {
    let mut source = layout(&["h2", "h0", "h1"]);
    source.sub_axes = vec![axis(&["v", "k"]), axis(&["layer1", "layer0"])];
    source.slice_axes.push(axis(&["part1", "part0"]));
    source.tensor.mid_shape = vec![2, 2]; source.tensor.post_shape = vec![2, 3];
    let mut target = source.clone();
    for a in target.sub_axes.iter_mut().chain(&mut target.slice_axes) { a.reverse(); }
    let routes = run(vec![shard("s", source)], vec![shard("d", target)]);
    assert_eq!(routes[0].placement, Placement::Receiver);
}

#[test]
fn all_small_tp_partition_pairs_preserve_bytes() {
    let heads = ["h0", "h1", "h2", "h3", "h4", "h5"];
    for ns in [1, 2, 3, 6] {
        for nt in [1, 2, 3, 6] {
            let sources = (0..ns).map(|i| {
                let labels: Vec<_> = heads.iter().enumerate().filter(|(n, _)| n % ns == i).map(|(_, h)| *h).rev().collect();
                shard(&format!("s{i}"), layout(&labels))
            }).collect();
            let targets = (0..nt).map(|i| {
                let labels: Vec<_> = heads.iter().enumerate().filter(|(n, _)| n % nt == i).map(|(_, h)| *h).collect();
                shard(&format!("d{i}"), layout(&labels))
            }).collect();
            run(sources, targets);
        }
    }
}

#[test]
fn canonical_codec_roundtrip_reorders_t_and_mid() {
    let source = layout(&["h2", "h0", "h1"]);
    let mut canonical = source.clone();
    let mut atoms: Vec<_> = source.compile(limits()).unwrap().atoms().cloned().collect(); atoms.reverse();
    canonical.codec = Codec::Universal { atom_order: atoms };
    run(vec![shard("s", source.clone())], vec![shard("canonical", canonical.clone())]);
    run(vec![shard("canonical", canonical)], vec![shard("d", source)]);
}

#[test]
fn mixed_dtype_components_are_not_reinterpreted_as_one_codec() {
    let mut history = layout(&["field0", "field1"]);
    history.sub_axes = vec![axis(&["history"])]; history.tensor.dtype = DType::I64;
    let mut kv = layout(&["h0", "h1"]); kv.tensor.dtype = DType::Bf16;
    let mut new_history = history.clone(); new_history.slice_axes[0].reverse();
    let mut new_kv = kv.clone(); new_kv.slice_axes[0].reverse();
    run(vec![shard("history", history), shard("kv", kv)],
        vec![shard("history-dst", new_history), shard("kv-dst", new_kv)]);
}

#[test]
fn homonymous_labels_in_different_codec_groups_keep_independent_tp_routes() {
    let mut int_all = layout(&["h0", "h1"]); int_all.tensor.dtype = DType::I32;
    let mut int_a = layout(&["h0"]); int_a.tensor.dtype = DType::I32;
    let mut int_b = layout(&["h1"]); int_b.tensor.dtype = DType::I32;
    let routes = run(vec![shard("float", layout(&["h0", "h1"])), shard("int-a", int_a), shard("int-b", int_b)],
        vec![shard("float-a", layout(&["h0"])), shard("float-b", layout(&["h1"])), shard("int", int_all)]);
    assert!(matches!(routes[0].placement, Placement::Sender { .. }));
    assert!(matches!(routes[1].placement, Placement::Sender { .. }));
    assert_eq!(routes[2].placement, Placement::Receiver);
}

#[test]
fn digest_distinguishes_physical_order_but_not_semantic_equivalence() {
    let a = layout(&["h0", "h1"]).compile(limits()).unwrap();
    let b = layout(&["h1", "h0"]).compile(limits()).unwrap();
    assert_ne!(a.digest(), b.digest()); assert_eq!(a.semantic_digest(), b.semantic_digest());
    let mut other = a.spec().clone(); other.tensor.dummy_prefix_rows = 1;
    assert_ne!(a.semantic_digest(), other.compile(limits()).unwrap().semantic_digest());
    let wire = serde_json::to_vec(a.spec()).unwrap();
    let reparsed: LayoutSpec = serde_json::from_slice(&wire).unwrap();
    assert_eq!(a.digest(), reparsed.compile(limits()).unwrap().digest());
}

#[test]
fn plan_identity_ignores_registration_order_but_includes_topology_epoch() {
    let a = shard("a", layout(&["h0"])); let b = shard("b", layout(&["h1"]));
    let target = shard("d", layout(&["h1", "h0"]));
    let p = ReshardPlan::build(vec![a.clone(), b.clone()], vec![target.clone()], limits()).unwrap();
    let q = ReshardPlan::build(vec![b.clone(), a.clone()], vec![target.clone()], limits()).unwrap();
    assert_eq!(p.digest(), q.digest());
    let mut a = a; a.peer.as_mut().unwrap().boot_epoch += 1;
    let q = ReshardPlan::build(vec![a, b], vec![target], limits()).unwrap();
    assert_ne!(p.digest(), q.digest());
}

#[test]
fn selectors_preserve_requested_order_without_changing_full_coverage() {
    let mut spec = layout(&["h0", "h1", "h2"]); spec.sub_axes.push(axis(&["l0", "l1"]));
    let l = spec.compile(limits()).unwrap();
    let selected = l.select(Some(&[axis(&["kv"]), axis(&["l1"])]), Some(&[axis(&["h2", "h0"])])).unwrap();
    assert_eq!(selected.len(), 2); assert_eq!(selected[0].slice, axis(&["h2"]));
    assert_eq!(l.atoms().count(), 6);
    assert!(l.select(Some(&[axis(&["kv"])]), None).is_err());
    assert!(l.select(None, Some(&[axis(&["unknown"])] )).is_err());
    assert!(l.select(None, Some(&[axis(&["h0", "h0"])] )).is_err());
    assert!(l.select(None, Some(&[vec![]])).is_err());
}

#[test]
fn empty_axis_lists_represent_one_unnamed_scalar_component() {
    let mut spec = layout(&["unused"]);
    spec.sub_axes.clear(); spec.slice_axes.clear();
    spec.tensor.mid_shape.clear(); spec.tensor.post_shape.clear(); spec.tensor.page_size = 1;
    assert_eq!(spec.compile(limits()).unwrap().bytes(), 4);
    run(vec![shard("s", spec.clone())], vec![shard("d", spec)]);
}

#[test]
fn unavailable_primary_replica_selects_an_explicit_alternative() {
    let mut a = shard("a", layout(&["h0", "h1"])); a.replica_group = Some("copies".into());
    let mut b = shard("b", layout(&["h1", "h0"])); b.replica_group = a.replica_group.clone();
    let d = shard("d", a.layout.clone());
    let alternative = data(&b.layout, 41);
    let expected = data(&d.layout, 41);
    let p = ReshardPlan::build(vec![a, b], vec![d], limits()).unwrap();
    let bound = p.bind_sources(&["b".into()].into()).unwrap();
    assert_eq!(bound.routes().next().unwrap().sources, vec!["b"]);
    assert_eq!(bound.routes().next().unwrap().placement, Placement::Receiver);
    let mut output = vec![255; expected.len()];
    bound.execute_host(&[("b".into(), alternative.as_slice())].into(),
        &mut [("d".into(), output.as_mut_slice())].into()).unwrap();
    assert_eq!(output, expected);
    assert!(p.bind_sources(&BTreeSet::new()).is_err());
    assert!(p.bind_sources(&["a".into(), "foreign".into()].into()).is_err());
}

#[test]
fn exact_replica_targets_are_all_filled() {
    let a = shard("s", layout(&["h0", "h1"]));
    let mut x = shard("x", a.layout.clone()); x.replica_group = Some("pd-mirror".into());
    let mut y = shard("y", layout(&["h1", "h0"])); y.replica_group = x.replica_group.clone();
    run(vec![a], vec![x, y]);
}

#[test]
fn gap_partial_overlap_and_forged_replicas_fail_before_execution() {
    let d = shard("d", layout(&["h0", "h1", "h2"]));
    assert!(ReshardPlan::build(vec![shard("s", layout(&["h0", "h1"]))], vec![d.clone()], limits()).is_err());
    let mut a = shard("a", layout(&["h0", "h1"]));
    let mut b = shard("b", layout(&["h1", "h2"]));
    assert!(ReshardPlan::build(vec![a.clone(), b.clone()], vec![d.clone()], limits()).is_err());
    a.replica_group = Some("forged".into()); b.replica_group = a.replica_group.clone();
    assert!(ReshardPlan::build(vec![a, b], vec![d], limits()).is_err());
}

#[test]
fn schema_mismatch_rejected_even_with_identical_byte_size() {
    let a = shard("s", layout(&["h0"]));
    let mut d = shard("d", a.layout.clone()); d.layout.tensor.dtype = DType::I32;
    assert!(ReshardPlan::build(vec![a.clone()], vec![d], limits()).is_err());
    let mut d = shard("d", a.layout.clone()); d.layout.tensor.mid_shape = vec![1, 2];
    assert!(ReshardPlan::build(vec![a.clone()], vec![d], limits()).is_err());
    let mut d = shard("d", a.layout.clone()); d.layout.tensor.sliding_window = Some(64);
    assert!(ReshardPlan::build(vec![a], vec![d], limits()).is_err());
}

#[test]
fn unknown_peer_or_epoch_difference_never_selects_sender_for_multi_source_gather() {
    let mut a = shard("a", layout(&["h0", "h1", "h2"]));
    let mut b = shard("b", layout(&["h3", "h4", "h5"]));
    let targets = vec![shard("x", layout(&["h0", "h3"])), shard("y", layout(&["h1", "h4"])), shard("z", layout(&["h2", "h5"]))];
    b.peer.as_mut().unwrap().boot_epoch = 2;
    assert!(run(vec![a.clone(), b.clone()], targets.clone()).iter().all(|r| r.placement == Placement::Receiver));
    b.peer.as_mut().unwrap().boot_epoch = 1; a.peer = None;
    assert!(run(vec![a, b], targets).iter().all(|r| r.placement == Placement::Receiver));
}

#[test]
fn invalid_layout_wire_labels_dimensions_and_overflow_are_rejected() {
    let base = layout(&["h0", "h1"]);
    let mut bad = base.clone(); bad.version = 1; assert!(bad.compile(limits()).is_err());
    let mut bad = base.clone(); bad.slice_axes[0].push("h0".into()); assert!(bad.compile(limits()).is_err());
    let mut bad = base.clone(); bad.sub_axes.push(vec![]); assert!(bad.compile(limits()).is_err());
    let mut bad = base.clone(); bad.tensor.post_shape = vec![0]; assert!(bad.compile(limits()).is_err());
    let mut bad = base.clone(); bad.tensor.mid_shape = vec![u64::MAX, 2]; assert!(bad.compile(limits()).is_err());
    let mut bad = base.clone(); bad.tensor.page_size = u64::MAX; assert!(bad.compile(limits()).is_err());
    let mut wire = serde_json::to_value(&base).unwrap(); wire["codec"]["mode"] = "ignored".into();
    assert!(serde_json::from_value::<LayoutSpec>(wire).is_err());
    let mut wire = serde_json::to_value(base).unwrap(); wire["tensor"]["dtype"] = "unknown".into();
    assert!(serde_json::from_value::<LayoutSpec>(wire).is_err());
}

#[test]
fn universal_order_requires_an_exact_bijection() {
    let mut s = layout(&["h0", "h1"]);
    let atoms: Vec<_> = s.compile(limits()).unwrap().atoms().cloned().collect();
    s.codec = Codec::Universal { atom_order: vec![atoms[0].clone(), atoms[0].clone()] };
    assert!(s.compile(limits()).is_err());
    s.codec = Codec::Universal { atom_order: vec![atoms[0].clone()] };
    assert!(s.compile(limits()).is_err());
    let mut unknown = atoms[1].clone(); unknown.slice = axis(&["missing"]);
    s.codec = Codec::Universal { atom_order: vec![atoms[0].clone(), unknown] };
    assert!(s.compile(limits()).is_err());
}

#[test]
fn budgets_reject_expansion_before_admission() {
    let s = shard("s", layout(&["h0", "h1"])); let d = shard("d", layout(&["h1", "h0"]));
    let mut small = limits(); small.max_atoms = 1;
    assert!(s.layout.compile(small).is_err());
    small.max_atoms = 3;
    assert!(ReshardPlan::build(vec![s.clone()], vec![d.clone()], small).is_err());
    small = limits(); small.max_copy_steps = 1;
    let p = ReshardPlan::build(vec![s], vec![d], small).unwrap();
    assert!(p.bind_sources(&["s".into()].into()).is_err());
}

#[test]
fn late_invalid_buffer_never_mutates_an_earlier_target() {
    let s = shard("s", layout(&["h0", "h1"]));
    let a = shard("a", layout(&["h0"])); let z = shard("z", layout(&["h1"]));
    let p = ReshardPlan::build(vec![s.clone()], vec![a.clone(), z.clone()], limits()).unwrap();
    let bound = p.bind_sources(&["s".into()].into()).unwrap();
    let input = data(&s.layout, 0);
    let sources = [("s".into(), input.as_slice())].into();
    let mut good = vec![255; a.layout.compile(limits()).unwrap().bytes() as usize];
    let mut bad = vec![255; z.layout.compile(limits()).unwrap().bytes() as usize - 1];
    let mut targets = [("a".into(), good.as_mut_slice()), ("z".into(), bad.as_mut_slice())].into();
    assert!(bound.execute_host(&sources, &mut targets).is_err());
    assert!(good.iter().chain(&bad).all(|b| *b == 255));
}

#[test]
fn multipage_batch_validates_all_pages_then_copies_without_intermediate_tensors() {
    let s = shard("s", layout(&["h0", "h1"])); let d = shard("d", layout(&["h1", "h0"]));
    let p = ReshardPlan::build(vec![s.clone()], vec![d.clone()], limits()).unwrap();
    let bound = p.bind_sources(&["s".into()].into()).unwrap();
    let first = data(&s.layout, 0); let second = data(&s.layout, 1);
    let mut a = vec![255; first.len()]; let mut b = vec![255; second.len() - 1];
    let mut pages = [HostPage { sources: [("s".into(), first.as_slice())].into(), targets: [("d".into(), a.as_mut_slice())].into() },
        HostPage { sources: [("s".into(), second.as_slice())].into(), targets: [("d".into(), b.as_mut_slice())].into() }];
    assert!(bound.execute_host_batch(&mut pages).is_err());
    drop(pages);
    assert!(a.iter().chain(&b).all(|byte| *byte == 255));
    b.resize(second.len(), 255);
    let mut pages = [HostPage { sources: [("s".into(), first.as_slice())].into(), targets: [("d".into(), a.as_mut_slice())].into() },
        HostPage { sources: [("s".into(), second.as_slice())].into(), targets: [("d".into(), b.as_mut_slice())].into() }];
    bound.execute_host_batch(&mut pages).unwrap();
    drop(pages);
    assert_eq!(a, data(&d.layout, 0)); assert_eq!(b, data(&d.layout, 1));
}

fn cache(capacity: usize, builds: usize, tickets: usize) -> PlanCache {
    PlanCache::new(limits(), PlanCacheLimits { entries: capacity, max_builds: builds,
        max_tickets: tickets, max_key_bytes: 1 << 20 }).unwrap()
}
fn cached_request(cache: &PlanCache, head: &str) -> Result<PlanLookup, omni_flow_data_flow_v2::core::contract::ContractError> {
    cache.request(vec![shard("s", layout(&[head]))], vec![shard("d", layout(&[head]))])
}
fn build(lookup: PlanLookup) -> PlanBuild {
    match lookup { PlanLookup::Build(build) => build, _ => panic!("expected new build permit") }
}
fn ticket(lookup: PlanLookup) -> PlanTicket {
    match lookup { PlanLookup::Pending(ticket) => ticket, _ => panic!("expected pending ticket") }
}

#[test]
fn cache_single_flight_is_nonblocking_under_concurrent_requests() {
    use std::sync::{Arc, Barrier};
    let cache = Arc::new(cache(4, 4, 64)); let barrier = Arc::new(Barrier::new(33));
    let workers: Vec<_> = (0..32).map(|_| {
        let cache = cache.clone(); let barrier = barrier.clone();
        std::thread::spawn(move || { barrier.wait(); cached_request(&cache, "h0").unwrap() })
    }).collect();
    barrier.wait();
    let mut builder = None; let mut tickets = Vec::new();
    for worker in workers {
        match worker.join().unwrap() {
            PlanLookup::Build(b) => assert!(builder.replace(b).is_none()),
            PlanLookup::Pending(t) => tickets.push(t),
            PlanLookup::Ready(_) => panic!("build has not run yet"),
        }
    }
    assert_eq!(tickets.len(), 31);
    assert!(tickets.iter().all(|t| t.poll().is_none()));
    let plan = builder.unwrap().run().unwrap();
    for ticket in tickets { assert!(Arc::ptr_eq(&plan, &ticket.poll().unwrap().unwrap())); }
    match cached_request(&cache, "h0").unwrap() {
        PlanLookup::Ready(hit) => assert!(Arc::ptr_eq(&plan, &hit)),
        _ => panic!("expected cached plan"),
    }
}

#[test]
fn cancelled_builder_releases_capacity_and_resolves_followers() {
    let c = cache(2, 1, 1);
    let builder = build(cached_request(&c, "h0").unwrap());
    let follower = ticket(cached_request(&c, "h0").unwrap());
    assert!(cached_request(&c, "h0").is_err()); // bounded outstanding tickets
    assert!(cached_request(&c, "h1").is_err()); // bounded builders
    drop(builder);
    assert!(follower.poll().unwrap().is_err());
    let builder = build(cached_request(&c, "h0").unwrap());
    assert!(cached_request(&c, "h0").is_err()); // old follower still consumes its ticket
    drop(follower);
    let next = ticket(cached_request(&c, "h0").unwrap());
    builder.run().unwrap(); assert!(next.poll().unwrap().is_ok());
}

#[test]
fn clear_cannot_repopulate_from_an_old_build_or_drop_its_followers() {
    let c = cache(2, 2, 8);
    let old = build(cached_request(&c, "h0").unwrap());
    let follower = ticket(cached_request(&c, "h0").unwrap());
    c.clear().unwrap();
    let new = build(cached_request(&c, "h0").unwrap());
    let old_plan = old.run().unwrap();
    assert!(std::sync::Arc::ptr_eq(&old_plan, &follower.poll().unwrap().unwrap()));
    let next = ticket(cached_request(&c, "h0").unwrap()); assert!(next.poll().is_none());
    let new_plan = new.run().unwrap();
    assert!(!std::sync::Arc::ptr_eq(&old_plan, &new_plan));
    assert!(std::sync::Arc::ptr_eq(&new_plan, &next.poll().unwrap().unwrap()));
}

#[test]
fn cache_lru_eviction_does_not_invalidate_an_active_plan() {
    let c = cache(2, 2, 8);
    let first = build(cached_request(&c, "h0").unwrap()).run().unwrap();
    build(cached_request(&c, "h1").unwrap()).run().unwrap();
    assert!(matches!(cached_request(&c, "h0").unwrap(), PlanLookup::Ready(_)));
    build(cached_request(&c, "h2").unwrap()).run().unwrap();
    assert!(matches!(cached_request(&c, "h0").unwrap(), PlanLookup::Ready(_)));
    let retry = build(cached_request(&c, "h1").unwrap()); drop(retry);
    first.bind_sources(&["s".into()].into()).unwrap();
}

#[test]
fn failed_plan_build_does_not_poison_the_cache() {
    let c = cache(1, 1, 1);
    let sources = vec![shard("s", layout(&["h0"]))];
    let targets = vec![shard("d", layout(&["missing"]))];
    let builder = build(c.request(sources.clone(), targets.clone()).unwrap());
    let follower = ticket(c.request(sources.clone(), targets.clone()).unwrap());
    assert!(builder.run().is_err()); assert!(follower.poll().unwrap().is_err());
    drop(build(c.request(sources, targets).unwrap()));
}

#[test]
fn cache_bounds_key_serialization_and_retains_fixed_execution_budgets() {
    let c = PlanCache::new(limits(), PlanCacheLimits { entries: 1, max_builds: 1, max_tickets: 1, max_key_bytes: 1 }).unwrap();
    assert!(cached_request(&c, "h0").is_err());
    let mut small = limits(); small.max_batch_bytes = 1;
    let c = PlanCache::new(small, PlanCacheLimits { entries: 1, max_builds: 1, max_tickets: 1, max_key_bytes: 1 << 20 }).unwrap();
    let plan = build(cached_request(&c, "h0").unwrap()).run().unwrap();
    let bound = plan.bind_sources(&["s".into()].into()).unwrap();
    let input = data(&layout(&["h0"]), 0); let mut output = vec![255; input.len()];
    assert!(bound.execute_host(&[("s".into(), input.as_slice())].into(), &mut [("d".into(), output.as_mut_slice())].into()).is_err());
    assert!(output.iter().all(|b| *b == 255));
}

#[test]
fn cache_async_followers_wake_on_build_and_cancellation() {
    use std::{future::Future, sync::{Arc, atomic::{AtomicUsize, Ordering}}, task::{Context, Wake, Waker, Poll}};
    struct WakeCount(AtomicUsize);
    impl Wake for WakeCount {fn wake(self:Arc<Self>) {self.0.fetch_add(1,Ordering::SeqCst);}}
    for cancelled in [false,true] {
        let c=cache(2,1,4);
        let builder=build(cached_request(&c,"h0").unwrap());
        let first=ticket(cached_request(&c,"h0").unwrap());
        let second=ticket(cached_request(&c,"h0").unwrap());
        let wake=Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker=Waker::from(wake.clone());let mut cx=Context::from_waker(&waker);
        let mut waits=[Box::pin(first.wait()),Box::pin(second.wait())];
        for wait in &mut waits {assert!(wait.as_mut().poll(&mut cx).is_pending());}
        if cancelled {drop(builder);} else {builder.run().unwrap();}
        assert_eq!(wake.0.load(Ordering::SeqCst),2);
        for wait in &mut waits {match wait.as_mut().poll(&mut cx) {
            Poll::Ready(result)=>assert_eq!(result.is_err(),cancelled),Poll::Pending=>panic!("lost plan completion notification"),
        }}
        // Completion before a follower registers also resolves immediately.
        assert!(Box::pin(first.wait()).as_mut().poll(&mut cx).is_ready());
    }
}


#[test]
fn destination_projection_requires_only_its_actual_source_machines() {
    let a = shard("a", layout(&["h0", "h1"]));
    let mut b = shard("b", layout(&["h2", "h3"]));
    b.peer.as_mut().unwrap().endpoint = "node-b".into();
    let unused = shard("unrelated", layout(&["h4"]));
    let target = shard("x", layout(&["h2", "h0"]));
    let plan = ReshardPlan::build_projection(vec![a.clone(), b.clone(), unused],
        vec![target.clone()], limits()).unwrap();
    let bound = plan.bind_sources(&["a".into(), "b".into()].into()).unwrap();
    assert_eq!(bound.routes().next().unwrap().sources, vec!["a", "b"]);
    assert_eq!(bound.routes().next().unwrap().placement, Placement::Receiver);
    assert_eq!(bound.source_extents().len(), 2);
    let input_a = data(&a.layout, 23);
    let input_b = data(&b.layout, 23);
    let expected = data(&target.layout, 23);
    let mut output = vec![255; expected.len()];
    bound.execute_host(&[("a".into(), input_a.as_slice()), ("b".into(), input_b.as_slice())].into(),
        &mut [("x".into(), output.as_mut_slice())].into()).unwrap();
    assert_eq!(output, expected);
    assert!(plan.bind_sources(&["a".into()].into()).is_err());
    assert!(plan.bind_sources(&["b".into()].into()).is_err());
}

#[test]
fn multiple_destination_machines_each_gather_from_multiple_sources() {
    let a = shard("a", layout(&["h0", "h1"]));
    let mut b = shard("b", layout(&["h2", "h3"]));
    b.peer.as_mut().unwrap().endpoint = "node-b".into();
    let mut x = shard("x", layout(&["h0", "h2"]));
    x.peer.as_mut().unwrap().endpoint = "node-x".into();
    let mut y = shard("y", layout(&["h3", "h1"]));
    y.peer.as_mut().unwrap().endpoint = "node-y".into();
    let routes = run(vec![a, b], vec![x, y]);
    assert_eq!(routes.len(), 2);
    for route in routes {
        assert_eq!(route.sources, vec!["a", "b"]);
        assert_eq!(route.placement, Placement::Receiver);
    }
}
