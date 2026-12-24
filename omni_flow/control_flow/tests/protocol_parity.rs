use omni_flow_control::protocol::{codec::*, ids::*, ordering::*, *};
use serde_json::{json, Value};

#[test]
fn all_python_wire_families_and_ids_roundtrip() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    for value in fixture["events"].as_array().unwrap() {
        let event = event_from_wire(value).unwrap();
        assert_eq!(event_to_wire(&event).unwrap(), *value);
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove("request");
        assert!(event_from_wire(&missing).is_err());
        let mut extra = value.clone();
        extra["surprise"] = json!(true);
        assert!(event_from_wire(&extra).is_err());
        for (key, v) in value.as_object().unwrap() {
            if v.is_null() {
                let mut missing = value.clone();
                missing.as_object_mut().unwrap().remove(key);
                assert!(
                    event_from_wire(&missing).is_err(),
                    "nullable {key} still required"
                );
            }
        }
    }
    let r = RequestKey::new("会话/α", "gc").unwrap();
    let golden = &fixture["identities"];
    let direct = direct_activation_id(&r, "sink", "group", "trigger");
    assert_eq!(direct, golden["direct"]);
    assert_eq!(
        prefix_activation_id(
            &r,
            Canonical::Tuple(vec!["sink".into(), "group".into(), "occurrence".into()])
        )
        .unwrap(),
        golden["prefix"]
    );
    assert_eq!(abc_activation_id(&r, "sink"), golden["abc"]);
    let eid = event_id(&direct, "source", 0);
    assert_eq!(eid, golden["event"]);
    assert_eq!(
        delivery_id(&eid, "route", "sink", "group", "slot", 0),
        golden["delivery"]
    );
    let terminal = terminal_event_id(&direct, "source");
    assert_eq!(terminal, golden["terminal_event"]);
    assert_eq!(
        terminal_delivery_id(&terminal, "route", "sink", "group", "slot", 0),
        golden["terminal_delivery"]
    );
    let token = PathToken::new("source", direct, 0, eid).unwrap();
    assert_eq!(occurrence_id("scope", &[token]), golden["occurrence"]);
    assert_eq!(
        root_lease_id(&r, "scope", "occurrence", "slot"),
        golden["root_lease"]
    );
}
#[test]
fn python_existing_canonical_golden() {
    let values = vec![
        Canonical::Mapping(vec![
            (
                "b".into(),
                Canonical::Set(vec![3i64.into(), 1i64.into(), 2i64.into()]),
            ),
            (
                "a".into(),
                Canonical::List(vec![
                    "引号\"".into(),
                    "反斜线\\".into(),
                    "\n".into(),
                    Canonical::Bytes(vec![0, 255]),
                ]),
            ),
        ]),
        RequestKey::new("会话/α", "图调用").unwrap().canonical(),
        Canonical::Tuple(vec![
            Canonical::None,
            Canonical::Bool(false),
            (-7i64).into(),
            Canonical::Float(0.125),
            Canonical::Set(vec!["β".into(), "a".into()]),
        ]),
    ];
    assert_eq!(
        deterministic_id("golden", values).unwrap(),
        "9731f5df1bf68e01c33fb24554746f54"
    );
    assert!(Canonical::Float(f64::NAN).serialize().is_err());
    assert_ne!(
        Canonical::Float(-0.0).serialize().unwrap(),
        Canonical::Float(0.0).serialize().unwrap()
    );
    assert_eq!(
        Canonical::Float(f64::from_bits(1)).value().unwrap(),
        json!(["float", "0x0.0000000000001p-1022"])
    );
    assert!(serde_json::from_value::<RequestKey>(json!({"session_id":"","gc_id":"g"})).is_err());
    assert!(serde_json::from_value::<PathToken>(
        json!({"node_key":"a","activation_id":"a","yield_ordinal":true,"event_id":"e"})
    )
    .is_err());
}
#[test]
fn randomized_python_partial_order_and_lcp_golden() {
    let fixtures: Value = serde_json::from_str(include_str!("fixtures/ordering.json")).unwrap();
    for case in fixtures.as_array().unwrap() {
        let paths: Vec<TokenPath> = serde_json::from_value(case["paths"].clone()).unwrap();
        let arrivals: Vec<u64> = serde_json::from_value(case["arrivals"].clone()).unwrap();
        let pairs: Vec<_> = paths
            .iter()
            .zip(arrivals)
            .map(|(p, a)| (p.as_slice(), a))
            .collect();
        let expected: Vec<usize> = serde_json::from_value(case["order"].clone()).unwrap();
        assert_eq!(stable_topological_order(&pairs), expected);
        let expected_lcp: TokenPath = serde_json::from_value(case["lcp"].clone()).unwrap();
        assert_eq!(
            longest_common_prefix(paths.iter().map(Vec::as_slice)),
            expected_lcp
        );
    }
}

#[test]
fn arbitrary_precision_indices_match_independent_python_protocol() {
    // This oracle was generated from the original Python protocol in a
    // separate process. No Python code executes in the native test/runtime.
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/protocol_big_indices.json")).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let ordinal: Index = serde_json::from_value(case["index"].clone()).unwrap();
        let golden = &case["identities"];
        let eid = event_id("activation", "source", &ordinal);
        assert_eq!(eid, golden["event"]);
        assert_eq!(
            delivery_id(&eid, "route", "target", "group", "slot", &ordinal),
            golden["delivery"]
        );
        let terminal = terminal_event_id("activation", "source");
        assert_eq!(terminal, golden["terminal_event"]);
        assert_eq!(
            terminal_delivery_id(&terminal, "route", "target", "group", "slot", &ordinal),
            golden["terminal_delivery"]
        );
        let path = vec![PathToken::new("source", "activation", &ordinal, &eid).unwrap()];
        assert_eq!(occurrence_id("scope", &path), golden["occurrence"]);
        for wire in case["events"].as_array().unwrap() {
            let event = event_from_wire(wire).unwrap();
            assert_eq!(event_to_wire(&event).unwrap(), *wire);
            let encoded = serde_json::to_string(wire).unwrap();
            let decoded: Value = serde_json::from_str(&encoded).unwrap();
            assert_eq!(event_from_wire(&decoded).unwrap(), event);
            let transport = omni_flow_control::transport::codec::TransportWireCodec::default();
            let family = omni_flow_control::transport::MessageFamily::for_event(&event);
            let wire = transport
                .encode(
                    &event,
                    family,
                    "graph",
                    "target",
                    "sender-boot",
                    "receiver-boot",
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(
                transport
                    .decode(&wire, "receiver-boot", Some(family))
                    .unwrap()
                    .message,
                event
            );
        }
    }
    for comparison in fixture["comparisons"].as_array().unwrap() {
        let left: Index = serde_json::from_value(comparison[0].clone()).unwrap();
        let right: Index = serde_json::from_value(comparison[1].clone()).unwrap();
        let left = vec![PathToken::new("source", "activation", left, "left").unwrap()];
        let right = vec![PathToken::new("source", "activation", right, "right").unwrap()];
        let actual = match compare_paths(&left, &right) {
            PathOrder::Before => "BEFORE",
            PathOrder::After => "AFTER",
            PathOrder::Equivalent => "EQUIVALENT",
            PathOrder::Incomparable => "INCOMPARABLE",
        };
        assert_eq!(actual, comparison[2]);
    }
}

// Layout changes must remain invisible to public protocol identities.
mod identity_layout {
    use omni_flow_control::protocol::{PathToken, RequestKey};
    use std::hash::{Hash, Hasher};

    fn hash(value: &impl Hash) -> u64 {
        let mut state = std::collections::hash_map::DefaultHasher::new();
        value.hash(&mut state);
        state.finish()
    }

    #[test]
    fn request_fields_remain_separate_on_every_public_boundary() {
        for (session, call) in [("ab", "c"), ("a", "bc"), ("雪\n", "\"😀"), ("a\0", "b")] {
            let request = RequestKey::new(session, call).unwrap();
            assert_eq!((request.session_id(), request.gc_id()), (session, call));
            assert_eq!(hash(&request), hash(&(session, call)));
            let wire = serde_json::to_value(&request).unwrap();
            assert_eq!(wire, serde_json::json!({"session_id": session, "gc_id": call}));
            let restored: RequestKey = serde_json::from_value(wire).unwrap();
            assert_eq!(restored, request.clone());
            assert_eq!(restored.canonical().serialize().unwrap(), request.canonical().serialize().unwrap());
            assert_eq!(format!("{request:?}"), format!("RequestKey {{ session_id: {session:?}, gc_id: {call:?} }}"));
        }
        assert_ne!(RequestKey::new("ab", "c").unwrap(), RequestKey::new("a", "bc").unwrap());
        assert!(RequestKey::new("", "x").is_err());
        assert!(RequestKey::new("x", "").is_err());
        assert!(serde_json::from_str::<RequestKey>(r#"{"session_id":"a","gc_id":"b","storage":"ab"}"#).is_err());
    }

    #[test]
    fn token_layout_preserves_wire_order_hash_and_arbitrary_precision_ordinal() {
        let ordinal = "184467440737095516160000".parse::<omni_flow_control::protocol::Index>().unwrap();
        let token = PathToken::new("節点", "a\n", ordinal.clone(), "e\0😀").unwrap();
        assert_eq!(hash(&token), hash(&("節点", "a\n", &ordinal, "e\0😀")));
        let wire = serde_json::to_string(&token).unwrap();
        assert_eq!(wire, "{\"node_key\":\"節点\",\"activation_id\":\"a\\n\",\"yield_ordinal\":184467440737095516160000,\"event_id\":\"e\\u0000😀\"}");
        assert_eq!(serde_json::from_str::<PathToken>(&wire).unwrap(), token);
        assert_eq!(format!("{token:?}"), format!("PathToken {{ node_key: {:?}, activation_id: {:?}, yield_ordinal: {:?}, event_id: {:?} }}", "節点", "a\n", ordinal, "e\0😀"));
        for ((n1, a1, e1), (n2, a2, e2)) in [
            (("a", "bc", "d"), ("ab", "c", "d")),
            (("a", "b", "cd"), ("a", "bc", "d")),
        ] {
            assert_ne!(PathToken::new(n1, a1, 0u64, e1).unwrap(), PathToken::new(n2, a2, 0u64, e2).unwrap());
        }
        assert!(PathToken::new("", "", -1i32, "").unwrap_err().to_string().contains("negative"));
        assert!(serde_json::from_str::<PathToken>(r#"{"node_key":"n","activation_id":"a","yield_ordinal":0,"event_id":"e","storage":"nae"}"#).is_err());
    }
    mod allocation_probe {
        // Run this probe alone with --ignored --nocapture --test-threads=1.
        use omni_flow_control::protocol::{PathToken, RequestKey};
        use std::ffi::{c_int, c_void};
        use std::sync::atomic::{AtomicUsize, Ordering};

        static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
        extern "C" {
            fn MallocHook_AddNewHook(hook: extern "C" fn(*const c_void, usize)) -> c_int;
            fn MallocHook_RemoveNewHook(hook: extern "C" fn(*const c_void, usize)) -> c_int;
        }
        extern "C" fn count_allocation(_ptr: *const c_void, _size: usize) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        struct AllocationProbe;
        impl Drop for AllocationProbe {
            fn drop(&mut self) { unsafe { MallocHook_RemoveNewHook(count_allocation); } }
        }

        #[test]
        #[ignore = "allocation measurement; run this integration binary alone"]
        fn clone_identities() {
            let request = RequestKey::new("session-with-nonempty-id", "graph-call-id").unwrap();
            let token = PathToken::new("node-key", "activation-id", 7u64, "event-id").unwrap();
            // Observe the production allocator instead of replacing it in this
            // integration binary. The hook counts all tcmalloc allocations.
            assert_eq!(unsafe { MallocHook_AddNewHook(count_allocation) }, 1);
            let probe = AllocationProbe;
            let start = ALLOCATIONS.load(Ordering::Relaxed);
            let clock = std::time::Instant::now();
            for _ in 0..100_000 {
                std::hint::black_box((request.clone(), token.clone()));
            }
            let count = ALLOCATIONS.load(Ordering::Relaxed) - start;
            drop(probe);
            println!("identity_clone_pairs=100000 tcmalloc_allocations={count} elapsed_us={} request_bytes={} token_bytes={}",
                clock.elapsed().as_micros(), std::mem::size_of::<RequestKey>(), std::mem::size_of::<PathToken>());
        }
    }
}
