use serde_json::{json, Value};

fn representative_exports() -> Vec<(String, Vec<String>)> {
    use crate::{
        global_param::request_refs::{RankComponent, RankSelection},
        lifecycle::OwnerToken,
        sdk::{
            kv_sequence::{KvAuthority, KvProducerTicket},
            publication::{CompletionTemplate, PublicationPlan},
            sequence::{NativeKvComponent, NativeKvConfig},
        },
    };
    let mut authorities = Vec::new();
    let mut tickets = Vec::new();
    let mut completions = Vec::new();
    for variant in 0..8u64 {
        let owner = OwnerToken { epoch: 7, id: 11 };
        let request = 100 + variant;
        let offset = variant as u32 * 2048;
        let components = (0..27)
            .map(|index| NativeKvComponent {
                component: format!("layer-{index}"),
                pool: format!("cache-{index}"),
                rank: RankComponent {
                    rank: 0,
                    component: index,
                },
                resource: Some("cache".into()),
                page_stripe: None,
            })
            .collect::<Vec<_>>();
        let participants = components
            .iter()
            .map(|component| component.rank)
            .collect::<Vec<_>>();
        let config = NativeKvConfig {
            content_lookahead: 1,
            resource: "cache".into(),
            component: String::new(),
            pool: None,
            rank: None,
            components: components.clone(),
            independent_groups: false,
            resource_groups: Vec::new(),
        };
        config.writer_groups().unwrap();
        let authority: KvAuthority = serde_json::from_value(json!({
            "config": config, "components": components, "owner": owner,
            "request": request, "operation": 4, "first_operation": 1000,
            "operation_count": 1048576,
            "receipt": {"operation":4,"branches": (0..27).map(|index| json!({
                "branch":index, "assignment":{
                    "read_slots":(offset..offset+960).collect::<Vec<_>>(),
                    "cow_slot":null,
                    "private_slots":(offset+960..offset+1024).collect::<Vec<_>>(),
                }
            })).collect::<Vec<_>>()}
        }))
        .unwrap();
        let slots = (offset + 960..offset + 1024).collect::<Vec<_>>();
        let plan = PublicationPlan {
            owner,
            request,
            allocation_operation: 4,
            parent_operation: 5,
            producer_operation: 6,
            request_staging: false,
            ranks: participants
                .iter()
                .enumerate()
                .map(|(index, participant)| RankSelection {
                    participant: *participant,
                    branch: index as u64,
                    indices: (960..1024).collect(),
                })
                .collect(),
        publication_context:None,
        };
        plan.check().unwrap();
        let ticket: KvProducerTicket = serde_json::from_value(json!({
            "owner":owner,"request":request,"allocation_operation":4,"operation":6,
            "slots":slots,"components":(0..27).collect::<Vec<_>>(),
            "participants":participants,"publication_delegate":0,
            "publication_plan":plan,
        }))
        .unwrap();
        let completion = CompletionTemplate {
            first: 960,
            operation_base: 2048,
            canonical_slots: slots,
            ticket: serde_json::to_value(&ticket).unwrap(),
            plan,
            shared_indices: None,
            rank_stripes: None,
        };
        // These use the same typed SDK serializers as real handoff exports,
        // with representative receipts, not a live MM allocation/authority.
        authorities.push(serde_json::to_string(&authority).unwrap());
        tickets.push(serde_json::to_string(&ticket).unwrap());
        completions.push(serde_json::to_string(&vec![completion]).unwrap());
    }
    vec![
        ("representative-authority-27x1024".into(), authorities),
        ("representative-ticket-27x64".into(), tickets),
        ("representative-completion-27x64".into(), completions),
    ]
}

#[test]
fn strict_value_validation_matches_typed_sdk_export_shapes() {
    for (_, wires) in representative_exports() {
        for wire in wires {
            serde_json::from_str::<Value>(&wire).unwrap();
            assert_value_validation_matches(&wire);
        }
    }
}

fn thread_cpu_ns() -> u128 {
    let mut timestamp = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut timestamp) },
        0
    );
    timestamp.tv_sec as u128 * 1_000_000_000 + timestamp.tv_nsec as u128
}

#[test]
#[ignore = "manual serial local A/B; does not start MM or framework services"]
fn value_json_validation_local_ab() {
    use std::{hint::black_box, time::Instant};
    let mut corpus = match std::env::var_os("OMNI_JSON_VALIDATION_CORPUS") {
        // Optional captured exports: JSON object mapping arbitrary labels to
        // arrays of wire strings. This affects measurement inputs only.
        Some(path) => serde_json::from_slice::<std::collections::BTreeMap<String, Vec<String>>>(
            &std::fs::read(path).unwrap(),
        )
        .unwrap()
        .into_iter()
        .collect::<Vec<_>>(),
        None => representative_exports(),
    };
    let authority = corpus[0].1[0].clone();
    corpus.extend([
        (
            "fallback-private-number".into(),
            vec![r#"{"$serde_json::private::Number":"1"}"#.into()],
        ),
        (
            "fallback-decimal".into(),
            vec![format!("[1.25,{authority}]")],
        ),
        (
            "fallback-invalid-private-payload".into(),
            vec![r#"{"$serde_json::private::Number":1,"later":}"#.into()],
        ),
        (
            "fallback-trailing-authority".into(),
            vec![format!("{authority} trailing")],
        ),
    ]);
    for (label, wires) in corpus {
        assert!(!wires.is_empty());
        let mut fallbacks = 0;
        for wire in &wires {
            assert_value_validation_matches(wire);
            use serde::de::DeserializeSeed;
            let fallback = std::cell::Cell::new(false);
            let mut parser = serde_json::Deserializer::from_str(wire);
            let scanned = super::ValueSeed(&fallback)
                .deserialize(&mut parser)
                .and_then(|()| parser.end());
            fallbacks += usize::from(fallback.get() || scanned.is_err());
        }
        let operations: [fn(&str) -> serde_json::Result<()>; 2] = [
            |wire| serde_json::from_str::<Value>(wire).map(drop),
            super::validate_value_json_str,
        ];
        for operation in operations {
            for index in 0..16 {
                black_box(operation(black_box(&wires[index % wires.len()]))).ok();
            }
        }
        for round in 0..5 {
            let mut cpu = [0u128; 2];
            let mut wall = [0u128; 2];
            for branch in [round % 2, 1 - round % 2] {
                let began = Instant::now();
                let began_cpu = thread_cpu_ns();
                for index in 0..256 {
                    let result = operations[branch](black_box(&wires[index % wires.len()]));
                    black_box(result).ok();
                }
                cpu[branch] = (thread_cpu_ns() - began_cpu) / 256;
                wall[branch] = began.elapsed().as_nanos() / 256;
            }
            eprintln!(
                "json-validation-ab label={label} round={round} inputs={} bytes={} fallback_inputs={fallbacks} old_cpu_ns={} new_cpu_ns={} old_wall_ns={} new_wall_ns={}",
                wires.len(), wires.iter().map(String::len).sum::<usize>() / wires.len(),
                cpu[0], cpu[1], wall[0], wall[1],
            );
        }
    }
}
