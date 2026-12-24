use omni_flow_data_flow_v2::global_param::checkpoint::restore::*;
fn key(field: &str) -> ComponentKey {
    ComponentKey {
        field: field.into(),
        rank: 0,
    }
}
fn member(field: &str, kind: RestoreKind, optional: bool) -> RestoreMember {
    RestoreMember {
        key: key(field),
        kind,
        optional,
    }
}
fn evidence(field: &str, coverage: RestoreCoverage) -> RestoreEvidence {
    RestoreEvidence {
        key: key(field),
        coverage,
    }
}
fn exact(field: &str, ends: Vec<u64>) -> RestoreEvidence {
    evidence(field, RestoreCoverage::Checkpoints { ends })
}
fn prefix(end: u64) -> RestoreEvidence {
    evidence("prefix", RestoreCoverage::Prefix { end })
}
#[test]
fn all_small_sets_match_independent_intersection_oracle() {
    let contract = RestoreContract::new(vec![
        member("a", RestoreKind::Checkpoint, false),
        member("b", RestoreKind::Checkpoint, false),
        member("prefix", RestoreKind::Prefix, false),
    ])
    .unwrap();
    for a in 0u32..32 {
        for b in 0u32..32 {
            for prefix_end in 0..7 {
                for limit in 0..7 {
                    let ends = |mask: u32| {
                        (1..=5)
                            .filter(|end| mask & (1 << (end - 1)) != 0)
                            .collect::<Vec<_>>()
                    };
                    let expected = (1..=5).rev().filter(|end| {
                        *end <= limit
                            && *end <= prefix_end
                            && a & (1 << (end - 1)) != 0
                            && b & (1 << (end - 1)) != 0
                    }).collect::<Vec<_>>();
                    let rows = vec![exact("b", ends(b)), prefix(prefix_end), exact("a", ends(a))];
                    assert_eq!(
                        contract.select(limit, &rows).unwrap(),
                        expected.first().copied(),
                        "a={a} b={b} prefix={prefix_end} limit={limit}"
                    );
                    assert_eq!(contract.candidates(limit, &rows).unwrap().collect::<Vec<_>>(), expected);
                }
            }
        }
    }
}
#[test]
fn physical_revalidation_can_only_use_actual_remaining_endpoints() {
    let contract = RestoreContract::new(vec![
        member("state", RestoreKind::Checkpoint, false),
        member("window", RestoreKind::Checkpoint, false),
        member("prefix", RestoreKind::Prefix, false),
    ])
    .unwrap();
    let rows = |a, b| vec![exact("state", a), exact("window", b), prefix(10)];
    assert_eq!(
        contract.select(10, &rows(vec![4, 8], vec![4, 8])).unwrap(),
        Some(8)
    );
    assert_eq!(
        contract.select(8, &rows(vec![4], vec![4, 8])).unwrap(),
        Some(4)
    );
    assert_eq!(contract.select(8, &rows(vec![4], vec![8])).unwrap(), None);
    assert_eq!(contract.select(8, &rows(vec![], vec![4, 8])).unwrap(), None);
}
#[test]
fn semantic_absence_never_substitutes_for_missing_payload() {
    let contract = RestoreContract::new(vec![
        member("prefix", RestoreKind::Prefix, false),
        member("optional", RestoreKind::Checkpoint, true),
    ])
    .unwrap();
    assert_eq!(
        contract
            .select(
                8,
                &[
                    prefix(6),
                    evidence("optional", RestoreCoverage::NotApplicable {})
                ]
            )
            .unwrap(),
        Some(6)
    );
    assert_eq!(
        contract
            .select(
                8,
                &[
                    prefix(6),
                    evidence("optional", RestoreCoverage::Unavailable {})
                ]
            )
            .unwrap(),
        None
    );
    assert!(contract
        .select(
            8,
            &[
                evidence("prefix", RestoreCoverage::NotApplicable {}),
                exact("optional", vec![4])
            ]
        )
        .is_err());
    assert!(contract.select(8, &[prefix(6)]).is_err());
    let optional =
        RestoreContract::new(vec![member("optional", RestoreKind::Prefix, true)]).unwrap();
    assert_eq!(
        optional
            .select(
                100,
                &[evidence("optional", RestoreCoverage::NotApplicable {})]
            )
            .unwrap(),
        None
    );
}
#[test]
fn rejects_wrong_rank_kind_duplicate_order_and_unbounded_inputs() {
    let contract = RestoreContract::new(vec![
        member("a", RestoreKind::Checkpoint, false),
        member("prefix", RestoreKind::Prefix, false),
    ])
    .unwrap();
    for ends in [vec![0], vec![4, 4], vec![8, 4], vec![1; 65537]] {
        assert!(contract
            .select(10, &[exact("a", ends), prefix(10)])
            .is_err());
    }
    let mut wrong = exact("a", vec![4]);
    wrong.key.rank = 1;
    assert!(contract.select(10, &[wrong, prefix(10)]).is_err());
    assert!(contract
        .select(10, &[exact("a", vec![4]), exact("a", vec![4])])
        .is_err());
    assert!(contract
        .select(
            10,
            &[
                evidence("a", RestoreCoverage::Prefix { end: 4 }),
                prefix(10)
            ]
        )
        .is_err());
    // Validate remaining rows even after detecting a cache miss.
    assert!(contract
        .select(
            10,
            &[
                evidence("prefix", RestoreCoverage::Unavailable {}),
                exact("a", vec![8, 4])
            ]
        )
        .is_err());
    assert!(RestoreContract::new(vec![
        member("a", RestoreKind::Prefix, false),
        member("a", RestoreKind::Checkpoint, false)
    ])
    .is_err());
    assert!(RestoreContract::new(vec![]).is_err());
    assert!(RestoreContract::new(vec![member("a", RestoreKind::Prefix, false); 4097]).is_err());
    assert!(serde_json::from_str::<RestoreCoverage>(r#"{"kind":"prefix","end":true}"#).is_err());
    assert!(serde_json::from_str::<RestoreCoverage>(r#"{"kind":"unavailable","end":8}"#).is_err());
}
#[test]
fn huge_endpoints_do_not_scan_token_ranges() {
    let contract = RestoreContract::new(vec![
        member("a", RestoreKind::Checkpoint, false),
        member("prefix", RestoreKind::Prefix, false),
    ])
    .unwrap();
    assert_eq!(
        contract
            .select(
                u64::MAX,
                &[exact("a", vec![4, u64::MAX - 1]), prefix(u64::MAX)]
            )
            .unwrap(),
        Some(u64::MAX - 1)
    );
}

#[test]
fn prefix_only_candidates_have_one_bound_and_absence_has_none() {
    let contract = RestoreContract::new(vec![member("prefix", RestoreKind::Prefix, true)]).unwrap();
    assert_eq!(contract.candidates(9, &[prefix(6)]).unwrap().collect::<Vec<_>>(), vec![6]);
    for coverage in [RestoreCoverage::NotApplicable {}, RestoreCoverage::Unavailable {}, RestoreCoverage::Prefix {end: 0}] {
        assert_eq!(contract.candidates(9, &[evidence("prefix", coverage)]).unwrap().count(), 0);
    }
}
