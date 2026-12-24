use omni_flow_data_flow_v2::global_param::checkpoint::retention::RetentionPolicy;

#[test]
fn checkpoint_staging_reserves_only_new_anchors_and_materialized_terminal_width() {
    use omni_flow_data_flow_v2::global_param::checkpoint::retention::CheckpointStagingSpec;
    for prefix in 0..=64 {
        for end in prefix..=96 {
            for stride in [None, Some(1), Some(8), Some(32)] {
                let spec = CheckpointStagingSpec { prefix_end: prefix, max_end: end,
                    stride: stride.and_then(std::num::NonZeroU64::new), terminal_slots: 6 };
                let plan = spec.plan_bounded().unwrap();
                let expected = (prefix + 1..=end)
                    .filter(|n| stride.is_some_and(|s| n % s == 0)).count();
                assert_eq!(plan.rows, (expected as u64).min(12) + 6);
                assert_eq!(plan.anchor_slots, (expected as u64).min(12));
                assert_eq!(plan.terminal_slots, 6);
                assert_eq!(plan.first_anchor, stride.map(|s| prefix / s + 1));
            }
        }
    }
    let mut spec = CheckpointStagingSpec { prefix_end: 0, max_end: 65_536,
        stride: std::num::NonZeroU64::new(1), terminal_slots: 1 };
    assert_eq!(spec.plan_bounded().unwrap().rows, 3);
    spec.max_end = 65_535;
    assert_eq!(spec.plan_bounded().unwrap().rows, 3);
    spec.terminal_slots = 257;
    assert!(spec.plan().is_err());
    spec.terminal_slots = 0;
    assert!(spec.plan().is_err());
    spec.terminal_slots = 1;
    spec.prefix_end = u64::MAX;
    assert!(spec.plan().is_err());
    spec.max_end = u64::MAX;
    assert_eq!(spec.plan().unwrap().rows, 1);
    assert_eq!(spec.plan().unwrap().first_anchor, None);
}
#[test]
fn accepted_capture_subsets_follow_independent_oracle() {
    for stride in 1..=4 {
        for terminal in [false, true] {
            for accepted in 0..=8 {
                for mask in 0u16..256 {
                    let captures = (1..=8u64)
                        .filter(|n| mask & (1 << (n - 1)) != 0)
                        .collect::<Vec<_>>();
                    let expected = captures.iter().all(|n| *n <= accepted)
                        && (1..=accepted).all(|n| {
                            (n % stride != 0 && !(terminal && n == accepted))
                                || captures.contains(&n)
                        });
                    assert_eq!(
                        RetentionPolicy::interval(stride, terminal)
                            .unwrap()
                            .plan_through(&[], &captures, accepted)
                            .is_ok(),
                        expected
                    );
                }
            }
        }
    }
}
#[test]
fn history_preserves_every_capture_and_interval_retires_only_terminal() {
    let all = RetentionPolicy::PreserveContent
        .plan_through(&[4, 5], &[6, 8, 9], 9)
        .unwrap();
    assert_eq!(all.retained, [4, 5, 6, 8, 9]);
    assert!(all.retired.is_empty());
    let sampled = RetentionPolicy::interval(4, true)
        .unwrap()
        .plan_through(&[4, 5], &[6, 8, 9], 9)
        .unwrap();
    assert_eq!(sampled.retained, [4, 8, 9]);
    assert_eq!(sampled.retired, [5]);
    assert_eq!(sampled.unselected, [6]);
}
#[test]
fn malformed_and_huge_inputs_fail_without_enumerating_token_space() {
    let policy = RetentionPolicy::interval(4, true).unwrap();
    for previous in [vec![0], vec![8], vec![4, 4], vec![4, 5, 6], vec![5, 4]] {
        assert!(policy.plan(&previous, &[]).is_err());
    }
    assert!(policy.plan_through(&[4], &[], 8).is_err());
    assert!(policy.plan_through(&[4], &[6], 8).is_err());
    assert!(policy.plan_through(&[4], &[8], 9).is_err());
    assert!(policy.plan_through(&[4], &[], 3).is_err());
    assert!(RetentionPolicy::interval(1, true)
        .unwrap()
        .plan(&[], &[u64::MAX])
        .is_err());
    assert_eq!(
        RetentionPolicy::interval(u64::MAX, true)
            .unwrap()
            .plan(&[u64::MAX - 1], &[u64::MAX])
            .unwrap()
            .retained,
        [u64::MAX]
    );
}

#[test]
fn capture_plans_split_every_crossed_anchor_and_only_save_explicit_terminal() {
    for stride in 1..=8 {
        for save_terminal in [false, true] {
            for terminal in [false, true] {
                for previous in 0..=24 {
                    for accepted in previous..=32 {
                        let mut expected = (previous + 1..=accepted)
                            .filter(|n| n % stride == 0)
                            .collect::<Vec<_>>();
                        if terminal && save_terminal && accepted > 0 && accepted % stride != 0 {
                            expected.push(accepted);
                        }
                        assert_eq!(RetentionPolicy::interval(stride, save_terminal).unwrap()
                            .capture_ends(previous, accepted, terminal).unwrap(), expected);
                    }
                }
            }
        }
    }
}
#[test]
fn capture_plans_bound_token_space_and_reject_rewind_or_content_coercion() {
    let policy = RetentionPolicy::interval(4, true).unwrap();
    assert_eq!(policy.capture_ends(5, 14, false).unwrap(), [8, 12]);
    assert_eq!(policy.capture_ends(5, 14, true).unwrap(), [8, 12, 14]);
    assert!(policy.capture_ends(14, 5, true).is_err());
    assert!(RetentionPolicy::PreserveContent.capture_ends(0, 8, true).is_err());
    assert!(RetentionPolicy::interval(1, false).unwrap().capture_ends(0, u64::MAX, false).is_err());
    assert_eq!(RetentionPolicy::interval(u64::MAX, true).unwrap()
        .capture_ends(u64::MAX - 1, u64::MAX, true).unwrap(), [u64::MAX]);
    assert_eq!(policy.capture_ends(u64::MAX, u64::MAX, true).unwrap(), [u64::MAX]);
    assert_eq!(policy.capture_ends(5, 5, true).unwrap(), [5]);
    assert!(policy.capture_ends(5, 5, false).unwrap().is_empty());
}
