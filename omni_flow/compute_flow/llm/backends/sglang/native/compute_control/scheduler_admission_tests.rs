//! Protocol/observation tests only; not a physical TP or resource-drain gate.
use super::*;
use omni_flow_llm_engine::generation_protocol::ErrorKind;

fn members() -> Vec<Member> {
    vec![
        Member {
            id: 91,
            identity: Identity {
                rid: "alpha".into(),
                group: Some(("session".into(), "call".into())),
            },
        },
        Member {
            id: 103,
            identity: Identity {
                rid: "beta".into(),
                group: None,
            },
        },
    ]
}
fn frame(members: &[Member], stage: Stage, states: Vec<Observation>) -> Vec<u8> {
    frame_with_release(members, stage, states, None)
}
fn frame_with_release(
    members: &[Member],
    stage: Stage,
    states: Vec<Observation>,
    prefill_batch_release: Option<bool>,
) -> Vec<u8> {
    serde_json::to_vec(&Frame {
        protocol: PROTOCOL.into(),
        sequence: 11,
        stage,
        local_failure: None,
        rows: members
            .iter()
            .zip(states)
            .map(|(member, observation)| Row {
                identity: member.identity.clone(),
                observation,
                local_terminal_metadata: None,
            })
            .collect(),
        prefill_batch_release,
    })
    .unwrap()
}
fn failure(message: &str) -> Failure {
    Failure::Native {
        kind: ErrorKind::Invalid,
        message: message.into(),
    }
}

#[test]
fn exact_cohort_order_and_group_are_checked_not_local_ids() {
    let original = members();
    let mut remote = members();
    remote[0].id = 600;
    remote[1].id = 702;
    let frames = [
        frame(
            &original,
            Stage::Preparation,
            vec![Observation::Prepared; 2],
        ),
        frame(&remote, Stage::Preparation, vec![Observation::Prepared; 2]),
    ];
    let rows = merge(11, Stage::Preparation, &original, &frames, 2).unwrap();
    assert_eq!(
        rows.iter().map(|row| row.id).collect::<Vec<_>>(),
        vec![91, 103]
    );
    assert!(rows.iter().all(Decision::prepared));
    remote.swap(0, 1);
    let swapped = frame(&remote, Stage::Preparation, vec![Observation::Prepared; 2]);
    assert!(merge(
        11,
        Stage::Preparation,
        &original,
        &[frames[0].clone(), swapped],
        2
    )
    .is_err());
    remote = members();
    remote[0].identity.group.as_mut().unwrap().1 = "other-call".into();
    assert!(merge(
        11,
        Stage::Preparation,
        &original,
        &[
            frames[0].clone(),
            frame(&remote, Stage::Preparation, vec![Observation::Prepared; 2])
        ],
        2
    )
    .is_err());
}

#[test]
fn pending_peer_retains_all_rank_preparation_errors() {
    let members = members();
    let error = failure("original import rejected");
    let rows = merge(
        11,
        Stage::Preparation,
        &members,
        &[
            frame(
                &members,
                Stage::Preparation,
                vec![
                    Observation::PreparationFailed {
                        failure: error.clone(),
                    },
                    Observation::Prepared,
                ],
            ),
            frame(
                &members,
                Stage::Preparation,
                vec![Observation::Pending, Observation::Prepared],
            ),
        ],
        2,
    )
    .unwrap();
    assert!(!rows[0].prepared());
    assert_eq!(
        rows[0].ranks,
        vec![
            Observation::PreparationFailed { failure: error },
            Observation::Pending
        ]
    );
    assert!(rows[1].prepared(), "independent row remains usable");
}

#[test]
fn known_failed_request_is_distinct_from_unknown_physical_completion() {
    let members = members();
    let terminal = Observation::Terminal {
        primary: vec![failure("request failed")],
        cancelled: true,
        publication_errors: vec!["publication rejected".into()],
    };
    let rows = merge(
        11,
        Stage::Terminal,
        &members,
        &[
            frame(
                &members,
                Stage::Terminal,
                vec![terminal.clone(), Observation::Pending],
            ),
            frame(
                &members,
                Stage::Terminal,
                vec![terminal.clone(), Observation::Pending],
            ),
        ],
        2,
    )
    .unwrap();
    assert!(rows[0].terminal_drained());
    assert!(!rows[1].terminal_drained());
    assert_eq!(rows[0].ranks, vec![terminal.clone(), terminal]);
    let frames = [
        frame(&members, Stage::Terminal, vec![Observation::Pending; 2]),
        frame(
            &members,
            Stage::Terminal,
            vec![
                Observation::Unconfirmed {
                    failure: failure("actual Work absent"),
                },
                Observation::Unconfirmed {
                    failure: failure("second physical error"),
                },
            ],
        ),
    ];
    let diagnostic = merge(11, Stage::Terminal, &members, &frames, 2)
        .err()
        .unwrap()
        .to_string();
    assert!(
        diagnostic.contains("actual Work absent") && diagnostic.contains("second physical error")
    );
}

#[test]
fn stale_stage_sequence_rank_coverage_and_duplicate_members_are_rejected() {
    let members = members();
    let ready = frame(&members, Stage::Preparation, vec![Observation::Prepared; 2]);
    assert!(merge(12, Stage::Preparation, &members, &[ready.clone()], 1).is_err());
    assert!(merge(11, Stage::Terminal, &members, &[ready.clone()], 1).is_err());
    assert!(merge(11, Stage::Preparation, &members, &[ready], 2).is_err());
    assert!(merge(11, Stage::Preparation, &members, &[], 0).is_err());
    let mut duplicated = members.clone();
    duplicated[1].id = duplicated[0].id;
    assert!(validate_members(&duplicated).is_err());
    duplicated[1].id = 999;
    duplicated[1].identity = duplicated[0].identity.clone();
    assert!(validate_members(&duplicated).is_err());
    let terminal = frame(
        &members,
        Stage::Preparation,
        vec![
            Observation::Terminal {
                primary: vec![],
                cancelled: false,
                publication_errors: vec![]
            };
            2
        ],
    );
    assert!(merge(11, Stage::Preparation, &members, &[terminal], 1).is_err());
}

#[test]
fn empty_cohort_requires_real_rank_and_protocol_coverage() {
    let empty = frame(&[], Stage::Preparation, vec![]);
    assert!(
        merge(11, Stage::Preparation, &[], &[empty.clone(), empty], 2)
            .unwrap()
            .is_empty()
    );
    assert!(merge(11, Stage::Preparation, &[], &[b"{}".to_vec()], 1).is_err());
}

#[test]
fn local_failure_participates_and_is_preserved_even_with_invalid_cohort() {
    let members = members();
    let ready = frame(&members, Stage::Preparation, vec![Observation::Prepared; 2]);
    let bad = checkpoint_bytes(Frame {
        protocol: PROTOCOL.into(),
        sequence: 11,
        stage: Stage::Preparation,
        local_failure: Some(failure("original local metadata error")),
        rows: vec![],
        prefill_batch_release: None,
    });
    let diagnostic = merge(11, Stage::Preparation, &members, &[ready, bad], 2)
        .err()
        .unwrap()
        .to_string();
    assert!(diagnostic.contains("original local metadata error"));
    assert!(diagnostic.contains("identity/order/stage"));
}

#[test]
fn binding_and_delivery_cannot_borrow_another_stage_success() {
    let cohort = members();
    let bound = frame(&cohort, Stage::Binding, vec![Observation::Bound; 2]);
    assert!(
        merge(11, Stage::Binding, &cohort, &[bound.clone(), bound], 2)
            .unwrap()
            .iter()
            .all(|row| row
                .ranks
                .iter()
                .all(|state| matches!(state, Observation::Bound)))
    );
    let pending = frame(&cohort, Stage::Delivery, vec![Observation::Pending; 2]);
    let delivered = frame(&cohort, Stage::Delivery, vec![Observation::Delivered; 2]);
    assert!(
        merge(11, Stage::Delivery, &cohort, &[pending, delivered], 2)
            .unwrap()
            .iter()
            .all(|row| !row
                .ranks
                .iter()
                .all(|state| matches!(state, Observation::Delivered)))
    );
    let wrong = frame(&cohort, Stage::Delivery, vec![Observation::Bound; 2]);
    assert!(merge(11, Stage::Delivery, &cohort, &[wrong.clone(), wrong], 2).is_err());
}

#[test]
fn publication_uses_complete_ordered_identity_and_preserves_rank_errors() {
    let cohort = members();
    let frames = vec![
        publication_bytes(7, &cohort, vec![], None),
        publication_bytes(7, &cohort, vec!["original publication failed".into()], None),
    ];
    assert_eq!(
        merge_publication(7, &cohort, &frames, 2).unwrap(),
        vec![
            Vec::<String>::new(),
            vec!["original publication failed".to_string()]
        ]
    );
    let mut swapped = members();
    swapped.swap(0, 1);
    assert!(merge_publication(
        7,
        &cohort,
        &[
            frames[0].clone(),
            publication_bytes(7, &swapped, vec![], None)
        ],
        2
    )
    .is_err());
    let mut changed = members();
    changed[0].identity.group.as_mut().unwrap().1 = "other".into();
    assert!(merge_publication(
        7,
        &cohort,
        &[
            frames[0].clone(),
            publication_bytes(7, &changed, vec![], None)
        ],
        2
    )
    .is_err());
    assert!(merge_publication(8, &cohort, &frames, 2).is_err());
    assert!(merge_publication(7, &cohort, &frames, 1).is_err());
}

#[test]
fn publication_local_validation_failure_still_has_a_collective_payload() {
    let cohort = members();
    let frames = vec![
        publication_bytes(
            9,
            &cohort,
            vec![],
            Some("same Entry closed before submission".into()),
        ),
        publication_bytes(9, &cohort, vec!["peer local error".into()], None),
    ];
    let error = merge_publication(9, &cohort, &frames, 2)
        .unwrap_err()
        .to_string();
    assert!(error.contains("same Entry closed before submission"));
    let mut frame: PublicationFrame = serde_json::from_slice(&frames[0]).unwrap();
    frame.protocol = "other checkpoint".into();
    assert!(merge_publication(
        9,
        &cohort,
        &[serde_json::to_vec(&frame).unwrap(), frames[1].clone()],
        2
    )
    .is_err());
}

#[test]
fn oversized_publication_payload_is_a_bounded_failure_not_a_local_escape() {
    let cohort = members();
    let bytes = publication_bytes(
        13,
        &cohort,
        vec!["x".repeat(omni_native_runtime::DEFAULT_MAX_FRAME_BYTES)],
        None,
    );
    assert!(bytes.len() < omni_native_runtime::DEFAULT_MAX_FRAME_BYTES);
    let frame: PublicationFrame = serde_json::from_slice(&bytes).unwrap();
    assert!(frame.local_failure.unwrap().contains("frame bound"));
    assert!(merge_publication(13, &cohort, &[bytes], 1).is_err());
}

#[test]
fn intake_partial_local_reject_and_empty_coverage_are_agreed_without_entries() {
    let cohort = members();
    let gathered = vec![
        outcome_bytes(
            INTAKE_PROTOCOL,
            21,
            &cohort,
            vec!["second request metadata invalid".into()],
            None,
        ),
        outcome_bytes(INTAKE_PROTOCOL, 21, &cohort, Vec::new(), None),
    ];
    let outcomes = merge_outcomes(INTAKE_PROTOCOL, 21, &cohort, &gathered, 2).unwrap();
    assert_eq!(outcomes[0], vec!["second request metadata invalid"]);
    assert!(outcomes[1].is_empty());
    let empty = outcome_bytes(INTAKE_PROTOCOL, 22, &[], Vec::new(), None);
    assert_eq!(
        merge_outcomes(INTAKE_PROTOCOL, 22, &[], &[empty.clone(), empty.clone()], 2).unwrap(),
        vec![Vec::<String>::new(); 2]
    );
    assert!(merge_outcomes(
        INTAKE_PROTOCOL,
        22,
        &[],
        &[
            empty,
            outcome_bytes(INTAKE_PROTOCOL, 22, &cohort, Vec::new(), None)
        ],
        2
    )
    .is_err());
    assert!(
        merge_publication(21, &cohort, &gathered, 2).is_err(),
        "intake is not a publication capability"
    );
}

#[test]
fn terminal_business_metadata_is_local_and_never_serialized_into_rank_wire() {
    let row = Row {
        identity: members()[0].identity.clone(),
        observation: Observation::Terminal {
            primary: Vec::new(),
            cancelled: false,
            publication_errors: Vec::new(),
        },
        local_terminal_metadata: Some(serde_json::json!({"native_state_checkpoint":{"rank":0}})),
    };
    let wire = serde_json::to_vec(&row).unwrap();
    assert!(!String::from_utf8_lossy(&wire).contains("native_state_checkpoint"));
    let decoded: Row = serde_json::from_slice(&wire).unwrap();
    assert!(decoded.local_terminal_metadata.is_none());
}

#[test]
fn input_failure_is_rank_agreed_and_expands_only_original_atomic_group() {
    let mut cohort=members();
    let mut sibling=cohort[0].clone();sibling.id=104;sibling.identity.rid="sibling".into();cohort.push(sibling);
    let frames=vec![input_bytes(8,&cohort,vec![None,None,None],None),
        input_bytes(8,&cohort,vec![Some("history row refused after settled IO".into()),None,None],None)];
    let rows=merge_inputs(8,&cohort,&frames,2).unwrap();
    assert_eq!(rows[0],rows[2]);assert_eq!(rows[0].len(),1);assert!(rows[1].is_empty());
}
#[test]
fn input_checkpoint_rejects_swapped_cohort_truncated_rows_and_unknown() {
    let cohort=members();let good=input_bytes(4,&cohort,vec![None,None],None);
    let mut swapped=cohort.clone();swapped.swap(0,1);
    for bad in [input_bytes(4,&swapped,vec![None,None],None),
        input_bytes(4,&cohort,vec![None],None),
        input_bytes(4,&cohort,vec![None,None],Some("physical completion unknown".into()))] {
        assert!(merge_inputs(4,&cohort,&[good.clone(),bad],2).is_err());
    }
    assert!(merge_inputs(5,&cohort,&[good],1).is_err());
}

#[test]
fn delivery_pending_then_error_never_becomes_a_retirement_observation() {
    let cohort=members();
    let accepted=frame(&cohort,Stage::Delivery,vec![Observation::Delivered;2]);
    let pending=frame(&cohort,Stage::Delivery,vec![Observation::Pending;2]);
    let rows=merge(11,Stage::Delivery,&cohort,&[accepted.clone(),pending],2).unwrap();
    assert!(rows.iter().all(|row| !row.ranks.iter().all(|state|matches!(state,Observation::Delivered))));
    let failed=frame(&cohort,Stage::Delivery,vec![Observation::Unconfirmed{failure:failure("original ring disconnected after peer accepted")};2]);
    let error=merge(11,Stage::Delivery,&cohort,&[accepted,failed],2).err().unwrap().to_string();
    assert!(error.contains("original ring disconnected after peer accepted"));
}

#[test]
fn later_delivery_checkpoint_cannot_reuse_first_acceptance_frame() {
    let cohort = members();
    let accepted = frame(&cohort, Stage::Delivery, vec![Observation::Delivered; 2]);
    assert!(merge(11, Stage::Delivery, &cohort, &[accepted.clone(), accepted.clone()], 2).is_ok());
    // Numerical cleanup uses a fresh original sequence, even though the stage
    // and ordered request identities are the same. The previous ACK is stale.
    assert!(merge(12, Stage::Delivery, &cohort, &[accepted.clone(), accepted], 2).is_err());
}

#[test]
fn input_global_abort_is_rank_agreed_without_quarantining_settled_rows() {
    let cohort=members();
    for stage in ["initialize", "allocate_inputs", "prepare_ranges"] {
        let frames=vec![input_stage_bytes(19,&cohort,vec![None,None],None,None,InputPhase::Inputs),
            input_stage_bytes(19,&cohort,vec![None,None],None,Some(format!("{stage} failed")),InputPhase::Inputs)];
        let outcome=merge_input_stage(19,&cohort,&frames,2,InputPhase::Inputs).unwrap();
        assert_eq!(outcome.abort,vec![format!("rank 1: {stage} failed")]);
        assert!(outcome.rows.iter().all(Vec::is_empty));
    }
    // Even every settled row failing does not mean global abort. The existing
    // zero-fill/output protocol must remain intact for an all-failed batch.
    let frames=vec![input_bytes(20,&cohort,vec![Some("row".into()),Some("row".into())],None),
        input_bytes(20,&cohort,vec![None,None],None)];
    let outcome=merge_input_stage(20,&cohort,&frames,2,InputPhase::Inputs).unwrap();
    assert!(outcome.abort.is_empty());assert!(outcome.rows.iter().all(|row|!row.is_empty()));
}

#[test]
fn numerical_preparation_and_input_have_distinct_typed_phase_on_same_sequence() {
    let cohort=members();
    let prepared=input_stage_bytes(21,&cohort,vec![None,None],None,None,InputPhase::NumericalPreparation);
    let input=input_stage_bytes(21,&cohort,vec![None,None],None,None,InputPhase::Inputs);
    assert!(merge_input_stage(21,&cohort,&[prepared.clone(),input],2,InputPhase::NumericalPreparation).is_err());
    let failed=input_stage_bytes(21,&cohort,vec![None,None],None,Some("auxiliary setup refused".into()),InputPhase::NumericalPreparation);
    let outcome=merge_input_stage(21,&cohort,&[prepared,failed],2,InputPhase::NumericalPreparation).unwrap();
    assert_eq!(outcome.abort.len(),1);assert!(outcome.rows.iter().all(Vec::is_empty));
}

#[test]
fn binding_propagates_rank0_prefill_batch_release_across_tp_ranks() {
    let cohort = members();
    let rank0_hold = frame_with_release(
        &cohort,
        Stage::Binding,
        vec![Observation::Bound; 2],
        Some(false),
    );
    let rank1_none = frame_with_release(
        &cohort,
        Stage::Binding,
        vec![Observation::Bound; 2],
        None,
    );
    let held = merge(11, Stage::Binding, &cohort, &[rank0_hold, rank1_none.clone()], 2).unwrap();
    assert!(held.iter().all(|decision| decision.prefill_batch_release == Some(false)));

    let rank0_release = frame_with_release(
        &cohort,
        Stage::Binding,
        vec![Observation::Bound; 2],
        Some(true),
    );
    let released = merge(11, Stage::Binding, &cohort, &[rank0_release, rank1_none], 2).unwrap();
    assert!(released.iter().all(|decision| decision.prefill_batch_release == Some(true)));
}

#[test]
fn compact_ocf1_frames_roundtrip_and_fail_closed_on_mismatch() {
    let cohort = members();
    let mut swapped = cohort.clone();
    swapped.swap(0, 1);

    // Clean publication & intake outcomes emit 54-byte OCF1 frames and mix safely with JSON error frames.
    let pub_fast = publication_bytes(7, &cohort, vec![], None);
    assert_eq!(pub_fast.len(), FAST_LEN);
    assert_eq!(&pub_fast[..4], FAST_MAGIC);
    let pub_err = publication_bytes(7, &cohort, vec!["write failed".into()], None);
    assert_ne!(&pub_err[..4], FAST_MAGIC);
    let merged_pub = merge_publication(7, &cohort, &[pub_fast.clone(), pub_err], 2).unwrap();
    assert_eq!(merged_pub, vec![Vec::<String>::new(), vec!["write failed".to_string()]]);
    let pub_swapped = publication_bytes(7, &swapped, vec![], None);
    assert!(merge_publication(7, &cohort, &[pub_fast.clone(), pub_swapped], 2).is_err());
    let mut bad_pub_flags = pub_fast;
    bad_pub_flags[5] = 1;
    assert!(merge_publication(7, &cohort, &[bad_pub_flags], 1).is_err());

    let intake_fast = outcome_bytes(INTAKE_PROTOCOL, 9, &cohort, vec![], None);
    assert_eq!(intake_fast.len(), FAST_LEN);
    assert_eq!(
        merge_outcomes(INTAKE_PROTOCOL, 9, &cohort, &[intake_fast.clone(), intake_fast], 2).unwrap(),
        vec![Vec::<String>::new(), Vec::<String>::new()]
    );

    // Clean input stage frames emit 54-byte OCF1 frames and reject phase/cohort/flag tampering.
    let input_fast = input_stage_bytes(13, &cohort, vec![None, None], None, None, InputPhase::Inputs);
    assert_eq!(input_fast.len(), FAST_LEN);
    assert_eq!(&input_fast[..4], FAST_MAGIC);
    let prep_fast = input_stage_bytes(13, &cohort, vec![None, None], None, None, InputPhase::NumericalPreparation);
    assert!(merge_input_stage(13, &cohort, &[input_fast.clone(), prep_fast], 2, InputPhase::Inputs).is_err());
    let mut bad_input_flags = input_fast.clone();
    bad_input_flags[5] = 2;
    assert!(merge_input_stage(13, &cohort, &[bad_input_flags], 1, InputPhase::Inputs).is_err());

    // Uniform clean stage observations (Prepared / Bound + release flags / Delivered) roundtrip in 54B.
    let prep_rows: Vec<Row> = cohort
        .iter()
        .map(|member| Row { identity: member.identity.clone(), observation: Observation::Prepared, local_terminal_metadata: None })
        .collect();
    let prep_flags = encode_stage_flags(Stage::Preparation, &prep_rows, None).unwrap();
    let prep_frame = encode_fast_frame(stage_kind(Stage::Preparation), prep_flags, 11, &cohort);
    let prep_dec = merge(11, Stage::Preparation, &cohort, &[prep_frame.clone(), prep_frame], 2).unwrap();
    assert!(prep_dec.iter().all(Decision::prepared));

    let bound_rows: Vec<Row> = cohort
        .iter()
        .map(|member| Row { identity: member.identity.clone(), observation: Observation::Bound, local_terminal_metadata: None })
        .collect();
    let bind_flags = encode_stage_flags(Stage::Binding, &bound_rows, Some(true)).unwrap();
    let bind_r0 = encode_fast_frame(stage_kind(Stage::Binding), bind_flags, 11, &cohort);
    let bind_r1 = encode_fast_frame(
        stage_kind(Stage::Binding),
        encode_stage_flags(Stage::Binding, &bound_rows, None).unwrap(),
        11,
        &cohort,
    );
    let bind_dec = merge(11, Stage::Binding, &cohort, &[bind_r0.clone(), bind_r1], 2).unwrap();
    assert!(bind_dec.iter().all(|d| d.prefill_batch_release == Some(true)));
    assert!(bind_dec.iter().all(|d| d.ranks == vec![Observation::Bound, Observation::Bound]));

    // Invalid flags or cross-stage observation bit must fail closed.
    let mut bad_stage_flags = bind_r0;
    bad_stage_flags[5] = 0b1111_1111;
    assert!(merge(11, Stage::Binding, &cohort, &[bad_stage_flags], 1).is_err());
    let cross_stage = encode_fast_frame(stage_kind(Stage::Preparation), 2 << 2, 11, &cohort);
    assert!(merge(11, Stage::Preparation, &cohort, &[cross_stage], 1).is_err());
}
