//! Original scheduler-cohort observations. No request map or resource owner.
//!
//! The numerical scheduler must await one checkpoint before any subsequent
//! operation on this same CPU ProcessGroup. Ready is observation, never compute
//! access. Numerical admission/last-use/clear and terminal IO stay with their
//! original owners. This module never retires an Entry or drives a Python hook.
#[path="scheduler_intake.rs"]
pub(super) mod intake_rows;
use super::{native_request, Owner};
use omni_flow_llm_engine::generation_protocol::{Failure, Identity};
use omni_flow_data_flow_v2::types::{DataFlowError, Result};
use omni_native_runtime::{
    service_abi::NativeService,
    torch_collective::{CollectiveClient, Identity as GroupIdentity},
};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

const PROTOCOL: &str = "omni.compute.scheduler-checkpoint.v1";
const FAST_MAGIC: &[u8; 4] = b"OCF1";
const FAST_LEN: usize = 54;

fn cohort_digest(members: &[Member]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(members.len() as u64).to_le_bytes());
    for member in members {
        let Identity { rid, group } = &member.identity;
        hasher.update(&(rid.len() as u64).to_le_bytes());
        hasher.update(rid.as_bytes());
        match group {
            None => {
                hasher.update(&[0u8]);
            }
            Some((scope, name)) => {
                hasher.update(&[1u8]);
                hasher.update(&(scope.len() as u64).to_le_bytes());
                hasher.update(scope.as_bytes());
                hasher.update(&(name.len() as u64).to_le_bytes());
                hasher.update(name.as_bytes());
            }
        }
    }
    *hasher.finalize().as_bytes()
}

fn stage_kind(stage: Stage) -> u8 {
    match stage {
        Stage::Preparation => 1,
        Stage::Binding => 2,
        Stage::Terminal => 3,
        Stage::Delivery => 4,
    }
}

fn outcome_protocol_kind(protocol: &str) -> Option<u8> {
    match protocol {
        PUBLICATION_PROTOCOL => Some(5),
        INTAKE_PROTOCOL => Some(8),
        _ => None,
    }
}

fn input_phase_kind(phase: InputPhase) -> u8 {
    match phase {
        InputPhase::NumericalPreparation => 6,
        InputPhase::Inputs => 7,
    }
}

fn encode_stage_flags(
    stage: Stage,
    rows: &[Row],
    prefill_batch_release: Option<bool>,
) -> Option<u8> {
    let release_bits = match (stage, prefill_batch_release) {
        (Stage::Binding, None) => 0u8,
        (Stage::Binding, Some(false)) => 1u8,
        (Stage::Binding, Some(true)) => 2u8,
        (_, None) => 0u8,
        (_, Some(_)) => return None,
    };
    let obs_bits = match rows.first().map(|row| &row.observation) {
        None => 0u8,
        Some(Observation::Pending)
            if rows.iter().all(|row| matches!(row.observation, Observation::Pending)) =>
        {
            0u8
        }
        Some(Observation::Prepared)
            if stage == Stage::Preparation
                && rows.iter().all(|row| matches!(row.observation, Observation::Prepared)) =>
        {
            1u8
        }
        Some(Observation::Bound)
            if stage == Stage::Binding
                && rows.iter().all(|row| matches!(row.observation, Observation::Bound)) =>
        {
            2u8
        }
        Some(Observation::Delivered)
            if stage == Stage::Delivery
                && rows.iter().all(|row| matches!(row.observation, Observation::Delivered)) =>
        {
            3u8
        }
        _ => return None,
    };
    Some(release_bits | (obs_bits << 2))
}

fn decode_stage_flags(
    stage: Stage,
    flags: u8,
) -> std::result::Result<(Option<bool>, Observation), &'static str> {
    if (flags >> 5) != 0 {
        return Err("invalid compact checkpoint flags");
    }
    let release = match (stage, flags & 0b11) {
        (_, 0) => None,
        (Stage::Binding, 1) => Some(false),
        (Stage::Binding, 2) => Some(true),
        _ => return Err("invalid compact checkpoint release flags"),
    };
    let observation = match (stage, (flags >> 2) & 0b111) {
        (_, 0) => Observation::Pending,
        (Stage::Preparation, 1) => Observation::Prepared,
        (Stage::Binding, 2) => Observation::Bound,
        (Stage::Delivery, 3) => Observation::Delivered,
        _ => return Err("compact checkpoint outcome from another stage"),
    };
    Ok((release, observation))
}

fn encode_fast_frame(kind: u8, flags: u8, sequence: u64, members: &[Member]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FAST_LEN);
    bytes.extend_from_slice(FAST_MAGIC);
    bytes.push(kind);
    bytes.push(flags);
    bytes.extend_from_slice(&sequence.to_le_bytes());
    bytes.extend_from_slice(&(members.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&cohort_digest(members));
    bytes
}

fn parse_fast_frame(
    bytes: &[u8],
    expected_kind: u8,
    expected_sequence: u64,
    expected_count: usize,
    expected_digest: &[u8; 32],
) -> std::result::Result<u8, &'static str> {
    if bytes.len() != FAST_LEN || &bytes[..4] != FAST_MAGIC {
        return Err("invalid compact checkpoint frame");
    }
    if bytes[4] != expected_kind {
        return Err("compact checkpoint stage/protocol differs");
    }
    let seq = u64::from_le_bytes(bytes[6..14].try_into().unwrap());
    let count = u64::from_le_bytes(bytes[14..22].try_into().unwrap());
    if seq != expected_sequence
        || count != expected_count as u64
        || &bytes[22..54] != expected_digest
    {
        return Err("compact checkpoint cohort/order/sequence differs");
    }
    Ok(bytes[5])
}

/// IDs are local to the original Owner. Only transport identity and its original
/// cohort order cross ranks; equal local IDs are neither required nor inferred.
#[derive(Clone)]
pub(crate) struct Member {
    pub(crate) id: u64,
    pub(crate) identity: Identity,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Stage {
    Preparation,
    Binding,
    Terminal,
    Delivery,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Observation {
    Pending,
    Prepared,
    PreparationFailed {
        failure: Failure,
    },
    Terminal {
        primary: Vec<Failure>,
        cancelled: bool,
        publication_errors: Vec<String>,
    },
    Unconfirmed {
        failure: Failure,
    },
    Delivered,
    Bound,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    identity: Identity,
    observation: Observation,
    #[serde(skip)]
    local_terminal_metadata: Option<serde_json::Value>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    protocol: String,
    sequence: u64,
    stage: Stage,
    local_failure: Option<Failure>,
    rows: Vec<Row>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefill_batch_release: Option<bool>,
}

/// Outcome is evidence from the existing receipts. A Terminal observation is
/// not retirement permission and contains no duplicate resource/tensor state.
#[derive(Clone)]
pub(crate) struct Decision {
    pub(crate) id: u64,
    pub(crate) identity: Identity,
    /// Original group rank order, retaining errors even when a peer is Pending.
    pub(crate) ranks: Vec<Observation>,
    /// This rank only: cloned from its completed original receipt, never wire.
    pub(crate) local_terminal_metadata: Option<serde_json::Value>,
    /// Leader-agreed prefill batch release flag piggybacked on Stage::Binding.
    pub(crate) prefill_batch_release: Option<bool>,
}
impl Decision {
    pub(crate) fn prepared(&self) -> bool {
        !self.ranks.is_empty()
            && self
                .ranks
                .iter()
                .all(|row| matches!(row, Observation::Prepared))
    }
    pub(crate) fn terminal_drained(&self) -> bool {
        !self.ranks.is_empty()
            && self
                .ranks
                .iter()
                .all(|row| matches!(row, Observation::Terminal { .. }))
    }
}

/// Single numerical scheduler binding, not a request index. &mut checkpoint
/// excludes overlapping calls. An abandoned accepted checkpoint permanently
/// fails this binding closed; its original Entries and native Work remain held.
pub(crate) struct SchedulerAdmission {
    owner: Arc<Owner>,
    collective: CollectiveClient,
    unconfirmed: AtomicBool,
}
struct AcceptedCheckpoint<'a> {
    driver: &'a SchedulerAdmission,
    members: &'a [Member],
    confirmed: bool,
}
impl Drop for AcceptedCheckpoint<'_> {
    fn drop(&mut self) {
        if !self.confirmed {
            self.driver.unconfirmed.store(true, Ordering::Release);
            for member in self.members {
                let mut state = self.driver.owner.state.lock().unwrap();
                if let Some(entry) = state.entries.get_mut(&member.id).filter(|entry| {
                    entry.rid == member.identity.rid && entry.group == member.identity.group
                }) {
                    entry.phase = super::Phase::Unknown;
                    // Keep an earlier original diagnostic rather than replacing
                    // it with the abandoned-checkpoint secondary consequence.
                    entry.unknown.get_or_insert_with(||
                        "scheduler checkpoint abandoned or unconfirmed; original resources retained".into());
                }
            }
        }
    }
}
impl SchedulerAdmission {
    /// Startup binds an actual exported original native CPU-group service.
    /// Absence/Unverified/Python service is a startup error, never a TP fallback.
    pub(crate) async fn bind(
        owner: Arc<Owner>,
        service: Arc<NativeService>,
        expected: GroupIdentity,
    ) -> Result<Self> {
        owner.check_native()?;
        expected
            .validate()
            .map_err(|error| DataFlowError::Invalid(error.to_string()))?;
        let collective = CollectiveClient::bind(service)
            .await
            .map_err(|error| DataFlowError::Quarantined(error.to_string()))?;
        if collective.identity != expected {
            return Err(DataFlowError::Invalid(
                "scheduler original CPU group identity differs".into(),
            ));
        }
        let launch = owner.launch.get().ok_or_else(|| {
            DataFlowError::Invalid("bind generation launch before scheduler checkpoint".into())
        })?;
        if usize::try_from(launch.binding.tp_size).ok() != Some(expected.members.len()) {
            return Err(DataFlowError::Invalid(
                "scheduler group differs from original generation TP size".into(),
            ));
        }
        Ok(Self {
            owner,
            collective,
            unconfirmed: AtomicBool::new(false),
        })
    }

    /// Invoke only from the original scheduler's collective checkpoint. The
    /// caller must complete this observation before SG/RPC/output uses the same group.
    /// No background timer, retry or independent collective queue is created.
    pub(crate) fn checkpoint_owned(
        &mut self,
        host: &omni_native_runtime::task::ComputeHostToken,
        sequence: u64,
        stage: Stage,
        members: &[Member],
        prefill_batch_release: Option<bool>,
    ) -> Result<Vec<Decision>> {
        if self.unconfirmed.load(Ordering::Acquire) {
            return Err(DataFlowError::Quarantined(
                "scheduler checkpoint binding is unconfirmed".into(),
            ));
        }
        self.owner.check_native()?;
        let mut accepted = AcceptedCheckpoint {
            driver: self,
            members,
            confirmed: false,
        };
        // A local validation/receipt error must still join this exact original
        // checkpoint. Returning early would strand peers already using the PG.
        let local = (|| {
            validate_members(members)?;
            self.owner.scheduler_observations_owned(stage, members)
        })();
        let (rows, local_failure) = match local {
            Ok(rows) => (rows, None),
            Err(error) => {
                let failure = native_request::failure_wire(&error.into()).unwrap_or_else(|error| {
                    Failure::Native {
                        kind: omni_flow_llm_engine::generation_protocol::ErrorKind::Quarantined,
                        message: error.to_string(),
                    }
                });
                (
                    members
                        .iter()
                        .map(|member| Row {
                            identity: member.identity.clone(),
                            observation: Observation::Pending,
                            local_terminal_metadata: None,
                        })
                        .collect(),
                    Some(failure),
                )
            }
        };
        let local_terminal_metadata = rows
            .iter()
            .map(|row| row.local_terminal_metadata.clone())
            .collect::<Vec<_>>();
        let bytes = if local_failure.is_none() && validate_members(members).is_ok() {
            if let Some(flags) = encode_stage_flags(stage, &rows, prefill_batch_release) {
                encode_fast_frame(stage_kind(stage), flags, sequence, members)
            } else {
                checkpoint_bytes(Frame {
                    protocol: PROTOCOL.into(),
                    sequence,
                    stage,
                    local_failure,
                    rows,
                    prefill_batch_release,
                })
            }
        } else {
            checkpoint_bytes(Frame {
                protocol: PROTOCOL.into(),
                sequence,
                stage,
                local_failure,
                rows,
                prefill_batch_release,
            })
        };
        let gathered = self
            .collective
            .observe_all_gather_bytes(host, sequence, &bytes)
            .map_err(|error| {
                DataFlowError::Quarantined(format!(
                    "original scheduler TP checkpoint unconfirmed: {error}"
                ))
            })?;
        let mut decisions = merge(
            sequence,
            stage,
            members,
            &gathered,
            self.collective.identity.members.len(),
        )?;
        for (decision, metadata) in decisions.iter_mut().zip(local_terminal_metadata) {
            decision.local_terminal_metadata = metadata;
        }
        accepted.confirmed = true;
        Ok(decisions)
    }
}

/// Same original CPU ProcessGroup and sequence as scheduler observations. The
/// payload includes the full ordered cohort; equal sizes cannot hide swapped
/// requests across ranks. Known local publication errors are outcomes, not an
/// excuse to skip the original collective.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PublicationFrame {
    protocol: String,
    sequence: u64,
    identities: Vec<Identity>,
    errors: Vec<String>,
    local_failure: Option<String>,
}
const PUBLICATION_PROTOCOL: &str = "omni.compute.publication-checkpoint.v1";
fn publication_bytes(
    sequence: u64,
    members: &[Member],
    errors: Vec<String>,
    local_failure: Option<String>,
) -> Vec<u8> {
    outcome_bytes(
        PUBLICATION_PROTOCOL,
        sequence,
        members,
        errors,
        local_failure,
    )
}
fn outcome_bytes(
    protocol: &str,
    sequence: u64,
    members: &[Member],
    errors: Vec<String>,
    local_failure: Option<String>,
) -> Vec<u8> {
    if errors.is_empty() && local_failure.is_none() && validate_members(members).is_ok() {
        if let Some(kind) = outcome_protocol_kind(protocol) {
            return encode_fast_frame(kind, 0, sequence, members);
        }
    }
    let frame = PublicationFrame {
        protocol: protocol.into(),
        sequence,
        identities: members
            .iter()
            .map(|member| member.identity.clone())
            .collect(),
        errors,
        local_failure,
    };
    match serde_json::to_vec(&frame) {
        Ok(bytes) if bytes.len() <= omni_native_runtime::DEFAULT_MAX_FRAME_BYTES - 14 => bytes,
        _ => serde_json::to_vec(&PublicationFrame {
            protocol: protocol.into(),
            sequence,
            identities: Vec::new(),
            errors: Vec::new(),
            local_failure: Some("publication checkpoint exceeds collective frame bound".into()),
        })
        .unwrap_or_else(|_| b"{}".to_vec()),
    }
}
fn merge_publication(
    sequence: u64,
    members: &[Member],
    frames: &[Vec<u8>],
    size: usize,
) -> Result<Vec<Vec<String>>> {
    merge_outcomes(PUBLICATION_PROTOCOL, sequence, members, frames, size)
}
fn merge_outcomes(
    protocol: &str,
    sequence: u64,
    members: &[Member],
    frames: &[Vec<u8>],
    size: usize,
) -> Result<Vec<Vec<String>>> {
    if size == 0 || frames.len() != size {
        return Err(DataFlowError::Invalid(
            "publication checkpoint rank coverage differs".into(),
        ));
    }
    let identities = members
        .iter()
        .map(|member| &member.identity)
        .collect::<Vec<_>>();
    let expected_fast_kind = outcome_protocol_kind(protocol);
    let digest = cohort_digest(members);
    let mut outcomes = Vec::with_capacity(size);
    let mut failures = Vec::new();
    for (rank, bytes) in frames.iter().enumerate() {
        if bytes.starts_with(FAST_MAGIC) {
            let Some(kind) = expected_fast_kind else {
                failures.push(format!("rank {rank}: unexpected compact outcome checkpoint"));
                continue;
            };
            match parse_fast_frame(bytes, kind, sequence, members.len(), &digest) {
                Ok(0) => {
                    outcomes.push(Vec::new());
                    continue;
                }
                Ok(_) => {
                    failures.push(format!("rank {rank}: invalid compact outcome flags"));
                    continue;
                }
                Err(reason) => {
                    failures.push(format!("rank {rank}: {reason}"));
                    continue;
                }
            }
        }
        match serde_json::from_slice::<PublicationFrame>(bytes) {
            Ok(frame) => {
                if frame.protocol != protocol
                    || frame.sequence != sequence
                    || frame.identities.iter().collect::<Vec<_>>() != identities
                {
                    failures.push(format!(
                        "rank {rank}: publication cohort/order/sequence differs"
                    ));
                }
                if let Some(failure) = frame.local_failure {
                    failures.push(format!("rank {rank}: {failure}"));
                }
                outcomes.push(frame.errors);
            }
            Err(error) => failures.push(format!(
                "rank {rank}: invalid publication checkpoint: {error}"
            )),
        }
    }
    if !failures.is_empty() {
        return Err(DataFlowError::Quarantined(format!(
            "{}; original rank outcomes: {outcomes:?}",
            failures.join("; ")
        )));
    }
    Ok(outcomes)
}
impl SchedulerAdmission {
    pub(crate) fn publication_owned(
        &mut self,
        host: &omni_native_runtime::task::ComputeHostToken,
        sequence: u64,
        members: &[Member],
        errors: Vec<String>,
        local_failure: Option<String>,
    ) -> Result<Vec<Vec<String>>> {
        self.owner.check_native()?;
        if self.unconfirmed.load(Ordering::Acquire) {
            return Err(DataFlowError::Quarantined(
                "scheduler checkpoint binding is unconfirmed".into(),
            ));
        }
        let mut accepted = AcceptedCheckpoint {
            driver: self,
            members,
            confirmed: false,
        };
        let failure = local_failure.or_else(|| {
            validate_members(members)
                .err()
                .map(|error| error.to_string())
        });
        let bytes = publication_bytes(sequence, members, errors, failure);
        let gathered = self
            .collective
            .observe_all_gather_bytes(host, sequence, &bytes)
            .map_err(|error| {
                DataFlowError::Quarantined(format!(
                    "original publication TP checkpoint unconfirmed: {error}"
                ))
            })?;
        let outcomes = merge_publication(
            sequence,
            members,
            &gathered,
            self.collective.identity.members.len(),
        )?;
        accepted.confirmed = true;
        Ok(outcomes)
    }
}
/// Per-request, physically settled input outcomes, before the shared kernel.
/// Ordered identity validation and atomic-group propagation are independent
/// of local owner IDs. Unknown outcomes never enter this protocol.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct InputFrame {protocol:String,sequence:u64,phase:InputPhase,identities:Vec<Identity>,errors:Vec<Option<String>>,failure:Option<String>,#[serde(default)]abort:Option<String>}
/// Transient result of the original Input checkpoint, not resource state.
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
pub(crate) enum InputPhase {NumericalPreparation,Inputs}
pub(crate) struct InputOutcome {pub(crate) rows:Vec<Vec<String>>,pub(crate) abort:Vec<String>}
const INPUT_PROTOCOL:&str="omni.compute.input-checkpoint.v2";
fn input_bytes(sequence:u64,members:&[Member],errors:Vec<Option<String>>,failure:Option<String>)->Vec<u8> {
    input_stage_bytes(sequence,members,errors,failure,None,InputPhase::Inputs)
}
fn input_stage_bytes(sequence:u64,members:&[Member],errors:Vec<Option<String>>,failure:Option<String>,abort:Option<String>,phase:InputPhase)->Vec<u8> {
    let failure=failure.or_else(||validate_members(members).err().map(|error|error.to_string()))
        .or_else(||(errors.len()!=members.len()).then(||"input outcome row count differs".into()));
    if failure.is_none() && abort.is_none() && errors.iter().all(Option::is_none) {
        return encode_fast_frame(input_phase_kind(phase), 0, sequence, members);
    }
    let frame=InputFrame{protocol:INPUT_PROTOCOL.into(),sequence,phase,identities:members.iter().map(|m|m.identity.clone()).collect(),errors,failure,abort};
    match serde_json::to_vec(&frame) {
        Ok(bytes) if bytes.len()<=omni_native_runtime::DEFAULT_MAX_FRAME_BYTES-14=>bytes,
        _=>serde_json::to_vec(&InputFrame{protocol:INPUT_PROTOCOL.into(),sequence,phase,identities:vec![],errors:vec![],
            failure:Some("input checkpoint exceeds collective frame bound".into()),abort:None}).unwrap_or_else(|_|b"{}".to_vec()),
    }
}
fn merge_inputs(sequence:u64,members:&[Member],frames:&[Vec<u8>],size:usize)->Result<Vec<Vec<String>>> {
    merge_input_stage(sequence,members,frames,size,InputPhase::Inputs).map(|outcome|outcome.rows)
}
fn merge_input_stage(sequence:u64,members:&[Member],frames:&[Vec<u8>],size:usize,phase:InputPhase)->Result<InputOutcome> {
    if size==0 || frames.len()!=size {return Err(DataFlowError::Quarantined("input checkpoint rank coverage differs".into()));}
    let identities=members.iter().map(|m|&m.identity).collect::<Vec<_>>();
    let digest=cohort_digest(members);
    let expected_kind=input_phase_kind(phase);
    let mut rows=vec![Vec::new();members.len()];
    let mut abort=Vec::new();
    for (rank,bytes) in frames.iter().enumerate() {
        if bytes.starts_with(FAST_MAGIC) {
            let flags=parse_fast_frame(bytes,expected_kind,sequence,members.len(),&digest)
                .map_err(|reason|DataFlowError::Quarantined(format!("rank {rank}: {reason}")))?;
            if flags!=0 {return Err(DataFlowError::Quarantined(format!("rank {rank}: invalid compact input flags")));}
            continue;
        }
        let frame:InputFrame=serde_json::from_slice(bytes).map_err(|error|DataFlowError::Quarantined(format!("invalid input checkpoint: {error}")))?;
        if frame.protocol!=INPUT_PROTOCOL || frame.sequence!=sequence || frame.phase!=phase || frame.identities.iter().collect::<Vec<_>>()!=identities
            || frame.errors.len()!=members.len() || frame.failure.is_some() {
            return Err(DataFlowError::Quarantined(format!("rank {rank}: input cohort/order/sequence invalid: {:?}",frame.failure)));
        }
        if let Some(error)=frame.abort {abort.push(format!("rank {rank}: {error}"));}
        for (row,error) in rows.iter_mut().zip(frame.errors) {if let Some(error)=error {row.push(format!("rank {rank}: {error}"));}}
    }
    // Atomic groups have semantic identity on the original Entry. Ungrouped
    // requests are independent even when they share the same numerical batch.
    let original=rows.clone();
    for (index,member) in members.iter().enumerate() {
        if let Some(group)=&member.identity.group {
            for (peer,other) in members.iter().enumerate() {
                if peer!=index && other.identity.group.as_ref()==Some(group) {rows[index].extend(original[peer].iter().cloned());}
            }
        }
    }
    Ok(InputOutcome{rows,abort})
}
impl SchedulerAdmission {
    pub(crate) fn input_owned(&mut self,host:&omni_native_runtime::task::ComputeHostToken,sequence:u64,members:&[Member],errors:Vec<Option<String>>,failure:Option<String>,abort:Option<String>,phase:InputPhase)->Result<InputOutcome> {
        self.owner.check_native()?;
        if self.unconfirmed.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("scheduler checkpoint binding is unconfirmed".into()));}
        let mut accepted=AcceptedCheckpoint{driver:self,members,confirmed:false};
        let bytes=input_stage_bytes(sequence,members,errors,failure,abort,phase);
        let gathered=self.collective.observe_all_gather_bytes(host,sequence,&bytes)
            .map_err(|error|DataFlowError::Quarantined(format!("original input TP checkpoint unconfirmed: {error}")))?;
        let outcomes=merge_input_stage(sequence,members,&gathered,self.collective.identity.members.len(),phase)?;
        accepted.confirmed=true;Ok(outcomes)
    }
}
pub(super) fn singleton_input_owned(owner:&Owner,sequence:u64,members:&[Member],errors:Vec<Option<String>>,failure:Option<String>,abort:Option<String>,phase:InputPhase)->Result<InputOutcome> {
    owner.check_native()?;
    if owner.launch.get().is_none_or(|launch|launch.binding.tp_size!=1) {return Err(DataFlowError::Invalid("local input agreement requires actual singleton topology".into()));}
    merge_input_stage(sequence,members,&[input_stage_bytes(sequence,members,errors,failure,abort,phase)],1,phase)
}

const INTAKE_PROTOCOL: &str = "omni.compute.intake-checkpoint.v1";
struct AcceptedIntake<'a> {
    driver: &'a SchedulerAdmission,
    confirmed: bool,
}
impl Drop for AcceptedIntake<'_> {
    fn drop(&mut self) {
        if !self.confirmed {
            self.driver.unconfirmed.store(true, Ordering::Release);
            let mut original = self.driver.owner.state.lock().unwrap();
            for entry in original.entries.values_mut() {
                entry.phase = super::Phase::Unknown;
                entry.unknown.get_or_insert_with(|| {
                    "original scheduler group intake completion unconfirmed".into()
                });
            }
        }
    }
}
impl SchedulerAdmission {
    /// The original SG receive segment is stack data, not a pending registry.
    /// No request Entry has been reserved and no MM IO has been accepted here.
    pub(crate) fn intake_owned(
        &mut self,
        host: &omni_native_runtime::task::ComputeHostToken,
        sequence: u64,
        members: &[Member],
        errors: Vec<String>,
    ) -> Result<Vec<Vec<String>>> {
        self.owner.check_native()?;
        if self.unconfirmed.load(Ordering::Acquire) {
            return Err(DataFlowError::Quarantined(
                "scheduler checkpoint binding is unconfirmed".into(),
            ));
        }
        let mut accepted = AcceptedIntake {
            driver: self,
            confirmed: false,
        };
        let bytes = outcome_bytes(INTAKE_PROTOCOL, sequence, members, errors, None);
        let result = (|| {
            let gathered = self
                .collective
                .observe_all_gather_bytes(host, sequence, &bytes)
                .map_err(|error| {
                    DataFlowError::Quarantined(format!(
                        "original intake checkpoint unconfirmed: {error}"
                    ))
                })?;
            merge_outcomes(
                INTAKE_PROTOCOL,
                sequence,
                members,
                &gathered,
                self.collective.identity.members.len(),
            )
        })();
        if result.is_ok() {
            accepted.confirmed = true;
        }
        result
    }
}
pub(super) fn singleton_intake_owned(
    owner: &Owner,
    sequence: u64,
    members: &[Member],
    errors: Vec<String>,
) -> Result<Vec<Vec<String>>> {
    owner.check_native()?;
    if owner
        .launch
        .get()
        .is_none_or(|launch| launch.binding.tp_size != 1)
    {
        return Err(DataFlowError::Invalid(
            "local intake requires actual singleton topology".into(),
        ));
    }
    merge_outcomes(
        INTAKE_PROTOCOL,
        sequence,
        members,
        &[outcome_bytes(
            INTAKE_PROTOCOL,
            sequence,
            members,
            errors,
            None,
        )],
        1,
    )
}
pub(super) fn singleton_publication_owned(
    owner: &Owner,
    sequence: u64,
    members: &[Member],
    errors: Vec<String>,
    local_failure: Option<String>,
) -> Result<Vec<Vec<String>>> {
    owner.check_native()?;
    if owner
        .launch
        .get()
        .is_none_or(|launch| launch.binding.tp_size != 1)
    {
        return Err(DataFlowError::Invalid(
            "local publication requires actual singleton topology".into(),
        ));
    }
    let failure = local_failure.or_else(|| {
        validate_members(members)
            .err()
            .map(|error| error.to_string())
    });
    merge_publication(
        sequence,
        members,
        &[publication_bytes(sequence, members, errors, failure)],
        1,
    )
}

fn checkpoint_bytes(frame: Frame) -> Vec<u8> {
    match serde_json::to_vec(&frame) {
        Ok(bytes) if bytes.len() <= omni_native_runtime::DEFAULT_MAX_FRAME_BYTES - 14 => bytes,
        _ => {
            // Even an oversized/invalid local DTO joins the fixed PG framing
            // operation. Empty rows intentionally fail cohort coverage on all
            // ranks; no peer may mistake this for an empty successful cohort.
            let rejected = Frame {
                protocol: PROTOCOL.into(),
                sequence: frame.sequence,
                stage: frame.stage,
                local_failure: Some(Failure::Native {
                    kind: omni_flow_llm_engine::generation_protocol::ErrorKind::Capacity,
                    message: "local scheduler checkpoint exceeds collective frame bound".into(),
                }),
                rows: Vec::new(),
                prefill_batch_release: None,
            };
            serde_json::to_vec(&rejected).unwrap_or_else(|_| b"{}".to_vec())
        }
    }
}

/// Actual singleton topology only. No collective is necessary and no TP2
/// behavior is inferred. The startup binding must check the original group.
pub(super) fn singleton_checkpoint_owned(
    owner: &Owner,
    sequence: u64,
    stage: Stage,
    members: &[Member],
    prefill_batch_release: Option<bool>,
) -> Result<Vec<Decision>> {
    owner.check_native()?;
    if owner
        .launch
        .get()
        .is_none_or(|launch| launch.binding.tp_size != 1)
    {
        return Err(DataFlowError::Invalid(
            "local scheduler checkpoint requires actual singleton topology".into(),
        ));
    }
    validate_members(members)?;
    let rows = owner.scheduler_observations_owned(stage, members)?;
    let local_terminal_metadata = rows
        .iter()
        .map(|row| row.local_terminal_metadata.clone())
        .collect::<Vec<_>>();
    let mut decisions = merge(
        sequence,
        stage,
        members,
        &[checkpoint_bytes(Frame {
            protocol: PROTOCOL.into(),
            sequence,
            stage,
            local_failure: None,
            rows,
            prefill_batch_release,
        })],
        1,
    )?;
    for (decision, metadata) in decisions.iter_mut().zip(local_terminal_metadata) {
        decision.local_terminal_metadata = metadata;
    }
    Ok(decisions)
}

fn validate_members(members: &[Member]) -> Result<()> {
    let mut ids = std::collections::HashSet::new();
    let mut identities = std::collections::HashSet::new();
    for member in members {
        if member.identity.rid.is_empty()
            || member
                .identity
                .group
                .as_ref()
                .is_some_and(|(a, b)| a.is_empty() || b.is_empty())
            || !ids.insert(member.id)
            || !identities.insert((&member.identity.rid, &member.identity.group))
        {
            return Err(DataFlowError::Invalid(
                "invalid or duplicate scheduler cohort identity".into(),
            ));
        }
    }
    Ok(())
}

impl Owner {
    /// Clone original receipt handles under the owner lock, then observe them
    /// outside it. No IO waits, Python objects or destructor callbacks occur in
    /// the lock. Receipt::try_observe() is the existing nonblocking observer.
    pub(super) fn scheduler_observations_owned(
        &self,
        stage: Stage,
        members: &[Member],
    ) -> Result<Vec<Row>> {
        let snapshots = {
            let state = self.state.lock().unwrap();
            members
                .iter()
                .map(|member| {
                    let entry = state.entries.get(&member.id).ok_or_else(|| {
                        DataFlowError::Stale("scheduler original Entry retired".into())
                    })?;
                    if entry.rid != member.identity.rid || entry.group != member.identity.group {
                        return Err(DataFlowError::Stale(
                            "scheduler identity does not match original Entry".into(),
                        ));
                    }
                    Ok((
                        entry.native_ready.clone(),
                        entry.native_terminal.clone(),
                        entry.unknown.clone(),
                        entry.aborted,
                        entry
                            .scheduler
                            .as_ref()
                            .map(|row| (row.binding_observation(), row.delivery_observation())),
                    ))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let mut rows = Vec::with_capacity(members.len());
        for (member, (ready, terminal, unknown, aborted, scheduler)) in
            members.iter().zip(snapshots)
        {
            let mut local_terminal_metadata = None;
            let observation = if let Some(message) = unknown {
                Observation::Unconfirmed {
                    failure: native_request::failure_wire(
                        &DataFlowError::Quarantined(message).into(),
                    )?,
                }
            } else {
                match stage {
                    Stage::Preparation => {
                        let receipt = ready.ok_or_else(|| {
                            DataFlowError::Invalid(
                                "scheduler Entry has no native preparation receipt".into(),
                            )
                        })?;
                        match receipt.try_observe() {
                            Ok(None) => Observation::Pending,
                            Ok(Some(Ok(_))) if !aborted => Observation::Prepared,
                            Ok(Some(Ok(_))) => Observation::PreparationFailed {
                                failure: native_request::failure_wire(
                                    &DataFlowError::Cancelled.into(),
                                )?,
                            },
                            Ok(Some(Err(failure))) => Observation::PreparationFailed {
                                failure: native_request::failure_wire(&failure)?,
                            },
                            Err(error) => Observation::Unconfirmed {
                                failure: native_request::failure_wire(
                                    &DataFlowError::Quarantined(error.to_string()).into(),
                                )?,
                            },
                        }
                    }
                    Stage::Binding => scheduler
                        .map(|(binding, _)| binding)
                        .unwrap_or(Observation::Pending),
                    Stage::Delivery => scheduler
                        .map(|(_, delivery)| delivery)
                        .unwrap_or(Observation::Pending),
                    Stage::Terminal => match terminal {
                        None => Observation::Pending,
                        Some(receipt) => match receipt.try_observe() {
                            Ok(None) => Observation::Pending,
                            Ok(Some(Ok(terminal))) => {
                                local_terminal_metadata = Some(terminal.output_metadata.clone());
                                Observation::Terminal {
                                    primary: terminal
                                        .primary
                                        .iter()
                                        .map(native_request::failure_wire)
                                        .collect::<Result<Vec<_>>>()?,
                                    cancelled: aborted || terminal.cancelled,
                                    publication_errors: terminal.publication_errors.clone(),
                                }
                            }
                            Ok(Some(Err(failure))) => Observation::Unconfirmed {
                                failure: native_request::failure_wire(&failure)?,
                            },
                            Err(error) => Observation::Unconfirmed {
                                failure: native_request::failure_wire(
                                    &DataFlowError::Quarantined(error.to_string()).into(),
                                )?,
                            },
                        },
                    },
                }
            };
            rows.push(Row {
                identity: member.identity.clone(),
                observation,
                local_terminal_metadata,
            });
        }
        Ok(rows)
    }
}

pub(super) fn merge(
    sequence: u64,
    stage: Stage,
    members: &[Member],
    gathered: &[Vec<u8>],
    ranks: usize,
) -> Result<Vec<Decision>> {
    if ranks == 0 || gathered.len() != ranks {
        return Err(DataFlowError::Quarantined(
            "scheduler TP rank coverage differs".into(),
        ));
    }
    let mut decisions = members
        .iter()
        .map(|member| Decision {
            id: member.id,
            identity: member.identity.clone(),
            ranks: Vec::with_capacity(ranks),
            local_terminal_metadata: None,
            prefill_batch_release: None,
        })
        .collect::<Vec<_>>();
    let mut unconfirmed = Vec::new();
    let mut local_failures = Vec::new();
    let mut violations = Vec::new();
    let mut leader_prefill_batch_release = None;
    let digest = cohort_digest(members);
    let expected_kind = stage_kind(stage);
    for (rank, bytes) in gathered.iter().enumerate() {
        if bytes.starts_with(FAST_MAGIC) {
            match parse_fast_frame(bytes, expected_kind, sequence, members.len(), &digest)
                .and_then(|flags| decode_stage_flags(stage, flags))
            {
                Ok((release, observation)) => {
                    if rank == 0 && stage == Stage::Binding {
                        leader_prefill_batch_release = release;
                    }
                    for decision in &mut decisions {
                        decision.ranks.push(observation.clone());
                    }
                    continue;
                }
                Err(reason) => {
                    violations.push(format!("rank {rank} {reason}"));
                    continue;
                }
            }
        }
        let frame: Frame = match serde_json::from_slice(bytes) {
            Ok(frame) => frame,
            Err(error) => {
                violations.push(format!("rank {rank} invalid checkpoint: {error}"));
                continue;
            }
        };
        if rank == 0 && stage == Stage::Binding {
            leader_prefill_batch_release = frame.prefill_batch_release;
        }
        if let Some(failure) = frame.local_failure {
            local_failures.push((rank, failure));
        }
        if frame.protocol != PROTOCOL
            || frame.sequence != sequence
            || frame.stage != stage
            || frame.rows.len() != members.len()
            || frame
                .rows
                .iter()
                .zip(members)
                .any(|(row, member)| row.identity != member.identity)
        {
            violations.push(format!(
                "rank {rank} scheduler cohort identity/order/stage differs"
            ));
            continue;
        }
        for (decision, row) in decisions.iter_mut().zip(frame.rows) {
            let valid = matches!(
                (&stage, &row.observation),
                (_, Observation::Pending | Observation::Unconfirmed { .. })
                    | (
                        Stage::Preparation,
                        Observation::Prepared | Observation::PreparationFailed { .. }
                    )
                    | (Stage::Terminal, Observation::Terminal { .. })
                    | (Stage::Delivery, Observation::Delivered)
                    | (
                        Stage::Binding,
                        Observation::Bound | Observation::PreparationFailed { .. }
                    )
            );
            if !valid {
                violations.push(format!("rank {rank} scheduler outcome from another stage"));
                continue;
            }
            if let Observation::Unconfirmed { failure } = &row.observation {
                unconfirmed.push((rank, row.identity.clone(), failure.clone()));
            }
            decision.ranks.push(row.observation);
        }
    }
    if !unconfirmed.is_empty() || !local_failures.is_empty() || !violations.is_empty() {
        return Err(DataFlowError::Quarantined(format!(
            "scheduler TP checkpoint unconfirmed: {}",
            serde_json::to_string(&(local_failures, unconfirmed, violations))?
        )));
    }
    if stage == Stage::Binding {
        for decision in &mut decisions {
            decision.prefill_batch_release = leader_prefill_batch_release;
        }
    }
    Ok(decisions)
}

#[cfg(test)]
#[path="scheduler_admission_tests.rs"]
mod tests;
