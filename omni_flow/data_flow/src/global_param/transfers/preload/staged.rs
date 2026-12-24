//! Generic direction-gated staged (layer-wise / stage-wise) preload transport
//! decoupled from atomic one-shot cache publication.
//!
//! Design invariants:
//! - Data Flow has zero knowledge of models, attention kinds, or layer IDs; it
//!   operates solely on caller-declared ordered `ProductionStageSchedule`
//!   partitions of registered component names.
//! - Only `PreloadDirection::Forward` subscribers with `PreloadPlacement::Highest`
//!   may use staged streaming preload (`PreloadTarget::supports_staged_transfer()`).
//!   Reverse (upstream feedback / `BelowL1`) and peer/cyclic subscribers always
//!   use whole-batch post-publish preload.
//! - Cache visibility remains strictly one-shot: staged waves land into private
//!   or uncommitted incoming reservations and become globally visible only after
//!   all stages and the terminal commit/publication fence complete.
//! - Physical completion safety: intermediate stages may be released for read
//!   transfer via a CUDA-Graph-friendly monotonic step counter (`StageStepCounter`),
//!   but final slot retirement, cancellation cleanup, and error quarantine still
//!   require the terminal producer fence (`mark_terminal_fenced()`).

use crate::{
    global_param::{
        replicas::PageIdentity,
        transfers::preload_protocol::{PreloadDirection, PreloadPlacement, PreloadTarget},
    },
    types::{DataFlowError, Result},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};

pub use crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS as MAX_PRODUCTION_STAGES;

/// One ordered production stage covering a disjoint subset of registered components.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductionStageSpec {
    pub stage_id: u32,
    pub components: Vec<String>,
    /// True when this stage represents in-place overwritten state (e.g., recurrent
    /// state or sliding-window checkpoints) that must only be exported on the
    /// terminal chunk of a multi-chunk prefill.
    #[serde(default)]
    pub terminal_chunk_only: bool,
}

/// Complete immutable ordered partition of a resource's registered components
/// into production stages (`0..stages.len()`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductionStageSchedule {
    pub parameter: String,
    pub revision: String,
    pub stages: Vec<ProductionStageSpec>,
}

impl ProductionStageSchedule {
    /// Validate stage ordering, non-emptiness, disjointness, and optional exact
    /// coverage against a registered component roster.
    pub fn validate(&self, registered_components: Option<&[String]>) -> Result<()> {
        if self.parameter.is_empty()
            || self.parameter.len() > 256
            || self.revision.is_empty()
            || self.revision.len() > 128
        {
            return Err(DataFlowError::Invalid(
                "production stage schedule requires valid parameter and revision".into(),
            ));
        }
        if self.stages.is_empty() || self.stages.len() > MAX_PRODUCTION_STAGES {
            return Err(DataFlowError::Invalid(
                "production stage count out of bounds".into(),
            ));
        }
        let mut covered = BTreeSet::new();
        for (expected_index, stage) in self.stages.iter().enumerate() {
            if stage.stage_id as usize != expected_index {
                return Err(DataFlowError::Invalid(
                    "production stage IDs must be contiguous 0..N-1".into(),
                ));
            }
            if stage.components.is_empty()
                || stage.components.len() > crate::types::MAX_MODEL_COMPONENTS
            {
                return Err(DataFlowError::Invalid(
                    "production stage component list bounds".into(),
                ));
            }
            for component in &stage.components {
                if component.is_empty() || component.len() > 512 || component.contains('\0') {
                    return Err(DataFlowError::Invalid(
                        "invalid component name in production stage".into(),
                    ));
                }
                if !covered.insert(component.as_str()) {
                    return Err(DataFlowError::Invalid(format!(
                        "component {component:?} appears in multiple production stages"
                    )));
                }
            }
        }
        if let Some(expected) = registered_components {
            let expected_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
            if expected_set.len() != expected.len() || covered != expected_set {
                return Err(DataFlowError::Invalid(
                    "production stages must partition registered components exactly".into(),
                ));
            }
        }
        Ok(())
    }

    /// Build a grouped stage schedule from an ordered list of raw producer steps
    /// (for example per-layer K/V components from SGLang or `fields_by_step`
    /// from TokenSpeed), coalescing `stride` consecutive steps per stage.
    pub fn from_ordered_steps(
        parameter: String,
        revision: String,
        steps: Vec<(Vec<String>, bool)>,
        stride: usize,
    ) -> Result<Self> {
        if stride == 0 {
            return Err(DataFlowError::Invalid(
                "production stage stride must be positive".into(),
            ));
        }
        if steps.is_empty() {
            return Err(DataFlowError::Invalid(
                "production stage schedule requires at least one step".into(),
            ));
        }
        let mut stages = Vec::new();
        let mut current_components = Vec::new();
        let mut current_terminal_only = false;
        let mut count_in_bucket = 0usize;
        for (components, terminal_only) in steps {
            if components.is_empty() {
                continue;
            }
            // Do not merge terminal-chunk-only state steps into non-terminal
            // streaming steps so intermediate chunks can stream full-history stages
            // cleanly without exposing overwritten state slots early.
            if !current_components.is_empty()
                && (count_in_bucket >= stride || current_terminal_only != terminal_only)
            {
                let stage_id = u32::try_from(stages.len())
                    .map_err(|_| DataFlowError::Invalid("production stage overflow".into()))?;
                stages.push(ProductionStageSpec {
                    stage_id,
                    components: std::mem::take(&mut current_components),
                    terminal_chunk_only: current_terminal_only,
                });
                count_in_bucket = 0;
            }
            if current_components.is_empty() {
                current_terminal_only = terminal_only;
            }
            current_components.extend(components);
            count_in_bucket += 1;
        }
        if !current_components.is_empty() {
            let stage_id = u32::try_from(stages.len())
                .map_err(|_| DataFlowError::Invalid("production stage overflow".into()))?;
            stages.push(ProductionStageSpec {
                stage_id,
                components: current_components,
                terminal_chunk_only: current_terminal_only,
            });
        }
        let schedule = Self {
            parameter,
            revision,
            stages,
        };
        schedule.validate(None)?;
        Ok(schedule)
    }

    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    /// Map each component to its owning `stage_id`.
    pub fn component_stage_map(&self) -> HashMap<&str, u32> {
        let mut map = HashMap::new();
        for stage in &self.stages {
            for component in &stage.components {
                map.insert(component.as_str(), stage.stage_id);
            }
        }
        map
    }

    /// Partition a batch of page identities by stage order. Any component not
    /// present in this schedule is placed into a trailing fallback stage so no
    /// page is ever silently dropped.
    pub fn partition_pages(
        &self,
        pages: &[PageIdentity],
        is_terminal_chunk: bool,
    ) -> Vec<(u32, Vec<PageIdentity>)> {
        let map = self.component_stage_map();
        let fallback_stage = self.stages.len() as u32;
        let mut buckets: BTreeMap<u32, Vec<PageIdentity>> = BTreeMap::new();
        for page in pages {
            let stage_id = map
                .get(page.component.as_ref())
                .copied()
                .unwrap_or(fallback_stage);
            if !is_terminal_chunk
                && (stage_id as usize) < self.stages.len()
                && self.stages[stage_id as usize].terminal_chunk_only
            {
                continue;
            }
            buckets.entry(stage_id).or_default().push(page.clone());
        }
        buckets.into_iter().collect()
    }
}

/// Monotonic, fixed-address progress fence suitable for CUDA Graph capture and
/// zero-RPC per-stage readiness polling.
///
/// The compute side advances the counter monotonically as each stage's KV write
/// lands on the compute stream (`signal_stage_completed` / GPU D2H async write to
/// mapped pinned host memory). The terminal producer fence (`mark_terminal_fenced`)
/// remains mandatory before releasing or publishing physical buffers.
pub struct StageStepCounter {
    total_stages: u32,
    completed_steps: AtomicU64,
    base_step: u64,
    cancelled: AtomicBool,
    terminal_fenced: AtomicBool,
    quarantined: AtomicBool,
}

impl StageStepCounter {
    pub fn new(total_stages: u32, base_step: u64) -> Result<Arc<Self>> {
        if total_stages == 0 || total_stages as usize > MAX_PRODUCTION_STAGES {
            return Err(DataFlowError::Invalid(
                "stage step counter requires 1..=256 stages".into(),
            ));
        }
        Ok(Arc::new(Self {
            total_stages,
            completed_steps: AtomicU64::new(base_step),
            base_step,
            cancelled: AtomicBool::new(false),
            terminal_fenced: AtomicBool::new(false),
            quarantined: AtomicBool::new(false),
        }))
    }

    pub fn total_stages(&self) -> u32 {
        self.total_stages
    }

    pub fn base_step(&self) -> u64 {
        self.base_step
    }

    /// Raw address of the monotonic `u64` counter for native/CUDA host-mapped
    /// writes or external polling bridges.
    pub fn counter_ptr(&self) -> *const AtomicU64 {
        &self.completed_steps as *const AtomicU64
    }

    /// Advance progress after stage `stage_id` (0-based) physically completes.
    pub fn signal_stage_completed(&self, stage_id: u32) -> Result<()> {
        if stage_id >= self.total_stages {
            return Err(DataFlowError::Invalid(
                "stage_id exceeds declared total_stages".into(),
            ));
        }
        let target = self
            .base_step
            .checked_add(u64::from(stage_id) + 1)
            .ok_or_else(|| DataFlowError::Exhausted("stage counter overflow".into()))?;
        let mut current = self.completed_steps.load(Ordering::Acquire);
        while current < target {
            match self.completed_steps.compare_exchange_weak(
                current,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        Ok(())
    }

    /// Observe raw monotonic value written externally (e.g., from GPU D2H
    /// pinned `StepCounter` copy in TokenSpeed or SGLang).
    pub fn observe_raw_step(&self, raw_step: u64) {
        let max_step = self.base_step.saturating_add(u64::from(self.total_stages));
        let clamped = raw_step.min(max_step);
        let mut current = self.completed_steps.load(Ordering::Acquire);
        while current < clamped {
            match self.completed_steps.compare_exchange_weak(
                current,
                clamped,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    /// Number of stages `[0, ready_stage_count)` confirmed complete on device.
    pub fn ready_stage_count(&self) -> u32 {
        let observed = self.completed_steps.load(Ordering::Acquire);
        let delta = observed.saturating_sub(self.base_step);
        delta.min(u64::from(self.total_stages)) as u32
    }

    pub fn is_stage_ready(&self, stage_id: u32) -> bool {
        !self.cancelled.load(Ordering::Acquire)
            && !self.quarantined.load(Ordering::Acquire)
            && stage_id < self.ready_stage_count()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn mark_quarantined(&self) {
        self.quarantined.store(true, Ordering::Release);
    }

    pub fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    /// Must only be called after the terminal CUDA ProducerEvent/IPC fence
    /// confirms full physical completion of the entire forward step.
    pub fn mark_terminal_fenced(&self) -> Result<()> {
        if self.quarantined.load(Ordering::Acquire) {
            return Err(DataFlowError::Quarantined(
                "cannot finalize quarantined staged producer".into(),
            ));
        }
        self.terminal_fenced.store(true, Ordering::Release);
        Ok(())
    }

    pub fn can_retire_or_publish(&self) -> bool {
        self.terminal_fenced.load(Ordering::Acquire) && !self.quarantined.load(Ordering::Acquire)
    }
}

/// Direction-gated policy helper shared by Control Flow / Data Flow / Compute Flow.
/// Forward subscribers use staged streaming preload when a multi-stage schedule
/// is declared; reverse/peer subscribers always stay whole-batch post-publish.
pub fn target_uses_staged_preload(
    target: &PreloadTarget,
    schedule: Option<&ProductionStageSchedule>,
) -> bool {
    target.direction == PreloadDirection::Forward
        && target.placement == PreloadPlacement::Highest
        && schedule.is_some_and(|s| s.stage_count() > 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(component: &str, page_id: u64) -> PageIdentity {
        PageIdentity {
            parameter: "model:kv_cache".into(),
            revision: "v1".into(),
            schema: "native-paged-v2".into(),
            component: component.into(),
            page_id,
        }
    }

    fn target(direction: PreloadDirection, placement: PreloadPlacement) -> PreloadTarget {
        PreloadTarget {
            role: "decode".into(),
            endpoint: "127.0.0.1:9002".into(),
            parameters: vec!["model:kv_cache".into()],
            revision: "v1".into(),
            placement,
            direction,
        }
    }

    #[test]
    fn direction_gate_enables_staged_only_for_forward_highest() {
        let schedule = ProductionStageSchedule::from_ordered_steps(
            "model:kv_cache".into(),
            "v1".into(),
            vec![
                (vec!["k.0".into(), "v.0".into()], false),
                (vec!["k.1".into(), "v.1".into()], false),
            ],
            1,
        )
        .unwrap();
        assert!(target_uses_staged_preload(
            &target(PreloadDirection::Forward, PreloadPlacement::Highest),
            Some(&schedule)
        ));
        assert!(!target_uses_staged_preload(
            &target(PreloadDirection::Reverse, PreloadPlacement::BelowL1),
            Some(&schedule)
        ));
        assert!(!target_uses_staged_preload(
            &target(PreloadDirection::Reverse, PreloadPlacement::Highest),
            Some(&schedule)
        ));
        assert!(!target_uses_staged_preload(
            &target(PreloadDirection::Peer, PreloadPlacement::Highest),
            Some(&schedule)
        ));
        assert!(!target_uses_staged_preload(
            &target(PreloadDirection::Forward, PreloadPlacement::BelowL1),
            Some(&schedule)
        ));
        let single_stage = ProductionStageSchedule::from_ordered_steps(
            "model:kv_cache".into(),
            "v1".into(),
            vec![(vec!["k.0".into(), "v.0".into()], false)],
            1,
        )
        .unwrap();
        assert!(!target_uses_staged_preload(
            &target(PreloadDirection::Forward, PreloadPlacement::Highest),
            Some(&single_stage)
        ));
    }

    #[test]
    fn schedule_partitions_streaming_and_terminal_only_stages_and_fence_gates_retirement() {
        let schedule = ProductionStageSchedule::from_ordered_steps(
            "model:kv_cache".into(),
            "v1".into(),
            vec![
                (vec!["layer.0.k".into(), "layer.0.v".into()], false),
                (vec!["layer.1.k".into(), "layer.1.v".into()], false),
                (vec!["layer.2.k".into(), "layer.2.v".into()], false),
                (vec!["layer.3.k".into(), "layer.3.v".into()], false),
                (vec!["state.ssm".into()], true),
            ],
            2,
        )
        .unwrap();
        assert_eq!(schedule.stage_count(), 3);
        assert!(!schedule.stages[0].terminal_chunk_only);
        assert!(!schedule.stages[1].terminal_chunk_only);
        assert!(schedule.stages[2].terminal_chunk_only);

        let pages = vec![
            page("layer.0.k", 1),
            page("layer.2.k", 1),
            page("state.ssm", 1),
        ];
        let mid_buckets = schedule.partition_pages(&pages, false);
        assert_eq!(mid_buckets.len(), 2);
        let term_buckets = schedule.partition_pages(&pages, true);
        assert_eq!(term_buckets.len(), 3);

        let fence = StageStepCounter::new(3, 200).unwrap();
        assert!(!fence.is_stage_ready(0));
        fence.observe_raw_step(201);
        assert!(fence.is_stage_ready(0));
        assert!(!fence.is_stage_ready(1));
        fence.signal_stage_completed(1).unwrap();
        fence.signal_stage_completed(2).unwrap();
        assert_eq!(fence.ready_stage_count(), 3);
        assert!(!fence.can_retire_or_publish());
        fence.mark_terminal_fenced().unwrap();
        assert!(fence.can_retire_or_publish());
        fence.mark_quarantined();
        assert!(!fence.can_retire_or_publish());
    }
}
