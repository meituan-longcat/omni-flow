//! Pure append retention. A returned retirement list is never permission to
//! free memory: callers must commit through the canonical resource owner/CAS.
use crate::types::{DataFlowError, Result};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RetentionPolicy {
    #[default]
    PreserveContent,
    IntervalCheckpoints {
        stride: NonZeroU64,
        save_terminal: bool,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetentionPlan {
    pub retained: Vec<u64>,
    pub retired: Vec<u64>,
    pub unselected: Vec<u64>,
}
fn invalid(s: &str) -> DataFlowError {
    DataFlowError::Invalid(s.into())
}

/// Admission contract for reusable interval rows and rotating terminal state.
/// The caller declares its actual maximum accepted endpoint and materialized
/// in-flight width. Neither a backend identity nor an MM-specific heuristic
/// determines the reservation. Rows remain owned until physical reader drain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointStagingSpec {
    pub prefix_end: u64,
    pub max_end: u64,
    pub stride: Option<NonZeroU64>,
    pub terminal_slots: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointStagingPlan {
    pub rows: u64,
    pub anchor_slots: u64,
    pub first_anchor: Option<u64>,
    pub terminal_slots: u64,
    pub max_end: u64,
}

impl CheckpointStagingSpec {
    pub fn plan(&self) -> Result<CheckpointStagingPlan> { self.plan_with_reuse(false) }
    /// Requires native row credits and completion notifications on every caller.
    pub fn plan_bounded(&self) -> Result<CheckpointStagingPlan> { self.plan_with_reuse(true) }
    fn plan_with_reuse(&self, reusable:bool) -> Result<CheckpointStagingPlan> {
        if self.prefix_end > self.max_end || !(1..=256).contains(&self.terminal_slots) {
            return Err(invalid("checkpoint staging endpoint or materialized width"));
        }
        let (anchors, first_anchor) = match self.stride {
            None => (0, None),
            Some(stride) => {
                let prefix = self.prefix_end / stride.get();
                let anchors = self.max_end / stride.get() - prefix;
                // No future anchor exists if prefix is already u64::MAX.
                // Avoid overflow even when the requested allocation is empty.
                (anchors, prefix.checked_add(1))
            }
        };
        // Two materialized windows can coexist across an overlapped forward.
        // A full ring waits on native publication credits, never grows with the
        // requested decode horizon. One window alone must fit before its capture
        // completion notification is sent.
        let anchor_slots = if reusable {anchors.min(self.terminal_slots * 2)} else {anchors};
        let rows = anchor_slots.checked_add(self.terminal_slots).filter(|n|*n<=65_536)
            .ok_or_else(||invalid("checkpoint staging exceeds snapshot bound"))?;
        Ok(CheckpointStagingPlan { rows, anchor_slots, first_anchor,
            terminal_slots: self.terminal_slots, max_end: self.max_end })
    }
}
fn ordered(values: &[u64]) -> Result<()> {
    if values.len() > 65_536
        || values.first() == Some(&0)
        || values.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(invalid(
            "sequence endpoints must be bounded, positive and ordered",
        ));
    }
    Ok(())
}
impl RetentionPolicy {
    pub fn interval(stride: u64, save_terminal: bool) -> Result<Self> {
        Ok(Self::IntervalCheckpoints {
            stride: NonZeroU64::new(stride)
                .ok_or_else(|| invalid("checkpoint stride must be positive"))?,
            save_terminal,
        })
    }
    /// Required physical snapshots for an accepted advance. The producer must
    /// split compute or materialize tracked states at these exact endpoints;
    /// a resident state after a boundary cannot stand in for that boundary.
    /// Terminal notification can follow the final advance without changing
    /// the cursor: its non-anchor snapshot is still required. The caller owns
    /// exactly-once terminal submission, as it does for the native writer.
    /// This is a pure plan, not evidence that any snapshot has completed.
    pub fn capture_ends(self, previous_end: u64, accepted_end: u64, terminal: bool) -> Result<Vec<u64>> {
        if accepted_end < previous_end {
            return Err(invalid("capture cursor cannot rewind"));
        }
        let Self::IntervalCheckpoints { stride, save_terminal } = self else {
            return Err(invalid("preserved content requires its actual content boundaries"));
        };
        let stride = stride.get();
        let count = accepted_end / stride - previous_end / stride;
        let tail = terminal && save_terminal && accepted_end != 0 && accepted_end % stride != 0;
        if count > 65536 - u64::from(tail) {
            return Err(invalid("capture endpoint bound"));
        }
        let mut ends = Vec::with_capacity(count as usize + usize::from(tail));
        // Multiplication is bounded by accepted_end; avoid adding stride to a
        // cursor near u64::MAX, including when no further anchor is required.
        for offset in 1..=count {
            ends.push((previous_end / stride + offset) * stride);
        }
        if tail { ends.push(accepted_end); }
        Ok(ends)
    }
    pub fn plan(self, previous: &[u64], captured: &[u64]) -> Result<RetentionPlan> {
        ordered(previous)?;
        ordered(captured)?;
        if previous
            .last()
            .zip(captured.first())
            .is_some_and(|(a, b)| b <= a)
        {
            return Err(invalid("sequence append must advance committed positions"));
        }
        if let Self::IntervalCheckpoints {
            stride,
            save_terminal,
        } = self
        {
            let stride = stride.get();
            let anchors = previous.iter().take_while(|n| **n % stride == 0).count();
            if previous[..anchors]
                .iter()
                .enumerate()
                .any(|(i, n)| n / stride != i as u64 + 1)
                || previous.len() > anchors + usize::from(save_terminal)
                || previous
                    .last()
                    .is_some_and(|n| n / stride != anchors as u64)
            {
                return Err(invalid("committed checkpoint index differs from policy"));
            }
        }
        let all = previous.iter().chain(captured).copied().collect::<Vec<_>>();
        let retained = match self {
            Self::PreserveContent => all,
            Self::IntervalCheckpoints {
                stride,
                save_terminal,
            } => {
                let stride = stride.get();
                let mut anchors = all
                    .iter()
                    .copied()
                    .filter(|n| n % stride == 0)
                    .collect::<Vec<_>>();
                if anchors
                    .iter()
                    .enumerate()
                    .any(|(i, n)| n / stride != i as u64 + 1)
                    || all
                        .last()
                        .is_some_and(|n| n / stride != anchors.len() as u64)
                {
                    return Err(invalid(
                        "missing actual capture at checkpoint stride boundary",
                    ));
                }
                if save_terminal {
                    if let Some(end) = all.last().filter(|n| **n % stride != 0) {
                        anchors.push(*end);
                    }
                }
                anchors
            }
        };
        let absent = |ends: &[u64]| {
            ends.iter()
                .copied()
                .filter(|n| retained.binary_search(n).is_err())
                .collect()
        };
        Ok(RetentionPlan {
            retired: absent(previous),
            unselected: absent(captured),
            retained,
        })
    }
    /// The accepted cursor must not hide missing anchors in an empty/short
    /// capture batch. The owner must also compare its stored accepted cursor
    /// when terminal saving is disabled or no captures have been retained.
    pub fn plan_through(
        self,
        previous: &[u64],
        captured: &[u64],
        accepted_end: u64,
    ) -> Result<RetentionPlan> {
        let plan = self.plan(previous, captured)?;
        if previous
            .last()
            .into_iter()
            .chain(captured.last())
            .any(|n| *n > accepted_end)
        {
            return Err(invalid(
                "sequence publication cannot rewind the accepted cursor",
            ));
        }
        if let Self::IntervalCheckpoints {
            stride,
            save_terminal,
        } = self
        {
            let anchors = plan
                .retained
                .iter()
                .filter(|n| **n % stride.get() == 0)
                .count() as u64;
            if anchors != accepted_end / stride.get() {
                return Err(invalid("missing accepted checkpoint anchor"));
            }
            if save_terminal && accepted_end != 0 && plan.retained.last() != Some(&accepted_end) {
                return Err(invalid("missing accepted terminal capture"));
            }
        }
        Ok(plan)
    }
}
