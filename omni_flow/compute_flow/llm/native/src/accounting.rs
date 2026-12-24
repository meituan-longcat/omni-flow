//! Logical generation boundaries, independent of allocation and publication IO.
//! The request owner must still join every publication receipt and physical fence.
use serde::{Deserialize, Serialize};
use std::io;
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
#[derive(Clone, Debug, Deserialize)]
pub struct Boundaries {
    pub prefill: usize,
    pub page_size: usize,
    pub verified_kv: usize,
    pub lookahead: usize,
    pub intermediate: bool,
    pub prefill_role: bool,
    pub prefill_only: bool,
    pub suppress_sample: bool,
}
#[derive(Debug, PartialEq, Serialize)]
pub struct Delta {
    pub output_start: usize,
    pub output_count: usize,
    pub step_end: usize,
    pub history_end: usize,
    pub kv_end: usize,
}
/// Tracks accepted samples only: the newest sample has no KV until forwarded.
/// No resource ownership, publication ACK, or cache authority is duplicated here.
pub struct GenerationAccounting {
    plan: Boundaries,
    accepted: usize,
    observed: usize,
}
impl GenerationAccounting {
    pub fn new(plan: Boundaries) -> io::Result<Self> {
        if plan.page_size == 0 || plan.verified_kv > plan.prefill {
            return Err(invalid("invalid leased generation boundaries"));
        }
        Ok(Self {
            plan,
            accepted: 0,
            observed: 0,
        })
    }
    /// Validate before advancing. `completed_rows` comes from the native copy
    /// completion stream, not the model's token-terminal flag.
    pub fn observe(
        &mut self,
        cumulative: usize,
        completed_rows: Option<usize>,
    ) -> io::Result<Delta> {
        if cumulative < self.observed {
            return Err(invalid("completion token count regressed"));
        }
        if !self.plan.suppress_sample && completed_rows.is_some_and(|rows| cumulative > rows) {
            return Err(invalid(
                "model callback exceeds completed native output rows",
            ));
        }
        let accepted = if self.plan.suppress_sample {
            0
        } else {
            cumulative
        };
        let history = self
            .plan
            .prefill
            .checked_add(accepted)
            .ok_or_else(|| invalid("history length overflow"))?;
        let kv = self
            .plan
            .prefill
            .checked_add(accepted.saturating_sub(1))
            .ok_or_else(|| invalid("KV length overflow"))?;
        let kv = crate::publication_plan::expected_kv_end(
            kv,
            self.plan.page_size,
            self.plan.lookahead,
            history,
            self.plan.intermediate && !self.plan.prefill_role && !self.plan.prefill_only,
            self.plan.verified_kv,
        )?;
        let delta = Delta {
            output_start: self.accepted,
            output_count: accepted - self.accepted,
            step_end: history,
            history_end: history,
            kv_end: kv,
        };
        self.accepted = accepted;
        self.observed = cumulative;
        Ok(delta)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn state() -> GenerationAccounting {
        GenerationAccounting::new(Boundaries {
            prefill: 7,
            page_size: 4,
            verified_kv: 4,
            lookahead: 0,
            intermediate: false,
            prefill_role: false,
            prefill_only: false,
            suppress_sample: false,
        })
        .unwrap()
    }
    #[test]
    fn suppressed_sample_never_advances_output_or_requires_a_transport_row() {
        let mut accounting = GenerationAccounting::new(Boundaries {
            prefill: 17,
            page_size: 16,
            verified_kv: 16,
            lookahead: 0,
            intermediate: true,
            prefill_role: false,
            prefill_only: false,
            suppress_sample: true,
        })
        .unwrap();
        for cumulative in [0, 1, 1] {
            let delta = accounting.observe(cumulative, Some(0)).unwrap();
            assert_eq!(
                (delta.output_start, delta.output_count, delta.step_end),
                (0, 0, 17)
            );
            assert_eq!((delta.history_end, delta.kv_end), (17, 16));
        }
        assert!(accounting.observe(0, Some(0)).is_err());
    }
    #[test]
    fn prefill_handoff_and_dependency_frontier_are_distinct() {
        let mut accounting = GenerationAccounting::new(Boundaries {
            prefill: 16,
            page_size: 16,
            verified_kv: 0,
            lookahead: 2,
            intermediate: false,
            prefill_role: true,
            prefill_only: false,
            suppress_sample: false,
        })
        .unwrap();
        let handoff = accounting.observe(1, Some(1)).unwrap();
        assert_eq!((handoff.output_count, handoff.step_end), (1, 17));
        assert_eq!((handoff.history_end, handoff.kv_end), (17, 15));
        assert_eq!(accounting.observe(1, Some(1)).unwrap().output_count, 0);
    }
    #[test]
    fn sampled_tail_and_batched_callbacks() {
        let mut state = state();
        let first = state.observe(1, Some(1)).unwrap();
        assert_eq!((first.history_end, first.kv_end), (8, 7));
        let next = state.observe(4, Some(4)).unwrap();
        assert_eq!(
            (
                next.output_start,
                next.output_count,
                next.history_end,
                next.kv_end
            ),
            (1, 3, 11, 10)
        );
        assert_eq!(state.observe(4, Some(4)).unwrap().output_count, 0);
    }
    #[test]
    fn invalid_completion_does_not_advance() {
        let mut state = state();
        assert!(state.observe(3, Some(2)).is_err());
        assert_eq!(state.observe(2, Some(2)).unwrap().output_count, 2);
        assert!(state.observe(1, None).is_err());
        assert_eq!(state.observe(3, None).unwrap().output_count, 1);
    }
    #[test]
    fn overflow_does_not_advance() {
        let mut state = state();
        assert!(state.observe(usize::MAX, None).is_err());
        assert_eq!(state.observe(1, None).unwrap().output_start, 0);
    }
}
/// A decode transition, computed before tensor adaptation or publication. The
/// final sample is history-only; only its predecessor and earlier samples have
/// been forwarded into KV. This is a value plan, not a resource authority.
#[derive(Debug, PartialEq)]
pub struct DecodeAdvance {
    pub promoted: Vec<i128>,
    pub pending: i128,
    pub history_end: usize,
    pub kv_end: usize,
    pub committed_rows: usize,
}
impl DecodeAdvance {
    pub fn prepare(
        samples: &[i128],
        previous: Option<i128>,
        tensor_rows: &[usize],
        history_end: usize,
        kv_end: usize,
        history_cursor: usize,
        lookahead: usize,
    ) -> io::Result<Option<Self>> {
        let Some(&pending) = samples.last() else {
            return Ok(None);
        };
        if tensor_rows.iter().any(|&rows| rows != samples.len()) {
            return Err(invalid(
                "decode history tensor rows differ from observed token rows",
            ));
        }
        let mut promoted = Vec::with_capacity(samples.len());
        promoted.extend(previous);
        promoted.extend_from_slice(&samples[..samples.len() - 1]);
        let next_history = history_end
            .checked_add(samples.len())
            .ok_or_else(|| invalid("decode history length overflow"))?;
        let next_kv = kv_end
            .checked_add(promoted.len())
            .ok_or_else(|| invalid("decode KV length overflow"))?;
        Ok(Some(Self {
            promoted,
            pending,
            history_end: next_history,
            kv_end: next_kv,
            committed_rows: if lookahead > 0 {
                history_cursor.saturating_sub(kv_end)
            } else {
                0
            },
        }))
    }
}

#[cfg(test)]
mod decode_tests {
    use super::DecodeAdvance;
    #[test]
    fn promotion_keeps_the_last_sample_out_of_kv() {
        for count in [1, 2, 8] {
            for previous in [None, Some(-7)] {
                for lookahead in [0, 1, 4] {
                    let samples = (0..count)
                        .map(|v| i128::MIN + v as i128)
                        .collect::<Vec<_>>();
                    let plan = DecodeAdvance::prepare(
                        &samples,
                        previous,
                        &[count, count],
                        13,
                        12,
                        14,
                        lookahead,
                    )
                    .unwrap()
                    .unwrap();
                    assert_eq!(plan.pending, *samples.last().unwrap());
                    let expected = previous
                        .into_iter()
                        .chain(samples[..count - 1].iter().copied())
                        .collect::<Vec<_>>();
                    assert_eq!(plan.promoted, expected);
                    assert_eq!(plan.history_end, 13 + count);
                    assert_eq!(
                        plan.kv_end,
                        12 + count - 1 + usize::from(previous.is_some())
                    );
                    assert_eq!(plan.committed_rows, if lookahead > 0 { 2 } else { 0 });
                }
            }
        }
    }
    #[test]
    fn empty_schema_and_overflow_validation() {
        assert!(DecodeAdvance::prepare(&[], Some(1), &[3], 0, 0, 0, 0)
            .unwrap()
            .is_none());
        assert!(DecodeAdvance::prepare(&[1], None, &[2], 0, 0, 0, 0).is_err());
        assert!(DecodeAdvance::prepare(&[1], None, &[], usize::MAX, 0, 0, 0).is_err());
        assert!(DecodeAdvance::prepare(&[1], Some(0), &[], 0, usize::MAX, 0, 0).is_err());
    }
}
