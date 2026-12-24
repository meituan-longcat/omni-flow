//! One accepted output interval in the original held Execution. Token facts
//! already live in its canonical model IDs; no duplicate token ledger is kept.
use serde::{Deserialize, Serialize};
use std::{
    io,
    sync::{Arc, Mutex},
};

pub const KEY: &str = "omni_flow_sampling_history";
pub const CONTROL: &str = "generation_sampling";
pub const MAX_TOKENS: usize = crate::hyperparams::MAX_SAMPLING_HISTORY_TOKENS;
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Boundary {
    Start { scope: String },
    Continue { scope: String },
    Resume { scope: String },
    Restore { scope: String, range: Range },
    RestorePrefix { scope: String, start: usize },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Range {
    pub start: usize,
    pub end: usize,
}
impl Boundary {
    pub fn restored_range(&self, input_len: usize) -> io::Result<Option<Range>> {
        if matches!(self, Self::Resume { .. }) {
            return Err(invalid("sampling resume requires leased history resolution"));
        }
        match self {
            Self::Restore { scope, range } => {
                if scope.is_empty()
                    || scope.len() > 512
                    || range.end != input_len
                    || range
                        .end
                        .checked_sub(range.start)
                        .is_none_or(|size| size > MAX_TOKENS)
                {
                    return Err(invalid(
                        "restored sampling range must end at canonical input boundary",
                    ));
                }
                Ok(Some(*range))
            }
            Self::RestorePrefix { scope, start } => {
                if scope.is_empty()
                    || scope.len() > 512
                    || *start > input_len
                    || input_len
                        .checked_sub(*start)
                        .is_none_or(|size| size > MAX_TOKENS)
                {
                    return Err(invalid(
                        "restored sampling prefix start exceeds canonical input boundary",
                    ));
                }
                Ok(Some(Range {
                    start: *start,
                    end: input_len,
                }))
            }
            _ => Ok(None),
        }
    }
    pub fn verified_resume(
        &self,
        metadata: &serde_json::Map<String, serde_json::Value>,
    ) -> io::Result<Boundary> {
        let Self::Restore { scope, range } = self else {
            return Err(invalid("resume export requires an accepted restore boundary"));
        };
        self.restored_range(range.end)?;
        let generation = metadata
            .get("generation")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| invalid("frozen generation metadata absent"))?;
        let resume = Boundary::Resume {
            scope: scope.clone(),
        };
        let restored = resolve_boundary(Some(resume.clone()), generation, range.end, None)?;
        if restored.as_ref() != Some(self) {
            return Err(invalid(
                "frozen sampling checkpoint differs from accepted generation",
            ));
        }
        Ok(resume)
    }
    pub fn requires_retained(&self) -> bool {
        !matches!(self, Self::Restore { .. } | Self::RestorePrefix { .. })
    }
}
pub fn resolve_boundary(
    declared: Option<Boundary>,
    generation: &serde_json::Map<String, serde_json::Value>,
    input_len: usize,
    new_scope: Option<&str>,
) -> io::Result<Option<Boundary>> {
    let boundary = match declared {
        Some(Boundary::Resume { scope }) => {
            let saved = generation
                .get("sampling_history")
                .ok_or_else(|| invalid("sampling resume checkpoint absent from leased history"))?;
            let boundary: Boundary =
                serde_json::from_value(saved.clone()).map_err(io::Error::other)?;
            if !matches!(&boundary, Boundary::Restore { scope: previous, .. } if *previous == scope)
            {
                return Err(invalid("sampling resume checkpoint scope or kind changed"));
            }
            boundary.restored_range(input_len)?;
            Some(boundary)
        }
        Some(Boundary::RestorePrefix { scope, start }) => {
            let resolved = Boundary::Restore {
                scope,
                range: Range {
                    start,
                    end: input_len,
                },
            };
            resolved.restored_range(input_len)?;
            Some(resolved)
        }
        Some(boundary) => {
            boundary.restored_range(input_len)?;
            Some(boundary)
        }
        None => new_scope.map(|scope| Boundary::Restore {
            scope: scope.into(),
            range: Range {
                start: input_len,
                end: input_len,
            },
        }),
    };
    if let Some(boundary) = &boundary {
        boundary.restored_range(input_len)?;
    }
    Ok(boundary)
}
#[derive(Default)]
pub struct Slot {
    current: Option<Shared>,
}
pub struct Accepted {
    scope: String,
    range: Range,
}
pub type Shared = Arc<Mutex<Accepted>>;
impl Slot {
    /// Continuity permits only the original accepted outputs, including its
    /// unforwarded last sample. An ordinary append may replace that sample;
    /// that legal input edit must explicitly begin a new generation instead.
    pub fn validate_input(
        &self,
        boundary: Option<&Boundary>,
        input: &[i128],
        previous: &[i128],
    ) -> io::Result<()> {
        let Some(Boundary::Continue { scope }) = boundary else {
            return Ok(());
        };
        let state = self
            .current
            .as_ref()
            .ok_or_else(|| invalid("sampling continuation has no held execution generation"))?
            .lock()
            .unwrap();
        let range = state.range;
        if state.scope != *scope
            || input.len() < range.start
            || input.len() > range.end
            || input.get(range.start..) != previous.get(range.start..input.len())
        {
            return Err(invalid(
                "sampling continuation changed accepted model input",
            ));
        }
        Ok(())
    }
    /// Absent declaration is an ordinary generation: no continuity state or
    /// per-frame tracking. Continue requires this same resident Execution.
    pub fn begin(
        &mut self,
        boundary: Option<Boundary>,
        prefill: usize,
    ) -> io::Result<(Option<Shared>, Option<Range>)> {
        let Some(boundary) = boundary else {
            self.current = None;
            return Ok((None, None));
        };
        let scope = match &boundary {
            Boundary::Start { scope }
            | Boundary::Continue { scope }
            | Boundary::Restore { scope, .. }
            | Boundary::RestorePrefix { scope, .. } => scope,
            Boundary::Resume { .. } => {
                return Err(invalid("sampling resume was not resolved from leased history"))
            }
        };
        if scope.is_empty() || scope.len() > 512 {
            return Err(invalid(
                "generation sampling scope must be nonempty and bounded",
            ));
        }
        if matches!(boundary, Boundary::Continue { .. }) {
            let current = self
                .current
                .as_ref()
                .ok_or_else(|| invalid("sampling continuation has no held execution generation"))?
                .clone();
            let mut state = current.lock().unwrap();
            if state.scope != *scope {
                return Err(invalid("sampling continuation generation changed"));
            }
            // Canonical history cursor, never KV: the final sample need not
            // yet have a KV row. New prompt rows cannot enter a generated span.
            if prefill < state.range.start || prefill > state.range.end {
                return Err(invalid(
                    "sampling continuation input is outside accepted generated interval",
                ));
            }
            state.range.end = prefill;
            let range = state.range;
            drop(state);
            Ok((Some(current), Some(range)))
        } else {
            let range = boundary.restored_range(prefill)?.unwrap_or(Range {
                start: prefill,
                end: prefill,
            });
            if matches!(boundary, Boundary::Restore { .. } | Boundary::RestorePrefix { .. })
                && self.current.is_some()
            {
                return Err(invalid("sampling restore requires a fresh execution generation"));
            }
            let current = Arc::new(Mutex::new(Accepted {
                scope: scope.clone(),
                range,
            }));
            self.current = Some(current.clone());
            Ok((Some(current), Some(range)))
        }
    }
}
impl Accepted {
    pub fn restore_boundary(&self, canonical_end: usize) -> io::Result<Boundary> {
        if self.range.end != canonical_end {
            return Err(invalid(
                "sampling checkpoint differs from canonical history boundary",
            ));
        }
        let boundary = Boundary::Restore {
            scope: self.scope.clone(),
            range: self.range,
        };
        boundary.restored_range(canonical_end)?;
        Ok(boundary)
    }
    /// Validate before Emission.observe under the same caller transaction.
    /// Only a contiguous new delta can advance the accepted interval.
    pub fn validate(&self, ids: &[i64], start: usize, end: usize, vocab: u32) -> io::Result<()> {
        if start != self.range.end
            || start.checked_add(ids.len()) != Some(end)
            || ids
                .iter()
                .any(|id| u32::try_from(*id).ok().is_none_or(|id| id >= vocab))
            || end
                .checked_sub(self.range.start)
                .is_none_or(|n| n > MAX_TOKENS)
        {
            return Err(invalid(
                "accepted sampling range boundary, vocabulary or capacity",
            ));
        }
        Ok(())
    }
    /// Infallible after validate while retaining the same guard.
    pub fn commit(&mut self, end: usize) {
        self.range.end = end;
    }
}
pub fn publication_checkpoint(
    metadata: &mut serde_json::Map<String, serde_json::Value>,
    accepted: Option<&Accepted>,
    canonical_end: usize,
) -> io::Result<()> {
    let boundary = accepted
        .map(|state| state.restore_boundary(canonical_end))
        .transpose()?;
    let Some(generation) = metadata.get_mut("generation") else {
        if let Some(boundary) = boundary {
            metadata.insert(
                "generation".into(),
                serde_json::json!({"sampling_history": boundary}),
            );
        }
        return Ok(());
    };
    let generation = generation
        .as_object_mut()
        .ok_or_else(|| invalid("generation publication metadata must be an object"))?;
    if let Some(boundary) = boundary {
        generation.insert(
            "sampling_history".into(),
            serde_json::to_value(boundary).map_err(io::Error::other)?,
        );
    } else {
        generation.remove("sampling_history");
    }
    Ok(())
}
/// A declared boundary must never disappear through a non-sampling/deferred
/// branch. Call before that branch discards scheduler options.
pub fn require_sampling(declared: bool, sampling: bool) -> io::Result<()> {
    if declared && !sampling {
        return Err(invalid(
            "sampling continuity requires a sampling generation",
        ));
    }
    Ok(())
}
/// Only the owner-derived interval may set the reserved transport key.
pub fn inject(
    options: &mut serde_json::Map<String, serde_json::Value>,
    range: Option<Range>,
    input: &[i32],
    vocab: u32,
) -> io::Result<()> {
    if options
        .get("custom_params")
        .and_then(serde_json::Value::as_object)
        .is_some_and(|params| params.contains_key(KEY))
    {
        return Err(invalid(
            "sampling history transport key is reserved for accepted generation outputs",
        ));
    }
    let Some(range) = range else { return Ok(()) };
    let ids = input
        .get(range.start..range.end)
        .ok_or_else(|| invalid("sampling range exceeds canonical model input"))?;
    if ids.len() > MAX_TOKENS
        || ids
            .iter()
            .any(|id| u32::try_from(*id).ok().is_none_or(|id| id >= vocab))
    {
        return Err(invalid("sampling range vocabulary or capacity"));
    }
    let params = options
        .entry("custom_params")
        .or_insert_with(|| serde_json::json!({}));
    if params.is_null() {
        *params = serde_json::json!({});
    }
    params
        .as_object_mut()
        .ok_or_else(|| invalid("sampling custom_params must be an object"))?
        .insert(KEY.into(), serde_json::json!(range));
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn accept(state: &Shared, ids: &[i64], start: usize) {
        let mut state = state.lock().unwrap();
        state.validate(ids, start, start + ids.len(), 32).unwrap();
        state.commit(start + ids.len());
    }
    fn boundary(kind: &str, scope: &str) -> Option<Boundary> {
        Some(serde_json::from_value(serde_json::json!({"kind":kind,"scope":scope})).unwrap())
    }
    #[test]
    fn restore_prefix_resolves_against_actual_prefill_length() {
        let declared = Boundary::RestorePrefix {
            scope: "entry-chunk".into(),
            start: 10,
        };
        assert!(!declared.requires_retained());
        let resolved = resolve_boundary(Some(declared.clone()), &Default::default(), 42, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            resolved,
            Boundary::Restore {
                scope: "entry-chunk".into(),
                range: Range { start: 10, end: 42 }
            }
        );
        assert!(resolve_boundary(Some(declared), &Default::default(), 9, None).is_err());
        let mut slot = Slot::default();
        let (state, range) = slot
            .begin(
                Some(Boundary::RestorePrefix {
                    scope: "entry-chunk".into(),
                    start: 10,
                }),
                42,
            )
            .unwrap();
        assert_eq!(range, Some(Range { start: 10, end: 42 }));
        let mut options = serde_json::Map::new();
        let mut input_ids = vec![1i32; 42];
        input_ids[10] = 7;
        inject(&mut options, range, &input_ids, 32).unwrap();
        assert_eq!(
            options["custom_params"][KEY],
            serde_json::json!({"start": 10, "end": 42})
        );
        accept(state.as_ref().unwrap(), &[9], 42);
        assert!(slot
            .begin(
                Some(Boundary::RestorePrefix {
                    scope: "entry-chunk".into(),
                    start: 10,
                }),
                43
            )
            .is_err());
    }
    #[test]
    fn resume_uses_only_explicit_scope_and_complete_leased_input() {
        let generation = serde_json::json!({"sampling_history":{"kind":"restore","scope":"g",
            "range":{"start":2,"end":5}}})
        .as_object()
        .unwrap()
        .clone();
        assert!(resolve_boundary(None, &generation, 5, None).unwrap().is_none());
        let resume = || Some(Boundary::Resume { scope: "g".into() });
        let restored = resolve_boundary(resume(), &generation, 5, None).unwrap().unwrap();
        assert_eq!(restored.restored_range(5).unwrap(), Some(Range { start: 2, end: 5 }));
        for input_len in [4, 6] {
            assert!(resolve_boundary(resume(), &generation, input_len, None).is_err());
        }
        assert!(resolve_boundary(resume(), &Default::default(), 5, None).is_err());
        assert!(resolve_boundary(Some(Boundary::Resume { scope: "other".into() }), &generation, 5, None).is_err());
        assert!(Slot::default().begin(resume(), 5).is_err());
    }
    #[test]
    fn held_two_segments_and_history_not_kv_cursor() {
        let mut slot = Slot::default();
        let (first, range) = slot.begin(boundary("start", "g"), 100).unwrap();
        assert_eq!(
            range,
            Some(Range {
                start: 100,
                end: 100
            })
        );
        accept(first.as_ref().unwrap(), &[7, 11, 7], 100);
        // KV=102 while history=103: all three accepted outputs remain seed.
        let (next, range) = slot.begin(boundary("continue", "g"), 103).unwrap();
        assert!(Arc::ptr_eq(first.as_ref().unwrap(), next.as_ref().unwrap()));
        assert_eq!(
            range,
            Some(Range {
                start: 100,
                end: 103
            })
        );
        accept(next.as_ref().unwrap(), &[2], 103);
        assert_eq!(
            slot.begin(boundary("continue", "g"), 102).unwrap().1,
            Some(Range {
                start: 100,
                end: 102
            })
        );
        accept(next.as_ref().unwrap(), &[9], 102);
        assert_eq!(
            slot.begin(boundary("continue", "g"), 103).unwrap().1,
            Some(Range {
                start: 100,
                end: 103
            })
        );
    }
    #[test]
    fn new_prompt_gap_and_scope_change_fail_without_mutation() {
        let mut slot = Slot::default();
        let (state, _) = slot.begin(boundary("start", "g"), 10).unwrap();
        accept(state.as_ref().unwrap(), &[7], 10);
        for (scope, end) in [("g", 12), ("g", 9), ("other", 11)] {
            assert!(slot.begin(boundary("continue", scope), end).is_err());
        }
        assert_eq!(
            slot.begin(boundary("continue", "g"), 11).unwrap().1,
            Some(Range { start: 10, end: 11 })
        );
    }
    #[test]
    fn new_generation_arc_isolates_late_old_output() {
        let mut slot = Slot::default();
        let (old, _) = slot.begin(boundary("start", "old"), 10).unwrap();
        accept(old.as_ref().unwrap(), &[7], 10);
        let (new, _) = slot.begin(boundary("start", "new"), 11).unwrap();
        assert!(!Arc::ptr_eq(old.as_ref().unwrap(), new.as_ref().unwrap()));
        accept(old.as_ref().unwrap(), &[8], 11);
        assert_eq!(
            slot.begin(boundary("continue", "new"), 11).unwrap().1,
            Some(Range { start: 11, end: 11 })
        );
    }
    #[test]
    fn reset_cancel_and_ordinary_generation_do_not_inherit() {
        let mut slot = Slot::default();
        assert!(slot.begin(boundary("continue", "g"), 0).is_err());
        let (old, _) = slot.begin(boundary("start", "g"), 10).unwrap();
        accept(old.as_ref().unwrap(), &[7], 10);
        let (state, range) = slot.begin(None, 11).unwrap();
        assert!(state.is_none() && range.is_none());
        assert!(slot.begin(boundary("continue", "g"), 11).is_err());
        assert!(Slot::default()
            .begin(boundary("continue", "g"), 11)
            .is_err());
    }
    #[test]
    fn invalid_and_replayed_deltas_do_not_advance() {
        let mut slot = Slot::default();
        let (state, _) = slot.begin(boundary("start", "g"), 10).unwrap();
        accept(state.as_ref().unwrap(), &[7, 7], 10);
        {
            let state = state.as_ref().unwrap().lock().unwrap();
            for (ids, start, end) in [
                (vec![7, 7], 10, 12),
                (vec![32], 12, 13),
                (vec![-1], 12, 13),
                (vec![1], 12, 14),
            ] {
                assert!(state.validate(&ids, start, end, 32).is_err());
            }
        }
        assert_eq!(
            slot.begin(boundary("continue", "g"), 12).unwrap().1,
            Some(Range { start: 10, end: 12 })
        );
    }
    #[test]
    fn canonical_input_cannot_replace_pending_sample_or_append_prompt() {
        let mut slot = Slot::default();
        let (state, _) = slot.begin(boundary("start", "g"), 2).unwrap();
        accept(state.as_ref().unwrap(), &[7, 7], 2);
        let previous = [900, -1, 7, 7];
        let continued = boundary("continue", "g");
        slot.validate_input(continued.as_ref(), &previous, &previous)
            .unwrap();
        slot.validate_input(continued.as_ref(), &previous[..3], &previous)
            .unwrap();
        assert!(slot
            .validate_input(continued.as_ref(), &[900, -1, 7, 8], &previous)
            .is_err());
        assert!(slot
            .validate_input(continued.as_ref(), &[900, -1, 7, 7, 9], &previous)
            .is_err());
        slot.validate_input(
            boundary("start", "new").as_ref(),
            &[900, -1, 7, 8],
            &previous,
        )
        .unwrap();
    }
    #[test]
    fn explicit_boundary_rejects_deferred_and_non_sampling_modes() {
        for kind in ["start", "continue"] {
            let declaration = boundary(kind, "g");
            assert!(require_sampling(declaration.is_some(), false).is_err());
            require_sampling(declaration.is_some(), true).unwrap();
        }
        require_sampling(false, false).unwrap();
    }
    #[test]
    fn real_emission_and_bookkeeping_keep_range_without_recounting_budget() {
        use crate::{
            bookkeeping::Bookkeeping,
            emission::{Emission, Policy},
        };
        let mut owner = Slot::default();
        let mut book = Bookkeeping::default();
        book.model_ids = vec![20, 21];
        book.expected_history = 2;
        book.expected_kv = 2;
        for (round, outputs) in [vec![7, 11, 7], vec![2, 7]].into_iter().enumerate() {
            let prefill = book.model_ids.len();
            let declaration = boundary(if round == 0 { "start" } else { "continue" }, "g");
            owner
                .validate_input(declaration.as_ref(), &book.model_ids, &book.model_ids)
                .unwrap();
            let (sampling, range) = owner.begin(declaration, prefill).unwrap();
            if round == 1 {
                assert_eq!(range, Some(Range { start: 2, end: 5 }));
                assert_eq!(&book.model_ids[2..5], &[7, 11, 7]);
            }
            let mut emission = Emission::new(Policy {
                prefill,
                max_new_tokens: outputs.len() as i64,
                prefill_role: false,
                intermediate: false,
                suppress_sample: false,
            });
            for token in outputs {
                let step = emission.step();
                let mut history = sampling.as_ref().unwrap().lock().unwrap();
                history.validate(&[token], step, step + 1, 32).unwrap();
                let change = book
                    .prepare_decode(vec![1000 + token as i128], &[], 0)
                    .unwrap()
                    .unwrap();
                book.commit_model_decode(change, &[token as i128]).unwrap();
                emission
                    .observe(vec![token], step + 1, None, false, false)
                    .unwrap();
                history.commit(emission.step());
            }
            assert_eq!(emission.ids().len(), if round == 0 { 3 } else { 2 });
        }
        assert_eq!(book.model_ids, [20, 21, 7, 11, 7, 2, 7]);
        assert_eq!(book.expected_history, 7);
        assert_eq!(book.expected_kv, 6);
    }
    #[test]
    fn wire_range_excludes_prompt_and_is_owner_only() {
        let ids = [-1, 999, 7, 7, 11];
        let mut options = serde_json::Map::new();
        inject(&mut options, Some(Range { start: 2, end: 5 }), &ids, 32).unwrap();
        assert_eq!(
            options["custom_params"][KEY],
            serde_json::json!({"start":2,"end":5})
        );
        assert!(inject(&mut options, None, &ids, 32).is_err());
        for range in [
            Range { start: 0, end: 5 },
            Range { start: 2, end: 6 },
            Range { start: 4, end: 3 },
        ] {
            assert!(inject(&mut serde_json::Map::new(), Some(range), &ids, 32).is_err());
        }
    }
}
