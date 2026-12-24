//! Logical publication boundaries. These are snapshots of the compute owner,
//! never resource grants or completion receipts. MM remains the sole lifetime
//! authority; callers commit cursors only after native publication submission.
use omni_flow_data_flow_v2::global_param::sequence::content;
use std::io;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn input_error(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
fn add(a: usize, b: usize) -> io::Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| invalid("publication length overflow"))
}

pub fn expected_kv_end(
    kv: usize,
    page_size: usize,
    lookahead: usize,
    dependency_rows: usize,
    whole_pages_only: bool,
    verified: usize,
) -> io::Result<usize> {
    if page_size == 0 {
        return Err(invalid("publication requires a nonzero page size"));
    }
    let kv = if lookahead != 0 {
        kv.min(dependency_rows.saturating_sub(lookahead))
    } else {
        kv
    };
    Ok(if whole_pages_only {
        verified.max(kv / page_size * page_size)
    } else {
        kv
    })
}

#[derive(Clone, Debug)]
pub struct PublicationPlan {
    pub page_size: usize,
    pub lookahead: usize,
    pub dependency_rows: usize,
    pub whole_pages_only: bool,
    pub history_enabled: bool,
    pub kv_enabled: bool,
    pub prefill_len: usize,
    pub verified_kv: usize,
    pub expected_history: usize,
    pub expected_kv: usize,
    pub submitted_history: usize,
    pub submitted_kv: usize,
}

#[derive(Debug, PartialEq)]
pub struct Residual {
    pub prepared_rows: usize,
    pub rows: usize,
    pub kv_rows: usize,
    pub prefix_rows: usize,
    pub history_rows: usize,
    pub regular_history_rows: usize,
}

/// Pure projection of the original submitted cursors, computed before IO.
/// Applying this after a successful submission does not confirm publication.
#[derive(Debug, PartialEq)]
pub struct ResidualTransition {
    pub batch_end: usize,
    pub submitted_kv: usize,
    pub submitted_history: usize,
    pub next_slot: usize,
    pub consumed_hashes: usize,
    pub consumed_pages: usize,
    pub prefix_rows: usize,
}

#[derive(Debug, PartialEq)]
pub struct PageBatch {
    pub page_ids: Vec<u64>,
    pub slots: Vec<u32>,
    pub last_page_id: Option<u64>,
}

pub struct PrivateTail<'a> {
    pub terminal_submitted: bool,
    pub pending_pages: usize,
    pub prefix_rows: usize,
    pub hash_rows: usize,
    pub tensor_rows: &'a [usize],
}

impl PublicationPlan {
    /// Whole-page prefix selected for a nonterminal submission. This is only
    /// geometry; the caller must still select original producer proofs and
    /// join every accepted MM receipt before final confirmation.
    pub fn complete_kv_rows(&self, available: usize, stride_pages: Option<usize>) -> io::Result<usize> {
        self.validate()?;
        if stride_pages == Some(0) {
            return Err(invalid("publication stride must be nonzero"));
        }
        // A frozen-prefix flush may intentionally end before the remaining
        // prepared pages. Never include its unproved private suffix merely
        // because hashes and page identities already exist in bookkeeping.
        // History-only publication keeps its independent row geometry.
        let available = if self.kv_enabled {
            let limit = self.expected_lengths()?.1.checked_sub(self.submitted_kv)
                .ok_or_else(|| invalid("KV publication end precedes submitted cursor"))?;
            available.min(limit)
        } else {
            available
        };
        let rows = (add(self.submitted_kv, available)? / self.page_size * self.page_size)
            .saturating_sub(self.submitted_kv);
        Ok(match stride_pages {
            Some(stride) => rows / self.page_size / stride * stride * self.page_size,
            None => rows,
        })
    }

    fn validate(&self) -> io::Result<()> {
        if self.page_size == 0 {
            return Err(invalid("publication requires a nonzero page size"));
        }
        Ok(())
    }

    pub fn expected_lengths(&self) -> io::Result<(usize, usize)> {
        let kv = expected_kv_end(
            self.expected_kv,
            self.page_size,
            self.lookahead,
            self.dependency_rows,
            self.whole_pages_only,
            self.verified_kv,
        )?;
        Ok((self.expected_history, kv))
    }

    /// Actual KV submission frontier. The completion contract can include a
    /// verified partial cache hit; whole-page publication must not create a
    /// child fence for that prefix when no replacement page will be submitted.
    pub fn submission_kv_end(&self) -> io::Result<usize> {
        let end = self.expected_lengths()?.1;
        if self.whole_pages_only {
            let available = end.checked_sub(self.submitted_kv)
                .ok_or_else(|| invalid("KV publication end precedes submitted cursor"))?;
            add(self.submitted_kv, self.complete_kv_rows(available, None)?)
        } else {
            Ok(end)
        }
    }

    pub fn check_submitted(&self) -> io::Result<()> {
        let (history, kv) = self.expected_lengths()?;
        // A matched partial page is already verified by the original MM read
        // owner. Its COW write cursor stays at the preceding full-page boundary
        // until a replacement page is published; do not erase either frontier.
        for (enabled, name, submitted, expected) in [
            (
                self.history_enabled,
                "history",
                self.submitted_history,
                history,
            ),
            (self.kv_enabled, "KV", self.submitted_kv.max(self.verified_kv), kv),
        ] {
            if enabled && submitted != expected {
                return Err(invalid(format!(
                    "{name} submitted length mismatch: submitted={submitted} expected={expected}"
                )));
            }
        }
        Ok(())
    }

    /// Call only after every original publication receipt has been joined.
    /// An absent receipt length may represent a fully matched prefix; it is
    /// never permission to infer the expected end from the submitted cursor.
    pub fn check_confirmed(&self, history: Option<usize>, kv: Option<usize>) -> io::Result<()> {
        self.check_submitted()?;
        for (enabled, name, confirmed, submitted) in [
            (
                self.history_enabled,
                "history",
                self.prefill_len.max(history.unwrap_or(0)),
                self.submitted_history,
            ),
            (
                self.kv_enabled,
                "KV",
                self.verified_kv.max(kv.unwrap_or(0)),
                self.submitted_kv.max(self.verified_kv),
            ),
        ] {
            if enabled && confirmed != submitted {
                return Err(invalid(format!("{name} publication length mismatch: confirmed={confirmed} expected={submitted}")));
            }
        }
        Ok(())
    }

    /// None means a nonterminal checkpoint has no complete KV page. Terminal
    /// metadata-only publications still return Some and must seal the writer.
    pub fn residual(
        &self,
        pending_pages: usize,
        hashes: usize,
        prefix: usize,
        available_history: usize,
        finalized: bool,
    ) -> io::Result<Option<Residual>> {
        self.validate()?;
        let prepared = pending_pages
            .checked_mul(self.page_size)
            .ok_or_else(|| invalid("prepared publication length overflow"))?;
        let mut rows = add(prepared, hashes)?;
        let mut kv_rows = rows;
        if self.lookahead != 0 {
            kv_rows = kv_rows.min(
                self.dependency_rows
                    .saturating_sub(self.lookahead)
                    .saturating_sub(self.submitted_kv),
            );
        }
        // A held writer may flush only its frozen prefix before sealing the
        // parent. Buffered pages beyond that boundary still belong to the parent.
        if self.whole_pages_only {
            kv_rows = kv_rows.min(self.expected_kv.saturating_sub(self.submitted_kv));
        }
        if !finalized || self.whole_pages_only {
            kv_rows = (add(self.submitted_kv, kv_rows)? / self.page_size * self.page_size)
                .saturating_sub(self.submitted_kv);
        }
        if !finalized {
            if kv_rows == 0 {
                return Ok(None);
            }
            rows = kv_rows;
        }
        let prefix_rows = rows.min(prefix);
        let regular_history_rows = rows - prefix_rows;
        let mut history_rows = regular_history_rows;
        if !finalized && self.lookahead != 0 && self.history_enabled {
            let needed = add(add(self.submitted_kv, kv_rows)?, self.lookahead)?
                .saturating_sub(self.submitted_history);
            history_rows = history_rows.max(needed.min(available_history));
        }
        Ok(Some(Residual {
            prepared_rows: prepared,
            rows,
            kv_rows,
            prefix_rows,
            history_rows,
            regular_history_rows,
        }))
    }

    /// Build a single content chain using the Data Flow identity contract,
    /// rather than crossing Python/native once per page. Slot assignment is
    /// borrowed from the original lease; deriving IDs grants no write rights.
    pub fn pages(
        &self,
        residual: &Residual,
        pending: &[u64],
        hashes: &[i128],
        dependencies: &[i128],
        previous: Option<u64>,
        slots: &[u32],
        next_slot: usize,
    ) -> io::Result<PageBatch> {
        self.validate()?;
        if !self.kv_enabled || residual.kv_rows == 0 {
            return Ok(PageBatch {
                page_ids: vec![],
                slots: vec![],
                last_page_id: previous,
            });
        }
        let count =
            residual.kv_rows / self.page_size + usize::from(residual.kv_rows % self.page_size != 0);
        let slot_end = add(next_slot, count)?;
        let selected = slots
            .get(next_slot..slot_end)
            .ok_or_else(|| invalid("KV slot overrun during residual publication"))?;
        let mut ids = pending[..pending.len().min(count)].to_vec();
        let suffix_rows = residual.kv_rows.saturating_sub(residual.prepared_rows);
        let suffix = hashes
            .get(..suffix_rows)
            .ok_or_else(|| invalid("KV publication lacks residual hash rows"))?;
        ids.extend(
            content::derive_page_ids(suffix, self.page_size, ids.last().copied().or(previous))
                .map_err(|e| invalid(e.to_string()))?,
        );
        if self.lookahead != 0 && !ids.is_empty() {
            let end = add(self.submitted_kv, residual.kv_rows)?;
            if add(end, self.lookahead)? > dependencies.len() {
                return Err(input_error(
                    "KV publication is missing its declared lookahead input",
                ));
            }
            let all = content::derive_lookahead_page_ids(
                dependencies,
                self.page_size,
                None,
                self.lookahead,
                end,
            )
            .map_err(|e| input_error(e.to_string()))?;
            ids = all
                .get(self.submitted_kv / self.page_size..)
                .ok_or_else(|| invalid("lookahead publication exceeds content chain"))?
                .to_vec();
        }
        if ids.len() != selected.len() {
            if self.lookahead != 0 {
                return Err(input_error(
                    "lookahead content pages differ from the original slot range",
                ));
            }
            return Err(invalid("content pages differ from the original slot range"));
        }
        Ok(PageBatch {
            last_page_id: ids.last().copied().or(previous),
            page_ids: ids,
            slots: selected.to_vec(),
        })
    }

    /// Validate all arithmetic before handing the batch to the native writer.
    /// The caller keeps this result private until submission succeeds; failures
    /// cannot partially advance the original compute bookkeeping.
    pub fn transition(
        &self,
        residual: &Residual,
        finalized: bool,
        page_count: usize,
        next_slot: usize,
        pending_pages: usize,
        prefix_rows: usize,
        history_rows: usize,
    ) -> io::Result<ResidualTransition> {
        self.validate()?;
        let batch_end = add(self.submitted_kv, residual.kv_rows)?;
        if finalized {
            self.check_terminal(batch_end, history_rows)?;
        }
        let consumed = if finalized {
            residual.rows
        } else {
            residual.kv_rows
        };
        Ok(ResidualTransition {
            batch_end,
            submitted_kv: if page_count != 0 {
                batch_end
            } else {
                self.submitted_kv
            },
            submitted_history: add(self.submitted_history, history_rows)?,
            next_slot: add(next_slot, page_count)?,
            consumed_hashes: consumed.saturating_sub(residual.prepared_rows),
            consumed_pages: pending_pages.min(consumed / self.page_size),
            prefix_rows: add(
                prefix_rows.saturating_sub(residual.rows),
                if finalized {
                    0
                } else {
                    history_rows.saturating_sub(residual.regular_history_rows)
                },
            )?,
        })
    }

    pub fn check_terminal(&self, kv_end: usize, history_rows: usize) -> io::Result<()> {
        let (history, kv) = self.expected_lengths()?;
        if self.kv_enabled && kv_end != kv {
            return Err(invalid(format!(
                "KV final publication incomplete: end={kv_end} expected={kv}"
            )));
        }
        if self.history_enabled {
            let end = add(self.submitted_history, history_rows)?;
            if end != history {
                return Err(invalid(format!(
                    "history final publication incomplete: end={end} expected={history}"
                )));
            }
        }
        Ok(())
    }

    /// Eligibility only. The original session owner must still check the
    /// confirmed head and acquire a fresh producer for the private allocation.
    pub fn can_retain(&self, target: i128, tail: PrivateTail<'_>) -> bool {
        let Ok(target) = usize::try_from(target) else {
            return false;
        };
        self.history_enabled
            && self.kv_enabled
            && self.lookahead == 0
            && !tail.terminal_submitted
            && tail.pending_pages == 0
            && self.page_size != 0
            && self.submitted_kv % self.page_size == 0
            && target >= self.submitted_kv
            && target - self.submitted_kv < self.page_size
            && self.submitted_kv <= self.submitted_history
            && self.submitted_history <= target
            && tail.prefix_rows == self.submitted_history - self.submitted_kv
            && (target == self.submitted_history || !tail.tensor_rows.is_empty())
            && tail
                .tensor_rows
                .iter()
                .all(|rows| *rows >= target - self.submitted_history)
            && target <= self.expected_kv
            && target <= self.expected_history
            && target - self.submitted_kv <= tail.hash_rows
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> PublicationPlan {
        PublicationPlan {
            page_size: 16,
            lookahead: 0,
            dependency_rows: 0,
            whole_pages_only: false,
            history_enabled: true,
            kv_enabled: true,
            prefill_len: 16,
            verified_kv: 16,
            expected_history: 19,
            expected_kv: 18,
            submitted_history: 16,
            submitted_kv: 16,
        }
    }
    #[test]
    fn frozen_prefix_flush_does_not_select_unproved_private_suffix() {
        for history_enabled in [false, true] {
            let p = PublicationPlan {
                page_size: 128, lookahead: 0, dependency_rows: 5169,
                whole_pages_only: true, history_enabled, kv_enabled: true,
                prefill_len: 5169, verified_kv: 4224, expected_history: 5169,
                expected_kv: 4608, submitted_history: 4224, submitted_kv: 4224,
            };
            // Seven full pages and a tail exist, but only three frozen pages
            // have receipts. The retained parent will complete the rest later.
            let mut residual = p.residual(7, 49, 945, 0, true).unwrap().unwrap();
            residual.kv_rows = p.complete_kv_rows(residual.kv_rows, None).unwrap();
            residual.rows = residual.kv_rows;
            residual.prefix_rows = residual.rows;
            residual.regular_history_rows = 0;
            assert_eq!(residual.kv_rows, 384);
            let ids = [1, 2, 3, 4, 5, 6, 7];
            let slots = [11, 12, 13, 14, 15, 16, 17];
            let batch = p.pages(&residual, &ids, &[], &[], None, &slots, 0).unwrap();
            assert_eq!(batch.page_ids, [1, 2, 3]);
            assert_eq!(batch.slots, [11, 12, 13]);
            assert_eq!((p.submitted_kv, p.expected_kv), (4224, 4608));
        }
    }
    #[test]
    fn whole_page_prefix_keeps_stride_lookahead_and_history_only_geometry() {
        let mut p = plan();
        p.whole_pages_only = true;
        p.lookahead = 2;
        p.dependency_rows = 80;
        p.expected_kv = 90;
        assert_eq!(p.complete_kv_rows(100, Some(1)).unwrap(), 48);
        assert_eq!(p.complete_kv_rows(100, Some(2)).unwrap(), 32);
        assert_eq!(p.complete_kv_rows(100, Some(4)).unwrap(), 0);
        assert_eq!(p.complete_kv_rows(15, Some(1)).unwrap(), 0);
        assert!(p.complete_kv_rows(100, Some(0)).is_err());
        p.kv_enabled = false;
        p.expected_kv = 16;
        assert_eq!(p.complete_kv_rows(32, Some(1)).unwrap(), 32);
        assert!(p.complete_kv_rows(usize::MAX, Some(1)).is_err());
        p.kv_enabled = true;
        p.whole_pages_only = false;
        p.verified_kv = 0;
        p.expected_kv = 15;
        assert!(p.complete_kv_rows(32, Some(1)).is_err());
    }
    #[test]
    fn unbatched_flush_preserves_partial_page_continuation() {
        let mut p = plan();
        p.submitted_kv = 18;
        p.verified_kv = 18;
        p.expected_kv = 40;
        p.expected_history = 64;
        p.dependency_rows = 64;
        // Completing the next page needs only fourteen new rows after an
        // already-published partial prefix. A flush has no cadence rounding.
        assert_eq!(p.complete_kv_rows(14, None).unwrap(), 14);
        assert_eq!(p.complete_kv_rows(30, None).unwrap(), 14);
        assert_eq!(p.complete_kv_rows(0, None).unwrap(), 0);
        // Retained non-flush cadence keeps its original extra quantization.
        assert_eq!(p.complete_kv_rows(14, Some(1)).unwrap(), 0);
        p.kv_enabled = false;
        assert_eq!(p.complete_kv_rows(14, None).unwrap(), 14);
    }
    #[test]
    fn completion_frontier_does_not_create_unpublished_partial_child() {
        for history_enabled in [false, true] {
            let mut p = plan();
            p.history_enabled = history_enabled;
            p.page_size = 8;
            p.lookahead = 0;
            p.whole_pages_only = true;
            p.submitted_kv = 0;
            p.verified_kv = 3;
            p.expected_kv = 4;
            assert_eq!(p.expected_lengths().unwrap().1, 3);
            assert_eq!(p.submission_kv_end().unwrap(), 0);
            p.expected_kv = 8;
            assert_eq!(p.submission_kv_end().unwrap(), 8);
            p.expected_kv = 4;
            p.whole_pages_only = false;
            assert_eq!(p.submission_kv_end().unwrap(), 4);
            p.whole_pages_only = true;
            p.submitted_kv = 3;
            assert_eq!(p.submission_kv_end().unwrap(), 3);
        }
    }
    #[test]
    fn submitted_transition_preserves_history_tail_and_lookahead() {
        let p = plan();
        let r = p.residual(0, 2, 0, 0, true).unwrap().unwrap();
        let t = p.transition(&r, true, 1, 4, 0, 0, 3).unwrap();
        assert_eq!(
            t,
            ResidualTransition {
                batch_end: 18,
                submitted_kv: 18,
                submitted_history: 19,
                next_slot: 5,
                consumed_hashes: 2,
                consumed_pages: 0,
                prefix_rows: 0
            }
        );
        assert!(p.transition(&r, true, 1, 4, 0, 0, 2).is_err());
        assert!(p.transition(&r, true, 1, usize::MAX, 0, 0, 3).is_err());
        // A failed projection never mutates the original submitted frontier.
        assert_eq!((p.submitted_history, p.submitted_kv), (16, 16));
        let mut p = plan();
        p.lookahead = 2;
        p.dependency_rows = 35;
        let r = p.residual(0, 18, 0, 18, false).unwrap().unwrap();
        let t = p.transition(&r, false, 1, 4, 0, 0, 18).unwrap();
        assert_eq!(
            (t.submitted_kv, t.submitted_history, t.prefix_rows),
            (32, 34, 2)
        );
        assert_eq!(t.consumed_hashes, 16);
    }
    #[test]
    fn submitted_transition_keeps_metadata_only_and_disabled_kv_frontiers() {
        let mut p = plan();
        p.history_enabled = false;
        p.kv_enabled = false;
        for finalized in [false, true] {
            for pending in 0..3 {
                for hashes in [0, 1, 15, 16, 17] {
                    for prefix in [0, 1, 16, 32] {
                        let Some(r) = p.residual(pending, hashes, prefix, 0, finalized).unwrap()
                        else {
                            continue;
                        };
                        let t = p
                            .transition(&r, finalized, 0, 4, pending, prefix, 0)
                            .unwrap();
                        let consumed = if finalized { r.rows } else { r.kv_rows };
                        assert_eq!(t.submitted_kv, p.submitted_kv);
                        assert_eq!(t.submitted_history, p.submitted_history);
                        assert_eq!(t.next_slot, 4);
                        assert_eq!(t.consumed_hashes, consumed.saturating_sub(r.prepared_rows));
                        assert_eq!(t.consumed_pages, pending.min(consumed / p.page_size));
                        assert_eq!(t.prefix_rows, prefix.saturating_sub(r.rows));
                    }
                }
            }
        }
    }
    #[test]
    fn unforwarded_sample_is_history_only() {
        let p = plan();
        assert_eq!(p.expected_lengths().unwrap(), (19, 18));
        assert!(p.check_terminal(18, 3).is_ok());
        assert!(p.check_terminal(19, 3).is_err());
        assert!(p.check_terminal(18, 2).is_err());
        assert_eq!(p.residual(0, 2, 0, 2, false).unwrap(), None);
        assert_eq!(p.residual(0, 2, 0, 2, true).unwrap().unwrap().kv_rows, 2);
    }
    #[test]
    fn held_flush_leaves_private_pages_for_terminal_publication() {
        let mut p = plan();
        p.whole_pages_only = true;
        p.expected_kv = 32;
        // Two full pages and a tail are buffered, but only the first page
        // has a frozen child writer. The parent still owns the rest.
        let r = p.residual(2, 3, 0, 0, true).unwrap().unwrap();
        let batch = p.pages(&r, &[1, 2], &[3; 3], &[], None, &[7, 8, 9], 0).unwrap();
        assert_eq!(batch.slots, [7]);
        let t = p.transition(&r, false, batch.slots.len(), 0, 2, 0, 0).unwrap();
        assert_eq!((t.submitted_kv, t.consumed_pages, t.consumed_hashes), (32, 1, 0));

        p.submitted_kv = t.submitted_kv;
        p.whole_pages_only = false;
        p.expected_kv = 51;
        let r = p.residual(1, 3, 0, 0, true).unwrap().unwrap();
        let batch = p.pages(&r, &[2], &[3; 3], &[], Some(1), &[7, 8, 9], t.next_slot).unwrap();
        assert_eq!(batch.slots, [8, 9]);
        assert_eq!(p.submitted_kv + r.kv_rows, p.expected_kv);
    }
    #[test]
    fn whole_page_flush_rounds_after_applying_the_plan_and_lookahead_limits() {
        for (expected, lookahead, dependencies) in [(35, 0, 0), (48, 2, 37)] {
            let mut p = plan();
            p.whole_pages_only = true;
            p.expected_kv = expected;
            p.lookahead = lookahead;
            p.dependency_rows = dependencies;
            for finalized in [false, true] {
                let r = p.residual(2, 0, 0, 0, finalized).unwrap().unwrap();
                assert_eq!(p.submitted_kv + r.kv_rows, p.expected_lengths().unwrap().1);
                assert_eq!(r.kv_rows, 16);
            }
        }
    }
    #[test]
    fn confirmed_partial_prefix_does_not_advance_cow_publication_cursor() {
        let mut p = plan();
        p.page_size = 4;
        p.whole_pages_only = true;
        p.expected_history = 20;
        p.expected_kv = 19;
        p.submitted_history = 20;
        p.submitted_kv = 16;
        p.verified_kv = 18;
        assert_eq!(p.expected_lengths().unwrap(), (20, 18));
        assert!(p.check_confirmed(Some(20), Some(18)).is_ok());
        assert!(p.check_confirmed(Some(20), Some(19)).is_err());
        assert_eq!(p.submitted_kv, 16);
        // Crossing the next full page still requires its real publication.
        p.expected_history = 22;
        p.expected_kv = 21;
        p.submitted_history = 22;
        assert!(p.check_confirmed(Some(22), Some(18)).is_err());
        p.submitted_kv = 20;
        assert!(p.check_confirmed(Some(22), Some(18)).is_err());
        assert!(p.check_confirmed(Some(22), Some(20)).is_ok());
    }
    #[test]
    fn missing_publication_cannot_shorten_expected_end() {
        let mut p = plan();
        assert!(p.check_confirmed(Some(16), Some(16)).is_err());
        p.submitted_history = 19;
        p.submitted_kv = 18;
        assert!(p.check_confirmed(Some(19), Some(16)).is_err());
        assert!(p.check_confirmed(Some(19), Some(18)).is_ok());
        assert!(p.check_confirmed(None, None).is_err());
        p.history_enabled = false;
        p.kv_enabled = false;
        assert!(p.check_confirmed(None, None).is_ok());
    }
    #[test]
    fn checkpoint_keeps_dependency_history_beyond_kv_page() {
        let mut p = plan();
        p.lookahead = 2;
        p.dependency_rows = 35;
        p.expected_history = 35;
        p.expected_kv = 34;
        let r = p.residual(0, 18, 0, 18, false).unwrap().unwrap();
        assert_eq!((r.rows, r.kv_rows, r.history_rows), (16, 16, 18));
        assert_eq!(p.expected_lengths().unwrap(), (35, 33));
        p.whole_pages_only = true;
        assert_eq!(p.expected_lengths().unwrap(), (35, 32));
    }
    #[test]
    fn metadata_only_terminal_and_checked_arithmetic() {
        let mut p = plan();
        assert!(p.residual(0, 0, 0, 0, true).unwrap().is_some());
        assert!(p.residual(usize::MAX, 0, 0, 0, true).is_err());
        p.page_size = 0;
        assert!(p.expected_lengths().is_err());
        assert!(p.residual(0, 0, 0, 0, true).is_err());
    }

    #[test]
    fn batched_chain_reuses_original_identity_and_slot_range() {
        let p = plan();
        let rows: Vec<i128> = (0..35).collect();
        let all = content::derive_page_ids(&rows, 16, None).unwrap();
        let r = p.residual(1, 19, 16, 19, true).unwrap().unwrap();
        let batch = p
            .pages(&r, &all[..1], &rows[16..], &[], None, &[9, 4, 2, 7], 1)
            .unwrap();
        assert_eq!(batch.page_ids, all);
        assert_eq!(batch.slots, vec![4, 2, 7]);
        assert!(p
            .pages(&r, &all[..1], &rows[16..], &[], None, &[9, 4], 1)
            .is_err());
        assert!(p
            .pages(&r, &all[..1], &[], &[], None, &[9, 4, 2, 7], 1)
            .is_err());
    }

    #[test]
    fn retained_tail_requires_complete_unsubmitted_history() {
        let p = plan();
        let tail = |rows| PrivateTail {
            terminal_submitted: false,
            pending_pages: 0,
            prefix_rows: 0,
            hash_rows: 2,
            tensor_rows: rows,
        };
        assert!(p.can_retain(18, tail(&[2, 2])));
        assert!(!p.can_retain(18, tail(&[2, 1])));
        assert!(!p.can_retain(18, tail(&[])));
        assert!(!p.can_retain(-1, tail(&[2])));
    }
}
