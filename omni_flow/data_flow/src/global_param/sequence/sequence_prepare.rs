//! Sequence-level boundary and input page preparation helpers shared by
//! KV and Checkpoint paths.

use std::sync::Arc;

use crate::global_param::allocation_plan::PageAllocationIntent;
use crate::{DataFlowError, Result};

/// Adaptive partial-page continuation policy for paged KV caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartialTailPolicy {
    /// Tier-3 threshold: when a partial tail has fewer than `cow_min_tokens`
    /// valid tokens and cannot be taken over exclusively, skip COW and recompute
    /// from the preceding full-page boundary.
    pub cow_min_tokens: usize,
    /// Tier-1 takeover frequency cap: exclusive zero-copy in-place reuse is
    /// allowed only for non-hot pages (`frequency_tier <= max_takeover_frequency`).
    pub max_takeover_frequency: u32,
    /// Bytes per token in the target page (used to compute Tier-2 `cow_valid_bytes`).
    /// When 0, Tier-2 falls back to copying the full page.
    pub bytes_per_token: usize,
}

impl Default for PartialTailPolicy {
    fn default() -> Self {
        Self {
            cow_min_tokens: 0,
            max_takeover_frequency: 1,
            bytes_per_token: 0,
        }
    }
}

/// Resolved partial-tail action produced by `SequenceBoundary::contiguous_plan_with_policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartialTailDecision {
    /// Prefix ends on a full-page boundary; no partial tail exists.
    Aligned,
    /// Tier-2 (or Tier-1 candidate): partial page retained with exact valid token/byte count.
    CowPartial { valid_tokens: usize, valid_bytes: Option<usize> },
    /// Tier-3: short partial tail skipped; prefix rolled back to previous full-page boundary.
    RecomputeShortTail { skipped_tokens: usize },
}

use super::content::derive_lookahead_page_ids;
use super::identity::IdentityRows;
use crate::global_param::limits::MAX_SEQUENCE_INPUT_HASHES;

/// Post-model-policy KV sequence boundary, not merely the global content hit count.
#[derive(Clone, Debug)]
pub struct SequenceBoundary {
    pub total_len: usize,
    pub kv_hit_len: usize,
    pub prefix_len: usize,
    pub kv: bool,
}

impl SequenceBoundary {
    pub fn validate(&self) -> Result<()> {
        if self.prefix_len > self.kv_hit_len
            || self.kv_hit_len > self.total_len
            || (!self.kv && (self.kv_hit_len != 0 || self.prefix_len != 0))
        {
            return Err(DataFlowError::Invalid(
                "KV or compute prefix boundary".into(),
            ));
        }
        Ok(())
    }

    /// Reuses the containing immutable page for a partial tail after a local
    /// model-policy rollback; never invents a new shorter content page identity.
    pub fn contiguous_plan(
        &self,
        page_size: usize,
        reserve_output: usize,
        content_pages: &[u64],
    ) -> Result<PageAllocationIntent> {
        let (intent, _) = self.contiguous_plan_with_policy(
            page_size,
            reserve_output,
            content_pages,
            PartialTailPolicy::default(),
        )?;
        Ok(intent)
    }

    /// Plan contiguous pages with 3-tier adaptive partial-page policy:
    /// - Tier-3: if `0 < tail_tokens < policy.cow_min_tokens`, skip COW and
    ///   allocate a fresh private page from the previous full-page boundary.
    /// - Tier-2 (and Tier-1 takeover candidate): emit `cow_source_page_id` with
    ///   exact `cow_valid_bytes = tail_tokens * bytes_per_token` so only the
    ///   valid prefix is copied when COW is required.
    pub fn contiguous_plan_with_policy(
        &self,
        page_size: usize,
        reserve_output: usize,
        content_pages: &[u64],
        policy: PartialTailPolicy,
    ) -> Result<(PageAllocationIntent, PartialTailDecision)> {
        self.validate()?;
        if !self.kv || page_size == 0 {
            return Err(DataFlowError::Invalid(
                "KV binding and page size required".into(),
            ));
        }
        let tokens = self
            .total_len
            .checked_add(reserve_output)
            .ok_or_else(|| DataFlowError::Invalid("token reservation overflow".into()))?;
        let total_pages = tokens / page_size + usize::from(tokens % page_size != 0);
        let full = self.prefix_len / page_size;
        let tail_tokens = self.prefix_len % page_size;
        let skip_short_tail = tail_tokens > 0 && tail_tokens < policy.cow_min_tokens;
        let partial = tail_tokens > 0 && !skip_short_tail;
        let needed = full + usize::from(partial);
        if needed > content_pages.len() {
            return Err(DataFlowError::NotFound(
                "leased content pages do not cover selected prefix".into(),
            ));
        }
        let valid_bytes = if partial && policy.bytes_per_token > 0 {
            Some(tail_tokens.checked_mul(policy.bytes_per_token)
                .ok_or_else(|| DataFlowError::Invalid("partial tail byte overflow".into()))?)
        } else {
            None
        };
        let intent = PageAllocationIntent::contiguous(
            content_pages[..full].to_vec(),
            total_pages,
            if partial {
                Some(content_pages[full])
            } else {
                None
            },
            false,
        )?.with_cow_valid_bytes(valid_bytes);
        let decision = if tail_tokens == 0 {
            PartialTailDecision::Aligned
        } else if skip_short_tail {
            PartialTailDecision::RecomputeShortTail { skipped_tokens: tail_tokens }
        } else {
            PartialTailDecision::CowPartial { valid_tokens: tail_tokens, valid_bytes }
        };
        Ok((intent, decision))
    }
}

/// Immutable content declaration shared by SDK and MM checkpoint validation.
/// These hashes identify input; only an acquired checkpoint read proves restore.
pub fn kv_input_pages(
    hashes: &IdentityRows,
    page_size: usize,
    lookahead: usize,
    kv_end_len: Option<usize>,
) -> Result<(Arc<Vec<u64>>, Vec<u64>, usize)> {
    if hashes.is_empty() || hashes.len() > MAX_SEQUENCE_INPUT_HASHES || page_size == 0 {
        return Err(DataFlowError::Invalid("KV page identity geometry".into()));
    }
    let page_ids = hashes
        .full_page_ids(page_size, lookahead)
        .map_err(|e| DataFlowError::Invalid(e.to_string()))?;
    let total_len = hashes.len();
    let kv_end = kv_end_len.unwrap_or(total_len);
    if kv_end > total_len {
        return Err(DataFlowError::Invalid(
            "KV input boundary exceeds input length".into(),
        ));
    }
    let kv_end = kv_end.min(total_len.saturating_sub(lookahead));
    let full = kv_end / page_size;
    let mut kv_page_ids = page_ids[..full].to_vec();
    if kv_end % page_size != 0 && kv_end == total_len {
        kv_page_ids.push(page_ids[full]);
    } else if kv_end % page_size != 0 {
        kv_page_ids.extend(
            derive_lookahead_page_ids(
                &hashes[full * page_size..],
                page_size,
                kv_page_ids.last().copied(),
                lookahead,
                kv_end - full * page_size,
            )
            .map_err(|e| DataFlowError::Invalid(e.to_string()))?,
        );
    }
    Ok((page_ids, kv_page_ids, kv_end))
}

pub(crate) fn checkpoint_input_prefix(
    hashes: &IdentityRows,
    pages: &[u64],
    total: usize,
    page_size: usize,
    lookahead: usize,
    kv_end: usize,
    expected: usize,
) -> Result<IdentityRows> {
    let (_, canonical, end) = kv_input_pages(hashes, page_size, lookahead, Some(kv_end))?;
    if hashes.len() != total || end != kv_end || canonical != pages || expected > hashes.len() {
        return Err(DataFlowError::Invalid(
            "checkpoint hashes differ from canonical input pages".into(),
        ));
    }
    Ok(hashes[..expected].to_vec().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_input_binds_partial_rows_and_lookahead_to_exact_page_chain() {
        let hashes: IdentityRows = vec![11_i128, 12, 13, 14, 15, 16, 17].into();
        for lookahead in [0, 1, 2] {
            let (_, pages, end) = kv_input_pages(&hashes, 4, lookahead, None).unwrap();
            assert_eq!(
                checkpoint_input_prefix(&hashes, &pages, 7, 4, lookahead, end, 3)
                    .unwrap()
                    .as_ref(),
                &[11_i128, 12, 13]
            );
            let mut altered = hashes.to_vec();
            altered[2] = 99;
            assert!(
                checkpoint_input_prefix(&altered.into(), &pages, 7, 4, lookahead, end, 3).is_err()
            );
            let mut bad_pages = pages.clone();
            *bad_pages.last_mut().unwrap() ^= 1;
            assert!(
                checkpoint_input_prefix(&hashes, &bad_pages, 7, 4, lookahead, end, 3).is_err()
            );
            assert!(checkpoint_input_prefix(&hashes, &pages, 8, 4, lookahead, end, 3).is_err());
            assert!(checkpoint_input_prefix(&hashes, &pages, 7, 4, lookahead, end, 8).is_err());
        }
    }

    #[test]
    fn page_declaration_preserves_explicit_prefix_and_rejects_impossible_boundary() {
        let hashes: IdentityRows = vec![1_i128, 2, 3, 4, 5, 6, 7].into();
        let (_, pages, end) = kv_input_pages(&hashes, 4, 1, Some(3)).unwrap();
        assert_eq!(end, 3);
        assert_eq!(pages.len(), 1);
        checkpoint_input_prefix(&hashes, &pages, 7, 4, 1, 3, 3).unwrap();
        assert!(kv_input_pages(&hashes, 0, 0, None).is_err());
        assert!(kv_input_pages(&hashes, 4, 0, Some(8)).is_err());
    }

    #[test]
    fn adaptive_partial_tail_policy_handles_tier2_valid_bytes_and_tier3_short_tail_skip() {
        let pages = vec![101, 202, 303];
        let policy = PartialTailPolicy {
            cow_min_tokens: 128,
            max_takeover_frequency: 1,
            bytes_per_token: 16384,
        };
        // Tier-3: 4096 + 64 tokens -> tail=64 < cow_min_tokens(128) -> skip COW, recompute from 4096.
        let short_boundary = SequenceBoundary {
            total_len: 4096 + 200,
            kv_hit_len: 4096 + 64,
            prefix_len: 4096 + 64,
            kv: true,
        };
        let (intent, decision) = short_boundary
            .contiguous_plan_with_policy(4096, 128, &pages, policy)
            .unwrap();
        assert_eq!(decision, PartialTailDecision::RecomputeShortTail { skipped_tokens: 64 });
        assert_eq!(intent.read_page_ids, vec![101]);
        assert_eq!(intent.cow_source_page_id, None);
        assert_eq!(intent.cow_valid_bytes, None);
        assert_eq!(intent.private_pages, 1);

        // Tier-2: 4096 + 512 tokens -> tail=512 >= 128 -> COW with exact cow_valid_bytes = 512 * 16384.
        let medium_boundary = SequenceBoundary {
            total_len: 4096 + 600,
            kv_hit_len: 4096 + 512,
            prefix_len: 4096 + 512,
            kv: true,
        };
        let (intent2, decision2) = medium_boundary
            .contiguous_plan_with_policy(4096, 128, &pages, policy)
            .unwrap();
        assert_eq!(
            decision2,
            PartialTailDecision::CowPartial {
                valid_tokens: 512,
                valid_bytes: Some(512 * 16384),
            }
        );
        assert_eq!(intent2.read_page_ids, vec![101]);
        assert_eq!(intent2.cow_source_page_id, Some(202));
        assert_eq!(intent2.cow_valid_bytes, Some(512 * 16384));
        assert_eq!(intent2.private_pages, 0);
    }
}
