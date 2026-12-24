//! Shared Compute Flow sparse-state publication policy.
//!
//! Engine-agnostic across SGLang and TokenSpeed: describes sparse attachment
//! policies (stride, sliding window, publish scope) without model-name
//! specialization.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageMode {
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingPolicy {
    /// Roll back to the latest common anchor where all anchor-constrained
    /// sparse attachments exist (or 0 for full recompute if none). Used by both
    /// Linear/SSM and SWA hybrid models during Prefill.
    RollbackToAnchor,
    /// Exact non-prefix semantics (e.g., `history_info`): either all required
    /// fields exist at the target page or the page is a miss (no prefix scan).
    Exact,
    /// Strict error when missing (default for Decode stage).
    Error,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublishScope {
    /// Publish on every KV page boundary.
    AllPages,
    /// Publish at periodic checkpoint stride boundaries and the terminal page.
    #[default]
    CheckpointStride,
    /// Omit from normal global cache publication; attach transiently ONLY on
    /// Prefill->Decode handoff.
    PdHandoffOnly,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparseAttachmentPolicy {
    pub name: String,
    /// Optional interval stride for periodic checkpoints (e.g., Linear/Mamba).
    #[serde(default)]
    pub stride: Option<u64>,
    /// Optional sliding window size in tokens (SWA). When set, window slots are
    /// `max(1, ceil(window_tokens / page_size))` and expanded into contiguous
    /// slots for the engine.
    #[serde(default)]
    pub window_tokens: Option<u64>,
    /// Always mount the terminal token state on the last page (even if partial)
    /// to support PD handoff and partial-page CoW.
    #[serde(default = "default_true")]
    pub attach_to_terminal_page: bool,
    /// Controls whether this attachment is published to global cache or only
    /// carried transiently on PD prefill->decode handoff.
    #[serde(default)]
    pub publish_scope: PublishScope,
    #[serde(default = "default_prefill_policy")]
    pub prefill_on_missing: MissingPolicy,
    #[serde(default = "default_decode_policy")]
    pub decode_on_missing: MissingPolicy,
    /// Whether a page may explicitly declare this attachment as
    /// `SemanticallyAbsent` (e.g., visual deepstack/emb-stack on text-only
    /// turns). An omitted/evicted attachment is never treated as semantic
    /// absence.
    #[serde(default)]
    pub allow_semantic_absence: bool,
}

fn default_true() -> bool {
    true
}
fn default_prefill_policy() -> MissingPolicy {
    MissingPolicy::RollbackToAnchor
}
fn default_decode_policy() -> MissingPolicy {
    MissingPolicy::Error
}

impl SparseAttachmentPolicy {
    /// Number of contiguous page slots required for a sliding-window attachment
    /// (`max(1, ceil(window_tokens / page_size))`), or 1 for single-slot state.
    pub fn required_slots(&self, page_size: usize) -> usize {
        let page = page_size.max(1) as u64;
        match self.window_tokens {
            Some(window) if window > 0 => window.div_ceil(page).max(1) as usize,
            _ => 1,
        }
    }

    /// Returns whether this attachment should be persisted during publication
    /// for the given execution context (`is_pd_handoff == true` when Prefill
    /// is handing off directly to a remote/separate Decode stage).
    pub fn should_publish(&self, is_pd_handoff: bool) -> bool {
        match self.publish_scope {
            PublishScope::AllPages | PublishScope::CheckpointStride => true,
            PublishScope::PdHandoffOnly => is_pd_handoff,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparseStatePlanSpec {
    pub page_size: usize,
    #[serde(default = "default_true")]
    pub allow_partial_cow: bool,
    #[serde(default)]
    pub attachments: Vec<SparseAttachmentPolicy>,
}

impl SparseStatePlanSpec {
    /// Returns whether this execution context (`is_pd_handoff == true` when
    /// Prefill is handing off to a separate Decode stage) needs to capture and
    /// publish any sparse state checkpoint.
    ///
    /// When all attachments are `PdHandoffOnly` (e.g., recomputable SWA without
    /// recurrent linear state), non-PD executions skip checkpoint capture and
    /// publication completely; Prefill recomputes the trailing SWA window while
    /// PD Prefill->Decode handoff still captures and transmits SWA.
    pub fn should_publish_checkpoints(&self, is_pd_handoff: bool) -> bool {
        if self.attachments.is_empty() {
            return true;
        }
        self.attachments.iter().any(|att| att.should_publish(is_pd_handoff))
    }

    /// Per-field publication filter for hybrid Linear + SWA checkpoints.
    ///
    /// - On PD Prefill->Decode handoff (`is_pd_handoff == true`), ALL fields
    ///   (both Linear and SWA) are mandatory (`true`).
    /// - On ordinary cache publication (`is_pd_handoff == false`), SWA window
    ///   fields (`window.*`) follow the `swa_kv` attachment's `publish_scope`,
    ///   while recurrent Linear fields follow `linear_state`, so hybrid
    ///   Linear+SWA models can skip SWA cache publication while still publishing
    ///   Linear checkpoints.
    pub fn should_publish_field(&self, field_name: &str, is_pd_handoff: bool) -> bool {
        if is_pd_handoff || self.attachments.is_empty() {
            return true;
        }
        let normalized = field_name.rsplit(':').next().unwrap_or(field_name);
        let is_swa_field = normalized.starts_with("window.") || normalized.contains(".window.");
        let target_name = if is_swa_field { "swa_kv" } else { "linear_state" };
        self.attachments
            .iter()
            .find(|att| att.name == target_name)
            .map_or(true, |att| att.should_publish(false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pd_handoff_only_swa_skips_normal_publish_and_only_attaches_on_pd_handoff() {
        let swa = SparseAttachmentPolicy {
            name: "swa_kv".into(),
            stride: None,
            window_tokens: Some(200),
            attach_to_terminal_page: true,
            publish_scope: PublishScope::PdHandoffOnly,
            prefill_on_missing: MissingPolicy::RollbackToAnchor,
            decode_on_missing: MissingPolicy::Error,
            allow_semantic_absence: false,
        };
        assert_eq!(swa.required_slots(128), 2);
        assert_eq!(swa.required_slots(512), 1);
        assert!(!swa.should_publish(false));
        assert!(swa.should_publish(true));

        let spec = SparseStatePlanSpec {
            page_size: 4096,
            allow_partial_cow: true,
            attachments: vec![swa],
        };
        assert!(!spec.should_publish_checkpoints(false));
        assert!(spec.should_publish_checkpoints(true));
    }

    #[test]
    fn hybrid_linear_and_swa_filters_swa_on_normal_publish_but_mandates_both_on_pd_handoff() {
        let spec = SparseStatePlanSpec {
            page_size: 4096,
            allow_partial_cow: true,
            attachments: vec![
                SparseAttachmentPolicy {
                    name: "linear_state".into(),
                    stride: Some(4096),
                    window_tokens: None,
                    attach_to_terminal_page: true,
                    publish_scope: PublishScope::CheckpointStride,
                    prefill_on_missing: MissingPolicy::RollbackToAnchor,
                    decode_on_missing: MissingPolicy::Error,
                    allow_semantic_absence: false,
                },
                SparseAttachmentPolicy {
                    name: "swa_kv".into(),
                    stride: None,
                    window_tokens: Some(512),
                    attach_to_terminal_page: true,
                    publish_scope: PublishScope::PdHandoffOnly,
                    prefill_on_missing: MissingPolicy::RollbackToAnchor,
                    decode_on_missing: MissingPolicy::Error,
                    allow_semantic_absence: false,
                },
            ],
        };
        // Non-PD cache publish: Linear MUST publish, SWA MUST be skipped.
        assert!(spec.should_publish_checkpoints(false));
        assert!(spec.should_publish_field("checkpoint:0:layer.0.temporal.0", false));
        assert!(!spec.should_publish_field("checkpoint:0:window.512.layer.1.k_buffer", false));
        // PD handoff: BOTH Linear and SWA are mandatory.
        assert!(spec.should_publish_checkpoints(true));
        assert!(spec.should_publish_field("checkpoint:0:layer.0.temporal.0", true));
        assert!(spec.should_publish_field("checkpoint:0:window.512.layer.1.k_buffer", true));
    }
}
