//! Generation execution demand, separate from logical sampling and MM capacity.
//! Input values must come from the same leased snapshot used for allocation.
use serde::{Deserialize, Serialize};
use std::io;
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
#[derive(Clone, Debug, Deserialize)]
pub struct BudgetInput {
    pub explicit: Option<i64>,
    pub declared: i64,
    pub remaining: Option<i64>,
    pub session_hold: bool,
    pub held_activation: bool,
    pub prefill_stage: bool,
    pub only_prefill: bool,
    pub forward_only: bool,
    pub allocation_chunk: usize,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExecutionBudget {
    pub logical: i64,
    pub engine_samples: usize,
    pub allocation_samples: usize,
    pub prefill_stage: bool,
    pub intermediate: bool,
    pub suppress_sample: bool,
}
impl BudgetInput {
    pub fn resolve(&self) -> io::Result<ExecutionBudget> {
        if self.held_activation && !self.session_hold {
            return Err(invalid(
                "held activation requires the retained session owner",
            ));
        }
        let logical = if self.only_prefill {
            0
        } else {
            self.explicit.unwrap_or_else(|| {
                if self.session_hold {
                    self.declared
                } else {
                    self.remaining.unwrap_or(self.declared)
                }
            })
        };
        // Held continuation retains the original plan's prefill flag, but
        // sampling follows max(1,budget), including only_prefill. Preserve this
        // existing distinction until integration proves a deliberate change.
        let prefill_stage = self.prefill_stage && (self.held_activation || !self.forward_only);
        let engine_samples = if self.only_prefill && !self.held_activation {
            0
        } else if prefill_stage && !self.held_activation {
            1
        } else {
            usize::try_from(logical.max(1)).map_err(|_| invalid("sampling budget overflow"))?
        };
        let intermediate = if self.held_activation {
            logical <= 0
        } else {
            self.only_prefill || (logical <= 0 && !prefill_stage)
        };
        let chunk = if self.forward_only && !self.held_activation {
            0
        } else {
            self.allocation_chunk
        };
        Ok(ExecutionBudget {
            logical,
            engine_samples,
            allocation_samples: chunk.max(engine_samples),
            prefill_stage,
            intermediate,
            suppress_sample: intermediate || (prefill_stage && logical <= 0),
        })
    }
}
/// Lease-relative input split. Policy adjustment must remain inside the exact
/// matched snapshot; physical COW/slot allocation stays in Data Flow.
#[derive(Debug, PartialEq)]
pub struct InputSplit {
    pub prefix: usize,
    pub extend: usize,
}
impl InputSplit {
    /// Consumer-side completeness check over the already pinned MM result.
    /// Cold input requests zero; callers unable to reconstruct an existing
    /// prefix require its exact usable length before allocating or forwarding.
    pub fn require_prefix(matched:usize,required:usize)->io::Result<()> {
        if matched<required {return Err(invalid(&format!("required KV prefix is unavailable: matched={matched}, required={required}")));}
        Ok(())
    }
    pub fn suggested_prefix(
        total: usize,
        matched: usize,
        budget: &ExecutionBudget,
    ) -> io::Result<usize> {
        if matched > total {
            return Err(invalid("matched KV exceeds leased input"));
        }
        Ok(if budget.logical > 0 && matched == total && matched > 0 {
            matched - 1
        } else {
            matched
        })
    }
    pub fn after_policy(
        total: usize,
        matched: usize,
        adjusted: usize,
        forward_only: bool,
    ) -> io::Result<Self> {
        if matched > total || adjusted > matched {
            return Err(invalid("prefix policy exceeds leased KV prefix"));
        }
        let prefix = if forward_only { 0 } else { adjusted };
        Ok(Self {
            prefix,
            extend: total - prefix,
        })
    }
    /// Held writes may replace the unforwarded tail or append after it, never
    /// rewrite already-forwarded input. This does not grant mutation rights.
    pub fn held(
        total_before: usize,
        kv_end: usize,
        write_start: usize,
        rows: usize,
    ) -> io::Result<Self> {
        if kv_end > write_start || write_start > total_before {
            return Err(invalid(
                "held input can only append or replace its unforwarded tail",
            ));
        }
        let total = write_start
            .checked_add(rows)
            .ok_or_else(|| invalid("held input length overflow"))?;
        Ok(Self {
            prefix: kv_end,
            extend: total - kv_end,
        })
    }
}

/// A bidirectional block cannot be split by either a reused prefix or a
/// scheduler chunk. Coordinates belong to the complete prepared sequence.
pub fn atomic_prefix(ranges:&[[usize;2]],total:usize,prefix:usize,chunk:usize)->io::Result<usize> {
    omni_flow_data_flow_v2::global_param::resource_prepare::constrain_atomic_endpoint(ranges,total,prefix,chunk).map_err(|error|invalid(&error.to_string()))
}

pub use omni_flow_data_flow_v2::global_param::resource_policy::{ResourcePolicy,ResourceGeometry};

/// Additional capacity for a retained activation, measured in tokens. This is
/// an allocation demand only: the canonical session owner grants the pages.
/// Keep the existing reserve chunk semantics even when only one token is needed.
#[derive(Clone, Debug, Deserialize)]
pub struct HeldCapacity {
    pub total: usize,
    pub budget: i64,
    pub page_size: usize,
    pub allocated_pages: usize,
    pub allocation_chunk: usize,
}
impl HeldCapacity {
    pub fn additional_tokens(&self) -> io::Result<usize> {
        if self.page_size == 0 {
            return Err(invalid("held capacity requires a nonzero page size"));
        }
        let samples = usize::try_from(self.budget.max(1))
            .map_err(|_| invalid("held sampling capacity overflow"))?;
        let need = self
            .total
            .checked_add(samples)
            .ok_or_else(|| invalid("held total capacity overflow"))?;
        let capacity = self
            .allocated_pages
            .checked_mul(self.page_size)
            .ok_or_else(|| invalid("held allocated capacity overflow"))?;
        if need <= capacity {
            return Ok(0);
        }
        let declared = usize::try_from(self.budget.max(0))
            .map_err(|_| invalid("held budget capacity overflow"))?;
        let tokens = self.allocation_chunk.max(declared).max(need - capacity);
        let pages = tokens / self.page_size + usize::from(tokens % self.page_size != 0);
        pages
            .checked_mul(self.page_size)
            .ok_or_else(|| invalid("held page rounding overflow"))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_capacity_checks_arithmetic_before_allocation() {
        let mut input = HeldCapacity {
            total: 16,
            budget: 1,
            page_size: 16,
            allocated_pages: 1,
            allocation_chunk: 0,
        };
        assert_eq!(input.additional_tokens().unwrap(), 16);
        input.allocation_chunk = 33;
        assert_eq!(input.additional_tokens().unwrap(), 48);
        input.allocated_pages = 2;
        assert_eq!(input.additional_tokens().unwrap(), 0);
        input.total = usize::MAX;
        assert!(input.additional_tokens().is_err());
        input.total = 0;
        input.allocated_pages = usize::MAX;
        assert!(input.additional_tokens().is_err());
        input.allocated_pages = 0;
        input.allocation_chunk = usize::MAX;
        assert!(input.additional_tokens().is_err());
        input.page_size = 0;
        assert!(input.additional_tokens().is_err());
    }
    fn input() -> BudgetInput {
        BudgetInput {
            explicit: None,
            declared: 9,
            remaining: Some(3),
            session_hold: false,
            held_activation: false,
            prefill_stage: false,
            only_prefill: false,
            forward_only: false,
            allocation_chunk: 16,
        }
    }
    #[test]
    fn budgets_are_not_allocation_capacity() {
        let mut request = input();
        assert_eq!(request.resolve().unwrap().logical, 3);
        request.session_hold = true;
        assert_eq!(request.resolve().unwrap().logical, 9);
        request.explicit = Some(2);
        let budget = request.resolve().unwrap();
        assert_eq!(
            (
                budget.logical,
                budget.engine_samples,
                budget.allocation_samples
            ),
            (2, 2, 16)
        );
    }
    #[test]
    fn zero_token_and_prefill_contracts_remain_distinct() {
        let mut request = input();
        request.explicit = Some(0);
        assert!(request.resolve().unwrap().suppress_sample);
        assert_eq!(request.resolve().unwrap().engine_samples, 1);
        request.only_prefill = true;
        assert_eq!(request.resolve().unwrap().engine_samples, 0);
        request.session_hold = true;
        request.held_activation = true;
        assert_eq!(request.resolve().unwrap().engine_samples, 1);
        request.held_activation = false;
        request.only_prefill = false;
        request.explicit = Some(9);
        request.prefill_stage = true;
        let budget = request.resolve().unwrap();
        assert_eq!(
            (budget.logical, budget.engine_samples, budget.intermediate),
            (9, 1, false)
        );
    }
    #[test]
    fn consumer_required_prefix_distinguishes_cold_input_and_missing_reuse() {
        for (matched,required,valid) in [(0,0,true),(0,8,false),(4,8,false),(8,8,true),(12,8,true)] {
            assert_eq!(InputSplit::require_prefix(matched,required).is_ok(),valid);
        }
    }
    #[test]
    fn full_prompt_forward_reserves_no_decode_and_recomputes_cache_hits() {
        let mut request=input();
        request.forward_only=true;
        request.only_prefill=true;
        request.prefill_stage=true;
        request.explicit=Some(0);
        request.allocation_chunk=4096;
        let budget=request.resolve().unwrap();
        assert_eq!((budget.logical,budget.engine_samples,budget.allocation_samples),(0,0,0));
        assert!(!budget.prefill_stage);
        assert!(budget.intermediate && budget.suppress_sample);
        for matched in [0,8,16] {
            let suggested=InputSplit::suggested_prefix(16,matched,&budget).unwrap();
            assert_eq!(InputSplit::after_policy(16,matched,suggested,true).unwrap(),
                       InputSplit {prefix:0,extend:16});
        }
    }
    #[test]
    fn full_hit_needs_logits_and_held_input_cannot_rewrite_kv() {
        let budget = input().resolve().unwrap();
        assert_eq!(InputSplit::suggested_prefix(16, 16, &budget).unwrap(), 15);
        assert_eq!(
            InputSplit::after_policy(16, 16, 15, false).unwrap(),
            InputSplit {
                prefix: 15,
                extend: 1
            }
        );
        assert_eq!(
            InputSplit::after_policy(16, 16, 15, true).unwrap(),
            InputSplit {
                prefix: 0,
                extend: 16
            }
        );
        assert!(InputSplit::after_policy(16, 4, 5, false).is_err());
        assert_eq!(
            InputSplit::held(17, 16, 16, 3).unwrap(),
            InputSplit {
                prefix: 16,
                extend: 3
            }
        );
        assert!(InputSplit::held(17, 16, 15, 3).is_err());
        assert!(InputSplit::held(17, 16, 18, 3).is_err());
    }
}
