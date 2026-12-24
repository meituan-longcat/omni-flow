//! Declarative paged-compute resource planning. Strategies declare requirements;
//! this shared layer validates geometry and MM owns allocation and lifetime.
use omni_flow_data_flow_v2::{
    global_param::allocation_plan::PageAllocationIntent, DataFlowError, Result,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Prefix {
    None,
    /// Immutable upstream pages: every page must be resident.
    Resident {
        pages: Vec<u64>,
        tokens: usize,
    },
    /// Only causal content permits suffix materialization after a partial hit.
    CausalCache {
        pages: Vec<u64>,
        tokens: usize,
    },
    /// Private numerical prefix; never enters the shared content cache.
    Private {
        tokens: usize,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchRequest {
    pub branch: String,
    pub suffix_tokens: usize,
    pub prefix: Prefix,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub page_size: usize,
    pub branches: Vec<BranchRequest>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchPlan {
    pub request: BranchRequest,
    pub page_size: usize,
    pub intent: PageAllocationIntent,
    pub allow_prefix_miss: bool,
    pub prefix_tokens: usize,
    pub prefix_pages: usize,
    pub suffix_pages: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundBranch {
    pub matched: Vec<u32>,
    pub prefix: Vec<u32>,
    pub suffix: Vec<u32>,
    pub miss_start: usize,
    pub missing_content: Vec<u64>,
    pub requires_materialization: bool,
}
fn invalid(message: &str) -> DataFlowError {
    DataFlowError::Invalid(message.into())
}
fn pages(tokens: usize, page_size: usize) -> usize {
    tokens / page_size + usize::from(tokens % page_size != 0)
}

/// A pure Rust extension point for semantic declaration, never an allocator.
/// Implementations may derive branches from numeric layout/configuration. The
/// shared planner always validates the returned declaration before MM IO.
/// Across cdylibs this hook is invoked through the existing versioned service
/// ABI with serialized Request; the trait itself never crosses a library edge.
pub trait ResourceDeclaration: Send + Sync {
    type Input;
    fn declare(&self, input: &Self::Input) -> Result<Request>;
}
pub struct DeclaredResources;
impl ResourceDeclaration for DeclaredResources {
    type Input = Request;
    fn declare(&self, input: &Request) -> Result<Request> {
        Ok(input.clone())
    }
}
pub fn plan_with<H: ResourceDeclaration>(hook: &H, input: &H::Input) -> Result<Vec<BranchPlan>> {
    plan(hook.declare(input)?)
}
pub const PROTOCOL: &str = "omni.compute.paged_resources.v1";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookRequest {
    pub protocol: String,
    pub input: serde_json::Value,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookReply {
    pub protocol: String,
    pub declaration: Option<Request>,
    pub error: Option<String>,
}
/// Export a Rust declaration implementation without exposing a trait object
/// across cdylibs. No allocator, lease or execution state belongs to this hook.
pub struct DeclarationService<H>(pub std::sync::Arc<H>);
impl<H: ResourceDeclaration<Input = serde_json::Value> + 'static>
    omni_native_runtime::service_abi::Service for DeclarationService<H>
{
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self, bytes: Vec<u8>) -> omni_native_runtime::service_abi::ServiceFuture {
        let hook = self.0.clone();
        Box::pin(async move {
            let declaration: Result<Request> = (|| {
                let request: HookRequest = serde_json::from_slice(&bytes)
                    .map_err(|_| invalid("invalid resource hook request"))?;
                if request.protocol != PROTOCOL {
                    return Err(invalid("resource hook protocol mismatch"));
                }
                let declaration = hook.declare(&request.input)?;
                plan(declaration.clone())?;
                Ok(declaration)
            })();
            let reply = match declaration {
                Ok(declaration) => HookReply {
                    protocol: PROTOCOL.into(),
                    declaration: Some(declaration),
                    error: None,
                },
                Err(error) => HookReply {
                    protocol: PROTOCOL.into(),
                    declaration: None,
                    error: Some(error.to_string()),
                },
            };
            serde_json::to_vec(&reply).expect("resource declaration is serializable")
        })
    }
}
pub async fn plan_native_hook(
    service: &std::sync::Arc<omni_native_runtime::service_abi::NativeService>,
    input: serde_json::Value,
) -> Result<Vec<BranchPlan>> {
    service
        .require_native_framework("paged resource declaration", false)
        .map_err(|_| {
            invalid("resource declaration requires verified native framework execution")
        })?;
    let expected: Request = serde_json::from_value(input.clone())?;
    plan(expected.clone())?;
    let bytes = serde_json::to_vec(&HookRequest {
        protocol: PROTOCOL.into(),
        input,
    })?;
    let bytes = service
        .call(&bytes)
        .await
        .ok_or_else(|| invalid("resource hook stopped without a reply"))?
        .map_err(|message| DataFlowError::Invalid(message))?;
    let reply: HookReply = serde_json::from_slice(&bytes)?;
    if reply.protocol != PROTOCOL {
        return Err(invalid("resource hook reply protocol mismatch"));
    }
    match (reply.declaration, reply.error) {
        (Some(declaration), None) => {
            let branches = plan(declaration)?;
            validate_layout(&expected, &branches)?;
            Ok(branches)
        }
        (None, Some(error)) => Err(DataFlowError::Invalid(error)),
        _ => Err(invalid(
            "resource hook must return exactly one declaration or error",
        )),
    }
}
pub fn validate_layout(request: &Request, branches: &[BranchPlan]) -> Result<()> {
    let expected = plan(request.clone())?;
    if expected.len() != branches.len()
        || expected.iter().zip(branches).any(|(a, b)| {
            a.page_size != b.page_size
                || a.request.branch != b.request.branch
                || a.request.suffix_tokens != b.request.suffix_tokens
                || a.prefix_tokens != b.prefix_tokens
        })
    {
        return Err(invalid("resource hook changed numerical branch layout"));
    }
    Ok(())
}
pub fn plan(request: Request) -> Result<Vec<BranchPlan>> {
    if request.page_size == 0 || request.branches.is_empty() {
        return Err(invalid(
            "paged resource plan requires positive page size and branches",
        ));
    }
    let mut names = std::collections::BTreeSet::new();
    request
        .branches
        .into_iter()
        .map(|branch| {
            if branch.branch.is_empty() || !names.insert(branch.branch.clone()) {
                return Err(invalid("branch IDs must be non-empty and unique"));
            }
            if branch.suffix_tokens == 0 {
                return Err(invalid("suffix token count must be positive"));
            }
            let (tokens, content, private, allow_prefix_miss) = match &branch.prefix {
                Prefix::None => (0, Vec::new(), false, false),
                Prefix::Resident { pages, tokens } => (*tokens, pages.clone(), false, false),
                Prefix::CausalCache { pages, tokens } => (*tokens, pages.clone(), false, true),
                Prefix::Private { tokens } => (*tokens, Vec::new(), true, false),
            };
            if !matches!(branch.prefix, Prefix::None) && tokens == 0 {
                return Err(invalid("declared prefix requires positive token count"));
            }
            tokens.checked_add(branch.suffix_tokens)
                .ok_or_else(|| invalid("branch token count overflow"))?;
            let prefix_pages = pages(tokens, request.page_size);
            let suffix_pages = pages(branch.suffix_tokens, request.page_size);
            if !private && content.len() != prefix_pages {
                return Err(invalid(
                    "resident page count does not cover the declared prefix",
                ));
            }
            let private_pages = suffix_pages
                .checked_add(if private { prefix_pages } else { 0 })
                .ok_or_else(|| invalid("private page count overflow"))?;
            Ok(BranchPlan {
                request: branch,
                page_size: request.page_size,
                intent: PageAllocationIntent {
                    read_page_ids: content,
                    cow_source_page_id: None,
                    private_pages, cow_valid_bytes: None
                },
                allow_prefix_miss,
                prefix_tokens: tokens,
                prefix_pages,
                suffix_pages,
            })
        })
        .collect()
}
impl BranchPlan {
    /// Partition the original MM assignment; no allocation, matching, or new
    /// ownership is inferred from these physical slot numbers.
    pub fn bind(&self, matched: Vec<u32>, writable: Vec<u32>) -> Result<BoundBranch> {
        // Serialized hook output is never trusted as an already validated plan.
        let canonical = plan(Request {
            page_size: self.page_size,
            branches: vec![self.request.clone()],
        })?
        .remove(0);
        if self.intent != canonical.intent
            || self.prefix_pages != canonical.prefix_pages
            || self.suffix_pages != canonical.suffix_pages
            || self.prefix_tokens != canonical.prefix_tokens
            || self.allow_prefix_miss != canonical.allow_prefix_miss
        {
            return Err(invalid("paged resource plan geometry changed"));
        }
        // Immutable reads may alias each other; every writable page must be
        // exclusive within this original MM assignment, including the prefix.
        let mut occupied = matched.iter().copied().collect::<std::collections::BTreeSet<_>>();
        if writable.iter().any(|slot| !occupied.insert(*slot)) {
            return Err(invalid("writable page aliases another assigned page"));
        }
        let mut prefix = matched.clone();
        let suffix;
        let private = matches!(self.request.prefix, Prefix::Private { .. });
        if private {
            if !matched.is_empty() || writable.len() != self.intent.private_pages {
                return Err(invalid("invalid private-prefix assignment"));
            }
            prefix = writable[..self.prefix_pages].to_vec();
            suffix = writable[self.prefix_pages..].to_vec();
        } else {
            if matched.len() > self.prefix_pages
                || (!self.allow_prefix_miss && matched.len() != self.prefix_pages)
            {
                return Err(invalid(
                    "immutable prefix assignment did not satisfy matching policy",
                ));
            }
            let missing = self.prefix_pages - matched.len();
            if writable.len()
                != missing
                    .checked_add(self.suffix_pages)
                    .ok_or_else(|| invalid("assignment page count overflow"))?
            {
                return Err(invalid("invalid cacheable-prefix or suffix assignment"));
            }
            prefix.extend_from_slice(&writable[..missing]);
            suffix = writable[missing..].to_vec();
        }
        let miss_start = matched
            .len()
            .checked_mul(self.page_size)
            .ok_or_else(|| invalid("prefix offset overflow"))?
            .min(self.prefix_tokens);
        let missing_content = if private {
            Vec::new()
        } else {
            self.intent.read_page_ids[matched.len()..].to_vec()
        };
        Ok(BoundBranch {
            requires_materialization: miss_start < self.prefix_tokens,
            matched,
            prefix,
            suffix,
            miss_start,
            missing_content,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn declared_token_geometry_cannot_overflow_even_when_page_count_fits() {
        assert!(plan(Request {
            page_size: usize::MAX,
            branches: vec![BranchRequest {
                branch: "row".into(), suffix_tokens: 1,
                prefix: Prefix::Private { tokens: usize::MAX },
            }],
        }).is_err());
    }
    #[test]
    fn writable_pages_cannot_alias_resident_or_private_pages() {
        let resident = one(Prefix::Resident { pages: vec![10, 11], tokens: 5 });
        assert!(resident.bind(vec![2, 3], vec![3, 4]).is_err());
        assert!(resident.bind(vec![2, 3], vec![4, 4]).is_err());
        let private = one(Prefix::Private { tokens: 5 });
        assert!(private.bind(vec![], vec![1, 2, 2, 3]).is_err());
        // Repeated immutable content is not writable aliasing.
        assert!(resident.bind(vec![2, 2], vec![3, 4]).is_ok());
    }
    fn one(prefix: Prefix) -> BranchPlan {
        plan(Request {
            page_size: 4,
            branches: vec![BranchRequest {
                branch: "branch".into(),
                suffix_tokens: 5,
                prefix,
            }],
        })
        .unwrap()
        .remove(0)
    }
    #[test]
    fn resident_partial_tail_is_read_only_and_missing_pages_fail() {
        let p = one(Prefix::Resident {
            pages: vec![10, 11],
            tokens: 5,
        });
        assert!(p.bind(vec![2], vec![3, 4, 5]).is_err());
        let bound = p.bind(vec![2, 3], vec![8, 9]).unwrap();
        assert_eq!(bound.prefix, vec![2, 3]);
        assert_eq!(bound.suffix, vec![8, 9]);
        assert!(!bound.requires_materialization);
    }
    #[test]
    fn cold_partial_hot_causal_prefix_and_private_prefix_keep_distinct_publish_semantics() {
        let p = one(Prefix::CausalCache {
            pages: vec![10, 11],
            tokens: 5,
        });
        for hit in 0..=2 {
            let b = p
                .bind((0..hit).collect(), (10..10 + 4 - hit).collect())
                .unwrap();
            assert_eq!(b.miss_start, (hit as usize * 4).min(5));
            assert_eq!(b.missing_content.len(), 2 - hit as usize);
            assert_eq!(b.suffix.len(), 2);
        }
        let b = one(Prefix::Private { tokens: 5 })
            .bind(vec![], vec![1, 2, 3, 4])
            .unwrap();
        assert!(b.requires_materialization);
        assert!(b.missing_content.is_empty());
        assert_eq!(b.prefix, vec![1, 2]);
    }
    #[test]
    fn custom_hook_has_same_validation_and_no_model_identity_branch() {
        struct Derived;
        impl ResourceDeclaration for Derived {
            type Input = usize;
            fn declare(&self, n: &usize) -> Result<Request> {
                Ok(Request {
                    page_size: 4,
                    branches: vec![BranchRequest {
                        branch: "derived".into(),
                        suffix_tokens: *n,
                        prefix: Prefix::None,
                    }],
                })
            }
        }
        assert!(plan_with(&Derived, &0).is_err());
        assert_eq!(plan_with(&Derived, &9).unwrap()[0].intent.private_pages, 3);
        let mut p = one(Prefix::Private { tokens: 5 });
        p.intent.private_pages = 1;
        assert!(p.bind(vec![], vec![1]).is_err());
    }
    #[test]
    fn native_service_hook_preserves_layout_and_rejects_python_execution() {
        use omni_native_runtime::service_abi::{
            ExecutionContract, ExportedService, NativeService, Service, ServiceFuture,
        };
        use std::sync::Arc;
        struct PrivatePrefix;
        impl ResourceDeclaration for PrivatePrefix {
            type Input = serde_json::Value;
            fn declare(&self, input: &Self::Input) -> Result<Request> {
                let mut request: Request = serde_json::from_value(input.clone())?;
                for branch in &mut request.branches {
                    if let Prefix::Resident { tokens, .. } = &branch.prefix {
                        branch.prefix = Prefix::Private { tokens: *tokens };
                    }
                }
                Ok(request)
            }
        }
        let exported = Arc::new(ExportedService::new(Arc::new(DeclarationService(
            Arc::new(PrivatePrefix),
        ))));
        let service = unsafe { NativeService::import(exported.table(), exported.clone()) }.unwrap();
        let request = Request {
            page_size: 4,
            branches: vec![BranchRequest {
                branch: "b".into(),
                suffix_tokens: 5,
                prefix: Prefix::Resident {
                    pages: vec![10, 11],
                    tokens: 5,
                },
            }],
        };
        let plans = omni_native_runtime::task::block_on(plan_native_hook(
            &service,
            serde_json::to_value(&request).unwrap(),
        ))
        .unwrap();
        assert_eq!(plans[0].intent.private_pages, 4);
        assert!(plans[0].intent.read_page_ids.is_empty());
        let mut changed = request.clone();
        changed.branches[0].suffix_tokens = 6;
        assert!(validate_layout(&changed, &plans).is_err());
        struct PythonProvider;
        impl Service for PythonProvider {
            fn execution_contract(&self) -> ExecutionContract {
                ExecutionContract::PYTHON_RUNTIME
            }
            fn call(&self, _: Vec<u8>) -> ServiceFuture {
                panic!("invalid provider must fail before submission")
            }
        }
        let exported = Arc::new(ExportedService::new(Arc::new(PythonProvider)));
        let service = unsafe { NativeService::import(exported.table(), exported.clone()) }.unwrap();
        assert!(omni_native_runtime::task::block_on(plan_native_hook(
            &service,
            serde_json::to_value(&request).unwrap()
        ))
        .is_err());
    }
}
