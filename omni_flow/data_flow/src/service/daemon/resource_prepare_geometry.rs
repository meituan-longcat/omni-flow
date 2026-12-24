//! Slot-to-logical-range capabilities derived from original allocation plans.
//! These ranges are never publication evidence without a successful content
//! publication bounded by the operation's actual logical end.
use super::resource_prepare::PreparedResourceSchema;
use crate::{DataFlowError,Result,global_param::{session_allocation::AllocationSubmission,
    transfers::{PublicationContextDeclaration,PublicationDomain,PublicationKind,PublicationAllocation,PublicationRange,PublicationSlotRange},request_refs::RankComponent}};
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
type DomainIndex<'a>=ahash::AHashMap<(PublicationKind,&'a str,&'a str,u32),&'a PublicationDomain>;
fn domain_index(declaration:&PublicationContextDeclaration)->DomainIndex<'_> {
    let mut index=DomainIndex::default();
    if let Some(lane)=declaration.lanes.iter().find(|lane|lane.lane==0) {
        index.reserve(lane.domains.len());
        for domain in &lane.domains {
            index.entry((domain.kind,domain.resource.as_str(),domain.component.as_str(),domain.rank)).or_insert(domain);
        }
    }
    index
}
fn domain<'a>(index:&DomainIndex<'a>,kind:PublicationKind,resource:&str,component:&str,rank:u32)->Result<&'a PublicationDomain> {
    index.get(&(kind,resource,component,rank)).copied()
        .ok_or_else(||invalid("prepared slot has no canonical publication domain"))
}
#[allow(clippy::too_many_arguments)]
pub(super) fn slot_ranges_at(schema:&PreparedResourceSchema,declaration:&PublicationContextDeclaration,request:u64,
    kv_origin:usize,prefix:usize,capacity:usize,kv:Option<&AllocationSubmission>)->Result<Vec<PublicationSlotRange>> {
    let domains=domain_index(declaration);
    let mut out=Vec::new();
    if let (Some(operation),Some(config),Some(allocation))=(schema.declaration.allocation_operation,schema.declaration.kv.as_ref(),kv) {
        let size=schema.declaration.page_size;if size==0 {return Err(invalid("publication KV page size"));}
        let tokens=config.token_component_indices()?;
        let origin_pages=kv_origin/size;
        let write_start=if schema.declaration.kv_options.as_ref().is_some_and(|options|options.rewrite_last_full) {
            Some(prefix.checked_sub(size).ok_or_else(||invalid("full-page rewrite precedes first token"))?)
        }else{None};
        for branch in &allocation.branches {
            let component=usize::try_from(branch.branch).map_err(|_|invalid("publication KV branch overflow"))?;
            if !tokens.contains(&component) {continue;}
            let target=schema.kv_targets.get(component).ok_or_else(||invalid("publication KV branch target"))?;
            let participant=if config.components.is_empty() {config.rank.unwrap_or(RankComponent {rank:0,component:0})}
                else {config.components.get(component).ok_or_else(||invalid("publication KV component"))?.rank};
            let domain=domain(&domains,PublicationKind::Kv,&target.template.parameter,&target.template.component,participant.rank)?;
            let plan=&branch.plan;
            if plan.cow_sources.len()>1 {return Err(invalid("publication token branch has multiple COW origins"));}
            let writable=plan.cow_sources.len().checked_add(plan.scratch_pages).ok_or_else(||invalid("publication writable count overflow"))?;
            let stripe=target.page_stripe;
            let shifted=if stripe.is_full() {
                stripe
            } else {
                crate::service::models::PageStripe {
                    stride: stripe.stride,
                    first: ((stripe.first as usize + stripe.stride as usize - (origin_pages % stripe.stride as usize)) % stripe.stride as usize) as u32,
                }
            };
            let total_pages=capacity.div_ceil(size);
            let owned_total=shifted.owned_count(total_pages);
            // Writable indices exclude immutable reads. Extra workspace slots
            // deliberately receive no token range, even in aligned groups.
            let token_slots=owned_total.saturating_sub(plan.read_pages.len()).min(writable);
            out.reserve(token_slots);
            let effective_write_start=write_start.unwrap_or(prefix);
            for index in 0..token_slots {
                let local_page=plan.read_pages.len().checked_add(index).ok_or_else(||invalid("publication logical page overflow"))?;
                let rel_page=shifted.global_page_index(local_page).ok_or_else(||invalid("publication logical page overflow"))?;
                let page=origin_pages.checked_add(rel_page).ok_or_else(||invalid("publication logical page overflow"))?;
                let start=page.checked_mul(size).ok_or_else(||invalid("publication token offset overflow"))?;
                // Token-page ownership covers the complete physical page.
                // A retained writer may grow within its final page before it
                // needs another allocation. Actual publication content remains
                // bounded by the invocation's independently checked ranges.
                let end=start.checked_add(size).ok_or_else(||invalid("publication token end overflow"))?;
                let abs_write_start=kv_origin.checked_add(effective_write_start).ok_or_else(||invalid("growth start overflow"))?;
                let start=start.max(abs_write_start);

                if start<end {out.push(PublicationSlotRange {allocation:PublicationAllocation {request,operation},participant,
                    branch:branch.branch,index,range:PublicationRange {domain:domain.clone(),start:start as u64,end:end as u64}});}
            }
        }
    }
    Ok(out)
}

/// Registered semantic domains without a publication-context identity. The
/// original allocation Job stores these as layout, not completed content.
pub(super) fn layout_declaration(schema:&PreparedResourceSchema)->Result<PublicationContextDeclaration> {
    let mut domains=Vec::new();
    if let Some(config)=&schema.declaration.kv {
        for component in config.token_component_indices()? {
            let target=schema.kv_targets.get(component).ok_or_else(||invalid("layout token component absent"))?;
            let rank=if config.components.is_empty(){config.rank.unwrap_or(RankComponent {rank:0,component:0}).rank}
                else{config.components.get(component).ok_or_else(||invalid("layout token rank absent"))?.rank.rank};
            domains.push(PublicationDomain {kind:PublicationKind::Kv,resource:target.template.parameter.to_string(),
                component:target.template.component.to_string(),rank,identity:None});
        }
    }
    domains.sort();domains.dedup();
    Ok(PublicationContextDeclaration {lanes:vec![crate::global_param::transfers::PublicationLane {lane:0,domains}],allocations:vec![]})
}
