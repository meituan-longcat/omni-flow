use serde::{Deserialize,Serialize};
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolMapping {pub operation:u64,pub pool:String}
use crate::{global_param::transfers::{TransferToken, OwnerToken}, types::TransferKind};
// The SDK derives resource from the immutable original lease configuration.
// Resolve its registered identity before allowing the core writer operation.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenComponentBinding {pub resource:String,pub component:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenSourceSelection {pub index:usize,pub binding:FrozenComponentBinding}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetainedSourceSelection {pub participant:crate::global_param::request_refs::RankComponent,
    pub branch:u64,pub index:usize,pub binding:FrozenComponentBinding}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestLandingCopy {
    pub resource:String,
    pub page:crate::global_param::replicas::PageIdentity,
    pub sources:Vec<crate::global_param::metadata::redis::PublishedReplica>,
    pub participant:crate::global_param::request_refs::RankComponent,
    pub branch:u64,pub index:usize,pub byte_offset:usize,pub byte_length:usize,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestLandingPlan {
    pub allocation_operation:u64,pub writer_operation:u64,pub copies:Vec<RequestLandingCopy>,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenRequestLandingTarget {
    pub slot:crate::global_param::transfers::LandingSlot,pub binding:FrozenComponentBinding,
    pub sources:Vec<crate::global_param::transfers::FrozenSourceIndex>,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenRequestLandingPlan {
    pub allocation_operation:u64,pub writer_operation:u64,
    pub sources:Vec<crate::service::remote::FrozenRemoteSelector>,pub targets:Vec<FrozenRequestLandingTarget>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestItem { pub operation: u64, pub transfer: TransferItem }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllocationItem {
    pub operation:u64, pub resource:String, pub component:String,
    pub source:String, pub target:String, pub read_page_ids:Vec<u64>, pub cow_page_ids:Vec<u64>, pub scratch_pages:usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllocationBranchItem {
    pub branch:u64, pub resource:String, pub component:String,
    pub source:String, pub target:String, #[serde(default,deserialize_with="allocation_inline_ids")] pub read_page_ids:Option<std::sync::Arc<[u64]>>,
    #[serde(default)] pub read_page_set:Option<usize>,pub cow_page_ids:Vec<u64>, pub scratch_pages:usize,
}
fn allocation_inline_ids<'de,D:serde::Deserializer<'de>>(deserializer:D)->std::result::Result<Option<std::sync::Arc<[u64]>>,D::Error> {
    // Absence selects the interned representation; explicit null remains an
    // invalid legacy vector instead of silently becoming an absent field.
    Vec::<u64>::deserialize(deserializer).map(|ids|Some(ids.into()))
}
/// Existing per-set wire bound; legacy inline vectors retain the aggregate bound.
pub(crate) const MAX_ALLOCATION_READ_PAGE_SET_IDS:usize=65536;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllocationGroupItem { pub operation:u64, pub branches:Vec<AllocationBranchItem>,#[serde(default)] pub aligned:bool,
    /// Shared immutable IDs continue into native plans. Sharing grants neither
    /// capacity nor source permission; each branch retains its exact template.
    #[serde(default)] pub read_page_sets:Vec<std::sync::Arc<[u64]>>,
    #[serde(default)] pub persistent_workspace:bool,
    #[serde(default)] pub reuse:Option<crate::global_param::allocation_group::AllocationReuse> }
impl AllocationGroupItem {
    pub(crate) fn resolve_page_sets(mut self)->crate::types::Result<Self> {
        use crate::types::DataFlowError;
        if self.branches.is_empty() || self.branches.len()>crate::types::MAX_MODEL_COMPONENTS
            || self.read_page_sets.len()>self.branches.len() || self.read_page_sets.iter().any(|ids|ids.len()>MAX_ALLOCATION_READ_PAGE_SET_IDS) {
            return Err(DataFlowError::Invalid("allocation read page set bound".into()));
        }
        let mut used=vec![false;self.read_page_sets.len()];
        let reads=self.branches.iter().try_fold(0usize,|total,branch| {
            let count=match (branch.read_page_ids.as_ref(),branch.read_page_set) {
                (Some(ids),None)=>ids.len(),
                (None,Some(index))=>self.read_page_sets.get(index).ok_or_else(||DataFlowError::Invalid("allocation read page set absent".into()))?.len(),
                _=>return Err(DataFlowError::Invalid("allocation requires exactly one read page representation".into())),
            };
            total.checked_add(count).ok_or_else(||DataFlowError::Invalid("allocation read page count overflow".into()))
        })?;
        if reads>1_048_576 {return Err(DataFlowError::Invalid("allocation group page bounds".into()));}
        for branch in &mut self.branches {
            if let Some(index)=branch.read_page_set.take() {
                if branch.read_page_ids.is_some() {return Err(DataFlowError::Invalid("allocation has two read page representations".into()));}
                let ids=self.read_page_sets.get(index).ok_or_else(||DataFlowError::Invalid("allocation read page set absent".into()))?;
                branch.read_page_ids=Some(ids.clone());used[index]=true;
            } else if branch.read_page_ids.is_none() {
                return Err(DataFlowError::Invalid("allocation read page representation absent".into()));
            }
        }
        if used.iter().any(|used|!*used) {return Err(DataFlowError::Invalid("unused allocation read page set".into()));}
        self.read_page_sets.clear();Ok(self)
    }
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerPage {pub resource:String,pub component:String,pub page_id:u64}
/// Repeated wire identity only; each page still resolves to the original
/// registered resource/component and passes native seal admission.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerPageGroup {pub resource:String,pub component:String,pub page_ids:Vec<u64>}
/// Whole-group wire identity sharing one `page_ids` vector across multiple
/// `(resource, component)` targets for atomic one-shot publication.
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerComponentRef {pub resource:String,pub component:String}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerPageSet {pub components:Vec<ProducerComponentRef>,pub page_ids:Vec<u64>}
/// Original publication-fence admission, scoped by the enclosing request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationAdmission {
    pub producer_operation:u64,pub allocation_operation:u64,pub parent_operation:u64,
    pub ranks:Vec<crate::global_param::request_refs::RankSelection>,
    #[serde(default)] pub request_staging:bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerSeal {
    pub producer_operation:u64,
    #[serde(default)] pub pages:Option<Vec<ProducerPage>>,
    #[serde(default)] pub page_groups:Option<Vec<ProducerPageGroup>>,
    #[serde(default)] pub page_set:Option<ProducerPageSet>,
    pub indices:Vec<usize>,
}
impl ProducerSeal {
    pub fn page_count(&self)->crate::types::Result<usize> {
        use crate::types::DataFlowError;
        let modes=usize::from(self.pages.is_some())+usize::from(self.page_groups.is_some())+usize::from(self.page_set.is_some());
        if modes!=1 {
            return Err(DataFlowError::Invalid("producer seal requires exactly one page representation".into()));
        }
        let mut count=self.pages.as_ref().map_or(0,Vec::len);
        for group in self.page_groups.iter().flatten() {
            if group.page_ids.is_empty() {return Err(DataFlowError::Invalid("empty producer page group".into()));}
            count=count.checked_add(group.page_ids.len()).ok_or_else(||DataFlowError::Invalid("producer page group count overflow".into()))?;
        }
        if let Some(set)=&self.page_set {
            if set.components.is_empty() || set.page_ids.is_empty() {
                return Err(DataFlowError::Invalid("empty producer page set".into()));
            }
            let set_count=set.components.len().checked_mul(set.page_ids.len())
                .ok_or_else(||DataFlowError::Invalid("producer page set count overflow".into()))?;
            count=count.checked_add(set_count).ok_or_else(||DataFlowError::Invalid("producer page set count overflow".into()))?;
        }
        if count>crate::global_param::limits::MAX_SEAL_FRAME_PAGES {return Err(DataFlowError::Invalid("native producer seal page bound".into()));}
        Ok(count)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransferItem {
    pub resource:String,pub component:String,pub page_id:u64,pub source:String,pub target:String,
    pub kind:TransferKind,pub retire_source:bool,
    /// Omitted means wait until admission/physical completion or cancellation.
    /// Socket framing and uncertain native completion limits are independent.
    pub queue_timeout_ms:Option<u64>,
}
fn default_staged_stream_id() -> u64 { 1 }

// Internally tagged enums buffer JSON fields before decoding their payload.
// Decode JSON object keys explicitly: serde's buffered value deserializer does
// not perform serde_json's numeric-map-key conversion.
fn deserialize_u64_keyed_u64_map<'de, D>(
    deserializer: D,
) -> std::result::Result<std::collections::BTreeMap<u64, u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct NumericMap;
    impl<'de> serde::de::Visitor<'de> for NumericMap {
        type Value = std::collections::BTreeMap<u64, u64>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a map from canonical u64 keys to u64 values")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> std::result::Result<Self::Value, M::Error> {
            let mut entries = std::collections::BTreeMap::new();
            while let Some((raw_key, value)) = map.next_entry::<String, u64>()? {
                let parsed: u64 = raw_key.parse().map_err(serde::de::Error::custom)?;
                if raw_key != parsed.to_string() {
                    return Err(serde::de::Error::custom("noncanonical u64 map key"));
                }
                if entries.insert(parsed, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate u64 map key"));
                }
            }
            Ok(entries)
        }
    }
    deserializer.deserialize_map(NumericMap)
}

#[derive(Deserialize)]
#[serde(tag="operation", rename_all="snake_case", deny_unknown_fields)]
pub enum TransferRequest {
    SealPublicationLane {owner:OwnerToken,request:u64,context:u64,lane:u32,#[serde(default)] failed:bool},
    FinishPublications {owner:OwnerToken,request:u64,context:u64,expected:Vec<crate::global_param::transfers::PublicationRange>,#[serde(default)] expected_allocations:Vec<crate::global_param::transfers::PublicationAllocationExpectation>,#[serde(default)] failed:bool,#[serde(default)] cancelled:bool},
    PrepareResources {owner:OwnerToken,request:u64,prepare:super::resource_prepare::ResourcePrepareRequest},
    PrepareCheckpointResources {owner:OwnerToken,request:u64,prepare:serde_json::Value,checkpoint:super::resource_prepare::ResourceCheckpointPreparation},
    RegisterCheckpointStaging {owner:OwnerToken,request:u64,stream:u64,declaration:crate::global_param::transfers::CheckpointStagingDeclaration},
    AcquireCheckpointStaging {owner:OwnerToken,request:u64,stream:u64,participant:u32,end:u64},
    CompleteCheckpointStaging {owner:OwnerToken,request:u64,stream:u64,participant:u32,end:u64,hashes:Option<Vec<String>>},
    AuthorizeCheckpointStaging {owner:OwnerToken,request:u64,stream:u64,accepted_end:u64,#[serde(default)] hashes_start:u64,hashes:Vec<String>},
    NextCheckpointStaging {owner:OwnerToken,request:u64,stream:u64},
    ReleaseCheckpointStaging {owner:OwnerToken,request:u64,stream:u64,end:u64},
    CloseCheckpointStaging {owner:OwnerToken,request:u64,stream:u64,accepted_end:Option<u64>,#[serde(default)] abort:bool},
    FinishCheckpointWriter {owner:OwnerToken,request:u64,parameter:String,name:String,chain:String},
    SubmitCheckpointPublication {owner:OwnerToken,request:u64,publication_operation:u64,cleanup_operation:u64,
        parameter:String,name:String,chain:String,expected:Option<u64>,captured:Vec<u64>,
        data:crate::global_param::checkpoint::manifest::CheckpointManifest,
        producer_operations:Vec<u64>,predecessor:Option<u64>,hash_ids:Vec<String>,
        #[serde(default, deserialize_with = "deserialize_u64_keyed_u64_map")] boundary_macro_page_ids:std::collections::BTreeMap<u64,u64>},
    SubmitCheckpointMaterialization {owner:OwnerToken,request:u64,read_operation:u64,receipt_operation:u64,operations:Vec<u64>,fields:Vec<crate::global_param::checkpoint::geometry::CheckpointWriteField>},
    SubmitCheckpointRead {owner:OwnerToken,request:u64,read_operation:u64,cleanup_operation:u64,
        parameter:String,name:String,chain:String,max_end:u64,
        members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,
        other:Vec<crate::global_param::checkpoint::restore::RestoreEvidence>,hash_ids:Vec<String>,
        #[serde(default)] endpoint:Option<crate::global_param::resource_prepare::CheckpointEndpointConstraints>},
    CloseOwner {owner:OwnerToken},
    CancelServingComputation {owner:OwnerToken,request:u64,operation_id:u64},
    SubmitServingComputation {owner:OwnerToken,request:u64,operation_id:u64,plan:crate::global_param::transfers::ComputationPlan},
    ServingComputationPhase {worker:OwnerToken,owner:OwnerToken,request:u64,operation_id:u64,participant:u32,phase:u32,complete:bool,unknown:Option<String>},
    RegisterServing {owner:OwnerToken,request:u64,declaration:crate::global_param::transfers::ServingDeclaration},
    AdmitServingOperation {owner:OwnerToken,request:u64,operation_id:u64,binding:crate::global_param::transfers::ServingBorrow},
    WaitServingDrained {owner:OwnerToken,request:u64,epoch:u64,update_operation:u64},
    BindServingParticipants {owner:OwnerToken,request:u64,workers:Vec<crate::global_param::transfers::ServingParticipant>},
    AbortUnsubmittedServingOperation {owner:OwnerToken,request:u64,operation_id:u64,binding:crate::global_param::transfers::ServingBorrow},
    ServingStatus {owner:OwnerToken,request:u64},
    BeginServingDrain {owner:OwnerToken,request:u64,epoch:u64,update_operation:u64},
    AbortServingDrain {owner:OwnerToken,request:u64,epoch:u64,update_operation:u64},
    BeginRequestChildren {owner:OwnerToken,parent:u64,children:Vec<(u64,String)>},
    BeginRequestChildBatch {owner:OwnerToken,parent:u64,batch:u64,children:Vec<(u64,String)>,#[serde(default)] lifecycle:crate::global_param::transfers::ChildBatchLifecycle},
    BeginRequest {owner:OwnerToken,request:u64,#[serde(default)] allocation_wait_ms:Option<[u64;2]>,#[serde(default)] session:Option<String>,#[serde(default)] name:Option<String>,#[serde(default)] trace:Option<super::observability::TraceContext>},
    SubmitPreload {owner:OwnerToken,request:u64,preload_operation:u64,session:String,target:crate::global_param::transfers::PreloadTarget},
    NotifyStagedPreloadWave {
        owner:OwnerToken,
        request:u64,
        #[serde(default = "default_staged_stream_id")]
        stream_id:u64,
        stage_id:u32,
        total_stages:u32,
        #[serde(default)]
        commit:bool,
        #[serde(default)]
        abort:bool,
        #[serde(default)]
        pages:Vec<crate::global_param::replicas::PageIdentity>,
        /// Compact encoding avoiding `components x page_ids` JSON expansion on
        /// the client hot path: when `pages` is empty and `parameter`/`revision`/
        /// `schema` + `components` + `page_ids` are supplied, the daemon expands
        /// the Cartesian product natively in Rust.
        #[serde(default)]
        parameter:Option<String>,
        #[serde(default)]
        revision:Option<String>,
        #[serde(default)]
        schema:Option<String>,
        #[serde(default)]
        components:Vec<String>,
        #[serde(default)]
        page_ids:Vec<u64>,
        /// Positional source replica lists aligned 1:1 with `pages` (matching
        /// `preload_protocol::Update` wire encoding).
        #[serde(default)]
        sources:Vec<Vec<crate::global_param::metadata::redis::PublishedReplica>>,
        /// Optional physical MM device ordinal of the submitting GPU worker.
        /// When present, pre-publish staged source export only exports branches
        /// resident on that GPU so multi-rank TP/CP workers sharing one MM
        /// never export a peer rank's slot before that peer's CUDA stream fence.
        #[serde(default)]
        device_ordinal:Option<u32>,
        /// Optional logical-page starting index of `page_ids[0]` within the
        /// request's contiguous sequence (`0` when omitted, meaning prefix-aligned).
        /// Enables multi-chunk extend prefills to stream only newly-completed
        /// delta pages without losing exact write-slot alignment.
        #[serde(default)]
        page_offset:Option<usize>,
        /// Optional per-page valid-prefix token bounds `(page_id, valid_tokens, page_size)`
        /// for partial pages (`0 < valid_tokens < page_size`).
        #[serde(default)]
        page_valid_tokens:Vec<(u64, u32, u32)>,
    },
    SubmitPreloadBatchSource {owner:OwnerToken,request:u64,preload_operation:u64,session:String,target:crate::global_param::transfers::PreloadTarget,receiver:crate::service::remote::PreloadAdmission,assignment:crate::global_param::transfers::PreloadSourceAssignment,#[serde(default)] producer:Option<crate::global_param::transfers::PreloadProducer>},
    InstallPreloadBatch {owner:OwnerToken,request:u64,preload_operation:u64,session:String,target:crate::global_param::transfers::PreloadTarget,members:Vec<crate::global_param::transfers::PreloadSourceAssignment>},
    CancelPreload {owner:OwnerToken,request:u64,preload_operation:u64},
    ReleaseMatchedPages {owner:OwnerToken,request:u64,components:Vec<super::global::PrefixComponent>,page_ids:Vec<u64>},
    SubmitPrefixMatch {
        owner:OwnerToken,
        request:u64,
        operation_id:u64,
        components:Vec<super::global::PrefixComponent>,
        page_ids:Vec<u64>,
        #[serde(default)]
        page_size:Option<usize>,
        #[serde(default)]
        tail_valid_tokens:Option<usize>,
        #[serde(default)]
        require_complete:bool,
        #[serde(default)]
        opportunistic_no_wait:bool,
    },
    SubmitReshard {owner:OwnerToken,request:u64,operation_id:u64,sources:Vec<super::global::PageItem>,targets:Vec<super::global::PageItem>},
    SubmitRequest {owner:OwnerToken,request:u64,items:Vec<RequestItem>},
    SubmitAllocation {owner:OwnerToken,request:u64,items:Vec<AllocationItem>},
    SubmitAllocationGroups {owner:OwnerToken,request:u64,items:Vec<AllocationGroupItem>},
    ReleasePreparedAllocation {owner:OwnerToken,request:u64,allocation_operation:u64,#[serde(default)] retire_receipt:bool,#[serde(default)] wait_ms:Option<u64>},
    ReleasePreparedResources {
        owner:OwnerToken,
        request:u64,
        #[serde(default)] snapshot_operations:Vec<u64>,
        #[serde(default)] allocation_operations:Vec<u64>,
        #[serde(default)] retire_receipt:bool,
        #[serde(default)] wait_ms:Option<u64>,
    },
    ReleaseNativeReaders {owner:OwnerToken,request:u64,operations:Vec<u64>,wait_ms:u64},
    CancelResourcePreparation {owner:OwnerToken,request:u64,receipt_operation:u64,#[serde(default)] identity:Option<String>},
    RetireNativeOperations {owner:OwnerToken,request:u64,operations:Vec<u64>},
    PrivateNativeProducerRetired {owner:OwnerToken,request:u64,producer_operation:u64},
    SubmitNativeReader {owner:OwnerToken,request:u64,reader_operation:u64,pages:Vec<super::global::PageItem>},
    SubmitPoolMappings {owner:OwnerToken,request:u64,mappings:Vec<PoolMapping>},
    SealNativeRangesForTransfer {owner:OwnerToken,request:u64,producer_operation:u64},
    SubmitFrozenRemoteSourceV1 {owner:OwnerToken,request:u64,operation_id:u64,producer_operation:u64,
        selections:Vec<FrozenSourceSelection>,allow_device:bool},
    SubmitRetainedRemoteSourceV1 {owner:OwnerToken,request:u64,operation_id:u64,allocation_operation:u64,
        selections:Vec<RetainedSourceSelection>,allow_device:bool},
    WaitFrozenRemoteSourceV1 {owner:OwnerToken,request:u64,operation_id:u64,timeout_ms:u64},
    SubmitNativeProducer {owner:OwnerToken,request:u64,producer_operation:u64,allocation_operation:u64,
        ranks:Vec<crate::global_param::request_refs::RankSelection>,pages:Vec<ProducerPage>,
        #[serde(default)] request_staging:bool,
        #[serde(default)] serving:Option<crate::global_param::transfers::ServingBorrow>,
        #[serde(default)] publication_context:Option<crate::global_param::transfers::PublicationContextLane>},
    SubmitRequestWriterV2 {owner:OwnerToken,request:u64,producer_operation:u64,allocation_operation:u64,
        ranks:Vec<crate::global_param::request_refs::RankSelection>,#[serde(default)] request_staging:bool,#[serde(default)] publication_delegate:Option<u32>},
    RequestWriterDelegateV1 {owner:OwnerToken,request:u64,producer_operation:u64},
    SubmitPublicationFenceV1 {owner:OwnerToken,request:u64,producer_operation:u64,allocation_operation:u64,parent_operation:u64,
        ranks:Vec<crate::global_param::request_refs::RankSelection>,#[serde(default)] request_staging:bool,
        /// All component accesses on each rank/device are joined before its
        /// one completion record. Does not grant tensor views or page authority.
        #[serde(default)] joined_completion:bool,
        #[serde(default)] serving:Option<crate::global_param::transfers::ServingBorrow>,
        #[serde(default)] publication_context:Option<crate::global_param::transfers::PublicationContextLane>},
    ValidatePublicationFenceV1 {owner:OwnerToken,request:u64,allocation_operation:u64,parent_operation:u64,
        child_operation:u64,participants:Vec<crate::global_param::request_refs::RankComponent>},
    SealNativeProducer {owner:OwnerToken,request:u64,producer_operation:u64,pages:Vec<ProducerPage>,#[serde(default)] indices:Option<Vec<usize>>,#[serde(default)] retire_private:bool},
    SealNativeProducerBatch {owner:OwnerToken,request:u64,items:Vec<ProducerSeal>,#[serde(default)] admissions:Vec<PublicationAdmission>},
    SubmitContextPublication {owner:OwnerToken,request:u64,context:u64,lane:u32,allocation_operation:u64,group_operation:u64,
        selections:Vec<crate::global_param::request_refs::RankSelection>,#[serde(default)] pages:Vec<ProducerPage>,#[serde(default)] page_set:Option<ProducerPageSet>,actual_start:u64,actual_end:u64,#[serde(default)] freeze:bool,#[serde(default)] local_only_pages:Vec<u64>},
    CollectNativeProducers {owner:OwnerToken,request:u64,group_operation:u64,allocation_operation:u64,producer_operations:Vec<u64>},
    PollRequest {owner:OwnerToken,request:u64,#[serde(default)] operation_id:Option<u64>,#[serde(default)] operation_ids:Option<Vec<u64>>,#[serde(default)] native_completion:bool},
    InterruptRequestCapacityWaits {owner:OwnerToken,request:u64},
    CancelRequest {owner:OwnerToken,request:u64},
    ReleaseRequest {
        owner:OwnerToken,
        request:u64,
        #[serde(default)] child:Option<crate::global_param::transfers::RequestChildRelease>,
        #[serde(default)] verify_global_integrity:bool,
    },
    Submit {resource:String,component:String,page_id:u64,source:String,target:String,
        kind:TransferKind,retire_source:bool,queue_timeout_ms:Option<u64>},
    SubmitBatch {items:Vec<TransferItem>},
    StatusBatch {tokens:Vec<TransferToken>},
    CancelBatch {tokens:Vec<TransferToken>},
    ForgetBatch {tokens:Vec<TransferToken>},
    Status {token:TransferToken},
    Cancel {token:TransferToken},
    Forget {token:TransferToken},
}

/// Copy into an existing request writer; this interface cannot allocate slots.
#[derive(Serialize,Deserialize)]
#[serde(tag="source", content="plan", rename_all="snake_case", deny_unknown_fields)]
pub enum RequestCopy {
    Published(RequestLandingPlan),
    Frozen(FrozenRequestLandingPlan),
}

#[cfg(test)]
mod producer_seal_wire_tests {
    use super::*;
    #[test]
    fn grouped_seal_retains_legacy_shape_order_bounds_and_rejects_ambiguity() {
        let item=|fields:serde_json::Value|->ProducerSeal {serde_json::from_value(fields).unwrap()};
        let old=item(serde_json::json!({"producer_operation":2,"pages":[{"resource":"r","component":"a","page_id":u64::MAX}],"indices":[0]}));
        assert_eq!(old.page_count().unwrap(),1);
        let groups=vec![ProducerPageGroup {resource:"资源".into(),component:"a".into(),page_ids:vec![u64::MAX,0,9]},
            ProducerPageGroup {resource:"资源".into(),component:"b".into(),page_ids:vec![9,0]}];
        let new=item(serde_json::json!({"producer_operation":2,"page_groups":groups,"indices":[0,1,2,3,4]}));
        assert_eq!(new.page_count().unwrap(),5);
        assert_eq!(new.page_groups.unwrap()[0].page_ids,vec![u64::MAX,0,9]);
        for fields in [serde_json::json!({"producer_operation":2,"indices":[]}),
            serde_json::json!({"producer_operation":2,"pages":[],"page_groups":[],"indices":[]}),
            serde_json::json!({"producer_operation":2,"page_groups":[{"resource":"r","component":"a","page_ids":[]}],"indices":[]}),
            serde_json::json!({"producer_operation":2,"page_groups":[{"resource":"r","component":"a","page_ids":vec![1;crate::global_param::limits::MAX_SEAL_FRAME_PAGES+1]}],"indices":[]})] {
            assert!(item(fields).page_count().is_err());
        }
        assert_eq!(item(serde_json::json!({"producer_operation":2,"pages":[],"indices":[]})).page_count().unwrap(),0);
        assert!(serde_json::from_value::<ProducerSeal>(serde_json::json!({"producer_operation":2,"page_groups":[{"resource":"r","component":"a","page_ids":[1],"ignored":true}],"indices":[0]})).is_err());
        let page_set=ProducerPageSet {
            components:vec![
                ProducerComponentRef {resource:"r".into(),component:"l0".into()},
                ProducerComponentRef {resource:"r".into(),component:"l1".into()},
            ],
            page_ids:vec![10,20,30],
        };
        let compact=item(serde_json::json!({"producer_operation":3,"page_set":page_set,"indices":[0,1,2,3,4,5]}));
        assert_eq!(compact.page_count().unwrap(),6);
        for bad in [
            serde_json::json!({"producer_operation":3,"page_set":{"components":[],"page_ids":[1]},"indices":[]}),
            serde_json::json!({"producer_operation":3,"page_set":{"components":[{"resource":"r","component":"l0"}],"page_ids":[]},"indices":[]}),
            serde_json::json!({"producer_operation":3,"pages":[],"page_set":{"components":[{"resource":"r","component":"l0"}],"page_ids":[1]},"indices":[0]}),
            serde_json::json!({"producer_operation":3,"page_groups":[{"resource":"r","component":"l0","page_ids":[1]}],"page_set":{"components":[{"resource":"r","component":"l0"}],"page_ids":[1]},"indices":[0]}),
        ] {
            assert!(item(bad).page_count().is_err());
        }
    }
}


#[cfg(test)]
mod allocation_page_set_tests {
    use super::*;
    use serde_json::{json,Value};
    fn branch(index:usize,ids:Option<Vec<u64>>,set:Option<usize>)->Value {
        let mut value=json!({"branch":index,"resource":format!("resource-{index}"),"component":format!("component-{index}"),
            "source":format!("source-{index}"),"target":format!("target-{index}"),"cow_page_ids":[19],"scratch_pages":3});
        if let Some(ids)=ids {value["read_page_ids"]=json!(ids);}
        if let Some(set)=set {value["read_page_set"]=json!(set);}
        value
    }
    fn resolve(value:Value)->crate::types::Result<AllocationGroupItem> {
        serde_json::from_value::<AllocationGroupItem>(value).map_err(|e|crate::types::DataFlowError::Invalid(e.to_string()))?.resolve_page_sets()
    }
    #[test]
    fn allocation_page_sets_preserve_order_duplicates_and_independent_branches() {
        let mut wire=json!({"operation":7,"read_page_sets":[[u64::MAX,5,5],[]],
            "branches":[branch(9,None,Some(0)),branch(2,Some(vec![17]),None),branch(4,None,Some(0)),branch(3,None,Some(1))]});
        wire["branches"][2]["cow_page_ids"]=json!([8,9]);
        let resolved=resolve(wire).unwrap();
        assert_eq!(resolved.branches.iter().map(|b|b.branch).collect::<Vec<_>>(),vec![9,2,4,3]);
        assert_eq!(resolved.branches[0].read_page_ids.as_deref(),Some([u64::MAX,5,5].as_slice()));
        assert_eq!(resolved.branches[2].read_page_ids,resolved.branches[0].read_page_ids);
        assert_eq!(resolved.branches[2].cow_page_ids,vec![8,9]);
        assert_eq!(resolved.branches[1].resource,"resource-2");assert_eq!(resolved.branches[1].target,"target-2");
        assert_eq!(resolved.branches[3].read_page_ids.as_deref(),Some([].as_slice()));
        assert!(std::sync::Arc::ptr_eq(resolved.branches[0].read_page_ids.as_ref().unwrap(),resolved.branches[2].read_page_ids.as_ref().unwrap()));
    }
    #[test]
    fn allocation_page_sets_reject_ambiguous_missing_out_of_bounds_and_unknown_fields() {
        for wire in [
            json!({"operation":7,"branches":[branch(0,None,None)]}),
            json!({"operation":7,"branches":[branch(0,Some(vec![]),Some(0))],"read_page_sets":[[1]]}),
            json!({"operation":7,"branches":[branch(0,None,Some(1))],"read_page_sets":[[1]]}),
            json!({"operation":7,"branches":[branch(0,Some(vec![]),None)],"read_page_sets":[[1]]}),
            json!({"operation":7,"branches":[branch(0,None,Some(0))],"read_page_sets":[vec![1;65537]]}),
        ] {assert!(resolve(wire).is_err());}
        let mut null=json!({"operation":7,"branches":[branch(0,None,Some(0))],"read_page_sets":[[1]]});
        null["branches"][0]["read_page_ids"]=Value::Null;assert!(resolve(null).is_err());
        let mut extra=json!({"operation":7,"branches":[branch(0,Some(vec![]),None)]});
        extra["branches"][0]["unexpected"]=json!(true);assert!(resolve(extra).is_err());
        let branches=(0..17).map(|index|branch(index,None,Some(0))).collect::<Vec<_>>();
        assert!(resolve(json!({"operation":7,"branches":branches,"read_page_sets":[vec![1;65536]]})).is_err());
    }
    #[test]
    #[ignore="explicit allocation wire local cost experiment"]
    fn allocation_page_sets_local_cost() {
        use std::time::Instant;
        let ids=(0..960u64).map(|id|id.wrapping_mul(6364136223846793005).wrapping_add(1)).collect::<Vec<_>>();
        let run=|compact:bool| {
            let at=Instant::now();let mut bytes=0;
            for _ in 0..32 {
                let wire=if compact {
                    let (sets,indices)=crate::sdk::allocation_result::intern_read_page_sets((0..27).map(|_|ids.as_slice()));
                    json!({"operation":7,"branches":indices.into_iter().enumerate().map(|(index,set)|branch(index,None,Some(set))).collect::<Vec<_>>(),"read_page_sets":sets})
                } else {json!({"operation":7,"branches":(0..27).map(|index|branch(index,Some(ids.clone()),None)).collect::<Vec<_>>()})};
                let encoded=serde_json::to_vec(&wire).unwrap();bytes=encoded.len();
                let decoded:AllocationGroupItem=serde_json::from_slice(&encoded).unwrap();
                let resolved=decoded.resolve_page_sets().unwrap();
                assert_eq!(resolved.branches[26].read_page_ids.as_deref().unwrap(),ids.as_slice());
                std::hint::black_box(resolved);
            }
            (at.elapsed().as_secs_f64()*1000.0/32.0,bytes)
        };
        for round in 0..7 {
            let (a,b)=if round%2==0 {(run(false),run(true))} else {let b=run(true);(run(false),b)};
            eprintln!("allocation_wire round={round} inline_ms={:.6} compact_ms={:.6} inline_bytes={} compact_bytes={}",a.0,b.0,a.1,b.1);
        }
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextPublicationSelection {
    pub owner:OwnerToken,pub request:u64,pub context:u64,pub lane:u32,
    pub allocation_operation:Option<u64>,
    pub selections:Vec<crate::global_param::request_refs::RankSelection>,pub pages:Vec<ProducerPage>,
    pub actual_start:u64,pub actual_end:u64,
}

#[cfg(test)]
mod checkpoint_publication_wire_tests {
    use super::*;
    use serde_json::json;

    fn checkpoint_request_json(boundary_macro_page_ids: serde_json::Value) -> serde_json::Value {
        json!({
            "operation": "submit_checkpoint_publication",
            "owner": { "epoch": 1, "id": 2 },
            "request": 3,
            "publication_operation": 4,
            "cleanup_operation": 5,
            "parameter": "sequence_checkpoint",
            "name": "session-1",
            "chain": "state",
            "expected": null,
            "captured": [64],
            "data": {
                "contract": {
                    "members": [],
                    "policy": { "kind": "interval_checkpoints", "stride": 64, "save_terminal": true },
                    "lookahead": 0
                },
                "accepted_end": 64,
                "records": []
            },
            "producer_operations": [],
            "predecessor": null,
            "hash_ids": [],
            "boundary_macro_page_ids": boundary_macro_page_ids
        })
    }

    #[test]
    fn tagged_checkpoint_publication_decodes_boundary_macro_page_ids() {
        let payload = checkpoint_request_json(json!({"64": 9001, "128": u64::MAX}));
        let encoded = serde_json::to_vec(&payload).unwrap();
        for decoded in [
            serde_json::from_slice::<TransferRequest>(&encoded).unwrap(),
            serde_json::from_value::<TransferRequest>(payload).unwrap(),
        ] {
            match decoded {
                TransferRequest::SubmitCheckpointPublication { boundary_macro_page_ids, .. } => {
                    assert_eq!(boundary_macro_page_ids.get(&64), Some(&9001));
                    assert_eq!(boundary_macro_page_ids.get(&128), Some(&u64::MAX));
                    assert_eq!(boundary_macro_page_ids.len(), 2);
                }
                _ => panic!("unexpected TransferRequest variant"),
            }
        }
        assert!(serde_json::from_value::<TransferRequest>(checkpoint_request_json(json!({"064": 1}))).is_err());
        assert!(serde_json::from_value::<TransferRequest>(checkpoint_request_json(json!({"abc": 1}))).is_err());
    }
}
