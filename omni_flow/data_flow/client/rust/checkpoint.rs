//! Minimal-state writes use ordinary global allocation/producer capabilities.
//! Host pages can use the registered global tier routes without schema-specific
//! eviction or a second cache. Callers retain source tensors through write().
use super::RpcClient;
use crate::{types::{DataFlowError,Result},lifecycle::OwnerToken,
    global_param::request_refs::RankComponent,memory::ExternalTensorRead};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{sync::Arc,time::Duration};
#[path="checkpoint_projection.rs"] mod projection;
pub use crate::global_param::checkpoint::geometry::{StatePartition,StateRange};

pub use crate::global_param::checkpoint::geometry::{CheckpointWriteField,CheckpointSegment,CheckpointFieldStorage};
use crate::global_param::checkpoint::geometry::checkpoint_load_plan;

const PACKED_BLOCK_MAX_BYTES: usize = 128 * 1024 * 1024;
const PACKED_FIELD_ALIGNMENT: usize = 64;

struct PhysicalBlock {
    resource: String,
    component: String,
    pool: String,
    rank: u32,
    physical_bytes: usize,
    segment_count: usize,
    field_indices: Vec<usize>,
    packed_ranges: Vec<(usize, usize)>,
}

fn group_physical_blocks(fields: &[CheckpointWriteField]) -> Result<Vec<PhysicalBlock>> {
    let mut blocks: Vec<PhysicalBlock> = Vec::new();
    for (idx, field) in fields.iter().enumerate() {
        let segments = field.segments();
        let physical_bytes = field.physical_bytes();
        let is_packed_subslice = segments.len() == 1 && segments[0].bytes < physical_bytes;
        if is_packed_subslice {
            let range = (segments[0].offset, segments[0].offset + segments[0].bytes);
            if let Some(block) = blocks.iter_mut().find(|b| {
                b.resource == field.resource
                    && b.component == field.component
                    && b.pool == field.pool
                    && b.rank == field.key.rank
                    && b.physical_bytes == physical_bytes
                    && b.segment_count == 1
                    && !b.packed_ranges.is_empty()
                    && b.packed_ranges.iter().all(|&(s, e)| range.1 <= s || range.0 >= e)
            }) {
                block.field_indices.push(idx);
                block.packed_ranges.push(range);
                continue;
            }
            blocks.push(PhysicalBlock {
                resource: field.resource.clone(),
                component: field.component.clone(),
                pool: field.pool.clone(),
                rank: field.key.rank,
                physical_bytes,
                segment_count: 1,
                field_indices: vec![idx],
                packed_ranges: vec![range],
            });
        } else {
            blocks.push(PhysicalBlock {
                resource: field.resource.clone(),
                component: field.component.clone(),
                pool: field.pool.clone(),
                rank: field.key.rank,
                physical_bytes,
                segment_count: segments.len(),
                field_indices: vec![idx],
                packed_ranges: Vec::new(),
            });
        }
    }
    Ok(blocks)
}

pub struct NativeCheckpointWrite {
    client:Arc<RpcClient>,owner:OwnerToken,request:u64,
    pub allocation:u64,pub producer:u64,pub end:u64,capture:u64,
    fields:Vec<CheckpointWriteField>,
    blocks:Vec<PhysicalBlock>,
}
impl NativeCheckpointWrite {
    /// Pools and one-state page geometry are registered at startup. `bytes`
    /// describes the actual restore payload, never the engine's scratch arena.
    pub async fn prepare(client:Arc<RpcClient>,request:u64,end:u64,
        fields:Vec<CheckpointWriteField>,capture:u64)->Result<Self> {
        if end==0 || fields.is_empty() || fields.len()>4095 {
            return Err(DataFlowError::Invalid("checkpoint write field/endpoint bound".into()));
        }
        let mut keys=std::collections::BTreeSet::new();
        for field in &fields {
            field.validate_storage()?;
            if field.partition.is_some() || field.bytes==0 || field.resource.is_empty() || field.component.is_empty()
                || field.pool.is_empty() || !keys.insert(field.key.clone()) {
                return Err(DataFlowError::Invalid("checkpoint write field declaration".into()));
            }
        }
        let blocks = group_physical_blocks(&fields)?;
        if blocks.is_empty() || blocks.len() > crate::types::MAX_MODEL_COMPONENTS {
            return Err(DataFlowError::Invalid("checkpoint write physical block bound".into()));
        }
        let owner=client.owner()?;
        let allocation=client.next_operation_id(request)?;
        let producer=client.next_operation_id(request)?;
        let branches=blocks.iter().enumerate().map(|(index,block)|json!({"branch":index,
            "resource":block.resource,"component":block.component,"source":block.pool,"target":block.pool,
            "read_page_ids":[],"cow_page_ids":[],"scratch_pages":block.segment_count})).collect::<Vec<_>>();
        let aligned = blocks.len() > 1
            && blocks.iter().all(|b| b.field_indices.len() == 1 && fields[b.field_indices[0]].storage.is_none() && b.segment_count == 1)
            && blocks.iter().map(|b| b.pool.as_str()).collect::<std::collections::HashSet<_>>().len() == blocks.len();
        client.call_async(json!({"method":"transfer","request":{"operation":"submit_allocation_groups",
            "owner":owner,"request":request,"items":[{"operation":allocation,"branches":branches,"aligned":aligned}]}})).await?;
        super::operations::wait_native_completion_async(&client,owner,request,allocation).await?;
        Ok(Self {client,owner,request,allocation,producer,end,capture,fields,blocks})
    }
    /// All source geometry is checked before opening a writer. Copy completion
    /// and every native grant close are joined even if another field fails.
    pub async fn write(self,sources:Vec<&mut ExternalTensorRead>)->Result<Value> {
        if sources.len()!=self.fields.len() || sources.iter().zip(&self.fields).any(|(source,field)|
            source.bytes()!=field.bytes || source.spec().dtype!=field.spec.dtype || source.spec().shape!=field.spec.shape) {
            return Err(DataFlowError::Invalid("checkpoint source coverage".into()));
        }
        let groups=sources.into_iter().map(|source|{let bytes=source.bytes();vec![(source,vec![projection::ByteSpan {offset:0,bytes}])]}).collect();
        self.write_groups(groups,None).await
    }
    async fn write_groups(
        self,
        sources:Vec<Vec<(&mut ExternalTensorRead,Vec<projection::ByteSpan>)>>,
        pool_owner:Option<Arc<super::pool_owner::NativePoolRegistry>>,
    )->Result<Value> {
        let ranks=self.blocks.iter().enumerate().map(|(index,block)|json!({
            "participant":RankComponent {rank:block.rank,component:index as u32},"branch":index,"indices":(0..block.segment_count).collect::<Vec<_>>()})).collect::<Vec<_>>();
        let mut pages=Vec::new();
        for block in &self.blocks {for segment in 0..block.segment_count {
            // Segment identity belongs to the same immutable capture; each field
            // may own a different number of fixed blocks.
            let digest=blake3::hash(&serde_json::to_vec(&(self.owner,self.request,self.capture,self.end,segment))?);
            let page_id=u64::from_le_bytes(digest.as_bytes()[..8].try_into().unwrap());
            pages.push(json!({"resource":block.resource,"component":block.component,"page_id":page_id}));
        }}
        self.client.call_async(json!({"method":"transfer","request":{"operation":"submit_native_producer",
            "owner":self.owner,"request":self.request,"producer_operation":self.producer,
            "allocation_operation":self.allocation,"ranks":ranks,"pages":[],"request_staging":false}})).await?;
        let this=&self;
        let pool_owner_ref=&pool_owner;
        let attaching=self.blocks.iter().enumerate().map(|(index,block)|async move {
            let retained=match pool_owner_ref {
                Some(registry)=>match registry.mapping(&block.pool,None).await {
                    Ok(owner)=>owner.borrow_host().await.ok(),
                    Err(_)=>None,
                },
                None=>None,
            };
            let grant=unsafe {super::host::attach_with_mapping_async(this.client.socket(),&crate::service::protocol::HostAttach {
                host:true,owner:this.owner,request:this.request,operation:this.producer,
                participant:RankComponent {rank:block.rank,component:index as u32}},Duration::from_secs(30),retained).await}?;
            Ok::<_,DataFlowError>((index,grant))
        }).collect::<Vec<_>>();
        let mut grants=Vec::new();let mut failure=None;
        for result in omni_native_runtime::task::collect_bounded(attaching,std::num::NonZeroUsize::new(16).unwrap()).await {
            match result {Ok(grant)=>grants.push(grant),Err(error)=>{failure.get_or_insert(error);}}
        }
        grants.sort_by_key(|(index,_)|*index);
        if failure.is_none() {
            // Validate all mapped destinations before the first write. MM's
            // fixed block size is independent from the semantic payload.
            for (index,grant) in &grants {
                match unsafe {grant.views()} {
                    Ok(views) if !grant.read_only() && views.len()==self.blocks[*index].segment_count && views.iter().all(|view|view.bytes==self.blocks[*index].physical_bytes)=>{},
                    Ok(_)=>{failure.get_or_insert(DataFlowError::Invalid("checkpoint registered page geometry".into()));},
                    Err(error)=>{failure.get_or_insert(error);},
                }
            }
        }
        if failure.is_none() {
            let fields=&self.fields;
            let blocks=&self.blocks;
            let mut source_slots: Vec<Option<Vec<(&mut ExternalTensorRead, Vec<projection::ByteSpan>)>>> =
                sources.into_iter().map(Some).collect();
            let mut planned: Vec<(&mut ExternalTensorRead, Vec<crate::memory::HostView>)> = Vec::new();
            let mut zero_holes: Vec<crate::memory::HostView> = Vec::new();
            let plan_result: Result<()> = (|| unsafe {
                for (block_idx, grant) in &grants {
                    let views = grant.views()?;
                    let block = &blocks[*block_idx];
                    let mut covered: Vec<Vec<(usize, usize)>> = vec![Vec::new(); views.len()];
                    for &field_idx in &block.field_indices {
                        let field_sources = source_slots[field_idx]
                            .take()
                            .ok_or_else(|| DataFlowError::Invalid("duplicate checkpoint source field".into()))?;
                        for (source, spans) in field_sources {
                            let segments = projection::project_segments(&fields[field_idx], &spans)?;
                            let mut slices = Vec::with_capacity(segments.len());
                            for (seg_idx, offset, bytes) in segments {
                                covered[seg_idx].push((offset, offset + bytes));
                                slices.push(crate::memory::HostView {
                                    address: views[seg_idx].address + offset,
                                    bytes,
                                });
                            }
                            planned.push((source, slices));
                        }
                    }
                    for (view, mut ranges) in views.iter().zip(covered) {
                        if ranges.len() == 1 && ranges[0] == (0, view.bytes) {
                            continue;
                        }
                        ranges.sort_unstable_by_key(|&(start, _)| start);
                        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
                            return Err(DataFlowError::Invalid("overlapping packed checkpoint fields".into()));
                        }
                        let mut cursor = 0usize;
                        for (start, end) in ranges {
                            if start > cursor {
                                zero_holes.push(crate::memory::HostView {
                                    address: view.address + cursor,
                                    bytes: start - cursor,
                                });
                            }
                            cursor = cursor.max(end);
                        }
                        if cursor < view.bytes {
                            zero_holes.push(crate::memory::HostView {
                                address: view.address + cursor,
                                bytes: view.bytes - cursor,
                            });
                        }
                    }
                }
                Ok(())
            })();
            match plan_result {
                Ok(()) => {
                    let mut batch: Vec<(&mut ExternalTensorRead, &[crate::memory::HostView])> = planned
                        .iter_mut()
                        .map(|(source, slices)| (&mut **source, slices.as_slice()))
                        .collect();
                    if let Err(error) = unsafe { ExternalTensorRead::copy_to_host_batch(&mut batch, &zero_holes).await } {
                        failure.get_or_insert(error);
                    }
                }
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        // On failure mark the original request before exposing closed writers:
        // incomplete bytes must never become a public ready cache page.
        if failure.is_some() {
            if let Err(error)=self.client.call_async(json!({"method":"transfer","request":{
                "operation":"cancel_request","owner":self.owner,"request":self.request}})).await {
                // Closing with D would authorize partially copied bytes if
                // cancellation was not confirmed. Drop the unacknowledged
                // grants: the canonical producer quarantines unknown EOF.
                return Err(DataFlowError::Quarantined(format!("checkpoint copy failed and cancellation is unconfirmed: {error}")));
            }
        }
        let closing=grants.into_iter().map(|(_,mut grant)|async move {
            unsafe {grant.close_async().await}
        }).collect::<Vec<_>>();
        for result in omni_native_runtime::task::collect_bounded(closing,std::num::NonZeroUsize::new(16).unwrap()).await {
            if let Err(error)=result {failure.get_or_insert(error);}
        }
        if let Some(error)=failure {return Err(error);}
        self.client.call_async(json!({"method":"transfer","request":{"operation":"seal_native_producer",
            "owner":self.owner,"request":self.request,"producer_operation":self.producer,"pages":pages}})).await?;
        let result=super::operations::wait_async(&self.client,self.owner,self.request,self.producer).await?;
        if result["state"]!="native_produced" {return Err(DataFlowError::Stale("checkpoint producer receipt".into()));}
        // Producer leases survive allocation retirement and are borrowed again
        // by the native publication job; no pointer escapes into metadata.
        self.client.release_prepared_allocation_async(self.owner,self.request,self.allocation,true).await?;
        let block_pages = result["pages"]
            .as_array()
            .ok_or_else(|| DataFlowError::Invalid("checkpoint producer pages absent".into()))?;
        let mut block_page_slices: Vec<&[Value]> = Vec::with_capacity(self.blocks.len());
        let mut cursor = 0usize;
        for block in &self.blocks {
            let stop = cursor
                .checked_add(block.segment_count)
                .filter(|&s| s <= block_pages.len())
                .ok_or_else(|| DataFlowError::Invalid("checkpoint block page count mismatch".into()))?;
            block_page_slices.push(&block_pages[cursor..stop]);
            cursor = stop;
        }
        let mut field_to_block = vec![0usize; self.fields.len()];
        for (block_idx, block) in self.blocks.iter().enumerate() {
            for &field_idx in &block.field_indices {
                field_to_block[field_idx] = block_idx;
            }
        }
        let mut expanded_pages = Vec::new();
        for field_idx in 0..self.fields.len() {
            expanded_pages.extend(block_page_slices[field_to_block[field_idx]].iter().cloned());
        }
        Ok(json!({"end":self.end,"producer_operation":self.producer,"fields":self.fields,"pages":expanded_pages}))
    }
}

/// A capture may exceed the daemon's per-operation component limit (e.g. TP).
/// Every shard remains owned by one request; only their joint receipt publishes.
pub async fn write_checkpoint(client:Arc<RpcClient>,request:u64,end:u64,
    fields:Vec<CheckpointWriteField>,sources:Vec<&mut ExternalTensorRead>)->Result<Value> {
    write_checkpoint_mapped(client,None,request,end,fields,sources).await
}
/// Same immutable checkpoint capture using process-retained Host pool mappings
/// when supplied, avoiding per-request `mmap`/`munmap` TLB shootdowns.
pub async fn write_checkpoint_mapped(
    client:Arc<RpcClient>,
    pool_owner:Option<Arc<super::pool_owner::NativePoolRegistry>>,
    request:u64,end:u64,
    fields:Vec<CheckpointWriteField>,sources:Vec<&mut ExternalTensorRead>)->Result<Value> {
    if fields.is_empty() || fields.len()>4095 || sources.len()!=fields.len()
        || sources.iter().zip(&fields).any(|(source,field)|source.bytes()!=field.bytes || source.spec().dtype!=field.spec.dtype || source.spec().shape!=field.spec.shape) {
        return Err(DataFlowError::Invalid("checkpoint source schema/coverage".into()));
    }
    let mut keys=std::collections::BTreeSet::new();
    if fields.iter().any(|field|!keys.insert(field.key.clone()) || field.bytes==0) {
        return Err(DataFlowError::Invalid("checkpoint duplicate/empty field".into()));
    }
    let groups=projection::group_fields(&fields)?;
    let mut remaining=sources.into_iter().map(Some).collect::<Vec<_>>();
    let mut source_groups=Vec::new();
    for (_,indices) in &groups {
        source_groups.push(indices.iter().map(|index|Ok((remaining[*index].take().unwrap(),fields[*index].spans()?)))
            .collect::<Result<Vec<_>>>()?);
    }
    let fields=groups.into_iter().map(|(field,_)|field).collect::<Vec<_>>();
    let capture=client.next_operation_id(request)?;
    let all_blocks = group_physical_blocks(&fields)?;
    let has_explicit_arena = fields.iter().any(|f| {
        f.storage.is_some()
            && !(f.segments().len() == 1 && f.segments()[0].bytes < f.physical_bytes())
    });
    if has_explicit_arena && (all_blocks.len() > crate::types::MAX_MODEL_COMPONENTS || fields.iter().any(|f| f.storage.is_none())) {
        return Err(DataFlowError::Invalid("arena capture requires one atomic native component group".into()));
    }
    for field in &fields {
        field.validate_storage()?;
    }
    let mut block_chunks: Vec<&[PhysicalBlock]> = Vec::new();
    let mut start = 0usize;
    let mut seg_total = 0usize;
    for (idx, block) in all_blocks.iter().enumerate() {
        if idx > start
            && !has_explicit_arena
            && (idx - start == crate::types::MAX_MODEL_COMPONENTS || seg_total + block.segment_count > 256)
        {
            block_chunks.push(&all_blocks[start..idx]);
            start = idx;
            seg_total = 0;
        }
        seg_total += block.segment_count;
    }
    block_chunks.push(&all_blocks[start..]);
    let mut source_slots: Vec<Option<Vec<(&mut ExternalTensorRead, Vec<projection::ByteSpan>)>>> =
        source_groups.into_iter().map(Some).collect();
    let mut ordered_fields = Vec::with_capacity(fields.len());
    let mut pages=Vec::new();let mut producers=Vec::new();
    for chunk in block_chunks {
        let mut chunk_fields = Vec::new();
        let mut chunk_sources = Vec::new();
        for block in chunk {
            for &field_idx in &block.field_indices {
                chunk_fields.push(fields[field_idx].clone());
                chunk_sources.push(
                    source_slots[field_idx]
                        .take()
                        .ok_or_else(|| DataFlowError::Invalid("checkpoint chunk source missing".into()))?,
                );
            }
        }
        ordered_fields.extend(chunk_fields.iter().cloned());
        let writer=NativeCheckpointWrite::prepare(client.clone(),request,end,chunk_fields,capture).await?;
        let receipt=writer.write_groups(chunk_sources,pool_owner.clone()).await?;
        producers.push(receipt["producer_operation"].clone());
        pages.extend(receipt["pages"].as_array().ok_or_else(||DataFlowError::Invalid("checkpoint shard receipt".into()))?.iter().cloned());
    }
    Ok(json!({"end":end,"producer_operations":producers,"fields":ordered_fields,"pages":pages}))
}

/// Read tokens belong to the original request and its mandatory native cleanup.
/// The returned pages remain pinned until that request's physical consumers drain.
pub async fn read_checkpoint(client:&RpcClient,request:u64,parameter:&str,name:&str,chain:&str,max_end:u64,
    members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,
    other:Vec<crate::global_param::checkpoint::restore::RestoreEvidence>,hash_ids:impl AsRef<[String]>+Send)->Result<Value> {
    read_checkpoint_declared(client,request,parameter,name,chain,max_end,members,other,hash_ids,None).await
}
async fn read_checkpoint_declared(client:&RpcClient,request:u64,parameter:&str,name:&str,chain:&str,max_end:u64,
    members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,
    other:Vec<crate::global_param::checkpoint::restore::RestoreEvidence>,hash_ids:impl AsRef<[String]>+Send,
    endpoint:Option<crate::global_param::resource_prepare::CheckpointEndpointConstraints>)->Result<Value> {
    let operation=client.next_operation_id(request)?;let cleanup=client.next_operation_id(request)?;
    let owner=client.owner()?;
    client.call_async(json!({"method":"transfer","request":{"operation":"submit_checkpoint_read",
        "owner":owner,"request":request,"read_operation":operation,"cleanup_operation":cleanup,
        "parameter":parameter,"name":name,"chain":chain,"max_end":max_end,"members":members,"other":other,"hash_ids":hash_ids.as_ref(),"endpoint":endpoint}})).await?;
    let result=super::operations::wait_async(client,owner,request,operation).await?;
    if result["state"]!="native_operation" || result["receipt"]["kind"]!="checkpoint_read" {
        return Err(DataFlowError::Stale("checkpoint read receipt".into()));
    }
    let mut receipt=result["receipt"].clone();
    receipt["read_operation"]=json!(operation);
    Ok(receipt)
}

fn deserialize_u64_key_map<'de, D>(
    deserializer: D,
) -> std::result::Result<std::collections::BTreeMap<u64, u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct MapVisitor;
    impl<'de> serde::de::Visitor<'de> for MapVisitor {
        type Value = std::collections::BTreeMap<u64, u64>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a map from u64 (or decimal string) keys to u64 values")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            #[derive(Deserialize)]
            #[serde(untagged)]
            enum Key {
                Num(u64),
                Str(String),
            }
            let mut out = std::collections::BTreeMap::new();
            while let Some((key, val)) = map.next_entry::<Key, u64>()? {
                let parsed = match key {
                    Key::Num(n) => n,
                    Key::Str(s) => {
                        let n = s.parse::<u64>().map_err(serde::de::Error::custom)?;
                        if s != n.to_string() {
                            return Err(serde::de::Error::custom("noncanonical u64 map key"));
                        }
                        n
                    }
                };
                if out.insert(parsed, val).is_some() {
                    return Err(serde::de::Error::custom("duplicate u64 map key"));
                }
            }
            Ok(out)
        }
    }
    deserializer.deserialize_map(MapVisitor)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointPublication {
    pub parameter:String,pub name:String,pub chain:String,
    pub policy:crate::global_param::checkpoint::retention::RetentionPolicy,
    pub accepted_end:u64,pub expected:Option<u64>,pub predecessor:Option<u64>,pub hash_ids:Vec<String>,
    /// Optional caller-supplied mapping `end_tokens -> boundary_macro_page_id`
    /// derived from the KV content chain (avoids re-parsing hash_ids and supports
    /// non-integer / multimodal / salted / lookahead KV page identities).
    #[serde(default, deserialize_with = "deserialize_u64_key_map")]
    pub boundary_macro_page_ids:std::collections::BTreeMap<u64,u64>,
    /// Completed original native writer receipts, not caller-generated ready flags.
    pub writes:Vec<CheckpointWriteReceipt>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointWriteReceipt {
    pub end:u64,pub producer_operations:Vec<u64>,pub fields:Vec<CheckpointWriteField>,pub pages:Vec<CheckpointPage>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointPage {
    pub page:crate::global_param::replicas::PageIdentity,
    pub replica:crate::global_param::replicas::ReplicaKey,
    pub allocation:CheckpointAllocationProjection,
}
/// A wire description only. It cannot reconstruct an Allocation capability;
/// the daemon checks it against the original completed producer's held pages.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointAllocationProjection {
    pub location:crate::memory::Location,pub slot:u32,pub generation:u64,pub bytes:usize,
}
/// Submission does not wait for Redis publication. The caller must observe
/// every returned operation at generate completion; cancellation uses the same
/// request's mandatory disposer and physical drain.
pub async fn submit_publication(client:&RpcClient,request:u64,mut publication:CheckpointPublication)->Result<Value> {
    use crate::global_param::checkpoint::manifest::{CheckpointBinding,CheckpointContract,CheckpointManifest,CheckpointManifestRecord};
    use crate::global_param::metadata::redis::{JointDescriptor,PublishedReplica};
    if publication.writes.is_empty() || publication.writes.len()>255 {
        return Err(DataFlowError::Invalid("checkpoint publication write bound".into()));
    }
    publication.writes.sort_by_key(|write|write.end);
    let ends=publication.writes.iter().map(|write|write.end).collect::<Vec<_>>();
    let lookahead=publication.writes.iter().flat_map(|write|&write.fields).map(|field|field.lookahead).max().unwrap_or(0);
    let identities=crate::global_param::checkpoint::identity::checkpoint_prefixes_with_lookahead(&publication.hash_ids,&ends,lookahead)?;
    // Retention is evaluated against the authoritative head in the daemon.
    let retained=ends;
    let mut contract=None;let mut records=Vec::new();let mut producers=Vec::new();
    for write in publication.writes {
        if write.fields.iter().map(|field|field.segments().len()).sum::<usize>()!=write.pages.len() || write.fields.is_empty() {
            return Err(DataFlowError::Invalid("checkpoint write receipt field coverage".into()));
        }
        if !retained.contains(&write.end) {continue;}
        if write.fields.iter().map(|field|field.lookahead).max()!=Some(lookahead) {
            return Err(DataFlowError::Invalid("checkpoint lookahead changes between endpoints".into()));
        }
        let mut pages=write.pages.into_iter();
        let mut fields=write.fields.into_iter().map(|field|{let rows=pages.by_ref().take(field.segments().len()).collect::<Vec<_>>();(field,rows)}).collect::<Vec<_>>();
        fields.sort_by(|(a,_),(b,_)|a.key.cmp(&b.key));
        let mut bindings=Vec::new();let mut descriptors=Vec::new();
        for (field,pages) in fields {
            field.validate_storage()?;
            let mut binding=None;let mut rows=Vec::new();
            for page in pages {
                if page.page.parameter.as_ref()!=publication.parameter || page.page.component.as_ref()!=field.component
                    || page.replica.location.pool!=field.pool || page.allocation.bytes!=field.physical_bytes()
                    || page.allocation.location!=page.replica.location || page.allocation.generation==0 {
                    return Err(DataFlowError::Invalid("checkpoint registered field differs from producer receipt".into()));
                }
                page.replica.validate()?;
                let row=PublishedReplica {id:PublishedReplica::id_for(&page.replica)?,
                    provider:page.replica.location.endpoint.clone(),epoch:page.replica.location.epoch.to_string(),
                    layout:page.replica.layout.clone(),generation:page.allocation.generation.to_string(),
                    slot:page.allocation.slot.to_string(),bytes:page.allocation.bytes.to_string(),state:"ready".into()};
                let current=CheckpointBinding {key:field.key.clone(),parameter:page.page.parameter.to_string(),
                    revision:page.page.revision.to_string(),schema:page.page.schema.to_string(),
                    component:page.page.component.to_string(),layout:page.replica.layout};
                if binding.as_ref().is_some_and(|old|old!=&current) {return Err(DataFlowError::Invalid("checkpoint segment binding differs".into()));}
                binding=Some(current);rows.push(Arc::new(JointDescriptor {page:page.page,row}));
            }
            bindings.push(binding.unwrap());descriptors.push(rows);
        }
        let binding=CheckpointContract::new_with_lookahead(bindings,publication.policy,lookahead)?;
        if contract.as_ref().is_some_and(|prior|prior!=&binding) {
            return Err(DataFlowError::Invalid("checkpoint schema changes between captured endpoints".into()));
        }
        contract=Some(binding);
        records.push(CheckpointManifestRecord {end:write.end,prefix_identity:identities[&write.end].clone(),fields:descriptors});
        producers.extend(write.producer_operations);
    }
    let data=CheckpointManifest {contract:contract.ok_or_else(||DataFlowError::Invalid("empty retained checkpoint publication".into()))?,
        accepted_end:publication.accepted_end,records};
    data.validate_delta()?;
    let operation=client.next_operation_id(request)?;let cleanup=client.next_operation_id(request)?;
    client.call_async(json!({"method":"transfer","request":{"operation":"submit_checkpoint_publication",
        "owner":client.owner()?,"request":request,"publication_operation":operation,"cleanup_operation":cleanup,
        "parameter":publication.parameter,"name":publication.name,"chain":publication.chain,
        "expected":publication.expected,"captured":retained,"data":data,"producer_operations":producers,
        "predecessor":publication.predecessor,"hash_ids":publication.hash_ids,
        "boundary_macro_page_ids":publication.boundary_macro_page_ids}})).await?;
    Ok(json!({"operation":operation,"expected_version":publication.expected.and_then(|version|version.checked_add(1))}))
}
pub async fn wait_publication(client:&RpcClient,request:u64,operation:u64)->Result<Value> {
    let result=super::operations::wait_async(client,client.owner()?,request,operation).await?;
    if result["state"]!="native_operation" || result["receipt"]["kind"]!="checkpoint_published" {
        return Err(DataFlowError::Stale("checkpoint publication receipt".into()));
    }
    let producers:Vec<u64>=serde_json::from_value(result["receipt"]["producer_operations"].clone())?;
    for operations in producers.chunks(256) {
        client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":client.owner()?,"request":request,"operations":operations}})).await?;
    }
    Ok(result["receipt"].clone())
}

#[derive(Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointColumn {
    pub key:crate::global_param::checkpoint::restore::ComponentKey,
    pub dtype:crate::core::layout::DType,pub shape:Vec<usize>,
    #[serde(default)]pub lookahead:u64,
    #[serde(default)]pub contiguous_bytes:Option<usize>,
    #[serde(default,skip_serializing_if="Option::is_none")]pub partition:Option<StatePartition>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointStorageSchema {
    pub parameter:String,pub revision:String,pub pages:usize,pub fields:Vec<CheckpointColumn>,
    #[serde(default)]pub tiers:Vec<crate::service::tiering::CacheTier>,
    pub watermark_enabled:bool,pub watermark_batch_pages:usize,
    #[serde(default)]pub arena:Option<super::sequence::FieldArena>,
}
/// Startup-only registration, using the same storage implementation as history.
/// One slot is one restore state. No backend page size or scratch size is guessed.
pub fn register_storage(client:&RpcClient,request:u64,schema:CheckpointStorageSchema)->Result<Value> {
    if schema.fields.iter().any(|field|field.partition.is_some()) {return projection::register_partitioned(client,request,schema);}
    if let Some(arena)=&schema.arena {arena.validate()?;
        if schema.fields.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(DataFlowError::Invalid("arena needs one atomic native component group (at most 256 fields)".into()));}
    }
    let mut keys=std::collections::BTreeSet::new();
    let mut layouts=Vec::new();
    let mut sizes=Vec::new();let mut columns=Vec::new();
    for field in &schema.fields {
        if field.lookahead>1_048_576 || !keys.insert(field.key.clone()) || field.key.field.is_empty() || field.key.field.len()>128 {
            return Err(DataFlowError::Invalid("checkpoint storage field identity".into()));
        }
        let bytes=field.shape.iter().try_fold(field.dtype.bytes() as usize,|bytes,size|bytes.checked_mul(*size))
            .filter(|bytes|*bytes>0).ok_or_else(||DataFlowError::Invalid("checkpoint minimal state geometry".into()))?;
        let storage=if let Some(arena)=&schema.arena {
            let unit=field.contiguous_bytes.unwrap_or(bytes);
            if unit==0 || bytes%unit!=0 || unit%(field.dtype.bytes() as usize)!=0 || unit>arena.block_bytes
                || arena.alignment%(field.dtype.bytes() as usize)!=0 {
                return Err(DataFlowError::Invalid("arena block cannot satisfy field contiguous/dtype constraints".into()));
            }
            let span=arena.block_bytes/unit*unit;
            let mut remaining=bytes;let mut segments=Vec::new();
            while remaining>0 {let size=remaining.min(span);segments.push(CheckpointSegment {offset:0,bytes:size});remaining-=size;
                if segments.len()>256 {return Err(DataFlowError::Invalid("checkpoint field exceeds 256 arena segments".into()));}}
            Some(CheckpointFieldStorage {block_bytes:arena.block_bytes,segments})
        } else {
            if field.contiguous_bytes.is_some() {return Err(DataFlowError::Invalid("segmented field requires arena declaration".into()));}None
        };
        layouts.push(storage);
        sizes.push(bytes);
        columns.push(super::sequence::NativeHistoryColumn {name:format!("rank:{}:{}",field.key.rank,field.key.field),
            dtype:field.dtype,post_shape:field.shape.clone(),content_lookahead:field.lookahead});
    }
    if schema.arena.is_none() && schema.fields.len() > 1 {
        let mut rank_order: Vec<u32> = Vec::new();
        let mut by_rank: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
        for (idx, field) in schema.fields.iter().enumerate() {
            if !by_rank.contains_key(&field.key.rank) {
                rank_order.push(field.key.rank);
            }
            by_rank.entry(field.key.rank).or_default().push(idx);
        }
        struct PackedGroupSpec {
            name: String,
            block_bytes: usize,
            max_lookahead: u64,
            members: Vec<(usize, usize, usize)>, // (field_idx, offset, bytes)
        }
        let mut packed_groups: Vec<PackedGroupSpec> = Vec::new();
        for rank in rank_order {
            let mut indices = by_rank[&rank].clone();
            indices.sort_by(|&a, &b| schema.fields[a].key.cmp(&schema.fields[b].key));
            let mut group_idx = 0usize;
            let mut cursor = 0usize;
            let mut max_lookahead = 0u64;
            let mut members: Vec<(usize, usize, usize)> = Vec::new();
            for &idx in &indices {
                let fbytes = sizes[idx];
                let align = PACKED_FIELD_ALIGNMENT.max(schema.fields[idx].dtype.bytes() as usize);
                let aligned_offset = cursor
                    .checked_add(align - 1)
                    .map(|v| v / align * align)
                    .ok_or_else(|| DataFlowError::Invalid("packed checkpoint alignment overflow".into()))?;
                let next_end = aligned_offset
                    .checked_add(fbytes)
                    .ok_or_else(|| DataFlowError::Invalid("packed checkpoint size overflow".into()))?;
                if !members.is_empty() && next_end > PACKED_BLOCK_MAX_BYTES {
                    let block_bytes = cursor
                        .checked_add(PACKED_FIELD_ALIGNMENT - 1)
                        .map(|v| v / PACKED_FIELD_ALIGNMENT * PACKED_FIELD_ALIGNMENT)
                        .ok_or_else(|| DataFlowError::Invalid("packed checkpoint block overflow".into()))?;
                    packed_groups.push(PackedGroupSpec {
                        name: format!("packed:{rank}:{group_idx}"),
                        block_bytes,
                        max_lookahead,
                        members: std::mem::take(&mut members),
                    });
                    group_idx += 1;
                    cursor = 0;
                    max_lookahead = 0;
                }
                let offset = if members.is_empty() {
                    0
                } else {
                    cursor
                        .checked_add(align - 1)
                        .map(|v| v / align * align)
                        .ok_or_else(|| DataFlowError::Invalid("packed checkpoint alignment overflow".into()))?
                };
                let end = offset
                    .checked_add(fbytes)
                    .ok_or_else(|| DataFlowError::Invalid("packed checkpoint size overflow".into()))?;
                members.push((idx, offset, fbytes));
                cursor = end;
                max_lookahead = max_lookahead.max(schema.fields[idx].lookahead);
            }
            if !members.is_empty() {
                let block_bytes = if members.len() == 1 {
                    members[0].2
                } else {
                    cursor
                        .checked_add(PACKED_FIELD_ALIGNMENT - 1)
                        .map(|v| v / PACKED_FIELD_ALIGNMENT * PACKED_FIELD_ALIGNMENT)
                        .ok_or_else(|| DataFlowError::Invalid("packed checkpoint block overflow".into()))?
                };
                packed_groups.push(PackedGroupSpec {
                    name: format!("packed:{rank}:{group_idx}"),
                    block_bytes,
                    max_lookahead,
                    members,
                });
            }
        }
        let mut packed_columns = Vec::with_capacity(packed_groups.len());
        for group in &packed_groups {
            if group.members.len() == 1 {
                let idx = group.members[0].0;
                packed_columns.push(columns[idx].clone());
            } else {
                packed_columns.push(super::sequence::NativeHistoryColumn {
                    name: group.name.clone(),
                    dtype: crate::core::layout::DType::U8,
                    post_shape: vec![group.block_bytes],
                    content_lookahead: group.max_lookahead,
                });
            }
        }
        let mut bindings: Vec<Option<CheckpointWriteField>> = vec![None; schema.fields.len()];
        let mut packed_col_iter = packed_columns.into_iter();
        let mut physical_bytes = 0usize;
        for (chunk_idx, group_chunk) in packed_groups.chunks(crate::types::MAX_MODEL_COMPONENTS).enumerate() {
            let (resource, reg_fields) = super::sequence::register_field_storage(
                client,
                request,
                &format!("checkpoint:{chunk_idx}"),
                &schema.parameter,
                &schema.revision,
                1,
                schema.pages,
                packed_col_iter.by_ref().take(group_chunk.len()).collect(),
                schema.tiers.clone(),
                schema.watermark_enabled,
                schema.watermark_batch_pages,
                None,
            )?;
            for (group, reg_field) in group_chunk.iter().zip(reg_fields) {
                physical_bytes = physical_bytes
                    .checked_add(group.block_bytes)
                    .ok_or_else(|| DataFlowError::Invalid("snapshot physical bytes overflow".into()))?;
                let is_packed = group.members.len() > 1;
                for &(field_idx, offset, fbytes) in &group.members {
                    let column = &schema.fields[field_idx];
                    let storage = if is_packed {
                        Some(CheckpointFieldStorage {
                            block_bytes: group.block_bytes,
                            segments: vec![CheckpointSegment { offset, bytes: fbytes }],
                        })
                    } else {
                        None
                    };
                    bindings[field_idx] = Some(CheckpointWriteField {
                        partition: None,
                        key: column.key.clone(),
                        resource: resource.clone(),
                        component: reg_field.component.clone(),
                        lookahead: column.lookahead,
                        pool: reg_field.pool.clone(),
                        bytes: fbytes,
                        storage,
                        spec: crate::tmp_param::TensorSpec::contiguous(
                            match column.dtype {
                                crate::core::layout::DType::F8E4m3fn => crate::weight_share::Dtype::Float8E4m3fn,
                                crate::core::layout::DType::F8E5m2 => crate::weight_share::Dtype::Float8E5m2,
                                dtype => serde_json::from_value(serde_json::to_value(dtype)?)?,
                            },
                            column.shape.clone(),
                        ),
                    });
                }
            }
        }
        let bindings: Vec<CheckpointWriteField> = bindings.into_iter().map(Option::unwrap).collect();
        let mut sorted_for_chain = bindings.clone();
        sorted_for_chain.sort_by(|a, b| a.key.cmp(&b.key));
        let chain = blake3::hash(&serde_json::to_vec(&(&schema.parameter, &schema.revision, &sorted_for_chain))?)
            .to_hex()
            .to_string();
        let payload_bytes = sizes
            .iter()
            .try_fold(0usize, |total, bytes| total.checked_add(*bytes))
            .ok_or_else(|| DataFlowError::Invalid("snapshot payload overflow".into()))?;
        let snapshot_blocks = packed_groups.len();
        return Ok(json!({
            "parameter": schema.parameter,
            "revision": schema.revision,
            "fields": bindings,
            "pages": schema.pages,
            "chain": chain,
            "arena": schema.arena,
            "arena_layout": {
                "snapshot_blocks": snapshot_blocks,
                "payload_bytes": payload_bytes,
                "physical_bytes": physical_bytes,
                "padding_bytes": physical_bytes - payload_bytes,
            },
            "lookahead": schema.fields.iter().map(|field| field.lookahead).max().unwrap_or(0),
        }));
    }
    if let Some(arena)=&schema.arena {
        let required=layouts.iter().map(|layout|layout.as_ref().unwrap().segments.len()).sum::<usize>();
        if required>arena.blocks {return Err(DataFlowError::Invalid(format!("arena needs {required} blocks for one joint snapshot, only {} declared",arena.blocks)));}
    }
    let mut bindings=Vec::new();let mut columns=columns.into_iter();
    for (index,chunk) in schema.fields.chunks(crate::types::MAX_MODEL_COMPONENTS).enumerate() {
        let (resource,fields)=super::sequence::register_field_storage(client,request,&format!("checkpoint:{index}"),
            &schema.parameter,&schema.revision,1,schema.pages,columns.by_ref().take(chunk.len()).collect(),
            schema.tiers.clone(),schema.watermark_enabled,schema.watermark_batch_pages,schema.arena.as_ref())?;
        for (offset,(column,field)) in chunk.iter().zip(fields).enumerate() {
            bindings.push(CheckpointWriteField {partition:None,key:column.key.clone(),resource:resource.clone(),component:field.component,
                lookahead:column.lookahead,pool:field.pool,bytes:sizes[index*crate::types::MAX_MODEL_COMPONENTS+offset],
                storage:layouts[index*crate::types::MAX_MODEL_COMPONENTS+offset].clone(),
                spec:crate::tmp_param::TensorSpec::contiguous(match column.dtype {
                    crate::core::layout::DType::F8E4m3fn=>crate::weight_share::Dtype::Float8E4m3fn,
                    crate::core::layout::DType::F8E5m2=>crate::weight_share::Dtype::Float8E5m2,
                    dtype=>serde_json::from_value(serde_json::to_value(dtype)?)?,
                },column.shape.clone())});
        }
    }
    let chain=blake3::hash(&serde_json::to_vec(&(&schema.parameter,&schema.revision,&bindings))?).to_hex().to_string();
    let payload_bytes=sizes.iter().try_fold(0usize,|total,bytes|total.checked_add(*bytes)).ok_or_else(||DataFlowError::Invalid("snapshot payload overflow".into()))?;
    let snapshot_blocks=bindings.iter().map(|field|field.segments().len()).sum::<usize>();
    let physical_bytes=if let Some(arena)=&schema.arena {snapshot_blocks.checked_mul(arena.block_bytes).ok_or_else(||DataFlowError::Invalid("snapshot physical bytes overflow".into()))?} else {payload_bytes};
    Ok(json!({"parameter":schema.parameter,"revision":schema.revision,"fields":bindings,"pages":schema.pages,"chain":chain,"arena":schema.arena,"arena_layout":{"snapshot_blocks":snapshot_blocks,"payload_bytes":payload_bytes,"physical_bytes":physical_bytes,"padding_bytes":physical_bytes-payload_bytes},"lookahead":schema.fields.iter().map(|field|field.lookahead).max().unwrap_or(0)}))
}

/// Materialize a jointly selected snapshot through the existing prefix job,
/// then export request-owned native readers. This reuses remote transfer, L1
/// capacity waits and file/Host tier routes; metadata descriptors grant no IO
/// authority by themselves. The originating read's disposer remains installed.
pub async fn load_checkpoint(client:&RpcClient,request:u64,selected:Value,fields:Vec<CheckpointWriteField>)->Result<Value> {
    if selected["kind"]!="checkpoint_read" {return Err(DataFlowError::Invalid("checkpoint load selection".into()));}
    if selected["end"].as_u64()==Some(0) {return Ok(selected);}
    let owner=client.owner()?;
    let plan=checkpoint_load_plan(owner,request,selected.clone(),fields.clone(),||client.next_operation_id(request))?;
    let operations=plan.prefixes.iter().map(|(id,_,_)|*id).chain(plan.readers.iter().map(|(id,_,_)|*id)).collect::<Vec<_>>();
    let receipt_operation=client.next_operation_id(request)?;
    client.call_async(json!({"method":"transfer","request":{"operation":"submit_checkpoint_materialization",
        "owner":owner,"request":request,"read_operation":selected["read_operation"],"receipt_operation":receipt_operation,
        "operations":operations,"fields":fields}})).await?;
    let result=super::operations::wait_async(client,owner,request,receipt_operation).await?;
    if result["state"]!="native_operation" || result["receipt"]["kind"]!="checkpoint_restore" {
        return Err(DataFlowError::Stale("checkpoint readiness receipt".into()));
    }
    Ok(result["receipt"].clone())
}

/// Startup schema carried into the original prefix preparation operation.
/// Neither caller-supplied hit lengths nor Python flags authorize warm state.
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointRestorePlan {
    pub parameter:String,
    pub chain:String,
    pub fields:Vec<CheckpointWriteField>,
}
pub struct AcquiredCheckpoint {
    client:usize, request:u64, receipt:Value,
}
impl AcquiredCheckpoint {
    pub(super) fn from_prepared(client:&RpcClient,request:u64,receipt:Value)->Result<Self> {
        if receipt["kind"]!="checkpoint_restore" && !(receipt["kind"]=="checkpoint_read" && receipt["end"].as_u64()==Some(0)) {
            return Err(DataFlowError::Invalid("unified checkpoint receipt".into()));
        }
        Ok(Self {client:client as *const RpcClient as usize,request,receipt})
    }
    pub fn receipt(&self)->&Value {&self.receipt}
    pub fn preparation_operation(&self,client:&RpcClient,request:u64,end:usize)->Result<Option<u64>> {
        if end==0 {return Ok(None);}
        if !self.authorizes(client,request,end) {return Err(DataFlowError::Invalid("checkpoint original client/request/endpoint differs".into()));}
        self.receipt["read_operation"].as_u64().filter(|operation|*operation!=0).map(Some)
            .ok_or_else(||DataFlowError::Invalid("checkpoint original read operation absent".into()))
    }

    pub fn authorizes(&self,client:&RpcClient,request:u64,end:usize)->bool {
        self.client==client as *const RpcClient as usize && self.request==request
            && self.receipt["kind"]=="checkpoint_restore" && end>0
            && self.receipt["end"].as_u64()==Some(end as u64)
    }
}
impl CheckpointRestorePlan {
    /// IDs are bounded original operation labels, not accepted IO or capacity.
    /// MM chooses the exact materialization subset after the acquired read.
    pub fn preparation_declaration(&self,client:&RpcClient,request:u64,session:&str,max_end:usize,
        hash_ids:Vec<String>,endpoint:crate::global_param::resource_prepare::CheckpointEndpointConstraints)
        ->Result<crate::service::resource_prepare::ResourceCheckpointPreparation> {
        let (members,other)=self.restore_evidence(max_end)?;
        // One prefix per field is the identity-independent upper bound;
        // actual acquired object lists may coalesce several fields. Readers
        // have exact schema-only cardinality. The original materialization
        // wire permits at most 255 jobs plus its receipt.
        let readers=crate::global_param::checkpoint::geometry::checkpoint_reader_batch_count(&self.fields)?;
        let envelope=self.fields.len().checked_add(readers)
            .ok_or_else(||DataFlowError::Invalid("checkpoint materialization cardinality overflow".into()))?.min(255);

        Ok(crate::service::resource_prepare::ResourceCheckpointPreparation {
            source_receipt_operation:client.next_operation_id(request)?,read_operation:client.next_operation_id(request)?,
            cleanup_operation:client.next_operation_id(request)?,materialization_receipt_operation:client.next_operation_id(request)?,
            materialization_operations:(0..envelope).map(|_|client.next_operation_id(request)).collect::<Result<Vec<_>>>()?,
            parameter:self.parameter.clone(),name:session.into(),chain:self.chain.clone(),max_end:max_end as u64,
            members,other,hash_ids,endpoint,fields:self.fields.clone(),
        })
    }
fn restore_evidence(&self,held_prefix:usize)->Result<(Vec<crate::global_param::checkpoint::restore::RestoreMember>,Vec<crate::global_param::checkpoint::restore::RestoreEvidence>)> {
        use crate::global_param::checkpoint::restore::{ComponentKey,RestoreMember,RestoreKind,RestoreEvidence,RestoreCoverage};
        if self.fields.is_empty() || self.fields.len()>4095 {
            return Err(DataFlowError::Invalid("checkpoint restore schema bound".into()));
        }
        let mut members=self.fields.iter().map(|field|Ok(RestoreMember {
            key:field.canonical()?.key,kind:RestoreKind::Checkpoint,optional:false,
        })).collect::<Result<Vec<_>>>()?;
        members.sort_by(|a,b|a.key.cmp(&b.key));members.dedup_by(|a,b|a.key==b.key);
        let key=ComponentKey {field:"__held_token_prefix__".into(),rank:0};
        members.push(RestoreMember {key:key.clone(),kind:RestoreKind::Prefix,optional:false});
        let other=vec![RestoreEvidence {key,coverage:RestoreCoverage::Prefix {end:held_prefix as u64}}];
        Ok((members,other))
    }
/// Pure endpoint rules run inside the original checkpoint read/acquire Job.
/// Business callbacks must continue using prepare_with_prefix.
pub async fn prepare_declared(&self,client:&RpcClient,request:u64,session:&str,
    held_prefix:usize,hash_ids:Vec<String>,endpoint:crate::global_param::resource_prepare::CheckpointEndpointConstraints)->Result<AcquiredCheckpoint> {
    let (members,other)=self.restore_evidence(held_prefix)?;
    let selected=read_checkpoint_declared(client,request,&self.parameter,session,&self.chain,
        held_prefix as u64,members,other,hash_ids,Some(endpoint)).await?;
    let end=selected["end"].as_u64().and_then(|end|usize::try_from(end).ok())
        .filter(|end|*end<=held_prefix).ok_or_else(||DataFlowError::Invalid("checkpoint selected endpoint exceeds bound".into()))?;
    let receipt=load_checkpoint(client,request,selected,self.fields.clone()).await?;
    debug_assert_eq!(receipt["end"].as_u64(),Some(end as u64));
    Ok(AcquiredCheckpoint {client:client as *const RpcClient as usize,request,receipt})
}
    pub async fn prepare(&self,client:&RpcClient,request:u64,session:&str,
        held_prefix:usize,hash_ids:Vec<String>)->Result<AcquiredCheckpoint> {
        self.prepare_with_prefix(client,request,session,held_prefix,hash_ids,Ok).await
    }
    /// Constrain the actual selected endpoint before loading physical readers.
    /// A stricter bound reselects through the original checkpoint authority;
    /// rewriting a loaded receipt would not authorize the earlier state.
    pub async fn prepare_with_prefix(&self,client:&RpcClient,request:u64,session:&str,
        held_prefix:usize,hash_ids:Vec<String>,mut constrain:impl FnMut(usize)->Result<usize>+Send)->Result<AcquiredCheckpoint> {
        let (members,other)=self.restore_evidence(held_prefix)?;
        let mut bound=held_prefix;
        let selected=loop {
            let selected=read_checkpoint(client,request,&self.parameter,session,&self.chain,
                bound as u64,members.clone(),other.clone(),&hash_ids).await?;
            let end=selected["end"].as_u64().and_then(|v|usize::try_from(v).ok())
                .filter(|end|*end<=bound).ok_or_else(||DataFlowError::Invalid("checkpoint selected endpoint exceeds bound".into()))?;
            let accepted=constrain(end)?;
            if accepted>end {return Err(DataFlowError::Invalid("checkpoint prefix constraint enlarged selected state".into()));}
            if accepted==end {break selected;}
            // Strict descent guarantees termination, including a cold restart.
            bound=accepted;
        };
        let receipt=load_checkpoint(client,request,selected,self.fields.clone()).await?;
        Ok(AcquiredCheckpoint {client:client as *const RpcClient as usize,request,receipt})
    }
}




/// Normalize checkpoint constraints using the same declared semantic projection
/// as the payload. Other restore constraints retain their original identities.
pub fn canonical_restore_members(fields:&[CheckpointWriteField],mut members:Vec<crate::global_param::checkpoint::restore::RestoreMember>)
    ->Result<Vec<crate::global_param::checkpoint::restore::RestoreMember>> {
    use crate::global_param::checkpoint::restore::RestoreKind;
    for member in &mut members {
        if matches!(member.kind,RestoreKind::Checkpoint) {
            if let Some(field)=fields.iter().find(|field|field.key==member.key) {member.key=field.canonical()?.key;}
        }
    }
    members.sort_by(|a,b|a.key.cmp(&b.key));
    if members.windows(2).any(|pair|pair[0].key==pair[1].key && (pair[0].kind!=pair[1].kind || pair[0].optional!=pair[1].optional)) {
        return Err(DataFlowError::Invalid("conflicting projected restore constraints".into()));
    }
    members.dedup_by(|a,b|a.key==b.key);Ok(members)
}

#[cfg(test)]
mod boundary_macro_page_ids_wire_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn checkpoint_publication_and_transfer_request_accept_json_string_u64_keys() {
        let mut ids = std::collections::BTreeMap::new();
        ids.insert(64u64, 123456789u64);
        ids.insert(128u64, 987654321u64);
        let pub_val = json!({
            "parameter": "kv_cache",
            "name": "sess-1",
            "chain": "linear",
            "policy": {"kind": "interval_checkpoints", "stride": 64, "save_terminal": true},
            "accepted_end": 128,
            "expected": null,
            "predecessor": null,
            "hash_ids": ["1", "2"],
            "boundary_macro_page_ids": ids,
            "writes": [],
        });
        let parsed: CheckpointPublication =
            serde_json::from_value(pub_val).expect("from_value must accept JSON stringified u64 keys");
        assert_eq!(parsed.boundary_macro_page_ids.get(&64), Some(&123456789));
        assert_eq!(parsed.boundary_macro_page_ids.get(&128), Some(&987654321));

        let req_wire = serde_json::to_vec(&json!({
            "operation": "submit_checkpoint_publication",
            "owner": {"epoch": 1, "id": 2},
            "request": 3,
            "publication_operation": 4,
            "cleanup_operation": 5,
            "parameter": "kv_cache",
            "name": "sess-1",
            "chain": "linear",
            "expected": null,
            "captured": [64],
            "data": {
                "contract": {
                    "lookahead": 0,
                    "policy": {"kind": "interval_checkpoints", "stride": 64, "save_terminal": true},
                    "members": []
                },
                "accepted_end": 64,
                "records": []
            },
            "producer_operations": [],
            "predecessor": null,
            "hash_ids": [],
            "boundary_macro_page_ids": parsed.boundary_macro_page_ids,
        }))
        .unwrap();
        let transfer: crate::service::transfers::TransferRequest =
            serde_json::from_slice(&req_wire).expect("internally tagged TransferRequest must parse stringified u64 map keys");
        match transfer {
            crate::service::transfers::TransferRequest::SubmitCheckpointPublication {
                boundary_macro_page_ids,
                ..
            } => {
                assert_eq!(boundary_macro_page_ids.get(&64), Some(&123456789));
                assert_eq!(boundary_macro_page_ids.get(&128), Some(&987654321));
            }
            _ => panic!("unexpected variant"),
        }
    }
}
