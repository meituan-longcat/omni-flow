//! Pure checkpoint schema, semantic projection and materialization geometry.
//! No client, IO, scheduler or resource lifecycle authority lives here.
use crate::{DataFlowError,Result,lifecycle::OwnerToken};
use serde::{Serialize,Deserialize};
use serde_json::{json,Value};
use std::collections::BTreeMap;

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointWriteField {
    pub key:crate::global_param::checkpoint::restore::ComponentKey,
    pub resource:String,pub component:String,pub pool:String,pub bytes:usize,
    pub spec:crate::tmp_param::TensorSpec,
    #[serde(default,skip_serializing_if="Option::is_none")]pub partition:Option<StatePartition>,
    #[serde(default,skip_serializing_if="Option::is_none")]pub storage:Option<CheckpointFieldStorage>,
    #[serde(default,skip_serializing_if="checkpoint_lookahead_is_zero")]pub lookahead:u64,
}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointSegment {pub offset:usize,pub bytes:usize}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointFieldStorage {pub block_bytes:usize,pub segments:Vec<CheckpointSegment>}
impl CheckpointWriteField {
    pub(crate) fn segments(&self)->Vec<CheckpointSegment> {
        self.storage.as_ref().map_or_else(||vec![CheckpointSegment {offset:0,bytes:self.canonical().map_or(self.bytes,|field|field.bytes)}],|s|s.segments.clone())
    }
    pub(crate) fn physical_bytes(&self)->usize {self.storage.as_ref().map_or_else(||self.canonical().map_or(self.bytes,|field|field.bytes),|s|s.block_bytes)}
    pub(crate) fn validate_storage(&self)->Result<()> {
        let segments=self.segments();let mut total=0usize;
        if segments.is_empty() || segments.len()>256 {return Err(DataFlowError::Invalid("checkpoint segment count".into()));}
        for segment in segments {
            if segment.bytes==0 || segment.bytes%self.spec.element_bytes()!=0 || segment.offset.checked_add(segment.bytes).is_none_or(|end|end>self.physical_bytes()) {
                return Err(DataFlowError::Invalid("checkpoint segment outside physical block".into()));
            }
            total=total.checked_add(segment.bytes).ok_or_else(||DataFlowError::Invalid("checkpoint segment overflow".into()))?;
        }
        if total!=self.canonical()?.bytes {return Err(DataFlowError::Invalid("checkpoint segment payload coverage".into()));}Ok(())
    }
}

fn checkpoint_lookahead_is_zero(value:&u64)->bool {*value==0}
fn is_false(value:&bool)->bool {!*value}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateRange {pub start:usize,pub length:usize}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatePartition {
    pub axis:usize,
    pub full_size:usize,
    pub ranges:Vec<StateRange>,
    #[serde(default,skip_serializing_if="is_false")]
    pub replicated:bool,
}
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct ByteSpan {pub offset:usize,pub bytes:usize}
pub(crate) fn invalid()->DataFlowError {DataFlowError::Invalid("checkpoint semantic partition coverage/geometry".into())}
pub(crate) fn product(shape:&[usize])->Result<usize> {
    shape.iter().try_fold(1usize,|n,size|n.checked_mul(*size).filter(|n|*n>0).ok_or_else(invalid))
}
impl StatePartition {
    pub fn shape(&self,local:&[usize])->Result<Vec<usize>> {
        if self.axis>=local.len() || self.full_size==0 || self.ranges.is_empty() || self.ranges.len()>256 {return Err(invalid());}
        let mut count=0usize;let mut sorted=Vec::new();
        for range in &self.ranges {
            let end=range.start.checked_add(range.length).filter(|end|*end<=self.full_size && range.length>0).ok_or_else(invalid)?;
            count=count.checked_add(range.length).ok_or_else(invalid)?;
            sorted.push((range.start,end));
        }
        sorted.sort_unstable();
        if count!=local[self.axis] || sorted.windows(2).any(|pair|pair[0].1>pair[1].0) {return Err(invalid());}
        let mut shape=local.to_vec();shape[self.axis]=self.full_size;product(&shape)?;Ok(shape)
    }
    pub fn spans(&self,local:&[usize],element:usize)->Result<Vec<ByteSpan>> {
        self.shape(local)?;
        let outer=product(&local[..self.axis])?;
        if outer.checked_mul(self.ranges.len()).is_none_or(|n|n>65536) {return Err(invalid());}
        let unit=product(&local[self.axis+1..])?.checked_mul(element).filter(|n|*n>0).ok_or_else(invalid)?;
        let mut spans:Vec<ByteSpan>=Vec::new();
        for row in 0..outer {for range in &self.ranges {
            let offset=row.checked_mul(self.full_size).and_then(|n|n.checked_add(range.start))
                .and_then(|n|n.checked_mul(unit)).ok_or_else(invalid)?;
            let bytes=range.length.checked_mul(unit).ok_or_else(invalid)?;
            if let Some(last)=spans.last_mut().filter(|last|last.offset.checked_add(last.bytes)==Some(offset)) {
                last.bytes=last.bytes.checked_add(bytes).ok_or_else(invalid)?;
            } else {spans.push(ByteSpan {offset,bytes});}
        }}Ok(spans)
    }
    /// Project this `StatePartition` into Data Flow's unified `PackedFieldPartition`
    /// contract so single-field checkpoints and multi-field packed state containers
    /// share one canonical sharding/replication semantics.
    pub fn to_packed_field_partition(&self, local: &[usize]) -> Result<crate::core::memory::PackedFieldPartition> {
        self.shape(local)?;
        if self.replicated && self.ranges.len() == 1 && self.ranges[0].start == 0 && self.ranges[0].length == self.full_size {
            return Ok(crate::core::memory::PackedFieldPartition::Replicated);
        }
        Ok(crate::core::memory::PackedFieldPartition::Sharded {
            axis: self.axis,
            full_size: self.full_size,
            ranges: self.ranges.iter().map(|r| crate::core::memory::PackedStateRange {
                start: r.start,
                length: r.length,
            }).collect(),
        })
    }
}
impl CheckpointWriteField {
    pub(crate) fn canonical(&self)->Result<Self> {
        if self.spec.shape.contains(&0) || self.spec.byte_len()?!=self.bytes {return Err(invalid());}
        let mut field=self.clone();
        if let Some(partition)=field.partition.take() {
            field.spec=crate::tmp_param::TensorSpec::contiguous(field.spec.dtype,partition.shape(&field.spec.shape)?);
            field.bytes=field.spec.byte_len()?;
            field.key.rank=0;
        }Ok(field)
    }
    pub(crate) fn spans(&self)->Result<Vec<ByteSpan>> {
        match &self.partition {Some(partition)=>partition.spans(&self.spec.shape,self.spec.element_bytes()),
            None=>Ok(vec![ByteSpan {offset:0,bytes:self.bytes}])}
    }
}
/// Each destination byte must be written exactly once before publication. Rank
/// IDs authorize local capture; they are not global state coordinates.
/// When multiple ranks hold identical replicated copies of the same semantic
/// slice (e.g. DCP-replicated window/state or TP > kv_heads), `replicated: true`
/// deduplicates identical partitions to one canonical writer while preserving
/// exact disjointness and full coverage validation.
pub(crate) fn group_fields(fields:&[CheckpointWriteField])->Result<Vec<(CheckpointWriteField,Vec<usize>)>> {
    let mut groups:BTreeMap<crate::global_param::checkpoint::restore::ComponentKey,(CheckpointWriteField,Vec<usize>)>=BTreeMap::new();
    for (index,field) in fields.iter().enumerate() {
        let canonical=field.canonical()?;
        let entry=groups.entry(canonical.key.clone()).or_insert_with(||(canonical.clone(),Vec::new()));
        if entry.0!=canonical {return Err(invalid());}
        entry.1.push(index);
    }
    for (canonical,indices) in groups.values_mut() {
        let mut writers=Vec::new();
        let mut seen_spans:Vec<(Vec<ByteSpan>,bool)>=Vec::new();
        let mut spans=Vec::new();
        let mut ordered=indices.clone();
        ordered.sort_by_key(|&idx| {
            (
                fields[idx].partition.as_ref().is_some_and(|p| p.replicated),
                idx,
            )
        });
        for index in ordered {
            let field_spans=fields[index].spans()?;
            let is_replicated=fields[index].partition.as_ref().is_some_and(|p|p.replicated);
            if let Some((_, existing_replicated)) = seen_spans.iter().find(|(existing, _)| existing == &field_spans) {
                if is_replicated || *existing_replicated {
                    continue;
                }
            }
            seen_spans.push((field_spans.clone(), is_replicated));
            writers.push(index);
            spans.extend(field_spans);
        }
        *indices=writers;
        spans.sort_by_key(|span|span.offset);let mut end=0usize;
        for span in spans {
            if span.offset!=end {return Err(invalid());}
            end=end.checked_add(span.bytes).ok_or_else(invalid)?;
        }
        if end!=canonical.bytes {return Err(invalid());}
    }Ok(groups.into_values().collect())
}
/// Project canonical logical byte spans onto already-owned physical page views.
/// A storage block may contain padding, or one logical span may cross blocks.
pub(crate) fn project_segments(field:&CheckpointWriteField,spans:&[ByteSpan])->Result<Vec<(usize,usize,usize)>> {
    let segments=field.segments();let mut output=Vec::new();
    for span in spans {
        let end=span.offset.checked_add(span.bytes).ok_or_else(invalid)?;
        let mut base=0usize;let mut covered=0usize;
        for (index,segment) in segments.iter().enumerate() {
            let block_end=base.checked_add(segment.bytes).ok_or_else(invalid)?;
            let start=span.offset.max(base);let stop=end.min(block_end);
            if start<stop {
                let offset=segment.offset.checked_add(start-base).ok_or_else(invalid)?;
                output.push((index,offset,stop-start));covered=covered.checked_add(stop-start).ok_or_else(invalid)?;
                if output.len()>65536 {return Err(invalid());}
            }
            base=block_end;
        }
        if covered!=span.bytes {return Err(invalid());}
    }Ok(output)
}

/// Reader batch cardinality depends only on registered destination geometry,
/// never on an acquired checkpoint or its page identities. This lets atomic
/// admission order readiness before readers without inspecting retired reads
/// during exact replay.
pub(crate) fn checkpoint_reader_batch_count(fields:&[CheckpointWriteField])->Result<usize> {
    let mut ranks=BTreeMap::<u32,Vec<&CheckpointWriteField>>::new();
    for field in fields {
        field.validate_storage()?;
        ranks.entry(field.key.rank).or_default().push(field);
    }
    let mut total_batches = 0usize;
    for rank_fields in ranks.into_values() {
        let mut batches = 1usize;
        let mut used = 0usize;
        let mut packed_seen: BTreeMap<(&str, &str, &str, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for field in rank_fields {
            let segments = field.segments();
            let added = if segments.len() == 1 && segments[0].bytes < field.physical_bytes() {
                let seg = &segments[0];
                let key = (field.resource.as_str(), field.component.as_str(), field.pool.as_str(), field.physical_bytes());
                let range = (seg.offset, seg.offset + seg.bytes);
                let ranges = packed_seen.entry(key).or_default();
                if ranges.is_empty() {
                    ranges.push(range);
                    1
                } else if ranges.iter().all(|&(s, e)| range.1 <= s || range.0 >= e) {
                    ranges.push(range);
                    0
                } else {
                    1
                }
            } else {
                segments.len()
            };
            if used + added > 256 {
                batches += 1;
                used = 0;
                packed_seen.clear();
                let reset_added = if segments.len() == 1 && segments[0].bytes < field.physical_bytes() {
                    let seg = &segments[0];
                    let key = (field.resource.as_str(), field.component.as_str(), field.pool.as_str(), field.physical_bytes());
                    packed_seen.entry(key).or_default().push((seg.offset, seg.offset + seg.bytes));
                    1
                } else {
                    segments.len()
                };
                used += reset_added;
            } else {
                used += added;
            }
        }
        total_batches += batches;
    }
    Ok(total_batches)
}

pub(crate) struct CheckpointLoadPlan {
    pub prefixes:Vec<(u64,Vec<Value>,Vec<u64>)>,pub readers:Vec<(u64,Vec<Value>,usize)>,pub output:Value,
}
pub(crate) fn checkpoint_load_plan(owner:OwnerToken,request:u64,selected:Value,fields:Vec<CheckpointWriteField>,mut next_operation:impl FnMut()->Result<u64>)->Result<CheckpointLoadPlan> {
    if selected["kind"]!="checkpoint_read" {return Err(DataFlowError::Invalid("checkpoint load selection".into()));}
    let end=selected["end"].as_u64().ok_or_else(||DataFlowError::Invalid("checkpoint selected endpoint".into()))?;
    if end==0 {return Err(DataFlowError::Invalid("zero checkpoint requires no materialization".into()));}
    #[derive(Deserialize)]
    struct Field {key:crate::global_param::checkpoint::restore::ComponentKey,
        pages:Vec<crate::global_param::metadata::redis::JointDescriptor>}
    let selected_fields:Vec<Field>=serde_json::from_value(selected["fields"].clone())?;
    if fields.is_empty() || fields.iter().map(|field|field.canonical().map(|field|field.key)).collect::<Result<std::collections::BTreeSet<_>>>()?.len()!=selected_fields.len() {
        return Err(DataFlowError::Invalid("checkpoint load complete field coverage".into()));
    }
    let expected_readers=checkpoint_reader_batch_count(&fields)?;
    let mut prefixes=Vec::new();let mut readers=Vec::new();
    let mut seen=std::collections::BTreeSet::new();let mut output=Vec::new();
    let mut materializations=std::collections::BTreeMap::<Vec<u64>,Vec<Value>>::new();
    let mut ranks=std::collections::BTreeMap::<u32,Vec<_>>::new();
    for field in fields {
        field.validate_storage()?;
        if !seen.insert(field.key.clone()) {return Err(DataFlowError::Invalid("duplicate checkpoint load field".into()));}
        let canonical=field.canonical()?;
        let source=selected_fields.iter().find(|source|source.key==canonical.key)
            .ok_or_else(||DataFlowError::Invalid("checkpoint load field absent".into()))?;
        let segments=field.segments();
        if source.pages.len()!=segments.len() || source.pages.iter().any(|page|
            page.page.component.as_ref()!=field.component || page.row.bytes.parse::<usize>().ok()!=Some(field.physical_bytes())) {
            return Err(DataFlowError::Invalid("checkpoint load page geometry".into()));
        }
        let ids=source.pages.iter().map(|page|page.page.page_id).collect::<Vec<_>>();
        let components=materializations.entry(ids.clone()).or_default();
        let component=json!({"resource":field.resource,"component":field.component,"pool":field.pool});
        if !components.contains(&component) {components.push(component);}
        let projected=project_segments(&canonical,&field.spans()?)?;
        ranks.entry(field.key.rank).or_default().push((field,ids,projected));
    }
    // Batch fields with identical physical object lists; segmentation must not
    // introduce a Python/Rust or daemon roundtrip for every logical field.
    for (ids,components) in materializations {for chunk in components.chunks(crate::types::MAX_MODEL_COMPONENTS) {
        let materialize=next_operation()?;
        prefixes.push((materialize,chunk.to_vec(),ids.clone()));
    }}
    for (_,fields) in ranks {
        let mut batches=Vec::new();let mut start=0;let mut count=0;
        let mut packed_seen: BTreeMap<(String, String, String, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (index,(field,ids,_)) in fields.iter().enumerate() {
            let segs = field.segments();
            let added = if ids.len() == 1 && segs.len() == 1 && segs[0].bytes < field.physical_bytes() {
                let seg = &segs[0];
                let key = (field.resource.clone(), field.component.clone(), field.pool.clone(), field.physical_bytes());
                let range = (seg.offset, seg.offset + seg.bytes);
                let ranges = packed_seen.entry(key).or_default();
                if ranges.is_empty() {
                    ranges.push(range);
                    1
                } else if ranges.iter().all(|&(s, e)| range.1 <= s || range.0 >= e) {
                    ranges.push(range);
                    0
                } else {
                    1
                }
            } else {
                ids.len()
            };
            if count + added > 256 {
                batches.push(&fields[start..index]);
                start = index;
                count = 0;
                packed_seen.clear();
                let reset_added = if ids.len() == 1 && segs.len() == 1 && segs[0].bytes < field.physical_bytes() {
                    let seg = &segs[0];
                    let key = (field.resource.clone(), field.component.clone(), field.pool.clone(), field.physical_bytes());
                    packed_seen.entry(key).or_default().push((seg.offset, seg.offset + seg.bytes));
                    1
                } else {
                    ids.len()
                };
                count += reset_added;
            } else {
                count += added;
            }
        }
        batches.push(&fields[start..]);
        for batch in batches {
            let operation=next_operation()?;
            let mut pages: Vec<Value> = Vec::new();
            let mut bytes = 0usize;
            let mut page_view_index: std::collections::HashMap<(String, String, u64, String), usize> = std::collections::HashMap::new();
            for (field,ids,segments) in batch {
                let mut local_view_map: Vec<usize> = Vec::with_capacity(ids.len());
                let is_packed_subslice = ids.len() == 1
                    && field.segments().len() == 1
                    && field.segments()[0].bytes < field.physical_bytes();
                for &id in ids {
                    let view_idx = if is_packed_subslice {
                        let pkey = (field.resource.clone(), field.component.clone(), id, field.pool.clone());
                        if let Some(&existing) = page_view_index.get(&pkey) {
                            existing
                        } else {
                            let idx = pages.len();
                            pages.push(json!({"resource":field.resource,"component":field.component,"page_id":id,"pool":field.pool}));
                            bytes = bytes.checked_add(field.physical_bytes())
                                .ok_or_else(||DataFlowError::Invalid("checkpoint reader byte count".into()))?;
                            page_view_index.insert(pkey, idx);
                            idx
                        }
                    } else {
                        let idx = pages.len();
                        pages.push(json!({"resource":field.resource,"component":field.component,"page_id":id,"pool":field.pool}));
                        bytes = bytes.checked_add(field.physical_bytes())
                            .ok_or_else(||DataFlowError::Invalid("checkpoint reader byte count".into()))?;
                        idx
                    };
                    local_view_map.push(view_idx);
                }
                let mapped_segments=segments.iter().map(|(index,offset,bytes)|json!({"index":local_view_map[*index],"offset":offset,"bytes":bytes})).collect::<Vec<_>>();
                let first_index = mapped_segments[0]["index"].as_u64().unwrap_or(0);
                output.push(json!({"key":field.key,"bytes":field.bytes,"spec":field.spec,"index":first_index,"offset":mapped_segments[0]["offset"],"segments":mapped_segments,
                    "capability":{"owner":owner,"request":request,"operation":operation,"participant":{"rank":0,"component":0}}}));
            }
            readers.push((operation,pages,bytes));
        }
    }
    if readers.len()!=expected_readers {return Err(DataFlowError::Invalid("checkpoint reader batch geometry changed".into()));}
    let output=json!({"kind":"checkpoint_restore","read_operation":selected["read_operation"],"end":end,"version":selected["version"],
        "chain":selected["chain"],"fields":output});
    Ok(CheckpointLoadPlan {prefixes,readers,output})
}

#[cfg(test)]
mod reader_topology_tests {
    use super::*;
    fn field(rank:u32,name:&str,pages:usize)->CheckpointWriteField {
        CheckpointWriteField {key:crate::global_param::checkpoint::restore::ComponentKey {field:name.into(),rank},
            resource:"state".into(),component:"state".into(),pool:"host".into(),bytes:pages,
            spec:crate::tmp_param::TensorSpec::contiguous(crate::weight_share::Dtype::U8,vec![pages]),
            partition:None,storage:Some(CheckpointFieldStorage {block_bytes:1,
                segments:(0..pages).map(|_|CheckpointSegment {offset:0,bytes:1}).collect()}),lookahead:0}
    }
    #[test]
    fn reader_topology_comes_from_geometry_before_checkpoint_acquisition() {
        assert_eq!(checkpoint_reader_batch_count(&[]).unwrap(),0);
        assert_eq!(checkpoint_reader_batch_count(&[field(0,"a",256)]).unwrap(),1);
        assert_eq!(checkpoint_reader_batch_count(&[field(0,"a",255),field(0,"b",1)]).unwrap(),1);
        assert_eq!(checkpoint_reader_batch_count(&[field(0,"a",256),field(0,"b",1)]).unwrap(),2);
        assert_eq!(checkpoint_reader_batch_count(&[field(0,"a",1),field(1,"b",1)]).unwrap(),2);
        assert!(checkpoint_reader_batch_count(&[field(0,"a",257)]).is_err());
    }
    #[test]
    fn group_fields_deduplicates_replicated_non_owner_against_primary_owner() {
        let mk = |rank: u32, start: usize, len: usize, replicated: bool| CheckpointWriteField {
            key: crate::global_param::checkpoint::restore::ComponentKey {
                field: "layer.0.temporal.0".into(),
                rank,
            },
            resource: "state".into(),
            component: "state".into(),
            pool: "host".into(),
            bytes: len * 4,
            spec: crate::tmp_param::TensorSpec::contiguous(
                crate::weight_share::Dtype::U8,
                vec![len, 4],
            ),
            partition: Some(StatePartition {
                axis: 0,
                full_size: 4,
                ranges: vec![StateRange { start, length: len }],
                replicated,
            }),
            storage: None,
            lookahead: 0,
        };
        // Node 0 ranks 0,1 are publish owners (replicated=false);
        // Node 1 ranks 2,3 are redundant KVP/linear replicas (replicated=true).
        let grouped = group_fields(&[
            mk(0, 0, 2, false),
            mk(1, 2, 2, false),
            mk(2, 0, 2, true),
            mk(3, 2, 2, true),
        ])
        .unwrap();
        assert_eq!(grouped.len(), 1);
        assert_eq!(grouped[0].1, vec![0, 1]);

        // Reversed arrival order (replicated=true before replicated=false) must
        // still deterministically keep the primary non-replicated writers.
        let reversed = group_fields(&[
            mk(2, 0, 2, true),
            mk(3, 2, 2, true),
            mk(0, 0, 2, false),
            mk(1, 2, 2, false),
        ])
        .unwrap();
        assert_eq!(reversed.len(), 1);
        assert_eq!(reversed[0].1, vec![2, 3]);

        // Interleaved order (replicated shard 0 before primary shard 0, primary shard 1 before replicated shard 1).
        let interleaved = group_fields(&[
            mk(2, 0, 2, true),
            mk(1, 2, 2, false),
            mk(0, 0, 2, false),
            mk(3, 2, 2, true),
        ])
        .unwrap();
        assert_eq!(interleaved.len(), 1);
        assert_eq!(interleaved[0].1, vec![1, 2]);

        // Two non-replicated writers claiming the same shard must still fail loudly.
        assert!(group_fields(&[
            mk(0, 0, 2, false),
            mk(1, 2, 2, false),
            mk(2, 0, 2, false),
        ])
        .is_err());
    }
    #[test]
    fn packed_multi_field_checkpoint_coalesces_to_single_reader_page_and_exact_offsets() {
        let mk_packed = |name: &str, offset: usize, bytes: usize, block_bytes: usize| CheckpointWriteField {
            key: crate::global_param::checkpoint::restore::ComponentKey {
                field: name.into(),
                rank: 0,
            },
            resource: "checkpoint:0:abc".into(),
            component: "packed:0:0".into(),
            pool: "checkpoint:0:abc:0".into(),
            bytes,
            spec: crate::tmp_param::TensorSpec::contiguous(crate::weight_share::Dtype::U8, vec![bytes]),
            partition: None,
            storage: Some(CheckpointFieldStorage {
                block_bytes,
                segments: vec![CheckpointSegment { offset, bytes }],
            }),
            lookahead: 0,
        };
        let block_bytes = 70 * 64;
        let fields: Vec<CheckpointWriteField> = (0..70)
            .map(|i| mk_packed(&format!("layer.{i}.k"), i * 64, 32, block_bytes))
            .collect();
        assert_eq!(checkpoint_reader_batch_count(&fields).unwrap(), 1);
        let shared_page = json!({
            "page": {"parameter":"seq_ckpt","revision":"r","schema":"s","component":"packed:0:0","page_id":42},
            "row": {"id":"rep","provider":"host","epoch":"1","layout":"l","generation":"1","slot":"0","bytes":block_bytes.to_string(),"state":"ready"}
        });
        let selected = json!({
            "kind": "checkpoint_read",
            "read_operation": 7,
            "end": 128,
            "version": 1,
            "chain": "c",
            "fields": (0..70).map(|i| json!({
                "key": {"field": format!("layer.{i}.k"), "rank": 0},
                "pages": [shared_page],
            })).collect::<Vec<_>>(),
        });
        let mut next_op = 100u64;
        let plan = checkpoint_load_plan(
            OwnerToken { epoch: 1, id: 1 },
            1,
            selected,
            fields,
            || { next_op += 1; Ok(next_op) },
        ).unwrap();
        assert_eq!(plan.prefixes.len(), 1);
        assert_eq!(plan.prefixes[0].1.len(), 1);
        assert_eq!(plan.readers.len(), 1);
        assert_eq!(plan.readers[0].1.len(), 1, "all 70 packed fields must share 1 physical reader page");
        assert_eq!(plan.readers[0].2, block_bytes, "reader byte count must count the shared packed block once");
        let out_fields = plan.output["fields"].as_array().unwrap();
        assert_eq!(out_fields.len(), 70);
        for (i, row) in out_fields.iter().enumerate() {
            assert_eq!(row["index"], 0);
            assert_eq!(row["offset"], (i * 64) as u64);
            assert_eq!(row["segments"][0]["index"], 0);
            assert_eq!(row["segments"][0]["offset"], (i * 64) as u64);
            assert_eq!(row["segments"][0]["bytes"], 32);
        }
    }
}
