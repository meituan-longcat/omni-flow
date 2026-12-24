//! Startup IO adapter; geometry is shared with MM materialization.
use super::*;
use std::collections::BTreeMap;
pub(super) use crate::global_param::checkpoint::geometry::{ByteSpan,group_fields,project_segments,invalid,product};

pub(super) fn register_partitioned(client:&RpcClient,request:u64,mut schema:CheckpointStorageSchema)->Result<Value> {
    let local=std::mem::take(&mut schema.fields);
    let mut declarations=Vec::new();
    let mut canonical_columns:BTreeMap<_,CheckpointColumn>=BTreeMap::new();
    for column in &local {
        let dtype=match column.dtype {
            crate::core::layout::DType::F8E4m3fn=>crate::weight_share::Dtype::Float8E4m3fn,
            crate::core::layout::DType::F8E5m2=>crate::weight_share::Dtype::Float8E5m2,
            dtype=>serde_json::from_value(serde_json::to_value(dtype)?)?,
        };
        let spec=crate::tmp_param::TensorSpec::contiguous(dtype,column.shape.clone());
        let field=CheckpointWriteField {key:column.key.clone(),resource:"schema".into(),component:column.key.field.clone(),pool:"schema".into(),
            bytes:product(&column.shape)?.checked_mul(spec.element_bytes()).ok_or_else(invalid)?,spec,storage:None,lookahead:column.lookahead,partition:column.partition.clone()};
        let canonical=field.canonical()?;
        let canonical_column=CheckpointColumn {key:canonical.key.clone(),dtype:column.dtype,shape:canonical.spec.shape.clone(),
            lookahead:column.lookahead,contiguous_bytes:column.contiguous_bytes,partition:None};
        if let Some(old)=canonical_columns.insert(canonical.key.clone(),canonical_column.clone()) {
            if old!=canonical_column {return Err(invalid());}
        }
        declarations.push(field);
    }
    // Validate complete producer coverage before any registration/allocation.
    group_fields(&declarations)?;
    schema.fields=canonical_columns.into_values().collect();
    let mut result=register_storage(client,request,schema)?;
    let bindings:Vec<CheckpointWriteField>=serde_json::from_value(result["fields"].clone())?;
    let mut projected=Vec::new();
    for field in declarations {
        let key=field.canonical()?.key;
        let mut binding=bindings.iter().find(|binding|binding.key==key).ok_or_else(invalid)?.clone();
        binding.key=field.key;binding.spec=field.spec;binding.bytes=field.bytes;binding.partition=field.partition;
        projected.push(binding);
    }
    result["fields"]=serde_json::to_value(projected)?;Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn field(rank:u32,ranges:&[(usize,usize)]) -> CheckpointWriteField {
        let width:usize=ranges.iter().map(|(_,n)|n).sum();
        serde_json::from_value(json!({"key":{"field":"state","rank":rank},"resource":"r","component":"state","pool":"p",
            "bytes":2*width*4,"spec":{"dtype":"f32","shape":[2,width],"strides":[width,1]},
            "partition":{"axis":1,"full_size":12,"ranges":ranges.iter().map(|(start,length)|json!({"start":start,"length":length})).collect::<Vec<_>>()}})).unwrap()
    }
    #[test]
    fn packed_state_shards_cover_canonical_bytes_independent_of_rank_count() {
        let a=field(0,&[(0,2),(4,2),(8,2)]);let b=field(1,&[(2,2),(6,2),(10,2)]);
        let groups=group_fields(&[a.clone(),b.clone()]).unwrap();
        assert_eq!(groups.len(),1);assert_eq!(groups[0].0.spec.shape,vec![2,12]);
        let canonical=field(0,&[(0,12)]).canonical().unwrap();
        assert_eq!(serde_json::to_value(&groups[0].0).unwrap(),serde_json::to_value(canonical).unwrap());
        let mut bytes=vec![0u8;96];
        for (field,value) in [(&a,1),(&b,2)] {for span in field.spans().unwrap() {bytes[span.offset..span.offset+span.bytes].fill(value);}}
        assert_eq!(&bytes[..24],&[vec![1;8],vec![2;8],vec![1;8]].concat());
        for field in [&a,&b] {assert_eq!(field.spans().unwrap().iter().map(|s|s.bytes).sum::<usize>(),field.bytes);}
    }
    #[test]
    fn incomplete_overlap_and_mismatched_shapes_fail_before_registration() {
        let a=field(0,&[(0,2),(4,2),(8,2)]);let mut b=field(1,&[(2,2),(6,2),(10,2)]);
        assert!(group_fields(&[a.clone()]).is_err());
        assert!(group_fields(&[a.clone(),a.clone()]).is_err());
        b.partition.as_mut().unwrap().ranges[0].start=1;
        assert!(group_fields(&[a.clone(),b]).is_err());
        let mut wrong=a.clone();wrong.bytes+=4;assert!(wrong.canonical().is_err());
        let mut wrong=a;wrong.partition.as_mut().unwrap().full_size=usize::MAX;assert!(wrong.canonical().is_err());
    }
    #[test]
    fn projected_reads_cross_fixed_blocks_without_exposing_padding() {
        let a=field(0,&[(0,2),(4,2),(8,2)]);
        let mut canonical=a.canonical().unwrap();
        canonical.storage=Some(CheckpointFieldStorage {block_bytes:40,segments:vec![
            CheckpointSegment {offset:4,bytes:32},CheckpointSegment {offset:4,bytes:32},CheckpointSegment {offset:4,bytes:32}]});
        let projected=project_segments(&canonical,&a.spans().unwrap()).unwrap();
        assert_eq!(projected.iter().map(|(_,_,n)|n).sum::<usize>(),48);
        assert!(projected.iter().all(|(index,offset,bytes)|*index<3 && *offset>=4 && offset+bytes<=36));
        assert!(project_segments(&canonical,&[ByteSpan {offset:95,bytes:2}]).is_err());
    }
    #[test]
    fn replicated_partitions_deduplicate_writers_and_still_reject_partial_overlap() {
        let mut a0=field(0,&[(0,6)]); a0.partition.as_mut().unwrap().replicated=true;
        let mut a1=field(1,&[(0,6)]); a1.partition.as_mut().unwrap().replicated=true;
        let mut b0=field(2,&[(6,6)]); b0.partition.as_mut().unwrap().replicated=true;
        let mut b1=field(3,&[(6,6)]); b1.partition.as_mut().unwrap().replicated=true;
        let groups=group_fields(&[a0.clone(),a1.clone(),b0.clone(),b1.clone()]).unwrap();
        assert_eq!(groups.len(),1);
        assert_eq!(groups[0].1,vec![0,2]);
        assert_eq!(groups[0].0.spec.shape,vec![2,12]);

        // Partial overlap even with replicated=true must still be rejected.
        let mut bad=field(4,&[(4,8)]); bad.partition.as_mut().unwrap().replicated=true;
        assert!(group_fields(&[a0,bad]).is_err());
    }
}
