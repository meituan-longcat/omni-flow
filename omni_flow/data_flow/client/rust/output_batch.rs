//! Allocation grouping for output buffers. Equal participant counts alone do
//! not authorize sharing an allocation: the exact producer set must agree.
use crate::{tmp_param::TensorSpec, types::{DataFlowError, Result}};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub request: u64,
    pub name: String,
    pub spec: TensorSpec,
    pub device: String,
    pub participants: usize,
    pub producer_ranks: Option<Vec<usize>>,
}
pub struct Group {
    pub request: u64,
    pub device: String,
    pub participants: usize,
    pub indices: Vec<usize>,
    pub names: Vec<String>,
    pub specs: Vec<TensorSpec>,
}
/// Freeze every group before allocating anything; retain input order in the
/// returned indices. This is layout metadata, not another resource registry.
pub fn plan(outputs: Vec<Output>) -> Result<Vec<Group>> {
    if outputs.is_empty() {return Err(DataFlowError::Invalid("outputs must be nonempty".into()));}
    let mut indices=HashMap::new();
    let mut groups=Vec::<Group>::new();
    for (index, mut output) in outputs.into_iter().enumerate() {
        if output.request==0 || output.name.is_empty() || !(1..=256).contains(&output.participants) {
            return Err(DataFlowError::Invalid("output request/name/participant bounds".into()));
        }
        output.spec.byte_len()?;
        if let Some(ranks)=output.producer_ranks.as_mut() {
            ranks.sort_unstable();
            if ranks.len()!=output.participants-1 || ranks.windows(2).any(|pair|pair[0]==pair[1]) {
                return Err(DataFlowError::Invalid("output producer ranks disagree with participant count".into()));
            }
        }
        let key=(output.request,output.device.clone(),output.participants,output.producer_ranks);
        let group_index=*indices.entry(key).or_insert_with(|| {
            let index=groups.len();
            groups.push(Group {request:output.request,device:output.device,
                participants:output.participants,indices:vec![],names:vec![],specs:vec![]});
            index
        });
        let group=&mut groups[group_index];
        if group.names.contains(&output.name) || group.names.len()==256 {
            return Err(DataFlowError::Invalid("output group requires at most 256 distinct names".into()));
        }
        group.indices.push(index);group.names.push(output.name);group.specs.push(output.spec);
    }
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn output(name:&str, ranks:&[usize])->Output {
        Output {request:1,name:name.into(),spec:TensorSpec::contiguous(crate::weight_share::Dtype::I64,vec![2]),
            device:"cpu".into(),participants:ranks.len()+1,producer_ranks:Some(ranks.to_vec())}
    }
    #[test]
    fn exact_producer_sets_share_and_restore_input_order() {
        let groups=plan(vec![output("a",&[2,0]),output("b",&[1,3]),output("c",&[0,2])]).unwrap();
        assert_eq!(groups.len(),2);assert_eq!(groups[0].indices,vec![0,2]);assert_eq!(groups[1].indices,vec![1]);
        assert_eq!(groups[0].names,vec!["a","c"]);
    }
    #[test]
    fn request_device_and_implicit_producers_are_independent() {
        let a=output("a",&[0]);let mut b=output("b",&[0]);b.request=2;
        let mut c=output("c",&[0]);c.device="cuda:0".into();
        let mut d=output("d",&[0]);d.producer_ranks=None;
        assert_eq!(plan(vec![a,b,c,d]).unwrap().len(),4);
    }
    #[test]
    fn malformed_late_group_is_rejected_before_io() {
        assert!(plan(vec![output("a",&[0]),output("b",&[0,0])]).is_err());
        assert!(plan(vec![output("a",&[0]),output("a",&[0])]).is_err());
        let mut bad=output("b",&[]);bad.spec.shape=vec![usize::MAX,2];
        assert!(plan(vec![output("a",&[0]),bad]).is_err());
    }
}
