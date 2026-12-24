//! Pure input planning shared by native callers and Python adapters.
//! Plans contain values and MM descriptors, never device pointers or ownership.
use crate::{tmp_param::TensorSpec,weight_share::Dtype,types::{DataFlowError,Result}};
use serde::{Deserialize,Serialize};
use serde_json::Value;
use std::collections::{BTreeMap,HashMap};
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
use super::metadata::{AllocationInfo,MetaInfo};
fn canonical_device(device:&str)->String {
    match device {
        "cpu:0"=>"cpu".into(),
        "cuda"=>"cuda:0".into(),
        "npu"=>"npu:0".into(),
        d=>{
            if let Some(n)=d.strip_prefix("cuda:").and_then(|n|n.parse::<u32>().ok()) {
                format!("cuda:{n}")
            } else if let Some(n)=d.strip_prefix("npu:").and_then(|n|n.parse::<u32>().ok()) {
                format!("npu:{n}")
            } else {
                d.to_owned()
            }
        }
    }
}
fn is_accelerator(device:&str)->bool {
    matches!(device.split(':').next(),Some("cuda"|"npu"))
}
/// Producer publication preserves its local device, unlike consumer auto
/// placement which targets the consumer's rank zero. Missing implicit storage
/// falls back to host; explicit storage remains a checked requirement.
pub fn publication_device(source:&str,declared:Option<&str>,available:bool)->Result<String> {
    let target=canonical_device(declared.unwrap_or(source));
    if available {return Ok(target);}
    if declared.is_some() {return Err(invalid("output declares unavailable device"));}
    Ok("cpu".into())
}
#[derive(Serialize,Deserialize)]
pub struct InputRequest {
    pub request:String,pub session:Option<String>,pub parameters:BTreeMap<String,Vec<MetaInfo>>,
    #[serde(default)] pub targets:BTreeMap<String,String>,
}
/// Selection only needs routing metadata, never tensor values or descriptors.
pub struct Replica<'a> {pub device:&'a str,pub group:Option<&'a str>,pub index:Option<i64>}
pub fn select_replicas(items:&[Replica<'_>],target:&str)->Vec<usize> {
    let target=canonical_device(target);let mut selected=Vec::<usize>::new();
    let mut groups=HashMap::<&str,usize>::new();
    let score=|item:&Replica<'_>|(canonical_device(item.device)!=target,item.index.unwrap_or(i32::MAX as i64));
    for (index,item) in items.iter().enumerate() {
        if let Some(group)=item.group.filter(|g|!g.is_empty()) {
            if let Some(&position)=groups.get(group) {
                if score(item)<score(&items[selected[position]]) {selected[position]=index;}
                continue;
            }
            groups.insert(group,selected.len());
        }
        selected.push(index);
    }
    selected
}
pub struct Item {pub field:String,pub index:usize,pub input:MetaInfo,pub target:String}
pub fn choose(parameters:BTreeMap<String,Vec<MetaInfo>>,targets:&BTreeMap<String,String>,accelerator:Option<&str>)->Result<Vec<Item>> {
    let mut result=Vec::new();
    for (field,items) in parameters {
        // Auto follows each logical upstream value, never its physical ordinal.
        // cuda:0 is the consumer role's local rank zero; its resource owner
        // maps this ordinal to the corresponding MM pool at registration.
        let policy=targets.get(&field).map(String::as_str).unwrap_or("auto");
        let automatic=policy=="auto";
        let target=match policy {
            "auto" if accelerator.is_some() && items.iter().any(|v|v.allocation.is_tensor && is_accelerator(&v.allocation.device))=>accelerator.unwrap().to_owned(),
            "auto"=>"cpu".to_owned(),
            "accelerator" if accelerator.is_some()=>accelerator.unwrap().to_owned(),
            "accelerator"=>return Err(invalid("input residency 'accelerator' requires a consumer accelerator")),
            "cpu"|"cpu:0"=>"cpu".to_owned(),
            "cuda"=>"cuda:0".to_owned(),
            "npu"=>"npu:0".to_owned(),
            d if d.strip_prefix("cuda:").and_then(|n|n.parse::<u32>().ok()).is_some()=>canonical_device(d),
            d if d.strip_prefix("npu:").and_then(|n|n.parse::<u32>().ok()).is_some()=>canonical_device(d),
            _=>return Err(invalid("input device must be CPU, CUDA, or NPU")),
        };
        for item in &items {
            if item.schema.as_deref().is_some_and(|s|s!="data_flow_v2.tensor.v1") || (!item.allocation.is_tensor && item.allocation.source.is_some()) {
                return Err(invalid("invalid input tensor metadata"));
            }
        }
        let replicas=items.iter().map(|v|Replica {device:if automatic && accelerator.is_some() && is_accelerator(&v.allocation.device) {&target}else{&v.allocation.device},group:v.allocation.replica_group.as_deref(),index:v.allocation.replica_index}).collect::<Vec<_>>();
        let selected=select_replicas(&replicas,&target);
        // Move selected descriptions; neither chosen nor discarded tensor values
        // need a deep clone. Preserve replica group order, not source order.
        let mut items=items.into_iter().map(Some).collect::<Vec<_>>();
        for (index,source) in selected.into_iter().enumerate() {
            let input=items[source].take().unwrap();
            let target=if automatic && (!input.allocation.is_tensor || !is_accelerator(&input.allocation.device)) {"cpu".into()}else{target.clone()};
            result.push(Item {field:field.clone(),index,input,target});
        }
    }
    Ok(result)
}
pub fn dtype(name:&str)->Result<Dtype> {
    Ok(match name.strip_prefix("torch.").unwrap_or(name) {
        "bool"=>Dtype::Bool,"uint8"|"u8"=>Dtype::U8,"int8"|"i8"=>Dtype::I8,
        "uint16"|"u16"=>Dtype::U16,"int16"|"i16"=>Dtype::I16,
        "uint32"|"u32"=>Dtype::U32,"int32"|"i32"=>Dtype::I32,
        "uint64"|"u64"=>Dtype::U64,"int64"|"long"|"i64"=>Dtype::I64,
        "float16"|"half"|"f16"=>Dtype::F16,"bfloat16"|"bf16"=>Dtype::Bf16,
        "float32"|"float"|"f32"=>Dtype::F32,"float64"|"double"|"f64"=>Dtype::F64,
        "float8_e4m3fn"=>Dtype::Float8E4m3fn,"float8_e5m2"=>Dtype::Float8E5m2,
        _=>return Err(invalid("unsupported inline tensor dtype")),
    })
}
// Positive encodings are monotonic. Include the next exponent step when
// rounding overflow; E4M3FN uses its NaN code instead of infinity.
fn small_float(value:f64,mantissa:u32,bias:i32,max_finite:u16,sign_bit:u32)->u16 {
    let sign=if value.is_sign_negative(){1u16<<sign_bit}else{0};let value=value.abs();
    fn decoded(bits:u16,m:u32,bias:i32)->f64 {
        let e=(bits as u32)>>m;let fraction=(bits as u32)&((1<<m)-1);
        if e==0 {(fraction as f64)*2f64.powi(1-bias-m as i32)}
        else {((1u32<<m)+fraction) as f64*2f64.powi(e as i32-bias-m as i32)}
    }
    let mut lo=0u16;let mut hi=max_finite+1;
    while lo<hi {let mid=lo+(hi-lo)/2;if decoded(mid,mantissa,bias)<value {lo=mid+1;}else{hi=mid;}}
    let upper=lo;
    let bits=if upper==0 {0} else {
        let lower=upper-1;let a=decoded(lower,mantissa,bias);let b=decoded(upper,mantissa,bias);
        let midpoint=a+(b-a)/2.;
        if value<midpoint || (value==midpoint && lower%2==0) {lower}else{upper}
    };sign|bits
}
/// Scalar E4M3FN overflow contract. This controls numeric conversion only;
/// transporting existing FP8 storage always preserves its original bytes.
#[derive(Clone,Copy,Debug,Default,Serialize,Deserialize,PartialEq,Eq)]
#[serde(rename_all="snake_case")]
pub enum E4m3fnOverflow {#[default] NonFinite,SaturateFinite}
pub fn encode_inline(input:&AllocationInfo)->Result<(TensorSpec,Vec<u8>)> {
    encode_inline_with_e4m3fn_overflow(input,E4m3fnOverflow::NonFinite)
}
pub fn encode_inline_with_e4m3fn_overflow(input:&AllocationInfo,overflow:E4m3fnOverflow)->Result<(TensorSpec,Vec<u8>)> {
    let dtype=dtype(&input.dtype)?;let spec=TensorSpec::contiguous(dtype,input.shape.clone());
    encode_inline_value(&spec,&input.value,overflow)
}
/// Same production encoder and errors for an immutable borrowed business value.
pub fn encode_inline_value(spec:&TensorSpec,value:&Value,overflow:E4m3fnOverflow)->Result<(TensorSpec,Vec<u8>)> {
    let dtype=spec.dtype;let size=spec.byte_len()?;let count=size/spec.element_bytes();
    fn layout(value:&Value)->Result<(Vec<usize>,usize)> {
        if let Value::Array(items)=value {
            let mut shape=vec![items.len()];let mut count=0;
            if let Some(first)=items.first() {
                let (inner,n)=layout(first)?;count=n;
                for item in &items[1..] {let (other,n)=layout(item)?;if other!=inner {return Err(invalid("ragged inline tensor"));}count+=n;}
                shape.extend(inner);
            }
            Ok((shape,count))
        } else {Ok((vec![],1))}
    }
    if layout(value)?.1!=count {return Err(invalid("inline tensor value/shape count"));}
    let mut bytes=Vec::with_capacity(size);
    fn append(value:&Value,dtype:Dtype,overflow:E4m3fnOverflow,bytes:&mut Vec<u8>)->Result<()> {
        if let Value::Array(items)=value {for item in items {append(item,dtype,overflow,bytes)?;}return Ok(());}
        let number=match value {Value::Bool(b)=>if *b {1.}else{0.},Value::Number(n)=>n.as_f64().ok_or_else(||invalid("inline numeric value"))?,_=>return Err(invalid("inline tensors require numeric values"))};
        let integer=||->Result<i128> {
            if let Some(n)=value.as_i64(){return Ok(n as i128)}
            if let Some(n)=value.as_u64(){return Ok(n as i128)}
            if !number.is_finite() || number < i64::MIN as f64 || number>=u64::MAX as f64 {return Err(invalid("inline integer overflow"));}
            Ok(number.trunc() as i128)
        };
        macro_rules! signed {($t:ty)=>{{let n=integer()?;if value.is_f64() && (number< <$t>::MIN as f64 || number> <$t>::MAX as f64) {return Err(invalid("inline integer overflow"));}let n=<$t>::try_from(n).map_err(|_|invalid("inline integer overflow"))?;bytes.extend_from_slice(&n.to_le_bytes());}}}
        macro_rules! unsigned {($t:ty)=>{{let n=integer()?;let min=-(<$t>::MAX as i128);if n<min || n><$t>::MAX as i128 || (value.is_f64() && (number<min as f64 || number> <$t>::MAX as f64)) {return Err(invalid("inline integer overflow"));}bytes.extend_from_slice(&(n as $t).to_le_bytes());}}}
        match dtype {
            Dtype::Bool=>bytes.push(u8::from(number!=0.)),Dtype::I8=>signed!(i8),Dtype::I16=>signed!(i16),Dtype::I32=>signed!(i32),Dtype::I64=>signed!(i64),
            Dtype::U8=>unsigned!(u8),Dtype::U16=>unsigned!(u16),Dtype::U32=>unsigned!(u32),Dtype::U64=>{let n=value.as_u64().or_else(||value.as_bool().map(u64::from)).ok_or_else(||invalid("u64 inline value requires a nonnegative integer"))?;bytes.extend_from_slice(&n.to_le_bytes());},
            Dtype::F32=>bytes.extend_from_slice(&(number as f32).to_le_bytes()),Dtype::F64=>bytes.extend_from_slice(&number.to_le_bytes()),
            Dtype::F16=>bytes.extend_from_slice(&small_float(number as f32 as f64,10,15,0x7bff,15).to_le_bytes()),
            Dtype::Bf16=>bytes.extend_from_slice(&small_float(number as f32 as f64,7,127,0x7f7f,15).to_le_bytes()),
            Dtype::Float8E4m3fn=>{
                let encoded=small_float(number as f32 as f64,3,7,126,7) as u8;
                bytes.push(if overflow==E4m3fnOverflow::SaturateFinite {
                    (encoded&0x80)|((encoded&0x7f).min(126))
                } else {encoded});
            },
            Dtype::Float8E5m2=>bytes.push(small_float(number as f32 as f64,2,15,123,7) as u8),
        };Ok(())
    }
    append(value,dtype,overflow,&mut bytes)?;
    if bytes.len()/spec.element_bytes()!=count {return Err(invalid("inline tensor value/shape count"));}
    Ok((spec.clone(),bytes))
}

/// Typed terminal result. Only the versioned service boundary serializes it.
#[derive(Deserialize)]
#[serde(transparent)]
pub struct PreparedInputs(pub BTreeMap<String,Vec<AllocationInfo>>);
impl Serialize for PreparedInputs {
    fn serialize<S:serde::Serializer>(&self, serializer:S)->std::result::Result<S::Ok,S::Error> {
        use serde::ser::SerializeMap;
        let mut map=serializer.serialize_map(Some(self.0.len()))?;
        for (name,items) in &self.0 {
            map.serialize_entry(name,&items.iter().map(super::metadata::MaterializedWire).collect::<Vec<_>>())?;
        }
        map.end()
    }
}
#[derive(Serialize,Deserialize)]
#[serde(tag="status",rename_all="snake_case")]
pub enum InputReply {Ok {data:PreparedInputs},Retained {data:PreparedInputs,lease:InputLease},Released,Error {kind:String,message:String}}

/// The original MM request family owns this temporary child. It can outlive
/// an activation's idle cleanup, but must drain before its parent finishes.
#[derive(Clone,Serialize,Deserialize)]
pub struct InputLease {pub name:String,pub session:String}
#[derive(Serialize,Deserialize)]
#[serde(tag="operation",rename_all="snake_case",deny_unknown_fields)]
pub enum InputCommand {Retain {input:InputRequest},Release {lease:InputLease}}

#[derive(Clone)]
pub struct InputBridge {service:std::sync::Arc<omni_native_runtime::service_abi::NativeService>}
impl InputBridge {
    pub fn new(service:std::sync::Arc<omni_native_runtime::service_abi::NativeService>)->Self {Self {service}}
    pub fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {self.service.execution_contract()}
    pub async fn prepare(&self,input:InputRequest)->Result<PreparedInputs> {
        let bytes=serde_json::to_vec(&input)?;
        let reply=self.service.call(&bytes).await.ok_or(DataFlowError::Stopping)?.map_err(DataFlowError::Transfer)?;
        match serde_json::from_slice::<InputReply>(&reply)? {
            InputReply::Ok {data}=>Ok(data),
            InputReply::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
            _=>Err(invalid("unexpected input preparation reply")),
        }
    }
    async fn command(&self,command:InputCommand)->Result<InputReply> {
        let reply=self.service.call(&serde_json::to_vec(&command)?).await
            .ok_or(DataFlowError::Stopping)?.map_err(DataFlowError::Transfer)?;
        match serde_json::from_slice(&reply)? {
            InputReply::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
            reply=>Ok(reply),
        }
    }
    pub async fn retain(&self,input:InputRequest)->Result<(PreparedInputs,InputLease)> {
        match self.command(InputCommand::Retain {input}).await? {
            InputReply::Retained {data,lease}=>Ok((data,lease)),
            _=>Err(invalid("unexpected retained input reply")),
        }
    }
    pub async fn release(&self,lease:InputLease)->Result<()> {
        match self.command(InputCommand::Release {lease}).await? {
            InputReply::Released=>Ok(()),
            _=>Err(invalid("unexpected retained input release reply")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn value(dtype:&str,value:Value,shape:Vec<usize>)->MetaInfo {
        serde_json::from_value(serde_json::json!({"dtype":dtype,"shape":shape,"value":value,"device":"cpu"})).unwrap()
    }
    #[test]
    fn e4m3fn_overflow_contract_preserves_rounding_sign_and_other_dtypes() {
        let numbers=serde_json::json!([0.0,-0.0,448.0,-448.0,464.0,-464.0,465.0,-465.0,1e39,-1e39]);
        let input=value("float8_e4m3fn",numbers.clone(),vec![10]);
        let legacy=encode_inline(&input.allocation).unwrap().1;
        assert_eq!(legacy,vec![0,128,126,254,126,254,127,255,127,255]);
        assert_eq!(encode_inline_with_e4m3fn_overflow(&input.allocation,E4m3fnOverflow::NonFinite).unwrap().1,legacy);
        assert_eq!(encode_inline_with_e4m3fn_overflow(&input.allocation,E4m3fnOverflow::SaturateFinite).unwrap().1,
            vec![0,128,126,254,126,254,126,254,126,254]);
        for dtype in ["float8_e5m2","float16","bfloat16","float32","float64"] {
            let input=value(dtype,numbers.clone(),vec![10]);
            assert_eq!(encode_inline(&input.allocation).unwrap().1,
                encode_inline_with_e4m3fn_overflow(&input.allocation,E4m3fnOverflow::SaturateFinite).unwrap().1);
        }
        assert!(serde_json::from_str::<E4m3fnOverflow>("\"unspecified\"").is_err());
    }
    #[test] fn selection_retains_description_and_rejects_invalid_authority() {
        let mut original=value("json",serde_json::json!({"x":[1,2,3]}),vec![]);
        std::sync::Arc::make_mut(&mut original.allocation).is_tensor=false;
        let description=original.allocation.clone();
        let selected=choose(BTreeMap::from([("x".into(),vec![original.clone()])]),&BTreeMap::new(),None).unwrap();
        assert!(std::sync::Arc::ptr_eq(&description,&selected[0].input.allocation));
        original.schema=Some("unknown".into());
        assert!(choose(BTreeMap::from([("x".into(),vec![original.clone()])]),&BTreeMap::new(),None).is_err());
        original.schema=None;
        std::sync::Arc::make_mut(&mut original.allocation).source=Some(serde_json::json!({"name":"x"}));
        assert!(choose(BTreeMap::from([("x".into(),vec![original])]),&BTreeMap::new(),None).is_err());
    }
    #[test] fn automatic_residency_follows_each_source_and_falls_back_without_tmp() {
        let cpu=value("i64",serde_json::json!([1]),vec![1]);
        for (device,local) in [("cuda:7", "cuda:0"), ("npu:5", "npu:0")] {
            let mut accelerator=cpu.clone();
            std::sync::Arc::make_mut(&mut accelerator.allocation).device=device.into();
            let parameters=BTreeMap::from([("x".into(),vec![accelerator,cpu.clone()])]);
            for targets in [BTreeMap::new(),BTreeMap::from([("x".into(),"auto".into())])] {
                let plan=choose(parameters.clone(),&targets,Some(local)).unwrap();
                assert_eq!(plan.iter().map(|v|v.target.as_str()).collect::<Vec<_>>(),[local,"cpu"]);
                let plan=choose(parameters.clone(),&targets,None).unwrap();
                assert!(plan.iter().all(|v|v.target=="cpu"));
            }
            let plan=choose(parameters.clone(),&BTreeMap::from([("x".into(),"cpu".into())]),Some(local)).unwrap();
            assert!(plan.iter().all(|v|v.target=="cpu"));
            let plan=choose(parameters,&BTreeMap::from([("x".into(),"accelerator".into())]),Some(local)).unwrap();
            assert!(plan.iter().all(|v|v.target==local));
        }
    }
    #[test] fn automatic_replicas_follow_device_class_not_producer_ordinal() {
        let mut cpu=value("i64",serde_json::json!([1]),vec![1]);
        std::sync::Arc::make_mut(&mut cpu.allocation).replica_group=Some("g".into());
        std::sync::Arc::make_mut(&mut cpu.allocation).replica_index=Some(0);
        let mut accelerator=cpu.clone();
        std::sync::Arc::make_mut(&mut accelerator.allocation).device="cuda:7".into();
        std::sync::Arc::make_mut(&mut accelerator.allocation).replica_index=Some(1);
        let plan=choose(BTreeMap::from([("x".into(),vec![cpu,accelerator])]),&BTreeMap::new(),Some("cuda:0")).unwrap();
        assert_eq!(plan.len(),1);
        assert_eq!(plan[0].input.allocation.device,"cuda:7");
        assert_eq!(plan[0].target,"cuda:0");
    }
    #[test] fn producer_defaults_preserve_local_device_and_check_explicit_overrides() {
        for source in ["cuda:3", "npu:2", "cpu"] {
            assert_eq!(publication_device(source,None,true).unwrap(),source);
            assert_eq!(publication_device(source,None,false).unwrap(),"cpu");
            assert!(publication_device(source,Some(source),false).is_err());
            assert_eq!(publication_device(source,Some("cpu"),true).unwrap(),"cpu");
        }
    }
    #[test] fn host_fallback_prefers_existing_host_replica() {
        let mut gpu=value("i64",serde_json::json!([1]),vec![1]);
        let a=std::sync::Arc::make_mut(&mut gpu.allocation);
        a.device="cuda:7".into();a.replica_group=Some("g".into());a.replica_index=Some(0);
        let mut cpu=gpu.clone();let b=std::sync::Arc::make_mut(&mut cpu.allocation);
        b.device="cpu".into();b.replica_index=Some(1);
        let plan=choose(BTreeMap::from([("x".into(),vec![gpu,cpu])]),&BTreeMap::new(),None).unwrap();
        assert_eq!(plan[0].input.allocation.device,"cpu");
    }
    #[test] fn inline_shape_and_rounding() {
        let (_,bytes)=encode_inline(&value("torch.float16",serde_json::json!([0.,-0.,1.,65504.,65520.,0.000000059604644775390625]),vec![6]).allocation).unwrap();
        assert_eq!(bytes.chunks(2).map(|b|u16::from_le_bytes([b[0],b[1]])).collect::<Vec<_>>(),[0,0x8000,0x3c00,0x7bff,0x7c00,1]);
        assert!(encode_inline(&value("i64",serde_json::json!([[1],[2,3]]),vec![3]).allocation).is_err());
        assert!(encode_inline(&value("i64",serde_json::json!([1]),vec![usize::MAX]).allocation).is_err());
        assert!(encode_inline(&value("i8",serde_json::json!([128]),vec![1]).allocation).is_err());
        assert!(encode_inline(&value("i8",serde_json::json!([127.9]),vec![1]).allocation).is_err());
        assert_eq!(encode_inline(&value("u8",serde_json::json!([-255,-129]),vec![2]).allocation).unwrap().1,vec![1,127]);
        assert!(encode_inline(&value("u64",serde_json::json!([-1]),vec![1]).allocation).is_err());
    }
    #[test] fn selection_preserves_distinct_equal_values_and_group_order() {
        let items=[Replica {device:"cpu",group:None,index:None},
            Replica {device:"cpu",group:Some("g"),index:Some(0)},
            Replica {device:"cpu",group:None,index:None},
            Replica {device:"cuda",group:Some("g"),index:Some(2)}];
        assert_eq!(select_replicas(&items,"cuda:0"),vec![0,3,2]);
    }
    #[test] fn replicas_prefer_target_then_index_and_preserve_unreplicated() {
        let mut a=value("i64",serde_json::json!([1]),vec![1]);std::sync::Arc::make_mut(&mut a.allocation).replica_group=Some("group".into());std::sync::Arc::make_mut(&mut a.allocation).replica_index=Some(0);
        let mut b=a.clone();std::sync::Arc::make_mut(&mut b.allocation).device="cuda:0".into();std::sync::Arc::make_mut(&mut b.allocation).replica_index=Some(2);std::sync::Arc::make_mut(&mut b.allocation).value=serde_json::json!([2]);
        let values=BTreeMap::from([("x".into(),vec![a,b,value("i64",serde_json::json!([3]),vec![1])])]);
        let targets=BTreeMap::from([("x".into(),"accelerator".into())]);
        assert!(choose(values.clone(),&targets,None).is_err());
        let plan=choose(values.clone(),&targets,Some("cuda:0")).unwrap();assert_eq!(plan.len(),2);
        assert_eq!(plan[0].input.allocation.value,serde_json::json!([2]));assert_eq!(plan[1].index,1);
        let mut aliases=values;
        std::sync::Arc::make_mut(&mut aliases.get_mut("x").unwrap()[1].allocation).device="cuda".into();
        let plan=choose(aliases,&BTreeMap::from([("x".into(),"cuda:00".into())]),Some("cuda:0")).unwrap();
        assert_eq!(plan[0].input.allocation.value,serde_json::json!([2]));assert_eq!(plan[0].target,"cuda:0");
    }
    #[test] fn npu_device_targets_canonicalize_and_select_replicas_symmetrically() {
        let mut cpu=value("i64",serde_json::json!([1]),vec![1]);
        std::sync::Arc::make_mut(&mut cpu.allocation).replica_group=Some("g".into());
        let mut npu=cpu.clone();
        std::sync::Arc::make_mut(&mut npu.allocation).device="npu".into();
        std::sync::Arc::make_mut(&mut npu.allocation).value=serde_json::json!([9]);
        let values=BTreeMap::from([("x".into(),vec![cpu,npu])]);
        let plan=choose(values.clone(),&BTreeMap::from([("x".into(),"npu:00".into())]),Some("npu:0")).unwrap();
        assert_eq!(plan.len(),1);
        assert_eq!(plan[0].target,"npu:0");
        assert_eq!(plan[0].input.allocation.value,serde_json::json!([9]));
        let plan_bare=choose(values,&BTreeMap::from([("x".into(),"npu".into())]),Some("npu:0")).unwrap();
        assert_eq!(plan_bare[0].target,"npu:0");
    }
}
