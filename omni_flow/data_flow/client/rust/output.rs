//! Terminal JSON materialization. No Python objects or resource ownership here.
use super::{metadata::MetaInfo,input::{Replica,select_replicas,encode_inline}};
use crate::{types::{DataFlowError,Result},tmp_param::TensorSpec,weight_share::Dtype};
use serde_json::{Value,Map};
use serde::{Serialize,Deserialize};
fn invalid(s:&str)->DataFlowError {DataFlowError::Invalid(s.into())}
#[path="output_dense.rs"]
pub mod dense;
const TAG:&str="__omni_transport_adapter_v1__";
/// Default native HTTP output rejects unknown/opaque adapter contracts.
pub fn supported(value:&Value)->bool {
    match value {
        Value::Object(m)=> {
            if m.contains_key("__omni_flow_python_object__") {return false;}
            if let Some(tag)=m.get(TAG) {
                if !matches!(tag.as_str(),Some("omni.tensor-meta/v1"|"omni.allocation-info/v1")) {return false;}
            }
            m.values().all(supported)
        },Value::Array(v)=>v.iter().all(supported),_=>true,
    }
}
// Consume the transport value once. Metadata and business JSON retain their
// owned buffers; neither classification nor replica selection clones the tree.
enum OutputValue { Plain(Value), Allocation(super::metadata::AllocationInfo) }
fn output_value(value:Value)->Result<OutputValue> {
    let Value::Object(mut m)=value else {return Ok(OutputValue::Plain(value))};
    if !m.contains_key(TAG) {return Ok(OutputValue::Plain(Value::Object(m)))}
    if m.len()!=2 || !m.contains_key("value") {return Err(invalid("malformed transport adapter wrapper"))}
    let data=m.remove("value").unwrap();
    let allocation=if m[TAG]=="omni.allocation-info/v1" {
        serde_json::from_value(data)?
    } else {
        if data.get("schema").filter(|s|!s.is_null()).is_some_and(|s|s!="data_flow_v2.tensor.v1") ||
            (data.get("source").is_some_and(|s|!s.is_null()) && data.get("is_tensor")==Some(&Value::Bool(false))) {
            return Err(invalid("invalid output tensor metadata"));
        }
        let meta:MetaInfo=serde_json::from_value(data)?;
        std::sync::Arc::unwrap_or_clone(meta.allocation)
    };
    Ok(OutputValue::Allocation(allocation))
}
/// A read is indexed into a field and retains its checked allocation descriptor.
#[derive(Clone,Serialize,Deserialize)]
pub struct Read {pub field:String,pub index:usize,pub allocation:super::metadata::AllocationInfo,#[serde(default)] pub start:usize,#[serde(default)] pub count:Option<usize>}
/// Concatenate row projections through the original resource service. This is
/// an interface to existing tmp allocation/copy/completion, not a new owner.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConcatenateRows {
    pub version:u32,pub operation:String,pub request:String,pub session:Option<String>,
    pub fields:std::collections::BTreeMap<String,Vec<MetaInfo>>,
    /// Explicit numeric conversion at the copy boundary; omitted preserves dtype.
    #[serde(default)] pub dtypes:std::collections::BTreeMap<String,Dtype>,
    /// Optional output-row indices into concatenated sources. None inserts a
    /// zero row; absence keeps all rows. No numeric tensor enters the ABI.
    #[serde(default)] pub row_selection:std::collections::BTreeMap<String,Vec<Option<usize>>>,
    /// Optional contiguous output shape after row selection; byte count must agree.
    #[serde(default)] pub shapes:std::collections::BTreeMap<String,Vec<usize>>,
}
#[derive(Clone)]
pub struct DenseTensor {pub spec:TensorSpec,pub bytes:Vec<u8>}
pub struct Materialized {pub fields:Value,pub binary:Option<Vec<DenseTensor>>}
pub struct Plan {pub fields:Map<String,Value>,pub reads:Vec<Read>,binary:Vec<(usize,DenseTensor)>,binary_selected:bool}
pub fn plan(fields:Map<String,Value>,target:&str)->Result<Plan> {plan_binary(fields,target,None)}
fn plain_scalar(value:&Value)->bool {
    matches!(value,Value::Null|Value::Bool(_)|Value::Number(_)|Value::String(_))
}
fn has_transport_adapter(value:&Value)->bool {
    match value {
        Value::Object(map)=>map.contains_key(TAG),
        Value::Array(items)=>items.iter().any(has_transport_adapter),
        _=>false,
    }
}
fn plan_binary(fields:Map<String,Value>,target:&str,binary_field:Option<&str>)->Result<Plan> {
    let mut result=Map::new();let mut reads=Vec::new();let mut binary=Vec::new();let mut binary_selected=false;
    for (field,value) in fields {
        let items=match value {Value::Array(items)=>items,value=>vec![value]};
        // Scalar JSON cannot encode a transport descriptor or acquire a read.
        // Preserve its existing vector; metadata/replica lists use full validation.
        if items.iter().all(plain_scalar) {
            result.insert(field,Value::Array(items));continue;
        }
        let items=items.into_iter().map(output_value).collect::<Result<Vec<_>>>()?;
        // Mixed business JSON retains the ordinary terminal projection. Reuse
        // the parsed descriptors for this decision instead of parsing twice.
        let field_binary=binary_field==Some(field.as_str()) && !items.is_empty() &&
            items.iter().all(|v|matches!(v,OutputValue::Allocation(a) if a.is_tensor));
        binary_selected|=field_binary;
        let indices=if matches!(items.first(),Some(OutputValue::Allocation(_))) {
            let replicas=items.iter().map(|m|match m {
                OutputValue::Allocation(a)=>Ok(Replica {device:&a.device,group:a.replica_group.as_deref(),index:a.replica_index}),
                OutputValue::Plain(_)=>Err(invalid("mixed allocation replica list")),
            }).collect::<Result<Vec<_>>>()?;
            select_replicas(&replicas,target)
        } else {(0..items.len()).collect()};
        // Selection can reorder replicas. Move each selected descriptor once,
        // preserving the selector's order and avoiding source/value copies.
        let mut items=items.into_iter().map(Some).collect::<Vec<_>>();
        let mut values=Vec::with_capacity(indices.len());
        for i in indices {
            let value=match items[i].take().expect("replica selected once") {
                OutputValue::Allocation(a)=>{
                    if a.source.is_some() {reads.push(Read {field:field.clone(),index:values.len(),allocation:a,start:0,count:None});Value::Null}
                    else if a.is_tensor {let (spec,bytes)=encode_inline(&a)?;
                        if field_binary {binary.push((values.len(),DenseTensor{spec,bytes}));Value::Null}
                        else {tensor_json(&spec,&bytes)?}}
                    else {nested(a.value)?}
                },
                OutputValue::Plain(value)=>nested(value)?,
            };
            values.push(value);
        }
        result.insert(field,Value::Array(values));
    }
    Ok(Plan {fields:result,reads,binary,binary_selected})
}
// Match all_to_list on nested AllocationInfo: only top-level field allocations
// are read; nested tensor metadata is not an implicit MM access capability.
fn nested(value:Value)->Result<Value> {
    match output_value(value)? {
        OutputValue::Allocation(a)=>if a.is_tensor {Ok(Value::Null)}else{nested(a.value)},
        OutputValue::Plain(Value::Object(m))=>if m.values().all(plain_scalar) {Ok(Value::Object(m))}
            else {Ok(Value::Object(m.into_iter().map(|(k,v)|Ok((k,nested(v)?))).collect::<Result<_>>()?))},
        OutputValue::Plain(Value::Array(a))=>if a.iter().all(plain_scalar) {Ok(Value::Array(a))}
            else {Ok(Value::Array(a.into_iter().map(nested).collect::<Result<_>>()?))},
        OutputValue::Plain(v)=>Ok(v),
    }
}
pub fn finish(mut fields:Map<String,Value>)->Value {
    for value in fields.values_mut() {if value.as_array().is_some_and(|v|v.len()==1) {*value=value.as_array_mut().unwrap().remove(0);}}
    Value::Object(fields)
}
/// Convert contiguous host bytes only at a terminal JSON boundary, never in
/// graph transport. Preserve integer precision and dtype rounding.
pub fn tensor_json(spec:&TensorSpec,bytes:&[u8])->Result<Value> {
    if spec.byte_len()?!=bytes.len() {return Err(invalid("output tensor byte count"));}
    let values=bytes.chunks_exact(spec.element_bytes()).map(|b|scalar_json(spec.dtype,b)).collect::<Result<Vec<_>>>()?;

    fn shape(dims:&[usize],values:&mut std::vec::IntoIter<Value>)->Value {
        match dims.split_first() {Some((n,tail))=>Value::Array((0..*n).map(|_|shape(tail,values)).collect()),None=>values.next().unwrap()}
    }
    Ok(shape(&spec.shape,&mut values.into_iter()))
}

/// Read exact dense integer tensor values without a JSON array intermediate.
/// Callers gather strided views first and retain the original physical reader.
pub fn tensor_integers(spec:&TensorSpec,bytes:&[u8])->Result<Vec<i128>> {
    if spec.byte_len()?!=bytes.len() {return Err(invalid("integer tensor byte count"));}
    // The graph adapter represents an untyped [] as an empty bool vector.
    // It denotes no integers, rather than boolean token values.
    if spec.dtype == Dtype::Bool && spec.shape == [0] && bytes.is_empty() {
        return Ok(Vec::new());
    }
    // Width and byte coverage are already validated. Keep the element iterator
    // infallible and exact-sized, so collect reserves once instead of growing
    // through Result's short-circuiting iterator. Dispatch dtype only once.
    macro_rules! decode {($t:ty)=>{bytes.chunks_exact(std::mem::size_of::<$t>())
        .map(|b|i128::from(<$t>::from_le_bytes(b.try_into().unwrap()))).collect()}}
    Ok(match spec.dtype {
        Dtype::I8=>bytes.iter().map(|b|i128::from(*b as i8)).collect(),
        Dtype::U8=>bytes.iter().map(|b|i128::from(*b)).collect(),
        Dtype::I16=>decode!(i16),Dtype::I32=>decode!(i32),Dtype::I64=>decode!(i64),
        Dtype::U16=>decode!(u16),Dtype::U32=>decode!(u32),Dtype::U64=>decode!(u64),
        _=>return Err(invalid("token IDs require an integer tensor dtype")),
    })
}

fn scalar_json(dtype:Dtype,b:&[u8])->Result<Value> {
    fn float(v:f64)->Result<Value> {serde_json::Number::from_f64(v).map(Value::Number).ok_or_else(||invalid("nonfinite tensor cannot be encoded as JSON"))}
    fn small(bits:u16,m:u32,e:u32,bias:i32)->f64 {
        let sign=if bits&(1<<(m+e))!=0 {-1.}else{1.};let exponent=(bits as u32>>m)&((1<<e)-1);let fraction=bits as u32&((1<<m)-1);
        sign*if exponent==0 {(fraction as f64)*2f64.powi(1-bias-m as i32)}else{((1<<m)+fraction) as f64*2f64.powi(exponent as i32-bias-m as i32)}
    }
        macro_rules! n {($t:ty)=>{<$t>::from_le_bytes(b.try_into().unwrap())}}
        Ok(match dtype {
            Dtype::Bool=>Value::Bool(b[0]!=0),Dtype::U8=>Value::from(b[0]),Dtype::I8=>Value::from(b[0] as i8),
            Dtype::U16=>Value::from(n!(u16)),Dtype::U32=>Value::from(n!(u32)),Dtype::U64=>Value::from(n!(u64)),
            Dtype::I16=>Value::from(n!(i16)),Dtype::I32=>Value::from(n!(i32)),Dtype::I64=>Value::from(n!(i64)),
            Dtype::F32=>float(n!(f32) as f64)?,Dtype::F64=>float(n!(f64))?,
            Dtype::F16=>{let v=n!(u16);if v&0x7c00==0x7c00 {return Err(invalid("nonfinite tensor cannot be encoded as JSON"));}float(small(v,10,5,15))?},
            Dtype::Bf16=>float(f32::from_bits((n!(u16) as u32)<<16) as f64)?,
            Dtype::Float8E4m3fn=>{if b[0]&0x7f==0x7f {return Err(invalid("nonfinite tensor cannot be encoded as JSON"));}float(small(b[0] as u16,3,4,7))?},
            Dtype::Float8E5m2=>{if b[0]&0x7c==0x7c {return Err(invalid("nonfinite tensor cannot be encoded as JSON"));}float(small(b[0] as u16,2,5,15))?},
        })
}
/// Convert dense host storage with the shared scalar rounding rules. Numeric
/// objects are bounded locally and never cross the native service ABI.
pub fn cast_dense(spec:TensorSpec,bytes:Vec<u8>,dtype:Dtype)->Result<(TensorSpec,Vec<u8>)> {
    if spec.byte_len()?!=bytes.len(){return Err(invalid("cast tensor byte coverage"));}
    let shape=spec.shape.clone();
    if spec.dtype==dtype{return Ok((TensorSpec::contiguous(dtype,shape),bytes));}
    let target=TensorSpec::contiguous(dtype,shape);
    let mut output=Vec::with_capacity(target.byte_len()?);
    for chunk in bytes.chunks(32768*spec.element_bytes()) {
        let count=chunk.len()/spec.element_bytes();
        let value=tensor_json(&TensorSpec::contiguous(spec.dtype,vec![count]),chunk)?;
        let allocation=super::metadata::AllocationInfo {shape:vec![count],
            dtype:serde_json::to_value(dtype)?.as_str().ok_or_else(||invalid("dtype encoding"))?.to_owned(),
            device:"cpu".into(),source:None,value,is_tensor:true,replica_group:None,replica_index:None,
            cache_hit:false,cache_key:None,aux:Value::Null};
        output.extend(encode_inline(&allocation)?.1);
    }
    Ok((target,output))
}

pub fn select_dense_rows(spec:TensorSpec,bytes:Vec<u8>,rows:Vec<Option<usize>>)->Result<(TensorSpec,Vec<u8>)> {
    let count=*spec.shape.first().ok_or_else(||invalid("row selection requires an axis"))?;
    if spec.byte_len()?!=bytes.len() || rows.iter().flatten().any(|index|*index>=count) {
        return Err(invalid("row selection exceeds source coverage"));
    }
    let mut shape=spec.shape.clone();shape[0]=1;
    let stride=TensorSpec::contiguous(spec.dtype,shape.clone()).byte_len()?;
    shape[0]=rows.len();let target=TensorSpec::contiguous(spec.dtype,shape);
    let mut output=vec![0;target.byte_len()?];
    for (index,source) in rows.into_iter().enumerate() {
        if let Some(source)=source {output[index*stride..(index+1)*stride]
            .copy_from_slice(&bytes[source*stride..(source+1)*stride]);}
    }
    Ok((target,output))
}

/// Convert already dense numeric bytes without materializing an array tree.
pub fn tensor_pcm16(spec:&TensorSpec,bytes:&[u8])->Result<Vec<u8>> {
    if spec.byte_len()?!=bytes.len() {return Err(invalid("PCM tensor byte count"));}
    let mut pcm=Vec::with_capacity(bytes.len()/spec.element_bytes()*2);
    for b in bytes.chunks_exact(spec.element_bytes()) {
        let value=scalar_json(spec.dtype,b)?;
        let value=if let Some(v)=value.as_bool(){if v{1.0}else{0.0}}else{value.as_f64().ok_or_else(||invalid("PCM numeric sample"))?};
        pcm.extend_from_slice(&(((value as f32).clamp(-1.0,1.0)*32767.0) as i16).to_le_bytes());
    }
    Ok(pcm)
}

/// Same versioned ABI and retained provider as other native MM operations.
/// Bound both input descriptors and output values; large/strided tensors do not
/// require an unbounded service frame or a Python fallback.
#[derive(Clone)]
pub struct OutputBridge {service:std::sync::Arc<omni_native_runtime::service_abi::NativeService>,target:String,request:Option<(String,Option<String>)>}
/// Import terminal read capabilities into an existing destination request.
/// This operation reuses its MM ledger; it never starts another request.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopedReads {
    pub version:u32,pub operation:String,pub request:String,pub session:Option<String>,pub reads:Vec<Read>,
}
impl OutputBridge {
    pub fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {self.service.execution_contract()}
    pub fn require_native_framework(&self,boundary:&str,allow_model_compute:bool)->std::result::Result<(),String> {
        self.service.require_native_framework(boundary,allow_model_compute)
    }
    pub fn new(service:std::sync::Arc<omni_native_runtime::service_abi::NativeService>,target:String)->Self {Self {service,target,request:None}}
    pub fn for_request(&self,request:&str,session:Option<&str>)->Self {
        Self {service:self.service.clone(),target:self.target.clone(),request:Some((request.into(),session.map(str::to_owned)))}
    }
    pub async fn concatenate_rows(&self,request:ConcatenateRows)->Result<Map<String,Value>> {
        let bytes=omni_native_runtime::task::submit_cpu(move||serde_json::to_vec(&request))
            .map_err(|e|invalid(e))?.await.ok_or(DataFlowError::Stopping)??;
        let reply=self.service.call(&bytes).await.ok_or(DataFlowError::Stopping)?.map_err(DataFlowError::Transfer)?;
        serde_json::from_slice::<std::result::Result<Map<String,Value>,String>>(&reply)?.map_err(DataFlowError::Transfer)
    }
    pub async fn materialize(&self,fields:Map<String,Value>)->Result<Value> {
        Ok(self.materialize_binary(fields,None).await?.fields)
    }
    pub async fn materialize_grouped(&self,fields:Map<String,Value>)->Result<Map<String,Value>> {
        let mut prefix=String::from("\u{001f}omni_grouped\u{001f}");
        while fields.keys().any(|name|name.starts_with(&prefix)) {
            prefix.push('_');
        }
        let mut flat_map=Map::new();
        let mut grouped_fields:Vec<(String,usize)>=Vec::new();
        for (name,value) in fields {
            if let Value::Array(frames)=&value {
                if !frames.is_empty() && frames.iter().all(Value::is_array) && frames.iter().any(has_transport_adapter) {
                    let field_slot=grouped_fields.len();
                    grouped_fields.push((name,frames.len()));
                    for (index,frame) in frames.iter().enumerate() {
                        flat_map.insert(format!("{prefix}{field_slot}\u{001f}{index}"),frame.clone());
                    }
                    continue;
                }
            }
            flat_map.insert(name,value);
        }
        let materialized=self.materialize(flat_map).await?;
        let mut out=materialized.as_object().ok_or_else(||invalid("grouped materialization requires object fields"))?.clone();
        for (field_slot,(name,frame_count)) in grouped_fields.into_iter().enumerate() {
            let mut frames=Vec::with_capacity(frame_count);
            for index in 0..frame_count {
                let key=format!("{prefix}{field_slot}\u{001f}{index}");
                frames.push(out.remove(&key).unwrap_or(Value::Null));
            }
            out.insert(name,Value::Array(frames));
        }
        Ok(out)
    }
    pub async fn materialize_binary(&self,fields:Map<String,Value>,binary_field:Option<&str>)->Result<Materialized> {
        let mut plan=plan_binary(fields,&self.target,binary_field)?;
        let binary_field=binary_field.filter(|_|plan.binary_selected);
        let mut binary=plan.binary;
        let mut windows=Vec::new();let mut layouts=Vec::new();
        for (index,read) in plan.reads.iter().enumerate() {
            let source=read.allocation.source.as_ref().ok_or_else(||invalid("output read source"))?;
            let spec:TensorSpec=serde_json::from_value(source["view"].clone())?;
            let elements=spec.byte_len()?/spec.element_bytes();
            // Transfer dense binary elements across the local service ABI.
            // At most 16 x 32768 x 8 bytes plus framing per reply; JSON
            // expansion occurs only in the final HTTP protocol owner.
            for start in (0..elements).step_by(32768) {
                let mut window=read.clone();window.start=start;window.count=Some((elements-start).min(32768));
                window.allocation.value=Value::Null;window.allocation.aux=Value::Null;window.allocation.cache_key=None;
                windows.push((index,window));
            }
            // Even empty tensors must validate their real source grant.
            if elements==0 {let mut window=read.clone();window.count=Some(0);windows.push((index,window));}
            layouts.push(spec);
        }
        let mut flat=vec![Vec::new();plan.reads.len()];
        let requests=windows.chunks(16).map(|batch| {
            let reads=batch.iter().map(|(_,read)|read.clone()).collect::<Vec<_>>();
            if let Some((request,session))=&self.request {
                serde_json::to_vec(&ScopedReads {version:1,operation:"read_scoped".into(),
                    request:request.clone(),session:session.clone(),reads})
            } else {serde_json::to_vec(&reads)}
        }).collect::<std::result::Result<Vec<_>,_>>()?;
        let batches=requests.into_iter().map(|request| {
            let service=self.service.clone();async move {
                let reply=service.call(&request).await.ok_or(DataFlowError::Stopping)?.map_err(DataFlowError::Transfer)?;
                Ok::<_,DataFlowError>(reply)
            }
        });
        let replies=omni_native_runtime::task::collect_bounded(batches,std::num::NonZeroUsize::new(4).unwrap()).await;
        // Never propagate an error before all accepted sibling IO has drained.
        for (batch,reply) in windows.chunks(16).zip(replies) {
            let reply=reply?;let values=decode_read_reply(&reply)?;
            if batch.len()!=values.len() {return Err(invalid("output service response count"));}
            for ((index,read),value) in batch.iter().zip(values) {
                if value.len()!=read.count.unwrap()*layouts[*index].element_bytes() {return Err(invalid("output service window length"));}
                flat[*index].extend_from_slice(value);
            }
        }
        for ((read,shape),values) in plan.reads.into_iter().zip(layouts).zip(flat) {
            if binary_field==Some(read.field.as_str()) {binary.push((read.index,DenseTensor{spec:shape,bytes:values}));}
            else {plan.fields[&read.field].as_array_mut().unwrap()[read.index]=tensor_json(&shape,&values)?;}
        }
        binary.sort_by_key(|(index,_)|*index);
        Ok(Materialized {fields:finish(plan.fields),binary:binary_field.map(|_|binary.into_iter().map(|(_,tensor)|tensor).collect())})
    }
}

// Versioned byte-only reply inside the shared service ABI. No Rust objects,
// addresses or ownership cross cdylibs. Remote storage still uses MM transport.
const READ_REPLY:&[u8]=b"OMRO\x01";
pub fn encode_read_reply(result:Result<Vec<Vec<u8>>>)->Vec<u8> {
    let mut reply=READ_REPLY.to_vec();
    match result {
        Ok(blocks)=> {
            reply.push(0);reply.extend_from_slice(&(blocks.len() as u64).to_le_bytes());
            for block in blocks {reply.extend_from_slice(&(block.len() as u64).to_le_bytes());reply.extend_from_slice(&block);}
        },Err(error)=> {reply.push(1);reply.extend_from_slice(&serde_json::to_vec(&crate::protocol::Response::error(&error)).expect("error reply"));}
    }
    reply
}
pub fn decode_read_reply(reply:&[u8])->Result<Vec<&[u8]>> {
    let Some(mut data)=reply.strip_prefix(READ_REPLY) else {return Err(invalid("unsupported output read reply"))};
    let (&status,rest)=data.split_first().ok_or_else(||invalid("truncated output read reply"))?;data=rest;
    if status==1 {
        return match serde_json::from_slice::<crate::protocol::Response>(data)? {
            crate::protocol::Response::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
            _=>Err(invalid("invalid output read error")),
        };
    }
    if status!=0 {return Err(invalid("invalid output read status"));}
    fn length(data:&mut &[u8])->Result<usize> {
        if data.len()<8 {return Err(invalid("truncated output read length"));}
        let n=u64::from_le_bytes(data[..8].try_into().unwrap());*data=&data[8..];
        usize::try_from(n).map_err(|_|invalid("output read length overflow"))
    }
    let count=length(&mut data)?;
    if count>data.len()/8 {return Err(invalid("output read block count"));}
    let mut blocks=Vec::with_capacity(count);
    for _ in 0..count {let n=length(&mut data)?;if n>data.len() {return Err(invalid("truncated output read block"));}blocks.push(&data[..n]);data=&data[n..];}
    if !data.is_empty() {return Err(invalid("trailing output read bytes"));}
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn wrapped(dtype:&str,shape:Vec<usize>,value:Value)->Value {json!({TAG:"omni.tensor-meta/v1","value":{
        "shape":shape,"dtype":dtype,"device":"cpu","value":value,"is_tensor":dtype!="json","schema":"data_flow_v2.tensor.v1"}})}
    #[test] fn dense_cast_preserves_identity_bits_and_shared_rounding() {
        let spec=TensorSpec::contiguous(Dtype::F32,vec![3]);
        let bytes=[1.001f32,1.00390625,1.01171875].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let (target,cast)=cast_dense(spec.clone(),bytes,Dtype::Bf16).unwrap();
        assert_eq!(tensor_json(&target,&cast).unwrap(),json!([1.,1.,1.015625]));
        let bits=f32::NAN.to_le_bytes().to_vec();
        assert_eq!(cast_dense(TensorSpec::contiguous(Dtype::F32,vec![1]),bits.clone(),Dtype::F32).unwrap().1,bits);
        assert!(cast_dense(spec,vec![0;4],Dtype::Bf16).is_err());
        let (empty,bytes)=cast_dense(TensorSpec::contiguous(Dtype::F32,vec![0,4096]),vec![],Dtype::Bf16).unwrap();
        assert_eq!(empty.shape,vec![0,4096]);assert!(bytes.is_empty());
        let count=32769; // Cross the bounded conversion window.
        let source=vec![0;count*4];let (_,cast)=cast_dense(TensorSpec::contiguous(Dtype::F32,vec![count]),source,Dtype::Bf16).unwrap();
        assert_eq!(cast,vec![0;count*2]);
    }
    #[test] fn pcm_projection_keeps_dense_bytes_until_terminal_conversion() {
        let p=plan_binary(json!({"samples":[wrapped("torch.float32",vec![5],json!([0.,0.25,-0.25,2.,-2.]))]}).as_object().unwrap().clone(),"cpu",Some("samples")).unwrap();
        assert!(p.reads.is_empty());assert_eq!(p.binary.len(),1);
        assert_eq!(p.fields["samples"],json!([null]));
        let tensor=&p.binary[0].1;
        let expected:Vec<u8>=[0i16,8191,-8191,32767,-32767].into_iter().flat_map(i16::to_le_bytes).collect();
        assert_eq!(tensor_pcm16(&tensor.spec,&tensor.bytes).unwrap(),expected);
    }
    fn prior_nested(value:Value)->Result<Value> {
        match output_value(value)? {
            OutputValue::Allocation(a)=>if a.is_tensor {Ok(Value::Null)}else{prior_nested(a.value)},
            OutputValue::Plain(Value::Object(m))=>Ok(Value::Object(m.into_iter().map(|(k,v)|Ok((k,prior_nested(v)?))).collect::<Result<_>>()?)),
            OutputValue::Plain(Value::Array(a))=>Ok(Value::Array(a.into_iter().map(prior_nested).collect::<Result<_>>()?)),
            OutputValue::Plain(v)=>Ok(v),
        }
    }
    #[test]
    fn plain_collections_preserve_normalization_errors_and_binary_selection() {
        for value in [json!([]),json!({}),json!([null,true,-1,2.5,"text"]),
            json!({"ids":[i64::MIN,u64::MAX],"nested":[[1,2],{"x":true}]}),
            json!([wrapped("torch.int64",vec![1],json!([9])),{"x":wrapped("json",vec![],json!([1,2]))}]),
            json!({"x":{TAG:"invalid","value":0,"extra":false}})] {
            let expected=prior_nested(value.clone());let actual=nested(value);
            match (expected,actual) {
                (Ok(expected),Ok(actual))=>assert_eq!(actual,expected),
                (Err(expected),Err(actual))=>assert_eq!(actual.to_string(),expected.to_string()),
                _=>panic!("normalization changed success/error semantics"),
            }
        }
        for items in [json!([]),json!([null]),json!([1,2.5,true,"text"])] {
            let fields=Map::from_iter([("values".into(),items.clone())]);
            let p=plan_binary(fields,"cpu",Some("values")).unwrap();
            assert!(p.reads.is_empty());assert!(!p.binary_selected);assert!(p.binary.is_empty());
            let expected=if items.as_array().unwrap().len()==1 {items[0].clone()}else{items};
            assert_eq!(finish(p.fields)["values"],expected);
        }
    }
    #[test]
    #[ignore="local production nested transport normalization benchmark"]
    fn scalar_collection_normalization_local_cost() {
        use std::{hint::black_box,time::Instant};
        let value=json!({"request":{"ids":(0..65536).collect::<Vec<_>>(),
            "hash":(0..65536).collect::<Vec<_>>()},"other":{"enabled":true}});
        let mut times=[Vec::new(),Vec::new()];
        for round in 0..8 {for mode in [round%2,1-round%2] {
            let values=(0..8).map(|_|value.clone()).collect::<Vec<_>>();let start=Instant::now();
            let results=values.into_iter().map(|value|if mode==0 {prior_nested(value)}else{nested(value)})
                .collect::<Result<Vec<_>>>().unwrap();
            times[mode].push(start.elapsed().as_secs_f64()*1000./8.);black_box(&results);
        }}
        println!("nested_scalar_normalization rows=65536 pairs=8 prior_ms={:?} scalar_identity_ms={:?}",times[0],times[1]);
    }
    #[test] fn field_cardinality_and_nested_values_match_terminal_contract() {
        let fields=json!({"one":[wrapped("torch.int64",vec![2],json!([i64::MIN,i64::MAX]))],
            "many":[wrapped("json",vec![],json!({"a":true})),wrapped("json",vec![],json!("b"))],"empty":[]});
        let p=plan(fields.as_object().unwrap().clone(),"cpu").unwrap();assert!(p.reads.is_empty());
        assert_eq!(finish(p.fields),json!({"one":[i64::MIN,i64::MAX],"many":[{"a":true},"b"],"empty":[]}));
    }
    #[test] fn inline_dtype_rounding_shape_and_integer_precision() {
        for (dtype,shape,input,expected) in [
            ("torch.float32",vec![1],json!([1.00000001]),json!([1.0])),
            ("torch.uint64",vec![],json!(u64::MAX),json!(u64::MAX)),
            ("torch.bool",vec![2,0],json!([]),json!([[],[]])),
            ("torch.float16",vec![2],json!([1.5,-2.]),json!([1.5,-2.])),
            ("torch.bfloat16",vec![1],json!([1.001]),json!([1.])),
        ] {
            let p=plan(json!({"x":[wrapped(dtype,shape,input)]}).as_object().unwrap().clone(),"cpu").unwrap();
            assert_eq!(finish(p.fields)["x"],expected);
        }
        assert!(tensor_json(&TensorSpec::contiguous(Dtype::F32,vec![1]),&f32::NAN.to_le_bytes()).is_err());
    }
    #[test] fn replicas_keep_order_and_source_reads_are_explicit() {
        let mut a=wrapped("torch.int64",vec![1],json!([1]));a["value"]["replica_group"]=json!("g");a["value"]["device"]=json!("cuda:0");
        let mut b=a.clone();b["value"]["device"]=json!("cpu");b["value"]["source"]=json!({"name":"x"});b["value"]["value"]=Value::Null;
        let p=plan(json!({"x":[a,b]}).as_object().unwrap().clone(),"cpu").unwrap();
        assert_eq!(p.reads.len(),1);assert_eq!(p.reads[0].index,0);assert_eq!(p.reads[0].allocation.device,"cpu");
    }
    #[test] fn opaque_values_and_business_adapters_require_callbacks() {
        assert!(!supported(&json!({"x":{"__omni_flow_python_object__":"id"}})));
        assert!(!supported(&json!({TAG:"business.adapter","value":1})));
        let bad=json!({TAG:"omni.tensor-meta/v1","value":{},"extra":1});
        assert!(plan(json!({"x":bad}).as_object().unwrap().clone(),"cpu").is_err());
    }
    #[test] fn binary_selection_uses_validated_metadata_and_preserves_mixed_json() {
        let a=wrapped("torch.float32",vec![1],json!([0.5]));
        let fields=json!({"audio":[a.clone(),wrapped("json",vec![],json!({"text":"hello"}))]});
        let p=plan_binary(fields.as_object().unwrap().clone(),"cpu",Some("audio")).unwrap();
        assert!(!p.binary_selected);assert!(p.binary.is_empty());
        assert_eq!(finish(p.fields),json!({"audio":[[0.5],{"text":"hello"}]}));
        let mut invalid=a.clone();invalid["value"]["unknown"]=json!(true);
        assert!(plan_binary(json!({"audio":[a,invalid]}).as_object().unwrap().clone(),"cpu",Some("audio")).is_err());
        let p=plan_binary(json!({"audio":[]}).as_object().unwrap().clone(),"cpu",Some("audio")).unwrap();
        assert!(!p.binary_selected);
    }
    #[test] fn replica_selection_moves_sources_in_logical_group_order() {
        let replica=|group:&str,device:&str,n:i64| {
            let mut a=wrapped("torch.int64",vec![1],Value::Null);
            a["value"]["replica_group"]=json!(group);a["value"]["device"]=json!(device);
            a["value"]["source"]=json!({"name":n});a
        };
        let p=plan(json!({"x":[replica("a","cuda:0",0),replica("b","cpu",1),replica("a","cpu",2)]}).as_object().unwrap().clone(),"cpu").unwrap();
        assert_eq!(p.reads.iter().map(|r|(r.index,r.allocation.source.as_ref().unwrap()["name"].as_i64().unwrap())).collect::<Vec<_>>(),vec![(0,2),(1,1)]);
    }
    #[test] fn nested_descriptors_do_not_gain_physical_read_authority() {
        let mut tensor=wrapped("torch.int64",vec![1],Value::Null);
        tensor["value"]["source"]=json!({"name":"not-a-top-level-grant"});
        let inner=json!({TAG:"omni.allocation-info/v1","value":{"shape":[],"dtype":"json","device":"cpu","is_tensor":false,"value":{"text":"hello","tensor":tensor}}});
        let p=plan(json!({"x":wrapped("json",vec![],inner)}).as_object().unwrap().clone(),"cpu").unwrap();
        assert!(p.reads.is_empty());assert_eq!(finish(p.fields),json!({"x":{"text":"hello","tensor":null}}));
    }
    #[test] fn mixed_inline_and_physical_binary_output_keeps_order_and_source_failures() {
        use omni_native_runtime::service_abi::{Service,ServiceFuture,ExportedService,NativeService};
        struct Samples;
        impl Service for Samples {
            fn call(&self,request:Vec<u8>)->ServiceFuture {Box::pin(async move {
                let reads:Vec<Read>=serde_json::from_slice(&request).unwrap();
                encode_read_reply(reads.into_iter().map(|r| {
                    if r.allocation.source.as_ref().unwrap()["grant"]!="valid" {return Err(invalid("expired source"));}
                    Ok(0.25f32.to_le_bytes().to_vec())
                }).collect())
            })}
        }
        let exported=ExportedService::new(std::sync::Arc::new(Samples));
        let service=unsafe {NativeService::import(exported.table(),std::sync::Arc::new(()))}.unwrap();
        let bridge=OutputBridge::new(service,"cpu".into());
        let inline=wrapped("torch.float32",vec![1],json!([-0.5]));
        let mut physical=wrapped("torch.float32",vec![1],Value::Null);
        physical["value"]["source"]=json!({"view":{"dtype":"f32","shape":[1]},"grant":"valid"});
        let result=omni_native_runtime::task::block_on(bridge.materialize_binary(
            json!({"audio":[physical.clone(),inline],"text":wrapped("json",vec![],json!("hello"))}).as_object().unwrap().clone(),Some("audio"))).unwrap();
        let binary=result.binary.unwrap();assert_eq!(binary.len(),2);
        assert_eq!(binary[0].bytes,0.25f32.to_le_bytes());assert_eq!(binary[1].bytes,(-0.5f32).to_le_bytes());
        assert_eq!(result.fields["text"],"hello");
        physical["value"]["source"]["grant"]=json!("expired");
        assert!(omni_native_runtime::task::block_on(bridge.materialize_binary(
            json!({"audio":physical}).as_object().unwrap().clone(),Some("audio"))).is_err());
    }
    #[test] fn large_terminal_values_cross_the_bounded_service_without_changing_shape() {
        use omni_native_runtime::service_abi::{Service,ServiceFuture,ExportedService,NativeService};
        struct Values;
        impl Service for Values {
            fn call(&self,request:Vec<u8>)->ServiceFuture {Box::pin(async move {
                let reads:Vec<Read>=serde_json::from_slice(&request).unwrap();
                assert!(reads.len()<=16);
                let values=reads.iter().map(|r| {
                    assert!(r.count.unwrap()<=32768);
                    (0..r.count.unwrap()).flat_map(|_|u64::MAX.to_le_bytes()).collect::<Vec<_>>()
                }).collect::<Vec<_>>();
                let bytes=encode_read_reply(Ok(values));
                assert!(bytes.len()<16*1024*1024);bytes
            })}
        }
        let exported=ExportedService::new(std::sync::Arc::new(Values));
        let service=unsafe {NativeService::import(exported.table(),std::sync::Arc::new(()))}.unwrap();
        let mut value=wrapped("torch.uint64",vec![900,1000],Value::Null);
        value["value"]["source"]=json!({"view":{"dtype":"u64","shape":[900,1000]}});
        let result=omni_native_runtime::task::block_on(OutputBridge::new(service,"cpu".into()).materialize(
            json!({"x":[value]}).as_object().unwrap().clone())).unwrap();
        let rows=result["x"].as_array().unwrap();assert_eq!(rows.len(),900);
        assert!(rows.iter().all(|r|r.as_array().unwrap().len()==1000 && r.as_array().unwrap().iter().all(|v|v.as_u64()==Some(u64::MAX))));
    }

    #[test]
    fn request_scoped_reads_keep_empty_sources_and_bounded_windows() {
        use omni_native_runtime::service_abi::{Service,ServiceFuture,ExportedService,NativeService};
        use std::sync::{Arc,Mutex};
        struct Reads(Arc<Mutex<Vec<usize>>>);
        impl Service for Reads {
            fn call(&self,request:Vec<u8>)->ServiceFuture {
                let seen=self.0.clone();
                Box::pin(async move {
                    let command:ScopedReads=serde_json::from_slice(&request).unwrap();
                    assert_eq!(command.version,1);assert_eq!(command.operation,"read_scoped");
                    assert_eq!(command.request,"call");assert_eq!(command.session.as_deref(),Some("session"));
                    seen.lock().unwrap().push(command.reads.len());
                    encode_read_reply(Ok(command.reads.iter().map(|read| {
                        assert!(read.count.unwrap()<=32768);
                        vec![0;read.count.unwrap()*8]
                    }).collect()))
                })
            }
        }
        let seen=Arc::new(Mutex::new(vec![]));
        let exported=ExportedService::new(Arc::new(Reads(seen.clone())));
        let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let mut large=wrapped("torch.int64",vec![65537],Value::Null);
        large["value"]["source"]=json!({"view":{"dtype":"i64","shape":[65537]}});
        let mut empty=wrapped("torch.int64",vec![0],Value::Null);
        empty["value"]["source"]=json!({"view":{"dtype":"i64","shape":[0]}});
        let value=omni_native_runtime::task::block_on(OutputBridge::new(service,"cpu".into())
            .for_request("call",Some("session")).materialize_binary(
                json!({"ids":[large,empty]}).as_object().unwrap().clone(),Some("ids"))).unwrap();
        let binary=value.binary.unwrap();assert_eq!(binary.len(),2);
        assert_eq!(binary[0].bytes.len(),65537*8);assert!(binary[1].bytes.is_empty());
        assert_eq!(*seen.lock().unwrap(),vec![4]);
    }

    #[test]
    fn grouped_multi_frame_materialization_preserves_frame_structure_and_reads_sources() {
        use omni_native_runtime::service_abi::{Service,ServiceFuture,ExportedService,NativeService};
        struct Shapes;
        impl Service for Shapes {
            fn call(&self,request:Vec<u8>)->ServiceFuture {Box::pin(async move {
                let reads:Vec<Read>=serde_json::from_slice(&request).unwrap();
                encode_read_reply(Ok(reads.into_iter().map(|read| {
                    let pair=match read.allocation.source.as_ref().unwrap()["id"].as_u64().unwrap() {
                        1=>[3i64,4i64],
                        _=>[5i64,6i64],
                    };
                    pair.into_iter().flat_map(i64::to_le_bytes).collect()
                }).collect()))
            })}
        }
        let exported=ExportedService::new(std::sync::Arc::new(Shapes));
        let service=unsafe {NativeService::import(exported.table(),std::sync::Arc::new(()))}.unwrap();
        let bridge=OutputBridge::new(service,"cpu".into());
        let mut physical_a=wrapped("torch.int64",vec![1,2],Value::Null);
        physical_a["value"]["source"]=json!({"view":{"dtype":"i64","shape":[1,2]},"id":1});
        let mut physical_b=wrapped("torch.int64",vec![1,2],Value::Null);
        physical_b["value"]["source"]=json!({"view":{"dtype":"i64","shape":[1,2]},"id":2});
        let fields=json!({
            "single":[[physical_a.clone()]],
            "multi":[[physical_a],[physical_b]],
            "flat":[wrapped("json",vec![],json!(42))],
            "plain_nested":[[1,2],[3,4]]
        }).as_object().unwrap().clone();
        let out=omni_native_runtime::task::block_on(bridge.materialize_grouped(fields)).unwrap();
        assert_eq!(out["single"],json!([[[3,4]]]));
        assert_eq!(out["multi"],json!([[[3,4]],[[5,6]]]));
        assert_eq!(out["flat"],json!(42));
        assert_eq!(out["plain_nested"],json!([[1,2],[3,4]]));
    }

}
