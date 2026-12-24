//! Native business-value projection into the existing graph tensor-meta ABI.
//! This only describes values. Physical sources must come from an original MM
//! completed-output exporter and retain its ownership until graph settlement.
use omni_flow_data_flow_v2::{DataFlowError, Result};
use serde_json::{json, Map, Value};
const TAG: &str = "__omni_transport_adapter_v1__";

pub fn tensor(shape: Vec<usize>, dtype: crate::weight_share::Dtype, source: Value) -> Value {
    use crate::weight_share::Dtype::*;
    let dtype=match dtype {Bool=>"torch.bool",U8=>"torch.uint8",I8=>"torch.int8",
        U16=>"torch.uint16",I16=>"torch.int16",U32=>"torch.uint32",I32=>"torch.int32",
        U64=>"torch.uint64",I64=>"torch.int64",F16=>"torch.float16",Bf16=>"torch.bfloat16",
        F32=>"torch.float32",F64=>"torch.float64",Float8E4m3fn=>"torch.float8_e4m3fn",Float8E5m2=>"torch.float8_e5m2"};
    json!({TAG:"omni.tensor-meta/v1","value":{
        "shape":shape,"dtype":dtype,"device":"cpu","value":null,
        "source":source,"is_tensor":true,"replica_group":null,"replica_index":null}})
}

/// Match the shared Python value adapter: a numeric list is one inline tensor,
/// including an empty bool vector; scalar numbers/bools are JSON controls.
/// Callers pass physical tensors separately, so model JSON cannot acquire MM
/// authority by resembling a transport marker.
pub fn value(value: Value) -> Result<Value> {
    let (dtype, shape, numeric) = match &value {
        Value::Null => ("None", vec![], false),
        Value::String(_) => ("str", vec![], false),
        Value::Array(rows) if rows.iter().all(|v|v.is_boolean() || v.is_number()) => {
            let dtype = if rows.iter().all(Value::is_boolean) {"torch.bool"}
                else if rows.iter().any(|v|v.as_number().is_some_and(|n|n.is_f64())) {"torch.float32"}
                else if rows.iter().all(|v|v.is_boolean() || v.as_i64().is_some()) {"torch.int64"}
                else if rows.iter().all(|v|v.is_boolean() || v.as_u64().is_some()) {"torch.uint64"}
                else {return Err(DataFlowError::Invalid("integer vector exceeds a lossless 64-bit tensor range".into()));};
            (dtype, vec![rows.len()], true)
        },
        _ => ("json", vec![], false),
    };
    // Only construct the small descriptor through serde. The business value
    // already has owned JSON storage; serializing it again rebuilds every leaf.
    let mut wrapped=json!({TAG:"omni.tensor-meta/v1","value":{
        "shape":shape,"dtype":dtype,"device":"cpu","value":null,
        "source":null,"is_tensor":numeric,"replica_group":null,"replica_index":null}});
    wrapped["value"]["value"]=value;
    Ok(wrapped)
}
pub fn fields(fields: Map<String, Value>) -> Result<Map<String, Value>> {
    fields.into_iter().map(|(name,v)|Ok((name,Value::Array(vec![value(v)?])))).collect()
}

/// Trusted native policy declarations preserve tensor dtype/shape without
/// assigning physical ownership to caller-supplied JSON objects.
pub fn typed_fields(fields:Map<String,Value>,types:&[(&str,crate::weight_share::Dtype)])->Result<Map<String,Value>> {
    use crate::weight_share::Dtype;
    fn shape(value:&Value,dtype:Dtype)->Result<Vec<usize>> {
        if let Value::Array(items)=value {
            let sub=items.first().map(|v|shape(v,dtype)).transpose()?.unwrap_or_default();
            for item in items {if shape(item,dtype)?!=sub{return Err(DataFlowError::Invalid("ragged native tensor output".into()));}}
            let mut out=vec![items.len()];out.extend(sub);return Ok(out);
        }
        let valid=match dtype {
            Dtype::I32=>value.as_i64().is_some_and(|v|i32::try_from(v).is_ok()),
            Dtype::I64=>value.as_i64().is_some(),
            Dtype::F32|Dtype::F64=>value.as_f64().is_some_and(f64::is_finite),
            Dtype::Bool=>value.is_boolean(),
            _=>false,
        };
        if !valid{return Err(DataFlowError::Invalid("value cannot be represented by declared native tensor dtype".into()));}
        Ok(vec![])
    }
    fields.into_iter().map(|(name,v)| {
        let wrapped=if let Some((_,dtype))=types.iter().find(|(key,_)|*key==name) {
            if !v.is_array(){return Err(DataFlowError::Invalid("native tensor output must be an array".into()));}
            let mut wrapped=tensor(shape(&v,*dtype)?,*dtype,Value::Null);
            wrapped["value"]["value"]=v;wrapped
        }else{value(v)?};
        Ok((name,Value::Array(vec![wrapped])))
    }).collect()
}

#[derive(Clone)]
pub struct DenseFields {
    fields:Map<String,Value>,
    pub tensors:std::collections::BTreeMap<String,super::output::DenseTensor>,
}
pub fn dense_fields(fields:Map<String,Value>,types:&[(&str,crate::weight_share::Dtype)])->Result<DenseFields> {
    let mut controls=Map::new();let mut tensors=std::collections::BTreeMap::new();
    for (name,mut field) in typed_fields(fields,types)? {
        if field[0]["value"]["is_tensor"]==true {
            let mut wrapper=field.as_array_mut().unwrap().remove(0);
            let mut metadata=wrapper.as_object_mut().unwrap().remove("value").unwrap();
            // This is our own typed_fields descriptor. Decode its small wire
            // metadata, retaining all the ordinary validation, without sending
            // the already-owned business array through Deserialize<Value>.
            // In arbitrary_precision builds that round trip allocates a new
            // String for every numeric leaf before encoding the same tensor.
            let payload=metadata.get_mut("value").expect("native descriptor value").take();
            let mut allocation:super::metadata::AllocationInfo=serde_json::from_value(metadata)?;
            allocation.value=payload;
            let (spec,bytes)=super::input::encode_inline(&allocation)?;
            tensors.insert(name,super::output::DenseTensor {spec,bytes});
        } else {controls.insert(name,field);}
    }
    Ok(DenseFields {fields:controls,tensors})
}
