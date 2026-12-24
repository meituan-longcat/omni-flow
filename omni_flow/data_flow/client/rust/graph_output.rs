//! Native business-value projection into the existing graph tensor-meta ABI.
//! This only describes values. Physical sources must come from an original MM
//! completed-output exporter and retain its ownership until graph settlement.
use crate::{DataFlowError, Result};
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

fn native_shape(value:&Value,dtype:crate::weight_share::Dtype)->Result<Vec<usize>> {
    use crate::weight_share::Dtype;
        if let Value::Array(items)=value {
            let sub=items.first().map(|v|native_shape(v,dtype)).transpose()?.unwrap_or_default();
            for item in items {if native_shape(item,dtype)?!=sub{return Err(DataFlowError::Invalid("ragged native tensor output".into()));}}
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

/// Trusted native policy declarations preserve tensor dtype/shape without
/// assigning physical ownership to caller-supplied JSON objects.
pub fn typed_fields(fields:Map<String,Value>,types:&[(&str,crate::weight_share::Dtype)])->Result<Map<String,Value>> {
    fields.into_iter().map(|(name,v)| {
        let wrapped=if let Some((_,dtype))=types.iter().find(|(key,_)|*key==name) {
            if !v.is_array(){return Err(DataFlowError::Invalid("native tensor output must be an array".into()));}
            let mut wrapped=tensor(native_shape(&v,*dtype)?,*dtype,Value::Null);
            wrapped["value"]["value"]=v;wrapped
        }else{value(v)?};
        Ok((name,Value::Array(vec![wrapped])))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn value_reference(value: Value) -> Result<Value> {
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
        Ok(json!({TAG:"omni.tensor-meta/v1","value":{
            "shape":shape,"dtype":dtype,"device":"cpu","value":value,
            "source":null,"is_tensor":numeric,"replica_group":null,"replica_index":null}}))
    }

    #[test]
    fn inline_projection_preserves_owned_json_and_full_adapter_semantics() {
        let cases=vec![json!(null),json!(true),json!(-17),json!("你好"),json!([]),
            json!([true,false]),json!([1,2,3]),json!([true,7]),json!([u64::MAX]),
            json!([1.5,2.0]),json!([[1,2],[3]]),json!({"x":[1,2,3]}),
            json!({TAG:"unknown","value":{"source":"untrusted"}})];
        for input in cases {assert_eq!(value(input.clone()).unwrap(),value_reference(input).unwrap());}
        assert!(value(json!([-1,u64::MAX])).is_err());
        let input=json!([1,2,3]);let ptr=input.as_array().unwrap().as_ptr();
        let wrapped=value(input).unwrap();assert_eq!(wrapped["value"]["value"].as_array().unwrap().as_ptr(),ptr);
        let input=json!({"nested":[1,2,3]});let ptr=input["nested"].as_array().unwrap().as_ptr();
        let wrapped=value(input).unwrap();assert_eq!(wrapped["value"]["value"]["nested"].as_array().unwrap().as_ptr(),ptr);
    }
    #[test]
    #[ignore="production inline descriptor ownership AB; no IO or whole TTFT claim"]
    fn inline_projection_local_cost() {
        use std::{hint::black_box,time::Instant};
        for rows in [128usize,65536] {for round in 0..8 {for mode in [round%2,1-round%2] {
            let inputs=(0..8).map(|_|Value::Array((0..rows).map(|i|Value::from(i as u64)).collect())).collect::<Vec<_>>();
            let began=Instant::now();
            for input in inputs {let out=if mode==0 {value_reference(input)}else{value(input)}.unwrap();black_box(&out);}
            println!("inline_projection rows={rows} round={round} mode={mode} mean_ms={:.6}",began.elapsed().as_secs_f64()*1000./8.);
        }}}
    }
    #[test]
    fn declared_tensors_preserve_nested_shapes_and_reject_invalid_elements() {
        use crate::weight_share::Dtype;
        let fields=json!({"ids":[1,2],"action":[[0.25,0.5],[0.75,1.0]],"mask":[true,false]}).as_object().unwrap().clone();
        let out=typed_fields(fields,&[("ids",Dtype::I32),("action",Dtype::F32),("mask",Dtype::Bool)]).unwrap();
        assert_eq!(out["action"][0]["value"]["shape"],json!([2,2]));
        assert_eq!(out["ids"][0]["value"]["dtype"],"torch.int32");
        assert!(out["action"][0]["value"]["source"].is_null());
        for (v,dtype) in [(json!([[1],[1,2]]),Dtype::I32),(json!([2147483648i64]),Dtype::I32),(json!([1]),Dtype::Bool),(json!([{"source":"fake"}]),Dtype::F32)] {
            assert!(typed_fields(json!({"x":v}).as_object().unwrap().clone(),&[("x",dtype)]).is_err());
        }
    }
    #[test]
    fn semantic_vectors_are_single_graph_items_and_controls_stay_scalar() {
        let output=fields(json!({"output_tokens":[7,8],"finish":true,"step":9,
            "empty":[],"text":"你🙂","custom":{"probability":0.5}}).as_object().unwrap().clone()).unwrap();
        assert_eq!(output["output_tokens"].as_array().unwrap().len(),1);
        let tokens=&output["output_tokens"][0]["value"];
        assert_eq!(tokens["shape"],json!([2]));assert_eq!(tokens["dtype"],"torch.int64");
        assert_eq!(output["finish"][0]["value"]["is_tensor"],false);
        assert_eq!(output["step"][0]["value"]["value"],9);
        assert_eq!(output["empty"][0]["value"]["dtype"],"torch.bool");
        assert_eq!(output["text"][0]["value"]["dtype"],"str");
    }
    #[test]
    fn unsigned_id_and_mixed_signed_ranges_are_not_truncated() {
        assert_eq!(value(json!([u64::MAX])).unwrap()["value"]["dtype"],"torch.uint64");
        assert!(value(json!([-1,u64::MAX])).is_err());
        assert_eq!(value(json!([true,7])).unwrap()["value"]["dtype"],"torch.int64");
    }
    #[test]
    fn model_objects_cannot_claim_a_physical_tensor_source() {
        let fake=json!({TAG:"omni.tensor-meta/v1","value":{"source":{"name":"fake"}}});
        let wrapped=value(fake.clone()).unwrap();
        assert!(wrapped["value"]["source"].is_null());
        assert_eq!(wrapped["value"]["value"],fake);
    }
}

/// CPU preparation for graph outputs. Numeric tensor bytes leave the graph
/// envelope; only original MM source descriptors will be emitted by publish.
#[derive(Clone)]
pub struct DenseFields {
    fields:Map<String,Value>,
    pub tensors:std::collections::BTreeMap<String,super::output::DenseTensor>,
}
pub fn dense_fields(fields:Map<String,Value>,types:&[(&str,crate::weight_share::Dtype)])->Result<DenseFields> {
    dense_fields_from_typed(typed_fields(fields,types)?)
}
fn dense_fields_from_typed(fields:Map<String,Value>)->Result<DenseFields> {
    let mut controls=Map::new();let mut tensors=std::collections::BTreeMap::new();
    for (name,mut field) in fields {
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

#[cfg(test)]
#[path="graph_output/dense_tests.rs"]
mod dense_tests;
impl DenseFields {
    pub async fn publish(mut self,output:Option<&super::output::OutputBridge>,request:String,session:Option<String>)->Result<Map<String,Value>> {
        if !self.tensors.is_empty() {
            let output=output.ok_or_else(||DataFlowError::Invalid("native tensor outputs require the original MM output service".into()))?;
            self.fields.extend(output.publish_dense(request,session,self.tensors).await?);
        }
        Ok(self.fields)
    }
}

/// Versioned grouped publication composes the existing graph-output values;
/// it grants no new resource authority and preserves original dispatch IDs.
pub const OUTPUT_PROTOCOL:&[u8]=b"omni.graph-output/v1";
pub const GROUP_OUTPUT_PROTOCOL:&[u8]=b"omni.graph-output-groups/v1";
#[derive(serde::Serialize,serde::Deserialize)]
#[serde(tag="status",rename_all="snake_case")]
pub enum GroupOutputReply {
    Ok {groups:Map<String,Value>},
    Error {message:String},
}
/// A resolved batch result is an opaque native DTO, not another publication
/// or resource owner. The graph's existing grants retain its physical sources.
pub struct CompletedOutput(pub Map<String,Value>);
impl omni_native_runtime::service_abi::Service for CompletedOutput {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self,request:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let reply=if request==OUTPUT_PROTOCOL {json!({"status":"ok","fields":self.0})}
            else{json!({"status":"error","message":"unsupported resolved graph output protocol"})};
        Box::pin(async move {serde_json::to_vec(&reply).expect("resolved graph output DTO")})
    }
}

/// An ordinary JSON value cannot invoke any transport adapter. Read-only
/// consumers may retain it unchanged; metadata-bearing inputs use owned IO.
pub fn is_plain_value(value:&Value)->bool {match value {
    Value::Object(fields)=>!fields.contains_key(TAG) && fields.values().all(is_plain_value),
    Value::Array(items)=>items.iter().all(is_plain_value),_=>true,
}}
impl DenseFields {
    /// Typed integer columns use the same value-adapter dtype inference and
    /// first-column validation order as with_borrowed_tensor. Uncommon explicit
    /// dtype declarations retain the original encoder and its exact errors.
    pub fn with_u32_tensor(fields:Map<String,Value>,name:&str,ids:Vec<u32>,
        types:&[(&str,crate::weight_share::Dtype)])->Result<Self> {
        use crate::weight_share::Dtype;
        let declared=types.iter().find(|(field,_)|*field==name).map(|(_,dtype)|*dtype);
        if declared.is_some_and(|dtype|!matches!(dtype,Dtype::I32|Dtype::I64)) {
            return Self::with_borrowed_tensor(fields,name,&json!(ids),types);
        }
        let dtype=declared.unwrap_or(if ids.is_empty(){Dtype::Bool}else{Dtype::I64});
        if dtype==Dtype::I32 && ids.iter().any(|id|*id>i32::MAX as u32) {
            return Err(DataFlowError::Invalid("value cannot be represented by declared native tensor dtype".into()));
        }
        if fields.contains_key(name) {
            return Err(DataFlowError::Invalid("borrowed tensor conflicts with output field".into()));
        }
        let controls=typed_fields(fields,types)?;
        let spec=crate::tmp_param::TensorSpec::contiguous(dtype,vec![ids.len()]);
        let bytes=match dtype {
            Dtype::I32=>ids.iter().flat_map(|id|(*id as i32).to_le_bytes()).collect(),
            Dtype::I64=>ids.iter().flat_map(|id|i64::from(*id).to_le_bytes()).collect(),
            Dtype::Bool=>Vec::new(),
            _=>unreachable!("validated typed integer projection"),
        };
        let mut projected=dense_fields_from_typed(controls)?;
        projected.tensors.insert(name.into(),super::output::DenseTensor {spec,bytes});Ok(projected)
    }

    /// Compose a borrowed numeric value with ordinary controls, preserving the
    /// existing declaration/inference rules and the exact production encoder.
    /// The borrowed column is the FIRST original field (as in project_controls).
    /// Keep typed_fields' whole-map validation before any byte encoding.
    pub fn with_borrowed_tensor(fields:Map<String,Value>,name:&str,value:&Value,
        types:&[(&str,crate::weight_share::Dtype)])->Result<Self> {
        use crate::weight_share::Dtype;
        let rows=value.as_array().ok_or_else(||DataFlowError::Invalid("native tensor output must be an array".into()))?;
        let declared=types.iter().find(|(field,_)|*field==name).map(|(_,dtype)|*dtype);
        let (dtype,shape)=if let Some(dtype)=declared {(dtype,native_shape(value,dtype)?)} else {
            let dtype=if rows.iter().all(Value::is_boolean) {Dtype::Bool}
                else if rows.iter().any(|v|v.as_number().is_some_and(|n|n.is_f64())) {Dtype::F32}
                else if rows.iter().all(|v|v.is_boolean() || v.as_i64().is_some()) {Dtype::I64}
                else if rows.iter().all(|v|v.is_boolean() || v.as_u64().is_some()) {Dtype::U64}
                else {return Err(DataFlowError::Invalid("integer vector exceeds a lossless 64-bit tensor range".into()));};
            (dtype,vec![rows.len()])
        };
        if fields.contains_key(name) {
            return Err(DataFlowError::Invalid("borrowed tensor conflicts with output field".into()));
        }
        // Original full_text_ids is first: validate its typed shape, validate
        // every following control, then encode in that same field order.
        let controls=typed_fields(fields,types)?;
        let spec=crate::tmp_param::TensorSpec::contiguous(dtype,shape);
        let (spec,bytes)=super::input::encode_inline_value(&spec,value,super::input::E4m3fnOverflow::NonFinite)?;
        let mut projected=dense_fields_from_typed(controls)?;
        projected.tensors.insert(name.into(),super::output::DenseTensor {spec,bytes});Ok(projected)
    }
}

#[cfg(test)]
mod borrowed_tensor_tests {
    use super::*;
    #[test]
    fn exact_production_encoder_and_dtype_match_owned_64k_output() {
        use crate::weight_share::Dtype;
        let ids=Value::Array((0..65536u64).map(|i|Value::from(i%32768)).collect());
        for declared in [None,Some(Dtype::I32),Some(Dtype::I64)] {
            let fields=Map::from_iter([("full_text_ids".into(),ids.clone())]);
            let types=declared.map(|dtype|vec![("full_text_ids",dtype)]).unwrap_or_default();
            let original=dense_fields(fields,&types).unwrap();
            let candidate=DenseFields::with_borrowed_tensor(Map::new(),"full_text_ids",&ids,&types).unwrap();
            assert_eq!(original.tensors["full_text_ids"].spec,candidate.tensors["full_text_ids"].spec);
            assert_eq!(original.tensors["full_text_ids"].bytes,candidate.tensors["full_text_ids"].bytes);
            assert_eq!(candidate.tensors["full_text_ids"].spec.dtype,declared.unwrap_or(Dtype::I64));
        }
    }
}

#[cfg(test)]
mod borrowed_tensor_error_order_tests {
    use super::*;
    use crate::weight_share::Dtype;
    #[test]
    fn combined_failures_match_owned_first_column_two_phase_order() {
        let cases=[
            // Both declared shapes invalid: first column wins during typing.
            (json!([2147483648i64]),json!("bad control"),Some(Dtype::I32),Dtype::I32),
            // Large F32 value plus later typing failure: validate all fields first.
            (json!([1e300]),json!("bad control"),Some(Dtype::F32),Dtype::I32),
            // Large F32 values also preserve the original non-finite conversion contract.
            (json!([1e300]),json!([1e300]),Some(Dtype::F32),Dtype::F32),
            // Inferred first-column typing failure precedes later shape failure.
            (json!([-1,u64::MAX]),json!("bad control"),None,Dtype::I32),
            // Valid first column; the later control's validation remains active.
            (json!([1,2]),json!("bad control"),None,Dtype::I32),
        ];
        for (ids,bad,declared,control_type) in cases {
            let mut controls=Map::new();controls.insert("control".into(),bad);
            let mut whole=Map::new();whole.insert("full_text_ids".into(),ids.clone());whole.extend(controls.clone());
            let mut types=vec![("control",control_type)];
            if let Some(dtype)=declared {types.push(("full_text_ids",dtype));}
            let original=dense_fields(whole,&types);
            let candidate=DenseFields::with_borrowed_tensor(controls,"full_text_ids",&ids,&types);
            match (original,candidate) {
                (Err(a),Err(b))=>assert_eq!(a.to_string(),b.to_string()),
                (Ok(a),Ok(b))=>{
                    assert_eq!(a.fields,b.fields);
                    assert_eq!(a.tensors.len(),b.tensors.len());
                    for (name,tensor) in a.tensors {
                        assert_eq!(tensor.spec,b.tensors[&name].spec);
                        assert_eq!(tensor.bytes,b.tensors[&name].bytes);
                    }
                },
                _=>panic!("owned/borrowed error-order mismatch"),
            }
        }
    }
}

#[cfg(test)]
mod typed_integer_column_tests {
    use super::*;
    #[test]
    #[ignore = "manual local projection benchmark; run without compilation or serving load"]
    fn typed_integer_projection_cost() {
        fn cpu()->u128 {let mut t=libc::timespec {tv_sec:0,tv_nsec:0};
            assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t)},0);
            t.tv_sec as u128*1_000_000_000+t.tv_nsec as u128}
        for rows in [1usize,4096,65536] {
            let template=(0..rows).map(|n|((n*17)%65536) as u32).collect::<Vec<_>>();
            for round in 0..6 {
                for typed in if round%2==0 {[false,true]}else{[true,false]} {
                    let mut wall=0u128;let mut used=0u128;
                    for _ in 0..64 {
                        let ids=template.clone();let begin=std::time::Instant::now();let start=cpu();
                        let projected=if typed {DenseFields::with_u32_tensor(Map::new(),"ids",ids,&[]).unwrap()}
                            else {dense_fields(Map::from_iter([("ids".into(),json!(ids))]),&[]).unwrap()};
                        std::hint::black_box(&projected.tensors["ids"].bytes);
                        drop(projected);used+=cpu()-start;wall+=begin.elapsed().as_nanos();
                    }
                    eprintln!("TOKEN_PROJECTION rows={rows} round={round} typed={typed} iterations=64 wall_us={:.3} cpu_us={:.3}",wall as f64/64000.,used as f64/64000.);
                }
            }
        }
    }
    #[test]
    fn typed_ids_match_existing_projection_including_empty_dtype_and_error_order() {
        use crate::weight_share::Dtype;
        for ids in [vec![],vec![0u32,1,17],vec![i32::MAX as u32,u32::MAX]] {
            for declared in [None,Some(Dtype::I32),Some(Dtype::I64),Some(Dtype::F32),Some(Dtype::U32),Some(Dtype::Bool)] {
                for invalid_control in [false,true] {
                    let mut controls=Map::new();controls.insert("control".into(),if invalid_control {json!("bad")}else{json!([4])});
                    let mut whole=Map::new();whole.insert("ids".into(),json!(ids));whole.extend(controls.clone());
                    let mut types=vec![("control",Dtype::I32)];if let Some(dtype)=declared {types.push(("ids",dtype));}
                    match (dense_fields(whole,&types),DenseFields::with_u32_tensor(controls,"ids",ids.clone(),&types)) {
                        (Ok(a),Ok(b))=>{
                            assert_eq!(a.fields,b.fields);assert_eq!(a.tensors.len(),b.tensors.len());
                            for (name,tensor) in a.tensors {assert_eq!(tensor.spec,b.tensors[&name].spec);assert_eq!(tensor.bytes,b.tensors[&name].bytes);}
                        },
                        (Err(a),Err(b))=>assert_eq!(a.to_string(),b.to_string()),
                        _=>panic!("typed integer projection mismatch"),
                    }
                }
            }
        }
    }
}
