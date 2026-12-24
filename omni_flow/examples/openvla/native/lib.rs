//! OFT prompt semantics. Compute Flow owns assembly, copies and resource fences.
use serde_json::{json, Value};
use std::sync::Arc;
type Result<T> = std::result::Result<T,String>;
fn flatten<'a>(value:&'a Value,out:&mut Vec<&'a Value>) {
    if let Some(items)=value.as_array(){for item in items{flatten(item,out);}}else{out.push(value);}
}
fn values<'a>(request:&'a Value,name:&str)->Result<Vec<&'a Value>> {
    let source=request["controls"].get(name).ok_or_else(||format!("missing {name}"))?;
    let mut out=Vec::new();flatten(source,&mut out);Ok(out)
}
fn count(value:&Value)->Result<usize> {
    value.as_u64().and_then(|n|usize::try_from(n).ok()).ok_or_else(||"invalid nonnegative index".into())
}
fn mask(value:&Value)->Result<bool> {
    value.as_bool().or_else(||value.as_i64().map(|n|n!=0)).ok_or_else(||"invalid action mask".into())
}
fn apply(request:Value)->Result<Value> {
    if request["version"]!=1 {return Err("unsupported OFT prompt protocol".into());}
    let ids=request["input_ids"].as_array().ok_or("missing prompt IDs")?;
    let rows=ids.len();
    if rows==0 || request["history_rows"]!=0 {return Err("OFT requires a nonempty cold prompt".into());}
    let assembled=request["assembled"].as_bool().ok_or("missing assembly mode")?;
    let mut fields=serde_json::Map::new();
    let zero_mask=if assembled {
        let mut values=Vec::new();flatten(&request["input_context"]["openvla_zero_token_mask"],&mut values);
        values.into_iter().map(mask).collect::<Result<Vec<_>>>()?
    }else{
        let source=values(&request,"action_token_mask")?.into_iter().map(mask).collect::<Result<Vec<_>>>()?;
        let offsets=values(&request,"modality_offset")?.into_iter().map(count).collect::<Result<Vec<_>>>()?;
        let lengths=values(&request,"modality_source_length")?.into_iter().map(count).collect::<Result<Vec<_>>>()?;
        let contexts=request["input_context"]["joined_ranges"].as_array().ok_or("missing joined layout")?;
        if contexts.len()!=1{return Err("ambiguous joined layout".into());}
        let ranges:Vec<[usize;2]>=serde_json::from_value(contexts[0].clone()).map_err(|e|e.to_string())?;
        if ranges.len()!=2 || offsets.len()!=2 || lengths.len()!=2 {return Err("OFT requires exactly two images".into());}
        let mut order=[0,1];order.sort_by_key(|&i|offsets[i]);
        let mut expanded=Vec::new();let mut cursor=0usize;
        for (&i,[start,end]) in order.iter().zip(&ranges) {
            let offset=offsets[i];let next=offset.checked_add(lengths[i]).ok_or("source range overflow")?;
            if offset<cursor || next>source.len() || start>end || *end>rows {
                return Err("invalid source/image mask layout".into());
            }
            expanded.extend_from_slice(&source[cursor..offset]);
            if expanded.len()!=*start{return Err("image start differs from expanded mask".into());}
            expanded.resize(*end,false);cursor=next;
        }
        expanded.extend_from_slice(&source[cursor..]);
        let index=ranges[1][1];if index>=rows{return Err("proprio row exceeds prompt".into());}
        let proprio=values(&request,"normalized_proprio")?;
        if proprio.len()!=8 {return Err("OFT proprio must have eight values".into());}
        let mut proprio_rows=vec![[0f32;8];rows];
        for (target,value) in proprio_rows[index].iter_mut().zip(proprio) {
            *target=value.as_f64().ok_or("invalid proprio value")? as f32;
            if !target.is_finite(){return Err("nonfinite proprio value".into());}
        }
        let mut proprio_mask=vec![false;rows];proprio_mask[index]=true;
        fields.insert("openvla_proprio_rows".into(),json!(proprio_rows));
        fields.insert("openvla_proprio_mask".into(),json!(proprio_mask));
        fields.insert("openvla_oft_attention_block_ids".into(),json!(vec![0i64;rows]));
        fields.insert("openvla_zero_token_mask".into(),json!(expanded));
        expanded
    };
    if zero_mask.len()!=rows {return Err("action mask length differs from prompt".into());}
    let start=zero_mask.iter().position(|v|*v).and_then(|i|i.checked_sub(1))
        .ok_or("OFT prompt lacks a valid action feature start")?;
    if start.checked_add(56).is_none_or(|end|end>rows){return Err("OFT feature window exceeds prompt".into());}
    // No external KV content namespace: preserve the previous history-free
    // contract in which all final hashes equal the final model token IDs.
    let hashes=if assembled {serde_json::Map::new()}else{
        ids.iter().enumerate().map(|(i,id)|{
            let id=id.as_u64().filter(|v|*v<=u32::MAX as u64).ok_or("invalid model token ID")?;
            Ok((i.to_string(),json!(id)))
        }).collect::<Result<serde_json::Map<_,_>>>()?
    };
    Ok(json!({"version":1,"fields":fields,"hash_patches":hashes,"prefix_limit":0,
        "metadata":{"oft_action_start":start,"oft_prompt_len":rows}}))
}
struct PromptService {state:Arc<std::sync::Mutex<Outputs>>}
impl omni_native_runtime::service_abi::Service for PromptService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let state=self.state.clone();
        Box::pin(async move {
            let result=match omni_native_runtime::task::submit_cpu(move||{
                let request:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                let identity=request["request"].clone();
                let result=apply(request)?;
                let geometry=[count(&result["metadata"]["oft_action_start"])?,count(&result["metadata"]["oft_prompt_len"])?];
                let mut states=state.lock().unwrap();
                let mut matched=states.states.values_mut().filter(|output|
                    output.request["gc_id"]==identity["request"] && output.request["session_id"]==identity["session"]);
                let output=matched.next().ok_or("OFT prompt has no prepared output activation")?;
                if output.geometry.is_some(){return Err("duplicate OFT prompt preparation".into());}
                output.geometry=Some(geometry);
                if matched.next().is_some(){return Err("ambiguous OFT prompt activation".into());}
                Ok(result)
            }) {
                Ok(done)=>done.await.unwrap_or_else(||Err("OFT prompt worker stopped".into())),
                Err(error)=>Err(error.to_string()),
            };
            serde_json::to_vec(&result.unwrap_or_else(|error|json!({"version":1,"error":error}))).unwrap()
        })
    }
}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_openvla_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    fn services<'py>(py:Python<'py>,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<(Bound<'py,pyo3::types::PyCapsule>,Bound<'py,pyo3::types::PyCapsule>)> {
        let resources=omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into());
        let state=Arc::new(std::sync::Mutex::new(Outputs::default()));
        let prompt=omni_native_runtime::service_abi::ExportedService::new(Arc::new(PromptService {state:state.clone()}));
        let output=omni_native_runtime::service_abi::ExportedService::new(Arc::new(OutputService {resources,state}));
        let prompt=pyo3::types::PyCapsule::new_with_destructor(py,prompt,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))?;
        let output=pyo3::types::PyCapsule::new_with_destructor(py,output,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))?;
        Ok((prompt,output))
    }
    module.add_function(wrap_pyfunction!(services,module)?)
}

struct OutputState {request:Value,parts:Vec<omni_flow_data_flow_v2::sdk::metadata::MetaInfo>,geometry:Option<[usize;2]>,finished:bool}
#[derive(Default)]
struct Outputs {states:std::collections::BTreeMap<String,OutputState>,cancelled:std::collections::BTreeSet<String>}
#[derive(Clone)]
struct OutputService {resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,state:Arc<std::sync::Mutex<Outputs>>}
impl omni_native_runtime::service_abi::Service for OutputService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
        let service=self.clone();Box::pin(async move {
            let result=async {
                let call:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                if call.version!=1{return Err("unsupported OFT output protocol".into());}
                match call.call {
                    BusinessCall::Prepare {activation,context,input}=>{
                        let request=context["request"].clone();
                        if request["gc_id"].as_str().is_none() || request["session_id"].as_str().is_none(){return Err("missing OFT request identity".into());}
                        let mut state=service.state.lock().unwrap();
                        if state.cancelled.contains(&activation){return Err("OFT activation cancelled".into());}
                        if state.states.contains_key(&activation){return Err("duplicate OFT activation".into());}
                        state.states.insert(activation,OutputState {request,parts:Vec::new(),geometry:None,finished:false});
                        Ok(BusinessReply::Input(input))
                    },
                    BusinessCall::Output {activation,mut fields}=>{
                        let complete=match fields.get("finish") {
                            None=>false,
                            Some(value)=>value.as_array().filter(|items|items.len()==1)
                                .and_then(|items|items[0]["value"]["value"].as_bool())
                                .ok_or("invalid OFT finish flag")?,
                        };
                        let snapshot={
                            let mut state=service.state.lock().unwrap();
                            if state.cancelled.contains(&activation){return Err("OFT activation cancelled".into());}
                            let output=state.states.get_mut(&activation).ok_or("unknown OFT activation")?;
                            if output.finished{return Err("OFT output after completion".into());}
                            if let Some(parts)=fields.remove("hidden_states") {
                                for part in parts.as_array().ok_or("invalid hidden-state descriptors")? {
                                    let part:omni_flow_data_flow_v2::sdk::metadata::MetaInfo=serde_json::from_value(part["value"].clone()).map_err(|e|e.to_string())?;
                                    if !part.allocation.is_tensor || part.allocation.shape.len()!=2 || part.allocation.shape[1]!=4096 {
                                        return Err("OFT hidden states require [rows,4096]".into());
                                    }
                                    output.parts.push(part);
                                }
                            }
                            if complete {output.finished=true;Some((output.request.clone(),std::mem::take(&mut output.parts),output.geometry.ok_or("OFT geometry absent")?))}else{None}
                        };
                        let Some((request,parts,[start,prompt]))=snapshot else{return Ok(BusinessReply::Frames(vec![]));};
                        let available=parts.iter().try_fold(0usize,|n,part|n.checked_add(part.allocation.shape[0])).ok_or("hidden row overflow")?;
                        let end=start.checked_add(56).ok_or("feature range overflow")?;
                        if available<prompt || end>prompt{return Err("OFT hidden states do not cover the feature window".into());}
                        use std::collections::BTreeMap;
                        use omni_flow_data_flow_v2::{sdk::{output::ConcatenateRows,graph_output},weight_share::Dtype};
                        fields.extend(service.resources.concatenate_rows(ConcatenateRows {
                            version:1,operation:"concatenate_rows".into(),request:request["gc_id"].as_str().unwrap().into(),
                            session:Some(request["session_id"].as_str().unwrap().into()),
                            fields:BTreeMap::from([("hidden_states".into(),parts)]),
                            dtypes:BTreeMap::from([("hidden_states".into(),Dtype::Bf16)]),
                            row_selection:BTreeMap::from([("hidden_states".into(),(start..end).map(Some).collect())]),
                            shapes:BTreeMap::from([("hidden_states".into(),vec![1,56,4096])]),
                        }).await.map_err(|e|e.to_string())?);
                        fields.extend(graph_output::fields(serde_json::Map::from_iter([("generation_metadata".into(),
                            json!({"generator":"sglang-openvla-oft-l1","llm_forwards":1}).to_string().into())])).map_err(|e|e.to_string())?);
                        Ok(BusinessReply::Frames(vec![fields]))
                    },
                    BusinessCall::Cancel {activation}=>{service.state.lock().unwrap().cancelled.insert(activation);Ok(BusinessReply::Complete)},
                    BusinessCall::Finish {activation,cancelled}=>{
                        let mut state=service.state.lock().unwrap();let output=state.states.remove(&activation);state.cancelled.remove(&activation);
                        if !cancelled && output.is_some_and(|output|!output.finished){return Err("OFT generation ended without features".into());}
                        Ok(BusinessReply::Complete)
                    },
                    BusinessCall::Release {context}=>{service.state.lock().unwrap().states.retain(|_,output|output.request!=context["request"]);Ok(BusinessReply::Complete)},
                }
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn migrated_oft_mask_and_proprio_preserve_action_window() {
        let mask=(0..64).map(|i|(4..60).contains(&i)).collect::<Vec<_>>();
        let request=json!({"version":1,"assembled":false,"history_rows":0,
            "input_ids":(0..64).collect::<Vec<_>>(),
            "controls":{"action_token_mask":mask,"normalized_proprio":(0..8).collect::<Vec<_>>(),
                "modality_offset":[1,2],"modality_source_length":[1,1]},
            "input_context":{"joined_ranges":[[[1,2],[2,3]]]}});
        let reply=apply(request).unwrap();
        assert_eq!(reply["fields"]["openvla_zero_token_mask"],json!(mask));
        assert_eq!(reply["fields"]["openvla_proprio_mask"].as_array().unwrap()
            .iter().enumerate().filter(|(_,v)|**v==true).map(|(i,_)|i).collect::<Vec<_>>(),vec![3]);
        assert_eq!(reply["fields"]["openvla_proprio_rows"][3],json!((0..8).map(|i|i as f32).collect::<Vec<_>>()));
        assert_eq!(reply["metadata"],json!({"oft_action_start":3,"oft_prompt_len":64}));
        assert_eq!(reply["hash_patches"]["63"],63);
        assert_eq!(reply["prefix_limit"],0);
    }
    #[test]
    fn assembled_oft_reuses_mask_without_reconstructing_caller_fields() {
        let mask=(0..64).map(|i|(4..60).contains(&i)).collect::<Vec<_>>();
        let reply=apply(json!({"version":1,"assembled":true,"history_rows":0,
            "input_ids":(0..64).collect::<Vec<_>>(),
            "input_context":{"openvla_zero_token_mask":[mask]}})).unwrap();
        assert_eq!(reply["fields"],json!({}));
        assert_eq!(reply["metadata"]["oft_action_start"],3);
        assert!(apply(json!({"version":1,"assembled":true,"history_rows":1,"input_ids":[1]})).is_err());
    }
}
