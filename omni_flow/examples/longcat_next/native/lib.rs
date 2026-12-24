//! LongCat CFG prompt/metadata specialization. Shared generate owns every request.
pub mod replay_token;
use serde::{Deserialize,Serialize};
use serde_json::{Map,Value,json};
use std::sync::Arc;
type Result<T>=std::result::Result<T,String>;

/// Example-owned CFG inputs. Native callers construct this directly; the
/// service ABI is only needed when crossing an extension-library boundary.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version:u32,
    /// Authoritative complete native history snapshot, not only the new facet.
    pub prompt_ids:Vec<u32>,
    pub max_new_tokens:usize,
    pub page_size:usize,
    pub group:String,
    pub sampling:Map<String,Value>,
    pub extra:Map<String,Value>,
}
/// Business parameters for two ordinary generate operations. Neither branch
/// carries a resource grant: shared preparation must obtain its own authority.
#[derive(Serialize)]
pub struct CfgPlan {
    pub input_ids:Vec<u32>,
    pub hash_ids:Vec<u32>,
    pub prefill_len:usize,
    pub max_new_tokens:usize,
    pub private_pages:usize,
    pub sampling:Map<String,Value>,
    pub primary_extra:Map<String,Value>,
    pub sibling_extra:Map<String,Value>,
}
fn truth(value:Option<&Value>)->bool {
    match value {None|Some(Value::Null)=>false,Some(Value::Bool(v))=>*v,
        Some(Value::Number(v))=>v.as_f64()!=Some(0.0),Some(Value::String(v))=>!v.is_empty(),
        Some(Value::Array(v))=>!v.is_empty(),Some(Value::Object(v))=>!v.is_empty()}
}
impl Request {
    pub fn plan(self)->Result<Option<CfgPlan>> {
        if self.version!=1 {return Err("unsupported CFG planning protocol".into());}
        if !truth(self.extra.get("gen_image")) || self.extra.get("cfg_scale").is_none_or(Value::is_null) {
            return Ok(None);
        }
        if self.group.is_empty() || self.page_size==0 {return Err("CFG requires a group identity and page geometry".into());}
        let last=self.prompt_ids.iter().rposition(|id|*id==48).ok_or("CFG prompt lacks longcat assistant token")?;
        let input_ids=self.prompt_ids[last+1..].to_vec();
        if input_ids.is_empty(){return Err("CFG assistant suffix is empty".into());}
        let prefill_len=input_ids.len();
        let capacity=prefill_len.checked_add(self.max_new_tokens).ok_or("CFG capacity overflow")?;
        let private_pages=capacity.div_ceil(self.page_size);
        // This plan is produced before scheduler resource projection. A copied
        // authority would let the sibling write the primary's history/KV slots.
        if self.extra.contains_key("omni_flow") {
            return Err("CFG planner accepts business metadata before resource projection".into());
        }
        let mut primary_extra=self.extra;
        for field in ["group_name","group_scope","group_role","group_size"] {
            if primary_extra.contains_key(field){return Err("CFG group metadata already assigned".into());}
        }
        primary_extra.insert("group_name".into(),self.group.clone().into());
        primary_extra.insert("group_scope".into(),self.group.into());
        primary_extra.insert("group_size".into(),2.into());
        primary_extra.insert("group_role".into(),"cond".into());
        let mut sibling_extra=primary_extra.clone();
        sibling_extra.insert("group_role".into(),"uncond".into());
        let hash_ids=input_ids.iter().map(|id|id&0x7fff_ffff).collect();
        Ok(Some(CfgPlan {input_ids,hash_ids,prefill_len,max_new_tokens:self.max_new_tokens,
            private_pages,sampling:self.sampling,primary_extra,sibling_extra}))
    }
}
type Fields=Map<String,Value>;
use omni_flow_data_flow_v2::sdk::metadata::MetaInfo;
struct OutputState {
    request:Value,
    metadata:String,
    image:bool,
    audio:bool,
    prefix_token_ids:Vec<i64>,
    output_tokens:Vec<i64>,
    parts:Vec<MetaInfo>,
    control_parts:Vec<MetaInfo>,
    finished:bool,
}
#[derive(Default)]
struct Outputs {states:std::collections::BTreeMap<String,OutputState>,cancelled:std::collections::BTreeSet<String>}
#[derive(Clone)]
struct OutputService {resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,state:Arc<std::sync::Mutex<Outputs>>}
fn extra_input(input:&Value)->Result<Fields> {
    let groups=match input["kind"].as_str() {
        Some("mapping")=>vec![&input["value"]],
        Some("grouped")=>input["value"]["groups"].as_array().ok_or("invalid grouped input")?
            .iter().chain(std::iter::once(&input["value"]["extras"])).collect(),
        _=>return Err("invalid native business input".into()),
    };
    let mut result=Fields::new();
    for group in groups {if let Some(value)=group.get("input_extra_infos") {
        if result.insert("input_extra_infos".into(),value.clone()).is_some(){return Err("duplicate model controls".into());}
    }}
    Ok(result)
}
fn output_state(request:Value,mut extra:Value)->Result<OutputState> {
    while let Some(values)=extra.as_array().filter(|v|v.len()==1){extra=values[0].clone();}
    if let Some(text)=extra.as_str(){extra=if text.is_empty(){json!({})}else{serde_json::from_str(text).map_err(|e|e.to_string())?};}
    if request["gc_id"].as_str().is_none() || request["session_id"].as_str().is_none(){return Err("missing output request identity".into());}
    let image=truth(extra.get("gen_image"));let audio=truth(extra.get("gen_audio"));
    let integer=|name:&str,default:i64,zero_default:bool|->Result<i64>{
        let Some(value)=extra.get(name) else{return Ok(default)};
        if zero_default && !truth(Some(value)){return Ok(default);}
        value.as_i64().or_else(||value.as_str().and_then(|v|v.trim().parse().ok()))
            .or_else(||value.as_bool().map(i64::from))
            .or_else(||value.as_number().filter(|n|n.is_f64()).and_then(|n|n.as_f64())
                .map(f64::trunc).filter(|v|v.is_finite() && *v>=i64::MIN as f64 && *v < -(i64::MIN as f64)).map(|v|v as i64))
            .ok_or_else(||format!("invalid {name}"))
    };
    let float=|name:&str,default:f64|->Result<f64>{
        let Some(value)=extra.get(name) else{return Ok(default)};
        value.as_f64().or_else(||value.as_str().and_then(|v|v.trim().parse().ok()))
            .or_else(||value.as_bool().map(|v|if v {1.0}else{0.0}))
            .filter(|v|v.is_finite()).ok_or_else(||format!("invalid {name}"))
    };
    let metadata=json!({"gen_image":image,"gen_audio":audio,
        "token_w":integer("token_w",18,true)?,"token_h":integer("token_h",18,true)?,
        "refiner_seed":integer("refiner_seed",42,false)?,"refiner_steps":integer("refiner_steps",28,false)?,
        "refiner_text_guidance_scale":float("refiner_text_guidance_scale",1.5)?,
        "refiner_image_guidance_scale":float("refiner_image_guidance_scale",1.5)?,
        "refiner_cfg_range":extra.get("refiner_cfg_range").cloned().unwrap_or(json!([0.,1.]))}).to_string();
    let prefix_token_ids=extra.get("_longcat_replay_prefix_ids").and_then(Value::as_array)
        .map(|items|items.iter().map(|v|v.as_i64().ok_or_else(||"invalid _longcat_replay_prefix_ids".to_owned())).collect::<Result<Vec<_>>>())
        .transpose()?.unwrap_or_default();
    Ok(OutputState {request,metadata,image,audio,prefix_token_ids,output_tokens:Vec::new(),parts:Vec::new(),control_parts:Vec::new(),finished:false})
}
fn collect_tensor_parts(fields:&Fields,field_name:&str)->Result<Vec<MetaInfo>> {
    let Some(value)=fields.get(field_name) else{return Ok(Vec::new())};
    let items=value.as_array().ok_or_else(||format!("{field_name} must contain graph tensor descriptors"))?;
    let mut parts=Vec::with_capacity(items.len());
    for item in items {
        if item["__omni_transport_adapter_v1__"]!="omni.tensor-meta/v1" {
            return Err(format!("{field_name} requires native tensor metadata"));
        }
        let meta:MetaInfo=serde_json::from_value(item["value"].clone()).map_err(|e|e.to_string())?;
        if meta.schema.as_deref().is_some_and(|schema|schema!="data_flow_v2.tensor.v1") {
            return Err(format!("unsupported {field_name} schema"));
        }
        if meta.allocation.is_tensor {parts.push(meta);}
        else if meta.allocation.source.is_some() || !meta.allocation.value.is_null() {
            return Err(format!("{field_name} must be a tensor"));
        }
    }
    use omni_flow_data_flow_v2::sdk::input::{Replica,select_replicas};
    let replicas=parts.iter().map(|meta|{let a=&meta.allocation;
        Replica {device:&a.device,group:a.replica_group.as_deref(),index:a.replica_index}
    }).collect::<Vec<_>>();
    let selected=select_replicas(&replicas,"cpu");
    Ok(selected.into_iter().map(|index|parts[index].clone()).collect())
}
fn collect_inline_tokens(fields:&Fields)->Result<Vec<i64>> {
    let Some(value)=fields.get("output_tokens") else{return Ok(Vec::new())};
    let raw=if let Some(items)=value.as_array().filter(|items|items.first().is_some_and(|item|item.get("__omni_transport_adapter_v1__").is_some())) {
        if items.len()!=1 {return Err("output_tokens requires one occurrence".into());}
        &items[0]["value"]["value"]
    } else if value.get("__omni_transport_adapter_v1__").is_some() {
        &value["value"]["value"]
    } else {
        value
    };
    if raw.is_null() {return Ok(Vec::new());}
    let items=raw.as_array().ok_or("output_tokens must be an integer array")?;
    let mut out=Vec::with_capacity(items.len());
    for item in items {
        out.push(item.as_i64().ok_or("output_tokens entries must be integers")?);
    }
    Ok(out)
}
fn parse_i64_matrix(value:&Value,name:&str)->Result<Vec<Vec<i64>>> {
    if value.is_null() {return Ok(Vec::new());}
    let rows=value.as_array().ok_or_else(||format!("{name} must be a 2D array"))?;
    let mut out=Vec::with_capacity(rows.len());
    for row in rows {
        let cols=row.as_array().ok_or_else(||format!("{name} row must be an array"))?;
        let mut parsed=Vec::with_capacity(cols.len());
        for cell in cols {
            parsed.push(cell.as_i64().ok_or_else(||format!("{name} entry must be an integer"))?);
        }
        out.push(parsed);
    }
    Ok(out)
}
fn extract_matrix_from_materialized(value:&Value,name:&str)->Result<Vec<Vec<i64>>> {
    let Some(items)=value.as_array() else {return parse_i64_matrix(value,name)};
    if items.is_empty() {return Ok(Vec::new());}
    if items[0].is_array() && items[0].as_array().is_some_and(|r|r.first().is_none_or(Value::is_i64)) {
        return parse_i64_matrix(value,name);
    }
    let mut combined=Vec::new();
    for part in items {
        combined.extend(parse_i64_matrix(part,name)?);
    }
    Ok(combined)
}
impl OutputState {
    fn accumulate(&mut self, fields:&Fields)->Result<()> {
        let multi=collect_tensor_parts(fields,"multi_tokens")?;
        let controls=collect_tensor_parts(fields,"embedding_controls")?;
        let tokens=if self.image || self.audio {collect_inline_tokens(fields)?} else {Vec::new()};
        self.parts.extend(multi);
        self.control_parts.extend(controls);
        self.output_tokens.extend(tokens);
        Ok(())
    }
}
impl omni_native_runtime::service_abi::Service for OutputService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
        let service=self.clone();Box::pin(async move {
            let result=async {
                let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                if request.version!=1{return Err("unsupported output protocol".into());}
                match request.call {
                    BusinessCall::Prepare {activation,context,input}=>{
                        if service.state.lock().unwrap().cancelled.contains(&activation){return Err("output activation cancelled".into());}
                        let controls=service.resources.materialize(extra_input(&input)?).await.map_err(|e|e.to_string())?;
                        let output=output_state(context["request"].clone(),controls["input_extra_infos"].clone())?;
                        let mut state=service.state.lock().unwrap();
                        if state.cancelled.contains(&activation){return Err("output activation cancelled".into());}
                        if state.states.contains_key(&activation){return Err("duplicate output activation".into());}
                        state.states.insert(activation,output);Ok(BusinessReply::Input(input))
                    },
                    BusinessCall::Output {activation,mut fields}=>{
                        // The terminal frame can contain the final tensor slice.
                        // Preserve its original descriptor before handling finish.
                        let final_frame=fields.contains_key("finish");
                        let snapshot={
                            let mut state=service.state.lock().unwrap();
                            if state.cancelled.contains(&activation){return Err("output activation cancelled".into());}
                            let output=state.states.get_mut(&activation).ok_or("unknown output activation")?;
                            if output.finished{return Err("output after terminal frame".into());}
                            output.accumulate(&fields)?;
                            if final_frame {
                                output.finished=true;
                                Some((
                                    output.request.clone(),
                                    output.metadata.clone(),
                                    output.image,
                                    output.audio,
                                    std::mem::take(&mut output.prefix_token_ids),
                                    std::mem::take(&mut output.output_tokens),
                                    std::mem::take(&mut output.parts),
                                    std::mem::take(&mut output.control_parts),
                                ))
                            }else{None}
                        };
                        if let Some((request,metadata,image,audio,prefix_token_ids,output_tokens,parts,control_parts))=snapshot {
                            use omni_flow_data_flow_v2::sdk::{output::ConcatenateRows,graph_output};
                            let mut destinations=std::collections::BTreeMap::new();let mut plain=Fields::new();
                            for (name,enabled) in [("image_tokens",image),("audio_tokens",audio)] {
                                if enabled && !parts.is_empty(){destinations.insert(name.into(),parts.clone());}
                                else{plain.insert(name.into(),Value::Null);}
                            }
                            let mut replay_token=Value::Null;
                            if (image || audio) && !output_tokens.is_empty() && !parts.is_empty() {
                                let wrap_slice=|meta:&MetaInfo| {
                                    let mut alloc=(*meta.allocation).clone();
                                    // Replicas were already chosen per-frame by collect_tensor_parts;
                                    // clear replica_group so materialize keeps every chronological slice.
                                    alloc.replica_group=None;
                                    alloc.replica_index=None;
                                    json!({
                                        "__omni_transport_adapter_v1__":"omni.allocation-info/v1",
                                        "value":alloc,
                                    })
                                };
                                let mut mat_fields=Fields::new();
                                mat_fields.insert("multi_tokens".into(),Value::Array(parts.iter().map(wrap_slice).collect()));
                                if !control_parts.is_empty() {
                                    mat_fields.insert("embedding_controls".into(),Value::Array(control_parts.iter().map(wrap_slice).collect()));
                                }
                                let scoped=service.resources.for_request(
                                    request["gc_id"].as_str().unwrap(),
                                    request["session_id"].as_str(),
                                );
                                let materialized=scoped.materialize(mat_fields).await.map_err(|e|e.to_string())?;
                                let codebook_rows=extract_matrix_from_materialized(&materialized["multi_tokens"],"multi_tokens")?;
                                let control_rows=if let Some(ctrl)=materialized.get("embedding_controls") {
                                    extract_matrix_from_materialized(ctrl,"embedding_controls")?
                                } else {
                                    Vec::new()
                                };
                                let usable=output_tokens.len().min(codebook_rows.len());
                                let usable=if control_rows.is_empty() {usable} else {usable.min(control_rows.len())};
                                if usable>0 {
                                    let segment=replay_token::ReplaySegment {
                                        version:replay_token::REPLAY_TOKEN_VERSION,
                                        modality:if image {"image".into()} else {"audio".into()},
                                        prefix_token_ids,
                                        token_ids:output_tokens[..usable].to_vec(),
                                        codebook_rows:codebook_rows[..usable].to_vec(),
                                        control_rows:if control_rows.is_empty() {Vec::new()} else {control_rows[..usable].to_vec()},
                                    };
                                    replay_token=Value::String(segment.encode()?);
                                }
                            }
                            if !destinations.is_empty(){fields.extend(service.resources.concatenate_rows(ConcatenateRows {shapes:Default::default(),
                                version:1,operation:"concatenate_rows".into(),request:request["gc_id"].as_str().unwrap().into(),
                                session:Some(request["session_id"].as_str().unwrap().into()),fields:destinations,
                                dtypes:Default::default(),row_selection:Default::default(),
                            }).await.map_err(|e|e.to_string())?);}
                            plain.insert("mm_infos".into(),metadata.into());
                            plain.insert("replay_token".into(),replay_token);
                            fields.extend(graph_output::fields(plain).map_err(|e|e.to_string())?);
                        }
                        fields.remove("embedding_controls");
                        Ok(BusinessReply::Frames(vec![fields]))
                    },
                    BusinessCall::Cancel {activation}=>{service.state.lock().unwrap().cancelled.insert(activation);Ok(BusinessReply::Complete)},
                    BusinessCall::Finish {activation,..}=>{let mut state=service.state.lock().unwrap();state.states.remove(&activation);state.cancelled.remove(&activation);Ok(BusinessReply::Complete)},
                    BusinessCall::Release {context}=>{service.state.lock().unwrap().states.retain(|_,state|state.request!=context["request"]);Ok(BusinessReply::Complete)},
                }
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}

struct CfgService;
impl omni_native_runtime::service_abi::Service for CfgService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        Box::pin(async move {
            let result=match omni_native_runtime::task::submit_cpu(move|| {
                serde_json::from_slice::<Request>(&bytes).map_err(|e|e.to_string())?.plan()
            }) {
                Ok(done)=>done.await.unwrap_or_else(||Err("CFG planner completion lost".into())),
                Err(error)=>Err(error.to_string()),
            };
            serde_json::to_vec(&match result {
                Ok(plan)=>json!({"version":1,"plan":plan}),Err(error)=>json!({"version":1,"error":error}),
            }).unwrap()
        })
    }
}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_longcat_next_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    fn cfg_service(py:Python<'_>)->PyResult<Bound<'_,pyo3::types::PyCapsule>> {
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(CfgService));
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    #[pyfunction]
    fn output_service<'py>(py:Python<'py>,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let resources=omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into());
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(OutputService {resources,state:Default::default()}));
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    module.add_function(wrap_pyfunction!(output_service,module)?)?;
    module.add_function(wrap_pyfunction!(cfg_service,module)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminal_tensor_parts_select_replicas_without_copying_storage() {
        let mut state=output_state(json!({"gc_id":"g","session_id":"s"}),json!({"gen_image":true})).unwrap();
        let tensor=|group:&str,index:i64,value:i64|json!({
            "__omni_transport_adapter_v1__":"omni.tensor-meta/v1","value":{
                "shape":[1,2],"dtype":"torch.int64","device":format!("cuda:{index}"),
                "value":[[value,value+1]],"is_tensor":true,"replica_group":group,"replica_index":index}});
        let first=tensor("part1",0,10);let second=tensor("part2",0,20);
        state.accumulate(json!({"multi_tokens":[tensor("part1",1,10),first.clone()]}).as_object().unwrap()).unwrap();
        // The terminal frame's tensor is a real final part, not only a marker.
        state.accumulate(json!({"finish":true,"multi_tokens":[second.clone(),tensor("part2",1,20)]}).as_object().unwrap()).unwrap();
        assert_eq!(state.parts.len(),2);
        assert_eq!(state.parts[0].allocation.value,first["value"]["value"]);
        assert_eq!(state.parts[1].allocation.value,second["value"]["value"]);
        assert_eq!(state.parts[0].allocation.replica_index,Some(0));
        let destination=state.parts.clone();
        assert!(Arc::ptr_eq(&destination[0].allocation,&state.parts[0].allocation));
        assert!(Arc::ptr_eq(&destination[1].allocation,&state.parts[1].allocation));
    }
    #[test]
    fn malformed_output_cannot_partially_append_a_frame() {
        let mut state=output_state(json!({"gc_id":"g","session_id":"s"}),json!({})).unwrap();
        let tensor=omni_flow_data_flow_v2::sdk::graph_output::value(json!([1,2])).unwrap();
        for bad in [json!({}),json!({"value":{"is_tensor":true}}),
            omni_flow_data_flow_v2::sdk::graph_output::value(json!("not a tensor")).unwrap()] {
            assert!(state.accumulate(json!({"multi_tokens":[tensor.clone(),bad]}).as_object().unwrap()).is_err());
            assert!(state.parts.is_empty());
        }
        state.accumulate(json!({"multi_tokens":[omni_flow_data_flow_v2::sdk::graph_output::value(Value::Null).unwrap()]}).as_object().unwrap()).unwrap();
        assert!(state.parts.is_empty());
    }
    #[test]
    fn output_metadata_preserves_python_numeric_controls() {
        let state=output_state(json!({"gc_id":"g","session_id":"s"}),json!({
            "gen_image":1,"gen_audio":false,"token_w":0,"token_h":" 24 ",
            "refiner_seed":-3.9,"refiner_steps":true,"refiner_text_guidance_scale":" 2.5 ",
            "refiner_image_guidance_scale":false})).unwrap();
        let meta:Value=serde_json::from_str(&state.metadata).unwrap();
        assert_eq!(meta["token_w"],18);assert_eq!(meta["token_h"],24);
        assert_eq!(meta["refiner_seed"],-3);assert_eq!(meta["refiner_steps"],1);
        assert_eq!(meta["refiner_text_guidance_scale"],2.5);assert_eq!(meta["refiner_image_guidance_scale"],0.0);
        assert!(state.image);assert!(!state.audio);
        assert!(output_state(json!({"gc_id":"g","session_id":"s"}),json!({"refiner_seed":null})).is_err());
        assert!(output_state(json!({"gc_id":"g","session_id":"s"}),json!({"refiner_seed":18446744073709551615u64})).is_err());
    }
    #[test]
    fn cfg_suffix_uses_last_assistant_and_never_copies_authority() {
        let base=json!({"version":1,"prompt_ids":[48,5,6,48,9,10],"max_new_tokens":17,
            "page_size":16,"group":"primary","sampling":{"temperature":0.0},"extra":{"gen_image":true,"cfg_scale":2.0}});
        let plan=serde_json::from_value::<Request>(base.clone()).unwrap().plan().unwrap().unwrap();
        assert_eq!(plan.input_ids,vec![9,10]);assert_eq!(plan.hash_ids,vec![9,10]);assert_eq!(plan.private_pages,2);
        assert_eq!(plan.primary_extra["group_scope"],plan.sibling_extra["group_scope"]);
        assert_eq!(plan.primary_extra["group_role"],"cond");assert_eq!(plan.sibling_extra["group_role"],"uncond");
        let mut invalid=base;invalid["extra"]["omni_flow"]=json!({"resources":{}});
        assert!(serde_json::from_value::<Request>(invalid).unwrap().plan().is_err());
    }
}
