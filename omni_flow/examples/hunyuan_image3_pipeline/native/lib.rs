//! Hunyuan joint-image assembly and compact attention metadata. Graph dispatch,
//! history publication and cancellation remain owned by shared native generate.
use std::{collections::{BTreeMap,BTreeSet},sync::{Arc,Mutex}};
use serde_json::{json,Map,Value};
use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
use omni_flow_data_flow_v2::{sdk::{graph_output,metadata::MetaInfo,output::{OutputBridge,ConcatenateRows}},weight_share::Dtype};
use omni_native_runtime::service_abi::{Service,ServiceFuture};
type Result<T> = std::result::Result<T,String>;
const TAG: &str = omni_native_runtime::limits::TRANSPORT_ADAPTER_TAG;
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {image_token:u32,separator:u32,dtype:Dtype,triggers:BTreeMap<u32,String>,reuse_prefix:bool}
#[derive(Clone)]
struct Hooks {config:Config,resources:OutputBridge,active:Arc<Mutex<BTreeMap<String,bool>>>,cancelled:Arc<Mutex<BTreeSet<String>>>}
fn count(v:&Value)->Result<usize>{v.as_u64().and_then(|n|usize::try_from(n).ok()).ok_or("invalid nonnegative index".into())}
fn scalar(mut v:&Value)->&Value{while let Some(a)=v.as_array().filter(|a|a.len()==1){v=&a[0];}v}
fn object(v:&Value)->Result<Map<String,Value>>{let v=scalar(v);match v{Value::Null=>Ok(Map::new()),Value::Object(m)=>Ok(m.clone()),Value::String(s)=>serde_json::from_str(s).map_err(|e|e.to_string()),_=>Err("expected JSON object".into())}}
fn items(v:&Value)->Vec<Value>{match v{Value::Null=>vec![],Value::Array(a)=>a.clone(),v=>vec![v.clone()]}}
fn flat(v:&Value,out:&mut Vec<Value>){if let Some(a)=v.as_array(){for v in a{flat(v,out);}}else{out.push(v.clone());}}
fn metadata(v:&Value)->Result<MetaInfo>{let v=scalar(v);if !matches!(v[TAG].as_str(),Some("omni.allocation-info/v1"|"omni.tensor-meta/v1")){return Err("embedding requires an original tensor descriptor".into());}serde_json::from_value(v["value"].clone()).map_err(|e|e.to_string())}
fn allocation_fields(fields:&mut Map<String,Value>){for v in fields.values_mut(){for item in v.as_array_mut().into_iter().flatten(){if item[TAG]=="omni.tensor-meta/v1"{item[TAG]="omni.allocation-info/v1".into();}}}}
fn encoded(fields:Map<String,Value>)->Result<Map<String,Value>>{let mut out=graph_output::fields(fields).map_err(|e|e.to_string())?;allocation_fields(&mut out);Ok(out)}
impl Hooks {
    async fn prepare(&self,activation:&str,context:&Value,input:Value)->Result<BusinessReply>{
        if self.cancelled.lock().unwrap().contains(activation){return Err("activation cancelled".into());}
        let (groups,extras)=match input["kind"].as_str(){
            Some("mapping")=>(vec![input["value"].clone()],Map::new()),
            Some("grouped")=>(input["value"]["groups"].as_array().ok_or("missing input groups")?.clone(),input["value"]["extras"].as_object().ok_or("missing input extras")?.clone()),
            _=>return Err("invalid input envelope".into())};
        let mut plain=vec![];let mut paired:BTreeMap<usize,Map<String,Value>>=BTreeMap::new();
        for group in groups{
            let mut raw=group.as_object().ok_or("invalid input group")?.clone();
            if !raw.contains_key("joint_layout"){plain.push(Value::Object(raw));continue;}
            let mut tensors=Map::new();for name in ["image_emb","vae_emb"]{if let Some(v)=raw.remove(name){tensors.insert(name.into(),v);}}
            let mut raw=self.resources.materialize_grouped(raw).await.map_err(|e|e.to_string())?;raw.extend(tensors);
            let layouts=items(&raw["joint_layout"]);let offsets=items(&raw["modality_offset"]);
            if layouts.is_empty()||offsets.len()!=layouts.len(){return Err("joint branch layout/offset count mismatch".into());}
            for (i,offset) in offsets.iter().enumerate(){
                let offset=count(scalar(offset))?;let record=paired.entry(offset).or_default();
                for (name,value) in &raw{
                    let values=items(value);if values.is_empty(){continue;}
                    let value=if layouts.len()==1 && name.ends_with("_spatial_shapes"){value.clone()}else if values.len()==1{values[0].clone()}else if values.len()==layouts.len(){values[i].clone()}else{return Err(format!("joint companion count differs: {name}"));};
                    if let Some(previous)=record.get(name){if previous!=&value{return Err(format!("joint branch fields disagree: {name}"));}}else{record.insert(name.clone(),value);}
                }
            }
        }
        let request=context["request"]["gc_id"].as_str().ok_or("missing request")?.to_owned();
        let session=context["request"]["session_id"].as_str().ok_or("missing session")?.to_owned();
        for (offset,record) in paired{
            for name in ["joint_layout","vae_emb","image_emb","vae_spatial_shapes","vit_spatial_shapes","hash_id","modality_source_length","pad_token_id"] {
                if !record.contains_key(name){return Err(format!("incomplete joint encoder pair: {name}"));}
            }
            let mut layout=object(&record["joint_layout"])?;
            let vae=metadata(&record["vae_emb"])?;let vit=metadata(&record["image_emb"])?;
            let a=&vae.allocation;let b=&vit.allocation;
            if !a.is_tensor||!b.is_tensor||a.shape.len()<2||a.shape.len()!=b.shape.len()||a.shape[1..]!=b.shape[1..]{return Err("joint embedding hidden shapes differ".into());}
            for name in ["vae","vit"]{
                let mut shape=vec![];flat(&record[&format!("{name}_spatial_shapes")],&mut shape);
                if shape.len()<2 {return Err(format!("missing or unmaterialized {name}_spatial_shapes"));}
                let grid_h=count(&shape[0])?;let grid_w=count(&shape[1])?;
                if grid_h==0||grid_w==0 {return Err(format!("invalid {name}_spatial_shapes: {grid_h}x{grid_w}"));}
                layout.insert(format!("{name}_token_h"),json!(grid_h));
                layout.insert(format!("{name}_token_w"),json!(grid_w));
            }
            for name in ["vae_token_h","vae_token_w","vit_token_h","vit_token_w"] {
                if !layout.contains_key(name){return Err(format!("missing joint geometry: {name}"));}
            }
            let (nv,ni)=(a.shape[0],b.shape[0]);
            let shape=|name:&str|->Result<[usize;2]>{Ok([count(&layout[&format!("{name}_token_h")])?,count(&layout[&format!("{name}_token_w")])?])};
            let vs=shape("vae")?;let is=shape("vit")?;
            if vs[0].checked_mul(vs[1])!=Some(nv)||is[0].checked_mul(is[1]).is_none_or(|n|n>ni){return Err("joint embedding/layout mismatch".into());}
            let total=nv.checked_add(ni).and_then(|n|n.checked_add(1)).ok_or("joint length overflow")?;
            let hash=scalar(&record["hash_id"]).as_u64().ok_or("invalid joint content hash")?;
            let digest=md5::compute(format!("hyi3-joint-image-v3:{hash}:{nv}:{}:{ni}:{}x{}:{}x{}",self.config.separator,vs[0],vs[1],is[0],is[1]));
            let digest=u64::from_be_bytes(digest.0[..8].try_into().unwrap())&0x7fffffff;
            let mut ids=vec![self.config.image_token;total];ids[nv]=self.config.separator;
            let hashes=ids.iter().enumerate().map(|(i,id)|if *id==self.config.image_token{((digest^(i as u64).wrapping_mul(2654435761))&0x7fffffff) as u32}else{*id}).collect::<Vec<_>>();
            let selection=(0..nv).map(Some).chain(std::iter::once(None)).chain((nv..nv+ni).map(Some)).collect();
            let mut out=self.resources.concatenate_rows(ConcatenateRows {version:1,operation:"concatenate_rows".into(),request:request.clone(),session:Some(session.clone()),
                fields:BTreeMap::from([("image_emb".into(),vec![vae,vit])]),dtypes:BTreeMap::from([("image_emb".into(),self.config.dtype)]),
                row_selection:BTreeMap::from([("image_emb".into(),selection)]),shapes:Default::default()}).await.map_err(|e|e.to_string())?;
            allocation_fields(&mut out);
            let mut values=json!({"modality_offset":offset,"modality_source_length":count(scalar(&record["modality_source_length"]))?,
                "pad_token_id":ids,"hash_id":hashes,"_hyi3_joint_layout":json!({"source_offset":offset,"vae_len":nv,"sep_len":1,"vit_len":ni,"vae_shape":vs,"vit_shape":is}).to_string()}).as_object().unwrap().clone();
            let mut controls=graph_output::typed_fields(std::mem::take(&mut values),&[("pad_token_id",Dtype::I32),("hash_id",Dtype::I32)]).map_err(|e|e.to_string())?;
            allocation_fields(&mut controls);out.extend(controls);plain.push(Value::Object(out));
        }
        // New Entry already owns ratio/CoT rebuilding between the two graph calls.
        // Only the AR image path terminates on ratio IDs; understand keeps decoding.
        let mut extras=extras;let mut sampling=None;let mut info=None;
        for group in plain.iter_mut() {if let Some(m)=group.as_object_mut(){
            if let Some(v)=m.remove("sampling_params"){if sampling.replace(v).is_some(){return Err("duplicate sampling controls".into());}}
            if let Some(v)=m.remove("input_extra_infos"){if info.replace(v).is_some(){return Err("duplicate request metadata".into());}}
        }}
        if let Some(v)=extras.remove("sampling_params"){if sampling.replace(v).is_some(){return Err("duplicate sampling controls".into());}}
        if let Some(v)=extras.remove("input_extra_infos"){if info.replace(v).is_some(){return Err("duplicate request metadata".into());}}
        let values=self.resources.materialize(Map::from_iter([("sampling".into(),sampling.unwrap_or(Value::Null)),("info".into(),info.unwrap_or(Value::Null))])).await.map_err(|e|e.to_string())?;
        let info=object(&values["info"])?;let mut sampling=object(&values["sampling"])?;
        let mode=info.get("mode").and_then(Value::as_str).unwrap_or("gen_text");let bot=info.get("bot_task").and_then(Value::as_str).unwrap_or("");
        let triggers=mode!="gen_text"||!matches!(bot,""|"auto");
        if triggers{
            let mut stop=match sampling.remove("stop_token_ids"){None|Some(Value::Null)=>vec![],Some(v)=>serde_json::from_value::<Vec<u32>>(v).map_err(|e|e.to_string())?};
            for token in self.config.triggers.keys(){if !stop.contains(token){stop.push(*token);}}
            sampling.insert("stop_token_ids".into(),json!(stop));
        }
        extras.extend(encoded(Map::from_iter([("sampling_params".into(),json!(sampling)),("input_extra_infos".into(),json!(info))]))?);
        if self.cancelled.lock().unwrap().contains(activation){return Err("activation cancelled".into());}
        if self.active.lock().unwrap().insert(activation.into(),triggers).is_some(){return Err("duplicate activation".into());}
        Ok(BusinessReply::Input(json!({"kind":"grouped","value":{"groups":plain,"extras":extras}})))
    }
    fn prompt(&self,request:Value)->Result<Value>{
        if request["version"]!=1{return Err("invalid prompt protocol".into());}
        let prefix=count(&request["history_rows"])?;let ids=request["input_ids"].as_array().ok_or("missing prompt IDs")?;
        let mut blocks=request["history_metadata"]["hunyuan_image3"]["blocks"].as_array().cloned().unwrap_or_default().into_iter()
            .filter(|b|b["end"].as_u64().is_some_and(|n|n<=prefix as u64)).collect::<Vec<_>>();
        let mut layouts=vec![];flat(&request["controls"]["_hyi3_joint_layout"],&mut layouts);layouts.retain(|v|!v.is_null());
        let mut layouts=layouts.iter().map(object).collect::<Result<Vec<_>>>()?;
        for layout in &layouts {count(layout.get("source_offset").ok_or("missing joint source offset")?)?;}
        layouts.sort_by_key(|v|v["source_offset"].as_u64());
        let contexts=if request["assembled"]==false{&request["input_context"]["joined_ranges"]}else{&request["controls"]["modality_ranges"]};
        let ranges=if ids.is_empty(){vec![]}else{match contexts.as_array(){Some(v) if v.len()==1=>serde_json::from_value::<Vec<[usize;2]>>(v[0].clone()).map_err(|e|e.to_string())?,Some(v) if v.is_empty()=>vec![],_=>return Err("ambiguous joint ranges".into())}};
        if layouts.len()!=ranges.len(){return Err("joint layout/range count mismatch".into());}
        for (layout,[start,end]) in layouts.into_iter().zip(ranges){
            for name in ["vae_len","sep_len","vit_len","vae_shape","vit_shape"] {
                if !layout.contains_key(name){return Err(format!("missing joint metadata: {name}"));}
            }
            let vae=count(&layout["vae_len"])?;let sep=count(&layout["sep_len"])?;let vit=count(&layout["vit_len"])?;
            if start>=end||end>ids.len()||vae.checked_add(sep).and_then(|n|n.checked_add(vit))!=Some(end-start){return Err("invalid joint range length".into());}
            let start=prefix.checked_add(start).ok_or("history overflow")?;let ve=start.checked_add(vae).ok_or("history overflow")?;let se=ve.checked_add(sep).ok_or("history overflow")?;let end=se.checked_add(vit).ok_or("history overflow")?;
            blocks.push(json!({"start":start,"end":end,"attention":"joint_full","positions":[
                {"start":start,"end":ve,"kind":"grid","shape":layout["vae_shape"]},
                {"start":ve,"end":se,"kind":"linear"},{"start":se,"end":end,"kind":"grid","shape":layout["vit_shape"]}]}));
        }
        let atomic=blocks.iter().filter(|b|b["attention"]=="joint_full").map(|b|json!([b["start"],b["end"]])).collect::<Vec<_>>();
        let groups=blocks.iter().filter(|b|b["attention"]=="joint_full").map(|b|json!({"start":b["start"],"end":b["end"],"cache_variant":"hunyuan_image3/joint_full/v1"})).collect::<Vec<_>>();
        let mut reply=json!({"version":1,"fields":{},"metadata":{"prefill_atomic_ranges":atomic},"history_metadata":{"hunyuan_image3":{"version":1,"blocks":blocks},"atomic_groups":groups}});
        if !self.config.reuse_prefix{reply["prefix_limit"]=json!(0);}Ok(reply)
    }
}
struct Prompt(Hooks);
impl Service for Prompt{fn call(&self,bytes:Vec<u8>)->ServiceFuture{let service=self.0.clone();Box::pin(async move{
    let result=omni_native_runtime::task::submit_cpu(move||service.prompt(serde_json::from_slice(&bytes).map_err(|e|e.to_string())?));
    let reply=match result{Ok(done)=>done.await.unwrap_or_else(||Err("prompt worker stopped".into())),Err(e)=>Err(e.into())};
    serde_json::to_vec(&reply.unwrap_or_else(|error|json!({"version":1,"error":error}))).unwrap()
})}}
impl Service for Hooks{fn call(&self,bytes:Vec<u8>)->ServiceFuture{let service=self.clone();Box::pin(async move{
    let reply=async{let req:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;if req.version!=1{return Err("invalid business protocol".into());}
        match req.call{
            BusinessCall::Prepare{activation,context,input}=>service.prepare(&activation,&context,input).await,
            BusinessCall::Output{activation,mut fields}=>{
                let enabled=service.active.lock().unwrap().get(&activation).copied().unwrap_or(false);
                if enabled {if let Some(tokens)=fields.get("output_tokens"){
                    let values=service.resources.materialize(Map::from_iter([("tokens".into(),tokens.clone())])).await.map_err(|e|e.to_string())?;
                    let mut tokens=vec![];flat(&values["tokens"],&mut tokens);
                    for token in tokens {if let Some(field)=token.as_u64().and_then(|v|u32::try_from(v).ok()).and_then(|v|service.config.triggers.get(&v)){
                        fields.insert(field.clone(),json!([graph_output::value(token).map_err(|e|e.to_string())?]));break;
                    }}
                }}
                Ok(BusinessReply::Frames(vec![fields]))
            },
            BusinessCall::Cancel{activation}=>{service.cancelled.lock().unwrap().insert(activation);Ok(BusinessReply::Complete)},
            BusinessCall::Finish{activation,..}=>{service.active.lock().unwrap().remove(&activation);service.cancelled.lock().unwrap().remove(&activation);Ok(BusinessReply::Complete)},
            BusinessCall::Release{..}=>Ok(BusinessReply::Complete),
        }}.await.unwrap_or_else(BusinessReply::Error);
    serde_json::to_vec(&BusinessResponse{version:1,reply}).unwrap()
})}}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_hunyuan_generate_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()>{
    use pyo3::prelude::*;
    #[pyfunction]
    fn services<'py>(py:Python<'py>,config:&str,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<(Bound<'py,pyo3::types::PyCapsule>,Bound<'py,pyo3::types::PyCapsule>)>{
        let config=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let hooks=Hooks{config,resources:OutputBridge::new(omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into()),active:Default::default(),cancelled:Default::default()};
        let capsule=|service:Arc<dyn Service>|pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(service),Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service));
        Ok((capsule(Arc::new(Prompt(hooks.clone())))?,capsule(Arc::new(hooks))?))
    }
    module.add_function(wrap_pyfunction!(services,module)?)
}
