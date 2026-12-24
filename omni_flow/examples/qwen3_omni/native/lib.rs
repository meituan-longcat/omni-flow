//! Model position semantics only. Generate, history IO, publication and cancel
//! remain in Compute Flow. The service exchanges bounded control values through
//! native_runtime's retained C ABI; no Python call occurs during a request.
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::BTreeMap,sync::Arc};
type Result<T> = std::result::Result<T,String>;

fn default_true()->bool {true}

#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub spatial_merge_size:usize,
    pub image_token_id:u32,
    pub video_token_id:u32,
    pub vision_start_token_id:u32,
    pub audio_token_id:u32,
    pub audio_start_token_id:u32,
    pub position_id_per_seconds:u32,
    pub positions_field:String,
    pub decode_base_field:String,
    #[serde(default)] pub user_header:Vec<u32>,
    #[serde(default)] pub talker_prefix:bool,
    #[serde(default)] pub required_forward_token_ids:Vec<u32>,
    #[serde(default="default_true")] pub emit_chat_boundaries:bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    version:u32,input_ids:Vec<u32>,controls:BTreeMap<String,Value>,
    history_rows:usize,history:BTreeMap<String,Value>,
    #[serde(default)] history_tail_rows:Option<usize>,
    assembled:bool,field_tails:BTreeMap<String,Value>,
    #[serde(default)] history_metadata:BTreeMap<String,Value>,
    #[serde(default)] input_context:BTreeMap<String,Value>,
    #[serde(default)] request:Value,
}
fn numbers(value:&Value,out:&mut Vec<f64>)->Result<()> {
    match value {
        Value::Array(items)=>for item in items {numbers(item,out)?;},
        value=>out.push(value.as_f64().filter(|n|n.is_finite()).ok_or("invalid numeric model control")?),
    }
    Ok(())
}
fn control(request:&Request,name:&str)->Result<Vec<f64>> {
    let mut out=Vec::new();if let Some(value)=request.controls.get(name){numbers(value,&mut out)?;}Ok(out)
}
fn integer(value:f64)->Result<usize> {
    if value<0. || value.fract()!=0. || value>=usize::MAX as f64 {return Err("invalid model geometry integer".into());}
    Ok(value as usize)
}
fn grid(values:&[f64],index:usize)->Result<[usize;3]> {
    let start=index.checked_mul(3).ok_or("grid index overflow")?;
    let row=values.get(start..start+3).ok_or("missing vision grid")?;
    Ok([integer(row[0])?,integer(row[1])?,integer(row[2])?])
}
// Keep integer chunks integer until the first vision chunk. SGLang's routine
// promotes later chunks to float32, then casts the complete tensor to int64.
struct Chunk {rows:Vec<[f64;3]>,float:bool}
impl Chunk {
    fn next(&self)->Result<(f64,bool)> {
        let max=self.rows.iter().flatten().copied().reduce(f64::max).ok_or("empty modality position chunk")?;
        Ok((if self.float{((max as f32)+1.) as f64}else{max+1.},self.float))
    }
}
fn linear(count:usize,base:f64,float:bool)->Chunk {
    Chunk {rows:(0..count).map(|i| {
        let n=if float{((i as f32)+(base as f32)) as f64}else{i as f64+base};[n;3]
    }).collect(),float}
}
fn vision(config:&Config,grid:[usize;3],seconds:Option<f64>,base:f64,limit:usize)->Result<Chunk> {
    let [t,h,w]=grid;let merge=config.spatial_merge_size;
    if t==0 || h==0 || w==0 || h%merge!=0 || w%merge!=0 {return Err("invalid vision grid/merge geometry".into());}
    let h=h/merge;let w=w/merge;
    let count=t.checked_mul(h).and_then(|n|n.checked_mul(w)).filter(|n|*n<=limit).ok_or("vision grid exceeds prompt")?;
    let mut rows=Vec::with_capacity(count);
    for time in 0..t {
        let temporal=match seconds {
            Some(seconds)=>(time as f32)*(seconds as f32)*(config.position_id_per_seconds as f32),
            None=>time.checked_mul(config.position_id_per_seconds as usize).ok_or("temporal position overflow")? as f32,
        };
        for y in 0..h {for x in 0..w {
            rows.push([(temporal+base as f32) as f64,((y as f32)+base as f32) as f64,((x as f32)+base as f32) as f64]);
        }}
    }
    Ok(Chunk {rows,float:true})
}
fn positions(config:&Config,request:&Request)->Result<Vec<[i64;3]>> {
    if request.version!=1 || request.input_ids.is_empty() {return Err("invalid prompt hook version or empty prompt".into());}
    let ids=&request.input_ids;
    let images=control(request,"image_grid_thw")?;let videos=control(request,"video_grid_thw")?;
    let seconds=control(request,"second_per_grid_ts")?;let audio=control(request,"audio_feature_lengths")?;
    if images.len()%3!=0 || videos.len()%3!=0 {return Err("vision grid must have three columns".into());}
    for (name,expected) in [("image_count",images.len()/3),("video_count",videos.len()/3),("audio_count",audio.len())] {
        let declared=control(request,name)?;
        if !declared.is_empty() {
            let count=declared.into_iter().try_fold(0usize,|n,value|n.checked_add(integer(value)?).ok_or_else(||"modality count overflow".to_owned()))?;
            if count!=expected {return Err(format!("{name} differs from modality control rows"));}
        }
    }
    let multimodal=!images.is_empty() || !videos.is_empty() || !audio.is_empty();
    let mut rows=Vec::with_capacity(ids.len());let mut chunks:Vec<Chunk>=Vec::new();
    if !multimodal {rows.extend((0..ids.len()).map(|i|[i as i64;3]));}
    else {
        let mut start=0;let (mut image,mut video,mut sound)=(0,0,0);
        while let Some(relative)=ids[start..].iter().position(|id|*id==config.vision_start_token_id || *id==config.audio_start_token_id) {
            let marker=start+relative;
            let (mut base,mut float)=chunks.last().map(Chunk::next).transpose()?.unwrap_or((0.,false));
            if relative>0 {
                chunks.push(linear(relative,base,float));
                base=if float {((base as f32)+(relative as f32)) as f64}else{base+relative as f64};
            }
            // The existing model adapter declares use_audio_in_video=False.
            // Reject combined markers rather than silently using audio-only positions.
            if ids[marker]==config.vision_start_token_id && ids.get(marker+1)==Some(&config.audio_start_token_id) {
                return Err("audio-in-video interleaving is not declared by this adapter".into());
            }
            chunks.push(linear(1,base,float));
            base=if float {((base as f32)+1.) as f64}else{base+1.};
            let payload=if ids[marker]==config.audio_start_token_id {
                if ids.get(marker+1)!=Some(&config.audio_token_id){return Err("audio marker has no audio payload".into());}
                let length=integer(*audio.get(sound).ok_or("missing audio feature length")?)?;
                let count=(length%100).div_ceil(8)+(length/100).checked_mul(13).ok_or("audio length overflow")?;
                if count==0 || count>ids.len()-marker {return Err("audio length exceeds prompt".into());}
                sound+=1;linear(count,base,float)
            }else {
                match ids.get(marker+1) {
                    Some(id) if *id==config.image_token_id=>{let chunk=vision(config,grid(&images,image)?,None,base,ids.len()-marker)?;image+=1;chunk},
                    Some(id) if *id==config.video_token_id=>{
                        let interval=*seconds.get(video).ok_or("missing video time interval")?;
                        if interval<0. {return Err("negative video time interval".into());}
                        let chunk=vision(config,grid(&videos,video)?,Some(interval),base,ids.len()-marker)?;video+=1;chunk
                    },
                    _=>return Err("vision marker has no image/video payload".into()),
                }
            };
            start=marker.checked_add(payload.rows.len()).and_then(|n|n.checked_add(2)).filter(|n|*n<=ids.len()).ok_or("modality span exceeds prompt")?;
            chunks.push(payload);(base,float)=chunks.last().unwrap().next()?;
            chunks.push(linear(1,base,float));
        }
        if image*3!=images.len() || video*3!=videos.len() || sound!=audio.len() || video!=seconds.len() {
            return Err("unused or missing modality control rows".into());
        }
        if start<ids.len() {
            let (base,float)=chunks.last().map(Chunk::next).transpose()?.unwrap_or((0.,false));
            chunks.push(linear(ids.len()-start,base,float));
        }
        for row in chunks.into_iter().flat_map(|chunk|chunk.rows) {
            let mut converted=[0;3];
            for (out,value) in converted.iter_mut().zip(row) {
                let value=(value as f32) as f64;
                if !value.is_finite() || value<0. || value>=i64::MAX as f64 {return Err("position outside int64 range".into());}
                *out=value as i64;
            }
            rows.push(converted);
        }
    }
    if rows.len()!=ids.len(){return Err("mRoPE rows differ from prompt length".into());}
    if request.history_rows>0 {
        let tail:Vec<[i64;3]>=serde_json::from_value(request.history.get(&config.positions_field).cloned().ok_or("history position tail absent")?).map_err(|e|e.to_string())?;
        if tail.len()!=1 {return Err("history position tail must have one row".into());}
        let generated=request.history_rows.checked_sub(request.history_tail_rows.unwrap_or(request.history_rows))
            .ok_or("retained position tail exceeds resident cursor")?;
        let offset=tail[0].iter().max().unwrap().checked_add(1)
            .and_then(|v|v.checked_add(i64::try_from(generated).ok()?)).ok_or("position offset overflow")?;
        for row in &mut rows {for value in row {*value=value.checked_add(offset).ok_or("history position overflow")?;}}
    }
    Ok(rows)
}
impl Config {
    pub fn validate(&self)->Result<()> {
        if self.spatial_merge_size==0 || self.position_id_per_seconds==0 || self.positions_field.is_empty() || self.decode_base_field.is_empty() {
            return Err("invalid model position configuration".into());
        }
        if self.talker_prefix && self.user_header.is_empty() {
            return Err("Talker prefix policy requires semantic user-header tokens".into());
        }
        Ok(())
    }
    fn apply(&self,bytes:&[u8])->Result<Value> {
        self.apply_request(serde_json::from_slice(bytes).map_err(|e|e.to_string())?,None)
    }
    fn apply_request(&self,request:Request,related:Option<Value>)->Result<Value> {
        if request.version!=1 || request.input_ids.is_empty() {return Err("invalid prompt hook version or empty prompt".into());}
        let rows=if request.assembled {
            if request.field_tails.len()!=1 {return Err("assembled positions require exactly one tail field".into());}
            let tail:Vec<[i64;3]>=serde_json::from_value(request.field_tails.get(&self.positions_field)
                .cloned().ok_or("assembled position tail absent")?).map_err(|e|e.to_string())?;
            if tail.len()!=1 {return Err("assembled position tail must have one row".into());}
            tail
        }else {
            if !request.field_tails.is_empty() {return Err("raw prompt cannot supply field tails".into());}
            positions(self,&request)?
        };
        let mut base=*rows.last().unwrap();
        for n in &mut base {*n=n.checked_add(1).ok_or("decode position overflow")?;}
        let fields=if request.assembled {json!({})}else{json!({self.positions_field.clone():rows})};
        let mut result=json!({"version":1,"fields":fields,"metadata":{self.decode_base_field.clone():base}});
        if !self.user_header.is_empty() {
            let previous=request.history_metadata.get("chat_boundaries")
                .and_then(|value|value.get("user_headers")).cloned().unwrap_or_else(||json!([]));
            let mut boundaries:Vec<[usize;2]>=serde_json::from_value(previous).map_err(|e|e.to_string())?;
            if boundaries.iter().any(|pair|pair[0]>pair[1]) {return Err("invalid history message boundary".into());}
            boundaries.retain(|pair|pair[1]<=request.history_rows);
            for (offset,window) in request.input_ids.windows(self.user_header.len()).enumerate() {
                if window==self.user_header {
                    let start=request.history_rows.checked_add(offset).ok_or("message boundary overflow")?;
                    boundaries.push([start,start.checked_add(self.user_header.len()).ok_or("message boundary overflow")?]);
                }
            }
            if self.emit_chat_boundaries {
                result["history_metadata"]=json!({"chat_boundaries":{"user_headers":boundaries}});
            }
        }
        if self.talker_prefix {
            let (history,start)=if related.is_some() {
                talker_prefix(&request,related)?
            } else if !audio_enabled(&request)? {
                (json!({}),request.history_rows)
            } else {
                let start=if self.user_header.is_empty() {
                    0
                } else {
                    request.input_ids.windows(self.user_header.len()).enumerate()
                        .filter_map(|(offset,window)|(window==self.user_header).then_some(request.history_rows+offset))
                        .last().unwrap_or(0)
                };
                (json!({}),start)
            };
            result["metadata"]["talker_history"]=history;
            result["metadata"]["talker_prompt_start_len"]=json!(start);
            if audio_enabled(&request)? {result["prefix_limit"]=json!(start);}
        }
        if let Some(offset)=request.input_ids.iter().position(|id|self.required_forward_token_ids.contains(id)) {
            let limit=request.history_rows.checked_add(offset).ok_or("forward prefix overflow")?;
            let limit=result.get("prefix_limit").and_then(Value::as_u64).map_or(limit,|old|limit.min(old as usize));
            result["prefix_limit"]=json!(limit);
        }
        Ok(result)
    }
}
fn audio_enabled(request:&Request)->Result<bool> {
    let values=request.input_context.get("input_extra_infos").and_then(Value::as_array);
    let value=match values {
        None=>Value::Null,Some(values) if values.is_empty()=>Value::Null,
        Some(values) if values.len()==1=>values[0].clone(),
        _=>return Err("input_extra_infos must have one occurrence".into()),
    };
    let value=if let Value::String(value)=value {serde_json::from_str(&value).map_err(|e|e.to_string())?}else{value};
    if !value.is_null() && !value.is_object() {return Err("input_extra_infos must be an object".into());}
    Ok(match value.get("audio_enabled") {
        None=>true,Some(Value::Null)=>false,Some(Value::Bool(value))=>*value,
        Some(Value::Number(value))=>value.as_f64()!=Some(0.),
        Some(Value::String(value))=>!value.is_empty(),Some(Value::Array(value))=>!value.is_empty(),
        Some(Value::Object(value))=>!value.is_empty(),
    })
}
fn talker_prefix(request:&Request,related:Option<Value>)->Result<(Value,usize)> {
    let mut start=request.history_rows;
    if !audio_enabled(request)? {return Ok((json!({}),start));}
    let related=related.ok_or("audio-enabled prompt requires Talker cursor")?;
    if related["version"]!=1 || related.get("error").is_some() {return Err(format!("Talker cursor failed: {related}"));}
    let total_len=related["total_len"].as_u64().and_then(|n|usize::try_from(n).ok()).ok_or("Talker cursor length absent")?;
    let prefixes=related["metadata"]["qwen3_omni_talker"].get("user_prefixes").cloned().unwrap_or_else(||json!([]));
    let retained=RetainedTalker {total_len,user_prefixes:serde_json::from_value(prefixes).map_err(|e|e.to_string())?}.clipped(Some(start));
    let last=retained.last();
    let boundaries=request.history_metadata.get("chat_boundaries").and_then(|value|value.get("user_headers"))
        .cloned().unwrap_or_else(||json!([]));
    let boundaries:Vec<[usize;2]>=serde_json::from_value(boundaries).map_err(|e|e.to_string())?;
    let end=start.checked_add(request.input_ids.len()).ok_or("prompt length overflow")?;
    for [index,boundary_end] in boundaries {
        if index>boundary_end {return Err("invalid history message boundary".into());}
        if last.thinker_end<=index && index<start && boundary_end<=end {start=index;break;}
    }
    Ok((json!({"total_len":retained.total_len,"user_prefixes":retained.user_prefixes,
        "thinker_end":last.thinker_end,"talker_end":last.talker_end,"position_end":last.position_end}),start))
}
pub struct PositionService {config:Arc<Config>,cursor:Option<Arc<omni_native_runtime::service_abi::NativeService>>}
impl PositionService {
    pub fn new(config:Config)->Result<Self> {Self::with_cursor(config,None)}
    fn with_cursor(config:Config,cursor:Option<Arc<omni_native_runtime::service_abi::NativeService>>)->Result<Self> {
        config.validate()?;
        if cursor.is_some() && !config.talker_prefix {return Err("Talker prefix policy requires talker_prefix enabled".into());}
        Ok(Self {config:Arc::new(config),cursor})
    }
}
impl omni_native_runtime::service_abi::Service for PositionService {
    fn call(&self,request:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let config=self.config.clone();let cursor=self.cursor.clone();
        Box::pin(async move {
            let prepared=async {
                let request=omni_native_runtime::task::submit_cpu(move||serde_json::from_slice::<Request>(&request)
                    .map_err(|e|e.to_string())).map_err(|e|e.to_string())?.await.ok_or("prompt decode completion lost")??;
                if request.version!=1 || request.input_ids.is_empty() {
                    return Err("invalid prompt hook version or empty prompt".into());
                }
                let related=if config.talker_prefix && cursor.is_some() && audio_enabled(&request)? {
                    let bytes=serde_json::to_vec(&json!({"version":1,"request":request.request["request"],"session":request.request["session"]})).unwrap();
                    let bytes=cursor.as_ref().unwrap().call(&bytes).await.ok_or("Talker cursor completion lost")??;
                    Some(serde_json::from_slice(&bytes).map_err(|e|e.to_string())?)
                }else{None};
                Ok::<_,String>((request,related))
            }.await;
            let result=match prepared {
                Err(error)=>Err(error),
                Ok((request,related))=>match omni_native_runtime::task::submit_business_cpu(move||config.apply_request(request,related)) {
                Ok(done)=>done.await.unwrap_or_else(||Err("position worker completion lost".into())),
                Err(error)=>Err(error.into()),
                },
            };
            serde_json::to_vec(&result.unwrap_or_else(|error|json!({"version":1,"error":error}))).unwrap()
        })
    }
}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_qwen3_omni_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    // Exported services use this cdylib's original native task host. Register
    // that host with the shared interpreter shutdown owner before exporting it.
    omni_native_runtime::bindings::future::register(module)?;
    #[pyfunction]
    #[pyo3(signature=(config_json,cursor=None))]
    fn position_service<'py>(py:Python<'py>,config_json:&str,cursor:Option<&Bound<'_,pyo3::types::PyCapsule>>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let config:Config=serde_json::from_str(config_json).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        config.validate().map_err(pyo3::exceptions::PyValueError::new_err)?;
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(PositionService::with_cursor(config,cursor.map(omni_native_runtime::bindings::service_abi::import_capsule).transpose()?).map_err(pyo3::exceptions::PyValueError::new_err)?));
        pyo3::types::PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    #[pyfunction]
    #[pyo3(signature=(chunk,streaming,resources,initial=None,continuous_stream=false,skip_text_only_hidden=false,pd_stage="unified"))]
    fn thinker_service<'py>(py:Python<'py>,chunk:usize,streaming:bool,resources:&Bound<'_,pyo3::types::PyCapsule>,initial:Option<usize>,continuous_stream:bool,skip_text_only_hidden:bool,pd_stage:&str)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let stage=ThinkerPdStage::parse(pd_stage).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let mut service=ThinkerService::new_with_stage(chunk,initial.unwrap_or(chunk),streaming,continuous_stream,skip_text_only_hidden,stage).map_err(pyo3::exceptions::PyValueError::new_err)?;
        service.resources=Some(omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into()));
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    #[pyfunction]
    fn talker_history_service<'py>(py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(TalkerHistoryService)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    #[pyfunction]
    fn talker_service<'py>(py:Python<'py>,config:&str,resources:&Bound<'_,pyo3::types::PyCapsule>,inputs:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let config:TalkerConfig=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let resources=omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into());
        let inputs=omni_flow_data_flow_v2::sdk::input::InputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(inputs)?);
        let service=TalkerService::new(config,resources,inputs).map_err(pyo3::exceptions::PyValueError::new_err)?;
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    module.add_function(wrap_pyfunction!(talker_service,module)?)?;
    module.add_function(wrap_pyfunction!(talker_history_service,module)?)?;
    module.add_function(wrap_pyfunction!(thinker_service,module)?)?;
    module.add_function(wrap_pyfunction!(position_service,module)?)
}

/// Talker user-boundary metadata uses the original history writer. No separate
/// cache or resource lifetime is created by the model adapter.
pub struct TalkerHistoryService;
impl TalkerHistoryService {
    fn apply(bytes:&[u8])->Result<Value> {
        let request:Request=serde_json::from_slice(bytes).map_err(|e|e.to_string())?;
        if request.version!=1{return Err("unsupported prompt hook protocol version".into());}
        let values=request.controls.get("talker_history_metadata").and_then(Value::as_array)
            .ok_or("Talker metadata control must be declared")?;
        let metadata=match values.as_slice() {
            []=>request.history_metadata.get("qwen3_omni_talker").cloned().unwrap_or(json!({})),
            [Value::String(text)]=>serde_json::from_str(text).map_err(|e|e.to_string())?,
            [value]=>value.clone(),
            _=>return Err("Talker metadata requires one occurrence".into()),
        };
        if !metadata.is_object(){return Err("Talker history metadata must be an object".into());}
        if let Some(prefixes)=metadata.get("user_prefixes") {
            let prefixes:Vec<UserPrefix>=serde_json::from_value(prefixes.clone()).map_err(|e|e.to_string())?;
            if prefixes.windows(2).any(|pair|pair[0].thinker_end>=pair[1].thinker_end || pair[0].talker_end>=pair[1].talker_end)
                || prefixes.iter().any(|prefix|prefix.position_end<0) {
                return Err("Talker user boundaries must be ordered".into());
            }
        }
        Ok(json!({"version":1,"fields":{},"metadata":{},"history_metadata":{"qwen3_omni_talker":metadata}}))
    }
}
impl omni_native_runtime::service_abi::Service for TalkerHistoryService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        Box::pin(async move {
            let result=match omni_native_runtime::task::submit_business_cpu(move||Self::apply(&bytes)) {
                Ok(task)=>task.await.unwrap_or_else(||Err("prompt worker stopped".into())),Err(error)=>Err(error.to_string()),
            };
            serde_json::to_vec(&result.unwrap_or_else(|error|json!({"version":1,"error":error}))).unwrap()
        })
    }
}

/// Request-local Thinker bridge state. Tensor owners remain in the invoking
/// native lifecycle; these records carry only token deltas and sequence flags.
#[derive(Debug,PartialEq,Eq)]
pub struct TextBridgeFrame {pub sequence:usize,pub tokens:Vec<i64>,pub initial:bool,pub final_frame:bool}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum ThinkerPdStage {
    Unified,
    Prefill,
    Decode,
}
impl ThinkerPdStage {
    pub fn parse(raw:&str)->Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "unified" => Ok(Self::Unified),
            "prefill" => Ok(Self::Prefill),
            "decode" => Ok(Self::Decode),
            other => Err(format!("invalid thinker_pd_stage {other:?}; expected unified, prefill, or decode")),
        }
    }
}
pub struct TextBridge {
    chunk:usize,initial:usize,streaming:bool,pending:std::collections::VecDeque<i64>,
    start_sequence:usize,sequence:usize,closed:bool,
}
impl TextBridge {
    pub fn new(chunk:usize,initial:usize,streaming:bool)->Result<Self> {
        Self::new_with_start(chunk,initial,streaming,0)
    }
    pub fn new_with_start(chunk:usize,initial:usize,streaming:bool,start_sequence:usize)->Result<Self> {
        if chunk==0 || initial==0 {return Err("bridge chunk sizes must be positive".into());}
        Ok(Self {chunk,initial:initial.min(chunk),streaming,pending:Default::default(),start_sequence,sequence:start_sequence,closed:false})
    }
    fn emit(&mut self,count:usize,final_frame:bool)->TextBridgeFrame {
        let frame=TextBridgeFrame {sequence:self.sequence,initial:self.sequence==0,
            tokens:self.pending.drain(..count).collect(),final_frame};
        self.sequence+=1;frame
    }
    /// Natural end without a finish-bearing engine frame also calls this with
    /// final_frame=true. Cancellation discards state, never emits a fake final.
    pub fn push(&mut self,tokens:&[i64],final_frame:bool)->Result<Vec<TextBridgeFrame>> {
        if self.closed {return Err("Thinker bridge already finished".into());}
        if tokens.iter().any(|id|*id<0) {return Err("negative Thinker token".into());}
        self.pending.extend(tokens);let mut frames=Vec::new();
        if self.streaming {
            loop {
                let count=if self.sequence==self.start_sequence {self.initial}else{self.chunk};
                if self.pending.len()<count {break;}
                frames.push(self.emit(count,final_frame && self.pending.len()==count));
            }
        }
        if final_frame {
            if !self.pending.is_empty() || !frames.last().is_some_and(|frame|frame.final_frame) {
                frames.push(self.emit(self.pending.len(),true));
            }
            self.closed=true;
        }
        Ok(frames)
    }
}

/// Frozen prompt projection for the first Talker activation. This owns only
/// descriptors; generate retains the original MM grants through output ACK.
pub struct ThinkerPrompt {
    pub start:usize,
    pub fields:serde_json::Map<String,Value>,
    pub extra:Value,
}
impl ThinkerPrompt {
    pub fn from_frame(fields:&serde_json::Map<String,Value>)->Result<Self> {
        Self::from_frame_with_mode(fields, true)
    }
    pub fn from_frame_with_mode(fields:&serde_json::Map<String,Value>, require_hidden:bool)->Result<Self> {
        fn inline(fields:&serde_json::Map<String,Value>,name:&str)->Result<Value> {
            let items=fields.get(name).and_then(Value::as_array).ok_or_else(||format!("missing prompt field {name}"))?;
            if items.len()!=1 || !items[0]["value"]["source"].is_null() {
                return Err(format!("prompt control {name} must be inline"));
            }
            Ok(items[0]["value"]["value"].clone())
        }
        fn count(value:&Value,name:&str)->Result<usize> {
            value[name].as_u64().and_then(|n|usize::try_from(n).ok()).ok_or_else(||format!("invalid prompt {name}"))
        }
        let context=inline(fields,"thinker_prompt_context")?;
        let start=count(&context,"start")?;
        let end=count(&context,"prefill_len")?;
        let prefix=count(&context,"engine_prefix_len")?;
        if prefix>start || start>end {return Err("prompt range exceeds recomputed input".into());}
        let rows=end-start;
        let mut result=serde_json::Map::new();
        for (name,width) in [("talker_prompt_ids",None),("talker_prompt_mrope_positions",Some(3))] {
            let items=fields.get(name).and_then(Value::as_array).ok_or_else(||format!("missing prompt tensor {name}"))?;
            let shape=if let Some(width)=width {json!([rows,width])}else{json!([rows])};
            if items.len()!=1 || items[0]["value"]["shape"]!=shape {
                return Err(format!("prompt tensor {name} has wrong shape"));
            }
            result.insert(name.into(),Value::Array(items.clone()));
        }
        let content=inline(fields,"talker_prompt_content")?;
        if content["ids"].as_array().map(Vec::len)!=Some(rows) {
            return Err("prompt content must cover exactly the frozen input".into());
        }
        result.insert("talker_prompt_content".into(),json!([omni_flow_data_flow_v2::sdk::graph_output::value(
            Value::String(serde_json::to_string(&content).map_err(|e|e.to_string())?)).map_err(|e|e.to_string())?]));
        if !require_hidden && !fields.contains_key("hidden_states") {
            result.insert("talker_prompt_hidden_states".into(), json!([omni_flow_data_flow_v2::sdk::graph_output::value(Value::Null).map_err(|e|e.to_string())?]));
        } else {
            let hidden=fields.get("hidden_states").and_then(Value::as_array).ok_or("missing accept-layer hidden states")?;
            let mut offset=0usize;let mut projected=Vec::new();
            let begin=start-prefix;let limit=end-prefix;
            let mut width=None;
            for item in hidden {
                let shape=item["value"]["shape"].as_array().ok_or("hidden tensor shape absent")?;
                if shape.len()!=2 {return Err("hidden tensor must be a matrix".into());}
                let columns=shape[1].as_u64().filter(|n|*n>0).ok_or("hidden width invalid")?;
                if width.is_some_and(|width|width!=columns) {return Err("hidden tensor widths differ".into());}
                width=Some(columns);
                let count=shape[0].as_u64().and_then(|n|usize::try_from(n).ok()).ok_or("hidden rows invalid")?;
                let next=offset.checked_add(count).ok_or("hidden rows overflow")?;
                let left=begin.max(offset);let right=limit.min(next);
                if left<right {
                    projected.push(omni_flow_llm_engine::assembly_fields::graph_row_slice(item,left-offset,right-left)
                        .map_err(|e|e.to_string())?);
                }
                offset=next;
            }
            if hidden.is_empty() || offset<limit {return Err("hidden states do not cover Talker prompt".into());}
            if rows==0 {
                projected.push(omni_flow_llm_engine::assembly_fields::graph_row_slice(&hidden[0],0,0).map_err(|e|e.to_string())?);
            }
            result.insert("talker_prompt_hidden_states".into(),Value::Array(projected));
        }
        Ok(Self {start,fields:result,extra:context["input_extra_infos"].clone()})
    }
}

fn bridge_plain(value:&Value)->Result<Value> {
    if let Some(items)=value.as_array().filter(|items|items.first().is_some_and(|item|item.get("__omni_transport_adapter_v1__").is_some())) {
        if items.len()!=1 {return Err("bridge control needs one occurrence".into());}
        return bridge_plain(&items[0]);
    }
    if value.get("__omni_transport_adapter_v1__").is_some() {
        if !value["value"]["source"].is_null() {return Err("bridge control must be inline".into());}
        return Ok(value["value"]["value"].clone());
    }
    Ok(value.clone())
}
// Match Python int() for JSON numeric/string controls. Chunk validation below
// separately rejects bool, as the original role did.
fn bridge_integer(value:&Value)->Result<i64> {
    value.as_i64().or_else(||value.as_bool().map(i64::from))
        .or_else(||value.as_f64().filter(|n|n.is_finite() && *n>=i64::MIN as f64 && *n < -(i64::MIN as f64)).map(|n|n.trunc() as i64))
        .or_else(||value.as_str().and_then(|s|s.trim().parse().ok()))
        .ok_or_else(||"invalid bridge integer".into())
}
fn bridge_truth(value:Option<&Value>,default:bool)->bool {
    match value {None=>default,Some(Value::Null)=>false,Some(Value::Bool(v))=>*v,
        Some(Value::Number(v))=>v.as_f64()!=Some(0.),Some(Value::String(v))=>!v.is_empty(),
        Some(Value::Array(v))=>!v.is_empty(),Some(Value::Object(v))=>!v.is_empty()}
}
fn thinker_input_has_multimodal(input:&Value)->bool {
    fn unwrap_one(mut val:&Value)->Option<&Value> {
        while let Some(arr)=val.as_array() {
            if arr.is_empty() {return None;}
            if arr.len()==1 {val=&arr[0];} else {break;}
        }
        Some(val)
    }
    let field_nonzero=|val:Option<&Value>|->bool {
        let Some(val)=val else {return false;};
        let Some(val)=unwrap_one(val) else {return false;};
        match bridge_plain(val) {
            Ok(Value::Null)=>false,
            Ok(v)=>bridge_integer(&v).map_or(true, |n| n > 0),
            Err(_)=>true,
        }
    };
    let payload_present=|val:Option<&Value>|->bool {
        let Some(val)=val else {return false;};
        let Some(val)=unwrap_one(val) else {return false;};
        if val.is_null() {return false;}
        if val.get("__omni_transport_adapter_v1__").is_some() {
            if !val["value"]["source"].is_null() {return true;}
            let inner=&val["value"]["value"];
            return !inner.is_null() && inner.as_array().is_none_or(|a|!a.is_empty());
        }
        val.as_array().is_none_or(|a|!a.is_empty())
    };
    let check_obj=|obj:&serde_json::Map<String,Value>|->bool {
        for key in ["image_count","video_count","audio_count","modality_count"] {
            if field_nonzero(obj.get(key)) {return true;}
        }
        for key in ["visual_emb","audio_emb","image_grid_thw","video_grid_thw","audio_feature_lengths"] {
            if payload_present(obj.get(key)) {return true;}
        }
        false
    };
    match input["kind"].as_str() {
        Some("mapping")=>input["value"].as_object().is_some_and(check_obj),
        Some("grouped")=>{
            if input["value"]["extras"].as_object().is_some_and(check_obj) {return true;}
            if let Some(groups)=input["value"]["groups"].as_array() {
                for g in groups {
                    if g.as_object().is_some_and(check_obj) {return true;}
                }
            }
            false
        }
        _=>true,
    }
}

fn inject_extra_bool(input:&mut Value, key:&str, flag:bool)->Result<()> {
    fn update_slot(mut slot:&mut Value, key:&str, flag:bool)->Result<()> {
        while slot.as_array().is_some_and(|a|a.len()==1) {
            slot=&mut slot.as_array_mut().unwrap()[0];
        }
        if slot.get("__omni_transport_adapter_v1__").is_some() && slot["value"]["source"].is_null() {
            let was_str=slot["value"]["value"].is_string();
            let raw=slot["value"]["value"].clone();
            let mut obj=if let Value::String(s)=raw {
                serde_json::from_str::<Value>(&s).map_err(|e|e.to_string())?
            } else if raw.is_null() {json!({})} else {raw};
            if let Some(map)=obj.as_object_mut() {
                map.insert(key.into(), json!(flag));
                slot["value"]["value"]=if was_str {
                    Value::String(serde_json::to_string(&obj).map_err(|e|e.to_string())?)
                } else {
                    if slot["value"]["dtype"].as_str()==Some("None") {
                        slot["value"]["dtype"]=Value::String("json".into());
                    }
                    obj
                };
            }
            return Ok(());
        }
        let was_str=slot.is_string();
        let raw=slot.clone();
        let mut obj=if let Value::String(s)=raw {
            serde_json::from_str::<Value>(&s).map_err(|e|e.to_string())?
        } else if raw.is_null() {json!({})} else {raw};
        if let Some(map)=obj.as_object_mut() {
            map.insert(key.into(), json!(flag));
            *slot=if was_str {
                Value::String(serde_json::to_string(&obj).map_err(|e|e.to_string())?)
            } else {obj};
        }
        Ok(())
    }
    match input["kind"].as_str() {
        Some("mapping")=>{
            if let Some(obj)=input["value"].as_object_mut() {
                if let Some(slot)=obj.get_mut("input_extra_infos") {
                    update_slot(slot, key, flag)?;
                } else {
                    obj.insert("input_extra_infos".into(), json!({key: flag}));
                }
            }
        }
        Some("grouped")=>{
            if let Some(extras)=input["value"]["extras"].as_object_mut() {
                if let Some(slot)=extras.get_mut("input_extra_infos") {
                    update_slot(slot, key, flag)?;
                    return Ok(());
                }
            }
            if let Some(groups)=input["value"]["groups"].as_array_mut() {
                for g in groups {
                    if let Some(obj)=g.as_object_mut() {
                        if let Some(slot)=obj.get_mut("input_extra_infos") {
                            update_slot(slot, key, flag)?;
                            return Ok(());
                        }
                    }
                }
            }
            if let Some(extras)=input["value"]["extras"].as_object_mut() {
                extras.insert("input_extra_infos".into(), json!([omni_flow_data_flow_v2::sdk::graph_output::value(json!({key: flag})).map_err(|e|e.to_string())?]));
            }
        }
        _=>{}
    }
    Ok(())
}

struct LiveStreamWriter {
    path:String,
    file:std::fs::File,
    closed:bool,
}
impl LiveStreamWriter {
    fn create(generation:&str)->Result<Self> {
        use std::io::Write;
        static SEQ:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(1);
        let dir=std::env::var("OMNI_FLOW_SHM_PREFIX").unwrap_or_else(|_|"/dev/shm".into());
        let safe_gen:String=generation.chars().map(|c|if c.is_ascii_alphanumeric()||c=='-'||c=='_'{c}else{'_'}).collect();
        let n=SEQ.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
        let path=format!("{dir}/q3o_talker_stream_{}_{}_{}.bin", std::process::id(), n, safe_gen);
        let mut file=std::fs::OpenOptions::new().create(true).truncate(true).write(true).open(&path)
            .map_err(|e|format!("create live talker stream {path}: {e}"))?;
        let _=file.flush();
        Ok(Self {path,file,closed:false})
    }
    fn push(&mut self, tokens:&[i64], final_frame:bool)->Result<()> {
        use std::io::Write;
        if self.closed {return Ok(());}
        let mut buf=Vec::with_capacity((tokens.len()+usize::from(final_frame))*8);
        for &tok in tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        if final_frame {
            buf.extend_from_slice(&(-1i64).to_le_bytes());
            self.closed=true;
        }
        if !buf.is_empty() {
            self.file.write_all(&buf).map_err(|e|format!("write live talker stream {}: {e}", self.path))?;
        }
        Ok(())
    }
    fn close_eof(&mut self) {
        let _=self.push(&[], true);
    }
}
impl Drop for LiveStreamWriter {
    fn drop(&mut self) {
        if !self.closed {
            self.close_eof();
        }
    }
}

struct ThinkerOutput {
    request:Value,extra:Value,generation:String,audio:bool,text:bool,
    bridge:TextBridge,prompt:Option<ThinkerPrompt>,
    pending_prompt:Option<serde_json::Map<String,Value>>,pending_tokens:Vec<i64>,
    need_hidden:bool,continuous_stream:bool,live_writer:Option<LiveStreamWriter>,
    bridge_initial_sent:bool,
    pd_stage:ThinkerPdStage,
}
impl ThinkerOutput {
    fn prepare(context:Value,input:&Value,chunk:usize,default_initial:usize,streaming:bool)->Result<Self> {
        Self::prepare_with_stage(context,input,chunk,default_initial,streaming,false,false,ThinkerPdStage::Unified)
    }
    fn prepare_with_options(context:Value,input:&Value,chunk:usize,default_initial:usize,streaming:bool,continuous_stream:bool,skip_text_only_hidden:bool)->Result<Self> {
        Self::prepare_with_stage(context,input,chunk,default_initial,streaming,continuous_stream,skip_text_only_hidden,ThinkerPdStage::Unified)
    }
    fn prepare_with_stage(context:Value,input:&Value,chunk:usize,default_initial:usize,streaming:bool,continuous_stream:bool,skip_text_only_hidden:bool,pd_stage:ThinkerPdStage)->Result<Self> {
        if pd_stage != ThinkerPdStage::Unified && continuous_stream {
            return Err("talker_continuous_stream_enabled is not supported in Thinker PD mode".into());
        }
        let control=match input["kind"].as_str() {
            Some("mapping")=>input["value"].get("input_extra_infos"),
            Some("grouped")=>input["value"]["extras"].get("input_extra_infos").or_else(||
                input["value"]["groups"].as_array().and_then(|groups|groups.iter().find_map(|g|g.get("input_extra_infos")))),
            _=>return Err("invalid graph input kind".into()),
        };
        // Grouped graph inputs carry an occurrence list, even for inline
        // JSON/string controls. It is distinct from a tensor's value array.
        let control=control.unwrap_or(&Value::Null);
        let control=if input["kind"]=="grouped" {
            match control {
                Value::Array(items) if items.len()==1=>&items[0],
                Value::Array(items) if items.is_empty()=>&Value::Null,
                Value::Array(_)=>return Err("input_extra_infos must have one occurrence".into()),
                value=>value,
            }
        }else{control};
        let extra=bridge_plain(control)?;
        let extra=if let Value::String(text)=extra {serde_json::from_str(&text).map_err(|e|e.to_string())?}else{extra};
        let extra=if extra.is_null(){json!({})}else{extra};
        if !extra.is_object(){return Err("input_extra_infos must be an object".into());}
        let positive=|name:&str,default:usize|->Result<usize> {
            match extra.get(name) {None=>Ok(default),Some(v)=>{
                if v.is_boolean(){return Err(format!("{name} must be a positive integer"));}
                usize::try_from(bridge_integer(v)?).ok().filter(|n|*n>0)
                    .ok_or_else(||format!("{name} must be a positive integer"))
            }}
        };
        let chunk=positive("talker_bridge_chunk_tokens",chunk)?;
        let initial=positive("talker_bridge_initial_chunk_tokens",default_initial.min(chunk))?;
        let (bridge_initial,start_sequence)=if pd_stage==ThinkerPdStage::Decode {
            (initial.saturating_sub(1).max(1),1)
        } else {
            (initial,0)
        };
        let bridge=TextBridge::new_with_start(chunk,bridge_initial,bridge_truth(extra.get("talker_bridge_streaming_enabled"),streaming),start_sequence)?;
        let generation=extra.get("generation_id").and_then(Value::as_str).filter(|s|!s.is_empty())
            .or_else(||context["request"]["gc_id"].as_str()).ok_or("generation identity absent")?.to_owned();
        let audio=bridge_truth(extra.get("audio_enabled"),true);
        let has_mm=thinker_input_has_multimodal(input);
        let need_hidden=pd_stage!=ThinkerPdStage::Decode && audio && (!skip_text_only_hidden || has_mm);
        let use_cont=continuous_stream && audio && bridge_truth(extra.get("talker_bridge_streaming_enabled"),streaming);
        Ok(Self {request:context["request"].clone(),generation,audio,
            text:bridge_truth(extra.get("text_enabled"),true),extra,bridge,prompt:None,
            pending_prompt:None,pending_tokens:Vec::new(),need_hidden,continuous_stream:use_cont,
            live_writer:None,bridge_initial_sent:false,pd_stage})
    }
    fn output(&mut self,fields:serde_json::Map<String,Value>)->Result<Vec<serde_json::Map<String,Value>>> {
        if self.pd_stage==ThinkerPdStage::Prefill {
            return self.output_prefill(fields);
        }
        if self.pd_stage==ThinkerPdStage::Decode {
            return self.output_decode(fields);
        }
        let mut text=serde_json::Map::new();
        for name in ["output_text","output_tokens","step"] {
            if (name!="output_text" || self.text) && fields.contains_key(name) {text.insert(name.into(),fields[name].clone());}
        }
        if !self.audio {return Ok(vec![text]);}
        if fields.contains_key("thinker_prompt_context") {
            if self.prompt.is_some() || self.pending_prompt.is_some() {return Err("Thinker prompt exported twice".into());}
            self.pending_prompt=Some(["thinker_prompt_context","talker_prompt_ids",
                "talker_prompt_mrope_positions","talker_prompt_content"].into_iter()
                .filter_map(|name|fields.get(name).map(|value|(name.into(),value.clone()))).collect());
        }
        // The scheduler may report sampled tokens before accept-layer output.
        // Retain descriptors under the original activation; never synthesize
        // hidden rows or flush pending audio tokens on cancellation.
        if self.prompt.is_none() {
            if fields.contains_key("hidden_states") {
                if let Some(mut pending)=self.pending_prompt.take() {
                    pending.insert("hidden_states".into(),fields["hidden_states"].clone());
                    self.prompt=Some(ThinkerPrompt::from_frame_with_mode(&pending, true)?);
                }
            } else if !self.need_hidden {
                if let Some(pending)=self.pending_prompt.take() {
                    self.prompt=Some(ThinkerPrompt::from_frame_with_mode(&pending, false)?);
                }
            }
        }
        let tokens=bridge_plain(fields.get("output_tokens").unwrap_or(&Value::Null))?;
        let tokens=if tokens.is_null(){Vec::new()}else{serde_json::from_value::<Vec<i64>>(tokens).map_err(|e|e.to_string())?};
        let finished=bridge_truth(Some(&bridge_plain(fields.get("finish").unwrap_or(&Value::Null))?),false);
        if self.continuous_stream && self.bridge_initial_sent {
            if let Some(writer)=self.live_writer.as_mut() {
                writer.push(&tokens, finished)?;
            }
            return Ok(vec![text]);
        }
        self.pending_tokens.extend(tokens);
        if self.prompt.is_none() {
            if finished {return Err("Thinker bridge completion has no accept-layer hidden states".into());}
            return Ok(vec![text]);
        }
        if self.continuous_stream {
            if !finished && self.pending_tokens.len() < self.bridge.initial {
                return Ok(vec![text]);
            }
            let init_tokens=std::mem::take(&mut self.pending_tokens);
            let live_path=if !finished {
                let writer=LiveStreamWriter::create(&self.generation)?;
                let p=writer.path.clone();
                self.live_writer=Some(writer);
                Some(p)
            } else {
                None
            };
            self.bridge_initial_sent=true;
            let prompt=self.prompt.as_ref().ok_or("Thinker bridge init has no accept-layer hidden states")?;
            let mut extra=self.extra.as_object().unwrap().clone();
            let metadata=&prompt.extra["omni_flow"];
            for name in ["talker_history","talker_prompt_start_len"] {
                if let Some(value)=metadata.get(name){extra.insert(name.into(),value.clone());}
            }
            let mut filtered=extra.iter().filter(|(name,_)|!matches!(name.as_str(),"talker_history"|"talker_prompt_start_len"|"prompt_content"|"generation_id"|"_omni_need_thinker_hidden"))
                .map(|(name,value)|(name.clone(),value.clone())).collect::<serde_json::Map<_,_>>();
            if let Some(p)=live_path {
                filtered.insert("talker_live_stream_path".into(), Value::String(p));
            }
            let values=json!({"talker_input_ids":if init_tokens.is_empty(){Value::Null}else{json!(init_tokens)},
                "bridge_sequence_no":0usize,"bridge_is_final":true,"bridge_generation_id":self.generation,
                "talker_prompt_start_len":Some(prompt.start),
                "talker_history":Some(serde_json::to_string(extra.get("talker_history").unwrap_or(&json!({}))).map_err(|e|e.to_string())?),
                "talker_max_new_tokens":bridge_integer(extra.get("talker_max_new_tokens").unwrap_or(&json!(4096)))?,
                "talker_sampling_params":serde_json::to_string(extra.get("talker_sampling_params").unwrap_or(&json!({"temperature":0.9,"top_k":50,"repetition_penalty":1.05}))).map_err(|e|e.to_string())?,
                "talker_input_extra_infos":serde_json::to_string(&filtered).map_err(|e|e.to_string())?});
            let mut emitted=omni_flow_data_flow_v2::sdk::graph_output::fields(values.as_object().unwrap().clone()).map_err(|e|e.to_string())?;
            for name in ["talker_prompt_ids","talker_prompt_mrope_positions","talker_prompt_hidden_states","talker_prompt_content"] {
                emitted.insert(name.into(),prompt.fields[name].clone());
            }
            emitted.extend(std::mem::take(&mut text));
            return Ok(vec![emitted]);
        }
        let frames=self.bridge.push(&std::mem::take(&mut self.pending_tokens),finished)?;
        if frames.is_empty(){return Ok(vec![text]);}
        let prompt=self.prompt.as_ref().ok_or("Thinker bridge init has no accept-layer hidden states")?;
        let mut extra=self.extra.as_object().unwrap().clone();
        let metadata=&prompt.extra["omni_flow"];
        for name in ["talker_history","talker_prompt_start_len"] {
            if let Some(value)=metadata.get(name){extra.insert(name.into(),value.clone());}
        }
        let filtered=extra.iter().filter(|(name,_)|!matches!(name.as_str(),"talker_history"|"talker_prompt_start_len"|"prompt_content"|"generation_id"|"_omni_need_thinker_hidden"))
            .map(|(name,value)|(name.clone(),value.clone())).collect::<serde_json::Map<_,_>>();
        let mut output=Vec::new();
        for frame in frames {
            let values=json!({"talker_input_ids":if frame.tokens.is_empty(){Value::Null}else{json!(frame.tokens)},
                "bridge_sequence_no":frame.sequence,"bridge_is_final":frame.final_frame,"bridge_generation_id":self.generation,
                "talker_prompt_start_len":if frame.initial {Some(prompt.start)}else{None},
                "talker_history":if frame.initial {Some(serde_json::to_string(extra.get("talker_history").unwrap_or(&json!({}))).map_err(|e|e.to_string())?)}else{None},
                "talker_max_new_tokens":bridge_integer(extra.get("talker_max_new_tokens").unwrap_or(&json!(4096)))?,
                "talker_sampling_params":serde_json::to_string(extra.get("talker_sampling_params").unwrap_or(&json!({"temperature":0.9,"top_k":50,"repetition_penalty":1.05}))).map_err(|e|e.to_string())?,
                "talker_input_extra_infos":serde_json::to_string(&filtered).map_err(|e|e.to_string())?});
            let mut emitted=omni_flow_data_flow_v2::sdk::graph_output::fields(values.as_object().unwrap().clone()).map_err(|e|e.to_string())?;
            for name in ["talker_prompt_ids","talker_prompt_mrope_positions","talker_prompt_hidden_states","talker_prompt_content"] {
                if frame.initial {emitted.insert(name.into(),prompt.fields[name].clone());}
                else {emitted.insert(name.into(),json!([omni_flow_data_flow_v2::sdk::graph_output::value(Value::Null).map_err(|e|e.to_string())?]));}
            }
            if output.is_empty(){emitted.extend(std::mem::take(&mut text));}
            output.push(emitted);
        }
        Ok(output)
    }
    fn output_prefill(&mut self,fields:serde_json::Map<String,Value>)->Result<Vec<serde_json::Map<String,Value>>> {
        let mut handoff=serde_json::Map::new();
        for (name,value) in &fields {
            if matches!(name.as_str(),"thinker_prompt_context"|"talker_prompt_ids"|"talker_prompt_mrope_positions"|"talker_prompt_content"|"hidden_states") {
                continue;
            }
            if name=="output_text" && !self.text {
                continue;
            }
            handoff.insert(name.clone(),value.clone());
        }
        if !self.audio {
            return Ok(vec![handoff]);
        }
        if fields.contains_key("thinker_prompt_context") {
            if self.prompt.is_some() || self.pending_prompt.is_some() {return Err("Thinker prompt exported twice".into());}
            self.pending_prompt=Some(["thinker_prompt_context","talker_prompt_ids",
                "talker_prompt_mrope_positions","talker_prompt_content"].into_iter()
                .filter_map(|name|fields.get(name).map(|value|(name.into(),value.clone()))).collect());
        }
        if self.prompt.is_none() {
            if fields.contains_key("hidden_states") {
                if let Some(mut pending)=self.pending_prompt.take() {
                    pending.insert("hidden_states".into(),fields["hidden_states"].clone());
                    self.prompt=Some(ThinkerPrompt::from_frame_with_mode(&pending, true)?);
                }
            } else if !self.need_hidden {
                if let Some(pending)=self.pending_prompt.take() {
                    self.prompt=Some(ThinkerPrompt::from_frame_with_mode(&pending, false)?);
                }
            }
        }
        let tokens=bridge_plain(fields.get("output_tokens").unwrap_or(&Value::Null))?;
        let tokens=if tokens.is_null(){Vec::new()}else{serde_json::from_value::<Vec<i64>>(tokens).map_err(|e|e.to_string())?};
        let finished=bridge_truth(Some(&bridge_plain(fields.get("finish").unwrap_or(&Value::Null))?),false);
        self.pending_tokens.extend(tokens);
        if self.pending_tokens.is_empty() && finished {
            return Ok(vec![handoff]);
        }
        if self.prompt.is_none() {
            if finished {return Err("Thinker bridge completion has no accept-layer hidden states".into());}
            return Ok(vec![]);
        }
        let init_tokens=std::mem::take(&mut self.pending_tokens);
        let remaining=if let Some(raw)=fields.get("max_new_tokens") {
            let plain=bridge_plain(raw)?;
            if plain.is_null() {0} else {bridge_integer(&plain)?}
        } else {0};
        let bridge_is_final=remaining<=0;
        let prompt=self.prompt.as_ref().ok_or("Thinker bridge init has no accept-layer hidden states")?;
        let mut extra=self.extra.as_object().unwrap().clone();
        let metadata=&prompt.extra["omni_flow"];
        for name in ["talker_history","talker_prompt_start_len"] {
            if let Some(value)=metadata.get(name){extra.insert(name.into(),value.clone());}
        }
        let filtered=extra.iter().filter(|(name,_)|!matches!(name.as_str(),"talker_history"|"talker_prompt_start_len"|"prompt_content"|"generation_id"|"_omni_need_thinker_hidden"))
            .map(|(name,value)|(name.clone(),value.clone())).collect::<serde_json::Map<_,_>>();
        let values=json!({"talker_input_ids":if init_tokens.is_empty(){Value::Null}else{json!(init_tokens)},
            "bridge_sequence_no":0usize,"bridge_is_final":bridge_is_final,"bridge_generation_id":self.generation,
            "talker_prompt_start_len":Some(prompt.start),
            "talker_history":Some(serde_json::to_string(extra.get("talker_history").unwrap_or(&json!({}))).map_err(|e|e.to_string())?),
            "talker_max_new_tokens":bridge_integer(extra.get("talker_max_new_tokens").unwrap_or(&json!(4096)))?,
            "talker_sampling_params":serde_json::to_string(extra.get("talker_sampling_params").unwrap_or(&json!({"temperature":0.9,"top_k":50,"repetition_penalty":1.05}))).map_err(|e|e.to_string())?,
            "talker_input_extra_infos":serde_json::to_string(&filtered).map_err(|e|e.to_string())?});
        let mut talker_init=omni_flow_data_flow_v2::sdk::graph_output::fields(values.as_object().unwrap().clone()).map_err(|e|e.to_string())?;
        for name in ["talker_prompt_ids","talker_prompt_mrope_positions","talker_prompt_hidden_states","talker_prompt_content"] {
            talker_init.insert(name.into(),prompt.fields[name].clone());
        }
        Ok(vec![talker_init,handoff])
    }
    fn output_decode(&mut self,fields:serde_json::Map<String,Value>)->Result<Vec<serde_json::Map<String,Value>>> {
        let mut text=serde_json::Map::new();
        for name in ["output_text","output_tokens","step"] {
            if (name!="output_text" || self.text) && fields.contains_key(name) {text.insert(name.into(),fields[name].clone());}
        }
        if !self.audio {return Ok(vec![text]);}
        let tokens=bridge_plain(fields.get("output_tokens").unwrap_or(&Value::Null))?;
        let tokens=if tokens.is_null(){Vec::new()}else{serde_json::from_value::<Vec<i64>>(tokens).map_err(|e|e.to_string())?};
        let finished=bridge_truth(Some(&bridge_plain(fields.get("finish").unwrap_or(&Value::Null))?),false);
        let frames=self.bridge.push(&tokens,finished)?;
        if frames.is_empty(){return Ok(vec![text]);}
        let extra=self.extra.as_object().unwrap();
        let filtered=extra.iter().filter(|(name,_)|!matches!(name.as_str(),"talker_history"|"talker_prompt_start_len"|"prompt_content"|"generation_id"|"_omni_need_thinker_hidden"))
            .map(|(name,value)|(name.clone(),value.clone())).collect::<serde_json::Map<_,_>>();
        let mut output=Vec::new();
        for frame in frames {
            let values=json!({"talker_input_ids":if frame.tokens.is_empty(){Value::Null}else{json!(frame.tokens)},
                "bridge_sequence_no":frame.sequence,"bridge_is_final":frame.final_frame,"bridge_generation_id":self.generation,
                "talker_prompt_start_len":Value::Null,
                "talker_history":Value::Null,
                "talker_max_new_tokens":bridge_integer(extra.get("talker_max_new_tokens").unwrap_or(&json!(4096)))?,
                "talker_sampling_params":serde_json::to_string(extra.get("talker_sampling_params").unwrap_or(&json!({"temperature":0.9,"top_k":50,"repetition_penalty":1.05}))).map_err(|e|e.to_string())?,
                "talker_input_extra_infos":serde_json::to_string(&filtered).map_err(|e|e.to_string())?});
            let mut emitted=omni_flow_data_flow_v2::sdk::graph_output::fields(values.as_object().unwrap().clone()).map_err(|e|e.to_string())?;
            for name in ["talker_prompt_ids","talker_prompt_mrope_positions","talker_prompt_hidden_states","talker_prompt_content"] {
                emitted.insert(name.into(),json!([omni_flow_data_flow_v2::sdk::graph_output::value(Value::Null).map_err(|e|e.to_string())?]));
            }
            if output.is_empty(){emitted.extend(std::mem::take(&mut text));}
            output.push(emitted);
        }
        Ok(output)
    }
}
#[derive(Clone)]
pub struct ThinkerService {
    chunk:usize,initial:usize,streaming:bool,continuous_stream:bool,skip_text_only_hidden:bool,pd_stage:ThinkerPdStage,
    states:Arc<std::sync::Mutex<BTreeMap<String,ThinkerOutput>>>,
    resources:Option<omni_flow_data_flow_v2::sdk::output::OutputBridge>,
}
impl ThinkerService {
    pub fn new(chunk:usize,streaming:bool)->Result<Self> {
        Self::new_with_stage(chunk,chunk,streaming,false,false,ThinkerPdStage::Unified)
    }
    pub fn new_with_initial(chunk:usize,initial:usize,streaming:bool)->Result<Self> {
        Self::new_with_stage(chunk,initial,streaming,false,false,ThinkerPdStage::Unified)
    }
    pub fn new_with_options(chunk:usize,initial:usize,streaming:bool,continuous_stream:bool,skip_text_only_hidden:bool)->Result<Self> {
        Self::new_with_stage(chunk,initial,streaming,continuous_stream,skip_text_only_hidden,ThinkerPdStage::Unified)
    }
    pub fn new_with_stage(chunk:usize,initial:usize,streaming:bool,continuous_stream:bool,skip_text_only_hidden:bool,pd_stage:ThinkerPdStage)->Result<Self> {
        if pd_stage != ThinkerPdStage::Unified && continuous_stream {
            return Err("talker_continuous_stream_enabled is not supported in Thinker PD mode".into());
        }
        TextBridge::new(chunk,initial,streaming)?;
        Ok(Self {chunk,initial:initial.min(chunk),streaming,continuous_stream,skip_text_only_hidden,pd_stage,states:Default::default(),resources:None})
    }
    fn apply(&self,request:omni_flow_llm_engine::assembly_fields::BusinessRequest)->Result<omni_flow_llm_engine::assembly_fields::BusinessReply> {
        use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply};
        if request.version!=1 {return Err("unsupported business protocol version".into());}
        match request.call {
            BusinessCall::Prepare {activation,context,mut input}=>{
                let state=ThinkerOutput::prepare_with_stage(context,&input,self.chunk,self.initial,self.streaming,self.continuous_stream,self.skip_text_only_hidden,self.pd_stage)?;
                if self.skip_text_only_hidden && self.pd_stage!=ThinkerPdStage::Decode {
                    inject_extra_bool(&mut input, "_omni_need_thinker_hidden", state.need_hidden)?;
                }
                let mut states=self.states.lock().unwrap();
                if states.contains_key(&activation){return Err("duplicate Control Flow activation".into());}
                states.insert(activation,state);Ok(BusinessReply::Input(input))
            },
            BusinessCall::Output {activation,fields}=>self.states.lock().unwrap().get_mut(&activation)
                .ok_or("unknown Control Flow activation")?.output(fields).map(BusinessReply::Frames),
            BusinessCall::Cancel {activation}=>{
                if let Some(state)=self.states.lock().unwrap().get_mut(&activation) {
                    if let Some(writer)=state.live_writer.as_mut() {writer.close_eof();}
                }
                Ok(BusinessReply::Complete)
            },
            BusinessCall::Finish {activation,..}=>{
                if let Some(mut state)=self.states.lock().unwrap().remove(&activation) {
                    if let Some(writer)=state.live_writer.as_mut() {writer.close_eof();}
                }
                Ok(BusinessReply::Complete)
            },
            BusinessCall::Release {context}=>{
                let mut states=self.states.lock().unwrap();
                states.retain(|_,state|{
                    if state.request==context["request"] {
                        if let Some(writer)=state.live_writer.as_mut() {writer.close_eof();}
                        false
                    } else {true}
                });
                Ok(BusinessReply::Complete)
            },
        }
    }
}
impl omni_native_runtime::service_abi::Service for ThinkerService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let service=self.clone();Box::pin(async move {
            use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
            let resources=service.resources.clone();
            let result=async {
                // Parse and project descriptors on the shared CPU worker. IO
                // below directly awaits the original native resource service.
                let task=omni_native_runtime::task::submit_business_cpu(move|| {
                    let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                    let identity=match &request.call {
                        BusinessCall::Output {activation,..}=>service.states.lock().unwrap().get(activation).map(|state|state.request.clone()),
                        _=>None,
                    };
                    service.apply(request).map(|reply|(reply,identity))
                }).map_err(|e|e.to_string())?;
                let (mut reply,identity)=task.await.ok_or("business worker stopped")??;
                if let BusinessReply::Frames(frames)=&mut reply {
                    for frame in frames {
                        if let Some(parts)=frame.get("talker_prompt_hidden_states").and_then(Value::as_array).filter(|parts|parts.len()>1) {
                            let fields=BTreeMap::from([("talker_prompt_hidden_states".into(),parts.iter()
                                .map(|part|serde_json::from_value(part["value"].clone()).map_err(|e|e.to_string())).collect::<Result<Vec<_>>>()?)]);
                            let identity=identity.as_ref().ok_or("original graph request absent")?;
                            let joined=resources.as_ref().ok_or("native output resource service absent")?.concatenate_rows(
                                omni_flow_data_flow_v2::sdk::output::ConcatenateRows {shapes:Default::default(),row_selection:Default::default(),version:1,operation:"concatenate_rows".into(),
                                    request:identity["gc_id"].as_str().ok_or("request gc_id absent")?.into(),
                                    session:Some(identity["session_id"].as_str().ok_or("request session absent")?.into()),
                                    fields,dtypes:Default::default()}).await.map_err(|e|e.to_string())?;
                            frame.extend(joined);
                        }
                    }
                }
                Ok::<_,String>(reply)
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}

/// Business counters only. MM history/KV ownership and physical fences remain
/// on the original generate operation. A state survives intermediate segments.
#[derive(Debug)]
pub struct TalkerProgress {
    pub history_len:usize,pub model_frames:usize,pub codec_frames:usize,
    pub text_tokens:usize,pub output_sequence:usize,pub next_mrope:[i64;3],
    max_new_tokens:usize,
}
impl TalkerProgress {
    pub fn new(history_len:usize,next_mrope:[i64;3],text_tokens:usize,max_new_tokens:usize)->Result<Self> {
        if history_len==0 || next_mrope.iter().any(|v|*v<0) {return Err("Talker requires committed prompt positions".into());}
        Ok(Self {history_len,model_frames:0,codec_frames:0,text_tokens,output_sequence:0,next_mrope,max_new_tokens})
    }
    pub fn segment_budget(&self,new_text_tokens:usize,initial:bool,final_frame:bool)->usize {
        if final_frame {self.max_new_tokens.saturating_sub(self.model_frames).max(1)}
        else {new_text_tokens.saturating_sub(usize::from(initial)).max(1)}
    }
    pub fn continue_text(&mut self,count:usize,max_new_tokens:usize)->Result<()> {
        self.text_tokens=self.text_tokens.checked_add(count).ok_or("Talker text count overflow")?;
        self.max_new_tokens=max_new_tokens;Ok(())
    }
    /// Every model row advances history, including rows with negative codec
    /// sentinels that will be filtered before the decoder receives chunks.
    pub fn accept_model_rows(&mut self,count:usize)->Result<()> {
        let history=self.history_len.checked_add(count).ok_or("Talker history overflow")?;
        let frames=self.model_frames.checked_add(count).ok_or("Talker model count overflow")?;
        let delta=i64::try_from(count).map_err(|_|"Talker position count overflow")?;
        let mut positions=self.next_mrope;
        for n in &mut positions {*n=n.checked_add(delta).ok_or("Talker position overflow")?;}
        self.history_len=history;self.model_frames=frames;self.next_mrope=positions;Ok(())
    }
    pub fn emit_codec_rows(&mut self,count:usize)->Result<CodecProgress> {
        let end=self.codec_frames.checked_add(count).ok_or("Talker codec count overflow")?;
        let next=self.output_sequence.checked_add(1).ok_or("Talker output sequence overflow")?;
        let result=CodecProgress {sequence:self.output_sequence,start:self.codec_frames,end,
            text_end:end.min(self.text_tokens),text_count:self.text_tokens};
        self.codec_frames=end;self.output_sequence=next;Ok(result)
    }
}
#[derive(Debug,PartialEq,Eq)]
pub struct CodecProgress {pub sequence:usize,pub start:usize,pub end:usize,pub text_end:usize,pub text_count:usize}

/// Eager chunker with an optional progressive ramp (e.g. [1, 4, 10]) that
/// flushes immediately once a chunk boundary is reached (no 1-frame holdback
/// on TTFA-critical early chunks). If the stream ends on an exact boundary,
/// `finish()` emits an empty final sentinel chunk so the decoder finalizes.
struct EagerRampChunks {
    ramp: Vec<usize>,
    steady: usize,
    index: usize,
    pending: std::collections::VecDeque<Vec<i64>>,
    finished: bool,
}
impl EagerRampChunks {
    fn new(steady: usize, ramp: Vec<usize>) -> Result<Self> {
        if steady == 0 || ramp.iter().any(|&v| v == 0) {
            return Err("codec chunk sizes must be positive".into());
        }
        Ok(Self {
            ramp,
            steady,
            index: 0,
            pending: std::collections::VecDeque::new(),
            finished: false,
        })
    }
    fn target(&self) -> usize {
        self.ramp.get(self.index).copied().unwrap_or(self.steady)
    }
    fn push(&mut self, rows: Vec<Vec<i64>>, final_chunk: bool) -> Result<Vec<omni_flow_llm_engine::emission::RowChunk<Vec<i64>>>> {
        if self.finished {
            return Err("row stream already finished".into());
        }
        self.pending.extend(rows);
        let mut out = Vec::new();
        while self.pending.len() >= self.target() {
            let need = self.target();
            let chunk: Vec<Vec<i64>> = self.pending.drain(..need).collect();
            self.index += 1;
            let is_last = final_chunk && self.pending.is_empty();
            out.push(omni_flow_llm_engine::emission::RowChunk { rows: chunk, final_chunk: is_last });
        }
        if final_chunk {
            if !self.pending.is_empty() {
                out.push(omni_flow_llm_engine::emission::RowChunk {
                    rows: self.pending.drain(..).collect(),
                    final_chunk: true,
                });
            } else if !out.last().is_some_and(|c| c.final_chunk) {
                out.push(omni_flow_llm_engine::emission::RowChunk {
                    rows: Vec::new(),
                    final_chunk: true,
                });
            }
            self.finished = true;
        }
        Ok(out)
    }
    fn pending_rows(&self) -> usize {
        self.pending.len()
    }
}

enum TalkerChunker {
    Deferred(omni_flow_llm_engine::emission::RowChunks<Vec<i64>>),
    Eager(EagerRampChunks),
}

/// One Talker decode stream across all of its bounded generate activations.
/// The caller awaits the original output IO before passing decoded codec rows.
pub struct TalkerStream {
    pub progress:TalkerProgress,
    chunks:TalkerChunker,
    width:usize,finished:bool,
}
impl TalkerStream {
    pub fn new(progress:TalkerProgress,width:usize,chunk:usize,initial:usize,align:bool)->Result<Self> {
        Self::new_with_ramp(progress,width,chunk,initial,align,Vec::new())
    }
    pub fn new_with_ramp(progress:TalkerProgress,width:usize,chunk:usize,initial:usize,align:bool,ramp:Vec<usize>)->Result<Self> {
        if width==0 {return Err("codec width must be positive".into());}
        let chunks=if !ramp.is_empty() {
            TalkerChunker::Eager(EagerRampChunks::new(chunk, ramp)?)
        } else {
            TalkerChunker::Deferred(omni_flow_llm_engine::emission::RowChunks::new(chunk,initial,align).map_err(|e|e.to_string())?)
        };
        Ok(Self {progress,width,finished:false,chunks})
    }
    pub fn accept(&mut self,rows:Vec<Vec<i64>>)->Result<Vec<CodecFrame>> {
        if self.finished {return Err("Talker codec stream already finished".into());}
        if rows.iter().any(|row|row.len()!=self.width) {return Err("codec row width changed".into());}
        self.progress.accept_model_rows(rows.len())?;
        let valid=rows.into_iter().filter(|row|row.iter().all(|code|*code>=0)).collect();
        let chunks=match &mut self.chunks {
            TalkerChunker::Deferred(c)=>c.push(valid,false).map_err(|e|e.to_string())?,
            TalkerChunker::Eager(c)=>c.push(valid,false)?,
        };
        self.frames(chunks)
    }
    pub fn finish(&mut self)->Result<Vec<CodecFrame>> {
        if self.finished {return Err("Talker codec stream already finished".into());}
        let chunks=match &mut self.chunks {
            TalkerChunker::Deferred(c)=>c.push(Vec::new(),true).map_err(|e|e.to_string())?,
            TalkerChunker::Eager(c)=>c.push(Vec::new(),true)?,
        };
        self.finished=true;
        if chunks.is_empty() && self.progress.output_sequence==0 {return Err("Talker generation finished without audio codes".into());}
        if self.progress.output_sequence==0 && chunks.iter().all(|c| c.rows.is_empty()) {
            return Err("Talker generation finished without audio codes".into());
        }
        self.frames(chunks)
    }
    fn frames(&mut self,chunks:Vec<omni_flow_llm_engine::emission::RowChunk<Vec<i64>>>)->Result<Vec<CodecFrame>> {
        chunks.into_iter().map(|chunk|Ok(CodecFrame {progress:self.progress.emit_codec_rows(chunk.rows.len())?,
            codes:chunk.rows,final_frame:chunk.final_chunk})).collect()
    }
    pub fn pending_frames(&self)->usize {
        match &self.chunks {
            TalkerChunker::Deferred(c)=>c.pending_rows(),
            TalkerChunker::Eager(c)=>c.pending_rows(),
        }
    }
}
#[derive(Debug,PartialEq,Eq)]
pub struct CodecFrame {pub progress:CodecProgress,pub codes:Vec<Vec<i64>>,pub final_frame:bool}

#[derive(Clone,Debug,serde::Serialize,Deserialize,PartialEq,Eq)]
pub struct UserPrefix {pub thinker_end:usize,pub talker_end:usize,pub position_end:i64}
#[derive(Clone,Debug,Default,Deserialize)]
pub struct RetainedTalker {pub total_len:usize,pub user_prefixes:Vec<UserPrefix>}
impl RetainedTalker {
    pub fn clipped(&self,input_start:Option<usize>)->Self {
        Self {total_len:self.total_len,user_prefixes:self.user_prefixes.iter().filter(|p|
            input_start.is_none_or(|end|p.thinker_end<=end) && p.talker_end<=self.total_len).cloned().collect()}
    }
    pub fn last(&self)->UserPrefix {self.user_prefixes.last().cloned().unwrap_or(UserPrefix {thinker_end:0,talker_end:0,position_end:0})}
}
#[derive(Clone,Deserialize)]
pub struct TalkerTokens {
    pub im_start:i64,pub im_end:i64,pub user:i64,pub system:i64,pub assistant:i64,
    pub modalities:Vec<i64>,pub tts_pad:i64,pub tts_bos:i64,
    pub codec_nothink:i64,pub codec_think_bos:i64,pub codec_think_eos:i64,
    pub codec_pad:i64,pub codec_bos:i64,pub codec_eos:i64,
}
/// Layout rows reference original hidden rows rather than copying dense model
/// data in business code. The native tensor adapter owns source/destination IO.
#[derive(Debug,PartialEq,Eq)]
pub struct TalkerPromptRow {
    pub position:[i64;3],pub thinker_id:i64,pub codec_id:i64,pub mode:i32,
    pub hidden_row:Option<usize>,pub content_id:u64,
}
#[derive(Debug)]
pub struct TalkerPrompt {
    pub rows:Vec<TalkerPromptRow>,pub trailing_text:Vec<i64>,pub user_prefixes:Vec<UserPrefix>,
    pub truncate_to:Option<usize>,
}
impl TalkerTokens {
    pub fn prompt(&self,ids:&[i64],positions:&[[i64;3]],content:&[u64],generated:&[i64],
        prompt_start:usize,history:&RetainedTalker,speaker:i64)->Result<TalkerPrompt> {
        if ids.is_empty() || positions.len()!=ids.len() || content.len()!=ids.len() {
            return Err("Talker prompt field row coverage differs".into());
        }
        let generated_end=generated.iter().rposition(|id|*id!=self.im_end).map_or(0,|i|i+1);
        if generated_end==0 {return Err("Thinker output contains no Talker text token".into());}
        let mut all=ids.to_vec();all.extend_from_slice(&generated[..generated_end]);
        let mut starts=ids.iter().enumerate().filter_map(|(i,id)|(*id==self.im_start).then_some(i)).collect::<Vec<_>>();
        starts.push(ids.len());
        let boundary=history.last();let mut cursor=boundary.position_end;let mut talker_end=boundary.talker_end;
        let mut rows=Vec::new();let mut prefixes=history.user_prefixes.clone();let mut trailing=None;
        for pair in starts.windows(2) {
            let (start,end)=(pair[0],pair[1]);
            if start+1>=end {return Err("chat segment has no role token".into());}
            let role=ids[start+1];
            if role==self.system {continue;}
            if role==self.user {
                let mut next=cursor;
                for i in start..end {
                    let mut position=[0;3];
                    for axis in 0..3 {
                        position[axis]=positions[i][axis].checked_sub(positions[start][axis])
                            .and_then(|v|v.checked_add(cursor)).ok_or("Talker prompt position overflow")?;
                        next=next.max(position[axis].checked_add(1).ok_or("Talker prompt position overflow")?);
                    }
                    let hidden=self.modalities.contains(&ids[i]);
                    rows.push(TalkerPromptRow {position,thinker_id:ids[i],codec_id:0,mode:i32::from(hidden),
                        hidden_row:hidden.then_some(i),content_id:content[i]});
                }
                cursor=next;talker_end=talker_end.checked_add(end-start).ok_or("Talker prompt length overflow")?;
                prefixes.push(UserPrefix {thinker_end:prompt_start.checked_add(end).ok_or("Thinker prefix overflow")?,talker_end,position_end:cursor});
            }else if role==self.assistant && end==ids.len() {
                if all.len()-start<4 {return Err("assistant segment is shorter than four tokens".into());}
                let text=[all[start],all[start+1],all[start+2],self.tts_pad,self.tts_pad,self.tts_pad,self.tts_pad,self.tts_bos,all[start+3]];
                let codecs=[0,0,0,self.codec_nothink,self.codec_think_bos,self.codec_think_eos,speaker,self.codec_pad,self.codec_bos];
                for i in 0..9 {
                    rows.push(TalkerPromptRow {position:[cursor.checked_add(i as i64).ok_or("Talker prompt position overflow")?;3],
                        thinker_id:text[i],codec_id:codecs[i],mode:if i<3 {0}else{2},hidden_row:None,content_id:0});
                }
                trailing=Some(all[start+4..].to_vec());
            }
        }
        let trailing_text=trailing.ok_or("Talker input has no current assistant segment")?;
        Ok(TalkerPrompt {rows,trailing_text,user_prefixes:prefixes,truncate_to:(history.total_len>0).then_some(boundary.talker_end)})
    }
    pub fn sampling(&self,source:&serde_json::Map<String,Value>,budget:usize)->Result<serde_json::Map<String,Value>> {
        let mut sampling=source.clone();
        if let Some(seed)=sampling.remove("seed").filter(|seed|!seed.is_null()) {
            sampling.insert("sampling_seed".into(),json!(bridge_integer(&seed)?));
        }
        for (name,value) in [("temperature",json!(0.9)),("top_p",json!(1.0)),("top_k",json!(50)),("repetition_penalty",json!(1.05))] {
            sampling.entry(name).or_insert(value);
        }
        sampling.insert("max_new_tokens".into(),budget.into());
        sampling.insert("stop_token_ids".into(),json!([self.codec_eos]));Ok(sampling)
    }
}

/// Sequenced launch accumulation, separate from committed decode counters.
/// Retained by the caller's native request owner; dropping it on cancellation
/// releases business values, while that owner still drains all physical IO.
pub struct TalkerLaunch {
    next:usize,started:bool,launch_pending:bool,closed:bool,
    pending:Vec<i64>,text_count:usize,minimum:usize,incremental:bool,eos:i64,
}
#[derive(Debug,PartialEq,Eq)]
pub enum TalkerInput {Wait,Launch {tokens:Vec<i64>,text_count:usize},Continue {tokens:Vec<i64>}}
impl TalkerLaunch {
    pub fn new(minimum:usize,incremental:bool,eos:i64)->Result<Self> {
        if minimum==0 || eos<0 {return Err("invalid Talker launch contract".into());}
        Ok(Self {next:0,started:false,launch_pending:false,closed:false,pending:Vec::new(),text_count:0,minimum,incremental,eos})
    }
    pub fn accept(&mut self,sequence:usize,tokens:&[i64],final_frame:bool)->Result<TalkerInput> {
        if self.closed || self.launch_pending {return Err("Talker bridge is closed or launch has not committed".into());}
        if sequence!=self.next {return Err("Talker bridge sequence gap".into());}
        if tokens.iter().any(|id|*id<0) {return Err("negative Thinker token".into());}
        let next=self.next.checked_add(1).ok_or("Talker bridge sequence overflow")?;
        let input=if self.started {
            if tokens.is_empty() && !final_frame {TalkerInput::Wait}
            else {TalkerInput::Continue {tokens:tokens.iter().copied().filter(|id|*id!=self.eos).collect()}}
        }else {
            let count=self.text_count.checked_add(tokens.iter().filter(|id|**id!=self.eos).count()).ok_or("Talker text count overflow")?;
            if final_frame && self.pending.is_empty() && tokens.is_empty() {return Err("Talker cannot start from an empty final bridge".into());}
            self.text_count=count;self.pending.extend_from_slice(tokens);
            if !final_frame && (!self.incremental || self.text_count<self.minimum) {TalkerInput::Wait}
            else {
                self.launch_pending=true;
                TalkerInput::Launch {tokens:self.pending.clone(),text_count:self.text_count}
            }
        };
        self.next=next;self.closed=final_frame;Ok(input)
    }
    pub fn commit_prompt(&mut self)->Result<()> {
        if !self.launch_pending || self.started {return Err("Talker prompt has no pending launch".into());}
        self.started=true;self.launch_pending=false;self.pending.clear();Ok(())
    }
}

/// Metadata-only row slice on either `omni.tensor-meta/v1` or `omni.allocation-info/v1`
/// without copying tensor data or creating a new MM allocation.
fn slice_graph_tensor_rows(item: &Value, start: usize, rows: usize) -> Result<Value> {
    let tag = item["__omni_transport_adapter_v1__"]
        .as_str()
        .ok_or("missing tensor transport adapter tag")?;
    if tag == "omni.tensor-meta/v1" {
        return omni_flow_llm_engine::assembly_fields::graph_row_slice(item, start, rows)
            .map_err(|e| e.to_string());
    }
    if tag != "omni.allocation-info/v1" {
        return Err(format!("unsupported tensor adapter tag: {tag}"));
    }
    let mut out = item.clone();
    let value = &mut out["value"];
    let shape: Vec<usize> = serde_json::from_value(value["shape"].clone()).map_err(|e| e.to_string())?;
    let total = *shape.first().ok_or("tensor shape has no row axis")?;
    if start.checked_add(rows).is_none_or(|end| end > total) {
        return Err("tensor row slice out of bounds".into());
    }
    if value["source"].is_null() {
        let data = value["value"].as_array().ok_or("inline tensor value absent")?;
        if data.len() != total {
            return Err("inline tensor row count mismatch".into());
        }
        value["value"] = json!(&data[start..start + rows]);
    } else {
        let mut view: omni_flow_data_flow_v2::tmp_param::TensorSpec =
            serde_json::from_value(value["source"]["view"].clone()).map_err(|e| e.to_string())?;
        if view.shape != shape {
            return Err("tensor view shape differs from allocation shape".into());
        }
        let strides = view.strides().map_err(|e| e.to_string())?;
        let shift = if rows == 0 {
            0
        } else {
            start
                .checked_mul(strides[0])
                .and_then(|n| n.checked_mul(view.element_bytes()))
                .ok_or("tensor view offset overflow")?
        };
        view.offset = view.offset.checked_add(shift).ok_or("tensor view offset overflow")?;
        view.shape[0] = rows;
        view.strides = strides;
        value["source"]["view"] = serde_json::to_value(view).map_err(|e| e.to_string())?;
    }
    value["shape"][0] = json!(rows);
    Ok(out)
}

impl TalkerPrompt {
    /// Packed initial input for the shared raw-prompt assembler. Large model
    /// tensors come from the native MM projection; only IDs/layout use JSON.
    pub async fn prepare_input(self,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,
        request:String,session:String,hidden:omni_flow_data_flow_v2::sdk::metadata::MetaInfo,
        talker_width:usize,pad:i64,binding:String,output:String)->Result<serde_json::Map<String,Value>> {
        self.prepare_input_with_options(resources,request,session,hidden,talker_width,pad,binding,output,false,None,true).await
    }
    pub async fn prepare_input_with_mode(self,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,
        request:String,session:String,hidden:omni_flow_data_flow_v2::sdk::metadata::MetaInfo,
        talker_width:usize,pad:i64,binding:String,output:String,sparse_conditioning:bool)->Result<serde_json::Map<String,Value>> {
        self.prepare_input_with_options(resources,request,session,hidden,talker_width,pad,binding,output,sparse_conditioning,None,true).await
    }

    /// Zero-copy sparse conditioning path: when `raw_hidden_item` carries an original
    /// DataFlow V2 tensor descriptor and `sparse_conditioning` is enabled, emit exact
    /// contiguous `graph_row_slice` views directly into `qwen3_omni_talker_thinker_hidden_src`
    /// (with `modality_count=0`, skipping the unused all-zero `modality_emb` and skipping
    /// the D2H -> CPU `select_dense_rows` -> SHM `concatenate_rows` roundtrip).
    /// Falls back cleanly to `project_conditioning_named` whenever `sparse_conditioning`
    /// is false or `raw_hidden_item` is absent/inline.
    pub async fn prepare_input_with_options(self,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,
        request:String,session:String,hidden:omni_flow_data_flow_v2::sdk::metadata::MetaInfo,
        talker_width:usize,pad:i64,binding:String,output:String,sparse_conditioning:bool,
        raw_hidden_item:Option<Value>,emit_history_metadata:bool)->Result<serde_json::Map<String,Value>> {
        let has_hidden=self.rows.iter().any(|row|row.hidden_row.is_some());
        let skip_dense=sparse_conditioning && !has_hidden;
        let can_zero_copy = sparse_conditioning
            && has_hidden
            && raw_hidden_item.as_ref().is_some_and(|item| {
                item.get("__omni_transport_adapter_v1__").and_then(Value::as_str).is_some()
                    && !item["value"]["source"].is_null()
            });
        if can_zero_copy {
            let item = raw_hidden_item.unwrap();
            let hidden_rows = hidden.allocation.shape.first().copied().unwrap_or(0);
            if let Some(fields) = self.build_zero_copy_fields(pad, &binding, &output, &item, hidden_rows, emit_history_metadata)? {
                return Ok(fields);
            }
        }
        let (prompt,mut fields)=omni_native_runtime::task::submit_business_cpu(move|| {
            let fields=self.input_fields_with_mode(pad,&binding,&output,skip_dense,emit_history_metadata)?;
            Ok::<_,String>((self,fields))
        }).map_err(|e|e.to_string())?.await.ok_or("prompt worker stopped")??;
        if !skip_dense {
            let hidden_field="qwen3_omni_talker_thinker_hidden";
            let dense=prompt.project_conditioning_named(&resources,request,session,hidden,talker_width,hidden_field).await?;
            fields.extend(dense);
        }
        Ok(fields)
    }

    fn build_zero_copy_fields(
        &self,
        pad: i64,
        binding: &str,
        output: &str,
        raw_hidden_item: &Value,
        hidden_total_rows: usize,
        emit_history_metadata: bool,
    ) -> Result<Option<serde_json::Map<String, Value>>> {
        // Group contiguous hidden runs: for each run (talker_offset, src_start, len),
        // slice the original Thinker hidden tensor descriptor via `graph_row_slice`
        // (zero copy, zero MM RPC, zero CPU allocation) and pass alongside exact
        // per-row source indices in `qwen3_omni_talker_hidden_row_idx` (or packed
        // spans via direct `qwen3_omni_talker_thinker_hidden` when single-run).
        // Validate tensor shape before slicing.
        let shape = raw_hidden_item["value"]["shape"].as_array().ok_or("hidden tensor shape absent")?;
        if shape.len() != 2 {
            return Ok(None);
        }
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        let mut idx = 0usize;
        while idx < self.rows.len() {
            if let Some(src_start) = self.rows[idx].hidden_row {
                if src_start >= hidden_total_rows {
                    return Err("Talker hidden row index exceeds Thinker hidden rows".into());
                }
                let t_start = idx;
                let mut len = 1usize;
                while idx + len < self.rows.len() {
                    if self.rows[idx + len].hidden_row == Some(src_start + len)
                        && src_start + len < hidden_total_rows
                    {
                        len += 1;
                    } else {
                        break;
                    }
                }
                runs.push((t_start, src_start, len));
                idx += len;
            } else {
                idx += 1;
            }
        }
        if runs.is_empty() {
            return Ok(None);
        }
        // Build the contiguous minimal span [min_src..max_src_end] from the original
        // Thinker hidden tensor descriptor via metadata-only view offset adjustment
        // (supports both omni.tensor-meta/v1 and omni.allocation-info/v1 tags).
        let min_src = runs.iter().map(|r| r.1).min().unwrap();
        let max_src_end = runs.iter().map(|r| r.1 + r.2).max().unwrap();
        let span_len = max_src_end - min_src;
        let sliced = slice_graph_tensor_rows(raw_hidden_item, min_src, span_len)?;
        // Emit base Talker prompt fields with modality_count=0 (NO unused all-zero modality_emb!),
        // plus explicit hash_ids so content identity matches `input_hashes` identically.
        let mut fields = self.input_fields_with_mode(pad, binding, output, true, emit_history_metadata)?;
        let rows = self.rows.len();
        // Per-row relative index into `sliced` (-1 for non-hidden rows).
        // Passed alongside the borrowed `qwen3_omni_talker_thinker_hidden_raw` descriptor
        // via generic `passthrough_inputs` (zero D2H/CPU concat, zero all-zero modality_emb).
        // Talker GPU model populates `qwen3_omni_talker_thinker_hidden` via `torch.index_select`.
        let rel_indices: Vec<Vec<i32>> = self.rows.iter().map(|row| {
            match row.hidden_row {
                Some(src) => vec![i32::try_from(src - min_src).unwrap_or(-1)],
                None => vec![-1],
            }
        }).collect();
        fields.insert(
            "qwen3_omni_talker_hidden_row_idx".into(),
            json!([{"__omni_transport_adapter_v1__":"omni.allocation-info/v1",
                "value":{"shape":[rows,1],"dtype":"torch.int32","device":"cpu","value":rel_indices,"source":null,"is_tensor":true}}]),
        );
        fields.insert("qwen3_omni_talker_thinker_hidden_raw".into(), Value::Array(vec![sliced]));
        Ok(Some(fields))
    }
    fn input_fields(&self,pad:i64,binding:&str,output:&str)->Result<serde_json::Map<String,Value>> {
        self.input_fields_with_mode(pad,binding,output,false,true)
    }
    fn input_fields_with_mode(&self,pad:i64,binding:&str,output:&str,skip_dense:bool,emit_history_metadata:bool)->Result<serde_json::Map<String,Value>> {
        use omni_flow_data_flow_v2::sdk::graph_output;
        if self.rows.is_empty() || pad<0 {return Err("Talker prompt requires rows and a valid logical PAD".into());}
        let rows=self.rows.len();
        let mut raw=if skip_dense {
            json!({"full_text_ids":vec![pad;rows],
                "modality_count":0,
                "request_step":if emit_history_metadata {json!(self.truncate_to)} else {json!(self.truncate_to.unwrap_or(0))},
            }).as_object().unwrap().clone()
        } else {
            let hash=self.input_hashes(binding,output)?;
            json!({"full_text_ids":vec![pad;rows],
                "modality_offset":0,"modality_source_length":rows,"pad_token_id":vec![pad;rows],
                "hash_id":hash,"modality_count":1,
                "request_step":if emit_history_metadata {json!(self.truncate_to)} else {json!(self.truncate_to.unwrap_or(0))},
            }).as_object().unwrap().clone()
        };
        if emit_history_metadata {
            raw.insert("talker_history_metadata".into(),json!(json!({"user_prefixes":self.user_prefixes}).to_string()));
        }
        let mut fields=graph_output::fields(raw).map_err(|e|e.to_string())?;
        if emit_history_metadata {
            if let Some(end)=self.truncate_to.filter(|end|*end>0 && self.user_prefixes.iter().any(|prefix|prefix.talker_end==*end)) {
            fields.insert("kv_clip_source_len".into(),json!([graph_output::value(json!(end)).map_err(|e|e.to_string())?]));
            }
        }
        for (name,dtype,width,value) in [
            ("qwen3_omni_talker_mrope_positions","torch.int64",3,json!(self.rows.iter().map(|row|row.position).collect::<Vec<_>>())),
            ("qwen3_omni_talker_thinker_token_ids","torch.int32",1,json!(self.rows.iter().map(|row|vec![row.thinker_id]).collect::<Vec<_>>())),
            ("qwen3_omni_talker_codec_token_ids","torch.int32",1,json!(self.rows.iter().map(|row|vec![row.codec_id]).collect::<Vec<_>>())),
            ("qwen3_omni_talker_input_mode","torch.int32",1,json!(self.rows.iter().map(|row|vec![row.mode]).collect::<Vec<_>>())),
        ] {
            fields.insert(name.into(),json!([{"__omni_transport_adapter_v1__":"omni.allocation-info/v1",
                "value":{"shape":[rows,width],"dtype":dtype,"device":"cpu","value":value,"source":null,"is_tensor":true}}]));
        }
        // Sources above are ordinary graph inputs; no identity/hash/metadata
        // write happens outside the shared history preparation and publisher.
        Ok(fields)
    }
    /// Materialize only the two dense conditioning tensors through original MM
    /// grants. Row indices and a typed empty tensor replace hidden/zero JSON.
    pub async fn project_conditioning(&self,resources:&omni_flow_data_flow_v2::sdk::output::OutputBridge,
        request:String,session:String,hidden:omni_flow_data_flow_v2::sdk::metadata::MetaInfo,
        talker_width:usize)->Result<serde_json::Map<String,Value>> {
        self.project_conditioning_named(resources,request,session,hidden,talker_width,"qwen3_omni_talker_thinker_hidden").await
    }
    pub async fn project_conditioning_named(&self,resources:&omni_flow_data_flow_v2::sdk::output::OutputBridge,
        request:String,session:String,hidden:omni_flow_data_flow_v2::sdk::metadata::MetaInfo,
        talker_width:usize,hidden_field:&str)->Result<serde_json::Map<String,Value>> {
        use omni_flow_data_flow_v2::{sdk::{metadata::MetaInfo,output::ConcatenateRows},weight_share::Dtype};
        let allocation=&hidden.allocation;
        if !allocation.is_tensor || allocation.shape.len()!=2 || allocation.shape[1]==0 || talker_width==0 {
            return Err("Talker conditioning requires matrix hidden states and nonzero output width".into());
        }
        let dtype=allocation.dtype.clone();
        let zero:MetaInfo=serde_json::from_value(json!({"shape":[0,talker_width],"dtype":dtype,
            "device":"cpu","value":[],"source":null,"is_tensor":true})).map_err(|e|e.to_string())?;
        let hidden_name=hidden_field.to_owned();
        let embedding_name="modality_emb".to_owned();
        resources.concatenate_rows(ConcatenateRows {shapes:Default::default(),version:1,operation:"concatenate_rows".into(),request,session:Some(session),
            fields:BTreeMap::from([(hidden_name.clone(),vec![hidden]),(embedding_name.clone(),vec![zero])]),
            dtypes:BTreeMap::from([(hidden_name.clone(),Dtype::Bf16),(embedding_name.clone(),Dtype::Bf16)]),
            row_selection:BTreeMap::from([(hidden_name,self.rows.iter().map(|row|row.hidden_row).collect()),
                (embedding_name,vec![None;self.rows.len()])])}).await.map_err(|e|e.to_string())
    }
    /// Model input identities match the previous packed-row BLAKE2b contract.
    /// These are input hash IDs; content-page identities remain in LLM engine.
    pub fn input_hashes(&self,binding:&str,output:&str)->Result<Vec<i64>> {
        use blake2::{Blake2bVar,digest::{Update,VariableOutput}};
        if binding.is_empty() || output.is_empty() {return Err("content reference requires binding and output contract".into());}
        let domain=serde_json::to_vec(&[binding,output]).map_err(|e|e.to_string())?;
        self.rows.iter().map(|row| {
            let mut hash=Blake2bVar::new(4).unwrap();
            for position in row.position {hash.update(&position.to_le_bytes());}
            hash.update(&i32::try_from(row.thinker_id).map_err(|_|"Thinker ID exceeds int32")?.to_le_bytes());
            hash.update(&i32::try_from(row.codec_id).map_err(|_|"codec ID exceeds int32")?.to_le_bytes());
            hash.update(&row.mode.to_le_bytes());
            if row.mode==1 {hash.update(&domain);hash.update(&row.content_id.to_le_bytes());}
            let mut digest=[0;4];hash.finalize_variable(&mut digest).unwrap();
            Ok(i64::from(u32::from_le_bytes(digest)&0x7fff_ffff))
        }).collect()
    }
}

#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TalkerConfig {
    pub tokens:TalkerTokens,pub speakers:BTreeMap<String,i64>,pub default_speaker:String,
    pub thinker_width:usize,pub talker_width:usize,pub code_width:usize,
    pub minimum_text:usize,pub incremental:bool,pub chunk:usize,pub initial_chunk:usize,
    #[serde(default)] pub codec_chunk_ramp:Vec<usize>,
    #[serde(default)] pub sparse_conditioning:bool,
    #[serde(default="default_true")] pub emit_history_metadata:bool,
}
struct TalkerGeneration {
    request:Value,launch:TalkerLaunch,initial:Option<Value>,hidden:Option<RetainedPrompt>,stream:Option<TalkerStream>,
}
struct RetainedPrompt {fields:Value,lease:omni_flow_data_flow_v2::sdk::input::InputLease}
struct TalkerSegment {generation:String,request:Value,final_frame:bool,extra:Value,
    retained:Option<omni_flow_data_flow_v2::sdk::input::InputLease>}
#[derive(Default)]
struct TalkerStates {generations:BTreeMap<String,TalkerGeneration>,segments:BTreeMap<String,TalkerSegment>}
#[derive(Clone)]
pub struct TalkerService {
    config:Arc<TalkerConfig>,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,
    inputs:omni_flow_data_flow_v2::sdk::input::InputBridge,
    states:Arc<std::sync::Mutex<TalkerStates>>,
}
struct TalkerPrepared {
    activation:String,generation:String,state:TalkerGeneration,fields:serde_json::Map<String,Value>,
    prompt:Option<TalkerPrompt>,hidden:Option<omni_flow_data_flow_v2::sdk::metadata::MetaInfo>,
    raw_hidden_item:Option<Value>,
    reference:Option<Value>,deferred:bool,
}
fn bridge_object(value:Value)->Result<Value> {
    let value=if let Value::String(text)=value {serde_json::from_str(&text).map_err(|e|e.to_string())?}else{value};
    if value.is_null(){Ok(json!({}))}else if value.is_object(){Ok(value)}else{Err("bridge metadata must be an object".into())}
}
fn talker_input_fields(input:Value)->Result<serde_json::Map<String,Value>> {
    let mut fields=match input["kind"].as_str() {
        Some("mapping")=>input["value"].as_object().cloned().ok_or("invalid mapping input")?,
        Some("grouped")=>{
            let mut fields=serde_json::Map::new();
            for group in input["value"]["groups"].as_array().ok_or("invalid grouped input")? {
                for (name,value) in group.as_object().ok_or("invalid input group")? {
                    if fields.insert(name.clone(),value.clone()).is_some(){return Err("duplicate Talker input".into());}
                }
            }
            if let Some(extras)=input["value"]["extras"].as_object(){for (name,value) in extras {
                if fields.insert(name.clone(),value.clone()).is_some(){return Err("duplicate Talker input".into());}
            }}fields
        },_=>return Err("invalid graph input kind".into()),
    };
    for value in fields.values_mut() {
        while value.as_array().is_some_and(|items|items.len()==1 && items[0].is_array()) {*value=value[0].clone();}
    }
    Ok(fields)
}
impl TalkerService {
    pub fn new(config:TalkerConfig,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,
        inputs:omni_flow_data_flow_v2::sdk::input::InputBridge)->Result<Self> {
        if config.thinker_width==0 || config.talker_width==0 || config.code_width==0 || config.chunk==0
            || config.minimum_text<1 || !config.speakers.contains_key(&config.default_speaker.to_lowercase()) {
            return Err("invalid Talker startup layout or speaker".into());
        }
        Ok(Self {config:Arc::new(config),resources,inputs,states:Default::default()})
    }
    fn stage(&self,activation:String,request:Value,input:Value,hidden:Option<RetainedPrompt>)->Result<TalkerPrepared> {
        self.stage_with_unretained(activation,request,input,hidden,None)
    }
    fn stage_with_unretained(&self,activation:String,request:Value,input:Value,hidden:Option<RetainedPrompt>,unretained_hidden:Option<Value>)->Result<TalkerPrepared> {
        let config=&self.config;
        let generation=input["bridge_generation_id"].as_str().filter(|s|!s.is_empty()).ok_or("bridge generation absent")?.to_owned();
        let sequence=usize::try_from(bridge_integer(&input["bridge_sequence_no"])?).map_err(|e|e.to_string())?;
        let final_frame=input["bridge_is_final"].as_bool().ok_or("bridge_is_final must be boolean")?;
        let extra=bridge_object(input["talker_input_extra_infos"].clone())?;
        let sampling=bridge_object(input["talker_sampling_params"].clone())?;
        let maximum=usize::try_from(bridge_integer(&input["talker_max_new_tokens"])?).map_err(|e|e.to_string())?;
        if maximum==0{return Err("Talker max_new_tokens must be positive".into());}
        let tokens=if input["talker_input_ids"].is_null(){vec![]}else{serde_json::from_value::<Vec<i64>>(input["talker_input_ids"].clone()).map_err(|e|e.to_string())?};
        let mut state={
            let mut states=self.states.lock().unwrap();
            if states.segments.contains_key(&activation) || states.segments.values().any(|segment|segment.generation==generation) {
                return Err("Talker activations require original session admission serialization".into());
            }
            if states.generations.get(&generation).is_some_and(|state|state.request!=request) {
                return Err("Talker generation changed graph request".into());
            }
            if hidden.is_some() && states.generations.contains_key(&generation) {
                return Err("Talker initial hidden input cannot be repeated".into());
            }
            if !states.generations.contains_key(&generation) && sequence!=0 {return Err("Talker initial sequence must be zero".into());}
            let state=states.generations.remove(&generation).unwrap_or(TalkerGeneration {request:request.clone(),
                launch:TalkerLaunch::new(config.minimum_text,config.incremental,config.tokens.im_end)?,
                initial:Some(input.clone()),hidden,stream:None});
            states.segments.insert(activation.clone(),TalkerSegment {generation:generation.clone(),request:request.clone(),final_frame,extra:extra.clone(),
                retained:state.hidden.as_ref().map(|hidden|hidden.lease.clone())});
            state
        };
        let action=state.launch.accept(sequence,&tokens,final_frame)?;
        let mut prepared=TalkerPrepared {activation,generation: generation.clone(),state,fields:Default::default(),prompt:None,hidden:None,raw_hidden_item:None,reference:None,deferred:false};
        let trailing=match action {
            TalkerInput::Wait=>{prepared.deferred=true;return Ok(prepared);},
            TalkerInput::Launch {tokens,text_count}=>{
                let initial=prepared.state.initial.as_ref().ok_or("Talker initial prompt absent")?;
                let ids:Vec<i64>=serde_json::from_value(initial["talker_prompt_ids"].clone()).map_err(|e|e.to_string())?;
                let positions:Vec<[i64;3]>=serde_json::from_value(initial["talker_prompt_mrope_positions"].clone()).map_err(|e|e.to_string())?;
                let reference=bridge_object(initial["talker_prompt_content"].clone())?;
                let content:Vec<u64>=serde_json::from_value(reference["ids"].clone()).map_err(|e|e.to_string())?;
                let history=bridge_object(initial["talker_history"].clone())?;
                let history=RetainedTalker {total_len:history["total_len"].as_u64().unwrap_or(0) as usize,
                    user_prefixes:serde_json::from_value(history.get("user_prefixes").cloned().unwrap_or(json!([]))).map_err(|e|e.to_string())?};
                let start=usize::try_from(bridge_integer(&initial["talker_prompt_start_len"])?).map_err(|e|e.to_string())?;
                let speaker=extra.get("speaker").and_then(Value::as_str).unwrap_or(&config.default_speaker).to_lowercase();
                let speaker=*config.speakers.get(&speaker).ok_or("unknown Talker speaker")?;
                let prompt=config.tokens.prompt(&ids,&positions,&content,&tokens,start,&history,speaker)?;
                let mut next=prompt.rows.last().ok_or("empty Talker prompt")?.position;
                for axis in &mut next {*axis=axis.checked_add(1).ok_or("Talker position overflow")?;}
                let history_len=history.last().talker_end.checked_add(prompt.rows.len()).ok_or("Talker history overflow")?;
                let progress=TalkerProgress::new(history_len,next,text_count,maximum)?;
                let chunk=usize::try_from(bridge_integer(extra.get("codec_chunk_frames").unwrap_or(&json!(config.chunk)))?.max(1))
                    .map_err(|e|e.to_string())?;
                let initial=omni_flow_llm_engine::emission::request_initial_codec_chunk(&extra,config.initial_chunk);
                let ramp:Vec<usize>=extra.get("codec_chunk_ramp")
                    .and_then(Value::as_array)
                    .map(|arr|arr.iter().filter_map(|v|v.as_u64().and_then(|n|usize::try_from(n).ok()).filter(|&n|n>0)).collect())
                    .unwrap_or_else(||config.codec_chunk_ramp.clone());
                prepared.state.stream=Some(TalkerStream::new_with_ramp(progress,config.code_width,chunk,initial,false,ramp)?);
                let has_hidden_rows=prompt.rows.iter().any(|row|row.hidden_row.is_some());
                let hidden_source_parts = prepared.state.hidden.as_ref()
                    .and_then(|hidden| hidden.fields.as_array())
                    .or_else(|| unretained_hidden.as_ref().and_then(Value::as_array));
                let hidden:omni_flow_data_flow_v2::sdk::metadata::MetaInfo=if let Some(parts)=hidden_source_parts.filter(|parts|parts.len()==1 && parts[0]["value"]["is_tensor"]==true) {
                    let h:omni_flow_data_flow_v2::sdk::metadata::MetaInfo=serde_json::from_value(parts[0]["value"].clone()).map_err(|e|e.to_string())?;
                    if h.allocation.shape!=[ids.len(),config.thinker_width] {return Err("Talker hidden row/width mismatch".into());}
                    prepared.raw_hidden_item = Some(parts[0].clone());
                    h
                } else if !has_hidden_rows {
                    serde_json::from_value(json!({"shape":[0,config.thinker_width],"dtype":"torch.bfloat16",
                        "device":"cpu","value":[],"source":null,"is_tensor":true})).map_err(|e|e.to_string())?
                } else {
                    return Err("Talker requires one dense prompt hidden tensor".into());
                };
                prepared.hidden=Some(hidden);prepared.reference=Some(reference);
                let trailing=prompt.trailing_text.clone();prepared.prompt=Some(prompt);trailing
            },
            TalkerInput::Continue {tokens}=>{
                prepared.state.stream.as_mut().ok_or("Talker continuation has no committed stream")?.progress.continue_text(tokens.len(),maximum)?;
                tokens
            },
        };
        let initial=prepared.prompt.is_some();
        let progress=&prepared.state.stream.as_ref().unwrap().progress;
        let budget=progress.segment_budget(trailing.len()+usize::from(initial),initial,final_frame);
        let sampling=config.tokens.sampling(sampling.as_object().unwrap(),budget)?;
        let mut extra=extra.as_object().unwrap().clone();
        // Explicit business generation boundary for multi-segment continuations.
        // Single-shot continuous-stream activations (initial && final_frame) own
        // the entire utterance in one execution and do not require held KV sampling state.
        if !(initial && final_frame) {
            if extra.insert("generation_sampling".into(),json!({"kind":if initial {"start"}else{"continue"},"scope":generation})).is_some() {
                return Err("generation sampling boundary is derived by the business owner".into());
            }
        }
        let live_stream_path=extra.remove("talker_live_stream_path");
        let model=extra.entry("omni_flow").or_insert_with(||json!({})).as_object_mut().ok_or("model metadata must be an object")?;
        for (name,value) in [("qwen3_omni_talker_mrope_decode_base",json!(progress.next_mrope)),
            ("talker_input_ids",json!(trailing)),("bridge_sequence_no",json!(sequence)),
            ("bridge_is_final",json!(final_frame)),("bridge_generation_id",json!(generation))] {
            if model.insert(name.into(),value).is_some(){return Err("Talker request attempts to replace derived model metadata".into());}
        }
        if let Some(path)=live_stream_path {
            if path.is_string() {
                model.insert("talker_live_stream_path".into(), path);
            }
        }
        prepared.fields=omni_flow_data_flow_v2::sdk::graph_output::fields(json!({"max_new_tokens":budget,
            "sampling_params":serde_json::to_string(&sampling).map_err(|e|e.to_string())?,
            "input_extra_infos":Value::Object(extra).to_string()}).as_object().unwrap().clone()).map_err(|e|e.to_string())?;
        if !initial {prepared.fields.extend(omni_flow_data_flow_v2::sdk::graph_output::fields(
            json!({"prefill_len":progress.history_len,"kv_prefix_len":progress.history_len.saturating_sub(1)})
            .as_object().unwrap().clone()).map_err(|e|e.to_string())?);}
        Ok(prepared)
    }
    fn output(&self,activation:&str,values:Value)->Result<omni_flow_llm_engine::assembly_fields::BusinessReply> {
        use omni_flow_data_flow_v2::{sdk::graph_output,weight_share::Dtype};
        let mut states=self.states.lock().unwrap();let TalkerStates {generations,segments}=&mut *states;
        let segment=segments.get(activation).ok_or("unknown Talker activation")?;
        let state=generations.get_mut(&segment.generation).ok_or("unknown Talker generation")?;
        let stream=state.stream.as_mut().ok_or("Talker output preceded committed prompt")?;
        let rows=if values["audio_codes"].is_null(){vec![]}else{serde_json::from_value::<Vec<Vec<i64>>>(values["audio_codes"].clone()).map_err(|e|e.to_string())?};
        let mut frames=stream.accept(rows)?;
        if values["finish"]==true && segment.final_frame {
            let tail=stream.finish()?;
            if tail.len()==1 && tail[0].codes.is_empty() && tail[0].final_frame && !frames.is_empty() {
                frames.last_mut().unwrap().final_frame=true;
            } else {
                frames.extend(tail);
            }
        }
        let mut output=Vec::new();
        for frame in frames {
            let count=frame.codes.len();let p=frame.progress;
            let context=json!({"codec_left_context_frames":segment.extra.get("codec_left_context_frames").cloned().unwrap_or(json!(25))});
            let metadata=json!({"alignment_kind":"qwen_talker_text_feedback_v1","codec_frame_start":p.start,
                "codec_frame_end":p.end,"text_token_end":p.text_end,"text_token_count":p.text_count});
            let mut fields=graph_output::fields(json!({"sequence_no":p.sequence,"is_final":frame.final_frame,
                "frame_count":count,"generation_id":segment.generation,"decoder_context":context.to_string(),
                "decoder_metadata":metadata.to_string()}).as_object().unwrap().clone()).map_err(|e|e.to_string())?;
            let mut tensor=graph_output::tensor(vec![count,self.config.code_width],Dtype::I64,Value::Null);
            tensor["value"]["value"]=json!(frame.codes);fields.insert("audio_codes".into(),json!([tensor]));output.push(fields);
        }
        Ok(omni_flow_llm_engine::assembly_fields::BusinessReply::Frames(output))
    }
    async fn cleanup(&self,call:omni_flow_llm_engine::assembly_fields::BusinessCall)->Result<omni_flow_llm_engine::assembly_fields::BusinessReply> {
        use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply};
        let leases={
            let states=self.states.lock().unwrap();
            let mut leases=BTreeMap::new();
            for (generation,state) in &states.generations {
                let remove=match &call {
                    BusinessCall::Finish {activation,cancelled}=>states.segments.get(activation)
                        .is_some_and(|segment|segment.generation==*generation && (*cancelled || segment.final_frame)),
                    BusinessCall::Release {context}=>state.request==context["request"],
                    _=>false,
                };
                if remove {if let Some(hidden)=&state.hidden {leases.insert(hidden.lease.name.clone(),hidden.lease.clone());}}
            }
            for (activation,segment) in &states.segments {
                let remove=match &call {
                    BusinessCall::Finish {activation:target,cancelled}=>activation==target && (*cancelled || segment.final_frame),
                    BusinessCall::Release {context}=>segment.request==context["request"],
                    _=>false,
                };
                if remove {if let Some(lease)=&segment.retained {leases.insert(lease.name.clone(),lease.clone());}}
            }
            leases.into_values().collect::<Vec<_>>()
        };
        let outcomes=omni_native_runtime::task::collect_bounded(leases.into_iter().map(|lease|self.inputs.release(lease)),
            std::num::NonZeroUsize::new(4).unwrap()).await;
        for result in outcomes {result.map_err(|e|e.to_string())?;}
        let mut states=self.states.lock().unwrap();
        match call {
            BusinessCall::Finish {activation,cancelled}=>{
                if let Some(segment)=states.segments.remove(&activation) {
                    if cancelled || segment.final_frame {states.generations.remove(&segment.generation);}
                }
            },
            BusinessCall::Release {context}=>{
                states.generations.retain(|_,state|state.request!=context["request"]);
                states.segments.retain(|_,segment|segment.request!=context["request"]);
            },
            BusinessCall::Cancel {..}=>{}, // Original Invocation drains accepted business IO before Finish.
            _=>return Err("invalid Talker lifecycle call".into()),
        }
        Ok(BusinessReply::Complete)
    }
}
impl omni_native_runtime::service_abi::Service for TalkerService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let service=self.clone();Box::pin(async move {
            use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
            let result=async {
                let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                if request.version!=1{return Err("unsupported Talker business protocol".into());}
                match request.call {
                    BusinessCall::Prepare {activation,context,input}=>{
                        let trace=omni_flow_llm_engine::generate::GenerateTrace::new(
                            context["request"]["gc_id"].as_str().unwrap_or(""),
                            context["request"]["session_id"].as_str().unwrap_or(""),"business_input");
                        if let Some(trace)=&trace {trace.mark("begin");}
                        let mut fields=talker_input_fields(input)?;
                        // Continuation frames carry an explicit JSON null on
                        // this edge. Only real tensor occurrences need a lease.
                        let hidden_raw=fields.remove("talker_prompt_hidden_states");
                        let hidden_raw=hidden_raw.filter(|value|value.as_array().is_none_or(|parts|parts.iter().any(|part|
                            part["value"]["is_tensor"]!=false || !part["value"]["value"].is_null() || !part["value"]["source"].is_null())));
                        // Fast path: when sparse_conditioning is enabled and this activation can
                        // launch immediately (single-shot / minimum_text met), avoid an extra
                        // `inputs.retain` MM child-copy roundtrip by passing the original graph
                        // tensor view directly. If `stage` defers (`TalkerInput::Wait`), we retain
                        // into a child lease before returning Deferred so the tensor outlives this
                        // activation.
                        let defer_retain = service.config.sparse_conditioning;
                        let (hidden_for_stage, unretained_raw) = if let Some(value) = hidden_raw {
                            if defer_retain {
                                (None, Some(value))
                            } else {
                                use omni_flow_data_flow_v2::sdk::input::InputRequest;
                                let parts=value.as_array().ok_or("invalid prompt hidden occurrences")?;
                                let parts=parts.iter().map(|part|serde_json::from_value(part["value"].clone())
                                    .map_err(|e|e.to_string())).collect::<Result<Vec<_>>>()?;
                                let (retained,lease)=service.inputs.retain(InputRequest {
                                    request:context["request"]["gc_id"].as_str().ok_or("graph request absent")?.into(),
                                    session:Some(context["request"]["session_id"].as_str().ok_or("graph session absent")?.into()),
                                    parameters:BTreeMap::from([("hidden".into(),parts)]),
                                    targets:BTreeMap::from([("hidden".into(),"cpu".into())]),
                                }).await.map_err(|e|format!("Talker hidden retention: {e}"))?;
                                (Some(RetainedPrompt {fields:Value::Array(retained.0["hidden"].iter().map(|part|
                                    json!({"__omni_transport_adapter_v1__":"omni.allocation-info/v1","value":part})).collect()),lease}), None)
                            }
                        } else {
                            (None, None)
                        };
                        if let Some(trace)=&trace {trace.mark("retained_returned");}
                        let rollback=hidden_for_stage.as_ref().map(|hidden|hidden.lease.clone());
                        let unretained_for_stage = unretained_raw.clone();
                        let ctx_request = context["request"].clone();
                        let staged=async {
                            let values=service.resources.materialize(fields).await
                                .map_err(|e|format!("Talker input materialization: {e}"))?;
                            if let Some(trace)=&trace {trace.mark("controls_returned");}
                            let worker=service.clone();
                            omni_native_runtime::task::submit_business_cpu(move||worker.stage_with_unretained(activation,ctx_request,values,hidden_for_stage,unretained_for_stage))
                                .map_err(|e|e.to_string())?.await.ok_or("Talker worker stopped")?
                        }.await;
                        let mut prepared=match staged {
                            Ok(prepared)=>prepared,
                            Err(error)=>{
                                if let Some(lease)=rollback {service.inputs.release(lease).await
                                    .map_err(|cleanup|format!("{error}; Talker input rollback: {cleanup}"))?;}
                                return Err(error);
                            },
                        };
                        if let Some(trace)=&trace {trace.mark("stage_returned");}
                        // If launch was deferred while holding an unretained tensor, retain it now
                        // under an MM child lease so it survives beyond this activation.
                        if prepared.deferred {
                            if let Some(value) = unretained_raw {
                                use omni_flow_data_flow_v2::sdk::input::InputRequest;
                                let parts=value.as_array().ok_or("invalid prompt hidden occurrences")?;
                                let parts=parts.iter().map(|part|serde_json::from_value(part["value"].clone())
                                    .map_err(|e|e.to_string())).collect::<Result<Vec<_>>>()?;
                                let (retained,lease)=service.inputs.retain(InputRequest {
                                    request:context["request"]["gc_id"].as_str().ok_or("graph request absent")?.into(),
                                    session:Some(context["request"]["session_id"].as_str().ok_or("graph session absent")?.into()),
                                    parameters:BTreeMap::from([("hidden".into(),parts)]),
                                    targets:BTreeMap::from([("hidden".into(),"cpu".into())]),
                                }).await.map_err(|e|format!("Talker hidden retention: {e}"))?;
                                prepared.state.hidden = Some(RetainedPrompt {fields:Value::Array(retained.0["hidden"].iter().map(|part|
                                    json!({"__omni_transport_adapter_v1__":"omni.allocation-info/v1","value":part})).collect()),lease});
                            }
                        }
                        if let Some(prompt)=prepared.prompt.take() {
                            if let Some(trace)=&trace {trace.mark("prompt_begin");}
                            let reference=prepared.reference.take().unwrap();
                            let request=&prepared.state.request;
                            let raw_item = prepared.raw_hidden_item.take();
                            let using_zero_copy = service.config.sparse_conditioning
                                && prompt.rows.iter().any(|row| row.hidden_row.is_some())
                                && raw_item.as_ref().is_some_and(|item| !item["value"]["source"].is_null());
                            prepared.fields.extend(prompt.prepare_input_with_options(service.resources.clone(),
                                request["gc_id"].as_str().ok_or("graph request absent")?.into(),request["session_id"].as_str().ok_or("graph session absent")?.into(),
                                prepared.hidden.take().unwrap(),service.config.talker_width,service.config.tokens.codec_pad,
                                reference["binding"].as_str().ok_or("hidden content binding absent")?.into(),
                                reference["output"].as_str().ok_or("hidden content contract absent")?.into(),
                                service.config.sparse_conditioning,
                                raw_item,
                                service.config.emit_history_metadata).await?);
                            if let Some(trace)=&trace {trace.mark("prompt_returned");}
                            prepared.state.launch.commit_prompt()?;
                            if !using_zero_copy {
                                // Copy path materialized a new tensor, safe to release retained lease immediately.
                                if let Some(hidden)=&prepared.state.hidden {
                                    service.inputs.release(hidden.lease.clone()).await.map_err(|e|e.to_string())?;
                                }
                                prepared.state.hidden=None;
                            }
                            if let Some(trace)=&trace {trace.mark("release_returned");}
                            prepared.state.initial=None;
                        }
                        let mut states=service.states.lock().unwrap();
                        if !states.segments.contains_key(&prepared.activation){return Err("Talker activation ended before preparation completed".into());}
                        states.segments.get_mut(&prepared.activation).unwrap().retained=
                            prepared.state.hidden.as_ref().map(|hidden|hidden.lease.clone());
                        states.generations.insert(prepared.generation,prepared.state);
                        if let Some(trace)=&trace {trace.mark(if prepared.deferred {"deferred"}else{"returned"});}
                        Ok(if prepared.deferred {BusinessReply::Deferred}else{BusinessReply::Input(json!({"kind":"mapping","value":prepared.fields}))})
                    },
                    BusinessCall::Output {activation,fields}=>{
                        let values=service.resources.materialize(fields).await.map_err(|e|e.to_string())?;
                        omni_native_runtime::task::submit_business_cpu(move||service.output(&activation,values)).map_err(|e|e.to_string())?
                            .await.ok_or("Talker output worker stopped")?
                    },call=>service.cleanup(call).await,
                }
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}

#[cfg(test)]
mod tests {
    fn thinker_frame()->serde_json::Map<String,Value> {
        use omni_flow_data_flow_v2::{sdk::graph_output,tmp_param::TensorSpec,weight_share::Dtype};
        let mut fields=graph_output::fields(json!({
            "thinker_prompt_context":{"start":3,"prefill_len":6,"engine_prefix_len":1,
                "input_extra_infos":{"omni_flow":{"talker_history":{"total_len":2}}}},
            "talker_prompt_ids":[4,5,6],"talker_prompt_mrope_positions":[[3,3,3],[4,4,4],[5,5,5]],
            "talker_prompt_content":{"binding":"history","output":"accept-hidden","ids":["a","b","c"]},
            "output_tokens":[8,9],"step":7}).as_object().unwrap().clone()).unwrap();
        for (name,shape) in [("talker_prompt_ids",vec![3]),("talker_prompt_mrope_positions",vec![3,3])] {
            let spec=TensorSpec::contiguous(Dtype::I64,shape.clone());
            fields.insert(name.into(),json!([graph_output::tensor(shape,Dtype::I64,
                json!({"owner":{"worker":"test"},"request":17,"name":name,"view":spec}))]));
        }
        let spec=TensorSpec::contiguous(Dtype::Bf16,vec![6,4]);
        fields.insert("hidden_states".into(),json!([graph_output::tensor(vec![6,4],Dtype::Bf16,
            json!({"owner":{"worker":"test"},"request":17,"name":"original-hidden","view":spec}))]));
        fields
    }
    #[test] fn talker_history_metadata_retains_original_snapshot() {
        let metadata=json!({"user_prefixes":[{"thinker_end":5,"talker_end":4,"position_end":3}]});
        let mut request=json!({"version":1,"input_ids":[],"controls":{"talker_history_metadata":[metadata.to_string()]},
            "history_rows":0,"history":{},"assembled":false,"field_tails":{}});
        assert_eq!(TalkerHistoryService::apply(&serde_json::to_vec(&request).unwrap()).unwrap()["history_metadata"]["qwen3_omni_talker"],metadata);
        request["controls"]["talker_history_metadata"]=json!([]);
        request["history_metadata"]=json!({"qwen3_omni_talker":metadata});
        assert_eq!(TalkerHistoryService::apply(&serde_json::to_vec(&request).unwrap()).unwrap()["history_metadata"]["qwen3_omni_talker"],metadata);
        request["controls"]["talker_history_metadata"]=json!([{},{}]);
        assert!(TalkerHistoryService::apply(&serde_json::to_vec(&request).unwrap()).is_err());
    }
    #[test] fn thinker_controls_follow_python_integer_and_truth_semantics() {
        let context=json!({"request":{"gc_id":"g","session_id":"s"}});
        for chunk in [json!(" 2 "),json!(2.9),json!(2)] {
            let state=ThinkerOutput::prepare(context.clone(),&json!({"kind":"mapping","value":{
                "input_extra_infos":{"talker_bridge_chunk_tokens":chunk,"talker_bridge_initial_chunk_tokens":9,
                    "audio_enabled":[],"text_enabled":0}}}),8,8,true).unwrap();
            assert_eq!(state.bridge.chunk,2);assert_eq!(state.bridge.initial,2);
            assert!(!state.audio);assert!(!state.text);
        }
        for chunk in [json!(true),json!(0),json!(-1),json!("2.5"),Value::Null] {
            assert!(ThinkerOutput::prepare(context.clone(),&json!({"kind":"mapping","value":{
                "input_extra_infos":{"talker_bridge_chunk_tokens":chunk}}}),8,8,true).is_err());
        }
        assert_eq!(bridge_integer(&json!("4096")).unwrap(),4096);
    }
    #[test] fn thinker_grouped_controls_preserve_single_occurrence_semantics() {
        let context=json!({"request":{"gc_id":"g","session_id":"s"}});
        let extra=json!({"audio_enabled":false,"talker_bridge_chunk_tokens":3});
        for control in [extra.clone(),json!(extra.to_string()),
            omni_flow_data_flow_v2::sdk::graph_output::fields(
                json!({"extra":extra}).as_object().unwrap().clone()).unwrap()["extra"][0].clone()] {
            let state=ThinkerOutput::prepare(context.clone(),&json!({"kind":"grouped","value":{
                "groups":[{"input_extra_infos":[control]}],"extras":{}}}),8,8,true).unwrap();
            assert_eq!(state.bridge.chunk,3);
            assert!(!state.audio);
        }
        assert!(ThinkerOutput::prepare(context,&json!({"kind":"grouped","value":{
            "groups":[{"input_extra_infos":[{},{}]}],"extras":{}}}),8,8,true).is_err());
    }
    #[test] fn thinker_prompt_preserves_grant_and_checks_full_coverage() {
        let frame=thinker_frame();let prompt=ThinkerPrompt::from_frame(&frame).unwrap();
        let hidden=&prompt.fields["talker_prompt_hidden_states"][0]["value"];
        assert_eq!(hidden["shape"],json!([3,4]));
        assert_eq!(hidden["source"]["name"],"original-hidden");
        assert_eq!(hidden["source"]["request"],17);
        assert_eq!(hidden["source"]["view"]["offset"],16);
        assert!(hidden["value"].is_null());
        let mut bad=frame.clone();bad["hidden_states"][0]["value"]["shape"][0]=json!(2);
        assert!(ThinkerPrompt::from_frame(&bad).is_err());
        let mut bad=frame;bad["thinker_prompt_context"][0]["value"]["value"]["start"]=json!(0);
        assert!(ThinkerPrompt::from_frame(&bad).is_err());
    }
    #[test] fn thinker_delayed_hidden_cancel_discards_pending_without_final() {
        use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest};
        let service=ThinkerService::new(1,true).unwrap();
        let call=|call|service.apply(BusinessRequest {version:1,call});
        let context=json!({"request":{"gc_id":"g","session_id":"s"}});
        call(BusinessCall::Prepare {activation:"pending".into(),context:context.clone(),
            input:json!({"kind":"mapping","value":{}})}).unwrap();
        let mut frame=thinker_frame();frame.remove("hidden_states");
        let BusinessReply::Frames(frames)=call(BusinessCall::Output {activation:"pending".into(),fields:frame}).unwrap() else {panic!()};
        assert!(frames.iter().all(|frame|!frame.contains_key("bridge_is_final")));
        {
            let states=service.states.lock().unwrap();
            let state=&states["pending"];
            assert!(state.pending_prompt.is_some());
            assert_eq!(state.pending_tokens,vec![8,9]);
            assert_eq!(state.bridge.sequence,0);
        }
        assert!(matches!(call(BusinessCall::Cancel {activation:"pending".into()}).unwrap(),BusinessReply::Complete));
        assert!(matches!(call(BusinessCall::Finish {activation:"pending".into(),cancelled:true}).unwrap(),BusinessReply::Complete));
        assert!(service.states.lock().unwrap().is_empty());
        call(BusinessCall::Release {context}).unwrap();
    }
    #[test] fn thinker_business_chunks_terminal_and_cancel_use_original_activation() {
        use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest};
        use omni_flow_data_flow_v2::sdk::graph_output;
        let service=ThinkerService::new(4,true).unwrap();
        let call=|call|service.apply(BusinessRequest {version:1,call});
        let context=json!({"request":{"gc_id":"g","session_id":"s"}});
        let input=json!({"kind":"mapping","value":{"input_extra_infos":{
            "talker_bridge_initial_chunk_tokens":2,"text_enabled":false}}});
        call(BusinessCall::Prepare {activation:"a".into(),context:context.clone(),input}).unwrap();
        let BusinessReply::Frames(frames)=call(BusinessCall::Output {activation:"a".into(),fields:thinker_frame()}).unwrap() else {panic!()};
        assert_eq!(frames.len(),1);
        assert_eq!(bridge_plain(&frames[0]["talker_input_ids"]).unwrap(),json!([8,9]));
        assert_eq!(bridge_plain(&frames[0]["bridge_sequence_no"]).unwrap(),0);
        assert!(!frames[0].contains_key("output_text"));
        let terminal=graph_output::fields(json!({"finish":true,"output_tokens":[]}).as_object().unwrap().clone()).unwrap();
        let BusinessReply::Frames(frames)=call(BusinessCall::Output {activation:"a".into(),fields:terminal}).unwrap() else {panic!()};
        assert_eq!(bridge_plain(&frames[0]["bridge_is_final"]).unwrap(),true);
        assert!(bridge_plain(&frames[0]["talker_input_ids"]).unwrap().is_null());
        assert!(bridge_plain(&frames[0]["talker_prompt_ids"]).unwrap().is_null());
        call(BusinessCall::Cancel {activation:"a".into()}).unwrap();
        call(BusinessCall::Finish {activation:"a".into(),cancelled:true}).unwrap();
        call(BusinessCall::Finish {activation:"a".into(),cancelled:true}).unwrap();
        assert!(service.states.lock().unwrap().is_empty());
        call(BusinessCall::Prepare {activation:"b".into(),context:context.clone(),input:json!({"kind":"mapping","value":{"input_extra_infos":{"audio_enabled":false}}})}).unwrap();
        let text=graph_output::fields(json!({"output_tokens":[2],"finish":true}).as_object().unwrap().clone()).unwrap();
        let BusinessReply::Frames(frames)=call(BusinessCall::Output {activation:"b".into(),fields:text}).unwrap() else {panic!()};
        assert_eq!(frames[0].len(),1);assert!(frames[0].contains_key("output_tokens"));
        call(BusinessCall::Release {context}).unwrap();
        assert!(service.states.lock().unwrap().is_empty());
    }
    use super::*;
    fn config()->Config {Config {required_forward_token_ids:vec![],spatial_merge_size:2,image_token_id:10,video_token_id:11,emit_chat_boundaries:true,
        vision_start_token_id:12,audio_token_id:13,audio_start_token_id:14,position_id_per_seconds:25,
        positions_field:"positions".into(),decode_base_field:"decode_base".into(),user_header:vec![],talker_prefix:false}}
    fn request(ids:Vec<u32>,controls:Value)->Request {Request {version:1,input_ids:ids,
        controls:serde_json::from_value(controls).unwrap(),history_rows:0,history_tail_rows:None,history:Default::default(),assembled:false,field_tails:Default::default(),history_metadata:Default::default(),input_context:Default::default(),request:Value::Null}}
    #[test] fn retained_position_tail_advances_over_decode_without_history_reads() {
        let mut req=request(vec![1,2],json!({}));
        req.history_rows=12;req.history_tail_rows=Some(10);
        req.history.insert("positions".into(),json!([[8,9,7]]));
        let result=config().apply_request(req,None).unwrap();
        assert_eq!(result["fields"]["positions"],json!([[12,12,12],[13,13,13]]));
        assert_eq!(result["metadata"]["decode_base"],json!([14,14,14]));
        let mut invalid=request(vec![1],json!({}));
        invalid.history_rows=5;invalid.history_tail_rows=Some(6);
        invalid.history.insert("positions".into(),json!([[4,4,4]]));
        assert!(config().apply_request(invalid,None).is_err());
    }
    #[test] fn requested_forward_tokens_limit_only_the_current_input_prefix() {
        let mut config=config();config.required_forward_token_ids=vec![7];
        let mut req=request(vec![1,7,2,7],json!({}));
        req.history_rows=10;req.history.insert("positions".into(),json!([[9,9,9]]));
        let result=config.apply_request(req,None).unwrap();
        assert_eq!(result["prefix_limit"],11);
        let result=config.apply_request(request(vec![1,2],json!({})),None).unwrap();
        assert!(result.get("prefix_limit").is_none());
    }
    #[test] fn message_boundaries_use_real_ids_and_snapshot_frontier() {
        let mut config=config();config.user_header=vec![1,2];
        let call=|assembled|config.apply(&serde_json::to_vec(&json!({
            "version":1,"input_ids":[1,2,8,1,2],"controls":{},
            "history_rows":10,"history":{"positions":[[9,9,9]]},
            "history_metadata":{"chat_boundaries":{"user_headers":[[0,2],[8,10],[10,12]]}},
            "assembled":assembled,"field_tails":if assembled {json!({"positions":[[14,14,14]]})}else{json!({})}
        })).unwrap()).unwrap();
        for assembled in [false,true] {
            let result=call(assembled);
            assert_eq!(result["history_metadata"]["chat_boundaries"]["user_headers"],json!([[0,2],[8,10],[10,12],[13,15]]));
            assert_eq!(result["metadata"]["decode_base"],json!([15,15,15]));
        }
    }
    #[test] fn text_and_audio_preserve_history_offset_and_decode_vector() {
        let config=config();
        assert_eq!(positions(&config,&request(vec![1,2,3],json!({}))).unwrap(),vec![[0;3],[1;3],[2;3]]);
        // 9 audio feature frames -> 2 audio tokens, with BOS/EOS and text.
        let mut req=request(vec![1,14,13,13,15,2],json!({"audio_feature_lengths":[[9]],"audio_count":[1]}));
        req.history_rows=20;req.history.insert("positions".into(),json!([[7,10,9]]));
        assert_eq!(positions(&config,&req).unwrap(),(11..17).map(|n|[n;3]).collect::<Vec<_>>());
        let result=config.apply(&serde_json::to_vec(&json!({"version":1,"assembled":false,"field_tails":{},"input_ids":[1,2],"controls":{},
            "history_rows":1,"history":{"positions":[[7,10,9]]}})).unwrap()).unwrap();
        assert_eq!(result["metadata"]["decode_base"],json!([13,13,13]));
    }
    #[test] fn image_grid_uses_three_axes_and_video_uses_float32_time() {
        let config=config();
        let req=request(vec![12,10,10,10,10,15,2],json!({"image_grid_thw":[[[1,4,4]]]}));
        assert_eq!(positions(&config,&req).unwrap(),vec![[0;3],[1,1,1],[1,1,2],[1,2,1],[1,2,2],[3;3],[4;3]]);
        let req=request(vec![12,11,11,15],json!({"video_grid_thw":[[[2,2,2]]],"second_per_grid_ts":[[0.1]]}));
        assert_eq!(positions(&config,&req).unwrap(),vec![[0;3],[1,1,1],[3,1,1],[4;3]]);
    }
    #[test] fn migrated_python_prefix_and_boundary_cases() {
        for (consumed,start,expected) in [(0,8,1),(5,8,8),(0,0,0)] {
            let mut req=request(vec![7;13-start],json!({}));req.history_rows=start;
            req.history_metadata.insert("chat_boundaries".into(),json!({"user_headers":[[1,3],[8,10]]}));
            let cursor=json!({"version":1,"total_len":12,"metadata":{"qwen3_omni_talker":{
                "user_prefixes":[{"thinker_end":consumed,"talker_end":6,"position_end":7}]}}});
            assert_eq!(talker_prefix(&req,Some(cursor)).unwrap().1,expected);
        }
        let mut req=request(vec![7,8],json!({}));req.history_rows=8;
        let cursor=json!({"version":1,"total_len":12,"metadata":{"qwen3_omni_talker":{"user_prefixes":[
            {"thinker_end":5,"talker_end":6,"position_end":7},
            {"thinker_end":10,"talker_end":11,"position_end":12}]}}});
        let (retained,start)=talker_prefix(&req,Some(cursor)).unwrap();
        assert_eq!(start,8);assert_eq!(retained["thinker_end"],5);
        assert_eq!(retained["user_prefixes"].as_array().unwrap().len(),1);
        let mut config=config();config.user_header=vec![100,200];
        let result=config.apply(&serde_json::to_vec(&json!({"version":1,"input_ids":[100,200,77,100,300],
            "controls":{},"history_rows":8,"history":{"positions":[[7,7,7]]},"assembled":false,"field_tails":{},
            "history_metadata":{"chat_boundaries":{"user_headers":[[1,3],[7,9],[10,12]]}}})).unwrap()).unwrap();
        assert_eq!(result["history_metadata"]["chat_boundaries"],json!({"user_headers":[[1,3],[8,10]]}));
    }
    #[test] fn prefix_replays_only_unconsumed_user_history_and_clips_talker_cursor() {
        let mut req=request(vec![7,8],json!({}));req.history_rows=20;
        req.history_metadata.insert("chat_boundaries".into(),json!({"user_headers":[[0,2],[8,10],[16,18]]}));
        let related=json!({"version":1,"total_len":10,"metadata":{"qwen3_omni_talker":{"user_prefixes":[
            {"thinker_end":8,"talker_end":6,"position_end":5},
            {"thinker_end":22,"talker_end":9,"position_end":8},
            {"thinker_end":16,"talker_end":11,"position_end":10}]}}});
        let (retained,start)=talker_prefix(&req,Some(related)).unwrap();
        assert_eq!(start,8);assert_eq!(retained["thinker_end"],8);
        assert_eq!(retained["user_prefixes"].as_array().unwrap().len(),1);
        req.input_context.insert("input_extra_infos".into(),json!([{"audio_enabled":false}]));
        assert_eq!(talker_prefix(&req,None).unwrap(),(json!({}),20));
        req.input_context.insert("input_extra_infos".into(),json!([{}]));
        assert!(talker_prefix(&req,None).is_err());
        assert!(talker_prefix(&req,Some(json!({"version":1,"error":"cancelled"}))).is_err());
    }
    #[test] fn service_abi_retains_provider_and_returns_model_errors() {
        use omni_native_runtime::service_abi::{ExportedService,NativeService};
        let exported=Arc::new(ExportedService::new(Arc::new(PositionService::new(config()).unwrap())));
        let service=unsafe {NativeService::import(exported.table(),exported.clone())}.unwrap();
        drop(exported);
        omni_native_runtime::task::block_on(async {
            let request=json!({"version":1,"assembled":false,"field_tails":{},"input_ids":[1,2],"controls":{},"history_rows":0,"history":{}});
            let reply=service.call(&serde_json::to_vec(&request).unwrap()).await.unwrap().unwrap();
            let value:Value=serde_json::from_slice(&reply).unwrap();
            assert_eq!(value["fields"]["positions"],json!([[0,0,0],[1,1,1]]));
            assert_eq!(value["metadata"]["decode_base"],json!([2,2,2]));
            let reply=service.call(b"{}").await.unwrap().unwrap();
            let value:Value=serde_json::from_slice(&reply).unwrap();
            assert!(value["error"].is_string());
        });
    }
    #[test] fn assembled_positions_export_exact_decode_base_without_recomputation() {
        let config=config();
        let mut request=json!({"version":1,"assembled":true,"input_ids":[10,11],"controls":{},
            "history_rows":0,"history":{},"field_tails":{"positions":[[17,4,9]]}});
        let result=config.apply(&serde_json::to_vec(&request).unwrap()).unwrap();
        assert_eq!(result["fields"],json!({}));
        assert_eq!(result["metadata"]["decode_base"],json!([18,5,10]));
        for invalid in [json!({}),json!({"positions":[]}),json!({"positions":[[1,2]]}),
            json!({"positions":[[i64::MAX,2,3]]})] {
            request["field_tails"]=invalid;
            assert!(config.apply(&serde_json::to_vec(&request).unwrap()).is_err());
        }
    }
    #[test] fn missing_tail_and_invalid_modality_geometry_fail() {
        let config=config();
        let mut req=request(vec![1],json!({}));req.history_rows=1;
        assert!(positions(&config,&req).is_err());
        for controls in [json!({"audio_feature_lengths":[1000]}),json!({"audio_feature_lengths":[-1]}),
            json!({"audio_feature_lengths":[9],"audio_count":[2]})] {
            assert!(positions(&config,&request(vec![14,13,13,15],controls)).is_err());
        }
        assert!(positions(&config,&request(vec![12,10,15],json!({"image_grid_thw":[[1,3,2]]}))).is_err());
    }
    #[test] fn bridge_initial_steady_and_empty_terminal_match_streaming_contract() {
        let mut bridge=TextBridge::new(4,2,true).unwrap();
        assert!(bridge.push(&[1],false).unwrap().is_empty());
        assert_eq!(bridge.push(&[2,3,4,5,6],false).unwrap(),vec![
            TextBridgeFrame {sequence:0,tokens:vec![1,2],initial:true,final_frame:false},
            TextBridgeFrame {sequence:1,tokens:vec![3,4,5,6],initial:false,final_frame:false}]);
        assert_eq!(bridge.push(&[],true).unwrap(),vec![TextBridgeFrame {sequence:2,tokens:vec![],initial:false,final_frame:true}]);
        assert!(bridge.push(&[7],false).is_err());
        let mut bridge=TextBridge::new(3,2,true).unwrap();
        let frames=bridge.push(&[1,2,3,4,5],true).unwrap();
        assert_eq!(frames.len(),2);assert!(frames[1].final_frame);
        let mut buffered=TextBridge::new(3,1,false).unwrap();
        assert!(buffered.push(&[1,2,3,4],false).unwrap().is_empty());
        assert_eq!(buffered.push(&[5],true).unwrap()[0].tokens,vec![1,2,3,4,5]);
    }
    #[test] fn talker_counts_raw_rows_but_only_emits_valid_codec_rows() {
        let progress=TalkerProgress::new(20,[30,40,50],4,12).unwrap();
        assert_eq!(progress.segment_budget(3,true,false),2);
        assert_eq!(progress.segment_budget(3,false,false),3);
        let mut stream=TalkerStream::new(progress,2,3,1,false).unwrap();
        assert!(stream.accept(vec![vec![1,2],vec![-1,2]]).unwrap().is_empty());
        assert_eq!(stream.progress.history_len,22);
        assert_eq!(stream.progress.next_mrope,[32,42,52]);
        assert_eq!(stream.progress.segment_budget(0,false,true),10);
        let first=stream.accept(vec![vec![3,4],vec![5,6],vec![7,8]]).unwrap();
        assert_eq!(first.len(),1);assert_eq!(first[0].codes,vec![vec![1,2]]);
        assert!(!first[0].final_frame);assert_eq!(stream.pending_frames(),3);
        let final_frames=stream.finish().unwrap();
        assert_eq!(final_frames.len(),1);assert!(final_frames[0].final_frame);
        assert_eq!(final_frames[0].progress,CodecProgress {sequence:1,start:1,end:4,text_end:4,text_count:4});
        assert_eq!(stream.progress.model_frames,5);assert_eq!(stream.progress.codec_frames,4);
    }
    #[test] fn migrated_bounded_segments_keep_one_global_final_and_raw_history() {
        // Original Python segmented-generation contract, including a semantic
        // EOS row: history advances for all model rows, audio only for valid rows.
        for initial in [0,1] {
            let progress=TalkerProgress::new(10,[10,11,12],3,4096).unwrap();
            let mut stream=TalkerStream::new(progress,16,2,initial,false).unwrap();
            let first=stream.accept(vec![vec![1;16];2]).unwrap();
            assert_eq!(first.iter().map(|f|f.codes.len()).collect::<Vec<_>>(),
                if initial==1 {vec![1]}else{vec![]});
            let mut second=stream.accept(vec![vec![2;16],vec![-1;16]]).unwrap();
            second.extend(stream.finish().unwrap());
            assert_eq!(second.iter().map(|f|f.codes.len()).collect::<Vec<_>>(),
                if initial==1 {vec![2]}else{vec![2,1]});
            let all=first.into_iter().chain(second).collect::<Vec<_>>();
            assert_eq!(all.iter().map(|f|f.final_frame).collect::<Vec<_>>(),vec![false,true]);
            assert_eq!(all.iter().map(|f|f.progress.sequence).collect::<Vec<_>>(),vec![0,1]);
            assert_eq!(all.iter().map(|f|f.progress.end).collect::<Vec<_>>(),
                if initial==1 {vec![1,3]}else{vec![2,3]});
            assert_eq!(stream.progress.history_len,14);
            assert_eq!(stream.progress.model_frames,4);
            assert_eq!(stream.progress.codec_frames,3);
            assert_eq!(stream.progress.next_mrope,[14,15,16]);
        }
        let mut progress=TalkerProgress::new(10,[10,11,12],3,4096).unwrap();
        progress.accept_model_rows(23).unwrap();
        assert_eq!(progress.segment_budget(4,false,false),4);
        assert_eq!(progress.segment_budget(2,false,true),4096-23);
        assert_eq!(progress.segment_budget(8,true,false),7);
    }
    #[test] fn invalid_codec_shape_and_overflow_do_not_advance_progress() {
        let mut stream=TalkerStream::new(TalkerProgress::new(1,[1;3],1,1).unwrap(),2,2,0,false).unwrap();
        assert!(stream.accept(vec![vec![1]]).is_err());assert_eq!(stream.progress.model_frames,0);
        let mut progress=TalkerProgress::new(1,[i64::MAX,1,1],1,1).unwrap();
        assert!(progress.accept_model_rows(1).is_err());assert_eq!(progress.history_len,1);assert_eq!(progress.model_frames,0);
    }
    fn talker_tokens()->TalkerTokens {TalkerTokens {im_start:100,im_end:101,user:2,system:3,assistant:4,
        modalities:vec![10,11,12],tts_pad:20,tts_bos:21,codec_nothink:30,codec_think_bos:31,
        codec_think_eos:32,codec_pad:33,codec_bos:34,codec_eos:35}}
    #[test] fn prompt_keeps_user_conditions_and_does_not_parse_generated_role_markers() {
        let tokens=talker_tokens();
        let ids=vec![100,3,9,100,2,10,101,100,4,9];
        let positions=(0..ids.len()).map(|i|[i as i64;3]).collect::<Vec<_>>();
        let content=(0..ids.len() as u64).collect::<Vec<_>>();
        let history=RetainedTalker {total_len:20,user_prefixes:vec![UserPrefix {thinker_end:5,talker_end:7,position_end:9}]};
        let layout=tokens.prompt(&ids,&positions,&content,&[50,100,51,101],10,&history,40).unwrap();
        assert_eq!(layout.rows.len(),13);assert_eq!(layout.truncate_to,Some(7));
        assert_eq!(layout.rows[2].hidden_row,Some(5));assert_eq!(layout.rows[2].mode,1);
        assert_eq!(layout.rows[0].position,[9;3]);
        assert_eq!(layout.user_prefixes.last().unwrap(),&UserPrefix {thinker_end:17,talker_end:11,position_end:13});
        assert_eq!(layout.rows[4].position,[13;3]);assert_eq!(layout.rows[12].thinker_id,50);
        assert_eq!(layout.trailing_text,vec![100,51]);
        let fields=layout.input_fields(tokens.codec_pad,"history","accept-hidden").unwrap();
        assert_eq!(bridge_plain(&fields["full_text_ids"]).unwrap(),json!(vec![33;13]));
        assert_eq!(bridge_plain(&fields["request_step"]).unwrap(),7);
        assert_eq!(bridge_plain(&fields["kv_clip_source_len"]).unwrap(),7);
        assert_eq!(fields["qwen3_omni_talker_mrope_positions"][0]["value"]["shape"],json!([13,3]));
        assert_eq!(fields["qwen3_omni_talker_input_mode"][0]["value"]["shape"],json!([13,1]));
        assert_eq!(bridge_plain(&fields["hash_id"]).unwrap(),json!(layout.input_hashes("history","accept-hidden").unwrap()));
        let metadata:Value=serde_json::from_str(bridge_plain(&fields["talker_history_metadata"]).unwrap().as_str().unwrap()).unwrap();
        assert_eq!(metadata["user_prefixes"],json!(layout.user_prefixes));
        assert!(!fields.contains_key("modality_emb"),"dense buffers are allocated only by original native MM IO");
        assert!(layout.rows[4..].iter().all(|row|row.hidden_row.is_none() && row.content_id==0));
        let sampling=tokens.sampling(json!({"seed":42,"temperature":0.2}).as_object().unwrap(),8).unwrap();
        assert_eq!(sampling["sampling_seed"],42);assert_eq!(sampling["temperature"],0.2);
        assert_eq!(sampling["stop_token_ids"],json!([35]));assert_eq!(sampling["max_new_tokens"],8);
        assert_eq!(tokens.sampling(json!({"seed":"42"}).as_object().unwrap(),8).unwrap()["sampling_seed"],42);
        assert!(!tokens.sampling(json!({"seed":null}).as_object().unwrap(),8).unwrap().contains_key("sampling_seed"));
    }
    #[test] fn history_boundary_requires_both_committed_talker_and_requested_thinker_coverage() {
        let retained=RetainedTalker {total_len:15,user_prefixes:vec![
            UserPrefix {thinker_end:10,talker_end:5,position_end:5},
            UserPrefix {thinker_end:20,talker_end:12,position_end:12},
            UserPrefix {thinker_end:30,talker_end:18,position_end:18}]};
        assert_eq!(retained.clipped(None).last().thinker_end,20);
        assert_eq!(retained.clipped(Some(15)).last().thinker_end,10);
        assert_eq!(retained.clipped(Some(0)).last().thinker_end,0);
    }

    #[test] fn launch_sequences_wait_for_enough_text_and_commit_only_after_prompt_io() {
        let mut launch=TalkerLaunch::new(2,true,101).unwrap();
        assert_eq!(launch.accept(0,&[7],false).unwrap(),TalkerInput::Wait);
        assert!(launch.accept(2,&[8],false).is_err());
        assert_eq!(launch.accept(1,&[8],false).unwrap(),TalkerInput::Launch {tokens:vec![7,8],text_count:2});
        assert!(launch.accept(2,&[9],false).is_err());
        launch.commit_prompt().unwrap();
        assert_eq!(launch.accept(2,&[9,101],false).unwrap(),TalkerInput::Continue {tokens:vec![9]});
        assert_eq!(launch.accept(3,&[],true).unwrap(),TalkerInput::Continue {tokens:vec![]});
        assert!(launch.accept(4,&[10],false).is_err());
        let mut buffered=TalkerLaunch::new(2,false,101).unwrap();
        assert_eq!(buffered.accept(0,&[7,8,9],false).unwrap(),TalkerInput::Wait);
        assert_eq!(buffered.accept(1,&[101],true).unwrap(),TalkerInput::Launch {tokens:vec![7,8,9,101],text_count:3});
        buffered.commit_prompt().unwrap();
    }

    #[test] fn text_only_wrapped_grouped_payload_skips_hidden_and_injects_flag() {
        let wrap=|v:Value| json!([omni_flow_data_flow_v2::sdk::graph_output::value(v).unwrap()]);
        let mut text_only=json!({"kind":"grouped","value":{
            "groups":[{
                "modality_count": wrap(json!(0)),
                "image_count": wrap(json!(0)),
                "video_count": wrap(json!(0)),
                "audio_count": wrap(json!(0)),
                "visual_emb": wrap(Value::Null),
                "audio_emb": wrap(Value::Null),
                "input_extra_infos": wrap(Value::String(json!({"voice":"Ethan"}).to_string()))
            }],
            "extras":{}
        }});
        assert!(!thinker_input_has_multimodal(&text_only));
        inject_extra_bool(&mut text_only, "_omni_need_thinker_hidden", false).unwrap();
        let extra_str=text_only["value"]["groups"][0]["input_extra_infos"][0]["value"]["value"].as_str().unwrap();
        let extra:Value=serde_json::from_str(extra_str).unwrap();
        assert_eq!(extra["_omni_need_thinker_hidden"], json!(false));
        assert_eq!(extra["voice"], json!("Ethan"));

        let nested_text=json!({"kind":"grouped","value":{
            "groups":[{
                "modality_count": [wrap(json!(0))],
                "visual_emb": [wrap(Value::Null)],
                "input_extra_infos": [wrap(Value::Null)]
            }],
            "extras":{}
        }});
        assert!(!thinker_input_has_multimodal(&nested_text));
        let mut nested_mut=nested_text.clone();
        inject_extra_bool(&mut nested_mut, "_omni_need_thinker_hidden", false).unwrap();
        assert_eq!(nested_mut["value"]["groups"][0]["input_extra_infos"][0][0]["value"]["value"]["_omni_need_thinker_hidden"], json!(false));

        let with_audio=json!({"kind":"grouped","value":{
            "groups":[{"modality_count": wrap(json!(1)), "audio_count": wrap(json!(1))}],
            "extras":{}
        }});
        assert!(thinker_input_has_multimodal(&with_audio));
    }

    #[test] fn prompt_input_hashes_match_python_packed_bytes_and_unicode_domain() {
        let prompt=TalkerPrompt {rows:(0..3).map(|mode|TalkerPromptRow {position:[13,15,14],
            thinker_id:10,codec_id:33,mode,hidden_row:(mode==1).then_some(0),content_id:u64::MAX}).collect(),
            trailing_text:vec![],user_prefixes:vec![],truncate_to:None};
        assert_eq!(prompt.input_hashes("模型","accept-hidden/bf16/mrope-v1").unwrap(),vec![1285586202, 585559580, 1183616651]);
    }

    #[test]
    fn talker_zero_copy_hidden_slice_skips_modality_emb_and_maps_rows() {
        use omni_flow_data_flow_v2::{tmp_param::TensorSpec, weight_share::Dtype};
        let tokens = TalkerTokens {
            im_start: 100, im_end: 101, user: 2, system: 1, assistant: 4,
            modalities: vec![10], tts_pad: 20, tts_bos: 21,
            codec_nothink: 30, codec_think_bos: 31, codec_think_eos: 32,
            codec_pad: 33, codec_bos: 34, codec_eos: 35,
        };
        // User segment: [100, 2, 10, 10, 101], Assistant segment: [100, 4, 9] + generated [50]
        let ids = vec![100, 2, 10, 10, 101, 100, 4, 9];
        let positions: Vec<[i64; 3]> = (0..ids.len()).map(|i| [i as i64; 3]).collect();
        let content: Vec<u64> = (0..ids.len()).map(|i| i as u64).collect();
        let prompt = tokens.prompt(&ids, &positions, &content, &[50], 0, &RetainedTalker::default(), 40).unwrap();
        let spec = TensorSpec::contiguous(Dtype::Bf16, vec![ids.len(), 4]);
        let raw_item = json!({
            "__omni_transport_adapter_v1__": "omni.allocation-info/v1",
            "value": {
                "shape": [ids.len(), 4],
                "dtype": "torch.bfloat16",
                "device": "cpu",
                "value": null,
                "source": {"owner": {"worker": "test"}, "request": 1, "name": "hidden_states", "view": spec},
                "is_tensor": true
            }
        });
        let fields = prompt.build_zero_copy_fields(33, "history", "accept-hidden", &raw_item, ids.len(), true).unwrap().unwrap();
        assert!(!fields.contains_key("modality_emb"));
        assert_eq!(fields["modality_count"][0]["value"]["value"], json!(0));
        let sliced = &fields["qwen3_omni_talker_thinker_hidden_raw"][0]["value"];
        assert_eq!(sliced["shape"], json!([2, 4]));
        // Offset should shift by 2 rows * 4 cols * 2 bytes (bf16) = 16 bytes.
        assert_eq!(sliced["source"]["view"]["offset"], json!(16));
        assert_eq!(sliced["source"]["view"]["shape"], json!([2, 4]));
        let row_idx: Vec<Vec<i32>> = serde_json::from_value(fields["qwen3_omni_talker_hidden_row_idx"][0]["value"]["value"].clone()).unwrap();
        assert_eq!(row_idx.len(), prompt.rows.len());
        assert_eq!(row_idx[0], vec![-1]);
        assert_eq!(row_idx[1], vec![-1]);
        assert_eq!(row_idx[2], vec![0]);
        assert_eq!(row_idx[3], vec![1]);
        assert!(row_idx[4..].iter().all(|v| v == &vec![-1]));
    }

    #[test]
    fn thinker_pd_prefill_and_decode_bridge_streams_and_handles_edge_cases() {
        use omni_flow_data_flow_v2::sdk::graph_output;
        use omni_flow_llm_engine::assembly_fields::{BusinessCall, BusinessReply, BusinessRequest};
        let wrap = |v: Value| json!([graph_output::value(v).unwrap()]);
        let mk_tensor = |shape: Vec<usize>, dtype: &str, data: Value| {
            let mut t = graph_output::tensor(shape, match dtype {
                "bf16" => omni_flow_data_flow_v2::weight_share::Dtype::Bf16,
                _ => omni_flow_data_flow_v2::weight_share::Dtype::I64,
            }, Value::Null);
            t["value"]["value"] = data;
            json!([t])
        };
        let ctx = json!({"request": {"gc_id": "gc-pd-1", "session_id": "sess-pd-1"}});
        let prep_input = |audio_enabled: bool, text_enabled: bool| json!({
            "kind": "mapping",
            "value": {
                "input_extra_infos": wrap(json!({
                    "audio_enabled": audio_enabled,
                    "text_enabled": text_enabled,
                    "voice": "Ethan",
                    "talker_max_new_tokens": 128
                }))
            }
        });
        let make_prefill_fields = |tokens: Vec<i64>, remaining: i64| {
            let mut m = serde_json::Map::new();
            m.insert("output_text".into(), wrap(json!("Hi")));
            m.insert("output_tokens".into(), wrap(json!(tokens)));
            m.insert("step".into(), wrap(json!([5])));
            m.insert("prefill_len".into(), wrap(json!(5)));
            m.insert("kv_prefix_len".into(), wrap(json!(4)));
            m.insert("max_new_tokens".into(), wrap(json!(remaining)));
            m.insert("peer_sync_epoch".into(), wrap(json!(1)));
            m.insert("finish".into(), wrap(json!(true)));
            m.insert("joined_sampling_params".into(), wrap(json!({"temperature": 0.0})));
            m.insert("joined_input_extra_infos".into(), wrap(json!({"audio_enabled": true, "voice": "Ethan"})));
            m.insert("thinker_prompt_context".into(), wrap(json!({
                "start": 1, "prefill_len": 4, "engine_prefix_len": 0,
                "input_extra_infos": {"omni_flow": {"talker_prompt_start_len": 1, "talker_history": {}}}
            })));
            m.insert("talker_prompt_ids".into(), mk_tensor(vec![3], "i64", json!([100, 2, 101])));
            m.insert("talker_prompt_mrope_positions".into(), mk_tensor(vec![3, 3], "i64", json!([[0,0,0],[1,1,1],[2,2,2]])));
            m.insert("talker_prompt_content".into(), wrap(json!({"binding": "kv", "output": "h", "ids": [1, 2, 3]})));
            m.insert("hidden_states".into(), mk_tensor(vec![4, 2], "bf16", json!([[0.0,0.0],[1.0,1.0],[2.0,2.0],[3.0,3.0]])));
            m
        };

        // 1. Multi-token streaming: prefill emits Talker Frame #0 FIRST (seq=0, is_final=false) then PD handoff SECOND.
        let prefill_svc = ThinkerService::new_with_stage(4, 4, true, false, false, ThinkerPdStage::Prefill).unwrap();
        let decode_svc = ThinkerService::new_with_stage(4, 4, true, false, false, ThinkerPdStage::Decode).unwrap();
        prefill_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Prepare { activation: "act-p".into(), context: ctx.clone(), input: prep_input(true, true) },
        }).unwrap();
        let BusinessReply::Frames(p_frames) = prefill_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Output { activation: "act-p".into(), fields: make_prefill_fields(vec![10], 10) },
        }).unwrap() else { panic!("expected prefill frames") };
        assert_eq!(p_frames.len(), 2);
        // Frame 0 is Talker init (seq=0, is_final=false, 1 token)
        assert_eq!(bridge_plain(&p_frames[0]["bridge_sequence_no"]).unwrap(), json!(0));
        assert_eq!(bridge_plain(&p_frames[0]["bridge_is_final"]).unwrap(), json!(false));
        assert_eq!(bridge_plain(&p_frames[0]["talker_input_ids"]).unwrap(), json!([10]));
        assert_eq!(bridge_plain(&p_frames[0]["bridge_generation_id"]).unwrap(), json!("gc-pd-1"));
        assert!(p_frames[0].contains_key("talker_prompt_hidden_states"));
        assert!(!p_frames[0].contains_key("peer_sync_epoch"));
        // Frame 1 is PD handoff (no leaked prompt/hidden fields)
        assert_eq!(bridge_plain(&p_frames[1]["peer_sync_epoch"]).unwrap(), json!(1));
        assert_eq!(bridge_plain(&p_frames[1]["max_new_tokens"]).unwrap(), json!(10));
        assert_eq!(bridge_plain(&p_frames[1]["output_text"]).unwrap(), json!("Hi"));
        assert!(!p_frames[1].contains_key("hidden_states"));
        assert!(!p_frames[1].contains_key("talker_prompt_ids"));

        // Decode starts at seq=1 with initial=chunk-1=3, so 1 (prefill) + 3 (decode) = 4 launches Talker on exact chunk boundary!
        decode_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Prepare { activation: "act-d".into(), context: ctx.clone(), input: prep_input(true, true) },
        }).unwrap();
        let mut launch = TalkerLaunch::new(4, true, 101).unwrap();
        assert_eq!(launch.accept(0, &[10], false).unwrap(), TalkerInput::Wait);
        let mut d1 = serde_json::Map::new();
        d1.insert("output_text".into(), wrap(json!(" a")));
        d1.insert("output_tokens".into(), wrap(json!([11, 12])));
        d1.insert("step".into(), wrap(json!([6, 7])));
        let BusinessReply::Frames(df1) = decode_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Output { activation: "act-d".into(), fields: d1 },
        }).unwrap() else { panic!("expected decode frame 1") };
        assert_eq!(df1.len(), 1);
        assert!(!df1[0].contains_key("bridge_sequence_no"));
        let mut d2 = serde_json::Map::new();
        d2.insert("output_text".into(), wrap(json!(" b")));
        d2.insert("output_tokens".into(), wrap(json!([13])));
        d2.insert("step".into(), wrap(json!([8])));
        let BusinessReply::Frames(df2) = decode_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Output { activation: "act-d".into(), fields: d2 },
        }).unwrap() else { panic!("expected decode frame 2") };
        assert_eq!(df2.len(), 1);
        assert_eq!(bridge_plain(&df2[0]["bridge_sequence_no"]).unwrap(), json!(1));
        assert_eq!(bridge_plain(&df2[0]["bridge_is_final"]).unwrap(), json!(false));
        assert_eq!(bridge_plain(&df2[0]["talker_input_ids"]).unwrap(), json!([11, 12, 13]));
        assert_eq!(bridge_plain(&df2[0]["talker_prompt_ids"]).unwrap(), Value::Null);
        assert_eq!(launch.accept(1, &[11, 12, 13], false).unwrap(), TalkerInput::Launch { tokens: vec![10, 11, 12, 13], text_count: 4 });
        launch.commit_prompt().unwrap();
        let mut d3 = serde_json::Map::new();
        d3.insert("output_text".into(), wrap(json!("!")));
        d3.insert("output_tokens".into(), wrap(json!([14, 101])));
        d3.insert("step".into(), wrap(json!([9, 10])));
        d3.insert("finish".into(), wrap(json!(true)));
        let BusinessReply::Frames(df3) = decode_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Output { activation: "act-d".into(), fields: d3 },
        }).unwrap() else { panic!("expected decode frame 3") };
        assert_eq!(bridge_plain(&df3[0]["bridge_sequence_no"]).unwrap(), json!(2));
        assert_eq!(bridge_plain(&df3[0]["bridge_is_final"]).unwrap(), json!(true));
        assert_eq!(launch.accept(2, &[14, 101], true).unwrap(), TalkerInput::Continue { tokens: vec![14] });

        // 2. max_new_tokens == 1 (remaining == 0): prefill marks bridge_is_final=true so Talker completes without decode.
        prefill_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Prepare { activation: "act-p-1".into(), context: ctx.clone(), input: prep_input(true, true) },
        }).unwrap();
        let BusinessReply::Frames(p1) = prefill_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Output { activation: "act-p-1".into(), fields: make_prefill_fields(vec![20], 0) },
        }).unwrap() else { panic!("expected prefill-1 frames") };
        assert_eq!(p1.len(), 2);
        assert_eq!(bridge_plain(&p1[0]["bridge_sequence_no"]).unwrap(), json!(0));
        assert_eq!(bridge_plain(&p1[0]["bridge_is_final"]).unwrap(), json!(true));
        assert_eq!(bridge_plain(&p1[1]["max_new_tokens"]).unwrap(), json!(0));

        // 3. Text-only / prefill-only (audio_enabled=false): prefill emits ONLY PD handoff frame (preserving peer_sync_epoch).
        prefill_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Prepare { activation: "act-p-txt".into(), context: ctx, input: prep_input(false, true) },
        }).unwrap();
        let BusinessReply::Frames(pt) = prefill_svc.apply(BusinessRequest {
            version: 1,
            call: BusinessCall::Output { activation: "act-p-txt".into(), fields: make_prefill_fields(vec![], 0) },
        }).unwrap() else { panic!("expected text-only handoff") };
        assert_eq!(pt.len(), 1);
        assert_eq!(bridge_plain(&pt[0]["peer_sync_epoch"]).unwrap(), json!(1));
        assert!(!pt[0].contains_key("bridge_sequence_no"));

        // 4. Reject continuous_stream in PD mode.
        assert!(ThinkerService::new_with_stage(4, 4, true, true, false, ThinkerPdStage::Prefill).is_err());
        assert!(ThinkerService::new_with_stage(4, 4, true, true, false, ThinkerPdStage::Decode).is_err());
    }
}
