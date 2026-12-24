//! Qwen3-VL position semantics. All tensor assembly/IO stays in Compute Flow.
use serde::Deserialize;
use serde_json::{json,Value};
use std::sync::Arc;
type Result<T>=std::result::Result<T,String>;
const POS:&str="qwen3_vl_mrope_positions";
const BASE:&str="qwen3_vl_mrope_decode_base";
#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {spatial_merge_size:usize,image_token_id:u32,video_token_id:u32,vision_start_token_id:u32}
fn flatten(value:&Value,out:&mut Vec<usize>)->Result<()> {
    if let Some(items)=value.as_array(){for item in items{flatten(item,out)?;}}
    else{out.push(value.as_u64().and_then(|v|usize::try_from(v).ok()).ok_or("invalid grid integer")?);}
    Ok(())
}
fn grids(request:&Value,name:&str)->Result<Vec<[usize;3]>> {
    let mut values=Vec::new();
    if let Some(value)=request["controls"].get(name){flatten(value,&mut values)?;}
    if values.len()%3!=0{return Err("vision grid must have three axes".into());}
    Ok(values.chunks_exact(3).map(|v|[v[0],v[1],v[2]]).collect())
}
fn linear(rows:&mut Vec<[i64;3]>,count:usize,base:i64)->Result<()> {
    for i in 0..count {rows.push([base.checked_add(i64::try_from(i).map_err(|e|e.to_string())?).ok_or("position overflow")?;3]);}
    Ok(())
}
fn tail(value:&Value)->Result<[i64;3]> {
    let rows:Vec<[i64;3]>=serde_json::from_value(value.clone()).map_err(|e|e.to_string())?;
    if rows.len()!=1{return Err("position tail must have one row".into());}Ok(rows[0])
}
impl Config {
    fn positions(&self,request:&Value,ids:&[u32])->Result<Vec<[i64;3]>> {
        let images=grids(request,"image_grid_thw")?;
        let raw_videos=grids(request,"video_grid_thw")?;
        let mut videos=Vec::new();
        for [t,h,w] in raw_videos {
            if t==0 || h==0 || w==0{return Err("empty video grid".into());}
            if videos.len().checked_add(t).is_none_or(|n|n>ids.len()){return Err("video grids exceed prompt".into());}
            videos.extend(std::iter::repeat_n([1,h,w],t));
        }
        let mut rows=Vec::with_capacity(ids.len());
        if images.is_empty() && videos.is_empty(){linear(&mut rows,ids.len(),0)?;}
        else {
            let mut remaining_images=0usize;let mut remaining_videos=0usize;
            for (i,id) in ids.iter().enumerate() {
                if *id==self.vision_start_token_id {
                    let next=ids.get(i+1).ok_or("trailing vision marker")?;
                    if *next==self.image_token_id{remaining_images+=1;}
                    if *next==self.video_token_id{remaining_videos+=1;}
                }
            }
            let mut image=0;let mut video=0;let mut start=0usize;let mut base=0i64;
            for _ in 0..remaining_images+remaining_videos {
                let image_pos=(remaining_images>0).then(||ids[start..].iter().position(|id|*id==self.image_token_id)).flatten().map(|i|i+start);
                let video_pos=(remaining_videos>0).then(||ids[start..].iter().position(|id|*id==self.video_token_id)).flatten().map(|i|i+start);
                let (position,[t,h,w])=if image_pos.is_some() && (video_pos.is_none() || image_pos<video_pos) {
                    let grid=*images.get(image).ok_or("missing image grid")?;image+=1;remaining_images-=1;(image_pos.unwrap(),grid)
                }else{
                    let position=video_pos.ok_or("missing vision payload")?;
                    let grid=*videos.get(video).ok_or("missing video frame grid")?;video+=1;remaining_videos-=1;(position,grid)
                };
                if t==0 || h==0 || w==0 || h%self.spatial_merge_size!=0 || w%self.spatial_merge_size!=0 {
                    return Err("invalid vision grid geometry".into());
                }
                let h=h/self.spatial_merge_size;let w=w/self.spatial_merge_size;
                let count=t.checked_mul(h).and_then(|n|n.checked_mul(w)).ok_or("grid size overflow")?;
                let end=position.checked_add(count).filter(|n|*n<=ids.len()).ok_or("vision grid exceeds prompt")?;
                let text=position-start;linear(&mut rows,text,base)?;
                let offset=base.checked_add(i64::try_from(text).map_err(|e|e.to_string())?).ok_or("position overflow")?;
                for time in 0..t {for y in 0..h {for x in 0..w {
                    let mut row=[0;3];for (out,v) in row.iter_mut().zip([time,y,x]) {
                        *out=offset.checked_add(i64::try_from(v).map_err(|e|e.to_string())?).ok_or("position overflow")?;
                    }rows.push(row);
                }}}
                base=rows.last().unwrap().iter().max().unwrap().checked_add(1).ok_or("position overflow")?;
                start=end;
            }
            if image!=images.len() || video!=videos.len(){return Err("unused vision grids".into());}
            linear(&mut rows,ids.len()-start,base)?;
        }
        if rows.len()!=ids.len(){return Err("position row count differs from prompt".into());}
        if request["history_rows"].as_u64().ok_or("missing history length")?>0 {
            let previous=tail(&request["history"][POS])?;
            let offset=previous.iter().max().unwrap().checked_add(1).ok_or("history position overflow")?;
            for row in &mut rows {for v in row {*v=v.checked_add(offset).ok_or("history position overflow")?;}}
        }
        Ok(rows)
    }
    fn apply(&self,request:Value)->Result<Value> {
        if request["version"]!=1{return Err("unsupported position protocol".into());}
        let ids:Vec<u32>=serde_json::from_value(request["input_ids"].clone()).map_err(|e|e.to_string())?;
        if ids.is_empty(){return Err("empty position prompt".into());}
        let assembled=request["assembled"].as_bool().ok_or("missing assembly mode")?;
        let rows=if assembled {vec![tail(&request["field_tails"][POS])?]}else{self.positions(&request,&ids)?};
        let mut base=*rows.last().unwrap();for v in &mut base{*v=v.checked_add(1).ok_or("decode position overflow")?;}
        Ok(json!({"version":1,"fields":if assembled{json!({})}else{json!({POS:rows})},"metadata":{BASE:base}}))
    }
}
struct PositionService {config:Arc<Config>}
impl omni_native_runtime::service_abi::Service for PositionService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let config=self.config.clone();Box::pin(async move {
            let result=match omni_native_runtime::task::submit_cpu(move||config.apply(serde_json::from_slice(&bytes).map_err(|e|e.to_string())?)) {
                Ok(done)=>done.await.unwrap_or_else(||Err("position worker stopped".into())),Err(error)=>Err(error.to_string()),
            };
            serde_json::to_vec(&result.unwrap_or_else(|error|json!({"version":1,"error":error}))).unwrap()
        })
    }
}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_qwen3_vl_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    fn position_service<'py>(py:Python<'py>,config:&str)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let config:Config=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if config.spatial_merge_size==0 || [config.image_token_id,config.video_token_id,config.vision_start_token_id].iter().collect::<std::collections::BTreeSet<_>>().len()!=3 {
            return Err(pyo3::exceptions::PyValueError::new_err("invalid position configuration"));
        }
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(PositionService {config:Arc::new(config)}));
        pyo3::types::PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    module.add_function(wrap_pyfunction!(position_service,module)?)
}
