//! Lance modality layout; all request IO and lifetime stay in shared Compute Flow.
use serde_json::{json,Value};
use std::sync::Arc;
type Result<T> = std::result::Result<T,String>;
fn number(v:&Value)->Result<usize>{v.as_u64().and_then(|v|usize::try_from(v).ok()).ok_or_else(||"invalid nonnegative layout coordinate".into())}
fn flatten(v:&Value,out:&mut Vec<i64>)->Result<()> {
    if let Some(rows)=v.as_array(){for row in rows {flatten(row,out)?;}}
    else {out.push(v.as_i64().ok_or("layout control must be integral")?);}
    Ok(())
}
fn ints(r:&Value,name:&str)->Result<Vec<i64>> {
    let mut out=Vec::new();if let Some(v)=r["controls"].get(name){flatten(v,&mut out)?;}Ok(out)
}
fn positions(length:usize,codes:&[i32],blocks:&[(usize,usize,[usize;3])])->Result<Vec<[i64;3]>> {
    let mut result=vec![[0;3];length];let mut cursor=0;let mut next=0i64;
    for &(start,end,mut shape) in blocks {
        if start<cursor || start>=end || end>length {return Err("overlapping or invalid visual blocks".into());}
        for item in &mut result[cursor..start] {*item=[next;3];next+=1;}
        let count=end-start;
        let volume=|shape:[usize;3]|shape[0].checked_mul(shape[1]).and_then(|n|n.checked_mul(shape[2]));
        if volume(shape)!=Some(count) {
            if shape[1]%2!=0 || shape[2]%2!=0 {return Err("visual grid/token mismatch".into());}
            shape[1]/=2;shape[2]/=2;
            if volume(shape)!=Some(count){return Err("merged visual grid/token mismatch".into());}
        }
        let [t,h,w]=shape;let mut row=start;
        for tt in 0..t {for hh in 0..h {for ww in 0..w {
            result[row]=[next+(tt as i64)*2,next+hh as i64,next+ww as i64];row+=1;
        }}}
        next+=((t-1)*2).max(h-1).max(w-1) as i64+1;cursor=end;
    }
    for item in &mut result[cursor..] {*item=[next;3];next+=1;}
    for (code,anchor) in [(4,1000),(3,2000)] {
        if let Some(first)=codes.iter().position(|value|*value==code) {
            let delta=anchor-result[first][0];
            for (row,&value) in result.iter_mut().zip(codes){if value==code {row[0]+=delta;}}
        }
    }
    Ok(result)
}
fn apply(r:Value)->Result<Value> {
    if r["version"]!=1 {return Err("unsupported prompt protocol".into());}
    let ids=r["input_ids"].as_array().ok_or("missing IDs")?;let length=ids.len();
    let prefix=number(&r["history_rows"])?;
    let mut history=Vec::new();
    if let Some(blocks)=r["history_metadata"]["lance"]["blocks"].as_array() {
        for block in blocks {if number(&block["end"])?<=prefix {history.push(block.clone());}}
    }
    let mut fields=json!({});
    if length>0 {
        let mut layout=r["controls"]["lance_modality_kinds_json"].clone();
        if layout.is_null() || layout.as_array().is_some_and(Vec::is_empty) {layout=json!({});}
        while let Some(rows)=layout.as_array(){if rows.len()!=1 {break;}layout=rows[0].clone();}
        if let Some(text)=layout.as_str(){layout=serde_json::from_str(if text.is_empty(){"{}"}else{text}).map_err(|e|e.to_string())?;}
        if !layout.is_object() || layout.get("version").is_some_and(|v|v!=1) {return Err("invalid Lance layout version".into());}
        let kinds=layout["kinds"].as_array().cloned().unwrap_or_default();
        let ranges=if r["assembled"]==false {
            r["input_context"]["joined_ranges"][0].as_array().ok_or("missing joined ranges")?.clone()
        }else {
            let values=r["controls"]["modality_ranges"].as_array().ok_or("missing range controls")?;
            if values.is_empty(){Vec::new()}else if values.len()==1 {values[0].as_array().ok_or("invalid ranges")?.clone()}
            else{return Err("multiple assembled layouts".into());}
        };
        if ranges.len()!=kinds.len(){return Err("layout/range count mismatch".into());}
        let system=layout.get("system_end").map(number).transpose()?.unwrap_or(0);
        if system>length {return Err("system boundary exceeds prompt".into());}
        let text=layout["text_ranges"].as_array().cloned().unwrap_or_default();
        let mut codes=vec![0i32;length];
        if text.is_empty(){codes[..system].fill(-1);}else {
            codes.fill(-1);let offsets=ints(&r,"modality_offset")?;let sizes=ints(&r,"modality_source_length")?;
            if offsets.len()!=sizes.len() || offsets.len()!=ranges.len(){return Err("source ranges differ from joined layout".into());}
            let remap=|point:usize|->Result<usize>{
                let mut mapped=point as i128;
                for ((&offset,&size),range) in offsets.iter().zip(&sizes).zip(&ranges) {
                    if offset<0 || size<0{return Err("negative modality source range".into());}
                    let end=(offset as i128)+(size as i128);let point=point as i128;
                    if (offset as i128)<point && point<end{return Err("text condition overlaps modality".into());}
                    if point>=end {mapped+=number(&range[1])? as i128-number(&range[0])? as i128-size as i128;}
                }
                usize::try_from(mapped).map_err(|_|"remapped boundary overflow".into())
            };
            for range in text {let start=remap(number(&range[0])?)?;let end=remap(number(&range[1])?)?;
                if start>end || end>length {return Err("text condition exceeds prompt".into());}codes[start..end].fill(0);}
        }
        let vae=ints(&r,"vae_spatial_shapes")?;let vit=ints(&r,"vit_grid_thw")?;let mut vi=0;let mut ti=0;
        let mut blocks=Vec::new();
        for (kind,range) in kinds.iter().zip(&ranges) {
            let (shape,index,code)=match kind.as_str(){Some("cond_vae_image")=>(&vae,&mut vi,2),Some("cond_vit_image")=>(&vit,&mut ti,4),_=>return Err("unknown visual modality".into())};
            let grid=shape.get(*index..*index+3).ok_or("missing visual grid")?;*index+=3;
            let shape=[grid[0].max(1) as usize,grid[1].max(1) as usize,grid[2].max(1) as usize];
            let start=number(&range[0])?;let end=number(&range[1])?;
            if start>=end || end>length{return Err("invalid visual range".into());}
            let left=start.saturating_sub(1);let right=(end+1).min(length);codes[left..right].fill(code);
            blocks.push((start,end,shape));
            let coordinate=|n:usize|prefix.checked_add(n).ok_or("history boundary overflow");
            history.push(json!({"start":coordinate(left)?,"end":coordinate(right)?,
                "inner_start":coordinate(start)?,"inner_end":coordinate(end)?,"attention":"full","modality":code,"shape":shape}));
        }
        blocks.sort_by_key(|b|b.0);
        if r["assembled"]==false {fields=json!({"lance_modality_codes":codes,"lance_forward_position_ids":positions(length,&codes,&blocks)?});}
    }
    let ranges=history.iter().filter(|b|b["attention"]=="full").map(|b|json!([b["start"],b["end"]])).collect::<Vec<_>>();
    Ok(json!({"version":1,"fields":fields,"metadata":{"prefill_atomic_ranges":ranges},"history_metadata":{"lance":{"version":1,"blocks":history}}}))
}
struct PromptService;
impl omni_native_runtime::service_abi::Service for PromptService {
    fn call(&self, bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        Box::pin(async move {
            let result=match omni_native_runtime::task::submit_cpu(move||{
                let request=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?; apply(request)
            }) {
                Ok(done)=>done.await.unwrap_or_else(||Err("prompt worker completion lost".into())),
                Err(error)=>Err(error.to_string()),
            };
            serde_json::to_vec(&result.unwrap_or_else(|error|json!({"version":1,"error":error}))).unwrap()
        })
    }
}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_lance_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    fn prompt_service(py:Python<'_>)->PyResult<Bound<'_,pyo3::types::PyCapsule>> {
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(PromptService));
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    module.add_function(wrap_pyfunction!(prompt_service,module)?)
}
