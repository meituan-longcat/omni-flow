//! BAGEL layout semantics, using the shared prompt service ABI.
use serde_json::{json, Value};
use std::sync::Arc;
type Result<T> = std::result::Result<T, String>;
fn number(value:&Value)->Result<usize> {
    value.as_u64().and_then(|v|usize::try_from(v).ok()).ok_or_else(||"invalid layout boundary".into())
}
fn apply(request:Value)->Result<Value> {
    if request["version"]!=1 {return Err("unsupported prompt protocol".into());}
    let ids=request["input_ids"].as_array().ok_or("missing prompt IDs")?;
    let prefix=number(&request["history_rows"])?;
    let total=prefix.checked_add(ids.len()).ok_or("history length overflow")?;
    let previous=&request["history_metadata"]["bagel"];
    let retained=|name:&str|->Result<Vec<Value>> {
        let mut result=Vec::new();
        if let Some(rows)=previous[name].as_array() {
            for row in rows {if number(&row["end"])?<=prefix {result.push(row.clone());}}
        }
        Ok(result)
    };
    let mut blocks=retained("blocks")?;
    let mut rounds=retained("rounds")?;
    let mut compression=0usize;
    for block in &blocks {
        let length=number(&block["end"] )?.checked_sub(number(&block["start"])?).filter(|v|*v>0).ok_or("invalid retained block")?;
        compression=compression.checked_add(length-1).ok_or("compression overflow")?;
    }
    let ranges=if ids.is_empty() {Vec::new()}else if request["assembled"]==false {
        let contexts=request["input_context"]["joined_ranges"].as_array().ok_or("missing joined ranges")?;
        if contexts.len()!=1 {return Err("expected one joined layout".into());}
        contexts[0].as_array().ok_or("invalid joined ranges")?.clone()
    }else {
        let supplied=request["controls"]["modality_ranges"].as_array().ok_or("missing modality range occurrences")?;
        if supplied.is_empty() {
            if ids.iter().any(|id|id==151654 || id==151655) {
                return Err("assembled multimodal prompt requires explicit modality_ranges".into());
            }
            Vec::new()
        }else {
            if supplied.len()!=1 {return Err("expected one assembled modality layout".into());}
            supplied[0].as_array().ok_or("invalid assembled modality ranges")?.clone()
        }
    };
    let mut added=Vec::new();
    for range in ranges {
        let raw_start=number(&range[0])?;let raw_end=number(&range[1])?;
        if raw_start>=raw_end || raw_end>ids.len() {return Err("invalid modality range".into());}
        let token=ids[raw_start].as_u64().ok_or("invalid placeholder")?;
        if ![151654,151655].contains(&token) || ids[raw_start..raw_end].iter().any(|v|v.as_u64()!=Some(token)) {
            return Err("BAGEL modality must be a homogeneous supported placeholder".into());
        }
        let (start,end)=if raw_start>0 && raw_end<ids.len() && ids[raw_start-1]==151652 && ids[raw_end]==151653 {
            (raw_start-1,raw_end+1)
        }else{(raw_start,raw_end)};
        added.push(json!({"start":prefix.checked_add(start).ok_or("block overflow")?,
            "end":prefix.checked_add(end).ok_or("block overflow")?,
            "attention":"joint_full","modality":if token==151655 {"vae"}else{"vit"}}));
    }
    added.sort_by_key(|block|block["start"].as_u64());
    let mut end=prefix;
    for block in &mut added {
        let start=number(&block["start"])?;let stop=number(&block["end"])?;
        if start<end {return Err("overlapping source-image blocks".into());}
        block["rope_position"]=start.checked_sub(compression).ok_or("invalid compressed position")?.into();
        compression=compression.checked_add(stop-start-1).ok_or("compression overflow")?;
        end=stop;
    }
    blocks.extend(added);
    if !ids.is_empty() {rounds.push(json!({"start":prefix,"source_end":end,"end":total}));}
    let atomic=blocks.iter().filter(|row|row["attention"]=="joint_full")
        .map(|row|json!([row["start"],row["end"]])).collect::<Vec<_>>();
    let namespace=json!({"version":1,"blocks":blocks,"rounds":rounds,
        "rope_length":total.checked_sub(compression).ok_or("invalid compressed length")?});
    Ok(json!({"version":1,"fields":{},"metadata":{"prefill_atomic_ranges":atomic},
        "history_metadata":{"bagel":namespace}}))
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
fn omni_bagel_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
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
