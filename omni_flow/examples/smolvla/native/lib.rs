//! SmolVLA prompt semantics; resource ownership and joining stay in Compute Flow.
use serde_json::{json, Value};
use std::sync::Arc;
type Result<T> = std::result::Result<T, String>;

fn flatten<'a>(value: &'a Value, output: &mut Vec<&'a Value>) {
    if let Some(items) = value.as_array() {
        for item in items { flatten(item, output); }
    } else { output.push(value); }
}
fn control<'a>(request: &'a Value, name: &str) -> Result<Vec<&'a Value>> {
    let value = request["controls"].get(name).ok_or_else(||format!("missing {name}"))?;
    let mut result = Vec::new(); flatten(value, &mut result); Ok(result)
}
fn apply(request: Value) -> Result<Value> {
    if request["version"] != 1 {return Err("unsupported prompt protocol".into());}
    let ids = request["input_ids"].as_array().ok_or("missing input IDs")?;
    if ids.last() != Some(&json!(2)) {return Err("SmolVLA requires a trailing state placeholder".into());}
    let count = ids.len();
    if request["assembled"].as_bool().ok_or("missing assembly mode")? {
        let context = request["input_context"].get("smolvla_prefix_pad_mask")
            .ok_or("missing assembled prefix mask")?;
        let mut flattened=Vec::new(); flatten(context,&mut flattened);
        let valid=flattened.into_iter().map(|value|value.as_bool()
            .or_else(||value.as_i64().map(|v|v!=0)).ok_or_else(||"invalid prefix mask".into()))
            .collect::<Result<Vec<_>>>()?;
        if valid.len()!=count {return Err("assembled prefix mask length differs from IDs".into());}
        return Ok(json!({"version":1,"fields":{},"prefix_limit":0,
            "metadata":{"prefix_valid_mask":serde_json::to_string(&valid).map_err(|e|e.to_string())?}}));
    }
    let hashes = control(&request, "state_hash_id")?;
    if hashes.len()!=1 {return Err("state_hash_id must be scalar".into());}
    let hash = hashes[0].as_i64().map(|v|v as u64).or_else(||hashes[0].as_u64())
        .ok_or("invalid state hash")? & 0x7fff_ffff;
    let state = control(&request, "normalized_state")?;
    let mut state_rows = vec![vec![0f32;32];count];
    for (target,value) in state_rows[count-1].iter_mut().zip(state) {
        *target = value.as_f64().ok_or("state must be numeric")? as f32;
    }
    let language = control(&request, "language_attention_mask")?.into_iter().map(|value|
        value.as_bool().or_else(||value.as_i64().map(|v|v!=0)).ok_or_else(||"invalid language mask".into())
    ).collect::<Result<Vec<_>>>()?;
    let contexts=request["input_context"]["joined_ranges"].as_array().ok_or("missing joined ranges")?;
    if contexts.len()!=1 {return Err("expected one joined range context".into());}
    let ranges=contexts[0].as_array().ok_or("invalid joined ranges")?;
    let mut image_end=0usize;
    for range in ranges {
        let end=range.get(1).and_then(Value::as_u64).and_then(|v|usize::try_from(v).ok()).ok_or("invalid joined range")?;
        image_end=image_end.max(end);
    }
    if image_end.checked_add(language.len())!=Some(count-1) {return Err("joined image/language/state layout mismatch".into());}
    let mut valid=vec![true;count]; valid[image_end..count-1].copy_from_slice(&language);
    let mut mask=vec![false;count]; mask[count-1]=true;
    let mut blocks=vec![0i64;count]; blocks[count-1]=-1;
    Ok(json!({"version":1,"fields":{
        "smolvla_state_rows":state_rows,"smolvla_state_mask":mask,
        "smolvla_attention_block_ids":blocks,"smolvla_prefix_pad_mask":valid},
        "hash_patches":{(count-1).to_string():hash},"prefix_limit":0,
        "metadata":{"prefix_valid_mask":serde_json::to_string(&valid).map_err(|e|e.to_string())?}}))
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
fn omni_smolvla_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn migrated_join_preserves_padding_and_final_state_row() {
        let result=apply(json!({"version":1,"assembled":false,"input_ids":[10,11,12,13,2],
            "controls":{"state_hash_id":19,"normalized_state":(0..8).collect::<Vec<_>>(),
                "language_attention_mask":[true,false]},
            "input_context":{"joined_ranges":[[[0,2]]]}})).unwrap();
        let fields=&result["fields"];
        assert_eq!(fields["smolvla_state_mask"],json!([false,false,false,false,true]));
        assert_eq!(fields["smolvla_prefix_pad_mask"],json!([true,true,true,false,true]));
        assert_eq!(fields["smolvla_attention_block_ids"],json!([0,0,0,0,-1]));
        let rows=fields["smolvla_state_rows"].as_array().unwrap();
        assert!(rows[..4].iter().all(|row|row.as_array().unwrap().iter().all(|v|v==0.0)));
        assert_eq!(&rows[4].as_array().unwrap()[..8],json!((0..8).map(|i|i as f32).collect::<Vec<_>>()).as_array().unwrap());
        assert_eq!(result["hash_patches"],json!({"4":19}));
        assert_eq!(result["prefix_limit"],0);
    }
}
