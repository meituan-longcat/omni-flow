//! Split-encoder input semantics. Scheduling and resource lifetimes belong to
//! the shared generate owner; SGLang consumes its unchanged multimodal protocol.
use std::{collections::BTreeMap,sync::Arc};
use serde_json::{Value,Map,json};
use sha2::{Digest,Sha256};
use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
type Result<T> = std::result::Result<T,String>;
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    external_kv:bool, encoder_len:usize, page_size:usize, decoder_start:u32, hash_field:String,
    language_ids:BTreeMap<String,u32>, task_ids:BTreeMap<String,u32>,
    timestamp_id:u32, no_timestamp_id:u32,
}
#[derive(Clone)]
struct Service {config:Config,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge}
fn flatten(input:Value)->Result<Map<String,Value>> {
    let groups=match input["kind"].as_str() {
        Some("mapping")=>vec![&input["value"]],
        Some("grouped")=>input["value"]["groups"].as_array().ok_or("missing input groups")?
            .iter().chain(std::iter::once(&input["value"]["extras"])).collect(),
        _=>return Err("invalid generate input mapping".into()),
    };
    let mut fields=Map::new();
    for group in groups {for (name,value) in group.as_object().ok_or("invalid input group")? {
        if fields.insert(name.clone(),value.clone()).is_some(){return Err(format!("duplicate input field: {name}"));}
    }}
    Ok(fields)
}
fn truth(value:&Value)->bool {
    match value {Value::Null=>false,Value::Bool(v)=>*v,Value::String(v)=>!v.is_empty(),
        Value::Array(v)=>!v.is_empty(),Value::Object(v)=>!v.is_empty(),Value::Number(v)=>v.as_f64()!=Some(0.)}
}
fn prepare_controls(config:&Config,fields:&Value,rows:usize,bytes:&[u8])->Result<Map<String,Value>> {
    let mut params=match &fields["sampling_params"] {
        Value::String(s)=>serde_json::from_str::<Map<String,Value>>(s).map_err(|e|e.to_string())?,
        Value::Object(v)=>v.clone(),Value::Null=>Map::new(),_=>return Err("invalid sampling parameters".into()),
    };
    let language=params.remove("language").unwrap_or(Value::Null);
    let language=if language.is_null(){"en".into()}else{language.as_str().ok_or("language must be a string")?.trim().to_lowercase()};
    let task=params.remove("task").unwrap_or(Value::Null);
    let task=if !truth(&task){"transcribe".into()}else{task.as_str().ok_or("task must be a string")?.trim().to_lowercase()};
    let timestamps=truth(&params.remove("timestamp_granularities").unwrap_or(Value::Null));
    let prefix=vec![config.decoder_start,*config.language_ids.get(&language).ok_or("unknown Whisper language")?,
        *config.task_ids.get(&task).ok_or("unknown Whisper task")?,if timestamps {config.timestamp_id}else{config.no_timestamp_id}];
    let mut updates=Map::new();
    updates.insert("sampling_params".into(),Value::Object(params));
    if config.external_kv {
        let supplied:Vec<u32>=serde_json::from_value(fields["input_ids"].clone()).map_err(|e|e.to_string())?;
        if supplied!=prefix{return Err("decoder input IDs differ from requested decoder prefix".into());}
        let rows=rows;
        if rows!=config.encoder_len || config.page_size==0 || rows%config.page_size!=0 {
            return Err("encoder range must equal max_source_positions and be page aligned".into());
        }
        let digest=Sha256::digest(bytes);
        let hash=u64::from_be_bytes(digest[..8].try_into().unwrap());
        let mut hashes=(0..rows).map(|index|hash ^ (index as u64+1).wrapping_mul(0x9E3779B97F4A7C15)).collect::<Vec<_>>();
        hashes.extend(prefix.iter().copied().map(u64::from));
        let mut ids=vec![0;rows];ids.extend(prefix);
        updates.insert("input_ids".into(),json!(ids));
        updates.insert(config.hash_field.clone(),json!(hashes));
        updates.insert("prefill_len".into(),json!(ids.len()));
        let cap=match &fields["kv_prefix_len"] {
            Value::Null=>rows,
            value=>{
                let limit=usize::try_from(value.as_u64().ok_or("KV prefix limit must be nonnegative")?).map_err(|e|e.to_string())?;
                if limit>ids.len(){return Err("KV prefix limit exceeds the expanded prompt".into());}
                limit.min(rows)
            },
        };
        updates.insert("kv_prefix_len".into(),json!(cap));
        let mut extra=match &fields["input_extra_infos"] {
            Value::Null=>Map::new(),Value::Object(value)=>value.clone(),
            Value::String(value)=>serde_json::from_str::<Map<String,Value>>(value).map_err(|e|e.to_string())?,
            _=>return Err("invalid scheduler metadata".into()),
        };
        let mut ranges=extra.remove("prefill_atomic_ranges").map(|value|
            serde_json::from_value::<Vec<[usize;2]>>(value).map_err(|e|e.to_string()))
            .transpose()?.unwrap_or_default();
        if !ranges.contains(&[0,rows]) {ranges.push([0,rows]);}
        ranges.sort_unstable();
        // Keep caller constraints and let the shared planner validate
        // overlap, bounds and chunk geometry; never silently replace them.
        extra.insert("prefill_atomic_ranges".into(),json!(ranges));
        updates.insert("input_extra_infos".into(),Value::Object(extra));
    }else{updates.insert("input_ids".into(),json!(prefix));}
    Ok(updates)
}
impl Service {
    async fn prepare(&self,input:Value)->Result<BusinessReply> {
        let mut fields=flatten(input)?;
        let names=["input_ids","encoder_hidden_states","sampling_params","input_extra_infos","kv_prefix_len"];
        let mut selected=Map::new();
        for name in names {if let Some(value)=fields.get(name){selected.insert(name.into(),value.clone());}}
        let materialized=self.resources.materialize_binary(selected,Some("encoder_hidden_states")).await.map_err(|e|e.to_string())?;
        let config=self.config.clone();
        let job=omni_native_runtime::task::submit_cpu(move||->Result<BusinessReply> {
            let mut tensors=materialized.binary.ok_or("missing encoder tensor")?;
            if tensors.len()!=1{return Err("expected exactly one encoder tensor".into());}
            let tensor=tensors.pop().unwrap();
            if tensor.spec.shape.len()!=2{return Err("encoder tensor must have shape [T,D]".into());}
            let updates=prepare_controls(&config,&materialized.fields,tensor.spec.shape[0],&tensor.bytes)?;
            // Replace only adapted controls; preserve the original encoder
            // descriptor and its request owner for the shared native reader.
            fields.extend(omni_flow_data_flow_v2::sdk::graph_output::fields(updates).map_err(|e|e.to_string())?);
            Ok(BusinessReply::Input(json!({"kind":"mapping","value":fields})))
        }).map_err(|e|e.to_string())?;
        job.await.ok_or("Whisper input worker stopped")?
    }
}
impl omni_native_runtime::service_abi::Service for Service {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let service=self.clone();
        Box::pin(async move {
            let result=async {
                let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                if request.version!=1{return Err("unsupported business protocol".into());}
                match request.call {
                    BusinessCall::Prepare {input,..}=>service.prepare(input).await,
                    BusinessCall::Output {fields,..}=>Ok(BusinessReply::Frames(vec![fields])),
                    // Stateless adapter: Prepare's actual IO is joined by the
                    // existing generate owner before Finish/Release and MM cleanup.
                    BusinessCall::Cancel {..}|BusinessCall::Finish {..}|BusinessCall::Release {..}=>Ok(BusinessReply::Complete),
                }
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_whisper_input_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    fn service<'py>(py:Python<'py>,config:&str,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let config:Config=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let resources=omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into());
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(Service {config,resources}));
        pyo3::types::PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    module.add_function(wrap_pyfunction!(service,module)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config(external_kv:bool,page_size:usize)->Config {
        Config {external_kv,encoder_len:3,page_size,decoder_start:10,hash_field:"joined_hash_ids".into(),
            language_ids:BTreeMap::from([("en".into(),1),("zh".into(),2)]),
            task_ids:BTreeMap::from([("transcribe".into(),3),("translate".into(),4)]),
            timestamp_id:6,no_timestamp_id:5}
    }
    #[test]
    fn expanded_encoder_and_decoder_layout_uses_feature_content_hash() {
        for page_size in [1,3] {
            let config=config(true,page_size);
            let fields=json!({"input_ids":[10,1,3,5],"sampling_params":{"temperature":0.0}});
            let bytes=(0u32..12).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            let adapted=prepare_controls(&config,&fields,3,&bytes).unwrap();
            assert_eq!(adapted["input_ids"],json!([0,0,0,10,1,3,5]));
            assert_eq!(adapted["prefill_len"],7);
            assert_eq!(adapted["kv_prefix_len"],3);
            let hashes=adapted["joined_hash_ids"].as_array().unwrap();
            assert_eq!(hashes.len(),7);
            assert!(hashes[..3].iter().all(|v|v.as_u64().is_some_and(|v|v!=0)));
            assert_eq!(&hashes[3..],json!([10,1,3,5]).as_array().unwrap());
            let mut changed=bytes.clone();changed[0]^=1;
            let changed=prepare_controls(&config,&fields,3,&changed).unwrap();
            assert_ne!(changed["joined_hash_ids"],adapted["joined_hash_ids"]);
            assert_eq!(adapted["sampling_params"],json!({"temperature":0.0}));
            assert_eq!(fields["input_ids"],json!([10,1,3,5]));
            assert_eq!(adapted["input_extra_infos"]["prefill_atomic_ranges"],json!([[0,3]]));
        }
    }
    #[test]
    fn complete_encoder_reuse_is_atomic_and_caps_decoder_prefix() {
        use omni_flow_llm_engine::planning::atomic_prefix;
        let config=Config {encoder_len:1500,..config(true,1)};
        for (matched,expected) in [(0,0),(1472,0),(1500,1500),(1501,1500),(1503,1500),(1504,1500)] {
            let fields=json!({"input_ids":[10,1,3,5],"kv_prefix_len":matched});
            let adapted=prepare_controls(&config,&fields,1500,b"audio").unwrap();
            let cap=adapted["kv_prefix_len"].as_u64().unwrap() as usize;
            assert_eq!(atomic_prefix(&[[0,1500]],1504,cap,16384).unwrap(),expected);
        }
    }
    #[test]
    fn controls_preserve_local_scheduler_constraints_and_validate_geometry() {
        let config=config(true,1);
        let fields=json!({"input_ids":[10,2,4,6],"sampling_params":
            {"language":" ZH ","task":"translate","timestamp_granularities":["word"],"temperature":0.5},
            "input_extra_infos":{"other":true,"prefill_atomic_ranges":[[3,4]]}});
        let adapted=prepare_controls(&config,&fields,3,b"audio").unwrap();
        assert_eq!(adapted["input_ids"],json!([0,0,0,10,2,4,6]));
        assert_eq!(adapted["sampling_params"],json!({"temperature":0.5}));
        assert_eq!(adapted["input_extra_infos"],json!({"other":true,"prefill_atomic_ranges":[[0,3],[3,4]]}));
        assert!(prepare_controls(&config,&fields,2,b"audio").is_err());
        assert!(prepare_controls(&Config {page_size:64,..config.clone()},&fields,3,b"audio").is_err());
        assert!(prepare_controls(&config,&json!({"input_ids":[99]}),3,b"audio").is_err());
        assert!(prepare_controls(&config,&json!({"input_ids":[10,1,3,5],"kv_prefix_len":8}),3,b"audio").is_err());
        let local=prepare_controls(&Config {external_kv:false,..config},&json!({}),3,b"audio").unwrap();
        assert_eq!(local["input_ids"],json!([10,1,3,5]));
        assert!(!local.contains_key("joined_hash_ids"));
    }
}
