//! Assembly mapping semantics shared by native input preparation and emission.
//! Values may be Arc-backed views; aliasing clones ownership, not tensor data.
use std::{collections::BTreeMap, io::{Error, ErrorKind, Result}};

#[derive(Default, serde::Deserialize)]
pub struct Mappings {
    /// Concatenate row occurrences in declared source order before layout
    /// assembly. Each source is consumed once; bytes and owners are moved.
    #[serde(default, rename="assembled_input_concat_map")]
    pub concatenations: BTreeMap<String, Vec<String>>,
    /// Ordered, because an alias may read an alias produced immediately before it.
    #[serde(default, rename="assembled_input_name_map", deserialize_with="ordered_mapping")]
    pub aliases: Vec<(String, String)>,
    #[serde(default, rename="sequence_output_fields", deserialize_with="ordered_mapping")]
    pub sequence: Vec<(String, String)>,
    #[serde(default, rename="terminal_output_fields", deserialize_with="ordered_mapping")]
    pub terminal: Vec<(String, String)>,
}
fn ordered_mapping<'de, D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Vec<(String,String)>, D::Error> {
    struct Ordered;
    impl<'de> serde::de::Visitor<'de> for Ordered {
        type Value = Vec<(String,String)>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("a string field mapping") }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
            let mut pairs=Vec::new();
            while let Some(pair)=map.next_entry()? { pairs.push(pair); }
            Ok(pairs)
        }
    }
    deserializer.deserialize_map(Ordered)
}
pub struct Exports<T> {
    pub sequence: Option<BTreeMap<String, T>>,
    terminal: Vec<(String, String, Option<T>)>,
}
impl<T> Default for Exports<T> {
    fn default() -> Self { Self { sequence: None, terminal: Vec::new() } }
}
impl Mappings {
    pub fn concatenate<T>(&self, groups: &mut Vec<BTreeMap<String, Vec<T>>>) -> Result<()> {
        if self.concatenations.is_empty() { return Ok(()); }
        let mut consumed = std::collections::BTreeSet::new();
        for (target, sources) in &self.concatenations {
            if target.is_empty() || sources.is_empty() || sources.iter().any(String::is_empty)
                || sources.iter().collect::<std::collections::BTreeSet<_>>().len() != sources.len() {
                return Err(Error::new(ErrorKind::InvalidInput, "invalid ordered input concatenation"));
            }
            if groups.iter().any(|group|group.contains_key(target)) && !sources.contains(target) {
                return Err(Error::new(ErrorKind::InvalidInput, "input concatenation would overwrite an unrelated field"));
            }
            for source in sources {
                if !consumed.insert(source) {
                    return Err(Error::new(ErrorKind::InvalidInput, "input concatenation repeats a consumed source"));
                }
                if !groups.iter().any(|group|group.contains_key(source)) {
                    return Err(Error::new(ErrorKind::InvalidInput,
                        format!("input concatenation source absent: {source}")));
                }
            }
        }
        // Validate every declaration before changing any original facet.
        let mut inputs = BTreeMap::<_,Vec<T>>::new();
        for group in groups.iter_mut() { for source in &consumed {
            if let Some(mut rows)=group.remove(*source) { inputs.entry(*source).or_default().append(&mut rows); }
        } }
        let mut outputs = BTreeMap::new();
        for (target,sources) in &self.concatenations {
            let mut rows=Vec::new();
            for source in sources { rows.append(inputs.get_mut(source).expect("validated concatenation source")); }
            outputs.insert(target.clone(),rows);
        }
        groups.push(outputs);
        Ok(())
    }
    pub fn assemble<T: Clone>(&self, controls: &BTreeMap<String, T>, row: BTreeMap<String, T>) -> BTreeMap<String, T> {
        let mut values = controls.clone();
        values.extend(row);
        // Graph injection includes node configuration alongside data. These
        // settings have already been consumed by the graph/factory; they are
        // not history columns. Keep request controls and unknown fields intact
        // so downstream validation still rejects unsupported business inputs.
        for name in ["full_text_ids", "assemble_input", "count_scope", "session_hold",
            "strip_bos_on_append", "as_llm_prefill", "output_after_completion", "assembled_input_name_map",
            "assembled_input_concat_map", "sequence_output_fields", "terminal_output_fields"] {
            values.remove(name);
        }
        for (source, target) in &self.aliases {
            if let Some(value) = values.get(source).cloned() { values.insert(target.clone(), value); }
        }
        values
    }
    /// Exported values must already carry their graph transport ownership. This
    /// projection neither allocates nor invents tensor/resource descriptors.
    pub fn exports<T: Clone>(&self, values: &BTreeMap<String, T>) -> Exports<T> {
        Exports {
            sequence: (!self.sequence.is_empty()).then(|| self.sequence.iter()
                .filter_map(|(source, target)| values.get(source).map(|value| (target.clone(), value.clone()))).collect()),
            terminal: self.terminal.iter().map(|(source, target)|
                (source.clone(), target.clone(), values.get(source).cloned())).collect(),
        }
    }
}
impl<T: Clone> Exports<T> {
    /// Only the full-text occurrence receives terminal side inputs. Stage the
    /// additions so collision/missing-input errors cannot partly mutate it.
    pub fn complete(&self, fields: &mut BTreeMap<String, T>) -> Result<()> {
        if self.terminal.is_empty() || (!fields.contains_key("full_output_text") && !fields.contains_key("finish")) { return Ok(()); }
        let mut targets = std::collections::BTreeSet::new();
        for (source, target, value) in &self.terminal {
            if fields.contains_key(target) || !targets.insert(target) {
                return Err(Error::new(ErrorKind::InvalidInput, format!("terminal output field collision: {target}")));
            }
            if value.is_none() {
                return Err(Error::new(ErrorKind::InvalidInput, format!("terminal output source absent: {source}")));
            }
        }
        for (_, target, value) in &self.terminal {
            fields.insert(target.clone(), value.as_ref().expect("validated terminal source").clone());
        }
        Ok(())
    }
}
/// Project rows of an existing graph tensor without inventing a new grant.
/// The original generate output owner remains live through the graph ACK.
pub fn graph_row_slice(item:&serde_json::Value,start:usize,rows:usize)->Result<serde_json::Value> {
    use serde_json::json;
    let invalid=||Error::new(ErrorKind::InvalidInput,"invalid graph row projection");
    if item["__omni_transport_adapter_v1__"]!="omni.tensor-meta/v1" {return Err(invalid());}
    let mut out=item.clone();let value=&mut out["value"];
    let shape:Vec<usize>=serde_json::from_value(value["shape"].clone())?;
    let total=*shape.first().ok_or_else(invalid)?;
    if start.checked_add(rows).is_none_or(|end|end>total) {return Err(invalid());}
    if value["source"].is_null() {
        let data=value["value"].as_array().ok_or_else(invalid)?;
        if data.len()!=total {return Err(invalid());}
        value["value"]=json!(&data[start..start+rows]);
    }else {
        let mut view:omni_flow_data_flow_v2::tmp_param::TensorSpec=serde_json::from_value(value["source"]["view"].clone())?;
        if view.shape!=shape {return Err(invalid());}
        let strides=view.strides().map_err(|e|Error::other(e.to_string()))?;
        let shift=if rows==0 {0}else{start.checked_mul(strides[0]).and_then(|n|n.checked_mul(view.element_bytes())).ok_or_else(invalid)?};
        view.offset=view.offset.checked_add(shift).ok_or_else(invalid)?;
        view.shape[0]=rows;view.strides=strides;
        value["source"]["view"]=serde_json::to_value(view)?;
    }
    value["shape"][0]=json!(rows);Ok(out)
}
/// Business transformations run through the same retained native ABI as prompt
/// hooks. They do not own graph admission, ACKs, MM allocation or publication.
/// Tensor fields remain original graph descriptors; an adapter must obtain any
/// new storage through the shared native resource service, never forge a view.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(tag="operation", rename_all="snake_case", deny_unknown_fields)]
pub enum BusinessCall {
    Prepare {activation:String, context:serde_json::Value, input:serde_json::Value},
    Output {activation:String, fields:serde_json::Map<String,serde_json::Value>},
    /// Signal only. Finish is still required to join accepted business IO.
    /// May precede Prepare delivery: remember cancellation until Finish.
    Cancel {activation:String},
    /// No further output is accepted. Join all business IO before returning.
    /// Unknown/failed Prepare and repeated Finish must be safe.
    Finish {activation:String, cancelled:bool},
    /// Called after original request operations drain, including idle sessions.
    Release {context:serde_json::Value},
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(tag="kind", content="value", rename_all="snake_case", deny_unknown_fields)]
pub enum BusinessReply {
    Input(serde_json::Value),
    /// This activation has no model input yet. Complete its original lifecycle;
    /// business accumulation may survive until a later activation or Release.
    Deferred,
    Frames(Vec<serde_json::Map<String,serde_json::Value>>),
    Complete,
    Error(String),
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusinessRequest {pub version:u32, pub call:BusinessCall}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusinessResponse {pub version:u32, pub reply:BusinessReply}

pub async fn call_business(service:&std::sync::Arc<omni_native_runtime::service_abi::NativeService>,call:BusinessCall)->Result<BusinessReply> {
    // Cancellation is a nonblocking control submission. It must still reach
    // the provider while its computation workers are saturated.
    let cancellation=matches!(&call,BusinessCall::Cancel {..});
    let bytes=serde_json::to_vec(&BusinessRequest {version:1,call})?;
    let pending=if cancellation {service.call(&bytes)}else{service.call_in_domain(&bytes)};
    let response=pending.await.ok_or_else(||Error::new(ErrorKind::Interrupted,"native business call cancelled"))?
        .map_err(|error|Error::other(error.to_string()))?;
    let response:BusinessResponse=serde_json::from_slice(&response)?;
    if response.version!=1 {return Err(Error::new(ErrorKind::InvalidData,"unsupported native business response version"));}
    match response.reply {BusinessReply::Error(message)=>Err(Error::other(message)),reply=>Ok(reply)}
}
/// A native business projection uses the output tensor-meta ABI. On return
/// to generate it becomes an input allocation descriptor, without allocating
/// or changing its physical source. Never traverse arbitrary control payloads.
fn business_inputs(mut input:serde_json::Value)->Result<serde_json::Value> {
    use serde_json::Value;
    fn occurrence(value:&mut Value)->Result<()> {
        match value {
            Value::Array(items)=>{for item in items {occurrence(item)?;}},
            Value::Object(object) if object.get("__omni_transport_adapter_v1__").is_some_and(|tag|tag=="omni.tensor-meta/v1")=>{
                if object.len()!=2 {return Err(Error::new(ErrorKind::InvalidData,"invalid native business tensor descriptor"));}
                let meta:omni_flow_data_flow_v2::sdk::metadata::MetaInfo=serde_json::from_value(object["value"].clone())?;
                object.insert("__omni_transport_adapter_v1__".into(),Value::String("omni.allocation-info/v1".into()));
                object.insert("value".into(),serde_json::to_value(&*meta.allocation)?);
            },
            _=>{},
        }
        Ok(())
    }
    fn fields(value:&mut Value)->Result<()> {
        for value in value.as_object_mut().ok_or_else(||Error::new(ErrorKind::InvalidData,"invalid native business input fields"))?.values_mut() {
            occurrence(value)?;
        }
        Ok(())
    }
    match input["kind"].as_str() {
        Some("mapping")=>fields(&mut input["value"])?,
        Some("grouped")=>{
            for group in input["value"]["groups"].as_array_mut().ok_or_else(||Error::new(ErrorKind::InvalidData,"invalid native business input groups"))? {fields(group)?;}
            if let Some(extras)=input["value"].get_mut("extras") {fields(extras)?;}
        },
        _=>{}, // Original payload deserialization reports unsupported envelopes.
    }
    Ok(input)
}
/// A binding to Control Flow's existing activation identity. This is only an
/// ABI adapter: admission, cancellation state and completion remain in the
/// original generate lifecycle. It never creates or schedules an activation.
pub struct BusinessAdapter {
    service:std::sync::Arc<omni_native_runtime::service_abi::NativeService>,
    activation:String,
}
impl BusinessAdapter {
    pub fn new(service:std::sync::Arc<omni_native_runtime::service_abi::NativeService>,activation:String)->Result<Self> {
        if activation.is_empty() {return Err(Error::new(ErrorKind::InvalidInput,"native business adapter requires Control Flow activation_id"));}
        service.require_execution_domain().map_err(|error|Error::new(ErrorKind::InvalidInput,error))?;
        Ok(Self {service,activation})
    }
    pub async fn prepare(&self,context:serde_json::Value,input:serde_json::Value)->Result<Option<serde_json::Value>> {
        match call_business(&self.service,BusinessCall::Prepare {activation:self.activation.clone(),context,input}).await? {
            BusinessReply::Input(input)=>Ok(Some(business_inputs(input)?)),
            BusinessReply::Deferred=>Ok(None),
            _=>Err(Error::new(ErrorKind::InvalidData,"native business prepare requires input reply")),
        }
    }
    pub async fn output(&self,fields:serde_json::Map<String,serde_json::Value>)->Result<Vec<serde_json::Map<String,serde_json::Value>>> {
        match call_business(&self.service,BusinessCall::Output {activation:self.activation.clone(),fields}).await? {
            BusinessReply::Frames(frames)=>Ok(frames),
            _=>Err(Error::new(ErrorKind::InvalidData,"native business output requires frames reply")),
        }
    }
    pub async fn cancel(&self)->Result<()> {
        complete(call_business(&self.service,BusinessCall::Cancel {activation:self.activation.clone()}).await?)
    }
    pub async fn finish(&self,cancelled:bool)->Result<()> {
        complete(call_business(&self.service,BusinessCall::Finish {activation:self.activation.clone(),cancelled}).await?)
    }
    pub async fn release(service:&std::sync::Arc<omni_native_runtime::service_abi::NativeService>,context:serde_json::Value)->Result<()> {
        complete(call_business(service,BusinessCall::Release {context}).await?)
    }
}
fn complete(reply:BusinessReply)->Result<()> {
    match reply {BusinessReply::Complete=>Ok(()),_=>Err(Error::new(ErrorKind::InvalidData,"native business lifecycle requires completion reply"))}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    struct BusinessFixture {
        calls:Arc<std::sync::Mutex<Vec<String>>>,
        finish_failures:Arc<std::sync::atomic::AtomicUsize>,
        version:u32,
    }
    impl omni_native_runtime::service_abi::Service for BusinessFixture {
        fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
            let request:BusinessRequest=serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request.version,1);
            let calls=self.calls.clone();let failures=self.finish_failures.clone();let version=self.version;
            Box::pin(async move {
                use serde_json::json;
                let (name,reply)=match request.call {
                    BusinessCall::Prepare {activation,mut input,..}=>{
                        assert_eq!(activation,"control-activation");
                        if input==json!("invalid") {("prepare",BusinessReply::Error("bad business input".into()))}
                        else if input=="defer" {("prepare",BusinessReply::Deferred)}
                        else {input["adapted"]=json!(true);("prepare",BusinessReply::Input(input))}
                    },
                    BusinessCall::Output {fields,..}=>("output",BusinessReply::Frames(vec![fields.clone(),fields])),
                    BusinessCall::Cancel {..}=>("cancel",BusinessReply::Complete),
                    BusinessCall::Finish {..}=>{
                        let failure=failures.fetch_update(std::sync::atomic::Ordering::SeqCst,std::sync::atomic::Ordering::SeqCst,|n|n.checked_sub(1)).is_ok();
                        ("finish",if failure {BusinessReply::Error("business IO still live".into())}else{BusinessReply::Complete})
                    },
                    BusinessCall::Release {..}=>("release",BusinessReply::Complete),
                };
                calls.lock().unwrap().push(name.into());
                serde_json::to_vec(&BusinessResponse {version,reply}).unwrap()
            })
        }
    }
    fn business_fixture(version:u32,failures:usize)->(Arc<omni_native_runtime::service_abi::NativeService>,Arc<std::sync::Mutex<Vec<String>>>) {
        use omni_native_runtime::service_abi::{NativeService,ExportedService};
        let calls=Arc::new(std::sync::Mutex::new(Vec::new()));
        let exported=Arc::new(ExportedService::new(Arc::new(BusinessFixture {calls:calls.clone(),version,
            finish_failures:Arc::new(std::sync::atomic::AtomicUsize::new(failures))})));
        (unsafe {NativeService::import(exported.table(),exported.clone())}.unwrap(),calls)
    }
    #[test]
    fn business_hook_creation_and_await_resume_use_interface_workers() {
        use omni_native_runtime::{execution_domain::{ExecutionDomain,Job},service_abi::{Service,ServiceFuture,ExportedService,NativeService},task};
        struct Hook;
        impl Service for Hook {
            fn call(&self,_:Vec<u8>)->ServiceFuture {
                // Both construction and polling can contain business work.
                assert_eq!(std::thread::current().name(),Some("llm-hook-worker"));
                Box::pin(async {
                    task::yield_once().await;
                    assert_eq!(std::thread::current().name(),Some("llm-hook-worker"));
                    serde_json::to_vec(&BusinessResponse {version:1,reply:BusinessReply::Complete}).unwrap()
                })
            }
        }
        let (send,recv)=std::sync::mpsc::channel::<Job>();
        let thread=std::thread::Builder::new().name("llm-hook-worker".into()).spawn(move || {
            while let Ok(job)=recv.recv(){job();}
        }).unwrap();
        let domain=ExecutionDomain::new(move |job|send.send(job).map_err(|_|"closed".into())).with_nonblocking_poll(true);
        let export=Arc::new(ExportedService::new(Arc::new(Hook)));
        let service=unsafe {NativeService::import(export.table(),export.clone())}.unwrap();
        let result={let _scope=ExecutionDomain::enter(Some(domain.clone()));
            task::submit_in_domain(async move {
                let adapter=BusinessAdapter::new(service,"control-activation".into()).unwrap();
                adapter.finish(false).await
            }).unwrap()};
        result.blocking_wait().unwrap().unwrap();drop(domain);thread.join().unwrap();
    }
    #[test]
    fn business_cancel_is_not_queued_behind_saturated_compute() {
        use omni_native_runtime::{execution_domain::{ExecutionDomain,Job},task};
        let (send,recv)=std::sync::mpsc::channel::<Job>();
        let thread=std::thread::spawn(move || {while let Ok(job)=recv.recv(){job();}});
        let domain=ExecutionDomain::new(move |job|send.send(job).map_err(|_|"closed".into()));
        let (release,wait)=std::sync::mpsc::channel();let (started,ready)=std::sync::mpsc::channel();
        let occupied={let _scope=ExecutionDomain::enter(Some(domain.clone()));
            task::submit_business_cpu(move ||{started.send(()).unwrap();wait.recv().unwrap();}).unwrap()};
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let (service,calls)=business_fixture(1,0);let (done,progress)=std::sync::mpsc::channel();
        let pending={let _scope=ExecutionDomain::enter(Some(domain.clone().with_nonblocking_poll(true)));
            task::submit_in_domain(async move {
                let adapter=BusinessAdapter::new(service,"control-activation".into()).unwrap();
                done.send(adapter.cancel().await).unwrap();
            }).unwrap()};
        let result=progress.recv_timeout(std::time::Duration::from_secs(5));
        release.send(()).unwrap();occupied.blocking_wait().unwrap();pending.blocking_wait().unwrap();
        result.unwrap().unwrap();assert_eq!(*calls.lock().unwrap(),["cancel"]);
        drop(domain);thread.join().unwrap();
    }
    #[test]
    fn business_native_abi_retains_owner_and_flattens_frames() {
        omni_native_runtime::task::block_on(async {
            let (service,calls)=business_fixture(1,0);
            let activation=BusinessAdapter::new(service.clone(),"control-activation".into()).unwrap();
            assert_eq!(activation.prepare(serde_json::json!({}),serde_json::json!({})).await.unwrap().unwrap()["adapted"],true);
            let fields=serde_json::json!({"token":[7]}).as_object().unwrap().clone();
            assert_eq!(activation.output(fields.clone()).await.unwrap(),vec![fields.clone(),fields]);
            activation.finish(false).await.unwrap();
            BusinessAdapter::release(&service,serde_json::json!({"request":{}})).await.unwrap();
            assert_eq!(*calls.lock().unwrap(),["prepare","output","finish","release"]);
        });
    }
    #[test]
    fn business_preparation_failure_and_cancel_still_join_retryable_fence() {
        omni_native_runtime::task::block_on(async {
            let (service,calls)=business_fixture(1,1);
            let activation=BusinessAdapter::new(service,"control-activation".into()).unwrap();
            assert!(activation.prepare(serde_json::json!({}),serde_json::json!("invalid")).await.unwrap_err().to_string().contains("bad business input"));
            activation.cancel().await.unwrap();
            assert!(activation.finish(true).await.unwrap_err().to_string().contains("IO still live"));
            activation.finish(true).await.unwrap();
            assert_eq!(*calls.lock().unwrap(),["prepare","cancel","finish","finish"]);
        });
    }
    #[test]
    fn deferred_business_still_finishes_and_releases_original_activation() {
        omni_native_runtime::task::block_on(async {
            let (service,calls)=business_fixture(1,0);
            let activation=BusinessAdapter::new(service.clone(),"control-activation".into()).unwrap();
            assert!(activation.prepare(serde_json::json!({}),serde_json::json!("defer")).await.unwrap().is_none());
            activation.finish(false).await.unwrap();
            BusinessAdapter::release(&service,serde_json::json!({"request":{}})).await.unwrap();
            assert_eq!(*calls.lock().unwrap(),["prepare","finish","release"]);
        });
    }
    #[test]
    fn business_inputs_convert_only_descriptor_occurrences() {
        use serde_json::json;
        use omni_flow_data_flow_v2::{sdk::graph_output,weight_share::Dtype};
        let source=json!({"request":7,"name":"hidden","view":{"shape":[2,3]}});
        let tensor=graph_output::tensor(vec![2,3],Dtype::Bf16,source.clone());
        let control=graph_output::value(json!({"__omni_transport_adapter_v1__":"business-value","value":tensor.clone()})).unwrap();
        for grouped in [false,true] {
            let fields=json!({"hidden":[[tensor.clone()]],"control":[control.clone()]});
            let input=if grouped {json!({"kind":"grouped","value":{"groups":[fields],"extras":{}}})}
                else {json!({"kind":"mapping","value":fields})};
            let input=business_inputs(input).unwrap();
            let fields=if grouped {&input["value"]["groups"][0]}else{&input["value"]};
            assert_eq!(fields["hidden"][0][0]["__omni_transport_adapter_v1__"],"omni.allocation-info/v1");
            assert_eq!(fields["hidden"][0][0]["value"]["source"],source);
            assert_eq!(fields["control"][0]["value"]["value"],control["value"]["value"]);
        }
        let mut bad=tensor;bad["value"]["unknown"]=json!(1);
        assert!(business_inputs(json!({"kind":"mapping","value":{"bad":[bad]}})).is_err());
    }
    #[test]
    fn business_requires_original_control_activation_identity() {
        let (service,_)=business_fixture(1,0);
        assert!(BusinessAdapter::new(service,String::new()).is_err());
    }
    #[test]
    fn business_rejects_protocol_version_mismatch() {
        omni_native_runtime::task::block_on(async {
            let (service,_)=business_fixture(2,0);
            let activation=BusinessAdapter::new(service,"control-activation".into()).unwrap();
            assert_eq!(activation.prepare(serde_json::json!({}),serde_json::json!({})).await.unwrap_err().kind(),ErrorKind::InvalidData);
        });
    }
    #[test]
    fn graph_row_projection_preserves_original_grant_and_strides() {
        let item=serde_json::json!({"__omni_transport_adapter_v1__":"omni.tensor-meta/v1","value":{
            "shape":[3,2],"source":{"binding":{"generation":7},"view":{"dtype":"f32","shape":[3,2],"strides":[4,1],"offset":8}}}});
        let slice=graph_row_slice(&item,1,1).unwrap();
        assert_eq!(slice["value"]["source"]["binding"],item["value"]["source"]["binding"]);
        assert_eq!(slice["value"]["source"]["view"]["offset"],24);
        assert_eq!(slice["value"]["source"]["view"]["strides"],serde_json::json!([4,1]));
        assert_eq!(slice["value"]["shape"],serde_json::json!([1,2]));
        assert_eq!(graph_row_slice(&item,3,0).unwrap()["value"]["source"]["view"]["offset"],8);
        assert!(graph_row_slice(&item,2,2).is_err());
        assert_eq!(item["value"]["shape"],serde_json::json!([3,2]));
    }
    fn pairs(values: &[(&str, &str)]) -> Vec<(String, String)> {
        values.iter().map(|(a,b)| (a.to_string(),b.to_string())).collect()
    }
    #[test]
    fn concatenation_moves_original_chunks_in_declared_order() {
        // A non-Clone wrapper proves that even inline contents need no copy.
        struct Chunk(Arc<Vec<u32>>);
        let head=Arc::new(vec![1,2]);let tail=Arc::new(vec![3]);
        let mappings:Mappings=serde_json::from_value(serde_json::json!({
            "assembled_input_concat_map":{"ids":["head","tail"]}})).unwrap();
        let mut groups=vec![BTreeMap::from([("tail".into(),vec![Chunk(tail.clone())])]),
            BTreeMap::from([("head".into(),vec![Chunk(head.clone())])])];
        mappings.concatenate(&mut groups).unwrap();
        assert!(groups[..2].iter().all(BTreeMap::is_empty));
        let rows=&groups[2]["ids"];
        assert!(Arc::ptr_eq(&rows[0].0,&head));assert!(Arc::ptr_eq(&rows[1].0,&tail));
    }
    #[test]
    fn concatenation_rejection_preserves_all_original_inputs() {
        for declaration in [serde_json::json!({"out":["ids","missing"]}),
            serde_json::json!({"out":["ids","ids"]}),
            serde_json::json!({"out":["ids"],"other":["ids"]}),
            serde_json::json!({"other":["ids"]})] {
            let mappings:Mappings=serde_json::from_value(serde_json::json!({
                "assembled_input_concat_map":declaration})).unwrap();
            let mut groups=vec![BTreeMap::from([("ids".into(),vec![1,2]),("other".into(),vec![3])])];
            let original=groups.clone();
            assert!(mappings.concatenate(&mut groups).is_err());assert_eq!(groups,original);
        }
        let mappings:Mappings=serde_json::from_value(serde_json::json!({
            "assembled_input_concat_map":{"ids":["ids","tail"]}})).unwrap();
        let mut groups=vec![BTreeMap::from([("ids".into(),vec![1,2]),("tail".into(),vec![3])])];
        mappings.concatenate(&mut groups).unwrap();assert_eq!(groups.last().unwrap()["ids"],vec![1,2,3]);
    }
    #[test]
    fn configuration_retains_alias_order_through_graph_json() {
        let config:serde_json::Value=serde_json::from_str(r#"{"assembled_input_name_map":{"z":"b","b":"a"},"unrelated":true}"#).unwrap();
        let mappings:Mappings=serde_json::from_value(config).unwrap();
        let values=mappings.assemble(&BTreeMap::new(),BTreeMap::from([("z".into(),7)]));
        assert_eq!(values["a"],7);
        assert!(serde_json::from_str::<Mappings>(r#"{"terminal_output_fields":{"x":null}}"#).is_err());
    }
    #[test]
    fn ordered_aliases_override_controls_and_share_original_owners() {
        let owner = Arc::new(vec![1,2]);
        let mappings = Mappings { aliases:pairs(&[("input","z"),("z","a")]), ..Default::default() };
        let controls = BTreeMap::from([("full_text_ids".into(),Arc::new(vec![9])),("input".into(),Arc::new(vec![8]))]);
        let values = mappings.assemble(&controls,BTreeMap::from([("input".into(),owner.clone())]));
        assert!(!values.contains_key("full_text_ids"));
        assert!(controls.contains_key("full_text_ids"));
        assert!(Arc::ptr_eq(&values["a"],&owner));
        assert!(Arc::ptr_eq(&values["z"],&owner));
    }
    #[test]
    fn consumed_configuration_is_not_history_but_request_controls_survive() {
        let row=BTreeMap::from([
            ("assemble_input".into(),true), ("count_scope".into(),true),
            ("session_hold".into(),true), ("assembled_input_name_map".into(),true),
            ("only_prefill".into(),true), ("max_new_tokens".into(),false),
            ("unknown_business_field".into(),true)]);
        let values=Mappings::default().assemble(&BTreeMap::new(),row);
        assert_eq!(values,BTreeMap::from([("only_prefill".into(),true),
            ("max_new_tokens".into(),false),("unknown_business_field".into(),true)]));
    }
    #[test]
    fn sequence_mapping_skips_missing_but_preserves_empty_occurrence() {
        let mappings=Mappings {sequence:pairs(&[("absent","out")]), ..Default::default()};
        assert_eq!(mappings.exports::<i32>(&BTreeMap::new()).sequence,Some(BTreeMap::new()));
        assert_eq!(Mappings::default().exports::<i32>(&BTreeMap::new()).sequence,None);
    }
    #[test]
    fn terminal_exports_apply_to_full_text_only_and_are_transactional() {
        let mappings=Mappings {terminal:pairs(&[("side","shared"),("missing","required")]), ..Default::default()};
        let exports=mappings.exports(&BTreeMap::from([("side".into(),7)]));
        let mut fields=BTreeMap::from([("output_ids".into(),1)]);
        exports.complete(&mut fields).unwrap();
        fields.insert("full_output_text".into(),2);
        let before=fields.clone();
        assert!(exports.complete(&mut fields).unwrap_err().to_string().contains("source absent"));
        assert_eq!(fields,before);
        let mappings=Mappings {terminal:pairs(&[("side","shared"),("side","shared")]), ..Default::default()};
        let exports=mappings.exports(&BTreeMap::from([("side".into(),7)]));
        assert!(exports.complete(&mut fields).unwrap_err().to_string().contains("collision"));
        assert_eq!(fields,before);
    }
    #[test]
    fn each_round_keeps_its_own_side_input() {
        let mappings=Mappings {terminal:pairs(&[("side","shared")]), ..Default::default()};
        let a=mappings.exports(&BTreeMap::from([("side".into(),1)]));
        let b=mappings.exports(&BTreeMap::from([("side".into(),2)]));
        let mut frame=BTreeMap::from([("full_output_text".into(),9)]);
        a.complete(&mut frame).unwrap();
        assert_eq!(frame["shared"],1);
        frame.remove("shared");
        b.complete(&mut frame).unwrap();
        assert_eq!(frame["shared"],2);
    }
}
