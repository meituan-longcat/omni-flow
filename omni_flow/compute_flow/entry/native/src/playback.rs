//! Request-independent business playback positions. This is not an MM/KV owner.
//! Every track and wire field is explicitly declared by the Entry schema.
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{collections::{BTreeMap,HashMap},sync::Mutex};
use crate::{Error,Result};
fn invalid(message:&str)->Error {Error::Protocol(message.into())}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Schema { graph:String, input:String, position:String, acknowledgement:String, metadata:String, sequence:String,
    audio_fields:Vec<String>, tracks:BTreeMap<String,String> }
#[derive(Default)]
struct Session {next:u64, acknowledged:Option<u64>, checkpoints:BTreeMap<u64,Value>}
pub struct Playback {schema:Schema,sessions:Mutex<HashMap<String,Session>>}
impl Playback {
    pub fn new(config: Value) -> Result<Self> {
        let schema: Schema = serde_json::from_value(config).map_err(|e| invalid(&e.to_string()))?;
        if schema.tracks.is_empty() || schema.audio_fields.is_empty()
            || [&schema.graph,&schema.input,&schema.position,&schema.acknowledgement,&schema.metadata,&schema.sequence].iter().any(|s|s.is_empty())
            || schema.tracks.iter().any(|(key,value)|key.is_empty() || value.is_empty()
                || [schema.position.as_str(), "generation_id", "decoder_sequence_no"].contains(&key.as_str()))
            || schema.tracks.values().collect::<std::collections::HashSet<_>>().len()!=schema.tracks.len() {
            return Err(invalid("invalid playback schema"));
        }
        Ok(Self { schema, sessions: Mutex::new(HashMap::new()) })
    }
    pub fn reset(&self, session: &str) { self.sessions.lock().unwrap().remove(session); }

    pub fn record(&self,session:&str,positions:Map<String,Value>,generation:&str,sequence:u64)->Result<Value> {
        if positions.len()!=self.schema.tracks.len() || self.schema.tracks.keys().any(|k|positions.get(k).and_then(Value::as_i64).is_none()) {
            return Err(invalid("playback checkpoint track coverage or position is invalid"));
        }
        let mut states=self.sessions.lock().unwrap();let state=states.entry(session.into()).or_default();
        let step=state.next;state.next=step.checked_add(1).ok_or_else(||invalid("playback position overflow"))?;
        let mut value=positions;value.insert(self.schema.position.clone(),json!(step));
        value.insert("generation_id".into(),json!(generation));value.insert("decoder_sequence_no".into(),json!(sequence));
        let value=Value::Object(value);state.checkpoints.insert(step,value.clone());Ok(value)
    }
    pub fn resolve(&self,session:&str,step:u64)->Result<Value> {
        let mut states=self.sessions.lock().unwrap();let state=states.get_mut(session).ok_or_else(||invalid("unknown played_step session"))?;
        if state.acknowledged.is_some_and(|last|step<last){return Err(invalid("stale played_step"));}
        let value=state.checkpoints.get(&step).cloned().ok_or_else(||invalid("unknown played_step"))?;
        state.acknowledged=Some(step);state.checkpoints.retain(|key,_|*key>=step);Ok(value)
    }
    pub fn prepare(&self,name:&str,session:&str,mut inputs:Map<String,Value>)->Result<Map<String,Value>> {
        if name!=self.schema.graph || !inputs.contains_key(&self.schema.input){return Ok(inputs);}
        let raw=inputs.remove(&self.schema.input).unwrap();
        let raw=if let Value::String(text)=raw {serde_json::from_str(&text).map_err(|e|invalid(&e.to_string()))?}else{raw};
        let mut request=raw.as_object().cloned().ok_or_else(||invalid("playback input must be an object"))?;
        let outer=inputs.remove(&self.schema.acknowledgement).filter(|v|!v.is_null());
        let inner=request.remove(&self.schema.acknowledgement).filter(|v|!v.is_null());
        if outer.is_some() && inner.is_some() && outer!=inner {return Err(invalid("conflicting played_step values"));}
        if let Some(step)=inner.or(outer) {
            let step=step.as_u64().ok_or_else(||invalid("played_step must be a nonnegative integer"))?;
            let checkpoint=self.resolve(session,step)?;
            for (track,input) in &self.schema.tracks {request.insert(input.clone(),checkpoint[track].clone());}
        }
        inputs.insert(self.schema.input.clone(),Value::Object(request));Ok(inputs)
    }
    pub fn output(&self,session:&str,generation:&str,mut value:Value)->Result<Value> {
        let fields=value.as_object_mut().ok_or_else(||invalid("playback output must be an object"))?;
        if !self.schema.audio_fields.iter().any(|key|fields.get(key).is_some_and(|v|!v.is_null())) {return Ok(value);}
        let raw=fields.get(&self.schema.metadata).cloned().unwrap_or(Value::Null);
        let raw=if let Value::String(text)=raw {serde_json::from_str(&text).map_err(|e|invalid(&e.to_string()))?}else{raw};
        let rows=if let Value::Array(rows)=raw {rows}else{vec![raw]};
        let metadata=rows.iter().rev().find_map(|row|row.as_object().filter(|row|self.schema.tracks.keys().all(|k|row.contains_key(k))))
            .ok_or_else(||invalid("audio output is missing playback checkpoint metadata"))?;
        let positions=self.schema.tracks.keys().map(|key|(key.clone(),metadata[key].clone())).collect();
        let sequence=fields.get(&self.schema.sequence).map(|v|v.as_u64().ok_or_else(||invalid("decoder sequence must be a nonnegative integer"))).transpose()?.unwrap_or(0);
        let checkpoint=self.record(session,positions,metadata.get("generation_id").and_then(Value::as_str).filter(|s|!s.is_empty()).unwrap_or(generation),sequence)?;
        fields.insert(self.schema.position.clone(),checkpoint[&self.schema.position].clone());
        for key in self.schema.tracks.keys(){fields.insert(key.clone(),checkpoint[key].clone());}Ok(value)
    }
}

/// Native consumers retain this same playback registry through the shared ABI.
/// No second registry or Python business callback is created.
struct PlaybackService(std::sync::Arc<Playback>);
impl omni_native_runtime::service_abi::Service for PlaybackService {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self,request:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let result=(||->Result<Value>{
            let request:Value=serde_json::from_slice(&request).map_err(|e|invalid(&e.to_string()))?;
            let session=request["session"].as_str().ok_or_else(||invalid("playback session required"))?;
            match request["operation"].as_str().unwrap_or("") {
                "playback_output"=>self.0.output(session,request["generation"].as_str().ok_or_else(||invalid("playback generation required"))?,request["values"].clone()),
                "playback_resolve"=>self.0.resolve(session,request["step"].as_u64().ok_or_else(||invalid("playback step required"))?),
                "playback_reset"=>{self.0.reset(session);Ok(Value::Null)},
                _=>Err(invalid("unsupported playback operation")),
            }
        })();
        Box::pin(async move{serde_json::to_vec(&match result{Ok(value)=>json!({"value":value}),Err(e)=>json!({"error":e.to_string()})}).unwrap()})
    }
}
impl Playback {
    pub fn native_service(self:&std::sync::Arc<Self>)->omni_native_runtime::service_abi::ExportedService {
        omni_native_runtime::service_abi::ExportedService::new(std::sync::Arc::new(PlaybackService(self.clone())))
    }
}
