//! Benchmark-only cumulative stage cutoffs over the production graph/owner ABI.
//! No accepted resource IO is masked: unused allocations cancel and drain via
//! their original Lifecycle. Full runs retain ordinary publication/receipts.
use omni_flow_llm_engine::{self as engine, generate::{Lifecycle,Prepared}, graph_service::{Factory,GraphOutput,Start}};
use omni_flow_data_flow_v2::{DataFlowError,Result};
use serde_json::Value;
use std::sync::Arc;
use crate::compute_generate_production::{Invocation,preparation::BackendFactory};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Stage {Graph,Inputs,Kv,Mock,Full}
fn invalid(v:impl ToString)->DataFlowError {DataFlowError::Invalid(v.to_string())}
impl Stage {
 fn parse(v:&str)->Result<Self> {match v {"graph"=>Ok(Self::Graph),"inputs"=>Ok(Self::Inputs),"kv"=>Ok(Self::Kv),"mock"=>Ok(Self::Mock),"full"=>Ok(Self::Full),_=>Err(invalid("benchmark generate stage must be graph, inputs, kv, mock or full"))}}
}
fn control(input:&Value,name:&str)->Result<Option<Value>> {
 let value=input.get("value").ok_or_else(||invalid("stage input payload absent"))?;
 let groups=match input.get("kind").and_then(Value::as_str) {
  Some("mapping")=>vec![value.as_object().ok_or_else(||invalid("mapping input must be an object"))?],
  Some("grouped")=>{
   let mut groups=value.get("groups").and_then(Value::as_array).ok_or_else(||invalid("grouped inputs absent"))?.iter()
       .map(|v|v.as_object().ok_or_else(||invalid("group must be an object"))).collect::<Result<Vec<_>>>()?;
   if let Some(extras)=value.get("extras") {groups.push(extras.as_object().ok_or_else(||invalid("extras must be object"))?);}
   groups
  },
  _=>return Err(invalid("unsupported stage input payload kind")),
 };
 let mut matches=groups.iter().filter_map(|fields|fields.get(name));
 let Some(value)=matches.next() else{return Ok(None)};
 if matches.next().is_some() {return Err(invalid("stage diagnostic control is ambiguous across groups"));}
 let rows=value.as_array().filter(|r|r.len()==1).ok_or_else(||invalid("stage experiment requires one control occurrence"))?;
 let value=&rows[0];
 if value.get("__omni_transport_adapter_v1__")==Some(&Value::from("omni.allocation-info/v1")) {
  let row=value.get("value").ok_or_else(||invalid("control allocation metadata absent"))?;
  if row.get("source").is_some_and(|v|!v.is_null()) {return Err(invalid("stage control cannot require MM IO"));}
  return Ok(Some(row.get("value").cloned().ok_or_else(||invalid("inline control value absent"))?));
 }
 Ok(Some(value.clone()))
}
pub(crate) struct Stages {full:BackendFactory,inputs:BackendFactory,default:Stage,delay:std::time::Duration,cutoff_delay:std::time::Duration}
fn configured_delay(name:&str,default:&str)->Result<std::time::Duration> {
 let delay=std::env::var(name).unwrap_or_else(|_|default.into()).parse::<u64>().map_err(invalid)?;
 if delay>60000 {return Err(invalid("stage delay exceeds60000ms"));}
 Ok(std::time::Duration::from_millis(delay))
}
impl Stages {
 pub(crate) fn new(full:BackendFactory)->Result<Self> {
  let inputs=full.benchmark_inputs_only()?;
  let delay=configured_delay("OMNI_FLOW_BENCHMARK_STAGE_DELAY_MS","10")?;
  let cutoff_delay=configured_delay("OMNI_FLOW_BENCHMARK_CUTOFF_DELAY_MS","0")?;
  Ok(Self {full,inputs,delay,cutoff_delay,default:Stage::parse(&std::env::var("OMNI_FLOW_BENCHMARK_GENERATE_STAGE").unwrap_or_else(|_|"full".into()))?})
 }
}
pub(crate) struct Run {inner:Option<Arc<Invocation>>,output:Arc<GraphOutput>,request:String,session:String,stage:Stage,count:usize,delay:std::time::Duration}
impl Factory for Stages {
 const NONBLOCKING_FUTURE:bool=<BackendFactory as Factory>::NONBLOCKING_FUTURE;
 const GROUPED_INPUTS:bool=true;
 const REQUEST_CANCEL:bool=true;
 type Input=Value;type Invocation=Value;type Lifecycle=Run;
 async fn cancel_request(&self,context:Value)->Result<()> {self.full.cancel_request(context).await}
 fn capture(&self,input:Value,invocation:Value,output:Arc<GraphOutput>)->Result<Start<Run>> {
  let session=invocation["request"]["session_id"].as_str().filter(|v|!v.is_empty()).ok_or_else(||invalid("stage session absent"))?.to_owned();
  let request=invocation["request"]["gc_id"].as_str().filter(|v|!v.is_empty()).ok_or_else(||invalid("stage request absent"))?.to_owned();
  let extra=control(&input,"input_extra_infos")?.map(|v|match v {Value::String(s)=>serde_json::from_str(&s).map_err(invalid),Value::Object(_)=>Ok(v),_=>Err(invalid("stage extra info must be JSON object"))}).transpose()?.unwrap_or_else(||serde_json::json!({}));
  if !extra.is_object() {return Err(invalid("stage extra info must be JSON object"));}
  let stage=extra.get("benchmark_generate_stage").map(|v|v.as_str().ok_or_else(||invalid("stage must be string")).and_then(Stage::parse)).transpose()?.unwrap_or(self.default);
  let count=control(&input,"max_new_tokens")?.and_then(|v|v.as_u64()).and_then(|v|usize::try_from(v).ok()).filter(|v|*v>0 && *v<=65536).ok_or_else(||invalid("stage requires bounded positive output count"))?;
  let inner=if stage==Stage::Graph {None}else {
   let factory=if stage==Stage::Inputs {&self.inputs}else{&self.full};
   Some(factory.capture(serde_json::from_value(input)?,serde_json::from_value(invocation)?,output.clone())?.lifecycle)
  };
  Ok(Start {session:session.clone(),request:request.clone(),lifecycle:Arc::new(Run {inner,output,request,session,stage,count,delay:if stage==Stage::Mock {self.delay}else {self.cutoff_delay}})})
 }
}
impl Lifecycle for Run {
 async fn prepare(&self,lease:&Arc<engine::admission::Lease>)->Result<Prepared> {
  let trace=engine::generate::GenerateTrace::new(&self.request,&self.session,"benchmark_stage_prepare");
  if let Some(t)=&trace {t.details("begin",serde_json::json!({"stage":format!("{:?}",self.stage)}));}
  let prepared=match &self.inner {Some(inner)=>Some(inner.prepare(lease).await?),None=>None};
  if let Some(t)=&trace {t.mark("resources_returned");}
  if self.stage==Stage::Full {return prepared.ok_or_else(||invalid("full stage lifecycle absent"));}
  let prefill=match prepared {Some(Prepared::Scheduled(row))=>row.request.input_ids.len(),Some(_)=>return Err(invalid("diagnostic cutoff requires scheduled production preparation")),None=>0};
  let mut emission=engine::emission::Emission::new(engine::emission::Policy {prefill,max_new_tokens:self.count as i64,prefill_role:false,intermediate:false,suppress_sample:false});
  for i in 0..self.count {
   if lease.status().cancelled {return Err(DataFlowError::Cancelled);}
   // Synthetic pacing measures inter-token gaps, never first-output latency.
   if i > 0 && !self.delay.is_zero() {omni_native_runtime::io::sleep(self.delay).await.map_err(invalid)?;}
   let frame=emission.observe(vec![(i+1) as i64],prefill+i+1,None,i+1==self.count,false).map_err(invalid)?.into_frame().ok_or_else(||invalid("diagnostic emission absent"))?;
   self.output.emit(omni_flow_data_flow_v2::sdk::graph_output::fields(frame)?).await?;
  }
  if let Some(t)=&trace {t.mark("diagnostic_output_acked");}
  Ok(Prepared::Exhausted {request:self.request.clone()})
 }
 async fn prepare_next(&self,l:&Arc<engine::admission::Lease>)->Result<Option<Prepared>> {match &self.inner {Some(inner) if self.stage==Stage::Full=>inner.prepare_next(l).await,_=>Ok(None)}}
 async fn completed_rows(&self,o:&engine::TokenOutput)->Result<Option<usize>> {self.inner.as_ref().ok_or_else(||invalid("no compute in graph stage"))?.completed_rows(o).await}
 async fn completed_ids(&self,o:&engine::TokenOutput,s:usize,n:usize)->Result<engine::generate::CompletedIds> {self.inner.as_ref().ok_or_else(||invalid("no compute in graph stage"))?.completed_ids(o,s,n).await}
 async fn stop_after_output(&self)->bool {match &self.inner {Some(v)=>v.stop_after_output().await,None=>false}}
 async fn consume(&self,f:engine::output::GenerationFrame)->Result<()> {self.inner.as_ref().ok_or_else(||invalid("no compute in graph stage"))?.consume(f).await}
 async fn consume_deferred(&self,f:engine::generate::Deferred)->Result<()> {self.inner.as_ref().ok_or_else(||invalid("no compute in graph stage"))?.consume_deferred(f).await}
 async fn cancel(&self)->Result<()> {self.output.cancel();match &self.inner {Some(v)=>v.cancel().await,None=>Ok(())}}
 async fn finish(&self,cancelled:bool)->Result<()> {
  let trace=engine::generate::GenerateTrace::new(&self.request,&self.session,"benchmark_stage_cleanup");
  if let Some(t)=&trace {t.mark("begin");}
  let result=match &self.inner {None=>Ok(()),Some(inner)=>{
   // No compute occurred at a preparation cutoff. Cancel unused writers rather
   // than publish synthetic KV progress; original cleanup still joins all IO.
   let mut errors=Vec::new();
   if self.stage!=Stage::Full {if let Err(e)=inner.cancel().await {errors.push(e.to_string());}}
   if let Err(e)=inner.finish(cancelled || self.stage!=Stage::Full).await {errors.push(e.to_string());}
   if errors.is_empty(){Ok(())}else{Err(DataFlowError::Quarantined(errors.join("; ")))}
  }};
  if let Some(t)=&trace {t.details("end",serde_json::json!({"success":result.is_ok()}));}
  result
 }
}
#[cfg(test)] mod tests {
 use super::*;
 #[test] fn stages_are_explicit_and_controls_cannot_read_resources() {
  for v in ["graph","inputs","kv","mock","full"] {Stage::parse(v).unwrap();}assert!(Stage::parse("unknown").is_err());
  let p=serde_json::json!({"kind":"mapping","value":{"n":[{"__omni_transport_adapter_v1__":"omni.allocation-info/v1","value":{"source":null,"value":256}}]}});
  assert_eq!(control(&p,"n").unwrap(),Some(256.into()));
  let group=serde_json::json!({"kind":"grouped","value":{"groups":[p["value"].clone()],"extras":{}}});
  assert_eq!(control(&group,"n").unwrap(),Some(256.into()));
  let mut ambiguous=group.clone();ambiguous["value"]["extras"]=p["value"].clone();assert!(control(&ambiguous,"n").is_err());
  let mut p=p;p["value"]["n"][0]["value"]["source"]=serde_json::json!({"resource":"real"});assert!(control(&p,"n").is_err());
 }
}
