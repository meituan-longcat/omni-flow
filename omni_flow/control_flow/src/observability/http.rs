//! Shared native observability HTTP implementations, registered like user code.
//! Entry only chooses which routes to publish. Collection and rollback policy
//! do not belong to a model, Entry subclass or Python event loop.
use super::{collector::{self,ParticipantResults},report::GlobalReport};
use crate::{Error,Result,extensions::{Registry,Implementation},roles::graph_call::OriginFuture};
use crate::transport::{http::{Handler,HttpRequest,Exchange},rpc::{self,Encoding}};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{sync::Arc,time::Duration};

pub trait Broadcast: Send+Sync+'static {
    fn broadcast(&self,path:String,body:Value,timeout:Duration,identify:bool,require_route:bool)->OriginFuture<ParticipantResults>;
}
pub struct NativeBroadcast(pub crate::discovery::ServiceRegistry);
pub fn participant_result(response:std::result::Result<Value,String>,identify:bool,identity:String)->Option<Value> {
    let mut response=match response {
        Ok(raw)=>collector::participant_response(raw,identify),
        Err(error)=>if identify {Some(json!({"success":false,"error":error}))}else{None},
    };
    if identify {
        let entry=response.get_or_insert_with(||json!({"success":false,"error":"no response"}));
        if !entry.is_object(){*entry=json!({"success":false,"error":"no response"});}
        entry.as_object_mut().unwrap().entry("instance_id").or_insert_with(||json!(identity));
    }
    response
}
pub fn supports_route(raw:Value,path:&str)->std::result::Result<bool,String> {
    let status=collector::participant_response(raw,true).ok_or_else(||"missing RPC route capabilities".to_owned())?;
    if let Some(error)=status.get("error").filter(|error|super::config::value_truthy(error)){return Err(error.to_string());}
    let routes=status["rpc_routes"].as_array().ok_or_else(||"missing RPC route capabilities".to_owned())?;
    if routes.iter().any(|route|!route.is_string()){return Err("invalid RPC route capabilities".into());}
    Ok(routes.iter().any(|route|route.as_str()==Some(path)))
}
impl Broadcast for NativeBroadcast {
    fn broadcast(&self,path:String,body:Value,timeout:Duration,identify:bool,require_route:bool)->OriginFuture<ParticipantResults> {
        let registry=self.0.clone();
        Box::pin(async move {
            let roles=if require_route {registry.get_all_ttl_alive_roles_async().await} else {registry.get_all_roles_async().await}
                .map_err(|error|Error::Runtime(error.to_string()))?;
            let targets:Vec<_>=roles.into_iter().flat_map(|(role,replicas)|replicas.into_values().map(move |meta|(role.clone(),meta))).collect();
            let results=omni_native_runtime::task::map_bounded(targets,32,move |(role,meta)| {
                let path=path.clone();let body=body.clone();
                async move {
                    let address=format!("tcp://{}:{}",meta.ip,meta.port);let identity=format!("{}:{}",meta.ip,meta.port);
                    if require_route {
                        let status=rpc::request_async(&address,crate::protocol::constants::ROUTE_STATUS,json!({}),Duration::from_secs(5),Encoding::Json).await;
                        match status.map_err(|error|error.to_string()).and_then(|raw|supports_route(raw,&path)) {
                            Ok(false)=>return None,
                            Ok(true)=>{},
                            Err(error)=>return Some((role,participant_result(Err(error),true,identity))),
                        }
                    }
                    let response=rpc::request_async(&address,&path,body,timeout,Encoding::Json).await;
                    Some((role,participant_result(response.map_err(|error|error.to_string()),identify,identity)))
                }
            }).await.map_err(|error|Error::Runtime(error.into()))?;
            Ok(collector::expand_native_participants(results.into_iter().flatten().collect()))
        })
    }
}
#[derive(Clone,Copy,Deserialize)]
#[serde(rename_all="snake_case")]
enum Operation {Timeline,RequestTrace,TimelineProfile,Profiler}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {operation:Operation}
pub fn register(registry:&Registry)->Result<()> {
    registry.register_with_context("core.observability.http",Arc::new(|config,context| {
        let config:Config=serde_json::from_value(config).map_err(|error|Error::Protocol(error.to_string()))?;
        let source=context.observations.ok_or_else(||Error::Protocol("observability HTTP requires a native discovery service".into()))?;
        let handler:Handler=Arc::new(move |request,exchange| {
            let source=source.clone();Box::pin(async move {
                let (status,value)=match serve(source,config.operation,request).await {
                    Ok(value)=>value,Err(error)=>(500,json!({"success":false,"error":error.to_string()})),
                };
                respond(&exchange,status,value).await
            })
        });
        Ok(Implementation::Http(crate::extensions::HttpImplementation::new(handler,omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED)))
    }))
}
async fn respond(exchange:&Exchange,status:u16,value:Value)->std::io::Result<()> {
    exchange.start(status,vec![("content-type".into(),"application/json".into())])?;
    exchange.write(hyper::body::Bytes::from(serde_json::to_vec(&value)?)).await?;
    exchange.finish().await
}
fn resolve_export_path(body:&Value)->std::result::Result<Option<std::path::PathBuf>,String> {
    let Some(raw_val)=body.get("output_path") else {return Ok(None);};
    if raw_val.is_null() {return Ok(None);}
    let Some(raw)=raw_val.as_str() else {return Err("output_path must be a string".into());};
    if raw.is_empty() {return Ok(None);}
    super::validate_export_target(raw,"OMNI_WEBUI_TIMELINE_PROFILE_DIR","omni_flow_timeline_profiles",Some(&["json","txt"])).map(Some)
}
async fn export(report:&GlobalReport,path:std::path::PathBuf)->Result<()> {
    let contents=if path.extension().is_some_and(|ext|ext=="json") {serde_json::to_string_pretty(&report.to_value()).map_err(|error|Error::Runtime(error.to_string()))?}
        else {report.render_text(&["cum".into(),"w60".into(),"w300".into(),"w900".into()])};
    let work=omni_native_runtime::io::submit(async move {
        tokio::task::spawn_blocking(move ||->std::io::Result<()> {
            if let Some(parent)=path.parent().filter(|parent|!parent.as_os_str().is_empty()){std::fs::create_dir_all(parent)?;}
            std::fs::write(path,contents)
        }).await.map_err(|error|std::io::Error::other(error.to_string()))?
    }).map_err(|error|Error::Runtime(error.to_string()))?;
    work.await.ok_or_else(||Error::Runtime("report export owner stopped".into()))?.map_err(|error|Error::Runtime(error.to_string()))
}
fn invalid(message:&str)->(u16,Value){(400,json!({"success":false,"error":message}))}
async fn broadcast(source:&Arc<dyn Broadcast>,path:&str,body:Value,seconds:u64,identify:bool,require_route:bool)->Result<ParticipantResults> {
    source.broadcast(path.into(),body,Duration::from_secs(seconds),identify,require_route).await
}
async fn serve(source:Arc<dyn Broadcast>,operation:Operation,request:HttpRequest)->Result<(u16,Value)> {
    let parsed=request.json.unwrap_or_else(||serde_json::from_slice(&request.body).map_err(|error|error.to_string()));
    if matches!(operation,Operation::Profiler) && parsed.is_err(){return Ok(invalid("invalid JSON"));}
    let mut body=parsed.unwrap_or_else(|_|json!({}));
    if body.is_null(){body=json!({});}
    if !body.is_object(){return Ok(invalid("JSON body must be an object"));}
    match operation {
        Operation::Timeline=>{
            let export_path=match resolve_export_path(&body){Ok(path)=>path,Err(err)=>return Ok(invalid(&err))};
            let results=broadcast(&source,"/_timeline_dump_",json!({"session":body.get("session")}),5,false,false).await?;
            let report=collector::merge_results(&results)?;
            if let Some(path)=export_path {export(&report,path).await?;}
            Ok((200,json!({"success":true,"report":report.to_value()})))
        },
        Operation::RequestTrace=>{
            let query=request.uri.split_once('?').map(|(_,query)|query).unwrap_or("");
            let trace=url::form_urlencoded::parse(query.as_bytes()).find(|(key,_)|key=="trace_id").map(|(_,value)|value.trim().to_owned()).unwrap_or_default();
            let results=broadcast(&source,"/_timeline_request_trace_",if trace.is_empty(){json!({})}else{json!({"trace_id":trace})},5,false,false).await?;
            let mut result=if trace.is_empty(){collector::collect_trace_summaries(&results)}else{collector::collect_request_traces(&results,Some(&trace))?};
            result["success"]=json!(true);Ok((200,result))
        },
        Operation::Profiler=>{
            let action=body["action"].as_str().unwrap_or("").to_owned();
            if !["start","stop","status"].contains(&action.as_str()){return Ok(invalid("invalid profiler action"));}
            if action=="start" && !super::config::value_truthy(&body["session"]){body["session"]=json!(format!("profiler-{}",crate::random_hex_id()?));}
            let results=broadcast(&source,"/profiler/control",body.clone(),130,true,false).await?;
            let mut response=collector::participant_summary(&results);let complete=response["complete"].as_bool().unwrap_or(false);
            response["success"]=json!(complete);response["session"]=body["session"].clone();response["results"]=json!(results.iter().map(|(_,value)|value).collect::<Vec<_>>());
            if action=="start" && !complete {
                let rollback=broadcast(&source,"/profiler/control",json!({"action":"stop","session":body["session"]}),130,true,false).await?;
                let mut summary=collector::participant_summary(&rollback);summary["results"]=json!(rollback.into_iter().map(|(_,value)|value).collect::<Vec<_>>());response["rollback"]=summary;
            }
            Ok((if complete {200}else{502},response))
        },
        Operation::TimelineProfile=>timeline_profile(source,body).await,
    }
}
async fn timeline_profile(source:Arc<dyn Broadcast>,mut body:Value)->Result<(u16,Value)> {
    let action=body["action"].as_str().unwrap_or("").to_lowercase();
    if !["start","stop","status"].contains(&action.as_str()){return Ok(invalid("action must be start, status or stop"));}
    if action=="stop" && !super::config::value_truthy(&body["session"]){return Ok(invalid("session is required for stop"));}
    let export_path=if action=="stop" {
        match resolve_export_path(&body){Ok(path)=>path,Err(err)=>return Ok(invalid(&err))}
    } else {None};
    if action=="start" && !super::config::value_truthy(&body["session"]){body["session"]=json!(collector::new_session());}
    let mut payload=json!({"action":action,"session":body["session"]});
    if action=="start" {payload["request_timeline"]=body.get("request_timeline").cloned().unwrap_or(json!(true));}
    let results=broadcast(&source,"/_timeline_ctrl_",payload.clone(),5,true,false).await?;
    let mut response=collector::participant_summary(&results);
    let complete=response["complete"].as_bool().unwrap_or(false);
    if action=="status" {response["success"]=response["complete"].clone();return Ok((200,response));}
    response["status"]=json!(if action=="start"{"started"}else{"stopped"});response["session"]=body["session"].clone();
    if action=="start" {
        let roles:Vec<_>=results.iter().filter(|(_,value)|value.as_ref().is_some_and(|value|super::config::value_truthy(&value["success"]))).map(|(role,_)|role).collect();
        response["roles"]=json!(roles);response["request_timeline"]=payload["request_timeline"].clone();
        if !complete && !roles.is_empty() {
            let rollback=broadcast(&source,"/_timeline_ctrl_",json!({"action":"stop","session":body["session"]}),5,true,false).await?;
            response["rollback"]=collector::participant_summary(&rollback);
        }
        response["success"]=json!(complete);
        if !complete {
            response["status"]=json!("incomplete");
            response["error"]=json!("not every discovered instance acknowledged timeline profile start");
        }
        return Ok((if complete {200} else {502},response));
    } else {
        let report=collector::merge_results(&results)?;
        if let Some(path)=export_path {export(&report,path).await?;}
        response["success"]=json!(complete);response["report"]=report.to_value();
        if !complete {
            response["status"]=json!("incomplete");
            response["error"]=json!("not every discovered instance acknowledged timeline profile stop");
        }
        response["diagnostics"]=json!(results.iter().map(|(name,value)|(name.clone(),value.as_ref().and_then(|value|value.get("diagnostics")).cloned().unwrap_or(json!({})))).collect::<serde_json::Map<_,_>>());
        return Ok((if complete {200} else {502},response));
    }
}

#[cfg(test)]
#[path="http_tests.rs"]
mod tests;
