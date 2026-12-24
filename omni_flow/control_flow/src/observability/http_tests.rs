use super::*;
use std::{collections::VecDeque,sync::Mutex};
struct Fake {
    responses:Mutex<VecDeque<ParticipantResults>>,
    calls:Mutex<Vec<(String,Value,bool)>>,
}
impl Broadcast for Fake {
    fn broadcast(&self,path:String,body:Value,_:Duration,_:bool,require_route:bool)->OriginFuture<ParticipantResults> {
        self.calls.lock().unwrap().push((path,body,require_route));
        let result=self.responses.lock().unwrap().pop_front().expect("unexpected broadcast");
        Box::pin(async move {Ok(result)})
    }
}
fn source(values:Vec<ParticipantResults>)->Arc<Fake>{Arc::new(Fake {responses:Mutex::new(values.into()),calls:Mutex::new(vec![])})}
fn request(body:Value)->HttpRequest {HttpRequest {method:"POST".into(),uri:"/profile".into(),headers:vec![],body:Default::default(),json:Some(Ok(body)),peer:"127.0.0.1:1234".parse().unwrap()} }
fn run(source:Arc<dyn Broadcast>,op:Operation,request:HttpRequest)->(u16,Value) {
    let (tx,rx)=std::sync::mpsc::channel();crate::support::task::Task::spawn(async move {tx.send(serve(source,op,request).await).unwrap();});
    rx.recv_timeout(Duration::from_secs(4)).unwrap().unwrap()
}
fn responses(ok:bool)->ParticipantResults {
    vec![("arbitrary_backend".into(),Some(json!({"success":true,"instance_id":"one"}))),
         ("arbitrary_backend".into(),Some(json!({"success":ok,"instance_id":"two","error":if ok {Value::Null}else{json!("timeout")}})))]
}
#[test]
fn partial_profiler_start_rolls_back_same_session_and_preserves_both_replicas() {
    let source=source(vec![responses(false),responses(true)]);
    let (status,value)=run(source.clone(),Operation::Profiler,request(json!({"action":"start"})));
    assert_eq!(status,502);assert_eq!(value["success"],false);assert_eq!(value["acknowledged_instances"],1);
    assert_eq!(value["rollback"]["complete"],true);assert_eq!(value["results"].as_array().unwrap().len(),2);
    let calls=source.calls.lock().unwrap();assert_eq!(calls.len(),2);assert_eq!(calls[0].1["session"],calls[1].1["session"]);
    assert_eq!(calls[0].1["action"],"start");assert_eq!(calls[1].1["action"],"stop");
}
#[test]
fn invalid_controls_do_not_broadcast_and_empty_cluster_is_not_success() {
    let source=source(vec![vec![]]);
    assert_eq!(run(source.clone(),Operation::Profiler,request(json!({"action":"no"}))).0,400);
    assert_eq!(run(source.clone(),Operation::TimelineProfile,request(json!({"action":"stop"}))).0,400);
    assert_eq!(run(source.clone(),Operation::Profiler,request(json!([]))).0,400);
    let mut invalid=request(json!({}));invalid.json=Some(Err("bad JSON".into()));
    assert_eq!(run(source.clone(),Operation::Profiler,invalid).0,400);
    assert!(source.calls.lock().unwrap().is_empty());
    let (status,value)=run(source,Operation::Profiler,request(json!({"action":"status"})));
    assert_eq!(status,502);assert_eq!(value["success"],false);
}
#[test]
fn trace_query_decodes_unicode_and_does_not_turn_slashes_into_routes() {
    let source=source(vec![vec![]]);let mut req=request(json!({}));req.uri="/timeline/request?trace_id=%E9%9F%B3%E9%A2%91%2Fx%2By".into();
    assert_eq!(run(source.clone(),Operation::RequestTrace,req).0,200);
    assert_eq!(source.calls.lock().unwrap()[0].1["trace_id"],"音频/x+y");
}
#[test]
fn route_capability_is_explicit_and_mixed_old_workers_are_reported() {
    assert_eq!(supports_route(json!({"rpc_routes":["/start_profile"]}),"/start_profile").unwrap(),true);
    assert_eq!(supports_route(json!({"result":{"rpc_routes":[]}}),"/start_profile").unwrap(),false);
    assert!(supports_route(json!({"role":"llm"}),"/start_profile").is_err());
    assert!(supports_route(json!({"rpc_routes":[0]}),"/start_profile").is_err());
}
#[test]
fn builtin_handler_requires_bound_services_and_is_the_same_registry_as_user_code() {
    let registry=Registry::default();register(&registry).unwrap();
    assert!(registry.resolve("core.observability.http",json!({"operation":"profiler"})).is_err());
    let context=crate::extensions::Context {observations:Some(source(vec![])),..Default::default()};
    assert_eq!(registry.resolve_with_context("core.observability.http",json!({"operation":"profiler"}),context).unwrap().kind(),"http");
}
#[test]
fn partial_timeline_profile_start_rolls_back_and_incomplete_stop_reports_502() {
    let source=source(vec![responses(false),responses(true)]);
    let (status,value)=run(source.clone(),Operation::TimelineProfile,request(json!({"action":"start","session":"s1"})));
    assert_eq!(status,502);
    assert_eq!(value["success"],false);
    assert_eq!(value["complete"],false);
    assert_eq!(value["rollback"]["complete"],true);
    let calls=source.calls.lock().unwrap();
    assert_eq!(calls.len(),2);
    assert_eq!(calls[0].1["action"],"start");
    assert_eq!(calls[1].1["action"],"stop");
    assert_eq!(calls[0].1["session"],calls[1].1["session"]);

    let stop_source=super::tests::source(vec![responses(false)]);
    let (status,value)=run(stop_source,Operation::TimelineProfile,request(json!({"action":"stop","session":"s1"})));
    assert_eq!(status,502);
    assert_eq!(value["success"],false);
    assert_eq!(value["complete"],false);
    assert!(value["report"].is_object());
}
#[test]
fn timeline_export_rejects_traversal_outside_allowed_roots_and_bad_extensions() {
    let source=source(vec![]);
    assert_eq!(run(source.clone(),Operation::Timeline,request(json!({"output_path":"/etc/passwd"}))).0,400);
    assert_eq!(run(source.clone(),Operation::Timeline,request(json!({"output_path":"/tmp/../etc/pwn.json"}))).0,400);
    assert_eq!(run(source.clone(),Operation::Timeline,request(json!({"output_path":"/tmp/pwn.sh"}))).0,400);
    assert_eq!(run(source.clone(),Operation::TimelineProfile,request(json!({"action":"stop","session":"s1","output_path":"/etc/evil.json"}))).0,400);
    assert!(source.calls.lock().unwrap().is_empty());
}
