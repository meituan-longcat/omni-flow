//! Ignored CPU representation AB only. No HTTP, Node reducer, MM, ACK or IO.
//! Run alone after review; output is raw evidence, never a TTFT claim.
use omni_flow_compute_entry::{chat_request, tokenizer, Error, Result};
use omni_flow_compute_entry::text_request::{Config, Parser};
use omni_flow_control::runtime::models::{ActivationPayload, Fields};
use omni_flow_data_flow_v2::{sdk::{graph_output, metadata, output}, tmp_param, weight_share, DataFlowError};
use serde_json::{json, Map, Value};
use std::{collections::HashMap, sync::Arc, time::Instant};
#[path="oracle/text_request.rs"] mod frozen_parser;
#[path="oracle/graph_output.rs"] mod frozen_output;
#[path="oracle/input.rs"] mod input;

// Use the production tcmalloc policy unchanged. Allocation call counts are
// deliberately not reported; logical representation counts are separate.
fn thread_cpu_ns()->u64 {
    let mut t=libc::timespec {tv_sec:0,tv_nsec:0};
    assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t)},0);
    t.tv_sec as u64*1_000_000_000+t.tv_nsec as u64
}
fn config()->Config {
    let tokenizer=tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::builder()
        .vocab([("[UNK]".into(),0),("hello".into(),1)].into_iter().collect())
        .unk_token("[UNK]".into()).build().unwrap());
    Config {tokenizer_json:tokenizer.to_string(false).unwrap(),chat_template:Some("{{messages[0].content}}".into()),
        chat_templates:HashMap::new(),special_tokens:Map::new(),content_formats:HashMap::from([("chat".into(),"string".into())])}
}
fn owned_start()->Fields {
    // Simulate the already-completed matching_fields ownership result. This
    // allocation/construction is outside ALL measured windows in both arms.
    let ids=(0..65536u64).map(|i|(i%32768).to_string()).collect::<Vec<_>>().join(",");
    serde_json::from_str(&format!(r#"{{"input_request":{{"input_ids":[{ids}],"sampling_params":{{"max_new_tokens":1}},"step":0}}}}"#)).unwrap()
}
// Frozen r26 Mapping rename algorithm: consume and collect, twice as engine
// applies pair_input then input_name_map. This fixture has no declared rename.
fn rename_fields(fields:Fields,mapping:&indexmap::IndexMap<String,String>)->Fields {
    fields.into_iter().map(|(key,value)|(mapping.get(&key).cloned().unwrap_or(key),value)).collect()
}
fn old_adapt(mut fields:Fields)->Fields {
    fields=rename_fields(fields,&Default::default());
    fields=rename_fields(fields,&Default::default());
    for (name,value) in json!({"join_mode":true}).as_object().unwrap().clone() {fields.entry(name).or_insert(value);}
    fields
}
struct Parsers {old:frozen_parser::Parser,new:Parser}
fn parsers()->Parsers {let c=config();Parsers {
    old:frozen_parser::Parser::new(serde_json::from_value(serde_json::to_value(&c).unwrap()).unwrap()).unwrap(),
    new:Parser::new(c).unwrap()}}
fn old_work(fields:Fields,p:&Parsers)->(Vec<u8>,usize) {
    // Mapping.clone exactly represents original action.clone's payload retain;
    // there is ONE retained clone, no artificial extra token clone.
    let payload=ActivationPayload::Mapping(fields);let running=payload.clone();
    let ActivationPayload::Mapping(fields)=payload else {unreachable!()};
    let parsed=p.old.parse(old_adapt(fields)).unwrap();
    let mut dense=frozen_output::dense_fields(parsed,&[]).unwrap();
    let tensor=dense.tensors.remove("full_text_ids").unwrap();
    assert_eq!(tensor.spec.dtype,weight_share::Dtype::I64);
    std::hint::black_box(&running);let rows=tensor.bytes.len()/8;
    // Destructors for executing/retained payload and dense output are in scope.
    (tensor.bytes,rows)
}
fn new_work(fields:Fields,p:&Parsers)->(Vec<u8>,usize) {
    shared_payload_work(ActivationPayload::shared_mapping(fields),p)
}
fn shared_payload_work(payload:ActivationPayload,p:&Parsers)->(Vec<u8>,usize) {
    let running=payload.clone();
    let ActivationPayload::SharedMapping(shared)=payload else {unreachable!()};
    let shared=shared.renamed(&Default::default()).renamed(&Default::default())
        .with_defaults(json!({"join_mode":true}).as_object().unwrap().clone());
    let controls=Parser::pretokenized_controls(shared.iter()).unwrap();
    let ids=Parser::borrowed_token_ids(shared.get("input_request").unwrap()).unwrap();
    let parsed=p.new.parse_borrowed_tokens(controls,ids).unwrap();
    let mut dense=graph_output::DenseFields::with_borrowed_tensor(parsed,"full_text_ids",ids,&[]).unwrap();
    let tensor=dense.tensors.remove("full_text_ids").unwrap();
    assert_eq!(tensor.spec.dtype,weight_share::Dtype::I64);
    std::hint::black_box(&running);let rows=tensor.bytes.len()/8;(tensor.bytes,rows)
}
#[derive(Clone,Copy)] enum Arm {Original,Candidate}
impl Arm {fn name(self)->&'static str {match self {Self::Original=>"original",Self::Candidate=>"candidate"}}}
fn execute(arm:Arm,fields:Fields,p:&Parsers)->(Vec<u8>,usize) {
    match arm {Arm::Original=>old_work(fields,p),Arm::Candidate=>new_work(fields,p)}
}
fn run(arm:Arm,c:usize,count:usize,p:Arc<Parsers>)->Value {
    let mut cpu=0u64;let mut operation_wall=0u64;let mut batch_wall=0u64;let mut completed=0;
    while completed<count {
        let n=c.min(count-completed);
        let inputs=(0..n).map(|_|owned_start()).collect::<Vec<_>>();
        let began=Instant::now();
        let jobs=inputs.into_iter().map(|fields| {let p=p.clone();
            omni_native_runtime::task::submit_cpu(move || {
                let wall=Instant::now();let cpu=thread_cpu_ns();
                let result=execute(arm,fields,&p);
                std::hint::black_box(&result);drop(result);
                (thread_cpu_ns()-cpu,wall.elapsed().as_nanos() as u64)
            }).unwrap()
        }).collect::<Vec<_>>();
        for job in jobs {let (a,b)=job.blocking_wait().unwrap();cpu+=a;operation_wall+=b;}
        batch_wall+=began.elapsed().as_nanos() as u64;completed+=n;
    }
    json!({"kind":"cpu_wall","arm":arm.name(),"concurrency":c,"requests":count,
        "cpu_sum_ns":cpu,"operation_wall_sum_ns":operation_wall,"batch_enqueue_join_wall_ns":batch_wall,
        "allocator":"production tcmalloc; allocation call/byte counts not measured"})
}
#[test]
#[ignore="isolated reviewed CPU representation AB; no MM IO, not TTFT; run alone"]
fn payload_retention_parser_encoding_ab() {
    let p=Arc::new(parsers());
    let original=old_work(owned_start(),&p);let candidate=new_work(owned_start(),&p);
    assert_eq!(original,candidate);assert_eq!(original.1,65536);
    // Hold/construct accounting is separate, outside timings and allocator scope.
    let fields=owned_start();let old=ActivationPayload::Mapping(fields.clone());let retained=old.clone();
    let ActivationPayload::Mapping(a)=&old else{unreachable!()};
    let ActivationPayload::Mapping(b)=&retained else{unreachable!()};
    assert!(!std::ptr::eq(&a["input_request"]["input_ids"],&b["input_request"]["input_ids"]));
    let shared=ActivationPayload::shared_mapping(fields);let snapshot=shared.clone();
    let ActivationPayload::SharedMapping(a)=&shared else{unreachable!()};
    let ActivationPayload::SharedMapping(b)=&snapshot else{unreachable!()};
    assert!(std::ptr::eq(a.get("input_request").unwrap(),b.get("input_request").unwrap()));
    println!("{}",json!({"kind":"token_tree_logical_accounting","rows":65536,
        "token_number_leaves_new_at_retention_original":65536,"token_number_leaves_new_at_retention_candidate":0,
        "distinct_token_trees_held_original":2,"distinct_token_trees_held_candidate":1,
        "token_number_lexical_bytes_per_tree":(0..65536u64).map(|i|(i%32768).to_string().len()).sum::<usize>(),
        "token_scalar_string_leaves":0,
        "number_storage":"arbitrary_precision Number strings; logical leaves/lexical bytes, not String capacity or allocator class attribution",
        "excludes":"HTTP/matching clone/MMIO/ACK/Node reducer/media prepare; no custom hook bypass claim"}));
    drop((old,retained,shared,snapshot));
    // Warm the existing native continuation pool (production constant = 8).
    for _ in 0..8 {omni_native_runtime::task::submit_cpu(||()).unwrap().blocking_wait().unwrap();}
    let count=std::env::var("OMNI_REPRESENTATION_REQUESTS").ok().map(|x|x.parse::<usize>().unwrap()).unwrap_or(128);
    assert!(count>=128 && count%128==0);
    for c in [1,128] {for pair in 0..6 {let order=if pair%2==0 {[Arm::Original,Arm::Candidate]}else{[Arm::Candidate,Arm::Original]};
        for arm in order {let mut row=run(arm,c,count,p.clone());row["pair"]=pair.into();println!("{row}");}
    }}
}

// A separate incremental r27→event-sharing AB. Both arms use the SAME current
// borrowed parser/encoder; only matching copies vs complete-event projection
// differs. Event construction is outside timing and retained in both arms.
use omni_flow_control::protocol::{DataEvent,RequestKey};
use omni_flow_control::runtime::models::SharedMapping;
#[path="oracle/matching_fields.rs"] mod frozen_matching;
fn event_start()->DataEvent {
    DataEvent {request:RequestKey::new("matching-session","matching-request").unwrap(),
        event_id:"event".into(),delivery_id:"delivery".into(),activation_id:"activation".into(),
        source_node:"source".into(),target_node:"target".into(),route_id:"route".into(),group_id:"input_0".into(),
        slot_id:"slot".into(),path:vec![],payload:owned_start().into(),order_lane_id:"lane".into(),
        predecessor_delivery_id:None,order_event_id:None,broadcast_ordinal:0u64.into(),lease_id:None,
        user_meta:Fields::new(),framework_meta:Fields::new()}
}
fn matching_work(arm:Arm,event:DataEvent,required:&[String],p:&Parsers)->(Vec<u8>,usize) {
    let payload=match arm {
        Arm::Original=>ActivationPayload::shared_mapping(frozen_matching::project(&event,required)),
        Arm::Candidate=>ActivationPayload::SharedMapping(SharedMapping::from_complete_event(
            &event.payload,required.iter().map(String::as_str)).expect("complete event fixture")),
    };
    // Original DirectGroup always retains the full event, including payload,
    // independently of the matching result. Keep that lifetime in BOTH arms.
    let contributing_event=event.clone();
    let result=shared_payload_work(payload,p);
    std::hint::black_box(&contributing_event);std::hint::black_box(&event);result
}
fn run_matching(arm:Arm,c:usize,count:usize,p:Arc<Parsers>)->Value {
    let required=Arc::new(vec!["input_request".to_owned()]);
    let mut cpu=0u64;let mut worker_wall=0u64;let mut batch_wall=0u64;let mut done=0;
    while done<count {
        let n=c.min(count-done);let inputs=(0..n).map(|_|event_start()).collect::<Vec<_>>();
        let start=Instant::now();
        let jobs=inputs.into_iter().map(|event| {let p=p.clone();let required=required.clone();
            omni_native_runtime::task::submit_cpu(move || {
                let start=Instant::now();let cpu=thread_cpu_ns();
                let result=matching_work(arm,event,&required,&p);drop(std::hint::black_box(result));
                (thread_cpu_ns()-cpu,start.elapsed().as_nanos() as u64)
            }).unwrap()
        }).collect::<Vec<_>>();
        for job in jobs {let (a,b)=job.blocking_wait().unwrap();cpu+=a;worker_wall+=b;}
        batch_wall+=start.elapsed().as_nanos() as u64;done+=n;
    }
    json!({"kind":"matching_payload_parser_encoding_cpu","arm":arm.name(),"concurrency":c,"requests":count,
        "cpu_sum_ns":cpu,"operation_wall_sum_ns":worker_wall,"batch_enqueue_join_wall_ns":batch_wall,
        "allocator":"production tcmalloc; no global allocator or allocation call/byte counts",
        "scope":"matching + payload retention + default borrowed parser + Dense encoder; no full Node/HTTP/MMIO/ACK"})
}
#[test]
#[ignore="incremental matching CPU AB; production tcmalloc required; no MMIO/TTFT claim"]
fn matching_event_payload_parser_encoding_ab() {
    let maps=std::fs::read_to_string("/proc/self/maps").expect("Linux allocator verification");
    assert!(maps.contains("tcmalloc"),"launch with the same production tcmalloc preload; do not substitute System/global allocator");
    let p=Arc::new(parsers());let required=vec!["input_request".to_owned()];
    assert_eq!(matching_work(Arm::Original,event_start(),&required,&p),matching_work(Arm::Candidate,event_start(),&required,&p));
    let event=event_start();let matched=frozen_matching::project(&event,&required);
    assert!(!std::ptr::eq(&matched["input_request"],&event.payload["input_request"]));
    let projected=SharedMapping::from_complete_event(&event.payload,required.iter().map(String::as_str)).unwrap();
    assert!(std::ptr::eq(projected.get("input_request").unwrap(),&event.payload["input_request"]));
    println!("{}",json!({"kind":"matching_token_tree_logical_accounting","rows":65536,
        "additional_token_number_leaves_matching_original":65536,"additional_token_number_leaves_matching_candidate":0,
        "distinct_token_trees_held_after_matching_original":2,"distinct_token_trees_held_after_matching_candidate":1,
        "token_number_lexical_bytes_per_tree":(0..65536u64).map(|i|(i%32768).to_string().len()).sum::<usize>(),
        "token_scalar_string_leaves":0,"counts_are":"logical Number leaves/lexical bytes, not String capacity or allocator class attribution",
        "allocator_verification":"tcmalloc object mapped; no allocator replacement"}));
    drop((event,matched,projected));
    for _ in 0..8 {omni_native_runtime::task::submit_cpu(||()).unwrap().blocking_wait().unwrap();}
    let count=std::env::var("OMNI_REPRESENTATION_REQUESTS").ok().map(|x|x.parse::<usize>().unwrap()).unwrap_or(128);
    assert!(count>=128 && count%128==0);
    for c in [1,128] {for pair in 0..6 {
        for arm in if pair%2==0 {[Arm::Original,Arm::Candidate]}else{[Arm::Candidate,Arm::Original]} {
            let mut row=run_matching(arm,c,count,p.clone());row["pair"]=pair.into();println!("{row}");
        }
    }}
}
