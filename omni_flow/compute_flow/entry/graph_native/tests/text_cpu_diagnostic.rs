//! Production text CPU stages only; no HTTP/MM and never an end-to-end claim.
use std::{collections::HashMap, io::{BufRead,BufReader}, sync::Arc, time::Instant};
use serde_json::{json,Value};
use omni_flow_compute_entry::{tokenizer::RequestCodec,text_request::{Config,Parser}};
fn cpu()->u64 {let mut t=libc::timespec{tv_sec:0,tv_nsec:0};assert_eq!(unsafe{libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t)},0); t.tv_sec as u64*1_000_000_000+t.tv_nsec as u64}
#[test]
#[ignore="run alone with TEXT_PROBE_CHECKPOINT and TEXT_PROBE_PAYLOAD; real tokenizer CPU diagnostic"]
fn production_text_stages() {
 let checkpoint=std::path::PathBuf::from(std::env::var("TEXT_PROBE_CHECKPOINT").unwrap());
 let config:Value=serde_json::from_slice(&std::fs::read(checkpoint.join("tokenizer_config.json")).unwrap()).unwrap();
 let source=std::fs::read_to_string(checkpoint.join("tokenizer.json")).unwrap();
 let template=config["chat_template"].as_str().unwrap().to_owned();
 let specials:serde_json::Map<String,Value>=config.as_object().unwrap().iter().filter(|(k,v)|k.ends_with("_token")&&!v.is_null()).map(|(k,v)|(k.clone(),v.get("content").unwrap_or(v).clone())).collect();
 let codec=Arc::new(RequestCodec::new(&source,Some(template.clone()),None).unwrap());
 let parser=Arc::new(Parser::new(Config{tokenizer_json:source.clone(),chat_template:Some(template),chat_templates:HashMap::new(),special_tokens:specials.clone(),content_formats:HashMap::from([("chat".into(),"string".into())])}).unwrap());
 let mut tokenizer=tokenizers::Tokenizer::from_bytes(source.as_bytes()).unwrap();tokenizer.with_padding(None);tokenizer.with_truncation(None).unwrap();let tokenizer=Arc::new(tokenizer);
 let rows:Vec<Value>=BufReader::new(std::fs::File::open(std::env::var("TEXT_PROBE_PAYLOAD").unwrap()).unwrap()).lines().take(128).map(|l|serde_json::from_str(&l.unwrap()).unwrap()).collect();assert_eq!(rows.len(),128);
 let jobs:Vec<_>=rows.iter().map(|row| {let mut context=specials.clone();context.insert("messages".into(),row["messages"].clone());context.insert("add_generation_prompt".into(),json!(true));json!({"context":context})}).collect();
 let texts:Vec<_>=jobs.iter().map(|job|{let mut job=job.clone();job["render_only"]=json!(true);codec.process(&job).unwrap()["text"].as_str().unwrap().to_owned()}).collect();
 // Check the proposed offset-free capability against the existing tokenizer.
 for text in &texts {for special in [false,true] {let a=tokenizer.encode(text.as_str(),special).unwrap();let b=tokenizer.encode_fast(text.as_str(),special).unwrap();assert_eq!(a.get_ids(),b.get_ids());assert_eq!(a.get_attention_mask(),b.get_attention_mask());}}
 for round in 0..3 { for c in [1usize,128] {for mode in ["raw_encode","raw_encode_fast","codec","parser_dense"] {
   // Owned input copies are prepared before any measured interval.
   let inputs:Vec<_>=rows.iter().zip(&jobs).zip(&texts).map(|((r,j),t)|(r.clone(),j.clone(),t.clone())).collect();
   let began=Instant::now();let tasks=inputs.into_iter().map(|(row,job,text)|{let codec=codec.clone();let parser=parser.clone();let tokenizer=tokenizer.clone();async move {
    let queued=Instant::now();omni_native_runtime::task::submit_cpu(move||{let start=Instant::now();let cpu_start=cpu();
      match mode {
       "raw_encode"=>{let result=tokenizer.encode(text,false).unwrap();assert_eq!(result.get_ids().len(),65536);std::hint::black_box(&result);},
       "raw_encode_fast"=>{let result=tokenizer.encode_fast(text,false).unwrap();assert_eq!(result.get_ids().len(),65536);std::hint::black_box(&result);},
       "codec"=>{let result=codec.process(&job).unwrap();assert_eq!(result["input_ids"].as_array().unwrap().len(),65536);std::hint::black_box(&result);},
       _=>{let fields=parser.parse(json!({"input_request":row}).as_object().unwrap().clone()).unwrap();let dense=omni_flow_data_flow_v2::sdk::graph_output::dense_fields(fields,&[]).unwrap();std::hint::black_box(&dense);}
      }(start.duration_since(queued).as_secs_f64()*1000.,start.elapsed().as_secs_f64()*1000.,(cpu()-cpu_start) as f64/1e6)
    }).unwrap().await.unwrap()
   }});
   let measurements=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(tasks,std::num::NonZeroUsize::new(c).unwrap()));
   let mean=|f:fn(&(f64,f64,f64))->f64|measurements.iter().map(f).sum::<f64>()/measurements.len() as f64;
   println!("TEXT_CPU {}",json!({"round":round,"concurrency":c,"mode":mode,"batch_ms":began.elapsed().as_secs_f64()*1000.,"queue_ms":mean(|x|x.0),"wall_ms":mean(|x|x.1),"cpu_ms":mean(|x|x.2),"samples":measurements.len(),"note":"independent overlapping stage workloads; do not add; destructors included"}));
 }}}
}
