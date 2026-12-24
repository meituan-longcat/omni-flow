//! Local physical metadata cost only; excludes RPC, metadata publication and IO.
use omni_flow_data_flow_v2::core::memory::*;
use std::{sync::{Arc,Barrier},time::Instant};
#[test]
#[ignore="manual metadata A/B"]
fn benchmark_alloc_handoff_metadata() {
 let clients=128;let pages=2048;let batched=std::env::var("DF_CORE_BATCH").as_deref()!=Ok("0");
 for members in [1,2] {
 let arenas:Vec<_>=(0..members).map(|_|SlotArena::new(clients*pages,8,clients*pages).unwrap()).collect();
 if members==2 {SlotArena::bind_aligned_group(&arenas.iter().collect::<Vec<_>>()).unwrap();}
 let barrier=Arc::new(Barrier::new(clients));let start=Instant::now();
 let jobs:Vec<_>=(0..clients).map(|_| {let arenas=arenas.clone();let barrier=barrier.clone();std::thread::spawn(move || {
 let mut samples=Vec::new();for _ in 0..5 {barrier.wait();let t=Instant::now();
 let keys=SlotArena::reserve_aligned_group(&arenas.iter().map(|a|(a,pages,8)).collect::<Vec<_>>()).unwrap();
 let content:Vec<_>=arenas.iter().zip(&keys).map(|(a,k)|a.content_records(k).unwrap()).collect();let alloc=t.elapsed().as_secs_f64()*1e6;
 barrier.wait();let t=Instant::now();for records in &content {if batched {SlotContent::handoff_batch(records);} else {for record in records {record.handoff();}}}
 let handoff=t.elapsed().as_secs_f64()*1e6;barrier.wait();
 SlotArena::free_group(&arenas.iter().zip(&keys).map(|(a,k)|(a,k.as_slice())).collect::<Vec<_>>()).unwrap();samples.push((alloc,handoff));
 }samples})}).collect();let samples:Vec<_>=jobs.into_iter().flat_map(|j|j.join().unwrap()).collect();
 eprintln!("DF_CORE {}",serde_json::json!({"clients":clients,"pages":pages,"members":members,"batched":batched,"wall_ms":start.elapsed().as_secs_f64()*1000.,"samples_us":samples}));
 assert_eq!(arenas[0].available(),clients*pages);
 }
}
