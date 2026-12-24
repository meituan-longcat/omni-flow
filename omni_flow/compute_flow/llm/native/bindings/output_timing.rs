//! Bounded observations inside the production output consumer. No payload,
//! resource owner, dispatcher, notification or completion receipt is retained.
use omni_flow_llm_engine::{generate::GenerateTrace,stream_timing::Counter};
use std::{sync::{Mutex,atomic::{AtomicBool,Ordering}},time::Instant};
#[derive(Clone,Copy)]
pub(super) enum Stage {State,Metadata,Text,Bookkeeping,Auxiliary,Submit,Delivery,EmitPrepare,Business,Ack}
const NAMES:[&str;10]=["state","metadata","text","bookkeeping","auxiliary","terminal_submit","delivery","emit_prepare","business","graph_ack"];
#[derive(Default)]
struct Metrics {consumes:u64,emits:u64,first:[Counter;10],later:[Counter;10]}
pub(super) struct Timing {trace:GenerateTrace,metrics:Mutex<Metrics>,flushed:AtomicBool}
impl Timing {
    pub(super) fn new(request:&str,session:&str)->Option<Box<Self>> {
        Some(Box::new(Self {trace:GenerateTrace::new(request,session,"output_consumption")?,metrics:Mutex::new(Metrics::default()),flushed:AtomicBool::new(false)}))
    }
    pub(super) fn begin_consume(&self)->bool {let mut m=self.metrics.lock().unwrap();m.consumes+=1;m.consumes==1}
    pub(super) fn begin_emit(&self)->bool {let mut m=self.metrics.lock().unwrap();m.emits+=1;m.emits==1}
    pub(super) fn record(&self,stage:Stage,first:bool,elapsed:u64,completed:bool) {
        let mut m=self.metrics.lock().unwrap();
        (if first {&mut m.first}else{&mut m.later})[stage as usize].record(elapsed,completed);
    }
    pub(super) fn start(&self,stage:Stage,first:bool)->Timer<'_> {Timer {timing:self,stage,first,began:Instant::now(),completed:false}}
    fn flush(&self) {
        if self.flushed.swap(true,Ordering::AcqRel) {return;}
        let details={let m=self.metrics.lock().unwrap();
            let stages=|rows:[Counter;10]|NAMES.into_iter().zip(rows).map(|(name,counter)|(name.into(),serde_json::to_value(counter).unwrap()))
                .collect::<serde_json::Map<String,serde_json::Value>>();
            serde_json::json!({"consume_calls":m.consumes,"emit_round_calls":m.emits,
                "first":stages(m.first),"subsequent":stages(m.later),
                "boundary":"state..delivery are serial consume windows; emit_prepare/business/graph_ack nest inside delivery; first consume and first emit_round counted independently; wall includes queue/await; interrupted includes early exits; not a physical completion proof"})
        };
        self.trace.details("output_timing",details);
    }
}
pub(super) struct Timer<'a> {timing:&'a Timing,stage:Stage,first:bool,began:Instant,completed:bool}
impl Drop for Timer<'_> {
    fn drop(&mut self) {self.timing.record(self.stage,self.first,self.began.elapsed().as_nanos().min(u64::MAX as u128) as u64,self.completed);}
}
pub(super) fn complete(timer:Option<Timer<'_>>) {if let Some(mut timer)=timer {timer.completed=true;}}
/// Declare this before native lock guards, so reporting happens after their
/// release on success, error or cancellation. It owns only a borrowed observer.
pub(super) struct Flush<'a>(pub(super) &'a Timing);
impl Drop for Flush<'_> {fn drop(&mut self) {self.0.flush();}}
