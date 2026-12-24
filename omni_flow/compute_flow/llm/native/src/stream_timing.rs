//! Bounded, opt-in wall-time accounting of the original streaming owner.
//! No scheduler, resource ownership, IO, or output policy is changed here.
use crate::generate::GenerateTrace;
use std::{future::Future, time::Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage { Next, Receipts, Ids, Cursor, Consume, Stop, Terminal }
const NAMES:[&str;7]=["next", "receipts", "ids", "cursor", "consume", "stop", "terminal_join"];
/// Observation only. Sharing this arithmetic does not create a completion or
/// resource authority; callers retain their original Future/fence semantics.
#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct Counter { calls:u64, interrupted:u64, total_ns:u64, max_ns:u64 }
impl Counter {
    pub fn record(&mut self,ns:u64,completed:bool) {
        self.calls+=1;self.interrupted+=u64::from(!completed);
        self.total_ns=self.total_ns.saturating_add(ns);self.max_ns=self.max_ns.max(ns);
    }
}
pub(crate) struct StreamTiming<'a> {
    trace:&'a GenerateTrace,
    began:Instant,
    start_ns:u64,
    first:[Counter;7],
    counters:[Counter;7],
    responses:u64,
    draining_responses:u64,
    rows:u64,
    outcome:&'static str,
}
impl<'a> StreamTiming<'a> {
    pub(crate) fn new(trace:&'a GenerateTrace)->Self {
        Self {trace,began:Instant::now(),start_ns:omni_flow_data_flow_v2::service::observability::monotonic_ns(),
            first:[Counter::default();7],counters:[Counter::default();7],responses:0,draining_responses:0,rows:0,outcome:"incomplete"}
    }
    pub(crate) fn response(&mut self,draining:bool) {self.responses+=1;self.draining_responses+=u64::from(draining);}
    pub(crate) fn rows(&mut self,count:usize) {self.rows=self.rows.saturating_add(count as u64);}
    pub(crate) fn outcome(&mut self,outcome:&'static str) {self.outcome=outcome;}
}
impl Drop for StreamTiming<'_> {
    fn drop(&mut self) {
        let stages=|counters:[Counter;7]|->serde_json::Map<String,serde_json::Value> {NAMES.into_iter().zip(counters).map(|(name,c)|
            (name.into(),serde_json::json!({"calls":c.calls,"interrupted":c.interrupted,
                "total_ns":c.total_ns,"max_ns":c.max_ns}))).collect()};
        self.trace.details("stream_timing",serde_json::json!({"start_ns":self.start_ns,
            "wall_ns":nanos(self.began),"responses":self.responses,"draining_responses":self.draining_responses,
            "sample_rows":self.rows,"outcome":self.outcome,"first_response_stages":stages(self.first),"subsequent_stages":stages(self.counters),
            "boundary":"serial owner wall windows; next includes backend and queue waits; rows are not response count; terminal is not MM publication completion"}));
    }
}
fn nanos(start:Instant)->u64 {start.elapsed().as_nanos().min(u64::MAX as u128) as u64}
struct Measurement<'a> {counter:&'a mut Counter,start:Instant,completed:bool}
impl Drop for Measurement<'_> {fn drop(&mut self) {self.counter.record(nanos(self.start),self.completed);}}
/// Dropping this wrapper records an interrupted stage and preserves the original
/// Future drop/cancel semantics; it does not manufacture a completion receipt.
pub(crate) async fn measure<T>(timing:&mut Option<StreamTiming<'_>>,stage:Stage,work:impl Future<Output=T>)->T {
    let mut measurement=timing.as_mut().map(|timing| {
        let first=stage!=Stage::Terminal && if stage==Stage::Next {timing.responses==0}else{timing.responses==1};
        let counters=if first {&mut timing.first}else{&mut timing.counters};
        Measurement {counter:&mut counters[stage as usize],start:Instant::now(),completed:false}
    });
    let result=work.await;
    if let Some(measurement)=&mut measurement {measurement.completed=true;}
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aggregate_preserves_interruption_and_max_without_samples() {
        let mut c=Counter::default();c.record(17,true);c.record(5,false);c.record(23,true);
        assert_eq!((c.calls,c.interrupted,c.total_ns,c.max_ns),(3,1,45,23));
    }
    #[test]
    fn dropped_measurement_counts_interruption_not_completion() {
        let mut c=Counter::default();
        {let _measurement=Measurement {counter:&mut c,start:Instant::now(),completed:false};}
        assert_eq!((c.calls,c.interrupted),(1,1));
    }
    #[test]
    fn disabled_measurement_preserves_result() {
        let result=omni_native_runtime::task::block_on(measure(&mut None,Stage::Next,async {Err::<(),_>("original error")}));
        assert_eq!(result,Err("original error"));
    }
}
