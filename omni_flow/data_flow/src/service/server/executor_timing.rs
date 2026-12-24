//! Optional process-local RPC queue/continuation intervals. Wall windows include
//! native IO suspension and must not be interpreted as CPU or GIL time.
use std::{io::Write, time::{Duration,Instant}};
use serde_json::Value;
pub(super) struct Trace {begin:Instant,mono:u64,queue:Duration,diagnostic:Duration,prepared:Option<Duration>,execution:Option<Duration>,label:String}
impl Trace {
    pub fn new(begin:Instant,mono:u64,frame:&[u8])->Self {
        let queue=begin.elapsed();
        let value:Value=serde_json::from_slice(frame).unwrap_or(Value::Null);
        let request=value.get("request").filter(|v|v.is_object()).unwrap_or(&value);
        let label=format!("method={} operation={} owner={} request={}",
            value["method"].as_str().unwrap_or("native_attach"),request["operation"].as_str().unwrap_or(""),
            request["owner"]["id"],request["request"]);
        Self {begin,mono,queue,diagnostic:begin.elapsed()-queue,prepared:None,execution:None,label}
    }
    pub fn prepared(&mut self) {self.prepared=Some(self.begin.elapsed());}
    pub fn start(&mut self) {self.execution=Some(self.begin.elapsed());}
}
impl Drop for Trace {
    fn drop(&mut self) {
        let total=self.begin.elapsed();let execution=self.execution.unwrap_or(total);let prepared=self.prepared.unwrap_or(execution);
        // Format first so the collector receives the timing as one line.
        let line = format!("[detail.mm.rpc] pid={} {} begin_mono={:.9} end_mono={:.9} queue_ms={:.6} prepare_schedule_ms={:.6} dispatch_wall_ms={:.6} prepare_ms={:.6} background_queue_ms={:.6} diagnostic_ms={:.6}\n",
            std::process::id(),self.label,self.mono as f64/1e9,self.mono as f64/1e9+total.as_secs_f64(),
            self.queue.as_secs_f64()*1000.,(execution-self.queue).as_secs_f64()*1000.,(total-execution).as_secs_f64()*1000.,
            (prepared-self.queue-self.diagnostic).as_secs_f64()*1000.,(execution-prepared).as_secs_f64()*1000.,self.diagnostic.as_secs_f64()*1000.);
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}
