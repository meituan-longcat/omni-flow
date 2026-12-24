//! Optional diagnostics of native admission; no scheduling or lifecycle state.
use std::{io::Write, time::Instant};
pub(in crate::global_param::transfers) struct Trace<'a> {owner:u64,request:u64,kind:&'a str,mono:u64,last:Instant,cpu:u64,parts:Vec<(&'static str,f64,f64)>,work:Vec<(&'static str,u64)>}
impl<'a> Trace<'a> {
    pub fn new(owner:u64,request:u64,kind:&'a str)->Option<Self> {
        static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        ENABLED.get_or_init(||std::env::var("OMNI_FLOW_MM_RPC_DIAGNOSTICS").as_deref()==Ok("1"))
            .then(||Self {owner,request,kind,mono:crate::util::monotonic_ns(),last:Instant::now(),cpu:crate::util::thread_cpu_ns(),parts:Vec::with_capacity(7),work:Vec::new()})
    }
    pub fn count(&mut self,name:&'static str,value:u64) {self.work.push((name,value));}
    pub fn mark(&mut self,name:&'static str) {let now=Instant::now();let cpu=crate::util::thread_cpu_ns();
        self.parts.push((name,(now-self.last).as_secs_f64()*1000.,cpu.saturating_sub(self.cpu) as f64/1e6));self.last=now;self.cpu=cpu;}
}
impl Drop for Trace<'_> {
    fn drop(&mut self) {
        self.mark("finish");
        let parts=self.parts.iter().map(|(name,ms,cpu)|format!("{name}_ms={ms:.6} {name}_cpu_ms={cpu:.6}")).collect::<Vec<_>>().join(" ");
        let work=self.work.iter().map(|(name,value)|format!("{name}={value}")).collect::<Vec<_>>().join(" ");
        let line = format!("[detail.mm.admission] owner={} request={} kind={} begin_mono={:.9} {} {}\n",self.owner,self.request,self.kind,self.mono as f64/1e9,parts,work);
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}
