//! Bounded, default-off observations only; no resource state or IO authority.
use serde_json::{json,Value};
use std::{hash::{Hash,Hasher},collections::BTreeMap,sync::{Mutex,OnceLock,atomic::{AtomicU64,Ordering}},time::Instant};

// Retain full causal points for the preparation DAG without inflating every
// high-frequency unbound selector sample. Aggregate counters remain exact.
// Real preparation captures exceed 64 distinct shared stage names. Keep a
// bounded table large enough to retain their nested phases without first-use
// ordering deciding which diagnostics disappear. Default-off behavior is unchanged.
const STAGE_CAPACITY:usize=128;
const SAMPLES:usize=1024;
const CAUSAL_SAMPLES:usize=8192;
const CAUSAL_STAGES:[&str;3]=["mm.dependency.ready","mm.dispatch","mm.operation.committed"];
fn sample_capacity(name:&str)->usize {
    if CAUSAL_STAGES.contains(&name) {CAUSAL_SAMPLES} else {SAMPLES}
}
static DROPPED_RECORDS:AtomicU64=AtomicU64::new(0);
/// Attribution only, never an authorization or resource capability.
#[derive(Clone,Copy,Default)]
pub struct Identity {pub request:u64,pub operation:u64}
#[derive(serde::Serialize)]
struct CapacityObservation {location_digest:String,page_bytes:usize,needed:usize,available:Option<usize>,capacity:Option<usize>,geometry_matches:bool}
struct Sample {request:u64,operation:u64,wall_us:u64,cpu_ns:Option<u64>,success:Option<bool>,work_bytes:Option<u64>,
    begin_monotonic_ns:Option<u64>,end_monotonic_ns:Option<u64>,counts:Option<[u64;3]>,capacity:Option<CapacityObservation>}
struct ExactU64(u64);
impl serde::Serialize for ExactU64 {fn serialize<S:serde::Serializer>(&self,s:S)->Result<S::Ok,S::Error> {s.collect_str(&self.0)}}
impl serde::Serialize for Sample {
    fn serialize<S:serde::Serializer>(&self,s:S)->Result<S::Ok,S::Error> {
        use serde::ser::SerializeStruct;
        let mut out=s.serialize_struct("Sample",7+usize::from(self.work_bytes.is_some())
            +2*usize::from(self.begin_monotonic_ns.is_some())+3*usize::from(self.counts.is_some())+usize::from(self.capacity.is_some()))?;
        out.serialize_field("request",&self.request)?;out.serialize_field("operation",&self.operation)?;
        out.serialize_field("request_exact",&ExactU64(self.request))?;out.serialize_field("operation_exact",&ExactU64(self.operation))?;
        out.serialize_field("wall_us",&self.wall_us)?;out.serialize_field("cpu_ns",&self.cpu_ns)?;out.serialize_field("success",&self.success)?;
        if let Some(value)=self.work_bytes {out.serialize_field("work_bytes",&value)?;}
        if let Some(begin)=self.begin_monotonic_ns {out.serialize_field("begin_monotonic_ns",&begin)?;out.serialize_field("end_monotonic_ns",&self.end_monotonic_ns)?;}
        if let Some([observed,matched,rejected])=self.counts {
            out.serialize_field("observed_items",&observed)?;out.serialize_field("matched_items",&matched)?;out.serialize_field("rejected_items",&rejected)?;
        }
        if let Some(capacity)=&self.capacity {out.serialize_field("capacity",capacity)?;}
        out.end()
    }
}
#[derive(Default,serde::Serialize)]
struct Stage {count:u64,wall_us:u128,cpu_ns:u128,max_wall_us:u64,work_bytes:u128,success:u64,failed:u64,unclassified:u64,samples:Vec<Sample>,observed_items:u128,matched_items:u128,rejected_items:u128,capacity_keys:BTreeMap<String,crate::memory::Location>,capacity_key_bytes:usize}
fn stages()->&'static Mutex<BTreeMap<&'static str,Stage>> {
    static STAGES:OnceLock<Mutex<BTreeMap<&'static str,Stage>>>=OnceLock::new();
    STAGES.get_or_init(Default::default)
}
pub fn enabled()->bool {
    static ENABLED:OnceLock<bool>=OnceLock::new();
    *ENABLED.get_or_init(||std::env::var("OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS").as_deref()==Ok("1"))
}
/// `sync` is legal only for an entirely synchronous scope with no await.
pub struct Timer {start:Option<Instant>,cpu:Option<u64>,request:u64,operation:u64,name:&'static str,done:bool,work_bytes:Option<u64>,begin_monotonic_ns:Option<u64>,counts:Option<[u64;3]>}
impl Timer {
    pub fn wall(request:u64,operation:u64,name:&'static str)->Self {Self::new(request,operation,name,false)}
    pub fn sync(request:u64,operation:u64,name:&'static str)->Self {Self::new(request,operation,name,true)}
    fn new(request:u64,operation:u64,name:&'static str,sync:bool)->Self {
        let active=enabled();Self {start:active.then(Instant::now),cpu:(active&&sync).then(crate::util::thread_cpu_ns),request,operation,name,done:false,work_bytes:None,begin_monotonic_ns:active.then(crate::util::monotonic_ns),counts:None}
    }
    pub fn with_work_bytes(mut self,bytes:usize)->Self {self.work_bytes=Some(bytes as u64);self}
    /// Counts are stage-specific cardinalities, never resource permissions.
    pub fn with_counts(mut self,observed:usize,matched:usize,rejected:usize)->Self {self.counts=Some([observed as u64,matched as u64,rejected as u64]);self}
    pub fn is_enabled(&self)->bool {self.start.is_some()}
    /// Purely observational pool samples. Full identities are interned in this
    /// bounded stage's dictionary and collision-checked; digests authorize no IO.
    pub fn finish_capacity(mut self,location:&crate::memory::Location,page_bytes:usize,needed:usize,
        usage:Option<&crate::memory::PoolUsage>,sufficient:bool) {
        self.record_capacity(Some(sufficient),Some((location,page_bytes,needed,usage)));self.done=true;
    }
    pub fn finish(mut self,success:bool) {self.record(Some(success));self.done=true;}
    fn record(&self,success:Option<bool>) {self.record_capacity(success,None);}
    fn record_capacity(&self,success:Option<bool>,capacity:Option<(&crate::memory::Location,usize,usize,Option<&crate::memory::PoolUsage>)>) {
        let Some(start)=self.start else {return};
        let wall_us=start.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let cpu_ns=self.cpu.map(|start|crate::util::thread_cpu_ns().saturating_sub(start));
        let end_monotonic_ns=Some(crate::util::monotonic_ns());
        // Hashing/interning and the recording mutex are outside this phase's
        // clock endpoints. Enclosing scopes still include that observer cost.
        let observation=capacity.map(|(location,page_bytes,needed,usage)| {
            let digest=|salt:u64| {let mut h=std::collections::hash_map::DefaultHasher::new();salt.hash(&mut h);location.hash(&mut h);h.finish()};
            CapacityObservation {location_digest:format!("{:016x}{:016x}",digest(0),digest(1)),page_bytes,needed,
                available:usage.map(|usage|usage.available),capacity:usage.map(|usage|usage.capacity),geometry_matches:usage.is_some_and(|usage|usage.page_bytes==page_bytes)}
        });
        record(self.name,Sample {request:self.request,operation:self.operation,wall_us,cpu_ns,success,work_bytes:self.work_bytes,
            begin_monotonic_ns:self.begin_monotonic_ns,end_monotonic_ns,counts:self.counts,capacity:observation},capacity.map(|row|row.0));
    }
}
fn record(name:&'static str,sample:Sample,location:Option<&crate::memory::Location>) {
        let Sample {wall_us,cpu_ns,success,work_bytes,..}=sample;
        let mut states=stages().lock().unwrap_or_else(|e|e.into_inner());
        // Labels are static protocol stages, with a hard bound on registry growth.
        if !states.contains_key(name) && states.len()>=STAGE_CAPACITY {DROPPED_RECORDS.fetch_add(1,Ordering::Relaxed);return;}
        let state=states.entry(name).or_default();state.count+=1;state.wall_us+=wall_us as u128;
        state.work_bytes+=work_bytes.unwrap_or(0) as u128;state.cpu_ns+=cpu_ns.unwrap_or(0) as u128;state.max_wall_us=state.max_wall_us.max(wall_us);
        if let Some([observed,matched,rejected])=sample.counts {state.observed_items+=observed as u128;state.matched_items+=matched as u128;state.rejected_items+=rejected as u128;}
        if let (Some(capacity),Some(location))=(&sample.capacity,location) {
            if let Some(previous)=state.capacity_keys.get(&capacity.location_digest) {
                if previous!=location {DROPPED_RECORDS.fetch_add(1,Ordering::Relaxed);}
            } else {
                let bytes=serde_json::to_vec(location).map_or(usize::MAX,|value|value.len());
                if state.capacity_keys.len()<32 && bytes<=(64*1024usize).saturating_sub(state.capacity_key_bytes) {
                    state.capacity_key_bytes+=bytes;state.capacity_keys.insert(capacity.location_digest.clone(),location.clone());
                } else {DROPPED_RECORDS.fetch_add(1,Ordering::Relaxed);}
            }
        }
        match success {Some(true)=>state.success+=1,Some(false)=>state.failed+=1,None=>state.unclassified+=1}
        // Deterministic reservoir uses event ordinal only, never request identity.
        let capacity=sample_capacity(name);
        if state.samples.len()<capacity {state.samples.push(sample);} else {
            let mut hash=state.count;hash=(hash^(hash>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
            hash=(hash^(hash>>27)).wrapping_mul(0x94d049bb133111eb);hash^=hash>>31;
            let index=hash%state.count;if index<capacity as u64 {state.samples[index as usize]=sample;}
        }
}
/// A clock point copied under an original ledger lock and recorded only after
/// releasing it. This owns no operation, notification, or physical capability.
pub struct Point {identity:Identity,at:u64,lookup:Option<(u64,u64,u64,usize,usize)>}
impl Point {
    pub fn identity(&self)->Identity {self.identity}
    pub fn capture(identity:Identity)->Option<Self> {
        enabled().then(||Self {identity,at:crate::util::monotonic_ns(),lookup:None})
    }
    /// Capture under an original ledger lock, but defer every sink write until
    /// the caller releases it. The lookup cost is separately observable.
    pub fn capture_lookup(project:impl FnOnce()->(Identity,usize,usize))->Option<Self> {
        if !enabled() {return None;}
        let at=crate::util::monotonic_ns();
        let cpu=crate::util::thread_cpu_ns();
        let (identity,scanned,matched)=project();
        let end=crate::util::monotonic_ns();
        let cpu=crate::util::thread_cpu_ns().saturating_sub(cpu);
        Some(Self {identity,at,lookup:Some((end,end.saturating_sub(at)/1000,cpu,scanned,matched))})
    }
    pub fn record(self,name:&'static str,success:bool) {
        if let Some((end,wall_us,cpu,scanned,matched))=self.lookup {
            record("mm.identity.lookup",Sample {request:self.identity.request,operation:self.identity.operation,
                wall_us,cpu_ns:Some(cpu),success:Some(matched==1),work_bytes:None,
                begin_monotonic_ns:Some(self.at),end_monotonic_ns:Some(end),
                counts:Some([scanned as u64,matched as u64,u64::from(matched!=1)]),capacity:None},None);
        }
        record(name,Sample {request:self.identity.request,operation:self.identity.operation,
            wall_us:0,cpu_ns:None,success:Some(success),work_bytes:None,
            begin_monotonic_ns:Some(self.at),end_monotonic_ns:Some(self.at),counts:None,capacity:None},None);
    }
}
/// Existing transport timing can be reused without printing every exchange.
pub fn observe(name:&'static str,request:u64,operation:u64,wall:std::time::Duration,success:bool) {
    if !enabled() {return;}
    record(name,Sample {request,operation,wall_us:wall.as_micros().min(u64::MAX as u128) as u64,cpu_ns:None,success:Some(success),work_bytes:None,begin_monotonic_ns:None,end_monotonic_ns:None,counts:None,capacity:None},None);
}
impl Drop for Timer {fn drop(&mut self) {if !self.done {self.record(None);}}}
pub fn snapshot()->Value {
    if !enabled() {return Value::Null;}
    json!({"enabled":true,"sample_capacity_per_stage":SAMPLES,"causal_sample_capacity":CAUSAL_SAMPLES,"causal_stages":CAUSAL_STAGES,"sampling":"deterministic ordinal reservoir; aggregate count/sum/max exact, sample quantiles only",
        "thread_cpu":"present only for explicit synchronous scopes without await","unclassified":"scope returned early or dropped before explicit result classification","stage_capacity":STAGE_CAPACITY,"capacity_dictionary_max_per_stage":32,"capacity_dictionary_max_bytes_per_stage":65536,"identity":"request_exact/operation_exact preserve u64; zero means unbound selector; capacity digests are collision-checked observation keys only","cardinalities":"stage-specific inventory/match/rejection counts; allunfinished demand includes active jobs and can include already reserved writes","monotonic_scope":"local process CLOCK_MONOTONIC; cross-process comparisons require clock calibration","dropped_records":DROPPED_RECORDS.load(Ordering::Relaxed),"truncated":DROPPED_RECORDS.load(Ordering::Relaxed)>0,"stages":*stages().lock().unwrap_or_else(|e|e.into_inner())})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagnostic_samples_preserve_exact_identity_and_cardinality_without_authority() {
        let sample=Sample {request:u64::MAX,operation:u64::MAX-1,wall_us:2,cpu_ns:Some(3),success:Some(true),work_bytes:None,
            begin_monotonic_ns:Some(10),end_monotonic_ns:Some(12),counts:Some([7,2,5]),capacity:None};
        let value=serde_json::to_value(sample).unwrap();
        assert_eq!(value["request_exact"],u64::MAX.to_string());
        assert_eq!(value["operation_exact"],(u64::MAX-1).to_string());
        assert_eq!(value["observed_items"],7);assert_eq!(value["matched_items"],2);assert_eq!(value["rejected_items"],5);
        assert_eq!(value["begin_monotonic_ns"],10);assert_eq!(value["end_monotonic_ns"],12);
    }
    // Separate processes fix the default-off flag before the first production
    // Timer. C8 represents native workers; C128 is explicit contention stress.
    // This calibrates only observer CPU/serialization, never MM performance.
    #[test]
    #[ignore]
    fn history_diagnostic_sink_local_cost() {
        const LABELS:[&str;16]=["sink.0","sink.1","sink.2","sink.3","sink.4","sink.5","sink.6","sink.7",
            "sink.8","sink.9","sink.10","sink.11","sink.12","sink.13","sink.14","sink.15"];
        fn process_cpu()->u64 {let mut usage=std::mem::MaybeUninit::<libc::rusage>::zeroed();
            assert_eq!(unsafe {libc::getrusage(libc::RUSAGE_SELF,usage.as_mut_ptr())},0);
            let usage=unsafe {usage.assume_init()};
            (usage.ru_utime.tv_sec as u64+usage.ru_stime.tv_sec as u64)*1_000_000_000
                +(usage.ru_utime.tv_usec as u64+usage.ru_stime.tv_usec as u64)*1000}
        for concurrency in [1,8,128] {
            let start=Instant::now();let cpu=process_cpu();
            std::thread::scope(|scope| {for _ in 0..concurrency {scope.spawn(|| {
                for ordinal in 0..1024 {for label in LABELS {
                    let timer=Timer::sync(ordinal,u64::MAX-ordinal,label);
                    std::hint::black_box(ordinal.wrapping_mul(17));
                    timer.with_counts(7000,128,2).finish(true);
                }}
            });}});
            let cpu_ns=process_cpu()-cpu;let wall_ns=start.elapsed().as_nanos();
            let serialize=Instant::now();let value=snapshot();let data=serde_json::to_vec(&value).unwrap();
            assert!(!enabled() || value["truncated"]==false);
            eprintln!("[history.sink.calibration] enabled={} concurrency={concurrency} operations={} records={} wall_ns={wall_ns} process_cpu_ns={cpu_ns} snapshot_bytes={} serialize_wall_ns={}",
                enabled(),concurrency*1024,concurrency*1024*LABELS.len(),data.len(),serialize.elapsed().as_nanos());
        }
    }
}
