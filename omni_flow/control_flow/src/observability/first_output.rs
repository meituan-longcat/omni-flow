//! Temporary opt-in first-output causal diagnostics; no runtime authority.
use std::sync::{Arc,Mutex,OnceLock,atomic::{AtomicBool,Ordering}};
use std::time::Instant;
#[derive(Clone,Default)]
pub struct FirstOutput(Option<Arc<Inner>>);
struct Inner {kind:String,target:Option<String>,request:crate::protocol::RequestKey,start:Instant,monotonic:f64,marks:Mutex<Vec<(&'static str,f64)>>,first:AtomicBool}
impl FirstOutput {
    pub fn enabled()->bool {
        static ON:OnceLock<bool>=OnceLock::new();
        *ON.get_or_init(||std::env::var_os("OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1")))
    }
    pub fn once(kind:&str,request:&crate::protocol::RequestKey)->Self {
        Self::once_scoped(kind,request,None)
    }
    /// Distinguish source and returning deliveries on the same actor/request.
    /// Target is observational identity only; the existing global cap remains.
    pub fn once_for_target(kind:&str,request:&crate::protocol::RequestKey,target:&str)->Self {
        Self::once_scoped(kind,request,Some(target))
    }
    fn once_scoped(kind:&str,request:&crate::protocol::RequestKey,target:Option<&str>)->Self {
        if !Self::enabled(){return Self(None);}
        static SEEN:OnceLock<Mutex<std::collections::HashSet<(String,crate::protocol::RequestKey,Option<String>)>>>=OnceLock::new();
        let mut seen=SEEN.get_or_init(||Mutex::new(Default::default())).lock().unwrap();
        if seen.len()>=32768 || !seen.insert((kind.into(),request.clone(),target.map(str::to_owned))) {return Self(None);}
        drop(seen);Self::new_scoped(kind,request,target)
    }
    pub fn new(kind:&str,request:&crate::protocol::RequestKey)->Self {
        Self::new_scoped(kind,request,None)
    }
    fn new_scoped(kind:&str,request:&crate::protocol::RequestKey,target:Option<&str>)->Self {
        if !Self::enabled(){return Self(None);}
        Self(Some(Arc::new(Inner {kind:kind.into(),target:target.map(str::to_owned),request:request.clone(),start:Instant::now(),monotonic:super::monotonic_now(),marks:Mutex::new(vec![]),first:AtomicBool::new(true)})))
    }
    pub fn mark(&self,name:&'static str) {if let Some(i)=&self.0 {
        let mut marks=i.marks.lock().unwrap();
        if marks.len()<64 && !marks.iter().any(|(tag,_)|*tag==name) {
            marks.push((name,i.start.elapsed().as_secs_f64()*1000.));
        }
    }}
    #[inline]
    pub fn is_active(&self) -> bool {
        self.0.is_some()
    }
    pub fn first(&self)->bool {self.0.as_ref().is_some_and(|i|i.first.swap(false,Ordering::Relaxed))}
}
fn records()->&'static Mutex<Vec<serde_json::Value>> {static RECORDS:OnceLock<Mutex<Vec<serde_json::Value>>>=OnceLock::new();RECORDS.get_or_init(||Mutex::new(vec![]))}
pub(crate) fn snapshot()->serde_json::Value {serde_json::json!(records().lock().unwrap().clone())}
impl Drop for Inner {fn drop(&mut self) {let mut records=records().lock().unwrap();if records.len()<32768 {records.push(serde_json::json!({"kind":self.kind,"target":self.target,"request":self.request,"monotonic":self.monotonic,"marks":self.marks.get_mut().unwrap()}));}}}

/// Export an already bounded native trace using its original monotonic clock.
pub(crate) fn record_timestamps(kind:&str,request:&crate::protocol::RequestKey,events:&[(&'static str,f64)]) {
    if !FirstOutput::enabled(){return;}
    let Some((_,start))=events.first() else{return;};
    let marks:Vec<_>=events.iter().map(|(name,ts)|(*name,(ts-start)*1000.)).collect();
    let mut out=records().lock().unwrap();
    if out.len()<32768 {out.push(serde_json::json!({"kind":kind,"request":request,"monotonic":start,"marks":marks}));}
}

#[cfg(test)]
mod tests {
    #[test]
    fn diagnostic_flag_requires_explicit_one() {
        const EXPECTED:&str="OMNI_TEST_FIRST_OUTPUT_DIAGNOSTICS_EXPECTED";
        if let Ok(expected)=std::env::var(EXPECTED) {
            assert_eq!(super::FirstOutput::enabled(),expected=="1");
            let request=crate::protocol::RequestKey::new("diagnostics", "targets").unwrap();
            for target in ["source", "return", "source"] {
                let trace=super::FirstOutput::once_for_target("delivery",&request,target);
                trace.mark("seen");
            }
            let rows=super::snapshot();let rows=rows.as_array().unwrap();
            assert_eq!(rows.len(),if expected=="1" {2} else {0});
            if expected=="1" {
                assert_eq!(rows[0]["target"],"source");
                assert_eq!(rows[1]["target"],"return");
            }
            return;
        }
        // Exercise the real OnceLock in separate processes, without racing
        // environment mutation against other tests or enabled diagnostics.
        for value in [None,Some(""),Some("0"),Some("false"),Some("1")] {
            let mut child=std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact","observability::first_output::tests::diagnostic_flag_requires_explicit_one"])
                .env(EXPECTED,if value==Some("1") {"1"} else {"0"});
            if let Some(value)=value {child.env("OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS",value);}
            else {child.env_remove("OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS");}
            let output=child.output().unwrap();
            assert!(output.status.success(),"switch {value:?}: {} {}",
                String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"),"child filter must execute the assertion");
        }
    }
}
