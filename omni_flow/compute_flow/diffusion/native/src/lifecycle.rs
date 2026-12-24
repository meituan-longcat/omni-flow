//! Model-independent request phases and commit/terminal CAS. Resource release
//! is a separate physical operation; transitions accept only its observed result.
use serde_json::{json,Value};
#[derive(Clone)]
pub struct Event {pub sequence:u64,pub kind:String,pub phase:String,pub observed:u64,pub details:Value}
#[derive(Clone)]
pub struct Commit {pub generation:u64,pub intent:String,pub token:String,pub resolution:Option<String>}
#[derive(Clone)]
pub enum Failure<T> {Business(T),Native {code:String,message:String,details:Value}}
pub struct Lifecycle<T> {
    pub phase:String,pub revision:u64,pub committed_generation:u64,pub commit:Option<Commit>,
    pub intent:Option<String>,pub error:Option<Failure<T>>,pub sequence:u64,pub observed:u64,pub events:Vec<Event>,
}
fn successors(phase:&str)->&'static [&'static str] {
    match phase {
        "queued"=>&["preparing","aborting","failing"],
        "preparing"=>&["admitting","aborting","failing"],
        "admitting"=>&["ready","aborting","failing"],
        "ready"=>&["running","aborting","failing"],
        "running"=>&["ready","preview","finalizing_chunk","decoding","aborting","failing"],
        "preview"=>&["running","aborting","failing"],
        "finalizing_chunk"=>&["committing","aborting","failing"],
        "committing"=>&["chunk_committed","aborting","failing","quarantined"],
        "chunk_committed"=>&["ready","decoding","aborting","failing"],
        "decoding"=>&["materializing","aborting","failing"],
        "materializing"=>&["cleaning","aborting","failing"],
        "aborting"|"failing"=>&["cleaning","quarantined"],
        "quarantined"=>&["cleaning"], "cleaning"=>&["finished","aborted","failed"], _=>&[],
    }
}
impl<T> Default for Lifecycle<T> {
    fn default()->Self {Self {phase:"queued".into(),revision:0,committed_generation:0,commit:None,intent:None,error:None,sequence:0,observed:0,events:vec![]}}
}
impl<T:Clone> Lifecycle<T> {
    pub fn begin_quantum(&mut self, abort:&mut omni_native_runtime::abort::State,
        ledger:&mut crate::resource_ledger::Ledger<T>, record:&crate::resource_ledger::Record<T>,
        now:u64) -> Result<&'static str,String> {
        if self.terminal() {return Ok("terminal");}
        self.require_observed(now)?;
        if abort.check_deadline(now) {
            let request=abort.request.as_ref().expect("accepted deadline");
            self.record_abort(&request.reason,&request.detail,now)?;
        }
        if matches!(self.phase.as_str(),"aborting"|"failing"|"quarantined") {
            return Ok("cleanup");
        }
        if self.phase=="queued" {self.prepare(now,ledger,record)?;}
        if self.phase=="ready" {self.advance("running",now,None)?;}
        if self.phase!="running" {return Err(format!("request cannot run from {}",self.phase));}
        Ok("execute")
    }
    /// Settle an interpreter quantum against the original abort owner. This
    /// selects logical cleanup only; the original ledger/fences still decide
    /// when physical release and terminal publication are safe.
    pub fn finish_quantum(&mut self, abort:&mut omni_native_runtime::abort::State,
        cursor_status:&str, cursor_error:Option<&str>, execution_failed:bool,
        now:u64) -> Result<bool,String> {
        self.require_observed(now)?;
        if self.terminal() {return Ok(false);}
        if execution_failed {return Ok(self.cleanup_ready(abort.request.is_some(),abort.can_cleanup()));}
        if abort.request.is_some() || cursor_status=="aborted" {
            if abort.request.is_none() {
                let detail="reference interpreter observed abort";
                abort.request(omni_native_runtime::abort::Request {reason:"internal".into(),observed:now,detail:detail.into()});
                self.record_abort("internal",detail,now)?;
            }
            return Ok(self.cleanup_ready(true,abort.can_cleanup()));
        }
        if cursor_status=="failed" {
            self.intent=Some("failed".into());
            self.error=Some(Failure::Native {code:"handler_error".into(),
                message:cursor_error.unwrap_or("reference interpreter failed").into(),details:json!({})});
            if !matches!(self.phase.as_str(),"committing"|"aborting"|"failing"|"quarantined"|"cleaning") {
                self.advance("failing",now,None)?;
            }
            return Ok(self.cleanup_ready(false,abort.can_cleanup()));
        }
        if cursor_status=="completed" {
            self.advance("decoding",now,None)?;
            self.advance("materializing",now,None)?;
            return Ok(true);
        }
        if !matches!(cursor_status,"ready"|"running"|"suspended") {
            return Err("invalid quantum cursor status".into());
        }
        self.advance("ready",now,None)?;
        Ok(false)
    }
    /// Admit the logical request and its original ledger record together.
    /// All fallible validation precedes mutation; this is not an MM allocation.
    pub fn prepare(&mut self, now:u64, ledger:&mut crate::resource_ledger::Ledger<T>,
        record:&crate::resource_ledger::Record<T>) -> Result<(),String> {
        if self.phase != "queued" {return Err("prepare requires QUEUED request".into());}
        self.require_observed(now)?;
        self.revision.checked_add(3).ok_or("lifecycle revision overflow")?;
        self.sequence.checked_add(3).ok_or("lifecycle sequence overflow")?;
        if record.kind != "admission_lease" {return Err("prepare requires admission lease record".into());}
        ledger.acquire(record)?;
        self.advance("preparing",now,None)?;
        self.advance("admitting",now,None)?;
        self.advance("ready",now,None)?;
        Ok(())
    }
    pub fn terminal(&self)->bool {matches!(self.phase.as_str(),"finished"|"aborted"|"failed")}
    pub fn cleanup_ready(&self,aborted:bool,can_cleanup:bool)->bool {
        matches!(self.phase.as_str(),"aborting"|"failing"|"quarantined"|"materializing") && (!aborted || can_cleanup)
    }
    pub fn require_observed(&self,now:u64)->Result<(),String> {
        if now<self.observed {Err("lifecycle event timestamp cannot move backwards".into())}else{Ok(())}
    }
    pub fn emit(&mut self,kind:&str,now:u64,details:Value)->Result<(),String> {
        self.require_observed(now)?;let next=self.sequence.checked_add(1).ok_or("lifecycle sequence overflow")?;
        self.events.push(Event {sequence:self.sequence,kind:kind.into(),phase:self.phase.clone(),observed:now,details});
        self.sequence=next;self.observed=now;Ok(())
    }
    pub fn advance(&mut self,target:&str,now:u64,expected:Option<u64>)->Result<u64,String> {
        self.require_observed(now)?;
        if expected.is_some_and(|revision|revision!=self.revision) {return Err(format!("lifecycle revision conflict: expected {}, got {}",expected.unwrap(),self.revision));}
        if !successors(&self.phase).contains(&target) {return Err(format!("invalid lifecycle transition {} -> {target}",self.phase));}
        let revision=self.revision.checked_add(1).ok_or("lifecycle revision overflow")?;
        self.sequence.checked_add(1).ok_or("lifecycle sequence overflow")?;
        let previous=std::mem::replace(&mut self.phase,target.into());self.revision=revision;
        self.emit("state_changed",now,json!({"from":previous,"to":target,"revision":revision}))?;Ok(revision)
    }
    pub fn record_abort(&mut self,reason:&str,detail:&str,now:u64)->Result<(),String> {
        self.require_observed(now)?;
        if self.intent.as_deref()!=Some("failed") {self.intent=Some("aborted".into());}
        self.emit(if reason=="deadline" {"deadline_expired"}else{"abort_requested"},now,json!({"reason":reason,"detail":detail}))?;
        if !matches!(self.phase.as_str(),"committing"|"aborting"|"failing"|"quarantined"|"cleaning") {self.advance("aborting",now,None)?;}Ok(())
    }
    pub fn fail(&mut self,error:T,now:u64)->Result<(),String> {
        self.fail_with(Failure::Business(error), now)
    }
    pub fn fail_with(&mut self,error:Failure<T>,now:u64)->Result<(),String> {
        self.require_observed(now)?;
        if self.terminal() {return Err("terminal lifecycle cannot fail again".into());}
        self.intent=Some("failed".into());self.error=Some(error);
        if !matches!(self.phase.as_str(),"committing"|"aborting"|"failing"|"quarantined"|"cleaning") {self.advance("failing",now,None)?;}Ok(())
    }
    pub fn begin_commit(&mut self,generation:u64,intent:String,token:String,now:u64,expected:u64)->Result<Commit,String> {
        self.require_observed(now)?;
        if self.phase!="finalizing_chunk" {return Err("commit requires FINALIZING_CHUNK".into());}
        if self.revision!=expected {return Err("commit begin lost lifecycle CAS".into());}
        if self.committed_generation.checked_add(1)!=Some(generation) {return Err("commit generation must be monotonic".into());}
        if intent.is_empty() {return Err("commit intent_digest must be non-empty".into());}
        let attempt=Commit {generation,intent,token:token.clone(),resolution:None};
        self.advance("committing",now,Some(expected))?;self.commit=Some(attempt.clone());
        self.emit("commit_started",now,json!({"generation":generation,"token":token}))?;Ok(attempt)
    }
    /// Returns whether original active resource records must be quarantined.
    pub fn resolve_commit(&mut self,token:&str,resolution:&str,now:u64,aborted:bool)->Result<bool,String> {
        self.require_observed(now)?;
        let attempt=self.commit.as_ref().filter(|a|self.phase=="committing" && a.resolution.is_none())
            .ok_or("there is no in-flight commit")?;
        if token!=attempt.token {return Err("commit completion lost attempt CAS".into());}
        if !["success","rolled_back","completion_unknown"].contains(&resolution) {return Err("invalid commit resolution".into());}
        let generation=attempt.generation;self.commit.as_mut().unwrap().resolution=Some(resolution.into());
        self.emit("commit_resolved",now,json!({"generation":generation,"resolution":resolution}))?;
        if resolution=="success" {
            self.committed_generation=generation;self.advance("chunk_committed",now,None)?;
            if self.intent.as_deref()==Some("failed") {self.advance("failing",now,None)?;}
            else if aborted {self.advance("aborting",now,None)?;}return Ok(false);
        }
        if resolution=="completion_unknown" {
            self.intent=Some("failed".into());self.error=Some(Failure::Native {code:"completion_unknown".into(),
                message:"commit completion is unknown; resources quarantined".into(),details:json!({"generation":generation,"token":token})});
            self.advance("quarantined",now,None)?;return Ok(true);
        }
        if self.intent.as_deref()==Some("failed") {self.advance("failing",now,None)?;}
        else if aborted {self.advance("aborting",now,None)?;}
        else {self.intent=Some("failed".into());self.error=Some(Failure::Native {code:"commit_conflict".into(),message:"commit rolled back before publication".into(),details:json!({})});self.advance("failing",now,None)?;}
        Ok(false)
    }
    pub fn start_cleanup(&mut self,now:u64,aborted:bool,can_cleanup:bool)->Result<(),String> {
        self.require_observed(now)?;
        if self.terminal() {return Err("terminal lifecycle cannot clean again".into());}
        if self.commit.as_ref().is_some_and(|attempt|attempt.resolution.is_none()) {return Err("cannot cleanup while commit completion is unknown".into());}
        if aborted && !can_cleanup {return Err("abort cleanup requires collective/unsafe-section convergence".into());}
        if self.intent.is_none() {self.intent=Some("finished".into());}
        if self.phase!="cleaning" {self.advance("cleaning",now,None)?;}Ok(())
    }
    pub fn cleanup_failed(&mut self,failures:Value) {
        self.intent=Some("failed".into());self.error=Some(Failure::Native {code:"resource_cleanup_failed".into(),message:"one or more request resources could not be released".into(),details:json!({"failures":failures})});
    }
    pub fn complete_cleanup(&mut self,now:u64,resources_safe:bool,aborted:bool,can_cleanup:bool,published:bool)->Result<String,String> {
        self.require_observed(now)?;
        if self.phase!="cleaning" {return Err("terminal requires CLEANING phase".into());}
        if !resources_safe {return Err("active resources remain at terminal boundary".into());}
        if aborted && !can_cleanup {return Err("terminal abort requires collective/unsafe-section convergence".into());}
        let intent=self.intent.clone().ok_or("terminal intent is missing")?;
        if published {return Err("terminal was already published".into());}
        self.advance(&intent,now,None)?;Ok(intent)
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::resource_ledger::{Ledger, Record};
    fn record() -> Record<()> {
        Record {id:"admission".into(),kind:"admission_lease".into(),
            status:"active".into(),metadata:(),retained:None}
    }
    fn running() -> Lifecycle<()> {
        let mut lifecycle=Lifecycle::default();
        lifecycle.prepare(1,&mut Ledger::default(),&record()).unwrap();
        lifecycle.advance("running",1,None).unwrap();
        lifecycle
    }
    #[test]
    fn quantum_deadline_precedes_admission_and_terminal_is_idempotent() {
        let mut lifecycle=Lifecycle::<()>::default();
        let mut ledger=Ledger::default();
        let mut abort=omni_native_runtime::abort::State::new(Some(2));
        assert_eq!(lifecycle.begin_quantum(&mut abort,&mut ledger,&record(),2).unwrap(),"cleanup");
        assert_eq!(ledger.records().count(),0);
        assert_eq!(lifecycle.phase,"aborting");
        assert_eq!(abort.request.as_ref().unwrap().reason,"deadline");
        let mut lifecycle=Lifecycle::<()>::default();
        let mut abort=omni_native_runtime::abort::State::new(None);
        assert_eq!(lifecycle.begin_quantum(&mut abort,&mut ledger,&record(),3).unwrap(),"execute");
        assert_eq!(ledger.records().count(),1);
        assert_eq!(lifecycle.phase,"running");
        lifecycle.phase="finished".into();
        assert_eq!(lifecycle.begin_quantum(&mut abort,&mut ledger,&record(),0).unwrap(),"terminal");
        assert_eq!(ledger.records().count(),1);
    }
    #[test]
    fn quantum_completion_preserves_phase_events_and_original_abort_fence() {
        let mut lifecycle=running();
        let mut abort=omni_native_runtime::abort::State::new(None);
        assert!(lifecycle.finish_quantum(&mut abort,"completed",None,false,2).unwrap());
        assert_eq!(lifecycle.phase,"materializing");
        assert_eq!(lifecycle.events.iter().rev().take(2).map(|e|e.phase.as_str()).collect::<Vec<_>>(),
            ["materializing","decoding"]);
        let mut lifecycle=running();
        abort.enter("physical-io".into()).unwrap();
        assert!(!lifecycle.finish_quantum(&mut abort,"aborted",None,false,2).unwrap());
        assert_eq!(lifecycle.phase,"aborting");
        assert_eq!(abort.request.as_ref().unwrap().reason,"internal");
        abort.leave("physical-io").unwrap();
        assert!(lifecycle.finish_quantum(&mut abort,"aborted",None,false,3).unwrap());
    }
    #[test]
    fn quantum_failure_precedes_abort_and_retains_original_error() {
        let mut lifecycle=running();
        let mut abort=omni_native_runtime::abort::State::new(None);
        lifecycle.fail((),2).unwrap();
        abort.request(omni_native_runtime::abort::Request {reason:"client".into(),observed:2,detail:String::new()});
        abort.enter("original-work".into()).unwrap();
        assert!(!lifecycle.finish_quantum(&mut abort,"failed",Some("replacement"),true,3).unwrap());
        assert!(matches!(lifecycle.error,Some(Failure::Business(()))));
        abort.leave("original-work").unwrap();
        assert!(lifecycle.finish_quantum(&mut abort,"failed",None,true,4).unwrap());
        assert_eq!(lifecycle.intent.as_deref(),Some("failed"));
    }
    #[test]
    fn quantum_yield_and_cursor_failure_use_shared_lifecycle() {
        let mut lifecycle=running();
        let mut abort=omni_native_runtime::abort::State::new(None);
        assert!(!lifecycle.finish_quantum(&mut abort,"suspended",None,false,2).unwrap());
        assert_eq!(lifecycle.phase,"ready");
        lifecycle.advance("running",3,None).unwrap();
        assert!(lifecycle.finish_quantum(&mut abort,"failed",Some("numerics failed"),false,4).unwrap());
        assert_eq!(lifecycle.phase,"failing");
        assert!(matches!(lifecycle.error,Some(Failure::Native {ref code,ref message,..})
            if code=="handler_error" && message=="numerics failed"));
    }
    #[test]
    fn completed_cursor_cannot_override_an_accepted_cancel_or_unknown_commit() {
        let mut lifecycle=running();
        let mut abort=omni_native_runtime::abort::State::new(None);
        abort.request(omni_native_runtime::abort::Request {reason:"client".into(),observed:2,detail:String::new()});
        lifecycle.record_abort("client","",2).unwrap();
        assert!(lifecycle.finish_quantum(&mut abort,"completed",None,false,3).unwrap());
        assert_eq!(lifecycle.phase,"aborting");
        assert_eq!(lifecycle.intent.as_deref(),Some("aborted"));

        let mut lifecycle=running();
        lifecycle.advance("finalizing_chunk",2,None).unwrap();
        lifecycle.begin_commit(1,"intent".into(),"token".into(),3,lifecycle.revision).unwrap();
        lifecycle.record_abort("client","",4).unwrap();
        assert!(!lifecycle.finish_quantum(&mut abort,"completed",None,false,5).unwrap());
        assert_eq!(lifecycle.phase,"committing");
        assert!(lifecycle.start_cleanup(5,true,true).is_err());
    }
    #[test]
    fn admission_preserves_events_and_rejects_duplicate_without_partial_transition() {
        let mut lifecycle=Lifecycle::<()>::default();
        let mut ledger=Ledger::default();
        ledger.acquire(&record()).unwrap();
        assert!(lifecycle.prepare(1,&mut ledger,&record()).is_err());
        assert_eq!(lifecycle.phase,"queued");
        assert_eq!(lifecycle.revision,0);
        assert!(lifecycle.events.is_empty());
        let mut ledger=Ledger::default();
        lifecycle.prepare(2,&mut ledger,&record()).unwrap();
        assert_eq!(lifecycle.phase,"ready");
        assert_eq!(lifecycle.revision,3);
        assert_eq!(lifecycle.events.iter().map(|e|e.phase.as_str()).collect::<Vec<_>>(),
            ["preparing","admitting","ready"]);
        assert_eq!(ledger.records().count(),1);
    }
    #[test]
    fn invalid_timestamp_or_counter_does_not_acquire_a_record() {
        let mut lifecycle=Lifecycle::<()>::default();
        lifecycle.observed=4;
        let mut ledger=Ledger::default();
        assert!(lifecycle.prepare(3,&mut ledger,&record()).is_err());
        lifecycle.sequence=u64::MAX-2;
        assert!(lifecycle.prepare(4,&mut ledger,&record()).is_err());
        assert_eq!(ledger.records().count(),0);
        assert_eq!(lifecycle.phase,"queued");
    }
}
