//! Diagnostic intervals only. Dropping a span never cancels or fences work.
use super::*;
use crate::lifecycle::OwnerToken;

#[derive(Clone,Copy,serde::Serialize)]
pub struct OperationIdentity {pub owner:OwnerToken,pub request:u64,pub operation:u64}
#[derive(Clone,Copy,serde::Serialize)]
#[serde(rename_all="snake_case")]
pub enum OperationOutcome {
    Completed, CancelledConfirmed, FailedConfirmed, Quarantined,
    ObservationError, ObservationPending, ObserverAbandoned,
}
impl OperationOutcome {
    /// Classifies the existing ledger report, never advances its state.
    pub fn from_status(status:&crate::global_param::transfers::TransferStatus)->Self {
        use crate::global_param::transfers::TransferStatus as S;
        match status {
            S::Queued|S::WaitingCapacity|S::WaitingDependencies|S::Running|S::CancelRequested=>Self::ObservationPending,
            S::Cancelled=>Self::CancelledConfirmed,
            S::Failed {quarantined:true,..}=>Self::Quarantined,
            S::Failed {quarantined:false,..}=>Self::FailedConfirmed,
            S::Expired=>Self::ObservationError,
            S::MetadataSynced {pending:true}=>Self::ObservationPending,
            S::NativeOperation {..}|S::Complete {..}|S::Prepared {..}|S::PreparedGroup {..}
            |S::NativeProduced {..}|S::NativeProducedSummary {..}|S::NativeRangesFrozen {..}
            |S::NativeProducerGroup {..}|S::NativeRead {..}|S::PoolClosed {..}
            |S::MetadataSynced {pending:false}|S::ResourcesReleased
            |S::TensorReady {..}|S::Resharded {..}|S::PrefixMatched {..}=>Self::Completed,
        }
    }
    /// Only errors decoded from a ledger status qualify; transport errors do not.
    pub fn from_terminal_error(error:&DataFlowError)->Self {
        match error {DataFlowError::Cancelled=>Self::CancelledConfirmed,
            DataFlowError::OperationFailed(_)=>Self::FailedConfirmed,
            DataFlowError::Quarantined(_)=>Self::Quarantined,_=>Self::ObservationError}
    }
}
/// The caller must finish only from the original operation's terminal receipt.
/// A phase may end before physical completion: `phase` describes that boundary.
pub struct OperationSpan {
    capture:Option<(Arc<Observer>,u64,TraceContext,u64)>,
    identity:OperationIdentity,phase:&'static str,start:u64,outcome:OperationOutcome,
    diagnostic:bool,
}
impl OperationSpan {
    /// SDK wait interval includes RPC and owner scheduling; it is not worker CPU.
    pub fn sdk(identity:OperationIdentity,phase:&'static str)->Option<Self> {
        if std::env::var_os("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref()!=Some(std::ffi::OsStr::new("1")) {return None;}
        Some(Self {capture:None,identity,phase,start:monotonic_ns(),
            outcome:OperationOutcome::ObserverAbandoned,diagnostic:true})
    }
    pub fn finish(&mut self,outcome:OperationOutcome) {self.outcome=outcome;}
}
impl Observer {
    pub fn operations_enabled(&self)->bool {self.enabled.load(Ordering::Relaxed)}
    /// Reuses the original BeginRequest trace link; no implicit request admission.
    pub fn operation(self:&Arc<Self>,identity:OperationIdentity,phase:&'static str)->Option<OperationSpan> {
        if !self.enabled.load(Ordering::Relaxed) {return None;}
        if identity.owner.epoch!=self.epoch {return None;}
        let mut state=self.state.lock();
        if !self.enabled.load(Ordering::Acquire) {return None;}
        let context=state.requests.get(&(identity.owner.id,identity.request))?.clone();
        if state.count+state.active>=MAX_SPANS {
            state.dropped+=1;
            if let Some(trace)=state.traces.get_mut(&context.id()) {trace["dropped_spans"]=json!(trace["dropped_spans"].as_u64().unwrap_or(0)+1);}
            return None;
        }
        state.next+=1;let id=state.next;state.active+=1;state.active_operations+=1;
        Some(OperationSpan {capture:Some((self.clone(),state.generation,context,id)),identity,phase,
            start:monotonic_ns(),outcome:OperationOutcome::ObserverAbandoned,diagnostic:false})
    }
}
impl Drop for OperationSpan {
    fn drop(&mut self) {
        let end=monotonic_ns();
        let attrs=json!({"identity":self.identity,"phase":self.phase,"outcome":self.outcome,
            "begin_monotonic_ns":self.start,"end_monotonic_ns":end,"elapsed_ns":end.saturating_sub(self.start),
            "scope":if self.diagnostic {"sdk_operation_wait"}else{"native_operation_phase"},
            "is_completion_proof":false});
        if self.diagnostic {
            use std::io::Write;
            let _=writeln!(std::io::stderr(),"[detail.mm.operation] {}",json!({"pid":std::process::id(),"interval":attrs}));
        }
        let Some((observer,generation,context,id))=&self.capture else{return};
        let span=json!({"span_key":{"session_id":context.session_id,"gc_id":context.gc_id,"role":"memory_manager",
            "node":format!("native_operation.{}",self.phase),"activation_id":id.to_string(),"or_group":""},
            "closed":true,"values":[],"remote_send_wall":null,"arrive_wall":null,"events":[
                {"tag":"native_operation_start","ts":self.start as f64/1e9,"seq":id*2,"attrs":{"identity":self.identity}},
                {"tag":"native_operation_end","ts":end as f64/1e9,"seq":id*2+1,"attrs":attrs}]});
        let bytes=json_byte_len(&span);
        let mut state=observer.state.lock();if state.generation!=*generation {return;}
        state.active=state.active.saturating_sub(1);state.active_operations=state.active_operations.saturating_sub(1);state.count+=1;
        if state.bytes+bytes>MAX_TRACE_BYTES {
            state.dropped+=1;
            if let Some(trace)=state.traces.get_mut(&context.id()) {trace["dropped_spans"]=json!(trace["dropped_spans"].as_u64().unwrap_or(0)+1);}
            return;
        }
        state.bytes+=bytes;
        if let Some(trace)=state.traces.get_mut(&context.id()) {trace["spans"].as_array_mut().unwrap().push(span);}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn query(action:&str,session:&str)->Query {Query {action:action.into(),session:Some(session.into()),trace_id:None,include_spans:true}}
    fn linked()->Arc<Observer> {
        let observer=Observer::new("test".into(),7);
        observer.query(query("start","capture"),0,0).unwrap();
        drop(observer.dispatch(&serde_json::to_vec(&json!({"method":"transfer","request":{
            "owner":{"epoch":7,"id":2},"request":3,"operation":"begin_request",
            "trace":{"session_id":"s","gc_id":"g"}}})).unwrap()));
        observer
    }
    fn identity()->OperationIdentity {OperationIdentity {owner:OwnerToken {epoch:7,id:2},request:3,operation:5}}
    #[test]
    fn abandoned_observer_is_not_a_completion_and_late_finish_keeps_capture() {
        let observer=linked();let span=observer.operation(identity(),"allocation").unwrap();
        let state=observer.query(query("status","capture"),1,0).unwrap();
        assert_eq!(state["diagnostics"]["inflight_rpcs"],0);
        assert_eq!(state["diagnostics"]["active_operation_spans"],1);
        observer.query(query("stop","capture"),1,0).unwrap();
        assert!(observer.query(query("start","next"),0,0).is_err());
        drop(span);
        let state=observer.query(query("traces","capture"),1,0).unwrap();
        let attrs=&state["traces"][0]["spans"][1]["events"][1]["attrs"];
        assert_eq!(attrs["outcome"],"observer_abandoned");
        assert_eq!(attrs["identity"]["operation"],5);
        assert_eq!(attrs["is_completion_proof"],false);
        assert_eq!(state["diagnostics"]["active_internal_operations"],1);
        assert!(observer.query(query("start","next"),1,0).is_err());
    }
    #[test]
    fn disabled_observer_and_cancel_intent_never_manufacture_completion() {
        let observer=Observer::new("disabled".into(),7);
        assert!(observer.operation(identity(),"allocation").is_none());
        assert_eq!(observer.state.lock().active,0);
        use crate::global_param::transfers::TransferStatus as S;
        for status in [S::Queued,S::WaitingCapacity,S::WaitingDependencies,S::Running,S::CancelRequested] {
            assert!(matches!(OperationOutcome::from_status(&status),OperationOutcome::ObservationPending));
        }
        assert!(matches!(OperationOutcome::from_status(&S::Expired),OperationOutcome::ObservationError));
        assert!(matches!(OperationOutcome::from_status(&S::Failed {error:"unknown IO".into(),quarantined:true}),OperationOutcome::Quarantined));
    }
    #[test]
    fn identity_bounds_and_explicit_terminal_outcomes() {
        let observer=linked();
        let mut wrong=identity();wrong.owner.epoch=8;assert!(observer.operation(wrong,"publication").is_none());
        wrong=identity();wrong.request=8;assert!(observer.operation(wrong,"publication").is_none());
        for outcome in [OperationOutcome::Completed,OperationOutcome::CancelledConfirmed,OperationOutcome::Quarantined] {
            let mut span=observer.operation(identity(),"publication").unwrap();span.finish(outcome);drop(span);
        }
        let state=observer.query(query("traces","capture"),0,0).unwrap();
        let spans=state["traces"][0]["spans"].as_array().unwrap();
        assert_eq!(spans[2]["events"][1]["attrs"]["outcome"],"cancelled_confirmed");
        assert_eq!(spans[3]["events"][1]["attrs"]["outcome"],"quarantined");
        observer.state.lock().count=MAX_SPANS;
        assert!(observer.operation(identity(),"publication").is_none());
        assert_eq!(observer.query(query("status","capture"),0,0).unwrap()["diagnostics"]["dropped_request_spans"],1);
    }
}
