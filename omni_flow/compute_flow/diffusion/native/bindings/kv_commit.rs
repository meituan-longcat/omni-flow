//! Local commit policy only. Original sequence leases/publication receipts own
//! physical resources; these phases never certify IO completion.
use parking_lot::Mutex;
use pyo3::prelude::*;
use std::{collections::HashMap, sync::Arc};
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeKVAllocationError, pyo3::exceptions::PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeKVCommitError, pyo3::exceptions::PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeKVCommitCompletionUnknown, NativeKVCommitError);
fn allocation_error(message:&str)->PyErr {NativeKVAllocationError::new_err(message.to_owned())}
fn commit_error(message:&str)->PyErr {NativeKVCommitError::new_err(message.to_owned())}
#[derive(Clone,Copy,PartialEq)]
enum Allocation {Allocating,Active,Releasing,Committed,Released,Quarantined}
impl Allocation {
    fn label(self)->&'static str {match self {Self::Allocating=>"allocating",Self::Active=>"active",Self::Releasing=>"releasing",Self::Committed=>"committed",Self::Released=>"released",Self::Quarantined=>"quarantined"}}
}
#[pyclass(name="NativeKVAllocationPolicy",frozen)]
#[derive(Clone,Default)]
pub struct Allocations {states:Arc<Mutex<HashMap<String,Allocation>>>}
#[pymethods]
impl Allocations {
    #[new] fn new()->Self {Self::default()}
    fn reserve(&self,id:String)->PyResult<()> {
        let mut states=self.states.lock();
        if states.contains_key(&id) {return Err(allocation_error("KV allocation identity already exists"))}
        states.insert(id,Allocation::Allocating);Ok(())
    }
    fn activate(&self,id:&str)->PyResult<()> {self.transition(id,Allocation::Allocating,Allocation::Active,"KV allocation reservation changed unexpectedly")}
    fn state(&self,id:&str)->PyResult<&'static str> {self.states.lock().get(id).copied().map(Allocation::label).ok_or_else(||allocation_error("unknown KV allocation"))}
    fn require_active(&self,id:&str)->PyResult<()> {
        if self.states.lock().get(id)!=Some(&Allocation::Active) {return Err(allocation_error("KV allocation is not active"))} Ok(())
    }
    fn begin_close(&self,id:&str)->PyResult<()> {self.transition(id,Allocation::Active,Allocation::Releasing,"KV allocation is not active")}
    fn finish_close(&self,id:&str,committed:bool)->PyResult<()> {self.transition(id,Allocation::Releasing,
        if committed {Allocation::Committed} else {Allocation::Released},"KV allocation close is out of order")}
    fn allocation_failed(&self,id:&str,unknown:bool)->PyResult<()> {self.transition(id,Allocation::Allocating,
        if unknown {Allocation::Quarantined} else {Allocation::Released},"KV allocation reservation changed unexpectedly")}
    fn quarantine(&self,id:&str)->PyResult<()> {
        let mut states=self.states.lock();let state=states.get_mut(id).ok_or_else(||allocation_error("unknown KV allocation"))?;
        if matches!(state,Allocation::Committed|Allocation::Released) {return Err(allocation_error("finalized KV allocation cannot quarantine"))}
        *state=Allocation::Quarantined;Ok(())
    }
}
impl Allocations {
    fn transition(&self,id:&str,from:Allocation,to:Allocation,message:&str)->PyResult<()> {
        let mut states=self.states.lock();
        if states.get(id)!=Some(&from) {return Err(allocation_error(message))}
        states.insert(id.to_owned(),to);Ok(())
    }
}
#[derive(Clone,Copy,PartialEq)]
enum Phase {Prepared,Preparing,Forwarded,Committing,Published,Committed,RollingBack,RolledBack,Quarantined}
impl Phase {fn label(self)->&'static str {match self {
    Self::Prepared=>"prepared",Self::Preparing=>"preparing_forward",Self::Forwarded=>"canonical_forwarded",
    Self::Committing=>"committing",Self::Published=>"kv_published",Self::Committed=>"committed",
    Self::RollingBack=>"rolling_back",Self::RolledBack=>"rolled_back",Self::Quarantined=>"quarantined",
}}}
#[pyclass(name="NativeKVCommitPolicy",frozen)]
#[derive(Clone)]
pub struct Commit {phase:Arc<Mutex<Phase>>,allocations:Allocations,id:String}
impl Commit {
    fn require(&self,phase:Phase,message:&str)->PyResult<()> {if *self.phase.lock()!=phase {Err(commit_error(message))} else {Ok(())}}
    fn transition(&self,from:Phase,to:Phase,message:&str)->PyResult<()> {
        let mut phase=self.phase.lock();if *phase!=from {return Err(commit_error(message))} *phase=to;Ok(())
    }
}
#[pymethods]
impl Commit {
    #[new] fn new(allocations:&Allocations,id:String)->PyResult<Self> {
        allocations.require_active(&id)?;Ok(Self {phase:Arc::new(Mutex::new(Phase::Prepared)),allocations:allocations.clone(),id})
    }
    #[getter] fn state(&self)->&'static str {self.phase.lock().label()}
    fn begin_forward(&self,has_access:bool)->PyResult<()> {
        if has_access {return Err(commit_error("canonical forward admission is out of order"))}
        self.transition(Phase::Prepared,Phase::Preparing,"canonical forward admission is out of order")
    }
    fn forward_ready(&self)->PyResult<()> {self.transition(Phase::Preparing,Phase::Prepared,"canonical forward admission is out of order")}
    fn record_forward(&self,proof:&Bound<'_,PyAny>,allocation:&Bound<'_,PyAny>,ranks:&Bound<'_,PyAny>,recorded:bool)->PyResult<()> {
        self.require(Phase::Prepared,"canonical forward proof is out of order")?;
        if !recorded {return Err(commit_error("canonical forward requires before-forward native authority and a recorded completion"))}
        if !proof.getattr("allocation_id")?.eq(&self.id)? {return Err(commit_error("canonical proof belongs to another allocation"))}
        let fences=proof.getattr("rank_fences")?;
        let actual=pyo3::types::PyTuple::new(proof.py(),fences.try_iter()?.map(|v|v?.getattr("rank")).collect::<PyResult<Vec<_>>>()?)?;
        if !actual.eq(ranks)? {return Err(commit_error("canonical proof does not cover participating ranks"))}
        let expected=allocation.getattr("binding")?.getattr("layout")?.getattr("component_names")?;
        for fence in fences.try_iter()? {let fence=fence?;
            if !fence.getattr("initialized_components")?.eq(&expected)? {
                return Err(commit_error(&format!("rank {} did not initialize every KV component",fence.getattr("rank")?)))
            }
        }
        self.transition(Phase::Prepared,Phase::Forwarded,"canonical forward proof is out of order")
    }
    fn begin_commit(&self,publication:&Bound<'_,PyAny>,allocation:&Bound<'_,PyAny>,history:&Bound<'_,PyAny>,aborted:bool)->PyResult<bool> {
        self.require(Phase::Forwarded,"commit requires canonical forward proof")?;
        let request=allocation.getattr("request")?;
        if !publication.getattr("prefix_len")?.eq(request.getattr("prefix_length")?)?
            || !publication.getattr("end_len")?.eq(request.getattr("total_tokens")?)? {
            return Err(commit_error("publication logical range does not match allocation"))
        }
        if publication.getattr("content_page_ids")?.len()?!=allocation.getattr("writable_slots")?.len()? {
            return Err(commit_error("publication pages do not match writable page count"))
        }
        if !publication.getattr("initialized_components")?.eq(allocation.getattr("binding")?.getattr("layout")?.getattr("component_names")?)? {
            return Err(commit_error("publication does not cover every KV component"))
        }
        if !history.is_none() {
            if !history.getattr("start_idx")?.eq(publication.getattr("prefix_len")?)? {return Err(commit_error("history append start_idx must equal committed prefix length"))}
            let rows=publication.getattr("end_len")?.sub(publication.getattr("prefix_len")?)?;
            if !history.getattr("row_count")?.eq(rows)? {return Err(commit_error("history append rows must equal committed current range"))}
        }
        self.transition(Phase::Forwarded,if aborted {Phase::RollingBack} else {Phase::Committing},"commit requires canonical forward proof")?;
        Ok(aborted)
    }
    fn published(&self)->PyResult<()> {self.transition(Phase::Committing,Phase::Published,"publication completion is out of order")}
    fn committed(&self)->PyResult<()> {self.transition(Phase::Published,Phase::Committed,"commit completion is out of order")}
    /// Compose original forward, publication and lease Futures directly. No
    /// Python completion callback or second IO receipt is introduced.
    #[pyo3(signature=(*,batch,lease,state,provider,publications,gate,session,event_loop,port,owner=None,provider_owner=None,primary=None))]
    fn settle_async(&self,py:Python<'_>,batch:&crate::grant::NativeGrantBatch,lease:&Bound<'_,PyAny>,
        state:&crate::sequence_io_state::SequenceIOState,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,gate:&omni_native_runtime::bindings::keyed_gate::KeyedGate,
        session:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        owner:Option<u64>,provider_owner:Option<u64>,primary:Option<Py<pyo3::exceptions::PyBaseException>>)->PyResult<Py<PyAny>> {
        use omni_native_runtime::bindings::future::{bound_cancellable_owned_future_to_python_with_priority,OwnerCancelPriority};
        self.require(Phase::Committing,"commit settlement is out of order")?;
        let lease=crate::sequence_cleanup::Handle::capture(lease)?;
        let policy=self.clone();let batch=batch.clone();let state=state.clone();
        let provider=provider.clone();let publications=publications.clone();let gate=gate.clone();
        let primary=primary.map(|value|PyErr::from_value(value.into_bound(py).into_any()));
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            let mut failures=primary.into_iter().collect::<Vec<_>>();
            if failures.is_empty() {failures.extend(batch.wait_forward_owned(None).await);}
            // Always drain accepted publications, including a failed submission.
            let drain=async {
                let _lane=gate.lease_native(session.clone(),owner).await.map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                state.sync_native(session,&provider,&publications,provider_owner).await
            }.await;
            if let Err(error)=drain {failures.push(error);}
            if !failures.is_empty() {
                policy.quarantine();
                return Err(unknown("joint history/KV publication completion is unknown",failures.remove(0)));
            }
            policy.published()?;
            let close=async {
                policy.allocations.begin_close(&policy.id)?;
                lease.close().await?;
                policy.allocations.finish_close(&policy.id,true)?;
                policy.committed()
            }.await;
            if let Err(error)=close {
                policy.quarantine();
                return Err(unknown("commit ACKed but temporary-reference cleanup failed",error));
            }
            Ok(())
        },|(),py|Ok(py.None()),|error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    fn begin_rollback(&self)->PyResult<()> {
        let mut phase=self.phase.lock();
        if !matches!(*phase,Phase::Prepared|Phase::Forwarded) {return Err(commit_error("rollback is forbidden after publish boundary"))}
        *phase=Phase::RollingBack;Ok(())
    }
    fn rolled_back(&self)->PyResult<()> {self.transition(Phase::RollingBack,Phase::RolledBack,"rollback completion is out of order")}
    #[pyo3(signature=(*,lease,producers,grants,event_loop,port,batch=None))]
    fn rollback_async(&self,py:Python<'_>,lease:&Bound<'_,PyAny>,producers:Vec<Py<PyAny>>,
        grants:Vec<Py<crate::grant::NativeGrant>>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,batch:Option<&crate::grant::NativeGrantBatch>)->PyResult<Py<PyAny>> {
        use omni_native_runtime::bindings::future::{bound_cancellable_owned_future_to_python_with_priority,OwnerCancelPriority};
        self.require(Phase::RollingBack,"rollback completion is out of order")?;
        let captured=(|| {
            if let Some(batch)=batch {batch.check_forward_private(py)?;}
            let lease=crate::sequence_cleanup::Handle::capture(lease)?;
            let (producers,grants)=crate::forward::capture_private(py,producers,grants)?;
            Ok::<_,PyErr>((lease,producers,grants))
        })();
        let (lease,producers,grants)=match captured {Ok(value)=>value,Err(error)=>{
            self.quarantine();return Err(unknown("scratch rollback cleanup failed; allocation quarantined",error))
        }};
        let policy=self.clone();
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            let outcome=async {
                crate::forward::finish_private(producers,grants).await?;
                policy.allocations.begin_close(&policy.id)?;
                lease.close().await?;
                policy.allocations.finish_close(&policy.id,false)?;
                policy.rolled_back()
            }.await;
            outcome.map_err(|error|{policy.quarantine();unknown("scratch rollback cleanup failed; allocation quarantined",error)})
        },|(),py|Ok(py.None()),|error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    fn quarantine(&self) {
        let mut phase=self.phase.lock();let mut allocations=self.allocations.states.lock();
        if let Some(state)=allocations.get_mut(&self.id) {if matches!(state,Allocation::Active|Allocation::Releasing) {*state=Allocation::Quarantined;}}
        *phase=Phase::Quarantined;
    }
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<Allocations>()?;module.add_class::<Commit>()?;
    module.add("NativeKVAllocationError",module.py().get_type::<NativeKVAllocationError>())?;
    module.add("NativeKVCommitError",module.py().get_type::<NativeKVCommitError>())?;
    module.add("NativeKVCommitCompletionUnknown",module.py().get_type::<NativeKVCommitCompletionUnknown>())?;Ok(())
}
fn unknown(message:&str,cause:PyErr)->PyErr {
    let error=NativeKVCommitCompletionUnknown::new_err(message.to_owned());
    Python::with_gil(|py|error.set_cause(py,Some(cause)));error
}
