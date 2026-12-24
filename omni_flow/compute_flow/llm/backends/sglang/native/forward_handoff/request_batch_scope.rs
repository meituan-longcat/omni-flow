//! Stack-owned numerical execution over the original request projections.
//! No Python context variable, global request map, resource owner or executor.
//! Ledger Weak handles are locators only; nested target/draft/replay must
//! resolve the exact same cohort and original activation incarnation.
use super::*;
use std::sync::{Mutex,Weak};

#[cfg(test)]
#[path="request_batch_scope_tests.rs"]
mod tests;

/// Semantic numerical operation selected by the startup-bound native driver.
/// Auxiliary replay uses the same original borrow, but never advances the
/// target accepted cursor or creates another verify/publication ledger.
#[derive(Clone,Copy,PartialEq,Eq)]
pub(crate) enum NumericalForwardKind {Primary,Auxiliary}

pub(crate) struct NumericalForwardCoordinates {
    pub(crate) states:Vec<Arc<PreparedRequestState>>,
    pub(crate) ranges:Vec<(usize,usize)>,
    pub(crate) stream:Option<u64>,
    pub(crate) state_slots:Vec<NumericalStateSlots>,
}

pub(crate) struct NativeNumericalScope {
    pid:u32,
    thread:std::thread::ThreadId,
    cohort:Vec<Weak<PreparedRequestState>>,
    batch:Mutex<NativeForwardBatch>,
    physical_failure_types:Arc<omni_native_runtime::bindings::errors::PhysicalFailureTypes>,
}

/// Only the original synchronous numerical execution stack retains this root.
/// It must remain alive through accepted-state materialization and publication
/// agreement. A nested numerical call upgrades the ledger locator temporarily;
/// it cannot create, replace or extend a request resource lifecycle.
pub(crate) struct NativeNumericalExecution {scope:Arc<NativeNumericalScope>}

fn retain_state_unknown(state:&PreparedRequestState,failure:&Failure) {
    let mut resources=state.resources.lock();
    if resources.forward.copy_unknown.is_none() {
        resources.forward.copy_unknown=Some(CopyUnknown::Domain(Arc::new(CopyOutcome {
            result:Err(failure.clone()),physical:CopyPhysical::Unconfirmed,
        })));
    }
    drop(resources);state.close_compute_admission();state.notify_resources_changed_owned();
}

/// Covers failures before a numerical scope exists as well as nested kernels.
/// Classification happens once on the actual Python boundary; only its native
/// uncertainty and diagnostic enter the original request/copy ledger.
pub(super) fn record_state_uncertainty(types:&omni_native_runtime::bindings::errors::PhysicalFailureTypes,
    states:&[Arc<PreparedRequestState>],primary:&PyErr,diagnostic:&str)->PyResult<bool> {
    let classified=omni_native_runtime::bindings::python::with_python(|py|types.unconfirmed(py,primary));
    if !matches!(&classified,Ok(false)) {
        let failure=Failure::from(DataFlowError::Quarantined(format!(
            "numerical physical completion unconfirmed: {diagnostic}")));
        for state in states {retain_state_unknown(state,&failure);}
    }
    classified
}

/// Stack-local return dependency. A Rust unwind must not strand auxiliary
/// kernels on another stream while returning the original projection borrow.
/// This carries no new resource authority and does not survive this call.
struct NumericalFrame {
    scope:Arc<NativeNumericalScope>,indices:Vec<usize>,stream:Option<u64>,returned:bool,
}
impl NumericalFrame {
    fn finish(&mut self)->Result<(),Failure> {
        self.returned=true;
        let result=self.scope.return_forward_streams_owned(&self.indices,self.stream);
        if let Err(error)=&result {self.scope.retain_return_unknown(error);}
        result
    }
}
impl Drop for NumericalFrame {
    fn drop(&mut self) {
        if self.returned || self.scope.pid!=std::process::id() {return;}
        self.scope.seal_cohort();
        // Pure native best-effort enqueue. Any failure is retained on the
        // original ledgers as Unknown; it can never be mistaken for a fence.
        let _=self.finish();
    }
}

impl NativeNumericalExecution {
    pub(crate) fn enter(batch:NativeForwardBatch,physical_failure_types:Arc<omni_native_runtime::bindings::errors::PhysicalFailureTypes>)->PyResult<Self> {
        batch.check_host()?;
        // Complete identity validation before installing any locator.
        for row in &batch.rows {validate_row(row).map_err(crate::client::error)?;}
        let cohort=batch.rows.iter().map(|row|Arc::downgrade(&row.state)).collect::<Vec<_>>();
        let scope=Arc::new(NativeNumericalScope{pid:batch.pid,thread:batch.thread,
            cohort,batch:Mutex::new(batch),physical_failure_types});
        let execution=Self{scope};
        let locator=Arc::downgrade(&execution.scope);
        // Each row is already exclusively borrowed from its original state.
        // A failure drops this stack root and removes only our exact locators.
        for state in &execution.scope.cohort {
            let state=state.upgrade().ok_or_else(authority_changed)?;
            let mut resources=state.resources.lock();
            if resources.forward.numerical_scope.as_ref().and_then(Weak::upgrade).is_some() {
                return Err(PyRuntimeError::new_err("request already has an active numerical scope"));
            }
            resources.forward.numerical_scope=Some(locator.clone());
        }
        Ok(execution)
    }

    pub(crate) fn scope(&self)->&Arc<NativeNumericalScope> {&self.scope}

    /// Numerical sampler calls share the existing forward frame and original
    /// projection. A changed actual stream returns a dependency to the owner's
    /// stream before either capture or terminal can consume its outputs.
    pub(crate) fn run_sample<T>(&self,stream:Option<u64>,kernel:impl FnOnce()->PyResult<T>,
        after_stream:impl FnOnce()->PyResult<Option<u64>>)->PyResult<T> {
        let indices=self.scope.with_batch(|batch| {
            if batch.phase!=Phase::Accepted || batch.verify_proposal {return Err(authority_changed());}
            for row in &batch.rows {
                if row.context.host!=stream.is_none() || stream.unwrap_or(0)!=row.context.stream {return Err(authority_changed());}
            }
            Ok((0..batch.rows.len()).collect::<Vec<_>>())
        })?;
        let mut frame=NumericalFrame{scope:self.scope.clone(),indices:indices.clone(),stream,returned:false};
        let output=kernel();
        let mut cleanup=Vec::new();
        match after_stream() {
            Ok(actual) if actual!=stream=>if let Err(error)=self.scope.return_forward_streams_owned(&indices,actual) {
                self.scope.retain_return_unknown(&error);cleanup.push(error.into_python());
            },
            Ok(_)=>{},
            Err(error)=>{
                let failure=Failure::from(DataFlowError::Quarantined("sampler actual return stream unavailable".into()));
                self.scope.retain_return_unknown(&failure);
                cleanup.push(error);cleanup.push(failure.into_python());
            },
        }
        if let Err(error)=frame.finish() {cleanup.push(error.into_python());}
        match output {
            Ok(value) if cleanup.is_empty()=>Ok(value),
            output=>{
                if let Err(primary)=output {cleanup.insert(0,primary);}
                Err(self.scope.record_failure(crate::sequence_cleanup::grouped("numerical sample and stream return failed",cleanup).unwrap_err()))
            },
        }
    }

    /// The native generation continuation calls this around ONE numerical
    /// model invocation, not around the Python scheduler/generation wrapper.
    /// `kernel` is a Rust call-site closure invoking the explicitly bound
    /// numerical implementation. No Python resource callback is accepted.
    /// The scope mutex is released before the numerical call; its original
    /// projections remain borrowed on this execution stack throughout.
    pub(crate) fn run_forward<T>(&self,py:Python<'_>,kind:NumericalForwardKind,
        coordinates:NumericalForwardCoordinates,layout:Option<&NativeNumericalLayout>,restore:bool,
        initialize:impl FnOnce()->PyResult<()>,
        kernel:impl FnOnce()->PyResult<T>,after_stream:impl FnOnce()->PyResult<Option<u64>>)->PyResult<T>
    {
        let indices=self.scope.preflight_forward(kind,&coordinates).map_err(|error|self.scope.record_failure(error))?;
        let setup=self.scope.with_batch(|batch| {
            // Every row's identities/range/stream were checked above before
            // the first dependency enqueue or restore operation.
            if let Some(layout)=layout {
                for (offset,index) in indices.iter().enumerate() {
                    if !batch.rows[*index].failed {layout.preflight_row(batch,*index,coordinates.ranges[offset].0,&coordinates.state_slots[offset])?;}
                }
            }
            for index in &indices {
                let row=&batch.rows[*index];
                if let Some(actual)=coordinates.stream {
                    if actual!=row.context.stream {
                        batch.enqueue_stream_dependency(&row.state,row.context.stream,actual)?;
                    }
                }
            }
            Ok(())
        });
        if let Err(error)=setup {return Err(self.scope.record_failure(error));}
        let mut frame=NumericalFrame{scope:self.scope.clone(),indices,stream:coordinates.stream,returned:false};
        // Only numerical tensor/model work may occur here. In particular no
        // bridge poll, TP resource agreement, publication callback or request
        // cleanup is hidden inside this callable.
        let result=(|| {
            // Clear/COW is numerical state initialization. It must run on the
            // actual compute host after dependency enqueue, before restoration
            // of the original request checkpoint. Never hide it in `kernel`,
            // where it would overwrite the restored state. Release our native
            // mutex before either numerical callback to permit nested compute.
            initialize()?;
            if kind==NumericalForwardKind::Primary && restore {
                if let Some(layout)=layout {
                    self.scope.with_batch(|batch|batch.restore_layout(py,layout,&coordinates.state_slots))?;
                }
            }
            kernel()
        })().map_err(|error|self.scope.record_failure(error));
        let mut actual_error=None;
        match after_stream() {
            Ok(actual) if actual!=coordinates.stream=>if let Err(failure)=self.scope.return_forward_streams_owned(&frame.indices,actual) {
                self.scope.retain_return_unknown(&failure);actual_error=Some(failure);
            },
            Ok(_)=>{},Err(error)=> {
                let failure=Failure::from(DataFlowError::Quarantined(format!("forward actual return stream unavailable: {error}")));
                self.scope.retain_return_unknown(&failure);actual_error=Some(failure);
            },
        }
        let return_streams=frame.finish().and_then(|()|match actual_error {Some(error)=>Err(error),None=>Ok(())}).map_err(|failure| {
            let error=omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err("numerical stream return is unconfirmed");
            error.set_cause(py,Some(failure.into_python()));error
        });
        match (result,return_streams) {
            (Err(primary),Err(cleanup))=>{
                self.scope.seal_cohort();
                // This is the explicit numerical error projection boundary.
                // Neither Python exception enters an owned native receipt.
                let cause=crate::sequence_cleanup::grouped("numerical compute and stream return failed",vec![primary,cleanup]).unwrap_err();
                let error=omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err("numerical stream return is unconfirmed");
                error.set_cause(py,Some(cause));
                Err(error)
            },
            (Err(primary),Ok(()))=>Err(primary),
            (Ok(_),Err(cleanup))=>{self.scope.seal_cohort();Err(cleanup)},
            (Ok(output),Ok(()))=>{
                if kind==NumericalForwardKind::Primary {
                    if let Err(error)=self.scope.with_batch(|batch|batch.accept(vec![true;batch.rows.len()])) {
                        return Err(self.scope.record_failure(error));
                    }
                }
                Ok(output)
            },
        }
    }
}

impl Drop for NativeNumericalExecution {
    fn drop(&mut self) {
        // Native execution is synchronous; no inherited lock may be touched
        // by a fork child. The parent's original owner remains responsible.
        if self.scope.pid!=std::process::id() {
            // Keep the inherited Arc allocation alive rather than running
            // original-owner destructors/locks in the fork child.
            std::mem::forget(self.scope.clone());
            return;
        }
    }
}

impl Drop for NativeNumericalScope {
    fn drop(&mut self) {
        if self.pid!=std::process::id() {return;}
        // The execution root can disappear before a nested numerical frame.
        // Only this final strong-reference transition proves scope last-use.
        // Weak pointer comparison removes our locator without manufacturing
        // another Arc or replacing a newer execution's identity.
        let identity=self as *const Self;
        for state in &self.cohort {
            let Some(state)=state.upgrade() else {continue;};
            let removed={
                let mut resources=state.resources.lock();
                if resources.forward.numerical_scope.as_ref().is_some_and(|current|current.as_ptr()==identity) {
                    resources.forward.numerical_scope.take()
                }else{None}
            };
            if removed.is_some() {
                // Publication may already have returned every projection row.
                // That earlier wake can observe a live scope and yield Busy.
                // Notify the same original owner at actual final last-use.
                state.notify_resources_changed_owned();
            }
            drop(removed);
        }
        // Fields drop after this body. NativeForwardBatch/RequestRow transfers
        // still-used projections to accepted CopyReceipts or returns them to
        // the original terminal owner with its normal notification/fence.
    }
}

impl NativeNumericalScope {
    /// Covers graph replay and nested numerical stages that bypass eager
    /// ModelRunner.forward. No admission/cursor/publication is delegated to
    /// the SG stage; this is only its actual numerical stream last-use.
    pub(super) fn run_stage<T>(self:&Arc<Self>,stream:Option<u64>,kernel:impl FnOnce()->PyResult<T>,
        after_stream:impl FnOnce()->PyResult<Option<u64>>)->PyResult<T> {
        let indices=self.with_batch(|batch| {
            for row in &batch.rows {if row.context.host!=stream.is_none() || row.context.stream!=stream.unwrap_or(0) {return Err(authority_changed());}}
            Ok((0..batch.rows.len()).collect::<Vec<_>>())
        })?;
        let mut frame=NumericalFrame{scope:self.clone(),indices:indices.clone(),stream,returned:false};
        let result=kernel();let mut errors=Vec::new();
        match after_stream() {
            Ok(actual) if actual!=stream=>if let Err(error)=self.return_forward_streams_owned(&indices,actual) {
                self.retain_return_unknown(&error);errors.push(error.into_python());
            },
            Ok(_)=>{},Err(error)=> {
                let uncertain=Failure::from(DataFlowError::Quarantined("bundle actual return stream unavailable".into()));
                self.retain_return_unknown(&uncertain);errors.push(error);errors.push(uncertain.into_python());
            },
        }
        if let Err(error)=frame.finish() {errors.push(error.into_python());}
        match result {
            Ok(value) if errors.is_empty()=>Ok(value),
            result=> {if let Err(primary)=result {errors.insert(0,primary);}
                Err(self.record_failure(crate::sequence_cleanup::grouped("numerical bundle and stream return failed",errors).unwrap_err()))}
        }
    }

    fn check_host(&self)->PyResult<()> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("numerical scope inherited across fork"));}
        if self.thread!=std::thread::current().id() {return Err(PyRuntimeError::new_err("numerical scope belongs to another compute thread"));}
        Ok(())
    }

    pub(super) fn record_failure(&self, primary:PyErr)->PyErr {
        // This is the numerical ABI boundary: capture text once, never retain
        // a Python exception in a native request receipt or its IO future.
        let diagnostic=primary.to_string();
        // Preserve typed physical uncertainty before reducing the diagnostic
        // to native text. The actual exception graph remains intact on the
        // synchronous numerical stack; no Python object enters the IO receipt.
        let classified=self.record_physical_uncertainty(&primary,&diagnostic);
        let mut failures=vec![primary];
        if let Err(error)=classified {failures.push(error);}
        for state in &self.cohort {
            let Some(state)=state.upgrade() else {continue;};
            if let Err(error)=state.record_numerical_failure(&diagnostic) {
                let failure=Failure::from(error);
                self.retain_return_unknown(&failure);
                failures.push(failure.into_python());
            }
        }
        self.seal_cohort();
        crate::sequence_cleanup::grouped("numerical failure recording",failures).unwrap_err()
    }

    fn record_physical_uncertainty(&self,primary:&PyErr,diagnostic:&str)->PyResult<()> {
        let states=self.cohort.iter().filter_map(Weak::upgrade).collect::<Vec<_>>();
        record_state_uncertainty(&self.physical_failure_types,&states,primary,diagnostic).map(|_|())
    }

    fn seal_cohort(&self) {
        // Admission sealing is the original owner's local operation; the
        // original terminal continues to own all real stream/IO fences.
        for state in &self.cohort {if let Some(state)=state.upgrade() {state.close_compute_admission();}}
    }

    fn retain_return_unknown(&self,failure:&Failure) {
        for state in &self.cohort {
            let Some(state)=state.upgrade() else {continue;};
            retain_state_unknown(&state,failure);
        }
    }

    /// A model input hook is a fixed numerical ABI over already allocated
    /// buffers. Install its original receipt first, release the scope lock for
    /// the callable, then join the actual stream frontier before row isolation.
    /// No callback is replayed, and no error name establishes completion.
    pub(super) fn run_input_hook<T>(&self,py:Python<'_>,index:usize,
        operation:impl FnOnce(&Arc<CopyReceipt>)->PyResult<T>,
        after_stream:impl FnOnce()->PyResult<Option<u64>>,
        stream_owner:Option<&Py<PyAny>>)->PyResult<Option<T>> {
        let admitted=self.with_batch(|batch| {
            let row=batch.rows.get(index).ok_or_else(authority_changed)?;
            if row.failed {return Ok(None);}
            validate_row(row).map_err(crate::client::error)?;
            let mut admitted=batch.preinstall_projection_batch(vec![index])?;
            admitted.numerical_submission_started();
            Ok(Some(admitted))
        })?;
        let Some(admitted)=admitted else{return Ok(None);};
        let receipt=admitted.rows[0].2.clone();
        let value=operation(&receipt);
        let actual=after_stream();
        // Cancellation may have closed compute admission while the fixed
        // numerical call was running. This exact preinstalled operation still
        // has to return its work/fence; it cannot request new compute access.
        self.check_host()?;
        let mut batch=self.batch.try_lock().map_err(|_|PyRuntimeError::new_err("input hook physical return reentered native state"))?;
        batch.check_host()?;
        if batch.rows.len()!=self.cohort.len() {return Err(authority_changed());}
        for row in &batch.rows {validate_row_identity(row,true).map_err(crate::client::error)?;}
        {
            let row=batch.rows.get(index).ok_or_else(authority_changed)?;
            let mut return_failures=Vec::new();
            let mut switched_stream = false;
            match actual {
                Ok(actual) if row.context.host!=actual.is_none()=>return_failures.push(Failure::from(
                    DataFlowError::Quarantined("input hook actual device/stream kind changed".into()))),
                Ok(Some(actual)) if actual!=row.context.stream=>{
                    switched_stream = true;
                    if let Err(failure)=batch.enqueue_stream_dependency_owned(&row.state,actual,row.context.stream) {
                        return_failures.push(failure);
                    }
                },
                Ok(_)=>{},
                Err(error)=>return_failures.push(Failure::from(DataFlowError::Quarantined(
                    format!("input hook actual stream return unavailable: {error}")))),
            }
            let same_stream_ok = value.is_ok()
                && return_failures.is_empty()
                && !switched_stream
                && (row.context.host || stream_owner.is_some());
            if same_stream_ok {
                batch.release_unblocked_numerical_admission(py, admitted, stream_owner)?;
                return Ok(value.ok());
            }
            let (value,failures)=batch.finish_numerical_operation(py,index,admitted,value,return_failures)?;
            // This list contains confirmed results only. Unknown observation,
            // return dependency or fence failure returned above and retains
            // the original receipt/projection instead of reaching this point.
            batch.mark_settled_input_rows(failures)?;
            Ok(value.ok())
        }
    }

    fn preflight_forward(&self,kind:NumericalForwardKind,input:&NumericalForwardCoordinates)->PyResult<Vec<usize>> {
        self.with_batch(|batch| {
            if input.states.is_empty() || input.states.len()!=input.ranges.len()
                || input.states.len()!=input.state_slots.len()
                || (kind==NumericalForwardKind::Primary && (batch.phase!=Phase::Bound || input.states.len()!=batch.rows.len())) {
                return Err(PyValueError::new_err("numerical forward coordinates do not cover the active native batch"));
            }
            let mut seen=HashSet::new();let mut indices=Vec::with_capacity(input.states.len());
            for (state,(begin,count)) in input.states.iter().zip(&input.ranges) {
                let index=batch.rows.iter().position(|row|Arc::ptr_eq(&row.state,state)).ok_or_else(authority_changed)?;
                if !seen.insert(index) {return Err(PyValueError::new_err("numerical forward repeats an original request"));}
                let row=&batch.rows[index];
                if row.context.host!=input.stream.is_none() {return Err(authority_changed());}
                let end=checked_end(*begin,*count)?;
                if kind==NumericalForwardKind::Primary {
                    // Preserve the scheduler's original request order. Restore
                    // and accepted cursor plans use this same exact ordering.
                    if index!=indices.len() || *begin!=row.begin || *count!=row.count
                        || input.stream.unwrap_or(0)!=row.context.stream {return Err(authority_changed());}
                }else {
                    // A nested draft/replay cannot invent a wider resource
                    // extent. It is numerical use of the already bound range.
                    // Shifted draft inputs may include admitted lookahead,
                    // but a page-aligned bound must come from the ORIGINAL
                    // typed writer span, never an arbitrary end+1 rule.
                    let bound_end=checked_end(row.begin,row.count)?;
                    let covered=row.workers.iter().any(|worker| {
                        let Some(group)=&row.state.plan.writers[worker.plan_index].resource_group else{return false;};
                        if !matches!(group.kind,omni_flow_data_flow_v2::service::models::ResourceGroupKind::TokenPages) {return false;}
                        worker.first.checked_mul(worker.page_size).zip(worker.first.checked_add(worker.rows)
                            .and_then(|stop|stop.checked_mul(worker.page_size)))
                            .is_some_and(|(first,stop)|*begin>=first && end<=stop)
                    });
                    if *begin<row.begin || (end>bound_end && !covered) {return Err(authority_changed());}
                }
                indices.push(index);
            }
            Ok(indices)
        })
    }

    fn return_forward_streams_owned(&self,indices:&[usize],stream:Option<u64>)->Result<(),Failure> {
        if self.pid!=std::process::id() || self.thread!=std::thread::current().id() {
            return Err(Failure::from(DataFlowError::Quarantined("numerical stream return is on another process/thread".into())));
        }
        // Unlike ordinary admission, an error/cancel may already have sealed
        // the cohort. It must not prevent returning the ACTUAL auxiliary work
        // to the original stream before original-owner terminal fencing.
        let batch=self.batch.try_lock().map_err(|_|Failure::from(DataFlowError::Quarantined("numerical stream return reentered native state".into())))?;
        let mut errors=Vec::new();
        for index in indices {
            let Some(row)=batch.rows.get(*index) else {errors.push(Failure::from(DataFlowError::Stale("numerical return row disappeared".into())));continue;};
            if let Err(error)=validate_row_identity(row,true) {errors.push(Failure::from(error));continue;}
            if let Some(actual)=stream {
                if actual!=row.context.stream {
                    if let Err(error)=batch.enqueue_stream_dependency_owned(&row.state,actual,row.context.stream) {
                        // Even a return-event preflight failure leaves actual
                        // auxiliary kernels outside the owner stream's fence.
                        // Preserve that uncertainty independently of whether
                        // this particular event was accepted by the driver.
                        let mut resources=row.state.resources.lock();
                        if resources.forward.copy_unknown.is_none() {
                            resources.forward.copy_unknown=Some(CopyUnknown::Domain(Arc::new(CopyOutcome {
                                result:Err(error.clone()),physical:CopyPhysical::Unconfirmed,
                            })));
                        }
                        drop(resources);row.state.notify_resources_changed_owned();
                        errors.push(error);
                    }
                }
            }
        }
        Failure::combine("numerical stream return failed",errors,false)
    }

    /// Resolve a nested numerical request subset from the same original Entry
    /// cohort. Merely retaining a state/expired locator grants no access.
    pub(crate) fn resolve(states:&[Arc<PreparedRequestState>])->PyResult<Arc<Self>> {
        let first=states.first().ok_or_else(||PyValueError::new_err("numerical scope requires an actual request"))?;
        let locator=first.resources.lock().forward.numerical_scope.clone()
            .ok_or_else(||PyRuntimeError::new_err("request has no numerical execution scope"))?;
        let scope=locator.upgrade().ok_or_else(||PyRuntimeError::new_err("numerical execution scope expired"))?;
        scope.check_host()?;
        let mut seen=HashSet::new();
        for state in states {
            if !seen.insert(Arc::as_ptr(state) as usize)
                || !scope.cohort.iter().any(|member|member.ptr_eq(&Arc::downgrade(state))) {
                return Err(PyValueError::new_err("numerical requests belong to another execution cohort"));
            }
            let current=state.resources.lock().forward.numerical_scope.clone();
            if current.as_ref().is_none_or(|current|!Weak::ptr_eq(current,&locator)) {
                return Err(PyRuntimeError::new_err("numerical execution scope identity changed"));
            }
        }
        scope.with_batch(|_|Ok(()))?;
        Ok(scope)
    }

    /// The lock protects local native state only. Callers must finish this
    /// operation before invoking any numerical Python callable. try_lock makes
    /// accidental reentry an explicit error rather than a recursive deadlock.
    pub(crate) fn with_batch<T>(&self,operation:impl FnOnce(&mut NativeForwardBatch)->PyResult<T>)->PyResult<T> {
        self.check_host()?;
        let mut batch=self.batch.try_lock().map_err(|_|PyRuntimeError::new_err("numerical scope native operation reentered or poisoned"))?;
        batch.check_host()?;
        if matches!(batch.phase,Phase::Done|Phase::Failed) || batch.rows.len()!=self.cohort.len() {
            return Err(PyRuntimeError::new_err("numerical scope no longer holds its original execution borrow"));
        }
        for row in &batch.rows {validate_row(row).map_err(crate::client::error)?;}
        operation(&mut batch)
    }

    /// Completion agreement must keep the original ordered cohort even after
    /// a local numerical/copy failure sealed admission. This grants no compute,
    /// copy or bind permission and never substitutes a different request.
    pub(crate) fn completion_states(&self)->PyResult<Vec<Arc<PreparedRequestState>>> {
        self.check_host()?;
        let batch=self.batch.try_lock().map_err(|_|PyRuntimeError::new_err("numerical completion reentered native state"))?;
        batch.check_host()?;
        if batch.rows.len()!=self.cohort.len() {return Err(authority_changed());}
        let mut states=Vec::with_capacity(batch.rows.len());
        for (row,original) in batch.rows.iter().zip(&self.cohort) {
            let original=original.upgrade().ok_or_else(authority_changed)?;
            if !Arc::ptr_eq(&row.state,&original) {return Err(authority_changed());}
            states.push(original);
        }
        Ok(states)
    }
}

/// Fixed numerical-boundary cleanup command for the original dispatcher. This
/// is not a lifecycle callback: the same original owner has already closed
/// compute admission. A held overlap/stop restores its already captured exact
/// terminal state via the existing owned-copy receipt before clearing Torch
/// containers. The original terminal then records/awaits the real IO fences;
/// no new compute permission, resource lookup map or release is introduced.
pub(crate) fn clear_terminal_numerical_projection(py:Python<'_>,state:&Arc<PreparedRequestState>)->NativeResult<()> {
    // An execution can outlive forward while SGLang defers sampling. Closing
    // admission does not prove those numerical readers have reached last-use.
    // Never clear the live scope's projection from a cancellation callback.
    {
        let resources = state.resources.lock();
        if resources.forward.numerical_scope.as_ref().and_then(Weak::upgrade).is_some()
            || resources.forward.has_pending_overlap_samples()
        {
            return Err(DataFlowError::Busy("numerical consumers have not reached last-use".into()));
        }
    }
    let progress=state.progress().map_err(|error|DataFlowError::Quarantined(error.to_string()))?;
    let _host=progress.checked_compute_host().map_err(|error|DataFlowError::Quarantined(error.to_string()))?;
    // Preserve Busy: the original copy receipt may still own the projection.
    // A caller must await that owner; Busy is neither a failed fence nor ACK.
    let borrowed=state.borrow_terminal_numeric_owned()?;
    let borrowed=checkpoint::capture_terminal_if_needed(py,state,borrowed).map_err(|error|
        DataFlowError::Quarantined(format!("terminal checkpoint capture failed: {error}")))?;
    let mut borrowed=checkpoint::restore_terminal(py,state,borrowed).map_err(|error|
        DataFlowError::Quarantined(format!("terminal numerical restore failed: {error}")))?;
    borrowed.clear_terminal_numeric(py).map_err(|error|
        DataFlowError::Quarantined(format!("terminal numerical projection clear failed: {error}")))?;
    // Release actual layout references only after the selected copy's exact
    // receipt and numerical clear succeeded. Cancellation skips restoration,
    // never this paired clear. Destructors run outside resources/projection
    // locks and before returning the original borrow/Registry notification.
    let (numerical,ring)=state.resources.lock().forward.clear_terminal_layout();
    drop(ring);
    drop(numerical);
    Ok(())
}

fn validate_row(row:&RequestRow)->NativeResult<()> {
    // Settled row-local failure closes future admission but not the original
    // borrow/activation or real stream drain. Preserve every identity check.
    validate_row_identity(row,row.failed)
}
fn validate_row_identity(row:&RequestRow,terminal:bool)->NativeResult<()> {
    if (!terminal && row.state.compute_admission_closed()) || !row.state.preparation_succeeded() || row._borrowed.is_none() {
        return Err(DataFlowError::Busy("numerical request admission is closed or projection absent".into()));
    }
    let resources=row.state.resources.lock();
    if resources.workers.len()!=row.workers.len() || resources.activations.len()!=row.activations.len() {
        return Err(DataFlowError::Stale("numerical resource cohort changed".into()));
    }
    for worker in &row.workers {
        let current=resources.workers.iter().find(|current|current.plan_index==worker.plan_index)
            .ok_or_else(||DataFlowError::Stale("numerical writer declaration changed".into()))?;
        if !Arc::ptr_eq(&worker.guard.inner,&current.guard.inner) {
            return Err(DataFlowError::Stale("numerical writer owner changed".into()));
        }
        let activation=worker.activation.as_ref().map(|activation|activation.activation.clone());
        let current_activation=current.activation.as_ref().map(|activation|activation.activation.clone());
        let original=worker.guard.inner.state.lock();
        if original.closed || !super::super::same_activation(&activation,&current_activation)
            || !original.request_mount.as_ref().is_some_and(|mount|mount.matches(&row.state,&activation))
            || activation.as_ref().is_some_and(|activation|activation.completed.load(std::sync::atomic::Ordering::Acquire)
                || !original.activation.as_ref().is_some_and(|current|Arc::ptr_eq(current,activation))) {
            return Err(DataFlowError::Stale("numerical writer request/activation incarnation changed".into()));
        }
    }
    for (original,current) in row.activations.iter().zip(&resources.activations) {
        if !original.same_forward_owner(&current.batch)
            || !original.request_state().as_ref().is_some_and(|state|Arc::ptr_eq(state,&row.state)) {
            return Err(DataFlowError::Stale("numerical activation owner changed".into()));
        }
    }
    Ok(())
}
