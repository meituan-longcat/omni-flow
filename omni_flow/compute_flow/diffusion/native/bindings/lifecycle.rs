//! Python DTO projection for the shared native lifecycle state machine.
use omni_flow_diffusion_v2::lifecycle::{Failure, Lifecycle};
use parking_lot::Mutex;
use pyo3::{
    class::gc::{PyTraverseError, PyVisit},
    prelude::*,
};
use std::sync::Arc;
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeLifecycleError,
    pyo3::exceptions::PyRuntimeError
);
fn invalid(error: String) -> PyErr {
    NativeLifecycleError::new_err(error)
}
#[pyclass(name = "NativeRequestLifecycle", frozen)]
pub struct Owner {
    state: Mutex<Lifecycle<Arc<Py<PyAny>>>>,
    abort: crate::abort_state::Abort,
    resources: Arc<Mutex<Ledger<Arc<Py<PyAny>>>>>,
    resource_projection: Py<Resources>,
}
impl Owner {
    pub(crate) fn record_compute_failure(&self, py: Python<'_>, error: &PyErr, now: u64) -> PyResult<()> {
        let unknown = crate::endpoint_completion::numerical_error_unconfirmed(py, Some(error))?;
        let message = format!("{}: {}", error.get_type(py).name()?, error.value(py).str()?);
        let mut state = self.state.lock();
        state.require_observed(now).map_err(invalid)?;
        if state.terminal() { return Ok(()); }
        let previous = state.error.take();
        let result = state.fail_with(Failure::Native {
            code: if unknown { "completion_unknown" } else { "handler_error" }.into(),
            message,
            details: serde_json::json!({}),
        }, now).map_err(invalid);
        if unknown { self.resources.lock().quarantine_active(); }
        drop(state);
        drop(previous);
        result
    }
    pub(crate) fn admission_stopped(&self)->bool {
        let state=self.state.lock();
        state.terminal() || matches!(state.phase.as_str(),"aborting"|"failing"|"quarantined"|"cleaning")
    }
}
#[pymethods]
impl Owner {
    #[new]
    fn new(py: Python<'_>, abort: &crate::abort_state::Abort, resources: Py<Resources>) -> Self {
        let state = resources.borrow(py).state.clone();
        Self {
            state: Mutex::new(Lifecycle::default()),
            abort: abort.clone(),
            resources: state,
            resource_projection: resources,
        }
    }
    #[getter]
    pub(crate) fn phase(&self) -> String {
        self.state.lock().phase.clone()
    }
    #[getter]
    fn revision(&self) -> u64 {
        self.state.lock().revision
    }
    #[getter]
    fn committed_generation(&self) -> u64 {
        self.state.lock().committed_generation
    }
    #[getter]
    fn sequence(&self) -> u64 {
        self.state.lock().sequence
    }
    #[getter]
    fn observed(&self) -> u64 {
        self.state.lock().observed
    }
    #[getter]
    pub(crate) fn terminal(&self) -> bool {
        self.state.lock().terminal()
    }
    #[getter]
    fn cleanup_ready(&self) -> bool {
        let state = self.state.lock();
        let abort = self.abort.state.lock();
        state.cleanup_ready(abort.request.is_some(), abort.can_cleanup())
    }
    #[getter]
    fn commit(&self) -> Option<(u64, String, String, Option<String>)> {
        self.state.lock().commit.as_ref().map(|c| {
            (
                c.generation,
                c.intent.clone(),
                c.token.clone(),
                c.resolution.clone(),
            )
        })
    }
    #[getter]
    fn error(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<(Option<Py<PyAny>>, Option<(String, String, Py<PyAny>)>)>> {
        let error = self.state.lock().error.clone();
        Ok(match error {
            None => None,
            Some(Failure::Business(value)) => Some((Some(value.clone_ref(py)), None)),
            Some(Failure::Native {
                code,
                message,
                details,
            }) => Some((
                None,
                Some((code, message, crate::value::project(py, &details)?.unbind())),
            )),
        })
    }
    #[getter]
    fn events(&self, py: Python<'_>) -> PyResult<Vec<(u64, String, String, u64, Py<PyAny>)>> {
        let events = self.state.lock().events.clone();
        events
            .into_iter()
            .map(|e| {
                Ok((
                    e.sequence,
                    e.kind,
                    e.phase,
                    e.observed,
                    crate::value::project(py, &e.details)?.unbind(),
                ))
            })
            .collect()
    }
    fn require_observed(&self, now: u64) -> PyResult<()> {
        self.state.lock().require_observed(now).map_err(invalid)
    }
    fn require_terminal(&self) -> PyResult<()> {
        if !self.state.lock().terminal() {
            return Err(invalid("request release requires confirmed terminal physical drain".into()));
        }
        Ok(())
    }
    fn require_successful_terminal(&self,py:Python<'_>)->PyResult<()> {
        let (phase,failure)={let state=self.state.lock();
            if !state.terminal() {
                return Err(invalid("stream ended without confirmed terminal physical drain".into()));
            }
            (state.phase.clone(),state.error.clone())};
        if phase=="finished" {return Ok(())}
        let detail=match failure {
            Some(Failure::Business(value))=>format!("{}: {}",
                value.getattr(py,"code")?.getattr(py,"value")?.extract::<String>(py)?,
                value.getattr(py,"message")?.extract::<String>(py)?),
            Some(Failure::Native {code,message,..})=>format!("{code}: {message}"),
            None=>format!("request was {phase}"),
        };
        Err(invalid(format!("request {phase}: {detail}")))
    }
    fn finish_quantum(&self, cursor:&crate::program_cursor::Owner,
        execution_failed:bool, now:u64)->PyResult<bool> {
        let (status,error)=cursor.outcome()?;
        let (result,previous)={
            let mut state=self.state.lock();
            let mut abort=self.abort.state.lock();
            // Keep business exception finalizers outside the lifecycle lock.
            let previous=state.error.clone();
            let result=state.finish_quantum(&mut abort,&status,error.as_deref(),execution_failed,now).map_err(invalid);
            (result,previous)
        };
        drop(previous);
        result
    }
    fn begin_quantum(&self, execution:&crate::execution_state::Owner,
        cursor:&crate::program_cursor::Owner,
        now:u64, resource_id:String, metadata:Py<PyAny>)->PyResult<(String,Option<String>)> {
        let section=format!("quantum:{}",cursor.invocation_count());
        let record=Record {id:resource_id,kind:"admission_lease".into(),
            status:"active".into(),metadata:Arc::new(metadata),retained:None};
        let (result,aborted)={
            let mut state=self.state.lock();
            let mut abort=self.abort.state.lock();
            let mut ledger=self.resources.lock();
            let result=state.begin_quantum(&mut abort,&mut ledger,&record,now).and_then(|action| {
                // Cancellation cannot observe RUNNING without its original
                // numerical unsafe section already being retained.
                let section=if action=="execute" {abort.enter(section.clone())?;Some(section)}else{None};
                Ok((action.to_owned(),section))
            }).map_err(invalid);
            (result,abort.request.is_some())
        };
        drop(record);
        if aborted {execution.request_abort();}
        result
    }
    fn emit(&self, kind: &str, now: u64, details: &Bound<'_, PyAny>) -> PyResult<(u64, String)> {
        let details = crate::value::capture(details)?;
        let mut state = self.state.lock();
        let sequence = state.sequence;
        state.emit(kind, now, details).map_err(invalid)?;
        Ok((sequence, state.phase.clone()))
    }
    #[pyo3(signature=(target,now,expected=None))]
    pub(crate) fn advance(&self, target: &str, now: u64, expected: Option<u64>) -> PyResult<u64> {
        self.state
            .lock()
            .advance(target, now, expected)
            .map_err(invalid)
    }
    pub(crate) fn prepare(&self, now:u64, resource_id:String, metadata:Py<PyAny>) -> PyResult<()> {
        let record=Record {id:resource_id, kind:"admission_lease".into(),
            status:"active".into(), metadata:Arc::new(metadata), retained:None};
        let result={
            let mut state=self.state.lock();
            let mut resources=self.resources.lock();
            state.prepare(now,&mut resources,&record).map_err(invalid)
        };
        // The DTO may own reentrant Python finalizers; release outside locks.
        drop(record);
        result
    }
    fn record_abort(&self, reason: &str, detail: &str, now: u64) -> PyResult<()> {
        self.state
            .lock()
            .record_abort(reason, detail, now)
            .map_err(invalid)
    }
    fn check_deadline(&self, now: u64) -> PyResult<bool> {
        let mut state = self.state.lock();
        state.require_observed(now).map_err(invalid)?;
        if state.terminal() {
            return Ok(false);
        }
        let mut abort = self.abort.state.lock();
        if !abort.check_deadline(now) {
            return Ok(false);
        }
        let request = abort.request.as_ref().expect("deadline accepted");
        state
            .record_abort(&request.reason, &request.detail, now)
            .map_err(invalid)?;
        Ok(true)
    }
    fn request_abort(&self, reason: String, now: u64, detail: String) -> PyResult<bool> {
        let mut state = self.state.lock();
        state.require_observed(now).map_err(invalid)?;
        if state.terminal() {
            return Ok(false);
        }
        let mut abort = self.abort.state.lock();
        if !abort.request(omni_native_runtime::abort::Request {
            reason: reason.clone(),
            observed: now,
            detail: detail.clone(),
        }) {
            return Ok(false);
        }
        state.record_abort(&reason, &detail, now).map_err(invalid)?;
        Ok(true)
    }
    fn fail(&self, error: Py<PyAny>, now: u64) -> PyResult<()> {
        let value = Arc::new(error);
        // Keep a reference until the guard is gone, including rejected calls.
        let mut state = self.state.lock();
        state.require_observed(now).map_err(invalid)?;
        if state.terminal() {
            return Err(invalid("terminal lifecycle cannot fail again".into()));
        }
        let previous = state.error.take();
        let result = state.fail(value.clone(), now).map_err(invalid);
        drop(state);
        drop(previous);
        result
    }
    fn begin_commit(
        &self,
        generation: u64,
        intent: String,
        token: String,
        now: u64,
        expected: u64,
    ) -> PyResult<()> {
        self.state
            .lock()
            .begin_commit(generation, intent, token, now, expected)
            .map(|_| ())
            .map_err(invalid)
    }
    fn resolve_commit(&self, token: &str, resolution: &str, now: u64) -> PyResult<bool> {
        // The prior error may contain a consumer finalizer; never drop it under the lock.
        let mut state = self.state.lock();
        let retained = state.error.clone();
        let aborted = self.abort.state.lock().request.is_some();
        let result = state
            .resolve_commit(token, resolution, now, aborted)
            .map_err(invalid);
        drop(state);
        drop(retained);
        result
    }
    fn start_cleanup(&self, now: u64) -> PyResult<()> {
        let mut state = self.state.lock();
        let abort = self.abort.state.lock();
        state
            .start_cleanup(now, abort.request.is_some(), abort.can_cleanup())
            .map_err(invalid)
    }
    fn cleanup_failed(&self, failures: &Bound<'_, PyAny>) -> PyResult<()> {
        let failures = crate::value::capture(failures)?;
        let mut state = self.state.lock();
        let previous = state.error.take();
        state.cleanup_failed(failures);
        drop(state);
        drop(previous);
        Ok(())
    }
    fn complete_cleanup(&self, now: u64, published: bool) -> PyResult<String> {
        let mut state = self.state.lock();
        let abort = self.abort.state.lock();
        let resources = self.resources.lock();
        state
            .complete_cleanup(
                now,
                resources.terminal_safe(),
                abort.request.is_some(),
                abort.can_cleanup(),
                published,
            )
            .map_err(invalid)
    }
    #[pyo3(signature=(now,published,projector,releaser,unknown))]
    fn cleanup_local_and_finish(&self,py:Python<'_>,now:u64,published:bool,
        projector:&Bound<'_,PyAny>,releaser:Option<Py<PyAny>>,
        unknown:&Bound<'_,pyo3::types::PyType>)
        ->PyResult<(String,Vec<String>,Vec<String>,Vec<String>)> {
        self.start_cleanup(now)?;
        let (released,quarantined,failed,transferred)=self.resource_projection.borrow(py)
            .cleanup_local(py,projector,releaser,unknown)?;
        let mut state=self.state.lock();
        for id in &released {state.emit("resource_released",now,serde_json::json!({"resource_id":id})).map_err(invalid)?;}
        for id in &quarantined {state.emit("resource_quarantined",now,serde_json::json!({"resource_id":id})).map_err(invalid)?;}
        let previous=state.error.clone();
        if !failed.is_empty() {
            for (id,_) in &failed {state.emit("resource_quarantined",now,
                serde_json::json!({"resource_id":id,"reason":"cleanup_failed"})).map_err(invalid)?;}
            state.cleanup_failed(serde_json::json!(failed));
        }
        drop(state);drop(previous);
        let quarantined=self.resources.lock().records().filter(|row|row.status=="quarantined")
            .map(|row|row.id.clone()).collect();
        let intent=self.complete_cleanup(now,published)?;
        Ok((intent,released,quarantined,transferred))
    }
    /// Finish against the original mailbox and ledger. Python factories only
    /// project immutable consumer DTOs; they do not advance either authority.
    #[pyo3(signature=(now,generation,mailbox,projector,releaser,unknown,terminal_type,error_type))]
    fn finish_terminal(&self, py:Python<'_>, now:u64,
        generation:&Bound<'_,PyAny>, mailbox:&crate::terminal_mailbox::Mailbox,
        projector:&Bound<'_,PyAny>, releaser:Option<Py<PyAny>>,
        unknown:&Bound<'_,pyo3::types::PyType>,
        terminal_type:&Bound<'_,PyAny>, error_type:&Bound<'_,PyAny>) -> PyResult<Py<PyAny>> {
        let key=generation.getattr("request_key")?;
        let identity=(key.getattr("session_id")?.extract::<String>()?,
            key.getattr("gc_id")?.extract::<String>()?,
            generation.getattr("generation")?.str()?.to_str()?.to_owned());
        let (intent,released,quarantined,transferred)=self.cleanup_local_and_finish(
            py,now,mailbox.event(py).is_some(),projector,releaser,unknown)?;
        let failure=match self.error(py)? {
            None=>py.None(),
            Some((Some(business),None))=>business,
            Some((None,Some((code,message,details))))=>
                error_type.call1((code,message,false,details))?.unbind(),
            _=>return Err(invalid("invalid lifecycle error projection".into())),
        };
        let event=terminal_type.call1((generation,self.sequence(),&intent,self.phase(),now,
            released,quarantined,transferred,failure))?.unbind();
        let event_id=event.getattr(py,"event_id")?.extract::<String>(py)?;
        mailbox.publish(identity,event.clone_ref(py))?;
        self.state.lock().emit("terminal",now,serde_json::json!({
            "terminal_kind":intent,"terminal_event_id":event_id})).map_err(invalid)?;
        Ok(event)
    }
    /// A stopped admission does not imply a physical terminal. The original
    /// abort fences and ledger decide whether cleanup may progress.
    #[pyo3(signature=(execution,now,generation,mailbox,projector,releaser,unknown,terminal_type,error_type,abort=None,completed_cursor=None))]
    pub(crate) fn progress_terminal(&self, py:Python<'_>, execution:&crate::execution_state::Owner,
        now:u64,generation:&Bound<'_,PyAny>,mailbox:&crate::terminal_mailbox::Mailbox,
        projector:&Bound<'_,PyAny>,releaser:Option<Py<PyAny>>,
        unknown:&Bound<'_,pyo3::types::PyType>,terminal_type:&Bound<'_,PyAny>,
        error_type:&Bound<'_,PyAny>,abort:Option<(String,String)>,
        completed_cursor:Option<&crate::program_cursor::Owner>)->PyResult<Option<Py<PyAny>>> {
        if self.terminal() {return Ok(mailbox.event(py))}
        if let Some(cursor)=completed_cursor {
            if cursor.outcome()?.0!="completed" {
                return Err(invalid("finalization requires a completed cursor".into()));
            }
            // Preserve deadline/admission transitions without re-entering the
            // reference interpreter for an already completed program.
            let metadata=py.import("omni_flow.compute_flow.diffusion.identity")?
                .getattr("FrozenParams")?.call0()?.unbind();
            let (action,section)=self.begin_quantum(execution,cursor,now,
                format!("admission:{}",generation.getattr("digest")?.extract::<String>()?),metadata)?;
            if let Some(section)=section {self.abort.state.lock().leave(&section).map_err(invalid)?;}
            if action=="execute" {self.finish_quantum(cursor,false,now)?;}
        }
        if let Some((reason,detail))=abort {
            self.request_abort(reason,now,detail)?;
            execution.request_abort();
        }
        if !self.cleanup_ready() {return Ok(None)}
        self.finish_terminal(py,now,generation,mailbox,projector,releaser,unknown,terminal_type,error_type).map(Some)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(Failure::Business(value)) = &self.state.lock().error {
            visit.call(value.as_ref())?;
        }
        visit.call(&self.resource_projection)?;
        Ok(())
    }
    fn __clear__(&self) {
        let error = self.state.lock().error.take();
        drop(error);
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Owner>()?;
    module.add_class::<Resources>()?;
    module.add(
        "NativeLifecycleError",
        module.py().get_type::<NativeLifecycleError>(),
    )
}

use omni_flow_diffusion_v2::resource_ledger::{Ledger, Record};
/// Read immutable output DTOs before acquiring any ownership lock. Both direct
/// and trajectory payloads use the same original resource ledger.
pub(crate) fn frame_handles(frame: &Bound<'_, PyAny>) -> PyResult<Vec<(String, Py<PyAny>)>> {
    let mut handles = Vec::new();
    let mut append = |value: Bound<'_, PyAny>| -> PyResult<()> {
        handles.push((value.getattr("handle_id")?.extract()?, value.unbind()));
        Ok(())
    };
    for handle in frame.getattr("handles")?.try_iter()? {
        append(handle?)?;
    }
    let trajectory = frame.getattr("trajectory")?;
    if !trajectory.is_none() {
        for record in trajectory.getattr("records")?.try_iter()? {
            for value in record?.getattr("values")?.try_iter()? {
                append(value?.getattr("handle")?)?;
            }
        }
    }
    Ok(handles)
}
#[pyclass(name = "NativeResourceLedger", frozen)]
pub struct Resources {
    pub(crate) state: Arc<Mutex<Ledger<Arc<Py<PyAny>>>>>,
}
#[pymethods]
impl Resources {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(Ledger::default())),
        }
    }
    #[pyo3(signature=(id,kind,metadata,retained=None))]
    fn acquire(
        &self,
        id: String,
        kind: String,
        metadata: Py<PyAny>,
        retained: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let record = Record {
            id,
            kind,
            status: "active".into(),
            metadata: Arc::new(metadata),
            retained: retained.map(Arc::new),
        };
        let result = self.state.lock().acquire(&record).map_err(invalid);
        result
    }
    pub(crate) fn acquire_output_frame(&self, py: Python<'_>, frame: &Bound<'_, PyAny>, metadata: Py<PyAny>) -> PyResult<()> {
        let rows = frame_handles(frame)?;
        for (id, value) in rows {
            self.acquire(id, "producer_output".into(), metadata.clone_ref(py), Some(value))?;
        }
        Ok(())
    }
    pub(crate) fn release_output_frames(&self, py: Python<'_>, frames: &Bound<'_, PyAny>,
        sink: &Bound<'_, PyAny>, reason: &str) -> PyResult<Vec<Py<PyAny>>> {
        let mut items = Vec::new();
        for frame in frames.try_iter()? {
            items.extend(frame_handles(&frame?)?);
        }
        self.release_local_batch(py, items, sink, reason)
    }
    #[getter]
    fn records(&self, py: Python<'_>) -> Vec<(String, String, String, Py<PyAny>)> {
        let rows = self.state.lock().records().cloned().collect::<Vec<_>>();
        rows.into_iter()
            .map(|r| (r.id, r.kind, r.status, r.metadata.clone_ref(py)))
            .collect()
    }
    fn transition(&self, id: &str, target: &str) -> PyResult<()> {
        let value = self.state.lock().transition(id, target).map_err(invalid)?;
        drop(value);
        Ok(())
    }
    pub(crate) fn retained(&self, py: Python<'_>, id: &str) -> PyResult<Option<Py<PyAny>>> {
        let value = self
            .state
            .lock()
            .retained(id)
            .map(|value| value.cloned())
            .map_err(invalid)?;
        Ok(value.map(|value| value.clone_ref(py)))
    }
    /// Local business-projection cleanup after the caller's physical IO drain.
    /// Claim before invoking business code: reentrant cleanup cannot release
    /// the same projection twice. This never drives or certifies MM IO.
    #[pyo3(signature=(projector,releaser,unknown))]
    fn cleanup_local(&self, py: Python<'_>, projector: &Bound<'_, PyAny>,
        releaser: Option<Py<PyAny>>, unknown: &Bound<'_, pyo3::types::PyType>)
        -> PyResult<(Vec<String>, Vec<String>, Vec<(String,String)>, Vec<String>)> {
        let rows=self.state.lock().records().cloned().collect::<Vec<_>>();
        let mut released=Vec::new();let mut quarantined=Vec::new();let mut failed=Vec::new();
        for row in rows {
            if !self.state.lock().begin_release(&row.id).map_err(invalid)? {continue;}
            let outcome=(|| -> PyResult<bool> {
                let Some(releaser)=&releaser else {return Ok(true)};
                let record=projector.call1((&row.id,&row.kind,"active",row.metadata.bind(py)))?;
                let value=releaser.call1(py,(record,))?;
                let value=value.bind(py);
                let value=value.getattr("value").unwrap_or_else(|_|value.clone());
                match value.extract::<String>()?.as_str() {
                    "released"=>Ok(true),"completion_unknown"=>Ok(false),
                    _=>Err(invalid("invalid local cleanup outcome".into())),
                }
            })();
            let success=matches!(outcome,Ok(true));
            let retained=self.state.lock().finish_release(&row.id,success).map_err(invalid)?;
            drop(retained);
            match outcome {
                Ok(true)=>released.push(row.id),
                Ok(false)=>quarantined.push(row.id),
                Err(error) if error.is_instance(py,unknown)=>quarantined.push(row.id),
                Err(error) if error.is_instance_of::<pyo3::exceptions::PyException>(py)=>{
                    failed.push((row.id,format!("{}: {}",error.get_type(py).name()?,error.value(py).str()?)));
                },
                Err(error)=>return Err(error),
            }
        }
        let transferred=self.state.lock().records().filter(|row|row.status=="transferred")
            .map(|row|row.id.clone()).collect();
        Ok((released,quarantined,failed,transferred))
    }
    /// Release process-local output projections. This callback ABI is not an
    /// MM IO adapter: native MM owners must await their original owned Future.
    fn release_local_batch(
        &self,
        py: Python<'_>,
        items: Vec<(String, Py<PyAny>)>,
        sink: &Bound<'_, PyAny>,
        reason: &str,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let rows = items
            .into_iter()
            .map(|(id, value)| Record {
                id,
                kind: "producer_output".into(),
                status: "active".into(),
                metadata: Arc::new(py.None()),
                retained: Some(Arc::new(value)),
            })
            .collect::<Vec<_>>();
        // Retain the complete batch before calling business code. An early
        // failure must not abandon later handles displaced from the buffer.
        {
            let mut state = self.state.lock();
            for row in &rows {
                if !state.contains(&row.id) {
                    state.acquire(row).map_err(invalid)?;
                }
            }
        }
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("reason", reason)?;
        let mut errors = Vec::new();
        for row in &rows {
            if !self.state.lock().begin_release(&row.id).map_err(invalid)? {
                continue;
            }
            let value = row.retained.as_ref().expect("output payload");
            // No ledger lock is held during a business callback or finalizer.
            let result = sink
                .call_method("release", (value.bind(py),), Some(&kwargs))
                .and_then(|result| {
                    if result.is_none() {
                        Ok(())
                    } else {
                        Err(invalid("local release must return None after completion; MM IO requires its native owned Future".into()))
                    }
                });
            let released = self
                .state
                .lock()
                .finish_release(&row.id, result.is_ok())
                .map_err(invalid)?;
            drop(released);
            if let Err(error) = result {
                errors.push(error.value(py).clone().into_any().unbind());
            }
        }
        Ok(errors)
    }
    #[getter]
    fn terminal_safe(&self) -> bool {
        self.state.lock().terminal_safe()
    }
    fn quarantine_active(&self) -> Vec<String> {
        self.state.lock().quarantine_active()
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for record in self.state.lock().records() {
            visit.call(record.metadata.as_ref())?;
            if let Some(retained) = &record.retained {
                visit.call(retained.as_ref())?;
            }
        }
        Ok(())
    }
    fn __clear__(&self) {
        let rows = self.state.lock().clear_projection();
        drop(rows);
    }
}
