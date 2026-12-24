//! Original request-local orchestration projection; physical work remains in
//! the retained NativeWork, output buffer and lifecycle owners.
use pyo3::{prelude::*,class::gc::{PyVisit,PyTraverseError}};
use parking_lot::Mutex;
use std::sync::Arc;
type Object=Arc<Py<PyAny>>;
pub(crate) type TerminalTypes=(Py<PyAny>,Py<pyo3::types::PyType>,Py<PyAny>,Py<PyAny>);
struct State {
    request:Object,
    program:Object,
    managed:Object,
    transport:Object,
    queued_invocation_id:Object,
    queued_leaf_plan:Object,
    pending_completion:Object,
    pending_local_invocation:Object,
    pending_local_task:Object,
    pending_deadline_drain_task:Object,
    pending_final:Object,
    observation_links:Object,
    sequence:u64,terminal_published:bool,
}
#[pyclass(name="NativeOrchestratedRequest",frozen)]
pub struct Request {state:Mutex<Option<State>>,admission:Py<crate::resource_admission::RequestAdmission>,
    progressing:std::sync::atomic::AtomicBool}
struct Progress<'a>(&'a std::sync::atomic::AtomicBool);
impl Drop for Progress<'_> {
    fn drop(&mut self) {self.0.store(false,std::sync::atomic::Ordering::Release);}
}
fn closed()->PyErr {crate::compute_orchestration::NativeOrchestrationError::new_err("orchestrated request projection cleared")}
fn closed_with(message:impl Into<String>)->PyErr {
    omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(message.into())
}
impl Request {
    pub(crate) fn publish_terminal_native(&self,py:Python<'_>,event:&Py<PyAny>,
        group:&omni_native_runtime::bindings::work_group::Group)->PyResult<()> {
        if self.terminal_published()? {return Ok(())}
        let transport=self.transport(py)?;
        let mailbox=transport.getattr(py,"buffer")?.getattr(py,"mailbox")?.getattr(py,"_native")?
            .extract::<Py<crate::terminal_mailbox::Mailbox>>(py)?;
        let original=mailbox.borrow(py).event(py);
        if original.as_ref().map(Py::as_ptr)!=Some(event.as_ptr()) {
            return Err(crate::compute_orchestration::NativeOrchestrationError::new_err(
                "terminal does not belong to the original lifecycle mailbox"));
        }
        self.set_terminal_published(true)?;
        group.set()
    }
    pub(crate) fn progress_terminal_native(&self,py:Python<'_>,now:u64,types:&TerminalTypes,
        abort:Option<(String,String)>,completed:bool)->PyResult<Option<Py<PyAny>>> {
        self.progress_terminal_in_context(py,now,types,abort,completed,None)
    }
    pub(crate) fn progress_terminal_in_context(&self,py:Python<'_>,now:u64,types:&TerminalTypes,
        abort:Option<(String,String)>,completed:bool,context:Option<&Py<PyAny>>)->PyResult<Option<Py<PyAny>>> {
        let managed=self.managed(py)?;
        let lifecycle=managed.getattr(py,"lifecycle")?;
        let owner=lifecycle.getattr(py,"_native")?.extract::<Py<crate::request_lifecycle::Owner>>(py)?;
        let execution=managed.getattr(py,"state")?.getattr(py,"_native")?.extract::<Py<crate::execution_state::Owner>>(py)?;
        let mailbox=lifecycle.getattr(py,"mailbox")?.getattr(py,"_native")?.extract::<Py<crate::terminal_mailbox::Mailbox>>(py)?;
        let generation=lifecycle.getattr(py,"request_generation")?;
        let releaser=managed.getattr(py,"releaser")?;
        let releaser=if !releaser.bind(py).is_none() {
            if let Some(context)=context {omni_native_runtime::bindings::work_group::bind_context_callback(py,releaser,context.clone_ref(py))?}else{releaser}
        }else{releaser};
        let cursor=if completed {Some(managed.getattr(py,"cursor")?.getattr(py,"_native")?.extract::<Py<crate::program_cursor::Owner>>(py)?)}else{None};
        let cursor=cursor.as_ref().map(|cursor|cursor.borrow(py));
        let result=owner.borrow(py).progress_terminal(py,&execution.borrow(py),now,generation.bind(py),&mailbox.borrow(py),
            types.0.bind(py),if releaser.bind(py).is_none(){None}else{Some(releaser)},
            types.1.bind(py),types.2.bind(py),types.3.bind(py),abort,cursor.as_deref());
        result
    }
    pub(crate) fn terminal_tick(&self,py:Python<'_>,now:u64,final_frame:&Bound<'_,PyAny>,
        metadata:Py<PyAny>,types:&TerminalTypes,group:&omni_native_runtime::bindings::work_group::Group)
        ->PyResult<Option<Py<PyAny>>> {
        let managed=self.managed(py)?;
        let lifecycle=managed.getattr(py,"lifecycle")?;
        let owner=lifecycle.getattr(py,"_native")?.extract::<Py<crate::request_lifecycle::Owner>>(py)?;
        let event=if owner.borrow(py).terminal() {
            if self.terminal_published()? {return Ok(None)}
            let mailbox=lifecycle.getattr(py,"mailbox")?.getattr(py,"_native")?.extract::<Py<crate::terminal_mailbox::Mailbox>>(py)?;
            let event=mailbox.borrow(py).event(py);event
        } else if matches!(owner.borrow(py).phase().as_str(),"aborting"|"failing"|"quarantined") {
            self.progress_terminal_native(py,now,types,None,false)?
        } else {
            let cursor=managed.getattr(py,"cursor")?.getattr(py,"_native")?.extract::<Py<crate::program_cursor::Owner>>(py)?;
            if cursor.borrow(py).outcome()?.0!="completed" {return Ok(None)}
            let pending=self.state.lock().as_ref().ok_or_else(closed)?.pending_final.clone();
            let frame=if pending.bind(py).is_none() {
                let kwargs=pyo3::types::PyDict::new(py);
                kwargs.set_item("sequence",self.output_sequence()?)?;kwargs.set_item("observed_ns",now)?;
                final_frame.call((self.request(py)?,managed.getattr(py,"state")?),Some(&kwargs))?.unbind()
            }else{py.None()};
            if !self.flush_final(py,frame,metadata)? {return Ok(None)}
            Some(self.progress_terminal_native(py,now,types,None,true)?.ok_or_else(||
                crate::compute_orchestration::NativeOrchestrationError::new_err("completed cursor did not produce terminal"))?)
        };
        if let Some(event)=&event {self.publish_terminal_native(py,event,group)?;}
        Ok(event)
    }
    pub(crate) fn dispatch_input(&self,py:Python<'_>)->PyResult<(Py<PyAny>,Py<PyAny>,Py<PyAny>)> {
        let invocation=self.next_invocation(py)?.ok_or_else(||crate::compute_orchestration::NativeOrchestrationError::new_err("scheduler and interpreter cursor diverged"))?;
        let (request,queued,leaf)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.request.clone(),state.queued_invocation_id.clone(),state.queued_leaf_plan.clone())};
        if !invocation.getattr(py,"invocation_id")?.bind(py).eq(queued.bind(py))? {
            return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("scheduler and interpreter cursor diverged"))
        }
        if leaf.bind(py).is_none() {return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("scheduler candidate has no retained leaf plan"))}
        Ok((request.clone_ref(py),invocation,leaf.clone_ref(py)))
    }
    fn resource_drain(&self,py:Python<'_>,group:&omni_native_runtime::bindings::work_group::Group,
        callbacks:Vec<omni_native_runtime::bindings::work_group::Call>,event_loop:Py<PyAny>)->PyResult<omni_native_runtime::bindings::work_group::Work> {
        let task=self.state.lock().as_ref().ok_or_else(closed)?.pending_local_task.clone();
        if task.bind(py).is_none() {return group.start_bound_calls(py,callbacks,event_loop)}
        let native=py.import("omni_flow_data_flow_v2_native")?;
        group.drain_then_bound_calls(py,&*task.extract::<PyRef<'_,omni_native_runtime::bindings::work_group::Work>>(py)?,callbacks,
            vec![native.getattr("NativeRpcUnconfirmed")?.unbind(),native.getattr("NativeQuarantined")?.unbind()],
            vec![native.getattr("NativeCancelled")?.unbind(),native.getattr("NativeOperationFailed")?.unbind()],event_loop)
    }
    fn finish_abort(&self,py:Python<'_>,reason:String,context:Py<PyAny>,types:TerminalTypes,
        group:&omni_native_runtime::bindings::work_group::Group)->PyResult<Py<PyAny>> {
        let _progress=self.progress()?;
        self.set_pending_deadline_drain_task(py.None())?;
        self.set_pending_local_task(py.None())?;
        self.set_pending_local_invocation(py.None())?;
        let managed=self.managed(py)?;
        let lifecycle=managed.getattr(py,"lifecycle")?;
        let owner=lifecycle.getattr(py,"_native")?;
        let execution=managed.getattr(py,"state")?.getattr(py,"_native")?;
        let mailbox=lifecycle.getattr(py,"mailbox")?.getattr(py,"_native")?;
        let generation=lifecycle.getattr(py,"request_generation")?;
        let releaser=managed.getattr(py,"releaser")?;
        let releaser=if releaser.bind(py).is_none() {None}else {
            Some(omni_native_runtime::bindings::work_group::bind_context_callback(py,releaser,context)?)
        };
        let event=owner.extract::<PyRef<'_,crate::request_lifecycle::Owner>>(py)?.progress_terminal(py,
            &*execution.extract::<PyRef<'_,crate::execution_state::Owner>>(py)?,
            omni_flow_data_flow_v2::service::observability::monotonic_ns(),generation.bind(py),
            &*mailbox.extract::<PyRef<'_,crate::terminal_mailbox::Mailbox>>(py)?,
            types.0.bind(py),releaser,types.1.bind(py),types.2.bind(py),
            types.3.bind(py),Some((reason,String::new())),None)?;
        if let Some(event)=&event {
            let transport=self.transport(py)?;
            let published=transport.getattr(py,"buffer")?.getattr(py,"mailbox")?.getattr(py,"event")?;
            if published.as_ptr()!=event.as_ptr() {return Err(crate::compute_orchestration::NativeOrchestrationError::new_err(
                "terminal does not belong to the original lifecycle mailbox"))}
            self.set_terminal_published(true)?;
        }
        group.set()?;
        Ok(event.unwrap_or_else(||py.None()))
    }
    fn progress(&self)->PyResult<Progress<'_>> {
        self.progressing.compare_exchange(false,true,std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire).map_err(|_|
            crate::compute_orchestration::NativeOrchestrationError::new_err("request operation is already progressing"))?;
        Ok(Progress(&self.progressing))
    }
    fn complete_interpreter(&self,py:Python<'_>,invocation:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>)->PyResult<()> {
        let managed=self.managed(py)?;
        let binding=managed.getattr(py,"interpreter")?.getattr(py,"_binding")?.extract::<Py<crate::program_cursor::Binding>>(py)?;
        let completed=binding.borrow(py).complete(py,managed.getattr(py,"state")?.bind(py),
            managed.getattr(py,"cursor")?.bind(py),invocation,result);
        completed
    }
    pub(crate) fn local_wait_row(&self,py:Python<'_>)->PyResult<(&'static str,Option<u64>)> {
        let (transport,request,task,drain)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.transport.clone(),state.request.clone(),state.pending_local_task.clone(),state.pending_deadline_drain_task.clone())};
        let buffer=transport.getattr(py,"buffer")?.getattr(py,"_native")?;
        if buffer.extract::<PyRef<'_,crate::output_buffer::Output>>(py)?.retained_frames()>0 {return Ok(("ready",None))}
        if self.active_program(py)?.is_none() {return Ok(("terminal",None))}
        let draining=!drain.bind(py).is_none();let task=if draining {drain}else{task};
        if task.bind(py).is_none() {return Ok(("ready",None))}
        if task.extract::<PyRef<'_,omni_native_runtime::bindings::work_group::Work>>(py)?.done()? {return Ok(("ready",None))}
        Ok(("pending",if draining {None}else{request.getattr(py,"deadline_ns")?.extract(py)?}))
    }
    pub(crate) fn active_program(&self,py:Python<'_>)->PyResult<Option<Py<PyAny>>> {
        let (managed,program)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.managed.clone(),state.program.clone())};
        let lifecycle=managed.getattr(py,"lifecycle")?.getattr(py,"_native")?;
        let lifecycle=lifecycle.extract::<PyRef<'_,crate::request_lifecycle::Owner>>(py)?;
        // Admission may be stopped before terminal; inflight ownership lasts
        // through the original lifecycle's terminal transition.
        if lifecycle.terminal() {Ok(None)}else{Ok(Some(program.clone_ref(py)))}
    }
    pub(crate) fn admission_row(&self,py:Python<'_>)->PyResult<(Py<crate::resource_admission::RequestAdmission>,bool,bool,bool,Option<u64>)> {
        let (managed,request,queued,draining)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.managed.clone(),state.request.clone(),!state.queued_invocation_id.bind(py).is_none(),!state.pending_deadline_drain_task.bind(py).is_none())};
        let lifecycle=managed.getattr(py,"lifecycle")?.getattr(py,"_native")?;
        let lifecycle=lifecycle.extract::<PyRef<'_,crate::request_lifecycle::Owner>>(py)?;
        Ok((self.admission.clone_ref(py),lifecycle.admission_stopped(),queued,draining,request.getattr(py,"deadline_ns")?.extract(py)?))
    }
    pub(crate) fn has_pending_local_work(&self,py:Python<'_>)->PyResult<bool> {
        Ok(!self.state.lock().as_ref().ok_or_else(closed)?.pending_local_task.bind(py).is_none())
    }
}
#[pymethods]
impl Request {
    /// Local disconnect progression only. Physical IO cancellation is still
    /// performed by abort_async and its original receipt, never by this hook.
    fn disconnect_local(&self,py:Python<'_>,now:u64,scheduler:&crate::resource_scheduler::Scheduler,
        group:&omni_native_runtime::bindings::work_group::Group,terminal_types:TerminalTypes)->PyResult<()> {
        let generation=self.request(py)?.getattr(py,"request_generation")?.getattr(py,"digest")?.extract::<String>(py)?;
        scheduler.abort_queued(py,&generation);
        self.set_queued_invocation_id(py.None())?;
        self.set_queued_leaf_plan(py.None())?;
        if let Some(event)=self.progress_terminal_native(py,now,&terminal_types,
            Some(("disconnected".into(),"client disconnected".into())),false)? {
            self.publish_terminal_native(py,&event,group)?;
        }
        Ok(())
    }
    pub(crate) fn start_resource_drain(&self,py:Python<'_>,group:&omni_native_runtime::bindings::work_group::Group,
        bindings:&Bound<'_,pyo3::types::PyDict>,event_loop:Py<PyAny>)->PyResult<omni_native_runtime::bindings::work_group::Work> {
        let callbacks=crate::compute_orchestration::executor_abort_calls(py,bindings,self.request(py)?.getattr(py,"request_generation")?)?;
        self.resource_drain(py,group,callbacks,event_loop)
    }
    fn abort_async(slf:Py<Self>,py:Python<'_>,group:Py<omni_native_runtime::bindings::work_group::Group>,
        scheduler:&crate::resource_scheduler::Scheduler,bindings:&Bound<'_,pyo3::types::PyDict>,callback_generation:Py<PyAny>,reason:String,terminal_types:TerminalTypes,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        use omni_native_runtime::bindings::future::{bound_cancellable_owned_future_to_python_with_priority,OwnerCancelPriority};
        let request=slf.borrow(py);
        let deadline=request.state.lock().as_ref().ok_or_else(closed)?.pending_deadline_drain_task.clone();
        let generation=request.request(py)?.getattr(py,"request_generation")?.getattr(py,"digest")?.extract::<String>(py)?;
        let sender=group.borrow(py).sender(py,&event_loop)?;
        let activity=sender.hold_native().map_err(closed_with)?;
        let context=py.import("contextvars")?.call_method0("copy_context")?.unbind();
        let receipt=if deadline.bind(py).is_none() {
            let callbacks=crate::compute_orchestration::executor_abort_calls(py,bindings,callback_generation)?;
            request.resource_drain(py,&group.borrow(py),callbacks,event_loop.clone_ref(py))?.completion()?
        } else {deadline.extract::<PyRef<'_,omni_native_runtime::bindings::work_group::Work>>(py)?.completion()?};
        if !scheduler.abort_queued(py,&generation).is_empty() {
            request.set_queued_invocation_id(py.None())?;
            request.set_queued_leaf_plan(py.None())?;
        }
        drop(request);
        // Observe the original physical receipt before local lifecycle cleanup.
        // Observer cancellation cannot discard accepted resource work.
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            let outcome=receipt.observe(true).await.map_err(|error|closed_with(error.to_string()))?
                .ok_or_else(||closed_with("request drain receipt was lost"))?;
            let result=sender.call_value(move|py| {
                if let Err(error)=outcome.as_ref() {return Err(error.clone_ref(py))}
                slf.borrow(py).finish_abort(py,reason,context,terminal_types,&group.borrow(py))
            }).map_err(closed_with)?.await.ok_or_else(||closed_with("request cleanup completion was lost"))?;
            drop(activity);
            result
        },|value,_|Ok(value),|error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    #[new]
    #[pyo3(signature=(request,program,managed,transport,queued_invocation_id=None,queued_leaf_plan=None,pending_completion=None,pending_local_invocation=None,pending_local_task=None,pending_deadline_drain_task=None,pending_final=None,output_sequence=0,terminal_published=false,observation_links=None))]
    fn new(py:Python<'_>,request:Py<PyAny>,program:Py<PyAny>,managed:Py<PyAny>,transport:Py<PyAny>,
        queued_invocation_id:Option<Py<PyAny>>,queued_leaf_plan:Option<Py<PyAny>>,pending_completion:Option<Py<PyAny>>,
        pending_local_invocation:Option<Py<PyAny>>,pending_local_task:Option<Py<PyAny>>,pending_deadline_drain_task:Option<Py<PyAny>>,
        pending_final:Option<Py<PyAny>>,output_sequence:u64,terminal_published:bool,observation_links:Option<Py<PyAny>>)->PyResult<Self> {
        Ok(Self {state:Mutex::new(Some(State {
            request:Arc::new(request),
            program:Arc::new(program),
            managed:Arc::new(managed),
            transport:Arc::new(transport),
            queued_invocation_id:Arc::new(queued_invocation_id.unwrap_or_else(||py.None())),
            queued_leaf_plan:Arc::new(queued_leaf_plan.unwrap_or_else(||py.None())),
            pending_completion:Arc::new(pending_completion.unwrap_or_else(||py.None())),
            pending_local_invocation:Arc::new(pending_local_invocation.unwrap_or_else(||py.None())),
            pending_local_task:Arc::new(pending_local_task.unwrap_or_else(||py.None())),
            pending_deadline_drain_task:Arc::new(pending_deadline_drain_task.unwrap_or_else(||py.None())),
            pending_final:Arc::new(pending_final.unwrap_or_else(||py.None())),
            observation_links:Arc::new(observation_links.unwrap_or_else(||pyo3::types::PyTuple::empty(py).into_any().unbind())),
            sequence:output_sequence,terminal_published})),
            admission:Py::new(py,crate::resource_admission::RequestAdmission::new())?,
            progressing:std::sync::atomic::AtomicBool::new(false)})
    }
    pub(crate) fn retire(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let _progress=self.progress()?;
        let buffer=self.transport(py)?.getattr(py,"buffer")?.getattr(py,"_native")?;
        if buffer.extract::<PyRef<'_,crate::output_buffer::Output>>(py)?.retained_frames()>0 {
            return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("cannot remove request with unacknowledged output frames"));
        }
        let managed=self.managed(py)?;
        let lifecycle=managed.getattr(py,"lifecycle")?;
        let mailbox=lifecycle.getattr(py,"mailbox")?.getattr(py,"_native")?;
        let event=mailbox.extract::<PyRef<'_,crate::terminal_mailbox::Mailbox>>(py)?.event(py)
            .ok_or_else(||crate::compute_orchestration::NativeOrchestrationError::new_err("cannot remove a non-terminal request"))?;
        let execution=managed.getattr(py,"state")?;
        execution.getattr(py,"_native")?.extract::<PyRef<'_,crate::execution_state::Owner>>(py)?
            .retire_projection(py,execution.bind(py))?;
        Ok(event)
    }
    pub(crate) fn complete_operation(&self,py:Python<'_>,invocation:Py<PyAny>,result:Py<PyAny>,
        frames:Vec<Py<PyAny>>,metadata:Py<PyAny>)->PyResult<bool> {
        let _progress=self.progress()?;
        if frames.is_empty() {
            self.complete_interpreter(py,invocation.bind(py),result.bind(py))?;
            return Ok(true)
        }
        let (request,managed,sequence)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            if !state.pending_completion.bind(py).is_none() {return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("operation already has a pending completion"))}
            (state.request.clone(),state.managed.clone(),state.sequence)};
        let generation=request.getattr(py,"request_generation")?;
        let key=generation.getattr(py,"request_key")?;
        let identity=(key.getattr(py,"session_id")?.extract(py)?,key.getattr(py,"gc_id")?.extract(py)?,
            generation.getattr(py,"generation")?.bind(py).str()?.to_str()?.to_owned());
        let batch=crate::output_buffer::OutputBatch::new(py,identity,sequence,
            frames.iter().map(|frame|frame.clone_ref(py)).collect())?;
        let resources=managed.getattr(py,"lifecycle")?.getattr(py,"resources")?.getattr(py,"_native")?
            .extract::<Py<crate::request_lifecycle::Resources>>(py)?;
        for frame in frames {resources.borrow(py).acquire_output_frame(py,frame.bind(py),metadata.clone_ref(py))?;}
        let batch=Py::new(py,batch)?;
        let pending=pyo3::types::PyTuple::new(py,[invocation,result,batch.into_any()])?.into_any().unbind();
        self.set_pending_completion(pending)?;
        self.flush_completion_inner(py)
    }
    fn flush_completion(&self,py:Python<'_>)->PyResult<bool> {
        let _progress=self.progress()?;
        self.flush_completion_inner(py)
    }
    fn flush_final(&self,py:Python<'_>,frame:Py<PyAny>,metadata:Py<PyAny>)->PyResult<bool> {
        let _progress=self.progress()?;
        let (pending,request,managed,sequence)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.pending_final.clone(),state.request.clone(),state.managed.clone(),state.sequence)};
        let batch=if pending.bind(py).is_none() {
            if frame.bind(py).is_none() {return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("final output requires a frame"))}
            let generation=request.getattr(py,"request_generation")?;
            let key=generation.getattr(py,"request_key")?;
            let identity=(key.getattr(py,"session_id")?.extract(py)?,key.getattr(py,"gc_id")?.extract(py)?,
                generation.getattr(py,"generation")?.bind(py).str()?.to_str()?.to_owned());
            let batch=Py::new(py,crate::output_buffer::OutputBatch::new(py,identity,sequence,vec![frame.clone_ref(py)])?)?;
            let producer=managed.getattr(py,"lifecycle")?.getattr(py,"resources")?.getattr(py,"_native")?
                .extract::<Py<crate::request_lifecycle::Resources>>(py)?;
            producer.borrow(py).acquire_output_frame(py,frame.bind(py),metadata)?;
            self.set_pending_final(batch.clone_ref(py).into_any())?;
            batch
        }else{
            if !frame.bind(py).is_none() {return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("final output already has a pending frame"))}
            pending.extract::<Py<crate::output_buffer::OutputBatch>>(py)?
        };
        if !self.flush_output_batch(py,&batch)? {return Ok(false)}
        let previous={let mut state=self.state.lock();let state=state.as_mut().ok_or_else(closed)?;
            if state.pending_final.as_ptr()!=batch.as_ptr() {return Err(closed())}
            std::mem::replace(&mut state.pending_final,Arc::new(py.None()))};
        drop(previous);Ok(true)
    }
    fn next_invocation(&self,py:Python<'_>)->PyResult<Option<Py<PyAny>>> {
        let _progress=self.progress()?;
        let managed=self.managed(py)?;
        let binding=managed.getattr(py,"interpreter")?.getattr(py,"_binding")?.extract::<Py<crate::program_cursor::Binding>>(py)?;
        let next=binding.borrow(py).next(py,managed.getattr(py,"state")?.bind(py),managed.getattr(py,"cursor")?.bind(py));
        next
    }
    pub(crate) fn record_failure(&self, py: Python<'_>, error: &Bound<'_,pyo3::exceptions::PyBaseException>,
        now: u64, scheduler: &crate::resource_scheduler::Scheduler) -> PyResult<()> {
        let _progress = self.progress()?;
        let managed = self.managed(py)?;
        let lifecycle = managed.getattr(py,"lifecycle")?.getattr(py,"_native")?
            .extract::<Py<crate::request_lifecycle::Owner>>(py)?;
        if lifecycle.borrow(py).terminal() { return Ok(()); }
        let generation = self.request(py)?.getattr(py,"request_generation")?
            .getattr(py,"digest")?.extract::<String>(py)?;
        let original = PyErr::from_value(error.clone().into_any());
        lifecycle.borrow(py).record_compute_failure(py, &original, now)?;
        if !scheduler.abort_queued(py, &generation).is_empty() {
            let removed = {
                let mut state = self.state.lock();
                let state = state.as_mut().ok_or_else(closed)?;
                (std::mem::replace(&mut state.queued_invocation_id,Arc::new(py.None())),
                 std::mem::replace(&mut state.queued_leaf_plan,Arc::new(py.None())))
            };
            drop(removed);
        }
        Ok(())
    }
    fn candidate_step(&self,py:Python<'_>,now:u64,result_type:&Bound<'_,PyAny>,metadata:Py<PyAny>)
        ->PyResult<(&'static str,Option<Py<PyAny>>,Option<Py<PyAny>>)> {
        let _progress=self.progress()?;
        let (managed,request,transport,queued)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.managed.clone(),state.request.clone(),state.transport.clone(),!state.queued_invocation_id.bind(py).is_none())};
        let lifecycle=managed.getattr(py,"lifecycle")?.getattr(py,"_native")?
            .extract::<Py<crate::request_lifecycle::Owner>>(py)?;
        if queued || lifecycle.borrow(py).admission_stopped() {return Ok(("stopped",None,None))}
        let (status,completed)=self.poll_local(py,result_type)?;
        if status=="pending" {return Ok(("stopped",None,None))}
        if let Some((invocation,result))=completed {return Ok(("complete",Some(invocation),Some(result)))}
        if !self.flush_completion_inner(py)? {return Ok(("stopped",None,None))}
        if lifecycle.borrow(py).phase()=="queued" {
            let digest=request.getattr(py,"request_generation")?.getattr(py,"digest")?.extract::<String>(py)?;
            lifecycle.borrow(py).prepare(now,format!("admission:{digest}"),metadata)?;
        }
        if lifecycle.borrow(py).phase()=="ready" {lifecycle.borrow(py).advance("running",now,None)?;}
        let cursor=managed.getattr(py,"cursor")?;
        let native_cursor=cursor.getattr(py,"_native")?.extract::<Py<crate::program_cursor::Owner>>(py)?;
        let (status,_)=native_cursor.borrow(py).outcome()?;
        if matches!(status.as_str(),"completed"|"aborted"|"failed") {return Ok(("stopped",None,None))}
        let binding=managed.getattr(py,"interpreter")?.getattr(py,"_binding")?.extract::<Py<crate::program_cursor::Binding>>(py)?;
        let invocation=binding.borrow(py).next(py,managed.getattr(py,"state")?.bind(py),cursor.bind(py))?;
        let Some(invocation)=invocation else {return Ok(("stopped",None,None))};
        let operation=invocation.getattr(py,"context")?.getattr(py,"operation")?;
        if operation.getattr(py,"kind")?.extract::<String>(py)?.starts_with("system.") {
            let result=result_type.call1((pyo3::types::PyTuple::empty(py),operation.getattr(py,"effects")?))?.unbind();
            return Ok(("complete",Some(invocation),Some(result)))
        }
        if operation.getattr(py,"execution_domain_id")?.bind(py).is_none() {return Ok(("local",Some(invocation),None))}
        let output=transport.getattr(py,"buffer")?.getattr(py,"_native")?.extract::<Py<crate::output_buffer::Output>>(py)?;
        if output.borrow(py).backpressured() {return Ok(("stopped",None,None))}
        Ok(("leaf",Some(invocation),None))
    }
    /// Drive the original cursor, scheduler and work group. Callbacks are only
    /// business computation/projection; graph ACK and physical join stay with
    /// their existing owners.
    #[pyo3(signature=(now,callbacks,factories,bindings,scheduler,group,event_loop,metadata,profile,observer,local_sync=None))]
    pub(crate) fn drive_candidate(&self,py:Python<'_>,now:u64,
        callbacks:(Py<PyAny>,Py<PyAny>,Py<PyAny>),
        factories:(Py<PyAny>,Py<PyAny>,Py<PyAny>),
        bindings:&Bound<'_,pyo3::types::PyDict>,scheduler:&crate::resource_scheduler::Scheduler,
        group:&omni_native_runtime::bindings::work_group::Group,event_loop:Py<PyAny>,
        metadata:Py<PyAny>,profile:bool,observer:Py<PyAny>,local_sync:Option<Py<PyAny>>)
        ->PyResult<Vec<(String,String,f64,f64,f64,f64)>> {
        let mut timings=Vec::new();
        loop {
            let started=profile.then(std::time::Instant::now);
            let (action,invocation,result)=self.candidate_step(py,now,factories.0.bind(py),metadata.clone_ref(py))?;
            if action=="stopped" {return Ok(timings)}
            let ready=started.map(|t|t.elapsed().as_secs_f64()*1000.0).unwrap_or(0.0);
            let invocation=invocation.ok_or_else(closed)?;
            let context=invocation.getattr(py,"context")?;
            let operation=context.getattr(py,"operation")?;
            let request=self.request(py)?;
            let state=self.managed(py)?.getattr(py,"state")?;
            if action=="local" {
                if let Some(sync_fn)=local_sync.as_ref().filter(|f|!f.bind(py).is_none()) {
                    let sync_res={
                        let _progress=self.progress()?;
                        sync_fn.call1(py,(request.clone_ref(py),state.clone_ref(py),context.clone_ref(py)))?
                    };
                    if !sync_res.bind(py).is_none() {
                        let frames={
                            let _progress=self.progress()?;
                            let kwargs=pyo3::types::PyDict::new(py);
                            kwargs.set_item("next_sequence",self.output_sequence()?)?;
                            kwargs.set_item("observed_ns",now)?;
                            callbacks.2.bind(py).call((request,state,invocation.clone_ref(py),sync_res.clone_ref(py)),Some(&kwargs))?
                                .try_iter()?.map(|item|item.map(Bound::unbind)).collect::<PyResult<Vec<_>>>()?
                        };
                        let projected=started.map(|t|t.elapsed().as_secs_f64()*1000.0).unwrap_or(0.0);
                        let progressed=self.complete_operation(py,invocation,sync_res,frames,metadata.clone_ref(py))?;
                        if let Some(started)=started {
                            let total=started.elapsed().as_secs_f64()*1000.0;
                            timings.push((operation.getattr(py,"kind")?.extract(py)?,"local_sync".to_owned(),
                                ready,projected-ready,total-projected,total));
                        }
                        if !progressed {return Ok(timings)}
                        continue;
                    }
                }
                let _progress=self.progress()?;
                let mut deferred=callbacks.0.call1(py,(request,state,context))?;
                self.set_pending_local_invocation(invocation)?;
                if !observer.bind(py).is_none() {
                    deferred=observer.call1(py,(deferred,self.observation_links(py)?,"diffusion/local_operation"))?;
                }
                let work=group.submit(py,deferred,event_loop)?;
                self.set_pending_local_task(Py::new(py,work)?.into_any())?;
                return Ok(timings)
            }
            let progressed;
            let projected;
            if action=="leaf" {
                let _progress=self.progress()?;
                let domain=operation.getattr(py,"execution_domain_id")?;
                let binding=bindings.get_item(domain.bind(py))?.ok_or_else(||
                    pyo3::exceptions::PyKeyError::new_err("execution domain is not bound"))?;
                let leaf=callbacks.1.call1(py,(request.clone_ref(py),state,invocation.clone_ref(py)))?;
                projected=started.map(|t|t.elapsed().as_secs_f64()*1000.0).unwrap_or(0.0);
                let candidate=crate::compute_orchestration::project_leaf_candidate(py,request.bind(py),
                    invocation.bind(py),&binding,leaf.bind(py),now,factories.1.bind(py),factories.2.bind(py))?;
                scheduler.submit(py,candidate.bind(py))?;
                self.set_queued_invocation_id(invocation.getattr(py,"invocation_id")?)?;
                self.set_queued_leaf_plan(leaf)?;
                progressed=false;
            }else{
                let result=result.ok_or_else(closed)?;
                let frames={
                    let _progress=self.progress()?;
                    let kwargs=pyo3::types::PyDict::new(py);
                    kwargs.set_item("next_sequence",self.output_sequence()?)?;
                    kwargs.set_item("observed_ns",now)?;
                    callbacks.2.bind(py).call((request,state,invocation.clone_ref(py),result.clone_ref(py)),Some(&kwargs))?
                        .try_iter()?.map(|item|item.map(Bound::unbind)).collect::<PyResult<Vec<_>>>()?
                };
                projected=started.map(|t|t.elapsed().as_secs_f64()*1000.0).unwrap_or(0.0);
                progressed=self.complete_operation(py,invocation,result,frames,metadata.clone_ref(py))?;
            }
            if let Some(started)=started {
                let total=started.elapsed().as_secs_f64()*1000.0;
                timings.push((operation.getattr(py,"kind")?.extract(py)?,action.to_owned(),
                    ready,projected-ready,total-projected,total));
            }
            if !progressed {return Ok(timings)}
        }
    }
    fn poll_local(&self,py:Python<'_>,result_type:&Bound<'_,PyAny>)->PyResult<(&'static str,Option<(Py<PyAny>,Py<PyAny>)>)> {
        let (task,invocation)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.pending_local_task.clone(),state.pending_local_invocation.clone())};
        if task.bind(py).is_none() {return Ok(("absent",None))}
        let work=task.extract::<PyRef<'_,omni_native_runtime::bindings::work_group::Work>>(py)?;
        if !work.done()? {return Ok(("pending",None))}
        if invocation.bind(py).is_none() {return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("deferred local task has no retained invocation"))}
        let result=work.result(py)?;
        let empty_task=Arc::new(py.None());let empty_invocation=Arc::new(py.None());
        let previous={let mut state=self.state.lock();let state=state.as_mut().ok_or_else(closed)?;
            if state.pending_local_task.as_ptr()!=task.as_ptr() || state.pending_local_invocation.as_ptr()!=invocation.as_ptr() {
                return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("deferred local completion lost its original request projection"))
            }
            (std::mem::replace(&mut state.pending_local_task,empty_task),std::mem::replace(&mut state.pending_local_invocation,empty_invocation))};
        drop(previous);
        if !result.bind(py).is_instance(result_type)? {return Err(crate::compute_orchestration::NativeOrchestrationError::new_err("adapter returned an invalid deferred local result"))}
        Ok(("ready",Some((invocation.clone_ref(py),result))))
    }
    pub(crate) fn poll_deadline_drain(&self,py:Python<'_>)->PyResult<bool> {
        let task=self.state.lock().as_ref().ok_or_else(closed)?.pending_deadline_drain_task.clone();
        if task.bind(py).is_none() {return Ok(false)}
        let work=task.extract::<PyRef<'_,omni_native_runtime::bindings::work_group::Work>>(py)?;
        if !work.done()? {return Ok(false)}
        let empty=Arc::new(py.None());
        let previous={let mut state=self.state.lock();let state=state.as_mut().ok_or_else(closed)?;
            if state.pending_deadline_drain_task.as_ptr()!=task.as_ptr() {return Err(closed())}
            std::mem::replace(&mut state.pending_deadline_drain_task,empty)};
        drop(previous);
        work.result(py)?;
        let empty_task=Arc::new(py.None());let empty_invocation=Arc::new(py.None());
        let previous={let mut state=self.state.lock();let state=state.as_mut().ok_or_else(closed)?;
            (std::mem::replace(&mut state.pending_local_task,empty_task),std::mem::replace(&mut state.pending_local_invocation,empty_invocation))};
        drop(previous);Ok(true)
    }
    #[getter] pub(crate) fn request(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.request.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_request(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.request,value)};
        drop(previous);Ok(())
    }
    #[getter] fn program(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.program.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_program(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.program,value)};
        drop(previous);Ok(())
    }
    #[getter] pub(crate) fn managed(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.managed.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_managed(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.managed,value)};
        drop(previous);Ok(())
    }
    #[getter] pub(crate) fn transport(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.transport.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_transport(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.transport,value)};
        drop(previous);Ok(())
    }
    #[getter] fn queued_invocation_id(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.queued_invocation_id.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] pub(crate) fn set_queued_invocation_id(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.queued_invocation_id,value)};
        drop(previous);Ok(())
    }
    #[getter] fn queued_leaf_plan(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.queued_leaf_plan.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] pub(crate) fn set_queued_leaf_plan(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.queued_leaf_plan,value)};
        drop(previous);Ok(())
    }
    #[getter] fn pending_completion(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.pending_completion.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_pending_completion(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.pending_completion,value)};
        drop(previous);Ok(())
    }
    #[getter] fn pending_local_invocation(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.pending_local_invocation.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_pending_local_invocation(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.pending_local_invocation,value)};
        drop(previous);Ok(())
    }
    #[getter] fn pending_local_task(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.pending_local_task.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_pending_local_task(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.pending_local_task,value)};
        drop(previous);Ok(())
    }
    #[getter] fn pending_deadline_drain_task(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.pending_deadline_drain_task.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] pub(crate) fn set_pending_deadline_drain_task(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.pending_deadline_drain_task,value)};
        drop(previous);Ok(())
    }
    #[getter] fn pending_final(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.pending_final.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_pending_final(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.pending_final,value)};
        drop(previous);Ok(())
    }
    #[getter] fn observation_links(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.state.lock().as_ref().ok_or_else(closed)?.observation_links.clone();
        Ok(value.clone_ref(py))
    }
    #[setter] fn set_observation_links(&self,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let previous={let mut state=self.state.lock();std::mem::replace(&mut state.as_mut().ok_or_else(closed)?.observation_links,value)};
        drop(previous);Ok(())
    }
    #[getter] fn _admission(&self,py:Python<'_>)->Py<crate::resource_admission::RequestAdmission> {self.admission.clone_ref(py)}
    #[getter] fn admitted(&self,py:Python<'_>)->bool {self.admission.borrow(py).admitted()}
    #[getter] pub(crate) fn output_sequence(&self)->PyResult<u64> {Ok(self.state.lock().as_ref().ok_or_else(closed)?.sequence)}
    #[setter] fn set_output_sequence(&self,value:u64)->PyResult<()> {self.state.lock().as_mut().ok_or_else(closed)?.sequence=value;Ok(())}
    #[getter] fn terminal_published(&self)->PyResult<bool> {Ok(self.state.lock().as_ref().ok_or_else(closed)?.terminal_published)}
    #[setter] fn set_terminal_published(&self,value:bool)->PyResult<()> {self.state.lock().as_mut().ok_or_else(closed)?.terminal_published=value;Ok(())}
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        visit.call(&self.admission)?;
        if let Some(state)=self.state.lock().as_ref() {visit.call(state.request.as_ref())?;
            visit.call(state.program.as_ref())?;
            visit.call(state.managed.as_ref())?;
            visit.call(state.transport.as_ref())?;
            visit.call(state.queued_invocation_id.as_ref())?;
            visit.call(state.queued_leaf_plan.as_ref())?;
            visit.call(state.pending_completion.as_ref())?;
            visit.call(state.pending_local_invocation.as_ref())?;
            visit.call(state.pending_local_task.as_ref())?;
            visit.call(state.pending_deadline_drain_task.as_ref())?;
            visit.call(state.pending_final.as_ref())?;
            visit.call(state.observation_links.as_ref())?;}Ok(())
    }
    fn __clear__(&self) {let state=self.state.lock().take();drop(state);}
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<Request>()}


impl Request {
    fn flush_completion_inner(&self,py:Python<'_>)->PyResult<bool> {
        let pending=self.state.lock().as_ref().ok_or_else(closed)?.pending_completion.clone();
        if pending.bind(py).is_none() {return Ok(true)}
        let (invocation,result,batch)=pending.extract::<(Py<PyAny>,Py<PyAny>,Py<crate::output_buffer::OutputBatch>)>(py)?;
        if !self.flush_output_batch(py,&batch)? {return Ok(false)}
        self.complete_interpreter(py,invocation.bind(py),result.bind(py))?;
        let previous={let mut state=self.state.lock();let state=state.as_mut().ok_or_else(closed)?;
            if state.pending_completion.as_ptr()!=pending.as_ptr() {return Err(closed())}
            std::mem::replace(&mut state.pending_completion,Arc::new(py.None()))};
        drop(previous);Ok(true)
    }
    fn flush_output_batch(&self,py:Python<'_>,batch:&Py<crate::output_buffer::OutputBatch>)->PyResult<bool> {
        let (managed,transport)={let state=self.state.lock();let state=state.as_ref().ok_or_else(closed)?;
            (state.managed.clone(),state.transport.clone())};
        let output=transport.getattr(py,"buffer")?.getattr(py,"_native")?.extract::<Py<crate::output_buffer::Output>>(py)?;
        let producer=managed.getattr(py,"lifecycle")?.getattr(py,"resources")?.getattr(py,"_native")?
            .extract::<Py<crate::request_lifecycle::Resources>>(py)?;
        let releases=transport.getattr(py,"_release_ledger")?.extract::<Py<crate::request_lifecycle::Resources>>(py)?;
        let sink=transport.getattr(py,"_release_sink")?;
        let flushed=batch.borrow(py).flush(py,&output.borrow(py),&producer.borrow(py),&releases.borrow(py),sink.bind(py));
        // A frame accepted before a release callback fails is never resubmitted.
        self.state.lock().as_mut().ok_or_else(closed)?.sequence=batch.borrow(py).sequence()?;
        let (complete,errors)=flushed?;
        if !errors.is_empty() {return Err(PyErr::from_value(py.get_type::<pyo3::exceptions::PyBaseExceptionGroup>()
            .call1(("output release failed",errors))?))}
        Ok(complete)
    }
}
