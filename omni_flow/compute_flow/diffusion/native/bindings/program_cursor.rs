use std::sync::Arc;
use parking_lot::Mutex;
use pyo3::{prelude::*,class::gc::{PyVisit,PyTraverseError}};
use omni_flow_diffusion_v2::program_cursor::{Cursor,Frame,Pending};
pyo3::create_exception!(omni_flow_data_flow_v2_native,NativeCursorError,pyo3::exceptions::PyValueError);
type Row=(String,String,u64,u64,u64,Option<String>);
type Object=Arc<Py<PyAny>>;
fn frame(row:Row)->Frame {Frame {target:row.0,phase:row.1,index:row.2,iteration:row.3,limit:row.4,selected:row.5}}
fn row(frame:Frame)->Row {(frame.target,frame.phase,frame.index,frame.iteration,frame.limit,frame.selected)}
fn error(message:String)->PyErr {NativeCursorError::new_err(message)}
#[pyclass(name="NativeProgramCursor",frozen)]
pub struct Owner {state:Mutex<Cursor<Object>>,progressing:std::sync::atomic::AtomicBool}
impl Owner {
    pub(crate) fn outcome(&self)->PyResult<(String,Option<String>)> {
        self.check_idle()?;
        let state=self.state.lock();
        Ok((state.status.clone(),state.error.clone()))
    }
    fn progress(&self)->PyResult<Progress<'_>> {
        self.progressing.compare_exchange(false,true,std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire)
            .map_err(|_|error("cursor is advancing an original dynamic boundary".into()))?;
        Ok(Progress(&self.progressing))
    }
    fn check_idle(&self)->PyResult<()> {
        if self.progressing.load(std::sync::atomic::Ordering::Acquire) {
            return Err(error("cursor is advancing an original dynamic boundary".into()));
        }
        Ok(())
    }
}
struct Progress<'a>(&'a std::sync::atomic::AtomicBool);
impl Drop for Progress<'_> {
    fn drop(&mut self) {self.0.store(false,std::sync::atomic::Ordering::Release);}
}
#[pymethods]
impl Owner {
    #[new]
    #[pyo3(signature=(frames,status,count,pending=None,error_message=None))]
    fn new(frames:Vec<Row>,status:String,count:u64,pending:Option<(String,String,String,Py<PyAny>)>,error_message:Option<String>)->PyResult<Self> {
        let pending=pending.map(|(id,node,operation,payload)|Pending {id,node,operation,payload:Arc::new(payload)});
        Ok(Self {state:Mutex::new(Cursor::new(frames.into_iter().map(frame).collect(),status,count,pending,error_message).map_err(error)?),progressing:std::sync::atomic::AtomicBool::new(false)})
    }
    #[getter] fn frames(&self)->Vec<Row> {self.state.lock().frames.clone().into_iter().map(row).collect()}
    #[getter] fn status(&self)->String {self.state.lock().status.clone()}
    #[getter] pub(crate) fn invocation_count(&self)->u64 {self.state.lock().count}
    #[getter] fn error(&self)->Option<String> {self.state.lock().error.clone()}
    #[getter] fn terminal(&self)->bool {self.state.lock().terminal()}
    #[getter] fn pending(&self,py:Python<'_>)->Option<Py<PyAny>> {
        let value=self.state.lock().pending.as_ref().map(|pending|pending.payload.clone());
        value.map(|value|value.clone_ref(py))
    }
    fn replace_top(&self,value:Row)->PyResult<()> {self.check_idle()?;self.state.lock().replace_top(frame(value)).map_err(error)}
    fn push(&self,target:String)->PyResult<()> {self.check_idle()?;self.state.lock().push(target).map_err(error)}
    fn pop(&self)->PyResult<Row> {self.check_idle()?;self.state.lock().pop().map(row).map_err(error)}
    fn suspend(&self)->PyResult<()> {self.check_idle()?;self.state.lock().suspend().map_err(error)}
    fn resume(&self)->PyResult<()> {self.check_idle()?;self.state.lock().resume().map_err(error)}
    fn prepare(&self,id:String,node:String,operation:String,payload:Py<PyAny>)->PyResult<()> {self.check_idle()?;
        let pending=Pending {id,node,operation,payload:Arc::new(payload)};
        let result=self.state.lock().prepare(&pending).map_err(error);result
    }
    #[pyo3(signature=(id,terminal=None))]
    fn complete(&self,id:&str,terminal:Option<&str>)->PyResult<()> {self.check_idle()?;
        let pending=self.state.lock().complete(id,terminal).map_err(error)?;drop(pending);Ok(())
    }
    fn fail(&self,message:String)->PyResult<()> {self.check_idle()?;let pending=self.state.lock().fail(message).map_err(error)?;drop(pending);Ok(())}
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        if let Some(pending)=&self.state.lock().pending {visit.call(pending.payload.as_ref())?;}Ok(())
    }
    fn __clear__(&self) {
        let pending=self.state.lock().fail("cursor projection cleared".into());drop(pending);
    }
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<Binding>()?;
    module.add_class::<Program>()?;
    module.add_class::<Owner>()?;module.add("NativeCursorError",module.py().get_type::<NativeCursorError>())
}

type Factories=(Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>);

/// Immutable executable binding. Request state and cursors remain in their
/// original owners, including when a caller resumes a serialized cursor.
#[pyclass(name="NativeProgramBinding",frozen)]
pub struct Binding {
    traversal:Py<Program>, codec:Py<crate::compute_identity::Codec>, bound:String,
    targets:Py<pyo3::types::PyDict>, inputs:Vec<Py<PyAny>>, factories:Factories,
    state_type:Py<PyAny>, cursor_type:Py<PyAny>, result_type:Py<PyAny>,
}
struct Projection {
    cursor:Py<Owner>,state:Py<crate::execution_state::Owner>,
    artifacts:Py<crate::owned_values::Owner>,rng:Py<crate::execution_state::NamedCounters>,
    parameters:Py<PyAny>,generation:Py<PyAny>,seed:Py<PyAny>,rows:usize,
}
impl Binding {
    fn project(&self,py:Python<'_>,state:&Bound<'_,PyAny>,cursor:&Bound<'_,PyAny>)->PyResult<Projection> {
        if !state.is_instance(self.state_type.bind(py))? {
            return Err(pyo3::exceptions::PyTypeError::new_err("state must be DiffusionRequestState"))
        }
        if !cursor.is_instance(self.cursor_type.bind(py))? {
            return Err(pyo3::exceptions::PyTypeError::new_err("cursor must be ProgramCursor"))
        }
        let artifacts=state.getattr("artifacts")?.getattr("_native")?.extract::<Py<crate::owned_values::Owner>>()?;
        self.traversal.borrow(py).validate_inputs(py,&artifacts.borrow(py),
            self.inputs.iter().map(|value|value.clone_ref(py)).collect())?;
        if cursor.getattr("bound_program_digest")?.extract::<String>()?!=self.bound {
            return Err(error("cursor belongs to a different bound program".into()))
        }
        let generation=state.getattr("request_generation")?;
        if !cursor.getattr("request_generation")?.eq(&generation)? {
            return Err(error("cursor belongs to a different request generation".into()))
        }
        let rng=state.getattr("rng")?;
        Ok(Projection {cursor:cursor.getattr("_native")?.extract()?,state:state.getattr("_native")?.extract()?,
            artifacts,rng:rng.getattr("_native")?.extract()?,parameters:state.getattr("parameters")?.unbind(),
            generation:generation.unbind(),seed:rng.getattr("base_seed")?.unbind(),rows:state.getattr("physical_rows")?.extract()?})
    }
    fn factories(&self,py:Python<'_>)->Factories {
        (self.factories.0.clone_ref(py),self.factories.1.clone_ref(py),self.factories.2.clone_ref(py),
         self.factories.3.clone_ref(py),self.factories.4.clone_ref(py),self.factories.5.clone_ref(py))
    }
}
#[pymethods]
impl Binding {
    #[new]
    fn new(traversal:Py<Program>,codec:Py<crate::compute_identity::Codec>,bound:String,
        targets:Py<pyo3::types::PyDict>,inputs:Vec<Py<PyAny>>,factories:Factories,
        state_type:Py<PyAny>,cursor_type:Py<PyAny>,result_type:Py<PyAny>)->Self {
        Self {traversal,codec,bound,targets,inputs,factories,state_type,cursor_type,result_type}
    }
    pub(crate) fn next(&self,py:Python<'_>,state:&Bound<'_,PyAny>,cursor:&Bound<'_,PyAny>)->PyResult<Option<Py<PyAny>>> {
        let p=self.project(py,state,cursor)?;
        let result=self.traversal.borrow(py).next_execution(py,&p.cursor.borrow(py),&p.state.borrow(py),
            &p.artifacts.borrow(py),&p.rng.borrow(py),&self.codec.borrow(py),p.parameters.bind(py),
            self.targets.bind(py),p.generation.bind(py),p.seed.bind(py),p.rows,&self.bound,self.factories(py));
        result
    }
    pub(crate) fn complete(&self,py:Python<'_>,state:&Bound<'_,PyAny>,cursor:&Bound<'_,PyAny>,
        invocation:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>)->PyResult<()> {
        let p=self.project(py,state,cursor)?;
        if !result.is_instance(self.result_type.bind(py))? {return Err(error("result must be an OperationResult".into()))}
        let completed=self.traversal.borrow(py).complete_execution(py,&p.cursor.borrow(py),&p.state.borrow(py),
            &p.artifacts.borrow(py),&p.rng.borrow(py),invocation,result,self.factories.0.bind(py),self.factories.1.bind(py));
        completed
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        visit.call(&self.traversal)?;visit.call(&self.codec)?;visit.call(&self.targets)?;
        for value in &self.inputs {visit.call(value)?;}
        visit.call(&self.factories.0)?;visit.call(&self.factories.1)?;visit.call(&self.factories.2)?;
        visit.call(&self.factories.3)?;visit.call(&self.factories.4)?;visit.call(&self.factories.5)?;
        visit.call(&self.state_type)?;visit.call(&self.cursor_type)?;visit.call(&self.result_type)
    }
}

use omni_flow_diffusion_v2::program_traversal::{Traversal,Region,Boundary};
#[pyclass(name="NativeProgramTraversal",frozen)]
pub struct Program {inner:Traversal,produced:std::collections::HashMap<String,Vec<String>>}
#[pymethods]
impl Program {
    #[new]
    #[pyo3(signature=(regions,outputs=None))]
    fn new(regions:Vec<(String,String,Vec<String>,Option<u64>)>,outputs:Option<std::collections::HashMap<String,Vec<String>>>)->PyResult<Self> {
        let inner=Traversal::new(regions.into_iter().map(|(id,kind,children,maximum)|Region {id,kind,children,maximum}).collect()).map_err(error)?;
        let produced=inner.produced_names(outputs.unwrap_or_default()).map_err(error)?;
        Ok(Self {inner,produced})
    }
    fn advance_execution(&self,py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,
        artifacts:&crate::owned_values::Owner,parameters:&Bound<'_,PyAny>,
        regions:&Bound<'_,pyo3::types::PyDict>,artifact_type:&Bound<'_,PyAny>,frozen_type:&Bound<'_,PyAny>)->PyResult<Option<String>> {
        let _progress=cursor.progress()?;
        advance_execution_inner(self,py,cursor,state,artifacts,parameters,regions,artifact_type,frozen_type)
    }
    fn complete_execution(&self,py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,
        artifacts:&crate::owned_values::Owner,rng:&crate::execution_state::NamedCounters,
        invocation:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>,artifact_type:&Bound<'_,PyAny>,frozen_type:&Bound<'_,PyAny>)->PyResult<()> {
        complete_execution(py,cursor,state,artifacts,rng,invocation,result,artifact_type,frozen_type)
    }
    fn project_invocation(&self,py:Python<'_>,cursor:&Owner,artifacts:&crate::owned_values::Owner,
        generation:Py<PyAny>,node:&Bound<'_,PyAny>,reservations:Py<PyAny>,id:String,
        factories:(Py<PyAny>,Py<PyAny>,Py<PyAny>))->PyResult<Py<PyAny>> {
        let _progress=cursor.progress()?;
        project_invocation_inner(self,py,cursor,artifacts,generation,node,reservations,id,factories)
    }
    fn prepare_pending(&self,py:Python<'_>,cursor:&Owner,rng:&crate::execution_state::NamedCounters,
        codec:&crate::compute_identity::Codec,generation:&Bound<'_,PyAny>,seed:&Bound<'_,PyAny>,rows:usize,
        node:&Bound<'_,PyAny>,bound:&str,pending_type:&Bound<'_,PyAny>,reservation_type:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let _progress=cursor.progress()?;
        prepare_pending_inner(py,cursor,rng,codec,generation,seed,rows,node,bound,pending_type,reservation_type)
    }
    fn next_execution(&self,py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,
        artifacts:&crate::owned_values::Owner,rng:&crate::execution_state::NamedCounters,
        codec:&crate::compute_identity::Codec,parameters:&Bound<'_,PyAny>,regions:&Bound<'_,pyo3::types::PyDict>,
        generation:&Bound<'_,PyAny>,seed:&Bound<'_,PyAny>,rows:usize,bound:&str,
        factories:(Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>))->PyResult<Option<Py<PyAny>>> {
        next_execution(self,py,cursor,state,artifacts,rng,codec,parameters,regions,generation,seed,rows,bound,factories)
    }
    #[pyo3(signature=(cursor,state,artifacts,rng,codec,parameters,regions,generation,seed,rows,bound,factories,handlers,result_type,input_specs,identity_dtos,max_operations))]
    fn execute_reference(&self,py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,
        artifacts:&crate::owned_values::Owner,rng:&crate::execution_state::NamedCounters,
        codec:&crate::compute_identity::Codec,parameters:&Bound<'_,PyAny>,regions:&Bound<'_,pyo3::types::PyDict>,
        generation:&Bound<'_,PyAny>,seed:&Bound<'_,PyAny>,rows:usize,bound:&str,
        factories:(Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>),
        handlers:&Bound<'_,pyo3::types::PyDict>,result_type:&Bound<'_,PyAny>,input_specs:Vec<Py<PyAny>>,
        identity_dtos:(Py<PyAny>,Py<PyAny>),max_operations:Option<usize>)->PyResult<()> {
        // The reference API retains its synchronous numerical handler contract.
        // Only supplied business handlers execute Python; traversal, handler
        // selection, completion and deterministic suspension execute here.
        let validate_identity=||->PyResult<()> {
            let projected=identity_dtos.0.bind(py);
            if projected.getattr("bound_program_digest")?.extract::<String>()? != bound {
                return Err(error("cursor belongs to a different bound program".into()))
            }
            if !projected.getattr("request_generation")?.eq(identity_dtos.1.getattr(py,"request_generation")?.bind(py))? {
                return Err(error("cursor belongs to a different request generation".into()))
            } Ok(())
        };
        let mut completed=0;
        while !cursor.terminal() {
            self.validate_inputs(py,artifacts,input_specs.iter().map(|spec|spec.clone_ref(py)).collect())?;
            validate_identity()?;
            let invocation=next_execution(self,py,cursor,state,artifacts,rng,codec,parameters,regions,generation,seed,rows,bound,
                (factories.0.clone_ref(py),factories.1.clone_ref(py),factories.2.clone_ref(py),
                 factories.3.clone_ref(py),factories.4.clone_ref(py),factories.5.clone_ref(py)))?;
            let Some(invocation)=invocation else {
                if !cursor.terminal() {return Err(error("compiled program ended without terminal".into()))} break;
            };
            let context=invocation.getattr(py,"context")?;
            let operation=context.getattr(py,"operation")?;
            let kind=operation.getattr(py,"kind")?.extract::<String>(py)?;
            let result=if kind.starts_with("system.") {
                result_type.call1((pyo3::types::PyTuple::empty(py),operation.getattr(py,"effects")?))?
            }else {
                let version=operation.getattr(py,"version")?.extract::<String>(py)?;
                let handler=handlers.get_item((&kind,&version))?.ok_or_else(||error(format!("no handler for {kind}@{version}")))?;
                let result=handler.call1((context,))?;
                if !result.is_instance(result_type)? {return Err(error(format!("handler {kind} returned a non-OperationResult")))} result
            };
            self.validate_inputs(py,artifacts,input_specs.iter().map(|spec|spec.clone_ref(py)).collect())?;
            validate_identity()?;
            complete_execution(py,cursor,state,artifacts,rng,invocation.bind(py),&result,factories.0.bind(py),factories.1.bind(py))?;
            completed+=1;
            if max_operations.is_some_and(|limit|completed>=limit) && !cursor.terminal() {
                cursor.suspend()?;
                state.append_trace("cursor.suspended".into(),None,None,factories.1.bind(py).call0()?.unbind())?;
                break;
            }
        } Ok(())
    }
    fn validate_inputs(&self,py:Python<'_>,artifacts:&crate::owned_values::Owner,specs:Vec<Py<PyAny>>)->PyResult<()> {
        for spec in specs {
            let name:String=spec.getattr(py,"name")?.extract(py)?;
            let value=artifact(py,artifacts,&name)?;
            if !schema(spec.bind(py))?.bind(py).eq(schema(value.getattr(py,"spec")?.bind(py))?.bind(py))? {
                return Err(error(format!("program input schema mismatch: {name}")));
            }
        }
        Ok(())
    }
    fn fail_execution(&self,py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,message:String,frozen_type:&Bound<'_,PyAny>)->PyResult<()> {
        let _progress=cursor.progress()?;
        if cursor.terminal() {return Ok(())}
        state.rollback_transactions();
        if state.terminal().is_none() {state.mark_terminal("failed",Some(message.clone()))?;}
        let pending=cursor.state.lock().fail(message.clone()).map_err(error)?;
        drop(pending);
        let details=pyo3::types::PyDict::new(py);details.set_item("error",message)?;
        state.append_trace("request.failed".into(),None,None,frozen_type.call1((details,))?.unbind())?;
        Ok(())
    }
    fn produced_names(&self,target:&str)->PyResult<Vec<String>> {
        self.produced.get(target).cloned().ok_or_else(||error("unknown program target".into()))
    }
    fn advance(&self,cursor:&Owner)->PyResult<(String,Option<String>,Option<Row>)> {
        cursor.check_idle()?;
        Ok(match self.inner.advance(&mut *cursor.state.lock()).map_err(error)? {
            Boundary::Operation(id)=>("operation".into(),Some(id),None),
            Boundary::Dynamic(frame)=>("dynamic".into(),Some(frame.target.clone()),Some(row(frame))),
            Boundary::End=>("end".into(),None,None),
        })
    }
    fn dynamic_action(&self,value:Row)->PyResult<String> {self.inner.dynamic_action(&frame(value)).map(str::to_owned).map_err(error)}
    fn validate_limit(&self,value:Row,limit:u64)->PyResult<()> {self.inner.validate_limit(&frame(value),limit).map_err(error)}
    #[pyo3(signature=(cursor,expected,limit=None,selection=None))]
    fn complete_dynamic(&self,cursor:&Owner,expected:Row,limit:Option<u64>,selection:Option<(String,String)>)->PyResult<()> {
        cursor.check_idle()?;
        self.inner.complete_dynamic(&mut *cursor.state.lock(),&frame(expected),limit,selection).map_err(error)
    }
}

include!("program_dynamic.rs");
