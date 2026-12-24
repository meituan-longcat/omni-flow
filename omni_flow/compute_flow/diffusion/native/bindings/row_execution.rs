//! Serial leaf-row scheduling over the existing physical batch owner.
//! This cursor replaces Python loop state; it is not a resource or IO owner.
use pyo3::{prelude::*,types::{PyDict,PyTuple},class::gc::{PyVisit,PyTraverseError}};
use std::collections::HashMap;
use crate::{abort_state::Abort,batch_lifecycle::Owner,compute_orchestration::{
    NativeOrchestrationError,compute_fence,forward_result,validate_batched_forward_result_native}};

fn error(message:&str)->PyErr {NativeOrchestrationError::new_err(message.to_owned())}
struct Request {
    plan:Py<PyAny>,generation:Py<PyAny>,digest:String,abort:Abort,
    handler:Py<PyAny>,rows:Vec<Py<PyAny>>,
}
struct Cursor {
    batch:Py<PyAny>,owner:Py<Owner>,types:Py<PyTuple>,backend:String,binding:String,
    requests:Vec<Request>,request:usize,row:usize,pending:bool,finished:bool,
    rows:Vec<Py<PyAny>>,completed:Vec<Py<PyAny>>,aborted:Vec<Py<PyAny>>,row_count:usize,
}
#[pyclass(name="NativeRowExecution")]
struct RowExecution {cursor:Option<Cursor>}
impl Cursor {
    fn cancelled(&self,py:Python<'_>)->bool {
        let request=&self.requests[self.request];
        let requested=request.abort.state.lock().request.is_some();
        requested || self.owner.borrow(py).is_aborted(&request.digest)
    }
    fn skip(&mut self,py:Python<'_>) {
        self.aborted.push(self.requests[self.request].generation.clone_ref(py));
        self.rows.clear();self.request+=1;self.row=0;
    }
    fn finish_request(&mut self,py:Python<'_>)->PyResult<()> {
        let plan=self.requests[self.request].plan.bind(py);
        let types=self.types.bind(py);
        let metadata=PyDict::new(py);
        metadata.set_item("binding_mode",&self.binding)?;
        metadata.set_item("backend_id",&self.backend)?;
        metadata.set_item("row_count",self.rows.len())?;
        let result=types.get_item(1)?.call1((plan.getattr("plan_id")?,
            PyTuple::new(py,self.rows.iter().map(|row|row.bind(py)))?,
            compute_fence(py,&types.get_item(3)?,"diffusion-v2/reference-fence","forward:",
                plan.getattr("digest")?.extract()?,&self.backend)?,
            types.get_item(4)?.call1((metadata,))?))?;
        // Reject invalid output before running a peer request, as before.
        forward_result(py,plan,&result,&types.get_item(5)?)?;
        self.completed.push(result.unbind());self.row_count+=self.rows.len();
        self.rows.clear();self.request+=1;self.row=0;Ok(())
    }
    fn result(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let batch=self.batch.bind(py);let types=self.types.bind(py);
        let metadata=PyDict::new(py);
        metadata.set_item("binding_mode",&self.binding)?;
        metadata.set_item("request_count",self.requests.len())?;
        metadata.set_item("completed_requests",self.completed.len())?;
        metadata.set_item("aborted_requests",self.aborted.len())?;
        metadata.set_item("row_count",self.row_count)?;
        let result=types.get_item(2)?.call1((batch.getattr("batch_id")?,
            PyTuple::new(py,self.completed.iter().map(|value|value.bind(py)))?,
            PyTuple::new(py,self.aborted.iter().map(|value|value.bind(py)))?,
            compute_fence(py,&types.get_item(3)?,"diffusion-v2/reference-batch-fence","forward-batch:",
                batch.getattr("digest")?.extract()?,&self.backend)?,
            types.get_item(4)?.call1((metadata,))?))?;
        validate_batched_forward_result_native(py,batch,&result,&types.get_item(5)?)?;
        Ok(result.unbind())
    }
    fn advance(&mut self,py:Python<'_>,output:Py<PyAny>)->PyResult<(bool,Py<PyAny>)> {
        if self.finished {return Err(error("row execution is already complete"));}
        if self.pending {
            self.pending=false;
            if self.cancelled(py) {self.skip(py);} else {
                let row=self.requests[self.request].rows[self.row].bind(py);
                let values=output.bind(py).try_iter()?.collect::<PyResult<Vec<_>>>()?;
                self.rows.push(self.types.bind(py).get_item(0)?.call1((row.getattr("row_key")?,
                    PyTuple::new(py,values)?))?.unbind());
                self.row+=1;
            }
        }
        while self.request<self.requests.len() {
            if self.row==self.requests[self.request].rows.len() {self.finish_request(py)?;continue;}
            if self.cancelled(py) {self.skip(py);continue;}
            let request=&self.requests[self.request];
            let args=PyTuple::new(py,[request.rows[self.row].bind(py),request.plan.bind(py)])?;
            let call=PyTuple::new(py,[request.handler.bind(py),args.as_any()])?.into_any().unbind();
            self.pending=true;return Ok((false,call));
        }
        let result=self.result(py)?;self.finished=true;Ok((true,result))
    }
}
#[pymethods]
impl RowExecution {
    fn advance(&mut self,py:Python<'_>,output:Py<PyAny>)->PyResult<(bool,Py<PyAny>)> {
        self.cursor.as_mut().ok_or_else(||error("row execution was cleared"))?.advance(py,output)
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        if let Some(cursor)=&self.cursor {
            visit.call(&cursor.batch)?;visit.call(&cursor.owner)?;visit.call(&cursor.types)?;
            for request in &cursor.requests {
                visit.call(&request.plan)?;visit.call(&request.generation)?;visit.call(&request.handler)?;
                for row in &request.rows {visit.call(row)?;}
            }
            for value in cursor.rows.iter().chain(&cursor.completed).chain(&cursor.aborted) {visit.call(value)?;}
        }Ok(())
    }
    fn __clear__(&mut self) {self.cursor=None;}
}
#[pyfunction]
fn prepare_row_execution(py:Python<'_>,batch:Py<PyAny>,tokens:&Bound<'_,PyTuple>,owner:Py<Owner>,
    handlers:&Bound<'_,PyDict>,backend:String,binding:String,types:Py<PyTuple>)->PyResult<(Py<RowExecution>,u64)> {
    let mut indexed=HashMap::new();
    for token in tokens.iter() {
        let digest=token.getattr("request_generation")?.getattr("digest")?.extract::<String>()?;
        let abort=token.getattr("_native")?.extract::<PyRef<'_,Abort>>()?.clone();
        if indexed.insert(digest,abort).is_some() {return Err(error("abort tokens contain duplicate requests"));}
    }
    let mut requests=Vec::new();let mut generations=Vec::new();
    for plan in batch.bind(py).getattr("plans")?.try_iter()? {
        let plan=plan?;let generation=plan.getattr("request_generation")?;
        let digest=generation.getattr("digest")?.extract::<String>()?;
        let abort=indexed.remove(&digest).ok_or_else(||error("abort tokens must exactly cover batched request generations"))?;
        let handler=handlers.get_item(plan.getattr("plan_id")?)?.ok_or_else(||error("missing validated leaf handler"))?.unbind();
        let rows=plan.getattr("rows")?.try_iter()?.map(|row|Ok(row?.unbind())).collect::<PyResult<Vec<_>>>()?;
        generations.push(digest.clone());
        requests.push(Request {plan:plan.unbind(),generation:generation.unbind(),digest,abort,handler,rows});
    }
    if !indexed.is_empty() {return Err(error("abort tokens must exactly cover batched request generations"));}
    let id=batch.bind(py).getattr("batch_id")?.extract::<String>()?;
    let cursor=Py::new(py,RowExecution {cursor:Some(Cursor {batch,owner:owner.clone_ref(py),types,backend,binding,
        requests,request:0,row:0,pending:false,finished:false,rows:Vec::new(),completed:Vec::new(),aborted:Vec::new(),row_count:0})})?;
    let ticket=owner.borrow(py).begin(id,generations)?;
    Ok((cursor,ticket))
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<RowExecution>()?;
    module.add_function(wrap_pyfunction!(prepare_row_execution,module)?)
}
