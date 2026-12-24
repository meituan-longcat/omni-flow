//! Thin DTO projection over the shared Rust output owner.
use omni_flow_diffusion_v2::output_buffer::{Batch, Buffer, Frame, Request};
use parking_lot::Mutex;
use pyo3::{prelude::*, class::gc::{PyVisit, PyTraverseError}};
use std::{collections::HashSet,sync::Arc};
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeOutputStreamError, pyo3::exceptions::PyValueError);
type Object=Arc<Py<PyAny>>;
#[pyclass(name="NativeOutputBuffer",frozen)]
pub struct Output { state:Mutex<Buffer<Object>> }
fn error(value:&str)->PyErr {NativeOutputStreamError::new_err(value.to_owned())}
fn payloads(py:Python<'_>,frames:Vec<Frame<Object>>)->Vec<Py<PyAny>> {frames.into_iter().map(|frame|frame.payload.clone_ref(py)).collect()}
impl Output {
    fn publish_frame(&self,py:Python<'_>,frame:Frame<Object>,producer:Option<&crate::request_lifecycle::Resources>)
        ->PyResult<(String,Vec<Py<PyAny>>)> {
        let mut released=Vec::new();
        let (status,displaced)={
            let mut ledger=producer.map(|owner|owner.state.lock());
            if let Some(ledger)=ledger.as_ref() {
                for id in &frame.handles {ledger.validate_output_transfer(id).map_err(|message|error(&message))?;}
            }
            let result=self.state.lock().publish(&frame).map_err(error)?;
            if result.0!="backpressured" {
                if let Some(ledger)=ledger.as_mut() {
                    for id in &frame.handles {
                        released.push(ledger.transition(id,"transferred").expect("validated transfer under original ledger lock"));
                    }
                }
            }
            result
        };
        drop(released);
        Ok((status.into(),payloads(py,displaced)))
    }
}
#[pymethods]
impl Output {
    #[new]
    fn new(request:Request,max_frames:usize,max_bytes:usize,coalesce:bool)->PyResult<Self> {
        Ok(Self {state:Mutex::new(Buffer::new(request,max_frames,max_bytes,coalesce).map_err(error)?)})
    }
    #[getter] pub(crate) fn retained_frames(&self)->usize {self.state.lock().retained_frames()}
    #[getter] fn retained_bytes(&self)->usize {self.state.lock().retained_bytes()}
    #[getter] pub(crate) fn backpressured(&self)->bool {self.state.lock().backpressured()}
    #[pyo3(signature=(request,id,sequence,kind,output,chunk,expires,payload,producer=None))]
    fn publish_output(&self,py:Python<'_>,request:Request,id:String,sequence:u64,kind:String,output:String,
        chunk:Option<u64>,expires:Option<u64>,payload:Py<PyAny>,producer:Option<&crate::request_lifecycle::Resources>)
        ->PyResult<(String,Vec<Py<PyAny>>)> {
        let rows=crate::request_lifecycle::frame_handles(payload.bind(py))?;
        let mut handles=HashSet::new();
        let mut bytes=0usize;
        for (id,value) in rows {
            let size=value.bind(py).getattr("nbytes")?.extract::<Option<usize>>()?.unwrap_or(0);
            bytes=bytes.checked_add(size).ok_or_else(||error("output byte size overflow"))?;
            handles.insert(id);
        }
        self.publish(py,request,id,sequence,kind,output,chunk,bytes,expires,handles,payload,producer)
    }
    #[pyo3(signature=(request,id,sequence,kind,output,chunk,bytes,expires,handles,payload,producer=None))]
    fn publish(&self,py:Python<'_>,request:Request,id:String,sequence:u64,kind:String,output:String,
        chunk:Option<u64>,bytes:usize,expires:Option<u64>,handles:HashSet<String>,payload:Py<PyAny>,producer:Option<&crate::request_lifecycle::Resources>)
        ->PyResult<(String,Vec<Py<PyAny>>)> {
        let frame=Frame {request,id,sequence,kind,output,chunk,bytes,expires,handles,payload:Arc::new(payload)};
        self.publish_frame(py,frame,producer)
    }
    fn pop(&self,py:Python<'_>)->Option<Py<PyAny>> {
        let value=self.state.lock().pop();value.map(|value|value.clone_ref(py))
    }
    fn take_for_projection(&self,py:Python<'_>)->Option<Py<PyAny>> {
        let frame=self.state.lock().take_for_projection();
        frame.map(|frame|frame.payload.clone_ref(py))
    }
    fn acknowledge(&self,py:Python<'_>,id:&str)->PyResult<Py<PyAny>> {
        let result=self.state.lock().acknowledge(id);Ok(result.map_err(error)?.payload.clone_ref(py))
    }
    fn expire(&self,py:Python<'_>,now:u64)->Vec<Py<PyAny>> {
        let frames=self.state.lock().expire(now);payloads(py,frames)
    }
    fn disconnect(&self,py:Python<'_>)->Vec<Py<PyAny>> {
        let frames=self.state.lock().disconnect();payloads(py,frames)
    }
    fn disconnect_and_release(&self,py:Python<'_>,ledger:&crate::request_lifecycle::Resources,
        sink:&Bound<'_,PyAny>)->PyResult<Vec<Py<PyAny>>> {
        let frames=self.disconnect(py);
        let references=pyo3::types::PyTuple::new(py,frames.iter().map(|frame|frame.bind(py)))?;
        let failures=ledger.release_output_frames(py,references.as_any(),sink,"disconnected")?;
        if !failures.is_empty() {return Err(PyErr::from_value(py.import("builtins")?.getattr("BaseExceptionGroup")?
            .call1(("output release failed",failures))?))}
        Ok(frames)
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        for frame in self.state.lock().frames() {visit.call(frame.payload.as_ref())?;}Ok(())
    }
    fn __clear__(&self) {let frames=self.state.lock().disconnect();drop(frames);}
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<OutputBatch>()?;
    module.add_class::<Output>()?;module.add("NativeOutputStreamError",module.py().get_type::<NativeOutputStreamError>())
}

fn project_frame(py:Python<'_>,payload:Py<PyAny>)->PyResult<Frame<Object>> {
    let value=payload.bind(py);
    let generation=value.getattr("request_generation")?;
    let key=generation.getattr("request_key")?;
    let request=(key.getattr("session_id")?.extract()?,key.getattr("gc_id")?.extract()?,
        generation.getattr("generation")?.str()?.to_str()?.to_owned());
    let mut handles=HashSet::new();let mut bytes=0usize;
    for (id,handle) in crate::request_lifecycle::frame_handles(value)? {
        let size=handle.bind(py).getattr("nbytes")?.extract::<Option<usize>>()?.unwrap_or(0);
        bytes=bytes.checked_add(size).ok_or_else(||error("output byte size overflow"))?;
        handles.insert(id);
    }
    Ok(Frame {request,id:value.getattr("frame_id")?.extract()?,sequence:value.getattr("sequence")?.extract()?,
        kind:value.getattr("kind")?.getattr("value")?.extract()?,output:value.getattr("output_id")?.extract()?,
        chunk:value.getattr("chunk_index")?.extract()?,bytes,expires:value.getattr("expires_at_ns")?.extract()?,
        handles,payload:Arc::new(payload)})
}

#[pyclass(name="NativeOutputBatch",frozen)]
pub struct OutputBatch {
    state:Mutex<Option<Batch<Object>>>,
    progressing:std::sync::atomic::AtomicBool,
}
struct BatchProgress<'a>(&'a std::sync::atomic::AtomicBool);
impl Drop for BatchProgress<'_> {
    fn drop(&mut self) {self.0.store(false,std::sync::atomic::Ordering::Release);}
}
#[pymethods]
impl OutputBatch {
    #[new]
    pub(crate) fn new(py:Python<'_>,request:Request,start:u64,frames:Vec<Py<PyAny>>)->PyResult<Self> {
        let frames=frames.into_iter().map(|frame|project_frame(py,frame)).collect::<PyResult<Vec<_>>>()?;
        Ok(Self {state:Mutex::new(Some(Batch::new(&request,start,frames).map_err(error)?)),
            progressing:std::sync::atomic::AtomicBool::new(false)})
    }
    #[getter]
    pub(crate) fn sequence(&self)->PyResult<u64> {
        Ok(self.state.lock().as_ref().ok_or_else(||error("output batch cleared"))?.sequence())
    }
    pub(crate) fn flush(&self,py:Python<'_>,output:&Output,producer:&crate::request_lifecycle::Resources,
        releases:&crate::request_lifecycle::Resources,sink:&Bound<'_,PyAny>)->PyResult<(bool,Vec<Py<PyAny>>)> {
        self.progressing.compare_exchange(false,true,std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire).map_err(|_|error("output batch is already progressing"))?;
        let _progress=BatchProgress(&self.progressing);
        loop {
            let frame=self.state.lock().as_ref().ok_or_else(||error("output batch cleared"))?.next().cloned();
            let Some(frame)=frame else {return Ok((true,Vec::new()))};
            let (status,displaced)=output.publish_frame(py,frame,Some(producer))?;
            if status=="backpressured" {return Ok((false,Vec::new()))}
            // Acceptance is durable before business cleanup can fail or reenter.
            self.state.lock().as_mut().ok_or_else(||error("output batch cleared"))?.accept().map_err(error)?;
            let displaced=pyo3::types::PyTuple::new(py,displaced)?;
            let errors=releases.release_output_frames(py,displaced.as_any(),sink,&status)?;
            if !errors.is_empty() {return Ok((false,errors))}
        }
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        if let Some(batch)=self.state.lock().as_ref() {
            for frame in batch.frames() {visit.call(frame.payload.as_ref())?;}
        }
        Ok(())
    }
    fn __clear__(&self) {let batch=self.state.lock().take();drop(batch);}
}
