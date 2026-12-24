//! Native abort state and registry; optional actual business overrides run
//! outside native locks. Default cancellation never calls back into Python.
use omni_native_runtime::abort::{State,Request};
use parking_lot::Mutex;
use pyo3::{prelude::*,types::PyDict,class::gc::{PyVisit,PyTraverseError}};
use std::{sync::Arc,collections::HashMap};
pyo3::create_exception!(omni_flow_data_flow_v2_native,NativeAbortError,pyo3::exceptions::PyValueError);
fn error(value:String)->PyErr {NativeAbortError::new_err(value)}
#[pyclass(name="NativeAbortState",frozen)]
#[derive(Clone)]
pub struct Abort { pub(crate) state:Arc<Mutex<State>> }
#[pymethods]
impl Abort {
    #[new] #[pyo3(signature=(deadline=None))]
    fn new(deadline:Option<u64>)->Self {Self {state:Arc::new(Mutex::new(State::new(deadline)))}}
    #[getter] fn request(&self)->Option<(String,u64,String)> {
        self.state.lock().request.as_ref().map(|r|(r.reason.clone(),r.observed,r.detail.clone()))
    }
    #[getter] fn requested(&self)->bool {self.state.lock().request.is_some()}
    fn request_abort(&self,reason:String,observed:u64,detail:String)->bool {self.state.lock().request(Request {reason,observed,detail})}
    fn check_deadline(&self,now:u64)->bool {self.state.lock().check_deadline(now)}
    pub(crate) fn enter(&self,id:String)->PyResult<()> {self.state.lock().enter(id).map_err(error)}
    pub(crate) fn leave(&self,id:&str)->PyResult<()> {self.state.lock().leave(id).map_err(error)}
    fn begin(&self,signature:String,participants:Vec<u64>)->PyResult<()> {self.state.lock().begin(signature,participants).map_err(error)}
    fn acknowledge(&self,signature:&str,rank:u64)->PyResult<bool> {self.state.lock().acknowledge(signature,rank).map_err(error)}
    fn end(&self,signature:&str)->PyResult<()> {self.state.lock().end(signature).map_err(error)}
    #[getter] fn can_cleanup(&self)->bool {self.state.lock().can_cleanup()}
    fn snapshot(&self)->(Option<(String,u64,String)>,Vec<String>,Option<(String,Vec<u64>,Vec<u64>,bool)>) {
        let state=self.state.lock();
        (state.request.as_ref().map(|r|(r.reason.clone(),r.observed,r.detail.clone())),
         state.unsafe_sections.iter().cloned().collect(),state.collective.as_ref().map(|c|
         (c.signature.clone(),c.participants.clone(),c.acknowledged.iter().copied().collect(),c.converged())))
    }
}
type Key=(String,String);
#[derive(Clone)]
struct Entry {token:Arc<Py<PyAny>>,native:Option<Abort>,callback:Option<Arc<Py<PyAny>>>}
impl Entry {
    fn cancel(&self,py:Python<'_>,reason:&Bound<'_,PyAny>,observed:u64,detail:&str)->PyResult<bool> {
        if let Some(callback)=&self.callback {
            let kwargs=PyDict::new(py);kwargs.set_item("observed_ns",observed)?;kwargs.set_item("detail",detail)?;
            callback.bind(py).call((reason,),Some(&kwargs))?.extract()
        }else{Ok(self.native.as_ref().expect("registered native abort").request_abort(reason.extract()?,observed,detail.into()))}
    }
}
#[pyclass(name="NativeAbortRegistry",frozen)]
pub struct Registry {entries:Mutex<HashMap<Key,Entry>>}
#[pymethods]
impl Registry {
    #[new] fn new()->Self {Self {entries:Mutex::new(HashMap::new())}}
    #[pyo3(signature=(key,token,native=None,callback=None))]
    fn begin(&self,key:Key,token:Py<PyAny>,native:Option<&Abort>,callback:Option<Py<PyAny>>)->PyResult<()> {
        let entry=Entry {token:Arc::new(token),native:native.cloned(),callback:callback.map(Arc::new)};
        if entry.native.is_none() && entry.callback.is_none() {return Err(error("abort token lacks native state or business callback".into()));}
        let mut entries=self.entries.lock();
        if entries.contains_key(&key) {drop(entries);return Err(error("duplicate active request key in component abort registry".into()));}
        entries.insert(key,entry);Ok(())
    }
    fn token(&self,py:Python<'_>,key:Key)->Option<Py<PyAny>> {
        let entry=self.entries.lock().get(&key).cloned();entry.map(|entry|entry.token.clone_ref(py))
    }
    fn finish(&self,key:Key,token:&Bound<'_,PyAny>)->bool {
        let removed={let mut entries=self.entries.lock();
            if !entries.get(&key).is_some_and(|entry|entry.token.as_ptr()==token.as_ptr()) {return false;}
            entries.remove(&key)};
        drop(removed);true
    }
    fn cancel(&self,py:Python<'_>,key:Key,reason:&Bound<'_,PyAny>,observed:u64,detail:&str)->PyResult<bool> {
        let entry=self.entries.lock().get(&key).cloned();
        entry.map_or(Ok(false),|entry|entry.cancel(py,reason,observed,detail))
    }
    fn abort_all(&self,py:Python<'_>,reason:&Bound<'_,PyAny>,observed:u64,detail:&str)->PyResult<usize> {
        let entries:Vec<_>=self.entries.lock().values().cloned().collect();let mut changed=0;
        for entry in entries {changed+=usize::from(entry.cancel(py,reason,observed,detail)?);}Ok(changed)
    }
    #[getter] fn active_count(&self)->usize {self.entries.lock().len()}
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        for entry in self.entries.lock().values() {
            visit.call(entry.token.as_ref())?;if let Some(callback)=&entry.callback {visit.call(callback.as_ref())?;}
        }Ok(())
    }
    fn __clear__(&self) {let entries=std::mem::take(&mut *self.entries.lock());drop(entries);}
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<Abort>()?;module.add_class::<Registry>()?;
    module.add("NativeAbortError",module.py().get_type::<NativeAbortError>())
}
