use std::sync::Arc;
use parking_lot::Mutex;
use pyo3::{prelude::*,class::gc::{PyVisit,PyTraverseError}};
use omni_flow_diffusion_v2::owned_values::OwnedValues;
pyo3::create_exception!(omni_flow_data_flow_v2_native,NativeOwnedValuesError,pyo3::exceptions::PyRuntimeError);
#[pyclass(name="NativeOwnedValues",frozen)]
pub struct Owner {state:Mutex<OwnedValues<Arc<Py<PyAny>>>>}
impl Owner {
    /// Borrowed payload snapshots never hold the registry lock while invoking
    /// a payload or another native owner. No second membership index is kept.
    pub(crate) fn snapshot(&self)->Vec<Arc<Py<PyAny>>> {
        self.state.lock().values().into_iter().cloned().collect()
    }
    pub(crate) fn snapshot_except(&self,key:&str)->Vec<Arc<Py<PyAny>>> {
        self.state.lock().items().into_iter().filter(|(id,_)|*id!=key)
            .map(|(_,value)|value.clone()).collect()
    }
}
#[pymethods]
impl Owner {
    #[new] fn new()->Self {Self {state:Mutex::new(OwnedValues::default())}}
    #[getter] fn draining(&self)->bool {self.state.lock().draining()}
    fn begin_drain(&self) {self.state.lock().begin_drain();}
    fn contains(&self,key:&str)->bool {self.state.lock().contains(key)}
    fn __contains__(&self,key:&str)->bool {self.contains(key)}
    fn __len__(&self)->usize {self.state.lock().len()}
    fn __getitem__(&self,py:Python<'_>,key:&str)->PyResult<Py<PyAny>> {
        self.get(py,key).ok_or_else(||pyo3::exceptions::PyKeyError::new_err(key.to_owned()))
    }
    fn __setitem__(&self,key:String,value:Py<PyAny>)->PyResult<()> {self.insert(key.clone(),key,value)}
    fn __delitem__(&self,key:&str)->PyResult<()> {
        let value=self.state.lock().remove(key);
        if value.is_none() {return Err(pyo3::exceptions::PyKeyError::new_err(key.to_owned()));}
        drop(value);Ok(())
    }
    fn insert(&self,key:String,group:String,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let result=self.state.lock().insert(key,group,&value).map_err(NativeOwnedValuesError::new_err);result
    }
    fn replace(&self,key:String,value:Py<PyAny>)->PyResult<()> {
        let value=Arc::new(value);
        let old=self.state.lock().replace(key.clone(),key,&value).map_err(NativeOwnedValuesError::new_err)?;
        drop(old);Ok(())
    }
    fn keys(&self)->Vec<String> {self.state.lock().items().into_iter().map(|(key,_)|key.to_owned()).collect()}
    pub(crate) fn clear_values(&self) {let values=self.state.lock().clear_values();drop(values);}
    pub(crate) fn get(&self,py:Python<'_>,key:&str)->Option<Py<PyAny>> {
        let value=self.state.lock().get(key).cloned();value.map(|value|value.clone_ref(py))
    }
    fn values(&self,py:Python<'_>)->Vec<Py<PyAny>> {
        let values=self.snapshot();
        values.into_iter().map(|value|value.clone_ref(py)).collect()
    }
    fn items(&self,py:Python<'_>)->Vec<(String,Py<PyAny>)> {
        let values=self.state.lock().items().into_iter().map(|(key,value)|(key.to_owned(),value.clone())).collect::<Vec<_>>();
        values.into_iter().map(|(key,value)|(key,value.clone_ref(py))).collect()
    }
    pub(crate) fn remove(&self,py:Python<'_>,key:&str)->Option<Py<PyAny>> {
        let value=self.state.lock().remove(key);value.map(|value|value.clone_ref(py))
    }
    fn remove_group(&self,group:&str)->usize {
        let values=self.state.lock().remove_group(group);let count=values.len();drop(values);count
    }
    fn discard_many(&self,keys:Vec<String>)->usize {
        let removed={let mut state=self.state.lock();
            keys.into_iter().filter_map(|key|state.remove(&key)).collect::<Vec<_>>()};
        let count=removed.len();drop(removed);count
    }
    pub(crate) fn update_atomic(&self,values:Vec<(String,Py<PyAny>)>,remove:Vec<String>,replace:bool)->PyResult<()> {
        let values=values.into_iter().map(|(key,value)|(key,Arc::new(value))).collect::<Vec<_>>();
        let previous=self.state.lock().update_atomic(&values,&remove,replace)
            .map_err(NativeOwnedValuesError::new_err)?;
        drop(previous);Ok(())
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        for value in self.state.lock().values() {visit.call(value.as_ref())?;}Ok(())
    }
    fn __clear__(&self) {let values=self.state.lock().clear();drop(values);}
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<Owner>()?;
    module.add("NativeOwnedValuesError",module.py().get_type::<NativeOwnedValuesError>())
}
