use std::sync::Arc;
use parking_lot::Mutex;
use pyo3::{prelude::*,class::gc::{PyVisit,PyTraverseError}};
use omni_flow_diffusion_v2::execution_state::Execution;
pyo3::create_exception!(omni_flow_data_flow_v2_native,NativeExecutionStateError,pyo3::exceptions::PyValueError);
fn error(message:String)->PyErr {NativeExecutionStateError::new_err(message)}
#[pyclass(name="NativeExecutionState",frozen)]
pub struct Owner {state:Mutex<Execution<Arc<Py<PyAny>>>>}
#[pymethods]
impl Owner {
    #[new] fn new()->Self {Self {state:Mutex::new(Execution::default())}}
    #[getter] fn abort_requested(&self)->bool {self.state.lock().abort_requested()}
    #[getter] pub(crate) fn terminal(&self)->Option<String> {self.state.lock().terminal().map(str::to_owned)}
    #[getter] fn error(&self)->Option<String> {self.state.lock().error().map(str::to_owned)}
    #[getter] fn transaction_depth(&self)->usize {self.state.lock().transaction_depth()}
    pub(crate) fn request_abort(&self) {self.state.lock().request_abort();}
    pub(crate) fn system_operation(&self,kind:&str,operation:&str,details:Py<PyAny>)->PyResult<Option<String>> {
        let details=Arc::new(details);
        let result=self.state.lock().system_operation(kind,operation,&details).map_err(error);result
    }
    fn begin_transaction(&self,name:&str)->PyResult<()> {self.state.lock().begin_transaction(name).map_err(error)}
    pub(crate) fn note_transaction_write(&self)->PyResult<()> {self.state.lock().note_write().map_err(error)}
    fn commit_transaction(&self)->PyResult<()> {self.state.lock().commit().map_err(error)}
    pub(crate) fn rollback_transactions(&self) {self.state.lock().rollback();}
    #[pyo3(signature=(disposition,error_message=None))]
    pub(crate) fn mark_terminal(&self,disposition:&str,error_message:Option<String>)->PyResult<()> {self.state.lock().mark_terminal(disposition,error_message).map_err(error)}
    #[pyo3(signature=(kind,region,operation,details))]
    pub(crate) fn append_trace(&self,kind:String,region:Option<String>,operation:Option<String>,details:Py<PyAny>)->PyResult<u64> {
        let details=Arc::new(details);let result=self.state.lock().append_trace(kind,region,operation,&details).map_err(error);result
    }
    #[getter] fn traces(&self,py:Python<'_>)->Vec<(u64,String,Option<String>,Option<String>,Py<PyAny>)> {
        let traces=self.state.lock().traces().to_vec();
        traces.into_iter().map(|t|(t.sequence,t.kind,t.region,t.operation,t.details.clone_ref(py))).collect()
    }
    pub(crate) fn begin_map(&self,key:String,source:Vec<Py<PyAny>>,outputs:Vec<String>)->PyResult<()> {
        let source=source.into_iter().map(Arc::new).collect::<Vec<_>>();
        let result=self.state.lock().begin_map(key,&source,outputs).map_err(error);result
    }
    pub(crate) fn map_item(&self,py:Python<'_>,key:&str,index:usize)->PyResult<Py<PyAny>> {
        let value=self.state.lock().map_item(key,index).cloned().map_err(error)?;Ok(value.clone_ref(py))
    }
    pub(crate) fn collect_map(&self,key:&str,index:usize,values:Vec<(String,Py<PyAny>)>)->PyResult<()> {
        let values=values.into_iter().map(|(name,value)|(name,Arc::new(value))).collect::<Vec<_>>();
        let result=self.state.lock().collect_map(key,index,&values).map_err(error);result
    }
    pub(crate) fn map_outputs(&self,py:Python<'_>,key:&str)->PyResult<Vec<(String,Vec<Py<PyAny>>)>> {
        let rows=self.state.lock().map_outputs(key).map(|rows|rows.to_vec()).map_err(error)?;
        Ok(rows.into_iter().map(|(name,values)|(name,values.into_iter().map(|value|value.clone_ref(py)).collect())).collect())
    }
    pub(crate) fn remove_map(&self,key:&str)->PyResult<()> {let values=self.state.lock().remove_map(key).map_err(error)?;drop(values);Ok(())}
    fn clear_payloads(&self) {let values=self.state.lock().take_map_values();drop(values);}
    pub(crate) fn retire_projection(&self,py:Python<'_>,projection:&Bound<'_,PyAny>)->PyResult<()> {
        let owner=projection.getattr("_native")?.extract::<PyRef<'_,Owner>>()?;
        if !std::ptr::eq(self,&*owner) {return Err(error("execution projection owner mismatch".into()));}
        projection.setattr("initial_artifacts",pyo3::types::PyTuple::empty(py))?;
        for name in ["artifacts","solver_state","cache_state","region_state"] {
            projection.getattr(name)?.getattr("_native")?
                .extract::<PyRef<'_,crate::owned_values::Owner>>()?.clear_values();
        }
        self.clear_payloads();
        Ok(())
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        let state=self.state.lock();
        for event in state.traces() {visit.call(event.details.as_ref())?;}
        for value in state.map_values() {visit.call(value.as_ref())?;}Ok(())
    }
    fn __clear__(&self) {
        let (traces,values)={let mut state=self.state.lock();(state.clear_projection(),state.take_map_values())};
        drop(traces);drop(values);
    }
    pub(crate) fn lookup_parameter(&self,parameters:&Bound<'_,PyAny>,path:&str)->PyResult<Py<PyAny>> {
        let value=frozen_lookup(parameters,path)?.ok_or_else(||error(format!("runtime parameter is not bound: {path}")))?;
        thaw_parameter(&value)
    }
    pub(crate) fn select_case(&self,py:Python<'_>,parameters:&Bound<'_,PyAny>,cases:Vec<(String,String,Py<PyAny>)>)->PyResult<Option<usize>> {
        for (index,(path,operator,arguments)) in cases.into_iter().enumerate() {
            let value=frozen_lookup(parameters,&path)?;
            if operator=="present" {if value.is_some() {return Ok(Some(index));}continue;}
            let value=value.ok_or_else(||error(format!("runtime parameter is not bound: {path}")))?;
            let value=thaw_parameter(&value)?;
            let matched=match operator.as_str() {
                "equals"|"not_equals"=>{
                    let expected=frozen_field(arguments.bind(py),"value")?.map(|value|thaw_parameter(&value)).transpose()?.unwrap_or_else(||py.None());
                    let equal=value.bind(py).eq(expected.bind(py))?;
                    if operator=="equals" {equal}else{!equal}
                },
                "in"=>{
                    let candidates=frozen_field(arguments.bind(py),"values")?
                        .ok_or_else(||error("in predicate requires a values sequence".into()))?;
                    if !candidates.is_instance_of::<pyo3::types::PyTuple>() {return Err(error("in predicate requires a values sequence".into()));}
                    thaw_parameter(&candidates)?.bind(py).contains(value.bind(py))?
                },
                "capability_supported"=>pyo3::types::PySet::new(py,[true.into_pyobject(py)?.to_owned().into_any(),
                    "SUPPORTED".into_pyobject(py)?.into_any(),"supported".into_pyobject(py)?.into_any()])?.contains(value.bind(py))?,
                _=>return Err(error(format!("unsupported predicate operator: {operator}"))),
            };
            if matched {return Ok(Some(index));}
        }
        Ok(None)
    }
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_function(wrap_pyfunction!(validate_operation_result,module)?)?;
    module.add_class::<NamedCounters>()?;
    module.add_class::<Owner>()?;module.add("NativeExecutionStateError",module.py().get_type::<NativeExecutionStateError>())
}

/// Schema values are opaque immutable ABI tuples; policy and port matching
/// live here, while Python only projects its declared schema representation.
#[pyfunction]
pub(crate) fn validate_operation_result(py:Python<'_>,operation:&str,effects:Vec<String>,actual_effects:Vec<String>,
    expected:Vec<(String,bool,Py<PyAny>)>,actual:Vec<(String,Py<PyAny>)>)->PyResult<()> {
    use std::collections::{BTreeMap,BTreeSet};
    if effects!=actual_effects {
        return Err(error(format!("operation {operation} result effects do not match declaration")));
    }
    let expected=expected.into_iter().map(|(name,optional,schema)|(name,(optional,schema))).collect::<BTreeMap<_,_>>();
    let actual=actual.into_iter().collect::<BTreeMap<_,_>>();
    let missing=expected.iter().filter(|(name,(optional,_))|!optional && !actual.contains_key(*name))
        .map(|(name,_)|name.clone()).collect::<BTreeSet<_>>();
    let extra=actual.keys().filter(|name|!expected.contains_key(*name)).cloned().collect::<BTreeSet<_>>();
    if !missing.is_empty() || !extra.is_empty() {
        let missing=pyo3::types::PyList::new(py,missing)?.repr()?;
        let extra=pyo3::types::PyList::new(py,extra)?.repr()?;
        return Err(error(format!("operation {operation} result ports mismatch; missing={missing}, extra={extra}")));
    }
    for (name,schema) in actual {
        if !expected[&name].1.bind(py).eq(schema.bind(py))? {
            return Err(error(format!("operation {operation} output schema mismatch: {name}")));
        }
    }
    Ok(())
}

#[pyclass(name="NativeNamedCounters",frozen)]
pub struct NamedCounters {state:Mutex<omni_flow_diffusion_v2::execution_state::Counters>}
#[pymethods]
impl NamedCounters {
    #[new] fn new(values:std::collections::BTreeMap<String,u64>)->PyResult<Self> {
        Ok(Self {state:Mutex::new(omni_flow_diffusion_v2::execution_state::Counters::new(values).map_err(error)?)})
    }
    pub(crate) fn counter(&self,name:&str)->PyResult<u64> {self.state.lock().counter(name).map_err(error)}
    fn reserve(&self,py:Python<'_>,codec:&crate::compute_identity::Codec,generation:&Bound<'_,PyAny>,
        seed:&Bound<'_,PyAny>,stream:&str,count:usize)->PyResult<(u64,Vec<u64>)> {
        let start=self.counter(stream)?;
        let generation=codec.capture(py,generation)?;let seed=codec.capture(py,seed)?;
        let values=py.allow_threads(move ||omni_flow_diffusion_v2::identity::rng_values(generation,seed,stream,start,count)).map_err(error)?;
        Ok((start,values))
    }
    pub(crate) fn commit(&self,reservations:Vec<(String,u64,u64)>)->PyResult<()> {self.state.lock().commit(reservations).map_err(error)}
    fn snapshot(&self)->std::collections::BTreeMap<String,u64> {self.state.lock().snapshot()}
}

// FrozenParams is an immutable data ABI: tuple(key, scalar/tuple/record).
// Read its fields directly; do not call Python lookup/thaw/evaluator routines.
fn frozen_items<'py>(value:&Bound<'py,PyAny>)->PyResult<Option<Bound<'py,pyo3::types::PyTuple>>> {
    match value.getattr("_items") {
        Ok(items)=>Ok(Some(items.downcast::<pyo3::types::PyTuple>()?.clone())),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(value.py())=>Ok(None),
        Err(error)=>Err(error),
    }
}
fn frozen_field<'py>(value:&Bound<'py,PyAny>,key:&str)->PyResult<Option<Bound<'py,PyAny>>> {
    let Some(items)=frozen_items(value)? else {return Ok(None)};
    for row in items.iter() {
        let row=row.downcast::<pyo3::types::PyTuple>()?;
        if row.len()!=2 {return Err(error("invalid frozen parameter field".into()));}
        if row.get_item(0)?.extract::<String>()?==key {return Ok(Some(row.get_item(1)?));}
    }
    Ok(None)
}
fn frozen_lookup<'py>(parameters:&Bound<'py,PyAny>,path:&str)->PyResult<Option<Bound<'py,PyAny>>> {
    if path.is_empty() {return Err(error("lookup path must be non-empty".into()));}
    let mut value=parameters.clone();
    for segment in path.split('.') {
        let Some(next)=frozen_field(&value,segment)? else {return Ok(None)};
        value=next;
    }
    Ok(Some(value))
}
fn thaw_parameter(value:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    use pyo3::types::{PyDict,PyList,PyTuple};
    let py=value.py();
    if let Some(items)=frozen_items(value)? {
        let result=PyDict::new(py);
        for row in items.iter() {
            let row=row.downcast::<PyTuple>()?;
            if row.len()!=2 {return Err(error("invalid frozen parameter field".into()));}
            result.set_item(row.get_item(0)?,thaw_parameter(&row.get_item(1)?)?)?;
        }
        Ok(result.into_any().unbind())
    } else if let Ok(items)=value.downcast::<PyTuple>() {
        let values=items.iter().map(|item|thaw_parameter(&item)).collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py,values)?.into_any().unbind())
    } else {Ok(value.clone().unbind())}
}
