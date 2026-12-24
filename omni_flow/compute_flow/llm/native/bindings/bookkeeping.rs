//! Thin compatibility projections of the native generation cursor. Tensor
//! payloads stay in Compute; no Python list is the content/cursor authority.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use omni_flow_llm_engine::bookkeeping::{Bookkeeping,Rows,SlotMap};
use pyo3::{prelude::*,exceptions::{PyValueError,PyIndexError},types::{PyList,PySlice}};
use std::sync::{Arc,Mutex};
fn error(e:std::io::Error)->PyErr {PyValueError::new_err(e.to_string())}
#[pyclass(name="NativeGenerationBookkeeping",frozen)]
#[derive(Clone,Default)]
pub(crate) struct State {pub(crate) inner:Arc<Mutex<Bookkeeping>>}
#[pyclass(name="NativeGenerationRows",frozen)]
#[derive(Clone)]
pub(crate) struct RowView {owner:State,key:Rows}
impl RowView {
    fn snapshot(&self)->PyResult<Vec<i128>> {
        self.owner.inner.lock().unwrap().rows(self.key).cloned()
            .ok_or_else(||PyValueError::new_err("dependency rows are absent"))
    }
}
#[pyclass(name="NativeDecodeChange",frozen)]
pub(crate) struct DecodeChange {
    owner:State, change:Mutex<Option<omni_flow_llm_engine::bookkeeping::DecodeChange>>, committed_rows:usize,
}
#[pymethods]
impl DecodeChange {
    #[getter]
    fn committed_rows(&self)->usize {self.committed_rows}
    #[pyo3(signature=(model_ids=None))]
    fn commit(&self,py:Python<'_>,model_ids:Option<Vec<i128>>)->PyResult<()> {
        let change=self.change.lock().unwrap().take().ok_or_else(||PyValueError::new_err("decode change already consumed"))?;
        py.without_gil(|| {
            let mut state=self.owner.inner.lock().unwrap();
            match model_ids {Some(ids)=>state.commit_model_decode(change,&ids),None=>state.commit_decode(change)}
        }).map_err(error)
    }
}
#[pymethods]
impl State {
    #[new]
    fn new()->Self {Self::default()}
    #[staticmethod]
    #[pyo3(signature=(prefill,page_size,assignment,page_ids,tail,dependencies,ranks=None,pools=None))]
    fn from_allocation(py:Python<'_>,prefill:usize,page_size:usize,
        assignment:Option<(Vec<u32>,Option<u32>,Vec<u32>)>,page_ids:Vec<u64>,tail:Vec<i128>,dependencies:Option<Vec<i128>>,ranks:Option<SlotMap>,pools:Option<SlotMap>)->PyResult<Self> {
        let assignment=assignment.map(|(read_slots,cow_slot,private_slots)|
            omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment {read_slots,cow_slot,private_slots});
        let mut state=py.without_gil(||Bookkeeping::from_allocation(prefill,page_size,assignment.as_ref(),&page_ids,tail,dependencies)).map_err(error)?;
        state.rank_slots=ranks;state.pool_slots=pools;
        Ok(Self {inner:Arc::new(Mutex::new(state))})
    }
    fn prepare_decode(&self,samples:Vec<i128>,tensor_rows:Vec<usize>,lookahead:usize)->PyResult<Option<DecodeChange>> {
        self.inner.lock().unwrap().prepare_decode(samples,&tensor_rows,lookahead).map_err(error)
            .map(|change|change.map(|change|DecodeChange {committed_rows:change.advance.committed_rows,
                owner:self.clone(),change:Mutex::new(Some(change))}))
    }
    #[pyo3(signature=(final_page,submitted_kv,submitted_history,next_slot,consumed_hashes,consumed_pages,prefix_rows,finalized))]
    fn commit_residual(&self, final_page:Option<u64>, submitted_kv:usize,
        submitted_history:usize,next_slot:usize,consumed_hashes:usize,consumed_pages:usize,
        prefix_rows:usize,finalized:bool)->PyResult<()> {
        self.inner.lock().unwrap().commit_residual(final_page,submitted_kv,submitted_history,
            next_slot,consumed_hashes,consumed_pages,prefix_rows,finalized).map_err(error)
    }
    fn publication_plan(&self,py:Python<'_>,page_size:usize,lookahead:usize,whole_pages_only:bool,
        history_enabled:bool,kv_enabled:bool,prefill_len:usize)->crate::compute_publication_plan::Plan {
        crate::compute_publication_plan::Plan(py.without_gil(||self.inner.lock().unwrap()
            .publication_plan(page_size,lookahead,whole_pages_only,history_enabled,kv_enabled,prefill_len)))
    }
    fn can_retain_private_tail(&self,py:Python<'_>,policy:&crate::compute_publication_plan::Plan,
        target:i128,tensor_rows:Vec<usize>)->bool {
        py.without_gil(||self.inner.lock().unwrap().can_retain_private_tail(&policy.0,target,&tensor_rows))
    }
    fn retain_private_tail(&self,py:Python<'_>,policy:&crate::compute_publication_plan::Plan,
        target:i128,tensor_rows:Vec<usize>)->PyResult<usize> {
        py.without_gil(||self.inner.lock().unwrap().retain_private_tail(&policy.0,target,&tensor_rows))
            .map_err(|error|pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }
    fn discard_for_reset(&self,py:Python<'_>,history_enabled:bool,target:i128,version:i128,history:usize,kv:usize)->PyResult<bool> {
        py.without_gil(||self.inner.lock().unwrap().discard_for_reset(history_enabled,target,version,history,kv)).map_err(error)
    }
    fn continue_model_input(&self,py:Python<'_>,start:usize,ids:Vec<i128>,hashes:Vec<i128>)->PyResult<usize> {
        py.without_gil(||self.inner.lock().unwrap().continue_model_input(start,&ids,&hashes)).map_err(error)
    }
    fn continue_input(&self,start:usize,old_end:usize,hashes:Vec<i128>)->PyResult<usize> {
        self.inner.lock().unwrap().continue_input(start,old_end,&hashes).map_err(error)
    }
    fn get(&self,py:Python<'_>,name:&str)->PyResult<Py<PyAny>> {
        if matches!(name,"rank_slots_by_rank"|"slots_by_pool") {
            let state=self.inner.lock().unwrap();
            let value=if name=="rank_slots_by_rank" {&state.rank_slots}else{&state.pool_slots};
            return Ok(value.clone().into_pyobject(py)?.into_any().unbind());
        }
        if let Some(key)=Rows::parse(name) {
            if self.inner.lock().unwrap().rows(key).is_none(){return Ok(py.None());}
            return Ok(Py::new(py,RowView {owner:self.clone(),key})?.into_any());
        }
        let value=self.inner.lock().unwrap().scalar(name)
            .ok_or_else(||PyValueError::new_err("unknown generation bookkeeping field"))?;
        if name=="_terminal_publication_submitted" {
            return Ok((value==Some(1)).into_pyobject(py)?.to_owned().into_any().unbind());
        }
        Ok(value.into_pyobject(py)?.into_any().unbind())
    }
    fn set(&self,name:&str,value:&Bound<'_,PyAny>)->PyResult<()> {
        if matches!(name,"rank_slots_by_rank"|"slots_by_pool") {
            let value=value.extract::<Option<SlotMap>>()?;
            let mut state=self.inner.lock().unwrap();state.mutation().map_err(error)?;
            if name=="rank_slots_by_rank" {state.rank_slots=value;}else{state.pool_slots=value;}
            return Ok(());
        }
        if let Some(key)=Rows::parse(name) {
            let values=if value.is_none() {None} else if let Ok(rows)=value.extract::<PyRef<'_,RowView>>() {
                Some(rows.snapshot()?)
            } else {Some(value.try_iter()?.map(|v|v?.extract()).collect::<PyResult<Vec<i128>>>()?)};
            self.inner.lock().unwrap().set_rows(key,values).map_err(error)
        } else {
            let value=value.extract::<Option<i128>>()?;
            self.inner.lock().unwrap().set_scalar(name,value).map_err(error)
        }
    }
}
#[pymethods]
impl RowView {
    fn __len__(&self)->PyResult<usize> {
        Ok(self.owner.inner.lock().unwrap().rows(self.key)
            .ok_or_else(||PyValueError::new_err("dependency rows are absent"))?.len())
    }
    fn __iter__(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        Ok(PyList::new(py,self.snapshot()?)?.call_method0("__iter__")?.unbind())
    }
    fn __repr__(&self)->PyResult<String> {Ok(format!("{:?}",self.snapshot()?))}
    fn __eq__(&self,other:&Bound<'_,PyAny>)->PyResult<bool> {
        let actual=self.snapshot()?;
        let values=if let Ok(other)=other.extract::<PyRef<'_,Self>>() {other.snapshot()?}
        else {match other.try_iter().and_then(|values|values.map(|value|value?.extract::<i128>()).collect()) {
            Ok(values)=>values,Err(_)=>return Ok(false),
        }};
        Ok(actual==values)
    }
    fn __getitem__(&self,py:Python<'_>,key:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let rows=self.snapshot()?;
        if let Ok(slice)=key.downcast::<PySlice>() {
            let index=slice.indices(rows.len() as isize)?;
            let selected=(0..index.slicelength).map(|n|rows[(index.start+n as isize*index.step) as usize]);
            return Ok(PyList::new(py,selected)?.into_any().unbind());
        }
        let mut index=key.extract::<isize>()?;
        if index<0 {index+=rows.len() as isize;}
        let value=rows.get(index as usize).ok_or_else(||PyIndexError::new_err("generation rows index out of range"))?;
        Ok(value.into_pyobject(py)?.into_any().unbind())
    }
    fn __setitem__(&self,key:&Bound<'_,PyAny>,value:&Bound<'_,PyAny>)->PyResult<()> {
        // Capture replacement before locking; Python iterators can reenter.
        if let Ok(slice)=key.downcast::<PySlice>() {
            let values=value.try_iter()?.map(|v|v?.extract()).collect::<PyResult<Vec<i128>>>()?;
            self.key.validate(&values).map_err(error)?;
            let mut owner=self.owner.inner.lock().unwrap();
            let rows=owner.rows(self.key).ok_or_else(||PyValueError::new_err("dependency rows are absent"))?;
            let index=slice.indices(rows.len() as isize)?;
            if index.step!=1 {return Err(PyValueError::new_err("generation row replacement requires a contiguous range"));}
            let start=index.start as usize;
            owner.mutation().map_err(error)?;
            owner.rows_mut(self.key).unwrap().splice(start..start+index.slicelength,values);
        } else {
            let mut index=key.extract::<isize>()?;
            let value=value.extract::<i128>()?;
            self.key.validate(&[value]).map_err(error)?;
            let mut owner=self.owner.inner.lock().unwrap();
            let rows=owner.rows(self.key).ok_or_else(||PyValueError::new_err("dependency rows are absent"))?;
            if index<0 {index+=rows.len() as isize;}
            if index<0 || index as usize>=rows.len() {return Err(PyIndexError::new_err("generation rows index out of range"));}
            owner.mutation().map_err(error)?;
            owner.rows_mut(self.key).unwrap()[index as usize]=value;
        }
        Ok(())
    }
    fn __delitem__(&self,py:Python<'_>,key:&Bound<'_,PyAny>)->PyResult<()> {
        // Resolve Python indices before the state lock (custom __index__ can
        // reenter). Negative bounds are normalized against the locked length.
        let slice=key.downcast::<PySlice>().ok().map(|slice|->PyResult<_> {
            let start=slice.getattr("start")?.extract::<Option<isize>>()?.unwrap_or(0);
            let stop=slice.getattr("stop")?.extract::<Option<isize>>()?.unwrap_or(isize::MAX);
            let step=slice.getattr("step")?.extract::<Option<isize>>()?.unwrap_or(1);
            if step!=1 {return Err(PyValueError::new_err("generation row deletion requires a contiguous range"));}
            Ok((start,stop,step))
        }).transpose()?;
        let index=if slice.is_none(){Some(key.extract::<isize>()?)}else{None};
        let mut owner=self.owner.inner.lock().unwrap();
        let len=owner.rows(self.key).ok_or_else(||PyValueError::new_err("dependency rows are absent"))?.len();
        let (start,count)=if let Some(slice)=slice {
            let index=PySlice::new(py,slice.0,slice.1,slice.2).indices(len as isize)?;
            if index.step!=1 {return Err(PyValueError::new_err("generation row deletion requires a contiguous range"));}
            (index.start as usize,index.slicelength)
        } else {
            let mut index=index.unwrap();
            if index<0 {index+=len as isize;}
            if index<0 || index as usize>=len {return Err(PyIndexError::new_err("generation rows index out of range"));}
            (index as usize,1)
        };
        owner.mutation().map_err(error)?;
        owner.rows_mut(self.key).unwrap().drain(start..start+count);
        Ok(())
    }
    fn append(&self,value:i128)->PyResult<()> {self.key.validate(&[value]).map_err(error)?;
        let mut owner=self.owner.inner.lock().unwrap();
        if owner.rows(self.key).is_none() {return Err(PyValueError::new_err("dependency rows are absent"));}
        owner.mutation().map_err(error)?;
        owner.rows_mut(self.key).ok_or_else(||PyValueError::new_err("dependency rows are absent"))?.push(value);Ok(())}
    fn extend(&self,values:&Bound<'_,PyAny>)->PyResult<()> {
        let values=values.try_iter()?.map(|v|v?.extract()).collect::<PyResult<Vec<i128>>>()?;
        self.key.validate(&values).map_err(error)?;
        let mut owner=self.owner.inner.lock().unwrap();
        if owner.rows(self.key).is_none() {return Err(PyValueError::new_err("dependency rows are absent"));}
        owner.mutation().map_err(error)?;
        owner.rows_mut(self.key).ok_or_else(||PyValueError::new_err("dependency rows are absent"))?.extend(values);Ok(())
    }
    fn clear(&self)->PyResult<()> {let mut owner=self.owner.inner.lock().unwrap();
        if owner.rows(self.key).is_none() {return Err(PyValueError::new_err("dependency rows are absent"));}
        owner.mutation().map_err(error)?;
        owner.rows_mut(self.key).ok_or_else(||PyValueError::new_err("dependency rows are absent"))?.clear();Ok(())}
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<State>()?;module.add_class::<DecodeChange>()?;module.add_class::<RowView>()
}
