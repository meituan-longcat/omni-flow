//! Graph request admission/projection index. Original MM/compute receipts remain
//! the physical authority; this index only retains their graph-facing owners.
use parking_lot::Mutex;
use pyo3::{prelude::*,exceptions::PyRuntimeError,class::gc::{PyVisit,PyTraverseError},types::PyDict};
use std::{collections::BTreeMap,sync::Arc};
use omni_native_runtime::{promise::{promise,Resolver},io::receipt::Receipt};
use omni_native_runtime::bindings::future::{NativeCompletionPort,bound_cancellable_owned_future_to_python_with_priority,OwnerCancelPriority};
type Key=(String,String);
type Settlement=Arc<PyResult<()>>;
struct Entry {token:u64,key:Arc<Py<PyAny>>,work:Option<Arc<Py<PyAny>>>,generation:Option<Arc<Py<PyAny>>>,active:bool,cancelled:bool,releasing:bool,
    submitted:Receipt<bool>,submit:Option<Resolver<bool>>,
    settled:Receipt<Settlement>,complete:Option<Resolver<Settlement>>}
#[derive(Default)]
struct State {entries:BTreeMap<Key,Entry>,next_token:u64,next_generation:u64}
#[pyclass(name="NativeRequestDispatchIndex",frozen)]
pub struct Index {pid:u32,state:Mutex<State>}
impl Index {
    fn check(&self)->PyResult<()> {if self.pid!=std::process::id() {Err(PyRuntimeError::new_err("request dispatch owner inherited across fork"))}else{Ok(())}}
}
impl Drop for Index {fn drop(&mut self) {if self.pid!=std::process::id() {std::mem::forget(std::mem::take(&mut self.state.get_mut().entries));}}}
#[pymethods]
impl Index {
    #[new] fn new()->Self {Self {pid:std::process::id(),state:Mutex::new(State::default())}}
    fn reserve(&self,key:Key,projection:Py<PyAny>)->PyResult<u64> {
        self.check()?;let key_object=Arc::new(projection);let mut state=self.state.lock();
        if state.entries.contains_key(&key) {return Err(PyRuntimeError::new_err("duplicate active diffusion request"));}
        let token=state.next_token;state.next_token=token.checked_add(1).ok_or_else(||PyRuntimeError::new_err("request token overflow"))?;
        let (complete,pending)=promise();
        let (submit,submitted)=promise();
        state.entries.insert(key,Entry {token,key:key_object,work:None,generation:None,active:false,cancelled:false,releasing:false,
            submitted:Receipt::new(submitted),submit:Some(submit),
            settled:Receipt::new(pending),complete:Some(complete)});Ok(token)
    }
    fn attach(&self,key:Key,token:u64,work:Py<PyAny>)->PyResult<bool> {
        self.check()?;let work=Arc::new(work);let mut state=self.state.lock();
        let entry=state.entries.get_mut(&key).filter(|e|e.token==token && e.work.is_none() && !e.active)
            .ok_or_else(||PyRuntimeError::new_err("request preparation attachment lost owner"))?;
        entry.work=Some(work);Ok(entry.cancelled)
    }
    fn ready(&self,key:Key,token:u64,generation:Py<PyAny>)->PyResult<bool> {
        self.check()?;let generation=Arc::new(generation);let mut state=self.state.lock();
        let entry=state.entries.get_mut(&key).filter(|e|e.token==token && e.generation.is_none() && !e.active)
            .ok_or_else(||PyRuntimeError::new_err("request projection completion lost owner"))?;
        entry.generation=Some(generation);Ok(entry.cancelled)
    }
    fn discard_preparation(&self,key:Key,token:u64)->PyResult<()> {
        self.check()?;let removed={let mut state=self.state.lock();
            if state.entries.get(&key).is_some_and(|e|e.token==token && !e.active) {state.entries.remove(&key)}else{None}};
        if let Some(mut entry)=removed {if let Some(complete)=entry.complete.take() {complete.resolve(Arc::new(Ok(())));}}Ok(())
    }
    fn activate(&self,key:Key,generation:&Bound<'_,PyAny>)->PyResult<bool> {
        self.check()?;let removed={let mut state=self.state.lock();
            let Some(entry)=state.entries.get_mut(&key) else {return Ok(false);};
            if entry.active {return Err(PyRuntimeError::new_err("duplicate active diffusion request"));}
            if !entry.generation.as_ref().is_some_and(|g|g.as_ptr()==generation.as_ptr()) {return Err(PyRuntimeError::new_err("request generation differs from original projection"));}
            if entry.cancelled || entry.releasing {return Ok(false);}
            entry.active=true;entry.work.take()};drop(removed);Ok(true)
    }
    /// Linearize admission against cancellation on the original graph owner.
    /// Rejected/cancelled submissions are settled by the original release path.
    fn complete_submission(&self,key:Key,generation:&Bound<'_,PyAny>,accepted:bool)->PyResult<bool> {
        self.check()?;
        let (complete,accepted)={
            let mut state=self.state.lock();
            let Some(entry)=state.entries.get_mut(&key) else {return Ok(false);};
            if !entry.active || !entry.generation.as_ref().is_some_and(|g|g.as_ptr()==generation.as_ptr()) {
                return Err(PyRuntimeError::new_err("submission differs from original active generation"));
            }
            let complete=entry.submit.take().ok_or_else(||PyRuntimeError::new_err("submission was already settled"))?;
            (complete,accepted && !entry.cancelled && !entry.releasing)
        };
        complete.resolve(accepted);Ok(accepted)
    }
    fn cancel_submission_async(&self,py:Python<'_>,key:Key,generation:&Bound<'_,PyAny>,
        group:&omni_native_runtime::bindings::work_group::Group,abort_callback:Py<PyAny>,
        event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.check()?;
        let receipts=self.state.lock().entries.get(&key)
            .filter(|entry|entry.active && entry.generation.as_ref().is_some_and(|g|g.as_ptr()==generation.as_ptr()))
            .map(|entry|(entry.submitted.clone(),entry.settled.clone()));
        let abort=if receipts.is_some() {Some(group.deferred_callback(py,&event_loop,abort_callback)?)}else{None};
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            let Some((submitted,settled))=receipts else {return Ok(Arc::new(Ok(())));};
            let accepted=submitted.observe(true).await.map_err(|e|crate::client::NativeQuarantined::new_err(e.to_string()))?
                .ok_or_else(||crate::client::NativeQuarantined::new_err("original submission completion was lost"))?;
            if accepted {
                abort.expect("bound original abort").await?;
                Ok(Arc::new(Ok(())))
            } else {
                settled.observe(true).await.map_err(|e|crate::client::NativeQuarantined::new_err(e.to_string()))?
                    .ok_or_else(||crate::client::NativeQuarantined::new_err("cancelled submission release completion was lost"))
            }
        },|value,py|match value.as_ref() {Ok(())=>Ok(py.None()),Err(error)=>Err(error.clone_ref(py))},
        |error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    #[pyo3(signature=(key,generation,token=None,active=false))]
    fn claim_release(&self,key:Key,generation:&Bound<'_,PyAny>,token:Option<u64>,active:bool)->PyResult<Option<(bool,u64)>> {
        self.check()?;let mut state=self.state.lock();
        let Some(entry)=state.entries.get_mut(&key) else {return Ok(None);};
        if token.is_some_and(|t|t!=entry.token) {return Ok(None);}
        if entry.generation.as_ref().is_some_and(|g|g.as_ptr()!=generation.as_ptr()) {return Ok(None);}
        if entry.active!=active {return Err(PyRuntimeError::new_err("request release phase differs from original owner"));}
        let claimed=!entry.releasing;entry.releasing=true;Ok(Some((claimed,entry.token)))
    }
    fn finish(&self,key:Key,generation:&Bound<'_,PyAny>)->PyResult<bool> {
        self.check()?;let removed={let mut state=self.state.lock();
            if state.entries.get(&key).is_some_and(|e|e.generation.as_ref().is_some_and(|g|g.as_ptr()==generation.as_ptr())) {state.entries.remove(&key)}else{None}};
        let removed_any=removed.is_some();
        if let Some(mut entry)=removed {if let Some(complete)=entry.complete.take() {complete.resolve(Arc::new(Ok(())));}}Ok(removed_any)
    }
    fn fail_release(&self,key:Key,token:u64,error:&Bound<'_,pyo3::exceptions::PyBaseException>)->PyResult<()> {
        self.check()?;let error=PyErr::from_value(error.clone().into_any());
        let complete=self.state.lock().entries.get_mut(&key).filter(|e|e.token==token).and_then(|e|e.complete.take());
        if let Some(complete)=complete {complete.resolve(Arc::new(Err(error)));}Ok(())
    }
    fn wait_release_async(&self,py:Python<'_>,key:Key,token:u64,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.check()?;let receipt=self.state.lock().entries.get(&key).filter(|e|e.token==token).map(|e|e.settled.clone());
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            match receipt {
                Some(receipt)=>receipt.observe(true).await.map_err(|e|crate::client::NativeQuarantined::new_err(e.to_string()))?
                    .ok_or_else(||crate::client::NativeQuarantined::new_err("projection cleanup completion was lost")),
                None=>Ok(Arc::new(Ok(()))),
            }
        },|value,py|match value.as_ref() {Ok(())=>Ok(py.None()),Err(error)=>Err(error.clone_ref(py))},
        |error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    /// Settle the original release claim before exposing observer cancellation.
    /// A failed/unknown physical release retains the entry and its diagnostics.
    fn complete_release_async(slf:Py<Self>,py:Python<'_>,key:Key,token:u64,
        work:&omni_native_runtime::bindings::work_group::Work,
        event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        slf.borrow(py).check()?;
        let receipt=work.completion()?;
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            let completed=match receipt.observe(true).await {
                Ok(Some(value))=>value,
                _=>Arc::new(Err(crate::client::NativeQuarantined::new_err("projection release completion was lost"))),
            };
            omni_native_runtime::bindings::python::with_python(|py| {
                let owner=slf.borrow(py);
                let result=completed.as_ref().as_ref().map(|_|()).map_err(|error|error.clone_ref(py));
                let (removed,complete)={
                    let mut state=owner.state.lock();
                    let entry=state.entries.get_mut(&key).filter(|entry|entry.token==token && entry.releasing)
                        .ok_or_else(||crate::client::NativeQuarantined::new_err("projection release lost its original claim"))?;
                    let complete=entry.complete.take();
                    let removed=if result.is_ok() {state.entries.remove(&key)} else {None};
                    (removed,complete)
                };
                let result=Arc::new(result);
                if let Some(complete)=complete {complete.resolve(result.clone());}
                drop(removed);
                Ok(result)
            })
        },|value,py|match value.as_ref() {Ok(())=>Ok(py.None()),Err(error)=>Err(error.clone_ref(py))},
        |error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    fn cancel(&self,py:Python<'_>,key:Key)->PyResult<(Option<Py<PyAny>>,Option<Py<PyAny>>,Option<u64>)> {
        self.check()?;let values={let mut state=self.state.lock();state.entries.get_mut(&key).map(|entry| {
            entry.cancelled=true;
            if entry.active {(entry.generation.clone(),None,entry.token)}else{(None,entry.work.clone(),entry.token)}
        })};Ok(values.map(|(generation,work,token)|(generation.map(|v|v.clone_ref(py)),work.map(|v|v.clone_ref(py)),Some(token))).unwrap_or_default())
    }
    fn active(&self,py:Python<'_>,key:Key)->PyResult<Option<Py<PyAny>>> {
        self.check()?;let generation=self.state.lock().entries.get(&key).filter(|e|e.active).and_then(|e|e.generation.clone());
        Ok(generation.map(|g|g.clone_ref(py)))
    }
    fn snapshot(&self,py:Python<'_>,active:bool)->PyResult<Py<PyDict>> {
        self.check()?;let mut rows=self.state.lock().entries.values().filter(|e|e.active==active)
            .filter_map(|e|if active {e.generation.clone()}else{e.work.clone()}.map(|v|(e.token,e.key.clone(),v))).collect::<Vec<_>>();
        rows.sort_by_key(|row|row.0);let result=PyDict::new(py);
        for (_,key,value) in rows {result.set_item(key.bind(py),value.bind(py))?;}Ok(result.unbind())
    }
    fn next_generation(&self)->PyResult<u64> {
        self.check()?;let mut state=self.state.lock();let result=state.next_generation;
        state.next_generation=result.checked_add(1).ok_or_else(||PyRuntimeError::new_err("request generation overflow"))?;Ok(result)
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        if self.pid!=std::process::id() {return Ok(());}
        for entry in self.state.lock().entries.values() {visit.call(entry.key.as_ref())?;
            if let Some(work)=&entry.work {visit.call(work.as_ref())?;}
            if let Some(generation)=&entry.generation {visit.call(generation.as_ref())?;}}
        Ok(())
    }
    fn __clear__(&self) {if self.pid!=std::process::id() {return;}let entries=std::mem::take(&mut self.state.lock().entries);drop(entries);}
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<Index>()}
