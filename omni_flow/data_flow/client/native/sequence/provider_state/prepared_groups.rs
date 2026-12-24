//! Borrowed prepared views indexed under the canonical provider handles.
use super::*;
use pyo3::types::PyTuple;
#[derive(Clone)]
pub(super) struct Prepared {value:Object,handle:Handle}
#[derive(Default)]
pub(super) struct Groups {
    parents:HashMap<Key,HashMap<Key,Vec<Prepared>>>,
    index:HashMap<Key,HashSet<Key>>,
}
impl Groups {
    pub(super) fn retire(&mut self,parent:&Key,closed:&HashSet<usize>)->Vec<Prepared> {
        let mut retired=vec![];
        if let Some(groups)=self.parents.get_mut(parent) {
            groups.retain(|group,rows| {
                let mut pending=vec![];
                for row in std::mem::take(rows) {
                    if closed.contains(&(row.handle.object.as_ptr() as usize)){retired.push(row);}else{pending.push(row);}
                }
                *rows=pending;
                if rows.is_empty() {
                    if let Some(parents)=self.index.get_mut(group) {parents.remove(parent);if parents.is_empty(){self.index.remove(group);}}
                    false
                }else{true}
            });
            if groups.is_empty(){self.parents.remove(parent);}
        }
        retired
    }
    fn snapshot(&self,group:&Key)->Vec<(Key,Prepared)> {
        self.index.get(group).into_iter().flatten().flat_map(|parent|
            self.parents.get(parent).and_then(|groups|groups.get(group)).into_iter().flatten()
                .map(move |row|(parent.clone(),row.clone()))).collect()
    }
}
impl ProviderState {
    pub(super) fn register_prepared(&self,py:Python<'_>,parent:Key,group:Key,prepared:Py<PyAny>)->PyResult<()> {
        self.check()?;
        let identity=prepared.bind(py).getattr("lease")?.as_ptr() as usize;
        // Keep the caller reference outside the lock even when validation fails:
        // decref may invoke a Python finalizer and reenter the registry.
        let prepared=Arc::new(prepared);
        // Validate and index atomically against the original request registry.
        with_native_lock(&self.state,py,|state| {
            let handle=state.handles.get(&parent).and_then(|rows|rows.iter().find(|row|row.object.matches(identity))).cloned()
                .ok_or_else(||PyRuntimeError::new_err("prepared lease no longer belongs to its request"))?;
            state.groups.index.entry(group.clone()).or_default().insert(parent.clone());
            state.groups.parents.entry(parent).or_default().entry(group).or_default().push(Prepared{value:prepared.clone(),handle});
            Ok(())
        })
    }
    pub(super) async fn release_group(&self,group:Key)->PyResult<()> {
        self.check()?;
        let rows=self.state.lock().groups.snapshot(&group);
        let outcomes=crate::sequence_cleanup::close_handles(rows.iter().map(|(_,row)|row.handle.native.clone()).collect()).await;
        let mut closed:HashMap<Key,HashSet<usize>>=HashMap::new();let mut errors=vec![];
        for ((parent,row),outcome) in rows.iter().zip(outcomes) {
            match outcome {Ok(())=>{closed.entry(parent.clone()).or_default().insert(row.handle.object.as_ptr() as usize);},Err(error)=>errors.push(error)}
        }
        for (parent,handles) in closed {self.retire_native(&parent,&HashSet::new(),&handles);}
        crate::sequence_cleanup::grouped("prepared group cleanup failed",errors)
    }
    pub(super) fn group_forward_specs(&self,py:Python<'_>,groups:Vec<Key>)->PyResult<Vec<Py<PyAny>>> {
        self.check()?;let mut seen=HashSet::new();
        let rows=with_native_lock(&self.state,py,|state|groups.into_iter().filter(|group|seen.insert(group.clone()))
            .flat_map(|group|state.groups.snapshot(&group)).collect::<Vec<_>>());
        if rows.is_empty(){return Err(PyRuntimeError::new_err("forward has no prepared scratch lease"));}
        rows.into_iter().map(|(_,row)| {
            let assignment=row.value.bind(py).getattr("assignment")?;
            let mut slots=assignment.getattr("cow_slot")?.extract::<Option<u64>>()?.into_iter().collect::<Vec<_>>();
            slots.extend(assignment.getattr("private_slots")?.extract::<Vec<u64>>()?);
            let slots=PyTuple::new(py,slots)?;
            Ok(PyTuple::new(py,[row.handle.object.clone_ref(py)?,slots.into_any().unbind(),py.None(),py.None()])?.into_any().unbind())
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize,Ordering};
    fn view(handle:Handle)->Prepared {Prepared{value:omni_native_runtime::bindings::python::with_python(|py|Arc::new(handle.object.clone_ref(py).unwrap())),handle}}
    fn object()->Object {
        omni_native_runtime::bindings::python::with_python(|py|Arc::new(pyo3::types::PyDict::new(py).into_any().unbind()))
    }
    fn insert(owner:&ProviderState,parent:&Key,group:&Key,row:Prepared) {
        let mut state=owner.state.lock();
        state.handles.entry(parent.clone()).or_default().push(row.handle.clone());
        state.groups.parents.entry(parent.clone()).or_default().entry(group.clone()).or_default().push(row);
        state.groups.index.entry(group.clone()).or_default().insert(parent.clone());
    }
    #[test]
    fn group_close_keeps_new_registration_and_failed_fences() {
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::new(None);let parent=("parent".into(),"session".into());let group=("scratch".into(),"session".into());
        let calls=Arc::new(AtomicUsize::new(0));let observed=calls.clone();
        let later=view(Handle{object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(||Ok(())))});
        let nested=owner.clone();let p=parent.clone();let g=group.clone();
        let first=view(Handle{object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move || {
            insert(&nested,&p,&g,later.clone());Ok(())
        }))});
        let retry=view(Handle{object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move || {
            if observed.fetch_add(1,Ordering::SeqCst)==0 {Err(PyRuntimeError::new_err("fence failed"))}else{Ok(())}
        }))});
        insert(&owner,&parent,&group,first);insert(&owner,&parent,&group,retry);
        assert!(omni_native_runtime::task::block_on(owner.release_group(group.clone())).is_err());
        {let state=owner.state.lock();assert_eq!(state.handles[&parent].len(),2);assert_eq!(state.groups.snapshot(&group).len(),2);}
        omni_native_runtime::task::block_on(owner.release_group(group.clone())).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst),2);
        let state=owner.state.lock();assert!(state.handles.is_empty());assert!(state.groups.parents.is_empty());assert!(state.groups.index.is_empty());
    }
    #[pyclass]
    struct PreparedProbe {
        #[pyo3(get)] lease:Py<PyAny>,
        state:Arc<Mutex<State>>,
        unlocked:Arc<std::sync::atomic::AtomicBool>,
    }
    impl Drop for PreparedProbe {
        fn drop(&mut self) {self.unlocked.store(self.state.try_lock().is_some(),Ordering::SeqCst);}
    }
    #[test]
    fn rejected_registration_drops_python_view_outside_registry_lock() {
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::new(None);
        let unlocked=Arc::new(std::sync::atomic::AtomicBool::new(false));
        omni_native_runtime::bindings::python::with_python(|py| {
            let prepared=Py::new(py,PreparedProbe{lease:py.None(),state:owner.state.clone(),unlocked:unlocked.clone()}).unwrap();
            assert!(owner.register_prepared(py,("parent".into(),"s".into()),("group".into(),"s".into()),prepared.into_any()).is_err());
        });
        assert!(unlocked.load(Ordering::SeqCst));
    }
    #[test]
    fn request_retirement_removes_group_views_across_labels() {
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::new(None);let parent=("parent".into(),"session".into());
        for label in ["a","b"] {insert(&owner,&parent,&(label.into(),"session".into()),view(Handle{object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(||Ok(())))}));}
        omni_native_runtime::task::block_on(owner.finish_native(parent,&crate::publication::PublicationRegistry::default(),true)).unwrap();
        let state=owner.state.lock();assert!(state.handles.is_empty());assert!(state.groups.parents.is_empty());assert!(state.groups.index.is_empty());
    }
}
