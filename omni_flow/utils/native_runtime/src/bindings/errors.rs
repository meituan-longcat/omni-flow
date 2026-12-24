//! Exception graph ownership for receipts retained beyond caller lifetimes.
//! Only exception-defined copy/derive hooks enter Python; traversal and cleanup
//! are shared native mechanisms, not a callback to a Python framework helper.
use pyo3::{prelude::*, types::{PyDict, PyList, PyTuple}, exceptions::{PyBaseException, PyBaseExceptionGroup, PyRuntimeError, PyTypeError}};
use std::collections::HashSet;

/// Keep both original exception objects/graphs when a callback and its
/// mandatory context restoration fail. This is diagnostic ownership only.
pub fn cleanup_failure(py:Python<'_>,original:PyErr,cleanup:PyErr,phase:&str)->PyErr {
    let aggregate=PyRuntimeError::new_err(format!("{original}; {phase} failed: {cleanup}"));
    let cause=(||->PyResult<PyErr> {
        let values=PyList::new(py,[original.value(py),cleanup.value(py)])?;
        Ok(PyErr::from_value(py.get_type::<PyBaseExceptionGroup>().call1((phase,values))?))
    })();
    aggregate.set_cause(py,Some(cause.unwrap_or_else(|error|error)));aggregate
}

/// Startup-bound exception classes from the actual numerical/resource bridge.
/// Cross-extension callers exchange Python classes, never Rust trait objects.
/// Classification follows typed cause/context/group edges, not error text.
pub struct PhysicalFailureTypes {
    unknown: Vec<Py<PyAny>>,
    settled: Vec<Py<PyAny>>,
    terminal_unknown: Py<PyAny>,
    owned_cancelled: Py<PyAny>,
}
impl PhysicalFailureTypes {
    pub fn new(py: Python<'_>, unknown: Vec<Py<PyAny>>, settled: Vec<Py<PyAny>>) -> PyResult<Self> {
        let terminal_unknown=py.import("omni_flow.utils.native_runtime.errors")?.getattr("EngineTerminalUnconfirmed")?.unbind();
        let owned_cancelled=py.import("omni_flow.utils.native_runtime.errors")?.getattr("OwnedFutureCancelled")?.unbind();
        let mut base=vec![terminal_unknown.clone_ref(py),
            py.import("asyncio")?.getattr("CancelledError")?.unbind(),
            py.import("concurrent.futures")?.getattr("CancelledError")?.unbind(),
            py.get_type::<pyo3::exceptions::PyTimeoutError>().into_any().unbind()];
        base.extend(unknown);
        for class in base.iter().chain(&settled) {
            let class=class.bind(py).downcast::<pyo3::types::PyType>()?;
            if !class.is_subclass(&py.get_type::<PyBaseException>())? {
                return Err(PyTypeError::new_err("physical failure binding requires exception classes"));
            }
        }
        Ok(Self {unknown:base,settled,terminal_unknown,owned_cancelled})
    }
    pub fn bind(py: Python<'_>, binding: &Bound<'_,PyAny>) -> PyResult<Self> {
        let binding=binding.downcast::<PyTuple>()?;
        if binding.len()!=2 {return Err(PyTypeError::new_err("physical failure binding requires unknown/settled classes"));}
        Self::new(py,binding.get_item(0)?.extract()?,binding.get_item(1)?.extract()?)
    }
    pub fn unconfirmed(&self, py: Python<'_>, error: &PyErr) -> PyResult<bool> {
        let mut pending=vec![error.value(py).clone().into_any()];
        let mut seen=HashSet::new();
        while let Some(error)=pending.pop() {
            if error.is_none() || !seen.insert(error.as_ptr() as usize) {continue;}
            // Only the original owned Future issues this after a successful
            // physical result. Bare cancellation still means uncertainty.
            if error.is_instance(self.owned_cancelled.bind(py))? {continue;}
            for class in &self.unknown {if error.is_instance(class.bind(py))? {return Ok(true);}}
            // A native settled failure certifies its own physical fence. Its
            // historical diagnostic cause does not invalidate that receipt.
            let mut settled=false;
            for class in &self.settled {if error.is_instance(class.bind(py))? {settled=true;break;}}
            if settled {continue;}
            pending.push(error.getattr("__cause__")?);
            pending.push(error.getattr("__context__")?);
            if error.is_instance_of::<PyBaseExceptionGroup>() {
                for item in error.getattr("exceptions")?.try_iter()? {pending.push(item?);}
            }
        }
        Ok(false)
    }
    /// The source exception remains the cause; no snapshot clears its frames
    /// before the original numerical owner has proved physical completion.
    pub fn unknown_error(&self,py:Python<'_>,message:&str,cause:Option<PyErr>)->PyErr {
        let error=self.terminal_unknown.bind(py).call1((message,)).map(PyErr::from_value)
            .unwrap_or_else(|error|error);
        error.set_cause(py,cause);error
    }
}

fn shallow_copy<'py>(py: Python<'py>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    // Honor explicit business exception copy semantics, just as copy.copy does.
    if let Ok(copy) = value.get_type().getattr("__copy__") {
        return copy.call1((value,));
    }
    let reduced = value.call_method1("__reduce_ex__", (4,))?;
    let parts = reduced.downcast::<PyTuple>()?;
    if !(2..=5).contains(&parts.len()) {
        return Err(PyTypeError::new_err("exception copy requires a 2..5 item reduction"));
    }
    let args = parts.get_item(1)?;
    let cloned = parts.get_item(0)?.call1(args.downcast::<PyTuple>()?)?;
    if parts.len() > 2 {
        let state = parts.get_item(2)?;
        if !state.is_none() {
            if cloned.hasattr("__setstate__")? {
                cloned.call_method1("__setstate__", (&state,))?;
            } else {
                let (dict, slots) = if let Ok(tuple) = state.downcast::<PyTuple>() {
                    if tuple.len() == 2 { (tuple.get_item(0)?, tuple.get_item(1)?) }
                    else { (state.clone(), py.None().into_bound(py)) }
                } else { (state.clone(), py.None().into_bound(py)) };
                if !dict.is_none() {
                    cloned.getattr("__dict__")?.call_method1("update", (&dict,))?;
                }
                if !slots.is_none() {
                    for (key, value) in slots.downcast::<PyDict>()?.iter() {
                        cloned.setattr(key.downcast::<pyo3::types::PyString>()?, value)?;
                    }
                }
            }
        }
    }
    if parts.len() > 3 {
        let items = parts.get_item(3)?;
        if !items.is_none() {
            for item in items.try_iter()? { cloned.call_method1("append", (item?,))?; }
        }
    }
    if parts.len() > 4 {
        let items = parts.get_item(4)?;
        if !items.is_none() {
            for item in items.try_iter()? {
                let item = item?;
                cloned.set_item(item.get_item(0)?, item.get_item(1)?)?;
            }
        }
    }
    Ok(cloned)
}

pub(super) fn snapshot<'py>(py: Python<'py>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let detached = if value.is_instance_of::<PyBaseExceptionGroup>() {
        let children = PyList::empty(py);
        for child in value.getattr("exceptions")?.try_iter()? {
            children.append(snapshot(py, &child?)?)?;
        }
        let derived=value.call_method1("derive", (children,))?;
        // derive selects the actual group subclass, but built-in derive drops
        // notes and custom diagnostic attributes. Keep those shallow fields.
        derived.getattr("__dict__")?.call_method1("update", (value.getattr("__dict__")?,))?;
        derived
    } else { shallow_copy(py, value)? };
    if detached.is(value) || !detached.is_instance_of::<PyBaseException>() {
        return Err(PyTypeError::new_err("exception snapshot must be a distinct exception"));
    }
    detached.setattr("__traceback__", py.None())?;
    detached.setattr("__cause__", py.None())?;
    detached.setattr("__context__", py.None())?;
    Ok(detached)
}

/// Snapshot every exception/cause/context/group edge without retaining any
/// source traceback. Native completion classification depends on this graph:
/// dropping a wrapped Unknown/cancel cause can manufacture a settled receipt.
/// The public single-node snapshot API deliberately keeps its old contract.
pub(super) fn snapshot_graph<'py>(py: Python<'py>, root: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    use std::collections::HashMap;
    let mut originals=HashMap::new();
    let mut pending=vec![root.clone()];
    while let Some(value)=pending.pop() {
        if value.is_none() || originals.contains_key(&(value.as_ptr() as usize)) {continue;}
        if !value.is_instance_of::<PyBaseException>() {
            return Err(PyTypeError::new_err("exception graph contains a non-exception"));
        }
        originals.insert(value.as_ptr() as usize,value.clone());
        pending.push(value.getattr("__cause__")?);
        pending.push(value.getattr("__context__")?);
        if value.is_instance_of::<PyBaseExceptionGroup>() {
            for child in value.getattr("exceptions")?.downcast::<PyTuple>()?.iter() {pending.push(child);}
        }
    }
    let mut copies:HashMap<usize,Bound<'py,PyAny>>=HashMap::new();
    let mut copy_ids=HashSet::new();
    // Group children form an acyclic structural tree, even when cause/context
    // edges cycle back to their group. Build children first without recursion;
    // link the possibly cyclic diagnostic graph only once all copies exist.
    let mut work=originals.values().map(|v|(v.clone(),false)).collect::<Vec<_>>();
    while let Some((value,children_ready))=work.pop() {
        let identity=value.as_ptr() as usize;
        if copies.contains_key(&identity) {continue;}
        let is_group=value.is_instance_of::<PyBaseExceptionGroup>();
        if is_group && !children_ready {
            work.push((value.clone(),true));
            for child in value.getattr("exceptions")?.downcast::<PyTuple>()?.iter() {
                if !copies.contains_key(&(child.as_ptr() as usize)) {work.push((child,false));}
            }
            continue;
        }
        let detached=if is_group {
            let children=PyList::empty(py);
            for child in value.getattr("exceptions")?.downcast::<PyTuple>()?.iter() {
                children.append(copies.get(&(child.as_ptr() as usize)).ok_or_else(||
                    PyRuntimeError::new_err("exception group child snapshot is absent"))?)?;
            }
            let derived=value.call_method1("derive",(&children,))?;
            if !derived.is_instance_of::<PyBaseExceptionGroup>() || !derived.get_type().is(&value.get_type())
                || originals.contains_key(&(derived.as_ptr() as usize)) {
                return Err(PyTypeError::new_err("exception group derive must return a detached group"));
            }
            let actual=derived.getattr("exceptions")?;
            let actual=actual.downcast::<PyTuple>()?;
            if actual.len()!=children.len() || actual.iter().zip(children.iter()).any(|(a,b)|!a.is(&b)) {
                return Err(PyTypeError::new_err("exception group derive must preserve detached children"));
            }
            derived.getattr("__dict__")?.call_method1("update",(value.getattr("__dict__")?,))?;
            derived
        }else{
            let detached=shallow_copy(py,&value)?;
            if !detached.get_type().is(&value.get_type()) {
                return Err(PyTypeError::new_err("exception graph copy must preserve the physical exception type"));
            }
            detached
        };
        if originals.contains_key(&(detached.as_ptr() as usize))
            || copy_ids.contains(&(detached.as_ptr() as usize))
            || !detached.is_instance_of::<PyBaseException>() {
            return Err(PyTypeError::new_err("exception graph snapshot must be a distinct exception"));
        }
        detached.setattr("__traceback__",py.None())?;
        detached.setattr("__cause__",py.None())?;
        detached.setattr("__context__",py.None())?;
        copy_ids.insert(detached.as_ptr() as usize);
        copies.insert(identity,detached);
    }
    for (identity,value) in &originals {
        let copy=&copies[identity];
        for edge in ["__cause__","__context__"] {
            let target=value.getattr(edge)?;
            if target.is_none() {copy.setattr(edge,py.None())?;}
            else {copy.setattr(edge,&copies[&(target.as_ptr() as usize)])?;}
        }
        // Setting __cause__ changes this flag; restore the actual original
        // presentation policy after linking both edges. Classification still
        // sees suppressed contexts, as required by the physical-fence ABI.
        copy.setattr("__suppress_context__",value.getattr("__suppress_context__")?)?;
    }
    copies.remove(&(root.as_ptr() as usize)).ok_or_else(||PyRuntimeError::new_err("exception root snapshot is absent"))
}

/// Render exception diagnostics without traceback frames or Python framework
/// helpers. This never classifies completion. Formatting failures cannot turn
/// a settled receipt into Unknown or erase its original primary diagnostic.
pub(super) fn diagnostic(py:Python<'_>,error:&PyErr,related:&[PyErr])->String {
    let mut seen=HashSet::new();
    let mut lines=Vec::new();
    let mut faults=Vec::new();
    for root in std::iter::once(error).chain(related.iter()) {
        let mut work=vec![(root.value(py).clone().into_any(),false)];
        while let Some((value,emit))=work.pop() {
            if value.is_none() {continue;}
            if emit {
                let name=value.get_type().name().map(|name|name.to_string()).unwrap_or_else(|_|"BaseException".into());
                match value.str() {
                    Ok(message)=>lines.push(format!("{name}: {message}")),
                    Err(fault)=>{lines.push(format!("{name}: <exception str() failed>"));faults.push(fault.get_type(py).name().map(|n|n.to_string()).unwrap_or_else(|_|"BaseException".into()));},
                }
                match value.getattr("__notes__") {
                    Ok(notes)=>match notes.try_iter() {
                        Ok(notes)=>for note in notes {
                            match note.and_then(|note|note.str().map(|s|s.to_string())) {
                                Ok(note)=>lines.push(note),Err(_)=>faults.push("exception note".into()),
                            }
                        },
                        Err(_)=>faults.push("exception notes".into()),
                    },
                    Err(fault) if fault.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)=>{},
                    Err(_)=>faults.push("exception notes access".into()),
                }
                continue;
            }
            if !seen.insert(value.as_ptr() as usize) {continue;}
            // Reverse stack order: visible cause/context, own text, then group
            // children in their original order. Repeated related errors dedup.
            if value.is_instance_of::<PyBaseExceptionGroup>() {
                match value.getattr("exceptions").and_then(|children|Ok(children.downcast::<PyTuple>()?.iter().collect::<Vec<_>>())) {
                    Ok(children)=>work.extend(children.into_iter().rev().map(|child|(child,false))),
                    Err(_)=>faults.push("exception group children".into()),
                }
            }
            work.push((value.clone(),true));
            let chain=(||->PyResult<Option<Bound<'_,PyAny>>> {
                let cause=value.getattr("__cause__")?;
                if !cause.is_none() {return Ok(Some(cause));}
                if !value.getattr("__suppress_context__")?.extract::<bool>()? {
                    let context=value.getattr("__context__")?;
                    if !context.is_none() {return Ok(Some(context));}
                }
                Ok(None)
            })();
            match chain {Ok(Some(cause))=>work.push((cause,false)),Ok(None)=>{},Err(_)=>faults.push("exception chain".into())}
        }
    }
    if !faults.is_empty() {lines.push(format!("[RPC error diagnostic formatting failed: {}]",faults.join(", ")));}
    lines.join("\n")
}

#[pyfunction]
fn snapshot_error<'py>(py: Python<'py>, error: Bound<'py, PyBaseException>) -> PyResult<Bound<'py, PyAny>> {
    snapshot(py, error.as_any())
}

#[pyfunction]
fn clear_completed_error_frames(py: Python<'_>, error: Bound<'_, PyBaseException>) -> PyResult<()> {
    let mut pending = vec![error.into_any().unbind()];
    let mut seen = HashSet::new();
    while let Some(current) = pending.pop() {
        let current = current.bind(py);
        if current.is_none() || !seen.insert(current.as_ptr() as usize) { continue; }
        let mut traceback = current.getattr("__traceback__")?;
        while !traceback.is_none() {
            if let Err(error) = traceback.getattr("tb_frame")?.call_method0("clear") {
                // An executing frame cannot be cleared; it owns its live locals.
                if !error.is_instance_of::<PyRuntimeError>(py) { return Err(error); }
            }
            traceback = traceback.getattr("tb_next")?;
        }
        pending.push(current.getattr("__cause__")?.unbind());
        pending.push(current.getattr("__context__")?.unbind());
        if current.is_instance_of::<PyBaseExceptionGroup>() {
            for child in current.getattr("exceptions")?.try_iter()? { pending.push(child?.unbind()); }
        }
    }
    Ok(())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(snapshot_error, module)?)?;
    module.add_function(wrap_pyfunction!(clear_completed_error_frames, module)?)
}

#[cfg(test)]
mod graph_tests {
    use super::*;
    fn scenario<'py>(py:Python<'py>,source:&str)->Bound<'py,PyDict> {
        let values=PyDict::new(py);
        py.run(&std::ffi::CString::new(source).unwrap(),Some(&values),Some(&values)).unwrap();
        values
    }
    #[test]
    fn diagnostics_keep_visible_causes_notes_groups_and_deduplicate_related_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let values=scenario(py,"cause=KeyError('original cause')\nprimary=ValueError('primary business failure')\nprimary.__cause__=cause\nprimary.add_note('numerical note')\ncleanup=ExceptionGroup('cleanup group',[RuntimeError('copy failure'),ValueError('close failure')])\ncause.__context__=primary\n");
            let primary=PyErr::from_value(values.get_item("primary").unwrap().unwrap());
            let cleanup=PyErr::from_value(values.get_item("cleanup").unwrap().unwrap());
            let text=diagnostic(py,&primary,&[primary.clone_ref(py),cleanup]);
            for needle in ["original cause","primary business failure","numerical note","cleanup group","copy failure","close failure"] {assert!(text.contains(needle),"{text}");}
            assert_eq!(text.matches("primary business failure").count(),1);
            assert!(text.find("original cause").unwrap()<text.find("primary business failure").unwrap());
        });
    }
    #[test]
    fn diagnostic_str_failure_cannot_prevent_error_delivery() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let values=scenario(py,"class BadString(ValueError):\n def __str__(self): raise RuntimeError('broken str')\nprimary=BadString('primary')\nprimary.add_note('note remains visible')\n");
            let primary=PyErr::from_value(values.get_item("primary").unwrap().unwrap());
            let text=diagnostic(py,&primary,&[]);
            assert!(text.contains("BadString: <exception str() failed>"));
            assert!(text.contains("note remains visible"));
            assert!(text.contains("diagnostic formatting failed: RuntimeError"));
        });
    }
    #[test]
    fn retained_snapshot_preserves_typed_wrapped_failure_without_source_frames() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let values=scenario(py,"class Unknown(RuntimeError): pass\ntry:\n try:\n  raise Unknown('physical receipt lost')\n except Unknown as failure:\n  raise ValueError('numerical wrapper') from failure\nexcept ValueError as failure:\n original=failure\n original.add_note('original note')\n");
            let original=values.get_item("original").unwrap().unwrap();
            let result=snapshot_graph(py,&original).unwrap();
            assert!(!result.is(&original));
            assert!(result.getattr("__traceback__").unwrap().is_none());
            let cause=result.getattr("__cause__").unwrap();
            assert!(cause.is_instance(&values.get_item("Unknown").unwrap().unwrap()).unwrap());
            assert!(cause.is(&result.getattr("__context__").unwrap()));
            assert!(!cause.is(&original.getattr("__cause__").unwrap()));
            assert!(cause.getattr("__traceback__").unwrap().is_none());
            assert!(!original.getattr("__traceback__").unwrap().is_none());
            assert_eq!(result.getattr("__notes__").unwrap().extract::<Vec<String>>().unwrap(),vec!["original note"]);
            // The public single-node SDK contract remains intentionally shallow.
            let single=snapshot(py,&original).unwrap();
            assert!(single.getattr("__cause__").unwrap().is_none());
            assert!(single.getattr("__context__").unwrap().is_none());
        });
    }
    #[test]
    fn invalid_business_copy_cannot_erase_uncertainty_or_mutate_original() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let values=scenario(py,"class Unknown(RuntimeError):\n def __copy__(self): return ValueError('lost physical type')\nclass Aliased(RuntimeError):\n def __copy__(self): return self\nclass BadGroup(ExceptionGroup):\n def derive(self, children): return ExceptionGroup('wrong children', self.exceptions)\na=Unknown('physical uncertainty')\nb=Aliased('original')\ng=BadGroup('group',[ValueError('child')])\n");
            for name in ["a","b","g"] {
                let original=values.get_item(name).unwrap().unwrap();
                assert!(snapshot_graph(py,&original).is_err());
                let retained=super::super::python::capture_error(PyErr::from_value(original.clone()));
                assert!(retained.value(py).as_any().is(&original));
            }
        });
    }
    #[test]
    fn retained_group_aliases_and_context_cycles_are_detached_once() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let values=scenario(py,"child=RuntimeError('unknown child')\nother=ValueError('numerical sibling')\nroot=ExceptionGroup('physical group',[child,child,other])\nroot.add_note('group note')\nchild.__cause__=root\nother.__context__=child\nroot.__context__=other\nroot.__suppress_context__=True\n");
            let original=values.get_item("root").unwrap().unwrap();
            let result=snapshot_graph(py,&original).unwrap();
            let children=result.getattr("exceptions").unwrap();
            let first=children.get_item(0).unwrap();
            assert!(first.is(&children.get_item(1).unwrap()));
            assert!(first.getattr("__cause__").unwrap().is(&result));
            assert!(children.get_item(2).unwrap().getattr("__context__").unwrap().is(&first));
            assert!(result.getattr("__context__").unwrap().is(&children.get_item(2).unwrap()));
            assert!(result.getattr("__suppress_context__").unwrap().extract::<bool>().unwrap());
            assert_eq!(result.getattr("__notes__").unwrap().extract::<Vec<String>>().unwrap(),vec!["group note"]);
            for index in 0..3 {
                let child=children.get_item(index).unwrap();
                assert!(!child.is(&original.getattr("exceptions").unwrap().get_item(index).unwrap()));
                assert!(child.getattr("__traceback__").unwrap().is_none());
            }
            assert!(values.get_item("child").unwrap().unwrap().getattr("__cause__").unwrap().is(&original));
        });
    }
}

#[cfg(test)]
mod physical_failure_tests {
    use super::*;
    #[test]
    fn follows_typed_graphs_and_native_settled_cut_without_string_matching() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module=PyModule::from_code(py,c"class Unknown(RuntimeError): pass\nclass Settled(RuntimeError): pass\nunknown=Unknown('fence')\nplain=ValueError('EngineTerminalUnconfirmed Unknown timeout')\nwrapped=RuntimeError('wrapper')\nwrapped.__context__=unknown\nwrapped.__suppress_context__=True\nunknown.__cause__=wrapped\ngroup=BaseExceptionGroup('group',[plain,wrapped])\nsettled=Settled('physically drained')\nsettled.__cause__=unknown\n",c"physical_types.py",c"physical_types").unwrap();
            let types=PhysicalFailureTypes::new(py,vec![module.getattr("Unknown").unwrap().unbind()],vec![module.getattr("Settled").unwrap().unbind()]).unwrap();
            for name in ["unknown","wrapped","group"] {
                assert!(types.unconfirmed(py,&PyErr::from_value(module.getattr(name).unwrap())).unwrap());
            }
            for name in ["plain","settled"] {
                assert!(!types.unconfirmed(py,&PyErr::from_value(module.getattr(name).unwrap())).unwrap());
            }
        });
    }
}
