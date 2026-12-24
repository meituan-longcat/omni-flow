//! Callback-free actual attribute resolution for frozen typed RPC bindings.
//!
//! Build contract: CPython, full (non-abi3) C API, GIL enabled. build.rs checks
//! this before compiling. All borrowed pointers below stay under the GIL; no
//! lookup calls Python getattr/getattribute, __dict__, __get__, hash or __eq__.
//! Nothing here is cached: each check reads the current instance dict, type,
//! MRO and class dicts, including whole-dict/class/base replacements.
use pyo3::{
    exceptions::{PyAttributeError, PyValueError},
    ffi,
    prelude::*,
    types::PyString,
};

pub(super) enum Attribute<'py> {
    Missing,
    Plain(Bound<'py, PyAny>),
    /// An exact Python function binds only a Python method, not a native
    /// endpoint. It may enter the separately permitted numerical business ABI.
    Function,
    Descriptor,
}

fn refusal(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

/// Iterate exact Unicode keys instead of PyDict_GetItem: a malicious non-str
/// key with a colliding hash must never run __eq__ during a resource preflight.
unsafe fn lookup<'py>(
    py: Python<'py>,
    dict: *mut ffi::PyObject,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if ffi::PyDict_CheckExact(dict) == 0 {
        return Err(refusal(
            "native RPC static binding requires an exact attribute dict",
        ));
    }
    let mut position = 0;
    let mut key = std::ptr::null_mut();
    let mut value = std::ptr::null_mut();
    let mut found = None;
    while ffi::PyDict_Next(dict, &mut position, &mut key, &mut value) != 0 {
        if ffi::PyUnicode_CheckExact(key) == 0 {
            return Err(refusal(
                "native RPC static binding rejects non-exact-string attribute keys",
            ));
        }
        let comparison = ffi::PyUnicode_Compare(key, name.as_ptr());
        if comparison == -1 && !ffi::PyErr_Occurred().is_null() {
            return Err(PyErr::fetch(py));
        }
        if comparison == 0 {
            found = Some(Bound::from_borrowed_ptr(py, value));
        }
    }
    Ok(found)
}

pub(super) fn inspect<'py>(
    py: Python<'py>,
    object: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Attribute<'py>> {
    // SAFETY: only the checked CPython/full API build is supported. GIL is
    // held throughout. The object and every retained Bound own their refs.
    unsafe {
        let class = ffi::Py_TYPE(object.as_ptr());
        if (*class).tp_getattr.is_some()
            || !(*class).tp_getattro.is_some_and(|getter| {
                std::ptr::fn_addr_eq(getter, ffi::PyObject_GenericGetAttr as ffi::getattrofunc)
            })
        {
            return Err(refusal(
                "native RPC static binding rejects custom __getattribute__/__getattr__",
            ));
        }
        let name = PyString::new(py, name);
        let mro = (*class).tp_mro;
        if mro.is_null() || ffi::PyTuple_CheckExact(mro) == 0 {
            return Err(refusal(
                "native RPC static binding requires a ready exact type MRO",
            ));
        }
        let mut class_value = None;
        for index in 0..ffi::PyTuple_Size(mro) {
            let base = ffi::PyTuple_GetItem(mro, index).cast::<ffi::PyTypeObject>();
            if base.is_null() {
                return Err(PyErr::fetch(py));
            }
            let dict = (*base).tp_dict;
            if !dict.is_null() {
                if let Some(value) = lookup(py, dict, &name)? {
                    class_value = Some(value);
                    break;
                }
            }
        }
        // CPython data descriptors precede instance attributes. Never inspect
        // an instance shadow and accidentally bypass a newly installed setter.
        if let Some(value) = &class_value {
            let descriptor = ffi::Py_TYPE(value.as_ptr());
            if (*descriptor).tp_descr_get.is_some() && (*descriptor).tp_descr_set.is_some() {
                return Ok(Attribute::Descriptor);
            }
        }
        let dict = ffi::PyObject_GenericGetDict(object.as_ptr(), std::ptr::null_mut());
        if dict.is_null() {
            let error = PyErr::fetch(py);
            if !error.is_instance_of::<PyAttributeError>(py) {
                return Err(error);
            }
        } else {
            let dict = Bound::from_owned_ptr(py, dict);
            if let Some(value) = lookup(py, dict.as_ptr(), &name)? {
                return Ok(Attribute::Plain(value));
            }
        }
        match class_value {
            None => Ok(Attribute::Missing),
            Some(value) if (*ffi::Py_TYPE(value.as_ptr())).tp_descr_get.is_some() => {
                if ffi::PyFunction_Check(value.as_ptr()) != 0 {
                    Ok(Attribute::Function)
                } else {
                    Ok(Attribute::Descriptor)
                }
            }
            Some(value) => Ok(Attribute::Plain(value)),
        }
    }
}

pub(super) fn declared<'py>(
    py: Python<'py>,
    object: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    match inspect(py, object, name)? {
        Attribute::Plain(value) => Ok(value),
        Attribute::Missing => Err(refusal("declared native RPC binding is missing")),
        Attribute::Function | Attribute::Descriptor => Err(refusal(
            "declared native RPC binding requires descriptor-free typed identity",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;
    fn code(py: Python<'_>, locals: &Bound<'_, PyDict>, source: &str) {
        py.run(
            &std::ffi::CString::new(source).unwrap(),
            Some(locals),
            Some(locals),
        )
        .unwrap();
    }
    fn unchanged(py: Python<'_>, locals: &Bound<'_, PyDict>) {
        code(py, locals, "assert hits == [], hits");
    }
    // Local Python binding tests only. They make no resource/fence claims.
    #[test]
    fn data_descriptor_wins_without_running_property_or_dict_override() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            code(py, &locals, "hits=[]\nclass Scheduler:\n @property\n def endpoint(self):\n  hits.append('property')\n  raise AssertionError('descriptor executed')\ns=Scheduler()\ns.__dict__['endpoint']=object()\n");
            let object = locals.get_item("s").unwrap().unwrap();
            assert!(declared(py, &object, "endpoint").is_err());
            unchanged(py, &locals);
        });
    }
    #[test]
    fn custom_getattribute_is_rejected_without_invoking_it() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            code(py, &locals, "hits=[]\nclass Scheduler:\n def __getattribute__(self,name):\n  hits.append(name)\n  raise AssertionError('getattribute executed')\ns=Scheduler()\n");
            let object = locals.get_item("s").unwrap().unwrap();
            assert!(declared(py, &object, "endpoint").is_err());
            unchanged(py, &locals);
        });
    }
    #[test]
    fn current_dict_class_and_mro_are_resolved_without_cached_authority() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            code(py, &locals, "hits=[]\na=object()\nb=object()\nc=object()\nclass Base: endpoint=a\nclass Other: endpoint=c\nclass Scheduler(Base): pass\nclass Alternate: endpoint=b\ns=Scheduler()\n");
            let object = locals.get_item("s").unwrap().unwrap();
            let check = |expected: &str| {
                let result = declared(py, &object, "endpoint").unwrap();
                assert!(result.is(&locals.get_item(expected).unwrap().unwrap()));
            };
            check("a");
            code(py, &locals, "s.endpoint=b");
            check("b");
            code(py, &locals, "s.__dict__={'endpoint':c}");
            check("c");
            code(py, &locals, "s.__dict__={}\nBase.endpoint=b");
            check("b");
            code(py, &locals, "Scheduler.__bases__=(Other,)");
            check("c");
            code(py, &locals, "s.__class__=Alternate");
            check("b");
            unchanged(py, &locals);
        });
    }
    #[test]
    fn instance_shadow_precedes_nondata_function_without_binding_it() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            code(py, &locals, "hits=[]\nclass Scheduler:\n def numerical(self): hits.append('function')\ns=Scheduler()\na=object()\n");
            let object = locals.get_item("s").unwrap().unwrap();
            assert!(matches!(
                inspect(py, &object, "numerical").unwrap(),
                Attribute::Function
            ));
            assert!(declared(py, &object, "numerical").is_err());
            code(py, &locals, "s.numerical=a");
            assert!(declared(py, &object, "numerical")
                .unwrap()
                .is(&locals.get_item("a").unwrap().unwrap()));
            unchanged(py, &locals);
        });
    }
    #[test]
    fn nonstring_dict_keys_cannot_run_equality_during_lookup() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            code(py, &locals, "hits=[]\nclass Key:\n def __hash__(self): return hash('endpoint')\n def __eq__(self,other):\n  hits.append('eq')\n  raise AssertionError('key equality executed')\nclass Scheduler: pass\ns=Scheduler()\ns.__dict__={Key():object()}\nhits.clear()\n");
            let object = locals.get_item("s").unwrap().unwrap();
            assert!(declared(py, &object, "endpoint").is_err());
            unchanged(py, &locals);
        });
    }
}
