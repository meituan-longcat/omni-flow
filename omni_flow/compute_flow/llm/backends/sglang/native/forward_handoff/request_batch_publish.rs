//! Exact startup numerical callback binding. This stores no request resources,
//! completion state or scheduler registry. FutureMap's actual override remains
//! the numerical implementation; runtime cannot inject an arbitrary callback.
use pyo3::{prelude::*, exceptions::PyTypeError, types::PyTuple};

enum CallableIdentity {
    Object(Py<PyAny>),
    Method {function:Py<PyAny>,receiver:Py<PyAny>},
}
pub(super) struct NumericalPublishBinding {identity:CallableIdentity}

impl NumericalPublishBinding {
    pub(super) fn capture(py:Python<'_>,actual:&Bound<'_,PyAny>)->PyResult<Self> {
        if !actual.is_callable() {return Err(PyTypeError::new_err("actual numerical publish implementation must be callable"));}
        let method=py.import("types")?.getattr("MethodType")?;
        let identity=if actual.get_type().is(&method) {
            CallableIdentity::Method {function:actual.getattr("__func__")?.unbind(),receiver:actual.getattr("__self__")?.unbind()}
        }else {CallableIdentity::Object(actual.clone().unbind())};
        Ok(Self{identity})
    }
    pub(super) fn validate(&self,py:Python<'_>,callback:&Bound<'_,PyAny>,indices:&Bound<'_,PyAny>)->PyResult<()> {
        let reject=||PyTypeError::new_err("numerical on_publish must be the startup-bound actual method with the current request indices");
        // Exact built-in partial only: an overriding __call__ cannot smuggle
        // unrelated resource work through a valid-looking function/args pair.
        if !callback.get_type().is(&py.import("functools")?.getattr("partial")?) {return Err(reject());}
        let function=callback.getattr("func")?;
        let same=match &self.identity {
            CallableIdentity::Object(actual)=>function.is(actual.bind(py)),
            CallableIdentity::Method{function:actual,receiver}=> {
                function.get_type().is(&py.import("types")?.getattr("MethodType")?)
                    && function.getattr("__func__")?.is(actual.bind(py))
                    && function.getattr("__self__")?.is(receiver.bind(py))
            },
        };
        let args=callback.getattr("args")?;
        let args=args.downcast::<PyTuple>()?;
        if !same || args.len()!=1 || !args.get_item(0)?.is(indices) || callback.getattr("keywords")?.len()?!=0 {
            return Err(reject());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;
    use std::ffi::CString;
    #[test]
    fn actual_override_identity_and_indices_are_preserved() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals=PyDict::new(py);
            py.run(&CString::new("class Base:\n def publish(self, indices, values): pass\nclass Override(Base):\n def publish(self, indices, values): pass\na=Override()\nb=Override()\nindices=object()\nother=object()\n").unwrap(),None,Some(&locals)).unwrap();
            let a=locals.get_item("a").unwrap().unwrap();
            let b=locals.get_item("b").unwrap().unwrap();
            let indices=locals.get_item("indices").unwrap().unwrap();
            let actual=a.getattr("publish").unwrap();
            let bound=NumericalPublishBinding::capture(py,&actual).unwrap();
            let partial=py.import("functools").unwrap().getattr("partial").unwrap();
            let valid=partial.call1((a.getattr("publish").unwrap(),&indices)).unwrap();
            bound.validate(py,&valid,&indices).unwrap();
            assert!(bound.validate(py,&partial.call1((b.getattr("publish").unwrap(),&indices)).unwrap(),&indices).is_err());
            assert!(bound.validate(py,&partial.call1((&actual,locals.get_item("other").unwrap().unwrap())).unwrap(),&indices).is_err());
            assert!(bound.validate(py,&actual,&indices).is_err());
            let base=locals.get_item("Base").unwrap().unwrap().getattr("publish").unwrap();
            let inherited=py.import("types").unwrap().getattr("MethodType").unwrap().call1((base,&a)).unwrap();
            assert!(bound.validate(py,&partial.call1((inherited,&indices)).unwrap(),&indices).is_err());
            // A real instance override is retained as that exact callable.
            a.setattr("publish",py.eval(&CString::new("lambda indices, values: None").unwrap(),None,None).unwrap()).unwrap();
            let override_=a.getattr("publish").unwrap();
            let instance=NumericalPublishBinding::capture(py,&override_).unwrap();
            instance.validate(py,&partial.call1((&override_,&indices)).unwrap(),&indices).unwrap();
            assert!(bound.validate(py,&partial.call1((&override_,&indices)).unwrap(),&indices).is_err());
        });
    }
}
