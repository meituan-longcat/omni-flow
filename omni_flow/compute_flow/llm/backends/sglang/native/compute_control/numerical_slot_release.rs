//! Explicit SGLang numerical-only recycling after physical Terminal AND the
//! all-rank original sender receipt. This is not an MM or retirement authority.
use pyo3::{
    exceptions::{PyAttributeError, PyTypeError},
    prelude::*,
};

struct Method {
    owner: Py<PyAny>,
    function: Py<PyAny>,
    name: String,
}
impl Method {
    fn capture(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !value
            .get_type()
            .is(&py.import("types")?.getattr("MethodType")?)
        {
            return Err(PyTypeError::new_err(
                "numerical slot declaration requires an actual bound method",
            ));
        }
        let function = value.getattr("__func__")?;
        if !function
            .getattr("__omni_numerical_slot_method__")?
            .is(&function)
        {
            return Err(PyTypeError::new_err(
                "actual numerical slot method lacks its own declaration",
            ));
        }
        let owner = value.getattr("__self__")?;
        if owner.is_none() {
            return Err(PyTypeError::new_err(
                "numerical slot method must bind its actual pool",
            ));
        }
        Ok(Self {
            name: function.getattr("__name__")?.extract()?,
            owner: owner.unbind(),
            function: function.unbind(),
        })
    }
    fn check(&self, py: Python<'_>) -> PyResult<()> {
        let actual = self.owner.bind(py).getattr(self.name.as_str())?;
        if !actual.getattr("__self__")?.is(self.owner.bind(py))
            || !actual.getattr("__func__")?.is(self.function.bind(py))
        {
            return Err(PyTypeError::new_err(
                "numerical slot implementation changed after startup binding",
            ));
        }
        Ok(())
    }
}
struct Dependency {
    owner: Py<PyAny>,
    name: &'static str,
    value: Option<Py<PyAny>>,
}
impl Dependency {
    fn get(py: Python<'_>, owner: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        match owner.getattr(name) {
            Ok(value) => Ok(Some(value.unbind())),
            Err(error) if error.is_instance_of::<PyAttributeError>(py) => Ok(None),
            Err(error) => Err(error),
        }
    }
    fn check(&self, py: Python<'_>) -> PyResult<()> {
        let actual = Self::get(py, self.owner.bind(py), self.name)?;
        match (&self.value, actual) {
            (None, None) => Ok(()),
            (Some(expected), Some(actual)) if actual.bind(py).is(expected.bind(py)) => Ok(()),
            _ => Err(PyTypeError::new_err(
                "numerical slot dependency changed after startup binding",
            )),
        }
    }
}
#[pyclass(name = "NativeNumericalSlotRelease")]
pub(crate) struct NativeNumericalSlotRelease {
    free: Py<PyAny>,
    mamba: Option<Py<PyAny>>,
    methods: Vec<Method>,
    dependencies: Vec<Dependency>,
}
#[pymethods]
impl NativeNumericalSlotRelease {
    #[new]
    #[pyo3(signature=(free,mamba,methods))]
    fn new(
        py: Python<'_>,
        free: Py<PyAny>,
        mamba: Option<Py<PyAny>>,
        methods: Vec<Py<PyAny>>,
    ) -> PyResult<Self> {
        let mut bindings = methods
            .iter()
            .map(|method| Method::capture(py, method.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        bindings.push(Method::capture(py, free.bind(py))?);
        if let Some(method) = &mamba {
            bindings.push(Method::capture(py, method.bind(py))?);
        }
        for method in &bindings {
            method.check(py)?;
        }
        let owner = free.bind(py).getattr("__self__")?;
        if let Some(method) = &mamba {
            if !method.bind(py).getattr("__self__")?.is(&owner) {
                return Err(PyTypeError::new_err(
                    "auxiliary numerical release must bind the same original pool",
                ));
            }
        }
        let dependencies = ["_aux_cache", "mamba_allocator"]
            .into_iter()
            .map(|name| {
                Ok(Dependency {
                    owner: owner.clone().unbind(),
                    name,
                    value: Dependency::get(py, &owner, name)?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            free,
            mamba,
            methods: bindings,
            dependencies,
        })
    }
}
impl NativeNumericalSlotRelease {
    pub(super) fn release(&self, py: Python<'_>, request: &Bound<'_, PyAny>) -> PyResult<()> {
        for method in &self.methods {
            method.check(py)?;
        }
        for dependency in &self.dependencies {
            dependency.check(py)?;
        }
        let kv = request.getattr("kv")?;
        let holds_kv = kv.getattr("holds_kv")?.extract::<bool>()?;
        let holds_mamba = kv.getattr("holds_mamba")?.extract::<bool>()?;
        if !holds_kv && !holds_mamba {
            return Ok(());
        }
        let mark = kv.getattr("mark_kv_released")?;
        Method::capture(py, &mark)?;
        if holds_mamba {
            self.mamba.as_ref().ok_or_else(||PyTypeError::new_err("actual row has auxiliary numerical slots without a startup release binding"))?.bind(py).call1((request,))?;
        }
        if holds_kv {
            self.free.bind(py).call1((request,))?;
        }
        mark.call0()?;
        Ok(())
    }
}
