//! Explicit record bindings at a Python/native boundary. No executor or cache.
//! Only declared, unchanged implementations may be captured without invoking
//! their Python serializer. User subclasses and instance overrides stay Python.
use pyo3::{prelude::*, types::{PyDict, PyList, PyTuple, PyBool, PyInt, PyFloat, PyString, PyType}};

fn static_attribute<'py>(namespaces:&[Bound<'py,PyAny>],name:&str)->PyResult<Option<Bound<'py,PyAny>>> {
    for values in namespaces {
        if values.contains(name)? {return Ok(Some(values.get_item(name)?));}
    }
    Ok(None)
}

pub struct RecordBinding<'py> {
    pub class: Bound<'py, PyAny>,
    methods: Vec<(String, Bound<'py, PyAny>)>,
    pub fields: Vec<String>,
}
impl<'py> RecordBinding<'py> {
    pub fn new(declaration: &Bound<'py, PyAny>) -> PyResult<Self> {
        Ok(Self {
            class: declaration.get_item(0)?,
            methods: declaration.get_item(1)?.try_iter()?.map(|item| {
                let item=item?; Ok((item.get_item(0)?.extract()?, item.get_item(1)?))
            }).collect::<PyResult<_>>()?,
            fields: declaration.get_item(2)?.extract()?,
        })
    }
    pub fn unchanged(&self) -> PyResult<bool> {
        // Static inspection must not itself invoke a user's descriptor or
        // metaclass hooks while deciding whether a native binding applies.
        if !self.class.get_type().is(&self.class.py().get_type::<PyType>()) {return Ok(false);}
        let namespaces=self.class.getattr("__mro__")?.try_iter()?
            .map(|base|base?.getattr("__dict__")).collect::<PyResult<Vec<_>>>()?;
        for (name, original) in &self.methods {
            match static_attribute(&namespaces,name)? {
                Some(current) if current.is(original)=>{},
                None if original.is_none()=>{},
                _=>return Ok(false),
            }
        }
        // A data descriptor can supersede an instance dictionary field.
        for name in &self.fields {
            if let Some(value)=static_attribute(&namespaces,name)? {
                if !(value.is_none() || value.is_exact_instance_of::<PyBool>()
                    || value.is_exact_instance_of::<PyInt>() || value.is_exact_instance_of::<PyFloat>()
                    || value.is_exact_instance_of::<PyString>()) {return Ok(false);}
            }
        }
        Ok(true)
    }
    pub fn capture(&self, value: &Bound<'py, PyAny>) -> PyResult<Option<Vec<(String, Bound<'py, PyAny>)>>> {
        if !value.get_type().is(&self.class) || !self.unchanged()? { return Ok(None); }
        let Ok(values)=value.getattr("__dict__") else {return Ok(None)};
        let Ok(values)=values.downcast_exact::<PyDict>() else { return Ok(None) };
        // An instance can replace a declared method without changing its type.
        for (name, _) in &self.methods {
            if values.contains(name)? { return Ok(None); }
        }
        let mut fields=Vec::with_capacity(self.fields.len());
        for name in &self.fields {
            let Some(value)=values.get_item(name)? else { return Ok(None) };
            fields.push((name.clone(), value));
        }
        Ok(Some(fields))
    }
    /// The binding declares native construction semantics. The caller performs
    /// schema validation before invoking this Python object allocation boundary.
    pub fn construct(&self, py: Python<'py>, fields: &[(String, Bound<'py, PyAny>)]) -> PyResult<Bound<'py, PyAny>> {
        if !self.unchanged()? {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("native record binding changed"));
        }
        let values=PyDict::new(py);
        for (name,value) in fields { values.set_item(name,value)?; }
        let object=self.class.call_method1("__new__",(&self.class,))?;
        object.setattr("__dict__",values)?;
        Ok(object)
    }
}

/// Interpreter-free snapshot. Integer text preserves values beyond u64/i64.
pub enum OwnedValue {
    Null, Bool(bool), Integer(String), Float(f64), String(String),
    Sequence(Vec<OwnedValue>), Mapping(Vec<(String, OwnedValue)>),
}
/// Capture exact builtins only: custom iteration, deepcopy and coercion remain
/// actual user callbacks. None means the caller must use that custom boundary.
pub fn capture_owned(value: &Bound<'_, PyAny>) -> PyResult<Option<OwnedValue>> {
    fn capture(value:&Bound<'_,PyAny>, ancestors:&mut Vec<usize>)->PyResult<Option<OwnedValue>> {
        if value.is_none(){return Ok(Some(OwnedValue::Null));}
        if value.is_exact_instance_of::<PyBool>(){return Ok(Some(OwnedValue::Bool(value.extract()?)));}
        if value.is_exact_instance_of::<PyInt>(){return Ok(Some(OwnedValue::Integer(value.str()?.to_str()?.into())));}
        if value.is_exact_instance_of::<PyFloat>(){return Ok(Some(OwnedValue::Float(value.extract()?)));}
        if value.is_exact_instance_of::<PyString>(){return Ok(Some(OwnedValue::String(value.extract()?)));}
        let id=value.as_ptr() as usize;
        if ancestors.len()>=64 || ancestors.contains(&id){return Ok(None);}
        ancestors.push(id);
        let result=(|| {
            if value.is_exact_instance_of::<PyList>() || value.is_exact_instance_of::<PyTuple>() {
                let mut values=Vec::with_capacity(value.len()?);
                for i in 0..value.len()? {
                    let Some(item)=capture(&value.get_item(i)?,ancestors)? else{return Ok(None)};
                    values.push(item);
                }
                return Ok(Some(OwnedValue::Sequence(values)));
            }
            if let Ok(values)=value.downcast_exact::<PyDict>() {
                let mut fields=Vec::with_capacity(values.len());
                for (name,value) in values.iter() {
                    if !name.is_exact_instance_of::<PyString>() {return Ok(None);}
                    let Some(value)=capture(&value,ancestors)? else{return Ok(None)};
                    fields.push((name.extract()?,value));
                }
                return Ok(Some(OwnedValue::Mapping(fields)));
            }
            Ok(None)
        })();
        ancestors.pop(); result
    }
    capture(value,&mut Vec::new())
}
