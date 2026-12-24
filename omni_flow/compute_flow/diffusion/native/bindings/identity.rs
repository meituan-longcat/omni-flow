//! Iterative DTO projection for the existing versioned Compute identity ABI.
use pyo3::{prelude::*,types::{PyBool,PyBytes,PyFloat,PyInt,PyString,PyTuple,PyList,PySet,PyFrozenSet,PyType},class::gc::{PyVisit,PyTraverseError}};
use serde_json::{json,Value};
use std::collections::HashSet;
pyo3::create_exception!(omni_flow_data_flow_v2_native,NativeIdentityError,pyo3::exceptions::PyValueError);
fn invalid(message:impl Into<String>)->PyErr {NativeIdentityError::new_err(message.into())}
fn qualified(value:&Bound<'_,PyAny>)->PyResult<String> {
    let class=value.get_type();
    Ok(format!("{}.{}",class.getattr("__module__")?.extract::<String>()?,class.getattr("__qualname__")?.extract::<String>()?))
}
enum Shape {Sequence(&'static str,usize),Mapping(usize),Data(String,Vec<String>)}
enum Step {Enter(Py<PyAny>),Finish(Py<PyAny>,Shape)}
#[pyclass(name="NativeIdentityCodec",frozen)]
pub struct Codec {frozen:Py<PyAny>,request:Py<PyAny>,mapping:Py<PyAny>,enumeration:Py<PyAny>,field:Py<PyAny>}
impl Codec {
    pub(crate) fn capture(&self,py:Python<'_>,value:&Bound<'_,PyAny>)->PyResult<Value> {
        let mut steps=vec![Step::Enter(value.clone().unbind())];
        let mut values=Vec::<Value>::new();let mut ancestors=HashSet::new();
        while let Some(step)=steps.pop() {
            match step {
                Step::Finish(owner,shape)=>{
                    ancestors.remove(&(owner.as_ptr() as usize));
                    let count=match &shape {Shape::Sequence(_,n)=>*n,Shape::Mapping(n)=>*n*2,Shape::Data(_,fields)=>fields.len()};
                    let items=values.split_off(values.len()-count);
                    values.push(match shape {
                        Shape::Sequence(tag,_)=>{
                            let mut items=items;
                            if tag=="set" {items.sort_by_cached_key(Value::to_string);}
                            json!([tag,items])
                        },
                        Shape::Mapping(_)=>{
                            let mut pairs=items.chunks_exact(2).map(|pair|(pair[0].to_string(),json!([pair[0],pair[1]]))).collect::<Vec<_>>();
                            pairs.sort_by(|a,b|a.0.cmp(&b.0));
                            json!(["mapping",pairs.into_iter().map(|(_,pair)|pair).collect::<Vec<_>>()])
                        },
                        Shape::Data(name,fields)=>json!(["dataclass",name,fields.into_iter().zip(items).map(|(key,value)|json!([key,value])).collect::<Vec<_>>()]),
                    });
                },
                Step::Enter(value)=>{
                    let value=value.bind(py);
                    let leaf=if value.is_none() {Some(json!(["none"]))}
                    else if value.is_instance_of::<PyBool>() {Some(json!(["bool",value.extract::<bool>()?]))}
                    else if value.is_instance_of::<PyInt>() {Some(json!(["int",value.str()?.to_str()?]))}
                    else if value.is_instance_of::<PyFloat>() {Some(json!(["float",omni_flow_diffusion_v2::identity::float_hex(value.extract()?).map_err(invalid)?]))}
                    else if value.is_instance_of::<PyString>() {Some(json!(["str",value.extract::<String>()?]))}
                    else if let Ok(bytes)=value.downcast::<PyBytes>() {Some(json!(["bytes",base64::encode(bytes.as_bytes())]))}
                    else if value.is_instance(self.request.bind(py))? {
                        Some(json!(["dataclass","omni_flow.control_flow.protocol.ids.RequestKey",[
                            ["session_id",["str",value.getattr("session_id")?.extract::<String>()?]],
                            ["gc_id",["str",value.getattr("gc_id")?.extract::<String>()?]]]]))
                    }
                    else if value.is_instance(self.enumeration.bind(py))? {Some(json!(["enum",qualified(value)?,value.getattr("name")?.extract::<String>()?]))}
                    else {None};
                    if let Some(leaf)=leaf {values.push(leaf);continue}
                    let marker=value.as_ptr() as usize;
                    if !ancestors.insert(marker) {return Err(pyo3::exceptions::PyRecursionError::new_err("reference cycle in canonical identity"))}
                    let mut children=Vec::<Py<PyAny>>::new();
                    let shape=if value.is_instance(self.mapping.bind(py))? {
                        let entries=if value.get_type().as_any().is(self.frozen.bind(py)) {value.getattr("_items")?}else{value.call_method0("items")?};
                        for pair in entries.try_iter()? {
                            let pair=pair?;children.push(pair.get_item(0)?.unbind());children.push(pair.get_item(1)?.unbind());
                        }
                        Shape::Mapping(children.len()/2)
                    } else {
                        let fields=if value.is_instance_of::<PyType>() {None}else{
                            match value.getattr("__dataclass_fields__") {
                                Ok(fields)=>Some(fields),
                                Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)=>None,
                                Err(error)=>return Err(error),
                            }
                        };
                        if let Some(fields)=fields {
                            let mut names=Vec::new();
                            for field in fields.call_method0("values")?.try_iter()? {
                                let field=field?;
                                if !field.getattr("_field_type")?.is(self.field.bind(py)) {continue}
                                let name:String=field.getattr("name")?.extract()?;
                                children.push(value.getattr(name.as_str())?.unbind());names.push(name);
                            }
                            Shape::Data(qualified(value)?,names)
                        } else {
                            let tag=if value.is_instance_of::<PyTuple>() {"tuple"}
                                else if value.is_instance_of::<PyList>() {"list"}
                                else if value.is_instance_of::<PySet>()||value.is_instance_of::<PyFrozenSet>() {"set"}
                                else{return Err(invalid(format!("value of type {} has no canonical representation",qualified(value)?)))};
                            for item in value.try_iter()? {children.push(item?.unbind());}
                            Shape::Sequence(tag,children.len())
                        }
                    };
                    steps.push(Step::Finish(value.clone().unbind(),shape));
                    steps.extend(children.into_iter().rev().map(Step::Enter));
                }
            }
        }
        values.pop().ok_or_else(||invalid("empty canonical projection"))
    }
}
#[pymethods]
impl Codec {
    #[new]
    fn new(py:Python<'_>,frozen:Py<PyAny>,request:Py<PyAny>)->PyResult<Self> {
        Ok(Self {frozen,request,mapping:py.import("collections.abc")?.getattr("Mapping")?.unbind(),
            enumeration:py.import("enum")?.getattr("Enum")?.unbind(),field:py.import("dataclasses")?.getattr("_FIELD")?.unbind()})
    }
    fn canonical<'py>(&self,py:Python<'py>,value:&Bound<'py,PyAny>)->PyResult<Bound<'py,PyBytes>> {
        let value=self.capture(py,value)?;
        let bytes=py.allow_threads(move ||serde_json::to_vec(&value)).map_err(|error|invalid(error.to_string()))?;
        Ok(PyBytes::new(py,&bytes))
    }
    fn digest(&self,py:Python<'_>,namespace:&str,parts:&Bound<'_,PyTuple>)->PyResult<String> {
        if namespace.trim().is_empty() {return Err(invalid("namespace must be a non-empty string"))}
        let parts=self.capture(py,parts.as_any())?;
        Ok(py.allow_threads(move ||omni_flow_diffusion_v2::identity::digest(namespace,parts)))
    }
    fn __traverse__(&self,visit:PyVisit<'_>)->Result<(),PyTraverseError> {
        for value in [&self.frozen,&self.request,&self.mapping,&self.enumeration,&self.field] {visit.call(value)?;}Ok(())
    }
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<Codec>()?;module.add("NativeIdentityError",module.py().get_type::<NativeIdentityError>())
}
