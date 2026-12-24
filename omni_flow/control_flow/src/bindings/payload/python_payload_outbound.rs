//! SDK output projection and wire construction. Capture Python-owned fields at
//! the existing send boundary; native conversion never moves that snapshot to
//! an earlier yield, nor owns MM buffers or changes a physical completion fence.
use super::*;
use crate::python_record::{capture_owned, OwnedValue, RecordBinding};

struct Records<'py> { allocation:RecordBinding<'py> }
impl<'py> Records<'py> {
    fn new(py:Python<'py>)->PyResult<Self> {
        let declaration=crate::python_allocation::data_flow_types_module(py)?.getattr("_NATIVE_ALLOCATION_RECORD")?;
        Ok(Self {allocation:RecordBinding::new(&declaration)?})
    }
}
enum Captured {
    Value(OwnedValue), Sequence(Vec<Captured>), Mapping(Vec<(String,Captured)>),
    Record(&'static str,Vec<(String,OwnedValue)>),
}
fn capture<'py>(value:&Bound<'py,PyAny>,records:&Records<'py>,depth:usize)->PyResult<Option<Captured>> {
    if depth>=64 {return Ok(None);}
    match capture_owned(value) {
        Ok(Some(value))=>return Ok(Some(Captured::Value(value))),
        Ok(None)=>{},
        Err(_)=>return Ok(None),
    }
    for (schema,tag) in [(&records.allocation,"omni.allocation-info/v1")] {
        if let Some(fields)=schema.capture(value)? {
            let mut result=Vec::with_capacity(fields.len());
            for (name,value) in fields {
                let Ok(Some(value))=capture_owned(&value) else {return Ok(None)};
                result.push((name,value));
            }
            return Ok(Some(Captured::Record(tag,result)));
        }
    }
    if value.is_exact_instance_of::<PyList>() || value.is_exact_instance_of::<PyTuple>() {
        let mut result=Vec::with_capacity(value.len()?);
        for i in 0..value.len()? {
            let Some(value)=capture(&value.get_item(i)?,records,depth+1)? else{return Ok(None)};
            result.push(value);
        }
        return Ok(Some(Captured::Sequence(result)));
    }
    if let Ok(values)=value.downcast_exact::<PyDict>() {
        let mut result=Vec::with_capacity(values.len());
        for (name,value) in values.iter() {
            if !name.is_exact_instance_of::<PyString>() {return Ok(None);}
            let Some(value)=capture(&value,records,depth+1)? else{return Ok(None)};
            result.push((name.extract()?,value));
        }
        return Ok(Some(Captured::Mapping(result)));
    }
    Ok(None)
}
fn owned(value:OwnedValue)->PyResult<Value> {
    Ok(match value {
        OwnedValue::Null=>Value::Null,
        OwnedValue::Bool(value)=>Value::Bool(value),
        OwnedValue::Integer(value)=>Value::Number(Number::from_str(&value).map_err(|e|PyValueError::new_err(e.to_string()))?),
        OwnedValue::Float(value)=>Value::Number(Number::from_f64(value).ok_or_else(||PyValueError::new_err("non-finite wire float"))?),
        OwnedValue::String(value)=>Value::String(value),
        OwnedValue::Sequence(values)=>Value::Array(values.into_iter().map(owned).collect::<PyResult<_>>()?),
        OwnedValue::Mapping(values)=>mapping(values,owned)?,
    })
}
fn mapping<T>(values:Vec<(String,T)>,encode:fn(T)->PyResult<Value>)->PyResult<Value> {
    let mut output=Map::new();
    for (name,value) in values {
        if name==ADAPTER {return Err(PyValueError::new_err("business mapping uses reserved adapter key"));}
        output.insert(name,encode(value)?);
    }
    let values=output;
    if values.contains_key(REF) {
        return Ok(serde_json::json!({ADAPTER:"omni.rust-mapping/v1","value":values.into_iter().map(|(k,v)|serde_json::json!([k,v])).collect::<Vec<_>>()}));
    }
    Ok(Value::Object(values))
}
fn wire(value:Captured)->PyResult<Value> {
    match value {
        Captured::Value(value)=>owned(value),
        Captured::Sequence(values)=>Ok(Value::Array(values.into_iter().map(wire).collect::<PyResult<_>>()?)),
        Captured::Mapping(values)=>mapping(values,wire),
        Captured::Record(tag,fields)=>{
            let value=fields.into_iter().map(|(k,v)|Ok((k,owned(v)?))).collect::<PyResult<Map<_,_>>>()?;
            Ok(serde_json::json!({ADAPTER:tag,"value":value}))
        }
    }
}
fn allocation_items<'py>(value:&Bound<'py,PyAny>,records:&Records<'py>)->PyResult<Option<Vec<Bound<'py,PyAny>>>> {
    if value.is_instance(&records.allocation.class)? {return Ok(Some(vec![value.clone()]));}
    if let Ok(values)=value.downcast::<PyList>() {
        if !values.is_empty() && values.get_item(0)?.is_instance(&records.allocation.class)? {
            return Ok(Some(values.iter().collect()));
        }
    }
    Ok(None)
}
/// Graph projection is native. Cache lookup results and auxiliary local state
/// are not graph fields. Copy shape at the original send boundary, retaining
/// local source/value identity; the receiver always sees AllocationInfo.
fn project<'py>(value:&Bound<'py,PyAny>,records:&Records<'py>)->PyResult<Option<Vec<(String,Bound<'py,PyAny>)>>> {
    let Some(fields)=records.allocation.capture(value)? else{return Ok(None)};
    let fields=fields.into_iter().collect::<HashMap<_,_>>();
    let shape=&fields["shape"];let dtype=&fields["dtype"];let tensor=&fields["is_tensor"];
    if !(shape.is_exact_instance_of::<PyList>() || shape.is_exact_instance_of::<PyTuple>())
        || !dtype.is_exact_instance_of::<PyString>() || !tensor.is_exact_instance_of::<PyBool>() {return Ok(None);}
    if !fields["source"].is_none() && !tensor.extract::<bool>()? {
        return Err(PyValueError::new_err("inline controls cannot carry physical tensor authority"));
    }
    Ok(Some(["shape","dtype","device","source","value","is_tensor","replica_group","replica_index"]
        .into_iter().map(|name|(name.to_owned(),fields[name].clone())).collect()))
}

pub(super) struct Prepared {
    fields:PreparedFields,
    pub metadata:Option<(Fields,Fields)>,
}
enum PreparedFields {Wire(Vec<(String,Captured)>),Local(Fields)}
impl Prepared {
    pub(super) fn finish(self,event:&Event)->PyResult<Event> {
        let fields=match self.fields {
            PreparedFields::Wire(fields)=>fields.into_iter().map(|(name,value)|Ok((name,wire(value)?))).collect::<PyResult<Fields>>()?,
            PreparedFields::Local(fields)=>fields,
        };
        let mut output=event.clone();
        match &mut output {
            Event::DataEvent(event)=>{
                event.payload=fields.into();
                if let Some((user,framework))=self.metadata {event.user_meta=user.into();event.framework_meta=framework;}
            },
            Event::ResultEnvelope(event)=>event.data=fields.into(),
            _=>{},
        }
        Ok(output)
    }
}
pub(super) enum Output {Native(Prepared),Python(Event)}
impl Output {
    pub(super) fn finish(self,event:&Event)->PyResult<Event> {
        match self {Self::Native(value)=>value.finish(event),Self::Python(value)=>Ok(value)}
    }
}

pub(super) fn try_outbound<'py>(inner:&PayloadInner,py:Python<'py>,event:&Event,payload:&Bound<'py,PyDict>,remote:bool)->PyResult<Option<Prepared>> {
    let records=Records::new(py)?;
    if !records.allocation.class.get_type().is(&py.get_type::<pyo3::types::PyType>()) {return Ok(None);}
    let mut captured=Vec::new();let mut local_values=Vec::new();
    for (name,value) in payload.iter() {
        let name:String=name.extract()?;
        if remote && name==ADAPTER {return Err(PyValueError::new_err("business mapping uses reserved adapter key"));}
        let items=if matches!(event,Event::DataEvent(_)){allocation_items(&value,&records)?}else{None};
        if let Some(items)=items {
            if value.is_instance_of::<PyList>() && !value.is_exact_instance_of::<PyList>() {return Ok(None);}
            let mut native_items=Vec::new();let mut local_items=Vec::new();
            for item in items {
                let Some(mut fields)=project(&item,&records)? else{return Ok(None)};
                if remote {
                    let mut values=Vec::with_capacity(fields.len()+1);
                    for (name,value) in fields {
                        let Ok(Some(value))=capture_owned(&value) else{return Ok(None)};
                        values.push((name,value));
                    }
                    values.push(("schema".into(),OwnedValue::String("data_flow_v2.tensor.v1".into())));
                    native_items.push(Captured::Record("omni.tensor-meta/v1",values));
                } else {
                    let shape=&fields[0].1;
                    fields[0].1=PyList::new(py,(0..shape.len()?).map(|i|shape.get_item(i)).collect::<PyResult<Vec<_>>>()?)?.into_any();
                    fields.extend([("cache_hit".into(),false.into_pyobject(py)?.to_owned().into_any()),
                        ("cache_key".into(),py.None().into_bound(py)),("aux".into(),py.None().into_bound(py))]);
                    local_items.push(records.allocation.construct(py,&fields)?);
                }
            }
            if remote {captured.push((name,Captured::Sequence(native_items)));}
            else {local_values.push((name,PyList::new(py,local_items)?.into_any()));}
        } else if remote {
            let Some(value)=capture(&value,&records,0)? else{return Ok(None)};
            captured.push((name,value));
        } else {local_values.push((name,value));}
    }
    let fields=if remote {PreparedFields::Wire(captured)} else {
        PreparedFields::Local(local_values.into_iter().map(|(name,value)|Ok((name,inner.encode(event.request(),&value)?))).collect::<PyResult<Fields>>()?)
    };
    Ok(Some(Prepared {fields,metadata:None}))
}
