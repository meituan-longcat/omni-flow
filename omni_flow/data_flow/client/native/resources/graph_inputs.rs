//! Native graph input capture. Preserve fan-in facets and original resource
//! views; only a model Compute adapter may project them into Python tensors.
use super::*;
use omni_flow_data_flow_v2::sdk::{metadata::AllocationInfo,input::{self,Replica}};
use std::collections::BTreeMap;
const TAG:&str="__omni_transport_adapter_v1__";
pub(crate) type PayloadMap = BTreeMap<String, PayloadField>;
#[derive(Clone, Debug)]
pub(crate) enum PayloadField {
    Json(Value),
    Ints(Vec<i64>),
}
impl PayloadField {
    pub(crate) fn into_value(self) -> Value {
        match self {
            Self::Json(value) => value,
            Self::Ints(vals) => Value::Array(vals.into_iter().map(|v| Value::Number(v.into())).collect()),
        }
    }
}
impl From<Value> for PayloadField {
    fn from(value: Value) -> Self { Self::Json(value) }
}
impl<'de> serde::Deserialize<'de> for PayloadField {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        use serde::de;
        enum Elem { Int(i64), Other(Value) }
        impl<'de> serde::Deserialize<'de> for Elem {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
                struct V;
                impl<'de> de::Visitor<'de> for V {
                    type Value = Elem;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("a JSON value") }
                    fn visit_bool<E>(self, v: bool) -> std::result::Result<Elem, E> { Ok(Elem::Other(Value::Bool(v))) }
                    fn visit_i64<E>(self, v: i64) -> std::result::Result<Elem, E> { Ok(Elem::Int(v)) }
                    fn visit_u64<E>(self, v: u64) -> std::result::Result<Elem, E> {
                        if let Ok(i) = i64::try_from(v) { Ok(Elem::Int(i)) } else { Ok(Elem::Other(Value::Number(v.into()))) }
                    }
                    fn visit_f64<E>(self, v: f64) -> std::result::Result<Elem, E> {
                        Ok(Elem::Other(serde_json::Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)))
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Elem, E> { Ok(Elem::Other(Value::String(v.to_owned()))) }
                    fn visit_string<E>(self, v: String) -> std::result::Result<Elem, E> { Ok(Elem::Other(Value::String(v))) }
                    fn visit_none<E>(self) -> std::result::Result<Elem, E> { Ok(Elem::Other(Value::Null)) }
                    fn visit_unit<E>(self) -> std::result::Result<Elem, E> { Ok(Elem::Other(Value::Null)) }
                    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Elem, A::Error> {
                        let mut vec = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                        while let Some(v) = seq.next_element::<Value>()? { vec.push(v); }
                        Ok(Elem::Other(Value::Array(vec)))
                    }
                    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> std::result::Result<Elem, A::Error> {
                        let mut obj = serde_json::Map::with_capacity(map.size_hint().unwrap_or(0));
                        while let Some((k, v)) = map.next_entry::<String, Value>()? { obj.insert(k, v); }
                        Ok(Elem::Other(Value::Object(obj)))
                    }
                }
                d.deserialize_any(V)
            }
        }
        struct FieldVisitor;
        impl<'de> de::Visitor<'de> for FieldVisitor {
            type Value = PayloadField;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("a JSON field value") }
            fn visit_bool<E>(self, v: bool) -> std::result::Result<PayloadField, E> { Ok(PayloadField::Json(Value::Bool(v))) }
            fn visit_i64<E>(self, v: i64) -> std::result::Result<PayloadField, E> { Ok(PayloadField::Json(Value::Number(v.into()))) }
            fn visit_u64<E>(self, v: u64) -> std::result::Result<PayloadField, E> { Ok(PayloadField::Json(Value::Number(v.into()))) }
            fn visit_f64<E>(self, v: f64) -> std::result::Result<PayloadField, E> {
                Ok(PayloadField::Json(serde_json::Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<PayloadField, E> { Ok(PayloadField::Json(Value::String(v.to_owned()))) }
            fn visit_string<E>(self, v: String) -> std::result::Result<PayloadField, E> { Ok(PayloadField::Json(Value::String(v))) }
            fn visit_none<E>(self) -> std::result::Result<PayloadField, E> { Ok(PayloadField::Json(Value::Null)) }
            fn visit_unit<E>(self) -> std::result::Result<PayloadField, E> { Ok(PayloadField::Json(Value::Null)) }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<PayloadField, A::Error> {
                let mut ints: Vec<i64> = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(elem) = seq.next_element::<Elem>()? {
                    match elem {
                        Elem::Int(i) => ints.push(i),
                        Elem::Other(v) => {
                            let mut values = Vec::with_capacity(ints.len() + 1);
                            values.extend(ints.into_iter().map(|i| Value::Number(i.into())));
                            values.push(v);
                            while let Some(rest) = seq.next_element::<Value>()? {
                                values.push(rest);
                            }
                            return Ok(PayloadField::Json(Value::Array(values)));
                        }
                    }
                }
                if ints.len() > 1 {
                    Ok(PayloadField::Ints(ints))
                } else {
                    Ok(PayloadField::Json(Value::Array(ints.into_iter().map(|i| Value::Number(i.into())).collect())))
                }
            }
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> std::result::Result<PayloadField, A::Error> {
                let mut obj = serde_json::Map::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((k, v)) = map.next_entry::<String, Value>()? { obj.insert(k, v); }
                Ok(PayloadField::Json(Value::Object(obj)))
            }
        }
        deserializer.deserialize_any(FieldVisitor)
    }
}
pub(crate) fn payload_map_from_json(map: serde_json::Map<String, Value>) -> PayloadMap {
    map.into_iter().map(|(k, v)| (k, PayloadField::Json(v))).collect()
}
pub(crate) fn payload_map_to_json(map: PayloadMap) -> serde_json::Map<String, Value> {
    map.into_iter().map(|(k, v)| (k, v.into_value())).collect()
}
pub(crate) enum Payload {Mapping(PayloadMap),Grouped(Grouped)}
impl<'de> serde::Deserialize<'de> for Payload {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        use serde::de;
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = Payload;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a tagged graph input payload")
            }
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
                let mut kind: Option<String> = None;
                let mut payload: Option<Payload> = None;
                let mut deferred: Option<Value> = None;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "kind" => {
                            if kind.is_some() { return Err(de::Error::duplicate_field("kind")); }
                            kind = Some(map.next_value()?);
                        }
                        "value" => {
                            if payload.is_some() || deferred.is_some() { return Err(de::Error::duplicate_field("value")); }
                            match kind.as_deref() {
                                Some("mapping") => payload = Some(Payload::Mapping(map.next_value()?)),
                                Some("grouped") => payload = Some(Payload::Grouped(map.next_value()?)),
                                Some(other) => return Err(de::Error::unknown_variant(other, &["mapping", "grouped"])),
                                None => deferred = Some(map.next_value()?),
                            }
                        }
                        other => return Err(de::Error::unknown_field(other, &["kind", "value"])),
                    }
                }
                if let Some(payload) = payload {
                    return Ok(payload);
                }
                let kind = kind.ok_or_else(|| de::Error::missing_field("kind"))?;
                let raw = deferred.ok_or_else(|| de::Error::missing_field("value"))?;
                match kind.as_str() {
                    "mapping" => serde_json::from_value::<serde_json::Map<String, Value>>(raw).map(|m| Payload::Mapping(payload_map_from_json(m))).map_err(de::Error::custom),
                    "grouped" => serde_json::from_value(raw).map(Payload::Grouped).map_err(de::Error::custom),
                    other => Err(de::Error::unknown_variant(other, &["mapping", "grouped"])),
                }
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}
#[derive(Deserialize)]
pub(crate) struct Grouped {pub groups:Vec<PayloadMap>,#[serde(default)]pub extras:PayloadMap}
#[derive(Clone)]
pub(crate) enum InputValue {Json(Arc<Value>),Ints(Arc<Vec<i64>>),Inline {spec:TensorSpec,bytes:Arc<Vec<u8>>},Tensor(Arc<InputTensor>)}
impl InputValue {
    pub(crate) fn json(value:Value)->Self {Self::Json(Arc::new(value))}
    pub(crate) fn ints_to_value(vals:&[i64])->Value {
        Value::Array(vals.iter().map(|&v|Value::Number(v.into())).collect())
    }
}
pub(crate) type Fields=BTreeMap<String,Vec<InputValue>>;
pub(crate) struct Resolved {pub grouped:bool,pub groups:Vec<Fields>,pub extras:Fields}
pub(crate) struct InputShard {
    pub(crate) shard_index: usize,
    pub(crate) row_start: usize,
    pub(crate) row_end: usize,
    pub(crate) padded_rows: usize,
    pub(crate) device: String,
    pub(crate) tensor: ResourceTensor,
    pub(crate) source: Value,
    pub(crate) spec: TensorSpec,
}
enum InputBacking {
    Single(ResourceTensor),
    Sharded(Vec<InputShard>),
}
pub(crate) struct InputTensor {backing:InputBacking,source:Value,spec:TensorSpec}
impl Drop for InputTensor {
    fn drop(&mut self) {
        match &self.backing {
            InputBacking::Single(tensor) => {
                tensor.view.views.fetch_sub(1, Ordering::AcqRel);
            }
            InputBacking::Sharded(shards) => {
                for shard in shards {
                    shard.tensor.view.views.fetch_sub(1, Ordering::AcqRel);
                }
            }
        }
    }
}
async fn read_resource_view_owned(
    view: &ResourceView,
    spec: &TensorSpec,
    streams: Option<&omni_native_runtime::cuda_stream::CudaStreams>,
) -> Result<(TensorSpec, Vec<u8>)> {
    use omni_flow_data_flow_v2::memory::{ExternalTensorRead, TensorReadPlan};
    if view.pid != std::process::id() {
        return Err(invalid("graph input inherited across fork"));
    }
    let access = view.access.lock_async().await;
    if access.is_none() {
        return Err(DataFlowError::Stale("graph input access closed".into()));
    }
    let address = if let Some(mapping) = &view.mapping {
        unsafe { mapping.pool.lock_async().await.address() }?
            .checked_add(view.offset as u64)
            .ok_or_else(|| invalid("graph input address overflow"))?
    } else {
        view.address
    };
    let device = match view.device {
        Some(ordinal) => {
            let streams = streams
                .ok_or_else(|| invalid("graph CUDA input requires captured Compute streams"))?;
            let stream = streams
                .capture(&[ordinal])
                .map_err(|error| invalid(&error))?[&ordinal];
            Some((ordinal, stream))
        }
        None => None,
    };
    let mut reader =
        unsafe { ExternalTensorRead::new(TensorReadPlan::new(address, spec.clone())?, device) }?;
    let out_spec = TensorSpec::contiguous(reader.spec().dtype, reader.spec().shape.clone());
    let result = unsafe { reader.read().await };
    let finish = reader.join_source().await;
    let bytes = result?;
    finish?;
    Ok((out_spec, bytes))
}
impl InputTensor {
    pub(crate) fn spec(&self)->&TensorSpec {&self.spec}
    /// A row projection shares the original allocation/access owner. Only the
    /// logical view changes; exporting it retains its exact bounded descriptor.
    pub(crate) fn slice_rows(&self,start:usize,rows:usize)->Result<Arc<Self>> {
        self.slice_axis(0,start,rows)
    }
    pub(crate) fn slice_axis(&self,axis:usize,start:usize,rows:usize)->Result<Arc<Self>> {
        let mut spec=self.spec.clone();
        let total=*spec.shape.get(axis).ok_or_else(||invalid("projection requires a tensor axis"))?;
        if start.checked_add(rows).is_none_or(|end|end>total) {return Err(invalid("axis projection exceeds input extent"));}
        match &self.backing {
            InputBacking::Single(tensor) => {
                spec.offset=start.checked_mul(spec.strides()?[axis]).and_then(|n|n.checked_mul(spec.element_bytes()))
                    .and_then(|n|spec.offset.checked_add(n)).ok_or_else(||invalid("axis projection offset overflow"))?;
                spec.shape[axis]=rows;spec.strides=self.spec.strides()?;
                spec.validate(tensor.view.bytes)?;
                let mut source=self.source.clone();source["view"]=serde_json::to_value(&spec)?;
                if rows != total {
                    if let Some(obj) = source.as_object_mut() {
                        obj.remove("cache_key");
                    }
                }
                let cloned=ResourceTensor {view:tensor.view.clone(),output_name:tensor.output_name.clone(),
                    peer_capabilities:tensor.peer_capabilities.clone(),allocation_index:tensor.allocation_index};
                cloned.view.views.fetch_add(1,Ordering::AcqRel);
                Ok(Arc::new(Self {backing:InputBacking::Single(cloned),source,spec}))
            }
            InputBacking::Sharded(shards) => {
                spec.shape[axis] = rows;
                spec.offset = 0;
                spec.strides.clear();
                let mut new_shards = Vec::new();
                let mut descriptor_shards = Vec::new();
                if axis == 0 {
                    let end = start + rows;
                    for shard in shards {
                        if shard.row_end <= start || shard.row_start >= end {
                            continue;
                        }
                        let left = shard.row_start.max(start);
                        let right = shard.row_end.min(end);
                        let local_start = left - shard.row_start;
                        let local_rows = right - left;
                        let mut sub = shard.spec.clone();
                        sub.offset = local_start
                            .checked_mul(sub.strides()?[0])
                            .and_then(|n| n.checked_mul(sub.element_bytes()))
                            .and_then(|n| sub.offset.checked_add(n))
                            .ok_or_else(|| invalid("sharded row projection offset overflow"))?;
                        sub.shape[0] = local_rows;
                        sub.strides = shard.spec.strides()?;
                        sub.validate(shard.tensor.view.bytes)?;
                        let mut shard_source = shard.source.clone();
                        shard_source["view"] = serde_json::to_value(&sub)?;
                        if local_rows != shard.row_end - shard.row_start {
                            if let Some(obj) = shard_source.as_object_mut() {
                                obj.remove("cache_key");
                            }
                        }
                        let cloned = ResourceTensor {
                            view: shard.tensor.view.clone(),
                            output_name: shard.tensor.output_name.clone(),
                            peer_capabilities: shard.tensor.peer_capabilities.clone(),
                            allocation_index: shard.tensor.allocation_index,
                        };
                        cloned.view.views.fetch_add(1, Ordering::AcqRel);
                        let shard_index = new_shards.len();
                        let new_row_start = left - start;
                        let new_row_end = right - start;
                        let padded_rows = if local_start == 0 && local_rows == shard.row_end - shard.row_start {
                            shard.padded_rows
                        } else {
                            local_rows
                        };
                        descriptor_shards.push(json!({
                            "shard_index": shard_index,
                            "row_start": new_row_start,
                            "row_end": new_row_end,
                            "valid_rows": local_rows,
                            "padded_rows": padded_rows,
                            "pad_rows": padded_rows.saturating_sub(local_rows),
                            "device": shard.device,
                            "source": shard_source,
                        }));
                        new_shards.push(InputShard {
                            shard_index,
                            row_start: new_row_start,
                            row_end: new_row_end,
                            padded_rows,
                            device: shard.device.clone(),
                            tensor: cloned,
                            source: shard_source,
                            spec: sub,
                        });
                    }
                } else {
                    for shard in shards {
                        let mut sub = shard.spec.clone();
                        sub.offset = start
                            .checked_mul(sub.strides()?[axis])
                            .and_then(|n| n.checked_mul(sub.element_bytes()))
                            .and_then(|n| sub.offset.checked_add(n))
                            .ok_or_else(|| invalid("sharded axis projection offset overflow"))?;
                        sub.shape[axis] = rows;
                        sub.strides = shard.spec.strides()?;
                        sub.validate(shard.tensor.view.bytes)?;
                        let mut shard_source = shard.source.clone();
                        shard_source["view"] = serde_json::to_value(&sub)?;
                        if rows != total {
                            if let Some(obj) = shard_source.as_object_mut() {
                                obj.remove("cache_key");
                            }
                        }
                        let cloned = ResourceTensor {
                            view: shard.tensor.view.clone(),
                            output_name: shard.tensor.output_name.clone(),
                            peer_capabilities: shard.tensor.peer_capabilities.clone(),
                            allocation_index: shard.tensor.allocation_index,
                        };
                        cloned.view.views.fetch_add(1, Ordering::AcqRel);
                        let valid_rows = shard.row_end.saturating_sub(shard.row_start);
                        descriptor_shards.push(json!({
                            "shard_index": shard.shard_index,
                            "row_start": shard.row_start,
                            "row_end": shard.row_end,
                            "valid_rows": valid_rows,
                            "padded_rows": shard.padded_rows,
                            "pad_rows": shard.padded_rows.saturating_sub(valid_rows),
                            "device": shard.device,
                            "source": shard_source,
                        }));
                        new_shards.push(InputShard {
                            shard_index: shard.shard_index,
                            row_start: shard.row_start,
                            row_end: shard.row_end,
                            padded_rows: shard.padded_rows,
                            device: shard.device.clone(),
                            tensor: cloned,
                            source: shard_source,
                            spec: sub,
                        });
                    }
                }
                let stride_bytes = omni_flow_data_flow_v2::sdk::sharded_tmp::row_bytes(&spec)?;
                let new_source = json!({
                    "sharded_tmp": {
                        "version": omni_flow_data_flow_v2::sdk::sharded_tmp::SHARDED_TMP_META_VERSION,
                        "shape": spec.shape,
                        "dtype": spec.dtype,
                        "axis": 0,
                        "total_rows": spec.shape.first().copied().unwrap_or(0),
                        "row_bytes": stride_bytes,
                        "num_shards": descriptor_shards.len(),
                        "shards": descriptor_shards,
                    }
                });
                Ok(Arc::new(Self {
                    backing: InputBacking::Sharded(new_shards),
                    source: new_source,
                    spec,
                }))
            }
        }
    }

    pub(crate) async fn read_tensor_owned(self:&Arc<Self>,
        streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)->Result<(TensorSpec,Vec<u8>)> {
        match &self.backing {
            InputBacking::Single(tensor) => {
                read_resource_view_owned(&tensor.view, &self.spec, streams).await
            }
            InputBacking::Sharded(shards) => {
                let full_spec = TensorSpec::contiguous(self.spec.dtype, self.spec.shape.clone());
                let mut out = Vec::with_capacity(full_spec.byte_len()?);
                for shard in shards {
                    let mut logical_spec = shard.spec.clone();
                    if let Some(first) = logical_spec.shape.first_mut() {
                        *first = shard.row_end.saturating_sub(shard.row_start);
                    }
                    let (_, part_bytes) =
                        read_resource_view_owned(&shard.tensor.view, &logical_spec, streams).await?;
                    out.extend_from_slice(&part_bytes);
                }
                Ok((full_spec, out))
            }
        }
    }
}
/// Project only declared side outputs. Original resolved input owners must be
/// retained by the activation until graph settlement, independently of metadata.
pub(crate) fn graph_exports(values:&Fields,names:impl Iterator<Item=String>)->Result<BTreeMap<String,Value>> {
    use omni_flow_data_flow_v2::sdk::graph_output;
    let mut output=BTreeMap::new();
    for name in names {
        if output.contains_key(&name) {continue;}
        let Some(items)=values.get(&name) else {continue;};
        let projected=items.iter().map(|item|match item {
            InputValue::Json(value)=>graph_output::value((**value).clone()),
            InputValue::Ints(vals)=>graph_output::value(InputValue::ints_to_value(vals)),
            InputValue::Inline {spec,bytes}=> {
                let mut value=graph_output::tensor(spec.shape.clone(),spec.dtype,Value::Null);
                value["value"]["value"]=omni_flow_data_flow_v2::sdk::output::tensor_json(spec,bytes)?;
                Ok(value)
            },
            InputValue::Tensor(value)=>Ok(graph_output::tensor(value.spec.shape.clone(),
                value.spec.dtype,value.source.clone())),
        }).collect::<Result<Vec<_>>>()?;
        output.insert(name,Value::Array(projected));
    }
    Ok(output)
}
// Input handles identify the original allocation; a graph descriptor may
// select a smaller, strided view of it. Keep layout separate from ownership.
fn input_spec(source:&Value,backing:&TensorSpec,bytes:usize)->Result<TensorSpec> {
    let spec=source.get("view").map(|value|serde_json::from_value::<TensorSpec>(value.clone()))
        .transpose()?.unwrap_or_else(||backing.clone());
    spec.validate(bytes)?;
    if spec.offset<backing.offset || spec.span_end()?>backing.span_end()? {
        return Err(invalid("graph input subview escapes original tensor"));
    }
    Ok(spec)
}
enum Captured {Json(Value),Allocation(AllocationInfo)}
fn capture(value:Value)->Result<Captured> {
    let Value::Object(mut object)=value else{return Ok(Captured::Json(value))};
    if object.contains_key("__omni_flow_python_object__") {return Err(invalid("native graph input requires explicit Compute adaptation for opaque Python objects"));}
    let Some(tag)=object.get(TAG) else{return Ok(Captured::Json(Value::Object(object)))};
    if tag!="omni.allocation-info/v1" || object.len()!=2 {return Err(invalid("unsupported native graph input adapter"));}
    let allocation:AllocationInfo=serde_json::from_value(object.remove("value").ok_or_else(||invalid("allocation adapter payload absent"))?)?;
    if allocation.source.is_some() && !allocation.is_tensor {return Err(invalid("inline controls cannot carry tensor authority"));}
    Ok(Captured::Allocation(allocation))
}
enum ResolvedRoute {
    Single {
        group: usize,
        name: String,
        index: usize,
        source_idx: usize,
    },
    Sharded {
        group: usize,
        name: String,
        index: usize,
        full_source: Value,
        full_spec: TensorSpec,
        shards: Vec<(usize, usize, usize, usize, String, usize)>,
    },
}
fn fields(values:PayloadMap,target:&str,sources:&mut Vec<(Value,String)>,routes:&mut Vec<ResolvedRoute>,group:usize)->Result<Fields> {
    let mut result=Fields::new();
    for (name,field) in values {
        let value = match field {
            PayloadField::Ints(vals) => {
                result.insert(name, vec![InputValue::Ints(Arc::new(vals))]);
                continue;
            }
            PayloadField::Json(v) => v,
        };
        // Fast path: a flat array of JSON primitives (e.g. token IDs / hash IDs
        // passed as a single list) cannot contain allocation-info objects or
        // nested replica lists. Keep it as one Arc<Value> instead of wrapping
        // every single element into a separate Arc<Value>.
        if let Value::Array(ref arr) = value {
            if arr.len() > 1 && arr.iter().all(|item| item.is_number() || item.is_boolean() || item.is_null() || item.is_string()) {
                result.insert(name, vec![InputValue::json(value)]);
                continue;
            }
        }
        let values=match value {Value::Array(values)=>values,value=>vec![value]};
        // ABC adds an occurrence axis around each materialized replica list.
        // Select replicas within that occurrence, never across separate inputs.
        // Ordinary business JSON arrays retain their original shape.
        let nested=values.iter().any(|value|value.as_array().is_some_and(|items|
            items.iter().any(|item|item.get(TAG).is_some())));
        let occurrences=if nested {values.into_iter().map(|value|match value {
            Value::Array(items) if items.iter().any(|item|item.get(TAG).is_some())=>items,
            value=>vec![value],
        }).collect()}else{vec![values]};
        let mut items=Vec::new();
        for values in occurrences {
            let values=values.into_iter().map(capture).collect::<Result<Vec<_>>>()?;
            let selected=if matches!(values.first(),Some(Captured::Allocation(_))) {
                let replicas=values.iter().map(|value|match value {
                    Captured::Allocation(value)=>Ok(Replica {device:&value.device,group:value.replica_group.as_deref(),index:value.replica_index}),
                    _=>Err(invalid("graph field mixes allocation and unwrapped values")),
                }).collect::<Result<Vec<_>>>()?;
                input::select_replicas(&replicas,target)
            }else{(0..values.len()).collect()};
            let mut values=values.into_iter().map(Some).collect::<Vec<_>>();
            for index in selected {
                let value=match values[index].take().expect("replica indices are unique") {
                    Captured::Json(value)=>InputValue::json(value),
                    Captured::Allocation(mut value)=>if let Some(mut source)=value.source.take() {
                        if source.get("cache_key").is_none() {
                            if let Some(key)=value.cache_key.take().filter(|k|!k.trim().is_empty()) {
                                if let Some(obj)=source.as_object_mut() {
                                    obj.insert("cache_key".into(),Value::String(key));
                                }
                            }
                        }
                        if let Some(sharded)=source.get("sharded_tmp") {
                            let shape:Vec<usize>=serde_json::from_value(sharded["shape"].clone())?;
                            let dtype:omni_flow_data_flow_v2::weight_share::Dtype=serde_json::from_value(sharded["dtype"].clone())?;
                            let raw_shards=sharded["shards"].as_array().ok_or_else(||invalid("sharded_tmp shards must be an array"))?;
                            let mut shard_routes=Vec::with_capacity(raw_shards.len());
                            for entry in raw_shards {
                                let shard_index=entry["shard_index"].as_u64().ok_or_else(||invalid("sharded_tmp shard_index"))? as usize;
                                let row_start=entry["row_start"].as_u64().ok_or_else(||invalid("sharded_tmp row_start"))? as usize;
                                let row_end=entry["row_end"].as_u64().ok_or_else(||invalid("sharded_tmp row_end"))? as usize;
                                let padded_rows=entry.get("padded_rows").and_then(Value::as_u64).map(|v|v as usize).unwrap_or(row_end.saturating_sub(row_start));
                                let device=entry["device"].as_str().ok_or_else(||invalid("sharded_tmp device"))?.to_owned();
                                let shard_source=entry["source"].clone();
                                let source_idx=sources.len();
                                sources.push((shard_source,device.clone()));
                                shard_routes.push((shard_index,row_start,row_end,padded_rows,device,source_idx));
                            }
                            routes.push(ResolvedRoute::Sharded {
                                group,name:name.clone(),index:items.len(),
                                full_source:source,
                                full_spec:TensorSpec::contiguous(dtype,shape),
                                shards:shard_routes,
                            });
                        } else {
                            let source_idx=sources.len();
                            routes.push(ResolvedRoute::Single {group,name:name.clone(),index:items.len(),source_idx});
                            sources.push((source,value.device));
                        }
                        InputValue::json(Value::Null)
                    }else if value.is_tensor {
                        let (spec,bytes)=input::encode_inline(&value)?;InputValue::Inline {spec,bytes:Arc::new(bytes)}
                    }else{InputValue::json(value.value)},
                };
                items.push(value);
            }
        }
        result.insert(name,items);
    }
    Ok(result)
}
impl NativeResources {
    pub(crate) fn uses_client(&self,client:&Arc<RpcClient>)->bool {Arc::ptr_eq(&self.client,client)}
    pub(crate) async fn resolve_graph_inputs_owned(&self,payload:Payload,target:&str)->Result<Resolved> {
        self.check()?;
        let (grouped,groups,extras)=match payload {
            Payload::Mapping(fields)=>(false,vec![fields],Default::default()),
            Payload::Grouped(value)=>(true,value.groups,value.extras),
        };
        let mut sources=vec![];let mut routes=vec![];let mut output=vec![];
        for (index,group) in groups.into_iter().enumerate(){output.push(fields(group,target,&mut sources,&mut routes,index)?);}
        let extra_index=output.len();let mut extras=fields(extras,target,&mut sources,&mut routes,extra_index)?;
        // Validate every source/replica before the shared native IO batch.
        let handles=if sources.is_empty() {
            Vec::new()
        } else {
            input_views::resolve(self.clone(),serde_json::to_string(&sources)?).await?
        };
        if handles.len()!=sources.len(){return Err(invalid("graph input view coverage"));}
        let mut handles:Vec<Option<ResourceTensor>>=handles.into_iter().map(Some).collect();
        for route in routes {
            match route {
                ResolvedRoute::Single {group,name,index,source_idx} => {
                    let tensor=handles[source_idx].take().ok_or_else(||invalid("duplicate graph input handle index"))?;
                    let source=sources[source_idx].0.clone();
                    let spec=input_spec(&source,&tensor.view.spec,tensor.view.bytes)?;
                    tensor.view.views.fetch_add(1,Ordering::AcqRel);
                    let value=InputValue::Tensor(Arc::new(InputTensor {backing:InputBacking::Single(tensor),source,spec}));
                    if group==extra_index {extras.get_mut(&name).unwrap()[index]=value;}
                    else{output[group].get_mut(&name).unwrap()[index]=value;}
                }
                ResolvedRoute::Sharded {group,name,index,full_source,full_spec,shards} => {
                    let mut resolved_shards=Vec::with_capacity(shards.len());
                    for (shard_index,row_start,row_end,padded_rows,device,source_idx) in shards {
                        let tensor=handles[source_idx].take().ok_or_else(||invalid("duplicate sharded graph input handle index"))?;
                        let shard_source=sources[source_idx].0.clone();
                        let shard_spec=input_spec(&shard_source,&tensor.view.spec,tensor.view.bytes)?;
                        tensor.view.views.fetch_add(1,Ordering::AcqRel);
                        resolved_shards.push(InputShard {
                            shard_index,row_start,row_end,padded_rows,device,
                            tensor,source:shard_source,spec:shard_spec,
                        });
                    }
                    let value=InputValue::Tensor(Arc::new(InputTensor {
                        backing:InputBacking::Sharded(resolved_shards),
                        source:full_source,
                        spec:full_spec,
                    }));
                    if group==extra_index {extras.get_mut(&name).unwrap()[index]=value;}
                    else{output[group].get_mut(&name).unwrap()[index]=value;}
                }
            }
        }
        Ok(Resolved {grouped,groups:output,extras})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn graph_subview_keeps_strides_and_checks_original_bounds() {
        use omni_flow_data_flow_v2::weight_share::Dtype;
        let backing=TensorSpec {dtype:Dtype::I64,shape:vec![4],strides:vec![],offset:8};
        let selected=TensorSpec {dtype:Dtype::I64,shape:vec![2],strides:vec![2],offset:8};
        let resolved=input_spec(&json!({"view":selected}),&backing,64).unwrap();
        assert_eq!(resolved.shape,vec![2]);assert_eq!(resolved.strides,vec![2]);assert_eq!(resolved.offset,8);
        assert_eq!(input_spec(&json!({}),&backing,64).unwrap().shape,vec![4]);
        // Both views fit the allocation, but escape the original tensor grant.
        for offset in [0,24] {
            assert!(input_spec(&json!({"view":TensorSpec {offset,..selected.clone()}}),&backing,64).is_err());
        }
    }
    fn allocation(device:&str,index:i64,value:i64)->Value {
        json!({TAG:"omni.allocation-info/v1","value":{"shape":[1],"dtype":"torch.int64",
            "device":device,"is_tensor":true,"value":[value],"replica_group":"replicas","replica_index":index}})
    }
    #[test]
    fn replica_selection_preserves_inline_integer_layout_and_controls() {
        let mut sources=vec![];let mut routes=vec![];
        let values=json!({"ids":[allocation("cuda:1",1,11),allocation("cpu",0,7)],
            "control":[{TAG:"omni.allocation-info/v1","value":{"shape":[],"dtype":"json","device":"cpu","is_tensor":false,"value":{"budget":5}}}]});
        let captured=fields(payload_map_from_json(values.as_object().unwrap().clone()),"cpu",&mut sources,&mut routes,0).unwrap();
        let InputValue::Inline {spec,bytes}=&captured["ids"][0] else{panic!("expected inline tensor")};
        assert_eq!(spec.shape,[1]);assert_eq!(bytes.as_slice(),&7i64.to_le_bytes());
        assert!(matches!(&captured["control"][0],InputValue::Json(value) if value.as_ref()==&json!({"budget":5})));
        assert!(sources.is_empty());assert!(routes.is_empty());
    }
    #[test]
    fn abc_occurrences_select_replicas_independently_and_keep_json_arrays() {
        let control=json!({TAG:"omni.allocation-info/v1","value":{
            "shape":[],"dtype":"json","device":"cpu","is_tensor":false,"value":0}});
        let payload=json!({"request_step":[[control]],
            "ids":[[allocation("cuda:1",1,11),allocation("cpu",0,7)],
                   [allocation("cuda:1",1,12),allocation("cpu",0,8)]],
            "business":[[1,2],[3,4]]});
        let mut sources=vec![];let mut routes=vec![];
        let captured=fields(payload_map_from_json(payload.as_object().unwrap().clone()),"cpu",&mut sources,&mut routes,0).unwrap();
        assert!(matches!(&captured["request_step"][0],InputValue::Json(value) if value.as_ref()==&json!(0)));
        assert_eq!(captured["ids"].len(),2);
        for (item,expected) in captured["ids"].iter().zip([7i64,8]) {
            let InputValue::Inline {bytes,..}=item else {panic!("expected tensor")};
            assert_eq!(bytes.as_slice(),expected.to_le_bytes());
        }
        assert!(matches!(&captured["business"][0],InputValue::Json(value) if value.as_ref()==&json!([1,2])));
        assert!(matches!(&captured["business"][1],InputValue::Json(value) if value.as_ref()==&json!([3,4])));
        let malformed=json!({"ids":[[allocation("cpu",0,7),8]]});
        assert!(fields(payload_map_from_json(malformed.as_object().unwrap().clone()),"cpu",&mut sources,&mut routes,0).is_err());
        assert!(sources.is_empty() && routes.is_empty());
    }
    #[test]
    fn ordered_aliases_share_resolved_storage() {
        let bytes=Arc::new(vec![1u8,2,3,4]);
        let original=bytes.clone();
        let spec=TensorSpec::contiguous(omni_flow_data_flow_v2::weight_share::Dtype::U8,vec![4]);
        let values=BTreeMap::from([("z".into(),vec![InputValue::Inline {spec,bytes}])]);
        let mappings:omni_flow_llm_engine::assembly_fields::Mappings=serde_json::from_str(
            r#"{"assembled_input_name_map":{"z":"b","b":"ids"}}"#).unwrap();
        let values=mappings.assemble(&BTreeMap::new(),values);
        for name in ["z","b","ids"] {
            let InputValue::Inline {bytes,..}=&values[name][0] else {panic!("lost original input layout")};
            assert!(Arc::ptr_eq(&original,bytes));
        }
        assert_eq!(original.as_slice(),[1,2,3,4]);
    }
    #[test]
    fn graph_facets_and_extras_survive_wire_capture() {
        let payload:Payload=serde_json::from_value(json!({"kind":"grouped","value":{
            "groups":[{"encoder":[1]},{"encoder":[2]}],"extras":{"only_prefill":true}}})).unwrap();
        let Payload::Grouped(value)=payload else{panic!("grouped input flattened")};
        assert_eq!(value.groups.len(),2);assert_eq!(value.groups[0]["encoder"].clone().into_value(),json!([1]));
        assert_eq!(value.extras["only_prefill"].clone().into_value(),json!(true));
    }
    #[test]
    fn opaque_and_unknown_adapters_are_not_silently_projected() {
        assert!(capture(json!({"__omni_flow_python_object__":"borrowed"})).is_err());
        assert!(capture(json!({TAG:"custom", "value":{}})).is_err());
        let mut value=allocation("cpu",0,1);value["value"]["is_tensor"]=false.into();
        value["value"]["source"]=json!({"request":1});
        assert!(capture(value).is_err());
    }
}

/// Original Tmp reader jobs exported to native compute consumers. Request
/// cleanup remains authoritative if preparation or physical retirement fails.
pub(crate) struct ForwardInputs {
    pub packet:Value,
    resources:NativeResources,
    readers:Vec<ExternalOutputs>,
    request:u64,
    names:Vec<String>,
}
impl ForwardInputs {
    pub(crate) async fn finish(&mut self)->Result<()> {
        if !self.readers.is_empty() {
            let errors=self.resources.release_external_outputs_batch_owned(self.readers.clone()).await;
            if !errors.is_empty() {
                return Err(DataFlowError::Quarantined(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")));
            }
            self.readers.clear();
        }
        // Reader jobs do not own these producer names. Drop the temporary
        // aliases/uploads after their exact readers drain, while preserving
        // unrelated request outputs and the original source allocation.
        if !self.names.is_empty() {
            self.resources.rpc_async("tmp",json!({"operation":"release_names",
                "owner":self.resources.client.owner()?,"request":self.request,"names":self.names})).await?;
            self.names.clear();
        }
        Ok(())
    }
}
pub(crate) struct MaterializedShard {
    pub(crate) shard_index: usize,
    pub(crate) row_start: usize,
    pub(crate) row_end: usize,
    pub(crate) padded_rows: usize,
    pub(crate) device: String,
    pub(crate) pool: String,
    pub(crate) name: String,
    pub(crate) cache_key: Option<String>,
    pub(crate) spec: TensorSpec,
    pub(crate) cache_hit: bool,
}

pub(crate) enum MaterializedSource {
    Single {
        device: String,
        name: String,
        spec: TensorSpec,
        cache_hit: bool,
    },
    Sharded {
        shape: Vec<usize>,
        dtype: omni_flow_data_flow_v2::weight_share::Dtype,
        shards: Vec<MaterializedShard>,
        all_cache_hits: bool,
    },
}

impl NativeResources {
    /// Sorted accelerator devices with registered GPU tmp pools on this role.
    pub(crate) fn accelerator_tmp_devices(&self) -> Vec<String> {
        let mut devices: Vec<(u32, String)> = self
            .pools
            .iter()
            .filter_map(|(dev, pools)| {
                if pools.tmp.is_empty() {
                    return None;
                }
                let ordinal = dev
                    .strip_prefix("cuda:")
                    .or_else(|| dev.strip_prefix("npu:"))
                    .and_then(|s| s.parse::<u32>().ok())?;
                Some((ordinal, dev.clone()))
            })
            .collect();
        devices.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        devices.into_iter().map(|(_, dev)| dev).collect()
    }

    /// Centralized Scheme-C adaptive placement + multi-segment RDMA / local
    /// sliced copy + `key + part` / `whole` receiver-side tmp cache reuse.
    /// `targets` MUST be scoped to the current role's available devices.
    pub(crate) async fn materialize_source_adaptive_owned(
        &self,
        request: u64,
        source: Value,
        view_spec: TensorSpec,
        explicit_cache_key: Option<&str>,
        targets: &[String],
        prefix: &str,
    ) -> Result<MaterializedSource> {
        use omni_flow_data_flow_v2::sdk::sharded_tmp::{
            choose_least_used_device, plan_even_row_shards, sharded_tmp_cache_key,
            should_shard_across_devices, whole_tmp_cache_key, ShardedTmpPolicy,
        };
        self.check()?;
        if targets.is_empty() {
            return Err(invalid("adaptive materialization requires at least one target device"));
        }
        // Priority 0 (highest): if the source already resides on this local MM
        // AND inside one of the current role's allowed target pools, zero-copy
        // alias it directly on that card without querying PoolUsage, probing
        // cache across all cards, or re-sharding. Preserve `view_spec` (not the
        // outer backing carrier spec) so sub-views inside packed carrier bundles
        // retain their exact offset, shape, strides, and dtype zero-copy.
        if let Some(resident_device) = self.local_role_reuse_device(&source, targets) {
            let name = format!("{prefix}-{}", self.client.next_id()?);
            let _ = self
                .materialize_sliced_output_owned(
                    request,
                    source,
                    name.clone(),
                    None,
                    &resident_device,
                )
                .await?;
            return Ok(MaterializedSource::Single {
                device: resident_device,
                name,
                spec: view_spec,
                cache_hit: false,
            });
        }
        let policy = ShardedTmpPolicy::from_env();
        let base_key = source_cache_key(explicit_cache_key, &source).map(str::to_owned);
        // Wire/RDMA sharded materialization always transfers compact unpadded
        // row slices (`padded_rows == valid_rows`) so physical buffers, cache
        // keys, and `ShardedTmpMeta` remain strictly consistent without sending
        // zero-pad bytes over the network.
        let sharded_plan = if should_shard_across_devices(&view_spec, targets, &policy)? {
            let shards = plan_even_row_shards(&view_spec, targets)?;
            (shards.len() > 1).then_some(shards)
        } else {
            None
        };
        if let Some(shards) = sharded_plan {
                let num_shards = shards.len();
                let concurrency = std::num::NonZeroUsize::new(num_shards.clamp(1, 16)).unwrap();
                let tasks = shards.into_iter().map(|shard| {
                    let source = source.clone();
                    let base_key = base_key.clone();
                    let prefix = prefix.to_owned();
                    async move {
                        let name = format!("{prefix}-shard-{}", self.client.next_id()?);
                        let pool = self.pool_name(&shard.device, false)?;
                        let valid_rows = shard.valid_rows();
                        let part_cache_key = if policy.cache_enabled {
                            base_key.as_deref().and_then(|key| {
                                sharded_tmp_cache_key(
                                    key,
                                    shard.shard_index,
                                    num_shards,
                                    shard.row_start,
                                    shard.row_end,
                                    valid_rows,
                                    &pool,
                                )
                                .ok()
                            })
                        } else {
                            None
                        };
                        if let Some(ref ck) = part_cache_key {
                            if let Some((hit_dev, hit_spec)) = self
                                .try_borrow_cached_tmp_name(
                                    request,
                                    &name,
                                    ck,
                                    Some(&shard.shard_spec),
                                    std::slice::from_ref(&shard.device),
                                )
                                .await?
                            {
                                let padded_rows =
                                    hit_spec.shape.first().copied().unwrap_or(valid_rows);
                                return Ok(MaterializedShard {
                                    shard_index: shard.shard_index,
                                    row_start: shard.row_start,
                                    row_end: shard.row_end,
                                    padded_rows,
                                    device: hit_dev,
                                    pool,
                                    name,
                                    cache_key: part_cache_key,
                                    spec: hit_spec,
                                    cache_hit: true,
                                });
                            }
                        }
                        let mut slice_spec = shard.shard_spec.clone();
                        slice_spec.offset = shard.byte_offset;
                        let (_, dst_spec) = self
                            .materialize_sliced_output_owned(
                                request,
                                source,
                                name.clone(),
                                Some(&slice_spec),
                                &shard.device,
                            )
                            .await?;
                        if let Some(ref ck) = part_cache_key {
                            let _ = self
                                .try_publish_tmp_cache_best_effort(request, &name, ck)
                                .await?;
                        }
                        let padded_rows = dst_spec.shape.first().copied().unwrap_or(valid_rows);
                        Ok(MaterializedShard {
                            shard_index: shard.shard_index,
                            row_start: shard.row_start,
                            row_end: shard.row_end,
                            padded_rows,
                            device: shard.device,
                            pool,
                            name,
                            cache_key: part_cache_key,
                            spec: dst_spec,
                            cache_hit: false,
                        })
                    }
                });
                let results: Vec<Result<MaterializedShard>> =
                    omni_native_runtime::task::collect_bounded(tasks, concurrency).await;
                let mut materialized = Vec::with_capacity(num_shards);
                let mut first_error: Option<DataFlowError> = None;
                for item in results {
                    match item {
                        Ok(shard) => materialized.push(shard),
                        Err(err) => {
                            if first_error.is_none() {
                                first_error = Some(err);
                            }
                        }
                    }
                }
                if let Some(err) = first_error {
                    let succeeded_names: Vec<String> =
                        materialized.into_iter().map(|s| s.name).collect();
                    if !succeeded_names.is_empty() {
                        if let Ok(owner) = self.client.owner() {
                            let _ = self
                                .rpc_async(
                                    "tmp",
                                    json!({
                                        "operation": "release_names",
                                        "owner": owner,
                                        "request": request,
                                        "names": succeeded_names,
                                    }),
                                )
                                .await;
                        }
                    }
                    return Err(err);
                }
                materialized.sort_unstable_by_key(|shard| shard.shard_index);
                let all_cache_hits = materialized.iter().all(|shard| shard.cache_hit);
                Ok(MaterializedSource::Sharded {
                    shape: view_spec.shape,
                    dtype: view_spec.dtype,
                    shards: materialized,
                    all_cache_hits,
                })
        } else {
                let name = format!("{prefix}-{}", self.client.next_id()?);
                // Priority 1: check local MM cache across role target pools before
                // querying PoolUsage or issuing any RDMA/cross-pool copy.
                let whole_key = if policy.cache_enabled {
                    base_key
                        .as_deref()
                        .and_then(|key| whole_tmp_cache_key(key, &view_spec).ok())
                } else {
                    None
                };
                if let Some(ref ck) = whole_key {
                    if let Some((hit_dev, hit_spec)) = self
                        .try_borrow_cached_tmp_name(request, &name, ck, None, targets)
                        .await?
                    {
                        if hit_spec.shape == view_spec.shape && hit_spec.dtype == view_spec.dtype {
                            return Ok(MaterializedSource::Single {
                                device: hit_dev,
                                name,
                                spec: hit_spec,
                                cache_hit: true,
                            });
                        }
                        let physical = self.output_name(request, &name);
                        self.state.lock().aliases.remove(&(request, name.clone()));
                        let _ = self
                            .rpc_async(
                                "tmp",
                                json!({
                                    "operation": "release_names",
                                    "owner": self.client.owner()?,
                                    "request": request,
                                    "names": [physical]
                                }),
                            )
                            .await;
                    }
                }
                // Priority 2 (miss): pick least-used role device via PoolUsage only when
                // multiple accelerator targets are available.
                let multi_accel = targets.len() > 1
                    && (targets.iter().all(|d| d.starts_with("cuda:"))
                        || targets.iter().all(|d| d.starts_with("npu:")));
                let device = if multi_accel {
                    let headroom = self.query_accelerator_tmp_headroom(targets).await;
                    choose_least_used_device(&headroom).unwrap_or_else(|| targets[0].clone())
                } else {
                    targets[0].clone()
                };
                let backing_spec = serde_json::from_value::<TensorSpec>(source["spec"].clone()).ok();
                let use_slice = view_spec.is_contiguous()?
                    && backing_spec.as_ref().is_some_and(|backing| backing != &view_spec);
                let slice_opt = use_slice.then_some(&view_spec);
                let (_, dst_spec) = self
                    .materialize_sliced_output_owned(request, source, name.clone(), slice_opt, &device)
                    .await?;
                if let Some(ref ck) = whole_key {
                    if dst_spec.shape == view_spec.shape
                        && dst_spec.dtype == view_spec.dtype
                        && dst_spec.offset == 0
                    {
                        let _ = self
                            .try_publish_tmp_cache_best_effort(request, &name, ck)
                            .await?;
                    }
                }
                let exported_spec = if use_slice { dst_spec } else { view_spec };
                Ok(MaterializedSource::Single {
                    device,
                    name,
                    spec: exported_spec,
                    cache_hit: false,
                })
        }
    }

    /// Export a `MaterializedSource` into a wire `AllocationInfo.source` JSON
    /// descriptor (either standard single-source or `"sharded_tmp"`), preserving
    /// `cache_key` for downstream reuse.
    pub(crate) async fn export_materialized_source_owned(
        &self,
        request: u64,
        materialized: MaterializedSource,
        base_cache_key: Option<&str>,
    ) -> Result<(String, Value, bool, Option<Value>)> {
        use omni_flow_data_flow_v2::sdk::sharded_tmp::{
            ShardedTmpMeta, ShardedTmpShardMeta,
        };
        match materialized {
            MaterializedSource::Single {
                device,
                name,
                spec,
                cache_hit,
            } => {
                let mut descriptor = self
                    .export_known_output_sources_owned(request, vec![name], vec![spec], &device)
                    .await?
                    .remove(0);
                if descriptor.get("cache_key").is_none() {
                    if let Some(key) = base_cache_key.filter(|k| !k.trim().is_empty()) {
                        if let Some(obj) = descriptor.as_object_mut() {
                            obj.insert("cache_key".into(), Value::String(key.to_owned()));
                        }
                    }
                }
                Ok((device, descriptor, cache_hit, None))
            }
            MaterializedSource::Sharded {
                shape,
                dtype,
                shards,
                all_cache_hits,
            } => {
                let primary_device = shards
                    .first()
                    .map(|s| s.device.clone())
                    .ok_or_else(|| invalid("empty sharded materialization"))?;
                let mut shard_entries = Vec::with_capacity(shards.len());
                let mut meta_shards = Vec::with_capacity(shards.len());
                for shard in shards {
                    let valid_rows = shard.row_end.saturating_sub(shard.row_start);
                    let pad_rows = shard.padded_rows.saturating_sub(valid_rows);
                    let shard_name = shard.name.clone();
                    let shard_source = self
                        .export_known_output_sources_owned(
                            request,
                            vec![shard.name],
                            vec![shard.spec],
                            &shard.device,
                        )
                        .await?
                        .remove(0);
                    meta_shards.push(ShardedTmpShardMeta {
                        shard_index: shard.shard_index,
                        device: shard.device.clone(),
                        pool: Some(shard.pool.clone()),
                        name: Some(shard_name.clone()),
                        cache_key: shard.cache_key.clone(),
                        row_start: shard.row_start,
                        row_end: shard.row_end,
                        valid_rows,
                        padded_rows: shard.padded_rows,
                        pad_rows,
                    });
                    shard_entries.push(json!({
                        "shard_index": shard.shard_index,
                        "row_start": shard.row_start,
                        "row_end": shard.row_end,
                        "valid_rows": valid_rows,
                        "padded_rows": shard.padded_rows,
                        "pad_rows": pad_rows,
                        "device": shard.device,
                        "pool": shard.pool,
                        "name": shard_name,
                        "cache_key": shard.cache_key,
                        "source": shard_source,
                    }));
                }
                let meta = ShardedTmpMeta::new(
                    shape.clone(),
                    dtype,
                    base_cache_key.filter(|k| !k.trim().is_empty()).map(str::to_owned),
                    meta_shards,
                )?;
                let meta_json = serde_json::to_value(&meta)?;
                let mut descriptor = json!({
                    "sharded_tmp": {
                        "version": meta.version,
                        "shape": shape,
                        "dtype": dtype,
                        "axis": meta.axis,
                        "total_rows": meta.total_rows,
                        "row_bytes": meta.row_bytes,
                        "num_shards": meta.num_shards,
                        "base_cache_key": meta.base_cache_key,
                        "shards": shard_entries,
                    }
                });
                if let Some(key) = base_cache_key.filter(|k| !k.trim().is_empty()) {
                    if let Some(obj) = descriptor.as_object_mut() {
                        obj.insert("cache_key".into(), Value::String(key.to_owned()));
                    }
                }
                Ok((primary_device, descriptor, all_cache_hits, Some(meta_json)))
            }
        }
    }

    async fn borrow_forward_shard_readers_owned(
        &self,
        request: u64,
        shard_index: usize,
        row_start: usize,
        row_end: usize,
        padded_rows: usize,
        device: String,
        pool: String,
        name: String,
        cache_key: Option<String>,
        spec: TensorSpec,
        consumers: usize,
    ) -> Result<(Value, Vec<ExternalOutputs>, String)> {
        let bundle = ExternalOutputs {
            owner: self.client.owner()?,
            request,
            operation: 0,
            logical_names: vec![name.clone()],
            names: vec![name.clone()],
            specs: vec![spec],
            device: device.clone(),
            capability: Value::Null,
            read_only: false,
        };
        let readers: Vec<ExternalOutputs> = serde_json::from_str(
            &self
                .borrow_ready_external_readers_owned(vec![bundle; consumers], None)
                .await?,
        )?;
        let views: Vec<Value> = readers
            .iter()
            .map(|reader| {
                json!({
                    "native_tmp": {
                        "capability": reader.capability,
                        "index": 0,
                        "spec": reader.specs[0],
                        "read_only": reader.read_only
                    },
                    "shape": reader.specs[0].shape,
                    "device": reader.device
                })
            })
            .collect();
        let valid_rows = row_end.saturating_sub(row_start);
        let pad_rows = padded_rows.saturating_sub(valid_rows);
        let entry = json!({
            "shard_index": shard_index,
            "row_start": row_start,
            "row_end": row_end,
            "valid_rows": valid_rows,
            "padded_rows": padded_rows,
            "pad_rows": pad_rows,
            "device": device,
            "pool": pool,
            "name": name,
            "cache_key": cache_key,
            "__native_consumers__": views,
        });
        Ok((entry, readers, name))
    }

    async fn borrow_forward_single_readers_owned(
        &self,
        request: u64,
        device: String,
        name: String,
        spec: TensorSpec,
        consumers: usize,
    ) -> Result<(Value, Vec<ExternalOutputs>, String)> {
        let bundle = ExternalOutputs {
            owner: self.client.owner()?,
            request,
            operation: 0,
            logical_names: vec![name.clone()],
            names: vec![name.clone()],
            specs: vec![spec],
            device,
            capability: Value::Null,
            read_only: false,
        };
        let readers: Vec<ExternalOutputs> = serde_json::from_str(
            &self
                .borrow_ready_external_readers_owned(vec![bundle; consumers], None)
                .await?,
        )?;
        let views: Vec<Value> = readers
            .iter()
            .map(|reader| {
                json!({
                    "native_tmp": {
                        "capability": reader.capability,
                        "index": 0,
                        "spec": reader.specs[0],
                        "read_only": reader.read_only
                    },
                    "shape": reader.specs[0].shape,
                    "device": reader.device
                })
            })
            .collect();
        Ok((json!({"__native_consumers__": views}), readers, name))
    }

    /// Reuse native transport for a batch of direct model inputs. Same-pool
    /// source tensors are aliased by materialize_outputs_owned; remote/device
    /// transfers use that existing batched copy path and its original IO fence.
    pub(crate) async fn forward_graph_inputs_owned(&self,request:u64,fields:BTreeMap<String,InputValue>,
        target:&str,consumers:usize)->Result<ForwardInputs> {
        self.forward_graph_inputs_sharded_owned(request, fields, &[target.to_owned()], consumers).await
    }

    /// Shared multi-rank GPU tmp-buffer writer: when `targets` contains multiple
    /// role-owned accelerator devices (e.g. `["cuda:0", "cuda:1", ...]`), applies
    /// Scheme-C adaptive placement:
    /// - Large contiguous tensors (`>= min_sharded_bytes`, `rows >= 2`): evenly
    ///   sharded along axis 0 with optional padding, parallel multi-segment RDMA /
    ///   local sliced copies, and `key + part` local tmp-cache reuse.
    /// - Small tensors (`< min_sharded_bytes` or `rows <= 1`): placed intact on
    ///   the least-used role accelerator pool with `whole` cache-first reuse.
    /// - Already-sharded inbound tensors (`InputBacking::Sharded`): borrowed
    ///   zero-copy from their resident role pools with no extra copy.
    pub(crate) async fn forward_graph_inputs_sharded_owned(
        &self,
        request: u64,
        fields: BTreeMap<String, InputValue>,
        targets: &[String],
        consumers: usize,
    ) -> Result<ForwardInputs> {
        self.check()?;
        if fields.is_empty() || fields.len()>256 || consumers==0 || consumers>256 || targets.is_empty() {
            return Err(invalid("forward input field/consumer bounds"));
        }
        let primary_target = &targets[0];
        let shard_multi_gpu = targets.len() > 1
            && (targets.iter().all(|d| d.starts_with("cuda:"))
                || targets.iter().all(|d| d.starts_with("npu:")));
        let needs_adaptive = shard_multi_gpu
            || fields.values().any(|value| match value {
                InputValue::Tensor(tensor) => {
                    matches!(tensor.backing, InputBacking::Sharded(_))
                        || source_cache_key(None, &tensor.source).is_some()
                }
                _ => false,
            });
        if !needs_adaptive {
            return self.forward_graph_inputs_single_target_owned(request, fields, primary_target, consumers).await;
        }
        use omni_flow_data_flow_v2::sdk::sharded_tmp::{
            choose_placement, should_shard_across_devices, PlacementDecision, ShardedTmpPolicy,
        };
        let policy = ShardedTmpPolicy::from_env();
        let needs_inline_headroom = shard_multi_gpu
            && fields.values().any(|value| match value {
                InputValue::Inline { spec, .. } => {
                    !should_shard_across_devices(spec, targets, &policy).unwrap_or(false)
                }
                _ => false,
            });
        let headroom = if needs_inline_headroom {
            self.query_accelerator_tmp_headroom(targets).await
        } else {
            Vec::new()
        };
        let mut all_names = Vec::new();
        let mut all_readers = Vec::new();
        let mut packet = serde_json::Map::new();
        for (key, value) in fields {
            match value {
                InputValue::Inline { spec, bytes } => {
                    spec.validate(bytes.len())?;
                    match choose_placement(&spec, targets, &headroom, &policy)? {
                        PlacementDecision::SingleDevice { device } => {
                            let single = self
                                .forward_graph_inputs_single_target_owned(
                                    request,
                                    BTreeMap::from([(
                                        key.clone(),
                                        InputValue::Inline { spec, bytes },
                                    )]),
                                    &device,
                                    consumers,
                                )
                                .await?;
                            if let Some(v) = single.packet.get(&key) {
                                packet.insert(key, v.clone());
                            }
                            all_readers.extend(single.readers);
                            all_names.extend(single.names);
                        }
                        PlacementDecision::Sharded { shards } => {
                            let concurrency =
                                std::num::NonZeroUsize::new(shards.len().clamp(1, 16)).unwrap();
                            let write_tasks = shards.into_iter().map(|shard| {
                                let bytes = bytes.clone();
                                async move {
                                    let name = format!("forward-shard-{}", self.client.next_id()?);
                                    let operation = self.client.next_operation_id(request)?;
                                    let pool = self.pool_name(&shard.device, false)?;
                                    let padded_spec = shard.padded_spec();
                                    let payload_bytes: std::borrow::Cow<'_, [u8]> =
                                        if shard.pad_rows > 0 {
                                            let mut buf = vec![0u8; shard.padded_byte_len];
                                            buf[..shard.byte_len].copy_from_slice(
                                                &bytes[shard.byte_offset
                                                    ..shard.byte_offset + shard.byte_len],
                                            );
                                            std::borrow::Cow::Owned(buf)
                                        } else {
                                            std::borrow::Cow::Borrowed(
                                                &bytes[shard.byte_offset
                                                    ..shard.byte_offset + shard.byte_len],
                                            )
                                        };
                                    self.rpc_async(
                                        "tmp",
                                        json!({
                                            "operation": "submit_tensor",
                                            "owner": self.client.owner()?,
                                            "request": request,
                                            "operation_id": operation,
                                            "pool": pool,
                                            "names": [&name],
                                            "specs": [&padded_spec],
                                            "bytes": [payload_bytes.as_ref()],
                                        }),
                                    )
                                    .await?;
                                    self.wait_and_retire_tmp_async(request, operation).await?;
                                    self.borrow_forward_shard_readers_owned(
                                        request,
                                        shard.shard_index,
                                        shard.row_start,
                                        shard.row_end,
                                        shard.padded_rows,
                                        shard.device,
                                        pool,
                                        name,
                                        None,
                                        padded_spec,
                                        consumers,
                                    )
                                    .await
                                }
                            });
                            let results: Vec<Result<(Value, Vec<ExternalOutputs>, String)>> =
                                omni_native_runtime::task::collect_bounded(write_tasks, concurrency)
                                    .await;
                            let mut shard_entries = Vec::with_capacity(results.len());
                            for item in results {
                                let (entry, readers, name) = item?;
                                shard_entries.push(entry);
                                all_readers.extend(readers);
                                all_names.push(name);
                            }
                            shard_entries.sort_unstable_by_key(|entry| {
                                entry["shard_index"].as_u64().unwrap_or(0)
                            });
                            let stride_bytes =
                                omni_flow_data_flow_v2::sdk::sharded_tmp::row_bytes(&spec)?;
                            packet.insert(
                                key,
                                json!({
                                    "native_sharded_tmp": {
                                        "version": omni_flow_data_flow_v2::sdk::sharded_tmp::SHARDED_TMP_META_VERSION,
                                        "shape": spec.shape,
                                        "dtype": spec.dtype,
                                        "axis": 0,
                                        "total_rows": spec.shape.first().copied().unwrap_or(0),
                                        "row_bytes": stride_bytes,
                                        "num_shards": shard_entries.len(),
                                        "shards": shard_entries,
                                    }
                                }),
                            );
                        }
                    }
                }
                InputValue::Tensor(tensor) => match &tensor.backing {
                    InputBacking::Sharded(input_shards) => {
                        let concurrency =
                            std::num::NonZeroUsize::new(input_shards.len().clamp(1, 16)).unwrap();
                        let owned_specs: Vec<(usize, usize, usize, String, Value, TensorSpec)> =
                            input_shards
                                .iter()
                                .map(|shard| {
                                    let target_dev = if targets.iter().any(|t| t == &shard.device) {
                                        shard.device.clone()
                                    } else {
                                        targets[shard.shard_index % targets.len()].clone()
                                    };
                                    (
                                        shard.shard_index,
                                        shard.row_start,
                                        shard.row_end,
                                        target_dev,
                                        shard.source.clone(),
                                        shard.spec.clone(),
                                    )
                                })
                                .collect();
                        let shard_tasks = owned_specs.into_iter().map(
                            |(shard_index, row_start, row_end, target_dev, shard_source, shard_spec)| async move {
                                let name = format!("forward-shard-{}", self.client.next_id()?);
                                let backing_spec = serde_json::from_value::<TensorSpec>(
                                    shard_source["spec"].clone(),
                                )
                                .ok();
                                let target_pool = self.pool_name(&target_dev, false)?;
                                let same_pool = shard_source["allocation"]["location"]["pool"]
                                    .as_str()
                                    == Some(target_pool.as_str());
                                let need_slice = !same_pool
                                    && shard_spec.is_contiguous()?
                                    && backing_spec
                                        .as_ref()
                                        .is_some_and(|backing| backing != &shard_spec);
                                let slice_opt = need_slice.then_some(&shard_spec);
                                let shard_ck = shard_source
                                    .get("cache_key")
                                    .and_then(Value::as_str)
                                    .map(str::to_owned);
                                let (_, dst_spec) = self
                                    .materialize_sliced_output_owned(
                                        request,
                                        shard_source,
                                        name.clone(),
                                        slice_opt,
                                        &target_dev,
                                    )
                                    .await?;
                                let padded_rows = dst_spec
                                    .shape
                                    .first()
                                    .copied()
                                    .unwrap_or(row_end.saturating_sub(row_start));
                                self.borrow_forward_shard_readers_owned(
                                    request,
                                    shard_index,
                                    row_start,
                                    row_end,
                                    padded_rows,
                                    target_dev,
                                    target_pool,
                                    name,
                                    shard_ck,
                                    dst_spec,
                                    consumers,
                                )
                                .await
                            },
                        );
                        let results: Vec<Result<(Value, Vec<ExternalOutputs>, String)>> =
                            omni_native_runtime::task::collect_bounded(shard_tasks, concurrency)
                                .await;
                        let mut shard_entries = Vec::with_capacity(results.len());
                        for item in results {
                            let (entry, readers, name) = item?;
                            shard_entries.push(entry);
                            all_readers.extend(readers);
                            all_names.push(name);
                        }
                        shard_entries.sort_unstable_by_key(|entry| {
                            entry["shard_index"].as_u64().unwrap_or(0)
                        });
                        let stride_bytes =
                            omni_flow_data_flow_v2::sdk::sharded_tmp::row_bytes(&tensor.spec)?;
                        let base_ck = source_cache_key(None, &tensor.source).map(str::to_owned);
                        packet.insert(
                            key,
                            json!({
                                "native_sharded_tmp": {
                                    "version": omni_flow_data_flow_v2::sdk::sharded_tmp::SHARDED_TMP_META_VERSION,
                                    "shape": tensor.spec.shape,
                                    "dtype": tensor.spec.dtype,
                                    "axis": 0,
                                    "total_rows": tensor.spec.shape.first().copied().unwrap_or(0),
                                    "row_bytes": stride_bytes,
                                    "num_shards": shard_entries.len(),
                                    "base_cache_key": base_ck,
                                    "shards": shard_entries,
                                }
                            }),
                        );
                    }
                    InputBacking::Single(_) => {
                        let materialized = self
                            .materialize_source_adaptive_owned(
                                request,
                                tensor.source.clone(),
                                tensor.spec.clone(),
                                None,
                                targets,
                                "forward-input",
                            )
                            .await?;
                        match materialized {
                            MaterializedSource::Single {
                                device, name, spec, ..
                            } => {
                                let (entry, readers, name) = self
                                    .borrow_forward_single_readers_owned(
                                        request, device, name, spec, consumers,
                                    )
                                    .await?;
                                packet.insert(key, entry);
                                all_readers.extend(readers);
                                all_names.push(name);
                            }
                            MaterializedSource::Sharded {
                                shape,
                                dtype,
                                shards,
                                ..
                            } => {
                                let concurrency =
                                    std::num::NonZeroUsize::new(shards.len().clamp(1, 16)).unwrap();
                                let borrow_tasks = shards.into_iter().map(|shard| async move {
                                    self.borrow_forward_shard_readers_owned(
                                        request,
                                        shard.shard_index,
                                        shard.row_start,
                                        shard.row_end,
                                        shard.padded_rows,
                                        shard.device,
                                        shard.pool,
                                        shard.name,
                                         shard.cache_key,
                                        shard.spec,
                                        consumers,
                                    )
                                    .await
                                });
                                let results: Vec<Result<(Value, Vec<ExternalOutputs>, String)>> =
                                    omni_native_runtime::task::collect_bounded(
                                    borrow_tasks,
                                    concurrency,
                                )
                                .await;
                                let mut shard_entries = Vec::with_capacity(results.len());
                                for item in results {
                                    let (entry, readers, name) = item?;
                                    shard_entries.push(entry);
                                    all_readers.extend(readers);
                                    all_names.push(name);
                                }
                                shard_entries.sort_unstable_by_key(|entry| {
                                    entry["shard_index"].as_u64().unwrap_or(0)
                                });
                                let stride_bytes =
                                    omni_flow_data_flow_v2::sdk::sharded_tmp::row_bytes(&tensor.spec)?;
                                let base_ck =
                                    source_cache_key(None, &tensor.source).map(str::to_owned);
                                packet.insert(
                                    key,
                                    json!({
                                        "native_sharded_tmp": {
                                            "version": omni_flow_data_flow_v2::sdk::sharded_tmp::SHARDED_TMP_META_VERSION,
                                            "shape": shape,
                                            "dtype": dtype,
                                            "axis": 0,
                                            "total_rows": shape.first().copied().unwrap_or(0),
                                            "row_bytes": stride_bytes,
                                            "num_shards": shard_entries.len(),
                                            "base_cache_key": base_ck,
                                            "shards": shard_entries,
                                        }
                                    }),
                                );
                            }
                        }
                    }
                },
                InputValue::Json(_) | InputValue::Ints(_) => {
                    return Err(invalid("forward input requires a typed tensor"));
                }
            }
        }
        Ok(ForwardInputs {
            packet: Value::Object(packet),
            resources: self.clone(),
            readers: all_readers,
            request,
            names: all_names,
        })
    }

    async fn forward_graph_inputs_single_target_owned(&self,request:u64,fields:BTreeMap<String,InputValue>,
        target:&str,consumers:usize)->Result<ForwardInputs> {
        fn b64_encode(input: &[u8]) -> String {
            const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
            for chunk in input.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                let triple = (b0 << 16) | (b1 << 8) | b2;
                out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
                out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
                if chunk.len() > 1 { out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char); } else { out.push('='); }
                if chunk.len() > 2 { out.push(TABLE[(triple & 0x3f) as usize] as char); } else { out.push('='); }
            }
            out
        }
        fn inline_dtype_name(dtype: omni_flow_data_flow_v2::weight_share::Dtype) -> Option<&'static str> {
            use omni_flow_data_flow_v2::weight_share::Dtype::*;
            match dtype {
                Bool => Some("bool"), U8 => Some("u8"), I8 => Some("i8"),
                I16 => Some("i16"), I32 => Some("i32"), I64 => Some("i64"),
                F16 => Some("f16"), Bf16 => Some("bf16"), F32 => Some("f32"), F64 => Some("f64"),
                _ => None,
            }
        }
        let inline_limit: usize = std::env::var("OMNI_FLOW_INLINE_FORWARD_INPUT_MAX_BYTES")
            .ok().and_then(|value| value.parse().ok()).unwrap_or(0);
        let mut names=Vec::new();let mut specs=Vec::new();let mut keys=Vec::new();
        let mut uploads=Vec::new();let mut copies:BTreeMap<String,Vec<(usize,Value,String)>>=BTreeMap::new();
        let mut packet=serde_json::Map::new();
        for (key,value) in fields {
            match value {
                InputValue::Inline {spec,bytes}=>{
                    spec.validate(bytes.len())?;
                    if inline_limit > 0 && target == "cpu" && bytes.len() <= inline_limit {
                        if let Some(dtype_name) = inline_dtype_name(spec.dtype) {
                            packet.insert(key, json!({"__native_inline_tensor__": {
                                "dtype": dtype_name, "shape": spec.shape, "b64": b64_encode(bytes.as_ref()),
                            }}));
                            continue;
                        }
                    }
                    let name=format!("forward-input-{}",self.client.next_id()?);
                    uploads.push((name.clone(),spec.clone(),bytes));
                    names.push(name);specs.push(spec);keys.push(key);
                },
                InputValue::Tensor(tensor)=>{
                    let name=format!("forward-input-{}",self.client.next_id()?);
                    let source=tensor.source.clone();
                    let group=serde_json::to_string(&json!([source["endpoint"],source["owner"],source["request"]]))?;
                    let spec_idx=specs.len();
                    copies.entry(group).or_default().push((spec_idx,source,name.clone()));
                    names.push(name);specs.push(tensor.spec.clone());keys.push(key);
                },
                InputValue::Json(_)|InputValue::Ints(_)=>return Err(invalid("forward input requires a typed tensor")),
            }
        }
        if names.is_empty() {
            return Ok(ForwardInputs {packet:Value::Object(packet),resources:self.clone(),readers:Vec::new(),request,names});
        }
        if !uploads.is_empty() {
            let operation=self.client.next_operation_id(request)?;let pool=self.pool_name(target,false)?;
            self.rpc_async("tmp",json!({"operation":"submit_tensor","owner":self.client.owner()?,"request":request,
                "operation_id":operation,"pool":pool,"names":uploads.iter().map(|v|&v.0).collect::<Vec<_>>(),
                "specs":uploads.iter().map(|v|&v.1).collect::<Vec<_>>(),
                "bytes":uploads.iter().map(|v|v.2.as_ref()).collect::<Vec<_>>()})).await?;
            self.wait_and_retire_tmp_async(request,operation).await?;
        }
        for values in copies.into_values() {
            let mut spec_indices=Vec::with_capacity(values.len());
            let mut sources=Vec::with_capacity(values.len());
            let mut copy_names=Vec::with_capacity(values.len());
            let mut group_views=Vec::with_capacity(values.len());
            for (idx,source,name) in values {
                spec_indices.push(idx);
                group_views.push(specs[idx].clone());
                sources.push(source);
                copy_names.push(name);
            }
            let (receipt,_)=self.materialize_outputs_with_operation(request,sources.clone(),copy_names,target).await?;
            rebase_materialized_views(&sources,&mut group_views,&receipt)?;
            for (idx,view) in spec_indices.into_iter().zip(group_views) {
                specs[idx]=view;
            }
        }
        let bundle=ExternalOutputs {owner:self.client.owner()?,request,operation:0,
            logical_names:names.clone(),names:names.clone(),specs,device:target.into(),capability:Value::Null,read_only:false};
        let readers:Vec<ExternalOutputs>=serde_json::from_str(&self.borrow_ready_external_readers_owned(vec![bundle;consumers],None).await?)?;
        for (index,key) in keys.into_iter().enumerate() {
            let views=readers.iter().map(|reader|json!({"native_tmp":{"capability":reader.capability,
                "index":index,"spec":reader.specs[index],"read_only":reader.read_only},
                "shape":reader.specs[index].shape,"device":reader.device})).collect::<Vec<_>>();
            packet.insert(key,json!({"__native_consumers__":views}));
        }
        Ok(ForwardInputs {packet:Value::Object(packet),resources:self.clone(),readers,request,names})
    }
}
