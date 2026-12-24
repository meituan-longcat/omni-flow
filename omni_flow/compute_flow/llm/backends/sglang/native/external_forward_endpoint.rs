//! Prepared external worker transaction on the original retained Registry.
//! Only fixed tensor arithmetic crosses the numerical callback boundary.
use super::{Binding, Client, PreparedTensorAccess, Registry};
use crate::{
    endpoint_completion::{
        submit_typed_endpoint_completion, NativeEndpointCompletion, NativeEndpointScope,
    },
    request_plan::{Device, TensorView, Workspaces},
    retained_forward::request_binding::{
        clear_containers, materialize_tensor_view, ResolvedWorkspaceBinding,
    },
};
use omni_flow_data_flow_v2::{
    service::protocol::ProducerAttach,
    tmp_param::TensorSpec,
    types::{DataFlowError, Result as NativeResult},
    weight_share::Dtype,
};
use omni_native_runtime::{bindings::python::PythonBoundary as _, io::StateMutex};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const LAYOUT: &[&str] = crate::hyperparams::FORWARD_LAYOUT_FIELDS;
fn invalid(message: &str) -> DataFlowError {
    DataFlowError::Invalid(format!("prepared external worker: {message}"))
}
fn object<'a>(value: &'a Value, name: &str) -> NativeResult<&'a Map<String, Value>> {
    value.as_object().ok_or_else(|| invalid(name))
}
fn field<'a>(value: &'a Map<String, Value>, name: &str) -> NativeResult<&'a Value> {
    value
        .get(name)
        .ok_or_else(|| invalid(&format!("missing {name}")))
}
fn count(value: &Value, name: &str) -> NativeResult<usize> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid(name))
}
fn capability(value: &Value) -> NativeResult<ProducerAttach> {
    let cap: ProducerAttach = serde_json::from_value(value.clone())?;
    // Reuse the original strict SDK selector, including zero identity checks.
    super::selected_owned(&serde_json::to_string(&vec![&cap])?, None)?;
    Ok(cap)
}

fn workspace_anchor(value: &Value) -> NativeResult<String> {
    // Preparation already accepts multiple original arenas per consumer.
    // Forward uses the same strict selector and the same first-arena anchor.
    let row = if value.is_array() { value.clone() } else { Value::Array(vec![value.clone()]) };
    let (_, keys) = super::selected_owned(&serde_json::to_string(&row)?, None)?;
    keys.into_iter().next().ok_or_else(|| invalid("workspace anchor missing"))
}

/// Owned metadata and independently allocated tensors only. This is stored in
/// the original imported Entry and is dropped with that exact incarnation.
/// It never contains capabilities, callbacks or views of its own MM grant.
pub(crate) struct PreparedWorkspaceGeometry {
    layouts: Vec<Value>,
    slots: Value,
    tensors: StateMutex<BTreeMap<String, Py<PyAny>>>,
    // Original Entry's current framed-transport receipt projection. It never
    // authorizes a claim/release; an unconfirmed frame blocks retirement.
    native_frame: StateMutex<Option<Arc<ExternalFrameReceipt>>>,
}
pub(crate) struct ExternalFrameReceipt {
    receipt: StateMutex<Option<Arc<NativeEndpointCompletion>>>,
    unknown: std::sync::atomic::AtomicBool,
}
impl ExternalFrameReceipt {
    pub(crate) fn new()->Arc<Self> {Arc::new(Self {receipt:StateMutex::new(None),unknown:std::sync::atomic::AtomicBool::new(false)})}
    pub(crate) fn retain(&self,receipt:Arc<NativeEndpointCompletion>) {
        let mut slot=self.receipt.lock();assert!(slot.is_none(),"one original frame accepts only one receipt");*slot=Some(receipt);
    }
    pub(crate) fn mark_unknown(&self) {self.unknown.store(true,std::sync::atomic::Ordering::Release);}
}
impl PreparedWorkspaceGeometry {
    pub(crate) fn attach_frame_owned(&self,frame:&Arc<ExternalFrameReceipt>)->NativeResult<()> {
        let mut slot=self.native_frame.lock();
        if slot.is_some() {return Err(DataFlowError::Busy("workspace has another in-flight native frame".into()));}
        *slot=Some(frame.clone());Ok(())
    }
    pub(crate) fn detach_frame_owned(&self,frame:&Arc<ExternalFrameReceipt>)->NativeResult<()> {
        if frame.unknown.load(std::sync::atomic::Ordering::Acquire) {
            return Err(DataFlowError::Quarantined("unconfirmed native frame cannot be detached".into()));
        }
        let removed={let mut slot=self.native_frame.lock();
            if !slot.as_ref().is_some_and(|current|Arc::ptr_eq(current,frame)) {
                return Err(DataFlowError::Quarantined("workspace frame incarnation changed before completed agreement".into()));
            }
            slot.take()
        };
        drop(removed);Ok(())
    }
    pub(crate) fn ensure_frame_retirement_owned(&self)->NativeResult<()> {
        let slot=self.native_frame.lock();
        if let Some(frame)=slot.as_ref() {
            return Err(if frame.unknown.load(std::sync::atomic::Ordering::Acquire) {
                DataFlowError::Quarantined("workspace retains an unconfirmed native frame receipt".into())
            }else{DataFlowError::Busy("workspace native frame has not reached all-rank Completed".into())});
        }
        Ok(())
    }
    fn matches(&self, other: &Self) -> bool {
        self.layouts == other.layouts && self.slots == other.slots
    }
}

impl Registry {
    fn validate_external_claims(&self, spaces: &Workspaces, binding: Binding) -> NativeResult<()> {
        let entries = self.entries.lock();
        self.ensure_admission_locked(&entries)?;
        for workspace in &spaces.values {
            let resolved = ResolvedWorkspaceBinding {
                ordinal: binding.ordinal,
                host: binding.host,
                stream: binding.stream,
                read_only: workspace.read_only,
            };
            resolved.validate_owned(workspace)?;
            let expected = Binding {
                read_only: workspace.read_only,
                ..binding
            };
            for cap in &workspace.capabilities {
                let key = serde_json::to_string(cap)?;
                let entry = entries
                    .get(&key)
                    .ok_or_else(|| invalid("all tensor workspaces must already be imported"))?;
                if entry.busy || entry.preparing || entry.retiring {
                    return Err(DataFlowError::Busy(
                        "tensor workspace is active or retiring".into(),
                    ));
                }
                if entry.binding != expected || entry.grant.is_none() {
                    return Err(invalid(
                        "tensor workspace binding differs from prepared import",
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_external_views(&self, tree: &TensorTree, spaces: &Workspaces) -> NativeResult<()> {
        fn visit(
            tree: &TensorTree,
            spaces: &Workspaces,
            entries: &BTreeMap<String, super::Entry>,
        ) -> NativeResult<()> {
            let view = |view: &TensorView| -> NativeResult<()> {
                let cap = &spaces.values[view.workspace].capabilities[view.capability];
                let key = serde_json::to_string(cap)?;
                let grant = entries
                    .get(&key)
                    .and_then(|entry| entry.grant.as_ref())
                    .ok_or_else(|| invalid("tensor mapping disappeared before validation"))?;
                let mut storage = view.spec.clone();
                if matches!(storage.dtype, Dtype::Float8E4m3fn | Dtype::Float8E5m2) {
                    storage.dtype = Dtype::U8;
                }
                grant.validate_tensor_view_owned(view.index, &storage)
            };
            match tree {
                TensorTree::Tensor(value) => view(value)?,
                TensorTree::Composite { segments, .. } => {
                    for value in segments {
                        view(value)?;
                    }
                }
                TensorTree::Object(fields) => {
                    for (_, child) in fields {
                        visit(child, spaces, entries)?;
                    }
                }
                TensorTree::Array(children) => {
                    for child in children {
                        visit(child, spaces, entries)?;
                    }
                }
                TensorTree::Literal(_) => {}
            }
            Ok(())
        }
        // Same Registry -> grant lock order as the original claims. No GIL,
        // callback, import, authorization change or view retention occurs.
        let entries = self.entries.lock();
        visit(tree, spaces, &entries)
    }
    fn external_geometry(
        &self,
        key: &str,
        binding: Binding,
    ) -> NativeResult<Arc<PreparedWorkspaceGeometry>> {
        let entries = self.entries.lock();
        self.ensure_admission_locked(&entries)?;
        let entry = entries
            .get(key)
            .ok_or_else(|| invalid("workspace must already be imported"))?;
        if entry.retiring || entry.preparing || entry.binding != binding || entry.grant.is_none() {
            return Err(invalid(
                "workspace binding is changed, preparing or retiring",
            ));
        }
        entry
            .external_prepared
            .clone()
            .ok_or_else(|| invalid("external workspace geometry was not prepared"))
    }
    fn bind_external_geometry(
        &self,
        key: &str,
        keys: Vec<String>,
        geometry: Arc<PreparedWorkspaceGeometry>,
        binding: Binding,
        preparations:&[super::RetainedForwardStep],
    ) -> NativeResult<()> {
        let mut entries = self.entries.lock();
        // Accepted prepare may finish mounting its immutable geometry after
        // shutdown seals new reserve/claim admission. Its original reservation
        // is already part of the sealed drain and cannot be abandoned here.
        let owns=|key:&str|preparations.iter().any(|step|step.active
            && std::ptr::eq(step.registry.as_ref(),self)&&step.keys.iter().any(|owned|owned==key));
        if !owns(key)||keys.iter().any(|key|!owns(key)) {
            return Err(invalid("geometry mount requires the exact original preparation exclusions"));
        }
        let anchor = entries
            .get(key)
            .ok_or_else(|| invalid("workspace must be prepared before binding"))?;
        if anchor.request_state.is_some() || anchor.compute_payload.is_some() {
            return Err(invalid("workspace already has a different compute owner"));
        }
        if !anchor.busy || !anchor.preparing || anchor.retiring {
            return Err(DataFlowError::Busy(
                "workspace is active or retiring".into(),
            ));
        }
        if anchor.binding != binding || anchor.grant.is_none() || keys.iter().any(|k| k == key) {
            return Err(invalid(
                "workspace requires distinct prepared forward grants",
            ));
        }
        if anchor.forward_keys.as_ref().is_some_and(|old| old != &keys)
            || anchor
                .external_prepared
                .as_ref()
                .is_some_and(|old| !old.matches(&geometry))
        {
            return Err(invalid(
                "external workspace geometry and forward binding are immutable",
            ));
        }
        for key in &keys {
            let entry = entries
                .get(key)
                .ok_or_else(|| invalid("forward grant was not prepared"))?;
            if !entry.busy || !entry.preparing || entry.retiring {
                return Err(DataFlowError::Busy(
                    "forward grant is active or retiring".into(),
                ));
            }
            if entry.binding != binding || entry.grant.is_none() {
                return Err(invalid("forward and workspace bindings differ"));
            }
        }
        let anchor = entries
            .get_mut(key)
            .expect("anchor checked under same lock");
        if anchor.forward_keys.is_none() {
            anchor.forward_keys = Some(keys);
        }
        // Never replace an existing Arc/cache; repeated preparation validates
        // the same immutable layout but preserves its numerical buffers.
        if anchor.external_prepared.is_none() {
            anchor.external_prepared = Some(geometry);
        }
        Ok(())
    }
}

/// Retains ordered occurrences; only original full capabilities are deduped.
/// Composite is dense logical bytes, while a leaf retains its original strides.
enum TensorTree {
    Literal(Value),
    Object(Vec<(String, Self)>),
    Array(Vec<Self>),
    Tensor(TensorView),
    Composite {
        segments: Vec<TensorView>,
        spec: TensorSpec,
        write_only: bool,
    },
}
fn parse_tree(
    value: &Value,
    rank: u32,
    device: &Device,
    spaces: &mut Workspaces,
) -> NativeResult<TensorTree> {
    match value {
        Value::Object(map) if map.contains_key("__native_consumers__") => {
            if map.len() != 1 {
                return Err(invalid(
                    "consumer tensor wrapper contains unexpected fields",
                ));
            }
            let values = field(map, "__native_consumers__")?
                .as_array()
                .ok_or_else(|| invalid("consumer tensor list"))?;
            let selected = values
                .get(rank as usize)
                .ok_or_else(|| invalid("consumer index outside topology"))?;
            parse_tree(selected, rank, device, spaces)
        }
        Value::Object(map) if map.contains_key("native_tmp") => {
            let descriptor = object(field(map, "native_tmp")?, "tensor descriptor")?;
            if descriptor.get("prepared").and_then(Value::as_bool) != Some(true) {
                return Err(invalid("prepared-only endpoint requires prepared=true"));
            }
            let read_only = field(descriptor, "read_only")?
                .as_bool()
                .ok_or_else(|| invalid("tensor read_only must be boolean"))?;
            let declared = field(map, "device")?
                .as_str()
                .ok_or_else(|| invalid("tensor device"))?;
            let matches = device.matches_declared(declared);
            if !matches {
                return Err(invalid("tensor device differs from actual worker binding"));
            }
            capability(field(descriptor, "capability")?)?;
            Ok(TensorTree::Tensor(spaces.tensor(
                descriptor,
                device.clone(),
                read_only,
            )?))
        }
        Value::Object(map) if map.contains_key("native_composite") => {
            let descriptor = object(field(map, "native_composite")?, "composite descriptor")?;
            let dtype: Dtype = serde_json::from_value(field(descriptor, "dtype")?.clone())?;
            let shape: Vec<usize> = serde_json::from_value(field(descriptor, "shape")?.clone())?;
            let spec = TensorSpec::contiguous(dtype, shape);
            let bytes = spec.byte_len()?;
            spec.span_end()?;
            let write_only = field(descriptor, "write_only")?
                .as_bool()
                .ok_or_else(|| invalid("composite write_only must be boolean"))?;
            let mut segments = vec![];
            let mut total = 0usize;
            for segment in field(descriptor, "segments")?
                .as_array()
                .ok_or_else(|| invalid("composite segments"))?
            {
                let TensorTree::Tensor(view) = parse_tree(segment, rank, device, spaces)? else {
                    return Err(invalid("composite segments must be original leaf tensors"));
                };
                if view.spec.dtype != Dtype::U8
                    || view.spec.shape.len() != 1
                    || !view.spec.is_contiguous()?
                {
                    return Err(invalid("composite segments require dense byte vectors"));
                }
                if write_only && spaces.values[view.workspace].read_only {
                    return Err(invalid("composite output segment is read-only"));
                }
                total = total
                    .checked_add(view.spec.byte_len()?)
                    .ok_or_else(|| invalid("composite byte coverage overflow"))?;
                segments.push(view);
            }
            if total != bytes {
                return Err(invalid(
                    "composite byte coverage differs from declared shape",
                ));
            }
            Ok(TensorTree::Composite {
                segments,
                spec,
                write_only,
            })
        }
        Value::Object(map) => Ok(TensorTree::Object(
            map.iter()
                .map(|(key, value)| Ok((key.clone(), parse_tree(value, rank, device, spaces)?)))
                .collect::<NativeResult<_>>()?,
        )),
        Value::Array(values) => Ok(TensorTree::Array(
            values
                .iter()
                .map(|value| parse_tree(value, rank, device, spaces))
                .collect::<NativeResult<_>>()?,
        )),
        value => Ok(TensorTree::Literal(value.clone())),
    }
}
/// Validate every routed descriptor, including a later/unselected consumer,
/// before the first local claim. This does not import a foreign-rank arena.
fn validate_tree_schema(value: &Value) -> NativeResult<()> {
    match value {
        Value::Object(map) if map.contains_key("__native_consumers__") => {
            if map.len() != 1 {
                return Err(invalid("consumer wrapper fields"));
            }
            for value in field(map, "__native_consumers__")?
                .as_array()
                .ok_or_else(|| invalid("consumer list"))?
            {
                validate_tree_schema(value)?;
            }
        }
        Value::Object(map) if map.contains_key("native_tmp") => {
            let name = field(map, "device")?
                .as_str()
                .ok_or_else(|| invalid("tensor device"))?;
            let device = Device::parse(name, Some(0)).map_err(|err| invalid(&err))?;
            let mut spaces = Workspaces::default();
            let TensorTree::Tensor(view) = parse_tree(value, 0, &device, &mut spaces)? else {
                unreachable!()
            };
            if let Some(shape) = map.get("shape") {
                if serde_json::from_value::<Vec<usize>>(shape.clone())? != view.spec.shape {
                    return Err(invalid(
                        "tensor shape projection differs from original spec",
                    ));
                }
            }
        }
        Value::Object(map) if map.contains_key("native_composite") => {
            let descriptor = object(field(map, "native_composite")?, "composite descriptor")?;
            let segments = field(descriptor, "segments")?
                .as_array()
                .ok_or_else(|| invalid("composite segments"))?;
            for segment in segments {
                validate_tree_schema(segment)?;
            }
            let name = segments
                .first()
                .and_then(|x| x.get("device"))
                .and_then(Value::as_str)
                .unwrap_or("cpu");
            let device = Device::parse(name, Some(0)).map_err(|err| invalid(&err))?;
            parse_tree(value, 0, &device, &mut Workspaces::default())?;
        }
        Value::Object(map) => {
            for value in map.values() {
                validate_tree_schema(value)?;
            }
        }
        Value::Array(values) => {
            for value in values {
                validate_tree_schema(value)?;
            }
        }
        _ => {}
    }
    Ok(())
}
fn ensure_writable(tree: &TensorTree, spaces: &Workspaces) -> NativeResult<()> {
    let views = match tree {
        TensorTree::Tensor(view) => std::slice::from_ref(view),
        TensorTree::Composite {
            segments,
            write_only,
            ..
        } => {
            if !write_only {
                return Err(invalid("composite output must be write-only"));
            }
            segments.as_slice()
        }
        _ => return Err(invalid("output requires tensor metadata")),
    };
    if views
        .iter()
        .any(|view| spaces.values[view.workspace].read_only)
    {
        return Err(invalid("output capability is read-only"));
    }
    Ok(())
}
fn unique_bindings(spaces: &Workspaces) -> NativeResult<()> {
    let mut seen = BTreeMap::new();
    for workspace in &spaces.values {
        for cap in &workspace.capabilities {
            let key = serde_json::to_string(cap)?;
            if let Some(previous) =
                seen.insert(key, (workspace.device.clone(), workspace.read_only))
            {
                if previous != (workspace.device.clone(), workspace.read_only) {
                    return Err(invalid(
                        "same capability has conflicting device/read-only contracts",
                    ));
                }
            }
        }
    }
    Ok(())
}
fn first_view(tree: &TensorTree) -> Option<&TensorView> {
    match tree {
        TensorTree::Tensor(view) => Some(view),
        TensorTree::Composite { segments, .. } => segments.first(),
        _ => None,
    }
}
fn tensor_shape(tree: &TensorTree) -> Option<&[usize]> {
    match tree {
        TensorTree::Tensor(view) => Some(&view.spec.shape),
        TensorTree::Composite { spec, .. } => Some(&spec.shape),
        _ => None,
    }
}

fn validate_slots(value: &Value, ranks: usize) -> NativeResult<()> {
    if value.is_null() {
        return Ok(());
    }
    let map = object(value, "slot bindings must be object")?;
    if count(field(map, "page_size")?, "page size")? == 0 {
        return Err(invalid("page size must be positive"));
    }
    let canonical = field(map, "canonical")?
        .as_array()
        .ok_or_else(|| invalid("canonical slots"))?;
    let ids = canonical
        .iter()
        .map(|v| count(v, "canonical slot"))
        .collect::<NativeResult<Vec<_>>>()?;
    if ids.is_empty() || ids.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid("canonical slots must be sorted and unique"));
    }
    let by_rank = object(field(map, "by_rank")?, "rank slot mapping")?;
    if by_rank.len() != ranks {
        return Err(invalid("slot mappings do not cover topology"));
    }
    for rank in 0..ranks {
        let targets = by_rank
            .get(&rank.to_string())
            .and_then(Value::as_array)
            .filter(|row| row.len() == ids.len())
            .ok_or_else(|| invalid("rank slot count differs"))?;
        for target in targets {
            count(target, "rank slot")?;
        }
    }
    Ok(())
}
fn merged_slots(values: &[Value], ranks: usize) -> NativeResult<Value> {
    if values.iter().all(Value::is_null) { return Ok(Value::Null); }
    let mut page_size = None;
    let mut rows = vec![BTreeMap::new(); ranks];
    for value in values {
        validate_slots(value, ranks)?;
        if value.is_null() { return Err(invalid("mixed absent and present slot bindings")); }
        let size = value["page_size"].as_u64().unwrap();
        if page_size.replace(size).is_some_and(|old| old != size) { return Err(invalid("workspace page sizes differ")); }
        let canonical = value["canonical"].as_array().unwrap();
        for (rank, row) in rows.iter_mut().enumerate() {
            for (source, target) in canonical.iter().zip(value["by_rank"][rank.to_string()].as_array().unwrap()) {
                let source = source.as_u64().unwrap(); let target = target.as_u64().unwrap();
                if row.insert(source, target).is_some_and(|old| old != target) { return Err(invalid("conflicting prepared slot mapping")); }
            }
        }
    }
    Ok(serde_json::json!({"page_size":page_size.unwrap(),"canonical":rows[0].keys().copied().collect::<Vec<_>>(),
        "by_rank":rows.iter().enumerate().map(|(rank,row)|(rank.to_string(),row.values().copied().collect::<Vec<_>>())).collect::<BTreeMap<_,_>>()}))
}
fn numerical_layout(spec: &Map<String, Value>) -> NativeResult<Value> {
    Ok(Value::Object(
        LAYOUT
            .iter()
            .map(|name| Ok(((*name).into(), field(spec, name)?.clone())))
            .collect::<NativeResult<_>>()?,
    ))
}
fn validate_layout(layout: &Value) -> NativeResult<()> {
    let mut spec = object(layout, "forward layout")?.clone();
    for name in LAYOUT {
        field(&spec, name)?;
    }

    if spec.keys().any(|key| !LAYOUT.contains(&key.as_str())) {
        return Err(invalid("unexpected declared layout fields"));
    }
    for name in ["input_ids_meta", "slot_ids_meta", "output_meta"] {
        spec.insert(name.into(), serde_json::json!({}));
    }
    if spec
        .get("extend_prefix_lens")
        .and_then(Value::as_array)
        .is_some_and(|xs| xs.iter().any(|x| x.as_u64().is_some_and(|n| n > 0)))
    {
        spec.insert("prefix_slot_ids_meta".into(), serde_json::json!({}));
    }
    omni_flow_llm_engine::control::validate_external_forward(
        &serde_json::json!({"spec":spec}).as_object().unwrap(),
    )
}

pub(crate) struct PreparedExternalForward {
    tree: TensorTree,
    spaces: Workspaces,
    anchor: String,
    geometry: Arc<PreparedWorkspaceGeometry>,
    geometries: Vec<(String, Arc<PreparedWorkspaceGeometry>)>,
    slots: Value,
    layout: Value,
}
pub(crate) struct PreparedExternalWorkspace {
    workspace_wire: String,
    kv_wire: Option<String>,
    anchor: String,
    forward_keys: Vec<String>,
    geometry: Arc<PreparedWorkspaceGeometry>,
}
#[derive(Clone, Copy)]
enum Operation {
    Prepare,
    Forward,
}
pub(crate) enum PreparedExternalOperation {
    Prepare(PreparedExternalWorkspace),
    Forward(PreparedExternalForward),
}
#[pyclass(frozen)]
pub(crate) struct NativeExternalWorkerEndpoint {
    pid: u32,
    client: Client,
    rank: u32,
    device: Device,
    kv_enabled: bool,
    operation: Operation,
    initialize: Py<PyAny>,
    numerical: Py<PyAny>,
    stage_scope: Py<PyAny>,
    numeric_cache: Arc<StateMutex<Vec<(String, Py<PyAny>)>>>,
}
impl NativeExternalWorkerEndpoint {
    pub(crate) fn attach_frame_owned(&self,prepared:&PreparedExternalOperation,
        frame:&Arc<ExternalFrameReceipt>)->NativeResult<Option<Vec<Arc<PreparedWorkspaceGeometry>>>> {
        if self.pid!=std::process::id() {return Err(DataFlowError::Quarantined("external frame inherited across fork".into()));}
        self.client.inner.owner()?;
        let PreparedExternalOperation::Forward(plan)=prepared else {return Ok(None);};
        // Serialize mounting with ORIGINAL Registry retirement. A stale pure
        // preflight Arc cannot attach a new frame after close removes its root.
        let entries=self.client.retained_forwards.entries.lock();
        self.client.retained_forwards.ensure_admission_locked(&entries)?;
        for (key, geometry) in &plan.geometries {
            let entry=entries.get(key).ok_or_else(||invalid("workspace incarnation disappeared before native frame mount"))?;
            if entry.busy||entry.preparing||entry.retiring||entry.grant.is_none() {
                return Err(DataFlowError::Busy("workspace cannot mount a frame while active or retiring".into()));
            }
            if !entry.external_prepared.as_ref().is_some_and(|current|Arc::ptr_eq(current,geometry)) {
                return Err(invalid("workspace geometry incarnation changed before native frame mount"));
            }
        }
        let mut attached:Vec<Arc<PreparedWorkspaceGeometry>>=Vec::new();
        for (_, geometry) in &plan.geometries {
            if let Err(error)=geometry.attach_frame_owned(frame) {
                for previous in &attached {previous.detach_frame_owned(frame)?;}
                return Err(error);
            }
            attached.push(geometry.clone());
        }
        Ok(Some(attached))
    }
    pub(crate) fn operation_contract(&self) -> &'static str {
        match self.operation {
            Operation::Prepare => "external.workspace.prepare/v1",
            Operation::Forward => "external.forward/v1",
        }
    }
    pub(crate) fn stage_scope_owned(&self, py: Python<'_>) -> Py<PyAny> {
        self.stage_scope.clone_ref(py)
    }
    fn binding(&self, stream: u64, read_only: bool) -> Binding {
        match self.device {
            Device::Cpu => Binding {
                ordinal: 0,
                host: true,
                stream: 0,
                read_only,
            },
            Device::Accelerator(_, ordinal) => Binding {
                ordinal,
                host: false,
                stream,
                read_only,
            },
        }
    }
    fn actual_stream(&self) -> NativeResult<u64> {
        match self.device {
            Device::Cpu => Ok(0),
            Device::Accelerator(_, ordinal) => self
                .client
                .streams
                .get()
                .ok_or_else(|| invalid("accelerator stream reader must be bound at startup"))?
                .capture(&[ordinal])
                .map_err(|e| invalid(&e))?
                .get(&ordinal)
                .copied()
                .ok_or_else(|| invalid("accelerator stream capture missing ordinal")),
        }
    }
    pub(crate) fn validate_native(&self, value: &Value) -> NativeResult<PreparedExternalOperation> {
        if self.pid != std::process::id() {
            return Err(DataFlowError::Quarantined(
                "external endpoint inherited across fork".into(),
            ));
        }
        // Settled preflight rejection after shutdown, before an endpoint
        // receipt is submitted. Actual reserve/claim still rechecks under the
        // same Registry lock after the collective admission gap.
        drop(self.client.retained_forwards.admit_registration_owned()?);
        let args = object(value, "endpoint parameters must be object")?;
        match self.operation {
            Operation::Prepare => {
                if args.keys().any(|name| {
                    !matches!(
                        name.as_str(),
                        "capabilities_by_consumer"
                            | "native_kv_capabilities"
                            | "forward_layouts"
                            | "native_kv_slot_bindings"
                    )
                }) {
                    return Err(invalid("unexpected workspace prepare argument"));
                }
                let rows = field(args, "capabilities_by_consumer")?
                    .as_array()
                    .filter(|xs| !xs.is_empty())
                    .ok_or_else(|| invalid("workspace consumers must be nonempty"))?;
                // Full collective schema validation precedes any local reserve.
                for row in rows {
                    super::selected_owned(&serde_json::to_string(row)?, None)?;
                }
                let row = rows
                    .get(self.rank as usize)
                    .ok_or_else(|| invalid("worker outside consumer topology"))?;
                let workspace_wire = serde_json::to_string(row)?;
                let (_, keys) = super::selected_owned(&workspace_wire, None)?;
                let anchor = keys
                    .first()
                    .cloned()
                    .ok_or_else(|| invalid("workspace anchor missing"))?;
                let caps = field(args, "native_kv_capabilities")?
                    .as_array()
                    .ok_or_else(|| invalid("KV capabilities must be array"))?;
                let (kv_wire, forward_keys) = if caps.is_empty() {
                    if self.kv_enabled {
                        return Err(invalid("external KV requires original capabilities"));
                    }
                    (None, vec![])
                } else {
                    let wire = serde_json::to_string(caps)?;
                    for rank in 0..rows.len() {
                        super::selected_owned(
                            &wire,
                            Some(u32::try_from(rank).map_err(|_| invalid("rank overflow"))?),
                        )?;
                    }
                    let (selected, keys) = super::selected_owned(&wire, Some(self.rank))?;
                    (Some(serde_json::to_string(&selected)?), keys)
                };
                if keys.iter().any(|key| forward_keys.contains(key)) {
                    return Err(invalid("workspace and KV capabilities overlap"));
                }
                let slots = args
                    .get("native_kv_slot_bindings")
                    .cloned()
                    .unwrap_or(Value::Null);
                if kv_wire.is_some() && slots.is_null() {
                    return Err(invalid("external KV requires slot bindings"));
                }
                validate_slots(&slots, rows.len())?;
                let layouts = match args.get("forward_layouts") {
                    None | Some(Value::Null) => vec![],
                    Some(Value::Array(xs)) => xs.clone(),
                    _ => return Err(invalid("forward layouts must be array")),
                };
                let mut seen_layouts = BTreeSet::new();
                for layout in &layouts {
                    validate_layout(layout)?;
                    if !seen_layouts.insert(serde_json::to_string(layout)?) {
                        return Err(invalid("duplicate declared layout"));
                    }
                }
                Ok(PreparedExternalOperation::Prepare(
                    PreparedExternalWorkspace {
                        workspace_wire,
                        kv_wire,
                        anchor,
                        forward_keys,
                        geometry: Arc::new(PreparedWorkspaceGeometry {
                            layouts,
                            slots,
                            tensors: StateMutex::new(BTreeMap::new()),
                            native_frame: StateMutex::new(None),
                        }),
                    },
                ))
            }
            Operation::Forward => {
                if args.len() != 1 {
                    return Err(invalid("external forward requires only spec"));
                }
                let mut spec = object(field(args, "spec")?, "forward spec")?.clone();
                for key in [
                    "input_ids_meta",
                    "slot_ids_meta",
                    "output_meta",
                    "input_embeds_meta",
                    "prefix_slot_ids_meta",
                    "model_extras",
                ] {
                    if let Some(value) = spec.get(key) {
                        validate_tree_schema(value)?;
                    }
                }

                // Validate the compact wire shape before expanding declarations.
                omni_flow_llm_engine::control::validate_external_forward(args)?;
                let workspaces = field(&spec, "native_kv_workspaces")?
                    .as_array()
                    .ok_or_else(|| invalid("prepared workspaces are required"))?
                    .clone();
                let anchors = workspaces.iter().map(workspace_anchor).collect::<NativeResult<Vec<_>>>()?;
                let anchor = anchors.get(self.rank as usize)
                    .ok_or_else(|| invalid("workspace topology does not cover rank"))?.clone();
                let stream = self.actual_stream()?;
                let geometry = self
                    .client
                    .retained_forwards
                    .external_geometry(&anchor, self.binding(stream, false))?;
                let local = &workspaces[self.rank as usize];
                let local = if local.is_array() {local.clone()} else {Value::Array(vec![local.clone()])};
                let (_, keys) = super::selected_owned(&serde_json::to_string(&local)?, None)?;
                let mut geometries = vec![(anchor.clone(), geometry.clone())];
                for key in keys.iter().skip(1) {
                    let has_geometry = {
                        let entries = self.client.retained_forwards.entries.lock();
                        entries.get(key).is_some_and(|entry|entry.external_prepared.is_some())
                    };
                    if has_geometry {geometries.push((key.clone(), self.client.retained_forwards.external_geometry(key, self.binding(stream, false))?));}
                }
                let expected_slots = merged_slots(&geometries.iter().map(|(_,g)|g.slots.clone()).collect::<Vec<_>>(), workspaces.len())?;
                if let Some(index) = spec.get("prepared_layout_index").filter(|x| !x.is_null()) {
                    let index = count(index, "prepared layout index")?;
                    let layout = geometry
                        .layouts
                        .get(index)
                        .ok_or_else(|| invalid("layout was not declared before execution"))?;
                    spec.extend(object(layout, "declared layout")?.clone());
                    spec.insert("prepared_layout_index".into(), Value::Null);
                    spec.insert("native_kv_slot_bindings".into(), expected_slots.clone());
                }
                omni_flow_llm_engine::control::validate_external_forward(
                    &serde_json::json!({"spec":spec}).as_object().unwrap(),
                )?;
                let slots = spec
                    .get("native_kv_slot_bindings")
                    .cloned()
                    .unwrap_or(Value::Null);
                validate_slots(&slots, workspaces.len())?;
                if self.kv_enabled && slots.is_null() {
                    return Err(invalid("external KV requires slot bindings"));
                }
                if slots != expected_slots {
                    return Err(invalid("slot binding changed after preparation"));
                }
                spec.entry("capture_hidden_mode".to_string())
                    .or_insert(Value::from("all"));
                let layout = numerical_layout(&spec)?;
                let mut spaces = Workspaces::default();
                // Parse selected compute inputs and the actual output consumer;
                // unused other-rank output never acquires a local claim.
                let output_rank = count(
                    spec.get("output_rank").unwrap_or(&Value::from(0)),
                    "output rank",
                )?;
                if output_rank >= workspaces.len() {
                    return Err(invalid("output rank outside consumer topology"));
                }
                let input = parse_tree(
                    field(&spec, "input_ids_meta")?,
                    self.rank,
                    &self.device,
                    &mut spaces,
                )?;
                let first = first_view(&input)
                    .ok_or_else(|| invalid("input IDs require tensor metadata"))?;
                if serde_json::to_string(
                    &spaces.values[first.workspace].capabilities[first.capability],
                )? != anchor
                {
                    return Err(invalid("input IDs and prepared workspace anchors differ"));
                }
                let output = if output_rank == self.rank as usize {
                    parse_tree(field(&spec, "output_meta")?, 0, &self.device, &mut spaces)?
                } else {
                    TensorTree::Literal(Value::Null)
                };
                if output_rank == self.rank as usize {
                    ensure_writable(&output, &spaces)?;
                }
                let output_shape = if output_rank == self.rank as usize {
                    tensor_shape(&output)
                        .ok_or_else(|| invalid("output requires tensor metadata"))?
                        .to_vec()
                } else {
                    // Shape is fixed geometry, never a capability forwarded to Python.
                    fn shape(value: &Value) -> NativeResult<Vec<usize>> {
                        if let Some(consumers) = value.get("__native_consumers__") {
                            return shape(
                                consumers
                                    .as_array()
                                    .and_then(|xs| xs.first())
                                    .ok_or_else(|| invalid("output consumer shape missing"))?,
                            );
                        }
                        let shape = value
                            .get("native_tmp")
                            .and_then(|x| x.get("spec"))
                            .and_then(|x| x.get("shape"))
                            .or_else(|| value.get("native_composite").and_then(|x| x.get("shape")))
                            .ok_or_else(|| invalid("output shape missing"))?;
                        Ok(serde_json::from_value(shape.clone())?)
                    }
                    shape(field(&spec, "output_meta")?)?
                };
                let mut nodes = vec![("input_ids".into(), input), ("output".into(), output)];
                if !spec.get("model_extras").is_none_or(Value::is_object) {
                    return Err(invalid("model extras must be object"));
                }
                spec.entry("model_extras".to_string())
                    .or_insert(serde_json::json!({}));
                for (wire, name) in [
                    ("slot_ids_meta", "slot_ids"),
                    ("input_embeds_meta", "input_embeds"),
                    ("prefix_slot_ids_meta", "prefix_slot_ids"),
                    ("model_extras", "model_extras"),
                ] {
                    nodes.push((
                        name.into(),
                        parse_tree(
                            spec.get(wire).unwrap_or(&Value::Null),
                            self.rank,
                            &self.device,
                            &mut spaces,
                        )?,
                    ));
                }
                unique_bindings(&spaces)?;
                self.client
                    .retained_forwards
                    .validate_external_claims(&spaces, self.binding(stream, false))?;

                let mut numeric = object(&layout, "layout")?.clone();
                for key in ["rid", "output_rank"] {
                    if let Some(value) = spec.get(key) {
                        numeric.insert(key.into(), value.clone());
                    }
                }
                numeric.entry("rid".to_string()).or_insert(Value::from(""));
                numeric
                    .entry("output_rank".to_string())
                    .or_insert(Value::from(0));
                numeric.insert("output_shape".into(), serde_json::to_value(output_shape)?);
                nodes.push((
                    "geometry".into(),
                    TensorTree::Literal(Value::Object(numeric)),
                ));
                let tree = TensorTree::Object(nodes);
                self.client
                    .retained_forwards
                    .validate_external_views(&tree, &spaces)?;

                Ok(PreparedExternalOperation::Forward(
                    PreparedExternalForward {
                        tree,
                        spaces,
                        anchor,
                        geometry,
                        geometries,
                        slots,
                        layout,
                    },
                ))
            }
        }
    }
}

struct Scatter {
    result: Py<PyAny>,
    targets: Vec<Py<PyAny>>,
}
struct TensorProjection<'a> {
    claims: &'a [PreparedTensorAccess],
    offsets: &'a [usize],
    scatters: Vec<Scatter>,
}
fn torch_dtype(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::Bool => "bool",
        Dtype::U8 => "uint8",
        Dtype::I8 => "int8",
        Dtype::U16 => "uint16",
        Dtype::I16 => "int16",
        Dtype::U32 => "uint32",
        Dtype::I32 => "int32",
        Dtype::U64 => "uint64",
        Dtype::I64 => "int64",
        Dtype::F16 => "float16",
        Dtype::Bf16 => "bfloat16",
        Dtype::F32 => "float32",
        Dtype::F64 => "float64",
        Dtype::Float8E4m3fn => "float8_e4m3fn",
        Dtype::Float8E5m2 => "float8_e5m2",
    }
}
impl TensorProjection<'_> {
    fn tensor(&self, py: Python<'_>, view: &TensorView) -> PyResult<Py<PyAny>> {
        let index = self
            .offsets
            .get(view.workspace)
            .and_then(|start| start.checked_add(view.capability))
            .ok_or_else(|| {
                PyValueError::new_err("prepared tensor occurrence outside original claims")
            })?;
        let claim = self.claims.get(index).ok_or_else(|| {
            PyValueError::new_err("prepared capability occurrence outside original claims")
        })?;
        let importer = py.import("torch._C")?.getattr("_from_dlpack")?;
        materialize_tensor_view(py, &importer, &claim.grant, view.index, &view.spec)
    }
    fn materialize(
        &mut self,
        py: Python<'_>,
        tree: &TensorTree,
        device: &str,
    ) -> PyResult<Py<PyAny>> {
        match tree {
            TensorTree::Literal(value) => Ok(crate::value::project(py, value)?.unbind()),
            TensorTree::Tensor(view) => self.tensor(py, view),
            TensorTree::Object(values) => {
                let dict = PyDict::new(py);
                for (name, value) in values {
                    dict.set_item(name, self.materialize(py, value, device)?)?;
                }
                Ok(dict.into_any().unbind())
            }
            TensorTree::Array(values) => {
                let list = PyList::empty(py);
                for value in values {
                    list.append(self.materialize(py, value, device)?)?;
                }
                Ok(list.into_any().unbind())
            }
            TensorTree::Composite {
                segments,
                spec,
                write_only,
            } => {
                let torch = py.import("torch")?;
                let targets = segments
                    .iter()
                    .map(|view| self.tensor(py, view))
                    .collect::<PyResult<Vec<_>>>()?;
                let dtype = torch.getattr(torch_dtype(spec.dtype))?;
                let result = if *write_only {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("dtype", dtype)?;
                    kwargs.set_item("device", device)?;
                    torch
                        .getattr("empty")?
                        .call((spec.shape.clone(),), Some(&kwargs))?
                        .unbind()
                } else {
                    let raw = if targets.is_empty() {
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("dtype", torch.getattr("uint8")?)?;
                        kwargs.set_item("device", device)?;
                        torch.getattr("empty")?.call((0,), Some(&kwargs))?
                    } else {
                        torch
                            .getattr("cat")?
                            .call1((PyList::new(py, targets.iter().map(|x| x.bind(py)))?,))?
                    };
                    raw.call_method1("view", (dtype,))?
                        .call_method1("reshape", (spec.shape.clone(),))?
                        .unbind()
                };
                if *write_only {
                    self.scatters.push(Scatter {
                        result: result.clone_ref(py),
                        targets,
                    });
                }
                Ok(result)
            }
        }
    }
    fn scatter(&mut self, py: Python<'_>) -> PyResult<()> {
        // Attempt each independent composite. A target failure stops writes
        // to that composite's remaining targets (they have not submitted IO).
        // Every started copy still shares the original stream/checkpoint fence;
        // cleanup never releases a claim before that fence.
        let mut errors = vec![];
        for scatter in &self.scatters {
            let attempt = (|| {
                let bytes = scatter
                    .result
                    .bind(py)
                    .call_method1("reshape", (-1,))?
                    .call_method1("view", (py.import("torch")?.getattr("uint8")?,))?;
                let mut offset = 0usize;
                for target in &scatter.targets {
                    let count = target.bind(py).call_method0("numel")?.extract::<usize>()?;
                    let end = offset.checked_add(count).ok_or_else(|| {
                        PyValueError::new_err("composite scatter offset overflow")
                    })?;
                    let slice = pyo3::types::PySlice::new(
                        py,
                        isize::try_from(offset)
                            .map_err(|_| PyValueError::new_err("scatter offset overflow"))?,
                        isize::try_from(end)
                            .map_err(|_| PyValueError::new_err("scatter end overflow"))?,
                        1,
                    );
                    target
                        .bind(py)
                        .call_method1("copy_", (bytes.get_item(slice)?,))?;
                    offset = end;
                }
                Ok::<_, PyErr>(())
            })();
            if let Err(error) = attempt {
                errors.push(omni_native_runtime::bindings::python::capture_error(error));
            }
        }
        self.scatters.clear();
        if errors.is_empty() {
            Ok(())
        } else {
            Err(pyo3::exceptions::PyBaseExceptionGroup::new_err((
                "composite output scatter failed",
                PyList::new(py, errors.into_iter().map(|e| e.into_value(py)))?.unbind(),
            )))
        }
    }
}

impl NativeExternalWorkerEndpoint {
    pub(crate) fn invoke_native(
        &self,
        py: Python<'_>,
        operation: PreparedExternalOperation,
    ) -> PyResult<NativeEndpointCompletion> {
        if self.pid != std::process::id() {
            return Err(
                omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                    "external endpoint inherited across fork",
                ),
            );
        }
        self.client.inner.owner().map_err(crate::client::error)?;
        if !matches!(
            (self.operation, &operation),
            (Operation::Prepare, PreparedExternalOperation::Prepare(_))
                | (Operation::Forward, PreparedExternalOperation::Forward(_))
        ) {
            return Err(PyValueError::new_err(
                "prepared operation differs from actual native endpoint contract",
            ));
        }
        let stream = self.actual_stream().map_err(crate::client::error)?;
        let binding = self.binding(stream, false);
        match operation {
            PreparedExternalOperation::Prepare(plan) => {
                let registry = self.client.retained_forwards.clone();
                let client = self.client.inner.clone();
                let completions = self.client.completions.clone();
                // reserve/IO run only after the original endpoint receipt has
                // accepted this Future. All parameters were checked above.
                NativeEndpointCompletion::submit_owned(async move {
                    let mut bindings = vec![];
                    if let Some(kv) = plan.kv_wire {
                        bindings.push((kv, binding.ordinal, binding.host, binding.stream, false));
                    }
                    bindings.push((
                        plan.workspace_wire,
                        binding.ordinal,
                        binding.host,
                        binding.stream,
                        false,
                    ));
                    let work = super::reserve_workspaces_owned(
                        &registry,
                        &client,
                        &completions,
                        bindings,
                    )?;
                    let outcomes = omni_native_runtime::task::collect_bounded(
                        work.into_iter().map(super::WorkspacePreparation::run_prepared_owned),
                        std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap(),
                    )
                    .await;
                    let mut preparations=Vec::new();let mut failures=Vec::new();
                    for result in outcomes {match result {
                        Ok(step)=>preparations.push(step),Err(error)=>failures.push(error),
                    }}
                    crate::sequence_cleanup::Failure::combine(
                        "external workspace preparation failed",
                        failures,
                        true,
                    )?;
                    registry.bind_external_geometry(
                        &plan.anchor,
                        plan.forward_keys,
                        plan.geometry,
                        binding,
                        &preparations,
                    )?;
                    Ok(())
                })
            }
            PreparedExternalOperation::Forward(plan) => {
                // Revalidate exact original Entry after the collective/await
                // gap. A read-only validation snapshot is never a claim.
                for (key, original) in &plan.geometries {
                    let current = self.client.retained_forwards.external_geometry(key, binding).map_err(crate::client::error)?;
                    if !Arc::ptr_eq(&current, original) {return Err(PyValueError::new_err("prepared workspace incarnation changed"));}
                }
                // Repeat the entire local preflight immediately before any
                // claim; individual original claims still revalidate under
                // their own locks in case retirement raced this snapshot.
                self.client
                    .retained_forwards
                    .validate_external_claims(&plan.spaces, binding)
                    .map_err(crate::client::error)?;
                self.client
                    .retained_forwards
                    .validate_external_views(&plan.tree, &plan.spaces)
                    .map_err(crate::client::error)?;
                let scope = Py::new(py, NativeEndpointScope::new())?;
                let mut claims = vec![];
                let mut offsets = vec![];
                let mut primary = None;
                let mut cleanup = vec![];
                let mut value = py.None();
                let device = self.device.format_label();
                let compute = (|| {
                    for workspace in &plan.spaces.values {
                        offsets.push(claims.len());
                        let resolved = ResolvedWorkspaceBinding {
                            ordinal: binding.ordinal,
                            host: binding.host,
                            stream: binding.stream,
                            read_only: workspace.read_only,
                        };
                        resolved
                            .validate_owned(workspace)
                            .map_err(crate::client::error)?;
                        for cap in &workspace.capabilities {
                            claims.push(
                                py.without_gil(|| {
                                    self.client
                                        .retained_forwards
                                        .claim_prepared_owned(cap.clone(), resolved)
                                })
                                .map_err(crate::client::error)?,
                            );
                        }
                    }
                    let prepared = format!("[{}]", plan.geometries.iter().map(|(key,_)|key.as_str()).collect::<Vec<_>>().join(","));
                    scope.borrow(py).claim_forward_owned(
                        py,
                        &self.client,
                        "[]",
                        self.rank,
                        binding.ordinal,
                        binding.host,
                        stream,
                        Some(&prepared),
                    )?;
                    // Actual compute thread, AFTER original claims/exclusion,
                    // BEFORE view export. No grant view is cached here.
                    let key = serde_json::to_string(&(&plan.layout, &plan.slots))
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    let cached = {
                        let mut lru = self.numeric_cache.lock();
                        if let Some(pos) = lru.iter().position(|(k, _)| k == &key) {
                            let entry = lru.remove(pos);
                            let cloned = entry.1.clone_ref(py);
                            lru.push(entry);
                            Some(cloned)
                        } else {
                            None
                        }
                    };
                    let tensors = match cached {
                        Some(value) => value,
                        None => {
                            let numeric_slots = if plan.slots.is_null() {
                                Value::Null
                            } else {
                                let slots = plan.slots.as_object().unwrap();
                                serde_json::json!({"page_size":slots["page_size"],"canonical":slots["canonical"],"targets":slots["by_rank"][self.rank.to_string()]})
                            };
                            let numeric = self
                                .initialize
                                .bind(py)
                                .call1((
                                    crate::value::project(py, &plan.layout)?,
                                    crate::value::project(py, &numeric_slots)?,
                                    &device,
                                ))?
                                .unbind();
                            if numeric.bind(py).downcast::<PyTuple>().is_err()
                                || numeric.bind(py).len()? != 2
                            {
                                return Err(PyValueError::new_err("numerical initialization must synchronously return (owned buffers, mapping)"));
                            }
                            let mut evicted = None;
                            {
                                let mut lru = self.numeric_cache.lock();
                                if let Some(pos) = lru.iter().position(|(k, _)| k == &key) {
                                    evicted = Some(lru.remove(pos));
                                } else if lru.len() >= 64 {
                                    evicted = Some(lru.remove(0));
                                }
                                lru.push((key, numeric.clone_ref(py)));
                            }
                            drop(evicted);
                            numeric
                        }
                    };
                    let mut projection = TensorProjection {
                        claims: &claims,
                        offsets: &offsets,
                        scatters: vec![],
                    };
                    // Partial materialization may have exported views. Its
                    // failure still flows through the same recorded fence.
                    let inputs = projection.materialize(py, &plan.tree, &device);
                    if let Ok(inputs) = &inputs {
                        let result = self.numerical.bind(py).call1((
                            inputs.bind(py),
                            tensors.bind(py),
                            scope.bind(py),
                        ));
                        match result {
                            Ok(result) if result.is_none() => value = result.unbind(),
                            Ok(_) => {
                                primary = Some(PyValueError::new_err(
                                    "external numerical callback must synchronously return None",
                                ))
                            }
                            Err(error) => {
                                primary = Some(
                                    omni_native_runtime::bindings::python::capture_error(error),
                                )
                            }
                        };
                    } else if let Err(error) = inputs.as_ref() {
                        primary = Some(omni_native_runtime::bindings::python::capture_error(
                            error.clone_ref(py),
                        ));
                    }
                    if inputs.is_ok() && primary.is_none() {
                        if let Err(error) = projection.scatter(py) {
                            cleanup.push(error);
                        }
                    } else {
                        // Never write an empty write-only buffer after a
                        // failed projection/kernel. Drop the temporary views,
                        // then still record/join every original resource.
                        projection.scatters.clear();
                    }
                    if let Ok(inputs) = inputs {
                        if let Err(error) = clear_containers(inputs.bind(py)) {
                            cleanup.push(error);
                        }
                        drop(inputs);
                    }
                    drop(projection);
                    drop(tensors);
                    Ok::<_, PyErr>(())
                })();
                if let Err(error) = compute {
                    primary = Some(omni_native_runtime::bindings::python::capture_error(error));
                }
                let completion = submit_typed_endpoint_completion(
                    py,
                    claims,
                    &scope.borrow(py),
                    (!binding.host).then_some(stream),
                    value,
                    primary,
                    cleanup,
                );
                completion
            }
        }
    }
}
#[pymethods]
impl NativeExternalWorkerEndpoint {
    #[getter]
    fn _sglang_rpc_node_local(&self) -> bool {
        true
    }
    #[getter]
    fn _sglang_native_completion_version(&self) -> u32 {
        1
    }
    #[getter]
    fn _sglang_rpc_scope(&self, py: Python<'_>) -> Py<PyAny> {
        self.stage_scope_owned(py)
    }
    #[pyo3(signature=(**kwargs))]
    fn __call__(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<NativeEndpointCompletion> {
        if self.pid != std::process::id() {
            return Err(
                omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                    "external endpoint inherited across fork",
                ),
            );
        }
        let prepared = (|| {
            let value = match kwargs {
                Some(kwargs) => crate::value::capture(kwargs.as_any())?,
                None => serde_json::json!({}),
            };
            py.without_gil(|| self.validate_native(&value))
                .map_err(crate::client::error)
        })();
        match prepared {
            Ok(plan) => self.invoke_native(py, plan),
            Err(error) => Ok(NativeEndpointCompletion::rejected_before_submission(
                py, error,
            )),
        }
    }
}
#[pyfunction]
pub(crate) fn bind_external_worker_endpoints(
    py: Python<'_>,
    client: Py<Client>,
    rank: u32,
    device: &str,
    kv_enabled: bool,
    initialize: Py<PyAny>,
    numerical: Py<PyAny>,
    stage_scope: Py<PyAny>,
) -> PyResult<(NativeExternalWorkerEndpoint, NativeExternalWorkerEndpoint)> {
    let original = client.borrow(py);
    original.inner.owner().map_err(crate::client::error)?;
    let device = Device::parse(&device, None).map_err(PyValueError::new_err)?;
    if device.is_accelerator() && original.streams.get().is_none() {
        return Err(PyValueError::new_err(
            "actual accelerator stream reader must be bound before external endpoint startup",
        ));
    }
    if !initialize.bind(py).is_callable() || !numerical.bind(py).is_callable() {
        return Err(PyValueError::new_err(
            "fixed tensor numerical callbacks required",
        ));
    }
    let inspect = py.import("inspect")?;
    for callback in [&initialize, &numerical] {
        for predicate in [
            "iscoroutinefunction",
            "isasyncgenfunction",
            "isgeneratorfunction",
        ] {
            if inspect
                .getattr(predicate)?
                .call1((callback.bind(py),))?
                .extract::<bool>()?
            {
                return Err(PyValueError::new_err(
                    "external numerical binding must be synchronous, not async/generator",
                ));
            }
        }
    }
    let numeric_cache = Arc::new(StateMutex::new(Vec::new()));
    let make = |operation| NativeExternalWorkerEndpoint {
        pid: std::process::id(),
        client: Client {
            retained_forwards: original.retained_forwards.clone(),
            inner: original.inner.clone(),
            completions: original.completions.clone(),
            streams: original.streams.clone(),
        },
        rank,
        device: device.clone(),
        kv_enabled,
        operation,
        initialize: initialize.clone_ref(py),
        numerical: numerical.clone_ref(py),
        stage_scope: stage_scope.clone_ref(py),
        numeric_cache: numeric_cache.clone(),
    };
    Ok((make(Operation::Prepare), make(Operation::Forward)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn cap(operation: u64) -> Value {
        json!({"owner":{"epoch":7,"id":9},"request":3,"operation":operation,"participant":{"rank":4,"component":1}})
    }
    #[test]
    fn composite_workspace_forward_preserves_preparation_anchor_and_validates_every_arena() {
        let first = cap(1);
        assert_eq!(workspace_anchor(&first).unwrap(), workspace_anchor(&json!([first, cap(2)])).unwrap());
        assert!(workspace_anchor(&json!([])).is_err());
        assert!(workspace_anchor(&json!([cap(1), cap(1)])).is_err());
        assert!(workspace_anchor(&json!([cap(1), {"owner": {"epoch": 0, "id": 0}}])).is_err());
    }
    fn leaf(operation: u64, read_only: bool) -> Value {
        json!({"device":"cpu","native_tmp":{"capability":cap(operation),"index":0,"prepared":true,"read_only":read_only,"spec":{"dtype":"f32","shape":[2,2],"strides":[4,2],"offset":0}}})
    }
    fn frame_geometry()->PreparedWorkspaceGeometry {
        PreparedWorkspaceGeometry {layouts:vec![],slots:Value::Null,tensors:StateMutex::new(BTreeMap::new()),native_frame:StateMutex::new(None)}
    }
    #[test]
    fn original_geometry_frame_projection_requires_exact_completed_detach() {
        let geometry=frame_geometry();let frame=ExternalFrameReceipt::new();let weak=Arc::downgrade(&frame);
        geometry.attach_frame_owned(&frame).unwrap();
        assert!(matches!(geometry.ensure_frame_retirement_owned(),Err(DataFlowError::Busy(_))));
        let another=ExternalFrameReceipt::new();
        assert!(geometry.detach_frame_owned(&another).is_err());
        assert!(geometry.attach_frame_owned(&another).is_err());
        geometry.detach_frame_owned(&frame).unwrap();
        geometry.ensure_frame_retirement_owned().unwrap();
        drop(frame);assert!(weak.upgrade().is_none());
    }
    #[test]
    fn unknown_frame_retains_same_original_receipt_after_observer_drop() {
        // Local lifetime contract only; real Registry/MM fences are covered by
        // test_native_resident_service.py, not by this zero-resource receipt.
        let geometry=frame_geometry();let frame=ExternalFrameReceipt::new();
        let receipt=Arc::new(NativeEndpointCompletion::submit_owned(async {Ok(())}).unwrap());
        let weak=Arc::downgrade(&receipt);frame.retain(receipt.clone());
        geometry.attach_frame_owned(&frame).unwrap();frame.mark_unknown();drop(receipt);drop(frame);
        assert!(weak.upgrade().is_some());
        assert!(matches!(geometry.ensure_frame_retirement_owned(),Err(DataFlowError::Quarantined(_))));
    }
    #[test]
    fn prepared_occurrences_keep_strides_and_share_one_exact_claim_slot() {
        let value = json!({"a":leaf(1,false),"b":[leaf(1,false),leaf(2,false)]});
        validate_tree_schema(&value).unwrap();
        let mut spaces = Workspaces::default();
        let tree = parse_tree(&value, 0, &Device::Cpu, &mut spaces).unwrap();
        unique_bindings(&spaces).unwrap();
        assert_eq!(spaces.values.len(), 1);
        assert_eq!(spaces.values[0].capabilities.len(), 2);
        let TensorTree::Object(fields) = tree else {
            panic!("object expected")
        };
        let TensorTree::Tensor(a) = &fields[0].1 else {
            panic!("leaf expected")
        };
        let TensorTree::Array(items) = &fields[1].1 else {
            panic!("array expected")
        };
        let TensorTree::Tensor(b) = &items[0] else {
            panic!("leaf expected")
        };
        assert_eq!((a.workspace, a.capability), (b.workspace, b.capability));
        assert_eq!(a.spec.strides, [4, 2]);
        assert_eq!(a.spec.byte_len().unwrap(), 16);
        assert_eq!(a.spec.span_end().unwrap(), 28);
        // Arena-local participant rank is deliberately not outer consumer 0.
        assert_eq!(spaces.values[0].capabilities[0].participant.rank, 4);
    }
    #[test]
    fn incompatible_repeated_capability_and_read_only_output_reject_before_claim() {
        let mut spaces = Workspaces::default();
        parse_tree(
            &json!([leaf(1, false), leaf(1, true)]),
            0,
            &Device::Cpu,
            &mut spaces,
        )
        .unwrap();
        assert!(unique_bindings(&spaces).is_err());
        let mut spaces = Workspaces::default();
        let tree = parse_tree(&leaf(1, true), 0, &Device::Cpu, &mut spaces).unwrap();
        assert!(ensure_writable(&tree, &spaces).is_err());
    }
    #[test]
    fn malformed_later_consumer_and_unprepared_leaf_are_rejected_by_full_schema() {
        let mut bad = leaf(2, false);
        bad["native_tmp"]["prepared"] = json!(false);
        assert!(
            validate_tree_schema(&json!({"__native_consumers__":[leaf(1,false),bad]})).is_err()
        );
        let mut bad = leaf(2, false);
        bad["native_tmp"]["capability"]["operation"] = json!(0);
        assert!(validate_tree_schema(&json!({"first":leaf(1,false),"later":bad})).is_err());
    }
    fn bytes(operation: u64, count: usize) -> Value {
        let mut value = leaf(operation, false);
        value["native_tmp"]["spec"] = json!({"dtype":"u8","shape":[count]});
        value
    }
    #[test]
    fn composite_order_coverage_and_zero_sized_views_are_checked_without_densifying_leaves() {
        let value = json!({"native_composite":{"segments":[bytes(2,3),bytes(1,5)],"shape":[2],"dtype":"f32","write_only":true}});
        validate_tree_schema(&value).unwrap();
        let mut spaces = Workspaces::default();
        let tree = parse_tree(&value, 0, &Device::Cpu, &mut spaces).unwrap();
        ensure_writable(&tree, &spaces).unwrap();
        assert_eq!(spaces.values[0].capabilities[0].operation, 2);
        assert_eq!(spaces.values[0].capabilities[1].operation, 1);
        let mut short = value.clone();
        short["native_composite"]["segments"][1] = bytes(1, 4);
        assert!(validate_tree_schema(&short).is_err());
        let empty = json!({"native_composite":{"segments":[],"shape":[0,2],"dtype":"f32","write_only":false}});
        assert!(validate_tree_schema(&empty).is_ok());
        let mut overflow = empty;
        overflow["native_composite"]["shape"] = json!([usize::MAX, 2]);
        assert!(validate_tree_schema(&overflow).is_err());
    }
    #[test]
    fn slot_mapping_requires_complete_rank_coverage_and_sorted_unique_canonical_ids() {
        let valid = json!({"page_size":64,"canonical":[1,4],"by_rank":{"0":[1,4],"1":[8,2]}});
        validate_slots(&valid, 2).unwrap();
        assert!(validate_slots(&valid, 1).is_err());
        let mut bad = valid.clone();
        bad["canonical"] = json!([4, 1]);
        assert!(validate_slots(&bad, 2).is_err());
        let mut bad = valid;
        bad["by_rank"]["1"] = json!([8]);
        assert!(validate_slots(&bad, 2).is_err());
    }
}
