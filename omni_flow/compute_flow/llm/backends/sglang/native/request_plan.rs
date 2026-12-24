//! Owned metadata for the existing compute preparation/Registry transaction.
//!
//! Parsing performs no IO and creates no guard, claim, request or cancellation
//! owner. The original Registry/WorkerOwner must retain the prepared bindings
//! until terminal completion; a transient admission notification cannot own it.
//! Compute stream handles deliberately do not occur in this module. The actual
//! compute context binds them before native preparation, never its async TLS.
use omni_flow_data_flow_v2::{
    service::{
        models::ResourceGroupKind,
        protocol::ProducerAttach,
    },
    tmp_param::TensorSpec,
    types::{DataFlowError, Result},
};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) use omni_native_runtime::accelerator::ComputeDevice as Device;

/// Launch topology only. No startup stream is a request's compute stream.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorkerBinding {
    pub rank: u32,
    pub page_size: usize,
    pub kv_pools: Vec<String>,
    pub kv_enabled: bool,
    pub tp_size: u32,
    pub attn_tp_size: u32,
    pub default_cuda_ordinal: u32,
}

pub(crate) struct WorkspacePlan {
    pub device: Device,
    pub read_only: bool,
    pub capabilities: Vec<ProducerAttach>,
}

/// Indices project the original imported capability, not another authority.
#[derive(Clone)]
pub(crate) struct TensorView {
    pub workspace: usize,
    pub capability: usize,
    pub index: usize,
    pub spec: TensorSpec,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CapabilityRef {
    pub workspace: usize,
    pub capability: usize,
}

pub(crate) enum InputTree {
    Literal(Value),
    Object(Vec<(String, Self)>),
    Array(Vec<Self>),
    Tensor(TensorView),
    InlineTensor {
        dtype: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    },
    ShardedTensor {
        shape: Vec<usize>,
        shards: Vec<(usize, usize, TensorView)>,
    },
}

/// Wire label projected by the original writer allocation. Component indices
/// belong to its authority/ticket; pools select the local original components.
/// This is not the complete MM NativeResourceGroup registration schema.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WriterResourceGroup {
    pub group_id: String,
    pub kind: ResourceGroupKind,
}

pub(crate) struct WriterGroup {
    // Original SDK exports are consumed by the original guard constructor.
    // These opaque strings alone never grant a local allocation or IO access.
    pub original_authority: String,
    pub original_ticket: String,
    // Retain the SDK envelope, including pool routing; attach validates its
    // original ProducerAttach projection at the existing native boundary.
    pub capabilities: Vec<Value>,
    pub local_pools: Vec<String>,
    pub resource_group: Option<WriterResourceGroup>,
    pub first: usize,
    pub slots: Vec<u32>,
    pub completion: Option<CompletionTemplates>,
    pub publication_delegate: u32,
    pub publishable: bool,
}

/// Already acquired checkpoint payloads; the original reader capabilities are
/// imported on the same Registry before computation. These are projections,
/// never independent restore owners or publication evidence.
pub(crate) struct CheckpointRestore {
    pub end: usize,
    pub fields: Vec<CheckpointRestoreField>,
}

pub(crate) struct CheckpointRestoreField {
    pub key: omni_flow_data_flow_v2::global_param::checkpoint::manifest::ComponentKey,
    pub bytes: usize,
    pub spec: TensorSpec,
    pub source: CapabilityRef,
    pub segments: Vec<CheckpointRestoreSegment>,
}

pub(crate) struct CheckpointRestoreSegment {
    pub index: usize,
    pub offset: usize,
    pub bytes: usize,
}

pub(crate) struct CompletionTemplates {
    pub first: usize,
    pub original_wire: String,
}

pub(crate) struct OutputGroup {
    pub name: String,
    /// Original declaration order is the publication callback's field order.
    pub names: Vec<String>,
    pub fields: Vec<(String, TensorView)>,
    pub field_writers: BTreeMap<String, u32>,
    pub retained: bool,
    pub map_tensors: bool,
    pub max_rows: usize,
}

/// Paired close describes original workspaces. It owns no separate close scope.
pub(crate) struct CloseProjection {
    pub transient: Vec<CapabilityRef>,
    pub retained_inputs: Vec<CapabilityRef>,
    pub checkpoint_inputs: Vec<CapabilityRef>,
}

pub(crate) struct RequestPlan {
    pub publication_context: Option<omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane>,
    pub publish_final_tail: bool,
    pub publish_terminal_tail: bool,
    pub final_tail_page_id: Option<u64>,
    pub worker_device_ordinal: u32,
    pub metadata: Map<String, Value>,
    pub slots: Vec<u32>,
    pub session_hold: bool,
    pub peer_session_hold: bool,
    pub cursor_rewind: bool,
    pub prefix_len: usize,
    pub prefill_len: usize,
    pub input_range: std::ops::Range<usize>,
    pub activation_capabilities: Vec<Vec<Value>>,
    pub writers: Vec<WriterGroup>,
    pub inputs: Option<InputTree>,
    pub outputs: Vec<OutputGroup>,
    pub restore: Option<CheckpointRestore>,
    pub history: crate::retained_forward::request_binding::history::HistoryPlan,
    pub workspaces: Vec<WorkspacePlan>,
    pub close: CloseProjection,
}

fn device(value: &Value, binding: &WorkerBinding) -> Result<Device> {
    let text = value
        .as_str()
        .ok_or_else(|| invalid("native compute views require a device string"))?;
    Device::parse(text, Some(binding.default_cuda_ordinal)).map_err(|err| invalid(&err))
}

#[derive(Default)]
pub(crate) struct Workspaces {
    pub(crate) values: Vec<WorkspacePlan>,
    // Lookup only: output order follows first occurrence, never map iteration.
    keys: BTreeMap<(Device, bool), usize>,
    capabilities: Vec<BTreeMap<String, usize>>,
}

impl Workspaces {
    fn add(
        &mut self,
        device: Device,
        read_only: bool,
        cap: ProducerAttach,
    ) -> Result<(usize, usize)> {
        let key = serde_json::to_string(&cap)?;
        let workspace = match self.keys.get(&(device.clone(), read_only)) {
            Some(index) => *index,
            None => {
                let index = self.values.len();
                self.keys.insert((device.clone(), read_only), index);
                self.values.push(WorkspacePlan {
                    device,
                    read_only,
                    capabilities: Vec::new(),
                });
                self.capabilities.push(BTreeMap::new());
                index
            }
        };
        let capability = match self.capabilities[workspace].get(&key) {
            Some(index) => *index,
            None => {
                let index = self.values[workspace].capabilities.len();
                self.values[workspace].capabilities.push(cap);
                self.capabilities[workspace].insert(key, index);
                index
            }
        };
        Ok((workspace, capability))
    }

    pub(crate) fn tensor(
        &mut self,
        value: &Map<String, Value>,
        device: Device,
        read_only: bool,
    ) -> Result<TensorView> {
        let cap: ProducerAttach = serde_json::from_value(required(value, "capability")?.clone())?;
        let index = number(required(value, "index")?, "tensor index")?;
        let spec: TensorSpec = serde_json::from_value(required(value, "spec")?.clone())?;
        spec.byte_len()?;
        spec.span_end()?;
        let (workspace, capability) = self.add(device, read_only, cap)?;
        Ok(TensorView {
            workspace,
            capability,
            index,
            spec,
        })
    }
}

fn input(value: &Value, binding: &WorkerBinding, spaces: &mut Workspaces) -> Result<InputTree> {
    match value {
        Value::Object(values) => {
            if let Some(inline) = values.get("__native_inline_tensor__") {
                let inline = object(inline, "native inline tensor descriptor")?;
                let dtype = required(inline, "dtype")?
                    .as_str()
                    .ok_or_else(|| invalid("native inline tensor dtype must be a string"))?
                    .to_string();
                let shape: Vec<usize> = serde_json::from_value(required(inline, "shape")?.clone())?;
                let b64 = required(inline, "b64")?
                    .as_str()
                    .ok_or_else(|| invalid("native inline tensor b64 must be a string"))?;
                let bytes = base64::decode(b64)
                    .map_err(|err| invalid(format!("native inline tensor base64 decode failed: {err}")))?;
                let elem_bytes = match dtype.as_str() {
                    "bool" | "u8" | "i8" => 1usize,
                    "i16" | "f16" | "bf16" => 2usize,
                    "i32" | "f32" => 4usize,
                    "i64" | "f64" => 8usize,
                    other => return Err(invalid(format!("unsupported inline tensor dtype {other:?}"))),
                };
                let expected = shape.iter().try_fold(elem_bytes, |acc, &dim| acc.checked_mul(dim))
                    .ok_or_else(|| invalid("native inline tensor shape overflow"))?;
                if bytes.len() != expected {
                    return Err(invalid("native inline tensor byte length differs from declared shape"));
                }
                return Ok(InputTree::InlineTensor { dtype, shape, bytes });
            }
            if let Some(sharded) = values.get("native_sharded_tmp") {
                let sharded = object(sharded, "native sharded tmp descriptor")?;
                let shape: Vec<usize> = serde_json::from_value(required(sharded, "shape")?.clone())?;
                let raw_shards = required(sharded, "shards")?
                    .as_array()
                    .ok_or_else(|| invalid("native sharded tmp shards must be an array"))?;
                let mut shards = Vec::with_capacity(raw_shards.len());
                let mut expected_start = 0usize;
                for entry in raw_shards {
                    let entry = object(entry, "native sharded tmp shard")?;
                    let row_start = number(required(entry, "row_start")?, "shard row_start")?;
                    let row_end = number(required(entry, "row_end")?, "shard row_end")?;
                    if row_start != expected_start || row_end <= row_start {
                        return Err(invalid("native sharded tmp shards must be contiguous and non-empty"));
                    }
                    let selected = match entry.get("__native_consumers__") {
                        Some(value) => value
                            .as_array()
                            .and_then(|items| items.get(binding.rank as usize))
                            .ok_or_else(|| invalid("native sharded consumer index outside collective topology"))?,
                        None => required(entry, "tensor")?,
                    };
                    let selected = object(selected, "native sharded tensor descriptor")?;
                    let descriptor = object(required(selected, "native_tmp")?, "native sharded tmp tensor")?;
                    let read_only = boolean(
                        Some(required(descriptor, "read_only")?),
                        false,
                        "sharded input read_only",
                    )?;
                    let view = spaces.tensor(
                        descriptor,
                        device(required(selected, "device")?, binding)?,
                        read_only,
                    )?;
                    let valid_rows = row_end - row_start;
                    let physical_rows = view.spec.shape.first().copied().unwrap_or(0);
                    if physical_rows < valid_rows {
                        return Err(invalid("native sharded tmp shard has fewer rows than declared range"));
                    }
                    if let Some(raw_padded) = entry.get("padded_rows") {
                        let padded_rows = number(raw_padded, "shard padded_rows")?;
                        if padded_rows < valid_rows || physical_rows != padded_rows {
                            return Err(invalid("native sharded tmp shard padded_rows differs from tensor shape"));
                        }
                    } else if physical_rows != valid_rows {
                        return Err(invalid("native sharded tmp shard row count differs from declared range"));
                    }
                    shards.push((row_start, row_end, view));
                    expected_start = row_end;
                }
                if shape.first().copied().unwrap_or(0) != expected_start {
                    return Err(invalid("native sharded tmp shards do not cover declared shape rows"));
                }
                return Ok(InputTree::ShardedTensor { shape, shards });
            }
            if values.contains_key("native_tmp") || values.contains_key("__native_consumers__") {
                let selected = match values.get("__native_consumers__") {
                    Some(value) => value
                        .as_array()
                        .and_then(|items| items.get(binding.rank as usize))
                        .ok_or_else(|| {
                            invalid("native consumer index outside collective topology")
                        })?,
                    None => value,
                };
                let selected = object(selected, "native input descriptor")?;
                let descriptor = object(required(selected, "native_tmp")?, "native input tensor")?;
                let read_only = boolean(
                    Some(required(descriptor, "read_only")?),
                    false,
                    "input read_only",
                )?;
                return Ok(InputTree::Tensor(spaces.tensor(
                    descriptor,
                    device(required(selected, "device")?, binding)?,
                    read_only,
                )?));
            }
            Ok(InputTree::Object(
                values
                    .iter()
                    .map(|(key, value)| Ok((key.clone(), input(value, binding, spaces)?)))
                    .collect::<Result<_>>()?,
            ))
        }
        Value::Array(values) => Ok(InputTree::Array(
            values
                .iter()
                .map(|value| input(value, binding, spaces))
                .collect::<Result<_>>()?,
        )),
        value => Ok(InputTree::Literal(value.clone())),
    }
}

struct WriterDescriptor<'a> {
    value: &'a Map<String, Value>,
    pools: Vec<String>,
    group: Option<WriterResourceGroup>,
}

fn writer_descriptors<'a>(
    info: &'a Map<String, Value>,
    binding: &WorkerBinding,
    held: bool,
) -> Result<Vec<WriterDescriptor<'a>>> {
    if !binding.kv_enabled {
        return Ok(Vec::new());
    }
    if binding.kv_pools.is_empty()
        || binding.kv_pools.iter().collect::<BTreeSet<_>>().len() != binding.kv_pools.len()
    {
        return Err(invalid("worker KV pool domain must be nonempty and unique"));
    }
    let descriptor = info.get("native_forward_handoff");
    if descriptor
        .and_then(|v| v.get("version"))
        .and_then(Value::as_u64)
        == Some(2)
    {
        let groups = descriptor
            .and_then(|v| v.get("groups"))
            .and_then(Value::as_array)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid("grouped forward requires native writer groups"))?;
        let mut result = Vec::new();
        let mut seen = BTreeSet::new();
        let mut token_groups = BTreeSet::new();
        for group in groups {
            let group = object(group, "writer group")?;
            let pools = strings(required(group, "pools")?, "writer pools")?
                .into_iter()
                .filter(|pool| binding.kv_pools.contains(pool))
                .collect::<Vec<_>>();
            if pools.is_empty() {
                continue;
            }
            let schema: WriterResourceGroup =
                serde_json::from_value(required(group, "resource_group")?.clone())?;
            if !matches!(
                schema.kind,
                ResourceGroupKind::TokenPages
                    | ResourceGroupKind::StateSlots
                    | ResourceGroupKind::WindowPages
            ) {
                return Err(invalid(
                    "engine tables for this resource kind are not connected",
                ));
            }
            let unique = pools.iter().collect::<BTreeSet<_>>();
            if unique.len() != pools.len()
                || (pools.iter().any(|pool| seen.contains(pool))
                    && !(held && schema.kind == ResourceGroupKind::TokenPages))
            {
                return Err(invalid("native writer groups overlap worker pools"));
            }
            seen.extend(pools.iter().cloned());
            if schema.kind == ResourceGroupKind::TokenPages {
                token_groups.insert(schema.group_id.clone());
            }
            result.push(WriterDescriptor {
                value: object(required(group, "handoff")?, "writer handoff")?,
                pools,
                group: Some(schema),
            });
        }
        if seen != binding.kv_pools.iter().cloned().collect() {
            return Err(invalid("native writer groups do not cover worker pools"));
        }
        if token_groups.len() != 1 {
            return Err(invalid(
                "page-forward requires exactly one local token-page writer",
            ));
        }
        return Ok(result);
    }
    let values = if held {
        required(info, "native_forward_handoffs")?
            .as_array()
            .ok_or_else(|| invalid("held handoffs must be an array"))?
            .iter()
            .collect::<Vec<_>>()
    } else {
        descriptor.into_iter().collect()
    };
    if values.is_empty() {
        return Err(invalid(
            "external KV request lacks a prepared producer handoff",
        ));
    }
    values
        .into_iter()
        .map(|value| {
            Ok(WriterDescriptor {
                value: object(value, "writer handoff")?,
                pools: binding.kv_pools.clone(),
                group: None,
            })
        })
        .collect()
}

impl RequestPlan {
    /// A local projection only. Current Ready/incarnation, scope and quota are
    /// still checked by the original native preparation at its actual await.
    #[cfg(test)]
    pub(crate) fn parse(info: &Map<String, Value>, binding: &WorkerBinding) -> Result<Self> {
        Self::parse_owned(info.clone(), binding)
    }

    pub(crate) fn parse_owned(info: Map<String, Value>, binding: &WorkerBinding) -> Result<Self> {
        if binding.page_size == 0 {
            return Err(invalid("worker page size must be positive"));
        }
        Self::parse_normalized(normalized_owned(info)?, binding)
    }

    fn parse_normalized(mut info: Map<String, Value>, binding: &WorkerBinding) -> Result<Self> {
        let publication_context = parse_publication_context(&info, binding.rank)?;
        let publish_final_tail = boolean(info.get("native_publish_final_tail"), false, "native_publish_final_tail")?;
        let publish_terminal_tail = publish_final_tail
            || boolean(
                info.get("native_publish_terminal_tail"),
                false,
                "native_publish_terminal_tail",
            )?;
        let final_tail_page_id = info
            .get("native_final_tail_page_id")
            .and_then(|v| v.as_u64());
        let history = crate::retained_forward::request_binding::history::HistoryPlan::parse(
            &info,
            binding.rank,
        )?;
        let session_hold = boolean(info.get("session_hold"), false, "session_hold")?;
        let peer_session_hold = boolean(info.get("peer_session_hold"), false, "peer_session_hold")?;
        let cursor_rewind = boolean(info.get("native_cursor_rewind"), false, "native_cursor_rewind")?;
        let prefix_len = info
            .get("prefix_len")
            .map(|v| number(v, "prefix_len"))
            .transpose()?
            .unwrap_or(0);
        if binding.kv_enabled && !info.contains_key("prefix_len") {
            return Err(invalid("KV request lacks prefix_len"));
        }
        let prefill_len = number(required(&info, "prefill_len")?, "prefill_len")?;
        let input_start = info
            .get("input_start_len")
            .map(|v| number(v, "input_start_len"))
            .transpose()?
            .unwrap_or(0);
        let input_end = info
            .get("input_end_len")
            .map(|v| number(v, "input_end_len"))
            .transpose()?
            .unwrap_or(prefill_len);
        if input_start > input_end || input_end > prefill_len {
            return Err(invalid("input range must be within the logical input"));
        }
        let descriptors = writer_descriptors(&info, binding, session_hold)?;
        let token_pools = descriptors
            .iter()
            .find(|item| {
                item.group
                    .as_ref()
                    .is_some_and(|g| g.kind == ResourceGroupKind::TokenPages)
            })
            .map(|item| &item.pools)
            .unwrap_or(&binding.kv_pools);
        let selected_slots =
            if !binding.kv_enabled {
                Vec::new()
            } else if let Some(value) = info.get("slots_by_pool").filter(|value| !value.is_null()) {
                let values = object(value, "slots_by_pool")?;
                let mut selected = None;
                for pool in token_pools {
                    let current = slots(required(values, pool)?)?;
                    if selected
                        .as_ref()
                        .is_some_and(|previous| previous != &current)
                    {
                        return Err(invalid(
                            "local KV components have different slot assignments",
                        ));
                    }
                    selected = Some(current);
                }
                selected.ok_or_else(|| invalid("missing native KV slots for local pool"))?
            } else if let Some(value) = info.get("slots_by_rank").filter(|value| !value.is_null()) {
                slots(required(
                    object(value, "slots_by_rank")?,
                    &binding.rank.to_string(),
                )?)?
            } else {
                info.get("slots")
                    .map(slots)
                    .transpose()?
                    .unwrap_or_default()
            };
        let sequence_has_history = boolean(
            info.get("sequence_has_history"),
            false,
            "sequence_has_history",
        )?;
        let mut writers = Vec::with_capacity(descriptors.len());
        let mut stops = BTreeMap::new();
        for item in descriptors {
            let value = item.value;
            let publishable = item
                .group
                .as_ref()
                .is_none_or(|g| g.kind == ResourceGroupKind::TokenPages);
            let completion = if publishable {
                Some(CompletionTemplates {
                    first: number(required(value, "first")?, "handoff first")?,
                    original_wire: original_wire(
                        required(value, "completion_templates")?,
                        "completion templates",
                    )?,
                })
            } else {
                None
            };
            let first = if session_hold {
                number(required(value, "first")?, "handoff first")?
            } else {
                prefix_len / binding.page_size
            };
            let span = if session_hold {
                slots(required(value, "slots")?)?
            } else {
                selected_slots.get(first..).unwrap_or(&[]).to_vec()
            };
            if session_hold && publishable {
                if span.is_empty() || stops.get(&item.pools).is_some_and(|stop| *stop != first) {
                    return Err(invalid(
                        "held writer spans must cover contiguous original slots",
                    ));
                }
                stops.insert(
                    item.pools.clone(),
                    first
                        .checked_add(span.len())
                        .ok_or_else(|| invalid("writer span overflow"))?,
                );
            }
            let original_ticket = original_wire(required(value, "ticket")?, "producer ticket")?;
            let publication_delegate = if sequence_has_history {
                let ticket: Value = serde_json::from_str(&original_ticket)?;
                ticket
                    .get("publication_delegate")
                    .and_then(Value::as_u64)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| invalid("history producer lacks its publication delegate"))?
            } else {
                binding.rank
            };
            writers.push(WriterGroup {
                original_authority: original_wire(
                    required(value, "authority")?,
                    "producer authority",
                )?,
                original_ticket,
                capabilities: capabilities(required(value, "capabilities")?)?,
                local_pools: item.pools,
                resource_group: item.group,
                first,
                slots: span,
                completion,
                publication_delegate,
                publishable,
            });
        }
        let mut activation_capabilities = Vec::new();
        if let Some(value) = info.get("native_activation_fences") {
            for value in value
                .as_array()
                .ok_or_else(|| invalid("activation fences must be an array"))?
            {
                let value = object(value, "activation fence")?;
                if value.len() != 1 || !required(value, "capabilities")?.is_string() {
                    return Err(invalid(
                        "activation fences require native capability descriptors",
                    ));
                }
                activation_capabilities.push(capabilities(required(value, "capabilities")?)?);
            }
        }
        let mut spaces = Workspaces::default();
        let native_inputs = info.get("native_input_views").filter(|v| !v.is_null());
        if native_inputs.is_none() && info.contains_key("request_cache_input_tensors") {
            return Err(invalid(
                "request-cache inputs require native_input_views preparation",
            ));
        }
        if !info.contains_key("native_output_stream") && info.contains_key("output_tensors") {
            return Err(invalid(
                "request-cache outputs require native_output_stream preparation",
            ));
        }
        let inputs = native_inputs
            .map(|value| input(value, binding, &mut spaces))
            .transpose()?;
        let input_count = spaces.values.len();
        // Input and output were distinct original preparation bindings. Do not
        // silently merge their admission/exclusion even if device flags match.
        spaces.keys.clear();
        let mut outputs = Vec::new();
        let retained = info
            .get("native_output_retained_groups")
            .map(|v| strings(v, "retained output groups"))
            .transpose()?
            .unwrap_or_default();
        let mut output_uses: BTreeMap<String, (bool, bool)> = BTreeMap::new();
        let mut transient_caps = Vec::new();
        for (name, key, map_tensors) in [
            ("primary", "native_output_stream", false),
            ("auxiliary", "native_auxiliary_output_stream", false),
            ("state_checkpoint", "native_state_output_stream", false),
        ] {
            let Some(value) = info.get(key).filter(|v| !v.is_null()) else {
                continue;
            };
            let descriptor = json_value(value)?;
            let descriptor = object(&descriptor, "output stream")?;
            if required(descriptor, "format")?.as_str() != Some("prepared_stream_v1") {
                return Err(invalid(
                    "output stream requires a prepared request allocation",
                ));
            }
            if name == "primary" && binding.attn_tp_size != binding.tp_size {
                return Err(invalid(
                    "shared canonical output requires the output publisher TP group",
                ));
            }
            let names = strings(required(descriptor, "names")?, "output names")?;
            if names.iter().collect::<BTreeSet<_>>().len() != names.len() {
                return Err(invalid("output writer declaration repeats fields"));
            }
            let allocations = required(descriptor, "allocations_by_rank")?
                .as_array()
                .ok_or_else(|| invalid("output allocations must be an array"))?;
            let mut field_writers = BTreeMap::new();
            for (rank, fields) in allocations.iter().enumerate() {
                for field in object(fields, "output rank fields")?.keys() {
                    if !names.contains(field) {
                        return Err(invalid("output grant contains undeclared fields"));
                    }
                    field_writers.entry(field.clone()).or_insert(
                        u32::try_from(rank).map_err(|_| invalid("output rank overflow"))?,
                    );
                }
            }
            if field_writers.len() != names.len() {
                return Err(invalid("output field has no authorized producer"));
            }
            let fields = object(
                allocations
                    .get(binding.rank as usize)
                    .ok_or_else(|| invalid("output rank outside collective topology"))?,
                "output rank fields",
            )?;
            let mut views = Vec::new();
            let is_retained = retained.iter().any(|group| group == name);
            for (field, value) in fields {
                let view = spaces.tensor(object(value, "output field")?, Device::Cpu, false)?;
                let cap_key = serde_json::to_string(
                    &spaces.values[view.workspace].capabilities[view.capability],
                )?;
                // Keep the original primary/auxiliary versus checkpoint
                // allocation exclusion. Unmapping primary outputs changes
                // their copy mechanism, not the admitted aliasing contract.
                let primary_domain = name != "state_checkpoint";
                if let Some(previous) = output_uses.insert(cap_key, (is_retained, primary_domain)) {
                    if previous.0 != is_retained {
                        return Err(invalid(
                            "retained and activation output groups share an allocation",
                        ));
                    }
                    if previous.1 != primary_domain {
                        return Err(invalid(
                            "primary/auxiliary and checkpoint outputs require distinct allocations",
                        ));
                    }
                }
                if !is_retained {
                    transient_caps.push(CapabilityRef {
                        workspace: view.workspace,
                        capability: view.capability,
                    });
                }
                views.push((field.clone(), view));
            }
            outputs.push(OutputGroup {
                name: name.into(),
                names,
                fields: views,
                field_writers,
                retained: is_retained,
                map_tensors,
                max_rows: number(required(descriptor, "max_rows")?, "output max_rows")?,
            });
        }
        // Restore formerly used a separate reserve/import/claim transaction.
        // Preserve that exclusion instead of silently merging it with an input
        // or output borrow. It now joins the same original preparation receipt.
        spaces.keys.clear();
        let restore = info
            .get("native_state_restore")
            .filter(|v| !v.is_null())
            .map(|value| checkpoint_restore(value, binding, &mut spaces))
            .transpose()?;
        if let Some(restore) = &restore {
            transient_caps.extend(restore.fields.iter().map(|field| field.source));
        }
        // Original output admission is a batch, but close is capability-wide:
        // retained/transient capabilities can share the same batch.
        let mut transient = Vec::new();
        for cap in transient_caps {
            if !transient.contains(&cap) {
                transient.push(cap);
            }
        }
        let input_retained = boolean(
            info.get("native_input_retained"),
            false,
            "native_input_retained",
        )?;
        // The original Registry reserves all batches before starting IO and
        // rejects a second reservation of an active capability. Keep that
        // exclusion, including input/output aliases and distinct device or
        // read-only bindings; never merge them or schedule two closes.
        let mut reserved = BTreeSet::new();
        for workspace in &spaces.values {
            for cap in &workspace.capabilities {
                if !reserved.insert(serde_json::to_string(cap)?) {
                    return Err(invalid(
                        "capability appears in incompatible preparation bindings",
                    ));
                }
            }
        }
        let input_caps = (0..input_count)
            .flat_map(|workspace| {
                (0..spaces.values[workspace].capabilities.len()).map(move |capability| {
                    CapabilityRef {
                        workspace,
                        capability,
                    }
                })
            })
            .collect::<Vec<_>>();
        let checkpoint_inputs = if input_retained {
            input_caps
                .iter()
                .copied()
                .filter(|cap| spaces.values[cap.workspace].device.is_accelerator())
                .collect()
        } else {
            Vec::new()
        };
        let retained_inputs = if input_retained {
            input_caps
        } else {
            transient.extend(input_caps);
            Vec::new()
        };
        // Keep business metadata, but remove resource authorities once projected.
        for key in [
            "slots_by_pool",
            "slots_by_rank",
            "slots",
            "native_input_views",
            "native_activation_fences",
            "native_publication_context",
            "native_publish_final_tail",
            "native_publish_terminal_tail",
            "native_final_tail_page_id",
            "native_forward_handoff",
            "native_forward_handoffs",
            "native_output_stream",
            "native_auxiliary_output_stream",
            "native_state_output_stream",
            "native_state_restore",
            "history_read",
            "history_read_by_rank",
        ] {
            info.remove(key);
        }
        Ok(Self {
            publication_context,
            publish_final_tail,
            publish_terminal_tail,
            final_tail_page_id,
            worker_device_ordinal: binding.default_cuda_ordinal,
            metadata: info,
            slots: selected_slots,
            session_hold,
            peer_session_hold,
            cursor_rewind,
            prefix_len,
            prefill_len,
            input_range: input_start..input_end,
            activation_capabilities,
            writers,
            inputs,
            outputs,
            restore,
            history,
            workspaces: spaces.values,
            close: CloseProjection {
                transient,
                retained_inputs,
                checkpoint_inputs,
            },
        })
    }
}

fn checkpoint_restore(
    value: &Value,
    binding: &WorkerBinding,
    spaces: &mut Workspaces,
) -> Result<CheckpointRestore> {
    use omni_flow_data_flow_v2::global_param::checkpoint::manifest::ComponentKey;
    let value = object(value, "checkpoint restore")?;
    if required(value, "kind")?.as_str() != Some("checkpoint_restore") {
        return Err(invalid("invalid checkpoint restore kind"));
    }
    let end = number(required(value, "end")?, "checkpoint restore end")?;
    let mut fields = Vec::new();
    let mut seen = BTreeSet::new();
    for field in required(value, "fields")?
        .as_array()
        .ok_or_else(|| invalid("checkpoint restore fields must be an array"))?
    {
        let field = object(field, "checkpoint restore field")?;
        let key: ComponentKey = serde_json::from_value(required(field, "key")?.clone())?;
        if key.field.is_empty() || !seen.insert(key.clone()) {
            return Err(invalid("duplicate or empty checkpoint restore field"));
        }
        let bytes = number(required(field, "bytes")?, "checkpoint field bytes")?;
        let spec: TensorSpec = serde_json::from_value(required(field, "spec")?.clone())?;
        if bytes == 0 || spec.byte_len()? != bytes {
            return Err(invalid(
                "checkpoint payload geometry differs from tensor spec",
            ));
        }
        spec.span_end()?;
        let singleton;
        let parts = match field.get("segments") {
            Some(value) => value
                .as_array()
                .ok_or_else(|| invalid("checkpoint segments must be an array"))?,
            None => {
                singleton = vec![serde_json::json!({"index": required(field, "index")?,
                    "offset": required(field, "offset")?, "bytes": bytes})];
                &singleton
            }
        };
        let mut covered = 0usize;
        let mut segments = Vec::new();
        for part in parts {
            let part = object(part, "checkpoint source segment")?;
            let index = number(required(part, "index")?, "checkpoint source index")?;
            let offset = number(required(part, "offset")?, "checkpoint source offset")?;
            let size = number(required(part, "bytes")?, "checkpoint source bytes")?;
            if size == 0 || offset.checked_add(size).is_none() {
                return Err(invalid("invalid checkpoint source segment span"));
            }
            covered = covered
                .checked_add(size)
                .ok_or_else(|| invalid("checkpoint segment coverage overflow"))?;
            segments.push(CheckpointRestoreSegment {
                index,
                offset,
                bytes: size,
            });
        }
        if covered != bytes {
            return Err(invalid("checkpoint segments do not cover complete payload"));
        }
        let capability: ProducerAttach =
            serde_json::from_value(required(field, "capability")?.clone())?;
        if key.rank == binding.rank {
            let (workspace, capability) = spaces.add(Device::Cpu, true, capability)?;
            fields.push(CheckpointRestoreField {
                key,
                bytes,
                spec,
                source: CapabilityRef {
                    workspace,
                    capability,
                },
                segments,
            });
        }
    }
    Ok(CheckpointRestore { end, fields })
}

fn invalid(message: impl Into<String>) -> DataFlowError {
    DataFlowError::Invalid(message.into())
}

fn object<'a>(value: &'a Value, context: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| invalid(format!("{context} must be an object")))
}

fn required<'a>(value: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    value
        .get(key)
        .ok_or_else(|| invalid(format!("request metadata field absent: {key}")))
}

fn number(value: &Value, context: &str) -> Result<usize> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            invalid(format!(
                "{context} must be a nonnegative host-sized integer"
            ))
        })
}

fn boolean(value: Option<&Value>, default: bool, context: &str) -> Result<bool> {
    value.map_or(Ok(default), |v| {
        v.as_bool()
            .ok_or_else(|| invalid(format!("{context} must be a boolean")))
    })
}

fn strings(value: &Value, context: &str) -> Result<Vec<String>> {
    value
        .as_array()
        .ok_or_else(|| invalid(format!("{context} must be an array")))?
        .iter()
        .map(|v| {
            v.as_str()
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| invalid(format!("{context} requires nonempty strings")))
        })
        .collect()
}

fn slots(value: &Value) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or_else(|| invalid("slots must be an array"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| invalid("slot must be uint32"))
        })
        .collect()
}

fn json_value(value: &Value) -> Result<Value> {
    match value.as_str() {
        Some(value) => serde_json::from_str(value).map_err(DataFlowError::from),
        None => Ok(value.clone()),
    }
}

fn capabilities(value: &Value) -> Result<Vec<Value>> {
    let values: Vec<Value> = serde_json::from_value(json_value(value)?)?;
    // The original SDK carries pool routing alongside ProducerAttach fields.
    // Reuse its established projection and validation without losing the
    // envelope needed by the original worker/activation owner.
    crate::forward::select_owned(values.clone(), None)?;
    Ok(values)
}

fn original_wire(value: &Value, context: &str) -> Result<String> {
    let wire = value
        .as_str()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| invalid(format!("{context} must be a nonempty SDK export")))?;
    omni_flow_data_flow_v2::sdk::json_validation::validate_value_json_str(wire)?;
    Ok(wire.to_owned())
}

/// Normalize the named protocol once, rejecting mixed authorities as before.
fn normalized_owned(mut result: Map<String, Value>) -> Result<Map<String, Value>> {
    let Some(resources) = result.remove("resources") else {
        return Ok(result);
    };
    let Value::Object(resources) = resources else {
        return Err(invalid("resources must be an object"));
    };
    if resources.is_empty() {
        return Err(invalid("native resources must be nonempty"));
    }
    let mut kinds = BTreeSet::new();
    for (name, descriptor) in resources {
        if name.is_empty() {
            return Err(invalid("empty resource name"));
        }
        let Value::Object(descriptor) = descriptor else {
            return Err(invalid("resource descriptor must be an object"));
        };
        let kind = required(&descriptor, "kind")?
            .as_str()
            .ok_or_else(|| invalid("resource kind must be a string"))?;
        // Store canonical static kind names so descriptors can be consumed
        // without retaining a borrow or allocating another identity string.
        let (kind, allowed): (&str, &[&str]) = match kind {
            "history" => ("history", &["history_read", "history_read_by_rank", "history_write"]),
            "kv" => ("kv", &[
                "allocation_layout",
                "slots",
                "slots_by_rank",
                "slots_by_pool",
                "slot_token_offset",
                "page_ids",
                "kv_content_lookahead",
                "native_forward_handoff",
                "native_forward_handoffs",
            ]),
            _ => return Err(invalid("unsupported resource kind")),
        };
        if !kinds.insert(kind) {
            return Err(invalid("duplicate resource kind"));
        }
        for (key, value) in descriptor {
            if key == "kind" {
                continue;
            }
            if !allowed.contains(&key.as_str()) || result.contains_key(&key) {
                return Err(invalid("unknown or duplicated resource authority field"));
            }
            result.insert(key, value);
        }
    }
    Ok(result)
}

#[cfg(test)]
#[path="request_plan_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "request_plan_owned_tests.rs"]
mod owned_tests;

#[cfg(test)]
#[path = "request_plan_wire_tests.rs"]
mod wire_tests;

// Per-request declaration, never worker startup topology. The original owner
// must travel with the context: a worker RPC client's owner is different.
fn parse_publication_context(info: &Map<String, Value>, rank: u32)
    -> Result<Option<omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane>> {
    use omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane;
    let Some(value) = info.get("native_publication_context") else { return Ok(None); };
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Lane { rank: u32, lane: u32 }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Context {
        owner: omni_flow_data_flow_v2::global_param::transfers::OwnerToken,
        request: u64, context: u64, lanes: Vec<Lane>,
    }
    let declaration: Context = serde_json::from_value(value.clone())?;
    let mut ranks = BTreeSet::new();
    let mut lanes = BTreeSet::new();
    let mut selected = None;
    for entry in declaration.lanes {
        if !ranks.insert(entry.rank) || !lanes.insert(entry.lane) {
            return Err(invalid("publication context has duplicate rank or lane"));
        }
        if entry.rank == rank { selected = Some(entry.lane); }
    }
    let lane = selected.ok_or_else(|| invalid("publication context lacks worker rank"))?;
    Ok(Some(PublicationContextLane { owner: declaration.owner,
        request: declaration.request, context: declaration.context, lane }))
}

#[cfg(test)]
mod publication_context_tests {
    use super::*;
    fn declaration() -> Map<String, Value> {
        serde_json::json!({"native_publication_context":{
            "owner":{"epoch":7,"id":9},"request":41,"context":42,
            "lanes":[{"rank":0,"lane":3},{"rank":1,"lane":8}]}}).as_object().unwrap().clone()
    }
    #[test]
    fn context_keeps_original_owner_and_selects_exact_rank() {
        let info=declaration();
        let selected=parse_publication_context(&info,1).unwrap().unwrap();
        assert_eq!((selected.owner.epoch,selected.owner.id,selected.request,selected.context,selected.lane),(7,9,41,42,8));
        assert!(parse_publication_context(&Map::new(),1).unwrap().is_none());
        assert!(parse_publication_context(&info,2).is_err());
    }
    #[test]
    fn context_rejects_duplicate_rank_lane_missing_owner_and_overflow() {
        for field in ["rank","lane"] {
            let mut info=declaration();
            info["native_publication_context"]["lanes"][1][field]=info["native_publication_context"]["lanes"][0][field].clone();
            assert!(parse_publication_context(&info,0).is_err());
        }
        let mut info=declaration();
        info["native_publication_context"].as_object_mut().unwrap().remove("owner");
        assert!(parse_publication_context(&info,0).is_err());
        let mut info=declaration();
        info["native_publication_context"]["lanes"][0]["lane"]=serde_json::json!(u64::MAX);
        assert!(parse_publication_context(&info,0).is_err());
    }
}
