//! Sample/feedback projections over the original prepared output allocation.
//! Tensor inspection/slicing is the numerical ABI; resource selection, row
//! frontiers and physical copy/drain remain native and on the same borrow.
use super::PreparedRequestProjection;
use crate::{
    grant::{NativeGrant, PreparedSegmentCopy, PreparedTensorCopy, TensorCopyBinding},
    request_plan::RequestPlan,
    sequence_cleanup::Failure,
};
use omni_flow_data_flow_v2::{
    tmp_param::TensorSpec,
    types::{DataFlowError, Result as NativeResult},
};
use pyo3::{prelude::*, types::PySlice};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

fn resolve_device_stream(device_type: &str, stream: Option<u64>, label: &str) -> PyResult<Option<u64>> {
    if device_type == "cpu" {
        Ok(None)
    } else if omni_native_runtime::accelerator::AcceleratorKind::is_known(device_type) {
        stream
            .map(Some)
            .ok_or_else(|| error(&format!("accelerator {label} requires its actual compute stream")))
    } else {
        Err(error(&format!("unsupported {label} device '{device_type}'")))
    }
}

#[derive(Default)]
pub(crate) struct OutputProgress {
    // Coordinates only, on the original projection/claim. An output group may
    // produce fields independently; these cursors never authorize IO or ACK.
    fields: BTreeMap<(usize, String), FieldProgress>,
}
#[derive(Default)]
struct FieldProgress {
    ready: usize,
    sent: usize,
    post_shape: Option<Vec<usize>>,
}
struct CompletedField {
    name: String,
    range: Range<usize>,
    shape: Vec<usize>,
}
pub(crate) struct SampleCompletion {
    plan: Arc<RequestPlan>,
    group: usize,
    fields: Vec<CompletedField>,
}
pub(crate) struct PreparedSampleWrite {
    completion: SampleCompletion,
    copies: Vec<PreparedTensorCopy>,
}
impl PreparedSampleWrite {
    pub(crate) async fn run_outcome(self) -> (Result<SampleCompletion, Failure>, bool) {
        let outcomes = omni_native_runtime::task::collect_bounded(
            self.copies.into_iter().map(|copy| copy.run_outcome()),
            std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap(),
        )
        .await;
        let confirmed = outcomes.iter().all(|(_, physical)| *physical);
        let failures = outcomes
            .into_iter()
            .filter_map(|(result, _)| result.err())
            .collect();
        (
            Failure::combine("output group copies failed", failures, false)
                .map(|()| self.completion),
            confirmed,
        )
    }

    pub(crate) fn run_cpu_sync(self) -> NativeResult<SampleCompletion> {
        for copy in self.copies {
            copy.run_cpu_sync()?;
        }
        Ok(self.completion)
    }
}
struct Destination {
    grant: NativeGrant,
    bindings: Vec<TensorCopyBinding>,
    expected: Vec<TensorSpec>,
}
fn planned_output_range(
    start: usize,
    end: usize,
    ready: usize,
    sent: usize,
    complete_group: bool,
) -> NativeResult<Option<Range<usize>>> {
    if start > ready || (complete_group && (start != ready || start < sent)) {
        return Err(DataFlowError::Invalid(
            "output is noncontiguous or overlaps exported sample rows".into(),
        ));
    }
    Ok((end > ready).then_some(start.max(ready)..end))
}

struct PlannedField {
    name: String,
    start: usize,
    end: usize,
    source_start: usize,
    source_end: usize,
    shape: Vec<usize>,
}
impl PreparedRequestProjection {
    fn primary_output_index(&self) -> NativeResult<usize> {
        self.plan
            .outputs
            .iter()
            .position(|group| group.name == "primary")
            .ok_or_else(|| {
                DataFlowError::Invalid("sample output has no admitted primary allocation".into())
            })
    }

    /// Native numerical implementations provide dense immutable bytes instead
    /// of a Python Tensor. Allocation, field selection, frontiers and physical
    /// transfers are those of this same admitted output projection.
    pub(crate) async fn write_native_group_owned(&mut self,rank:u32,group_index:usize,
        start:usize,count:usize,sources:BTreeMap<String,Arc<[u8]>>,stream:Option<u64>)
        ->Result<(),Failure> {
        if !self.native_output_copies.get_mut().is_empty() {
            return Err(DataFlowError::Quarantined("prior native output copy remains unconfirmed".into()).into());
        }
        let group=self.plan.outputs.get(group_index).ok_or_else(||DataFlowError::Invalid("native output group is not admitted".into()))?;
        let end=start.checked_add(count).filter(|end|count>0 && *end<=group.max_rows)
            .ok_or_else(||DataFlowError::Invalid("native output row range exceeds admitted budget".into()))?;
        if sources.keys().any(|name|!group.names.contains(name)) {
            return Err(DataFlowError::Invalid("native output contains undeclared field".into()).into());
        }
        let mut completed=Vec::new();
        let mut destinations:BTreeMap<String,(NativeGrant,Vec<crate::grant::NativeByteBinding>)>=BTreeMap::new();
        for name in &group.names {
            let prior=self.output.fields.get(&(group_index,name.clone()));
            let ready=prior.map_or(0,|value|value.ready);
            let sent=prior.map_or(0,|value|value.sent);
            if planned_output_range(start,end,ready,sent,true)?.is_none() {continue;}
            let view=group.fields.iter().find(|(field,_)|field==name).map(|(_,view)|view);
            let mut shape=vec![count];
            if let Some(view)=view {
                if view.spec.shape.first()!=Some(&group.max_rows) || !view.spec.is_contiguous()? {
                    return Err(DataFlowError::Invalid("native output target is not admitted dense rows".into()).into());
                }
                shape.extend_from_slice(&view.spec.shape[1..]);
            }
            if group.field_writers.get(name)==Some(&rank) {
                let view=view.ok_or_else(||DataFlowError::Invalid("local native output lacks original view".into()))?;
                let bytes=sources.get(name).ok_or_else(||DataFlowError::Invalid(format!("native output omits local field {name}")))?;
                let row_bytes=TensorSpec::contiguous(view.spec.dtype,view.spec.shape[1..].to_vec()).byte_len()?;
                let mut spec=TensorSpec::contiguous(view.spec.dtype,shape.clone());
                spec.offset=start.checked_mul(row_bytes).and_then(|offset|offset.checked_add(view.spec.offset))
                    .ok_or_else(||DataFlowError::Invalid("native output byte offset overflow".into()))?;
                if spec.byte_len()?!=bytes.len() {return Err(DataFlowError::Invalid("native output source byte extent differs from admitted shape".into()).into());}
                let grant=self.grant_capability_owned(crate::request_plan::CapabilityRef{workspace:view.workspace,capability:view.capability})?.clone();
                let key=serde_json::to_string(&self.plan.workspaces[view.workspace].capabilities[view.capability])?;
                destinations.entry(key).or_insert_with(||(grant,Vec::new())).1.push(crate::grant::NativeByteBinding {
                    bytes:bytes.clone(),index:view.index,spec});
            }
            completed.push(CompletedField{name:name.clone(),range:start..end,shape});
        }
        let copies=destinations.into_values().map(|(grant,bindings)| {
            // The compute stream belongs to CUDA, while prepared output
            // allocations may be Host. Use each original grant's device.
            let destination_stream=if grant.endpoint_is_host() {None}else{stream};
            crate::grant::PreparedGrantTransfer::capture_bytes(grant,bindings,destination_stream)
        })
            .collect::<NativeResult<Vec<_>>>()?;
        *self.native_output_copies.get_mut()=copies;
        let mut failures=Vec::new();let mut physical=true;
        for copy in self.native_output_copies.get_mut() {
            if let Err(failure)=copy.run_owned().await {failures.push(failure);}
            physical &= copy.physical_confirmed();
            if !physical {break;}
        }
        if physical {self.native_output_copies.get_mut().clear();}
        else {failures.push(DataFlowError::Quarantined("native numerical output copy remains unconfirmed".into()).into());}
        Failure::combine("native numerical output copies failed",failures,false)?;
        self.complete_sample_owned(SampleCompletion{plan:self.plan.clone(),group:group_index,fields:completed})?;
        Ok(())
    }

    /// The primary numerical ABI retains its prompt-relative destination and
    /// whole-group notification. Extra model tensors do not become outputs.
    pub(crate) fn validate_deferred_sample_owned(
        &self,
        py: Python<'_>,
        rank: u32,
        absolute_start: usize,
        count: usize,
        source_offset: usize,
        sources: &[(String, Py<PyAny>)],
        stream: Option<u64>,
        pending_overlap_samples: usize,
    ) -> PyResult<()> {
        let group_index = self.primary_output_index().map_err(crate::client::error)?;
        let start = absolute_start
            .checked_sub(self.plan.prefill_len)
            .ok_or_else(|| error("sample output precedes logical prefill boundary"))?;
        let group = self
            .plan
            .outputs
            .get(group_index)
            .ok_or_else(|| error("output group is outside the admitted declaration"))?;
        let end = start
            .checked_add(count)
            .filter(|end| *end <= group.max_rows)
            .ok_or_else(|| error("output exceeds admitted row budget"))?;
        if count == 0 {
            return Err(error("output group write is empty"));
        }
        if group.names.iter().collect::<BTreeSet<_>>().len() != group.names.len()
            || group
                .fields
                .iter()
                .map(|(name, _)| name)
                .collect::<BTreeSet<_>>()
                .len()
                != group.fields.len()
            || group
                .fields
                .iter()
                .any(|(name, _)| !group.names.contains(name))
            || group.field_writers.keys().collect::<BTreeSet<_>>()
                != group.names.iter().collect::<BTreeSet<_>>()
        {
            return Err(error("output group declaration repeats or adds fields"));
        }
        let mut source_map = BTreeMap::new();
        for (name, tensor) in sources {
            if source_map.insert(name.as_str(), tensor).is_some() {
                return Err(error("output repeats a numerical source field"));
            }
        }
        for name in &group.names {
            let progress = self.output.fields.get(&(group_index, name.clone()));
            let ready = progress.map_or(0, |value| value.ready);
            let expected_ready = ready
                .checked_add(pending_overlap_samples)
                .ok_or_else(|| error("pending overlap sample count overflow"))?;
            let sent = progress.map_or(0, |value| value.sent);
            let selected_range =
                planned_output_range(start, end, expected_ready, sent, true)
                    .map_err(crate::client::error)?;
            if !source_map.contains_key(name.as_str())
                && group.field_writers.get(name) == Some(&rank)
            {
                return Err(error("sample omits an admitted locally written field"));
            }
            let Some(selected_range) = selected_range else {
                continue;
            };
            let target_start = selected_range.start;
            let source_start = source_offset
                .checked_add(target_start - start)
                .ok_or_else(|| error("output source offset overflow"))?;
            let source_end = source_offset
                .checked_add(count)
                .ok_or_else(|| error("output source end overflow"))?;
            let view = group
                .fields
                .iter()
                .find(|(field, _)| field == name)
                .map(|(_, view)| view);
            let shape = if let Some(view) = view {
                if view.spec.shape.first() != Some(&group.max_rows)
                    || !view.spec.is_contiguous().map_err(crate::client::error)?
                {
                    return Err(error(
                        "output target rows/layout differ from admitted schema",
                    ));
                }
                std::iter::once(end - target_start)
                    .chain(view.spec.shape.iter().skip(1).copied())
                    .collect::<Vec<_>>()
            } else if let Some(source) = source_map.get(name.as_str()) {
                let mut shape = source.bind(py).getattr("shape")?.extract::<Vec<usize>>()?;
                if shape.is_empty() {
                    return Err(error("output source has no row dimension"));
                }
                shape[0] = end - target_start;
                shape
            } else {
                vec![end - target_start]
            };
            if group.field_writers.get(name) == Some(&rank) {
                let source = source_map
                    .get(name.as_str())
                    .ok_or_else(|| error("output omits an admitted locally written field"))?;
                let actual = source.bind(py).getattr("shape")?.extract::<Vec<usize>>()?;
                let scalar = actual.len() == 1 && shape.len() == 2 && shape[1] == 1;
                if actual.first().is_none_or(|rows| *rows < source_end)
                    || (!scalar && actual.get(1..) != shape.get(1..))
                {
                    return Err(error(
                        "output source rows/layout differ from admitted schema",
                    ));
                }
                let src_dev = source
                    .bind(py)
                    .getattr("device")?
                    .getattr("type")?
                    .extract::<String>()?;
                resolve_device_stream(&src_dev, stream, "output")?;
                isize::try_from(source_start)
                    .map_err(|_| error("output source offset exceeds isize"))?;
                isize::try_from(source_end)
                    .map_err(|_| error("output source end exceeds isize"))?;
                let view =
                    view.ok_or_else(|| error("local output writer has no admitted Tensor view"))?;
                let row_bytes =
                    TensorSpec::contiguous(view.spec.dtype, view.spec.shape[1..].to_vec())
                        .byte_len()
                        .map_err(crate::client::error)?;
                target_start
                    .checked_mul(row_bytes)
                    .and_then(|offset| offset.checked_add(view.spec.offset))
                    .ok_or_else(|| error("output target byte offset overflow"))?;
                self.grant(view)?;
            }
        }
        Ok(())
    }

    pub(crate) fn capture_sample_owned(
        &mut self,
        py: Python<'_>,
        rank: u32,
        absolute_start: usize,
        count: usize,
        source_offset: usize,
        sources: Vec<(String, Py<PyAny>)>,
        stream: Option<u64>,
        retain: &mut dyn FnMut(Py<PyAny>),
    ) -> PyResult<PreparedSampleWrite> {
        let group = self.primary_output_index().map_err(crate::client::error)?;
        let start = absolute_start
            .checked_sub(self.plan.prefill_len)
            .ok_or_else(|| error("sample output precedes logical prefill boundary"))?;
        self.capture_output_group_owned(
            py,
            rank,
            group,
            start,
            count,
            source_offset,
            sources,
            true,
            stream,
            retain,
        )
    }

    /// Select a declared group, never an allocation supplied by the numerical
    /// caller. `start` is the group's logical output row, `source_offset` is a
    /// packed Tensor coordinate. Independent fields retain independent cursors.
    /// A repeat/overlap is clipped at the original confirmed cursor, preserving
    /// the old append-only/retraction contract without overwriting exported IO.
    /// All metadata/shape/bounds checks precede Tensor conversion or reservation.
    pub(crate) fn capture_output_group_owned(
        &mut self,
        py: Python<'_>,
        rank: u32,
        group_index: usize,
        start: usize,
        count: usize,
        source_offset: usize,
        sources: Vec<(String, Py<PyAny>)>,
        complete_group: bool,
        stream: Option<u64>,
        retain: &mut dyn FnMut(Py<PyAny>),
    ) -> PyResult<PreparedSampleWrite> {
        let plan = self.plan.clone();
        let group = plan
            .outputs
            .get(group_index)
            .ok_or_else(|| error("output group is outside the admitted declaration"))?;
        let end = start
            .checked_add(count)
            .filter(|end| *end <= group.max_rows)
            .ok_or_else(|| error("output exceeds admitted row budget"))?;
        if count == 0 {
            return Err(error("output group write is empty"));
        }
        if group.names.iter().collect::<BTreeSet<_>>().len() != group.names.len()
            || group
                .fields
                .iter()
                .map(|(name, _)| name)
                .collect::<BTreeSet<_>>()
                .len()
                != group.fields.len()
            || group
                .fields
                .iter()
                .any(|(name, _)| !group.names.contains(name))
            || group.field_writers.keys().collect::<BTreeSet<_>>()
                != group.names.iter().collect::<BTreeSet<_>>()
        {
            return Err(error("output group declaration repeats or adds fields"));
        }
        let source_count = sources.len();
        let sources = sources.into_iter().collect::<BTreeMap<_, _>>();
        if sources.len() != source_count {
            return Err(error("output repeats a numerical source field"));
        }
        if !complete_group && sources.keys().any(|name| !group.names.contains(name)) {
            return Err(error("output source field is not in the admitted group"));
        }
        let selected = if complete_group {
            group.names.clone()
        } else {
            sources.keys().cloned().collect()
        };
        if selected.is_empty() {
            return Err(error("output group write has no fields"));
        }
        let mut planned = Vec::new();
        for name in selected {
            let progress = self.output.fields.get(&(group_index, name.clone()));
            let ready = progress.map_or(0, |value| value.ready);
            let sent = progress.map_or(0, |value| value.sent);
            let selected_range = planned_output_range(start, end, ready, sent, complete_group)
                .map_err(crate::client::error)?;
            if complete_group
                && !sources.contains_key(&name)
                && group.field_writers.get(&name) == Some(&rank)
            {
                return Err(error("sample omits an admitted locally written field"));
            }
            let Some(selected_range) = selected_range else {
                continue;
            };
            let target_start = selected_range.start;
            let source_start = source_offset
                .checked_add(target_start - start)
                .ok_or_else(|| error("output source offset overflow"))?;
            let source_end = source_offset
                .checked_add(count)
                .ok_or_else(|| error("output source end overflow"))?;
            let view = group
                .fields
                .iter()
                .find(|(field, _)| field == &name)
                .map(|(_, view)| view);
            let shape = if let Some(view) = view {
                if view.spec.shape.first() != Some(&group.max_rows)
                    || !view.spec.is_contiguous().map_err(crate::client::error)?
                {
                    return Err(error(
                        "output target rows/layout differ from admitted schema",
                    ));
                }
                std::iter::once(end - target_start)
                    .chain(view.spec.shape.iter().skip(1).copied())
                    .collect::<Vec<_>>()
            } else if let Some(source) = sources.get(&name) {
                let mut shape = source.bind(py).getattr("shape")?.extract::<Vec<usize>>()?;
                if shape.is_empty() {
                    return Err(error("output source has no row dimension"));
                }
                shape[0] = end - target_start;
                shape
            } else {
                vec![end - target_start]
            };
            if group.field_writers.get(&name) == Some(&rank) {
                let source = sources
                    .get(&name)
                    .ok_or_else(|| error("output omits an admitted locally written field"))?;
                let actual = source.bind(py).getattr("shape")?.extract::<Vec<usize>>()?;
                let scalar = actual.len() == 1 && shape.len() == 2 && shape[1] == 1;
                if actual.first().is_none_or(|rows| *rows < source_end)
                    || (!scalar && actual.get(1..) != shape.get(1..))
                {
                    return Err(error(
                        "output source rows/layout differ from admitted schema",
                    ));
                }
                let src_dev = source
                    .bind(py)
                    .getattr("device")?
                    .getattr("type")?
                    .extract::<String>()?;
                resolve_device_stream(&src_dev, stream, "output")?;
                // Bounds and isize validation must not follow an earlier
                // field's numerical conversion.
                isize::try_from(source_start)
                    .map_err(|_| error("output source offset exceeds isize"))?;
                isize::try_from(source_end)
                    .map_err(|_| error("output source end exceeds isize"))?;
                let view =
                    view.ok_or_else(|| error("local output writer has no admitted Tensor view"))?;
                let row_bytes =
                    TensorSpec::contiguous(view.spec.dtype, view.spec.shape[1..].to_vec())
                        .byte_len()
                        .map_err(crate::client::error)?;
                target_start
                    .checked_mul(row_bytes)
                    .and_then(|offset| offset.checked_add(view.spec.offset))
                    .ok_or_else(|| error("output target byte offset overflow"))?;
                self.grant(view)?;
            }
            planned.push(PlannedField {
                name,
                start: target_start,
                end,
                source_start,
                source_end,
                shape,
            });
        }
        let mut destinations: BTreeMap<String, Destination> = BTreeMap::new();
        for field in &planned {
            if group.field_writers.get(&field.name) != Some(&rank) {
                continue;
            }
            let view = &group
                .fields
                .iter()
                .find(|(name, _)| name == &field.name)
                .ok_or_else(|| error("local output field disappeared"))?
                .1;
            let expected = TensorSpec::contiguous(view.spec.dtype, field.shape.clone());
            let row_bytes = TensorSpec::contiguous(view.spec.dtype, view.spec.shape[1..].to_vec())
                .byte_len()
                .map_err(crate::client::error)?;
            let offset = field
                .start
                .checked_mul(row_bytes)
                .and_then(|offset| offset.checked_add(view.spec.offset))
                .ok_or_else(|| error("output target byte offset overflow"))?;
            let source = sources[&field.name].bind(py);
            retain(source.clone().unbind());
            let mut source = source.get_item(PySlice::new(
                py,
                field.source_start as isize,
                field.source_end as isize,
                1,
            ))?;
            retain(source.clone().unbind());
            if source.getattr("shape")?.extract::<Vec<usize>>()?.len() == 1
                && expected.shape.len() == 2
                && expected.shape[1] == 1
            {
                source = source.call_method1("unsqueeze", (-1,))?;
                retain(source.clone().unbind());
            }
            source = source.call_method1(
                "to",
                (py.import("torch")?.getattr(torch_dtype(view.spec.dtype))?,),
            )?;
            retain(source.clone().unbind());
            let src_dev = source
                .getattr("device")?
                .getattr("type")?
                .extract::<String>()?;
            let source_stream = resolve_device_stream(&src_dev, stream, "output")?;
            let key = serde_json::to_string(
                &plan.workspaces[view.workspace].capabilities[view.capability],
            )
            .map_err(|error| crate::client::error(error.into()))?;
            let grant = self.grant(view)?.clone();
            let target = destinations.entry(key).or_insert_with(|| Destination {
                grant,
                bindings: Vec::new(),
                expected: Vec::new(),
            });
            target
                .bindings
                .push((source.unbind(), view.index, offset, source_stream));
            target.expected.push(expected);
        }
        let copies = destinations
            .into_values()
            .map(|target| {
                PreparedTensorCopy::capture_planned(
                    py,
                    target.grant,
                    target.bindings,
                    target.expected,
                    None,
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PreparedSampleWrite {
            completion: SampleCompletion {
                plan,
                group: group_index,
                fields: planned
                    .into_iter()
                    .map(|field| CompletedField {
                        name: field.name,
                        range: field.start..field.end,
                        shape: field.shape,
                    })
                    .collect(),
            },
            copies,
        })
    }

    /// Only the physical outcome of the original receipt can call this. First
    /// validate every field, so a stale later field cannot partially advance.
    pub(crate) fn complete_sample_owned(
        &mut self,
        completion: SampleCompletion,
    ) -> NativeResult<()> {
        if !Arc::ptr_eq(&self.plan, &completion.plan)
            || completion.group >= self.plan.outputs.len()
            || completion
                .fields
                .iter()
                .map(|field| &field.name)
                .collect::<BTreeSet<_>>()
                .len()
                != completion.fields.len()
            || completion.fields.iter().any(|field| {
                field.range.start >= field.range.end
                    || field.range.end > self.plan.outputs[completion.group].max_rows
                    || !self.plan.outputs[completion.group]
                        .names
                        .contains(&field.name)
                    || field.shape.first() != Some(&(field.range.end - field.range.start))
                    || self
                        .output
                        .fields
                        .get(&(completion.group, field.name.clone()))
                        .and_then(|value| value.post_shape.as_ref())
                        .is_some_and(|post| field.shape.get(1..) != Some(post.as_slice()))
                    || field.range.start
                        != self
                            .output
                            .fields
                            .get(&(completion.group, field.name.clone()))
                            .map_or(0, |value| value.ready)
            })
        {
            return Err(DataFlowError::Stale(
                "output completion belongs to another projection/frontier".into(),
            ));
        }
        for field in completion.fields {
            let progress = self
                .output
                .fields
                .entry((completion.group, field.name))
                .or_default();
            progress.ready = field.range.end;
            progress.post_shape = Some(field.shape[1..].to_vec());
        }
        Ok(())
    }
    pub(crate) fn sample_notification_owned(&self) -> NativeResult<Option<Value>> {
        let group_index = match self
            .plan
            .outputs
            .iter()
            .position(|group| group.name == "primary")
        {
            Some(group) => group,
            None => return Ok(None),
        };
        let group = &self.plan.outputs[group_index];
        let mut extent = None;
        for name in &group.names {
            let value = self.output.fields.get(&(group_index, name.clone()));
            let current = value.map_or((0, 0), |value| (value.sent, value.ready));
            if extent.is_some_and(|previous| previous != current) {
                return Err(DataFlowError::Stale(
                    "primary output field frontiers differ".into(),
                ));
            }
            extent = Some(current);
        }
        let (start, end) = extent.unwrap_or((0, 0));
        if start == end {
            return Ok(None);
        }
        Ok(Some(
            json!({"format":"prepared_stream_v1","start":start,"end":end,"names":group.names}),
        ))
    }
    pub(crate) fn commit_sample_notification_owned(&mut self) {
        if let Some(index) = self
            .plan
            .outputs
            .iter()
            .position(|group| group.name == "primary")
        {
            for name in &self.plan.outputs[index].names {
                if let Some(value) = self.output.fields.get_mut(&(index, name.clone())) {
                    value.sent = value.ready;
                }
            }
        }
    }

    /// Read an already confirmed logical coordinate for a numerical append.
    /// This does not authorize a new write, consume a packet, or grant access.
    pub(crate) fn output_field_ready_owned(
        &self,
        group_index: usize,
        name: &str,
    ) -> NativeResult<usize> {
        let group = self.plan.outputs.get(group_index).ok_or_else(|| {
            DataFlowError::Invalid("output group is outside admitted declaration".into())
        })?;
        if !group.names.iter().any(|field| field == name) {
            return Err(DataFlowError::Invalid(
                "output field is outside admitted group".into(),
            ));
        }
        Ok(self
            .output
            .fields
            .get(&(group_index, name.to_owned()))
            .map_or(0, |progress| progress.ready))
    }

    /// Preview original per-field packets. Retaining them on the same native
    /// PG-agreed output DTO must precede commit; preview never consumes rows.
    pub(crate) fn group_notifications_owned(
        &self,
        group_index: usize,
    ) -> NativeResult<BTreeMap<String, Value>> {
        let group = self.plan.outputs.get(group_index).ok_or_else(|| {
            DataFlowError::Invalid("output group is outside admitted declaration".into())
        })?;
        let mut output = BTreeMap::new();
        for name in &group.names {
            let Some(progress) = self.output.fields.get(&(group_index, name.clone())) else {
                continue;
            };
            if progress.sent == progress.ready {
                continue;
            }
            let view = group
                .fields
                .iter()
                .find(|(field, _)| field == name)
                .map(|(_, view)| view);
            // A nonwriter still holds the declared numerical completion shape
            // below; never invent a schema from a scalar notification.
            let shape = view
                .map(|view| {
                    std::iter::once(progress.ready - progress.sent)
                        .chain(view.spec.shape.iter().skip(1).copied())
                        .collect::<Vec<_>>()
                })
                .or_else(|| {
                    progress.post_shape.as_ref().map(|post| {
                        std::iter::once(progress.ready - progress.sent)
                            .chain(post.iter().copied())
                            .collect()
                    })
                })
                .ok_or_else(|| {
                    DataFlowError::Stale("completed output field lost its declared shape".into())
                })?;
            output.insert(
                name.clone(),
                json!([{"field":name,"start":progress.sent,"end":progress.ready,"shape":shape}]),
            );
        }
        Ok(output)
    }
    pub(crate) fn commit_group_notifications_owned(
        &mut self,
        group_index: usize,
    ) -> NativeResult<()> {
        let group = self.plan.outputs.get(group_index).ok_or_else(|| {
            DataFlowError::Invalid("output group is outside admitted declaration".into())
        })?;
        for name in &group.names {
            if let Some(progress) = self.output.fields.get_mut(&(group_index, name.clone())) {
                progress.sent = progress.ready;
            }
        }
        Ok(())
    }
    fn primary_ready_owned(&self) -> PyResult<usize> {
        self.sample_notification_extent_owned()
            .map(|(_, ready)| ready)
            .map_err(crate::client::error)
    }
    fn sample_notification_extent_owned(&self) -> NativeResult<(usize, usize)> {
        let index = self.primary_output_index()?;
        let group = &self.plan.outputs[index];
        let mut extent = None;
        for name in &group.names {
            let next = self
                .output
                .fields
                .get(&(index, name.clone()))
                .map_or((0, 0), |value| (value.sent, value.ready));
            if extent.is_some_and(|old| old != next) {
                return Err(DataFlowError::Stale(
                    "primary output field frontiers differ".into(),
                ));
            }
            extent = Some(next);
        }
        Ok(extent.unwrap_or((0, 0)))
    }

    /// Restore already completed local feedback directly into packed numerical
    /// storage. No mapped output Tensor escapes to block the next native write.
    pub(crate) fn prepare_feedback_owned(
        &self,
        py: Python<'_>,
        values: Vec<(String, Range<usize>, Py<PyAny>)>,
        stream: Option<u64>,
    ) -> PyResult<Vec<PreparedSegmentCopy>> {
        let group = self
            .plan
            .outputs
            .iter()
            .find(|group| group.name == "primary")
            .ok_or_else(|| error("feedback has no admitted primary output"))?;
        let mut groups: BTreeMap<String, (NativeGrant, Vec<_>)> = BTreeMap::new();
        for (name, absolute_range, destination) in values {
            let view = &group
                .fields
                .iter()
                .find(|(field, _)| *field == name)
                .ok_or_else(|| error("feedback field has no local prepared output"))?
                .1;
            let start = absolute_range
                .start
                .checked_sub(self.plan.prefill_len)
                .ok_or_else(|| error("feedback precedes output origin"))?;
            let end = absolute_range
                .end
                .checked_sub(self.plan.prefill_len)
                .ok_or_else(|| error("feedback precedes output origin"))?;
            if start >= end || end > self.primary_ready_owned()? {
                return Err(error("feedback reads unconfirmed sample rows"));
            }
            let expected = std::iter::once(end - start)
                .chain(view.spec.shape.iter().skip(1).copied())
                .collect::<Vec<_>>();
            if destination
                .bind(py)
                .getattr("shape")?
                .extract::<Vec<usize>>()?
                != expected
            {
                return Err(error(
                    "feedback destination shape differs from admitted schema",
                ));
            }
            let row_bytes = TensorSpec::contiguous(view.spec.dtype, view.spec.shape[1..].to_vec())
                .byte_len()
                .map_err(crate::client::error)?;
            let logical = start
                .checked_mul(row_bytes)
                .ok_or_else(|| error("feedback byte offset overflow"))?;
            let field_bytes = view.spec.byte_len().map_err(crate::client::error)?;
            let dst_dev = destination
                .bind(py)
                .getattr("device")?
                .getattr("type")?
                .extract::<String>()?;
            let source_stream = resolve_device_stream(&dst_dev, stream, "feedback")?;
            let key = serde_json::to_string(
                &self.plan.workspaces[view.workspace].capabilities[view.capability],
            )
            .map_err(|e| crate::client::error(e.into()))?;
            let grant = self.grant(view)?.clone();
            groups
                .entry(key)
                .or_insert_with(|| (grant, Vec::new()))
                .1
                .push((
                    destination,
                    logical,
                    field_bytes,
                    vec![(view.index, view.spec.offset, field_bytes)],
                    view.spec.dtype,
                    source_stream,
                ));
        }
        groups
            .into_values()
            .map(|(grant, bindings)| PreparedSegmentCopy::restore_planned(py, grant, bindings))
            .collect()
    }
}

fn error(message: &str) -> PyErr {
    crate::client::error(DataFlowError::Invalid(message.into()))
}

fn torch_dtype(dtype: omni_flow_data_flow_v2::weight_share::Dtype) -> &'static str {
    use omni_flow_data_flow_v2::weight_share::Dtype::*;
    match dtype {
        Bool => "bool",
        U8 => "uint8",
        I8 => "int8",
        U16 => "uint16",
        I16 => "int16",
        U32 => "uint32",
        I32 => "int32",
        U64 => "uint64",
        I64 => "int64",
        F16 => "float16",
        Bf16 => "bfloat16",
        F32 => "float32",
        F64 => "float64",
        Float8E4m3fn => "float8_e4m3fn",
        Float8E5m2 => "float8_e5m2",
    }
}

#[cfg(test)]
mod notification_tests {
    use super::*;
    use crate::request_plan::{OutputGroup, WorkerBinding};
    use crate::retained_forward::Registry;

    fn projection() -> PreparedRequestProjection {
        let mut plan = RequestPlan::parse(
            json!({"prefill_len":0}).as_object().unwrap(),
            &WorkerBinding {
                rank: 0,
                page_size: 64,
                kv_pools: vec![],
                kv_enabled: false,
                tp_size: 1,
                attn_tp_size: 1,
                default_cuda_ordinal: 0,
            },
        )
        .unwrap();
        for (name, names) in [
            ("primary", vec!["ids", "embedding"]),
            ("auxiliary", vec!["hidden", "score"]),
        ] {
            plan.outputs.push(OutputGroup {
                name: name.into(),
                names: names.into_iter().map(String::from).collect(),
                fields: vec![],
                field_writers: BTreeMap::new(),
                retained: false,
                map_tensors: false,
                max_rows: 8,
            });
        }
        PreparedRequestProjection::claim_owned(&Arc::new(Registry::default()), Arc::new(plan), &[])
            .unwrap()
    }
    // These tests exercise confirmed-completion metadata on an empty original
    // Registry. They do not submit Tensor copies or establish an MM IO fence.
    fn completed(
        projection: &PreparedRequestProjection,
        group: usize,
        fields: &[(&str, usize, usize)],
    ) -> SampleCompletion {
        SampleCompletion {
            plan: projection.plan.clone(),
            group,
            fields: fields
                .iter()
                .map(|(name, start, end)| CompletedField {
                    name: (*name).into(),
                    range: *start..*end,
                    shape: vec![end - start, 2],
                })
                .collect(),
        }
    }
    #[test]
    fn notification_preview_does_not_consume_rows_before_ledger_retention() {
        let mut projection = projection();
        let completion = completed(&projection, 0, &[("ids", 0, 4), ("embedding", 0, 4)]);
        projection.complete_sample_owned(completion).unwrap();
        let first = projection.sample_notification_owned().unwrap().unwrap();
        assert_eq!(first["start"], 0);
        assert_eq!(first["end"], 4);
        assert_eq!(projection.sample_notification_owned().unwrap(), Some(first));
        projection.commit_sample_notification_owned();
        assert!(projection.sample_notification_owned().unwrap().is_none());
        let completion = completed(&projection, 0, &[("ids", 4, 5), ("embedding", 4, 5)]);
        projection.complete_sample_owned(completion).unwrap();
        let next = projection.sample_notification_owned().unwrap().unwrap();
        assert_eq!(next["start"], 4);
        assert_eq!(next["end"], 5);
    }
    #[test]
    fn independently_completed_group_fields_do_not_advance_primary() {
        let mut projection = projection();
        let completion = completed(&projection, 1, &[("hidden", 0, 3)]);
        projection.complete_sample_owned(completion).unwrap();
        assert!(projection.sample_notification_owned().unwrap().is_none());
        let notification = projection.group_notifications_owned(1).unwrap();
        assert_eq!(notification.len(), 1);
        assert_eq!(notification["hidden"][0]["end"], 3);
        assert_eq!(
            projection.group_notifications_owned(1).unwrap(),
            notification
        );
        projection.commit_group_notifications_owned(1).unwrap();
        assert!(projection.group_notifications_owned(1).unwrap().is_empty());
        let completion = completed(&projection, 1, &[("score", 0, 1)]);
        projection.complete_sample_owned(completion).unwrap();
        let next = projection.group_notifications_owned(1).unwrap();
        assert!(!next.contains_key("hidden"));
        assert_eq!(next["score"][0]["start"], 0);
        assert_eq!(next["score"][0]["shape"], json!([1, 2]));
    }
    #[test]
    fn stale_later_field_rejects_entire_completion_without_advancing_any_cursor() {
        let mut projection = projection();
        let stale = completed(&projection, 1, &[("hidden", 0, 2), ("score", 1, 2)]);
        assert!(projection.complete_sample_owned(stale).is_err());
        assert!(projection.group_notifications_owned(1).unwrap().is_empty());
    }
    #[test]
    fn completion_from_another_admission_cannot_advance_same_shaped_projection() {
        let mut target = projection();
        let source = projection();
        let completion = completed(&source, 1, &[("hidden", 0, 2)]);
        assert!(target.complete_sample_owned(completion).is_err());
        assert!(target.group_notifications_owned(1).unwrap().is_empty());
    }
    #[test]
    fn completed_group_rejects_unknown_repeated_overbudget_and_empty_fields_atomically() {
        for fields in [
            vec![("absent", 0, 1)],
            vec![("hidden", 0, 1), ("hidden", 0, 1)],
            vec![("hidden", 0, 9)],
            vec![("hidden", 0, 0)],
        ] {
            let mut projection = projection();
            let completion = completed(&projection, 1, &fields);
            assert!(projection.complete_sample_owned(completion).is_err());
            assert!(projection.group_notifications_owned(1).unwrap().is_empty());
        }
    }
    #[test]
    fn independent_append_clips_only_confirmed_recompute_and_rejects_gaps() {
        assert_eq!(planned_output_range(0, 3, 0, 0, false).unwrap(), Some(0..3));
        assert_eq!(planned_output_range(0, 3, 3, 3, false).unwrap(), None);
        assert_eq!(planned_output_range(1, 5, 3, 3, false).unwrap(), Some(3..5));
        assert!(planned_output_range(4, 5, 3, 3, false).is_err());
        assert!(planned_output_range(1, 5, 3, 3, true).is_err());
        assert_eq!(planned_output_range(3, 5, 3, 3, true).unwrap(), Some(3..5));
    }
    #[test]
    fn group_index_is_checked_before_progress_access() {
        let mut projection = projection();
        assert!(projection.group_notifications_owned(2).is_err());
        assert!(projection.commit_group_notifications_owned(2).is_err());
        let completion = completed(&projection, 2, &[("hidden", 0, 1)]);
        assert!(projection.complete_sample_owned(completion).is_err());
    }
    #[test]
    fn primary_notification_keeps_original_whole_group_wire_contract() {
        let mut projection = projection();
        let incomplete = completed(&projection, 0, &[("ids", 0, 1)]);
        projection.complete_sample_owned(incomplete).unwrap();
        assert!(projection.sample_notification_owned().is_err());
        let remainder = completed(&projection, 0, &[("embedding", 0, 1)]);
        projection.complete_sample_owned(remainder).unwrap();
        let value = projection.sample_notification_owned().unwrap().unwrap();
        assert_eq!(
            value,
            json!({"format":"prepared_stream_v1","start":0,"end":1,"names":["ids","embedding"]})
        );
    }
}
