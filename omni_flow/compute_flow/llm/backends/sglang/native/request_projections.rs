//! Selected-batch history readers on the original request workspace ledger.
//!
//! Descriptors are not imported at admission. An existing projection borrow
//! admits only its selected missing intervals, and remains held through every
//! accepted import/claim. Partial imports stay mounted on the same Registry.
use super::{PreparedRequestProjection, ResolvedWorkspaceBinding};
use crate::{
    request_plan::InputTree,
    retained_forward::request_state::PreparedRequestState,
    retained_forward::{PreparedTensorAccess, Registry},
    sequence_cleanup::Failure,
};
use omni_flow_data_flow_v2::{
    service::protocol::ProducerAttach,
    tmp_param::TensorSpec,
    types::{DataFlowError, Result as NativeResult},
    weight_share::Dtype,
};
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{collections::BTreeMap, ops::Range, sync::Arc};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct HistoryBatch {
    capability: ProducerAttach,
    pages: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct HistoryField {
    native_history: bool,
    rows: usize,
    page_size: usize,
    dtype: Dtype,
    post_shape: Vec<usize>,
    grants: Vec<HistoryBatch>,
    #[serde(default)]
    logical_pages: Option<Vec<usize>>,
}

#[derive(Default)]
pub(crate) struct HistoryPlan {
    fields: BTreeMap<String, HistoryField>,
}

impl HistoryPlan {
    pub(crate) fn parse(info: &Map<String, Value>, rank: u32) -> NativeResult<Self> {
        let value = match info.get("history_read_by_rank").filter(|v| !v.is_null()) {
            Some(value) => value
                .as_array()
                .and_then(|v| v.get(rank as usize))
                .ok_or_else(|| invalid("missing history reader for actual request rank"))?,
            None => match info.get("history_read").filter(|v| !v.is_null()) {
                Some(value) => value,
                None => return Ok(Self::default()),
            },
        };
        let fields: BTreeMap<String, HistoryField> = serde_json::from_value(value.clone())?;
        // Reader grants retain rank=0 in their original SDK export. Selection
        // above chooses the actual rank's independently exported reader, not a
        // rewritten participant/capability identity.
        let mut capabilities = BTreeMap::new();
        for (name, field) in &fields {
            if name.is_empty() || !field.native_history || field.page_size == 0 {
                return Err(invalid("invalid history reader field/geometry"));
            }
            let spec = field.page_spec();
            spec.byte_len()?;
            spec.span_end()?;
            let mut pages = 0usize;
            for batch in &field.grants {
                if batch.pages == 0
                    || batch.capability.request == 0
                    || batch.capability.operation == 0
                {
                    return Err(invalid("invalid history reader batch identity/pages"));
                }
                pages = pages
                    .checked_add(batch.pages)
                    .ok_or_else(|| invalid("history page count overflow"))?;
                if capabilities
                    .insert(serde_json::to_string(&batch.capability)?, batch.pages)
                    .is_some_and(|previous| previous != batch.pages)
                {
                    return Err(invalid(
                        "one history reader capability has inconsistent page count",
                    ));
                }
            }
            if let Some(logical) = &field.logical_pages {
                if logical.len() != pages
                    || logical.windows(2).any(|v| v[0] >= v[1])
                    || logical.iter().any(|p| {
                        p.checked_mul(field.page_size)
                            .is_none_or(|row| row >= field.rows)
                    })
                {
                    return Err(invalid("invalid sparse history page offsets"));
                }
            } else if pages
                .checked_mul(field.page_size)
                .is_none_or(|rows| rows < field.rows)
            {
                return Err(invalid(
                    "dense history reader pages do not cover declared rows",
                ));
            }
        }
        Ok(Self { fields })
    }

    pub(crate) fn reader_capabilities(&self) -> Vec<ProducerAttach> {
        self.fields
            .values()
            .flat_map(|field| field.grants.iter().map(|batch| batch.capability.clone()))
            .collect()
    }

    fn selected(&self, name: &str, range: Range<usize>) -> NativeResult<Vec<HistorySegment>> {
        let field = self
            .fields
            .get(name)
            .ok_or_else(|| invalid("selected input has no native history field"))?;
        if range.start > range.end || range.end > field.rows {
            return Err(invalid(
                "history reader does not cover selected logical range",
            ));
        }
        let mut result = Vec::new();
        let mut physical = 0usize;
        for batch in &field.grants {
            let key = serde_json::to_string(&batch.capability)?;
            for index in 0..batch.pages {
                let page = field
                    .logical_pages
                    .as_ref()
                    .map_or(physical, |pages| pages[physical]);
                let offset = page
                    .checked_mul(field.page_size)
                    .ok_or_else(|| invalid("history page offset overflow"))?;
                let stop = offset
                    .checked_add(field.page_size)
                    .ok_or_else(|| invalid("history page end overflow"))?;
                let left = range.start.max(offset);
                let right = range.end.min(stop);
                if left < right {
                    result.push(HistorySegment {
                        capability: batch.capability.clone(),
                        key: key.clone(),
                        index,
                        page_start: offset,
                        start: left,
                        end: right,
                        spec: field.page_spec(),
                    });
                }
                physical += 1;
            }
        }
        // Sparse omissions are intentional absence, never fabricated zeros.
        if field.logical_pages.is_none()
            && result
                .iter()
                .map(|part| part.end - part.start)
                .sum::<usize>()
                != range.len()
        {
            return Err(invalid("dense history page coverage is incomplete"));
        }
        Ok(result)
    }
}

impl HistoryField {
    fn page_spec(&self) -> TensorSpec {
        let mut shape = Vec::with_capacity(self.post_shape.len() + 1);
        shape.push(self.page_size);
        shape.extend_from_slice(&self.post_shape);
        TensorSpec::contiguous(self.dtype, shape)
    }
}

#[derive(Clone)]
struct HistorySegment {
    capability: ProducerAttach,
    key: String,
    index: usize,
    page_start: usize,
    start: usize,
    end: usize,
    spec: TensorSpec,
}

pub(crate) struct HistoryIo {
    pub(crate) registry: Arc<Registry>,
    pub(crate) client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    pub(crate) completions: Arc<crate::completion::Worker>,
}

/// Physical classification is deliberately separate from the operation error.
/// No accepted import error is treated as a successful physical fence merely
/// because its Future returned; the original owner remains fail-closed.
pub(crate) struct HistoryPreparationOutcome {
    pub(crate) result: Result<(), Failure>,
    pub(crate) physical_confirmed: bool,
}

#[derive(Default)]
pub(crate) struct HistoryProjection {
    io: Option<HistoryIo>,
    keys: Vec<String>,
    claims: BTreeMap<String, PreparedTensorAccess>,
    selected: BTreeMap<String, Vec<HistorySegment>>,
    views: BTreeMap<(String, usize), Py<PyAny>>,
}

impl HistoryProjection {
    pub(crate) fn bind_io(&mut self, io: HistoryIo) {
        self.io = Some(io);
    }
    pub(crate) fn keys(&self) -> &[String] {
        &self.keys
    }
    pub(crate) fn has_numeric_views(&self) -> bool {
        !self.views.is_empty()
    }
    pub(crate) fn clear_numeric_views(&mut self, py: Python<'_>) {
        for (_, view) in std::mem::take(&mut self.views) {
            view.drop_ref(py);
        }
    }
    pub(crate) fn take_claims(&mut self) -> impl Iterator<Item = PreparedTensorAccess> {
        std::mem::take(&mut self.claims).into_values()
    }
}

impl PreparedRequestProjection {
    /// Numerical input packet after the selected ranges have been prepared.
    /// `None` is an explicit zero-default current-input hole. An omitted sparse
    /// history page contributes no item, preserving its original overlay rule.
    /// This performs Tensor/list slicing only; it never imports or waits on IO.
    pub(crate) fn numeric_input_segments(
        &mut self,
        py: Python<'_>,
        name: &str,
        range: Range<usize>,
        model_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(usize, usize, Option<Py<PyAny>>)>> {
        if range.start > range.end || range.end > self.plan.prefill_len {
            return Err(crate::client::error(invalid(
                "numerical input range exceeds logical prefill",
            )));
        }
        if self
            .plan
            .metadata
            .get("native_model_input_ids_field")
            .and_then(Value::as_str)
            == Some(name)
        {
            let ids = model_ids.ok_or_else(|| {
                crate::client::error(invalid(
                    "actual engine model IDs missing at numerical boundary",
                ))
            })?;
            if ids.len()? != self.plan.prefill_len {
                return Err(crate::client::error(invalid(
                    "actual engine IDs differ from logical prompt extent",
                )));
            }
            let value = ids
                .get_item(pyo3::types::PySlice::new(
                    py,
                    range.start as isize,
                    range.end as isize,
                    1,
                ))?
                .unbind();
            return Ok(vec![(range.start, range.end, Some(value))]);
        }
        let sharded_direct = match &self.plan.inputs {
            Some(InputTree::Object(fields)) => fields
                .iter()
                .find(|(field, _)| field == name)
                .and_then(|(_, value)| match value {
                    InputTree::ShardedTensor { shards, .. } => Some(shards.to_vec()),
                    _ => None,
                }),
            _ => None,
        };
        let mut current_parts = Vec::new();
        if let Some(current) = match &self.plan.inputs {
            Some(InputTree::Object(fields)) => fields
                .iter()
                .find(|(field, _)| field == name)
                .map(|(_, value)| value),
            _ => None,
        } {
            let base = self.plan.input_range.start;
            let rows = current_rows(current).ok_or_else(|| {
                crate::client::error(invalid("current input lacks a typed row extent"))
            })?;
            let end = base
                .checked_add(rows)
                .ok_or_else(|| crate::client::error(invalid("current input extent overflow")))?;
            let left = range.start.max(base);
            let right = range.end.min(end);
            if left < right {
                // Plan shape/offsets from the Rust tree before accessing any
                // numerical container. Python never selects resource ranges.
                if let InputTree::Object(fields) = current {
                    let segments = fields
                        .iter()
                        .find(|(key, _)| key == "segments")
                        .map(|(_, value)| value);
                    let Some(InputTree::Array(segments)) = segments else {
                        return Err(crate::client::error(invalid(
                            "segmented current input lacks typed segments",
                        )));
                    };
                    let mut selected = Vec::new();
                    for (index, segment) in segments.iter().enumerate() {
                        let InputTree::Object(values) = segment else {
                            return Err(crate::client::error(invalid(
                                "current segment is not an object",
                            )));
                        };
                        let offset = values
                            .iter()
                            .find(|(name, _)| name == "offset")
                            .and_then(|(_, value)| match value {
                                InputTree::Literal(Value::Number(n)) => {
                                    n.as_u64().and_then(|n| usize::try_from(n).ok())
                                }
                                _ => None,
                            })
                            .ok_or_else(|| {
                                crate::client::error(invalid("current segment offset invalid"))
                            })?;
                        let tensor = values
                            .iter()
                            .find(|(name, _)| name == "tensor")
                            .map(|(_, value)| value)
                            .ok_or_else(|| {
                                crate::client::error(invalid("current segment Tensor missing"))
                            })?;
                        let size = current_rows(tensor).ok_or_else(|| {
                            crate::client::error(invalid("current segment lacks Tensor rows"))
                        })?;
                        let stop = offset
                            .checked_add(size)
                            .filter(|stop| *stop <= rows)
                            .ok_or_else(|| {
                                crate::client::error(invalid(
                                    "current segment exceeds declared logical rows",
                                ))
                            })?;
                        selected.push((offset, stop, index));
                    }
                    selected.sort_unstable();
                    if selected.windows(2).any(|parts| parts[0].1 > parts[1].0) {
                        return Err(crate::client::error(invalid(
                            "current input segments overlap",
                        )));
                    }
                    let mut cursor = left;
                    for (offset, stop, index) in selected {
                        let start = left.max(base + offset);
                        let stop = right.min(base + stop);
                        if start >= stop {
                            continue;
                        }
                        if cursor < start {
                            current_parts.push((cursor, start, None));
                        }
                        current_parts.push((
                            start,
                            stop,
                            Some((Some(index), start - base - offset, stop - base - offset)),
                        ));
                        cursor = stop;
                    }
                    if cursor < right {
                        current_parts.push((cursor, right, None));
                    }
                } else {
                    current_parts.push((left, right, Some((None, left - base, right - base))));
                }
            }
        }
        // History views can contain pages loaded for an earlier chunk. Clip
        // every numerical view to THIS selected range before exposing a copy
        // target; retained pages never widen the scheduler's destination.
        // History comes first, current-input segments override it below.
        let mut result = Vec::new();
        for (start, end, tensor) in self.history_numeric_segments(py, name)? {
            let left = start.max(range.start);
            let right = end.min(range.end);
            if left >= right { continue; }
            let selected = tensor.bind(py).get_item(pyo3::types::PySlice::new(
                py,
                isize::try_from(left - start).map_err(|_| crate::client::error(invalid("history slice offset exceeds isize")))?,
                isize::try_from(right - start).map_err(|_| crate::client::error(invalid("history slice end exceeds isize")))?,
                1,
            ))?;
            result.push((left, right, Some(selected.unbind())));
        }
        if !current_parts.is_empty() {
            // Fast path: if the current field (or its indexed segment) is a
            // ShardedTensor, materialize ONLY the overlapping shards for
            // `[left, right)` instead of concatenating the entire tensor.
            let mut cached_input: Option<Py<PyAny>> = None;
            for (start, end, part) in current_parts {
                let tensor = match part {
                    None => None,
                    Some((index, left, right)) => {
                        if index.is_none() {
                            if let Some(shards) = sharded_direct.as_deref() {
                                Some(self.materialize_sharded_range(py, shards, left..right)?)
                            } else {
                                if cached_input.is_none() {
                                    let views = self.materialize_compute_views(py)?;
                                    let item = views
                                        .inputs
                                        .as_ref()
                                        .ok_or_else(|| {
                                            crate::client::error(invalid("typed current numerical container absent"))
                                        })?
                                        .bind(py)
                                        .get_item(name)?;
                                    cached_input = Some(item.unbind());
                                }
                                let source = cached_input.as_ref().unwrap().bind(py);
                                Some(
                                    source
                                        .get_item(pyo3::types::PySlice::new(
                                            py,
                                            left as isize,
                                            right as isize,
                                            1,
                                        ))?
                                        .unbind(),
                                )
                            }
                        } else {
                            if cached_input.is_none() {
                                let views = self.materialize_compute_views(py)?;
                                let item = views
                                    .inputs
                                    .as_ref()
                                    .ok_or_else(|| {
                                        crate::client::error(invalid("typed current numerical container absent"))
                                    })?
                                    .bind(py)
                                    .get_item(name)?;
                                cached_input = Some(item.unbind());
                            }
                            let source = cached_input
                                .as_ref()
                                .unwrap()
                                .bind(py)
                                .get_item("segments")?
                                .get_item(index.unwrap())?
                                .get_item("tensor")?;
                            Some(
                                source
                                    .get_item(pyo3::types::PySlice::new(
                                        py,
                                        left as isize,
                                        right as isize,
                                        1,
                                    ))?
                                    .unbind(),
                            )
                        }
                    }
                };
                result.push((start, end, tensor));
            }
        }
        // Do not sort history and current overlays together. Equal or
        // enclosing history intervals must not overwrite newer current data.
        Ok(result)
    }

    pub(crate) async fn prepare_history_owned(
        &mut self,
        state: &Arc<PreparedRequestState>,
        names: &[String],
        range: Range<usize>,
    ) -> HistoryPreparationOutcome {
        let selected = (|| -> NativeResult<_> {
            if !std::ptr::eq(self.plan(), state.plan.as_ref())
                || range.start > range.end
                || range.end > state.plan.prefill_len
            {
                return Err(invalid(
                    "history batch range/plan identity differs from prepared request",
                ));
            }
            let mut selected = BTreeMap::new();
            let mut capabilities = BTreeMap::new();
            for name in names {
                if selected.contains_key(name) {
                    return Err(invalid("history input field repeated in selected batch"));
                }
                let ranges = missing_current_ranges(state.plan.as_ref(), name, range.clone());
                let mut segments = Vec::new();
                for range in ranges {
                    for segment in state.plan.history.selected(name, range)? {
                        if !self.history.claims.contains_key(&segment.key) {
                            capabilities.insert(segment.key.clone(), segment.capability.clone());
                        }
                        segments.push(segment);
                    }
                }
                selected.insert(name.clone(), segments);
            }
            Ok((selected, capabilities))
        })();
        let (selected, capabilities) = match selected {
            Ok(value) => value,
            Err(error) => {
                return HistoryPreparationOutcome {
                    result: Err(error.into()),
                    physical_confirmed: true,
                }
            }
        };
        if capabilities.is_empty() {
            self.history.selected = selected;
            return HistoryPreparationOutcome {
                result: Ok(()),
                physical_confirmed: true,
            };
        }
        let outcome = self.import_history_owned(state, capabilities).await;
        if outcome.result.is_ok() {
            self.history.selected = selected;
        }
        outcome
    }

    async fn import_history_owned(
        &mut self,
        state: &Arc<PreparedRequestState>,
        capabilities: BTreeMap<String, ProducerAttach>,
    ) -> HistoryPreparationOutcome {
        // Reserve/mount are local admission only. Their rejection precedes the
        // first accepted IO poll and must not manufacture physical Unknown.
        let reservation = (|| -> NativeResult<_> {
            let io =
                self.history.io.as_ref().ok_or_else(|| {
                    invalid("history preparation has no original native IO binding")
                })?;
            let wire = serde_json::to_string(&capabilities.values().collect::<Vec<_>>())?;
            let work = crate::retained_forward::reserve_workspaces_owned(
                &io.registry,
                &io.client,
                &io.completions,
                vec![(wire, 0, true, 0, true)],
            )?;
            Ok((io.registry.clone(), work))
        })();
        let (registry, work) = match reservation {
            Ok(value) => value,
            Err(error) => {
                return HistoryPreparationOutcome {
                    result: Err(error.into()),
                    physical_confirmed: true,
                }
            }
        };
        let keys = capabilities.keys().cloned().collect::<Vec<_>>();
        if let Err(error) = registry.mount_request_workspaces_owned(&keys, state) {
            let created = work.iter().flat_map(|work| work.created.clone()).collect();
            drop(work);
            registry.rollback_unstarted(created);
            return HistoryPreparationOutcome {
                result: Err(error.into()),
                physical_confirmed: true,
            };
        }
        // Register every accepted key before polling IO, including failures.
        // The enclosing original ProjectionBorrow prevents terminal from taking
        // this ledger while import/claim is still running.
        for key in keys {
            if !self.history.keys.contains(&key) {
                self.history.keys.push(key);
            }
        }
        let failures = omni_native_runtime::task::collect_bounded(
            work.into_iter().map(|work| work.run_owned()),
            std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap(),
        )
        .await
        .into_iter()
        .filter_map(Result::err)
        .collect();
        if let Err(failure) = Failure::combine("selected history imports failed", failures, false) {
            return HistoryPreparationOutcome {
                result: Err(failure),
                physical_confirmed: false,
            };
        }
        for (key, capability) in capabilities {
            let claim = match registry.claim_prepared_owned(
                capability,
                ResolvedWorkspaceBinding {
                    ordinal: 0,
                    host: true,
                    stream: 0,
                    read_only: true,
                },
            ) {
                Ok(claim) => claim,
                // Imports returned confirmed success; a local exclusion error
                // starts no numerical IO. Partial claims stay in this ledger.
                Err(error) => {
                    return HistoryPreparationOutcome {
                        result: Err(error.into()),
                        physical_confirmed: true,
                    }
                }
            };
            self.history.claims.insert(key, claim);
        }
        HistoryPreparationOutcome {
            result: Ok(()),
            physical_confirmed: true,
        }
    }

    /// Numerical-only DLPack construction. Offsets are absolute logical rows;
    /// omitted sparse pages produce no segment. No IO or authority projection.
    pub(crate) fn history_numeric_segments(
        &mut self,
        py: Python<'_>,
        name: &str,
    ) -> PyResult<Vec<(usize, usize, Py<PyAny>)>> {
        let selected = self
            .history
            .selected
            .get(name)
            .ok_or_else(|| {
                crate::client::error(invalid(
                    "history field was not prepared for this selected batch",
                ))
            })?
            .clone();
        let importer = py.import("torch._C")?.getattr("_from_dlpack")?;
        let mut result = Vec::with_capacity(selected.len());
        for segment in selected {
            let key = (segment.key.clone(), segment.index);
            if !self.history.views.contains_key(&key) {
                let claim = self.history.claims.get(&segment.key).ok_or_else(|| {
                    crate::client::error(invalid("history page has no original prepared claim"))
                })?;
                let capsule = claim.grant.dlpack_typed(py, segment.index, &segment.spec)?;
                self.history
                    .views
                    .insert(key.clone(), importer.call1((capsule,))?.unbind());
            }
            let page = self.history.views.get(&key).unwrap().bind(py);
            let slice = pyo3::types::PySlice::new(
                py,
                (segment.start - segment.page_start) as isize,
                (segment.end - segment.page_start) as isize,
                1,
            );
            result.push((segment.start, segment.end, page.get_item(slice)?.unbind()));
        }
        Ok(result)
    }
}

fn missing_current_ranges(
    plan: &crate::request_plan::RequestPlan,
    name: &str,
    range: Range<usize>,
) -> Vec<Range<usize>> {
    if plan
        .metadata
        .get("native_model_input_ids_field")
        .and_then(Value::as_str)
        == Some(name)
    {
        return Vec::new(); // original scheduler-provided numerical token IDs
    }
    let current_rows = match &plan.inputs {
        Some(InputTree::Object(fields)) => fields
            .iter()
            .find(|(field, _)| field == name)
            .and_then(|(_, value)| current_rows(value)),
        _ => None,
    };
    let current_end = current_rows.and_then(|rows| plan.input_range.start.checked_add(rows));
    let Some(current_end) = current_end else {
        return (range.start < range.end)
            .then_some(range)
            .into_iter()
            .collect();
    };
    if range.end <= plan.input_range.start || range.start >= current_end {
        return (range.start < range.end)
            .then_some(range)
            .into_iter()
            .collect();
    }
    let mut missing = Vec::new();
    if range.start < plan.input_range.start {
        missing.push(range.start..range.end.min(plan.input_range.start));
    }
    if range.end > current_end {
        missing.push(range.start.max(current_end)..range.end);
    }
    missing
}

// Same current-input logical extent as the numerical ABI. Sparse current
// segments own zero-default holes inside their declared rows; that region
// must not be mistaken for missing history or imported a second time.
fn current_rows(value: &InputTree) -> Option<usize> {
    match value {
        InputTree::Tensor(view) => view.spec.shape.first().copied(),
        InputTree::InlineTensor { shape, .. } => shape.first().copied(),
        InputTree::ShardedTensor { shape, .. } => shape.first().copied(),
        InputTree::Array(values) => Some(values.len()),
        InputTree::Literal(Value::Array(values)) => Some(values.len()),
        InputTree::Object(fields) if fields.iter().any(|(name, _)| name == "segments") => fields
            .iter()
            .find(|(name, _)| name == "rows")
            .and_then(|(_, value)| match value {
                InputTree::Literal(Value::Number(value)) => {
                    value.as_u64().and_then(|n| usize::try_from(n).ok())
                }
                _ => None,
            }),
        _ => None,
    }
}

fn invalid(message: &str) -> DataFlowError {
    DataFlowError::Invalid(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn capability(operation: u64) -> Value {
        json!({"owner":{"epoch":9,"id":7},"request":5,"operation":operation,
            "participant":{"rank":0,"component":0}})
    }
    fn field(logical: Option<Value>) -> Value {
        let mut value = json!({"native_history":true,"rows":12,"page_size":4,"dtype":"bf16","post_shape":[2],
            "grants":[{"capability":capability(11),"pages":2}]});
        if let Some(logical) = logical {
            value["logical_pages"] = logical;
        }
        value
    }

    #[test]
    fn sparse_selected_history_uses_absolute_offsets_and_omits_holes() {
        let info = json!({"history_read":{"embedding":field(Some(json!([0,2])))}});
        let plan = HistoryPlan::parse(info.as_object().unwrap(), 0).unwrap();
        let selected = plan.selected("embedding", 2..11).unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|v| (v.index, v.page_start, v.start, v.end))
                .collect::<Vec<_>>(),
            [(0, 0, 2, 4), (1, 8, 8, 11)]
        );
        assert_eq!(selected.iter().map(|v| v.end - v.start).sum::<usize>(), 5);
        assert_eq!(plan.reader_capabilities().len(), 1);
    }

    #[test]
    fn malformed_history_is_rejected_before_reservation() {
        for value in [
            field(None),
            field(Some(json!([2, 0]))),
            field(Some(json!([0, 3]))),
            field(Some(json!([0]))),
        ] {
            assert!(HistoryPlan::parse(
                json!({"history_read":{"embedding":value}})
                    .as_object()
                    .unwrap(),
                0
            )
            .is_err());
        }
        let mut value = field(Some(json!([0, 2])));
        value["page_size"] = json!(usize::MAX);
        assert!(HistoryPlan::parse(
            json!({"history_read":{"embedding":value}})
                .as_object()
                .unwrap(),
            0
        )
        .is_err());
    }

    #[test]
    fn rank_selection_keeps_exact_exported_identity_and_unknown_schema_fails() {
        let mut other = field(Some(json!([0, 2])));
        other["grants"][0]["capability"] = capability(23);
        let info = json!({"history_read_by_rank":[{"embedding":field(Some(json!([0,2])))},{"embedding":other}]});
        let plan = HistoryPlan::parse(info.as_object().unwrap(), 1).unwrap();
        assert_eq!(plan.reader_capabilities()[0].operation, 23);
        assert_eq!(plan.reader_capabilities()[0].participant.rank, 0);
        assert!(HistoryPlan::parse(info.as_object().unwrap(), 2).is_err());
        let mut malformed = field(Some(json!([0, 2])));
        malformed["extra"] = json!(true);
        assert!(HistoryPlan::parse(
            json!({"history_read":{"embedding":malformed}})
                .as_object()
                .unwrap(),
            0
        )
        .is_err());
    }

    #[test]
    fn current_sparse_extent_is_owned_even_with_no_explicit_segments() {
        let value = InputTree::Object(vec![
            ("rows".into(), InputTree::Literal(json!(4096))),
            ("segments".into(), InputTree::Array(Vec::new())),
        ]);
        assert_eq!(current_rows(&value), Some(4096));
        assert_eq!(current_rows(&InputTree::Literal(Value::Null)), None);
    }
}
