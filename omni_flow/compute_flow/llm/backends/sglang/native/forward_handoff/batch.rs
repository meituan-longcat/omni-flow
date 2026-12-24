//! Internal worker-span slice of the forward migration. No Python registration
//! or production caller yet. This is NOT the full activation/checkpoint/bundle
//! preflight: those must migrate before replacing the Python forward boundary.
//!
//! Projections are invocation snapshots, not slot or lifecycle authorities.
//! Original WorkerGuard owners remain responsible for every physical fence.
use super::{bind_stream_state, BindStreamError, WorkerGuard};

/// Only the currently selected page range is copied from mutable engine/span
/// metadata. `first_page` is absolute, including for a span-local slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SlotSlice {
    pub first_page: usize,
    pub slots: Vec<u32>,
}
impl SlotSlice {
    /// Thin signed metadata projection: never truncate a Python/native integer
    /// into a slot. The Python boundary must also check extraction into i128.
    pub(crate) fn from_indices(first_page: usize, slots: impl IntoIterator<Item=i128>)
        -> Result<Self, ProjectionError>
    {
        Ok(Self {first_page, slots: slots.into_iter().map(|slot|
            u32::try_from(slot).map_err(|_| ProjectionError::SlotBounds))
            .collect::<Result<_, _>>()?})
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SpanProjection {
    pub first_page: usize,
    /// Length of the CURRENT full span slot table, never of its selected slice.
    pub page_count: usize,
    pub slots: SlotSlice,
    pub rank: u32,
    pub device: String,
    pub publishable: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct RowProjection {
    pub begin: usize,
    pub count: usize,
    pub expected_end: usize,
    pub page_size: usize,
    pub rank: u32,
    pub device: String,
    pub engine_slots: SlotSlice,
    pub spans: Vec<SpanProjection>,
    pub workspace_tail_slots: Vec<u32>,
}

/// Failure-only numerical metadata. Do not include token contents, tensor data
/// or unbounded slot tables in an error crossing the native service boundary.
pub(crate) fn projection_diagnostic(row:&RowProjection)->String {
    let first=row.begin.checked_div(row.page_size);
    let stop=row.begin.checked_add(row.count).and_then(|end|end.checked_div(row.page_size)
        .and_then(|pages|pages.checked_add(usize::from(end%row.page_size!=0))));
    let spans=row.spans.iter().map(|span| {
        let selected=span.slots.first_page.checked_sub(row.engine_slots.first_page)
            .and_then(|offset|offset.checked_add(span.slots.slots.len()).map(|end|(offset,end)))
            .and_then(|(offset,end)|row.engine_slots.slots.get(offset..end));
        format!("first={}, pages={}, selected_first={}, selected_slots={}, slots_match={}, publishable={}, rank={}, device={}",
            span.first_page,span.page_count,span.slots.first_page,span.slots.slots.len(),
            selected.is_some_and(|slots|slots==span.slots.slots.as_slice()),span.publishable,span.rank,span.device)
    }).collect::<Vec<_>>().join("; ");
    format!("begin={}, count={}, accepted_end={}, page_size={}, rank={}, device={}, first_page={first:?}, stop_page={stop:?}, engine_first={}, engine_slots={}; spans=[{spans}]",
        row.begin,row.count,row.expected_end,row.page_size,row.rank,row.device,row.engine_slots.first_page,row.engine_slots.slots.len())
}

/// Ordered borrowed handles from the original preparation result. This object
/// neither allocates resources nor closes its guards when dropped.
#[derive(Clone)]
pub(crate) struct WorkerRow {
    pub projection: RowProjection,
    pub guards: Vec<WorkerGuard>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SelectedWrite {
    pub span: usize,
    pub first_page: usize,
    pub end: usize,
    pub slots: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectionError {
    GuardCoverage,
    Bounds,
    SlotBounds,
    AuthorityChanged,
    StateRetired,
    WriterRetired,
}

/// Retain all handles on validation failure, including ones with no selected
/// writes. The original request's terminal plan, not selected writes, drains.
pub(crate) struct PreflightFailure {
    pub rows: Vec<WorkerRow>,
    pub row: usize,
    pub error: ProjectionError,
}

pub(crate) struct PlannedRow {
    pub row: WorkerRow,
    pub selected: Vec<SelectedWrite>,
}

pub(crate) struct PreparedWorkerBatch {
    pub rows: Vec<PlannedRow>,
}

/// A successful binding can exist even when this row has no selected writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    pub row: usize,
    pub span: usize,
    pub stream: u64,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct BindProgress {
    pub bound: Vec<Binding>,
    pub completed_rows: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BindFailureKind {
    StreamCoverage,
    Guard(BindStreamError),
}

pub(crate) struct BindFailure {
    pub batch: PreparedWorkerBatch,
    pub progress: BindProgress,
    /// None means stream-shape validation failed before the first binding.
    pub attempted: Option<Binding>,
    pub error: BindFailureKind,
}

pub(crate) struct BoundWorkerBatch {
    pub batch: PreparedWorkerBatch,
    pub progress: BindProgress,
}

fn page_range(row: &RowProjection) -> Result<(usize, usize, usize), ProjectionError> {
    if row.page_size == 0 {
        return Err(ProjectionError::Bounds);
    }
    let end = row.begin.checked_add(row.count).ok_or(ProjectionError::Bounds)?;
    let first = row.begin / row.page_size;
    let stop = (end / row.page_size)
        .checked_add(usize::from(end % row.page_size != 0))
        .ok_or(ProjectionError::Bounds)?;
    Ok((first, stop, end))
}

// Private pure-metadata walker. The production form reads recorded directly
// from the original guards; the unit form supplies plain bool observations.
// Neither form binds, allocates, publishes, waits for IO, or grants authority.
fn plan_row(
    row: &RowProjection,
    mut recorded: impl FnMut(usize) -> bool,
) -> Result<Vec<SelectedWrite>, ProjectionError> {
    if row.count == 0 {
        return Ok(Vec::new());
    }
    let (first, stop, end) = page_range(row)?;
    if row.expected_end != row.begin {
        return Err(ProjectionError::AuthorityChanged);
    }
    let mut covered = first;
    let mut selected = Vec::new();
    for (index, span) in row.spans.iter().enumerate() {
        if !span.publishable {
            if recorded(index) {
                return Err(ProjectionError::StateRetired);
            }
            continue;
        }
        let start = first.max(span.first_page);
        let span_stop = span.first_page.checked_add(span.page_count)
            .ok_or(ProjectionError::Bounds)?;
        let finish = stop.min(span_stop);
        if start >= finish {
            continue;
        }
        if recorded(index) {
            return Err(ProjectionError::WriterRetired);
        }
        let offset = start.checked_sub(row.engine_slots.first_page)
            .ok_or(ProjectionError::AuthorityChanged)?;
        let count = finish - start;
        let slots = row.engine_slots.slots.get(offset..offset.checked_add(count)
            .ok_or(ProjectionError::Bounds)?)
            .ok_or(ProjectionError::AuthorityChanged)?;
        if start != covered || span.slots.first_page != start
            || span.slots.slots.as_slice() != slots
            || span.rank != row.rank || span.device != row.device {
            return Err(ProjectionError::AuthorityChanged);
        }
        covered = finish;
        selected.push(SelectedWrite {
            span: index,
            first_page: start,
            end: end.min(finish.checked_mul(row.page_size).ok_or(ProjectionError::Bounds)?),
            slots: slots.to_vec(),
        });
    }
    if covered != stop {
        let remaining = stop.checked_sub(covered).ok_or(ProjectionError::Bounds)?;
        if remaining <= row.workspace_tail_slots.len() {
            let offset = covered.checked_sub(row.engine_slots.first_page)
                .ok_or(ProjectionError::AuthorityChanged)?;
            let slots = row.engine_slots.slots.get(offset..offset.checked_add(remaining)
                .ok_or(ProjectionError::Bounds)?)
                .ok_or(ProjectionError::AuthorityChanged)?;
            if row.workspace_tail_slots.get(..remaining) == Some(slots) {
                return Ok(selected);
            }
        }
        return Err(ProjectionError::AuthorityChanged);
    }
    Ok(selected)
}

/// Worker-span checks only. No guard is bound unless every row passes. During
/// transition, any Python metadata callbacks must finish before invocation;
/// the final native typed metadata path has no such callback dependency.
/// Activation preflight (including zero-count rows) is NOT supplied here.
/// Call from the compute worker with the GIL released: native lock contention
/// must not park Python or the framework owner loop.
pub(crate) fn preflight_workers(rows: Vec<WorkerRow>)
    -> Result<PreparedWorkerBatch, PreflightFailure>
{
    let mut selections = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let selected = if row.guards.len() != row.projection.spans.len() {
            Err(ProjectionError::GuardCoverage)
        } else {
            plan_row(&row.projection, |span| row.guards[span].inner.state.lock().recorded)
        };
        match selected {
            Ok(selected) => selections.push(selected),
            Err(error) => return Err(PreflightFailure {rows, row: index, error}),
        }
    }
    Ok(PreparedWorkerBatch {rows: rows.into_iter().zip(selections)
        .map(|(row, selected)| PlannedRow {row, selected}).collect()})
}

impl PreparedWorkerBatch {
    /// Explicit compute-context parameters, in request/span order. The caller
    /// must capture the real current TLS after *all* transitional metadata callbacks and on
    /// the actual forward thread (existing CudaStreams AOTI reader). These
    /// numbers are not a completion fence or a new source of MM authority.
    ///
    /// This internal worker-only API has no activation binding. A caller must
    /// not replace the production begin boundary until activation/checkpoint
    /// preflight and its interleaved binding order have migrated as well.
    pub(crate) fn bind(self, streams: Vec<Vec<Option<u64>>>)
        -> Result<BoundWorkerBatch, BindFailure>
    {
        let mut progress = BindProgress::default();
        if streams.len() != self.rows.len() || self.rows.iter().zip(&streams)
            .any(|(row, streams)| row.row.projection.count != 0 && streams.len() != row.row.guards.len()) {
            return Err(BindFailure {batch: self, progress, attempted: None,
                error: BindFailureKind::StreamCoverage});
        }
        for (row_index, row_streams) in streams.iter().enumerate() {
            if self.rows[row_index].row.projection.count == 0 {
                continue;
            }
            // Bind ALL spans, including nonpublishable and nonselected ones.
            for (span_index, stream) in row_streams.iter().copied().enumerate() {
                let attempted = Binding {row: row_index, span: span_index, stream: stream.unwrap_or(0)};
                let result = {
                    let guard = &self.rows[row_index].row.guards[span_index];
                    let mut state = guard.inner.state.lock();
                    bind_stream_state(&mut state, stream)
                };
                if let Err(error) = result {
                    // Keep every owner and earlier successful binding even if
                    // this row has not yet acquired any selected-write ledger.
                    // Never roll back the real guard's stream/state mutation.
                    return Err(BindFailure {batch: self, progress, attempted: Some(attempted),
                        error: BindFailureKind::Guard(error)});
                }
                progress.bound.push(attempted);
            }
            // Same boundary as Python append: all this request's binds passed.
            progress.completed_rows.push(row_index);
        }
        Ok(BoundWorkerBatch {batch: self, progress})
    }
}

#[cfg(test)]
#[path="batch_tests.rs"]
mod tests;
