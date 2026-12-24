//! Generic packed-container <-> canonical/resharded byte-copy planner for Data Flow.
//!
//! Data Flow does not interpret attention or SSM semantics; it only packs
//! caller-declared named fields (each with shape, element bytes, and optional
//! multi-range partition along one axis) into an aligned fixed-byte container
//! (e.g. a packed state pool slot) and compiles exact byte-copy runs:
//! - Same-topology fast path: contiguous `[0..payload_bytes)` 1:1 copy skipping
//!   trailing container padding;
//! - Shard -> Canonical merge: exact non-overlapping coverage across shards;
//! - Canonical -> Shard split: inverse slice copy;
//! - Shard-N -> Shard-M direct reshard: per-field range intersection without
//!   materializing an intermediate canonical copy.

use super::ArenaError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One contiguous slice `[start, start + length)` along a field's partition axis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedStateRange {
    pub start: usize,
    pub length: usize,
}

/// Partition of a single field inside a packed container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PackedFieldPartition {
    /// Field is sharded along `axis` of the canonical tensor (`full_size`), with
    /// one or more non-overlapping ranges owned by this shard (e.g. temporal
    /// head slice or multi-segment conv1d `[q, k, v]` slices).
    Sharded {
        axis: usize,
        full_size: usize,
        ranges: Vec<PackedStateRange>,
    },
    /// Identical full field stored on every participating shard; canonical merge
    /// reads only from the lowest-ranked shard, and split broadcasts to all targets.
    Replicated,
    /// Opaque field without cross-topology resharing semantics; allowed only on
    /// same-topology 1:1 copies, rejected for cross-topology merge/split/reshard.
    Opaque,
}

/// One typed field packed inside a fixed-byte container (e.g. a packed state pool slot).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedFieldSpec {
    pub field_id: String,
    /// Byte offset inside the packed physical container (excluding container padding).
    pub container_offset: usize,
    /// Local tensor shape held by this shard (contiguous row-major).
    pub local_shape: Vec<usize>,
    /// Element size in bytes (e.g. 1, 2, 4).
    pub element_bytes: usize,
    pub partition: PackedFieldPartition,
}

impl PackedFieldSpec {
    pub fn local_bytes(&self) -> Result<usize, ArenaError> {
        if self.field_id.is_empty()
            || self.field_id.len() > 256
            || self.element_bytes == 0
            || self.local_shape.is_empty()
            || self.local_shape.len() > 16
        {
            return Err(ArenaError::Invalid);
        }
        let elems = product(&self.local_shape)?;
        elems.checked_mul(self.element_bytes).ok_or(ArenaError::Invalid)
    }

    pub fn canonical_shape(&self) -> Result<Vec<usize>, ArenaError> {
        let _ = self.local_bytes()?;
        match &self.partition {
            PackedFieldPartition::Sharded {
                axis,
                full_size,
                ranges,
            } => {
                if *axis >= self.local_shape.len()
                    || *full_size == 0
                    || ranges.is_empty()
                    || ranges.len() > 256
                {
                    return Err(ArenaError::Invalid);
                }
                let mut total = 0usize;
                let mut sorted = Vec::with_capacity(ranges.len());
                for range in ranges {
                    if range.length == 0 {
                        return Err(ArenaError::Invalid);
                    }
                    let end = range
                        .start
                        .checked_add(range.length)
                        .filter(|&end| end <= *full_size)
                        .ok_or(ArenaError::Invalid)?;
                    total = total.checked_add(range.length).ok_or(ArenaError::Invalid)?;
                    sorted.push((range.start, end));
                }
                sorted.sort_unstable();
                if total != self.local_shape[*axis]
                    || sorted.windows(2).any(|pair| pair[0].1 > pair[1].0)
                {
                    return Err(ArenaError::Invalid);
                }
                let mut shape = self.local_shape.clone();
                shape[*axis] = *full_size;
                product(&shape)?;
                Ok(shape)
            }
            PackedFieldPartition::Replicated | PackedFieldPartition::Opaque => {
                Ok(self.local_shape.clone())
            }
        }
    }

    pub fn canonical_bytes(&self) -> Result<usize, ArenaError> {
        let shape = self.canonical_shape()?;
        product(&shape)?
            .checked_mul(self.element_bytes)
            .ok_or(ArenaError::Invalid)
    }

    /// Project this shard's local contiguous field bytes into canonical byte spans.
    /// Returns `(local_offset_in_container, canonical_offset_in_field, bytes)`.
    pub fn project_to_canonical_runs(&self) -> Result<Vec<(usize, usize, usize)>, ArenaError> {
        let local_bytes = self.local_bytes()?;
        match &self.partition {
            PackedFieldPartition::Replicated => Ok(vec![(self.container_offset, 0, local_bytes)]),
            PackedFieldPartition::Opaque => Err(ArenaError::Invalid),
            PackedFieldPartition::Sharded {
                axis,
                full_size,
                ranges,
            } => {
                let _ = self.canonical_shape()?;
                let outer = product(&self.local_shape[..*axis])?;
                let inner_bytes = product(&self.local_shape[*axis + 1..])?
                    .checked_mul(self.element_bytes)
                    .filter(|&n| n > 0)
                    .ok_or(ArenaError::Invalid)?;
                if outer.checked_mul(ranges.len()).is_none_or(|n| n > 65_536) {
                    return Err(ArenaError::Invalid);
                }
                let mut runs: Vec<(usize, usize, usize)> = Vec::new();
                let mut local_cursor = self.container_offset;
                for row in 0..outer {
                    for range in ranges {
                        let canonical_offset = row
                            .checked_mul(*full_size)
                            .and_then(|n| n.checked_add(range.start))
                            .and_then(|n| n.checked_mul(inner_bytes))
                            .ok_or(ArenaError::Invalid)?;
                        let bytes = range
                            .length
                            .checked_mul(inner_bytes)
                            .ok_or(ArenaError::Invalid)?;
                        if let Some(last) = runs.last_mut().filter(|last| {
                            last.0.checked_add(last.2) == Some(local_cursor)
                                && last.1.checked_add(last.2) == Some(canonical_offset)
                        }) {
                            last.2 = last.2.checked_add(bytes).ok_or(ArenaError::Invalid)?;
                        } else {
                            runs.push((local_cursor, canonical_offset, bytes));
                        }
                        local_cursor = local_cursor
                            .checked_add(bytes)
                            .ok_or(ArenaError::Invalid)?;
                    }
                }
                Ok(runs)
            }
        }
    }
}

/// Complete manifest of one shard's packed container (e.g. one `state_sub_page`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedContainerManifest {
    pub rank: u32,
    /// Physical fixed-byte size of the container (including trailing padding).
    pub container_bytes: usize,
    /// Tight packed payload prefix excluding trailing padding.
    pub payload_bytes: usize,
    pub fields: Vec<PackedFieldSpec>,
}

impl PackedContainerManifest {
    pub fn validate(&self) -> Result<(), ArenaError> {
        if self.container_bytes == 0 || self.payload_bytes > self.container_bytes {
            return Err(ArenaError::Invalid);
        }
        let mut seen = BTreeSet::new();
        let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(self.fields.len());
        for field in &self.fields {
            if !seen.insert(field.field_id.as_str()) {
                return Err(ArenaError::Invalid);
            }
            let bytes = field.local_bytes()?;
            let _ = field.canonical_shape()?;
            let end = field
                .container_offset
                .checked_add(bytes)
                .ok_or(ArenaError::Invalid)?;
            if end > self.payload_bytes {
                return Err(ArenaError::Invalid);
            }
            intervals.push((field.container_offset, end));
        }
        intervals.sort_unstable();
        if intervals.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(ArenaError::Invalid);
        }
        Ok(())
    }

    /// Pack a sequence of fields contiguously with `field_align_bytes` alignment
    /// into a fixed `container_bytes` slot.
    pub fn pack(
        rank: u32,
        container_bytes: usize,
        field_align_bytes: usize,
        raw_fields: Vec<(String, Vec<usize>, usize, PackedFieldPartition)>,
    ) -> Result<Self, ArenaError> {
        if field_align_bytes == 0 || !field_align_bytes.is_power_of_two() {
            return Err(ArenaError::Invalid);
        }
        let mask = field_align_bytes - 1;
        let mut offset = 0usize;
        let mut fields = Vec::with_capacity(raw_fields.len());
        for (field_id, local_shape, element_bytes, partition) in raw_fields {
            offset = offset.checked_add(mask).ok_or(ArenaError::Invalid)? & !mask;
            let spec = PackedFieldSpec {
                field_id,
                container_offset: offset,
                local_shape,
                element_bytes,
                partition,
            };
            let bytes = spec.local_bytes()?;
            offset = offset.checked_add(bytes).ok_or(ArenaError::Invalid)?;
            fields.push(spec);
        }
        let manifest = Self {
            rank,
            container_bytes,
            payload_bytes: offset,
            fields,
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

/// One coalesced byte-copy operation between a source shard container and a
/// destination shard (or canonical) container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedCopyRun {
    pub src_rank: u32,
    pub src_offset: usize,
    pub dst_rank: u32,
    pub dst_offset: usize,
    pub bytes: usize,
}

/// Compiled copy plan transforming packed shard containers into canonical or
/// re-sharded containers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedTransformPlan {
    pub same_topology_fast_path: bool,
    pub total_copy_bytes: usize,
    pub runs: Vec<PackedCopyRun>,
}

/// Build the canonical (unsharded, rank 0) packed container layout derived from
/// a complete set of source shard manifests, validating exact disjoint coverage.
pub fn derive_canonical_manifest(
    sources: &[PackedContainerManifest],
    field_align_bytes: usize,
    container_align_bytes: usize,
) -> Result<PackedContainerManifest, ArenaError> {
    if sources.is_empty()
        || field_align_bytes == 0
        || !field_align_bytes.is_power_of_two()
        || container_align_bytes == 0
        || !container_align_bytes.is_power_of_two()
    {
        return Err(ArenaError::Invalid);
    }
    let canonical_fields = validate_shard_group_coverage(sources, true)?;
    let fmask = field_align_bytes - 1;
    let cmask = container_align_bytes - 1;
    let mut offset = 0usize;
    let mut fields = Vec::with_capacity(canonical_fields.len());
    for (field_id, (shape, element_bytes, _)) in canonical_fields {
        offset = offset.checked_add(fmask).ok_or(ArenaError::Invalid)? & !fmask;
        let bytes = product(&shape)?
            .checked_mul(element_bytes)
            .ok_or(ArenaError::Invalid)?;
        fields.push(PackedFieldSpec {
            field_id,
            container_offset: offset,
            local_shape: shape,
            element_bytes,
            partition: PackedFieldPartition::Replicated,
        });
        offset = offset.checked_add(bytes).ok_or(ArenaError::Invalid)?;
    }
    let container_bytes = if offset == 0 {
        container_align_bytes
    } else {
        offset.checked_add(cmask).ok_or(ArenaError::Invalid)? & !cmask
    };
    let manifest = PackedContainerManifest {
        rank: 0,
        container_bytes,
        payload_bytes: offset,
        fields,
    };
    manifest.validate()?;
    Ok(manifest)
}

/// Compile a generic byte-copy plan from `sources` (e.g. TP-N GPU shards or a
/// single CPU canonical container) to `targets` (e.g. CPU canonical container
/// or TP-M GPU shards).
pub fn plan_packed_transform(
    sources: &[PackedContainerManifest],
    targets: &[PackedContainerManifest],
) -> Result<PackedTransformPlan, ArenaError> {
    if sources.is_empty() || targets.is_empty() {
        return Err(ArenaError::Invalid);
    }
    for manifest in sources.iter().chain(targets.iter()) {
        manifest.validate()?;
    }

    if sources.len() == targets.len()
        && sources.iter().zip(targets.iter()).all(|(src, dst)| {
            src.rank == dst.rank
                && src.payload_bytes == dst.payload_bytes
                && src.fields == dst.fields
        })
    {
        let mut runs = Vec::with_capacity(sources.len());
        let mut total = 0usize;
        for src in sources {
            if src.payload_bytes > 0 {
                runs.push(PackedCopyRun {
                    src_rank: src.rank,
                    src_offset: 0,
                    dst_rank: src.rank,
                    dst_offset: 0,
                    bytes: src.payload_bytes,
                });
                total = total
                    .checked_add(src.payload_bytes)
                    .ok_or(ArenaError::Invalid)?;
            }
        }
        return Ok(PackedTransformPlan {
            same_topology_fast_path: true,
            total_copy_bytes: total,
            runs,
        });
    }

    let src_canonical = validate_shard_group_coverage(sources, true)?;
    let dst_canonical = validate_shard_group_coverage(targets, false)?;
    if src_canonical.len() != dst_canonical.len() {
        return Err(ArenaError::Invalid);
    }
    for (field_id, (src_shape, src_elem, _)) in &src_canonical {
        let Some((dst_shape, dst_elem, _)) = dst_canonical.get(field_id) else {
            return Err(ArenaError::Invalid);
        };
        if src_shape != dst_shape || src_elem != dst_elem {
            return Err(ArenaError::Invalid);
        }
    }

    let mut runs: Vec<PackedCopyRun> = Vec::new();
    for (field_id, (_, _, src_runs)) in &src_canonical {
        let (_, _, dst_runs) = &dst_canonical[field_id];
        for &(dst_rank, dst_off, dst_canon_start, dst_len) in dst_runs {
            let dst_canon_end = dst_canon_start + dst_len;
            let mut covered = 0usize;
            for &(src_rank, src_off, src_canon_start, src_len) in src_runs {
                let src_canon_end = src_canon_start + src_len;
                let start = dst_canon_start.max(src_canon_start);
                let stop = dst_canon_end.min(src_canon_end);
                if start < stop {
                    let bytes = stop - start;
                    let s_off = src_off + (start - src_canon_start);
                    let d_off = dst_off + (start - dst_canon_start);
                    push_coalesced(&mut runs, src_rank, s_off, dst_rank, d_off, bytes)?;
                    covered = covered.checked_add(bytes).ok_or(ArenaError::Invalid)?;
                }
            }
            if covered != dst_len {
                return Err(ArenaError::Invalid);
            }
        }
    }

    let mut total_copy_bytes = 0usize;
    for run in &runs {
        total_copy_bytes = total_copy_bytes
            .checked_add(run.bytes)
            .ok_or(ArenaError::Invalid)?;
    }
    Ok(PackedTransformPlan {
        same_topology_fast_path: false,
        total_copy_bytes,
        runs,
    })
}

/// Execute a compiled `PackedTransformPlan` on host byte buffers (one slice per
/// rank keyed by rank id).
pub fn execute_packed_transform_host(
    plan: &PackedTransformPlan,
    sources: &BTreeMap<u32, &[u8]>,
    targets: &mut BTreeMap<u32, &mut [u8]>,
) -> Result<(), ArenaError> {
    for run in &plan.runs {
        let src = sources.get(&run.src_rank).ok_or(ArenaError::Invalid)?;
        let dst = targets.get_mut(&run.dst_rank).ok_or(ArenaError::Invalid)?;
        let src_end = run
            .src_offset
            .checked_add(run.bytes)
            .ok_or(ArenaError::Invalid)?;
        let dst_end = run
            .dst_offset
            .checked_add(run.bytes)
            .ok_or(ArenaError::Invalid)?;
        if src_end > src.len() || dst_end > dst.len() {
            return Err(ArenaError::Invalid);
        }
        dst[run.dst_offset..dst_end].copy_from_slice(&src[run.src_offset..src_end]);
    }
    Ok(())
}

type CanonicalFieldMap = BTreeMap<String, (Vec<usize>, usize, Vec<(u32, usize, usize, usize)>)>;

fn validate_shard_group_coverage(
    manifests: &[PackedContainerManifest],
    dedup_replicated_owner: bool,
) -> Result<CanonicalFieldMap, ArenaError> {
    let mut ranks = BTreeSet::new();
    let mut by_field: BTreeMap<String, (Vec<usize>, usize, bool, Vec<(u32, usize, usize, usize)>)> =
        BTreeMap::new();
    for manifest in manifests {
        manifest.validate()?;
        if !ranks.insert(manifest.rank) {
            return Err(ArenaError::Invalid);
        }
        for field in &manifest.fields {
            if matches!(field.partition, PackedFieldPartition::Opaque) {
                return Err(ArenaError::Invalid);
            }
            let canon_shape = field.canonical_shape()?;
            let is_replicated = matches!(field.partition, PackedFieldPartition::Replicated);
            let field_runs = field.project_to_canonical_runs()?;
            let entry = by_field
                .entry(field.field_id.clone())
                .or_insert_with(|| (canon_shape.clone(), field.element_bytes, is_replicated, Vec::new()));
            if entry.0 != canon_shape || entry.1 != field.element_bytes || entry.2 != is_replicated {
                return Err(ArenaError::Invalid);
            }
            for (local_off, canon_off, bytes) in field_runs {
                entry.3.push((manifest.rank, local_off, canon_off, bytes));
            }
        }
    }

    let mut out: CanonicalFieldMap = BTreeMap::new();
    for (field_id, (shape, elem_bytes, is_replicated, mut runs)) in by_field {
        let canonical_bytes = product(&shape)?
            .checked_mul(elem_bytes)
            .ok_or(ArenaError::Invalid)?;
        if is_replicated {
            runs.sort_by_key(|r| (r.0, r.2));
            if runs.is_empty() {
                return Err(ArenaError::Invalid);
            }
            if dedup_replicated_owner {
                runs.truncate(1);
            }
            out.insert(field_id, (shape, elem_bytes, runs));
        } else {
            runs.sort_by_key(|r| r.2);
            let mut cursor = 0usize;
            for &(_, _, canon_off, bytes) in &runs {
                if canon_off != cursor {
                    return Err(ArenaError::Invalid);
                }
                cursor = cursor.checked_add(bytes).ok_or(ArenaError::Invalid)?;
            }
            if cursor != canonical_bytes {
                return Err(ArenaError::Invalid);
            }
            out.insert(field_id, (shape, elem_bytes, runs));
        }
    }
    Ok(out)
}

fn push_coalesced(
    runs: &mut Vec<PackedCopyRun>,
    src_rank: u32,
    src_offset: usize,
    dst_rank: u32,
    dst_offset: usize,
    bytes: usize,
) -> Result<(), ArenaError> {
    if let Some(last) = runs.last_mut().filter(|last| {
        last.src_rank == src_rank
            && last.dst_rank == dst_rank
            && last.src_offset.checked_add(last.bytes) == Some(src_offset)
            && last.dst_offset.checked_add(last.bytes) == Some(dst_offset)
    }) {
        last.bytes = last.bytes.checked_add(bytes).ok_or(ArenaError::Invalid)?;
    } else {
        runs.push(PackedCopyRun {
            src_rank,
            src_offset,
            dst_rank,
            dst_offset,
            bytes,
        });
    }
    Ok(())
}

fn product(shape: &[usize]) -> Result<usize, ArenaError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| {
            if dim == 0 {
                Err(ArenaError::Invalid)
            } else {
                acc.checked_mul(dim).ok_or(ArenaError::Invalid)
            }
        })
}

/// Generic grouping policy for packing multiple small state layers (e.g.
/// Linear/SSM `conv_state` / `ssm_state`) into reusable fixed-byte containers
/// while preserving exact per-layer composition metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LinearPackingPolicy {
    /// One container per layer (maximizes layerwise preload granularity).
    PerLayer,
    /// Pack up to `layers_per_group` consecutive layers into each container.
    FixedLayers { layers_per_group: usize },
    /// Greedily pack consecutive layers into each container without exceeding
    /// `max_container_bytes` (and optional `max_layers_per_group`).
    ByteBudget {
        max_container_bytes: usize,
        #[serde(default)]
        max_layers_per_group: Option<usize>,
    },
}

/// One logical layer field submitted to `pack_layered_containers`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayeredFieldInput {
    pub field_id: String,
    pub layer_id: u32,
    pub local_shape: Vec<usize>,
    pub element_bytes: usize,
    pub partition: PackedFieldPartition,
}

/// Self-describing packed container identified by `container_id` and recording
/// the exact ordered set of `layers` plus `manifest` field offsets & partitions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexedPackedContainer {
    pub container_id: String,
    #[serde(default)]
    pub layers: Vec<u32>,
    pub manifest: PackedContainerManifest,
}

/// One coalesced byte-copy run across arbitrary multi-container, multi-rank
/// packed state layouts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupedPackedCopyRun {
    pub src_container_id: String,
    pub src_rank: u32,
    pub src_offset: usize,
    pub dst_container_id: String,
    pub dst_rank: u32,
    pub dst_offset: usize,
    pub bytes: usize,
}

/// Compiled multi-container transform plan supporting cross-TP, cross-PP,
/// cross-layer-grouping, and redundant KVP/CP replica deduplication.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupedPackedTransformPlan {
    pub same_layout_fast_path: bool,
    pub total_copy_bytes: usize,
    pub runs: Vec<GroupedPackedCopyRun>,
    /// Provenance map: each destination `field_id` -> deduplicated source
    /// `container_id`s contributing its bytes.
    pub field_sources: BTreeMap<String, Vec<String>>,
}

fn align_up(value: usize, align: usize) -> Result<usize, ArenaError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(ArenaError::Invalid);
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(ArenaError::Invalid)
}

fn aligned_fields_payload(
    items: &[&LayeredFieldInput],
    field_align_bytes: usize,
) -> Result<usize, ArenaError> {
    let mut offset = 0usize;
    for item in items {
        offset = align_up(offset, field_align_bytes)?;
        let spec = PackedFieldSpec {
            field_id: item.field_id.clone(),
            container_offset: offset,
            local_shape: item.local_shape.clone(),
            element_bytes: item.element_bytes,
            partition: item.partition.clone(),
        };
        let bytes = spec.local_bytes()?;
        offset = offset.checked_add(bytes).ok_or(ArenaError::Invalid)?;
    }
    Ok(offset)
}

/// Pack ordered layered fields into one or more self-describing
/// `IndexedPackedContainer` buckets according to `policy`, preserving exact
/// layer composition and per-field shard partition metadata so any downstream
/// consumer with different TP, PP, or layer-group packing can reassemble
/// complete per-layer states.
pub fn pack_layered_containers(
    rank: u32,
    container_prefix: &str,
    policy: &LinearPackingPolicy,
    fields: &[LayeredFieldInput],
    field_align_bytes: usize,
    container_align_bytes: usize,
) -> Result<Vec<IndexedPackedContainer>, ArenaError> {
    if container_prefix.is_empty()
        || container_prefix.len() > 128
        || fields.is_empty()
        || field_align_bytes == 0
        || !field_align_bytes.is_power_of_two()
        || container_align_bytes == 0
        || !container_align_bytes.is_power_of_two()
    {
        return Err(ArenaError::Invalid);
    }
    // Group fields by `layer_id` in ascending layer order while preserving each
    // layer's internal field order (e.g. `conv_state`, `ssm_state`).
    let mut by_layer: BTreeMap<u32, Vec<&LayeredFieldInput>> = BTreeMap::new();
    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    for item in fields {
        if !seen_ids.insert(item.field_id.as_str()) {
            return Err(ArenaError::Invalid);
        }
        by_layer.entry(item.layer_id).or_default().push(item);
    }
    let ordered_layers: Vec<(u32, Vec<&LayeredFieldInput>)> = by_layer.into_iter().collect();
    let mut buckets: Vec<(Vec<u32>, Vec<&LayeredFieldInput>)> = Vec::new();
    match *policy {
        LinearPackingPolicy::PerLayer => {
            for (layer_id, layer_fields) in ordered_layers {
                buckets.push((vec![layer_id], layer_fields));
            }
        }
        LinearPackingPolicy::FixedLayers { layers_per_group } => {
            if layers_per_group == 0 {
                return Err(ArenaError::Invalid);
            }
            for chunk in ordered_layers.chunks(layers_per_group) {
                let mut layer_ids = Vec::with_capacity(chunk.len());
                let mut group_fields = Vec::new();
                for (lid, lfields) in chunk {
                    layer_ids.push(*lid);
                    group_fields.extend(lfields.iter().copied());
                }
                buckets.push((layer_ids, group_fields));
            }
        }
        LinearPackingPolicy::ByteBudget {
            max_container_bytes,
            max_layers_per_group,
        } => {
            if max_container_bytes == 0 || max_layers_per_group == Some(0) {
                return Err(ArenaError::Invalid);
            }
            let mut cur_layers: Vec<u32> = Vec::new();
            let mut cur_fields: Vec<&LayeredFieldInput> = Vec::new();
            for (lid, lfields) in ordered_layers {
                let single_payload = aligned_fields_payload(&lfields, field_align_bytes)?;
                let single_container = align_up(single_payload.max(1), container_align_bytes)?;
                if !cur_layers.is_empty() {
                    let hit_layer_cap = max_layers_per_group
                        .is_some_and(|cap| cur_layers.len() >= cap);
                    let mut trial = cur_fields.clone();
                    trial.extend(lfields.iter().copied());
                    let trial_payload = aligned_fields_payload(&trial, field_align_bytes)?;
                    let trial_container = align_up(trial_payload.max(1), container_align_bytes)?;
                    if hit_layer_cap || trial_container > max_container_bytes {
                        buckets.push((
                            std::mem::take(&mut cur_layers),
                            std::mem::take(&mut cur_fields),
                        ));
                    }
                }
                // A single layer larger than `max_container_bytes` still gets its
                // own dedicated container rather than failing small-budget packing.
                let _ = single_container;
                cur_layers.push(lid);
                cur_fields.extend(lfields.iter().copied());
            }
            if !cur_layers.is_empty() {
                buckets.push((cur_layers, cur_fields));
            }
        }
    }

    let mut out = Vec::with_capacity(buckets.len());
    for (group_idx, (layers, group_fields)) in buckets.into_iter().enumerate() {
        let payload = aligned_fields_payload(&group_fields, field_align_bytes)?;
        let container_bytes = align_up(payload.max(1), container_align_bytes)?;
        let raw_fields = group_fields
            .into_iter()
            .map(|f| {
                (
                    f.field_id.clone(),
                    f.local_shape.clone(),
                    f.element_bytes,
                    f.partition.clone(),
                )
            })
            .collect();
        let manifest =
            PackedContainerManifest::pack(rank, container_bytes, field_align_bytes, raw_fields)?;
        let container_id = if layers.len() == 1 {
            format!("{container_prefix}.L{}", layers[0])
        } else {
            format!(
                "{container_prefix}.g{group_idx}.L{}-L{}",
                layers[0],
                layers[layers.len() - 1]
            )
        };
        out.push(IndexedPackedContainer {
            container_id,
            layers,
            manifest,
        });
    }
    Ok(out)
}

type GroupedFieldRuns = BTreeMap<
    String,
    (
        Vec<usize>,
        usize,
        bool,
        Vec<(String, u32, usize, usize, usize)>,
    ),
>;

fn collect_grouped_field_coverage(
    containers: &[IndexedPackedContainer],
    dedup_redundant_spans: bool,
) -> Result<GroupedFieldRuns, ArenaError> {
    if containers.is_empty() {
        return Err(ArenaError::Invalid);
    }
    let mut seen_keys: BTreeSet<(&str, u32)> = BTreeSet::new();
    let mut by_field: GroupedFieldRuns = BTreeMap::new();
    for item in containers {
        if item.container_id.is_empty() || item.container_id.len() > 256 {
            return Err(ArenaError::Invalid);
        }
        item.manifest.validate()?;
        if !seen_keys.insert((item.container_id.as_str(), item.manifest.rank)) {
            return Err(ArenaError::Invalid);
        }
        for field in &item.manifest.fields {
            if matches!(field.partition, PackedFieldPartition::Opaque) {
                return Err(ArenaError::Invalid);
            }
            let canon_shape = field.canonical_shape()?;
            let is_replicated = matches!(field.partition, PackedFieldPartition::Replicated);
            let field_runs = field.project_to_canonical_runs()?;
            let entry = by_field.entry(field.field_id.clone()).or_insert_with(|| {
                (
                    canon_shape.clone(),
                    field.element_bytes,
                    is_replicated,
                    Vec::new(),
                )
            });
            if entry.0 != canon_shape || entry.1 != field.element_bytes {
                return Err(ArenaError::Invalid);
            }
            // If one side has `Replicated` (TP=1) and another shard has `Sharded`,
            // keep `is_replicated` true only if all participating descriptors for
            // this side are replicated.
            entry.2 &= is_replicated;
            for (local_off, canon_off, bytes) in field_runs {
                entry.3.push((
                    item.container_id.clone(),
                    item.manifest.rank,
                    local_off,
                    canon_off,
                    bytes,
                ));
            }
        }
    }

    let mut out: GroupedFieldRuns = BTreeMap::new();
    for (field_id, (shape, elem_bytes, is_replicated, mut runs)) in by_field {
        let canonical_bytes = product(&shape)?
            .checked_mul(elem_bytes)
            .ok_or(ArenaError::Invalid)?;
        if runs.is_empty() {
            return Err(ArenaError::Invalid);
        }
        if is_replicated {
            runs.sort_by(|a, b| (a.1, &a.0, a.3).cmp(&(b.1, &b.0, b.3)));
            if dedup_redundant_spans {
                runs.truncate(1);
            }
            out.insert(field_id, (shape, elem_bytes, true, runs));
        } else if dedup_redundant_spans {
            // Multiple redundant replicas (e.g. `kvp_replica_size > 1` or CP
            // replicas) may expose identical `(canon_off, bytes)` spans on
            // different ranks/containers. Sort deterministically by
            // `(canon_off, rank, container_id)` and deduplicate exact-duplicate
            // spans while rejecting partial overlaps or gaps.
            runs.sort_by(|a, b| {
                (a.3, std::cmp::Reverse(a.4), a.1, &a.0)
                    .cmp(&(b.3, std::cmp::Reverse(b.4), b.1, &b.0))
            });
            let mut deduped: Vec<(String, u32, usize, usize, usize)> = Vec::new();
            let mut cursor = 0usize;
            for run in runs {
                let canon_off = run.3;
                let bytes = run.4;
                if let Some(prev) = deduped.last() {
                    if prev.3 == canon_off && prev.4 == bytes {
                        continue;
                    }
                }
                if canon_off < cursor {
                    // Already covered by a strictly wider or earlier shard run?
                    if canon_off.checked_add(bytes).is_some_and(|end| end <= cursor) {
                        continue;
                    }
                    return Err(ArenaError::Invalid);
                }
                if canon_off != cursor {
                    return Err(ArenaError::Invalid);
                }
                cursor = cursor.checked_add(bytes).ok_or(ArenaError::Invalid)?;
                deduped.push(run);
            }
            if cursor != canonical_bytes {
                return Err(ArenaError::Invalid);
            }
            out.insert(field_id, (shape, elem_bytes, false, deduped));
        } else {
            // Target side: every canonical byte in `[0..canonical_bytes)` must be
            // covered at least once (redundant destination replicas like KVP=2
            // or replicated CP targets are allowed to receive identical spans).
            runs.sort_by(|a, b| (a.3, a.1, &a.0).cmp(&(b.3, b.1, &b.0)));
            let mut covered_end = 0usize;
            for run in &runs {
                if run.3 > covered_end {
                    return Err(ArenaError::Invalid);
                }
                let end = run.3.checked_add(run.4).ok_or(ArenaError::Invalid)?;
                covered_end = covered_end.max(end);
            }
            if covered_end != canonical_bytes {
                return Err(ArenaError::Invalid);
            }
            out.insert(field_id, (shape, elem_bytes, false, runs));
        }
    }
    Ok(out)
}

fn push_grouped_coalesced(
    runs: &mut Vec<GroupedPackedCopyRun>,
    src_container_id: &str,
    src_rank: u32,
    src_offset: usize,
    dst_container_id: &str,
    dst_rank: u32,
    dst_offset: usize,
    bytes: usize,
) -> Result<(), ArenaError> {
    if let Some(last) = runs.last_mut().filter(|last| {
        last.src_container_id == src_container_id
            && last.src_rank == src_rank
            && last.dst_container_id == dst_container_id
            && last.dst_rank == dst_rank
            && last.src_offset.checked_add(last.bytes) == Some(src_offset)
            && last.dst_offset.checked_add(last.bytes) == Some(dst_offset)
    }) {
        last.bytes = last.bytes.checked_add(bytes).ok_or(ArenaError::Invalid)?;
    } else {
        runs.push(GroupedPackedCopyRun {
            src_container_id: src_container_id.to_owned(),
            src_rank,
            src_offset,
            dst_container_id: dst_container_id.to_owned(),
            dst_rank,
            dst_offset,
            bytes,
        });
    }
    Ok(())
}

/// Compile a generic multi-container byte-copy plan transforming arbitrary
/// source layer-group containers × source `linear_tp` shards into arbitrary
/// destination layer-group containers × destination `linear_tp` shards.
///
/// Supports:
/// - Identical container-to-container fast path (contiguous `[0..payload_bytes)`),
/// - Arbitrary re-bucketing (`PerLayer` <-> `FixedLayers` <-> `ByteBudget` <-> all-layers),
/// - Arbitrary `linear_tp` resharding (`TP-N <-> TP-M` & canonical `TP-1`),
/// - Redundant KVP/CP replica deduplication on sources & broadcast on targets,
/// - Pipeline-Parallel (`PP`) layer-subset extraction when `allow_target_subset == true`.
pub fn plan_grouped_packed_transform(
    sources: &[IndexedPackedContainer],
    targets: &[IndexedPackedContainer],
    allow_target_subset: bool,
) -> Result<GroupedPackedTransformPlan, ArenaError> {
    if sources.is_empty() || targets.is_empty() {
        return Err(ArenaError::Invalid);
    }
    for item in sources.iter().chain(targets.iter()) {
        if item.container_id.is_empty() || item.container_id.len() > 256 {
            return Err(ArenaError::Invalid);
        }
        item.manifest.validate()?;
    }

    // Fast path: exact 1:1 matching containers & shard layouts (including Opaque).
    let mut src_by_key: BTreeMap<(&str, u32), &IndexedPackedContainer> = BTreeMap::new();
    for s in sources {
        if src_by_key.insert((s.container_id.as_str(), s.manifest.rank), s).is_some() {
            return Err(ArenaError::Invalid);
        }
    }
    let mut dst_seen: BTreeSet<(&str, u32)> = BTreeSet::new();
    for t in targets {
        if !dst_seen.insert((t.container_id.as_str(), t.manifest.rank)) {
            return Err(ArenaError::Invalid);
        }
    }
    let fast_eligible = (allow_target_subset || sources.len() == targets.len())
        && targets.iter().all(|t| {
            src_by_key
                .get(&(t.container_id.as_str(), t.manifest.rank))
                .is_some_and(|s| {
                    s.manifest.payload_bytes == t.manifest.payload_bytes
                        && s.manifest.fields == t.manifest.fields
                })
        });
    if fast_eligible {
        let mut runs = Vec::with_capacity(targets.len());
        let mut field_sources: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut total = 0usize;
        for t in targets {
            if t.manifest.payload_bytes > 0 {
                runs.push(GroupedPackedCopyRun {
                    src_container_id: t.container_id.clone(),
                    src_rank: t.manifest.rank,
                    src_offset: 0,
                    dst_container_id: t.container_id.clone(),
                    dst_rank: t.manifest.rank,
                    dst_offset: 0,
                    bytes: t.manifest.payload_bytes,
                });
                total = total
                    .checked_add(t.manifest.payload_bytes)
                    .ok_or(ArenaError::Invalid)?;
            }
            for f in &t.manifest.fields {
                let list = field_sources.entry(f.field_id.clone()).or_default();
                if !list.contains(&t.container_id) {
                    list.push(t.container_id.clone());
                }
            }
        }
        return Ok(GroupedPackedTransformPlan {
            same_layout_fast_path: true,
            total_copy_bytes: total,
            runs,
            field_sources,
        });
    }

    let src_canonical = collect_grouped_field_coverage(sources, true)?;
    let dst_canonical = collect_grouped_field_coverage(targets, false)?;
    if !allow_target_subset && src_canonical.len() != dst_canonical.len() {
        return Err(ArenaError::Invalid);
    }
    for (field_id, (dst_shape, dst_elem, _, _)) in &dst_canonical {
        let Some((src_shape, src_elem, _, _)) = src_canonical.get(field_id) else {
            return Err(ArenaError::Invalid);
        };
        if src_shape != dst_shape || src_elem != dst_elem {
            return Err(ArenaError::Invalid);
        }
    }

    let mut runs: Vec<GroupedPackedCopyRun> = Vec::new();
    let mut field_sources: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (field_id, (_, _, _, dst_runs)) in &dst_canonical {
        let (_, _, _, src_runs) = &src_canonical[field_id];
        let mut contributing: BTreeSet<String> = BTreeSet::new();
        for (dst_cid, dst_rank, dst_off, dst_canon_start, dst_len) in dst_runs {
            let dst_canon_end = dst_canon_start
                .checked_add(*dst_len)
                .ok_or(ArenaError::Invalid)?;
            let mut covered = 0usize;
            for (src_cid, src_rank, src_off, src_canon_start, src_len) in src_runs {
                let src_canon_end = src_canon_start
                    .checked_add(*src_len)
                    .ok_or(ArenaError::Invalid)?;
                let start = (*dst_canon_start).max(*src_canon_start);
                let stop = dst_canon_end.min(src_canon_end);
                if start < stop {
                    let bytes = stop - start;
                    let s_off = src_off + (start - *src_canon_start);
                    let d_off = dst_off + (start - *dst_canon_start);
                    push_grouped_coalesced(
                        &mut runs,
                        src_cid,
                        *src_rank,
                        s_off,
                        dst_cid,
                        *dst_rank,
                        d_off,
                        bytes,
                    )?;
                    contributing.insert(src_cid.clone());
                    covered = covered.checked_add(bytes).ok_or(ArenaError::Invalid)?;
                }
            }
            if covered != *dst_len {
                return Err(ArenaError::Invalid);
            }
        }
        field_sources.insert(field_id.clone(), contributing.into_iter().collect());
    }

    let mut total_copy_bytes = 0usize;
    for run in &runs {
        total_copy_bytes = total_copy_bytes
            .checked_add(run.bytes)
            .ok_or(ArenaError::Invalid)?;
    }
    Ok(GroupedPackedTransformPlan {
        same_layout_fast_path: false,
        total_copy_bytes,
        runs,
        field_sources,
    })
}

/// Execute a compiled `GroupedPackedTransformPlan` on host byte buffers keyed
/// by `(container_id, rank)`.
pub fn execute_grouped_packed_transform_host(
    plan: &GroupedPackedTransformPlan,
    sources: &BTreeMap<(String, u32), &[u8]>,
    targets: &mut BTreeMap<(String, u32), &mut [u8]>,
) -> Result<(), ArenaError> {
    for run in &plan.runs {
        let src = sources
            .get(&(run.src_container_id.clone(), run.src_rank))
            .ok_or(ArenaError::Invalid)?;
        let dst = targets
            .get_mut(&(run.dst_container_id.clone(), run.dst_rank))
            .ok_or(ArenaError::Invalid)?;
        let src_end = run
            .src_offset
            .checked_add(run.bytes)
            .ok_or(ArenaError::Invalid)?;
        let dst_end = run
            .dst_offset
            .checked_add(run.bytes)
            .ok_or(ArenaError::Invalid)?;
        if src_end > src.len() || dst_end > dst.len() {
            return Err(ArenaError::Invalid);
        }
        dst[run.dst_offset..dst_end].copy_from_slice(&src[run.src_offset..src_end]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tp_manifests(tp_size: usize, container_bytes: usize) -> Vec<PackedContainerManifest> {
        let mut manifests = Vec::with_capacity(tp_size);
        let q_per = 4 / tp_size;
        let k_per = 4 / tp_size;
        let v_per = 8 / tp_size;
        let head_per = 8 / tp_size;
        for rank in 0..tp_size {
            let fields = vec![
                (
                    "layer.0.temporal".into(),
                    vec![head_per, 2],
                    2,
                    PackedFieldPartition::Sharded {
                        axis: 0,
                        full_size: 8,
                        ranges: vec![PackedStateRange {
                            start: rank * head_per,
                            length: head_per,
                        }],
                    },
                ),
                (
                    "layer.0.conv".into(),
                    vec![q_per + k_per + v_per, 3],
                    2,
                    PackedFieldPartition::Sharded {
                        axis: 0,
                        full_size: 16,
                        ranges: vec![
                            PackedStateRange {
                                start: rank * q_per,
                                length: q_per,
                            },
                            PackedStateRange {
                                start: 4 + rank * k_per,
                                length: k_per,
                            },
                            PackedStateRange {
                                start: 8 + rank * v_per,
                                length: v_per,
                            },
                        ],
                    },
                ),
                (
                    "layer.0.aux".into(),
                    vec![4],
                    4,
                    PackedFieldPartition::Replicated,
                ),
            ];
            manifests.push(
                PackedContainerManifest::pack(rank as u32, container_bytes, 16, fields).unwrap(),
            );
        }
        manifests
    }

    #[test]
    fn packed_tp2_to_canonical_and_back_to_tp4_is_bit_exact() {
        let tp2 = make_tp_manifests(2, 512);
        let tp4 = make_tp_manifests(4, 256);
        let canonical = derive_canonical_manifest(&tp2, 16, 64).unwrap();

        let mut canonical_ref = vec![0u8; canonical.container_bytes];
        for (i, byte) in canonical_ref[..canonical.payload_bytes].iter_mut().enumerate() {
            *byte = ((i * 37 + 11) & 0xff) as u8;
        }

        let split_tp2 = plan_packed_transform(std::slice::from_ref(&canonical), &tp2).unwrap();
        assert!(!split_tp2.same_topology_fast_path);
        let mut tp2_bufs: Vec<Vec<u8>> = tp2.iter().map(|m| vec![0xAAu8; m.container_bytes]).collect();
        {
            let mut src_map = BTreeMap::new();
            src_map.insert(0u32, canonical_ref.as_slice());
            let mut dst_map: BTreeMap<u32, &mut [u8]> = tp2_bufs
                .iter_mut()
                .enumerate()
                .map(|(r, buf)| (r as u32, buf.as_mut_slice()))
                .collect();
            execute_packed_transform_host(&split_tp2, &src_map, &mut dst_map).unwrap();
        }
        for (m, buf) in tp2.iter().zip(&tp2_bufs) {
            assert!(buf[m.payload_bytes..].iter().all(|&b| b == 0xAA));
        }

        let merge_tp2 = plan_packed_transform(&tp2, std::slice::from_ref(&canonical)).unwrap();
        let mut merged_canon = vec![0u8; canonical.container_bytes];
        {
            let src_map: BTreeMap<u32, &[u8]> = tp2_bufs
                .iter()
                .enumerate()
                .map(|(r, buf)| (r as u32, buf.as_slice()))
                .collect();
            let mut dst_map = BTreeMap::new();
            dst_map.insert(0u32, merged_canon.as_mut_slice());
            execute_packed_transform_host(&merge_tp2, &src_map, &mut dst_map).unwrap();
        }
        assert_eq!(
            &merged_canon[..canonical.payload_bytes],
            &canonical_ref[..canonical.payload_bytes]
        );

        let direct_tp2_to_tp4 = plan_packed_transform(&tp2, &tp4).unwrap();
        let split_tp4 = plan_packed_transform(std::slice::from_ref(&canonical), &tp4).unwrap();
        let mut tp4_direct: Vec<Vec<u8>> = tp4.iter().map(|m| vec![0u8; m.container_bytes]).collect();
        let mut tp4_via_canon: Vec<Vec<u8>> = tp4.iter().map(|m| vec![0u8; m.container_bytes]).collect();
        {
            let src_map: BTreeMap<u32, &[u8]> = tp2_bufs
                .iter()
                .enumerate()
                .map(|(r, buf)| (r as u32, buf.as_slice()))
                .collect();
            let mut dst_map: BTreeMap<u32, &mut [u8]> = tp4_direct
                .iter_mut()
                .enumerate()
                .map(|(r, buf)| (r as u32, buf.as_mut_slice()))
                .collect();
            execute_packed_transform_host(&direct_tp2_to_tp4, &src_map, &mut dst_map).unwrap();
        }
        {
            let mut src_map = BTreeMap::new();
            src_map.insert(0u32, canonical_ref.as_slice());
            let mut dst_map: BTreeMap<u32, &mut [u8]> = tp4_via_canon
                .iter_mut()
                .enumerate()
                .map(|(r, buf)| (r as u32, buf.as_mut_slice()))
                .collect();
            execute_packed_transform_host(&split_tp4, &src_map, &mut dst_map).unwrap();
        }
        assert_eq!(tp4_direct, tp4_via_canon);
    }

    #[test]
    fn same_topology_uses_fast_path_even_for_opaque_fields_and_rejects_cross_topology_opaque() {
        let opaque_tp2: Vec<_> = (0..2u32)
            .map(|rank| {
                PackedContainerManifest::pack(
                    rank,
                    256,
                    16,
                    vec![("opaque".into(), vec![8, 4], 2, PackedFieldPartition::Opaque)],
                )
                .unwrap()
            })
            .collect();
        let fast = plan_packed_transform(&opaque_tp2, &opaque_tp2).unwrap();
        assert!(fast.same_topology_fast_path);
        assert_eq!(fast.runs.len(), 2);
        assert_eq!(fast.runs[0].bytes, 64);

        let opaque_tp1 = vec![PackedContainerManifest::pack(
            0,
            256,
            16,
            vec![("opaque".into(), vec![16, 4], 2, PackedFieldPartition::Opaque)],
        )
        .unwrap()];
        assert!(plan_packed_transform(&opaque_tp2, &opaque_tp1).is_err());
    }

    #[test]
    fn layered_packing_and_grouped_transform_roundtrip_across_tp_grouping_kvp_redundancy_and_pp() {
        let make_rank_fields = |tp_rank: usize, tp_size: usize, layers: &[u32]| -> Vec<LayeredFieldInput> {
            let mut out = Vec::new();
            let total_heads = 8usize;
            let local_heads = total_heads / tp_size;
            for &lid in layers {
                out.push(LayeredFieldInput {
                    field_id: format!("layer.{lid}.ssm"),
                    layer_id: lid,
                    local_shape: vec![local_heads, 4],
                    element_bytes: 2,
                    partition: PackedFieldPartition::Sharded {
                        axis: 0,
                        full_size: total_heads,
                        ranges: vec![PackedStateRange {
                            start: tp_rank * local_heads,
                            length: local_heads,
                        }],
                    },
                });
                out.push(LayeredFieldInput {
                    field_id: format!("layer.{lid}.conv"),
                    layer_id: lid,
                    local_shape: vec![2, 4],
                    element_bytes: 2,
                    partition: PackedFieldPartition::Replicated,
                });
            }
            out
        };

        let all_layers = [0u32, 1, 2, 3, 4, 5];
        // Canonical TP=1, PerLayer (6 containers) filled with deterministic ground-truth bytes.
        let canonical_per_layer = pack_layered_containers(
            0,
            "canon",
            &LinearPackingPolicy::PerLayer,
            &make_rank_fields(0, 1, &all_layers),
            16,
            64,
        )
        .unwrap();
        assert_eq!(canonical_per_layer.len(), 6);
        let mut canon_bufs: BTreeMap<(String, u32), Vec<u8>> = BTreeMap::new();
        for (idx, item) in canonical_per_layer.iter().enumerate() {
            let mut buf = vec![0u8; item.manifest.container_bytes];
            for (b_idx, b) in buf[..item.manifest.payload_bytes].iter_mut().enumerate() {
                *b = ((idx * 37 + b_idx * 13 + 7) % 251) as u8;
            }
            canon_bufs.insert((item.container_id.clone(), item.manifest.rank), buf);
        }

        // Producer: Linear TP=2, ByteBudget packing small layers together (3 containers x 2 ranks = 6).
        // Each layer has 4*4*2 + 2*4*2 = 32 + 16 = 48 B -> 2 layers = 96 B <= 128 B container.
        let mut src_tp2_grouped = Vec::new();
        for r in 0..2usize {
            let packed = pack_layered_containers(
                r as u32,
                "prefill_lin",
                &LinearPackingPolicy::ByteBudget {
                    max_container_bytes: 128,
                    max_layers_per_group: None,
                },
                &make_rank_fields(r, 2, &all_layers),
                16,
                64,
            )
            .unwrap();
            assert_eq!(packed.len(), 3, "6 small layers under 128B budget must pack into 3 groups of 2 layers");
            assert_eq!(packed[0].layers, vec![0, 1]);
            assert_eq!(packed[1].layers, vec![2, 3]);
            assert_eq!(packed[2].layers, vec![4, 5]);
            src_tp2_grouped.extend(packed);
        }
        let split_to_tp2 = plan_grouped_packed_transform(&canonical_per_layer, &src_tp2_grouped, false).unwrap();
        assert!(!split_to_tp2.same_layout_fast_path);
        let mut src_bufs: BTreeMap<(String, u32), Vec<u8>> = src_tp2_grouped
            .iter()
            .map(|c| ((c.container_id.clone(), c.manifest.rank), vec![0u8; c.manifest.container_bytes]))
            .collect();
        {
            let s_ref: BTreeMap<_, &[u8]> = canon_bufs.iter().map(|(k, v)| (k.clone(), v.as_slice())).collect();
            let mut d_ref: BTreeMap<_, &mut [u8]> = src_bufs.iter_mut().map(|(k, v)| (k.clone(), v.as_mut_slice())).collect();
            execute_grouped_packed_transform_host(&split_to_tp2, &s_ref, &mut d_ref).unwrap();
        }

        // Add 2x redundant KVP/CP replica of the producer (ranks 2, 3 holding identical TP=2 shards).
        let mut src_with_redundancy = src_tp2_grouped.clone();
        let mut src_redundant_bufs = src_bufs.clone();
        for item in &src_tp2_grouped {
            let mut dup = item.clone();
            dup.manifest.rank += 2;
            let bytes = src_bufs[&(item.container_id.clone(), item.manifest.rank)].clone();
            src_redundant_bufs.insert((dup.container_id.clone(), dup.manifest.rank), bytes);
            src_with_redundancy.push(dup);
        }

        // Consumer: Linear TP=4, FixedLayers(3) (2 containers x 4 ranks), AND PP stage 1 subset (layers [3, 4, 5]).
        let mut dst_tp4_pp1 = Vec::new();
        for r in 0..4usize {
            let packed = pack_layered_containers(
                r as u32,
                "decode_pp1",
                &LinearPackingPolicy::FixedLayers { layers_per_group: 3 },
                &make_rank_fields(r, 4, &[3, 4, 5]),
                16,
                64,
            )
            .unwrap();
            assert_eq!(packed.len(), 1);
            assert_eq!(packed[0].layers, vec![3, 4, 5]);
            dst_tp4_pp1.extend(packed);
        }
        // Reject subset when `allow_target_subset == false`.
        assert!(plan_grouped_packed_transform(&src_with_redundancy, &dst_tp4_pp1, false).is_err());
        let cross_plan = plan_grouped_packed_transform(&src_with_redundancy, &dst_tp4_pp1, true).unwrap();
        assert!(!cross_plan.same_layout_fast_path);
        assert!(cross_plan.runs.iter().all(|run| run.src_rank < 2), "must deduplicate redundant KVP/CP replicas deterministically");
        assert_eq!(cross_plan.field_sources["layer.3.ssm"], vec!["prefill_lin.g1.L2-L3"]);
        assert_eq!(cross_plan.field_sources["layer.4.ssm"], vec!["prefill_lin.g2.L4-L5"]);
        let mut dst_bufs: BTreeMap<(String, u32), Vec<u8>> = dst_tp4_pp1
            .iter()
            .map(|c| ((c.container_id.clone(), c.manifest.rank), vec![0u8; c.manifest.container_bytes]))
            .collect();
        {
            let s_ref: BTreeMap<_, &[u8]> = src_redundant_bufs.iter().map(|(k, v)| (k.clone(), v.as_slice())).collect();
            let mut d_ref: BTreeMap<_, &mut [u8]> = dst_bufs.iter_mut().map(|(k, v)| (k.clone(), v.as_mut_slice())).collect();
            execute_grouped_packed_transform_host(&cross_plan, &s_ref, &mut d_ref).unwrap();
        }

        // Reassemble back into canonical per-layer [3, 4, 5] and assert bit-exact equality!
        let canon_pp1: Vec<_> = canonical_per_layer[3..6].to_vec();
        let gather = plan_grouped_packed_transform(&dst_tp4_pp1, &canon_pp1, false).unwrap();
        let mut recovered: BTreeMap<(String, u32), Vec<u8>> = canon_pp1
            .iter()
            .map(|c| ((c.container_id.clone(), c.manifest.rank), vec![0u8; c.manifest.container_bytes]))
            .collect();
        {
            let s_ref: BTreeMap<_, &[u8]> = dst_bufs.iter().map(|(k, v)| (k.clone(), v.as_slice())).collect();
            let mut d_ref: BTreeMap<_, &mut [u8]> = recovered.iter_mut().map(|(k, v)| (k.clone(), v.as_mut_slice())).collect();
            execute_grouped_packed_transform_host(&gather, &s_ref, &mut d_ref).unwrap();
        }
        for item in &canon_pp1 {
            let key = (item.container_id.clone(), item.manifest.rank);
            assert_eq!(
                &recovered[&key][..item.manifest.payload_bytes],
                &canon_bufs[&key][..item.manifest.payload_bytes],
                "bit-exact roundtrip failed for {}",
                item.container_id
            );
        }
    }
}
