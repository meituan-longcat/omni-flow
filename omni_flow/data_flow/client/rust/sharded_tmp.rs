//! Centralized Data Flow multi-device tmp-buffer placement, sharding, padding,
//! `key + part` cache-key generation, and local-slice gather planning.
//!
//! Single source of truth consumed by both Data Flow native resource materializers
//! (inbound graph edges & forward inputs) and Compute Flow consumers (SGLang,
//! TokenSpeed, Diffusion). Holds no MM authority or device pointers.
use crate::{
    tmp_param::TensorSpec,
    types::{DataFlowError, Result},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::ops::Range;

fn invalid(message: &str) -> DataFlowError {
    DataFlowError::Invalid(message.into())
}

/// Default minimum tensor size (4 MiB) before splitting across multiple GPUs.
/// Smaller tensors stay intact on the least-used GPU pool to avoid N-way
/// RPC/RDMA/IPC overhead. Override via `OMNI_FLOW_SHARDED_TMP_MIN_BYTES` (0 = always shard).
pub const DEFAULT_SHARDED_TMP_MIN_BYTES: usize = 4 * 1024 * 1024;

/// Centralized policy governing multi-device tmp placement, optional padding,
/// and `key + part` local tmp-cache reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardedTmpPolicy {
    /// Minimum byte size to split across multiple accelerator pools.
    pub min_sharded_bytes: usize,
    /// Pad every shard along axis 0 to equal `ceil(total_rows / n_shards)` rows.
    pub pad_to_even: bool,
    /// Optional per-shard physical row alignment multiple (`>= 1`).
    pub row_align: usize,
    /// Whether receiver-side `key + part` tmp cache lookup/publish is enabled.
    pub cache_enabled: bool,
}

impl Default for ShardedTmpPolicy {
    fn default() -> Self {
        Self {
            min_sharded_bytes: DEFAULT_SHARDED_TMP_MIN_BYTES,
            pad_to_even: false,
            row_align: 1,
            cache_enabled: true,
        }
    }
}

impl ShardedTmpPolicy {
    pub fn from_env() -> Self {
        let mut policy = Self::default();
        if let Ok(raw) = std::env::var("OMNI_FLOW_SHARDED_TMP_MIN_BYTES") {
            if let Ok(bytes) = raw.trim().parse::<usize>() {
                policy.min_sharded_bytes = bytes;
            }
        }
        if let Ok(raw) = std::env::var("OMNI_FLOW_SHARDED_TMP_PAD_EVEN") {
            policy.pad_to_even = matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            );
        }
        if let Ok(raw) = std::env::var("OMNI_FLOW_SHARDED_TMP_ROW_ALIGN") {
            if let Ok(align) = raw.trim().parse::<usize>() {
                policy.row_align = align.max(1);
            }
        }
        if let Ok(raw) = std::env::var("OMNI_FLOW_SHARDED_TMP_CACHE") {
            policy.cache_enabled = !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            );
        }
        policy
    }
}

/// Live headroom snapshot for one local accelerator tmp pool (used for
/// least-used single-GPU fallback on small tensors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePoolHeadroom {
    pub device: String,
    pub free_bytes: usize,
    pub capacity_bytes: usize,
}

/// Adaptive placement decision for a tensor targeting one or more devices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementDecision {
    SingleDevice { device: String },
    Sharded { shards: Vec<TmpShardPlan> },
}

/// Logical slice of a single tensor sharded onto one target GPU tmp device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TmpShardPlan {
    pub shard_index: usize,
    pub device: String,
    /// Logical row range `[row_start, row_end)` along axis 0.
    pub row_start: usize,
    pub row_end: usize,
    /// Physical row count allocated on `device` (`>= row_end - row_start`).
    #[serde(default)]
    pub padded_rows: usize,
    /// Trailing zero-padding rows (`padded_rows - (row_end - row_start)`).
    #[serde(default)]
    pub pad_rows: usize,
    /// Byte offset and byte length within the contiguous source tensor.
    pub byte_offset: usize,
    pub byte_len: usize,
    /// Physical allocated byte length (`padded_rows * row_bytes`).
    #[serde(default)]
    pub padded_byte_len: usize,
    /// Contiguous spec of the valid logical rows `(valid_rows, *tail)`.
    pub shard_spec: TensorSpec,
}

impl TmpShardPlan {
    pub fn valid_rows(&self) -> usize {
        self.row_end.saturating_sub(self.row_start)
    }

    /// Contiguous spec for the physical buffer including any trailing pad rows.
    pub fn padded_spec(&self) -> TensorSpec {
        let rows = self.padded_rows.max(self.valid_rows());
        let mut shape = self.shard_spec.shape.clone();
        if let Some(first) = shape.first_mut() {
            *first = rows;
        }
        TensorSpec::contiguous(self.shard_spec.dtype, shape)
    }
}

/// One read slice required to reassemble a requested logical range `[start, end)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TmpShardReadSlice {
    pub shard_index: usize,
    pub source_device: String,
    /// Row range within the shard `[local_row_start, local_row_end)`.
    pub local_row_start: usize,
    pub local_row_end: usize,
    /// Row offset where this slice lands inside the destination buffer `[dst_row_start, dst_row_end)`.
    pub dst_row_start: usize,
    pub dst_row_end: usize,
    /// Byte offset inside the shard buffer and byte length to copy.
    pub src_byte_offset: usize,
    pub dst_byte_offset: usize,
    pub byte_len: usize,
}

/// Compute the byte stride of a single row along axis 0 for a dense tensor.
pub fn row_bytes(spec: &TensorSpec) -> Result<usize> {
    if !spec.is_contiguous()? {
        return Err(invalid("sharded tmp tensor must be contiguous"));
    }
    if spec.shape.is_empty() {
        return Err(invalid("sharded tmp tensor requires at least 1 dimension"));
    }
    let tail_elems = spec.shape[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| invalid("sharded tmp row element overflow"))?;
    tail_elems
        .checked_mul(spec.element_bytes())
        .ok_or_else(|| invalid("sharded tmp row byte overflow"))
}

/// Evenly partition `spec` along axis 0 across `target_devices`.
///
/// - If `target_devices` is empty, returns an error.
/// - Empty shards (when `rows < target_devices.len()`) are omitted so no zero-row
///   allocations are created on unused ranks.
/// - Preserves exact row order and covers `[0, rows)` without gaps or overlap.
pub fn plan_even_row_shards(
    spec: &TensorSpec,
    target_devices: &[String],
) -> Result<Vec<TmpShardPlan>> {
    plan_even_row_shards_with_options(spec, target_devices, false, 1)
}

/// Partition `spec` along axis 0 across `target_devices` with optional even-row
/// padding (`pad_to_even`) and per-shard row alignment (`row_align`).
///
/// Valid logical rows remain exact in `[row_start, row_end)`; trailing pad rows
/// (`pad_rows`) are zero-filled in the physical shard allocation and never
/// exposed to range readers.
pub fn plan_even_row_shards_with_options(
    spec: &TensorSpec,
    target_devices: &[String],
    pad_to_even: bool,
    row_align: usize,
) -> Result<Vec<TmpShardPlan>> {
    if target_devices.is_empty() {
        return Err(invalid("sharded tmp plan requires at least one target device"));
    }
    let align = row_align.max(1);
    let stride_bytes = row_bytes(spec)?;
    let total_rows = spec.shape[0];
    if total_rows == 0 {
        return Ok(Vec::new());
    }
    let n = target_devices.len();
    let base = total_rows / n;
    let rem = total_rows % n;
    let uniform_rows = if pad_to_even {
        total_rows.div_ceil(n).div_ceil(align).checked_mul(align)
            .ok_or_else(|| invalid("sharded tmp padded row overflow"))?
    } else {
        0
    };
    let mut shards = Vec::with_capacity(n.min(total_rows));
    let mut cursor = 0usize;
    for (idx, device) in target_devices.iter().enumerate() {
        let count = base + usize::from(idx < rem);
        if count == 0 {
            continue;
        }
        let row_start = cursor;
        let row_end = cursor
            .checked_add(count)
            .ok_or_else(|| invalid("sharded tmp row range overflow"))?;
        let padded_rows = if pad_to_even {
            uniform_rows.max(count)
        } else {
            count
                .div_ceil(align)
                .checked_mul(align)
                .ok_or_else(|| invalid("sharded tmp aligned row overflow"))?
        };
        let pad_rows = padded_rows - count;
        let byte_offset = row_start
            .checked_mul(stride_bytes)
            .and_then(|v| v.checked_add(spec.offset))
            .ok_or_else(|| invalid("sharded tmp byte offset overflow"))?;
        let byte_len = count
            .checked_mul(stride_bytes)
            .ok_or_else(|| invalid("sharded tmp byte length overflow"))?;
        let padded_byte_len = padded_rows
            .checked_mul(stride_bytes)
            .ok_or_else(|| invalid("sharded tmp padded byte length overflow"))?;
        let mut shard_shape = spec.shape.clone();
        shard_shape[0] = count;
        shards.push(TmpShardPlan {
            shard_index: shards.len(),
            device: device.clone(),
            row_start,
            row_end,
            padded_rows,
            pad_rows,
            byte_offset,
            byte_len,
            padded_byte_len,
            shard_spec: TensorSpec::contiguous(spec.dtype, shard_shape),
        });
        cursor = row_end;
    }
    Ok(shards)
}

/// Pick the device with the most available free bytes (ties broken deterministically
/// by device order) for small tensors that do not warrant N-way sharding.
pub fn choose_least_used_device(headroom: &[DevicePoolHeadroom]) -> Option<String> {
    headroom
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.free_bytes.cmp(&b.free_bytes).then_with(|| ib.cmp(ia)))
        .map(|(_, entry)| entry.device.clone())
}

/// Priority-0 fast path: if the source tensor already resides on the same local
/// MM endpoint/epoch AND its pool maps to one of the current role's allowed
/// target devices, return that resident device for immediate zero-copy aliasing
/// (skipping PoolUsage queries, cross-card cache probes, and re-sharding).
pub fn resolve_local_role_reuse_device(
    same_local_mm: bool,
    source_pool: Option<&str>,
    role_target_pools: &[(String, String)],
) -> Option<String> {
    if !same_local_mm {
        return None;
    }
    let pool = source_pool.filter(|p| !p.is_empty())?;
    role_target_pools
        .iter()
        .find(|(_, target_pool)| target_pool == pool)
        .map(|(device, _)| device.clone())
}

/// Whether `spec` qualifies for axis-0 multi-accelerator sharding across
/// `target_devices` under `policy` (pure local check, no RPC).
pub fn should_shard_across_devices(
    spec: &TensorSpec,
    target_devices: &[String],
    policy: &ShardedTmpPolicy,
) -> Result<bool> {
    let multi_accel = target_devices.len() > 1
        && (target_devices.iter().all(|d| d.starts_with("cuda:"))
            || target_devices.iter().all(|d| d.starts_with("npu:")));
    if !multi_accel {
        return Ok(false);
    }
    let total_bytes = spec.byte_len()?;
    let total_rows = spec.shape.first().copied().unwrap_or(0);
    Ok(total_rows >= 2 && total_bytes >= policy.min_sharded_bytes && spec.is_contiguous()?)
}

/// Unified adaptive placement chooser:
/// - Single device or CPU -> `SingleDevice`
/// - Multi-GPU + `spec.byte_len() >= policy.min_sharded_bytes` + `rows >= 2` -> `Sharded`
/// - Multi-GPU + small tensor -> `SingleDevice` on the least-used GPU pool
pub fn choose_placement(
    spec: &TensorSpec,
    target_devices: &[String],
    headroom: &[DevicePoolHeadroom],
    policy: &ShardedTmpPolicy,
) -> Result<PlacementDecision> {
    if target_devices.is_empty() {
        return Err(invalid("placement requires at least one target device"));
    }
    if should_shard_across_devices(spec, target_devices, policy)? {
        let shards = plan_even_row_shards_with_options(
            spec,
            target_devices,
            policy.pad_to_even,
            policy.row_align,
        )?;
        if shards.len() > 1 {
            return Ok(PlacementDecision::Sharded { shards });
        }
    }
    let multi_accel = target_devices.len() > 1
        && (target_devices.iter().all(|d| d.starts_with("cuda:"))
            || target_devices.iter().all(|d| d.starts_with("npu:")));
    if !multi_accel {
        return Ok(PlacementDecision::SingleDevice {
            device: target_devices[0].clone(),
        });
    }
    let chosen = choose_least_used_device(headroom).unwrap_or_else(|| target_devices[0].clone());
    Ok(PlacementDecision::SingleDevice { device: chosen })
}

fn normalize_cache_base_key(base_key: &str) -> Result<String> {
    let trimmed = base_key.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(invalid("tmp cache base key must be non-empty without NUL bytes"));
    }
    if trimmed.len() <= 200 {
        return Ok(trimmed.to_owned());
    }
    let digest = Sha256::digest(trimmed.as_bytes());
    let mut hex = String::with_capacity(7 + 64);
    hex.push_str("sha256:");
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Canonical `key + part` cache key for one sharded tmp part on a node-wide MM cache.
/// Encodes part index, shard count, logical row range, padded row count, and target
/// pool/device so concurrent shards never overwrite each other in `TmpParams.cache`
/// and topology/padding changes never alias stale bytes.
pub fn sharded_tmp_cache_key(
    base_key: &str,
    shard_index: usize,
    num_shards: usize,
    row_start: usize,
    row_end: usize,
    padded_rows: usize,
    pool_or_device: &str,
) -> Result<String> {
    if num_shards == 0 || shard_index >= num_shards || row_end < row_start || pool_or_device.is_empty() {
        return Err(invalid("invalid sharded tmp cache key parameters"));
    }
    let norm = normalize_cache_base_key(base_key)?;
    let key = format!(
        "{norm}:part:{shard_index}/{num_shards}:{row_start}-{row_end}:p{padded_rows}:{pool_or_device}"
    );
    if key.len() > 512 {
        return Err(invalid("sharded tmp cache key exceeds 512-byte MM limit"));
    }
    Ok(key)
}

/// Canonical device-agnostic cache key for an unsharded whole tensor on the node's MM
/// (small-tensor least-used placement hits any GPU pool already holding the tensor).
pub fn whole_tmp_cache_key(base_key: &str, spec: &TensorSpec) -> Result<String> {
    let norm = normalize_cache_base_key(base_key)?;
    let dims = spec
        .shape
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("x");
    let key = format!("{norm}:whole:{dims}:{:?}", spec.dtype);
    if key.len() > 512 {
        return Err(invalid("whole tmp cache key exceeds 512-byte MM limit"));
    }
    Ok(key)
}

/// Compute the ordered list of shard copies needed to assemble logical `range`
/// (`[range.start, range.end)`) into a contiguous destination buffer.
pub fn plan_gather_slices(
    shards: &[TmpShardPlan],
    range: Range<usize>,
    stride_bytes: usize,
) -> Result<Vec<TmpShardReadSlice>> {
    if range.start > range.end {
        return Err(invalid("invalid sharded tmp read range"));
    }
    if range.start == range.end {
        return Ok(Vec::new());
    }
    let mut slices = Vec::new();
    let mut covered = range.start;
    for shard in shards {
        if shard.row_end <= range.start || shard.row_start >= range.end {
            continue;
        }
        let left = shard.row_start.max(range.start);
        let right = shard.row_end.min(range.end);
        if left != covered {
            return Err(invalid("sharded tmp layout has a gap or unsorted shards"));
        }
        let count = right - left;
        let local_row_start = left - shard.row_start;
        let local_row_end = right - shard.row_start;
        let dst_row_start = left - range.start;
        let dst_row_end = right - range.start;
        let src_byte_offset = local_row_start
            .checked_mul(stride_bytes)
            .ok_or_else(|| invalid("sharded tmp src byte offset overflow"))?;
        let dst_byte_offset = dst_row_start
            .checked_mul(stride_bytes)
            .ok_or_else(|| invalid("sharded tmp dst byte offset overflow"))?;
        let byte_len = count
            .checked_mul(stride_bytes)
            .ok_or_else(|| invalid("sharded tmp slice byte length overflow"))?;
        slices.push(TmpShardReadSlice {
            shard_index: shard.shard_index,
            source_device: shard.device.clone(),
            local_row_start,
            local_row_end,
            dst_row_start,
            dst_row_end,
            src_byte_offset,
            dst_byte_offset,
            byte_len,
        });
        covered = right;
    }
    if covered != range.end {
        return Err(invalid("sharded tmp read range exceeds available shards"));
    }
    Ok(slices)
}

pub const SHARDED_TMP_META_VERSION: u32 = 1;

/// Self-describing mapping entry for one sharded tmp part so upstream/downstream
/// callers know exact shard-to-row/device/pool/cache_key correspondence when
/// reading or stitching slices.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardedTmpShardMeta {
    pub shard_index: usize,
    pub device: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    pub row_start: usize,
    pub row_end: usize,
    pub valid_rows: usize,
    pub padded_rows: usize,
    pub pad_rows: usize,
}

/// Canonical mapping metadata describing how a logical tensor is partitioned
/// across a role's tmp pools along axis 0, enabling exact slice/full stitching.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardedTmpMeta {
    pub version: u32,
    pub shape: Vec<usize>,
    pub dtype: crate::weight_share::Dtype,
    pub axis: usize,
    pub total_rows: usize,
    pub row_bytes: usize,
    pub num_shards: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_cache_key: Option<String>,
    pub shards: Vec<ShardedTmpShardMeta>,
}

impl ShardedTmpMeta {
    pub fn new(
        shape: Vec<usize>,
        dtype: crate::weight_share::Dtype,
        base_cache_key: Option<String>,
        shards: Vec<ShardedTmpShardMeta>,
    ) -> Result<Self> {
        let spec = TensorSpec::contiguous(dtype, shape.clone());
        let stride = row_bytes(&spec)?;
        let total_rows = shape.first().copied().unwrap_or(0);
        let num_shards = shards.len();
        let meta = Self {
            version: SHARDED_TMP_META_VERSION,
            shape,
            dtype,
            axis: 0,
            total_rows,
            row_bytes: stride,
            num_shards,
            base_cache_key,
            shards,
        };
        meta.validate()?;
        Ok(meta)
    }

    pub fn validate(&self) -> Result<()> {
        if self.version != SHARDED_TMP_META_VERSION || self.axis != 0 {
            return Err(invalid("unsupported sharded tmp metadata version or axis"));
        }
        if self.shards.len() != self.num_shards {
            return Err(invalid("sharded tmp metadata shard count mismatch"));
        }
        let mut cursor = 0usize;
        for (expected_idx, shard) in self.shards.iter().enumerate() {
            if shard.shard_index != expected_idx
                || shard.row_start != cursor
                || shard.row_end <= shard.row_start
            {
                return Err(invalid("sharded tmp metadata shards must be contiguous and ordered"));
            }
            let valid = shard.row_end - shard.row_start;
            if shard.valid_rows != valid
                || shard.padded_rows < valid
                || shard.pad_rows != shard.padded_rows - valid
            {
                return Err(invalid("sharded tmp metadata shard row/padding bounds mismatch"));
            }
            cursor = shard.row_end;
        }
        if cursor != self.total_rows {
            return Err(invalid("sharded tmp metadata shards do not cover total_rows"));
        }
        Ok(())
    }

    /// Plan exact shard slices needed to stitch logical `[range.start, range.end)`.
    pub fn plan_gather(&self, range: Range<usize>) -> Result<Vec<TmpShardReadSlice>> {
        self.validate()?;
        if range.end > self.total_rows {
            return Err(invalid("sharded tmp read range exceeds total_rows"));
        }
        let plans: Vec<TmpShardPlan> = self
            .shards
            .iter()
            .map(|shard| {
                let mut shard_shape = self.shape.clone();
                if let Some(first) = shard_shape.first_mut() {
                    *first = shard.valid_rows;
                }
                TmpShardPlan {
                    shard_index: shard.shard_index,
                    device: shard.device.clone(),
                    row_start: shard.row_start,
                    row_end: shard.row_end,
                    padded_rows: shard.padded_rows,
                    pad_rows: shard.pad_rows,
                    byte_offset: shard.row_start.saturating_mul(self.row_bytes),
                    byte_len: shard.valid_rows.saturating_mul(self.row_bytes),
                    padded_byte_len: shard.padded_rows.saturating_mul(self.row_bytes),
                    shard_spec: TensorSpec::contiguous(self.dtype, shard_shape),
                }
            })
            .collect();
        plan_gather_slices(&plans, range, self.row_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_share::Dtype;

    #[test]
    fn even_sharding_splits_rows_and_gathers_subrange_across_ranks() {
        let spec = TensorSpec::contiguous(Dtype::Bf16, vec![10, 4]);
        let devices = vec![
            "cuda:0".into(),
            "cuda:1".into(),
            "cuda:2".into(),
            "cuda:3".into(),
        ];
        let shards = plan_even_row_shards(&spec, &devices).unwrap();
        // 10 rows across 4 ranks -> [3, 3, 2, 2]
        assert_eq!(shards.len(), 4);
        assert_eq!(
            shards.iter().map(|s| (s.row_start, s.row_end, s.device.as_str())).collect::<Vec<_>>(),
            vec![
                (0, 3, "cuda:0"),
                (3, 6, "cuda:1"),
                (6, 8, "cuda:2"),
                (8, 10, "cuda:3"),
            ]
        );
        let stride = row_bytes(&spec).unwrap();
        assert_eq!(stride, 8);
        // Gather rows [2, 9): spans all 4 shards
        let slices = plan_gather_slices(&shards, 2..9, stride).unwrap();
        assert_eq!(slices.len(), 4);
        assert_eq!(slices[0].local_row_start, 2);
        assert_eq!(slices[0].local_row_end, 3);
        assert_eq!(slices[0].dst_row_start, 0);
        assert_eq!(slices[0].dst_row_end, 1);
        assert_eq!(slices[0].byte_len, 8);
        assert_eq!(slices[3].local_row_start, 0);
        assert_eq!(slices[3].local_row_end, 1);
        assert_eq!(slices[3].dst_row_start, 6);
        assert_eq!(slices[3].dst_row_end, 7);
        assert_eq!(slices[3].dst_byte_offset, 48);
    }

    #[test]
    fn fewer_rows_than_ranks_omits_empty_shards() {
        let spec = TensorSpec::contiguous(Dtype::F32, vec![2, 3]);
        let devices = vec!["cuda:0".into(), "cuda:1".into(), "cuda:2".into(), "cuda:3".into()];
        let shards = plan_even_row_shards(&spec, &devices).unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].device, "cuda:0");
        assert_eq!(shards[1].device, "cuda:1");
    }

    #[test]
    fn gather_rejects_out_of_bounds_or_gapped_shards() {
        let spec = TensorSpec::contiguous(Dtype::F32, vec![4, 2]);
        let mut shards = plan_even_row_shards(&spec, &["cuda:0".into(), "cuda:1".into()]).unwrap();
        let stride = row_bytes(&spec).unwrap();
        assert!(plan_gather_slices(&shards, 0..5, stride).is_err());
        shards[1].row_start = 3;
        assert!(plan_gather_slices(&shards, 0..4, stride).is_err());
    }

    #[test]
    fn even_padding_and_alignment_preserve_exact_logical_gather() {
        let spec = TensorSpec::contiguous(Dtype::Bf16, vec![10, 4]);
        let devices = vec![
            "cuda:0".into(),
            "cuda:1".into(),
            "cuda:2".into(),
            "cuda:3".into(),
        ];
        let shards = plan_even_row_shards_with_options(&spec, &devices, true, 1).unwrap();
        assert_eq!(shards.len(), 4);
        // Valid rows: [3, 3, 2, 2], padded rows: [3, 3, 3, 3]
        assert_eq!(
            shards.iter().map(|s| (s.valid_rows(), s.padded_rows, s.pad_rows)).collect::<Vec<_>>(),
            vec![(3, 3, 0), (3, 3, 0), (2, 3, 1), (2, 3, 1)]
        );
        let stride = row_bytes(&spec).unwrap();
        let slices = plan_gather_slices(&shards, 0..10, stride).unwrap();
        assert_eq!(slices.iter().map(|s| s.local_row_end - s.local_row_start).sum::<usize>(), 10);
        // Requesting past logical rows (into pad rows) is rejected.
        assert!(plan_gather_slices(&shards, 0..11, stride).is_err());
    }

    #[test]
    fn adaptive_placement_shards_large_and_picks_least_used_for_small() {
        let devices = vec!["cuda:0".into(), "cuda:1".into(), "cuda:2".into(), "cuda:3".into()];
        let headroom = vec![
            DevicePoolHeadroom { device: "cuda:0".into(), free_bytes: 100, capacity_bytes: 1000 },
            DevicePoolHeadroom { device: "cuda:1".into(), free_bytes: 900, capacity_bytes: 1000 },
            DevicePoolHeadroom { device: "cuda:2".into(), free_bytes: 500, capacity_bytes: 1000 },
            DevicePoolHeadroom { device: "cuda:3".into(), free_bytes: 900, capacity_bytes: 1000 },
        ];
        let policy = ShardedTmpPolicy { min_sharded_bytes: 1024, ..Default::default() };
        // Small tensor (64 bytes < 1024) picks least-used cuda:1 (deterministic tie-break over cuda:3).
        let small = TensorSpec::contiguous(Dtype::F32, vec![4, 4]);
        assert_eq!(
            choose_placement(&small, &devices, &headroom, &policy).unwrap(),
            PlacementDecision::SingleDevice { device: "cuda:1".into() }
        );
        // Large tensor (2048 bytes >= 1024) shards across all 4 GPUs.
        let large = TensorSpec::contiguous(Dtype::F32, vec![16, 32]);
        match choose_placement(&large, &devices, &headroom, &policy).unwrap() {
            PlacementDecision::Sharded { shards } => assert_eq!(shards.len(), 4),
            other => panic!("expected sharded placement, got {other:?}"),
        }
    }

    #[test]
    fn sharded_cache_keys_isolate_parts_pools_and_hash_long_keys() {
        let k0 = sharded_tmp_cache_key("img-abc", 0, 4, 0, 3, 3, "gpu-0-tmp").unwrap();
        let k1 = sharded_tmp_cache_key("img-abc", 1, 4, 3, 6, 3, "gpu-1-tmp").unwrap();
        let k0_2way = sharded_tmp_cache_key("img-abc", 0, 2, 0, 3, 3, "gpu-0-tmp").unwrap();
        assert_ne!(k0, k1);
        assert_ne!(k0, k0_2way);
        let long_base = "x".repeat(600);
        let hashed = sharded_tmp_cache_key(&long_base, 0, 4, 0, 10, 10, "gpu-0-tmp").unwrap();
        assert!(hashed.starts_with("sha256:"));
        assert!(hashed.len() <= 512);
    }

    #[test]
    fn sharded_tmp_meta_round_trips_validates_and_plans_gather() {
        let spec = TensorSpec::contiguous(Dtype::Bf16, vec![10, 4]);
        let devices = vec!["cuda:0".into(), "cuda:1".into(), "cuda:2".into(), "cuda:3".into()];
        let shards = plan_even_row_shards_with_options(&spec, &devices, true, 4).unwrap();
        let meta_shards = shards
            .iter()
            .map(|s| ShardedTmpShardMeta {
                shard_index: s.shard_index,
                device: s.device.clone(),
                pool: Some(format!("gpu-{}-tmp", s.shard_index)),
                name: Some(format!("shard-{}", s.shard_index)),
                cache_key: Some(
                    sharded_tmp_cache_key(
                        "vision:abc",
                        s.shard_index,
                        shards.len(),
                        s.row_start,
                        s.row_end,
                        s.padded_rows,
                        &format!("gpu-{}-tmp", s.shard_index),
                    )
                    .unwrap(),
                ),
                row_start: s.row_start,
                row_end: s.row_end,
                valid_rows: s.valid_rows(),
                padded_rows: s.padded_rows,
                pad_rows: s.pad_rows,
            })
            .collect();
        let meta = ShardedTmpMeta::new(vec![10, 4], Dtype::Bf16, Some("vision:abc".into()), meta_shards).unwrap();
        assert_eq!(meta.version, SHARDED_TMP_META_VERSION);
        assert_eq!(meta.total_rows, 10);
        assert_eq!(meta.row_bytes, 8);
        assert_eq!(meta.num_shards, 4);
        let encoded = serde_json::to_string(&meta).unwrap();
        let decoded: ShardedTmpMeta = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, meta);
        let slices = decoded.plan_gather(2..9).unwrap();
        assert_eq!(slices.len(), 4);
        assert_eq!(slices[0].local_row_start, 2);
        assert_eq!(slices[0].local_row_end, 3);
        assert!(decoded.plan_gather(0..11).is_err());
    }

    #[test]
    fn local_role_reuse_has_highest_priority_and_respects_role_card_scope() {
        let role_pools = vec![
            ("cuda:0".into(), "gpu2-tmp".into()),
            ("cuda:1".into(), "gpu3-tmp".into()),
        ];
        // Same local MM + pool inside this role's assigned cards -> immediate reuse on exact card.
        assert_eq!(
            resolve_local_role_reuse_device(true, Some("gpu3-tmp"), &role_pools),
            Some("cuda:1".into())
        );
        // Same local MM, but pool belongs to ANOTHER role on the host -> must not reuse directly.
        assert_eq!(
            resolve_local_role_reuse_device(true, Some("gpu0-tmp"), &role_pools),
            None
        );
        // Remote node with coincidentally identical pool name -> must not reuse directly.
        assert_eq!(
            resolve_local_role_reuse_device(false, Some("gpu3-tmp"), &role_pools),
            None
        );
    }
}
