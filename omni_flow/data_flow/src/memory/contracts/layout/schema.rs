use crate::core::contract::ContractError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub type Digest = [u8; 32];

/// Storage scalar, not a numeric conversion policy. Packed quantized resources
/// must register their actual typed leaves; unknown dtypes never become bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    Bool, U8, I8, U16, I16, U32, I32, U64, I64,
    F16, Bf16, F32, F64, C64, C128,
    F8E4m3fn, F8E5m2, F8E4m3fnuz, F8E5m2fnuz,
}

impl DType {
    pub fn bytes(self) -> u64 {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4m3fn | Self::F8E5m2
                | Self::F8E4m3fnuz | Self::F8E5m2fnuz => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 | Self::C64 => 8,
            Self::C128 => 16,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSchema {
    pub page_size: u64,
    pub mid_shape: Vec<u64>,
    pub post_shape: Vec<u64>,
    pub dtype: DType,
    pub dummy_prefix_rows: u64,
    /// None means no sliding window; zero is invalid, not an alias for None.
    pub sliding_window: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Atom {
    pub sub: Vec<String>,
    pub slice: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Codec {
    /// Contiguous [*sub, T, *mid, *slice, *post]. Sub-components are adjacent
    /// blocks, matching concatenated per-component page storage, not rank order.
    L1Block {},
    /// Contiguous dense page whose internal byte layout interleaves layers,
    /// fields, or aliased state lanes outside the token axis `T`, so partial-
    /// page transfers must copy the full physical page rather than a prefix.
    OpaqueBlock {},
    /// Contiguous [atom, 1, prod(mid), T, prod(post)], explicit physical order.
    Universal { atom_order: Vec<Atom> },
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutSpec {
    pub version: u32,
    pub sub_axes: Vec<Vec<String>>,
    pub slice_axes: Vec<Vec<String>>,
    pub tensor: TensorSchema,
    pub codec: Codec,
}

#[derive(Clone, Copy, Debug)]
pub struct LayoutLimits {
    /// Total descriptor atoms, including replicas, per plan.
    pub max_atoms: usize,
    pub max_shards: usize,
    pub max_page_bytes: u64,
    /// Bounds CPU work/descriptor expansion, not a resource wait timeout.
    pub max_copy_steps: u64,
    pub max_batch_pages: usize,
    pub max_batch_bytes: u64,
}

impl LayoutLimits {
    pub fn validate(self) -> Result<(), ContractError> {
        if self.max_atoms == 0 || self.max_shards == 0 || self.max_page_bytes == 0
            || self.max_copy_steps == 0 || self.max_batch_pages == 0 || self.max_batch_bytes == 0 {
            return Err(ContractError("zero layout limit"));
        }
        Ok(())
    }
}

/// Validated immutable schema. Deserializing LayoutSpec does not produce this
/// type; compile is mandatory before selecting views or planning any copy.
#[derive(Clone, Debug)]
pub struct Layout {
    pub(super) spec: LayoutSpec,
    pub(super) positions: BTreeMap<Atom, (u64, u64)>,
    pub(super) mid: u64,
    pub(super) post_bytes: u64,
    slices: u64,
    bytes: u64,
    digest: Digest,
    semantic_digest: Digest,
}

pub(super) fn digest<T: Serialize>(domain: &[u8], value: &T) -> Digest {
    // All values here are structs, ordered tuples/vectors/maps and integers.
    // The versioned domain freezes this canonical encoding; no process hash,
    // floats, display formatting, or ambiguous delimiter-joined labels.
    let encoded = serde_json::to_vec(value).expect("typed layout serialization");
    let mut hash = blake3::Hasher::new();
    hash.update(domain);
    hash.update(&encoded);
    *hash.finalize().as_bytes()
}

fn product(shape: &[u64]) -> Result<u64, ContractError> {
    if shape.len() > 16 || shape.contains(&0) { return Err(ContractError("invalid tensor shape")); }
    shape.iter().try_fold(1u64, |n, dim| n.checked_mul(*dim).ok_or(ContractError("tensor size overflow")))
}

fn axis_count(axes: &[Vec<String>], limit: usize) -> Result<usize, ContractError> {
    if axes.len() > 16 { return Err(ContractError("too many label axes")); }
    let mut count = 1usize;
    for axis in axes {
        if axis.is_empty() || axis.len() > limit || axis.iter().any(|label| label.is_empty()
            || label.len() > 256 || label.contains('\0'))
            || axis.iter().collect::<BTreeSet<_>>().len() != axis.len() {
            return Err(ContractError("invalid or duplicate axis label"));
        }
        count = count.checked_mul(axis.len()).filter(|n| *n <= limit)
            .ok_or(ContractError("layout atom budget exceeded"))?;
    }
    Ok(count)
}

fn cartesian(axes: &[Vec<String>]) -> Vec<Vec<String>> {
    let mut tuples = vec![Vec::new()];
    for axis in axes {
        tuples = tuples.iter().flat_map(|tuple| axis.iter().map(move |label| {
            let mut next = tuple.clone(); next.push(label.clone()); next
        })).collect();
    }
    tuples
}

impl LayoutSpec {
    pub fn compile(&self, limits: LayoutLimits) -> Result<Layout, ContractError> {
        limits.validate()?;
        if self.version != 2 || self.tensor.page_size == 0 || self.tensor.sliding_window == Some(0) {
            return Err(ContractError("invalid layout version or page/window size"));
        }
        let subs = axis_count(&self.sub_axes, limits.max_atoms)?;
        let slices = axis_count(&self.slice_axes, limits.max_atoms)?;
        let atoms = subs.checked_mul(slices).filter(|n| *n <= limits.max_atoms)
            .ok_or(ContractError("layout atom budget exceeded"))?;
        let mid = product(&self.tensor.mid_shape)?;
        let post_bytes = product(&self.tensor.post_shape)?.checked_mul(self.tensor.dtype.bytes())
            .ok_or(ContractError("tensor byte size overflow"))?;
        let bytes = (atoms as u64).checked_mul(self.tensor.page_size).and_then(|n| n.checked_mul(mid))
            .and_then(|n| n.checked_mul(post_bytes)).filter(|n| *n <= limits.max_page_bytes && usize::try_from(*n).is_ok())
            .ok_or(ContractError("layout byte budget exceeded"))?;
        // Check bounds before any Cartesian expansion or canonical encoding.
        let mut positions = BTreeMap::new();
        let slice_tuples = cartesian(&self.slice_axes);
        for (sub_index, sub) in cartesian(&self.sub_axes).into_iter().enumerate() {
            for (slice_index, slice) in slice_tuples.iter().enumerate() {
                positions.insert(Atom { sub: sub.clone(), slice: slice.clone() }, (sub_index as u64, slice_index as u64));
            }
        }
        if let Codec::Universal { atom_order } = &self.codec {
            if atom_order.len() != atoms || atom_order.iter().collect::<BTreeSet<_>>().len() != atoms
                || atom_order.iter().any(|atom| !positions.contains_key(atom)) {
                return Err(ContractError("universal codec must exactly cover layout atoms"));
            }
            for (index, atom) in atom_order.iter().enumerate() { positions.insert(atom.clone(), (index as u64, 0)); }
        }
        let semantic_digest = digest(b"omni.layout.semantic.v2\0", &(&self.tensor, positions.keys().collect::<Vec<_>>()));
        Ok(Layout { spec: self.clone(), positions, mid, post_bytes, slices: slices as u64, bytes,
            digest: digest(b"omni.layout.physical.v2\0", self), semantic_digest })
    }
}

/// Canonical interpreter family for a registered `LayoutSpec`.
///
/// Meta Server only indexes logical pages (`page_id`) and associates each
/// physical pool with an immutable `layout_id`. Consumers resolve `layout_id`
/// once into one of these compact interpreter variants to project or
/// extract their local slice without storing per-subpage metadata in Meta.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum LayoutInterpreterKind {
    /// Contiguous logical page (`[*sub, T, *mid, *slice, *post]`).
    DensePage { page_tokens: u64 },
    /// Explicit universal atom-ordered layout.
    UniversalPage { page_tokens: u64 },
}

impl Layout {
    pub fn bytes(&self) -> u64 { self.bytes }
    pub fn physical_token_rows(&self) -> u64 { self.spec.tensor.page_size }
    pub fn digest(&self) -> Digest { self.digest }
    pub fn semantic_digest(&self) -> Digest { self.semantic_digest }

    /// Classify this compiled layout into its canonical page interpreter.
    pub fn interpreter_kind(&self) -> LayoutInterpreterKind {
        let page_tokens = self.spec.tensor.page_size;
        match self.spec.codec {
            Codec::L1Block {} | Codec::OpaqueBlock {} => LayoutInterpreterKind::DensePage { page_tokens },
            Codec::Universal { .. } => LayoutInterpreterKind::UniversalPage { page_tokens },
        }
    }
    /// True iff tokens `0..valid_tokens` occupy a single contiguous byte prefix
    /// `[0, valid_tokens * (page_bytes / page_size))` starting at offset 0 of
    /// the physical page.
    ///
    /// For `Codec::L1Block`, physical order is `[*sub, T, *mid, *slice, *post]`,
    /// so a contiguous prefix exists strictly when `prod(sub_axes) == 1`
    /// (token-major / single-sub-axis layout). Multi-layer/K+V L1Block pages
    /// interleave sub-axes outside `T` and must copy full `page_bytes` unless
    /// using a token-major layout.
    pub fn is_token_major_prefix_contiguous(&self) -> bool {
        matches!(self.spec.codec, Codec::L1Block {})
            && self.spec.sub_axes.iter().all(|axis| axis.len() == 1)
    }

    pub fn spec(&self) -> &LayoutSpec { &self.spec }
    pub fn atoms(&self) -> impl Iterator<Item = &Atom> { self.positions.keys() }

    /// Selects views only; it never turns a partial field set into full-page
    /// provider coverage. Axis order and labels remain explicit in the result.
    pub fn select(&self, sub: Option<&[Vec<String>]>, slice: Option<&[Vec<String>]>) -> Result<Vec<Atom>, ContractError> {
        fn check(selected: Option<&[Vec<String>]>, registered: &[Vec<String>]) -> Result<Vec<Vec<String>>, ContractError> {
            let selected = selected.unwrap_or(registered);
            if selected.len() != registered.len() { return Err(ContractError("selector axis count mismatch")); }
            for (axis, known) in selected.iter().zip(registered) {
                if axis.is_empty() || axis.len() > known.len() || axis.iter().collect::<BTreeSet<_>>().len() != axis.len()
                    || axis.iter().any(|name| !known.contains(name)) {
                    return Err(ContractError("unknown or duplicate selector label"));
                }
            }
            Ok(cartesian(selected))
        }
        let subs = check(sub, &self.spec.sub_axes)?;
        let slices = check(slice, &self.spec.slice_axes)?;
        Ok(subs.into_iter().flat_map(|sub| slices.iter().map(move |slice| Atom { sub: sub.clone(), slice: slice.clone() })).collect())
    }

    pub(super) fn offset(&self, position: (u64, u64), t: u64, mid: u64) -> usize {
        let row = match self.spec.codec {
            Codec::L1Block {} | Codec::OpaqueBlock {} => (((position.0 * self.spec.tensor.page_size + t) * self.mid + mid) * self.slices) + position.1,
            Codec::Universal { .. } => (position.0 * self.mid + mid) * self.spec.tensor.page_size + t,
        };
        // Only compiled positions and bounded t/mid reach here. compile checked
        // the full footprint in both u64 and usize before any offset arithmetic.
        (row * self.post_bytes) as usize
    }
}
