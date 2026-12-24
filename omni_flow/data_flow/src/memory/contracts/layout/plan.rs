use super::schema::{digest, Atom, Digest, Layout, LayoutLimits, LayoutSpec, TensorSchema};
use crate::core::contract::ContractError;
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, BTreeSet}, sync::Arc};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Peer {
    pub endpoint: String,
    pub boot_epoch: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardSpec {
    /// Logical binding key. Neither registration order nor a raw pointer.
    pub id: String,
    pub peer: Option<Peer>,
    /// Overlap is permitted only for explicitly declared, exact replicas.
    pub replica_group: Option<String>,
    pub layout: LayoutSpec,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Placement {
    Direct,
    Sender { peer: Peer },
    Receiver,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TargetRoute {
    pub target: String,
    pub sources: Vec<String>,
    pub placement: Placement,
}

#[derive(Debug)]
pub(super) struct Shard {
    pub spec: ShardSpec,
    pub layout: Layout,
}

/// Immutable structure/coverage plan. Candidate replicas are retained, not
/// pinned. Admission chooses available sources later; a cache hit cannot assume
/// a previously selected provider is still alive or has the same allocation.
#[derive(Debug)]
pub struct ReshardPlan {
    pub(super) sources: Vec<Shard>,
    pub(super) targets: Vec<Shard>,
    source_groups: Vec<Vec<usize>>,
    required_groups: Vec<usize>,
    atom_groups: BTreeMap<TypedAtom, usize>,
    digest: Digest,
    pub(super) limits: LayoutLimits,
}

#[derive(Debug)]
pub(super) struct AtomCopy {
    pub source: usize,
    pub source_position: (u64, u64),
    pub target_position: (u64, u64),
}

#[derive(Debug)]
pub(super) struct TargetCopy {
    pub route: TargetRoute,
    pub atoms: Vec<AtomCopy>,
    pub direct_source: Option<usize>,
}

/// Source choice is still logical. Binding physical buffers must validate exact
/// lengths and capabilities again. This is not a Ready receipt or a cached byte
/// replica; the service must hold read/export/target leases through completion.
/// Pre-coalesced 2D strided byte copy between one logical source shard and one
/// logical target shard. General arbitrary permutations degrade cleanly to
/// `num_rows == 1` entries while contiguous NHD/HND slices collapse to 1 entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StridedCopy2D {
    pub source_id: String,
    pub target_id: String,
    pub src_offset: usize,
    pub dst_offset: usize,
    pub src_stride: usize,
    pub dst_stride: usize,
    pub row_bytes: usize,
    pub num_rows: usize,
}

#[derive(Debug)]
pub struct BoundPlan {
    pub(super) plan: Arc<ReshardPlan>,
    pub(super) copies: Vec<TargetCopy>,
    pub(super) steps: u64,
    pub(super) strided: Vec<StridedCopy2D>,
}

fn valid_id(value: &str) -> bool { !value.is_empty() && value.len() <= 512 && !value.contains('\0') }

fn compile_shards(mut specs: Vec<ShardSpec>, limits: LayoutLimits, atoms: &mut usize) -> Result<Vec<Shard>, ContractError> {
    specs.sort_by(|a, b| a.id.cmp(&b.id));
    let mut ids = BTreeSet::new();
    let compiled: Vec<Shard> = specs.into_iter().map(|spec| {
        if !valid_id(&spec.id) || !ids.insert(spec.id.clone())
            || spec.replica_group.as_ref().is_some_and(|g| !valid_id(g))
            || spec.peer.as_ref().is_some_and(|p| !valid_id(&p.endpoint) || p.boot_epoch == 0) {
            return Err(ContractError("invalid shard identity/peer/replica group"));
        }
        let layout = spec.layout.compile(limits)?;
        *atoms = atoms.checked_add(layout.positions.len()).filter(|n| *n <= limits.max_atoms)
            .ok_or(ContractError("plan descriptor atom budget exceeded"))?;
        Ok(Shard { spec, layout })
    }).collect::<Result<Vec<_>, _>>()?;
    Ok(compiled)
}

// Homonymous sub/slice labels in distinct typed leaf groups are independent.
// This preserves mixed-codec resource groups; grouping by labels alone would
// incorrectly reject (or alias) e.g. f32 and i32 leaves with identical axes.
type TypedAtom = (TensorSchema, Atom);
type Coverage = BTreeSet<TypedAtom>;

/// Returns disjoint logical groups, each containing one or more exact replicas.
fn coverage(shards: &[Shard]) -> Result<(Coverage, Vec<Vec<usize>>, BTreeMap<TypedAtom, usize>), ContractError> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut named: BTreeMap<String, usize> = BTreeMap::new();
    let mut group_coverage: Vec<Coverage> = Vec::new();
    let mut all = BTreeSet::new();
    let mut atom_groups = BTreeMap::new();
    for (index, shard) in shards.iter().enumerate() {
        let current: Coverage = shard.layout.atoms()
            .map(|atom| (shard.layout.spec.tensor.clone(), atom.clone())).collect();
        if let Some(group) = shard.spec.replica_group.as_ref().and_then(|name| named.get(name)).copied() {
            if group_coverage[group] != current {
                return Err(ContractError("replicas must have exactly equal typed coverage"));
            }
            groups[group].push(index);
            continue;
        }
        let group = groups.len();
        for atom in &current {
            if !all.insert(atom.clone()) {
                return Err(ContractError("overlapping non-replica shards"));
            }
            atom_groups.insert(atom.clone(), group);
        }
        if let Some(name) = &shard.spec.replica_group { named.insert(name.clone(), group); }
        groups.push(vec![index]);
        group_coverage.push(current);
    }
    Ok((all, groups, atom_groups))
}

impl ReshardPlan {
    pub fn build(sources: Vec<ShardSpec>, targets: Vec<ShardSpec>, limits: LayoutLimits) -> Result<Arc<Self>, ContractError> {
        Self::build_inner(sources,targets,limits,false)
    }
    /// A selected sub-name/slice target must be completely covered; unused
    /// source atoms remain source bytes and are never advertised as target data.
    pub fn build_projection(sources:Vec<ShardSpec>,targets:Vec<ShardSpec>,limits:LayoutLimits)->Result<Arc<Self>,ContractError> {
        Self::build_inner(sources,targets,limits,true)
    }
    fn build_inner(sources:Vec<ShardSpec>,targets:Vec<ShardSpec>,limits:LayoutLimits,projection:bool)->Result<Arc<Self>,ContractError> {
        limits.validate()?;
        if sources.is_empty() || targets.is_empty()
            || sources.len().checked_add(targets.len()).is_none_or(|n| n > limits.max_shards) {
            return Err(ContractError("invalid plan shard count"));
        }
        let mut atoms = 0;
        let sources = compile_shards(sources, limits, &mut atoms)?;
        let targets = compile_shards(targets, limits, &mut atoms)?;
        let (source_coverage, source_groups, atom_groups) = coverage(&sources)?;
        let (target_coverage, _, _) = coverage(&targets)?;
        if (!projection && source_coverage!=target_coverage) || !target_coverage.is_subset(&source_coverage) {
            return Err(ContractError("source/target coverage or tensor schema mismatch"));
        }
        // A destination projection must not acquire unrelated source machines.
        // Freeze its required groups once, rather than rediscovering coverage
        // for every page or treating unused source shards as dependencies.
        let required_groups = target_coverage.iter().map(|atom| atom_groups[atom])
            .collect::<BTreeSet<_>>().into_iter().collect();
        let digest = digest(b"omni.reshard.plan.v2\0", &(
            sources.iter().map(|s| &s.spec).collect::<Vec<_>>(),
            targets.iter().map(|s| &s.spec).collect::<Vec<_>>(),
        ));
        Ok(Arc::new(Self { sources, targets, source_groups, required_groups, atom_groups, digest, limits }))
    }

    pub fn digest(&self) -> Digest { self.digest }

    pub fn bind_sources(self: &Arc<Self>, available: &BTreeSet<String>) -> Result<BoundPlan, ContractError> {
        let known: BTreeSet<_> = self.sources.iter().map(|s| &s.spec.id).collect();
        if available.iter().any(|id| !known.contains(id)) { return Err(ContractError("unknown source binding")); }
        let mut selected = vec![None; self.source_groups.len()];
        for &group in &self.required_groups {
            selected[group] = Some(self.source_groups[group].iter().copied()
                .find(|index| available.contains(&self.sources[*index].spec.id))
                .ok_or(ContractError("no available source replica"))?);
        }
        let mut copies = Vec::new();
        let mut steps = 0u64;
        for target in &self.targets {
            let mut atoms = Vec::with_capacity(target.layout.positions.len());
            let mut used = BTreeSet::new();
            for (atom, position) in &target.layout.positions {
                let source = selected[self.atom_groups[&(target.layout.spec.tensor.clone(), atom.clone())]]
                    .expect("compiled target group has a selected source");
                used.insert(source);
                atoms.push(AtomCopy { source, source_position: self.sources[source].layout.positions[atom], target_position: *position });
            }
            let direct_source = if used.len() == 1 {
                used.first().copied().filter(|source| self.sources[*source].layout.spec == target.layout.spec)
            } else { None };
            let placement = if direct_source.is_some() {
                Placement::Direct
            } else {
                let peers: BTreeSet<_> = used.iter().map(|s| self.sources[*s].spec.peer.as_ref()).collect();
                let source_larger = used.iter().any(|s| self.sources[*s].layout.bytes() > target.layout.bytes());
                match (source_larger, peers.len(), peers.first().copied().flatten()) {
                    (true, 1, Some(peer)) => Placement::Sender { peer: peer.clone() },
                    _ => Placement::Receiver,
                }
            };
            let count = if direct_source.is_some() { 1 } else {
                (atoms.len() as u64).checked_mul(target.layout.spec.tensor.page_size)
                    .and_then(|n| n.checked_mul(target.layout.mid)).ok_or(ContractError("copy step overflow"))?
            };
            steps = steps.checked_add(count).filter(|n| *n <= self.limits.max_copy_steps)
                .ok_or(ContractError("copy step budget exceeded"))?;
            copies.push(TargetCopy { route: TargetRoute {
                target: target.spec.id.clone(), sources: used.iter().map(|s| self.sources[*s].spec.id.clone()).collect(), placement,
            }, atoms, direct_source });
        }
        let strided = build_strided_copies(self, &copies);
        Ok(BoundPlan { plan: self.clone(), copies, steps, strided })
    }
}

impl BoundPlan {
    /// Enforce the original plan budget before any physical backend acquires
    /// pins or writes bytes. A backend wave limit is not a whole-plan limit.
    pub(crate) fn validate_batch_size(&self, count: usize) -> Result<(), ContractError> {
        let limits = self.plan.limits;
        if count == 0 || count > limits.max_batch_pages
            || self.steps.checked_mul(count as u64).is_none_or(|n| n > limits.max_copy_steps) {
            return Err(ContractError("layout batch page/step budget exceeded"));
        }
        let bytes = self.plan.targets.iter().try_fold(0u64, |n, target| n.checked_add(target.layout.bytes()))
            .and_then(|n| n.checked_mul(count as u64));
        if bytes.is_none_or(|n| n > limits.max_batch_bytes) {
            return Err(ContractError("layout batch destination byte budget exceeded"));
        }
        Ok(())
    }


    pub fn source_extents(&self)->BTreeMap<String,usize> {
        let used:BTreeSet<_>=self.copies.iter().flat_map(|copy|copy.route.sources.iter()).collect();
        self.plan.sources.iter().filter(|s|used.contains(&s.spec.id)).map(|s|(s.spec.id.clone(),s.layout.bytes() as usize)).collect()
    }
    pub fn target_extents(&self)->BTreeMap<String,usize> {
        self.plan.targets.iter().map(|s|(s.spec.id.clone(),s.layout.bytes() as usize)).collect()
    }
    /// Pre-coalesced 2D strided byte copies for fast GPU/Host execution.
    pub fn strided_copies(&self) -> &[StridedCopy2D] { &self.strided }

    /// Walk validated contiguous byte spans without materializing a descriptor
    /// per scalar. Emits coalesced spans from `strided_copies`.
    pub fn visit_byte_copies<E>(&self, mut visit: impl FnMut(&str, &str, usize, usize, usize) -> Result<(), E>) -> Result<(), E> {
        for run in &self.strided {
            for row in 0..run.num_rows {
                visit(
                    &run.source_id,
                    &run.target_id,
                    run.src_offset + row * run.src_stride,
                    run.dst_offset + row * run.dst_stride,
                    run.row_bytes,
                )?;
            }
        }
        Ok(())
    }
    pub fn routes(&self) -> impl Iterator<Item = &TargetRoute> { self.copies.iter().map(|c| &c.route) }
}

fn build_strided_copies(plan: &ReshardPlan, copies: &[TargetCopy]) -> Vec<StridedCopy2D> {
    let mut out = Vec::new();
    for (target, copy) in plan.targets.iter().zip(copies) {
        if let Some(index) = copy.direct_source {
            let bytes = target.layout.bytes() as usize;
            if bytes > 0 {
                out.push(StridedCopy2D {
                    source_id: plan.sources[index].spec.id.clone(),
                    target_id: target.spec.id.clone(),
                    src_offset: 0,
                    dst_offset: 0,
                    src_stride: 0,
                    dst_stride: 0,
                    row_bytes: bytes,
                    num_rows: 1,
                });
            }
            continue;
        }
        let width = target.layout.post_bytes as usize;
        if width == 0 {
            continue;
        }
        let mut by_source: BTreeMap<usize, Vec<(usize, usize, usize)>> = BTreeMap::new();
        for atom in &copy.atoms {
            let source = &plan.sources[atom.source];
            let entry = by_source.entry(atom.source).or_default();
            for token_row in 0..target.layout.spec.tensor.page_size {
                for mid in 0..target.layout.mid {
                    entry.push((
                        target.layout.offset(atom.target_position, token_row, mid),
                        source.layout.offset(atom.source_position, token_row, mid),
                        width,
                    ));
                }
            }
        }
        for (source_idx, mut spans) in by_source {
            spans.sort_unstable_by_key(|&(dst, src, _)| (dst, src));
            let mut merged: Vec<(usize, usize, usize)> = Vec::with_capacity(spans.len());
            for (dst, src, len) in spans {
                if let Some(last) = merged.last_mut() {
                    if last.0 + last.2 == dst && last.1 + last.2 == src {
                        last.2 += len;
                        continue;
                    }
                }
                merged.push((dst, src, len));
            }
            let source_id = &plan.sources[source_idx].spec.id;
            let target_id = &target.spec.id;
            let mut cursor = 0;
            while cursor < merged.len() {
                let (dst0, src0, row_bytes) = merged[cursor];
                if cursor + 1 < merged.len()
                    && merged[cursor + 1].2 == row_bytes
                    && merged[cursor + 1].0 > dst0
                    && merged[cursor + 1].1 > src0
                {
                    let dst_stride = merged[cursor + 1].0 - dst0;
                    let src_stride = merged[cursor + 1].1 - src0;
                    let mut count = 2;
                    while cursor + count < merged.len() {
                        let (dn, sn, ln) = merged[cursor + count];
                        if ln == row_bytes
                            && dn == dst0 + count * dst_stride
                            && sn == src0 + count * src_stride
                        {
                            count += 1;
                        } else {
                            break;
                        }
                    }
                    out.push(StridedCopy2D {
                        source_id: source_id.clone(),
                        target_id: target_id.clone(),
                        src_offset: src0,
                        dst_offset: dst0,
                        src_stride,
                        dst_stride,
                        row_bytes,
                        num_rows: count,
                    });
                    cursor += count;
                } else {
                    out.push(StridedCopy2D {
                        source_id: source_id.clone(),
                        target_id: target_id.clone(),
                        src_offset: src0,
                        dst_offset: dst0,
                        src_stride: 0,
                        dst_stride: 0,
                        row_bytes,
                        num_rows: 1,
                    });
                    cursor += 1;
                }
            }
        }
    }
    out
}
