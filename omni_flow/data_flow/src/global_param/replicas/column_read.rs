//! Aligned multi-component column acquisition for `ReplicaStore`.
use super::*;

pub(crate) enum ColdTemplateResolution {
    Resolved(Vec<(PageIdentity, ReplicaKey)>),
    /// A faster local storage medium (e.g. unmounted peer Device) holds a Ready
    /// replica on this boundary; callers must fall back to full local discovery
    /// rather than shadowing it with a slower macro tier.
    FasterLocalExists,
    /// This macro scope's layout or member count does not directly match the
    /// target; callers may keep probing subsequent scopes on the same/slower tier.
    Incompatible,
}

impl ReplicaStore {
    /// Acquire all components of one logical page column using a single
    /// directory shard lock and single `(parameter, revision, schema, page_id)`
    /// lookup, preserving per-page validation, leasing and policy freezing.
    pub(crate) fn acquire_column(&self, templates: &[(PageIdentity, ReplicaKey)], page_id: u64) -> Result<Option<Vec<ReplicaLease>>> {
        if templates.is_empty() { return Ok(Some(Vec::new())); }
        for (template, key) in templates {
            key.validate()?;
            if template.parameter.is_empty() || template.revision.is_empty() || template.schema.is_empty() || template.component.is_empty() {
                let mut page = template.clone();
                page.page_id = page_id;
                page.validate()?;
            }
        }
        let now = std::time::Instant::now();
        self.acquire_column_validated(templates, page_id, now)
    }

    pub(crate) fn acquire_column_validated(&self, templates: &[(PageIdentity, ReplicaKey)], page_id: u64, now: std::time::Instant) -> Result<Option<Vec<ReplicaLease>>> {
        let Some(leases) = self.acquire_column_impl(templates, page_id, now, None, true)? else {
            return Ok(None);
        };
        Ok(Some(leases.into_iter().map(|lease| Arc::try_unwrap(lease).ok().expect("unique unbound column lease")).collect()))
    }

    /// Same single-lock aligned column acquisition as `acquire_column_validated`,
    /// skipping redundant per-page `record_prefix_hit` for callers (like `PrefixWork`)
    /// that batch prefix-hit heat updates once per matched request.
    pub(crate) fn acquire_column_validated_no_hit(&self, templates: &[(PageIdentity, ReplicaKey)], page_id: u64, now: std::time::Instant) -> Result<Option<Vec<ReplicaLease>>> {
        let Some(leases) = self.acquire_column_impl(templates, page_id, now, None, false)? else {
            return Ok(None);
        };
        Ok(Some(leases.into_iter().map(|lease| Arc::try_unwrap(lease).ok().expect("unique unbound column lease")).collect()))
    }

    pub(crate) fn acquire_column_for_session_validated(
        &self,
        templates: &[(PageIdentity, ReplicaKey)],
        page_id: u64,
        now: std::time::Instant,
        session: Option<&Arc<String>>,
    ) -> Result<Option<Vec<Arc<ReplicaLease>>>> {
        self.acquire_column_impl(templates, page_id, now, session, true)
    }

    fn acquire_column_impl(
        &self,
        templates: &[(PageIdentity, ReplicaKey)],
        page_id: u64,
        now: std::time::Instant,
        session: Option<&Arc<String>>,
        record_hit: bool,
    ) -> Result<Option<Vec<Arc<ReplicaLease>>>> {
        let aligned_column = templates.len() > 1;
        // Single-column aligned fast path (`session.is_none()`):
        // Acquire 1 anchor PageCell lock + 1 atomic `AlignedSlotGate::acquire`
        // across all `L` aligned layers (0 per-layer Mutex locks on acquire/drop,
        // 1 atomic CAS instead of `L`!). Safely verifies every member shares the
        // exact same `AlignedSlotGate` (so PP multi-groups, Hybrid state pools,
        // and unaligned pools automatically stay on the per-member path).
        if aligned_column && session.is_none() {
            if let Some(leases) = self.try_acquire_aligned_column_gated(templates, page_id, now)? {
                if record_hit {
                    if let Some((first_template, first_key)) = templates.first() {
                        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                            first_template.parameter.clone(),
                            first_template.revision.clone(),
                            first_template.schema.clone(),
                        );
                        let anchor = self.anchor_location_for(&first_key.location);
                        self.record_prefix_hit(&ns, &anchor, &[page_id]);
                    }
                }
                return Ok(Some(leases));
            }
        }
        let directory = &self.pages[page_shard(page_id, self.pages.len())];
        let handles = {
            let guard = directory.lock();
            guard.find_column(templates, page_id)
        };
        let Some(handles) = handles else {
            return Ok(None);
        };
        let mut leases = Vec::with_capacity(handles.len());
        for (handle, (_, key)) in handles.into_iter().zip(templates.iter()) {
            // Acquiring a reader pin on an already-Ready entry only increments
            // its atomic reader count and updates access heat; phase, slot and
            // allocation remain unchanged. Skipping `PageGuard`'s unconditional
            // `Drop` scan avoids 27× redundant reclaim-listener checks per page.
            let update_heat = !aligned_column || leases.is_empty();
            let mut page = handle.state.lock();
            let Some(entry) = page.replicas.get_mut(key) else { return Ok(None); };
            if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() {
                return Ok(None);
            }
            if let Some(session) = session {
                if let Some(existing) = entry.session_get(session).and_then(std::sync::Weak::upgrade) {
                    if update_heat {
                        entry.touched = now;
                        entry._scan_membership.frequency.access(&entry._scan_membership.changes);
                    }
                    leases.push(existing);
                    continue;
                }
            }
            match entry.references().acquire().map_err(DataFlowError::from) {
                Ok(()) => {}
                Err(DataFlowError::NotFound(_) | DataFlowError::Busy(_) | DataFlowError::Stale(_)) => {
                    return Ok(None);
                }
                Err(error) => return Err(error)}
            if update_heat {
                entry.touched = now;
                entry._scan_membership.frequency.access(&entry._scan_membership.changes);
            }
            let lease = ReplicaLease {
                page: handle.clone(),
                key: entry._scan_membership.key.clone(),
                allocation: entry.allocation.clone().expect("ready allocation"),
                heat: entry._scan_membership.heat.clone(),
                session: std::sync::OnceLock::new(),
                column_gate: None,
                transport: self.transport.clone()};
            if let Some(session) = session {
                let _ = lease.session.set(session.clone());
                let lease = Arc::new(lease);
                entry.session_insert(session.clone(), Arc::downgrade(&lease));
                leases.push(lease);
            } else {
                leases.push(Arc::new(lease));
            }
        }
        if record_hit {
            if let Some((first_template, first_key)) = templates.first() {
                let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                    first_template.parameter.clone(),
                    first_template.revision.clone(),
                    first_template.schema.clone(),
                );
                let anchor = self.anchor_location_for(&first_key.location);
                self.record_prefix_hit(&ns, &anchor, &[page_id]);
            }
        }
        Ok(Some(leases))
    }

    fn try_acquire_aligned_column_gated(
        &self,
        templates: &[(PageIdentity, ReplicaKey)],
        page_id: u64,
        now: std::time::Instant,
    ) -> Result<Option<Vec<Arc<ReplicaLease>>>> {
        // Always anchor `AlignedColumnView` and `ColumnGateGuard` on the
        // canonical minimum-location member so `ReclaimIndex` dirty/idle
        // notifications stay aligned regardless of `templates` ordering.
        let anchor_idx = templates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.1.location.cmp(&b.1.location))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let (anchor_template, anchor_key) = &templates[anchor_idx];
        let directory = &self.pages[page_shard(page_id, self.pages.len())];
        let anchor_probe = PageIdentity {
            parameter: anchor_template.parameter.clone(),
            revision: anchor_template.revision.clone(),
            schema: anchor_template.schema.clone(),
            component: anchor_template.component.clone(),
            page_id,
        };
        let Ok(anchor_handle) = self.page(&anchor_probe, false) else {
            return Ok(None);
        };

        let view_matches = |view: &AlignedColumnView, anchor_alloc: &Arc<Allocation>| -> bool {
            Arc::ptr_eq(&view.anchor_allocation, anchor_alloc)
                && view.members.len() == templates.len()
                && view.members.iter().zip(templates.iter()).all(|(m, (t, k))| {
                    m.page.identity.component == t.component
                        && m.key.as_ref() == k
                        && m.allocation.content().phase() == ReplicaPhase::Ready
                        && !m.allocation.content().publication_owned()
                })
        };

        // 1. Hot path: cached `AlignedColumnView` already installed on anchor `Entry`.
        {
            let mut anchor_page = anchor_handle.state.lock();
            let Some(anchor_entry) = anchor_page.replicas.get_mut(anchor_key) else {
                return Ok(None);
            };
            if anchor_entry.phase() != ReplicaPhase::Ready || anchor_entry.publication_owner.is_some() {
                return Ok(None);
            }
            let Some(anchor_alloc) = anchor_entry.allocation.as_ref() else {
                return Ok(None);
            };
            if anchor_alloc.content().group_gate().is_none() {
                // Non-aligned singleton pool; let caller take the ordinary per-member path.
                return Ok(None);
            }
            if let Some(view) = anchor_entry.column_view.as_ref().filter(|v| view_matches(v, anchor_alloc)).cloned() {
                match view.group_gate.acquire().map_err(DataFlowError::from) {
                    Ok(()) => {
                        anchor_entry.touched = now;
                        anchor_entry._scan_membership.frequency.access(&anchor_entry._scan_membership.changes);
                        let anchor_key_arc = anchor_entry._scan_membership.key.clone();
                        drop(anchor_page);
                        let locations: Vec<Location> = view.members.iter().map(|m| m.key.location.clone()).collect();
                        let gate_guard = Arc::new(ColumnGateGuard {
                            group_gate: view.group_gate.clone(),
                            anchor_page: anchor_handle,
                            anchor_key: anchor_key_arc,
                            anchor_allocation: view.anchor_allocation.clone(),
                            locations,
                            transport: self.transport.clone(),
                        });
                        let mut leases = Vec::with_capacity(view.members.len());
                        for member in &view.members {
                            leases.push(Arc::new(ReplicaLease {
                                page: member.page.clone(),
                                key: member.key.clone(),
                                allocation: member.allocation.clone(),
                                heat: member.heat.clone(),
                                session: std::sync::OnceLock::new(),
                                column_gate: Some(gate_guard.clone()),
                                transport: self.transport.clone(),
                            }));
                        }
                        return Ok(Some(leases));
                    }
                    Err(DataFlowError::NotFound(_) | DataFlowError::Busy(_) | DataFlowError::Stale(_)) => {
                        return Ok(None);
                    }
                    Err(error) => return Err(error),
                }
            }
        }

        // 2. Cold build (once per aligned column lifetime): verify all `L`
        //    members are Ready and share the exact same `AlignedSlotGate`, then
        //    cache `AlignedColumnView` on anchor `Entry` and acquire 1 gate CAS.
        let handles = {
            let guard = directory.lock();
            guard.find_column(templates, page_id)
        };
        let Some(handles) = handles else {
            return Ok(None);
        };
        let mut shared_gate: Option<Arc<crate::core::memory::AlignedSlotGate>> = None;
        let mut members = Vec::with_capacity(handles.len());
        for (handle, (_, key)) in handles.into_iter().zip(templates.iter()) {
            let page = handle.state.lock();
            let Some(entry) = page.replicas.get(key) else {
                return Ok(None);
            };
            if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() {
                return Ok(None);
            }
            let Some(alloc) = entry.allocation.as_ref() else {
                return Ok(None);
            };
            let Some(gate) = alloc.content().group_gate() else {
                return Ok(None);
            };
            if let Some(first_gate) = &shared_gate {
                if !Arc::ptr_eq(first_gate, gate) {
                    // Templates span multiple distinct AlignedGroups (e.g. mixed PP
                    // or KV + Linear state): fall back cleanly to per-member path.
                    return Ok(None);
                }
            } else {
                shared_gate = Some(gate.clone());
            }
            members.push(AlignedColumnMember {
                page: handle.clone(),
                key: entry._scan_membership.key.clone(),
                allocation: alloc.clone(),
                heat: entry._scan_membership.heat.clone(),
            });
        }
        let Some(group_gate) = shared_gate else {
            return Ok(None);
        };
        let anchor_allocation = members[anchor_idx].allocation.clone();
        let view = Arc::new(AlignedColumnView {
            members,
            group_gate,
            anchor_allocation,
        });
        let mut anchor_page = anchor_handle.state.lock();
        let Some(anchor_entry) = anchor_page.replicas.get_mut(anchor_key) else {
            return Ok(None);
        };
        if anchor_entry.phase() != ReplicaPhase::Ready || anchor_entry.publication_owner.is_some() {
            return Ok(None);
        }
        let Some(cur_alloc) = anchor_entry.allocation.as_ref() else {
            return Ok(None);
        };
        if !view_matches(&view, cur_alloc) {
            return Ok(None);
        }
        match view.group_gate.acquire().map_err(DataFlowError::from) {
            Ok(()) => {
                anchor_entry.column_view = Some(view.clone());
                anchor_entry.touched = now;
                anchor_entry._scan_membership.frequency.access(&anchor_entry._scan_membership.changes);
                let anchor_key_arc = anchor_entry._scan_membership.key.clone();
                drop(anchor_page);
                let locations: Vec<Location> = view.members.iter().map(|m| m.key.location.clone()).collect();
                let gate_guard = Arc::new(ColumnGateGuard {
                    group_gate: view.group_gate.clone(),
                    anchor_page: anchor_handle,
                    anchor_key: anchor_key_arc,
                    anchor_allocation: view.anchor_allocation.clone(),
                    locations,
                    transport: self.transport.clone(),
                });
                let mut leases = Vec::with_capacity(view.members.len());
                for member in &view.members {
                    leases.push(Arc::new(ReplicaLease {
                        page: member.page.clone(),
                        key: member.key.clone(),
                        allocation: member.allocation.clone(),
                        heat: member.heat.clone(),
                        session: std::sync::OnceLock::new(),
                        column_gate: Some(gate_guard.clone()),
                        transport: self.transport.clone(),
                    }));
                }
                Ok(Some(leases))
            }
            Err(DataFlowError::NotFound(_) | DataFlowError::Busy(_) | DataFlowError::Stale(_)) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Resolve aligned cold/peer local column templates matching `target_templates`
    /// on `candidate_anchor` by probing `boundary_page_id` once.
    ///
    /// Returns `Ok(None)` whenever:
    /// - `candidate_anchor` is not a direct same-layout aligned match (e.g.
    ///   heterogeneous TP resharding or unaligned pool),
    /// - any faster local storage medium already holds a Ready replica on
    ///   `boundary_page_id` (e.g. an unmounted peer Device replica when
    ///   `candidate_anchor` is Host/File), or
    /// - any member at `boundary_page_id` is not Ready.
    /// Callers fall back cleanly to `acquire_ready_candidates_batch` on `None`.
    pub(crate) fn resolve_aligned_cold_templates(
        &self,
        target_templates: &[(PageIdentity, ReplicaKey)],
        candidate_anchor: &Location,
        boundary_page_id: u64,
    ) -> Result<ColdTemplateResolution> {
        if target_templates.is_empty() {
            return Ok(ColdTemplateResolution::Incompatible);
        }
        let mut cold_members = self.aligned_locations(candidate_anchor)?;
        if target_templates.len() == 1 && cold_members.is_empty() {
            cold_members.push(candidate_anchor.clone());
        } else if cold_members.len() != target_templates.len() {
            return Ok(ColdTemplateResolution::Incompatible);
        }
        let target_layout = &target_templates[0].1.layout;
        if target_templates.iter().any(|(_, k)| &k.layout != target_layout) {
            return Ok(ColdTemplateResolution::Incompatible);
        }
        let storage_rank = |loc: &Location| match loc.storage {
            crate::memory::StorageMedium::Device { .. } => 0u8,
            crate::memory::StorageMedium::Host { .. } => 1u8,
            crate::memory::StorageMedium::File { .. } => 2u8,
        };
        let candidate_rank = storage_rank(candidate_anchor);
        let anchor_probe = PageIdentity {
            parameter: target_templates[0].0.parameter.clone(),
            revision: target_templates[0].0.revision.clone(),
            schema: target_templates[0].0.schema.clone(),
            component: target_templates[0].0.component.clone(),
            page_id: boundary_page_id,
        };
        let Ok(anchor_handle) = self.page(&anchor_probe, false) else {
            return Ok(ColdTemplateResolution::Incompatible);
        };
        let expected_anchor_key = ReplicaKey {
            layout: target_layout.clone(),
            location: candidate_anchor.clone(),
        };
        {
            let page = anchor_handle.state.lock();
            let has_faster_local = page.replicas.iter().any(|(k, e)| {
                e.phase() == ReplicaPhase::Ready
                    && e.publication_owner.is_none()
                    && e.allocation.is_some()
                    && k.as_ref() != &target_templates[0].1
                    && storage_rank(&k.location) < candidate_rank
            });
            if has_faster_local {
                return Ok(ColdTemplateResolution::FasterLocalExists);
            }
            let Some(anchor_entry) = page.replicas.get(&expected_anchor_key) else {
                return Ok(ColdTemplateResolution::Incompatible);
            };
            if anchor_entry.phase() != ReplicaPhase::Ready
                || anchor_entry.publication_owner.is_some()
                || anchor_entry.allocation.is_none()
            {
                return Ok(ColdTemplateResolution::Incompatible);
            }
        }
        // Map each target component `i` to its matching `cold_member` location
        // (fast path: identical index order; fallback: locate within `cold_members`).
        let cold_set: std::collections::HashSet<&Location> = cold_members.iter().collect();
        let mut resolved = Vec::with_capacity(target_templates.len());
        let mut used_locs: std::collections::HashSet<Location> = std::collections::HashSet::with_capacity(target_templates.len());
        for (idx, (template, _)) in target_templates.iter().enumerate() {
            let mut probe = template.clone();
            probe.page_id = boundary_page_id;
            let Ok(handle) = self.page(&probe, false) else {
                return Ok(ColdTemplateResolution::Incompatible);
            };
            let page = handle.state.lock();
            let direct_key = ReplicaKey {
                layout: target_layout.clone(),
                location: cold_members[idx].clone(),
            };
            let chosen_loc = if page.replicas.get(&direct_key).is_some_and(|e| {
                e.phase() == ReplicaPhase::Ready
                    && e.publication_owner.is_none()
                    && e.allocation.is_some()
            }) {
                cold_members[idx].clone()
            } else if let Some((k, _)) = page.replicas.iter().find(|(k, e)| {
                k.layout == *target_layout
                    && cold_set.contains(&k.location)
                    && !used_locs.contains(&k.location)
                    && e.phase() == ReplicaPhase::Ready
                    && e.publication_owner.is_none()
                    && e.allocation.is_some()
            }) {
                k.location.clone()
            } else {
                return Ok(ColdTemplateResolution::Incompatible);
            };
            if !used_locs.insert(chosen_loc.clone()) {
                return Ok(ColdTemplateResolution::Incompatible);
            }
            let mut tpl = template.clone();
            tpl.page_id = 0;
            resolved.push((
                tpl,
                ReplicaKey {
                    layout: target_layout.clone(),
                    location: chosen_loc,
                },
            ));
        }
        Ok(ColdTemplateResolution::Resolved(resolved))
    }

    /// Describe an already-acquired aligned column of `ReplicaLease`s into
    /// `(PageIdentity, ReplicaKey, PublishedReplica, ReplicaLease)` rows using
    /// `PublicationDescriptors` header caching (zero extra page locks).
    pub(crate) fn describe_acquired_column(
        &self,
        leases: Vec<ReplicaLease>,
        descriptors: &mut crate::global_param::metadata::redis::PublicationDescriptors,
    ) -> Result<
        Vec<(
            PageIdentity,
            ReplicaKey,
            crate::global_param::metadata::redis::PublishedReplica,
            ReplicaLease,
        )>,
    > {
        let mut out = Vec::with_capacity(leases.len());
        for lease in leases {
            let key = lease.replica_key().clone();
            let (id, epoch) = self.cached_replica_id_and_epoch(&key)?;
            let row = descriptors.describe_precomputed(&key, &id, &epoch, lease.allocation())?;
            let page = lease.identity().clone();
            out.push((page, key, row, lease));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod aligned_column_gate_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    use crate::memory::{Location, StorageMedium};
    use crate::transport::Transport;

    fn mk_loc(pool: &str) -> Location {
        Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: pool.into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        }
    }

    fn mk_page(comp: &str, pid: u64) -> PageIdentity {
        PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: comp.into(),
            page_id: pid,
        }
    }

    #[test]
    fn aligned_column_uses_single_group_gate_coexists_with_single_layer_export_and_pp_stages() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let pp0_locs: Vec<Location> = (0..4).map(|i| mk_loc(&format!("pp0_l{i}"))).collect();
            let pp1_locs: Vec<Location> = (4..8).map(|i| mk_loc(&format!("pp1_l{i}"))).collect();
            for loc in pp0_locs.iter().chain(&pp1_locs) {
                backend.register_location(loc.clone(), 4, 8).unwrap();
            }
            backend.bind_aligned_group(&pp0_locs).unwrap();
            backend.bind_aligned_group(&pp1_locs).unwrap();
            let store = Arc::new(ReplicaStore::with_metadata(backend.clone(), None));

            let adopt_stage = |locs: &[Location], comp_offset: usize, pid: u64| {
                let req: Vec<_> = locs.iter().map(|l| (l.clone(), 8usize, 1usize)).collect();
                let allocs: Vec<_> = backend
                    .allocate_aligned_group(&req)
                    .unwrap()
                    .into_iter()
                    .map(|mut v| v.remove(0))
                    .collect();
                let rows: Vec<_> = locs
                    .iter()
                    .enumerate()
                    .zip(allocs)
                    .map(|((idx, loc), alloc)| {
                        let _ = backend.write_replica(&alloc, &(pid as u64 + idx as u64).to_le_bytes());
                        (
                            mk_page(&format!("l{}", comp_offset + idx), pid),
                            ReplicaKey { layout: "tp1".into(), location: loc.clone() },
                            alloc,
                        )
                    })
                    .collect();
                rows
            };

            let rows0 = adopt_stage(&pp0_locs, 0, 7);
            let rows1 = adopt_stage(&pp1_locs, 4, 7);
            drop(store.adopt_completed_local(&rows0, |_| {}).await.unwrap());
            drop(store.adopt_completed_local(&rows1, |_| {}).await.unwrap());

            let pp0_templates: Vec<(PageIdentity, ReplicaKey)> = (0..4)
                .map(|i| (mk_page(&format!("l{i}"), 0), ReplicaKey { layout: "tp1".into(), location: pp0_locs[i].clone() }))
                .collect();
            let pp1_templates: Vec<(PageIdentity, ReplicaKey)> = (0..4)
                .map(|i| (mk_page(&format!("l{}", 4 + i), 0), ReplicaKey { layout: "tp1".into(), location: pp1_locs[i].clone() }))
                .collect();

            // 1. Acquire PP0 aligned column twice (cold build + cached fast path):
            //    uses single `AlignedSlotGate` across all 4 layers (0 per-member pins).
            let col_a = store.acquire_column(&pp0_templates, 7).unwrap().expect("cold aligned acquire");
            let col_b = store.acquire_column(&pp0_templates, 7).unwrap().expect("cached fast-path acquire");
            assert_eq!(col_a.len(), 4);
            assert_eq!(col_b.len(), 4);
            let gate = col_a[0].allocation().content().group_gate().expect("aligned gate").clone();
            assert_eq!(gate.count(), 2, "two column acquires must take exactly 2 single-gate refs");
            // Also acquire one single layer via heterogeneous export path (`store.acquire`).
            let single_l2 = store.acquire(&mk_page("l2", 7), &pp0_templates[2].1).unwrap();
            assert_eq!(col_a[2].allocation().content().count(), 3, "member count sums group_gate (2) + single-layer (1)");

            // 2. Retirement of PP0 must fail Busy while column or single-layer readers exist,
            //    while independent PP1 stage can acquire and retire freely!
            let pp0_ids: Vec<PageIdentity> = (0..4).map(|i| mk_page(&format!("l{i}"), 7)).collect();
            assert!(store.evict(&pp0_ids[0], &pp0_templates[0].1).await.is_err());

            // Mixed templates spanning PP0 + PP1 (two distinct AlignedGroups) must safely fall back.
            let mut mixed = pp0_templates.clone();
            mixed.extend(pp1_templates.clone());
            let mixed_leases = store.acquire_column(&mixed, 7).unwrap().expect("mixed PP fallback");
            assert_eq!(mixed_leases.len(), 8);
            drop(mixed_leases);

            // PP1 retires independently while PP0 stays pinned.
            store.evict(&mk_page("l4", 7), &pp1_templates[0].1).await.unwrap();
            assert_eq!(backend.pool_usage(&pp1_locs[0]).unwrap().available, 4);

            // Dropping column leases leaves single-layer export still blocking retirement.
            drop(col_a);
            drop(col_b);
            assert_eq!(gate.count(), 0);
            assert!(store.evict(&pp0_ids[0], &pp0_templates[0].1).await.is_err());

            // Dropping the final single-layer reader unlocks clean retirement.
            drop(single_l2);
            store.evict(&pp0_ids[0], &pp0_templates[0].1).await.unwrap();
            assert_eq!(backend.pool_usage(&pp0_locs[0]).unwrap().available, 4);

            // Reverse-ordered templates (`l3..l0`) must still anchor on canonical min `l0`,
            // and `reopen_exclusive_writable` must reject aligned-group slots.
            let rows_rev = adopt_stage(&pp0_locs, 0, 8);
            let rev_alloc = rows_rev[0].2.clone();
            drop(store.adopt_completed_local(&rows_rev, |_| {}).await.unwrap());
            assert!(backend.reopen_exclusive_writable(&rev_alloc).is_err());
            let mut rev_templates = pp0_templates.clone();
            rev_templates.reverse();
            let rev_col = store.acquire_column(&rev_templates, 8).unwrap().expect("reverse aligned acquire");
            assert_eq!(rev_col.len(), 4);
            assert!(
                store.page(&mk_page("l0", 8), false).unwrap().lock().replicas.get(&pp0_templates[0].1).unwrap().column_view.is_some(),
                "reverse-ordered aligned column must anchor view on canonical minimum location l0"
            );
            drop(rev_col);
            store.evict(&mk_page("l0", 8), &pp0_templates[0].1).await.unwrap();
        });
    }

    #[test]
    fn aligned_column_concurrent_readers_and_evictor_never_corrupt_gate() {
        let backend = Arc::new(LocalTransport::default());
        let locs: Vec<Location> = (0..6).map(|i| mk_loc(&format!("race_l{i}"))).collect();
        for loc in &locs {
            backend.register_location(loc.clone(), 8, 8).unwrap();
        }
        backend.bind_aligned_group(&locs).unwrap();
        let store = Arc::new(ReplicaStore::with_metadata(backend.clone(), None));
        let templates: Vec<(PageIdentity, ReplicaKey)> = (0..6)
            .map(|i| (mk_page(&format!("l{i}"), 0), ReplicaKey { layout: "tp1".into(), location: locs[i].clone() }))
            .collect();

        for round in 0..40u64 {
            let pid = 100 + round;
            omni_native_runtime::task::block_on(async {
                let req: Vec<_> = locs.iter().map(|l| (l.clone(), 8usize, 1usize)).collect();
                let allocs: Vec<_> = backend
                    .allocate_aligned_group(&req)
                    .unwrap()
                    .into_iter()
                    .map(|mut v| v.remove(0))
                    .collect();
                let rows: Vec<_> = locs
                    .iter()
                    .enumerate()
                    .zip(allocs)
                    .map(|((idx, loc), alloc)| {
                        let _ = backend.write_replica(&alloc, &(pid + idx as u64).to_le_bytes());
                        (mk_page(&format!("l{idx}"), pid), ReplicaKey { layout: "tp1".into(), location: loc.clone() }, alloc)
                    })
                    .collect();
                drop(store.adopt_completed_local(&rows, |_| {}).await.unwrap());
            });
            let barrier = Arc::new(std::sync::Barrier::new(4));
            let mut threads = Vec::new();
            for _ in 0..3 {
                let s = store.clone();
                let t = templates.clone();
                let b = barrier.clone();
                threads.push(std::thread::spawn(move || {
                    b.wait();
                    for _ in 0..8 {
                        if let Some(leases) = s.acquire_column(&t, pid).unwrap() {
                            for l in &leases {
                                l.validate_read().expect("acquired aligned column must remain valid until drop");
                            }
                        }
                    }
                }));
            }
            barrier.wait();
            let evict_res = omni_native_runtime::task::block_on(store.evict(&mk_page("l0", pid), &templates[0].1));
            for h in threads { h.join().unwrap(); }
            if evict_res.is_err() {
                omni_native_runtime::task::block_on(store.evict(&mk_page("l0", pid), &templates[0].1)).unwrap();
            }
            assert_eq!(backend.pool_usage(&locs[0]).unwrap().available, 8);
        }
    }
}
