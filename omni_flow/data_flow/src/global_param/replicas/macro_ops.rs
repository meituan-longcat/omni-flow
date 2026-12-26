//! Logical macro-page registration, mirror-mount, coherent offload, and
//! tail-to-head macro eviction helpers for `ReplicaStore`.
use super::*;

fn storage_coldness(storage: &StorageMedium) -> u8 {
    match storage {
        StorageMedium::Device { .. } => 0,
        StorageMedium::Host { .. } => 1,
        StorageMedium::File { .. } => 2,
    }
}

impl ReplicaStore {
    /// True iff `target_page` is completely backed on `target` OR on a strictly
    /// colder local non-primary tier (e.g. `File`/SSD when offloading `Device -> Host`).
    /// Mirrors `retain_candidate_backups` so 3-tier `GPU -> small Host -> SSD`
    /// coherent macro offload never ping-pongs SSD-backed pages back into Host.
    pub(crate) fn has_cold_backup_at_or_below(
        &self,
        target_page: &PageIdentity,
        source: &ReplicaKey,
        target: &ReplicaKey,
        source_members: &[Location],
        aligned_target_members: usize,
    ) -> bool {
        let on_target = if aligned_target_members > 1 {
            self.slot_records(target_page, target)
                .is_ok_and(|recs| recs.len() == aligned_target_members)
        } else {
            self.has_ready_replica(target_page, target)
        };
        if on_target {
            return true;
        }
        let target_coldness = storage_coldness(&target.location.storage);
        if target_coldness >= 2 {
            return false;
        }
        let Ok(handle) = self.page(target_page, false) else {
            return false;
        };
        let colder_keys: Vec<ReplicaKey> = {
            let guard = handle.lock();
            guard
                .replicas
                .iter()
                .filter(|(other_key, entry)| {
                    other_key.location.endpoint == target.location.endpoint
                        && other_key.location.epoch == target.location.epoch
                        && other_key.layout == target.layout
                        && other_key.location != source.location
                        && !source_members.contains(&other_key.location)
                        && !self.is_primary_l1_location(&other_key.location)
                        && storage_coldness(&other_key.location.storage) > target_coldness
                        && entry.phase() == ReplicaPhase::Ready
                        && entry.publication_owner.is_none()
                        && entry.allocation.is_some()
                })
                .map(|(other_key, _)| other_key.as_ref().clone())
                .collect()
        };
        for other_key in colder_keys {
            let other_aligned = self
                .aligned_locations(&other_key.location)
                .map(|m| m.len())
                .unwrap_or(0);
            if other_aligned <= 1 {
                return true;
            }
            if self
                .slot_records(target_page, &other_key)
                .is_ok_and(|recs| recs.len() == other_aligned)
            {
                return true;
            }
        }
        false
    }

    pub fn register_component_page_tokens(&self, page: &PageIdentity, page_tokens: usize) {
        self.macro_directory.register_component_page_tokens(
            &page.parameter,
            &page.revision,
            &page.schema,
            &page.component,
            page_tokens,
        );
    }
    pub fn registered_component_page_tokens(&self, page: &PageIdentity) -> Option<usize> {
        self.macro_directory.registered_component_page_tokens(
            &page.parameter,
            &page.revision,
            &page.schema,
            &page.component,
        )
    }

    pub fn register_target_publish_owner(&self, target: &ReplicaKey, is_owner: bool) {
        self.macro_directory.register_target_publish_owner(target, is_owner);
    }

    #[inline]
    pub fn is_target_publish_owner(&self, target: &ReplicaKey) -> bool {
        self.macro_directory.is_target_publish_owner(target)
    }
    pub fn register_target_token_shard(
        &self,
        target: &ReplicaKey,
        shard: crate::service::models::ComponentTokenShard,
    ) {
        self.macro_directory.register_target_token_shard(target, shard);
    }
    #[inline]
    pub fn registered_target_token_shard(
        &self,
        target: &ReplicaKey,
    ) -> crate::service::models::ComponentTokenShard {
        self.macro_directory.registered_target_token_shard(target)
    }
    pub fn register_target_page_stripe(
        &self,
        target: &ReplicaKey,
        stripe: crate::service::models::PageStripe,
    ) {
        self.macro_directory.register_target_page_stripe(target, stripe);
    }
    pub fn register_prepare_component_metadata(
        &self,
        entries: &[(&PageIdentity, &ReplicaKey, usize, crate::service::models::PageStripe)],
    ) {
        self.macro_directory.register_prepare_component_metadata(entries);
    }
    pub fn registered_target_page_stripe(
        &self,
        target: &ReplicaKey,
    ) -> crate::service::models::PageStripe {
        self.macro_directory.registered_target_page_stripe(target)
    }
    pub fn has_complete_local_stripes_for(&self, target: &ReplicaKey) -> bool {
        self.macro_directory.has_complete_local_stripes_for(target)
    }
    pub fn effective_macro_pages_for(&self, page: &PageIdentity) -> usize {
        self.macro_directory.effective_macro_pages_for(
            self.macro_page_policy(),
            &page.parameter,
            &page.revision,
            &page.schema,
            &page.component,
        )
    }
    pub(crate) fn has_ready_replica(&self, page: &PageIdentity, key: &ReplicaKey) -> bool {
        let Ok(handle) = self.page(page, false) else {
            return false;
        };
        let guard = handle.lock();
        guard
            .replicas
            .get(key)
            .is_some_and(|entry| entry.phase() == ReplicaPhase::Ready && entry.allocation.is_some())
    }

    fn expected_fine_ids_for_target(
        &self,
        page: &PageIdentity,
        target: &ReplicaKey,
        fine_ids: &[u64],
    ) -> Vec<u64> {
        let stripe = self.registered_target_page_stripe(target);
        if stripe.is_full() {
            return fine_ids.to_vec();
        }
        let base_macro_pages = self.effective_macro_pages_for(page);
        if fine_ids.len() == base_macro_pages && base_macro_pages > 1 {
            let stride = stripe.stride as usize;
            let first = stripe.first as usize;
            return fine_ids
                .iter()
                .enumerate()
                .filter(|(idx, _)| idx % stride == first)
                .map(|(_, &fid)| fid)
                .collect();
        }
        fine_ids.to_vec()
    }

    /// True iff a fine replica copied/received on `target` should publish an entry
    /// into Redis metadata. In logical macro-page mode (`effective_macro_pages > 1`),
    /// only a macro boundary page whose ENTIRE constituent fine-page block for
    /// `target`'s stripe is already `Ready` on `target` (or included in
    /// `pending_batch_page_ids`) publishes to Redis; partial tier copies,
    /// non-boundary stripes, and sub-macro pages stay strictly local-only (`false`).
    pub(crate) fn should_publish_fine_replica_to_metadata_for_target(
        &self,
        page: &PageIdentity,
        target: &ReplicaKey,
        pending_batch_page_ids: Option<&std::collections::HashSet<u64>>,
    ) -> bool {
        if self.metadata.is_none() {
            return false;
        }
        if self.effective_macro_pages_for(page) > 1 {
            let stripe = self.registered_target_page_stripe(target);
            if !stripe.is_full() {
                // Multi-node split-DCP node holding only a strict subset of
                // `0..stride` must fall back to fine-page publication rather
                // than advertising an unserveable single-node macro boundary.
                if !self.has_complete_local_stripes_for(target) {
                    return true;
                }
                if stripe.first + 1 != stripe.stride {
                    return false;
                }
            }
            let ns = macro_page::MacroNamespace::from_page(page);
            let Some((fine_ids, _)) = self
                .macro_directory
                .full_block_template_for_boundary(&ns, page.page_id)
            else {
                return false;
            };
            let expected = self.expected_fine_ids_for_target(page, target, &fine_ids);
            if expected.is_empty() || !expected.contains(&page.page_id) {
                return false;
            }
            return expected.iter().all(|&fid| {
                fid == page.page_id
                    || pending_batch_page_ids.is_some_and(|set| set.contains(&fid))
                    || self.has_ready_replica(
                        &PageIdentity {
                            parameter: page.parameter.clone(),
                            revision: page.revision.clone(),
                            schema: page.schema.clone(),
                            component: page.component.clone(),
                            page_id: fid,
                        },
                        target,
                    )
            });
        }
        true
    }
    /// Inspect newly installed fine pages (from out-of-order tier offload or
    /// remote receive) and mirror-mount + publish any completed macro blocks on
    /// their destination pool group.
    pub(crate) async fn try_mirror_mount_and_publish_for_pages(
        &self,
        installed: &[(PageIdentity, ReplicaKey)],
    ) {
        if !self.macro_page_policy().enabled() || installed.is_empty() {
            return;
        }
        let mut seen_candidates: std::collections::HashSet<(Location, u64, bool)> =
            std::collections::HashSet::new();
        let mut candidates: Vec<(PageIdentity, ReplicaKey, Location, u64, bool)> = Vec::new();
        for (page, target_key) in installed {
            if self.effective_macro_pages_for(page) <= 1 {
                continue;
            }
            if !self.has_complete_local_stripes_for(target_key) {
                continue;
            }
            let ns = macro_page::MacroNamespace::from_page(page);
            let boundary_ids = self
                .macro_directory
                .template_boundaries_for_fine_page(&ns, page.page_id);
            let incomplete_ids = self
                .macro_directory
                .incomplete_template_boundaries_for_fine_page(&ns, page.page_id);
            if boundary_ids.is_empty() && incomplete_ids.is_empty() {
                continue;
            }
            let members = self
                .transport
                .aligned_group_locations(&target_key.location)
                .unwrap_or_default();
            let anchor_loc = members
                .iter()
                .min()
                .cloned()
                .unwrap_or_else(|| target_key.location.clone());
            for boundary_id in boundary_ids {
                if seen_candidates.insert((anchor_loc.clone(), boundary_id, true)) {
                    candidates.push((page.clone(), target_key.clone(), anchor_loc.clone(), boundary_id, true));
                }
            }
            for tail_id in incomplete_ids {
                if seen_candidates.insert((anchor_loc.clone(), tail_id, false)) {
                    candidates.push((page.clone(), target_key.clone(), anchor_loc.clone(), tail_id, false));
                }
            }
        }
        // Process complete blocks first so any superseded incomplete prefix wrapper
        // is skipped or cleanly replaced without extra churn.
        candidates.sort_by_key(|c| !c.4);
        for (template_page, target_key, anchor_loc, boundary_id, is_complete) in candidates {
            let scope = macro_page::MacroScope {
                parameter: template_page.parameter.clone(),
                revision: template_page.revision.clone(),
                schema: template_page.schema.clone(),
                anchor_location: anchor_loc,
            };
            if self.macro_directory.get_block(&scope, boundary_id).is_some() {
                continue;
            }
            let ns = scope.namespace();
            let (fine_ids, macro_index, valid_tokens) = if is_complete {
                let Some((fines, idx)) = self
                    .macro_directory
                    .full_block_template_for_boundary(&ns, boundary_id)
                else {
                    continue;
                };
                let tokens = self
                    .registered_component_page_tokens(&template_page)
                    .filter(|&ps| ps > 0)
                    .map_or(0, |ps| (fines.len().saturating_mul(ps)).min(u32::MAX as usize) as u32);
                (fines, idx, tokens)
            } else {
                let Some((fines, idx, tokens)) = self
                    .macro_directory
                    .incomplete_block_template_for_boundary(&ns, boundary_id)
                else {
                    continue;
                };
                (fines, idx, tokens)
            };
            let boundary_page = PageIdentity {
                parameter: template_page.parameter.clone(),
                revision: template_page.revision.clone(),
                schema: template_page.schema.clone(),
                component: template_page.component.clone(),
                page_id: boundary_id,
            };
            let expected_fines =
                self.expected_fine_ids_for_target(&boundary_page, &target_key, &fine_ids);
            if expected_fines.is_empty() {
                continue;
            }
            let aligned_members = self
                .transport
                .aligned_group_locations(&target_key.location)
                .unwrap_or_default();
            let expected_member_count = aligned_members.len();
            let mut mounted_fines = Vec::with_capacity(expected_fines.len());
            for &fid in &expected_fines {
                let probe = PageIdentity {
                    parameter: boundary_page.parameter.clone(),
                    revision: boundary_page.revision.clone(),
                    schema: boundary_page.schema.clone(),
                    component: boundary_page.component.clone(),
                    page_id: fid,
                };
                let fine_ready = if expected_member_count > 1 {
                    self.slot_records(&probe, &target_key)
                        .is_ok_and(|recs| {
                            recs.len() == expected_member_count
                                && recs.iter().all(|(p, rk, _)| self.has_ready_replica(p, rk))
                        })
                } else {
                    self.has_ready_replica(&probe, &target_key)
                };
                if fine_ready {
                    mounted_fines.push(fid);
                }
            }
            if mounted_fines.len() != expected_fines.len() {
                continue;
            }
            // Always anchor `MacroBlockEntry` and `ReclaimIndex` dirty notifications
            // on the canonical minimum `anchor_loc` member even when layer-wise
            // arrivals pass a non-anchor layer first in `installed`.
            let (canonical_comp, canonical_key) = if expected_member_count > 1
                && target_key.location != scope.anchor_location
            {
                self.slot_records(&boundary_page, &target_key)
                    .ok()
                    .and_then(|recs| {
                        recs.into_iter()
                            .find(|(_, rk, _)| rk.location == scope.anchor_location)
                            .map(|(p, rk, _)| (p.component, rk))
                    })
                    .unwrap_or_else(|| (boundary_page.component.clone(), target_key.clone()))
            } else {
                (boundary_page.component.clone(), target_key.clone())
            };
            let canonical_boundary_page = PageIdentity {
                parameter: boundary_page.parameter.clone(),
                revision: boundary_page.revision.clone(),
                schema: boundary_page.schema.clone(),
                component: canonical_comp.clone(),
                page_id: boundary_id,
            };
            let stripe = self.registered_target_page_stripe(&canonical_key);
            let owns_boundary = is_complete
                && (stripe.is_full() || stripe.first + 1 == stripe.stride)
                    && mounted_fines.contains(&boundary_id);
            let mut is_published = is_complete && self
                .page(&canonical_boundary_page, false)
                .ok()
                .is_some_and(|cell| {
                    cell.lock()
                        .replicas
                        .get(&canonical_key)
                        .is_some_and(|entry| entry.metadata_published)
                });
            if owns_boundary && !is_published {
                if let Some(metadata) = &self.metadata {
                    if let Ok(records) = self.slot_records(&canonical_boundary_page, &canonical_key) {
                        if !records.is_empty()
                            && (expected_member_count <= 1 || records.len() == expected_member_count)
                            && records.iter().all(|(p, rk, _)| self.has_ready_replica(p, rk))
                        {
                            let view = crate::global_param::metadata::PublicationView {
                                pages: records.iter().collect(),
                            };
                            if metadata
                                .publish_views(std::slice::from_ref(&view))
                                .await
                                .is_ok_and(|res| res.len() == 1 && res[0].is_ok())
                            {
                                is_published = true;
                                for (rec_page, rec_key, _) in &records {
                                    if let Ok(cell) = self.page(rec_page, false) {
                                        let mut guard = cell.lock();
                                        if let Some(entry) = guard.replicas.get_mut(rec_key) {
                                            entry.metadata_published = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mounted = self.macro_directory.mount_block_with_options(
                scope.clone(),
                boundary_id,
                mounted_fines.clone(),
                canonical_comp.clone(),
                canonical_key.clone(),
                macro_index,
                is_published,
                owns_boundary,
                is_complete,
                valid_tokens,
            );
            self.mark_macro_block_slots_dirty(
                &scope,
                &canonical_comp,
                &canonical_key,
                &mounted_fines,
            );
            if mounted.is_ok() && is_complete {
                if let Some(entry) = self.macro_directory.get_block(&scope, boundary_id) {
                    self.mark_checkpoint_slots_dirty(&entry.attached_checkpoints, false);
                }
            }
        }
    }

    /// Invalidate `ReclaimIndex` entries for fine pages transitioning into or
    /// out of macro ownership so the fine-page reclaim cursor never scans
    /// macro-mounted pages and promptly sees unmounted orphan pages.
    pub(crate) fn mark_macro_block_slots_dirty(
        &self,
        scope: &macro_page::MacroScope,
        anchor_component: &Arc<str>,
        anchor_key: &ReplicaKey,
        fine_page_ids: &[u64],
    ) {
        if fine_page_ids.is_empty() {
            return;
        }
        let (anchor_changes, canonical_changes) = {
            let index = self.replica_index.lock();
            let a = index
                .get(&anchor_key.location)
                .map(|pool| pool.changes.clone())
                .filter(|c| c.is_subscribed());
            let b = (scope.anchor_location != anchor_key.location)
                .then(|| {
                    index
                        .get(&scope.anchor_location)
                        .map(|pool| pool.changes.clone())
                        .filter(|c| c.is_subscribed())
                })
                .flatten();
            (a, b)
        };
        if anchor_changes.is_none() && canonical_changes.is_none() {
            return;
        }
        let mut batch = super::reclaim::ChangeBatch::default();
        for &pid in fine_page_ids {
            let probe = PageIdentity {
                parameter: scope.parameter.clone(),
                revision: scope.revision.clone(),
                schema: scope.schema.clone(),
                component: anchor_component.clone(),
                page_id: pid,
            };
            if let Ok(handle) = self.page(&probe, false) {
                let guard = handle.lock();
                if let Some(entry) = guard.replicas.get(anchor_key) {
                    if let Some(slot) = entry.allocation.as_deref().map(|a| a.slot) {
                        if let Some(ref changes) = anchor_changes {
                            batch.record(changes, slot);
                        }
                        if let Some(ref changes) = canonical_changes {
                            batch.record(changes, slot);
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn mark_checkpoint_slots_dirty(
        &self,
        checkpoints: &[(PageIdentity, ReplicaKey)],
        wake_reclaimable: bool,
    ) {
        if checkpoints.is_empty() {
            return;
        }
        let mut batch = super::reclaim::ChangeBatch::default();
        let mut woken_locations: Vec<Location> = Vec::new();
        let mut seen_woken: std::collections::HashSet<Location, ahash::RandomState> =
            std::collections::HashSet::with_hasher(ahash::RandomState::default());
        let mut loc_changes: HashMap<Location, Vec<Arc<super::reclaim::ReclaimChanges>>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        for (ckpt_page, ckpt_key) in checkpoints {
            let slot = match self.page(ckpt_page, false) {
                Ok(handle) => {
                    let guard = handle.lock();
                    guard
                        .replicas
                        .get(ckpt_key)
                        .and_then(|entry| entry.allocation.as_deref())
                        .map(|alloc| alloc.slot)
                }
                Err(_) => None,
            };
            let Some(slot) = slot else {
                continue;
            };
            let changes_list = loc_changes
                .entry(ckpt_key.location.clone())
                .or_insert_with(|| {
                    let mut members = self
                        .aligned_locations(&ckpt_key.location)
                        .unwrap_or_else(|_| vec![ckpt_key.location.clone()]);
                    if members.is_empty() {
                        members.push(ckpt_key.location.clone());
                    } else if !members.contains(&ckpt_key.location) {
                        members.push(ckpt_key.location.clone());
                    }
                    let anchor = self.anchor_location_for(&ckpt_key.location);
                    if !members.contains(&anchor) {
                        members.push(anchor);
                    }
                    let index = self.replica_index.lock();
                    let mut out = Vec::with_capacity(members.len());
                    for member in members {
                        if wake_reclaimable && seen_woken.insert(member.clone()) {
                            woken_locations.push(member.clone());
                        }
                        if let Some(pool) = index.get(&member) {
                            if pool.changes.is_subscribed() {
                                out.push(pool.changes.clone());
                            }
                        }
                    }
                    out
                });
            for changes in changes_list.iter() {
                batch.record(changes, slot);
            }
        }
        drop(batch);
        if wake_reclaimable && !woken_locations.is_empty() {
            if let Some(events) = self.capacity_events() {
                events.reclaimable(&woken_locations);
            }
        }
    }

    pub(crate) fn mark_unmounted_macro_slots_dirty(
        &self,
        scope: &macro_page::MacroScope,
        unmounted: &macro_page::UnmountResult,
    ) {
        self.mark_macro_block_slots_dirty(
            scope,
            &unmounted.entry.anchor_component,
            &unmounted.entry.anchor_key,
            &unmounted.releasable_fine_page_ids,
        );
        self.mark_checkpoint_slots_dirty(&unmounted.releasable_checkpoints, true);
    }

    /// Locate a ready local non-primary backup replica of `identity` residing on
    /// a strictly colder tier than `source` (same endpoint, epoch, and layout).
    fn find_colder_ready_backup(&self, identity: &PageIdentity, source: &ReplicaKey) -> Option<ReplicaKey> {
        let src_coldness = storage_coldness(&source.location.storage);
        if src_coldness >= 2 {
            return None;
        }
        let handle = self.page(identity, false).ok()?;
        let guard = handle.lock();
        guard
            .replicas
            .iter()
            .filter(|(other_key, entry)| {
                other_key.location.endpoint == source.location.endpoint
                    && other_key.location.epoch == source.location.epoch
                    && other_key.layout == source.layout
                    && other_key.location != source.location
                    && !self.is_primary_l1_location(&other_key.location)
                    && storage_coldness(&other_key.location.storage) > src_coldness
                    && entry.phase() == ReplicaPhase::Ready
                    && entry.publication_owner.is_none()
                    && entry.allocation.is_some()
            })
            .min_by_key(|(other_key, _)| storage_coldness(&other_key.location.storage))
            .map(|(other_key, _)| other_key.as_ref().clone())
    }

    /// Retire offloaded source replicas after backup to a colder tier.
    /// Unmounted fine pages use `evict_if_backed[_batch]`; fine pages belonging
    /// to live macro blocks never punch holes and instead attempt whole-block
    /// `evict_macro_block(..., backed_only = true)` once all constituent fine
    /// pages are backed on another local tier.
    pub(crate) async fn retire_offloaded_source_pages(
        &self,
        identities: &[PageIdentity],
        source: &ReplicaKey,
    ) -> Vec<OffloadRetirement> {
        if identities.is_empty() {
            return Vec::new();
        }
        if !self.macro_page_policy().enabled() {
            return self
                .evict_if_backed_batch_partial(identities, source)
                .await
                .into_iter()
                .map(|err| match err {
                    None => OffloadRetirement::Retired,
                    Some(msg) => OffloadRetirement::Failed(msg),
                })
                .collect();
        }
        let members = match self.aligned_locations(&source.location) {
            Ok(members) => members,
            Err(err) => return vec![OffloadRetirement::Failed(err.to_string()); identities.len()],
        };
        let anchor_location = members
            .iter()
            .min()
            .cloned()
            .unwrap_or_else(|| source.location.clone());
        let mut outcomes = vec![OffloadRetirement::Retired; identities.len()];
        let mut unmounted: Vec<(usize, PageIdentity)> = Vec::new();
        let mut mounted_parents: Vec<(usize, Vec<(macro_page::MacroScope, u64)>)> = Vec::new();
        let mut unique_macros: Vec<(macro_page::MacroScope, u64)> = Vec::new();
        let mut seen_macros: std::collections::HashSet<(macro_page::MacroScope, u64)> =
            std::collections::HashSet::new();
        for (idx, identity) in identities.iter().enumerate() {
            let scope = macro_page::MacroScope {
                parameter: identity.parameter.clone(),
                revision: identity.revision.clone(),
                schema: identity.schema.clone(),
                anchor_location: anchor_location.clone(),
            };
            let mut parents: Vec<(macro_page::MacroScope, u64)> = self
                .macro_directory
                .parent_macro_blocks_for_fine_page(&scope, identity.page_id)
                .into_iter()
                .map(|macro_id| (scope.clone(), macro_id))
                .collect();
            let ckpt_parents = self
                .macro_directory
                .parent_macro_blocks_for_checkpoint(identity, source);
            if !ckpt_parents.is_empty() {
                let rebound = match self.find_colder_ready_backup(identity, source) {
                    Some(backup_key)
                        if self
                            .macro_directory
                            .rebind_checkpoint_replica(identity, source, &backup_key) =>
                    {
                        self.mark_checkpoint_slots_dirty(
                            &[
                                (identity.clone(), source.clone()),
                                (identity.clone(), backup_key),
                            ],
                            true,
                        );
                        true
                    }
                    _ => false,
                };
                if !rebound {
                    for ckpt_parent in ckpt_parents {
                        if !parents.contains(&ckpt_parent) {
                            parents.push(ckpt_parent);
                        }
                    }
                }
            }
            if parents.is_empty() {
                unmounted.push((idx, identity.clone()));
            } else {
                for parent in &parents {
                    if seen_macros.insert(parent.clone()) {
                        unique_macros.push(parent.clone());
                    }
                }
                mounted_parents.push((idx, parents));
            }
        }
        if !unmounted.is_empty() {
            let batch_ids: Vec<PageIdentity> = unmounted.iter().map(|(_, id)| id.clone()).collect();
            for ((idx, _), err) in unmounted
                .into_iter()
                .zip(self.evict_if_backed_batch_partial(&batch_ids, source).await)
            {
                outcomes[idx] = match err {
                    None => OffloadRetirement::Retired,
                    Some(msg) => OffloadRetirement::Failed(msg),
                };
            }
        }
        let empty_protected = std::collections::HashSet::new();
        let mut macro_results: HashMap<(macro_page::MacroScope, u64), OffloadRetirement> =
            HashMap::with_capacity(unique_macros.len());
        for (scope, macro_id) in unique_macros {
            let outcome = match self
                .evict_macro_block(&scope, macro_id, &empty_protected, true)
                .await
            {
                Ok(_) | Err(DataFlowError::NotFound(_)) => OffloadRetirement::Retired,
                Err(DataFlowError::Busy(msg))
                    if msg.contains("complete reclaim backup unavailable") =>
                {
                    OffloadRetirement::DeferredPartialMacro
                }
                Err(err) => OffloadRetirement::Failed(err.to_string()),
            };
            macro_results.insert((scope, macro_id), outcome);
        }
        for (idx, parents) in mounted_parents {
            let mut agg = OffloadRetirement::Retired;
            for parent in parents {
                match macro_results.get(&parent) {
                    Some(OffloadRetirement::Failed(msg)) => {
                        agg = OffloadRetirement::Failed(msg.clone());
                        break;
                    }
                    Some(OffloadRetirement::DeferredPartialMacro) => {
                        agg = OffloadRetirement::DeferredPartialMacro;
                    }
                    _ => {}
                }
            }
            outcomes[idx] = agg;
        }
        outcomes
    }

    /// Select idle fine pages belonging to the oldest mounted macro block(s) on
    /// `source` so bounded `batch_pages` tiering waves finish backing one macro
    /// block coherently instead of scattering across blocks.
    pub(crate) fn macro_coherent_offload_candidates(
        &self,
        source: &ReplicaKey,
        target: &ReplicaKey,
        target_component: Option<&str>,
        filter_scope: Option<(&str, &str, &str, &str)>,
        retire_source: bool,
        limit: usize,
    ) -> Vec<PageIdentity> {
        if !self.macro_page_policy().enabled() || limit == 0 {
            return Vec::new();
        }
        let members = self
            .aligned_locations(&source.location)
            .unwrap_or_default();
        let anchor_location = members
            .iter()
            .min()
            .cloned()
            .unwrap_or_else(|| source.location.clone());
        let bounded_scan = limit.saturating_mul(4).max(64);
        let mut blocks = self
            .macro_directory
            .eviction_candidates_for_location_bounded(&anchor_location, bounded_scan);
        if blocks.is_empty() {
            return Vec::new();
        }
        if blocks.len() == bounded_scan && filter_scope.is_some() {
            blocks = self
                .macro_directory
                .eviction_candidates_for_location(&anchor_location);
        }
        let freq_epoch = self.macro_directory.current_epoch();
        let mut ordered_blocks: Vec<(bool, u8, std::time::Instant, u32, macro_page::MacroBlockEntry)> =
            Vec::with_capacity(blocks.len());
        for entry in blocks {
            let ns = super::super::prefix_topology::PrefixNamespace::new(
                entry.key.scope.parameter.clone(),
                entry.key.scope.revision.clone(),
                entry.key.scope.schema.clone(),
            );
            let policy = self.match_policy_for(&entry.key.scope.parameter).eviction_policy;
            let (releasable_mounted, releasable_full) = self
                .macro_directory
                .releasable_fines_for_block(
                    &entry.key.scope,
                    entry.key.macro_page_id,
                    &entry.fine_page_ids,
                );
            let is_leaf = self.prefix_topology.can_evict_macro_block(
                &ns,
                &releasable_mounted,
                &releasable_full,
                &entry.key.scope.anchor_location,
                true,
                policy,
            );
            if retire_source && !is_leaf {
                continue;
            }
            let (eff_touched, depth) = self
                .prefix_topology
                .node_touched_and_depth(&ns, entry.key.macro_page_id)
                .map(|(t, d)| (t.max(entry.touched), d))
                .unwrap_or((entry.touched, entry.macro_index));
            let freq_tier = entry.frequency_tier(freq_epoch);
            ordered_blocks.push((!is_leaf, freq_tier, eff_touched, depth, entry));
        }
        ordered_blocks.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| b.4.macro_index.cmp(&a.4.macro_index))
        });
        let mut ready_to_retire: Vec<PageIdentity> = Vec::new();
        let mut partial_missing: Vec<PageIdentity> = Vec::new();
        let mut fresh_missing: Vec<PageIdentity> = Vec::new();
        let aligned_target_members = if target_component.is_none() {
            self.aligned_locations(&target.location)
                .map(|m| m.len())
                .unwrap_or(0)
        } else {
            0
        };
        for (_, _, _, _, entry) in ordered_blocks {
            if let Some((param, rev, schema, _)) = filter_scope {
                if entry.key.scope.parameter.as_ref() != param
                    || entry.key.scope.revision.as_ref() != rev
                    || entry.key.scope.schema.as_ref() != schema
                {
                    continue;
                }
            }
            let Some(&first_fid) = entry.fine_page_ids.first() else {
                continue;
            };
            let source_component: Arc<str> = if &entry.anchor_key == source {
                entry.anchor_component.clone()
            } else {
                let probe = PageIdentity {
                    parameter: entry.key.scope.parameter.clone(),
                    revision: entry.key.scope.revision.clone(),
                    schema: entry.key.scope.schema.clone(),
                    component: entry.anchor_component.clone(),
                    page_id: first_fid,
                };
                let Ok(records) = self.slot_records(&probe, &entry.anchor_key) else {
                    continue;
                };
                let Some((matched_id, _, _)) = records.into_iter().find(|(_, rk, _)| rk == source) else {
                    continue;
                };
                matched_id.component
            };
            if let Some((_, _, _, expected_comp)) = filter_scope {
                if source_component.as_ref() != expected_comp {
                    continue;
                }
            }
            let mut block_missing: Vec<PageIdentity> = Vec::new();
            let mut block_backed_idle: Vec<PageIdentity> = Vec::new();
            let mut block_backed_on_target: Vec<PageIdentity> = Vec::new();
            let mut block_busy: usize = 0;
            for &fid in &entry.fine_page_ids {
                let source_page = PageIdentity {
                    parameter: entry.key.scope.parameter.clone(),
                    revision: entry.key.scope.revision.clone(),
                    schema: entry.key.scope.schema.clone(),
                    component: source_component.clone(),
                    page_id: fid,
                };
                let target_page = if let Some(tcomp) = target_component {
                    PageIdentity {
                        parameter: source_page.parameter.clone(),
                        revision: source_page.revision.clone(),
                        schema: source_page.schema.clone(),
                        component: Arc::from(tcomp),
                        page_id: fid,
                    }
                } else {
                    source_page.clone()
                };
                let on_target = if aligned_target_members > 1 {
                    self.slot_records(&target_page, target)
                        .is_ok_and(|recs| recs.len() == aligned_target_members)
                } else {
                    self.has_ready_replica(&target_page, target)
                };
                let backed = on_target
                    || self.has_cold_backup_at_or_below(
                        &target_page,
                        source,
                        target,
                        &members,
                        aligned_target_members,
                    );
                let idle = self.is_idle_replica(&source_page, source);
                if !idle {
                    if self.has_ready_replica(&source_page, source) {
                        block_busy += 1;
                    }
                    continue;
                }
                if backed {
                    if on_target {
                        block_backed_on_target.push(source_page.clone());
                    }
                    block_backed_idle.push(source_page);
                } else {
                    block_missing.push(source_page);
                }
            }
            if retire_source
                && block_busy == 0
                && block_missing.is_empty()
                && !block_backed_idle.is_empty()
            {
                // Pick the block's unique tail/boundary page (last fine page)
                // rather than `fine_page_ids[0]` so `retire_offloaded_source_pages`
                // targets strictly this macro block and never drags sibling
                // overlapping blocks sharing a prefix root.
                if let Some(one) = block_backed_on_target
                    .into_iter()
                    .next_back()
                    .or_else(|| block_backed_idle.into_iter().next_back())
                {
                    ready_to_retire.push(one);
                }
            } else if !block_missing.is_empty() && !block_backed_idle.is_empty() {
                partial_missing.extend(block_missing);
            } else if !block_missing.is_empty() {
                fresh_missing.extend(block_missing);
            }
            if ready_to_retire.len() + partial_missing.len() >= limit {
                break;
            }
        }
        let mut out = Vec::with_capacity(limit);
        let mut seen: std::collections::HashSet<PageIdentity> = std::collections::HashSet::new();
        for page in ready_to_retire
            .into_iter()
            .chain(partial_missing)
            .chain(fresh_missing)
        {
            if out.len() >= limit {
                break;
            }
            if seen.insert(page.clone()) {
                out.push(page);
            }
        }
        out
    }

    /// Returns true if `identity` on `key` (or its aligned pool group) is mounted
    /// inside a live macro block or attached as a macro boundary checkpoint.
    pub(crate) fn is_macro_mounted_fine_page(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        members: &[Location],
    ) -> bool {
        if !self.macro_page_policy().enabled() {
            return false;
        }
        let anchor_location = members
            .iter()
            .min()
            .cloned()
            .unwrap_or_else(|| key.location.clone());
        let scope = macro_page::MacroScope {
            parameter: identity.parameter.clone(),
            revision: identity.revision.clone(),
            schema: identity.schema.clone(),
            anchor_location,
        };
        self.macro_directory
            .is_fine_or_checkpoint_protected(&scope, identity, key)
    }

    /// Expand `pages` into logical protection keys covering every constituent fine
    /// page of any macro block template that contains a page in `pages`.
    /// Used by target-tier reclaim during macro-coherent offload so partial macro
    /// pages already landed on the destination tier are never evicted to make room
    /// for the remaining pages of the very same macro block.
    pub(crate) fn expand_macro_protected_keys(
        &self,
        pages: &[PageIdentity],
    ) -> std::collections::HashSet<LogicalPageKey> {
        let mut protected: std::collections::HashSet<LogicalPageKey> =
            pages.iter().map(PageIdentity::logical_key).collect();
        if !self.macro_page_policy().enabled() || pages.is_empty() {
            return protected;
        }
        let mut seen_boundaries: std::collections::HashSet<(Arc<str>, Arc<str>, Arc<str>, u64), ahash::RandomState> =
            std::collections::HashSet::with_hasher(ahash::RandomState::default());
        for page in pages {
            let ns = macro_page::MacroNamespace::from_page(page);
            for boundary_id in self
                .macro_directory
                .template_boundaries_for_fine_page(&ns, page.page_id)
            {
                if !seen_boundaries.insert((
                    page.parameter.clone(),
                    page.revision.clone(),
                    page.schema.clone(),
                    boundary_id,
                )) {
                    continue;
                }
                if let Some((fine_ids, _)) = self
                    .macro_directory
                    .full_block_template_for_boundary(&ns, boundary_id)
                {
                    for fid in fine_ids {
                        protected.insert((
                            page.parameter.clone(),
                            page.revision.clone(),
                            page.schema.clone(),
                            fid,
                        ));
                    }
                }
            }
        }
        protected
    }

    /// Macro-atomic eviction for one mounted logical macro block on `anchor_location`:
    /// 1. Validates that no private fine page or checkpoint is
    ///    currently leased by an active reader or in `protected`;
    /// 2. Unmounts the macro block from `MacroDirectory` (decrementing `macro_refcount`
    ///    on all constituent fine pages);
    /// 3. Withdraws the single published boundary `macro_page_id` from Redis FIRST
    ///    (before freeing ANY physical fine page), then physically frees ONLY the fine pages whose
    ///    `macro_refcount` reached `0` (shared prefix fine pages still mounted by
    ///    sibling macro blocks remain intact!).
    /// On any pre-flight Busy or metadata withdrawal failure, restores the macro block mount cleanly.
    pub async fn evict_macro_block(
        &self,
        scope: &macro_page::MacroScope,
        macro_page_id: u64,
        protected: &std::collections::HashSet<LogicalPageKey>,
        backed_only: bool,
    ) -> Result<usize> {
        let (kv_freed, ckpt_freed) = self
            .evict_macro_block_detailed(scope, macro_page_id, protected, backed_only)
            .await?;
        Ok(kv_freed + ckpt_freed)
    }

    pub(crate) async fn evict_macro_block_detailed(
        &self,
        scope: &macro_page::MacroScope,
        macro_page_id: u64,
        protected: &std::collections::HashSet<LogicalPageKey>,
        backed_only: bool,
    ) -> Result<(usize, usize)> {
        struct EvictReservationGuard<'a> {
            directory: &'a macro_page::MacroDirectory,
            scope: macro_page::MacroScope,
            macro_page_id: u64,
            armed: bool,
        }
        impl Drop for EvictReservationGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.directory.abort_evict_block(&self.scope, self.macro_page_id);
                }
            }
        }
        let Some(pending) = self.macro_directory.begin_evict_block(scope, macro_page_id) else {
            return Err(DataFlowError::NotFound("macro block not mounted".into()));
        };
        let mut reservation = EvictReservationGuard {
            directory: &self.macro_directory,
            scope: scope.clone(),
            macro_page_id,
            armed: true,
        };
        let entry = &pending.entry;
        let mk_id = |pid: u64| PageIdentity {
            parameter: scope.parameter.clone(),
            revision: scope.revision.clone(),
            schema: scope.schema.clone(),
            component: entry.anchor_component.clone(),
            page_id: pid,
        };
        let fine_protected = pending
            .releasable_fine_page_ids
            .iter()
            .any(|&pid| protected.contains(&mk_id(pid).logical_key()));
        if fine_protected {
            return Err(DataFlowError::Busy("macro block contains protected fine page".into()));
        }
        let mut present_fine_ids: Vec<u64> = Vec::with_capacity(pending.releasable_fine_page_ids.len());
        let mut any_fine_protected = false;
        for &pid in &pending.releasable_fine_page_ids {
            let id = mk_id(pid);
            match self.idle_slot_records_with_handles(&id, &entry.anchor_key, false) {
                Ok(_) => present_fine_ids.push(pid),
                Err(DataFlowError::NotFound(_)) => continue,
                Err(DataFlowError::Busy(_)) => {
                    // Protected replicas may still be retired from this tier iff
                    // a verified complete local cold backup is retained below.
                    match self.idle_slot_records_with_handles(&id, &entry.anchor_key, true) {
                        Ok(_) => {
                            any_fine_protected = true;
                            present_fine_ids.push(pid);
                        }
                        Err(DataFlowError::NotFound(_)) => continue,
                        Err(err) => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
        let require_fine_backups = backed_only || any_fine_protected;
        let storage_rank = |storage: &crate::memory::StorageMedium| -> u8 {
            match storage {
                crate::memory::StorageMedium::Device { .. } => 0,
                crate::memory::StorageMedium::Host { .. } => 1,
                crate::memory::StorageMedium::File { .. } => 2,
            }
        };
        let scope_rank = storage_rank(&scope.anchor_location.storage);
        let mut present_checkpoints: Vec<(PageIdentity, ReplicaKey)> =
            Vec::with_capacity(pending.releasable_checkpoints.len());
        let mut any_ckpt_protected = false;
        let mut seen_ckpt_groups: std::collections::HashSet<(LogicalPageKey, Location)> =
            std::collections::HashSet::new();
        for (ckpt_page, ckpt_key) in &pending.releasable_checkpoints {
            if require_fine_backups && storage_rank(&ckpt_key.location.storage) > scope_rank {
                continue;
            }
            if protected.contains(&ckpt_page.logical_key()) {
                return Err(DataFlowError::Busy("macro block contains protected checkpoint page".into()));
            }
            let ckpt_anchor = self.anchor_location_for(&ckpt_key.location);
            if !seen_ckpt_groups.insert((ckpt_page.logical_key(), ckpt_anchor)) {
                continue;
            }
            match self.idle_slot_records_with_handles(ckpt_page, ckpt_key, false) {
                Ok(_) => present_checkpoints.push((ckpt_page.clone(), ckpt_key.clone())),
                Err(DataFlowError::NotFound(_)) => continue,
                Err(DataFlowError::Busy(_)) => {
                    match self.idle_slot_records_with_handles(ckpt_page, ckpt_key, true) {
                        Ok(_) => {
                            any_ckpt_protected = true;
                            present_checkpoints.push((ckpt_page.clone(), ckpt_key.clone()));
                        }
                        Err(DataFlowError::NotFound(_)) => continue,
                        Err(err) => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
        let members = self
            .aligned_locations(&entry.anchor_key.location)
            .unwrap_or_else(|_| vec![entry.anchor_key.location.clone()]);
        let effective_members = if members.is_empty() {
            vec![entry.anchor_key.location.clone()]
        } else {
            members
        };
        let require_ckpt_backups = backed_only || any_ckpt_protected;
        let mut preflight_backups = if require_fine_backups && !present_fine_ids.is_empty() {
            let all_ids: Vec<PageIdentity> = present_fine_ids
                .iter()
                .map(|&pid| mk_id(pid))
                .collect();
            Some(self.retain_reclaim_backups(&all_ids, &entry.anchor_key, &effective_members)?)
        } else {
            None
        };
        let mut preflight_ckpt_backups = if require_ckpt_backups && !present_checkpoints.is_empty() {
            let mut retained = Vec::with_capacity(present_checkpoints.len());
            for (ckpt_page, ckpt_key) in &present_checkpoints {
                let ckpt_members = self
                    .aligned_locations(&ckpt_key.location)
                    .ok()
                    .filter(|m| !m.is_empty())
                    .unwrap_or_else(|| vec![ckpt_key.location.clone()]);
                let ckpt_ids = vec![ckpt_page.clone()];
                retained.push(self.retain_reclaim_backups(&ckpt_ids, ckpt_key, &ckpt_members)?);
            }
            Some(retained)
        } else {
            None
        };
        // Keep `reservation` armed (`evicting` + `fine_to_macros` + `checkpoint_to_macros`)
        // across metadata withdrawal AND physical slot retirement so no concurrent
        // `ReclaimCursor` or `TierMaintenance` worker can steal individual constituent
        // fine pages mid-eviction.
        if entry.published {
            if let Some(metadata) = &self.metadata {
                let boundary_id = mk_id(macro_page_id);
                if let Ok(records) = self.slot_records(&boundary_id, &entry.anchor_key) {
                    if !records.is_empty() {
                        metadata.withdraw_batch(&records).await?;
                        for (rec_page, rec_key, _) in &records {
                            if let Ok(cell) = self.page(rec_page, false) {
                                let mut guard = cell.lock();
                                if let Some(rep_entry) = guard.replicas.get_mut(rec_key) {
                                    rep_entry.metadata_published = false;
                                }
                            }
                        }
                    }
                }
            }
            self.macro_directory.mark_block_unpublished(scope, macro_page_id);
        }
        for sibling in &pending.published_siblings {
            if let Some(metadata) = &self.metadata {
                let sibling_boundary = PageIdentity {
                    parameter: sibling.key.scope.parameter.clone(),
                    revision: sibling.key.scope.revision.clone(),
                    schema: sibling.key.scope.schema.clone(),
                    component: sibling.anchor_component.clone(),
                    page_id: macro_page_id,
                };
                if let Ok(records) = self.slot_records(&sibling_boundary, &sibling.anchor_key) {
                    if !records.is_empty() {
                        metadata.withdraw_batch(&records).await?;
                        for (rec_page, rec_key, _) in &records {
                            if let Ok(cell) = self.page(rec_page, false) {
                                let mut guard = cell.lock();
                                if let Some(rep_entry) = guard.replicas.get_mut(rec_key) {
                                    rep_entry.metadata_published = false;
                                }
                            }
                        }
                    }
                }
            }
            self.macro_directory
                .mark_block_unpublished(&sibling.key.scope, macro_page_id);
        }
        let solo_fine_ids = self
            .macro_directory
            .filter_solo_fine_pages(scope, macro_page_id, &present_fine_ids);
        if solo_fine_ids.is_empty() && present_checkpoints.is_empty() {
            reservation.armed = false;
            if let Some(unmounted) = self.macro_directory.commit_evict_block(scope, macro_page_id) {
                self.mark_unmounted_macro_slots_dirty(scope, &unmounted);
            }
            return Ok((0, 0));
        }
        // 2. Physically retire all private fine pages in bounded aligned waves while
        //    the macro reservation still shields them from concurrent fine evictors.
        let mut freed_kv_pages = 0usize;
        let max_pages_per_wave =
            (crate::global_param::replicas::MAX_EVICTION_ROWS / effective_members.len().max(1)).max(1);
        let can_reuse_preflight = require_fine_backups
            && preflight_backups.is_some()
            && solo_fine_ids.len() == present_fine_ids.len()
            && solo_fine_ids.len() <= max_pages_per_wave;
        for chunk in solo_fine_ids.chunks(max_pages_per_wave) {
            let ids: Vec<PageIdentity> = chunk.iter().map(|&pid| mk_id(pid)).collect();
            let backups = if can_reuse_preflight {
                preflight_backups.take()
            } else if require_fine_backups {
                match self.retain_reclaim_backups(&ids, &entry.anchor_key, &effective_members) {
                    Ok(b) => Some(b),
                    Err(err) => {
                        if freed_kv_pages > 0 {
                            reservation.armed = false;
                            if let Some(unmounted) = self.macro_directory.commit_evict_block(scope, macro_page_id) {
                                self.mark_unmounted_macro_slots_dirty(scope, &unmounted);
                            }
                        }
                        return Err(err);
                    }
                }
            } else {
                None
            };
            match self
                .claim_retirement_slots(&ids, &entry.anchor_key, &effective_members, backups.as_ref())
                .map_err(Into::into)
            {
                Ok(claim) => match claim.retire().await {
                    Ok(()) => freed_kv_pages += ids.len(),
                    Err(err) => {
                        if freed_kv_pages > 0 {
                            reservation.armed = false;
                            if let Some(unmounted) = self.macro_directory.commit_evict_block(scope, macro_page_id) {
                                self.mark_unmounted_macro_slots_dirty(scope, &unmounted);
                            }
                        }
                        return Err(err);
                    }
                },
                Err(err) => {
                    if freed_kv_pages > 0 {
                        reservation.armed = false;
                        if let Some(unmounted) = self.macro_directory.commit_evict_block(scope, macro_page_id) {
                            self.mark_unmounted_macro_slots_dirty(scope, &unmounted);
                        }
                    }
                    return Err(err);
                }
            }
        }
        drop(preflight_backups);
        // 3. Co-evict private boundary Linear/SWA checkpoint small-page(s) mounted
        //    solely on this macro block (1 combined checkpoint per macro page).
        let mut freed_ckpt_pages = 0usize;
        let mut ckpt_backup_iter = preflight_ckpt_backups.take().into_iter().flatten();
        for (ckpt_page, ckpt_key) in &present_checkpoints {
            let ckpt_members = self
                .aligned_locations(&ckpt_key.location)
                .ok()
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| vec![ckpt_key.location.clone()]);
            let ckpt_ids = vec![ckpt_page.clone()];
            let backups = if require_ckpt_backups {
                ckpt_backup_iter
                    .next()
                    .or_else(|| self.retain_reclaim_backups(&ckpt_ids, ckpt_key, &ckpt_members).ok())
            } else {
                None
            };
            if require_ckpt_backups && backups.is_none() {
                continue;
            }
            if let Ok(claim) = self.claim_retirement_slots(&ckpt_ids, ckpt_key, &ckpt_members, backups.as_ref()) {
                if claim.retire().await.is_ok() {
                    freed_ckpt_pages += 1;
                }
            }
        }
        reservation.armed = false;
        if let Some(unmounted) = self.macro_directory.commit_evict_block(scope, macro_page_id) {
            self.mark_unmounted_macro_slots_dirty(scope, &unmounted);
        }
        Ok((freed_kv_pages, freed_ckpt_pages))
    }

    /// Evict coldest checkpoint-bearing macro block group(s) whose attached
    /// Linear/SWA boundary checkpoint resides in `checkpoint_anchor_loc`'s
    /// aligned pool group until at least `target_ckpt_pages` checkpoint slots
    /// are freed.
    ///
    /// Unlike KV-tier eviction, a checkpoint pool can hit capacity while the KV
    /// tier(s) hosting its parent macro block (e.g. CPU L2) still hold non-macro
    /// tail descendants and are NOT themselves full. We therefore:
    /// 1. Group all live tier mounts sharing the same `macro_page_id` (since a
    ///    checkpoint slot only frees once its last referencing mount unmounts);
    /// 2. Pre-verify the checkpoint and releasable KV pages across all mounts;
    /// 3. Retire idle external tail descendants across ALL tiers in strict
    ///    deepest-leaf-first post-order (`collect_all_tail_descendants_for_set`
    ///    + `retire_union_descendants`);
    /// 4. Evict every tier mount of that macro block (Device first, Host/File
    ///    last), dropping `checkpoint_refcount` to `0` and freeing the aligned
    ///    checkpoint slot atomically.
    pub(super) async fn evict_macro_blocks_for_checkpoint_capacity(
        &self,
        checkpoint_anchor_loc: &Location,
        target_ckpt_pages: usize,
        protected: &std::collections::HashSet<LogicalPageKey>,
    ) -> usize {
        if target_ckpt_pages == 0 {
            return 0;
        }
        const MAX_DESCENDANT_VICTIMS: usize = 1024;
        let ckpt_members = self
            .aligned_locations(checkpoint_anchor_loc)
            .ok()
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| vec![checkpoint_anchor_loc.clone()]);
        let ckpt_member_set: std::collections::HashSet<&Location> = ckpt_members.iter().collect();
        let mut freed = 0usize;
        let mut attempted_failed: std::collections::HashSet<(macro_page::MacroNamespace, u64)> =
            std::collections::HashSet::new();
        let mut anchor_cache: HashMap<Location, Location, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        while freed < target_ckpt_pages {
            let candidates = self
                .macro_directory
                .eviction_candidates_for_checkpoint_locations(&ckpt_members);
            if candidates.is_empty() {
                break;
            }
            let freq_epoch = self.macro_directory.current_epoch();
            let mut grouped: HashMap<
                (macro_page::MacroNamespace, u64),
                Vec<macro_page::MacroBlockEntry>,
                ahash::RandomState,
            > = HashMap::with_hasher(ahash::RandomState::default());
            for entry in candidates {
                let group_key = (entry.key.scope.namespace(), entry.key.macro_page_id);
                if attempted_failed.contains(&group_key) {
                    continue;
                }
                grouped
                    .entry(group_key)
                    .or_default()
                    .push(entry);
            }
            if grouped.is_empty() {
                break;
            }
            let mut ordered: Vec<(
                u8,
                std::time::Instant,
                u32,
                u32,
                macro_page::MacroNamespace,
                u64,
                Vec<macro_page::MacroBlockEntry>,
            )> = Vec::with_capacity(grouped.len());
            for ((macro_ns, macro_page_id), mounts) in grouped {
                let mut max_freq = 0u8;
                let mut max_touched = mounts[0].touched;
                let mut max_depth = mounts[0].macro_index;
                let mut max_macro_idx = mounts[0].macro_index;
                for m in &mounts {
                    max_freq = max_freq.max(m.frequency_tier(freq_epoch));
                    let ns = super::super::prefix_topology::PrefixNamespace::new(
                        m.key.scope.parameter.clone(),
                        m.key.scope.revision.clone(),
                        m.key.scope.schema.clone(),
                    );
                    let (eff_t, depth) = self
                        .prefix_topology
                        .node_touched_and_depth(&ns, macro_page_id)
                        .map(|(t, d)| (t.max(m.touched), d))
                        .unwrap_or((m.touched, m.macro_index));
                    max_touched = max_touched.max(eff_t);
                    max_depth = max_depth.max(depth);
                    max_macro_idx = max_macro_idx.max(m.macro_index);
                }
                ordered.push((
                    max_freq,
                    max_touched,
                    max_depth,
                    max_macro_idx,
                    macro_ns,
                    macro_page_id,
                    mounts,
                ));
            }
            ordered.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| b.3.cmp(&a.3))
                    .then_with(|| a.5.cmp(&b.5))
                    .then_with(|| a.4.cmp(&b.4))
            });
            let mut made_progress = false;
            for (_, _, _, _, macro_ns, macro_page_id, mut mounts) in ordered {
                if freed >= target_ckpt_pages {
                    break;
                }
                let group_key = (macro_ns.clone(), macro_page_id);
                let mut seen_ckpts: std::collections::HashSet<(LogicalPageKey, Location)> =
                    std::collections::HashSet::new();
                let mut ckpt_ok = true;
                let mut has_target_ckpt = false;
                for m in &mounts {
                    for (ckpt_page, ckpt_key) in &m.attached_checkpoints {
                        let ckpt_anchor = anchor_cache
                            .entry(ckpt_key.location.clone())
                            .or_insert_with(|| self.anchor_location_for(&ckpt_key.location))
                            .clone();
                        if !seen_ckpts.insert((ckpt_page.logical_key(), ckpt_anchor)) {
                            continue;
                        }
                        if protected.contains(&ckpt_page.logical_key()) {
                            ckpt_ok = false;
                            break;
                        }
                        match self.idle_slot_records_with_handles(ckpt_page, ckpt_key, false) {
                            Ok(_) => {
                                if ckpt_member_set.contains(&ckpt_key.location) {
                                    has_target_ckpt = true;
                                }
                            }
                            Err(DataFlowError::NotFound(_)) => {}
                            Err(_) => {
                                ckpt_ok = false;
                                break;
                            }
                        }
                    }
                    if !ckpt_ok {
                        break;
                    }
                }
                if !ckpt_ok || !has_target_ckpt {
                    attempted_failed.insert(group_key);
                    continue;
                }
                let (global_releasable, tier_only_releasable) = self
                    .macro_directory
                    .classify_macro_group_releasable_fines(&macro_ns, macro_page_id, &mounts);
                let global_set: std::collections::HashSet<u64> =
                    global_releasable.iter().copied().collect();
                let tier_only_set: std::collections::HashSet<(u64, Location)> =
                    tier_only_releasable.iter().cloned().collect();
                let mut mounts_ok = true;
                for m in &mounts {
                    let scope = &m.key.scope;
                    for &pid in &m.fine_page_ids {
                        if !global_set.contains(&pid)
                            && !tier_only_set.contains(&(pid, scope.anchor_location.clone()))
                        {
                            continue;
                        }
                        let id = PageIdentity {
                            parameter: scope.parameter.clone(),
                            revision: scope.revision.clone(),
                            schema: scope.schema.clone(),
                            component: m.anchor_component.clone(),
                            page_id: pid,
                        };
                        if protected.contains(&id.logical_key()) {
                            mounts_ok = false;
                            break;
                        }
                        match self.idle_slot_records_with_handles(&id, &m.anchor_key, false) {
                            Ok(_) | Err(DataFlowError::NotFound(_)) => {}
                            Err(_) => {
                                mounts_ok = false;
                                break;
                            }
                        }
                    }
                    if !mounts_ok {
                        break;
                    }
                }
                if !mounts_ok {
                    attempted_failed.insert(group_key);
                    continue;
                }
                let full_fines = self
                    .macro_directory
                    .full_block_template_for_boundary(&macro_ns, macro_page_id)
                    .map(|(fines, _)| fines)
                    .unwrap_or_else(|| {
                        let mut union = Vec::new();
                        let mut seen = std::collections::HashSet::new();
                        for m in &mounts {
                            for &pid in &m.fine_page_ids {
                                if seen.insert(pid) {
                                    union.push(pid);
                                }
                            }
                        }
                        union
                    });
                let evicted_tiers: Vec<Location> = mounts
                    .iter()
                    .map(|m| m.key.scope.anchor_location.clone())
                    .collect();
                let first = &mounts[0];
                let ns = super::super::prefix_topology::PrefixNamespace::new(
                    first.key.scope.parameter.clone(),
                    first.key.scope.revision.clone(),
                    first.key.scope.schema.clone(),
                );
                let Some(victims) = self.prefix_topology.collect_all_tail_descendants_for_set(
                    &ns,
                    &full_fines,
                    &evicted_tiers,
                    &global_releasable,
                    &tier_only_releasable,
                    MAX_DESCENDANT_VICTIMS,
                ) else {
                    attempted_failed.insert(group_key);
                    continue;
                };
                if !victims.is_empty() {
                    let template = PageIdentity {
                        parameter: first.key.scope.parameter.clone(),
                        revision: first.key.scope.revision.clone(),
                        schema: first.key.scope.schema.clone(),
                        component: first.anchor_component.clone(),
                        page_id: macro_page_id,
                    };
                    if !self
                        .retire_union_descendants(&template, &victims, protected, &mut anchor_cache)
                        .await
                    {
                        attempted_failed.insert(group_key);
                        continue;
                    }
                }
                mounts.sort_by_key(|m| match m.storage {
                    crate::memory::StorageMedium::Device { .. } => 0u8,
                    crate::memory::StorageMedium::Host { .. } => 1u8,
                    crate::memory::StorageMedium::File { .. } => 2u8,
                });
                let mut group_ckpt_freed = 0usize;
                let mut mount_failed = false;
                for m in &mounts {
                    match self
                        .evict_macro_block_detailed(&m.key.scope, macro_page_id, protected, false)
                        .await
                    {
                        Ok((_, ckpt_freed)) => {
                            group_ckpt_freed += ckpt_freed;
                        }
                        Err(DataFlowError::NotFound(_)) => {}
                        Err(_) => {
                            mount_failed = true;
                            break;
                        }
                    }
                }
                if group_ckpt_freed == 0 && !mount_failed {
                    // One bounded re-check if a concurrent tier mirror mounted
                    // `macro_page_id` onto another tier while descendants retired.
                    let stragglers: Vec<macro_page::MacroBlockEntry> = self
                        .macro_directory
                        .eviction_candidates_for_checkpoint_locations(&ckpt_members)
                        .into_iter()
                        .filter(|e| e.key.macro_page_id == macro_page_id && e.key.scope.namespace() == macro_ns)
                        .collect();
                    for m in stragglers {
                        if let Ok((_, ckpt_freed)) = self
                            .evict_macro_block_detailed(&m.key.scope, macro_page_id, protected, false)
                            .await
                        {
                            group_ckpt_freed += ckpt_freed;
                        }
                    }
                }
                if group_ckpt_freed > 0 {
                    freed += group_ckpt_freed;
                    made_progress = true;
                    break;
                }
                attempted_failed.insert(group_key);
            }
            if !made_progress {
                break;
            }
        }
        freed
    }

    /// Evict oldest logical macro blocks mounted on `anchor_location` until at
    /// least `target_fine_pages` physical fine-page slots are freed (or no more
    /// idle macro blocks remain).
    /// Return `(session_protected, frequency_tier, touched)` of the coldest
    /// evictable macro block on `anchor_location`, prioritizing unprotected
    /// blocks over Session-Hold protected blocks just like `ReclaimIndex`.
    pub(crate) fn oldest_evictable_macro_order_hint(
        &self,
        anchor_location: &Location,
        protected: &std::collections::HashSet<LogicalPageKey>,
    ) -> Option<(bool, u8, std::time::Instant)> {
        let candidates = self
            .macro_directory
            .eviction_candidates_for_location_bounded(anchor_location, 64);
        if candidates.is_empty() {
            return None;
        }
        let freq_epoch = self.macro_directory.current_epoch();
        let mut coldest_protected: Option<(u8, std::time::Instant)> = None;
        for entry in candidates {
            let (releasable_mounted, _) = self.macro_directory.releasable_fines_for_block(
                &entry.key.scope,
                entry.key.macro_page_id,
                &entry.fine_page_ids,
            );
            if releasable_mounted.is_empty() && entry.attached_checkpoints.is_empty() {
                continue;
            }
            let req_protected = releasable_mounted.iter().any(|&pid| {
                let id = PageIdentity {
                    parameter: entry.key.scope.parameter.clone(),
                    revision: entry.key.scope.revision.clone(),
                    schema: entry.key.scope.schema.clone(),
                    component: entry.anchor_component.clone(),
                    page_id: pid,
                };
                protected.contains(&id.logical_key())
            });
            if req_protected {
                continue;
            }
            let session_protected = releasable_mounted.iter().any(|&pid| {
                let probe = PageIdentity {
                    parameter: entry.key.scope.parameter.clone(),
                    revision: entry.key.scope.revision.clone(),
                    schema: entry.key.scope.schema.clone(),
                    component: entry.anchor_component.clone(),
                    page_id: pid,
                };
                self.page(&probe, false)
                    .is_ok_and(|cell| cell.lock().protection_count() != 0)
            });
            let tier = entry.frequency_tier(freq_epoch);
            if !session_protected {
                return Some((false, tier, entry.touched));
            }
            if coldest_protected.is_none_or(|prev| (tier, entry.touched) < prev) {
                coldest_protected = Some((tier, entry.touched));
            }
        }
        coldest_protected.map(|(tier, touched)| (true, tier, touched))
    }

    pub async fn evict_macro_blocks_for_capacity(
        &self,
        anchor_location: &Location,
        target_fine_pages: usize,
        protected: &std::collections::HashSet<LogicalPageKey>,
        backed_only: bool,
    ) -> usize {
        self.evict_macro_blocks_for_capacity_before(
            anchor_location,
            target_fine_pages,
            protected,
            backed_only,
            None,
        )
        .await
    }

    /// Macro-atomic capacity eviction with an optional unified LRU cutoff
    /// `before = Some((cut_tier, cut_touched))`: never evicts Session-Hold
    /// protected blocks or macro blocks warmer than `(cut_tier, cut_touched)`,
    /// preserving strict cross-granularity `(session_protected, tier, touched)`
    /// fairness against unmounted fine pages.
    pub(crate) async fn evict_macro_blocks_for_capacity_before(
        &self,
        anchor_location: &Location,
        target_fine_pages: usize,
        protected: &std::collections::HashSet<LogicalPageKey>,
        backed_only: bool,
        before: Option<(u8, std::time::Instant)>,
    ) -> usize {
        let mut freed = 0usize;
        let mut attempted_failed: std::collections::HashSet<(macro_page::MacroScope, u64)> =
            std::collections::HashSet::new();
        let mut scan_window: usize = 64;
        while freed < target_fine_pages {
            let candidates = self
                .macro_directory
                .eviction_candidates_for_location_bounded(anchor_location, scan_window);
            if candidates.is_empty() {
                if !backed_only && before.is_none() {
                    freed += self
                        .evict_macro_blocks_for_checkpoint_capacity(
                            anchor_location,
                            target_fine_pages - freed,
                            protected,
                        )
                        .await;
                }
                break;
            }
            let fetched_candidates = candidates.len();
            let freq_epoch = self.macro_directory.current_epoch();
            let mut saw_past_cutoff = false;
            // Order `(session_protected, freq_tier, eff_touched, Reverse<depth>, ...)`
            // so non-protected blocks ALWAYS evict before any Session Hold block,
            // matching `ReclaimIndex` semantics across complete and incomplete blocks.
            let mut eligible: Vec<(bool, u8, std::time::Instant, u32, macro_page::MacroBlockEntry)> = Vec::new();
            for entry in candidates {
                let raw_tier = entry.frequency_tier(freq_epoch);
                if let Some((cut_tier, cut_touched)) = before {
                    if (raw_tier, entry.touched) > (cut_tier, cut_touched) {
                        saw_past_cutoff = true;
                        break;
                    }
                }
                if attempted_failed.contains(&(entry.key.scope.clone(), entry.key.macro_page_id)) {
                    continue;
                }
                let ns = super::super::prefix_topology::PrefixNamespace::new(
                    entry.key.scope.parameter.clone(),
                    entry.key.scope.revision.clone(),
                    entry.key.scope.schema.clone(),
                );
                let policy = self.match_policy_for(&entry.key.scope.parameter).eviction_policy;
                let (releasable_mounted, releasable_full) = self
                    .macro_directory
                    .releasable_fines_for_block(
                        &entry.key.scope,
                        entry.key.macro_page_id,
                        &entry.fine_page_ids,
                    );
                if !self.prefix_topology.can_evict_macro_block(
                    &ns,
                    &releasable_mounted,
                    &releasable_full,
                    &entry.key.scope.anchor_location,
                    backed_only,
                    policy,
                ) {
                    continue;
                }
                let (eff_touched, depth) = self
                    .prefix_topology
                    .node_touched_and_depth(&ns, entry.key.macro_page_id)
                    .map(|(t, d)| (t.max(entry.touched), d))
                    .unwrap_or((entry.touched, entry.macro_index));
                let freq_tier = entry.frequency_tier(freq_epoch);
                if let Some((cut_tier, cut_touched)) = before {
                    if (freq_tier, eff_touched) > (cut_tier, cut_touched) {
                        continue;
                    }
                }
                let session_protected = releasable_mounted.iter().any(|&pid| {
                    let probe = PageIdentity {
                        parameter: entry.key.scope.parameter.clone(),
                        revision: entry.key.scope.revision.clone(),
                        schema: entry.key.scope.schema.clone(),
                        component: entry.anchor_component.clone(),
                        page_id: pid,
                    };
                    self.page(&probe, false)
                        .is_ok_and(|cell| cell.lock().protection_count() != 0)
                });
                if before.is_some() && session_protected {
                    continue;
                }
                eligible.push((session_protected, freq_tier, eff_touched, depth, entry));
            }
            if eligible.is_empty() {
                if !saw_past_cutoff && fetched_candidates >= scan_window && scan_window < usize::MAX {
                    scan_window = scan_window.saturating_mul(4);
                    continue;
                }
                break;
            }
            eligible.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| b.3.cmp(&a.3))
                    .then_with(|| b.4.macro_index.cmp(&a.4.macro_index))
                    .then_with(|| a.4.key.macro_page_id.cmp(&b.4.key.macro_page_id))
            });
            let mut made_progress = false;
            for (_, _, _, _, entry) in eligible {
                if freed >= target_fine_pages {
                    break;
                }
                match self
                    .evict_macro_block_detailed(
                        &entry.key.scope,
                        entry.key.macro_page_id,
                        protected,
                        backed_only,
                    )
                    .await
                {
                    Ok((kv_freed, _)) => {
                        freed += kv_freed;
                        if kv_freed > 0 {
                            // Unified multi-node/multi-GPU DP Master: when evicting an
                            // unbacked striped CP/DCP macro block, retire sibling stripes'
                            // matching macro block in lockstep so remote peer nodes do
                            // not retain unreachable zombie stripes or block parent blocks.
                            if !backed_only {
                                let sibling_scopes = self
                                    .macro_directory
                                    .sibling_striped_macro_scopes(
                                        &entry.key.scope,
                                        entry.key.macro_page_id,
                                        &entry.anchor_key,
                                    );
                                for sib_scope in sibling_scopes {
                                    let _ = self
                                        .evict_macro_block_detailed(
                                            &sib_scope,
                                            entry.key.macro_page_id,
                                            protected,
                                            false,
                                        )
                                        .await;
                                }
                            }
                            made_progress = true;
                            break;
                        }
                    }
                    Err(_) => {
                        attempted_failed.insert((entry.key.scope.clone(), entry.key.macro_page_id));
                    }
                }
            }
            if !made_progress {
                if !saw_past_cutoff && fetched_candidates >= scan_window && scan_window < usize::MAX {
                    scan_window = scan_window.saturating_mul(4);
                    continue;
                }
                break;
            }
        }
        freed
    }
}

#[cfg(test)]
mod backed_demotion_checkpoint_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    use crate::memory::{FileDurability, StorageMedium};

    #[test]
    fn backed_device_macro_demotion_preserves_colder_host_checkpoint_without_livelock() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let dir = tempfile::tempdir().unwrap();
            let dev_key = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu-kv".into(),
                    storage: StorageMedium::Device { device: 0 },
                },
            };
            let host_key = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host-kv".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let ssd_key = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "ssd-kv".into(),
                    storage: StorageMedium::File { volume: "ssd".into() },
                },
            };
            let ckpt_key = ReplicaKey {
                layout: "ckpt".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host-ckpt".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            transport.register_device_location(dev_key.location.clone(), 4, 8).unwrap();
            transport.register_location(host_key.location.clone(), 4, 8).unwrap();
            transport.register_temporary_file_location(ssd_key.location.clone(), dir.path(), 4, 8, FileDurability::SyncData).unwrap();
            transport.register_location(ckpt_key.location.clone(), 4, 8).unwrap();

            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy {
                macro_pages: 4,
                macro_page_tokens: 0,
            });
            let kv_page = |pid: u64| PageIdentity {
                parameter: "kv_cache".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "k0".into(),
                page_id: pid,
            };
            let ckpt_page = PageIdentity {
                parameter: "sequence_checkpoint".into(),
                revision: "r1".into(),
                schema: "sc".into(),
                component: "linear0".into(),
                page_id: 9001,
            };
            for pid in 10..=13 {
                drop(store.initialize(&kv_page(pid), &dev_key, &[pid as u8; 8]).await.unwrap());
            }
            drop(store.initialize(&ckpt_page, &ckpt_key, &[77; 8]).await.unwrap());

            // Split cold KV backup across Host (10,11) and SSD (12,13), leaving
            // Device as the sole mounted macro block referencing Host checkpoint.
            for pid in 10..=11 {
                drop(store.copy(&kv_page(pid), &dev_key, &host_key).await.unwrap());
            }
            for pid in 12..=13 {
                drop(store.copy(&kv_page(pid), &dev_key, &ssd_key).await.unwrap());
            }

            let dev_scope = macro_page::MacroScope {
                parameter: "kv_cache".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                anchor_location: dev_key.location.clone(),
            };
            store.macro_directory().mount_block(
                dev_scope.clone(),
                13,
                vec![10, 11, 12, 13],
                "k0".into(),
                dev_key.clone(),
                0,
                false,
            ).unwrap();
            store.macro_directory().attach_boundary_checkpoint(
                &dev_scope.namespace(),
                13,
                vec![(ckpt_page.clone(), ckpt_key.clone())],
            );
            assert_eq!(transport.pool_usage(&dev_key.location).unwrap().available, 0);

            let outcomes = store
                .retire_offloaded_source_pages(&[kv_page(13)], &dev_key)
                .await;
            assert_eq!(outcomes, vec![OffloadRetirement::Retired]);
            assert_eq!(
                transport.pool_usage(&dev_key.location).unwrap().available,
                4,
                "all 4 backed GPU macro slots must free immediately"
            );
            assert_eq!(
                store.acquire(&ckpt_page, &ckpt_key).unwrap().read().unwrap(),
                vec![77; 8],
                "colder Host boundary checkpoint must survive backed GPU KV demotion"
            );
            assert_eq!(store.macro_directory().checkpoint_refcount(&ckpt_page, &ckpt_key), 0);

            let empty_protected = std::collections::HashSet::new();
            let mut ckpt_cursor = store
                .reclaim_cursor(&ckpt_key, &[ckpt_key.location.clone()], &empty_protected, false)
                .await
                .unwrap();
            let batch = ckpt_cursor
                .claim_next_batch(4, &[ckpt_key.location.clone()])
                .await;
            assert_eq!(batch.len(), 1, "unmounted Host checkpoint must be immediately visible to ReclaimIndex");
            let (_, retire_res) = batch.submit().await;
            retire_res.unwrap();
            assert!(store.acquire(&ckpt_page, &ckpt_key).is_err());

            let ckpt_page_sub = PageIdentity { page_id: 9003, ..ckpt_page.clone() };
            drop(store.initialize(&ckpt_page_sub, &ckpt_key, &[79; 8]).await.unwrap());
            for pid in 10..=11 {
                drop(store.copy(&kv_page(pid), &host_key, &dev_key).await.unwrap());
            }
            for pid in 12..=13 {
                drop(store.copy(&kv_page(pid), &ssd_key, &dev_key).await.unwrap());
            }
            store.macro_directory().mount_block(
                dev_scope.clone(),
                13,
                vec![10, 11, 12, 13],
                "k0".into(),
                dev_key.clone(),
                0,
                false,
            ).unwrap();
            store.macro_directory().attach_boundary_checkpoint(
                &dev_scope.namespace(),
                13,
                vec![(ckpt_page_sub.clone(), ckpt_key.clone())],
            );
            store.mark_checkpoint_slots_dirty(&[(ckpt_page_sub.clone(), ckpt_key.clone())], false);
            let mut blocked_cursor = store
                .reclaim_cursor(&ckpt_key, &[ckpt_key.location.clone()], &empty_protected, false)
                .await
                .unwrap();
            assert!(
                blocked_cursor
                    .claim_next_batch(4, &[ckpt_key.location.clone()])
                    .await
                    .is_empty(),
                "attached checkpoint must remain excluded from fine reclaim while mounted"
            );
            drop(blocked_cursor);
            let outcomes_second = store
                .retire_offloaded_source_pages(&[kv_page(13)], &dev_key)
                .await;
            assert_eq!(outcomes_second, vec![OffloadRetirement::Retired]);
            let mut refreshed_cursor = store
                .reclaim_cursor(&ckpt_key, &[ckpt_key.location.clone()], &empty_protected, false)
                .await
                .unwrap();
            let refreshed_batch = refreshed_cursor
                .claim_next_batch(4, &[ckpt_key.location.clone()])
                .await;
            assert_eq!(
                refreshed_batch.len(),
                1,
                "previously subscribed checkpoint ReclaimIndex must observe slot after macro unmount"
            );
            let (_, retire_sub) = refreshed_batch.submit().await;
            retire_sub.unwrap();
            drop(refreshed_cursor);

            // True unbacked eviction (backed_only=false) still co-evicts the Host checkpoint.
            for pid in 20..=23 {
                drop(store.initialize(&kv_page(pid), &dev_key, &[pid as u8; 8]).await.unwrap());
            }
            let ckpt_page2 = PageIdentity { page_id: 9002, ..ckpt_page.clone() };
            drop(store.initialize(&ckpt_page2, &ckpt_key, &[88; 8]).await.unwrap());
            store.macro_directory().mount_block(
                dev_scope.clone(),
                23,
                vec![20, 21, 22, 23],
                "k0".into(),
                dev_key.clone(),
                0,
                false,
            ).unwrap();
            store.macro_directory().attach_boundary_checkpoint(
                &dev_scope.namespace(),
                23,
                vec![(ckpt_page2.clone(), ckpt_key.clone())],
            );
            let (kv_freed, ckpt_freed) = store
                .evict_macro_block_detailed(&dev_scope, 23, &std::collections::HashSet::new(), false)
                .await
                .unwrap();
            assert_eq!(kv_freed, 4);
            assert_eq!(ckpt_freed, 1);
            assert!(store.acquire(&ckpt_page2, &ckpt_key).is_err());
        });
    }

    #[test]
    fn session_hold_protected_macro_block_deferred_behind_ordinary_and_never_evicted_unbacked() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let dev_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu_sh".into(),
                storage: StorageMedium::Device { device: 0 },
            };
            let host_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "host_sh".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_device_location(dev_loc.clone(), 8, 8).unwrap();
            transport.register_location(host_loc.clone(), 8, 8).unwrap();
            let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), None));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let dev_key = ReplicaKey { layout: "tp1".into(), location: dev_loc.clone() };
            let host_key = ReplicaKey { layout: "tp1".into(), location: host_loc.clone() };
            let kv_page = |pid: u64| PageIdentity {
                parameter: "kv_cache".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "k0".into(),
                page_id: pid,
            };
            let dev_scope = macro_page::MacroScope {
                parameter: "kv_cache".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                anchor_location: dev_loc.clone(),
            };
            let host_scope = macro_page::MacroScope {
                parameter: "kv_cache".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                anchor_location: host_loc.clone(),
            };

            // Mount older Block A (1..=4, Session Hold protected) first, then newer Block B (5..=8, ordinary).
            for pid in 1u64..=8 {
                drop(store.initialize(&kv_page(pid), &dev_key, &[pid as u8; 8]).await.unwrap());
            }
            store.macro_directory().mount_block(
                dev_scope.clone(), 4, vec![1, 2, 3, 4], "k0".into(), dev_key.clone(), 0, false,
            ).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(2));
            store.macro_directory().mount_block(
                dev_scope.clone(), 8, vec![5, 6, 7, 8], "k0".into(), dev_key.clone(), 1, false,
            ).unwrap();

            let sh_pages: Vec<PageIdentity> = (1u64..=4).map(kv_page).collect();
            let _session_hold = store.protect_session_pages("sess_hold_1", sh_pages.iter()).unwrap();

            // 1. Capacity eviction for 4 pages MUST evict ordinary Block B first even though Block A is older.
            let freed1 = store
                .evict_macro_blocks_for_capacity(&dev_loc, 4, &std::collections::HashSet::new(), false)
                .await;
            assert_eq!(freed1, 4);
            assert!(store.macro_directory().get_block(&dev_scope, 8).is_none(), "ordinary Block B must be evicted first");
            assert!(store.macro_directory().get_block(&dev_scope, 4).is_some(), "session-held Block A must survive");

            // 2. With only unbacked session-held Block A left, eviction MUST refuse to destroy the last local copy.
            let freed2 = store
                .evict_macro_blocks_for_capacity(&dev_loc, 4, &std::collections::HashSet::new(), false)
                .await;
            assert_eq!(freed2, 0, "unbacked session-held block must never be evicted");
            assert!(store.macro_directory().get_block(&dev_scope, 4).is_some());

            // 3. Once mirrored onto Host L2 cold tier, L1 may safely demote Block A while Host L2 retains Session Hold.
            for pid in 1u64..=4 {
                drop(store.copy(&kv_page(pid), &dev_key, &host_key).await.unwrap());
            }
            store.macro_directory().mount_block(
                host_scope.clone(), 4, vec![1, 2, 3, 4], "k0".into(), host_key.clone(), 0, false,
            ).unwrap();
            let freed3 = store
                .evict_macro_blocks_for_capacity(&dev_loc, 4, &std::collections::HashSet::new(), false)
                .await;
            assert_eq!(freed3, 4, "backed session-held block may demote from L1 to L2 when ordinary blocks are exhausted");
            assert!(store.macro_directory().get_block(&dev_scope, 4).is_none());
            assert!(store.macro_directory().get_block(&host_scope, 4).is_some());
            for pid in 1u64..=4 {
                assert_eq!(store.acquire(&kv_page(pid), &host_key).unwrap().read().unwrap(), vec![pid as u8; 8]);
            }
        });
    }
}
