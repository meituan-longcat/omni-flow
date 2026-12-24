//! External KV (3FS USRBIO / 3FS `vnext` KVCache / POSIX) write-behind publish,
//! decode-finish batch flush, best-effort eviction offload, and direct
//! GPU/NPU zero-copy cold-tier materialization for `ReplicaStore`.
use super::*;
use crate::memory::external_kv::DirectWriteBundle;

impl ReplicaStore {
    pub fn bind_external_kv(&self, store: Arc<crate::memory::ExternalKvStore>) -> Result<()> {
        self.external_kv
            .set(store)
            .map_err(|_| DataFlowError::Invalid("external_kv store already bound".into()))
    }

    pub fn external_kv(&self) -> Option<&Arc<crate::memory::ExternalKvStore>> {
        self.external_kv.get()
    }

    fn enqueue_external_kv_pairs(
        &self,
        external: &Arc<crate::memory::ExternalKvStore>,
        pairs: &[(&PageIdentity, &ReplicaKey)],
    ) {
        if pairs.is_empty() {
            return;
        }
        let mut groups: BTreeMap<(&str, &str, &str, u64), Vec<(&PageIdentity, &ReplicaKey)>> =
            BTreeMap::new();
        for &(identity, key) in pairs {
            groups
                .entry((
                    identity.parameter.as_ref(),
                    identity.revision.as_ref(),
                    identity.schema.as_ref(),
                    identity.page_id,
                ))
                .or_default()
                .push((identity, key));
        }
        let use_direct = external.direct_passthrough_active();
        let mut direct_bundles: Vec<DirectWriteBundle> = if use_direct {
            Vec::with_capacity(groups.len())
        } else {
            Vec::new()
        };
        for ((parameter, revision, schema, page_id), mut members) in groups {
            members.sort_by(|(a_id, a_key), (b_id, b_key)| {
                a_id.component
                    .cmp(&b_id.component)
                    .then_with(|| a_key.layout.cmp(&b_key.layout))
            });
            members.dedup_by(|(a_id, a_key), (b_id, b_key)| *a_id == *b_id && *a_key == *b_key);
            if members.len() == 1 {
                let (identity, key) = members[0];
                let Ok(lease) = self.pin_replica(identity, key) else { continue; };
                let bytes = lease.allocation().bytes;
                let kv_key = external.key_for(identity, &key.layout, bytes);
                if external.check_and_record_local_skip(&kv_key) {
                    continue;
                }
                if use_direct {
                    direct_bundles.push(DirectWriteBundle {
                        key: kv_key,
                        total_bytes: bytes,
                        leases: vec![lease],
                    });
                } else {
                    let _ = external.try_enqueue_lease(kv_key, lease);
                }
                continue;
            }
            let mut leases = Vec::with_capacity(members.len());
            let mut specs = Vec::with_capacity(members.len());
            let mut total_bytes = 0usize;
            let mut all_pinned = true;
            for &(identity, key) in &members {
                match self.pin_replica(identity, key) {
                    Ok(lease) => {
                        let bytes = lease.allocation().bytes;
                        total_bytes = total_bytes.saturating_add(bytes);
                        specs.push((identity.component.as_ref(), key.layout.as_str(), bytes));
                        leases.push(lease);
                    }
                    Err(_) => {
                        all_pinned = false;
                        break;
                    }
                }
            }
            if all_pinned && !leases.is_empty() {
                let bundle_key = external.bundle_key_for(parameter, revision, schema, page_id, &specs);
                if external.check_and_record_local_skip(&bundle_key) {
                    continue;
                }
                if use_direct {
                    direct_bundles.push(DirectWriteBundle {
                        key: bundle_key,
                        total_bytes,
                        leases,
                    });
                } else {
                    let _ = external.try_enqueue_bundle_leases(bundle_key, total_bytes, leases);
                }
            }
        }
        if use_direct && !direct_bundles.is_empty() {
            let _ = external.try_enqueue_direct_bundles(self.transport.clone(), direct_bundles);
        }
    }

    /// Non-blocking enqueue of newly published pages onto the dedicated
    /// external KV write-behind worker threads for crash recovery.
    /// Groups multi-component rows sharing `(parameter, revision, schema, page_id)`
    /// into a single bundled file to avoid small-file metadata pressure on 3FS.
    pub(crate) fn enqueue_external_kv_batch_on_publish(&self, rows: &[&(PageIdentity, ReplicaKey, Allocation)]) {
        let Some(external) = self.external_kv() else { return; };
        if external.config().write_policy != crate::memory::ExternalKvWritePolicy::OnPublish || rows.is_empty() {
            return;
        }
        let pairs: Vec<(&PageIdentity, &ReplicaKey)> = rows
            .iter()
            .map(|(identity, key, _)| (identity, key))
            .collect();
        self.enqueue_external_kv_pairs(external, &pairs);
    }

    /// Record newly installed complete pages produced by `(owner, request)` for
    /// deferred asynchronous flush when `write_policy == OnRequestFinish`
    /// (`on_decode_finish`). Holds zero physical pins during decode steps and
    /// strictly excludes `local_only_pages` (incomplete trailing partial pages).
    pub(crate) fn record_request_external_kv_candidates(
        &self,
        owner: crate::lifecycle::OwnerToken,
        request: u64,
        rows: &[(PageIdentity, ReplicaKey, Allocation)],
        local_only_pages: &std::collections::HashSet<u64>,
    ) {
        let Some(external) = self.external_kv() else { return; };
        if external.config().write_policy != crate::memory::ExternalKvWritePolicy::OnRequestFinish
            || rows.is_empty()
        {
            return;
        }
        let mut pending = self.pending_request_external_flushes.lock();
        let entry = pending.entry((owner, request)).or_default();
        for (identity, key, _) in rows {
            if local_only_pages.contains(&identity.page_id) {
                continue;
            }
            if !entry.iter().any(|(id, k)| id == identity && k == key) {
                entry.push((identity.clone(), key.clone()));
            }
        }
    }

    /// Flush all newly produced complete pages for `(owner, request)` to the
    /// background 3FS/external_kv writer at normal request/decode finish, BEFORE
    /// request page protections are released. Non-blocking O(1) submission.
    pub(crate) fn flush_request_external_kv(&self, owner: crate::lifecycle::OwnerToken, request: u64) {
        let Some(external) = self.external_kv() else { return; };
        let Some(rows) = self
            .pending_request_external_flushes
            .lock()
            .remove(&(owner, request))
        else {
            return;
        };
        if rows.is_empty() {
            return;
        }
        let pairs: Vec<(&PageIdentity, &ReplicaKey)> =
            rows.iter().map(|(id, key)| (id, key)).collect();
        self.enqueue_external_kv_pairs(external, &pairs);
    }

    /// Discard un-flushed decode-finish candidates on request cancel/abort.
    pub(crate) fn discard_request_external_kv(&self, owner: crate::lifecycle::OwnerToken, request: u64) {
        self.pending_request_external_flushes
            .lock()
            .remove(&(owner, request));
    }

    /// Discard any un-flushed candidates when an owner disconnects/closes.
    pub(crate) fn discard_external_kv_for_owner(&self, owner: crate::lifecycle::OwnerToken) {
        self.pending_request_external_flushes
            .lock()
            .retain(|(entry_owner, _), _| *entry_owner != owner);
    }

    /// Best-effort last-level offload of a resident page to external KV (e.g. 3FS)
    /// before local eviction. Copies out synchronously only when evicting, then
    /// hands payload off to the dedicated background writer threads so the
    /// `ReplicaLease` is ALWAYS released before `claim_retirement_rows` runs.
    pub(crate) fn offload_to_external_kv_best_effort(&self, identity: &PageIdentity, key: &ReplicaKey) {
        let Some(external) = self.external_kv() else { return; };
        if matches!(key.location.storage, crate::memory::StorageMedium::Device { .. }) {
            // Under `OnPublish` / `OnRequestFinish`, Device pages are already
            // flushed asynchronously via the 2-stage direct passthrough path;
            // only spill Device pages synchronously on eviction when `OnEvict`
            // + `direct_device_passthrough` are both explicitly enabled.
            if !(external.direct_passthrough_active()
                && external.config().write_policy == crate::memory::ExternalKvWritePolicy::OnEvict)
            {
                return;
            }
        }
        let Ok(lease) = self.pin_replica(identity, key) else { return; };
        let bytes = lease.allocation().bytes;
        let kv_key = external.key_for(identity, &key.layout, bytes);
        if external.is_known_or_inflight(&kv_key) {
            return;
        }
        if external.exists_sync(&kv_key, bytes).unwrap_or(false) {
            return;
        }
        if let Ok(payload) = lease.read() {
            drop(lease);
            let _ = external.try_put_background(kv_key, payload);
        }
    }

    /// Restore a batch of pages from the stateless external KV store into local
    /// target slots and publish them into the local replica directory.
    /// Tries bundled per-page lookup first (single file for all components of
    /// one `page_id`), then falls back to batched per-component lookup.
    pub(crate) async fn materialize_from_external_kv(
        self: &Arc<Self>,
        pages: &[(PageIdentity, ReplicaKey, usize)],
    ) -> Result<bool> {
        let Some(external) = self.external_kv().cloned() else { return Ok(false); };
        if pages.is_empty() {
            return Ok(true);
        }
        // Never allow eager cold-tier restore during prefix discovery to
        // exhaust device KV headroom and cause hold-and-wait deadlocks with
        // concurrent `prepare_allocation` calls.
        let mut needed_by_pool: HashMap<&Location, usize> = HashMap::new();
        for (_, target, _) in pages {
            *needed_by_pool.entry(&target.location).or_insert(0) += 1;
        }
        for (location, needed) in needed_by_pool {
            if matches!(location.storage, crate::memory::StorageMedium::Device { .. }) {
                let Ok(usage) = self.pool_usage(location) else { return Ok(false); };
                let reserve = (usage.capacity / 4).max(1);
                if usage.available <= needed || usage.available.saturating_sub(needed) < reserve {
                    return Ok(false);
                }
            }
        }
        if external.direct_passthrough_active() {
            return self.materialize_from_external_kv_direct(&external, pages).await;
        }
        let mut payloads = Vec::with_capacity(pages.len());
        let mut fallback_indices = Vec::new();

        if pages.len() > 1 {
            let mut groups: BTreeMap<(&str, &str, &str, u64), Vec<usize>> = BTreeMap::new();
            for (idx, (page, _, _)) in pages.iter().enumerate() {
                groups
                    .entry((
                        page.parameter.as_ref(),
                        page.revision.as_ref(),
                        page.schema.as_ref(),
                        page.page_id,
                    ))
                    .or_default()
                    .push(idx);
            }
            let mut bundle_queries = Vec::new();
            let mut bundle_groups: Vec<Vec<usize>> = Vec::new();
            for ((parameter, revision, schema, page_id), mut indices) in groups {
                if indices.len() == 1 {
                    fallback_indices.push(indices[0]);
                    continue;
                }
                indices.sort_by(|&a, &b| {
                    pages[a]
                        .0
                        .component
                        .cmp(&pages[b].0.component)
                        .then_with(|| pages[a].1.layout.cmp(&pages[b].1.layout))
                });
                let specs: Vec<(&str, &str, usize)> = indices
                    .iter()
                    .map(|&i| (pages[i].0.component.as_ref(), pages[i].1.layout.as_str(), pages[i].2))
                    .collect();
                let total_bytes: usize = indices.iter().map(|&i| pages[i].2).sum();
                let key = external.bundle_key_for(parameter, revision, schema, page_id, &specs);
                bundle_queries.push((key, total_bytes));
                bundle_groups.push(indices);
            }
            if !bundle_queries.is_empty() {
                let results = external.get_batch_async(bundle_queries).await?;
                for (indices, maybe_bundle) in bundle_groups.into_iter().zip(results) {
                    if let Some(bundle) = maybe_bundle {
                        let mut offset = 0usize;
                        for idx in indices {
                            let (page, target, bytes) = &pages[idx];
                            payloads.push((page.clone(), target.clone(), bundle[offset..offset + *bytes].to_vec()));
                            offset += *bytes;
                        }
                    } else {
                        fallback_indices.extend(indices);
                    }
                }
            }
        } else {
            fallback_indices.push(0);
        }

        if !fallback_indices.is_empty() {
            // If a multi-component bundle missed, check the first component
            // first to avoid issuing N redundant file stats on a cold miss.
            if fallback_indices.len() > 1 {
                let first_idx = fallback_indices[0];
                let (page, target, bytes) = &pages[first_idx];
                let first_key = external.key_for(page, &target.layout, *bytes);
                if !external.exists_sync(&first_key, *bytes).unwrap_or(false) {
                    return Ok(false);
                }
            }
            let queries: Vec<(crate::memory::ExternalKvKey, usize)> = fallback_indices
                .iter()
                .map(|&idx| {
                    let (page, target, bytes) = &pages[idx];
                    (external.key_for(page, &target.layout, *bytes), *bytes)
                })
                .collect();
            let results = external.get_batch_async(queries).await?;
            for (idx, maybe_data) in fallback_indices.into_iter().zip(results) {
                let Some(data) = maybe_data else {
                    return Ok(false);
                };
                let (page, target, _) = &pages[idx];
                payloads.push((page.clone(), target.clone(), data));
            }
        }
        let rows: Vec<(PageIdentity, ReplicaKey, usize)> = payloads
            .iter()
            .map(|(page, target, data)| (page.clone(), target.clone(), data.len()))
            .collect();
        let mut incoming = match self.prepare_incoming(&rows) {
            Ok(incoming) => incoming,
            Err(
                DataFlowError::Exhausted(_)
                | DataFlowError::Busy(_),
            ) => return Ok(false),
            Err(error) => return Err(error),
        };
        let mut writes = Vec::new();
        for (page, target, allocation) in incoming.targets() {
            if let Some((_, _, data)) = payloads
                .iter()
                .find(|(p, t, _)| p == page && t == target)
            {
                writes.push((allocation.clone(), data.clone()));
            }
        }
        if !writes.is_empty() {
            incoming.arm();
            let completion = self.transport.clone().write_replicas_async(writes).await;
            incoming.complete_io(completion)?;
        }
        incoming.publish().await?;
        Ok(true)
    }

    async fn materialize_from_external_kv_direct(
        self: &Arc<Self>,
        external: &Arc<crate::memory::ExternalKvStore>,
        pages: &[(PageIdentity, ReplicaKey, usize)],
    ) -> Result<bool> {
        let mut groups: BTreeMap<(&str, &str, &str, u64), Vec<usize>> = BTreeMap::new();
        for (idx, (page, _, _)) in pages.iter().enumerate() {
            groups
                .entry((
                    page.parameter.as_ref(),
                    page.revision.as_ref(),
                    page.schema.as_ref(),
                    page.page_id,
                ))
                .or_default()
                .push(idx);
        }
        let mut candidate_plans: Vec<(crate::memory::ExternalKvKey, usize, Vec<usize>)> = Vec::new();
        let mut single_indices: Vec<usize> = Vec::new();
        for ((parameter, revision, schema, page_id), mut indices) in groups {
            if indices.len() == 1 {
                single_indices.push(indices[0]);
                continue;
            }
            indices.sort_by(|&a, &b| {
                pages[a]
                    .0
                    .component
                    .cmp(&pages[b].0.component)
                    .then_with(|| pages[a].1.layout.cmp(&pages[b].1.layout))
            });
            let specs: Vec<(&str, &str, usize)> = indices
                .iter()
                .map(|&i| (pages[i].0.component.as_ref(), pages[i].1.layout.as_str(), pages[i].2))
                .collect();
            let total_bytes: usize = indices.iter().map(|&i| pages[i].2).sum();
            let key = external.bundle_key_for(parameter, revision, schema, page_id, &specs);
            candidate_plans.push((key, total_bytes, indices));
        }

        let mut final_plans: Vec<(crate::memory::ExternalKvKey, usize, Vec<usize>)> =
            Vec::with_capacity(candidate_plans.len() + single_indices.len());
        if !candidate_plans.is_empty() {
            let queries: Vec<(crate::memory::ExternalKvKey, usize)> = candidate_plans
                .iter()
                .map(|(k, bytes, _)| (k.clone(), *bytes))
                .collect();
            let present = external.exists_batch(queries).await?;
            for ((key, total_bytes, indices), exists) in candidate_plans.into_iter().zip(present) {
                if exists {
                    final_plans.push((key, total_bytes, indices));
                } else {
                    single_indices.extend(indices);
                }
            }
        }
        if !single_indices.is_empty() {
            let queries: Vec<(crate::memory::ExternalKvKey, usize)> = single_indices
                .iter()
                .map(|&idx| {
                    let (page, target, bytes) = &pages[idx];
                    (external.key_for(page, &target.layout, *bytes), *bytes)
                })
                .collect();
            let present = external.exists_batch(queries.clone()).await?;
            if present.iter().any(|&ok| !ok) {
                return Ok(false);
            }
            for ((key, bytes), idx) in queries.into_iter().zip(single_indices) {
                final_plans.push((key, bytes, vec![idx]));
            }
        }

        let mut incoming = match self.prepare_incoming(pages) {
            Ok(incoming) => incoming,
            Err(DataFlowError::Exhausted(_) | DataFlowError::Busy(_)) => return Ok(false),
            Err(error) => return Err(error),
        };
        let mut alloc_by_index: HashMap<(&PageIdentity, &ReplicaKey), Allocation> =
            HashMap::with_capacity(pages.len());
        for (page, target, allocation) in incoming.targets() {
            alloc_by_index.insert((page, target), allocation.clone());
        }
        let mut restore_bundles = Vec::with_capacity(final_plans.len());
        for (key, total_bytes, indices) in final_plans {
            let mut members = Vec::with_capacity(indices.len());
            let mut matched_bytes = 0usize;
            for idx in indices {
                let (page, target, bytes) = &pages[idx];
                if let Some(alloc) = alloc_by_index.get(&(page, target)) {
                    members.push((alloc.clone(), *bytes));
                    matched_bytes += *bytes;
                }
            }
            if members.is_empty() {
                continue;
            }
            if matched_bytes != total_bytes {
                drop(incoming);
                return Ok(false);
            }
            restore_bundles.push((key, total_bytes, members));
        }
        if !restore_bundles.is_empty() {
            incoming.arm();
            match external
                .restore_bundles_to_allocations_async(self.transport.clone(), restore_bundles)
                .await
            {
                Ok(hits) => {
                    if hits.iter().any(|&hit| !hit) {
                        incoming.complete_io(crate::memory::Completion::FailedSafe(
                            "external_kv direct restore observed concurrent miss".into(),
                        ))?;
                        return Ok(false);
                    }
                    incoming.complete_io(crate::memory::Completion::Complete)?;
                }
                Err(DataFlowError::Quarantined(msg)) => {
                    let _ = incoming.complete_io(crate::memory::Completion::Unknown(msg.clone()));
                    return Err(DataFlowError::Quarantined(msg));
                }
                Err(err) => {
                    let _ = incoming.complete_io(crate::memory::Completion::FailedSafe(err.to_string()));
                    return Err(err);
                }
            }
        }
        incoming.publish().await?;
        Ok(true)
    }
}
