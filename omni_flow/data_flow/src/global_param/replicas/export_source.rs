//! Remote/local export source acquisition, offloaded-tier fallback, and
//! admission published-byte hints extracted from `store.rs`.

use super::*;

impl ReplicaStore {
    /// A completed immutable page can be directory-visible before its session
    /// commit callback clears local staging. Validate that exact publication,
    /// then acquire the physical generation without changing its stage owner.
    pub(crate) async fn acquire_published_exact(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
        metadata: &crate::global_param::metadata::redis::RedisMetadata,
    ) -> Result<ReplicaLease> {
        self.acquire_published_exact_handle(identity, key, expected, metadata, None).await
    }

    pub(crate) async fn acquire_published_exact_batch(
        &self,
        items: &[(PageIdentity, ReplicaKey, crate::global_param::metadata::redis::PublishedReplica)],
        metadata: &crate::global_param::metadata::redis::RedisMetadata,
    ) -> Result<Vec<ReplicaLease>> {
        let handles = self.find_existing_page_refs(items.iter().map(|(id, _, _)| id));
        let mut leases = Vec::with_capacity(items.len());
        for ((identity, key, expected), handle) in items.iter().zip(handles) {
            leases.push(
                self.acquire_published_exact_handle(identity, key, expected, metadata, handle)
                    .await?,
            );
        }
        Ok(leases)
    }

    /// When a remote export requests an immutable content-addressed `Device`
    /// or `Host` replica that was just demoted/re-hosted to another local
    /// `Host` (or `Device`) tier before async Redis directory sync flushed
    /// the move, transparently fall back to a byte-identical `Ready` local
    /// replica of the same `PageIdentity`, `layout`, and `bytes` on this MM
    /// (preferring `Device` if still present, then `Host`, then `File`). Never
    /// bypasses generation checks when the requested pool still holds a
    /// different incarnation (`Stale`).
    pub(super) fn acquire_offloaded_host_fallback(
        &self,
        handle: Option<&PageHandle>,
        identity: &PageIdentity,
        requested_key: &ReplicaKey,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
        allowed_media: crate::global_param::tier_cost::AllowedSourceMedia,
    ) -> Option<ReplicaLease> {
        if !matches!(
            requested_key.location.storage,
            StorageMedium::Device { .. } | StorageMedium::Host { .. } | StorageMedium::File { .. }
        ) {
            return None;
        }
        let expected_bytes = expected.bytes.parse::<usize>().ok()?;
        let owned;
        let handle = match handle {
            Some(h) => h,
            None => {
                owned = self.page(identity, false).ok()?;
                &owned
            }
        };
        let mut page = handle.lock();
        let mut host_candidate: Option<ReplicaKey> = None;
        let mut device_candidate: Option<ReplicaKey> = None;
        let mut file_candidate: Option<ReplicaKey> = None;
        let requested_comp_layout = self
            .component_layout(&requested_key.layout, &identity.component)
            .ok();
        for (other_key, entry) in page.replicas.iter() {
            if other_key.as_ref() == requested_key
                || other_key.location.endpoint != requested_key.location.endpoint
                || other_key.location.epoch != requested_key.location.epoch
                || !allowed_media.allows(&other_key.location.storage)
                || entry.phase() != ReplicaPhase::Ready
                || entry.publication_owner.is_some()
            {
                continue;
            }
            if other_key.layout != requested_key.layout {
                let Some(ref req_spec) = requested_comp_layout else { continue };
                let Ok(other_spec) = self.component_layout(&other_key.layout, &identity.component) else {
                    continue;
                };
                if &other_spec != req_spec {
                    continue;
                }
            }
            let Some(alloc) = entry.allocation.as_deref() else { continue };
            if alloc.bytes != expected_bytes {
                continue;
            }
            match other_key.location.storage {
                StorageMedium::Device { .. } => {
                    device_candidate.get_or_insert_with(|| other_key.as_ref().clone());
                }
                StorageMedium::Host { .. } => {
                    host_candidate.get_or_insert_with(|| other_key.as_ref().clone());
                }
                StorageMedium::File { .. } => {
                    file_candidate.get_or_insert_with(|| other_key.as_ref().clone());
                }
            }
        }
        let candidate_key = device_candidate.or(host_candidate).or(file_candidate)?;
        self.lease_and_access(handle, &mut page, &candidate_key).ok()
    }

    /// Returns true if a local replica of `identity` with a compatible layout
    /// and allowed storage medium is transiently `Removing` or `Writing`
    /// (e.g., sibling DCP stripe under brief reclaim/staging settlement).
    fn has_transient_compatible_replica(
        &self,
        handle: Option<&PageHandle>,
        identity: &PageIdentity,
        requested_key: &ReplicaKey,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
        allowed_media: crate::global_param::tier_cost::AllowedSourceMedia,
    ) -> bool {
        let expected_bytes = match expected.bytes.parse::<usize>() {
            Ok(bytes) if bytes > 0 => bytes,
            _ => return false,
        };
        let owned;
        let handle = match handle {
            Some(h) => h,
            None => match self.page(identity, false) {
                Ok(h) => {
                    owned = h;
                    &owned
                }
                Err(_) => return false,
            },
        };
        let requested_comp_layout = self
            .component_layout(&requested_key.layout, &identity.component)
            .ok();
        let page = handle.lock();
        let found = page.replicas.iter().any(|(other_key, entry)| {
            if other_key.location.endpoint != requested_key.location.endpoint
                || other_key.location.epoch != requested_key.location.epoch
                || !allowed_media.allows(&other_key.location.storage)
            {
                return false;
            }
            if !matches!(entry.phase(), ReplicaPhase::Removing | ReplicaPhase::Writing) {
                return false;
            }
            if other_key.layout != requested_key.layout {
                let Some(ref req_spec) = requested_comp_layout else { return false };
                let Ok(other_spec) = self.component_layout(&other_key.layout, &identity.component) else {
                    return false;
                };
                if &other_spec != req_spec {
                    return false;
                }
            }
            entry
                .allocation
                .as_deref()
                .is_none_or(|alloc| alloc.bytes == expected_bytes)
        });
        found
    }

    /// Acquire exact source leases for remote export: accepts either an already-
    /// published `Ready` replica in `PageDirectory` or a pre-publish staged
    /// source exported by an active forward layer-wise preload wave.
    pub(crate) async fn acquire_export_source_batch(
        &self,
        items: &[(PageIdentity, ReplicaKey, crate::global_param::metadata::redis::PublishedReplica)],
        metadata: &crate::global_param::metadata::redis::RedisMetadata,
    ) -> Result<Vec<SourceLease>> {
        self.acquire_export_source_batch_with_media(
            items,
            metadata,
            crate::global_param::tier_cost::AllowedSourceMedia::ALL,
        )
        .await
    }

    pub(crate) async fn acquire_export_source_batch_with_media(
        &self,
        items: &[(PageIdentity, ReplicaKey, crate::global_param::metadata::redis::PublishedReplica)],
        metadata: &crate::global_param::metadata::redis::RedisMetadata,
        allowed_media: crate::global_param::tier_cost::AllowedSourceMedia,
    ) -> Result<Vec<SourceLease>> {
        use crate::global_param::metadata::redis::PublishedReplica;
        let handles = self.find_existing_page_refs(items.iter().map(|(id, _, _)| id));
        let mut leases = Vec::with_capacity(items.len());
        for ((identity, key, expected), handle) in items.iter().zip(handles) {
            if !allowed_media.allows(&key.location.storage) {
                if let Some(fallback) = self.acquire_offloaded_host_fallback(
                    handle.as_ref(),
                    identity,
                    key,
                    expected,
                    allowed_media,
                ) {
                    leases.push(SourceLease::Replica(Arc::new(fallback)));
                    continue;
                }
                return Err(DataFlowError::Stale(
                    "remote source storage medium disallowed by consumer policy".into(),
                ));
            }
            let dynamic_slot = expected.is_dynamic_slot_lookup();
            let direct = match handle.as_ref() {
                Some(h) => {
                    key.validate()?;
                    let mut page = h.lock();
                    self.lease_and_access(h, &mut page, key)
                }
                None => self.acquire(identity, key),
            };
            match direct {
                Ok(lease) => {
                    if dynamic_slot {
                        let alloc = lease.allocation();
                        if PublishedReplica::validate_allocation(key, alloc).is_ok()
                            && expected.state == "ready"
                            && expected.provider == key.location.endpoint
                            && expected.layout == key.layout
                            && expected.epoch.parse::<u64>().ok() == Some(key.location.epoch)
                            && expected.bytes.parse::<usize>().ok() == Some(alloc.bytes)
                        {
                            leases.push(SourceLease::Replica(Arc::new(lease)));
                            continue;
                        }
                        return Err(DataFlowError::Stale(
                            "remote dynamic macro-derived source layout/size mismatch".into(),
                        ));
                    }
                    if PublishedReplica::from_allocation(key, lease.allocation())? == *expected {
                        leases.push(SourceLease::Replica(Arc::new(lease)));
                        continue;
                    }
                    if let Some(staged) = self.acquire_staged_source(identity, key, expected) {
                        leases.push(SourceLease::Staged(Arc::new(staged)));
                        continue;
                    }
                    return Err(DataFlowError::Stale("remote source allocation changed".into()));
                }
                Err(direct_err @ (DataFlowError::NotFound(_) | DataFlowError::Busy(_))) => {
                    // Check active pre-publish staged sources BEFORE querying Redis
                    // `confirm_published_row`: during the pre-publish -> publish
                    // transition window, the local page entry can briefly appear as
                    // `Writing` / `Busy` before directory flush reaches Redis, and
                    // calling `confirm_published_row` first would falsely abort an
                    // active forward staged wave with `Stale`.
                    if let Some(staged) = self.acquire_staged_source(identity, key, expected) {
                        leases.push(SourceLease::Staged(Arc::new(staged)));
                        continue;
                    }
                    if matches!(direct_err, DataFlowError::NotFound(_)) {
                        if let Some(host_lease) = self.acquire_offloaded_host_fallback(
                            handle.as_ref(),
                            identity,
                            key,
                            expected,
                            allowed_media,
                        ) {
                            leases.push(SourceLease::Replica(Arc::new(host_lease)));
                            continue;
                        }
                        if dynamic_slot {
                            // Wait briefly when a sibling DCP stripe or offloaded
                            // replica is transiently in `Removing`/`Writing` before
                            // declaring a dynamic macro-derived lookup stale.
                            let settle_deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
                            let mut settled_lease = None;
                            while std::time::Instant::now() < settle_deadline
                                && self.has_transient_compatible_replica(
                                    handle.as_ref(),
                                    identity,
                                    key,
                                    expected,
                                    allowed_media,
                                )
                            {
                                let events = self.capacity_events();
                                let observed = events.as_ref().map(|e| e.observe()).unwrap_or(0);
                                let wake = (std::time::Instant::now() + std::time::Duration::from_millis(10)).min(settle_deadline);
                                if let Some(ev) = events {
                                    ev.wait_until_async(observed, Some(wake)).await;
                                } else {
                                    let _ = omni_native_runtime::io::sleep(std::time::Duration::from_millis(5)).await;
                                }
                                if let Some(fallback) = self.acquire_offloaded_host_fallback(
                                    handle.as_ref(),
                                    identity,
                                    key,
                                    expected,
                                    allowed_media,
                                ) {
                                    settled_lease = Some(fallback);
                                    break;
                                }
                            }
                            if let Some(lease) = settled_lease {
                                leases.push(SourceLease::Replica(Arc::new(lease)));
                                continue;
                            }
                            return Err(DataFlowError::Stale(
                                "remote dynamic macro-derived fine page absent".into(),
                            ));
                        }
                    }
                    // Under macro-page mode, non-boundary fine pages are never
                    // published individually to Redis. If such a page hits a brief
                    // local `Busy` (e.g. `Removing` rollback or staging commit),
                    // wait locally for settlement instead of failing in Redis
                    // `confirm_published_row`.
                    if matches!(direct_err, DataFlowError::Busy(_))
                        && !dynamic_slot
                        && self.effective_macro_pages_for(identity) > 1
                        && !self.should_publish_fine_replica_to_metadata_for_target(identity, key, None)
                    {
                        let settle_deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
                        let mut settled_lease = None;
                        while std::time::Instant::now() < settle_deadline {
                            let events = self.capacity_events();
                            let observed = events.as_ref().map(|e| e.observe()).unwrap_or(0);
                            let wake = (std::time::Instant::now() + std::time::Duration::from_millis(10)).min(settle_deadline);
                            if let Some(ev) = events {
                                ev.wait_until_async(observed, Some(wake)).await;
                            } else {
                                let _ = omni_native_runtime::io::sleep(std::time::Duration::from_millis(5)).await;
                            }
                            if let Ok(lease) = self.acquire(identity, key) {
                                if PublishedReplica::from_allocation(key, lease.allocation())? == *expected {
                                    settled_lease = Some(SourceLease::Replica(Arc::new(lease)));
                                    break;
                                }
                            } else if let Some(staged) = self.acquire_staged_source(identity, key, expected) {
                                settled_lease = Some(SourceLease::Staged(Arc::new(staged)));
                                break;
                            }
                        }
                        if let Some(lease) = settled_lease {
                            leases.push(lease);
                            continue;
                        }
                    }
                }
                Err(error) => return Err(error),
            }
            match self
                .acquire_published_exact_handle(identity, key, expected, metadata, handle)
                .await
            {
                Ok(lease) => leases.push(SourceLease::Replica(Arc::new(lease))),
                Err(
                    error @ (DataFlowError::NotFound(_)
                    | DataFlowError::Busy(_)
                    | DataFlowError::Stale(_)),
                ) => {
                    if let Some(staged) = self.acquire_staged_source(identity, key, expected) {
                        leases.push(SourceLease::Staged(Arc::new(staged)));
                    } else if matches!(error, DataFlowError::NotFound(_)) {
                        if let Some(host_lease) = self.acquire_offloaded_host_fallback(
                            None,
                            identity,
                            key,
                            expected,
                            allowed_media,
                        ) {
                            leases.push(SourceLease::Replica(Arc::new(host_lease)));
                        } else {
                            return Err(error);
                        }
                    } else {
                        return Err(error);
                    }
                }
                Err(error) => return Err(error),
            }
        }
        Ok(leases)
    }

    pub(crate) async fn acquire_local_export_source_exact(
        &self,
        scope: &crate::lifecycle::RequestScope,
        identity: &PageIdentity,
        key: &ReplicaKey,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
    ) -> Result<SourceLease> {
        if let Ok(lease) = self.acquire(identity, key) {
            if Self::local_lease_matches_expected(key, lease.allocation(), expected) {
                return Ok(SourceLease::Replica(Arc::new(lease)));
            }
        }
        if let Some(staged) = self.acquire_staged_source(identity, key, expected) {
            return Ok(SourceLease::Staged(Arc::new(staged)));
        }
        match self
            .acquire_local_published_exact(scope, identity, key, expected)
            .await
        {
            Ok(lease) => Ok(SourceLease::Replica(Arc::new(lease))),
            Err(
                error @ (DataFlowError::NotFound(_)
                | DataFlowError::Busy(_)
                | DataFlowError::Stale(_)),
            ) => {
                if let Some(staged) = self.acquire_staged_source(identity, key, expected) {
                    Ok(SourceLease::Staged(Arc::new(staged)))
                } else if let Some(fallback) = self.acquire_offloaded_host_fallback(
                    None,
                    identity,
                    key,
                    expected,
                    crate::global_param::tier_cost::AllowedSourceMedia::ALL,
                ) {
                    Ok(SourceLease::Replica(Arc::new(fallback)))
                } else if matches!(error, DataFlowError::Busy(_)) {
                    Err(DataFlowError::Stale(format!(
                        "local export source no longer public ready: {error}"
                    )))
                } else {
                    Err(error)
                }
            }
            Err(error) => Err(error),
        }
    }

    fn local_lease_matches_expected(
        key: &ReplicaKey,
        allocation: &Allocation,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
    ) -> bool {
        use crate::global_param::metadata::redis::PublishedReplica;
        PublishedReplica::validate_allocation(key, allocation).is_ok()
            && expected.state == "ready"
            && expected.provider == key.location.endpoint
            && expected.layout == key.layout
            && expected.epoch.parse::<u64>().ok() == Some(key.location.epoch)
            && (expected.is_dynamic_slot_lookup()
                || (expected.generation.parse::<u64>().ok() == Some(allocation.generation)
                    && expected.slot.parse::<u32>().ok() == Some(allocation.slot)))
            && expected.bytes.parse::<usize>().ok() == Some(allocation.bytes)
    }

    pub(crate) async fn acquire_local_export_source_exact_batch(
        &self,
        scope: &crate::lifecycle::RequestScope,
        items: &[(
            PageIdentity,
            ReplicaKey,
            crate::global_param::metadata::redis::PublishedReplica,
        )],
    ) -> Result<Vec<SourceLease>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut results = Vec::with_capacity(items.len());
        let mut chunk_pairs = Vec::with_capacity(items.len().min(256));
        for chunk in items.chunks(256) {
            chunk_pairs.clear();
            for (identity, key, _) in chunk {
                chunk_pairs.push((identity.clone(), key.clone()));
            }
            let batch_leases = self.acquire_available_batch(chunk_pairs.iter())?;
            for ((identity, key, expected), lease_opt) in chunk.iter().zip(batch_leases) {
                if let Some(lease) = lease_opt {
                    if Self::local_lease_matches_expected(key, lease.allocation(), expected) {
                        results.push(SourceLease::Replica(Arc::new(lease)));
                        continue;
                    }
                }
                let lease = self
                    .acquire_local_export_source_exact(scope, identity, key, expected)
                    .await?;
                results.push(lease);
            }
        }
        Ok(results)
    }

    async fn acquire_published_exact_handle(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
        metadata: &crate::global_param::metadata::redis::RedisMetadata,
        cached_handle: Option<PageHandle>,
    ) -> Result<ReplicaLease> {
        use crate::global_param::metadata::redis::PublishedReplica;
        let direct = match cached_handle {
            Some(handle) => {
                key.validate()?;
                let mut page = handle.lock();
                self.lease_and_access(&handle, &mut page, key)
            }
            None => self.acquire(identity, key),
        };
        match direct {
            Ok(lease) => {
                if PublishedReplica::from_allocation(key, lease.allocation())? != *expected {
                    return Err(DataFlowError::Stale("remote source allocation changed".into()));
                }
                return Ok(lease);
            }
            Err(DataFlowError::Busy(_)) => (),
            Err(error) => return Err(error),
        }
        metadata.confirm_published_row(identity, expected).await?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let events = self.capacity_events();
            let observed = events.as_ref().map(|e| e.observe()).unwrap_or(0);
            let removing = {
                let handle = self.page(identity, false)?;
                let mut page = handle.lock();
                let entry = page
                    .replicas
                    .get_mut(key)
                    .ok_or_else(|| DataFlowError::NotFound("published source replica".into()))?;
                if entry.phase() == ReplicaPhase::Removing {
                    true
                } else {
                    if entry.phase() != ReplicaPhase::Ready {
                        return Err(DataFlowError::Busy(
                            "published source not physically ready".into(),
                        ));
                    }
                    let allocation = entry
                        .allocation
                        .clone()
                        .ok_or_else(|| DataFlowError::Stale("published source allocation".into()))?;
                    if PublishedReplica::from_allocation(key, &allocation)? != *expected {
                        return Err(DataFlowError::Stale(
                            "published source generation changed".into(),
                        ));
                    }
                    entry.references().acquire()?;
                    entry.touched = std::time::Instant::now();
                    entry.record_access();
                    return Ok(ReplicaLease {
                        page: handle.clone(),
                        key: entry._scan_membership.key.clone(),
                        allocation: allocation.clone(),
                        heat: entry._scan_membership.heat.clone(),
                        session: std::sync::OnceLock::new(),
                        column_gate: None,
                        transport: self.transport.clone(),
                    });
                }
            };
            debug_assert!(removing);
            if std::time::Instant::now() >= deadline {
                return Err(DataFlowError::Busy(
                    "published source removal did not settle".into(),
                ));
            }
            let wake =
                (std::time::Instant::now() + std::time::Duration::from_millis(50)).min(deadline);
            if let Some(events) = events {
                events.wait_until_async(observed, Some(wake)).await;
            } else {
                let _ = omni_native_runtime::io::sleep(std::time::Duration::from_millis(5)).await;
            }
        }
    }

    /// Acquire a local replica that was already confirmed Ready in the shared
    /// directory (and protected by an active reader lease). If a concurrent
    /// local reclaim temporarily moved the replica into `Removing` (whose
    /// directory withdrawal will be rejected because of the active reader
    /// lease) or a staging commit is clearing `publication_owner`, wait for
    /// settlement instead of failing with a transient `Busy`.
    pub(crate) async fn acquire_local_published_exact(
        &self,
        scope: &crate::lifecycle::RequestScope,
        identity: &PageIdentity,
        key: &ReplicaKey,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
    ) -> Result<ReplicaLease> {
        use crate::global_param::metadata::redis::PublishedReplica;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            scope.check()?;
            let events = self.capacity_events();
            let observed = events.as_ref().map(|e| e.observe()).unwrap_or(0);
            match self.acquire(identity, key) {
                Ok(lease) => {
                    let allocation = lease.allocation();
                    PublishedReplica::validate_allocation(key, allocation)?;
                    let matches = expected.state == "ready"
                        && expected.provider == key.location.endpoint
                        && expected.layout == key.layout
                        && expected.epoch.parse::<u64>().ok() == Some(key.location.epoch)
                        && (expected.is_dynamic_slot_lookup()
                            || (expected.generation.parse::<u64>().ok()
                                == Some(allocation.generation)
                                && expected.slot.parse::<u32>().ok() == Some(allocation.slot)))
                        && expected.bytes.parse::<usize>().ok() == Some(allocation.bytes);
                    if !matches {
                        return Err(DataFlowError::Stale(
                            "local shortcut differs from leased descriptor".into(),
                        ));
                    }
                    return Ok(lease);
                }
                Err(DataFlowError::Busy(reason)) => {
                    let transient = self.page(identity, false).ok().is_some_and(|handle| {
                        let page = handle.state.lock();
                        page.replicas.get(key).is_some_and(|entry| {
                            entry.phase() == ReplicaPhase::Removing
                                || (entry.phase() == ReplicaPhase::Ready
                                    && entry.publication_owner.is_some())
                        })
                    });
                    if !transient || std::time::Instant::now() >= deadline {
                        return Err(DataFlowError::Busy(reason));
                    }
                    let wake = (std::time::Instant::now() + std::time::Duration::from_millis(10))
                        .min(deadline);
                    if let Some(events) = events {
                        events.wait_until_async(observed, Some(wake)).await;
                    } else {
                        let _ =
                            omni_native_runtime::io::sleep(std::time::Duration::from_millis(5))
                                .await;
                    }
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Scheduling hint for remote-source admission where `acquire_published_exact`
    /// will confirm exact Redis publication before pinning. Accepts a physically
    /// `Ready` replica even if its local `publication_owner` callback has not yet
    /// cleared, while still rejecting non-`Ready` phases with `Busy`.
    pub(crate) fn ready_bytes_published_hint(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
    ) -> Result<usize> {
        if let Ok(handle) = self.page(identity, false) {
            let page = handle.state.lock();
            if let Some(entry) = page.replicas.get(key) {
                if entry.phase() == ReplicaPhase::Ready {
                    return Ok(entry.allocation.as_ref().unwrap().bytes);
                }
                if let Some(bytes) = self.staged_source_bytes(identity, key) {
                    return Ok(bytes);
                }
                return Err(DataFlowError::Busy(
                    "source is not physically ready".into(),
                ));
            }
            if let Some(bytes) = self.offloaded_fallback_bytes(
                &page,
                &identity.component,
                key,
                crate::global_param::tier_cost::AllowedSourceMedia::ALL,
            ) {
                return Ok(bytes.0);
            }
        }
        if let Some(bytes) = self.staged_source_bytes(identity, key) {
            return Ok(bytes);
        }
        Err(DataFlowError::NotFound("source replica".into()))
    }

    /// Mirror `acquire_offloaded_host_fallback` during remote-source admission
    /// sizing so an immutable page that was just offloaded from `Device` to a
    /// local `Host` or `File` (SSD) tier (before async Redis directory sync
    /// flushed) is not prematurely rejected with `NotFound("source replica")`
    /// before `acquire_export_source_batch` gets to serve it from Host/SSD.
    /// Returns `(bytes, resolved_location)` so remote export admission budgets
    /// packed Host staging accurately when a `Host`/`Device` hint falls back to
    /// `File` (SSD).
    fn offloaded_fallback_bytes(
        &self,
        page: &Page,
        component: &str,
        requested_key: &ReplicaKey,
        allowed_media: crate::global_param::tier_cost::AllowedSourceMedia,
    ) -> Option<(usize, Location)> {
        if !matches!(
            requested_key.location.storage,
            StorageMedium::Device { .. } | StorageMedium::Host { .. } | StorageMedium::File { .. }
        ) {
            return None;
        }
        let mut host_hit: Option<(usize, Location)> = None;
        let mut device_hit: Option<(usize, Location)> = None;
        let mut file_hit: Option<(usize, Location)> = None;
        let requested_comp_layout = self
            .component_layout(&requested_key.layout, component)
            .ok();
        for (other_key, entry) in page.replicas.iter() {
            if other_key.as_ref() == requested_key
                || other_key.location.endpoint != requested_key.location.endpoint
                || other_key.location.epoch != requested_key.location.epoch
                || !allowed_media.allows(&other_key.location.storage)
                || entry.phase() != ReplicaPhase::Ready
                || entry.publication_owner.is_some()
            {
                continue;
            }
            if other_key.layout != requested_key.layout {
                let Some(ref req_spec) = requested_comp_layout else { continue };
                let Ok(other_spec) = self.component_layout(&other_key.layout, component) else {
                    continue;
                };
                if &other_spec != req_spec {
                    continue;
                }
            }
            let Some(alloc) = entry.allocation.as_deref() else { continue };
            match other_key.location.storage {
                StorageMedium::Device { .. } => {
                    device_hit.get_or_insert_with(|| (alloc.bytes, other_key.location.clone()));
                }
                StorageMedium::Host { .. } => {
                    host_hit.get_or_insert_with(|| (alloc.bytes, other_key.location.clone()));
                }
                StorageMedium::File { .. } => {
                    file_hit.get_or_insert_with(|| (alloc.bytes, other_key.location.clone()));
                }
            }
        }
        device_hit.or(host_hit).or(file_hit)
    }

    pub(crate) fn ready_bytes_published_hint_batch<'a>(
        &self,
        items: impl ExactSizeIterator<Item = (&'a PageIdentity, &'a ReplicaKey)>,
    ) -> Result<Vec<(usize, Location)>> {
        self.ready_bytes_published_hint_batch_with_media(
            items,
            crate::global_param::tier_cost::AllowedSourceMedia::ALL,
        )
    }

    pub(crate) fn ready_bytes_published_hint_batch_with_media<'a>(
        &self,
        items: impl ExactSizeIterator<Item = (&'a PageIdentity, &'a ReplicaKey)>,
        allowed_media: crate::global_param::tier_cost::AllowedSourceMedia,
    ) -> Result<Vec<(usize, Location)>> {
        let pairs: Vec<_> = items.collect();
        for (identity, _) in &pairs {
            identity.validate()?;
        }
        let handles = self.find_existing_page_refs(pairs.iter().map(|(id, _)| *id));
        let mut out = Vec::with_capacity(pairs.len());
        for ((identity, key), handle) in pairs.into_iter().zip(handles) {
            let mut found = None;
            let mut non_ready = false;
            if let Some(handle) = handle {
                let page = handle.state.lock();
                if let Some(entry) = page.replicas.get(key) {
                    if entry.phase() == ReplicaPhase::Ready {
                        if allowed_media.allows(&key.location.storage) {
                            found = Some((
                                entry.allocation.as_ref().unwrap().bytes,
                                key.location.clone(),
                            ));
                        } else if let Some(hit) =
                            self.offloaded_fallback_bytes(&page, &identity.component, key, allowed_media)
                        {
                            found = Some(hit);
                        }
                    } else {
                        non_ready = true;
                    }
                } else if let Some(hit) =
                    self.offloaded_fallback_bytes(&page, &identity.component, key, allowed_media)
                {
                    found = Some(hit);
                }
            }
            if let Some(hit) = found.or_else(|| {
                self.staged_source_bytes(identity, key)
                    .map(|b| (b, key.location.clone()))
            }) {
                out.push(hit);
            } else if non_ready {
                return Err(DataFlowError::Busy(
                    "source is not physically ready".into(),
                ));
            } else {
                return Err(DataFlowError::NotFound("source replica".into()));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod export_fallback_layout_tests {
    use super::*;
    use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
    use crate::global_param::local_transport::LocalTransport;
    use crate::global_param::metadata::redis::PublishedReplica;
    use crate::memory::{Location, StorageMedium};

    fn l1_spec(slice: &str) -> LayoutSpec {
        LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec![slice.into()]],
            tensor: TensorSchema {
                page_size: 4,
                mid_shape: vec![1],
                post_shape: vec![4],
                dtype: DType::U8,
                dummy_prefix_rows: 4,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        }
    }

    #[test]
    fn fallback_matches_identical_component_layout_across_distinct_rank_layout_ids() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let loc_r0 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "rank0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let loc_r1 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "rank1".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let loc_host = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "host".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            for loc in [&loc_r0, &loc_r1, &loc_host] {
                transport.register_location(loc.clone(), 4, 16).unwrap();
            }
            let store = Arc::new(ReplicaStore::new(transport));
            // Hybrid MLA + Linear TP: ranks 0 and 1 have distinct rank-level
            // layout IDs ("rank0_hybrid" vs "rank1_hybrid") because their linear
            // state slices differ, while their full-attention component layout
            // ("full_kv") is byte-identical.
            store
                .register_component_layout("rank0_hybrid".into(), "full_kv".into(), l1_spec("0"))
                .unwrap();
            store
                .register_component_layout("rank1_hybrid".into(), "full_kv".into(), l1_spec("0"))
                .unwrap();
            store
                .register_component_layout("rank0_hybrid".into(), "lin_state".into(), l1_spec("lin0"))
                .unwrap();
            store
                .register_component_layout("rank1_hybrid".into(), "lin_state".into(), l1_spec("lin1"))
                .unwrap();
            let full_page = PageIdentity {
                parameter: "kv_cache".into(),
                revision: "r".repeat(64).into(),
                schema: "s".repeat(64).into(),
                component: "full_kv".into(),
                page_id: 7,
            };
            let lin_page = PageIdentity {
                component: "lin_state".into(),
                ..full_page.clone()
            };
            let r0_key = ReplicaKey {
                layout: "rank0_hybrid".into(),
                location: loc_r0,
            };
            let r1_key = ReplicaKey {
                layout: "rank1_hybrid".into(),
                location: loc_r1,
            };
            let host_key = ReplicaKey {
                layout: "rank0_hybrid".into(),
                location: loc_host,
            };
            // Install full_kv on rank1 (gpu1) and lin_state on rank1 (gpu1),
            // then request them via rank0's layout_id ("rank0_hybrid", e.g.
            // dynamic macro-boundary lookup from a sibling DCP stripe).
            let full_lease = store.initialize(&full_page, &r1_key, &[42u8; 16]).await.unwrap();
            let lin_lease = store.initialize(&lin_page, &r1_key, &[99u8; 16]).await.unwrap();
            let full_expected = PublishedReplica::from_allocation(&r1_key, full_lease.allocation()).unwrap();
            let lin_expected = PublishedReplica::from_allocation(&r1_key, lin_lease.allocation()).unwrap();
            drop(full_lease);
            drop(lin_lease);

            let fallback = store.acquire_offloaded_host_fallback(
                None,
                &full_page,
                &r0_key,
                &full_expected,
                crate::global_param::tier_cost::AllowedSourceMedia::ALL,
            );
            assert!(fallback.is_some(), "identical component LayoutSpec must match across distinct rank layout_ids");
            assert_eq!(fallback.unwrap().key.location, r1_key.location);

            let hint = store
                .ready_bytes_published_hint_batch(std::iter::once((&full_page, &r0_key)))
                .unwrap();
            assert_eq!(hint[0].0, 16);
            assert_eq!(hint[0].1, r1_key.location);

            // Conversely, lin_state has genuinely distinct slice_axes ("lin0" vs "lin1")
            // and MUST NOT cross-match!
            let bad_fallback = store.acquire_offloaded_host_fallback(
                None,
                &lin_page,
                &r0_key,
                &lin_expected,
                crate::global_param::tier_cost::AllowedSourceMedia::ALL,
            );
            assert!(bad_fallback.is_none(), "distinct component LayoutSpec must never cross-match");
            assert!(store
                .ready_bytes_published_hint_batch(std::iter::once((&lin_page, &r0_key)))
                .is_err());
            let _ = host_key;
        });
    }
}
