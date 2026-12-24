//! Logical session page protection guards and batch acquisition on `ReplicaStore`.
use super::*;
use std::time::{Duration, Instant};

pub(super) struct HandoffProtectionEntry {
    owner: Option<(crate::lifecycle::OwnerToken, u64)>,
    source_location: Option<Location>,
    guard: SessionPageProtection,
    remaining_readers: usize,
    created_at: Instant,
    refreshed_at: Instant,
    expires_at: Instant,
}

const HANDOFF_SHARDS: usize = 32;

type HandoffShardMap = HashMap<PageIdentity, Vec<HandoffProtectionEntry>, ahash::RandomState>;

pub(super) struct HandoffProtections {
    shards: Vec<Mutex<HandoffShardMap>>,
    active_entries: std::sync::atomic::AtomicUsize,
    /// Active producer requests currently awaiting Redis directory publication
    /// flush before handing off to downstream consumers. While non-zero,
    /// `expire_handoff_protections` defers expiry (up to a bounded safety cap),
    /// and `HandoffFlushGuard::finish_published` refreshes `expires_at` so the
    /// downstream consumer always receives the full handoff TTL after flush.
    flushing_owners: Mutex<HashMap<(crate::lifecycle::OwnerToken, u64), usize, ahash::RandomState>>,
}

impl Default for HandoffProtections {
    fn default() -> Self {
        Self {
            shards: (0..HANDOFF_SHARDS)
                .map(|_| Mutex::new(HashMap::with_hasher(ahash::RandomState::default())))
                .collect(),
            active_entries: std::sync::atomic::AtomicUsize::new(0),
            flushing_owners: Mutex::new(HashMap::with_hasher(ahash::RandomState::default())),
        }
    }
}

impl HandoffProtections {
    #[inline]
    fn shard_index(page: &PageIdentity) -> usize {
        use std::hash::{Hash, Hasher};
        let mut hasher = ahash::AHasher::default();
        page.page_id.hash(&mut hasher);
        page.component.hash(&mut hasher);
        page.parameter.hash(&mut hasher);
        (hasher.finish() as usize) & (HANDOFF_SHARDS - 1)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.active_entries.load(std::sync::atomic::Ordering::Acquire) == 0
    }
}

use crate::global_param::limits::{
    HANDOFF_PROTECTION_TTL,
    DEFAULT_TABLE_LIMIT as MAX_PRE_EXPORTED_STAGED_PAGES,
    PRE_EXPORTED_STAGED_TTL,
};

pub(crate) struct HandoffFlushGuard {
    store: Arc<ReplicaStore>,
    owner: (crate::lifecycle::OwnerToken, u64),
    completed: bool,
}

impl HandoffFlushGuard {
    pub(crate) fn finish_published(mut self) {
        self.completed = true;
        self.store.finish_handoff_flush(self.owner, true);
    }
}

impl Drop for HandoffFlushGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.store.finish_handoff_flush(self.owner, false);
        }
    }
}

pub(crate) fn handoff_protection_ttl() -> Duration {
    static TTL: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *TTL.get_or_init(|| {
        std::env::var("OMNI_FLOW_HANDOFF_PROTECTION_TTL_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map(|ms| Duration::from_millis(ms.min(120_000)))
            .unwrap_or(HANDOFF_PROTECTION_TTL)
    })
}

pub(crate) struct SessionPageProtection {
    page:PageHandle,
    armed:bool,
    #[cfg(test)]
    pub(super) events_override:Option<Option<Arc<crate::memory::CapacityEvents>>>,
}
impl SessionPageProtection {
    pub(super) fn inactive(page:PageHandle,_events:Option<Arc<crate::memory::CapacityEvents>>)->Self {
        #[cfg(test)]
        {
            let events_override=match (&page.events,&_events) {
                (_,None)=>None,
                (Some(a),Some(b)) if Arc::ptr_eq(a,b)=>None,
                _=>Some(_events),
            };
            return Self {page,armed:false,events_override};
        }
        #[cfg(not(test))]
        Self {page,armed:false}
    }
    #[inline]
    pub(crate) fn events(&self)->Option<&Arc<crate::memory::CapacityEvents>> {
        #[cfg(test)]
        if let Some(overridden)=&self.events_override {return overridden.as_ref();}
        self.page.events.as_ref()
    }
    pub(super) fn acquire(&mut self)->Result<()> {
        assert!(!self.armed,"session protection already armed");
        if !self.page.has_removing.load(std::sync::atomic::Ordering::SeqCst) {
            if self.page.protection_count.try_update(
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
                |count| (count>0).then(|| count.checked_add(1)).flatten(),
            ).is_ok() {
                if !self.page.has_removing.load(std::sync::atomic::Ordering::SeqCst) {
                    self.armed=true;
                    return Ok(());
                }
                let mut page=self.page.lock();
                let previous=self.page.protection_count.fetch_sub(1,std::sync::atomic::Ordering::AcqRel);
                let unprotected=previous==1;
                page.changed=unprotected;
                let locations=if unprotected {page.replicas.iter().filter(|(_,e)|e.readers()==0 && e.phase()==ReplicaPhase::Ready && e.publication_owner.is_none())
                    .map(|(key,_)|key.location.clone()).collect::<Vec<_>>()} else {Vec::new()};
                drop(page);
                if unprotected {if let Some(events)=self.events() {
                    if locations.is_empty() {events.notify();} else {events.reclaimable(&locations);}
                }}
                return Err(DataFlowError::Busy("session page removal already started".into()));
            }
        }
        let mut page=self.page.lock();
        if page.replicas.values().any(|entry|entry.phase()==ReplicaPhase::Removing) {return Err(DataFlowError::Busy("session page removal already started".into()));}
        let previous=self.page.protection_count.try_update(std::sync::atomic::Ordering::AcqRel,std::sync::atomic::Ordering::Acquire,|count|count.checked_add(1))
            .map_err(|_|DataFlowError::Exhausted("session page protection holders".into()))?;
        // Arm before PageGuard unlock/notification, so unwinding there cannot
        // strand a count without the original PageHandle and its destructor.
        self.armed=true;
        page.changed=previous==0;
        Ok(())
    }
    /// Acquire protection for a freshly published PD handoff replica.
    /// Unlike explicit session protection (which rejects any `Removing` phase on
    /// the page), handoff protection succeeds whenever at least one `Ready`
    /// replica exists on the page even if another tier is concurrently retiring
    /// an older replica (`ReplicaPhase::Removing`), because in-flight `Removing`
    /// retirements already passed their claim gate and never re-check
    /// `protection_count`.
    fn acquire_for_handoff(&mut self)->Result<()> {
        let mut page=self.page.lock();
        let has_ready = page.replicas.values().any(|entry| {
            entry.phase() == ReplicaPhase::Ready && entry.allocation.is_some()
        });
        if !has_ready && page.replicas.values().any(|entry| entry.phase() == ReplicaPhase::Removing) {
            return Err(DataFlowError::Busy("session page removal already started".into()));
        }
        let previous=self.page.protection_count.try_update(std::sync::atomic::Ordering::AcqRel,std::sync::atomic::Ordering::Acquire,|count|count.checked_add(1))
            .map_err(|_|DataFlowError::Exhausted("session page protection holders".into()))?;
        self.armed=true;
        page.changed=previous==0;
        Ok(())
    }
    pub(crate) fn is_removal_busy(error:&DataFlowError)->bool {
        matches!(error,DataFlowError::Busy(message) if message=="session page removal already started")
    }
    /// Retry an idempotent session-protection acquisition while a concurrent
    /// replica eviction on another tier is transiently in `ReplicaPhase::Removing`.
    /// Completion of `Removing` broadcasts on `CapacityEvents::notify()`.
    pub(crate) async fn retry_on_removing<T>(
        scope:&crate::lifecycle::RequestScope,
        events:Option<&Arc<crate::memory::CapacityEvents>>,
        mut op:impl FnMut()->Result<T>,
    )->Result<T> {
        loop {
            scope.check()?;
            let observed=events.map(|events|events.observe()).unwrap_or(0);
            match op() {
                Err(error) if Self::is_removal_busy(&error)=>{
                    scope.check()?;
                    if let Some(events)=events {
                        events.wait_until_async(
                            observed,
                            Some(std::time::Instant::now()+crate::global_param::limits::MAINTENANCE_POLL_INTERVAL),
                        ).await;
                    } else {
                        omni_native_runtime::io::sleep(std::time::Duration::from_millis(1)).await?;
                    }
                },
                other=>return other,
            }
        }
    }
    /// Immutable canonical metadata; this grants neither IO nor another pin.
    pub(crate) fn identity(&self)->&PageIdentity {&self.page.identity}
    #[inline]
    pub(crate) fn has_removing(&self)->bool {
        self.page.has_removing.load(std::sync::atomic::Ordering::Acquire)
    }
    /// Release real guards immediately, combining only their synchronous wake
    /// notifications. Distinct physical owners keep independent notifications.
    pub(crate) fn release_many(guards:impl IntoIterator<Item=Self>) {
        let mut iter=guards.into_iter();
        let Some(first)=iter.next() else {return;};
        let hint=iter.size_hint().0;
        let mut owners=InlineMap::<usize,(Arc<crate::memory::CapacityEvents>,Vec<Self>)>::default();
        for guard in std::iter::once(first).chain(iter) {
            if let Some(events)=guard.events() {
                let key=Arc::as_ptr(events) as usize;
                if let Some((_,guards))=owners.get_mut(&key) {guards.push(guard);} else {
                    let events=events.clone();
                    let mut bucket=Vec::with_capacity(if owners.is_empty() {hint.saturating_add(1)} else {4});
                    bucket.push(guard);
                    owners.insert(key,(events,bucket));
                }
            }else{drop(guard);}
        }
        for (events,guards) in owners.into_values() {events.batch_notifications(||drop(guards));}
    }
    pub(crate) fn release_vec(guards:Vec<Self>) {
        if guards.is_empty() {return;}
        if let Some(events)=guards[0].events().cloned() {
            let key=Arc::as_ptr(&events) as usize;
            if guards.iter().all(|g|g.events().is_some_and(|e|Arc::as_ptr(e) as usize == key)) {
                events.batch_notifications(||drop(guards));
                return;
            }
        }
        Self::release_many(guards);
    }
}
impl Drop for SessionPageProtection {
    fn drop(&mut self) {
        if !self.armed {return;}
        if self.page.protection_count.try_update(std::sync::atomic::Ordering::AcqRel,std::sync::atomic::Ordering::Acquire,|count|(count>1).then_some(count-1)).is_ok() {
            return;
        }
        let (unprotected,locations)={let mut page=self.page.lock();
            let previous=self.page.protection_count.fetch_sub(1,std::sync::atomic::Ordering::AcqRel);
            assert!(previous>0,"session protection holder");
            let unprotected=previous==1;
            // Reclaim eligibility depends only on whether any host remains.
            // Counts stay canonical, but unchanged eligibility needs no index wake.
            page.changed=unprotected;
            let locations=if unprotected {page.replicas.iter().filter(|(_,e)|e.readers()==0 && e.phase()==ReplicaPhase::Ready && e.publication_owner.is_none())
                .map(|(key,_)|key.location.clone()).collect::<Vec<_>>()} else {Vec::new()};(unprotected,locations)};
        if unprotected {if let Some(events)=self.events() {
            if locations.is_empty() {events.notify();} else {events.reclaimable(&locations);}
        }}
    }
}

impl ReplicaStore {
    pub(crate) fn protect_session_page(&self,session:&str,identity:&PageIdentity)->Result<SessionPageProtection> {
        Self::validate_protection_session(session)?;
        self.protect_page_handle(self.page(identity,true)?,self.capacity_events())
    }
    fn validate_protection_session(session:&str)->Result<()> {
        if session.is_empty() || session.len()>crate::global_param::limits::PRELOAD_SESSION_NAME_LIMIT {return Err(DataFlowError::Invalid("session protection identity".into()));}
        Ok(())
    }
    fn protect_page_handle(&self,page:PageHandle,
        events:Option<Arc<crate::memory::CapacityEvents>>)->Result<SessionPageProtection> {
        let mut guard=SessionPageProtection::inactive(page,events);
        guard.acquire()?;
        Ok(guard)
    }
    fn protect_page_handle_for_handoff(&self,page:PageHandle,
        events:Option<Arc<crate::memory::CapacityEvents>>)->Result<SessionPageProtection> {
        let mut guard=SessionPageProtection::inactive(page,events);
        guard.acquire_for_handoff()?;
        Ok(guard)
    }
    pub(crate) fn protect_resolved_handle(&self,session:&str,candidate:ResolvedPageHandle)->Result<SessionPageProtection> {
        Self::validate_protection_session(session)?;
        let cell=candidate.0;
        if !Arc::ptr_eq(&cell.authority,&self.authority) {
            return Err(DataFlowError::Stale("resolved page handle authority".into()));
        }
        let mut guard=SessionPageProtection::inactive(cell,None);
        guard.acquire()?;
        Ok(guard)
    }
    /// Resolve canonical locators in directory batches, then protect each page
    /// under its original lock. A partial failure releases every provisional pin.
    pub(crate) fn protect_existing_pages<'a>(
        &self,
        session: &str,
        identities: impl IntoIterator<Item = &'a PageIdentity>,
    ) -> Result<Vec<SessionPageProtection>> {
        let pages: Vec<PageIdentity> = identities.into_iter().cloned().collect();
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        let existing: Vec<PageIdentity> = self
            .find_existing_pages(&pages)
            .into_iter()
            .zip(pages.into_iter())
            .filter_map(|(handle, page)| handle.map(|_| page))
            .collect();
        if existing.is_empty() {
            return Ok(Vec::new());
        }
        self.protect_session_pages(session, existing.iter())
    }
    pub(crate) fn protect_session_pages<'a>(&self,session:&str,
        identities:impl ExactSizeIterator<Item=&'a PageIdentity>)->Result<Vec<SessionPageProtection>> {
        Self::validate_protection_session(session)?;
        let pages=self.create_pages(identities)?;
        let mut guards=Vec::with_capacity(pages.len());
        for page in pages {
            match self.protect_page_handle(page,None) {
                Ok(guard)=>guards.push(guard),
                Err(error)=>{SessionPageProtection::release_many(guards);return Err(error);}
            }
        }
        Ok(guards)
    }
    pub(crate) fn protect_request_published_pages(
        &self,
        scope: &Arc<crate::lifecycle::RequestScope>,
        pages: &[PageIdentity],
    ) -> Result<()> {
        if pages.is_empty() || scope.released() {
            return Ok(());
        }
        let guards = self.protect_session_pages("request_handoff", pages.iter())?;
        scope.retain_guard(guards);
        Ok(())
    }
    /// Release request-scoped publication guards for specific pages (e.g.
    /// immutable checkpoint snapshots once committed to metadata so tight
    /// checkpoint pools can reclaim superseded anchors without waiting for
    /// the producing request scope to terminate).
    pub(crate) fn release_request_published_pages<'a>(
        &self,
        scope: &Arc<crate::lifecycle::RequestScope>,
        pages: impl IntoIterator<Item = &'a PageIdentity>,
    ) {
        let target: std::collections::HashSet<&'a PageIdentity, ahash::RandomState> = pages.into_iter().collect();
        if target.is_empty() {
            return;
        }
        let mut released = Vec::new();
        scope.release_retained_guards::<Vec<SessionPageProtection>>(|guards| {
            let mut idx = 0;
            while idx < guards.len() {
                if target.contains(&guards[idx].page.identity) {
                    released.push(guards.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            guards.is_empty()
        });
        SessionPageProtection::release_vec(released);
    }
    pub(crate) fn protect_handoff_pages(
        &self,
        owner: Option<(crate::lifecycle::OwnerToken, u64)>,
        pages: &[PageIdentity],
        expected_readers: usize,
    ) -> Result<()> {
        self.protect_handoff_pages_from_location(owner, None, pages, expected_readers)
    }
    pub(crate) fn protect_handoff_pages_from_location(
        &self,
        owner: Option<(crate::lifecycle::OwnerToken, u64)>,
        source_location: Option<&Location>,
        pages: &[PageIdentity],
        expected_readers: usize,
    ) -> Result<()> {
        let ttl = handoff_protection_ttl();
        if pages.is_empty() || ttl.is_zero() {
            return Ok(());
        }
        let handles = self.create_pages(pages.iter())?;
        // Skip handoff protection for pages that already completed a verified
        // pre-publish staged remote export to the downstream peer (e.g. forward
        // layer-wise preload), decrementing expected_readers by the exact number
        // of already-completed staged exports so Prefill slots never stay pinned
        // for the full 8s handoff TTL after Decode already received them.
        let mut remaining_pages: Vec<(&PageIdentity, PageHandle, usize)> = Vec::with_capacity(pages.len());
        let base_readers = expected_readers.max(1);
        {
            let mut pre = self.pre_exported_handoff_pages.lock();
            for (page, handle) in pages.iter().zip(handles) {
                let exported = pre.remove(page).map(|(count, _)| count).unwrap_or(0);
                let remaining = base_readers.saturating_sub(exported);
                if remaining > 0 {
                    remaining_pages.push((page, handle, remaining));
                }
            }
        }
        if remaining_pages.is_empty() {
            return Ok(());
        }
        let events = self.capacity_events();
        // Never drop the entire handoff batch because one shared `read_prefix_page`
        // is transiently in `ReplicaPhase::Removing` with zero `Ready` replicas;
        // skip only that retiring page so every freshly published `Ready` page in
        // the batch still receives full handoff protection.
        let mut protected_entries: Vec<(&PageIdentity, usize, SessionPageProtection)> =
            Vec::with_capacity(remaining_pages.len());
        let mut skipped_removing = 0usize;
        for (page, handle, readers) in remaining_pages {
            match self.protect_page_handle_for_handoff(handle, events.clone()) {
                Ok(guard) => protected_entries.push((page, readers, guard)),
                Err(error) if SessionPageProtection::is_removal_busy(&error) => {
                    skipped_removing += 1;
                }
                Err(error) => {
                    SessionPageProtection::release_many(
                        protected_entries.into_iter().map(|(_, _, guard)| guard),
                    );
                    return Err(error);
                }
            }
        }
        if skipped_removing > 0 && crate::util::ttft_diagnostics_enabled() {
            eprintln!(
                "[ttft.v2.handoff.protect_partial] owner={owner:?} protected={} skipped_removing={skipped_removing}",
                protected_entries.len(),
            );
        }
        if protected_entries.is_empty() {
            return Ok(());
        }
        let now = Instant::now();
        let expires_at = now + ttl;
        let mut by_shard: [Vec<(&PageIdentity, usize, SessionPageProtection)>; HANDOFF_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for item in protected_entries {
            let shard_idx = HandoffProtections::shard_index(item.0);
            by_shard[shard_idx].push(item);
        }
        let mut redundant = Vec::new();
        let mut added = 0usize;
        for (shard_idx, bucket) in by_shard.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut entries = self.handoff_protections.shards[shard_idx].lock();
            for (page, readers, guard) in bucket {
                let list = entries.entry(page.clone()).or_default();
                if let Some(existing) = list.iter_mut().find(|entry| entry.owner == owner) {
                    existing.remaining_readers = existing.remaining_readers.max(readers);
                    existing.refreshed_at = existing.refreshed_at.max(now);
                    existing.expires_at = existing.expires_at.max(expires_at);
                    if existing.source_location.is_none() {
                        existing.source_location = source_location.cloned();
                    }
                    redundant.push(guard);
                } else {
                    list.push(HandoffProtectionEntry {
                        owner,
                        source_location: source_location.cloned(),
                        guard,
                        remaining_readers: readers,
                        created_at: now,
                        refreshed_at: now,
                        expires_at,
                    });
                    added += 1;
                }
            }
        }
        if added > 0 {
            self.handoff_protections
                .active_entries
                .fetch_add(added, std::sync::atomic::Ordering::Release);
        }
        SessionPageProtection::release_vec(redundant);
        Ok(())
    }
    fn remove_handoff_protections_where(
        &self,
        mut predicate: impl FnMut(&HandoffProtectionEntry) -> bool,
    ) -> usize {
        if self.handoff_protections.is_empty() {
            return 0;
        }
        let mut released = Vec::new();
        for shard in &self.handoff_protections.shards {
            let mut entries = shard.lock();
            if entries.is_empty() {
                continue;
            }
            entries.retain(|_, list| {
                let mut idx = 0;
                while idx < list.len() {
                    if predicate(&list[idx]) {
                        released.push(list.swap_remove(idx).guard);
                    } else {
                        idx += 1;
                    }
                }
                !list.is_empty()
            });
        }
        let count = released.len();
        if count > 0 {
            self.handoff_protections
                .active_entries
                .fetch_sub(count, std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
        count
    }
    /// Immediately release any handoff protection guards created by a cancelled
    /// or closed producer request so retired publishers never pin evicted pages.
    pub(crate) fn clear_handoff_protections_for_request(
        &self,
        owner: crate::lifecycle::OwnerToken,
        request: u64,
    ) -> usize {
        let target = Some((owner, request));
        self.remove_handoff_protections_where(|entry| entry.owner == target)
    }
    pub(crate) fn clear_handoff_protections_for_pages<'a>(
        &self,
        owner: crate::lifecycle::OwnerToken,
        request: u64,
        pages: impl IntoIterator<Item = &'a PageIdentity>,
    ) -> usize {
        if self.handoff_protections.is_empty() {
            return 0;
        }
        let target = Some((owner, request));
        let mut by_shard: [Vec<&'a PageIdentity>; HANDOFF_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for page in pages {
            by_shard[HandoffProtections::shard_index(page)].push(page);
        }
        let mut released = Vec::new();
        for (shard_idx, bucket) in by_shard.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut entries = self.handoff_protections.shards[shard_idx].lock();
            if entries.is_empty() {
                continue;
            }
            for page in bucket {
                let remove_key = if let Some(list) = entries.get_mut(page) {
                    let mut idx = 0;
                    while idx < list.len() {
                        if list[idx].owner == target {
                            released.push(list.swap_remove(idx).guard);
                        } else {
                            idx += 1;
                        }
                    }
                    list.is_empty()
                } else {
                    false
                };
                if remove_key {
                    entries.remove(page);
                }
            }
        }
        let count = released.len();
        if count > 0 {
            self.handoff_protections
                .active_entries
                .fetch_sub(count, std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
        count
    }
    pub(crate) fn clear_handoff_protections_for_owner(&self, owner: crate::lifecycle::OwnerToken) -> usize {
        self.remove_handoff_protections_where(|entry| entry.owner.is_some_and(|(o, _)| o == owner))
    }
    #[cfg(test)]
    pub(crate) fn age_handoff_protections_for_test(&self, age: Duration) {
        let target = Instant::now().checked_sub(age).unwrap_or_else(Instant::now);
        for shard in &self.handoff_protections.shards {
            let mut entries = shard.lock();
            for list in entries.values_mut() {
                for entry in list.iter_mut() {
                    entry.refreshed_at = target;
                }
            }
        }
    }
    /// Clear handoff-grace protections tied to retiring pools or pages during
    /// explicit pool retirement / role conversion so 15s grace TTLs never block
    /// deterministic backing teardown.
    pub(crate) fn clear_handoff_protections_for_retirement(
        &self,
        locations: &[Location],
        pages: &[PageIdentity],
    ) -> usize {
        if self.handoff_protections.is_empty() || (locations.is_empty() && pages.is_empty()) {
            return 0;
        }
        let loc_set: std::collections::HashSet<&Location> = locations.iter().collect();
        let page_set: std::collections::HashSet<&PageIdentity> = pages.iter().collect();
        let mut released = Vec::new();
        for shard in &self.handoff_protections.shards {
            let mut entries = shard.lock();
            if entries.is_empty() {
                continue;
            }
            entries.retain(|page, list| {
                let page_retiring = page_set.contains(page);
                let mut idx = 0;
                while idx < list.len() {
                    let loc_retiring = list[idx]
                        .source_location
                        .as_ref()
                        .is_some_and(|loc| loc_set.contains(loc));
                    if loc_retiring || (list[idx].source_location.is_none() && page_retiring) {
                        released.push(list.swap_remove(idx).guard);
                    } else {
                        idx += 1;
                    }
                }
                !list.is_empty()
            });
        }
        let count = released.len();
        if count > 0 {
            self.handoff_protections
                .active_entries
                .fetch_sub(count, std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
        count
    }
    /// Under acute capacity exhaustion on `locations` (when zero unprotected
    /// idle fine pages or macro blocks remain), release the single oldest
    /// non-flushing idle handoff-grace protection group residing on `locations`
    /// (excluding `protected` logical keys). Preserves live active readers,
    /// explicit request/session protections, and any owner currently flushing
    /// Redis directory metadata while breaking tail-pinned 8s grace stalls
    /// (e.g. unconsumed terminal decode tail pages under `PrefixTailOnly`).
    pub(crate) fn release_oldest_idle_handoff_protection_for_locations(
        &self,
        locations: &std::collections::HashSet<Location>,
        protected: &std::collections::HashSet<LogicalPageKey>,
        min_age: Duration,
    ) -> usize {
        if locations.is_empty() || self.handoff_protections.is_empty() {
            return 0;
        }
        let now = Instant::now();
        let flushing_snapshot: std::collections::HashSet<(crate::lifecycle::OwnerToken, u64), ahash::RandomState> =
            self.handoff_protections.flushing_owners.lock().keys().copied().collect();
        let candidates: Vec<(Instant, Option<(crate::lifecycle::OwnerToken, u64)>, PageIdentity)> = {
            let mut out = Vec::new();
            for shard in &self.handoff_protections.shards {
                let entries = shard.lock();
                if entries.is_empty() {
                    continue;
                }
                for (page, list) in entries.iter() {
                    if protected.contains(&page.logical_key()) {
                        continue;
                    }
                    for entry in list {
                        if entry.owner.is_some_and(|key| flushing_snapshot.contains(&key)) {
                            continue;
                        }
                        if now.saturating_duration_since(entry.refreshed_at) < min_age {
                            continue;
                        }
                        out.push((entry.expires_at, entry.owner, page.clone()));
                    }
                }
            }
            out
        };
        if candidates.is_empty() {
            return 0;
        }
        let mut sorted = candidates;
        sorted.sort_by_key(|(expires_at, _, _)| *expires_at);
        let mut victim: Option<(Option<(crate::lifecycle::OwnerToken, u64)>, PageIdentity)> = None;
        for (_, owner, page) in sorted {
            let Ok(handle) = self.page(&page, false) else {
                continue;
            };
            let is_idle_on_loc = {
                let guard = handle.lock();
                let found = guard.replicas.iter().any(|(rk, entry)| {
                    locations.contains(&rk.location)
                        && entry.phase() == ReplicaPhase::Ready
                        && entry.readers() == 0
                        && entry.publication_owner.is_none()
                });
                found
            };
            if is_idle_on_loc {
                victim = Some((owner, page));
                break;
            }
        }
        let Some((victim_owner, victim_page)) = victim else {
            return 0;
        };
        let mut released = Vec::new();
        {
            match victim_owner {
                Some(owner_key) => {
                    if self.handoff_protections.flushing_owners.lock().contains_key(&owner_key) {
                        return 0;
                    }
                    for shard in &self.handoff_protections.shards {
                        let mut entries = shard.lock();
                        if entries.is_empty() {
                            continue;
                        }
                        entries.retain(|page, list| {
                            if protected.contains(&page.logical_key()) {
                                return true;
                            }
                            let mut idx = 0;
                            while idx < list.len() {
                                if list[idx].owner == Some(owner_key) {
                                    released.push(list.swap_remove(idx).guard);
                                } else {
                                    idx += 1;
                                }
                            }
                            !list.is_empty()
                        });
                    }
                }
                None => {
                    let shard_idx = HandoffProtections::shard_index(&victim_page);
                    let mut entries = self.handoff_protections.shards[shard_idx].lock();
                    let remove_key = if let Some(list) = entries.get_mut(&victim_page) {
                        if let Some(pos) = list.iter().position(|e| e.owner.is_none()) {
                            released.push(list.swap_remove(pos).guard);
                        }
                        list.is_empty()
                    } else {
                        false
                    };
                    if remove_key {
                        entries.remove(&victim_page);
                    }
                }
            }
        }
        let count = released.len();
        if count > 0 {
            self.handoff_protections
                .active_entries
                .fetch_sub(count, std::sync::atomic::Ordering::AcqRel);
        }
        if count > 0 && crate::util::ttft_diagnostics_enabled() {
            eprintln!(
                "[ttft.v2.handoff.emergency_release] owner={victim_owner:?} released={count} min_age_ms={}",
                min_age.as_millis(),
            );
        }
        SessionPageProtection::release_vec(released);
        count
    }
    pub(crate) fn has_active_handoff_protections(&self) -> bool {
        !self.handoff_protections.is_empty()
    }
    pub(crate) fn earliest_handoff_protection_deadline(&self) -> Option<Instant> {
        if self.handoff_protections.is_empty() {
            return None;
        }
        let flush_grace = handoff_protection_ttl().saturating_mul(4);
        let flushing_snapshot: std::collections::HashSet<(crate::lifecycle::OwnerToken, u64), ahash::RandomState> =
            self.handoff_protections.flushing_owners.lock().keys().copied().collect();
        let mut earliest: Option<Instant> = None;
        for shard in &self.handoff_protections.shards {
            let entries = shard.lock();
            if entries.is_empty() {
                continue;
            }
            for list in entries.values() {
                for entry in list {
                    let deadline = if entry.owner.is_some_and(|key| flushing_snapshot.contains(&key)) {
                        entry.expires_at + flush_grace
                    } else {
                        entry.expires_at
                    };
                    earliest = Some(earliest.map_or(deadline, |cur| cur.min(deadline)));
                }
            }
        }
        earliest
    }
    pub(crate) fn note_handoff_pages_exported(&self, pages: &[PageIdentity]) {
        if pages.is_empty() || self.handoff_protections.is_empty() {
            return;
        }
        let mut by_shard: [Vec<&PageIdentity>; HANDOFF_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for page in pages {
            by_shard[HandoffProtections::shard_index(page)].push(page);
        }
        let mut released = Vec::new();
        for (shard_idx, bucket) in by_shard.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut entries = self.handoff_protections.shards[shard_idx].lock();
            if entries.is_empty() {
                continue;
            }
            for page in bucket {
                let remove_key = if let Some(list) = entries.get_mut(page) {
                    if let Some((oldest_pos, _)) = list
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, entry)| entry.created_at)
                    {
                        let target = &mut list[oldest_pos];
                        target.remaining_readers = target.remaining_readers.saturating_sub(1);
                        if target.remaining_readers == 0 {
                            released.push(list.swap_remove(oldest_pos).guard);
                        }
                    }
                    list.is_empty()
                } else {
                    false
                };
                if remove_key {
                    entries.remove(page);
                }
            }
        }
        if !released.is_empty() {
            self.handoff_protections
                .active_entries
                .fetch_sub(released.len(), std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
    }
    /// Release handoff protection entries whose producer location differs from
    /// `consumer_location`, so local peer-GPU prefix hits (e.g., Decode GPU0
    /// reusing already-resident multi-turn/warm prefix pages published or read
    /// by Prefill GPU1) immediately clear Prefill's handoff pins instead of
    /// letting them linger until TTL expiry.
    pub(crate) fn note_handoff_pages_consumed_by_location(
        &self,
        pages: &[PageIdentity],
        consumer_location: &Location,
    ) {
        if pages.is_empty() || self.handoff_protections.is_empty() {
            return;
        }
        let mut by_shard: [Vec<&PageIdentity>; HANDOFF_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for page in pages {
            by_shard[HandoffProtections::shard_index(page)].push(page);
        }
        let mut released = Vec::new();
        for (shard_idx, bucket) in by_shard.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut entries = self.handoff_protections.shards[shard_idx].lock();
            if entries.is_empty() {
                continue;
            }
            for page in bucket {
                let remove_key = if let Some(list) = entries.get_mut(page) {
                    if let Some((pos, _)) = list
                        .iter()
                        .enumerate()
                        .filter(|(_, entry)| {
                            entry
                                .source_location
                                .as_ref()
                                .is_some_and(|src| src != consumer_location)
                        })
                        .min_by_key(|(_, entry)| entry.created_at)
                    {
                        let entry = &mut list[pos];
                        entry.remaining_readers = entry.remaining_readers.saturating_sub(1);
                        if entry.remaining_readers == 0 {
                            released.push(list.swap_remove(pos).guard);
                        }
                    }
                    list.is_empty()
                } else {
                    false
                };
                if remove_key {
                    entries.remove(page);
                }
            }
        }
        if !released.is_empty() {
            self.handoff_protections
                .active_entries
                .fetch_sub(released.len(), std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
    }
    /// Release handoff protection entries produced by a different client owner
    /// (`producer_owner != consumer_owner`). Used by shared Host pools such as
    /// `sequence_checkpoint` where Prefill and Decode share the same Host pool
    /// location but hold distinct `OwnerToken`s, so concurrent same-role Prefill
    /// reads do not prematurely clear Prefill's handoff pin before Decode reads.
    pub(crate) fn note_handoff_pages_consumed_by_owner(
        &self,
        pages: &[PageIdentity],
        consumer_owner: crate::lifecycle::OwnerToken,
    ) {
        if pages.is_empty() || self.handoff_protections.is_empty() {
            return;
        }
        let mut by_shard: [Vec<&PageIdentity>; HANDOFF_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for page in pages {
            by_shard[HandoffProtections::shard_index(page)].push(page);
        }
        let mut released = Vec::new();
        for (shard_idx, bucket) in by_shard.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut entries = self.handoff_protections.shards[shard_idx].lock();
            if entries.is_empty() {
                continue;
            }
            for page in bucket {
                let remove_key = if let Some(list) = entries.get_mut(page) {
                    if let Some((pos, _)) = list
                        .iter()
                        .enumerate()
                        .filter(|(_, entry)| {
                            entry
                                .owner
                                .is_none_or(|(producer_owner, _)| producer_owner != consumer_owner)
                        })
                        .min_by_key(|(_, entry)| entry.created_at)
                    {
                        let entry = &mut list[pos];
                        entry.remaining_readers = entry.remaining_readers.saturating_sub(1);
                        if entry.remaining_readers == 0 {
                            released.push(list.swap_remove(pos).guard);
                        }
                    }
                    list.is_empty()
                } else {
                    false
                };
                if remove_key {
                    entries.remove(page);
                }
            }
        }
        if !released.is_empty() {
            self.handoff_protections
                .active_entries
                .fetch_sub(released.len(), std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
    }
    /// Record that a pre-publish staged source export (e.g. forward layer-wise
    /// preload) completed its physical transfer before terminal publication.
    /// Releases any already-armed handoff protection on those pages and records
    /// any not-yet-published pages so the subsequent `protect_handoff_pages`
    /// call does not re-pin already-delivered layers for the full handoff TTL.
    pub(crate) fn note_staged_handoff_pages_exported(&self, pages: &[PageIdentity]) {
        if pages.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut pending_pre_publish = Vec::new();
        let mut released = Vec::new();
        let mut by_shard: [Vec<&PageIdentity>; HANDOFF_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for page in pages {
            by_shard[HandoffProtections::shard_index(page)].push(page);
        }
        for (shard_idx, bucket) in by_shard.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut entries = self.handoff_protections.shards[shard_idx].lock();
            for page in bucket {
                let mut matched_live = false;
                let remove_key = if let Some(list) = entries.get_mut(page) {
                    if let Some((oldest_pos, _)) = list
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, entry)| entry.created_at)
                    {
                        matched_live = true;
                        let target = &mut list[oldest_pos];
                        target.remaining_readers = target.remaining_readers.saturating_sub(1);
                        if target.remaining_readers == 0 {
                            released.push(list.swap_remove(oldest_pos).guard);
                        }
                    }
                    list.is_empty()
                } else {
                    false
                };
                if remove_key {
                    entries.remove(page);
                }
                if !matched_live {
                    pending_pre_publish.push(page.clone());
                }
            }
        }
        if !released.is_empty() {
            self.handoff_protections
                .active_entries
                .fetch_sub(released.len(), std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
        if !pending_pre_publish.is_empty() {
            let mut pre = self.pre_exported_handoff_pages.lock();
            if pre.len().saturating_add(pending_pre_publish.len()) > MAX_PRE_EXPORTED_STAGED_PAGES {
                pre.retain(|_, (_, recorded_at)| now.saturating_duration_since(*recorded_at) < PRE_EXPORTED_STAGED_TTL);
            }
            for page in pending_pre_publish {
                if pre.len() >= MAX_PRE_EXPORTED_STAGED_PAGES && !pre.contains_key(&page) {
                    break;
                }
                pre.entry(page)
                    .and_modify(|(count, ts)| {
                        *count = count.saturating_add(1);
                        *ts = now;
                    })
                    .or_insert((1, now));
            }
        }
    }
    pub(crate) fn begin_handoff_flush(
        self: &Arc<Self>,
        owner: crate::lifecycle::OwnerToken,
        request: u64,
    ) -> HandoffFlushGuard {
        let key = (owner, request);
        *self.handoff_protections.flushing_owners.lock().entry(key).or_insert(0) += 1;
        HandoffFlushGuard {
            store: self.clone(),
            owner: key,
            completed: false,
        }
    }
    fn finish_handoff_flush(&self, key: (crate::lifecycle::OwnerToken, u64), refresh_ttl: bool) {
        let ttl = handoff_protection_ttl();
        let new_expires = if refresh_ttl && !ttl.is_zero() {
            Some(Instant::now() + ttl)
        } else {
            None
        };
        {
            let mut flushing = self.handoff_protections.flushing_owners.lock();
            if let Some(count) = flushing.get_mut(&key) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    flushing.remove(&key);
                }
            }
        }
        if let Some(expires_at) = new_expires.filter(|_| !self.handoff_protections.is_empty()) {
            let now = Instant::now();
            let target = Some(key);
            for shard in &self.handoff_protections.shards {
                let mut entries = shard.lock();
                if entries.is_empty() {
                    continue;
                }
                for list in entries.values_mut() {
                    for entry in list.iter_mut() {
                        if entry.owner == target {
                            entry.refreshed_at = entry.refreshed_at.max(now);
                            entry.expires_at = entry.expires_at.max(expires_at);
                        }
                    }
                }
            }
        }
    }
    pub(crate) fn expire_handoff_protections(&self, now: Instant) -> usize {
        let flush_grace = handoff_protection_ttl().saturating_mul(4);
        {
            let mut pre = self.pre_exported_handoff_pages.lock();
            if !pre.is_empty() {
                pre.retain(|_, (_, recorded_at)| now.saturating_duration_since(*recorded_at) < PRE_EXPORTED_STAGED_TTL);
            }
        }
        if self.has_preloaded_remote_handoffs() {
            let mut preloaded = self.preloaded_remote_handoffs.lock();
            if !preloaded.is_empty() {
                preloaded.retain(|_, (_, _, recorded_at)| now.saturating_duration_since(*recorded_at) < PRE_EXPORTED_STAGED_TTL);
                self.preloaded_remote_count
                    .store(preloaded.len(), std::sync::atomic::Ordering::Release);
            }
        }
        if self.handoff_protections.is_empty() {
            return 0;
        }
        let flushing_snapshot: std::collections::HashSet<(crate::lifecycle::OwnerToken, u64), ahash::RandomState> =
            self.handoff_protections.flushing_owners.lock().keys().copied().collect();
        let mut released = Vec::new();
        for shard in &self.handoff_protections.shards {
            let mut entries = shard.lock();
            if entries.is_empty() {
                continue;
            }
            entries.retain(|_, list| {
                let mut idx = 0;
                while idx < list.len() {
                    let entry = &list[idx];
                    let in_flush = entry.owner.is_some_and(|key| flushing_snapshot.contains(&key));
                    let effective_deadline = if in_flush {
                        entry.expires_at + flush_grace
                    } else {
                        entry.expires_at
                    };
                    if effective_deadline <= now {
                        released.push(list.swap_remove(idx).guard);
                    } else {
                        idx += 1;
                    }
                }
                !list.is_empty()
            });
        }
        let count = released.len();
        if count > 0 {
            self.handoff_protections
                .active_entries
                .fetch_sub(count, std::sync::atomic::Ordering::AcqRel);
        }
        SessionPageProtection::release_vec(released);
        count
    }
    /// Record remote source provenance `(provider, epoch)` for speculatively
    /// preloaded pages (assigned or opportunistic) so when foreground Decode
    /// subsequently hits them locally (`local_count == count`), it can send
    /// `AckHandoffExported` to release Prefill's GPU handoff pin immediately
    /// instead of waiting for TTL expiry.
    pub(crate) fn record_preloaded_remote_handoffs(
        &self,
        entries: Vec<(PageIdentity, String, u64)>,
    ) {
        if entries.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut map = self.preloaded_remote_handoffs.lock();
        if map.len().saturating_add(entries.len()) > MAX_PRE_EXPORTED_STAGED_PAGES {
            map.retain(|_, (_, _, recorded_at)| {
                now.saturating_duration_since(*recorded_at) < PRE_EXPORTED_STAGED_TTL
            });
        }
        for (page, provider, epoch) in entries {
            if map.len() >= MAX_PRE_EXPORTED_STAGED_PAGES && !map.contains_key(&page) {
                break;
            }
            map.insert(page, (provider, epoch, now));
        }
        self.preloaded_remote_count
            .store(map.len(), std::sync::atomic::Ordering::Release);
    }
    #[inline]
    pub(crate) fn has_preloaded_remote_handoffs(&self) -> bool {
        self.preloaded_remote_count
            .load(std::sync::atomic::Ordering::Acquire)
            > 0
    }
    pub(crate) fn take_preloaded_remote_handoffs(
        &self,
        pages: &[PageIdentity],
    ) -> Vec<(PageIdentity, String, u64)> {
        if pages.is_empty() || !self.has_preloaded_remote_handoffs() {
            return Vec::new();
        }
        let now = Instant::now();
        let mut map = self.preloaded_remote_handoffs.lock();
        let mut taken = Vec::new();
        for page in pages {
            if let Some((provider, epoch, recorded_at)) = map.remove(page) {
                if now.saturating_duration_since(recorded_at) < PRE_EXPORTED_STAGED_TTL {
                    taken.push((page.clone(), provider, epoch));
                }
            }
        }
        self.preloaded_remote_count
            .store(map.len(), std::sync::atomic::Ordering::Release);
        taken
    }
    pub(crate) fn protect_resolved_pages(&self,session:&str,
        handles:Vec<ResolvedPageHandle>)->Result<Vec<SessionPageProtection>> {
        Self::validate_protection_session(session)?;
        let mut guards=Vec::with_capacity(handles.len());
        for candidate in handles {
            let cell=candidate.0;
            if !Arc::ptr_eq(&cell.authority,&self.authority) {
                SessionPageProtection::release_many(guards);
                return Err(DataFlowError::Stale("resolved page handle authority".into()));
            }
            match self.protect_page_handle(cell,None) {
                Ok(guard)=>guards.push(guard),
                Err(error)=>{SessionPageProtection::release_many(guards);return Err(error);}
            }
        }
        Ok(guards)
    }
    /// Transfer each original guard as soon as it is acquired. Unlike the
    /// provisional activation batch, a later failure preserves the accepted
    /// prefix, matching incremental Host inventory updates.
    pub(crate) fn protect_session_pages_into(&self,session:&str,identities:Vec<PageIdentity>,
        mut accept:impl FnMut(PageIdentity,SessionPageProtection))->Result<()> {
        if identities.is_empty() {return Ok(());}
        Self::validate_protection_session(session)?;
        let pages=self.find_existing_pages(&identities);
        let events=self.capacity_events();
        let mut last_frozen_param:Option<Arc<str>>=None;
        for (identity,page) in identities.into_iter().zip(pages) {
            // A miss is validated/created at its original position only. The
            // lookup batch cannot let a later invalid page precede an earlier
            // Removing/holder-bound failure, or freeze an unprocessed policy.
            let page=match page {
                Some(page)=>page,
                None=>self.create_page_cached_policy(&identity,&mut last_frozen_param)?,
            };
            let guard=self.protect_page_handle(page,events.clone())?;
            accept(identity,guard);
        }
        Ok(())
    }
    /// Compact product protection for `(template_index, column_index, page_id)`
    /// entries. Reuses pre-resolved canonical handles when available and only
    /// queries the directory for remaining entries, preserving exact order.
    pub(crate) fn protect_session_pages_compact(
        &self,
        session:&str,
        templates:&[PageIdentity],
        pending:&[(usize,usize,u64)],
        resolved:&mut dyn FnMut(usize,usize)->Option<ResolvedPageHandle>,
        mut accept:impl FnMut(usize,u64,SessionPageProtection),
    )->Result<()> {
        if pending.is_empty() {return Ok(());}
        Self::validate_protection_session(session)?;
        let same_str=|left:&Arc<str>,right:&Arc<str>|Arc::ptr_eq(left,right) || left==right;
        let mut handles:Vec<Option<PageHandle>>=Vec::with_capacity(pending.len());
        let mut missing_positions=Vec::new();
        let mut missing_identities=Vec::new();
        for (pos,&(t_idx,col_idx,page_id)) in pending.iter().enumerate() {
            let template=&templates[t_idx];
            let handle=resolved(t_idx,col_idx).and_then(|candidate| {
                let cell=&candidate.0;
                let id=&cell.identity;
                (Arc::ptr_eq(&cell.authority,&self.authority)
                    && id.page_id==page_id
                    && same_str(&id.component,&template.component)
                    && same_str(&id.parameter,&template.parameter)
                    && same_str(&id.revision,&template.revision)
                    && same_str(&id.schema,&template.schema))
                    .then_some(candidate.0)
            });
            if handle.is_none() {
                missing_positions.push(pos);
                let mut id=template.clone();
                id.page_id=page_id;
                missing_identities.push(id);
            }
            handles.push(handle);
        }
        if !missing_identities.is_empty() {
            let found=self.find_existing_pages(&missing_identities);
            for (pos,found_handle) in missing_positions.into_iter().zip(found) {
                if found_handle.is_some() {
                    handles[pos]=found_handle;
                }
            }
        }
        let events=self.capacity_events();
        let mut last_frozen_param:Option<Arc<str>>=None;
        for (&(t_idx,_col_idx,page_id),handle) in pending.iter().zip(handles) {
            let page=match handle {
                Some(page)=>page,
                None=>{
                    let mut identity=templates[t_idx].clone();
                    identity.page_id=page_id;
                    self.create_page_cached_policy(&identity,&mut last_frozen_param)?
                }
            };
            let guard=self.protect_page_handle(page,events.clone())?;
            accept(t_idx,page_id,guard);
        }
        Ok(())
    }
    /// Refresh existing handoff protection deadlines (bounded at `created_at + 4 * ttl`)
    /// when a remote peer actively discovers ready replicas on these pages via
    /// `LookupPages`, keeping in-flight PD handoffs protected while Decode waits
    /// in its local GPU capacity queue. Also refreshes sibling pages owned by the
    /// same producer request so macro-prefix + sub-macro-tail pages stay intact
    /// together.
    pub(crate) fn refresh_handoff_protections_for_pages(&self, pages: &[PageIdentity]) -> usize {
        let ttl = handoff_protection_ttl();
        if pages.is_empty() || ttl.is_zero() || self.handoff_protections.is_empty() {
            return 0;
        }
        let now = Instant::now();
        let max_lifetime = ttl.saturating_mul(4);
        let mut by_shard: [Vec<&PageIdentity>; HANDOFF_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for page in pages {
            by_shard[HandoffProtections::shard_index(page)].push(page);
        }
        let mut owners: std::collections::HashSet<(crate::lifecycle::OwnerToken, u64), ahash::RandomState> =
            std::collections::HashSet::default();
        let mut refreshed = 0usize;
        for (shard_idx, bucket) in by_shard.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut entries = self.handoff_protections.shards[shard_idx].lock();
            if entries.is_empty() {
                continue;
            }
            for page in bucket {
                if let Some(list) = entries.get_mut(page) {
                    for entry in list.iter_mut() {
                        let cap = entry.created_at + max_lifetime;
                        let target = (now + ttl).min(cap);
                        if target > entry.expires_at {
                            entry.expires_at = target;
                            entry.refreshed_at = now;
                            refreshed += 1;
                        } else if now < cap {
                            entry.refreshed_at = entry.refreshed_at.max(now);
                        }
                        if let Some(owner_key) = entry.owner {
                            owners.insert(owner_key);
                        }
                    }
                }
            }
        }
        if !owners.is_empty() {
            for shard in &self.handoff_protections.shards {
                let mut entries = shard.lock();
                if entries.is_empty() {
                    continue;
                }
                for list in entries.values_mut() {
                    for entry in list.iter_mut() {
                        if entry.owner.is_some_and(|key| owners.contains(&key)) {
                            let cap = entry.created_at + max_lifetime;
                            let target = (now + ttl).min(cap);
                            if target > entry.expires_at {
                                entry.expires_at = target;
                                entry.refreshed_at = now;
                                refreshed += 1;
                            } else if now < cap {
                                entry.refreshed_at = entry.refreshed_at.max(now);
                            }
                        }
                    }
                }
            }
        }
        refreshed
    }
}

#[cfg(test)]
mod handoff_flush_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    use crate::lifecycle::OwnerToken;

    #[test]
    fn handoff_flush_guard_prevents_premature_expiry_and_refreshes_ttl_after_flush() {
        let store = Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let owner = OwnerToken { epoch: 7, id: 1 };
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "layer.0.k".into(),
            page_id: 42,
        };
        store.protect_handoff_pages(Some((owner, 99)), std::slice::from_ref(&page), 1).unwrap();
        let ttl = handoff_protection_ttl();
        assert!(!ttl.is_zero());

        // While flush guard is held, passing `now = Instant::now() + ttl + 100ms` must NOT expire the protection.
        let guard = store.begin_handoff_flush(owner, 99);
        let after_initial_ttl = Instant::now() + ttl + Duration::from_millis(100);
        assert_eq!(store.expire_handoff_protections(after_initial_ttl), 0);

        // Finishing publication clears flush hold AND extends deadline to now + ttl.
        guard.finish_published();
        assert!(store.earliest_handoff_protection_deadline().is_some());
        // Still protected before refreshed deadline.
        assert_eq!(store.expire_handoff_protections(Instant::now() + ttl / 2), 0);
        // Expires cleanly after refreshed deadline.
        assert_eq!(store.expire_handoff_protections(Instant::now() + ttl + Duration::from_millis(50)), 1);
        assert!(store.earliest_handoff_protection_deadline().is_none());
    }

    #[test]
    fn clear_handoff_protections_for_pages_releases_only_superseded_owner_pages() {
        let store = Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let owner = OwnerToken { epoch: 7, id: 2 };
        let page = |id| PageIdentity {
            parameter: "ckpt".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "rank:0:conv:0".into(),
            page_id: id,
        };
        let old_page = page(1);
        let terminal_page = page(2);
        store.protect_handoff_pages(Some((owner, 10)), &[old_page.clone(), terminal_page.clone()], 1).unwrap();
        store.protect_handoff_pages(Some((owner, 11)), std::slice::from_ref(&old_page), 1).unwrap();
        assert_eq!(store.clear_handoff_protections_for_pages(owner, 10, [&old_page]), 1);
        assert_eq!(store.page(&old_page, false).unwrap().lock().protection_count(), 1);
        assert_eq!(store.page(&terminal_page, false).unwrap().lock().protection_count(), 1);
        assert_eq!(store.clear_handoff_protections_for_pages(owner, 11, [&old_page]), 1);
        assert_eq!(store.page(&old_page, false).unwrap().lock().protection_count(), 0);
    }

    #[test]
    fn staged_pre_publish_export_skips_redundant_handoff_protection_and_releases_live_guards() {
        let store = Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let owner = OwnerToken { epoch: 7, id: 3 };
        let page = |id| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "layer.0.k".into(),
            page_id: id,
        };
        let p_pre = page(10);
        let p_live = page(11);
        // Case 1: staged wave finishes transferring p_pre BEFORE terminal publication arms protection.
        store.note_staged_handoff_pages_exported(std::slice::from_ref(&p_pre));
        store.protect_handoff_pages(Some((owner, 20)), &[p_pre.clone(), p_live.clone()], 1).unwrap();
        assert_eq!(
            store.page(&p_pre, false).unwrap().lock().protection_count(),
            0,
            "already staged-exported page must not be re-pinned for 8s on terminal publish"
        );
        assert_eq!(
            store.page(&p_live, false).unwrap().lock().protection_count(),
            1,
            "not-yet-exported page must still receive handoff protection"
        );
        // Case 2: staged wave finishes transferring p_live AFTER terminal publication armed protection.
        store.note_staged_handoff_pages_exported(std::slice::from_ref(&p_live));
        assert_eq!(
            store.page(&p_live, false).unwrap().lock().protection_count(),
            0,
            "late staged export must release already-armed handoff protection"
        );
        assert!(!store.has_active_handoff_protections());
    }

    #[test]
    fn emergency_release_drops_oldest_idle_handoff_while_preserving_flushing_and_newer_entries() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(loc.clone(), 4, 16).unwrap();
            let key = ReplicaKey { layout: "full".into(), location: loc.clone() };
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let owner = OwnerToken { epoch: 9, id: 1 };
            let page = |id| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "layer.0.k".into(),
                page_id: id,
            };
            let p_flush = page(1);
            let p_old = page(2);
            let p_new = page(3);
            for p in [&p_flush, &p_old, &p_new] {
                drop(store.initialize(p, &key, &[1u8; 16]).await.unwrap());
            }
            // Owner 10 is still flushing Redis metadata (must NEVER be released).
            store.protect_handoff_pages(Some((owner, 10)), std::slice::from_ref(&p_flush), 1).unwrap();
            let _flush_guard = store.begin_handoff_flush(owner, 10);
            std::thread::sleep(std::time::Duration::from_millis(2));
            // Owner 11 is an older idle unconsumed handoff (should be released first).
            store.protect_handoff_pages(Some((owner, 11)), std::slice::from_ref(&p_old), 1).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(2));
            // Owner 12 is a fresher handoff (must remain protected).
            store.protect_handoff_pages(Some((owner, 12)), std::slice::from_ref(&p_new), 1).unwrap();

            let loc_set = std::collections::HashSet::from([loc]);
            let empty_protected = std::collections::HashSet::new();
            // Fresh entries younger than `min_age` must NEVER be evicted prematurely.
            let fresh_skip = store.release_oldest_idle_handoff_protection_for_locations(
                &loc_set,
                &empty_protected,
                std::time::Duration::from_secs(1),
            );
            assert_eq!(fresh_skip, 0, "fresh PD handoff entries within min_age must stay protected");
            let released = store.release_oldest_idle_handoff_protection_for_locations(
                &loc_set,
                &empty_protected,
                std::time::Duration::ZERO,
            );
            assert_eq!(released, 1);
            assert_eq!(store.page(&p_flush, false).unwrap().lock().protection_count(), 1, "flushing owner must remain protected");
            assert_eq!(store.page(&p_old, false).unwrap().lock().protection_count(), 0, "oldest idle handoff must be released");
            assert_eq!(store.page(&p_new, false).unwrap().lock().protection_count(), 1, "fresher handoff must remain protected");
        });
    }

    #[test]
    fn handoff_protection_succeeds_on_ready_replica_while_peer_tier_is_removing() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let gpu0 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            let gpu1 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu1".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(gpu0.clone(), 4, 16).unwrap();
            transport.register_location(gpu1.clone(), 4, 16).unwrap();
            let key0 = ReplicaKey { layout: "full".into(), location: gpu0.clone() };
            let key1 = ReplicaKey { layout: "full".into(), location: gpu1.clone() };
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let owner = OwnerToken { epoch: 9, id: 2 };
            let page = PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "layer.0.k".into(),
                page_id: 42,
            };
            drop(store.initialize(&page, &key0, &[7u8; 16]).await.unwrap());
            drop(store.copy(&page, &key0, &key1).await.unwrap());
            // Simulate Decode GPU0 entering `ReplicaPhase::Removing` while Prefill GPU1 holds `Ready`.
            {
                let handle = store.page(&page, false).unwrap();
                let mut guard = handle.lock();
                guard.replicas.get_mut(&key0).unwrap().set_phase(ReplicaPhase::Removing);
            }
            store
                .protect_handoff_pages(Some((owner, 77)), std::slice::from_ref(&page), 1)
                .expect("handoff protection must not fail when Ready replica exists alongside peer Removing");
            assert_eq!(store.page(&page, false).unwrap().lock().protection_count(), 1);
        });
    }

    #[test]
    fn host_pool_has_peer_handoff_only_when_multiple_device_pools_exist() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let host = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "ckpt_host".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            let dev0 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: crate::memory::StorageMedium::Device { device: 0 },
            };
            let dev1 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu1".into(),
                storage: crate::memory::StorageMedium::Device { device: 1 },
            };
            transport.register_location(host.clone(), 4, 16).unwrap();
            let store = Arc::new(ReplicaStore::new(transport));
            let page = |id| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "layer.0.k".into(),
                page_id: id,
            };
            let khost = ReplicaKey { layout: "full".into(), location: host.clone() };
            let k0 = ReplicaKey { layout: "full".into(), location: dev0.clone() };
            let k1 = ReplicaKey { layout: "full".into(), location: dev1.clone() };
            drop(store.initialize(&page(1), &khost, &[1u8; 16]).await.unwrap());
            assert!(!store.has_peer_handoff_pool(&host), "0 device pools => no peer handoff");
            let p2 = store.page(&page(2), true).unwrap();
            let _m0 = store.index_replica(&k0, &p2);
            assert!(!store.has_peer_handoff_pool(&host), "single GPU => no peer handoff");
            assert!(!store.has_peer_handoff_pool(&dev0));
            let p3 = store.page(&page(3), true).unwrap();
            let _m1 = store.index_replica(&k1, &p3);
            assert!(store.has_peer_handoff_pool(&host), "shared-MM multi-GPU host checkpoint needs handoff protection");
            assert!(store.has_peer_handoff_pool(&dev0));
            assert!(store.has_peer_handoff_pool(&dev1));
            let owner = OwnerToken { epoch: 10, id: 1 };
            let other_owner = OwnerToken { epoch: 10, id: 2 };
            store
                .protect_handoff_pages_from_location(Some((owner, 1)), Some(&dev1), &[page(1)], 1)
                .unwrap();
            assert_eq!(store.page(&page(1), false).unwrap().lock().protection_count(), 1);
            // Same producer location or same producer owner must not prematurely clear handoff pin.
            store.note_handoff_pages_consumed_by_location(&[page(1)], &dev1);
            assert_eq!(store.page(&page(1), false).unwrap().lock().protection_count(), 1);
            store.note_handoff_pages_consumed_by_owner(&[page(1)], owner);
            assert_eq!(store.page(&page(1), false).unwrap().lock().protection_count(), 1);
            // Cross-role consumer on a different GPU releases the pin immediately.
            store.note_handoff_pages_consumed_by_location(&[page(1)], &dev0);
            assert_eq!(store.page(&page(1), false).unwrap().lock().protection_count(), 0);
            // Re-arm and verify cross-owner release for shared Host checkpoint pools.
            store.protect_handoff_pages(Some((owner, 2)), &[page(1)], 1).unwrap();
            assert_eq!(store.page(&page(1), false).unwrap().lock().protection_count(), 1);
            store.note_handoff_pages_consumed_by_owner(&[page(1)], other_owner);
            assert_eq!(store.page(&page(1), false).unwrap().lock().protection_count(), 0);
        });
    }

    #[test]
    fn peer_lookup_refreshes_handoff_protection_and_sibling_owner_pages() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(loc.clone(), 4, 16).unwrap();
            let key = ReplicaKey { layout: "full".into(), location: loc.clone() };
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let owner = OwnerToken { epoch: 11, id: 1 };
            let page = |id| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "layer.0.k".into(),
                page_id: id,
            };
            let prefix_page = page(1);
            let tail_page = page(2);
            drop(store.initialize(&prefix_page, &key, &[1u8; 16]).await.unwrap());
            drop(store.initialize(&tail_page, &key, &[2u8; 16]).await.unwrap());
            store
                .protect_handoff_pages(Some((owner, 55)), &[prefix_page.clone(), tail_page.clone()], 1)
                .unwrap();
            let before = store.earliest_handoff_protection_deadline().unwrap();
            std::thread::sleep(Duration::from_millis(15));
            // Peer looks up only the sub-macro tail page; both tail and sibling prefix
            // page owned by request 55 must have their handoff deadline refreshed.
            let (templates, entries) = store
                .describe_ready_replicas_for_peer("kv", "r1", "s1", &["layer.0.k".into()], &[2])
                .unwrap();
            assert_eq!(templates.len(), 1);
            assert_eq!(entries.len(), 1);
            let after = store.earliest_handoff_protection_deadline().unwrap();
            assert!(after > before, "peer lookup must extend handoff protection deadline");
            // Refreshed entry must also stay protected against emergency release within min_age.
            let loc_set = std::collections::HashSet::from([loc]);
            let skipped = store.release_oldest_idle_handoff_protection_for_locations(
                &loc_set,
                &std::collections::HashSet::new(),
                Duration::from_millis(500),
            );
            assert_eq!(skipped, 0);
        });
    }

    #[test]
    fn handoff_protection_batch_skips_removing_page_without_dropping_ready_pages() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(loc.clone(), 4, 16).unwrap();
            let key = ReplicaKey { layout: "full".into(), location: loc.clone() };
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let owner = OwnerToken { epoch: 12, id: 1 };
            let page = |id| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "layer.0.k".into(),
                page_id: id,
            };
            let removing_page = page(1);
            let fresh_page = page(2);
            drop(store.initialize(&removing_page, &key, &[1u8; 16]).await.unwrap());
            drop(store.initialize(&fresh_page, &key, &[2u8; 16]).await.unwrap());
            // Transition `removing_page`'s only replica into `Removing` (zero `Ready` replicas).
            {
                let handle = store.page(&removing_page, false).unwrap();
                let mut guard = handle.lock();
                guard
                    .replicas
                    .get_mut(&key)
                    .unwrap()
                    .set_phase(ReplicaPhase::Removing);
            }
            store
                .protect_handoff_pages(
                    Some((owner, 88)),
                    &[removing_page.clone(), fresh_page.clone()],
                    1,
                )
                .unwrap();
            assert_eq!(
                store.page(&removing_page, false).unwrap().lock().protection_count(),
                0,
                "retiring page with zero Ready replicas must be skipped"
            );
            assert_eq!(
                store.page(&fresh_page, false).unwrap().lock().protection_count(),
                1,
                "freshly published Ready page in the same batch must still receive handoff protection"
            );
        });
    }

    #[test]
    fn preloaded_remote_handoffs_record_and_consume_once() {
        let store = Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let p1 = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "layer.0.k".into(),
            page_id: 101,
        };
        let p2 = PageIdentity { page_id: 102, ..p1.clone() };
        assert!(!store.has_preloaded_remote_handoffs());
        store.record_preloaded_remote_handoffs(vec![
            (p1.clone(), "10.0.0.1:5000".into(), 7),
            (p2.clone(), "10.0.0.1:5000".into(), 7),
        ]);
        assert!(store.has_preloaded_remote_handoffs());
        let taken = store.take_preloaded_remote_handoffs(&[p1.clone()]);
        assert_eq!(taken, vec![(p1.clone(), "10.0.0.1:5000".into(), 7)]);
        assert!(store.take_preloaded_remote_handoffs(&[p1]).is_empty());
        assert!(store.has_preloaded_remote_handoffs());
        assert_eq!(store.take_preloaded_remote_handoffs(&[p2]).len(), 1);
        assert!(!store.has_preloaded_remote_handoffs());
    }

    #[test]
    fn retire_pool_replicas_clears_handoff_protections_and_idle_staged_reservations() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let key = ReplicaKey {
                layout: "whole".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu-retire".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            transport.register_location(key.location.clone(), 8, 16).unwrap();
            let store = Arc::new(ReplicaStore::new(transport));
            let p1 = PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "k".into(),
                page_id: 1,
            };
            let lease = store.initialize(&p1, &key, &[9u8; 16]).await.unwrap();
            drop(lease);
            store.protect_handoff_pages_from_location(
                Some((crate::lifecycle::OwnerToken { epoch: 1, id: 1 }, 1)),
                Some(&key.location),
                &[p1.clone()],
                1,
            ).unwrap();
            assert!(store.has_active_handoff_protections());
            // Normal eviction is blocked by the 60s handoff pin.
            assert!(store.evict(&p1, &key).await.is_err());

            let p2 = PageIdentity { page_id: 2, ..p1.clone() };
            let incoming = store.prepare_incoming(&[(p2, key.clone(), 16)]).unwrap();
            let reservation = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
            let _reg_id = store.register_staged_reservation(reservation);

            // Explicit pool retirement clears both handoff pins and idle staged reservations.
            store.retire_pool_replicas(&[key.location.clone()]).await.unwrap();
            assert!(!store.has_active_handoff_protections());
            assert!(store.acquire(&p1, &key).is_err());
            assert_eq!(store.pool_usage(&key.location).unwrap().available, 8);
        });
    }
}
