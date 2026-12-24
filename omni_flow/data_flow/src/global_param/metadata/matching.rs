//! Discovery is a hint; source-local generation checks and physical pins fence IO.
use super::*;
use std::{borrow::Borrow,collections::{BTreeMap,HashMap}};

// Amortize scheduling over four commands without extending one Lua execution.
use crate::global_param::limits::{
    DEFAULT_INVENTORY_LIMIT as DIRECTORY_SYNC_ROWS,
    DEFAULT_WIRE_BATCH_ROWS as DIRECTORY_COMMAND_ROWS,
};
type DirectoryPages=indexmap::IndexSet<Arc<PageIdentity>,ahash::RandomState>;
type GroupCacheKeys=indexmap::IndexSet<(Arc<str>,u64),ahash::RandomState>;

/// Compact logical-page entry cached from Redis `:gb:`/`:gpage:` group replies.
/// One 24-byte record covers all `L` aligned components of a logical page across
/// the cluster by referencing the shared `GroupCatalogSpec` (so 65,536 entries
/// cache 65,536 logical pages instead of only `65,536 / L`).
#[derive(Clone,Debug)]
struct CachedGroupEntry {
    spec: Arc<GroupCatalogSpec>,
    generation: u64,
    slot: u64,
}
impl PartialEq for CachedGroupEntry {
    fn eq(&self, other: &Self) -> bool {
        self.spec.gid == other.spec.gid && self.generation == other.generation && self.slot == other.slot
    }
}
impl Eq for CachedGroupEntry {}

#[derive(Clone,Debug)]
enum CachedGroupSlots {
    One(CachedGroupEntry),
    Many(Vec<CachedGroupEntry>),
}
#[derive(Clone,Debug)]
struct CachedGroupRecord {
    slots: CachedGroupSlots,
    cached_at: std::time::Instant,
}
impl CachedGroupSlots {
    fn from_vec(mut entries: Vec<CachedGroupEntry>) -> Option<Self> {
        entries.sort_by(|a, b| a.spec.gid.cmp(&b.spec.gid).then(a.generation.cmp(&b.generation)).then(a.slot.cmp(&b.slot)));
        entries.dedup();
        match entries.len() {
            0 => None,
            1 => Some(Self::One(entries.pop().unwrap())),
            _ => Some(Self::Many(entries)),
        }
    }
    fn iter(&self) -> std::slice::Iter<'_, CachedGroupEntry> {
        match self {
            Self::One(entry) => std::slice::from_ref(entry).iter(),
            Self::Many(entries) => entries.iter(),
        }
    }
    fn remove_replica(&mut self, gid: &str, generation: u64, slot: u64) -> bool {
        match self {
            Self::One(entry) => entry.spec.gid.as_ref() == gid && entry.generation == generation && entry.slot == slot,
            Self::Many(entries) => {
                entries.retain(|e| !(e.spec.gid.as_ref() == gid && e.generation == generation && e.slot == slot));
                if entries.len() == 1 {
                    let only = entries.pop().unwrap();
                    *self = Self::One(only);
                    false
                } else {
                    entries.is_empty()
                }
            }
        }
    }
    fn upsert_replica(&mut self, entry: CachedGroupEntry) {
        match self {
            Self::One(existing) => {
                if existing.spec.gid == entry.spec.gid {
                    *existing = entry;
                } else {
                    let prev = existing.clone();
                    let mut entries = vec![prev, entry];
                    entries.sort_by(|a, b| a.spec.gid.cmp(&b.spec.gid).then(a.generation.cmp(&b.generation)).then(a.slot.cmp(&b.slot)));
                    *self = Self::Many(entries);
                }
            }
            Self::Many(entries) => {
                if let Some(existing) = entries.iter_mut().find(|e| e.spec.gid == entry.spec.gid) {
                    *existing = entry;
                } else {
                    entries.push(entry);
                    entries.sort_by(|a, b| a.spec.gid.cmp(&b.spec.gid).then(a.generation.cmp(&b.generation)).then(a.slot.cmp(&b.slot)));
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Directory {
    config:Option<MatchingConfig>,required:std::collections::HashSet<String>,
    // One descriptor per page/provider. Cache and pending sets are key-only
    // indexes into this record; eviction cannot discard pending announcements.
    records:HashMap<Arc<PageIdentity>,DirectoryRows,ahash::RandomState>,
    // The discovery cache is advisory. A bounded clock over its dense index
    // avoids maintaining lexicographic eviction order for every publication.
    cached:DirectoryPages,cache_cursor:usize,
    // Logical-page aligned-group hot cache populated only from non-empty Redis
    // group reads (`:gb:`/`:gpage:`). Avoids exploding `L` components into `L`
    // per-component `PageIdentity` entries and enables 256-logical-page batched
    // background async refresh without polling empty cold misses.
    group_records:HashMap<Arc<str>,HashMap<u64,CachedGroupRecord,ahash::RandomState>,ahash::RandomState>,
    group_cached:GroupCacheKeys,
    group_cache_cursor:usize,
    group_refresh_cursor:usize,
    // Pending state and each dirty position live only in the original record.
    // A dense walk list needs no second hash table over the same page identity.
    // The counter remains the exact descriptor bound, including all providers.
    dirty:Vec<Arc<PageIdentity>>,pending_count:usize,
    cursor:Option<PageIdentity>,refresh:std::collections::BTreeSet<PageIdentity>,
    enqueue_seq:u64}
struct DirectoryRow {
    descriptor: DirectoryDescriptor,
    pending: Option<bool>,
    ever_in_redis: bool,
    dirty_seq: u64,
}
/// A page commonly has one descriptor. Keep that original row inline, without
/// a second key string or a separately allocated B-tree per page. Additional
/// providers remain ordered by their full wire identity; no routing authority.
#[derive(Default)]
struct DirectoryRows {first:Option<DirectoryRow>,more:BTreeMap<Arc<str>,DirectoryRow>,dirty_position:Option<usize>,remote_loaded:bool}
impl DirectoryRows {
    fn get(&self,id:&str)->Option<&DirectoryRow> {
        self.first.as_ref().filter(|row|row.descriptor.id()==id).or_else(||self.more.get(id))
    }
    fn get_mut(&mut self,id:&str)->Option<&mut DirectoryRow> {
        if self.first.as_ref().is_some_and(|row|row.descriptor.id()==id) {self.first.as_mut()} else {self.more.get_mut(id)}
    }
    fn insert(&mut self,mut row:DirectoryRow) {
        match self.first.as_mut() {
            None=>self.first=Some(row),
            Some(first) if row.descriptor.id()==first.descriptor.id()=>*first=row,
            Some(first)=>{
                if row.descriptor.id()<first.descriptor.id() {std::mem::swap(first,&mut row);}
                self.more.insert(row.descriptor.shared_id(),row);
            }}
    }
    fn remove(&mut self,id:&str) {
        if self.first.as_ref().is_some_and(|row|row.descriptor.id()==id) {
            self.first=self.more.pop_first().map(|(_,row)|row);
        } else {self.more.remove(id);}
    }
    fn values(&self)->impl Iterator<Item=&DirectoryRow> {self.first.iter().chain(self.more.values())}
    fn values_mut(&mut self)->impl Iterator<Item=&mut DirectoryRow> {self.first.iter_mut().chain(self.more.values_mut())}
    fn retain(&mut self,mut keep:impl FnMut(&DirectoryRow)->bool) {
        self.more.retain(|_,row|keep(row));
        if self.first.as_ref().is_some_and(|row|!keep(row)) {self.first=self.more.pop_first().map(|(_,row)|row);}
    }
    fn is_empty(&self)->bool {self.first.is_none()}
    #[cfg(test)]fn len(&self)->usize {usize::from(self.first.is_some())+self.more.len()}
}

type DirectoryUpdate = ((Arc<PageIdentity>, Arc<str>), (DirectoryDescriptor, bool));
impl Directory {
    fn visible(&self,page:&PageIdentity)->Vec<PublishedReplica> {
        if !self.cached.contains(page) {return Vec::new();}
        self.records.get(page).into_iter().flat_map(|rows|rows.values())
            .filter(|row|row.pending!=Some(false)).map(|row|row.descriptor.materialize()).collect()
    }
    fn has_remote_loaded_visible(&self,page:&PageIdentity)->bool {
        self.cached.contains(page) && self.records.get(page).is_some_and(|rows|rows.remote_loaded && rows.values().any(|row|row.pending!=Some(false)))
    }
    fn expand_group_slots(slots: &CachedGroupSlots, comp: &str, expand_any_fallback: bool) -> Vec<PublishedReplica> {
        let mut rows = Vec::new();
        for entry in slots.iter() {
            let gen_str = entry.generation.to_string();
            let slot_str = entry.slot.to_string();
            let expanded = if expand_any_fallback {
                entry.spec.expand_component_or_any(comp, &gen_str, &slot_str)
            } else if comp == "*" {
                entry.spec.expand_any(&gen_str, &slot_str)
            } else {
                entry.spec.expand_component(comp, &gen_str, &slot_str)
            };
            if let Some(replica) = expanded {
                if !rows.iter().any(|existing: &PublishedReplica| existing.id == replica.id) {
                    rows.push(replica);
                }
            }
        }
        rows
    }
    fn expand_fresh_group_entries_hot(
        &self,
        prefix: &str,
        page: &PageIdentity,
        now: std::time::Instant,
        ttl: std::time::Duration,
    ) -> Option<Vec<PublishedReplica>> {
        let record = self.group_records.get(prefix)?.get(&page.page_id)?;
        if now.saturating_duration_since(record.cached_at) >= ttl {
            return None;
        }
        let rows = Self::expand_group_slots(&record.slots, page.component.as_ref(), true);
        (!rows.is_empty()).then_some(rows)
    }
    fn expand_group_entries(&self, prefix: &str, page: &PageIdentity, expand_any_fallback: bool) -> Option<Vec<PublishedReplica>> {
        let slots = &self.group_records.get(prefix)?.get(&page.page_id)?.slots;
        let comp = page.component.as_ref();
        let mut rows = Self::expand_group_slots(slots, comp, expand_any_fallback);
        if rows.is_empty() {
            return None;
        }
        // Overlay any locally pending publish/withdraw mutations on top of the
        // cached remote logical-page view so local updates are immediately visible.
        for (id, row, publish) in self.pending_page(page) {
            rows.retain(|candidate| candidate.id.as_ref() != id || (!publish && !row.matches_published(candidate)));
            if publish {
                let materialized = row.materialize();
                if !rows.iter().any(|existing| existing.id == materialized.id) {
                    rows.push(materialized);
                }
            }
        }
        if let Some(existing) = self.records.get(page).filter(|_| self.cached.contains(page)) {
            for row in existing.values().filter(|r| r.pending != Some(false)) {
                let materialized = row.descriptor.materialize();
                if !rows.iter().any(|r| r.id == materialized.id) {
                    rows.push(materialized);
                }
            }
        }
        rows.sort_by(|a, b| a.id.cmp(&b.id));
        Some(rows)
    }
    fn visible_with_group(&self, prefix: &str, page: &PageIdentity) -> Vec<PublishedReplica> {
        if let Some(rows) = self.expand_group_entries(prefix, page, false) {
            return rows;
        }
        self.visible(page)
    }
    fn cache_group_page(&mut self, prefix: &str, page_id: u64, slots: CachedGroupSlots, limit: usize) {
        if limit == 0 {
            return;
        }
        let prefix_arc: Arc<str> = match self.group_records.get_key_value(prefix) {
            Some((existing, _)) => existing.clone(),
            None => Arc::from(prefix),
        };
        let key = (prefix_arc.clone(), page_id);
        if !self.group_cached.contains(&key) {
            if self.group_cached.len() >= limit {
                let index = self.group_cache_cursor % self.group_cached.len();
                if let Some((victim_prefix, victim_pid)) = self.group_cached.swap_remove_index(index) {
                    self.group_cache_cursor = (index + 1) % limit;
                    let remove_prefix = if let Some(by_page) = self.group_records.get_mut(victim_prefix.as_ref()) {
                        by_page.remove(&victim_pid);
                        by_page.is_empty()
                    } else {
                        false
                    };
                    if remove_prefix {
                        self.group_records.remove(victim_prefix.as_ref());
                    }
                }
            }
            self.group_cached.insert(key);
        }
        self.group_records.entry(prefix_arc).or_default().insert(
            page_id,
            CachedGroupRecord {
                slots,
                cached_at: std::time::Instant::now(),
            },
        );
    }
    fn remove_group_page(&mut self, prefix: &str, page_id: u64) {
        let key_arc = match self.group_records.get_key_value(prefix) {
            Some((existing, _)) => existing.clone(),
            None => return,
        };
        let remove_prefix = if let Some(by_page) = self.group_records.get_mut(prefix) {
            by_page.remove(&page_id);
            by_page.is_empty()
        } else {
            false
        };
        if remove_prefix {
            self.group_records.remove(prefix);
        }
        self.group_cached.swap_remove(&(key_arc, page_id));
    }
    fn remove_group_replica(&mut self, prefix: &str, page_id: u64, gid: &str, generation: u64, slot: u64) {
        let become_empty = self
            .group_records
            .get_mut(prefix)
            .and_then(|by_page| by_page.get_mut(&page_id))
            .is_some_and(|rec| rec.slots.remove_replica(gid, generation, slot));
        if become_empty {
            self.remove_group_page(prefix, page_id);
        }
    }
    fn upsert_group_replica_if_cached(
        &mut self,
        prefix: &str,
        page_id: u64,
        spec: Arc<GroupCatalogSpec>,
        generation: u64,
        slot: u64,
    ) -> bool {
        if let Some(rec) = self
            .group_records
            .get_mut(prefix)
            .and_then(|by_page| by_page.get_mut(&page_id))
        {
            rec.slots.upsert_replica(CachedGroupEntry { spec, generation, slot });
            rec.cached_at = std::time::Instant::now();
            true
        } else {
            false
        }
    }
    fn next_group_refresh_batch(&mut self, limit: usize) -> Vec<(Arc<str>, u64)> {
        let total = self.group_cached.len();
        if total == 0 || limit == 0 {
            return Vec::new();
        }
        let count = total.min(limit);
        let mut start = self.group_refresh_cursor % total;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(item) = self.group_cached.get_index(start) {
                out.push(item.clone());
            }
            start = (start + 1) % total;
        }
        self.group_refresh_cursor = start;
        out
    }
    fn pending<P:Borrow<PageIdentity>>(&self,key:&(P,Arc<str>))->Option<(&DirectoryDescriptor,bool)> {
        self.pending_for(key.0.borrow(),key.1.as_ref())
    }
    fn pending_for(&self,page:&PageIdentity,id:&str)->Option<(&DirectoryDescriptor,bool)> {
        self.records.get(page)?.get(id).and_then(|row|row.pending.map(|p|(&row.descriptor,p)))
    }
    fn matches<P:Borrow<PageIdentity>>(&self,key:&(P,Arc<str>),value:&(DirectoryDescriptor,bool))->bool {
        self.pending(key).is_some_and(|(row,publish)|publish==value.1 && row==&value.0)
    }
    #[cfg(test)]
    fn updates(&self,limit:usize)->Vec<DirectoryUpdate> {
        self.dirty.iter().flat_map(|page| {
            self.records[page].values().filter_map(move |row|row.pending.map(|publish| {
                ((page.clone(),row.descriptor.shared_id()),(row.descriptor.clone(),publish))
            }))
        }).take(limit).collect()
    }
    fn take_dispatch_updates(&mut self, limit: usize, prioritize_publishes_up_to: Option<u64>) -> Vec<DirectoryUpdate> {
        let mut out = Vec::with_capacity(limit.min(self.pending_count));
        if self.dirty.len() <= limit && self.pending_count <= limit {
            for page in &self.dirty {
                if let Some(rows) = self.records.get_mut(page) {
                    for row in rows.values_mut() {
                        if let Some(publish) = row.pending {
                            // Mark before releasing the lock so any concurrent withdraw
                            // sees this publish as potentially in-flight to Redis.
                            row.ever_in_redis = true;
                            out.push(((page.clone(), row.descriptor.shared_id()), (row.descriptor.clone(), publish)));
                        }
                    }
                }
            }
            return out;
        }
        // `self.dirty` uses `swap_remove`, so physical vec order becomes LIFO
        // under sustained churn. Aggregate `(min_tier, min_seq)` per logical
        // `page_id` across ALL dirty components so components of the same
        // logical page ALWAYS receive the identical sort key even when one
        // component also has a second pending tier row with a different seq.
        let mut page_order: HashMap<u64, (u8, u64), ahash::RandomState> = HashMap::with_hasher(ahash::RandomState::new());
        let mut dirty_entries: Vec<(u64, usize)> = Vec::with_capacity(self.dirty.len());
        for (idx, page) in self.dirty.iter().enumerate() {
            if let Some(rows) = self.records.get(page) {
                let mut best_tier = u8::MAX;
                let mut best_seq = u64::MAX;
                for row in rows.values() {
                    if let Some(publish) = row.pending {
                        let tier = match prioritize_publishes_up_to {
                            Some(target_seq) if publish && row.dirty_seq <= target_seq => 0,
                            Some(_) if publish => 1,
                            Some(_) => 2,
                            None => 0};
                        if (tier, row.dirty_seq) < (best_tier, best_seq) {
                            best_tier = tier;
                            best_seq = row.dirty_seq;
                        }
                    }
                }
                if best_tier != u8::MAX {
                    page_order
                        .entry(page.page_id)
                        .and_modify(|cur| {
                            if (best_tier, best_seq) < *cur {
                                *cur = (best_tier, best_seq);
                            }
                        })
                        .or_insert((best_tier, best_seq));
                    dirty_entries.push((page.page_id, idx));
                }
            }
        }
        let mut candidates: Vec<(u8, u64, u64, usize)> = dirty_entries
            .into_iter()
            .map(|(page_id, idx)| {
                let (tier, seq) = page_order[&page_id];
                (tier, seq, page_id, idx)
            })
            .collect();
        let mut boundary_split_key = None;
        if candidates.len() > limit {
            candidates.select_nth_unstable_by_key(limit, |&(tier, seq, page_id, _)| (tier, seq, page_id));
                let pivot_key = (candidates[limit].0, candidates[limit].1, candidates[limit].2);
                candidates.truncate(limit);
                candidates.sort_unstable_by_key(|&(tier, seq, page_id, _)| (tier, seq, page_id));
                let last_key = (candidates[limit - 1].0, candidates[limit - 1].1, candidates[limit - 1].2);
                let first_key = (candidates[0].0, candidates[0].1, candidates[0].2);
                if last_key == pivot_key && last_key != first_key {
                    boundary_split_key = Some(last_key);
                }
        } else {
            candidates.sort_unstable_by_key(|&(tier, seq, page_id, _)| (tier, seq, page_id));
        }
        let mut cut = candidates.len();
        if let Some(split_key) = boundary_split_key {
            while cut > 0 && (candidates[cut - 1].0, candidates[cut - 1].1, candidates[cut - 1].2) == split_key {
                cut -= 1;
            }
        }
            // A single `PageIdentity` can hold multiple pending rows (different
            // tiers/providers), so walking `candidates[..cut]` can reach `limit`
            // mid-logical-page before `cut` is exhausted. Never emit a partial
            // logical page when earlier complete logical pages already filled
            // part of this wave — keep all components of one `(tier, seq, page_id)`
            // together so aligned-group `:gpage:` publish/withdraw stays atomic.
            let mut i = 0usize;
            while i < cut {
                let group_key = (candidates[i].0, candidates[i].1, candidates[i].2);
                let mut j = i + 1;
                while j < cut && (candidates[j].0, candidates[j].1, candidates[j].2) == group_key {
                    j += 1;
                }
                let mut group_pending = 0usize;
                for &(_, _, _, idx) in &candidates[i..j] {
                    if let Some(rows) = self.records.get(&self.dirty[idx]) {
                        group_pending += rows.values().filter(|r| r.pending.is_some()).count();
                    }
                }
                if !out.is_empty() && out.len() + group_pending > limit {
                    break;
                }
                for &(_, _, _, idx) in &candidates[i..j] {
                    let page = &self.dirty[idx];
                    if let Some(rows) = self.records.get_mut(page) {
                        for row in rows.values_mut() {
                            if let Some(publish) = row.pending {
                                row.ever_in_redis = true;
                                out.push(((page.clone(), row.descriptor.shared_id()), (row.descriptor.clone(), publish)));
                            }
                        }
                    }
                }
                i = j;
                if out.len() >= limit {
                    break;
                }
            }
        out
    }
    fn pending_page(&self,page:&PageIdentity)->impl Iterator<Item=(&str,&DirectoryDescriptor,bool)> {
        self.records.get(page).into_iter().flat_map(|rows|rows.values())
            .filter_map(|row|row.pending.map(|publish|(row.descriptor.id(),&row.descriptor,publish)))
    }
    fn prune_uncached(&mut self,page:&PageIdentity) {
        let empty=self.records.get_mut(page).is_some_and(|rows| {
            rows.retain(|row|row.pending.is_some());
            rows.remote_loaded=false;
            let empty=rows.is_empty();if empty {debug_assert!(rows.dirty_position.is_none());}empty
        });
        if empty {self.records.remove(page);}
    }
    fn cache(&mut self,page:&Arc<PageIdentity>,limit:usize) {
        if self.cached.contains(page) {return;}
        if self.cached.len()>=limit {
            let index=self.cache_cursor%self.cached.len();
            let victim=self.cached.swap_remove_index(index).expect("full discovery cache");
            self.cache_cursor=(index+1)%limit;
            self.refresh.remove(victim.as_ref());self.prune_uncached(&victim);
        }
        self.cached.insert(page.clone());
    }
    fn acknowledge<P:Borrow<PageIdentity>>(&mut self,key:&(P,Arc<str>),row:&DirectoryDescriptor,publish:bool,revoke:bool) {
        let page=key.0.borrow();
        let cached=self.cached.contains(page);
        // Match, mutate and prune the same canonical record in one lookup.
        // A stale ACK still cannot clear a replacement or its pending action.
        let (matched,retired,empty)=if let Some(rows)=self.records.get_mut(page) {
            let current=rows.get(key.1.as_ref());
            let same=current.is_some_and(|current|&current.descriptor==row);
            let matched=same && current.is_some_and(|current|current.pending.is_some_and(|action|revoke || action==publish));
            if revoke && same {rows.remove(key.1.as_ref());} else if !revoke && matched {
                if publish {rows.get_mut(key.1.as_ref()).unwrap().pending=None;} else {rows.remove(key.1.as_ref());}
            }
            // Uncached records retain only pending rows. Pruning here also
            // answers whether this page has any remaining dirty providers.
            let pending=if cached {rows.values().any(|row|row.pending.is_some())}
                else {rows.retain(|row|row.pending.is_some());!rows.is_empty()};
            let retired=if pending {None} else {rows.dirty_position.take()};
            (matched,retired,!cached && rows.is_empty())
        } else {(false,None,false)};
        if matched {self.pending_count-=1;}
        if let Some(position)=retired {
            let removed=self.dirty.swap_remove(position);debug_assert_eq!(removed.as_ref(),page);
            if let Some(moved)=self.dirty.get(position) {
                self.records.get_mut(moved).expect("dirty page record").dirty_position=Some(position);
            }
        }
        if empty {self.records.remove(page);}
    }
}

impl RedisMetadata {
    pub fn set_matching(&self,config:MatchingConfig)->Result<()> {
        config.validate()?;let mut directory=self.directory.write();
        if directory.config.is_some() {return Err(DataFlowError::Invalid("matching configuration already set".into()));}
        directory.config=Some(config);Ok(())
    }
    pub fn match_policy(&self,parameter:&str)->MatchPolicy {
        let state=self.directory.read();
        let mut policy=state.config.as_ref().and_then(|c|c.parameters.get(parameter)).copied()
            .unwrap_or_default();
        // Completeness is never threshold-gated.
        if state.required.contains(parameter) {policy.require_complete=true;}
        if policy.require_complete {policy.remote_min_blocks=0;}policy
    }
    pub fn share_matching(&mut self,source:&RedisMetadata) {
        self.directory=source.directory.clone();
        self.directory_sync=source.directory_sync.clone();
        self.directory_dirty=source.directory_dirty.clone();
        self.directory_withdraw_epoch=source.directory_withdraw_epoch.clone();
        self.replica_catalog=source.replica_catalog.clone();
        self.group_catalog=source.group_catalog.clone();
        self.group_index_catalog=source.group_index_catalog.clone();
        self.resource_bucket_counts=source.resource_bucket_counts.clone();
        self.registered_groups=source.registered_groups.clone();
        self.group_bucket_count_override=source.group_bucket_count_override.clone();
        self.pool_groups=source.pool_groups.clone();
        self.pool_group_sizes=source.pool_group_sizes.clone();
        self.canonical_group_specs=source.canonical_group_specs.clone();
    }
    pub(super) fn group_directory_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("OMNI_FLOW_REDIS_GROUP_DIRECTORY")
                .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "off" | "OFF"))
                .unwrap_or(true)
        })
    }
    pub(crate) fn directory_dirty_notify(&self)->Arc<io::Notify> {self.directory_dirty.clone()}
    pub(crate) fn has_pending_directory_updates(&self)->bool {!self.directory.read().dirty.is_empty()}
    pub(super) async fn queue_directory(&self,items:&[(PageIdentity,PublishedReplica)],publish:bool)->Result<()> {
        self.queue_directory_owned(items.iter().map(|(page,row)|(page.clone(),DirectoryDescriptor::wire(row.clone()))).collect(),publish).await
    }
    /// Native publication already owns its immutable descriptors. Move them
    /// into the original directory; do not clone eight strings per page while
    /// holding its write lock. Borrowing callers use the same contract above.
    pub(super) async fn queue_directory_owned(&self,items:Vec<(PageIdentity,DirectoryDescriptor)>,publish:bool)->Result<()> {
        let item_count=items.len();
        if let Some(local)=self.local_state() {
            let (resource,rows)=self.local_rows(items.into_iter().map(|(page,row)|(page,row.materialize())))?;
            return if publish {local.lock().publish(&resource,&rows,None)} else {local.lock().withdraw(&resource,&rows)};
        }
        let trace=crate::util::ttft_diagnostics_enabled();
        let started=std::time::Instant::now();let mut flushes=0usize;let mut flush_ms=0.0;let mut keys_ms=0.0;let mut lock_wait_ms=0.0;let mut locked_ms=0.0;
        let (cache_limit,limit)=self.directory.read().config.as_ref().map_or((65536,65536),|c|(c.max_cached_pages,c.max_pending_announcements.unwrap_or(c.max_cached_pages)));
        // A full announcement queue is backpressure, not failed physical IO.
        // Keep the ordinary path local; only saturation helps drain existing
        // replayable announcements. Never hold the directory lock across Redis.
        // Share only an immutable logical key, never a slot/lease owner.
        // Allocate it before the write lock and retain the input until after
        // that lock is released, including hot replacements that keep old keys.
        let items=items.into_iter().map(|(page,row)|(Arc::new(page),row)).collect::<Vec<_>>();
        let mut incoming=items.iter();
        loop {
            // Own insertion keys once, outside the directory lock. Retain them
            // unchanged across any backpressure flush/retry.
            let preparing=trace.then(Instant::now);
            let mut wave=incoming.by_ref().take(limit).collect::<Vec<_>>();
            if wave.is_empty() {break;}
            if let Some(preparing)=preparing {keys_ms+=preparing.elapsed().as_secs_f64()*1000.0;}
            loop {
                let dirty = {let waiting=trace.then(Instant::now);let mut state=self.directory.write();
                if let Some(waiting)=waiting {lock_wait_ms+=waiting.elapsed().as_secs_f64()*1000.0;}
                let held=trace.then(Instant::now);
                // The worst-case bound admits this wave without probing every
                // key. Near capacity preserve the exact existing-key check.
                let additional=if state.pending_count+wave.len()<=limit {wave.len()} else {
                    wave.iter().filter(|(page,row)|state.pending_for(page,row.id()).is_none()).count()
                };
                let result=if state.pending_count+additional>limit {
                    Some(())
                } else {
                state.enqueue_seq=state.enqueue_seq.saturating_add(1);
                let batch_seq=state.enqueue_seq;
                // Aligned pool-group entries (`pool_group != 0`) collapse into one
                // `:gpage:` entry keyed by the hash of their full component set.
                // Never fast-cancel or filter out only a subset of components in a
                // group withdrawal (e.g. after partial advisory-cache eviction or
                // boundary dispatch), because a partial withdrawal would hash to a
                // different `gid` and strand the published `:gpage:` entry in Redis.
                let mut group_fast_cancel_ok: HashMap<(u64, u64, u64, u64), bool, ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                let mut group_superseded: HashSet<(u64, u64, u64, u64), ahash::RandomState> =
                    HashSet::with_hasher(ahash::RandomState::new());
                if !state.records.is_empty() {
                    for (page, row) in &wave {
                        if let Some((header, generation, slot, _)) = row.native_fields() {
                            if header.pool_group != 0 {
                                let key = (page.page_id, header.pool_group, generation, slot);
                                let existing = state.records.get(page.as_ref())
                                    .and_then(|rows| rows.get(row.id()));
                                if existing.is_some_and(|current| current.pending != Some(false) && current.descriptor.newer_than(row)) {
                                    group_superseded.insert(key);
                                }
                                if !publish {
                                    let can_cancel = existing.is_some_and(|current| {
                                        current.pending == Some(true)
                                            && !current.ever_in_redis
                                            && &current.descriptor == row
                                    });
                                    let entry = group_fast_cancel_ok.entry(key).or_insert(true);
                                    *entry &= can_cancel;
                                }
                            }
                        }
                    }
                }
                for (page,row) in std::mem::take(&mut wave) {
                    state.cache(&page,cache_limit);
                    let next_position=state.dirty.len();
                    let rows=state.records.entry(page.clone()).or_default();
                    let aligned_group_key = row.native_fields().and_then(|(header, generation, slot, _)| {
                        (header.pool_group != 0).then_some((page.page_id, header.pool_group, generation, slot))
                    });
                    if let Some(gkey) = aligned_group_key {
                        if group_superseded.contains(&gkey) {
                            continue;
                        }
                    }
                    let (skip_row, can_fast_cancel_row, prev_ever, additional) = match rows.get(row.id()) {
                        Some(current) => {
                            let skip = if current.pending != Some(false) {
                                if publish {
                                    current.descriptor.newer_than(&row)
                                } else if &current.descriptor != row {
                                    aligned_group_key.is_none() || current.descriptor.newer_than(row)
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            let fast_cancel = !publish
                                && current.pending == Some(true)
                                && !current.ever_in_redis
                                && &current.descriptor == row;
                            (skip, fast_cancel, current.ever_in_redis, current.pending.is_none())
                        }
                        None => (false, false, false, true),
                    };
                    if skip_row {
                        continue;
                    }
                    // Fast-cancel an unsent publish that was never dispatched to Redis
                    // and never existed in Redis: eliminates phantom withdrawals and
                    // dirty-queue inflation under high churn.
                    if !publish {
                        let allow_fast_cancel = aligned_group_key
                            .map_or(true, |group_key| group_fast_cancel_ok.get(&group_key).copied().unwrap_or(false));
                        let cancelled = if allow_fast_cancel && can_fast_cancel_row {
                            rows.remove(row.id());
                            let still_pending = rows.values().any(|entry| entry.pending.is_some());
                            let retired = if still_pending { None } else { rows.dirty_position.take() };
                            Some((retired, rows.is_empty()))
                        } else {None};
                        if let Some((retired,rows_empty))=cancelled {
                            state.pending_count-=1;
                            if let Some(position)=retired {
                                let removed=state.dirty.swap_remove(position);debug_assert_eq!(&removed,page);
                                if let Some(moved)=state.dirty.get(position).cloned() {
                                    state.records.get_mut(&moved).expect("dirty page record").dirty_position=Some(position);
                                }
                            }
                            if rows_empty && !state.cached.contains(page) {state.records.remove(page);}
                            continue;
                        }
                    }
                    rows.insert(DirectoryRow {
                        descriptor: row.clone(),
                        pending: Some(publish),
                        ever_in_redis: prev_ever,
                        dirty_seq: batch_seq,
                    });
                    let first_pending=rows.dirty_position.is_none();
                    if first_pending {rows.dirty_position=Some(next_position);}
                    state.pending_count+=usize::from(additional);
                    if first_pending {state.dirty.push(page.clone());}
                }
                None
                };
                if let Some(held)=held {locked_ms+=held.elapsed().as_secs_f64()*1000.0;}
                result};
                if dirty.is_some() {let began=std::time::Instant::now();self.flush_pending_directory().await?;flushes+=1;flush_ms+=began.elapsed().as_secs_f64()*1000.0;continue;}
                break;
            }
        }
        if item_count>0 {self.directory_dirty.notify_one();}
        if trace {
            // Formatting and a potentially slow stderr sink must never retain
            // the directory lock or turn diagnostics into publication blocking.
            let (pending,cached)={let state=self.directory.read();(state.pending_count,state.cached.len())};
            eprintln!("[ttft.v2.directory.queue] rows={} publish={} dirty={} cached={} limit={} flushes={} flush_ms={:.3} total_ms={:.3} keys_ms={keys_ms:.3} lock_wait_ms={lock_wait_ms:.3} locked_ms={locked_ms:.3}",item_count,publish,pending,cached,limit,flushes,flush_ms,started.elapsed().as_secs_f64()*1000.0);
        }
        Ok(())
    }

    /// Bounded replayable announcements. Exact generation checks prevent an old
    /// withdrawal from deleting a replacement; failures leave the batch dirty.
    #[cfg(test)]
    async fn flush_directory(&self,dirty:Vec<DirectoryUpdate>)->Result<()> {
        if dirty.is_empty() {return Ok(());}
        let metadata=self.clone();
        // Keep the lane owned until accepted Redis IO completes, even if its
        // observer is cancelled. A later flush must not overtake this batch.
        omni_native_runtime::io::submit(async move {metadata.flush_directory_owned(Some(dirty),false,None).await})?.await
            .ok_or_else(||DataFlowError::Metadata("directory sync owner stopped".into()))?
    }
    /// Select one fresh bounded wave only after acquiring the original
    /// announcement lane. Concurrent producers must not all clone and enqueue
    /// the same dirty prefix while waiting for an earlier Redis ACK.
    async fn flush_pending_directory(&self)->Result<()> {
        self.flush_pending_directory_with_priority(None).await
    }
    async fn flush_pending_directory_with_priority(&self, prioritize_publishes_up_to: Option<u64>)->Result<()> {
        let metadata=self.clone();
        omni_native_runtime::io::submit(async move {metadata.flush_directory_owned(None,false,prioritize_publishes_up_to).await})?.await
            .ok_or_else(||DataFlowError::Metadata("directory sync owner stopped".into()))?
    }
    pub async fn flush_pending_publications(&self)->Result<()> {
        if self.is_local() {return Ok(());}
        let target_seq={
            let state=self.directory.read();
            if state.dirty.is_empty() {return Ok(());}
            state.enqueue_seq
        };
        let mut prev_remaining = usize::MAX;
        let mut stalled_rounds = 0u8;
        loop {
            let remaining={
                let state=self.directory.read();
                state.dirty.iter().filter(|page|state.records.get(*page).is_some_and(|rows|rows.values().any(|r|r.pending==Some(true) && r.dirty_seq<=target_seq))).count()
            };
            if remaining == 0 {return Ok(());}
            if remaining >= prev_remaining {
                stalled_rounds = stalled_rounds.saturating_add(1);
                if stalled_rounds >= 3 {
                    return Err(DataFlowError::Metadata(format!(
                        "pending publication flush stalled with {remaining} dirty pages at seq <= {target_seq}"
                    )));
                }
            } else {
                stalled_rounds = 0;
            }
            prev_remaining = remaining;
            self.flush_pending_directory_with_priority(Some(target_seq)).await?;
        }
    }
    pub(super) async fn discard_failed_directory(&self,items:&[(PageIdentity,PublishedReplica)])->Result<()> {
        let dirty=items.iter().map(|(page,row)|((Arc::new(page.clone()),row.id.clone()),(DirectoryDescriptor::wire(row.clone()),false))).collect();
        let metadata=self.clone();
        // Failed publication cleanup needs a confirmed revocation before its
        // completed storage can be reused. Use the original announcement lane;
        // cancellation of this observer never abandons accepted Redis IO.
        omni_native_runtime::io::submit(async move {metadata.flush_directory_owned(Some(dirty),true,None).await})?.await
            .ok_or_else(||DataFlowError::Metadata("directory revocation owner stopped".into()))?
    }
    async fn flush_directory_owned(&self,dirty:Option<Vec<DirectoryUpdate>>,revoke:bool,prioritize_publishes_up_to:Option<u64>)->Result<()> {
        let trace=crate::util::ttft_diagnostics_enabled();
        let started=std::time::Instant::now();
        let _lane=self.directory_sync.lock().await;
        let lane_ms=started.elapsed().as_secs_f64()*1000.0;
        let dirty=match dirty {
            Some(dirty)=>dirty,
            None=>{
                let dispatch_cap = if Self::group_directory_enabled() {
                    DIRECTORY_SYNC_ROWS * 4
                } else {
                    DIRECTORY_SYNC_ROWS
                };
                let mut dirty=self.directory.write().take_dispatch_updates(dispatch_cap,prioritize_publishes_up_to);
                // Resource grouping needs sorted rows only for this bounded
                // send wave. Sort after releasing the publication mutex,
                // instead of maintaining a tree over every queued descriptor.
                dirty.sort_unstable_by(|a,b|a.0.cmp(&b.0));dirty
            }};
        // Snapshots can wait behind another flush. Discard changes superseded
        // while queued instead of replaying them after their replacement.
        let dirty=if revoke {dirty} else {let state=self.directory.read();dirty.into_iter()
            .filter(|(key,value)|state.matches(key,value)).collect::<Vec<_>>()};
        if !dirty.is_empty() {
            let rows=dirty.len();
            let mut commands: Vec<redis::Cmd> = Vec::new();
            let mut command_ack_groups: Vec<Vec<Vec<usize>>> = Vec::new();
            let mut command_new_groups: Vec<Vec<(String, Arc<str>)>> = Vec::new();
            let mut command_group_acks: Vec<Vec<Option<(String, u64, Arc<GroupCatalogSpec>, u64, u64, bool)>>> = Vec::new();
            let use_groups = !revoke && Self::group_directory_enabled();
            let mut resource_offset = 0usize;
            for resource in dirty.chunk_by(|a,b| {
                let (a,b)=(&a.0.0,&b.0.0);
                a.parameter==b.parameter && a.revision==b.revision && a.schema==b.schema
            }) {
                let prefix=self.prefix(&resource[0].0.0)?;
                let catalog_key=Self::replica_catalog_key(&prefix);
                let mut aligned_buckets: HashMap<(u64, &str, u64, &str, &crate::memory::StorageMedium, u64, u64, u64, bool), Vec<usize>, ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                let mut single_indices: Vec<usize> = Vec::new();
                let mut wave_short_id_ok: HashMap<usize, bool, ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                if use_groups {
                    for (local_idx, ((page, _), (desc, publish))) in resource.iter().enumerate() {
                        if let Some((header, generation, slot, _bytes)) = desc.native_fields() {
                            // Only pools bound into a real aligned slot group
                            // (`pool_group != 0`) share atomic allocation/eviction
                            // lifecycle and are eligible for `:gpage:` collapsing.
                            // Unaligned pools (`pool_group == 0`) may evict one
                            // component at a time and must stay per-component `:page:`.
                            let short_id_ok = if header.pool_group != 0 {
                                let ptr = header as *const NativeDescriptorHeader as usize;
                                *wave_short_id_ok
                                    .entry(ptr)
                                    .or_insert_with(|| self.has_canonical_short_id(&header.id))
                            } else {
                                false
                            };
                            if short_id_ok {
                                aligned_buckets
                                    .entry((
                                        page.page_id,
                                        header.provider.as_str(),
                                        header.epoch,
                                        header.layout.as_str(),
                                        &header.storage,
                                        header.pool_group,
                                        generation,
                                        slot,
                                        *publish,
                                    ))
                                    .or_default()
                                    .push(local_idx);
                                continue;
                            }
                        }
                        single_indices.push(local_idx);
                    }
                } else {
                    single_indices.extend(0..resource.len());
                }
                struct GroupOp {
                    page_id: u64,
                    spec: Arc<GroupCatalogSpec>,
                    epoch: u64,
                    generation: u64,
                    slot: u64,
                    publish: bool,
                    dirty_indices: Vec<usize>}
                let mut group_ops: Vec<GroupOp> = Vec::new();
                let mut wave_specs: HashMap<(u64, &str, u64, &str, &crate::memory::StorageMedium), Arc<GroupCatalogSpec>, ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                for ((page_id, provider, epoch, layout, storage, pool_group, generation, slot, publish), mut indices) in aligned_buckets {
                    if indices.len() < 2 {
                        single_indices.extend(indices);
                        continue;
                    }
                    let mut seen_comp = HashSet::with_capacity_and_hasher(indices.len(), ahash::RandomState::new());
                    let distinct = indices.iter().all(|&idx| seen_comp.insert(resource[idx].0.0.component.as_ref()));
                    if !distinct {
                        single_indices.extend(indices);
                        continue;
                    }
                    indices.sort_unstable();
                    let expected_group_len = self.registered_pool_group_size(pool_group, provider, storage);
                    if let Some(expected_len) = expected_group_len {
                        if indices.len() != expected_len {
                            // Never register a partial-component `gid` into `:rgroups`.
                            // If this is a withdrawal for a pool group whose canonical
                            // full-member `GroupCatalogSpec` is already known, withdraw
                            // that exact canonical `gid`; otherwise fall back to single
                            // rows so `:rgroups` never accumulates bogus subset specs.
                            if !publish {
                                if let Some(canonical_spec) = self.cached_canonical_group_spec(&prefix, pool_group, provider, storage, layout) {
                                    let dirty_indices = indices.into_iter().map(|i| resource_offset + i).collect();
                                    group_ops.push(GroupOp {
                                        page_id,
                                        spec: canonical_spec,
                                        epoch,
                                        generation,
                                        slot,
                                        publish,
                                        dirty_indices});
                                    continue;
                                }
                            }
                            single_indices.extend(indices);
                            continue;
                        }
                    }
                    let spec_key = (pool_group, provider, epoch, layout, storage);
                    let reused_spec = wave_specs
                        .get(&spec_key)
                        .cloned()
                        .or_else(|| {
                            expected_group_len.and_then(|_| {
                                self.cached_canonical_group_spec(&prefix, pool_group, provider, storage, layout)
                            })
                        })
                        .filter(|candidate| {
                            candidate.matches_members(
                                provider,
                                epoch,
                                layout,
                                indices.len(),
                                indices.iter().map(|&idx| {
                                    let ((page, _), (desc, _)) = &resource[idx];
                                    let (header, _, _, bytes) = desc.native_fields().unwrap();
                                    (page.component.as_ref(), header.id.as_ref(), bytes)
                                }),
                            )
                        });
                    let spec = match reused_spec {
                        Some(cached) => {
                            wave_specs.entry(spec_key).or_insert_with(|| cached.clone());
                            cached
                        }
                        None => {
                            let members: Vec<(Arc<str>, Arc<str>, u64)> = indices
                                .iter()
                                .map(|&idx| {
                                    let ((page, _), (desc, _)) = &resource[idx];
                                    let (header, _, _, bytes) = desc.native_fields().unwrap();
                                    (page.component.clone(), header.id.clone(), bytes)
                                })
                                .collect();
                            let built = GroupCatalogSpec::from_members(provider, epoch, layout, members)?;
                            if expected_group_len.is_some() {
                                self.remember_canonical_group_spec(&prefix, pool_group, provider, storage, layout, built.clone());
                            }
                            wave_specs.insert(spec_key, built.clone());
                            built
                        }
                    };
                    let dirty_indices = indices.into_iter().map(|i| resource_offset + i).collect();
                    group_ops.push(GroupOp {
                        page_id,
                        spec,
                        epoch,
                        generation,
                        slot,
                        publish,
                        dirty_indices});
                }
                if !group_ops.is_empty() {
                    group_ops.sort_unstable_by(|a, b| a.page_id.cmp(&b.page_id).then_with(|| a.spec.gid.cmp(&b.spec.gid)));
                    let rgroups_key = Self::group_catalog_key(&prefix);
                    let bucket_count = self.configured_group_bucket_count();
                    if bucket_count > 0 {
                        self.remember_resource_bucket_count(&prefix, bucket_count);
                    }
                    let mut gwaves: Vec<&[GroupOp]> = group_ops.chunks(DIRECTORY_COMMAND_ROWS).rev().collect();
                    while let Some(gwave) = gwaves.pop() {
                        let mut header_map: HashMap<Arc<str>, usize, ahash::RandomState> = HashMap::with_hasher(ahash::RandomState::new());
                        let mut shared_specs: Vec<(&Arc<GroupCatalogSpec>, u64)> = Vec::new();
                        let mut geometry: Vec<Option<(u64, &'static str)>> = Vec::new();
                        let mut encoded_rows: Vec<(usize, u64, u64, &'static str)> = Vec::with_capacity(gwave.len());
                        for op in gwave {
                            let op_str = if op.publish { "publish" } else { "withdraw" };
                            let hidx = match header_map.entry(op.spec.gid.clone()) {
                                std::collections::hash_map::Entry::Occupied(entry) => {
                                    let idx = *entry.get();
                                    if geometry[idx - 1] != Some((op.generation, op_str)) {
                                        geometry[idx - 1] = None;
                                    }
                                    idx
                                }
                                std::collections::hash_map::Entry::Vacant(entry) => {
                                    let idx = shared_specs.len() + 1;
                                    shared_specs.push((&op.spec, op.epoch));
                                    geometry.push(Some((op.generation, op_str)));
                                    entry.insert(idx);
                                    idx
                                }
                            };
                            encoded_rows.push((hidx, op.generation, op.slot, op_str));
                        }
                        let compact = geometry.iter().all(Option::is_some);
                        let mut cmd = redis::cmd("EVALSHA");
                        let mut bucket_key_indices: Vec<usize> = Vec::new();
                        if bucket_count > 0 {
                            let mut unique_buckets: Vec<String> = Vec::with_capacity(gwave.len());
                            let mut bucket_map: HashMap<usize, usize, ahash::RandomState> =
                                HashMap::with_capacity_and_hasher(gwave.len(), ahash::RandomState::new());
                            bucket_key_indices.reserve(gwave.len());
                            for op in gwave {
                                let bidx = (op.page_id as usize) & (bucket_count - 1);
                                let kidx = match bucket_map.entry(bidx) {
                                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                                    std::collections::hash_map::Entry::Vacant(e) => {
                                        let k = unique_buckets.len() + 1;
                                        unique_buckets.push(format!("{prefix}:gb:{bidx:x}"));
                                        e.insert(k);
                                        k
                                    }
                                };
                                bucket_key_indices.push(kidx);
                            }
                            cmd.arg(pool::group_directory_script().get_hash())
                                .arg(1 + unique_buckets.len())
                                .arg(&rgroups_key);
                            for bk in &unique_buckets {
                                cmd.arg(bk);
                            }
                            cmd.arg(if compact { "gbucket-v2" } else { "gbucket-v1" })
                                .arg(shared_specs.len())
                                .arg(gwave.len());
                        } else {
                            cmd.arg(pool::group_directory_script().get_hash())
                                .arg(1 + gwave.len())
                                .arg(&rgroups_key);
                            for op in gwave {
                                cmd.arg(Self::group_page_key(&prefix, op.page_id));
                            }
                            cmd.arg(if compact { "group-v2" } else { "group-v1" })
                                .arg(shared_specs.len());
                        }
                        let mut specs_to_cache = Vec::new();
                        let mut wave_new_groups: Vec<(String, Arc<str>)> = Vec::new();
                        for (hdr_pos, ((spec, epoch), geom)) in shared_specs.iter().zip(&geometry).enumerate() {
                            let already_reg = self.is_group_registered(&prefix, &spec.gid);
                            let spec_field = if already_reg { None } else { Some(spec.canonical_json.as_str()) };
                            let buckets_field = if bucket_count > 0 && hdr_pos == 0 {
                                Some(bucket_count)
                            } else {
                                None
                            };
                            if !already_reg {
                                specs_to_cache.push((*spec).clone());
                                wave_new_groups.push((prefix.clone(), spec.gid.clone()));
                            }
                            let header_json = if compact {
                                let (gen, op_str) = geom.unwrap();
                                #[derive(Serialize)]
                                struct CompactGroupHeader<'a> {
                                    gid: &'a str,
                                    #[serde(skip_serializing_if = "Option::is_none")]
                                    spec: Option<&'a str>,
                                    #[serde(skip_serializing_if = "Option::is_none")]
                                    buckets: Option<usize>,
                                    epoch: String,
                                    generation: String,
                                    operation: &'a str}
                                serde_json::to_string(&CompactGroupHeader {
                                    gid: &spec.gid,
                                    spec: spec_field,
                                    buckets: buckets_field,
                                    epoch: epoch.to_string(),
                                    generation: gen.to_string(),
                                    operation: op_str})?
                            } else {
                                #[derive(Serialize)]
                                struct FullGroupHeader<'a> {
                                    gid: &'a str,
                                    #[serde(skip_serializing_if = "Option::is_none")]
                                    spec: Option<&'a str>,
                                    #[serde(skip_serializing_if = "Option::is_none")]
                                    buckets: Option<usize>,
                                    epoch: String}
                                serde_json::to_string(&FullGroupHeader {
                                    gid: &spec.gid,
                                    spec: spec_field,
                                    buckets: buckets_field,
                                    epoch: epoch.to_string()})?
                            };
                            cmd.arg(header_json);
                        }
                        if !specs_to_cache.is_empty() {
                            self.remember_group_specs(&prefix, specs_to_cache);
                        }
                        if bucket_count > 0 {
                            for ((op, kidx), (hidx, gen, slot, op_str)) in gwave.iter().zip(bucket_key_indices).zip(encoded_rows) {
                                cmd.arg(kidx).arg(op.page_id.to_be_bytes().as_slice()).arg(hidx);
                                if compact {
                                    cmd.arg(slot);
                                } else {
                                    cmd.arg(gen).arg(slot).arg(op_str);
                                }
                            }
                        } else {
                            for (hidx, gen, slot, op_str) in encoded_rows {
                                cmd.arg(hidx);
                                if compact {
                                    cmd.arg(slot);
                                } else {
                                    cmd.arg(gen).arg(slot).arg(op_str);
                                }
                            }
                        }
                        if gwave.len() > 1 && pool::command_bytes(&cmd) > MAX_PIPELINE_BYTES {
                            let (left, right) = gwave.split_at(gwave.len() / 2);
                            gwaves.push(right);
                            gwaves.push(left);
                            continue;
                        }
                        let ack_groups = gwave.iter().map(|op| op.dirty_indices.clone()).collect();
                        let group_acks = gwave
                            .iter()
                            .map(|op| {
                                Some((
                                    prefix.clone(),
                                    op.page_id,
                                    op.spec.clone(),
                                    op.generation,
                                    op.slot,
                                    op.publish,
                                ))
                            })
                            .collect();
                        command_ack_groups.push(ack_groups);
                        command_new_groups.push(wave_new_groups);
                        command_group_acks.push(group_acks);
                        commands.push(cmd);
                    }
                }
                single_indices.sort_unstable();
                let mut single_waves: Vec<&[usize]> = single_indices.chunks(DIRECTORY_COMMAND_ROWS).rev().collect();
                while let Some(wave_indices) = single_waves.pop() {
                    let wave: Vec<&DirectoryUpdate> = wave_indices.iter().map(|&i| &resource[i]).collect();
                    let mut cmd=redis::cmd("EVALSHA");
                    if wave.iter().all(|(_, (row,_))|row.typed_directory_fields().is_some()) {
                        // The typed representation shares constant provider
                        // fields on the wire too. Lua reconstructs the same
                        // seven stored fields and preserves exact row ACK/floors.
                        let mut headers=HashMap::new();let mut shared=Vec::new();let mut geometry=Vec::new();
                        let mut native=Vec::with_capacity(wave.len());
                        for (_, (row,publish)) in &wave {
                            let (header,generation,slot,bytes)=row.typed_directory_fields().unwrap();
                            let operation=if *publish {"publish"} else if revoke {"discard"} else {"withdraw"};
                            let index=match headers.entry(header) {
                                std::collections::hash_map::Entry::Occupied(entry)=>{
                                    let index=*entry.get();
                                    if geometry[index-1]!=Some((generation,bytes,operation)) {geometry[index-1]=None;}
                                    index
                                },
                                std::collections::hash_map::Entry::Vacant(entry)=>{
                                    let index=shared.len()+1;shared.push(header);geometry.push(Some((generation,bytes,operation)));
                                    entry.insert(index);index
                                }};
                            native.push((index,generation,slot,bytes,operation));
                        }
                        let short_ids: Vec<Option<String>> = shared
                            .iter()
                            .map(|h| PublishedReplica::short_id_for_canonical(&h.id))
                            .collect();
                        let use_catalog = short_ids.iter().any(Option::is_some);
                        cmd.arg(pool::directory_script().get_hash())
                            .arg(wave.len() * 2 + usize::from(use_catalog));
                        if use_catalog {
                            cmd.arg(&catalog_key);
                            self.remember_catalog_entries(
                                &prefix,
                                shared.iter().zip(&short_ids).filter_map(|(h, s)| {
                                    s.as_ref().map(|sid| (sid.clone(), h.id.clone()))
                                }),
                            );
                        }
                        for ((page,_),_) in &wave {cmd.arg(Self::page_key_pair(&prefix,page)?.as_slice());}
                        // Factor geometry when invariant per original header and
                        // multiple rows share a header (avoiding double-encoding
                        // both v1 and v2 on the common multi-row batch path).
                        // Avoid the legacy three-argument frame's marker ambiguity.
                        let (compact, encoded) = if 2+shared.len()!=wave.len() && geometry.iter().all(Option::is_some) {
                            let compact_encoded=shared.iter().zip(&geometry).zip(&short_ids).map(|((header,geometry),short_id)| {
                                let (generation,bytes,operation)=geometry.unwrap();
                                match short_id {
                                    Some(sid) if use_catalog => header.encode_geometry_catalog(generation,bytes,operation,sid),
                                    _ => header.encode_geometry(generation,bytes,operation)}
                            }).collect::<Result<Vec<_>>>()?;
                            if native.len()>shared.len() {
                                (true, compact_encoded)
                            } else {
                                let v1_encoded=shared.iter().zip(&short_ids).map(|(h,short_id)| {
                                    match short_id {
                                        Some(sid) if use_catalog => h.encode_catalog(sid),
                                        _ => h.encode()}
                                }).collect::<Result<Vec<_>>>()?;
                                let bulk=|length:usize|5+length+if length==0 {1} else {length.ilog10() as usize+1};
                                let decimal=|value:u64|if value==0 {1} else {value.ilog10() as usize+1};
                                let repeated=native.iter().map(|(_,g,_,b,op)|bulk(decimal(*g))+bulk(decimal(*b))+bulk(op.len())).sum::<usize>();
                                let before=v1_encoded.iter().map(|h|bulk(h.len())).sum::<usize>();
                                let after=compact_encoded.iter().map(|h|bulk(h.len())).sum::<usize>();
                                if after<before+repeated.saturating_sub(2) {(true,compact_encoded)} else {(false,v1_encoded)}
                            }
                        } else {
                            (false, shared.iter().zip(&short_ids).map(|(h,short_id)| {
                                match short_id {
                                    Some(sid) if use_catalog => h.encode_catalog(sid),
                                    _ => h.encode()}
                            }).collect::<Result<Vec<_>>>()?)
                        };
                        let tag = match (compact, use_catalog) {
                            (true, true) => "native-v2c",
                            (false, true) => "native-v1c",
                            (true, false) => "native-v2",
                            (false, false) => "native-v1"};
                        cmd.arg(tag).arg(encoded.len());for header in encoded {cmd.arg(header);}
                        for (index,generation,slot,bytes,operation) in native {
                            cmd.arg(index);
                            if compact {cmd.arg(slot);} else {cmd.arg(generation).arg(slot).arg(bytes).arg(operation);}
                        }
                    } else {
                        cmd.arg(pool::directory_script().get_hash()).arg(wave.len()*2);
                        for ((page,_),_) in &wave {cmd.arg(Self::page_key_pair(&prefix,page)?.as_slice());}
                        for (_, (row,publish)) in &wave {
                            cmd.arg(row.id()).arg(serde_json::to_string(row)?).arg(if *publish {"publish"} else if revoke {"discard"} else {"withdraw"});
                        }
                    }
                    // Preserve the existing packed-byte admission bound even
                    // for unusually large valid descriptors. Splits preserve
                    // original row/ACK order; no mutation occurs during packing.
                    if wave_indices.len()>1 && pool::command_bytes(&cmd)>MAX_PIPELINE_BYTES {
                        let (left,right)=wave_indices.split_at(wave_indices.len()/2);single_waves.push(right);single_waves.push(left);continue;
                    }
                    let ack_groups = wave_indices.iter().map(|&i| vec![resource_offset + i]).collect();
                    command_ack_groups.push(ack_groups);
                    command_new_groups.push(Vec::new());
                    command_group_acks.push(vec![None; wave_indices.len()]);
                    commands.push(cmd);
                }
                resource_offset += resource.len();
            }
            let encoded=std::time::Instant::now();
            // Resource fan-out can produce more commands than one connection
            // admission accepts. Preserve order and ownership across bounded
            // admissions, without cloning commands or replaying accepted IO.
            let cmd_count = commands.len();
            let mut commands=commands.into_iter();let mut batches=Vec::new();
            loop {
                let wave=commands.by_ref().take(256).collect::<Vec<_>>();
                if wave.is_empty() {break;}
                batches.extend(self.run_commands(wave).await?);
            }
            if batches.len()!=command_ack_groups.len() {return Err(DataFlowError::Metadata("directory batch acknowledgement count".into()));}
            let mut ack_pairs: Vec<(Vec<usize>, Option<(String, u64, Arc<GroupCatalogSpec>, u64, u64, bool)>, redis::Value)> = Vec::new();
            for (((batch, ack_groups), new_groups), group_acks) in batches
                .into_iter()
                .zip(command_ack_groups)
                .zip(command_new_groups)
                .zip(command_group_acks)
            {
                // Keep nested ServerError values as row receipts. Generic Redis
                // conversion/extract_error recursively promote a row error
                // before we can acknowledge successful preceding rows.
                let batch=match batch {
                    redis::Value::Array(batch)=>batch,
                    other=>{
                        other.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                        return Err(DataFlowError::Metadata("directory acknowledgement is not an array".into()));
                    }};
                if batch.len()!=ack_groups.len() {return Err(DataFlowError::Metadata("directory row acknowledgement count".into()));}
                // Only mark `:rgroups` entries registered after this command's
                // header phase completed without error (returned row array).
                // If `:rgroups` HSET hit OOM and rolled back, leaving the local
                // cache unmarked ensures retry resends `spec` cleanly.
                if !new_groups.is_empty() {
                    for (prefix, gid) in new_groups {
                        self.mark_groups_registered(&prefix, std::iter::once(gid));
                    }
                }
                for ((indices, group_ack), reply) in ack_groups.into_iter().zip(group_acks).zip(batch) {
                    ack_pairs.push((indices, group_ack, reply));
                }
            }
            let io_ms=encoded.elapsed().as_secs_f64()*1000.0;
            let mut state=self.directory.write();
            // Keep snapshot keys/descriptors alive until after releasing the
            // lock; pruning must not run their final destructors inside it.
            let mut mutated_epoch=false;
            for (indices, group_ack, reply) in ack_pairs {
                reply.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                if let Some((prefix, page_id, spec, generation, slot, publish)) = group_ack {
                    if publish {
                        if state.upsert_group_replica_if_cached(&prefix, page_id, spec, generation, slot) {
                            mutated_epoch = true;
                        }
                    } else {
                        state.remove_group_replica(&prefix, page_id, &spec.gid, generation, slot);
                        mutated_epoch = true;
                    }
                }
                for idx in indices {
                    let (key, (row, publish)) = &dirty[idx];
                    if revoke || !*publish {mutated_epoch=true;}
                    state.acknowledge(key,row,*publish,revoke);
                }
            }
            if mutated_epoch {
                self.directory_withdraw_epoch.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
            }
            drop(state);
            if trace {eprintln!("[ttft.v2.directory.flush] rows={rows} cmds={cmd_count} lane_ms={lane_ms:.3} encode_ms={:.3} io_ms={io_ms:.3} total_ms={:.3}",
                (encoded-started).as_secs_f64()*1000.0-lane_ms,started.elapsed().as_secs_f64()*1000.0);}
        }
        Ok(())
    }
    /// Drain one bounded announcement wave. The owner can immediately schedule
    /// another wave without delaying unrelated periodic maintenance.
    pub async fn sync_directory_updates(&self)->Result<bool> {
        if self.is_local() {return Ok(false);}
        self.flush_pending_directory().await?;
        Ok(!self.directory.read().dirty.is_empty())
    }
    pub async fn sync_directory(&self)->Result<()> {
        self.sync_directory_updates().await?;
        self.refresh_directory().await
    }
    pub(crate) async fn refresh_directory(&self)->Result<()> {
        if self.is_local() {return Ok(());}
        use std::ops::Bound::{Excluded,Unbounded};
        // Refresh up to 256 hot logical aligned-group pages per tick (covering
        // up to 256 * L component pages in a single batched Redis EVALSHA).
        let group_batch = {
            let mut state = self.directory.write();
            state.next_group_refresh_batch(256)
        };
        if !group_batch.is_empty() {
            self.refresh_group_directory_batch(&group_batch).await?;
        }
        let pages={let mut state=self.directory.write();
            let mut pages=state.refresh.range((state.cursor.as_ref().map_or(Unbounded,Excluded),Unbounded)).take(256)
                .cloned().collect::<Vec<_>>();
            if pages.is_empty() {pages=state.refresh.iter().take(256).cloned().collect();}
            state.cursor=pages.last().cloned();pages};
        if !pages.is_empty() {self.read_directory(&pages).await?;}
        Ok(())
    }
    async fn refresh_group_directory_batch(&self, batch: &[(Arc<str>, u64)]) -> Result<()> {
        let epoch_before = self.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire);
        let mut by_prefix: HashMap<Arc<str>, Vec<u64>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        for (prefix, page_id) in batch {
            by_prefix.entry(prefix.clone()).or_default().push(*page_id);
        }
        let mut gcmds: Vec<redis::Cmd> = Vec::new();
        let mut gmeta: Vec<(Arc<str>, bool, Vec<(u64, Vec<usize>)>)> = Vec::new();
        for (prefix, mut page_ids) in by_prefix {
            page_ids.sort_unstable();
            page_ids.dedup();
            let read_buckets = self.effective_read_bucket_count(&prefix).await?;
            let replicas_key = Self::replica_catalog_key(&prefix);
            let entries: Vec<(u64, Vec<usize>)> = page_ids.into_iter().map(|pid| (pid, Vec::new())).collect();
            for chunk in entries.chunks(512) {
                gcmds.push(Self::build_group_directory_query_cmd(
                    &prefix,
                    &replicas_key,
                    read_buckets,
                    chunk,
                ));
                gmeta.push((prefix.clone(), read_buckets > 0, chunk.to_vec()));
            }
        }
        if gcmds.is_empty() {
            return Ok(());
        }
        let greplies = self.run_commands(gcmds).await?;
        if greplies.len() != gmeta.len() {
            return Err(DataFlowError::Metadata("group refresh batch coverage".into()));
        }
        let mut updates: Vec<(Arc<str>, u64, Option<CachedGroupSlots>)> = Vec::with_capacity(batch.len());
        for ((prefix, is_bucketed, chunk), value) in gmeta.into_iter().zip(greplies) {
            let (_, _, decoded) = self
                .decode_group_directory_slots(&prefix, is_bucketed, &chunk, value)
                .await?;
            for ((pid, _), slots) in chunk.into_iter().zip(decoded) {
                updates.push((prefix.clone(), pid, slots));
            }
        }
        if self.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire) == epoch_before {
            let mut state = self.directory.write();
            let limit = state.config.as_ref().map_or(65536, |c| c.max_cached_pages);
            for (prefix, pid, slots) in updates {
                match slots {
                    Some(slots) => state.cache_group_page(&prefix, pid, slots, limit),
                    None => state.remove_group_page(&prefix, pid),
                }
            }
        }
        Ok(())
    }
    /// Run Redis directory reads concurrently without holding `directory_sync`.
    /// Guard advisory-cache installation with `directory_withdraw_epoch` so an
    /// in-flight read that overlapped a withdrawal ACK cannot resurrect the
    /// withdrawn descriptor in the advisory cache.
    pub(super) async fn read_directory(&self,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        if self.is_local() {return self.query_directory_uncached(pages).await;}
        let mut output=Vec::with_capacity(pages.len());
        // Discovery is advisory, not an atomic snapshot across all requested
        // pages. Bound each wave so reads stay responsive alongside writeback.
        for wave in pages.chunks(DIRECTORY_SYNC_ROWS) {
            let epoch_before=self.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire);
            let mut decoded_groups: Vec<(String, u64, CachedGroupSlots)> = Vec::new();
            let mut group_covered: Vec<bool> = vec![false; wave.len()];
            let mut rows=self.query_directory_uncached_impl(wave, Some(&mut decoded_groups), Some(&mut group_covered)).await?;
            let mut state=self.directory.write();
            // Return the same pending overlay as the cache, even on forced
            // reads. The bounded cache may be smaller than this query wave.
            for (page,candidates) in wave.iter().zip(&mut rows) {
                for (id,row,publish) in state.pending_page(page) {
                    candidates.retain(|candidate|candidate.id.as_ref()!=id || (!publish && !row.matches_published(candidate)));
                    if publish {candidates.push(row.materialize());}
                }
            }
            if self.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire)==epoch_before {
                let limit = state.config.as_ref().map_or(65536, |c| c.max_cached_pages);
                for (prefix, page_id, slots) in decoded_groups {
                    state.cache_group_page(&prefix, page_id, slots, limit);
                }
                let mut prefix_cache: HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                for ((page, page_rows), &covered_by_group) in wave.iter().zip(&rows).zip(&group_covered) {
                    if !covered_by_group && !page_rows.is_empty() {
                        if let Ok(prefix) = self.cached_prefix(page, &mut prefix_cache) {
                            state.remove_group_page(&prefix, page.page_id);
                        }
                    }
                }
                Self::cache_directory_locked(&mut state,wave,&rows,&group_covered);
            }
            output.extend(rows);
        }
        Ok(output)
    }
    fn cache_directory_locked(state:&mut Directory,pages:&[PageIdentity],rows:&[Vec<PublishedReplica>],group_covered:&[bool]) {
        let limit=state.config.as_ref().map_or(65536,|c|c.max_cached_pages);
        for ((page,rows),&covered_by_group) in pages.iter().zip(rows).zip(group_covered) {
            // Logical pages already cached compactly in `group_records` do not
            // need per-component `PageIdentity` copies in `records`/`refresh`.
            if covered_by_group {
                continue;
            }
            // Avoid polluting `cached`/`refresh` with empty cold misses so dead
            // or non-existent pages never waste background Redis polling.
            if rows.is_empty() {
                state.refresh.remove(page);
                if let Some(records) = state.records.get_mut(page) {
                    records.retain(|row| row.pending.is_some());
                    records.remote_loaded = false;
                    if records.is_empty() {
                        state.cached.swap_remove(page);
                        state.records.remove(page);
                    }
                } else {
                    state.cached.swap_remove(page);
                }
                continue;
            }
            let key=state.records.get_key_value(page).map(|(key,_)|key.clone()).unwrap_or_else(||Arc::new(page.clone()));
            state.cache(&key,limit);
            let records=state.records.entry(key).or_default();
            records.retain(|row|row.pending.is_some());
            records.remote_loaded=true;
            // Pending mutations remain in the single original record and win
            // over delayed Redis refreshes, including withdrawal tombstones.
            for row in rows {
                if records.get(&row.id).is_none() {
                    records.insert(DirectoryRow {
                        descriptor: DirectoryDescriptor::wire(row.clone()),
                        pending: None,
                        ever_in_redis: true,
                        dirty_seq: 0,
                    });
                }
            }
            state.refresh.insert(page.clone());
        }
    }

    fn build_group_directory_query_cmd(
        prefix: &str,
        replicas_key: &str,
        read_buckets: usize,
        chunk: &[(u64, Vec<usize>)],
    ) -> redis::Cmd {
        let mut cmd = redis::cmd("EVALSHA");
        if read_buckets > 0 {
            let mut unique_buckets = Vec::with_capacity(chunk.len());
            let mut bucket_map: HashMap<usize, usize, ahash::RandomState> =
                HashMap::with_capacity_and_hasher(chunk.len(), ahash::RandomState::new());
            let mut kidxs = Vec::with_capacity(chunk.len());
            for (pid, _) in chunk {
                let bidx = (*pid as usize) & (read_buckets - 1);
                let kidx = match bucket_map.entry(bidx) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let k = unique_buckets.len() + 1;
                        unique_buckets.push(format!("{prefix}:gb:{bidx:x}"));
                        e.insert(k);
                        k
                    }
                };
                kidxs.push(kidx);
            }
            cmd.arg(pool::group_directory_query_script().get_hash())
                .arg(unique_buckets.len() + 1)
                .arg(replicas_key);
            for bk in &unique_buckets {
                cmd.arg(bk);
            }
            cmd.arg("gbucket-q1");
            for ((pid, _), kidx) in chunk.iter().zip(kidxs) {
                cmd.arg(kidx).arg(pid.to_be_bytes().as_slice());
            }
        } else {
            cmd.arg(pool::group_directory_query_script().get_hash())
                .arg(chunk.len() + 1)
                .arg(replicas_key);
            for (pid, _) in chunk {
                cmd.arg(Self::group_page_key(prefix, *pid));
            }
            cmd.arg("gquery-v2");
        }
        cmd
    }

    async fn decode_group_directory_slots(
        &self,
        prefix: &str,
        is_bucketed: bool,
        chunk: &[(u64, Vec<usize>)],
        value: redis::Value,
    ) -> Result<(i64, bool, Vec<Option<CachedGroupSlots>>)> {
        let raw_array = match value
            .extract_error()
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?
        {
            redis::Value::Array(items) if items.len() == chunk.len() + 1 => items,
            _ => return Err(DataFlowError::Metadata("group query row coverage".into())),
        };
        let mut raw_iter = raw_array.into_iter();
        let legacy_exists: i64 = redis::from_owned_redis_value(raw_iter.next().unwrap())
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?;

        if is_bucketed {
            let mut decoded_batch: Vec<Vec<(u64, u64, u64)>> = Vec::with_capacity(chunk.len());
            let mut needed_gidxs: Vec<u64> = Vec::new();
            let mut gidx_map = self.cached_group_index_for_prefix(prefix);
            let mut chunk_any_hit = false;
            for item in raw_iter {
                let raw_bytes: Vec<u8> = redis::from_owned_redis_value(item)
                    .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
                if raw_bytes.is_empty() {
                    decoded_batch.push(Vec::new());
                    continue;
                }
                chunk_any_hit = true;
                let entries = decode_packed_group_replicas(&raw_bytes)?;
                for &(gidx, _, _) in &entries {
                    if !gidx_map.as_ref().is_some_and(|m| m.contains_key(&gidx))
                        && !needed_gidxs.contains(&gidx)
                    {
                        needed_gidxs.push(gidx);
                    }
                }
                decoded_batch.push(entries);
            }
            if !needed_gidxs.is_empty() {
                gidx_map = Some(self.resolve_group_indices(prefix, &needed_gidxs).await?);
            }
            let mut needed_gids: Vec<String> = Vec::new();
            let mut gcat = self.cached_group_catalog_for_prefix(prefix);
            if let Some(imap) = gidx_map.as_deref() {
                for entries in &decoded_batch {
                    for &(gidx, _, _) in entries {
                        if let Some(gid) = imap.get(&gidx) {
                            if !gcat.as_ref().is_some_and(|m| m.contains_key(gid))
                                && !needed_gids.contains(gid)
                            {
                                needed_gids.push(gid.clone());
                            }
                        }
                    }
                }
            }
            if !needed_gids.is_empty() {
                gcat = Some(self.resolve_group_catalog_ids(prefix, &needed_gids).await?);
            }
            let resource_group_only = legacy_exists == 0 && (chunk_any_hit || gcat.is_some());
            let mut out = Vec::with_capacity(chunk.len());
            for entries in decoded_batch {
                if entries.is_empty() {
                    out.push(None);
                    continue;
                }
                let mut resolved = Vec::with_capacity(entries.len());
                if let (Some(imap), Some(gcat)) = (gidx_map.as_deref(), gcat.as_deref()) {
                    for (gidx, gen, slot) in entries {
                        if let Some(gid) = imap.get(&gidx) {
                            if let Some(spec) = gcat.get(gid) {
                                resolved.push(CachedGroupEntry {
                                    spec: spec.clone(),
                                    generation: gen,
                                    slot,
                                });
                            }
                        }
                    }
                }
                out.push(CachedGroupSlots::from_vec(resolved));
            }
            return Ok((legacy_exists, resource_group_only, out));
        }

        let mut batch: Vec<Vec<String>> = Vec::with_capacity(chunk.len());
        for item in raw_iter {
            batch.push(
                redis::from_owned_redis_value(item)
                    .map_err(|e| DataFlowError::Metadata(e.to_string()))?,
            );
        }
        let mut needed_gids: Vec<String> = Vec::new();
        let mut gcat = self.cached_group_catalog_for_prefix(prefix);
        let mut chunk_any_gpage_hit = false;
        for found in &batch {
            if !found.is_empty() {
                chunk_any_gpage_hit = true;
            }
            for pair in found.chunks_exact(2) {
                if is_group_replica_id(&pair[0])
                    && !gcat.as_ref().is_some_and(|m| m.contains_key(&pair[0]))
                    && !needed_gids.contains(&pair[0])
                {
                    needed_gids.push(pair[0].clone());
                }
            }
        }
        if !needed_gids.is_empty() {
            gcat = Some(self.resolve_group_catalog_ids(prefix, &needed_gids).await?);
        }
        let resource_group_only = legacy_exists == 0 && (chunk_any_gpage_hit || gcat.is_some());
        let mut out = Vec::with_capacity(chunk.len());
        for found in batch {
            if found.is_empty() {
                out.push(None);
                continue;
            }
            let mut resolved = Vec::with_capacity(found.len() / 2);
            if let Some(gcat) = gcat.as_deref() {
                for pair in found.chunks_exact(2) {
                    if let Some(spec) = gcat.get(&pair[0]) {
                        if let Some((gen_str, slot_str)) = parse_group_gen_slot(&pair[1]) {
                            if let (Ok(gen), Ok(slot)) = (gen_str.parse::<u64>(), slot_str.parse::<u64>()) {
                                resolved.push(CachedGroupEntry {
                                    spec: spec.clone(),
                                    generation: gen,
                                    slot,
                                });
                            }
                        }
                    }
                }
            }
            out.push(CachedGroupSlots::from_vec(resolved));
        }
        Ok((legacy_exists, resource_group_only, out))
    }

    #[allow(clippy::too_many_arguments)]
    async fn decode_group_directory_reply(
        &self,
        prefix: &str,
        is_bucketed: bool,
        chunk: &[(u64, Vec<usize>)],
        value: redis::Value,
        pages: &[PageIdentity],
        expand_any_fallback: bool,
        hits_out: &mut [Vec<PublishedReplica>],
        had_group_out: &mut [bool],
        skip_legacy_out: &mut [bool],
        mut decoded_groups_out: Option<&mut Vec<(String, u64, CachedGroupSlots)>>,
    ) -> Result<()> {
        let (legacy_exists, resource_group_only, decoded) = self
            .decode_group_directory_slots(prefix, is_bucketed, chunk, value)
            .await?;

        let expand = |spec: &GroupCatalogSpec, comp: &str, gen_str: &str, slot_str: &str| {
            if expand_any_fallback {
                spec.expand_component_or_any(comp, gen_str, slot_str)
            } else if comp == "*" {
                spec.expand_any(gen_str, slot_str)
            } else {
                spec.expand_component(comp, gen_str, slot_str)
            }
        };

        for ((pid, idxs), slots) in chunk.iter().zip(decoded) {
            let Some(slots) = slots else {
                if resource_group_only || (is_bucketed && expand_any_fallback && legacy_exists == 0) {
                    for &widx in idxs {
                        skip_legacy_out[widx] = true;
                    }
                }
                continue;
            };
            for &widx in idxs {
                let comp = pages[widx].component.as_ref();
                for entry in slots.iter() {
                    let gen_str = entry.generation.to_string();
                    let slot_str = entry.slot.to_string();
                    if let Some(replica) = expand(&entry.spec, comp, &gen_str, &slot_str) {
                        if !hits_out[widx].iter().any(|r| r.id == replica.id) {
                            hits_out[widx].push(replica);
                        }
                        had_group_out[widx] = true;
                    }
                }
                if resource_group_only {
                    skip_legacy_out[widx] = true;
                }
            }
            if resource_group_only {
                if let Some(out) = decoded_groups_out.as_deref_mut() {
                    out.push((prefix.to_owned(), *pid, slots));
                }
            }
        }
        Ok(())
    }

    fn logical_hot_cache_ttl() -> std::time::Duration {
        static TTL: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
        *TTL.get_or_init(|| match std::env::var("OMNI_FLOW_LOGICAL_HOT_CACHE_TTL_MS") {
            Ok(raw) => match raw.trim().parse::<u64>() {
                Ok(ms) => std::time::Duration::from_millis(
                    ms.min(crate::global_param::limits::MAX_LOGICAL_HOT_CACHE_TTL_MS),
                ),
                Err(_) => crate::global_param::limits::LOGICAL_HOT_CACHE_TTL,
            },
            Err(_) => crate::global_param::limits::LOGICAL_HOT_CACHE_TTL,
        })
    }

    /// Logical-page global hot lookup for cache-aware length routing: queries
    /// `:gb:`/`:gpage:` (falling back to `:page:` when legacy-only) and expands
    /// any member of each aligned group (`expand_component_or_any`) so Entry
    /// routing accurately computes per-endpoint matched length without needing
    /// model-specific layer names.
    pub(super) async fn query_logical_hot_pages(&self, pages: &[PageIdentity]) -> Result<Vec<Vec<PublishedReplica>>> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        if self.is_local() || !Self::group_directory_enabled() {
            return self.read_directory(pages).await;
        }
        let epoch_before = self.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire);
        let mut output: Vec<Vec<PublishedReplica>> = vec![Vec::new(); pages.len()];
        let mut had_group: Vec<bool> = vec![false; pages.len()];
        let mut skip_legacy: Vec<bool> = vec![false; pages.len()];
        let mut by_resource: HashMap<(Arc<str>, Arc<str>, Arc<str>), Vec<usize>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let hot_ttl = Self::logical_hot_cache_ttl();
        if !hot_ttl.is_zero() {
            let now = std::time::Instant::now();
            let mut prefix_cache: HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::new());
            let state = self.directory.read();
            for (idx, page) in pages.iter().enumerate() {
                let prefix = self.cached_prefix(page, &mut prefix_cache)?;
                if let Some(cached_rows) = state.expand_fresh_group_entries_hot(&prefix, page, now, hot_ttl) {
                    output[idx] = cached_rows;
                    had_group[idx] = true;
                    skip_legacy[idx] = true;
                } else {
                    by_resource
                        .entry((page.parameter.clone(), page.revision.clone(), page.schema.clone()))
                        .or_default()
                        .push(idx);
                }
            }
        } else {
            for (idx, page) in pages.iter().enumerate() {
                by_resource
                    .entry((page.parameter.clone(), page.revision.clone(), page.schema.clone()))
                    .or_default()
                    .push(idx);
            }
        }
        if by_resource.is_empty() {
            return Ok(output);
        }
        let mut gcmds: Vec<redis::Cmd> = Vec::new();
        let mut gmeta: Vec<(String, bool, Vec<(u64, Vec<usize>)>)> = Vec::new();
        for (_, indices) in by_resource {
            let prefix = self.prefix(&pages[indices[0]])?;
            let read_buckets = self.effective_read_bucket_count(&prefix).await?;
            let replicas_key = Self::replica_catalog_key(&prefix);
            let mut by_pid: indexmap::IndexMap<u64, Vec<usize>, ahash::RandomState> =
                indexmap::IndexMap::with_hasher(ahash::RandomState::new());
            for idx in indices {
                by_pid.entry(pages[idx].page_id).or_default().push(idx);
            }
            let entries: Vec<(u64, Vec<usize>)> = by_pid.into_iter().collect();
            for chunk in entries.chunks(512) {
                gcmds.push(Self::build_group_directory_query_cmd(
                    &prefix,
                    &replicas_key,
                    read_buckets,
                    chunk,
                ));
                gmeta.push((prefix.clone(), read_buckets > 0, chunk.to_vec()));
            }
        }
        let greplies = if gcmds.is_empty() {
            Vec::new()
        } else {
            self.run_commands(gcmds).await?
        };
        if greplies.len() != gmeta.len() {
            return Err(DataFlowError::Metadata("logical hot query batch coverage".into()));
        }
        let mut decoded_groups: Vec<(String, u64, CachedGroupSlots)> = Vec::new();
        let mut empty_queried: Vec<(String, u64)> = Vec::new();
        for ((prefix, is_bucketed, chunk), value) in gmeta.into_iter().zip(greplies) {
            self.decode_group_directory_reply(
                &prefix,
                is_bucketed,
                &chunk,
                value,
                pages,
                true,
                &mut output,
                &mut had_group,
                &mut skip_legacy,
                Some(&mut decoded_groups),
            )
            .await?;
            for (page_id, indices) in &chunk {
                if indices.iter().all(|&i| !had_group[i]) {
                    empty_queried.push((prefix.clone(), *page_id));
                }
            }
        }
        if !hot_ttl.is_zero()
            && (!decoded_groups.is_empty() || !empty_queried.is_empty())
            && self.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire) == epoch_before
        {
            let mut state = self.directory.write();
            let limit = state.config.as_ref().map_or(65536, |c| c.max_cached_pages);
            for (prefix, page_id, slots) in decoded_groups {
                state.cache_group_page(&prefix, page_id, slots, limit);
            }
            for (prefix, page_id) in empty_queried {
                state.remove_group_page(&prefix, page_id);
            }
        }
        let legacy_fallback_indices: Vec<usize> = (0..pages.len())
            .filter(|&i| !skip_legacy[i] && pages[i].component.as_ref() != "*")
            .collect();
        if !legacy_fallback_indices.is_empty() {
            let fallback_pages: Vec<PageIdentity> = legacy_fallback_indices
                .iter()
                .map(|&i| pages[i].clone())
                .collect();
            let fallback_rows = self.query_directory_per_page(&fallback_pages).await?;
            for (idx, rows) in legacy_fallback_indices.into_iter().zip(fallback_rows) {
                for row in rows {
                    if !output[idx].iter().any(|r| r.id == row.id) {
                        output[idx].push(row);
                    }
                }
            }
        }
        Ok(output)
    }

    pub(super) async fn query_directory_uncached(&self,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        self.query_directory_uncached_impl(pages, None, None).await
    }

    async fn query_directory_uncached_impl(
        &self,
        pages:&[PageIdentity],
        mut decoded_groups_out: Option<&mut Vec<(String, u64, CachedGroupSlots)>>,
        mut group_covered_out: Option<&mut [bool]>,
    )->Result<Vec<Vec<PublishedReplica>>> {
        if self.is_local() {return self.query_directory_per_page(pages).await;}
        let mut output=Vec::with_capacity(pages.len());
        let mut id_cache=HashMap::with_hasher(ahash::RandomState::new());
        let mut row_cache=HashMap::with_hasher(ahash::RandomState::new());
        let use_groups = Self::group_directory_enabled();
        // Pipeline multiple 256-row resource EVALSHA commands in one Redis
        // round-trip wave while keeping each Lua script <= DIRECTORY_COMMAND_ROWS.
        let mut wave_offset = 0usize;
        for wave in pages.chunks(DIRECTORY_SYNC_ROWS) {
            let mut rows:Vec<Option<Vec<PublishedReplica>>>=(0..wave.len()).map(|_|None).collect();
            // Fast aligned-group logical-page lookup: query `{prefix}:gpage:<page_id>`
            // once per unique `(resource, page_id)` instead of N times across N
            // components (27x-120x fewer Redis keys). Only pages not found in
            // aligned groups fall through to legacy per-component `:page:` queries.
            let mut legacy_indices: Vec<usize> = Vec::new();
            if use_groups {
                let mut gcmds: Vec<redis::Cmd> = Vec::new();
                let mut gmeta: Vec<(String, bool, Vec<(u64, Vec<usize>)>)> = Vec::new();
                let mut res_offset = 0usize;
                for resource in wave.chunk_by(|a, b| {
                    a.parameter == b.parameter && a.revision == b.revision && a.schema == b.schema
                }) {
                    let prefix = self.prefix(&resource[0])?;
                    let read_buckets = self.effective_read_bucket_count(&prefix).await?;
                    let mut by_page_id: indexmap::IndexMap<u64, Vec<usize>, ahash::RandomState> =
                        indexmap::IndexMap::with_hasher(ahash::RandomState::new());
                    let mut has_multi_component_page = false;
                    let mut has_wildcard_component = false;
                    for (i, page) in resource.iter().enumerate() {
                        if page.component.as_ref() == "*" {
                            has_wildcard_component = true;
                        }
                        let entry = by_page_id.entry(page.page_id).or_default();
                        if !entry.is_empty() && wave[entry[0]].component != page.component {
                            has_multi_component_page = true;
                        }
                        entry.push(res_offset + i);
                    }
                    // Skip the aligned-group probe on single-component queries
                    // for resources with no known group catalog entries so
                    // legacy single-component batch queries stay a single EVAL.
                    if !has_multi_component_page
                        && !has_wildcard_component
                        && read_buckets == 0
                        && self.cached_group_catalog_for_prefix(&prefix).is_none()
                    {
                        res_offset += resource.len();
                        continue;
                    }
                    let entries: Vec<(u64, Vec<usize>)> = by_page_id.into_iter().collect();
                    let replicas_key = Self::replica_catalog_key(&prefix);
                    for chunk in entries.chunks(512) {
                        gcmds.push(Self::build_group_directory_query_cmd(
                            &prefix,
                            &replicas_key,
                            read_buckets,
                            chunk,
                        ));
                        gmeta.push((prefix.clone(), read_buckets > 0, chunk.to_vec()));
                    }
                    res_offset += resource.len();
                }
                let greplies = if gcmds.is_empty() {
                    Vec::new()
                } else {
                    self.run_commands(gcmds).await?
                };
                if greplies.len() != gmeta.len() {
                    return Err(DataFlowError::Metadata("group query batch coverage".into()));
                }
                let mut group_hits: Vec<Vec<PublishedReplica>> = vec![Vec::new(); wave.len()];
                let mut page_had_group: Vec<bool> = vec![false; wave.len()];
                let mut skip_legacy: Vec<bool> = vec![false; wave.len()];
                for ((prefix, is_bucketed, chunk), value) in gmeta.into_iter().zip(greplies) {
                    self.decode_group_directory_reply(
                        &prefix,
                        is_bucketed,
                        &chunk,
                        value,
                        wave,
                        false,
                        &mut group_hits,
                        &mut page_had_group,
                        &mut skip_legacy,
                        decoded_groups_out.as_deref_mut(),
                    )
                    .await?;
                }
                for widx in 0..wave.len() {
                    if page_had_group[widx] {
                        let mut found = std::mem::take(&mut group_hits[widx]);
                        found.sort_by(|a, b| a.id.cmp(&b.id));
                        found.dedup_by(|a, b| a.id == b.id);
                        rows[widx] = Some(found);
                        if skip_legacy[widx] {
                            if let Some(cov) = group_covered_out.as_deref_mut() {
                                cov[wave_offset + widx] = true;
                            }
                        } else {
                            legacy_indices.push(widx);
                        }
                    } else if skip_legacy[widx] {
                        rows[widx] = Some(Vec::new());
                    } else {
                        legacy_indices.push(widx);
                    }
                }
            } else {
                legacy_indices.extend(0..wave.len());
            }
            if !legacy_indices.is_empty() {
                let legacy_pages: Vec<PageIdentity> = legacy_indices.iter().map(|&i| wave[i].clone()).collect();
                let mut commands=Vec::new();let mut ranges=Vec::new();let mut offset=0;
                let mut range_prefixes=Vec::new();
                // Every command retains one resource's Redis Cluster hash tag.
                // Input order and duplicate logical pages are preserved exactly.
                for resource in legacy_pages.chunk_by(|a,b|a.parameter==b.parameter && a.revision==b.revision && a.schema==b.schema) {
                    let prefix=self.prefix(&resource[0])?;
                    let catalog_key=Self::replica_catalog_key(&prefix);
                    let keys=resource.iter().map(|page|Self::page_key_pair(&prefix,page)).collect::<Result<Vec<_>>>()?;
                    let mut pending: Vec<std::ops::Range<usize>>=(0..resource.len())
                        .step_by(DIRECTORY_COMMAND_ROWS)
                        .map(|start| start..(start+DIRECTORY_COMMAND_ROWS).min(resource.len()))
                        .rev()
                        .collect();
                    while let Some(range)=pending.pop() {
                        let mut command=redis::cmd("EVALSHA");
                        command.arg(pool::directory_query_script().get_hash()).arg(range.len()*2 + 1).arg(&catalog_key);
                        for pair in &keys[range.clone()] {command.arg(pair.as_slice());}
                        command.arg("batch-v2");
                        if range.len()>1 && pool::command_bytes(&command)>MAX_PIPELINE_BYTES {
                            let middle=range.start+range.len()/2;pending.push(middle..range.end);pending.push(range.start..middle);continue;
                        }
                        ranges.push(offset+range.start..offset+range.end);
                        range_prefixes.push(prefix.clone());
                        commands.push(command);
                    }
                    offset+=resource.len();
                }
                let replies=self.run_commands(commands).await?;
                if replies.len()!=ranges.len() {return Err(DataFlowError::Metadata("directory query batch coverage".into()));}
                let mut fallback=Vec::new();let mut fallback_indices=Vec::new();
                for ((range,prefix),value) in ranges.into_iter().zip(range_prefixes).zip(replies) {
                    // A bulk read is limited to one legacy page's 4096 descriptor
                    // work bound. Dense pages reuse the original per-page pipeline;
                    // valid inputs never fail merely because they were batched.
                    if value==redis::Value::Nil {
                        for index in range {
                            let widx = legacy_indices[index];
                            fallback.push(wave[widx].clone());
                            fallback_indices.push(widx);
                        }
                        continue;
                    }
                    let batch:Vec<Vec<String>>=redis::from_owned_redis_value(value.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?)
                        .map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                    if batch.len()!=range.len() {return Err(DataFlowError::Metadata("directory query row coverage".into()));}
                    let mut needed_short_ids: Vec<String> = Vec::new();
                    let mut catalog_snapshot = self.cached_catalog_for_prefix(&prefix);
                    for found in &batch {
                        for pair in found.chunks_exact(2) {
                            if is_short_replica_id(&pair[0])
                                && !catalog_snapshot.as_ref().is_some_and(|m| m.contains_key(&pair[0]))
                                && !needed_short_ids.contains(&pair[0])
                            {
                                needed_short_ids.push(pair[0].clone());
                            }
                        }
                    }
                    if !needed_short_ids.is_empty() {
                        catalog_snapshot = Some(self.resolve_catalog_short_ids(&prefix, &needed_short_ids).await?);
                    }
                    for (index,found) in range.zip(batch) {
                        if found.len()>8192 {return Err(DataFlowError::Metadata("directory replica bound".into()));}
                        let mut found=PublishedReplica::decode_stored_pairs_with_catalog(found,catalog_snapshot.as_deref(),&mut id_cache,&mut row_cache)?;
                        found.retain(|r|r.state=="ready");found.sort_by(|a,b|a.id.cmp(&b.id));
                        let target_idx=legacy_indices[index];
                        if let Some(existing)=rows[target_idx].as_mut() {
                            for row in found {
                                if !existing.iter().any(|r|r.id==row.id) {
                                    existing.push(row);
                                }
                            }
                            existing.sort_by(|a,b|a.id.cmp(&b.id));
                        } else {
                            rows[target_idx]=Some(found);
                        }
                    }
                }
                if !fallback.is_empty() {
                    let found=self.query_directory_per_page(&fallback).await?;
                    if found.len()!=fallback_indices.len() {return Err(DataFlowError::Metadata("directory query fallback coverage".into()));}
                    for (index,found) in fallback_indices.into_iter().zip(found) {
                        if let Some(existing)=rows[index].as_mut() {
                            for row in found {
                                if !existing.iter().any(|r|r.id==row.id) {
                                    existing.push(row);
                                }
                            }
                            existing.sort_by(|a,b|a.id.cmp(&b.id));
                        } else {
                            rows[index]=Some(found);
                        }
                    }
                }
            }
            for found in rows {output.push(found.ok_or_else(||DataFlowError::Metadata("directory query missing row".into()))?);}
            wave_offset += wave.len();
        }
        Ok(output)
    }

    async fn query_directory_per_page(&self,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        if let Some(local)=self.local_state() {
            let mut prefixes = HashMap::with_hasher(ahash::RandomState::new());
            let mut lookups = Vec::with_capacity(pages.len());
            for page in pages {
                let prefix = self.cached_prefix(page, &mut prefixes)?;
                let key = Self::page_key_pair(&prefix, page)?[0].clone();
                lookups.push((prefix, page.page_id, page.component.clone(), key));
            }
            let state = local.lock();
            return Ok(lookups
                .iter()
                .map(|(prefix, page_id, comp, key)| state.ready_for_page(prefix, *page_id, comp.as_ref(), key))
                .collect());
        }
        let mut output=Vec::new();
        // Same per-page lookup and result validation, fewer round trips.
        // run_commands also enforces the packed byte budget for each wave.
        for wave in pages.chunks(256) {
            let mut prefixes = Vec::with_capacity(wave.len());
            let commands=wave.iter().map(|page| {
                let prefix = self.prefix(page)?;
                let catalog_key = Self::replica_catalog_key(&prefix);
                let keys=self.page_keys(page)?;
                let mut command=redis::cmd("EVALSHA");
                command.arg(pool::directory_query_legacy_script().get_hash()).arg(3).arg(&catalog_key).arg(&keys[2..]).arg("catalog-v2");
                prefixes.push(prefix);
                Ok(command)
            }).collect::<Result<Vec<_>>>()?;
            let mut id_cache=HashMap::with_hasher(ahash::RandomState::new());
            let mut row_cache=HashMap::with_hasher(ahash::RandomState::new());
            for (prefix, value) in prefixes.into_iter().zip(self.run_commands(commands).await?) {
                let rows:Vec<String>=redis::from_redis_value(&value.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?)
                    .map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                if rows.len()>8192 {return Err(DataFlowError::Metadata("directory replica bound".into()));}
                let mut needed_short_ids: Vec<String> = Vec::new();
                let mut catalog_snapshot = self.cached_catalog_for_prefix(&prefix);
                for pair in rows.chunks_exact(2) {
                    if is_short_replica_id(&pair[0])
                        && !catalog_snapshot.as_ref().is_some_and(|m| m.contains_key(&pair[0]))
                        && !needed_short_ids.contains(&pair[0])
                    {
                        needed_short_ids.push(pair[0].clone());
                    }
                }
                if !needed_short_ids.is_empty() {
                    catalog_snapshot = Some(self.resolve_catalog_short_ids(&prefix, &needed_short_ids).await?);
                }
                let mut rows=PublishedReplica::decode_stored_pairs_with_catalog(rows,catalog_snapshot.as_deref(),&mut id_cache,&mut row_cache)?;
                rows.retain(|r|r.state=="ready");rows.sort_by(|a,b|a.id.cmp(&b.id));output.push(rows);
            }
        }Ok(output)
    }
    pub(super) async fn query_directory(&self,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        if self.is_local() {return self.query_directory_uncached(pages).await;}
        let mut prefix_cache: HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let mut page_prefixes: Vec<String> = Vec::with_capacity(pages.len());
        for page in pages {
            page_prefixes.push(self.cached_prefix(page, &mut prefix_cache)?);
        }
        let (missing,needs_refresh_insert)={
            let state=self.directory.read();
            let mut missing=std::collections::BTreeSet::new();
            let mut needs_refresh_insert=false;
            let mut fast_hits: Option<Vec<Vec<PublishedReplica>>> = Some(Vec::with_capacity(pages.len()));
            for (page, prefix) in pages.iter().zip(&page_prefixes) {
                if let Some(rows) = state.expand_group_entries(prefix, page, false) {
                    if !rows.is_empty() {
                        if let Some(hits) = fast_hits.as_mut() {
                            hits.push(rows);
                        }
                        continue;
                    }
                }
                let cached=state.cached.contains(page);
                let tracked=state.refresh.contains(page);
                if !cached || !state.has_remote_loaded_visible(page) {
                    fast_hits = None;
                    missing.insert(page.clone());
                } else if !tracked {
                    fast_hits = None;
                    needs_refresh_insert=true;
                } else if let Some(hits) = fast_hits.as_mut() {
                    hits.push(state.visible(page));
                }
            }
            if missing.is_empty() && !needs_refresh_insert {
                return Ok(fast_hits.unwrap_or_else(|| {
                    pages.iter().zip(&page_prefixes).map(|(p, pfx)| state.visible_with_group(pfx, p)).collect()
                }));
            }
            (missing.into_iter().collect::<Vec<_>>(),needs_refresh_insert)
        };
        let fetched: HashMap<&PageIdentity, Vec<PublishedReplica>, ahash::RandomState> = if !missing.is_empty() {
            let rows = self.read_directory(&missing).await?;
            missing.iter().zip(rows).collect()
        } else {
            HashMap::default()
        };
        if needs_refresh_insert {
            let mut state=self.directory.write();
            for page in pages {if state.cached.contains(page) {state.refresh.insert(page.clone());}}
            Ok(pages.iter().zip(&page_prefixes).map(|(p, pfx)| fetched.get(p).cloned().unwrap_or_else(|| state.visible_with_group(pfx, p))).collect())
        } else {
            let state=self.directory.read();
            Ok(pages.iter().zip(&page_prefixes).map(|(p, pfx)| fetched.get(p).cloned().unwrap_or_else(|| state.visible_with_group(pfx, p))).collect())
        }
    }
    /// Evict cached remote directory rows for `pages` (preserving any locally
    /// pending unpublished mutations) so a subsequent `query_request_ready`
    /// fetches fresh authoritative descriptors from Redis after a stale remote
    /// source failure.
    pub fn invalidate_directory_pages(&self, pages: &[PageIdentity]) {
        if self.is_local() || pages.is_empty() {
            return;
        }
        let mut prefix_cache: HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let prefixes: Vec<Option<String>> = pages
            .iter()
            .map(|page| self.cached_prefix(page, &mut prefix_cache).ok())
            .collect();
        let mut state = self.directory.write();
        for (page, prefix) in pages.iter().zip(prefixes) {
            if let Some(prefix) = prefix {
                state.remove_group_page(&prefix, page.page_id);
            }
            state.cached.swap_remove(page);
            state.refresh.remove(page);
            if let Some(rows) = state.records.get_mut(page) {
                rows.retain(|row| row.pending.is_some());
                rows.remote_loaded = false;
                if rows.is_empty() {
                    state.records.remove(page);
                }
            }
        }
    }
    pub async fn query_request_ready(&self,scope:&Arc<crate::lifecycle::RequestScope>,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        self.query_request_ready_with_completeness(scope,pages,false).await
    }
    pub async fn query_request_ready_with_completeness(&self,scope:&Arc<crate::lifecycle::RequestScope>,pages:&[PageIdentity],require_complete:bool)->Result<Vec<Vec<PublishedReplica>>> {
        match self.request_session_name(scope) {
            Some(name)=>self.query_session_ready_with_completeness(&name,pages,require_complete).await,
            None=>{
                let mut rows = self.query_directory(pages).await?;
                if require_complete {
                    let missing:Vec<(usize,PageIdentity)>=pages.iter().zip(&rows).enumerate()
                        .filter(|(_,(_,r))|r.is_empty())
                        .map(|(i,(p,_))|(i,p.clone()))
                        .collect();
                    if !missing.is_empty() {
                        let identities:Vec<PageIdentity>=missing.iter().map(|(_,p)|p.clone()).collect();
                        let fresh = self.read_directory(&identities).await?;
                        for ((index,_),candidates) in missing.into_iter().zip(fresh) {
                            rows[index]=candidates;
                        }
                    }
                }
                Ok(rows)
            }
        }
    }
    pub fn optional_match_failure(&self,parameter:&str,error:&DataFlowError)->bool {
        !self.match_policy(parameter).require_complete && matches!(error,
            DataFlowError::Metadata(_)|DataFlowError::Transfer(_)|DataFlowError::NotFound(_)|DataFlowError::Stale(_)
            |DataFlowError::RemoteBusy(_)|DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_)|DataFlowError::Exhausted(_))
    }
    /// Known source candidates bypass directory propagation, never source
    /// ownership. The materializer still acquires the exact physical generation.
    /// Discovery uses current session routing to exclude retired source hosts.
    pub async fn resolve_ready_sources(&self,name:Option<&str>,pages:&[PageIdentity],mut sources:Vec<Vec<PublishedReplica>>)->Result<Vec<Vec<PublishedReplica>>> {
        if sources.len()!=pages.len() {return Err(DataFlowError::Invalid("candidate source coverage".into()));}
        if self.is_local() {return self.query_current_ready(name,pages).await;}
        // Remember explicit peer wire hints supplied by connected multi-node
        // producers (e.g. non-Node-0 PP/TP/split-DCP peers whose endpoint may
        // not be listed in single-host `session_routing`) so pending local
        // withdrawals still override them, while `routing.hosts` filtering does
        // not silently strip valid direct multi-node producer hints.
        let explicit_hints: Vec<std::collections::HashSet<(String, String, Arc<str>)>> = sources
            .iter()
            .map(|rows| {
                rows.iter()
                    .map(|r| (r.provider.clone(), r.epoch.clone(), r.id.clone()))
                    .collect()
            })
            .collect();
        // The local discovery view may already contain a tier move or a newer
        // replica than the metadata hint. Pending withdrawals must override
        // hints immediately, before their Redis propagation completes.
        {
            let mut prefix_cache: HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::new());
            let prefixes: Vec<Option<String>> = pages
                .iter()
                .map(|page| self.cached_prefix(page, &mut prefix_cache).ok())
                .collect();
            let state=self.directory.read();
            for ((page, prefix), hints) in pages.iter().zip(prefixes).zip(&mut sources) {
                let mut rows = match prefix.as_deref() {
                    Some(pfx) => state.visible_with_group(pfx, page),
                    None => state.visible(page),
                };
                for hint in std::mem::take(hints) {if !rows.contains(&hint) {rows.push(hint);}}
                for (id,row,publish) in state.pending_page(page) {
                    rows.retain(|candidate|candidate.id.as_ref()!=id || (!publish && !row.matches_published(candidate)));
                    if publish {rows.insert(0,row.materialize());}
                }
                *hints=rows;
            }
        }
        if let Some(name)=name {
            let routing=self.session_routing(name).await?;
            if routing.service.is_some() {
                for (rows, hints) in sources.iter_mut().zip(&explicit_hints) {
                    rows.retain(|r| {
                        routing.hosts.iter().any(|h| r.provider == h.endpoint && r.epoch == h.epoch.to_string())
                            || hints.contains(&(r.provider.clone(), r.epoch.clone(), r.id.clone()))
                    });
                }
            }
        }
        let missing=sources.iter().enumerate().filter_map(|(i,rows)|rows.is_empty().then_some(i)).collect::<Vec<_>>();
        if !missing.is_empty() {
            let identities=missing.iter().map(|i|pages[*i].clone()).collect::<Vec<_>>();
            for (index,rows) in missing.into_iter().zip(self.query_current_ready(name,&identities).await?) {sources[index]=rows;}
        }
        Ok(sources)
    }
    /// Announced content may be newer than cached discovery misses. Read current
    /// directory candidates when a known source cannot cover the requested pages.
    pub async fn query_current_ready(&self,name:Option<&str>,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        let routing=match name {Some(name)=>Some(self.session_routing(name).await?),None=>None};
        let restrict=routing.as_ref().is_some_and(|r|r.service.is_some());
        let hosts=routing.map(|r|r.hosts).unwrap_or_default();
        let mut rows=self.read_directory(pages).await?;
        if restrict {for candidates in &mut rows {candidates.retain(|r|hosts.iter().any(|host|r.provider==host.endpoint && r.epoch==host.epoch.to_string()));}}
        Ok(rows)
    }
    /// Session/host routing is always fresh; only physical block discovery is cached.
    pub async fn query_session_ready(&self,name:&str,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        self.query_session_ready_with_completeness(name,pages,false).await
    }
    pub async fn query_session_ready_with_completeness(&self,name:&str,pages:&[PageIdentity],require_complete:bool)->Result<Vec<Vec<PublishedReplica>>> {
        use std::future::Future;
        let (routing,mut rows)={
            let mut routing_fut=std::pin::pin!(self.session_routing(name));
            let mut rows_fut=std::pin::pin!(self.query_directory(pages));
            let mut routing_out:Option<Result<SessionRouting>>=None;
            let mut rows_out:Option<Result<Vec<Vec<PublishedReplica>>>>=None;
            std::future::poll_fn(|cx| {
                if routing_out.is_none() {
                    if let std::task::Poll::Ready(res)=routing_fut.as_mut().poll(cx) {
                        routing_out=Some(res);
                    }
                }
                if rows_out.is_none() {
                    if let std::task::Poll::Ready(res)=rows_fut.as_mut().poll(cx) {
                        rows_out=Some(res);
                    }
                }
                if routing_out.is_some() && rows_out.is_some() {
                    std::task::Poll::Ready(())
                } else {
                    std::task::Poll::Pending
                }
            }).await;
            (routing_out.unwrap()?,rows_out.unwrap()?)
        };
        let restrict=routing.service.is_some();
        let hosts=routing.hosts;
        let trace=std::env::var("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").is_ok_and(|v|v=="1");
        let discovered=if trace {rows.iter().map(Vec::len).sum::<usize>()} else {0};
        if restrict {for candidates in &mut rows {candidates.retain(|r|hosts.iter().any(|host|r.provider==host.endpoint && r.epoch==host.epoch.to_string()));}}
        if trace {eprintln!("[ttft.v2.match.routing] pages={} discovered={} selected={} restrict={} hosts={}",
            pages.len(),discovered,rows.iter().map(Vec::len).sum::<usize>(),restrict,hosts.len());}
        let missing=pages.iter().zip(&rows).enumerate().filter(|(_, (p,r))|r.is_empty() && (require_complete || self.match_policy(&p.parameter).require_complete))
            .map(|(i,(p,_))|(i,p.clone())).collect::<Vec<_>>();
        if !missing.is_empty() {
            let identities=missing.iter().map(|(_,p)|p.clone()).collect::<Vec<_>>();
            let fresh=self.read_directory(&identities).await?;
            for ((index,_),mut candidates) in missing.into_iter().zip(fresh) {
                if restrict {candidates.retain(|r|hosts.iter().any(|host|r.provider==host.endpoint && r.epoch==host.epoch.to_string()));}
                rows[index]=candidates;
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
#[path="../../../tests/support/redis.rs"]
pub(super) mod fixture;
#[cfg(test)]
mod ordering_tests {
    use super::*;
    #[test]
    fn typed_directory_frames_preserve_duplicates_floors_errors_and_legacy_marker_id() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"typed-directory",1,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let page=|id|PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id};
        let header=std::sync::Arc::new(NativeDescriptorHeader {id:"ab".into(),provider:"local".into(),epoch:1,layout:"k".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0});
        let native=|generation|DirectoryDescriptor::Native(NativeDescriptor {header:header.clone(),generation,slot:0,bytes:8});
        let frame=|pages:&[PageIdentity],generations:&[u64],header:&str| {
            let mut command=redis::cmd("EVAL");command.arg(descriptor_codec::directory()).arg(pages.len()*2);
            for p in pages {command.arg(&metadata.page_keys(p).unwrap()[2..]);}
            command.arg("native-v1").arg(1).arg(header);
            for generation in generations {command.arg(1).arg(*generation).arg(0).arg(8).arg("publish");}
            command
        };
        // A duplicate row within a proven-empty wave must see its predecessor.
        let replies=metadata.run_commands(vec![frame(&[page(0),page(0)],&[2,1],&header.encode().unwrap())]).await.unwrap();
        assert_eq!(redis::from_owned_redis_value::<Vec<String>>(replies.into_iter().next().unwrap()).unwrap(),vec!["ok","superseded"]);
        let found=metadata.query_directory_uncached(&[page(0)]).await.unwrap();assert_eq!(found[0],vec![native(2).materialize()]);
        metadata.discard_failed_directory(&[(page(0),native(2).materialize())]).await.unwrap();
        let replies=metadata.run_commands(vec![frame(&[page(0),page(1)],&[2,3],&header.encode().unwrap())]).await.unwrap();
        assert_eq!(redis::from_owned_redis_value::<Vec<String>>(replies.into_iter().next().unwrap()).unwrap(),vec!["superseded","ok"]);
        // Successful rows after a Redis row error remain pending until ACKed.
        let broken=metadata.page_keys(&page(3)).unwrap()[2].clone();redis::cmd("SET").arg(&broken).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
        metadata.queue_directory_owned((2..5).map(|id|(page(id),native(4))).collect(),true).await.unwrap();
        assert!(metadata.sync_directory_updates().await.is_err());
        {let state=metadata.directory.read();assert_eq!(state.pending_count,2);assert!(state.pending_for(&page(2),"ab").is_none());assert!(state.pending_for(&page(4),"ab").is_some());}
        assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&page(4)).unwrap()[2]).query::<usize>(&mut server.raw()).unwrap(),2);
        redis::cmd("DEL").arg(broken).query::<()>(&mut server.raw()).unwrap();while metadata.sync_directory_updates().await.unwrap() {}
        assert_eq!(metadata.directory.read().pending_count,0);
        for invalid in ["{\"id\":\"ab\",\"provider\":\"local\",\"epoch\":\"1\",\"layout\":\"k\",\"state\":\"writing\"}","{}","not-json"] {
            let result=metadata.run_commands(vec![frame(&[page(100)],&[1],invalid)]).await.unwrap();
            assert!(redis::from_owned_redis_value::<Vec<String>>(result.into_iter().next().unwrap()).is_err());
            assert_eq!(redis::cmd("EXISTS").arg(&metadata.page_keys(&page(100)).unwrap()[2..]).query::<usize>(&mut server.raw()).unwrap(),0);
        }
        // An old three-argument frame may legitimately use the marker as ID.
        let mut legacy=native(1).materialize();legacy.id="native-v1".into();
        metadata.queue_directory(&[(page(101),legacy.clone())],true).await.unwrap();while metadata.sync_directory_updates().await.unwrap() {}
        assert_eq!(metadata.query_directory_uncached(&[page(101)]).await.unwrap()[0],vec![legacy]);
    });}

    #[test]
    fn inline_directory_rows_preserve_provider_order_replacement_and_retention() {
        let row=|id:&str,generation:&str,pending|DirectoryRow {descriptor:DirectoryDescriptor::wire(PublishedReplica {
            id:id.into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),
            generation:generation.into(),slot:"0".into(),bytes:"8".into(),state:"ready".into()}),pending,ever_in_redis:false,dirty_seq:0};
        let mut rows=DirectoryRows::default();
        for id in ["z","a","m"] {rows.insert(row(id,"1",Some(true)));}
        assert_eq!(rows.values().map(|r|r.descriptor.id()).collect::<Vec<_>>(),vec!["a","m","z"]);
        rows.insert(row("m","2",None));assert_eq!(rows.len(),3);
        assert_eq!(rows.get("m").unwrap().descriptor.materialize().generation,"2");
        rows.remove("a");assert_eq!(rows.first.as_ref().unwrap().descriptor.id(),"m");
        rows.retain(|r|r.pending.is_some());assert_eq!(rows.len(),1);
        assert_eq!(rows.first.as_ref().unwrap().descriptor.id(),"z");
        rows.get_mut("z").unwrap().pending=None;rows.retain(|r|r.pending.is_some());assert!(rows.is_empty());
        rows.insert(row("b","3",Some(false)));assert_eq!(rows.len(),1);assert!(rows.more.is_empty());
    }

    #[test]
    fn dense_pending_positions_survive_swaps_stale_acks_and_cache_eviction() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"dense-pending",1,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig {max_cached_pages:1,max_pending_announcements:Some(16),..Default::default()}).unwrap();
        let page=|id|PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id};
        let row=|id:&str,generation|DirectoryDescriptor::wire(PublishedReplica {id:id.into(),provider:"local".into(),epoch:"1".into(),layout:"k".into(),generation:format!("{generation}"),slot:"0".into(),bytes:"8".into(),state:"ready".into()});
        let check=|state:&Directory| {
            assert_eq!(state.pending_count,state.records.values().map(|r|r.values().filter(|r|r.pending.is_some()).count()).sum::<usize>());
            for (position,page) in state.dirty.iter().enumerate() {assert_eq!(state.records[page].dirty_position,Some(position));}
            for (page,rows) in &state.records {
                assert_eq!(rows.dirty_position.is_some(),rows.values().any(|r|r.pending.is_some()));
                if let Some(position)=rows.dirty_position {assert_eq!(&state.dirty[position],page);}
            }
        };
        metadata.queue_directory_owned((0..4).map(|id|(page(id),row("a",1))).collect(),true).await.unwrap();
        {let state=metadata.directory.read();
            for (key,rows) in &state.records {
                assert!(Arc::ptr_eq(key,&state.dirty[rows.dirty_position.unwrap()]));
                if let Some(cached)=state.cached.get(key) {assert!(Arc::ptr_eq(key,cached));}
            }
        }
        // Removing the middle page swaps the last locator; a late ACK for the
        // old generation may not clear its replacement or the other provider.
        {let mut state=metadata.directory.write();state.acknowledge(&(page(1),"a".into()),&row("a",1),true,false);check(&state);}
        metadata.queue_directory_owned(vec![(page(3),row("a",2)),(page(3),row("b",1)),(page(1),row("a",2))],true).await.unwrap();
        {let mut state=metadata.directory.write();state.acknowledge(&(page(3),"a".into()),&row("a",1),true,false);check(&state);assert_eq!(state.pending_count,5);}
        metadata.queue_directory_owned(vec![(page(3),row("b",1))],false).await.unwrap();
        while metadata.sync_directory_updates().await.unwrap() {check(&metadata.directory.read());}
        {let state=metadata.directory.read();check(&state);assert!(state.dirty.is_empty());assert_eq!(state.records.len(),1);}
        let rows=metadata.query_directory_uncached(&[page(0),page(2),page(3),page(1)]).await.unwrap();
        assert_eq!(rows,vec![vec![row("a",1).materialize()],vec![row("a",1).materialize()],vec![row("a",2).materialize()],vec![row("a",2).materialize()]]);
    });}

    #[test]
    fn pending_limit_counts_providers_and_replacement_without_duplicate_keys() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"compact-pending",1,Duration::from_secs(1)).unwrap();
        metadata.set_matching(MatchingConfig {max_cached_pages:1,max_pending_announcements:Some(2),..Default::default()}).unwrap();
        let page=PageIdentity {parameter:"tensor".into(),revision:"r".into(),schema:"rows".into(),component:"k".into(),page_id:0};
        let replica=|id:&str,generation:&str|PublishedReplica {id:id.into(),provider:"local".into(),epoch:"1".into(),layout:"k".into(),generation:generation.into(),slot:"0".into(),bytes:"8".into(),state:"ready".into()};
        metadata.queue_directory(&[(page.clone(),replica("a","1")),(page.clone(),replica("b","1"))],true).await.unwrap();
        {let state=metadata.directory.read();assert_eq!(state.dirty.len(),1);assert_eq!(state.pending_count,2);}
        metadata.queue_directory(&[(page.clone(),replica("a","2"))],true).await.unwrap();
        assert_eq!(metadata.directory.read().pending_count,2);
        let stale=vec![((Arc::new(page.clone()),Arc::<str>::from("a")),(DirectoryDescriptor::wire(replica("a","1")),true))];
        metadata.flush_directory(stale).await.unwrap();assert_eq!(metadata.directory.read().pending_count,2);
        let broken=metadata.page_keys(&page).unwrap()[2].clone();redis::cmd("SET").arg(&broken).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
        assert!(metadata.queue_directory(&[(page.clone(),replica("c","1"))],true).await.is_err());
        {let state=metadata.directory.read();assert_eq!(state.pending_count,2);assert!(state.pending_for(&page,"c").is_none());}
        redis::cmd("DEL").arg(broken).query::<()>(&mut server.raw()).unwrap();
        metadata.queue_directory(&[(page.clone(),replica("c","1"))],true).await.unwrap();
        while metadata.sync_directory_updates().await.unwrap() {}
        let state=metadata.directory.read();assert_eq!(state.pending_count,0);assert!(state.dirty.is_empty());assert_eq!(state.records[&page].len(),3);
    });}

    #[test]
    fn forced_refresh_preserves_pending_withdrawals_and_replacements() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();
        let metadata=RedisMetadata::new(&server.url,"refresh-overlay",2,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig {max_cached_pages:1,..Default::default()}).unwrap();
        let rows=(0..2).map(|id|(
            PageIdentity {parameter:"tensor".into(),revision:"v1".into(),schema:"rows".into(),component:"whole".into(),page_id:id},
            PublishedReplica {id:"replica".into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:id.to_string(),bytes:"8".into(),state:"ready".into()}
        )).collect::<Vec<_>>();
        metadata.queue_directory(&rows,true).await.unwrap();
        metadata.sync_directory_updates().await.unwrap();
        let pages=rows.iter().map(|(page,_)|page.clone()).collect::<Vec<_>>();
        metadata.queue_directory(&rows,false).await.unwrap();
        assert!(metadata.query_current_ready(None,&pages).await.unwrap().iter().all(Vec::is_empty),
            "forced Redis reads must not bypass local withdrawal tombstones");
        let replacement=rows.iter().map(|(page,row)| {let mut row=row.clone();row.generation="2".into();(page.clone(),row)}).collect::<Vec<_>>();
        metadata.queue_directory(&replacement,true).await.unwrap();
        let found=metadata.query_current_ready(None,&pages).await.unwrap();
        for ((_,row),actual) in replacement.iter().zip(found) {assert_eq!(actual,vec![row.clone()],
            "return the pending generation even when the wave exceeds cache capacity");}
        metadata.sync_directory_updates().await.unwrap();
        assert_eq!(metadata.query_current_ready(None,&pages).await.unwrap(),
            replacement.iter().map(|(_,row)|vec![row.clone()]).collect::<Vec<_>>());
    });}

    #[test]
    fn cancelled_refresh_releases_the_shared_announcement_lane() {omni_native_runtime::task::block_on(async {
        // No Redis IO is possible while the announcement lane is held.
        let metadata=RedisMetadata::new("redis://127.0.0.1:1/","refresh-lane",1,Duration::from_millis(10)).unwrap();
        let lane=metadata.directory_sync.lock().await;
        let pages=vec![PageIdentity {parameter:"tensor".into(),revision:"v1".into(),schema:"rows".into(),component:"whole".into(),page_id:0}];
        let mut read=Box::pin(metadata.read_directory(&pages));
        std::future::poll_fn(|cx| {assert!(std::future::Future::poll(read.as_mut(),cx).is_pending());std::task::Poll::Ready(())}).await;
        drop(read);drop(lane);
        let _next=metadata.directory_sync.lock().await;
    });}

    #[test]
    fn batched_row_errors_preserve_unacknowledged_updates_across_resources() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();
        let metadata=RedisMetadata::new(&server.url,"batch-row-errors",1,Duration::from_secs(1)).unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let rows=(0..4).map(|id|(
            PageIdentity {parameter:if id==3 {"second".into()} else {"first".into()},revision:"v1".into(),schema:"rows".into(),component:"whole".into(),page_id:id},
            PublishedReplica {id:"replica".into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:id.to_string(),bytes:"8".into(),state:"ready".into()}
        )).collect::<Vec<_>>();
        metadata.queue_directory(&rows,true).await.unwrap();
        let broken=metadata.page_keys(&rows[1].0).unwrap()[2].clone();
        redis::cmd("SET").arg(&broken).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
        assert!(metadata.sync_directory_updates().await.is_err());
        {let state=metadata.directory.read();assert_eq!(state.pending_count,3);
            assert!(state.pending(&(rows[0].0.clone(),rows[0].1.id.clone())).is_none());}
        // Later rows actually applied, but remain replayable until their ACK
        // is consumed. Failure must never silently discard them from writeback.
        for index in [2,3] {assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&rows[index].0).unwrap()[2])
            .query::<usize>(&mut server.raw()).unwrap(),2);}
        redis::cmd("DEL").arg(broken).query::<()>(&mut server.raw()).unwrap();
        assert!(!metadata.sync_directory_updates().await.unwrap());
        let found=metadata.query_directory_uncached(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>()).await.unwrap();
        for ((_,expected),actual) in rows.iter().zip(found) {assert_eq!(actual,vec![expected.clone()]);}
    });}

    #[test]
    #[ignore="explicit mixed directory write/read pipeline benchmark"]
    fn benchmark_directory_pipeline_with_readers() {omni_native_runtime::task::block_on(async {
        for (trial,width) in [1024,4096,4096,1024].into_iter().enumerate() {
            let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"mixed-pipeline",2,Duration::from_secs(2)).unwrap();
            metadata.set_matching(MatchingConfig::default()).unwrap();
            let rows=(0..65536).map(|id|(PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id},
                PublishedReplica {id:"ab".into(),provider:"local".into(),epoch:"1".into(),layout:"k".into(),generation:"1".into(),slot:id.to_string(),bytes:"8".into(),state:"ready".into()})).collect::<Vec<_>>();
            metadata.queue_directory(&rows,true).await.unwrap();
            let writer=metadata.clone();let started=Instant::now();
            let task=omni_native_runtime::io::submit(async move {
                loop {
                    let dirty=writer.directory.read().updates(width);
                    if dirty.is_empty() {break;}
                    writer.flush_directory_owned(Some(dirty),false,None).await.unwrap();
                }
            }).unwrap();
            let mut reads=Vec::new();
            for (page,row) in rows.iter().take(32) {
                let start=Instant::now();let found=metadata.read_directory(&[page.clone()]).await.unwrap();
                reads.push(start.elapsed().as_secs_f64()*1000.0);assert_eq!(found,vec![vec![row.clone()]]);
            }
            task.await.unwrap();assert_eq!(metadata.directory.read().pending_count,0);
            reads.sort_by(f64::total_cmp);
            eprintln!("pipeline_mixed trial={trial} rows_per_flush={width} total_ms={:.3} read_avg_ms={:.3} read_p95_ms={:.3}",
                started.elapsed().as_secs_f64()*1000.0,reads.iter().sum::<f64>()/reads.len() as f64,reads[30]);
        }
    });}

    #[test]
    fn directory_resource_fanout_preserves_bounded_command_admissions() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"resource-fanout",1,Duration::from_secs(2)).unwrap();
        let rows=(0..300).map(|i|(PageIdentity {parameter:format!("resource{i}").into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:i},
            PublishedReplica {id:"ab".into(),provider:"local".into(),epoch:"1".into(),layout:"k".into(),generation:"1".into(),slot:i.to_string(),bytes:"8".into(),state:"ready".into()})).collect::<Vec<_>>();
        metadata.queue_directory(&rows,true).await.unwrap();
        assert!(!metadata.sync_directory_updates().await.unwrap());
        assert_eq!(metadata.directory.read().pending_count,0);
        for (page,row) in rows {
            let stored:String=redis::cmd("HGET").arg(&metadata.page_keys(&page).unwrap()[2]).arg(&*row.id).query(&mut server.raw()).unwrap();
            assert_eq!(PublishedReplica::decode_stored(&*row.id,&stored).unwrap(),row);
        }
    });}

    #[test]
    fn multi_command_sync_preserves_ordered_error_receipts_and_bounded_progress() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();
        let metadata=RedisMetadata::new(&server.url,"multi-command-sync",1,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let wave_cap = if RedisMetadata::group_directory_enabled() {
            DIRECTORY_SYNC_ROWS * 4
        } else {
            DIRECTORY_SYNC_ROWS
        };
        let rows=(0..wave_cap+26).map(|id|(
            PageIdentity {parameter:"tensor".into(),revision:"v1".into(),schema:"rows".into(),component:"whole".into(),page_id:id as u64},
            PublishedReplica {id:"replica".into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:id.to_string(),bytes:"8".into(),state:"ready".into()}
        )).collect::<Vec<_>>();
        metadata.queue_directory(&rows,true).await.unwrap();
        let broken=metadata.page_keys(&rows[300].0).unwrap()[2].clone();
        redis::cmd("SET").arg(&broken).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
        assert!(metadata.sync_directory_updates().await.is_err());
        // Earlier commands and rows are acknowledged, later applied rows stay
        // replayable. The final 26 rows were outside this bounded sync wave.
        assert_eq!(metadata.directory.read().pending_count,rows.len()-300);
        for index in [299,301,wave_cap-1] {assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&rows[index].0).unwrap()[2])
            .query::<usize>(&mut server.raw()).unwrap(),2);}
        assert_eq!(redis::cmd("EXISTS").arg(&metadata.page_keys(&rows[wave_cap].0).unwrap()[2])
            .query::<usize>(&mut server.raw()).unwrap(),0);
        redis::cmd("DEL").arg(broken).query::<()>(&mut server.raw()).unwrap();
        assert!(!metadata.sync_directory_updates().await.unwrap());
        for chunk in rows.chunks(128) {
            let pages=chunk.iter().map(|(page,_)|page.clone()).collect::<Vec<_>>();
            let found=metadata.query_directory_uncached(&pages).await.unwrap();
            for ((_,expected),actual) in chunk.iter().zip(found) {assert_eq!(actual,vec![expected.clone()]);}
        }
    });}

    #[test]
    fn pending_capacity_is_independent_of_cache_eviction_and_still_backpressures() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"independent-pending",1,Duration::from_secs(1)).unwrap();
        metadata.set_matching(MatchingConfig {max_cached_pages:1,max_pending_announcements:Some(4),..Default::default()}).unwrap();
        let rows=(0..5).map(|id|(
            PageIdentity {parameter:"tensor".into(),revision:"v1".into(),schema:"rows".into(),component:"whole".into(),page_id:id},
            PublishedReplica {id:"replica".into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:id.to_string(),bytes:"4096".into(),state:"ready".into()}
        )).collect::<Vec<_>>();
        metadata.queue_directory(&rows[..4],true).await.unwrap();
        {let state=metadata.directory.read();assert_eq!(state.cached.len(),1);assert_eq!(state.pending_count,4);assert_eq!(state.records.values().map(DirectoryRows::len).sum::<usize>(),4,"one descriptor per pending replica, including cached row");}
        let keys=rows[..4].iter().map(|(page,_)|metadata.page_keys(page).unwrap()[2].clone()).collect::<Vec<_>>();
        for key in &keys {redis::cmd("SET").arg(key).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();}
        assert!(metadata.queue_directory(&rows[4..],true).await.is_err());
        {let state=metadata.directory.read();assert_eq!(state.cached.len(),1);assert_eq!(state.pending_count,4);assert!(state.pending(&(rows[4].0.clone(),rows[4].1.id.clone())).is_none());}
        redis::cmd("DEL").arg(keys).query::<()>(&mut server.raw()).unwrap();
        metadata.queue_directory(&rows[4..],true).await.unwrap();
        while metadata.sync_directory_updates().await.unwrap() {}
        {let state=metadata.directory.read();assert_eq!(state.cached.len(),1);assert!(state.dirty.is_empty());assert_eq!(state.records.len(),1,"ACK removes uncached records after the last pending mutation");}
        let found=metadata.query_directory_uncached(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>()).await.unwrap();
        for ((_,row),actual) in rows.iter().zip(found) {assert_eq!(actual,vec![row.clone()]);}
        for n in [0,1_048_577] {assert!(MatchingConfig {max_pending_announcements:Some(n),..Default::default()}.validate().is_err());}
        assert_eq!(serde_json::from_str::<MatchingConfig>("{\"max_cached_pages\":1}").unwrap().max_pending_announcements,None);
    });}

    #[test]
    fn failed_directory_discard_confirms_revocation_and_rejects_late_wire_publication() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"failed-directory",2,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let page=PageIdentity {parameter:"tensor".into(),revision:"r".into(),schema:"s".into(),component:"whole".into(),page_id:1};
        let row=PublishedReplica {id:"aa".into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:"0".into(),bytes:"8".into(),state:"ready".into()};
        let items=vec![(page.clone(),row.clone())];
        metadata.queue_directory(&items,true).await.unwrap();
        // Bypass local stale-snapshot filtering to reproduce an original wire
        // command arriving after failure cleanup already confirmed its revoke.
        let delayed=|| {let mut command=redis::cmd("EVAL");command.arg(descriptor_codec::directory()).arg(2)
            .arg(&metadata.page_keys(&page).unwrap()[2..]).arg(&*row.id).arg(serde_json::to_string(&row).unwrap()).arg("publish");command};
        metadata.discard_failed_directory(&items).await.unwrap();
        assert!(metadata.directory.read().dirty.is_empty());
        let reply=metadata.run_commands(vec![delayed()]).await.unwrap();
        assert_eq!(redis::from_owned_redis_value::<Vec<String>>(reply.into_iter().next().unwrap()).unwrap(),vec!["superseded"]);
        assert!(metadata.query_directory_uncached(&[page.clone()]).await.unwrap()[0].is_empty());
        metadata.discard_failed_directory(&items).await.unwrap();
        let mut next=row.clone();next.generation="2".into();
        let next_items=vec![(page.clone(),next.clone())];
        metadata.queue_directory(&next_items,true).await.unwrap();metadata.sync_directory_updates().await.unwrap();
        // Ordinary eviction is reversible when physical free refuses Busy;
        // it must not install the irreversible failed-publication floor.
        metadata.queue_directory(&next_items,false).await.unwrap();metadata.sync_directory_updates().await.unwrap();
        metadata.queue_directory(&next_items,true).await.unwrap();metadata.sync_directory_updates().await.unwrap();
        assert_eq!(metadata.query_directory_uncached(&[page.clone()]).await.unwrap()[0],vec![next.clone()]);
        metadata.discard_failed_directory(&items).await.unwrap();
        metadata.run_commands(vec![delayed()]).await.unwrap();
        assert_eq!(metadata.query_directory_uncached(&[page]).await.unwrap()[0],vec![next]);
    });}

    #[test]
    fn queued_publication_cannot_resurrect_withdrawn_replica() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();
        let metadata=RedisMetadata::new(&server.url,"directory-order",2,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let page=PageIdentity {parameter:"tensor".into(),revision:"r".repeat(64).into(),schema:"s".repeat(64).into(),component:"whole".into(),page_id:1};
        let row=PublishedReplica {id:"replica".into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:"0".into(),bytes:"4096".into(),state:"ready".into()};
        metadata.queue_directory(&[(page.clone(),row.clone())],true).await.unwrap();
        let delayed=metadata.directory.read().updates(usize::MAX);
        metadata.queue_directory(&[(page.clone(),row)],false).await.unwrap();
        metadata.sync_directory_updates().await.unwrap();
        metadata.flush_directory(delayed).await.unwrap();
        assert!(metadata.query_directory_uncached(&[page]).await.unwrap()[0].is_empty());
        assert!(metadata.directory.read().dirty.is_empty());
        let mut other=RedisMetadata::new(&server.url,"directory-order",2,Duration::from_secs(2)).unwrap();
        other.share_matching(&metadata);
        assert!(Arc::ptr_eq(&metadata.directory_sync,&other.directory_sync));
    });}
}

#[cfg(test)]
mod enqueue_benchmark {
    use super::*;
    #[test]
    #[ignore="isolated directory ACK bookkeeping CPU benchmark; no IO or physical completion claim"]
    fn benchmark_directory_ack_bookkeeping() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let count=65536;
        for cache in [64,count] {
            let metadata=RedisMetadata::new(&server.url,"ack-bookkeeping",2,Duration::from_secs(2)).unwrap();
            metadata.set_matching(MatchingConfig {max_cached_pages:cache,max_pending_announcements:Some(count),..Default::default()}).unwrap();
            let header=Arc::new(NativeDescriptorHeader {id:"ab".repeat(160).into(),provider:"127.0.0.1:12345".into(),epoch:1,layout:"rows".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0});
            for trial in 0..6 {
                let rows=(0..count).map(|id|(
                    PageIdentity {parameter:"tensor".into(),revision:"v1".into(),schema:"rows".into(),component:"whole".into(),page_id:(trial*count+id) as u64},
                    DirectoryDescriptor::Native(NativeDescriptor {header:header.clone(),generation:1,slot:id as u64,bytes:8})
                )).collect();
                metadata.queue_directory_owned(rows,true).await.unwrap();
                let mut state=metadata.directory.write();let updates=state.updates(count);
                let start=Instant::now();
                for (key,(row,publish)) in &updates {state.acknowledge(key,row,*publish,false);}
                let elapsed=start.elapsed();
                assert_eq!(state.pending_count,0);assert!(state.dirty.is_empty());assert_eq!(state.records.len(),cache);
                drop(state);
                println!("ack_bookkeeping count={count} cache={cache} trial={trial} ms={:.6}",elapsed.as_secs_f64()*1000.0);
            }
        }
    });}

    #[test]
    #[ignore = "local directory enqueue benchmark; run without model CI"]
    fn directory_enqueue_benchmark() {
        let rows=(0..6016).map(|id|(
            PageIdentity {parameter:"parameter".into(),revision:"r".repeat(64).into(),schema:"s".repeat(64).into(),component:format!("component-{}",id%16).into(),page_id:id},
            PublishedReplica {id:"ab".repeat(256).into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:id.to_string(),bytes:"4096".into(),state:"ready".into()}
        )).collect::<Vec<_>>();
        for trial in 0..3 {
            let metadata=RedisMetadata::new("redis://127.0.0.1:1/","enqueue-benchmark",1,Duration::from_secs(1)).unwrap();
            for hot in [false,true] {
                let started=std::time::Instant::now();
                omni_native_runtime::task::block_on(async {
                    for wave in rows.chunks(128) {metadata.queue_directory(wave,true).await.unwrap();}
                });
                eprintln!("directory_enqueue trial={trial} hot={hot} elapsed_ms={:.3}",started.elapsed().as_secs_f64()*1000.0);
                let state=metadata.directory.read();assert_eq!(state.cached.len(),rows.len());assert_eq!(state.pending_count,rows.len());
                for (page,row) in &rows {assert_eq!(state.visible(page),vec![row.clone()]);assert!(state.matches(&(page.clone(),row.id.clone()),&(DirectoryDescriptor::wire(row.clone()),true)));}
            }
        }
    }
}

#[cfg(test)]
mod staged_discovery_tests {
    use super::*;
    use crate::{global_param::{local_transport::LocalTransport,metadata::{Publication,ReplicaMetadata},replicas::{ReplicaKey,Location,StorageMedium}},transport::Transport};
    #[test]
    fn relaxed_explicit_staging_is_hidden_from_directory() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();
        let writer=RedisMetadata::new(&server.url,"staged-production",1,Duration::from_secs(1)).unwrap();
        let reader=RedisMetadata::new(&server.url,"staged-production",1,Duration::from_secs(1)).unwrap();
        for metadata in [&writer,&reader] {metadata.set_matching(MatchingConfig::default()).unwrap();}
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"whole".into(),page_id:0};
        writer.configure(&page,vec!["whole".into()],vec![vec!["whole".into()]]).await.unwrap();
        writer.heartbeat(&page,"producer",1,60000).await.unwrap();
        let transport=LocalTransport::for_endpoint("producer",1).unwrap();
        let key=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"producer".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),1,8).unwrap();
        let allocation=transport.allocate_replica(&key.location,8).unwrap();
        let nonce="0123456789abcdef0123456789abcdef";
        let request=Publication {pages:vec![(page.clone(),key.clone(),allocation.clone())]};
        let replies=writer.publish_staged_requests(&[request],nonce).await.unwrap();
        assert_eq!(replies.len(),1);assert!(replies[0].is_ok(),"{replies:?}");
        assert!(reader.query_ready_batch(&[page.clone()]).await.unwrap()[0].is_empty());
        reader.sync_directory().await.unwrap();
        assert!(reader.query_ready_batch(&[page.clone()]).await.unwrap()[0].is_empty());
        let withdrawn=writer.withdraw_staged_batch(&[(page,key,allocation.clone())],nonce).await.unwrap();
        assert_eq!(withdrawn.len(),1);
        while writer.sync_directory_updates().await.unwrap() {}
        transport.free_replicas(&[allocation]).unwrap();
    })}
}

#[cfg(test)]
#[path="query_batch_tests.rs"]
mod query_batch_tests;
#[cfg(test)]
mod geometry_tests {
    use super::*;
    fn page(id:u64)->PageIdentity {PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id}}
    fn header()->NativeDescriptorHeader {NativeDescriptorHeader {id:"ab".into(),provider:"local".into(),epoch:1,layout:"k".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0}}
    fn frame(metadata:&RedisMetadata,ids:&[u64],headers:&[String],rows:&[(usize,&str)])->redis::Cmd {
        let mut command=redis::cmd("EVAL");command.arg(descriptor_codec::directory()).arg(ids.len()*2);
        for id in ids {command.arg(&metadata.page_keys(&page(*id)).unwrap()[2..]);}
        command.arg("native-v2").arg(headers.len());for header in headers {command.arg(header);}
        for (header,slot) in rows {command.arg(*header).arg(*slot);}command
    }
    async fn send(metadata:&RedisMetadata,ids:&[u64],headers:&[String],rows:&[(usize,&str)])->Vec<redis::Value> {
        let mut replies=metadata.run_commands(vec![frame(metadata,ids,headers,rows)]).await.unwrap();
        let redis::Value::Array(values)=replies.remove(0) else {panic!("row receipts")};values
    }
    fn ok(value:&redis::Value,expected:&str) {assert_eq!(redis::from_redis_value::<String>(value).unwrap(),expected);}
    #[test]
    fn native_slot_spelling_keeps_partial_receipts_for_both_frame_layouts() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"slot-spelling",1,Duration::from_secs(2)).unwrap();
        let cases=[("0",true),("4294967295",true),("1",true),("",false),("00",false),("01",false),
            ("-1",false),("+1",false),("1.0",false),("1e1",false),(" 1",false),("1\n",false),("4294967296",false)];
        for compact in [false,true] {
            let ids=(0..cases.len()).map(|i|i as u64+if compact {100}else {0}).collect::<Vec<_>>();
            let mut command=redis::cmd("EVAL");command.arg(descriptor_codec::directory()).arg(ids.len()*2);
            for id in &ids {command.arg(&metadata.page_keys(&page(*id)).unwrap()[2..]);}
            command.arg(if compact {"native-v2"} else {"native-v1"}).arg(1)
                .arg(if compact {header().encode_geometry(1,8,"publish").unwrap()}else {header().encode().unwrap()});
            for (slot,_) in cases {command.arg(1);if compact {command.arg(slot);}else {command.arg(1).arg(slot).arg(8).arg("publish");}}
            let redis::Value::Array(replies)=metadata.run_commands(vec![command]).await.unwrap().remove(0) else {panic!("row receipts")};
            assert_eq!(replies.len(),cases.len());
            for ((id,(slot,valid)),reply) in ids.iter().zip(cases).zip(replies) {
                let stored:Option<String>=redis::cmd("HGET").arg(&metadata.page_keys(&page(*id)).unwrap()[2]).arg("ab").query(&mut server.raw()).unwrap();
                if valid {ok(&reply,"ok");assert_eq!(PublishedReplica::decode_stored("ab",&stored.unwrap()).unwrap().slot,slot);}
                else {assert!(reply.extract_error().is_err());assert!(stored.is_none());}
            }
        }
    });}

    #[test]
    fn pristine_compact_rows_keep_errors_duplicates_and_provider_generations() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"pristine-rows",1,Duration::from_secs(2)).unwrap();
        let mut other=header();other.id="cd".into();
        let headers=[header().encode_geometry(2,8,"publish").unwrap(),other.encode_geometry(1,8,"publish").unwrap(),
            header().encode_geometry(1,8,"publish").unwrap()];
        // Every page/ledger starts absent. Invalid first rows must not claim
        // the page in the EVAL-local duplicate set or suppress later writes.
        let ids=[0,0,0,0,0,1,1,2,2,3,3,4];
        let rows=[(0,"0"),(1,"00"),(1,"0"),(2,"1"),(3,"0"),(4,"0"),(1,"4294967295"),
            (1,"-1"),(2,"2"),(1,"0"),(3,"0"),(1,"0")];
        let replies=send(&metadata,&ids,&headers,&rows).await;
        for (index,reply) in replies.iter().enumerate() {
            if [0,1,5,7].contains(&index) {assert!(reply.clone().extract_error().is_err());}
            else {ok(reply,if [4,10].contains(&index) {"superseded"} else {"ok"});}
        }
        let found=metadata.query_directory_uncached(&(0..5).map(page).collect::<Vec<_>>()).await.unwrap();
        assert_eq!(found.iter().map(Vec::len).collect::<Vec<_>>(),[2,1,1,1,1]);
        assert_eq!(found[0].iter().map(|row|(row.id.as_ref(),row.generation.as_str(),row.slot.as_str())).collect::<Vec<_>>(),
            [("ab","2","0"),("cd","1","1")]);
        assert_eq!(found[1][0].slot,"4294967295");assert_eq!(found[2][0].id,"cd".into());assert_eq!(found[3][0].generation,"2");
    });}
    #[test]
    fn pristine_compact_redis_write_errors_remain_per_row_and_retryable() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"pristine-write-error",1,Duration::from_secs(2)).unwrap();
        redis::cmd("ACL").arg("SETUSER").arg("row-error").arg("on").arg(">fixture-password").arg("~*").arg("+@all").arg("-hset")
            .query::<()>(&mut server.raw()).unwrap();
        let mut denied=server.raw();redis::cmd("AUTH").arg("row-error").arg("fixture-password").query::<()>(&mut denied).unwrap();
        // Four rows avoid the legacy three-argument marker ambiguity.
        let headers=[header().encode_geometry(1,8,"publish").unwrap()];let ids=[0,0,1,2];let rows=[(1,"0"),(1,"0"),(1,"1"),(1,"2")];
        // Cmd::query recursively promotes nested row errors. Inspect the
        // raw RESP array, as the production acknowledgement parser does.
        let reply=redis::ConnectionLike::req_command(&mut denied,&frame(&metadata,&ids,&headers,&rows)).unwrap();
        let redis::Value::Array(replies)=reply else {panic!("individual command failures must remain row receipts")};
        assert_eq!(replies.len(),4);assert!(replies.into_iter().all(|reply|reply.extract_error().is_err()));
        assert!(metadata.query_directory_uncached(&[page(0),page(1),page(2)]).await.unwrap().iter().all(Vec::is_empty));
        for reply in send(&metadata,&ids,&headers,&rows).await {ok(&reply,"ok");}
        assert!(metadata.query_directory_uncached(&[page(0),page(1),page(2)]).await.unwrap().iter().all(|rows|rows.len()==1));
    });}

    #[test]
    fn compact_descriptor_ids_keep_safe_alphabet_and_reject_reserved_ledger_field() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"compact-descriptor-id",1,Duration::from_secs(2)).unwrap();
        for (index,(id,valid)) in [("-w",true),("_w",true),("A_Z-09",true),("__ledger",false),("a:b",false),("a*",false),("a b",false)].into_iter().enumerate() {
            let mut h=header();h.id=id.into();let h=[h.encode_geometry(1,8,"publish").unwrap()];
            let ids=(index as u64*4..index as u64*4+4).collect::<Vec<_>>();
            let replies=send(&metadata,&ids,&h,&[(1,"0"),(1,"1"),(1,"2"),(1,"3")]).await;
            for reply in replies {if valid {ok(&reply,"ok");}else {assert!(reply.extract_error().is_err());}}
            let rows=metadata.query_directory_uncached(&ids.iter().map(|id|page(*id)).collect::<Vec<_>>()).await.unwrap();
            for rows in rows {if valid {assert_eq!(rows.len(),1);assert_eq!(rows[0].id,id.into());}else {assert!(rows.is_empty());}}
        }
    });}

    #[test]
    fn shared_geometry_preserves_partial_errors_revocation_and_exact_withdrawal() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"geometry",2,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();let header=Arc::new(header());
        let native=|generation,slot|DirectoryDescriptor::Native(NativeDescriptor {header:header.clone(),generation,slot,bytes:8});
        let headers=[header.encode_geometry(2,8,"publish").unwrap(),header.encode_geometry(1,8,"publish").unwrap()];
        let replies=send(&metadata,&[0,0],&headers,&[(1,"0"),(2,"0")]).await;
        ok(&replies[0],"ok");ok(&replies[1],"superseded");
        assert_eq!(metadata.query_directory_uncached(&[page(0)]).await.unwrap()[0],vec![native(2,0).materialize()]);
        metadata.discard_failed_directory(&[(page(0),native(2,0).materialize())]).await.unwrap();
        let headers=[header.encode_geometry(2,8,"publish").unwrap(),header.encode_geometry(3,8,"publish").unwrap()];
        let replies=send(&metadata,&[0,1],&headers,&[(1,"0"),(2,"0")]).await;
        ok(&replies[0],"superseded");ok(&replies[1],"ok");
        let broken=metadata.page_keys(&page(4)).unwrap()[2].clone();
        redis::cmd("SET").arg(&broken).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
        let h=[header.encode_geometry(4,8,"publish").unwrap()];
        let replies=send(&metadata,&[3,4,5,6],&h,&[(1,"0"),(1,"0"),(1,"4294967296"),(1,"1")]).await;
        ok(&replies[0],"ok");assert!(replies[1].clone().extract_error().is_err());assert!(replies[2].clone().extract_error().is_err());ok(&replies[3],"ok");
        assert_eq!(metadata.query_directory_uncached(&[page(3),page(6)]).await.unwrap(),vec![vec![native(4,0).materialize()],vec![native(4,1).materialize()]]);
        for (index,bad) in [serde_json::json!({}),serde_json::json!({"generation":"0"}),serde_json::json!({"bytes":"0"}),serde_json::json!({"operation":"unknown"}),serde_json::json!({"epoch":"01"}),serde_json::json!({"unexpected":"x"})].into_iter().enumerate() {
            let mut value:serde_json::Value=serde_json::from_str(&h[0]).unwrap();
            if index==0 {value=bad;} else {for (key,value2) in bad.as_object().unwrap() {value[key]=value2.clone();}}
            let ids=[100+index as u64*2,101+index as u64*2];
            let replies=send(&metadata,&ids,&[value.to_string(),h[0].clone()],&[(1,"0"),(2,"1")]).await;
            assert!(replies[0].clone().extract_error().is_err());ok(&replies[1],"ok");
            assert_eq!(redis::cmd("EXISTS").arg(&metadata.page_keys(&page(ids[0])).unwrap()[2..]).query::<usize>(&mut server.raw()).unwrap(),0);
        }
        let h=[header.encode_geometry(4,8,"withdraw").unwrap()];send(&metadata,&[1],&h,&[(1,"0")]).await;
        assert_eq!(metadata.query_directory_uncached(&[page(1)]).await.unwrap()[0],vec![native(3,0).materialize()]);
        let h=[header.encode_geometry(3,8,"withdraw").unwrap()];send(&metadata,&[1],&h,&[(1,"0")]).await;
        assert!(metadata.query_directory_uncached(&[page(1)]).await.unwrap()[0].is_empty());
        let mut legacy=native(1,0).materialize();legacy.id="native-v2".into();
        metadata.queue_directory(&[(page(200),legacy.clone())],true).await.unwrap();while metadata.sync_directory_updates().await.unwrap() {}
        assert_eq!(metadata.query_directory_uncached(&[page(200)]).await.unwrap()[0],vec![legacy]);
    });}
    #[test]
    fn native_queue_roundtrips_shared_and_varying_geometry_and_small_frames() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"geometry-queue",2,Duration::from_secs(2)).unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();let header=Arc::new(header());
        for count in [1,2,3,4,8] {for varying in [false,true] {
            let rows=(0..count).map(|slot|(page(slot),DirectoryDescriptor::Native(NativeDescriptor {
                header:header.clone(),generation:if varying {u64::MAX-slot} else {1},slot,bytes:if varying {8+slot}else{8}}))).collect::<Vec<_>>();
            metadata.queue_directory_owned(rows.clone(),true).await.unwrap();while metadata.sync_directory_updates().await.unwrap() {}
            let actual=metadata.query_directory_uncached(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>()).await.unwrap();
            for ((_,expected),actual) in rows.iter().zip(actual) {assert_eq!(actual,vec![expected.materialize()]);}
            metadata.queue_directory_owned(rows.clone(),false).await.unwrap();while metadata.sync_directory_updates().await.unwrap() {}
            assert!(metadata.query_directory_uncached(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>()).await.unwrap().iter().all(Vec::is_empty));
        }}
    });}
}

#[cfg(test)]
mod stored_descriptor_tests {
    use super::*;
    #[test]
    fn compact_storage_keeps_strict_leases_numeric_boundaries_and_revocation() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let writer=RedisMetadata::new(&server.url,"stored-descriptor",2,Duration::from_secs(2)).unwrap();
        writer.set_matching(MatchingConfig::default()).unwrap();
        let reader=RedisMetadata::new(&server.url,"stored-descriptor",2,Duration::from_secs(2)).unwrap();
        reader.enable_strict_for_testing();
        let p=|page_id|PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id};
        let header=Arc::new(NativeDescriptorHeader {id:"ab".repeat(200).into(),provider:"local\"\\水".into(),epoch:u64::MAX,layout:"k".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0});
        writer.configure(&p(1),vec!["k".into()],vec![vec!["k".into()]]).await.unwrap();
        writer.heartbeat(&p(1),&header.provider,u64::MAX,60000).await.unwrap();
        let rows=(1..=2).map(|page_id|(p(page_id),DirectoryDescriptor::Native(NativeDescriptor {header:header.clone(),generation:u64::MAX,bytes:u64::MAX,slot:u32::MAX as u64-page_id+1}))).collect::<Vec<_>>();
        writer.queue_directory_owned(rows.clone(),true).await.unwrap();while writer.sync_directory_updates().await.unwrap() {}
        let expected=rows.iter().map(|(p,d)|(p.clone(),d.materialize())).collect::<Vec<_>>();
        for (page,row) in &expected {
            let raw:String=redis::cmd("HGET").arg(&writer.page_keys(page).unwrap()[2]).arg(&*row.id).query(&mut server.raw()).unwrap();
            assert!(!raw.contains(&*row.id));assert_eq!(PublishedReplica::decode_stored(&*row.id,&raw).unwrap(),*row);
            reader.confirm_published_row(page,row).await.unwrap();
        }
        assert_eq!(reader.query_ready_batch(&[p(1),p(2)]).await.unwrap(),expected.iter().map(|(_,r)|vec![r.clone()]).collect::<Vec<_>>());
        let lease=reader.acquire_batch(&expected).await.unwrap();
        assert!(reader.withdraw_batch(&[(p(1),vec![expected[0].1.clone()])]).await.is_err());reader.release(&lease).await.unwrap();
        let page_key=writer.page_keys(&p(2)).unwrap()[2].clone();let locks=expected.iter().map(|(p,_)|writer.page_keys(p).unwrap()[3].clone()).collect::<Vec<_>>();
        let valid=expected[1].1.encode_stored().unwrap();let value:serde_json::Value=serde_json::from_str(&valid).unwrap();
        let mut corruptions=vec![serde_json::json!({}),serde_json::json!([]),serde_json::to_value(&expected[1].1).unwrap(),
            serde_json::json!({"1":"p","2":"1","3":"k","4":"1","5":"8","6":"ready","7":"0"})];
        for index in 0..7 {let mut changed=value.clone();changed[index]=serde_json::Value::Null;corruptions.push(changed);}
        let mut extra=value.clone();extra.as_array_mut().unwrap().push(serde_json::json!("extra"));corruptions.push(extra);
        let mut bad_integer=value.clone();bad_integer[3]=serde_json::json!("01");corruptions.push(bad_integer);
        for corrupt in corruptions {
            redis::cmd("HSET").arg(&page_key).arg(&*header.id).arg(corrupt.to_string()).query::<()>(&mut server.raw()).unwrap();
            let before=locks.iter().map(|k|redis::cmd("HGETALL").arg(k).query::<Vec<String>>(&mut server.raw()).unwrap()).collect::<Vec<_>>();
            assert!(reader.acquire_batch(&expected).await.is_err());assert!(writer.query_directory_uncached(&[p(2)]).await.is_err());
            let after=locks.iter().map(|k|redis::cmd("HGETALL").arg(k).query::<Vec<String>>(&mut server.raw()).unwrap()).collect::<Vec<_>>();assert_eq!(before,after);
        }
        redis::cmd("HSET").arg(&page_key).arg(&*header.id).arg(valid).query::<()>(&mut server.raw()).unwrap();
        // A u64 spelling proof must never authorize that value as a u32 slot.
        let mut command=redis::cmd("EVAL");command.arg(descriptor_codec::directory()).arg(4)
            .arg(&writer.page_keys(&p(3)).unwrap()[2..]).arg(&writer.page_keys(&p(4)).unwrap()[2..])
            .arg("native-v2").arg(1).arg(header.encode_geometry(1u64<<32,1u64<<32,"publish").unwrap())
            .arg(1).arg("4294967296").arg(1).arg("0");
        let redis::Value::Array(replies)=writer.run_commands(vec![command]).await.unwrap().remove(0) else {panic!("row receipts")};
        assert!(replies[0].clone().extract_error().is_err());assert_eq!(redis::from_redis_value::<String>(&replies[1]).unwrap(),"ok");
        writer.discard_failed_directory(&[expected[0].clone()]).await.unwrap();
        writer.queue_directory_owned(vec![rows[0].clone()],true).await.unwrap();while writer.sync_directory_updates().await.unwrap() {}
        assert!(writer.query_directory_uncached(&[p(1)]).await.unwrap()[0].is_empty());
        let lease=reader.acquire(&p(2),&expected[1].1).await.unwrap();reader.release(&lease).await.unwrap();
        reader.withdraw_batch(&[(p(2),vec![expected[1].1.clone()])]).await.unwrap();
        assert!(writer.query_directory_uncached(&[p(2)]).await.unwrap()[0].is_empty());
    });}

    #[test]
    fn replica_catalog_interning_compacts_page_fields_and_roundtrips_strict_and_cleanup() {omni_native_runtime::task::block_on(async {
        use crate::global_param::replicas::{Location, ReplicaKey, StorageMedium};
        let server = fixture::Server::new();
        let writer = RedisMetadata::new(&server.url, "replica-catalog", 2, Duration::from_secs(2)).unwrap();
        writer.set_matching(MatchingConfig::default()).unwrap();
        let reader = RedisMetadata::new(&server.url, "replica-catalog", 2, Duration::from_secs(2)).unwrap();
        let p = |page_id| PageIdentity {
            parameter: "kv_cache".into(),
            revision: "rev1".into(),
            schema: "native-paged-v2".into(),
            component: "layer.0.k".into(),
            page_id};
        let rk = ReplicaKey {
            location: Location {
                endpoint: "10.245.160.30:41234".into(),
                epoch: 1765352000123456,
                pool: "m-0d8d1d9f9b18f0e1fa59b438".into(),
                storage: StorageMedium::Device { device: 0 }},
            layout: "ml-d-7f2c9a8b7d6e5f4a12345678".into()};
        let full_id = PublishedReplica::id_for(&rk).unwrap();
        assert!(full_id.len() > 200, "canonical full id should exceed 200B, got {}", full_id.len());
        let short_id = PublishedReplica::short_id_for_canonical(&full_id).unwrap();
        assert_eq!(short_id.len(), 18);
        assert!(short_id.starts_with("r_"));

        writer.configure(&p(1), vec![rk.layout.clone()], vec![vec![rk.layout.clone()]]).await.unwrap();
        writer.heartbeat(&p(1), &rk.location.endpoint, rk.location.epoch, 60_000).await.unwrap();

        let header = Arc::new(NativeDescriptorHeader {
            id: full_id.clone(),
            provider: rk.location.endpoint.clone(),
            epoch: rk.location.epoch,
            layout: rk.layout.clone(),
            storage: rk.location.storage.clone(),
            pool_group: 0,
        });
        let rows: Vec<_> = (1..=4u64)
            .map(|slot| (p(slot), DirectoryDescriptor::Native(NativeDescriptor {
                header: header.clone(),
                generation: 1,
                slot,
                bytes: 147456})))
            .collect();
        writer.queue_directory_owned(rows.clone(), true).await.unwrap();
        while writer.sync_directory_updates().await.unwrap() {}

        // Verify Redis stores ONLY the 18-byte short_id field and ~20-byte compact value per page.
        let page_key = writer.page_keys(&p(1)).unwrap()[2].clone();
        let mut raw_map: std::collections::BTreeMap<String, String> =
            redis::cmd("HGETALL").arg(&page_key).query(&mut server.raw()).unwrap();
        assert_eq!(raw_map.remove("__ledger").unwrap(), "0");
        assert_eq!(raw_map.len(), 1);
        let (stored_field, stored_val) = raw_map.into_iter().next().unwrap();
        assert_eq!(stored_field, short_id, "page hash field must use 18B interned short_id");
        assert_eq!(stored_val, r#"["1","147456","1"]"#, "page hash value must be compact 3-element array");
        assert!(stored_field.len() + stored_val.len() <= 40);

        // Fresh reader with empty local catalog resolves short_id from `{prefix}:replicas` transparently.
        let pages: Vec<_> = (1..=4u64).map(&p).collect();
        let queried = reader.query_ready_batch(&pages).await.unwrap();
        assert_eq!(queried.len(), 4);
        for (idx, found) in queried.iter().enumerate() {
            assert_eq!(found, &vec![rows[idx].1.materialize()]);
        }
        // Strict confirm_published_row + acquire + release + withdraw all work seamlessly.
        let expected0 = rows[0].1.materialize();
        reader.confirm_published_row(&p(1), &expected0).await.unwrap();
        let lease = reader.acquire(&p(1), &expected0).await.unwrap();
        reader.release(&lease).await.unwrap();
        // Directory withdrawal removes interned short_id cleanly.
        writer.queue_directory_owned(vec![rows[0].clone()], false).await.unwrap();
        while writer.sync_directory_updates().await.unwrap() {}
        assert!(reader.query_directory_uncached(&[p(1)]).await.unwrap()[0].is_empty());
        assert_eq!(redis::cmd("EXISTS").arg(&page_key).query::<usize>(&mut server.raw()).unwrap(), 0);
        // Strict dead-provider cleanup removes remaining interned entries when provider expires.
        let live_key = writer.resource_keys(&p(2)).unwrap()[1].clone();
        redis::cmd("HSET")
            .arg(&live_key)
            .arg(&rk.location.endpoint)
            .arg(format!(r#"{{"epoch":"{}","expires":0}}"#, rk.location.epoch))
            .query::<()>(&mut server.raw())
            .unwrap();
        let cleaned = reader.cleanup_dead_batch(&[p(2), p(3), p(4)], 1).await.unwrap();
        assert_eq!(cleaned.removed, 3);
        assert!(reader.query_directory_uncached(&[p(2), p(3), p(4)]).await.unwrap().iter().all(Vec::is_empty));
    });}

    #[test]
    fn directory_dispatch_fifo_and_publish_priority_prevents_swap_remove_starvation() {
        let mut dir = Directory::default();
        let mk_page = |id: u64| Arc::new(PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "c0".into(),
            page_id: id});
        let mk_desc = |slot: u64| DirectoryDescriptor::wire(PublishedReplica {
            id: "id1".into(),
            provider: "p1".into(),
            epoch: "1".into(),
            layout: "l1".into(),
            generation: "1".into(),
            bytes: "64".into(),
            state: "ready".into(),
            slot: slot.to_string()});
        let insert = |dir: &mut Directory, page_id: u64, publish: bool, seq: u64| {
            let page = mk_page(page_id);
            let pos = dir.dirty.len();
            let rows = dir.records.entry(page.clone()).or_default();
            rows.insert(DirectoryRow {
                descriptor: mk_desc(page_id),
                pending: Some(publish),
                ever_in_redis: !publish,
                dirty_seq: seq,
            });
            rows.dirty_position = Some(pos);
            dir.dirty.push(page);
            dir.pending_count += 1;
        };
        // Batch 1 (seq=1): 6 published pages (ids 1..=6), larger than wave limit=4.
        for id in 1..=6 { insert(&mut dir, id, true, 1); }
        // Batch 2 (seq=2): 4 withdrawals (ids 101..=104).
        for id in 101..=104 { insert(&mut dir, id, false, 2); }
        // Batch 3 (seq=3): 4 newer published pages (ids 201..=204).
        for id in 201..=204 { insert(&mut dir, id, true, 3); }

        // Wave 1 (limit=4): takes 4 oldest pages from seq=1.
        let w1 = dir.take_dispatch_updates(4, Some(1));
        assert_eq!(w1.len(), 4);
        let w1_ids: Vec<u64> = w1.iter().map(|((p, _), _)| p.page_id).collect();
        assert_eq!(w1_ids, vec![1, 2, 3, 4]);
        // Acknowledge wave 1 via swap_remove — this physically moves newer tail pages (204, 203, 202, 201) into dirty[0..4]!
        for (k, (d, pub_flag)) in &w1 {
            dir.acknowledge(k, d, *pub_flag, false);
        }
        assert!(dir.dirty[0].page_id >= 200, "swap_remove moved tail entries to front");

        // Wave 2 with foreground publish priority (target_seq=1): MUST still pick remaining seq=1 pages (5, 6) first,
        // followed by newer publishes (201, 202) ahead of background withdrawals (101..=104)!
        let w2 = dir.take_dispatch_updates(4, Some(1));
        let w2_ids: Vec<u64> = w2.iter().map(|((p, _), _)| p.page_id).collect();
        assert_eq!(&w2_ids[..2], &[5, 6], "oldest seq=1 tail must never starve after swap_remove");
        assert!(w2_ids[2..].iter().all(|&id| (201..=204).contains(&id)), "foreground flush prioritizes publishes over background withdrawals: {w2_ids:?}");
        for (k, (d, pub_flag)) in &w2 {
            dir.acknowledge(k, d, *pub_flag, false);
        }

        // Background wave (prioritize_publishes_up_to=None): strict FIFO picks seq=2 withdrawals (101..=104) before seq=3 (203, 204).
        let w3 = dir.take_dispatch_updates(4, None);
        let mut w3_ids: Vec<u64> = w3.iter().map(|((p, _), _)| p.page_id).collect();
        w3_ids.sort_unstable();
        assert_eq!(w3_ids, vec![101, 102, 103, 104], "background sync must remain strict FIFO so withdrawals never starve");
    }

    #[test]
    fn aligned_group_directory_collapses_layers_into_single_key_and_supports_pp_withdraw_and_cleanup() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::replicas::{Location, ReplicaKey, StorageMedium};
            let server = fixture::Server::new();
            let writer0 = RedisMetadata::new(&server.url, "aligned-group", 2, Duration::from_secs(2)).unwrap();
            writer0.set_matching(MatchingConfig::default()).unwrap();
            let writer1 = RedisMetadata::new(&server.url, "aligned-group", 2, Duration::from_secs(2)).unwrap();
            writer1.set_matching(MatchingConfig::default()).unwrap();
            let reader = RedisMetadata::new(&server.url, "aligned-group", 2, Duration::from_secs(2)).unwrap();

            let mk_page = |comp: &str, page_id: u64| PageIdentity {
                parameter: "kv_cache".into(),
                revision: "rev1".into(),
                schema: "native-paged-v2".into(),
                component: comp.into(),
                page_id};
            let mk_header = |endpoint: &str, epoch: u64, pool: &str, layout: &str| {
                let rk = ReplicaKey {
                    location: Location {
                        endpoint: endpoint.into(),
                        epoch,
                        pool: pool.into(),
                        storage: StorageMedium::Device { device: 0 }},
                    layout: layout.into()};
                Arc::new(NativeDescriptorHeader {
                    id: PublishedReplica::id_for(&rk).unwrap(),
                    provider: endpoint.into(),
                    epoch,
                    layout: layout.into(),
                    storage: rk.location.storage.clone(),
                    pool_group: 1,
                })
            };

            // Configure resource & live heartbeats for 2 PP stages on 2 endpoints.
            let p0 = mk_page("layer.0.k", 1);
            writer0.configure(&p0, vec!["ml-d-stage0".into(), "ml-d-stage1".into()], vec![vec!["ml-d-stage0".into(), "ml-d-stage1".into()]]).await.unwrap();
            writer0.heartbeat(&p0, "10.0.0.1:40001", 100, 60_000).await.unwrap();
            writer1.heartbeat(&p0, "10.0.0.2:40002", 200, 60_000).await.unwrap();

            // PP stage 0 publishes 16 components across 4 logical pages (64 component rows -> 4 gpage keys!).
            let mut rows0 = Vec::new();
            for page_id in 1..=4u64 {
                let slot = page_id + 10;
                for layer in 0..8usize {
                    for kind in ["k", "v"] {
                        let comp = format!("layer.{layer}.{kind}");
                        let hdr = mk_header("10.0.0.1:40001", 100, &format!("pool0-{layer}-{kind}"), "ml-d-stage0");
                        rows0.push((
                            mk_page(&comp, page_id),
                            DirectoryDescriptor::Native(NativeDescriptor {
                                header: hdr,
                                generation: 1,
                                slot,
                                bytes: 147456}),
                        ));
                    }
                }
            }
            // PP stage 1 publishes 16 different components (layers 8..16) for the same 4 logical pages into the SAME gpage keys!
            let mut rows1 = Vec::new();
            for page_id in 1..=4u64 {
                let slot = page_id + 20;
                for layer in 8..16usize {
                    for kind in ["k", "v"] {
                        let comp = format!("layer.{layer}.{kind}");
                        let hdr = mk_header("10.0.0.2:40002", 200, &format!("pool1-{layer}-{kind}"), "ml-d-stage1");
                        rows1.push((
                            mk_page(&comp, page_id),
                            DirectoryDescriptor::Native(NativeDescriptor {
                                header: hdr,
                                generation: 1,
                                slot,
                                bytes: 147456}),
                        ));
                    }
                }
            }
            writer0.queue_directory_owned(rows0.clone(), true).await.unwrap();
            while writer0.sync_directory_updates().await.unwrap() {}
            writer1.queue_directory_owned(rows1.clone(), true).await.unwrap();
            while writer1.sync_directory_updates().await.unwrap() {}

            // Verify ZERO `:page:` keys were created and ONLY 4 `:gpage:` keys exist (32x key reduction)!
            let page_keys: Vec<String> = redis::cmd("KEYS").arg("*:page:*").query(&mut server.raw()).unwrap();
            let gpage_keys: Vec<String> = redis::cmd("KEYS").arg("*:gpage:*").query(&mut server.raw()).unwrap();
            assert!(page_keys.is_empty(), "aligned rows must not create per-component :page: keys, got {page_keys:?}");
            assert_eq!(gpage_keys.len(), 4, "4 logical pages across 32 components must collapse to 4 :gpage: keys");
            for gk in &gpage_keys {
                let hm: std::collections::BTreeMap<String, String> = redis::cmd("HGETALL").arg(gk).query(&mut server.raw()).unwrap();
                assert_eq!(hm.len(), 2, "each :gpage: hash holds 1 field per PP stage (2 total)");
                for (f, v) in &hm {
                    assert!(is_group_replica_id(f));
                    assert!(f.len() + v.len() <= 32, "field+val should be <=32B, got {}+{}={}", f.len(), v.len(), f.len() + v.len());
                }
            }

            // Fresh reader queries all 128 (component, page_id) pairs in ONE group query and recovers every replica identically!
            let all_rows: Vec<_> = rows0.iter().chain(rows1.iter()).cloned().collect();
            let all_pages: Vec<_> = all_rows.iter().map(|(p, _)| p.clone()).collect();
            let queried = reader.query_ready_batch(&all_pages).await.unwrap();
            assert_eq!(queried.len(), all_rows.len());
            for ((_, expected_desc), found) in all_rows.iter().zip(&queried) {
                assert_eq!(found, &vec![expected_desc.materialize()]);
            }
            // confirm_published_row works transparently against gpage keys.
            reader.confirm_published_row(&rows0[0].0, &rows0[0].1.materialize()).await.unwrap();

            // Withdraw page 1 from PP stage 0 only: stage 0 entries disappear while stage 1 stays intact!
            let withdraw_p1: Vec<_> = rows0.iter().filter(|(p, _)| p.page_id == 1).cloned().collect();
            writer0.queue_directory_owned(withdraw_p1, false).await.unwrap();
            while writer0.sync_directory_updates().await.unwrap() {}
            assert!(reader.query_directory_uncached(&[mk_page("layer.0.k", 1)]).await.unwrap()[0].is_empty());
            assert_eq!(reader.query_directory_uncached(&[mk_page("layer.8.k", 1)]).await.unwrap()[0].len(), 1);

            // Dead-provider sweep removes expired stage 0 entries from remaining gpage keys while keeping live stage 1!
            let live_key = writer0.resource_keys(&p0).unwrap()[1].clone();
            redis::cmd("HSET")
                .arg(&live_key)
                .arg("10.0.0.1:40001")
                .arg(r#"{"epoch":"100","expires":0}"#)
                .query::<()>(&mut server.raw())
                .unwrap();
            let swept = reader.sweep_namespace_step(0, 1).await.unwrap();
            assert!(swept.cleanup.removed >= 3, "dead stage 0 entries on pages 2..=4 must be cleaned: {swept:?}");
            for pid in 1..=4u64 {
                assert!(reader.query_directory_uncached(&[mk_page("layer.0.k", pid)]).await.unwrap()[0].is_empty());
                assert_eq!(reader.query_directory_uncached(&[mk_page("layer.8.k", pid)]).await.unwrap()[0].len(), 1);
            }
        });
    }

    #[test]
    fn gquery_v2_skips_legacy_fallback_on_unpublished_boundary_pages_while_preserving_legacy_coexistence() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::replicas::{Location, ReplicaKey, StorageMedium};
            let server = fixture::Server::new();
            let writer = RedisMetadata::new(&server.url, "gquery-v2-ns", 4, Duration::from_secs(5)).unwrap();
            writer.set_matching(MatchingConfig::default()).unwrap();
            let reader = RedisMetadata::new(&server.url, "gquery-v2-ns", 4, Duration::from_secs(5)).unwrap();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "v1".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: pid};
            let p0 = mk_page("layer.0.k", 1);
            writer.configure(&p0, vec!["ml-d-0".into()], vec![vec!["ml-d-0".into()]]).await.unwrap();
            writer.heartbeat(&p0, "10.0.0.1:41001", 100, 60_000).await.unwrap();

            // Publish 4 components on logical page 1 via aligned group directory.
            let mut rows = Vec::new();
            for layer in 0..4usize {
                let comp = format!("layer.{layer}.k");
                let rk = ReplicaKey {
                    location: Location {
                        endpoint: "10.0.0.1:41001".into(),
                        epoch: 100,
                        pool: format!("pool-{layer}"),
                        storage: StorageMedium::Device { device: 0 }},
                    layout: "ml-d-0".into()};
                let hdr = Arc::new(NativeDescriptorHeader {
                    id: PublishedReplica::id_for(&rk).unwrap(),
                    provider: "10.0.0.1:41001".into(),
                    epoch: 100,
                    layout: "ml-d-0".into(),
                    storage: rk.location.storage.clone(),
                    pool_group: 1,
                });
                rows.push((
                    mk_page(&comp, 1),
                    DirectoryDescriptor::Native(NativeDescriptor {
                        header: hdr,
                        generation: 1,
                        slot: 7,
                        bytes: 4096}),
                ));
            }
            writer.queue_directory_owned(rows.clone(), true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}

            // Verify `{prefix}:replicas` does NOT exist (pure aligned-group resource).
            let prefix = writer.resource_keys(&p0).unwrap()[0].trim_end_matches(":config").to_owned();
            let replicas_exists: i64 = redis::cmd("EXISTS")
                .arg(RedisMetadata::replica_catalog_key(&prefix))
                .query(&mut server.raw())
                .unwrap();
            assert_eq!(replicas_exists, 0);

            // Query a mix of published page 1 and unpublished boundary pages 2..=3.
            // Because `{prefix}:replicas` does not exist and gpage hit page 1,
            // gquery-v2 skips legacy per-component `:page:` fallback on pages 2..=3.
            let query_pages = vec![
                mk_page("layer.0.k", 1),
                mk_page("layer.1.k", 1),
                mk_page("layer.0.k", 2),
                mk_page("layer.1.k", 2),
                mk_page("layer.0.k", 3),
            ];
            let found = reader.query_ready_batch(&query_pages).await.unwrap();
            assert_eq!(found[0].len(), 1);
            assert_eq!(found[1].len(), 1);
            assert!(found[2].is_empty());
            assert!(found[3].is_empty());
            assert!(found[4].is_empty());

            // Wildcard component `*` on a fresh cold reader must resolve aligned `:gpage:`
            // replicas for `query_prefix_affinity` without hardcoding layer component names.
            let cold_reader = RedisMetadata::new(&server.url, "gquery-v2-ns", 2, Duration::from_secs(5)).unwrap();
            let mut endpoint_roles = std::collections::BTreeMap::new();
            endpoint_roles.insert("10.0.0.1:41001".to_string(), vec!["llm_prefill".to_string()]);
            let affinity = cold_reader
                .query_prefix_affinity(&crate::global_param::metadata::redis::PrefixAffinityQuery {
                    pages: vec![mk_page("*", 1), mk_page("*", 2)],
                    page_tokens: 128,
                    total_tokens: 256,
                    endpoint_roles,
                    endpoint_aliases: std::collections::BTreeMap::new(),
                    top_k: 3,
                    timeout_ms: 500,
                    session_affinity_endpoints: std::collections::BTreeMap::new(),
                    session_assumed_hit_tokens: 0,
                    session_observed_tokens: std::collections::BTreeMap::new(),
                })
                .await;
            let hits = affinity.by_role.get("llm_prefill").unwrap();
            assert_eq!(hits.len(), 1, "wildcard prefix affinity must match gpage-backed replicas");
            assert_eq!(hits[0].endpoint, "10.0.0.1:41001");
            assert_eq!(hits[0].matched_tokens, 128);
            assert_eq!(hits[0].uncached_tokens, 128);

            // Now publish a single-component entry on page 3 via native directory
            // sync (which interns into `{prefix}:replicas` and writes `:page:`).
            // The reader must detect `legacy_exists == 1` and recover page 3
            // alongside aligned-group page 1.
            let legacy_rk = ReplicaKey {
                location: Location {
                    endpoint: "10.0.0.1:41001".into(),
                    epoch: 100,
                    pool: "legacy-pool".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false }},
                layout: "ml-d-0".into()};
            let legacy_hdr = Arc::new(NativeDescriptorHeader {
                id: PublishedReplica::id_for(&legacy_rk).unwrap(),
                provider: "10.0.0.1:41001".into(),
                epoch: 100,
                layout: "ml-d-0".into(),
                storage: legacy_rk.location.storage.clone(),
                pool_group: 0,
            });
            writer
                .queue_directory_owned(
                    vec![(
                        mk_page("layer.0.k", 3),
                        DirectoryDescriptor::Native(NativeDescriptor {
                            header: legacy_hdr,
                            generation: 1,
                            slot: 9,
                            bytes: 4096}),
                    )],
                    true,
                )
                .await
                .unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            let mixed = reader.query_directory_uncached(&query_pages).await.unwrap();
            assert_eq!(mixed[0].len(), 1);
            assert!(mixed[2].is_empty());
            assert_eq!(mixed[4].len(), 1, "coexisting legacy :page: entry must be found when :replicas exists");
        });
    }

    #[test]
    fn strict_session_leases_and_content_retention_work_on_gpage_entries() {
        use crate::memory::{Location, StorageMedium};
        omni_native_runtime::task::block_on(async {
            let server = fixture::Server::new();
            let writer = RedisMetadata::new(&server.url, "gpage-strict-lease", 2, Duration::from_secs(2)).unwrap();
            let reader = RedisMetadata::new(&server.url, "gpage-strict-lease", 2, Duration::from_secs(2)).unwrap();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "model:swa".into(),
                revision: "rev1".into(),
                schema: "native-paged-v2".into(),
                component: comp.into(),
                page_id: pid};
            let p0 = mk_page("[\"k_buffer\",\"0\"]", 42);
            let p1 = mk_page("[\"v_buffer\",\"0\"]", 42);
            writer.configure(&p0, vec!["ml-d-0".into()], vec![vec!["ml-d-0".into()]]).await.unwrap();
            writer.heartbeat(&p0, "10.0.0.1:1000", 100, 60000).await.unwrap();
            let mut batch = Vec::new();
            for (idx, p) in [&p0, &p1].into_iter().enumerate() {
                let rk = ReplicaKey {
                    location: Location {
                        endpoint: "10.0.0.1:1000".into(),
                        epoch: 100,
                        pool: format!("pool_{idx}"),
                        storage: StorageMedium::Device { device: 0 }},
                    layout: "ml-d-0".into()};
                let hdr = Arc::new(NativeDescriptorHeader {
                    id: PublishedReplica::id_for(&rk).unwrap(),
                    provider: "10.0.0.1:1000".into(),
                    epoch: 100,
                    layout: "ml-d-0".into(),
                    storage: rk.location.storage.clone(),
                    pool_group: 1,
                });
                batch.push((
                    p.clone(),
                    DirectoryDescriptor::Native(NativeDescriptor {
                        header: hdr,
                        generation: 3,
                        slot: 7,
                        bytes: 8192}),
                ));
            }
            writer.queue_directory_owned(batch, true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            // Confirm pure `:gpage:` storage (0 `:page:` keys).
            let legacy_before: Vec<String> = redis::cmd("KEYS").arg("*:page:*").query(&mut server.raw()).unwrap();
            assert!(legacy_before.is_empty());
            let rows = reader.query_ready_batch(&[p0.clone(), p1.clone()]).await.unwrap();
            assert_eq!(rows[0].len(), 1);
            assert_eq!(rows[1].len(), 1);
            let descriptors = vec![
                Arc::new(super::super::JointDescriptor { page: p0.clone(), row: rows[0][0].clone() }),
                Arc::new(super::super::JointDescriptor { page: p1.clone(), row: rows[1][0].clone() }),
            ];
            let commit_groups = writer.groups(&descriptors, "00112233445566778899aabbccddeeff").unwrap();
            let retained = writer.content_groups(&[p0.clone(), p1.clone()], "ffeeddccbbaa99887766554433221100").unwrap();
            // 1) Atomic checkpoint commit (acquire + immediate release + content retain) on pure `:gpage:` entries.
            writer
                .session_command(
                    "dfv2:{gpage-strict-lease}:ckpt:s1",
                    "commit",
                    None,
                    Some("{\"v\":1}"),
                    super::super::session_publication::SessionEffects {
                        acquire: &commit_groups,
                        release: &commit_groups,
                        retain: &retained,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            // 2) Snapshot acquire + later release on pure `:gpage:` entries.
            let snap_groups = reader.groups(&descriptors, "11223344556677889900aabbccddeeff").unwrap();
            reader
                .session_command(
                    "dfv2:{gpage-strict-lease}:ckpt:s1",
                    "snapshot",
                    Some("{\"v\":1}"),
                    None,
                    super::super::session_publication::SessionEffects {
                        acquire: &snap_groups,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            reader
                .session_command(
                    "dfv2:{gpage-strict-lease}:ckpt:s1",
                    "release",
                    Some("{\"v\":1}"),
                    None,
                    super::super::session_publication::SessionEffects {
                        release: &snap_groups,
                        release_content: &retained,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            // After all leases release, zero empty `:page:` or `:locks:` keys should linger!
            let legacy_after: Vec<String> = redis::cmd("KEYS").arg("*:page:*").query(&mut server.raw()).unwrap();
            let locks_after: Vec<String> = redis::cmd("KEYS").arg("*:locks:*").query(&mut server.raw()).unwrap();
            assert!(legacy_after.is_empty(), "empty __ledger-only :page: keys must be pruned: {legacy_after:?}");
            assert!(locks_after.is_empty(), "empty __schema-only :locks: keys must be pruned: {locks_after:?}");
        });
    }

    #[test]
    fn same_host_multi_device_dp_same_slot_aggregates_into_distinct_gpage_groups_with_zero_legacy_keys() {
        use crate::memory::{Location, StorageMedium};
        omni_native_runtime::task::block_on(async {
            let server = fixture::Server::new();
            let writer = RedisMetadata::new(&server.url, "gpage-dp2-multi-dev", 2, Duration::from_secs(2)).unwrap();
            let reader = RedisMetadata::new(&server.url, "gpage-dp2-multi-dev", 2, Duration::from_secs(2)).unwrap();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "model:kv".into(),
                revision: "rev1".into(),
                schema: "native-paged-v2".into(),
                component: comp.into(),
                page_id: pid,
            };
            let p0 = mk_page("layer.0.k", 1);
            writer.configure(&p0, vec!["ml-dp".into()], vec![vec!["ml-dp".into()]]).await.unwrap();
            writer.heartbeat(&p0, "10.0.0.9:40001", 100, 60_000).await.unwrap();

            // Simulate DP0 (device 0) and DP1 (device 1) hosted by the SAME MM endpoint
            // concurrently publishing the same logical page_id=1 at the SAME slot=0,
            // generation=1, layout="ml-dp" in a single flush wave.
            let mut batch = Vec::new();
            for dev in [0u32, 1u32] {
                for layer in 0..8usize {
                    let comp = format!("layer.{layer}.k");
                    let rk = ReplicaKey {
                        location: Location {
                            endpoint: "10.0.0.9:40001".into(),
                            epoch: 100,
                            pool: format!("dp{dev}-pool-{layer}"),
                            storage: StorageMedium::Device { device: dev },
                        },
                        layout: "ml-dp".into(),
                    };
                    let hdr = Arc::new(NativeDescriptorHeader {
                        id: PublishedReplica::id_for(&rk).unwrap(),
                        provider: "10.0.0.9:40001".into(),
                        epoch: 100,
                        layout: "ml-dp".into(),
                        storage: rk.location.storage.clone(),
                        pool_group: (dev + 1) as u64,
                    });
                    batch.push((
                        mk_page(&comp, 1),
                        DirectoryDescriptor::Native(NativeDescriptor {
                            header: hdr,
                            generation: 1,
                            slot: 0,
                            bytes: 8192,
                        }),
                    ));
                }
            }
            // Also simulate two independent same-host replicas sharing the SAME
            // storage medium (Host) and SAME slot=0 via distinct `pool_group` IDs.
            for rep in [0u64, 1u64] {
                let locs: Vec<Location> = (0..8usize)
                    .map(|layer| Location {
                        endpoint: "10.0.0.9:40001".into(),
                        epoch: 100,
                        pool: format!("rep{rep}-host-{layer}"),
                        storage: StorageMedium::Host { numa: None, pinned: true },
                    })
                    .collect();
                writer.register_aligned_pool_group(&locs);
                let mut local_headers = HashMap::with_hasher(ahash::RandomState::new());
                for (layer, loc) in locs.into_iter().enumerate() {
                    let comp = format!("layer.{layer}.k");
                    let rk = ReplicaKey { location: loc, layout: "ml-dp".into() };
                    let hdr = writer.resolve_native_header(&rk, &mut local_headers).unwrap();
                    batch.push((
                        mk_page(&comp, 1),
                        DirectoryDescriptor::Native(NativeDescriptor {
                            header: hdr,
                            generation: 1,
                            slot: 0,
                            bytes: 8192,
                        }),
                    ));
                }
            }
            writer.queue_directory_owned(batch, true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}

            let legacy_keys: Vec<String> = redis::cmd("KEYS").arg("*:page:*").query(&mut server.raw()).unwrap();
            let gpage_keys: Vec<String> = redis::cmd("KEYS").arg("*:gpage:*").query(&mut server.raw()).unwrap();
            assert!(legacy_keys.is_empty(), "same-host multi-GPU DP must not fall back to legacy :page: keys: {legacy_keys:?}");
            assert_eq!(gpage_keys.len(), 1, "both DP devices must coalesce into 1 :gpage: key");
            let hm: std::collections::BTreeMap<String, String> = redis::cmd("HGETALL").arg(&gpage_keys[0]).query(&mut server.raw()).unwrap();
            assert_eq!(hm.len(), 4, "each aligned pool group (2 GPU DP + 2 Host replicas) owns its own distinct group_replica_id field");
            let queried = reader.query_ready_batch(&[mk_page("layer.0.k", 1), mk_page("layer.7.k", 1)]).await.unwrap();
            assert_eq!(queried[0].len(), 4, "reader must discover all 4 aligned-group replicas for layer.0.k");
            assert_eq!(queried[1].len(), 4, "reader must discover all 4 aligned-group replicas for layer.7.k");
        });
    }

    #[test]
    fn unaligned_pools_never_coalesce_into_gpage_so_per_component_withdraw_is_exact() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::replicas::{Location, ReplicaKey, StorageMedium};
            let server = fixture::Server::new();
            let writer = RedisMetadata::new(&server.url, "unaligned-no-gpage", 2, Duration::from_secs(2)).unwrap();
            writer.set_matching(MatchingConfig::default()).unwrap();
            let reader = RedisMetadata::new(&server.url, "unaligned-no-gpage", 2, Duration::from_secs(2)).unwrap();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "ckpt".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: pid,
            };
            let mut local_headers = HashMap::with_hasher(ahash::RandomState::new());
            let mut rows = Vec::new();
            for idx in 0..4usize {
                let comp = format!("rank:0:field.{idx}");
                let rk = ReplicaKey {
                    location: Location {
                        endpoint: "10.0.0.1:41001".into(),
                        epoch: 100,
                        pool: format!("checkpoint:0:hash:{idx}"),
                        storage: StorageMedium::Host { numa: None, pinned: false },
                    },
                    layout: "seq-fields".into(),
                };
                // Notice: NO `register_aligned_pool_group` -> `pool_group == 0`.
                let hdr = writer.resolve_native_header(&rk, &mut local_headers).unwrap();
                assert_eq!(hdr.pool_group, 0);
                rows.push((
                    mk_page(&comp, 99),
                    DirectoryDescriptor::Native(NativeDescriptor {
                        header: hdr,
                        generation: 1,
                        slot: 0,
                        bytes: 4096,
                    }),
                ));
            }
            writer.queue_directory_owned(rows.clone(), true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}

            let gpage_keys: Vec<String> = redis::cmd("KEYS").arg("*:gpage:*").query(&mut server.raw()).unwrap();
            assert!(gpage_keys.is_empty(), "unaligned pools (pool_group=0) must not create :gpage: keys: {gpage_keys:?}");

            // Withdraw ONLY component 0 (simulating independent per-pool eviction).
            writer.queue_directory_owned(vec![rows[0].clone()], false).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}

            let pages: Vec<PageIdentity> = rows.iter().map(|(p, _)| p.clone()).collect();
            let found = reader.query_directory_uncached(&pages).await.unwrap();
            assert!(found[0].is_empty(), "withdrawn unaligned component must vanish immediately");
            assert_eq!(found[1].len(), 1, "surviving unaligned component must remain visible");
            assert_eq!(found[2].len(), 1);
            assert_eq!(found[3].len(), 1);
        });
    }

    #[test]
    fn single_and_wire_withdraw_remove_catalog_interned_short_id_descriptors() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::metadata::ReplicaMetadata;
            use crate::global_param::local_transport::LocalTransport;
            use crate::Transport;
            use crate::memory::{Location, StorageMedium};
            let server = fixture::Server::new();
            let writer = RedisMetadata::new(&server.url, "wire-withdraw-cat", 2, Duration::from_secs(2)).unwrap();
            let reader = RedisMetadata::new(&server.url, "wire-withdraw-cat", 2, Duration::from_secs(2)).unwrap();
            writer.set_matching(MatchingConfig::default()).unwrap();
            reader.set_matching(MatchingConfig::default()).unwrap();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "ckpt".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: pid,
            };
            let transport = LocalTransport::for_endpoint("10.0.0.1:41001", 100).unwrap();
            let mk_key = |idx: usize| ReplicaKey {
                location: Location {
                    endpoint: "10.0.0.1:41001".into(),
                    epoch: 100,
                    pool: format!("checkpoint:0:hash:{idx}"),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
                layout: "ml-d-0000".into(),
            };
            let p0 = mk_page("rank:0:c0", 1);
            let p1 = mk_page("rank:0:c1", 2);
            let p2 = mk_page("rank:0:c2", 3);
            let k0 = mk_key(0);
            let k1 = mk_key(1);
            let k2 = mk_key(2);
            for key in [&k0, &k1, &k2] {
                transport.register_location(key.location.clone(), 2, 4096).unwrap();
            }
            let a0 = transport.allocate_replica(&k0.location, 4096).unwrap();
            let a1 = transport.allocate_replica(&k1.location, 4096).unwrap();
            let a2 = transport.allocate_replica(&k2.location, 4096).unwrap();
            ReplicaMetadata::publish(&writer, &p0, &k0, &a0).await.unwrap();
            ReplicaMetadata::publish(&writer, &p1, &k1, &a1).await.unwrap();
            ReplicaMetadata::publish(&writer, &p2, &k2, &a2).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            let p0_key = writer.page_keys(&p0).unwrap()[2].clone();
            let p0_fields: std::collections::BTreeMap<String, String> =
                redis::cmd("HGETALL").arg(&p0_key).query(&mut server.raw()).unwrap();
            assert!(p0_fields.keys().any(|k| k.starts_with("r_")), "expected catalog short ID on publish: {p0_fields:?}");
            ReplicaMetadata::withdraw(&writer, &p0, &k0, &a0).await.unwrap();
            let r1 = PublishedReplica::from_allocation(&k1, &a1).unwrap();
            writer.withdraw_batch(&[(p1.clone(), vec![r1])]).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            let r2 = PublishedReplica::from_allocation(&k2, &a2).unwrap();
            writer.discard_failed_directory(&[(p2.clone(), r2)]).await.unwrap();
            let found = reader.query_directory_uncached(&[p0, p1, p2]).await.unwrap();
            assert!(found[0].is_empty(), "single ReplicaMetadata::withdraw must delete r_* short ID");
            assert!(found[1].is_empty(), "Wire withdraw_batch must delete r_* short ID");
            assert!(found[2].is_empty(), "Wire discard_failed_directory must delete r_* short ID");
        });
    }

    #[test]
    fn local_pending_publish_does_not_mask_remote_peer_from_query_directory() {
        omni_native_runtime::task::block_on(async {
            let server = fixture::Server::new();
            let remote = RedisMetadata::new(&server.url, "local-pending-peer", 2, Duration::from_secs(2)).unwrap();
            let local = RedisMetadata::new(&server.url, "local-pending-peer", 2, Duration::from_secs(2)).unwrap();
            remote.set_matching(MatchingConfig::default()).unwrap();
            local.set_matching(MatchingConfig::default()).unwrap();
            let page = PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "layer.0.k".into(),
                page_id: 7,
            };
            let remote_row = PublishedReplica {
                id: "remote-provider-row".into(),
                provider: "10.0.0.1:41001".into(),
                epoch: "1".into(),
                layout: "ml-d-0000".into(),
                generation: "1".into(),
                slot: "0".into(),
                bytes: "4096".into(),
                state: "ready".into(),
            };
            let local_row = PublishedReplica {
                id: "local-provider-row".into(),
                provider: "10.0.0.2:41002".into(),
                epoch: "2".into(),
                layout: "ml-d-0000".into(),
                generation: "1".into(),
                slot: "0".into(),
                bytes: "4096".into(),
                state: "ready".into(),
            };
            remote.queue_directory(&[(page.clone(), remote_row.clone())], true).await.unwrap();
            while remote.sync_directory_updates().await.unwrap() {}

            // Local MM queues its own incoming publication before mark_ready() runs.
            // query_directory must still load the remote peer from Redis rather than
            // returning only the locally queued self-MM row.
            local.queue_directory(&[(page.clone(), local_row.clone())], true).await.unwrap();
            let discovered = local.query_directory(&[page.clone()]).await.unwrap();
            assert_eq!(discovered.len(), 1);
            assert!(
                discovered[0].contains(&remote_row),
                "query_directory must fetch remote peer even when local publish is pending: {:?}",
                discovered[0]
            );
            assert!(discovered[0].contains(&local_row));
        });
    }

    #[test]
    fn aligned_group_withdraw_after_partial_cache_eviction_deletes_gpage_atomically() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::replicas::{Location, ReplicaKey, StorageMedium};
            let server = fixture::Server::new();
            let writer = RedisMetadata::new(&server.url, "aligned-partial-evict", 2, Duration::from_secs(2)).unwrap();
            // Small cache (6 entries) forces partial component eviction across 8 logical pages x 4 layers.
            writer
                .set_matching(MatchingConfig {
                    max_cached_pages: 6,
                    max_pending_announcements: Some(1024),
                    ..Default::default()
                })
                .unwrap();
            let reader = RedisMetadata::new(&server.url, "aligned-partial-evict", 2, Duration::from_secs(2)).unwrap();
            reader.set_matching(MatchingConfig::default()).unwrap();

            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: pid,
            };
            let locs: Vec<Location> = (0..4usize)
                .map(|layer| Location {
                    endpoint: "10.0.0.5:41005".into(),
                    epoch: 77,
                    pool: format!("host-{layer}"),
                    storage: StorageMedium::Host { numa: None, pinned: true },
                })
                .collect();
            writer.register_aligned_pool_group(&locs);
            let p0 = mk_page("layer.0.k", 1);
            writer.configure(&p0, vec!["ml-h".into()], vec![vec!["ml-h".into()]]).await.unwrap();
            writer.heartbeat(&p0, "10.0.0.5:41005", 77, 60_000).await.unwrap();

            let mut local_headers = HashMap::with_hasher(ahash::RandomState::new());
            let mut mk_rows = |pid: u64, generation: u64, slot: u64| -> Vec<(PageIdentity, DirectoryDescriptor)> {
                locs.iter()
                    .enumerate()
                    .map(|(layer, loc)| {
                        let rk = ReplicaKey { location: loc.clone(), layout: "ml-h".into() };
                        let hdr = writer.resolve_native_header(&rk, &mut local_headers).unwrap();
                        (
                            mk_page(&format!("layer.{layer}.k"), pid),
                            DirectoryDescriptor::Native(NativeDescriptor {
                                header: hdr,
                                generation,
                                slot,
                                bytes: 4096,
                            }),
                        )
                    })
                    .collect()
            };

            // Publish page 1 (gen=1) and flush to Redis.
            let rows_p1_g1 = mk_rows(1, 1, 0);
            writer.queue_directory_owned(rows_p1_g1.clone(), true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}

            // Publish pages 2..=5 so page 1's components get partially evicted from the 6-entry advisory cache.
            for pid in 2..=5u64 {
                writer.queue_directory_owned(mk_rows(pid, 1, pid), true).await.unwrap();
            }
            while writer.sync_directory_updates().await.unwrap() {}

            // Simulate stale older cached Wire descriptor (gen=1) on layer.0 while layer.1..3 were evicted,
            // then publish page 1 at gen=2, flush, and immediately withdraw gen=2.
            let rows_p1_g2 = mk_rows(1, 2, 0);
            writer.queue_directory_owned(rows_p1_g2.clone(), true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            // Seed an older Wire row on layer.0 in the local cache to mimic stale refresh before withdrawal.
            {
                let mut state = writer.directory.write();
                let p = Arc::new(mk_page("layer.0.k", 1));
                let old_wire = rows_p1_g1[0].1.materialize();
                state.records.entry(p).or_default().insert(DirectoryRow {
                    descriptor: DirectoryDescriptor::wire(old_wire),
                    pending: None,
                    ever_in_redis: true,
                    dirty_seq: 0,
                });
            }
            // Withdraw gen=2: ALL 4 layers must stay grouped with the exact same gid so `:gpage:1` is deleted!
            writer.queue_directory_owned(rows_p1_g2, false).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}

            let found = reader.query_directory_uncached(&[mk_page("layer.0.k", 1), mk_page("layer.3.k", 1)]).await.unwrap();
            assert!(found[0].is_empty(), "layer 0 must be cleanly withdrawn from :gpage:1, got {:?}", found[0]);
            assert!(found[1].is_empty(), "layer 3 must be cleanly withdrawn from :gpage:1, got {:?}", found[1]);
            let gpage1_exists: i64 = redis::cmd("EXISTS")
                .arg(RedisMetadata::group_page_key(
                    writer.resource_keys(&p0).unwrap()[0].trim_end_matches(":config"),
                    1,
                ))
                .query(&mut server.raw())
                .unwrap();
            assert_eq!(gpage1_exists, 0, "empty :gpage:1 key must be completely deleted after aligned withdrawal");

            // Now publish page 2 at gen=2, keep ONLY layer 0 cached at gen=2 (evicting layers 1..3),
            // then submit a stale gen=1 withdrawal for page 2: ALL 4 layers must be atomically skipped
            // so ZERO partial-member gids are ever registered into `:rgroups`!
            let rows_p2_g2 = mk_rows(2, 2, 1);
            writer.queue_directory_owned(rows_p2_g2, true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            {
                let mut state = writer.directory.write();
                for layer in 1..4usize {
                    let p = mk_page(&format!("layer.{layer}.k"), 2);
                    state.cached.swap_remove(&p);
                    state.records.remove(&p);
                }
            }
            let stale_p2_g1 = mk_rows(2, 1, 1);
            writer.queue_directory_owned(stale_p2_g1, false).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            let prefix = writer.resource_keys(&p0).unwrap()[0].trim_end_matches(":config").to_owned();
            let rgroups: std::collections::BTreeMap<String, String> = redis::cmd("HGETALL")
                .arg(RedisMetadata::group_catalog_key(&prefix))
                .query(&mut server.raw())
                .unwrap();
            assert_eq!(rgroups.len(), 1, "stale partial-cache withdrawal must never register a subset gid: {rgroups:?}");

            // Multi-device TP2 aligned group (Device 0 + Device 1 bound into ONE pool_group):
            // per-device buckets (4 layers each) must BOTH collapse into `:gpage:` with ZERO `:page:` keys!
            let mut tp2_locs = Vec::new();
            for dev in [0u32, 1u32] {
                for layer in 0..4usize {
                    tp2_locs.push(Location {
                        endpoint: "10.0.0.5:41005".into(),
                        epoch: 77,
                        pool: format!("gpu{dev}-l{layer}"),
                        storage: StorageMedium::Device { device: dev },
                    });
                }
            }
            writer.register_aligned_pool_group(&tp2_locs);
            let mut tp2_rows = Vec::new();
            for (idx, loc) in tp2_locs.iter().enumerate() {
                let layer = idx % 4;
                let rk = ReplicaKey { location: loc.clone(), layout: "ml-h".into() };
                let hdr = writer.resolve_native_header(&rk, &mut local_headers).unwrap();
                tp2_rows.push((
                    mk_page(&format!("layer.{layer}.k"), 9),
                    DirectoryDescriptor::Native(NativeDescriptor { header: hdr, generation: 1, slot: 3, bytes: 4096 }),
                ));
            }
            writer.queue_directory_owned(tp2_rows, true).await.unwrap();
            while writer.sync_directory_updates().await.unwrap() {}
            let legacy_keys: Vec<String> = redis::cmd("KEYS").arg("*:page:*").query(&mut server.raw()).unwrap();
            assert!(legacy_keys.is_empty(), "TP2 multi-device aligned group must not emit legacy :page: keys: {legacy_keys:?}");
            let rgroups_after: std::collections::BTreeMap<String, String> = redis::cmd("HGETALL")
                .arg(RedisMetadata::group_catalog_key(&prefix))
                .query(&mut server.raw())
                .unwrap();
            assert_eq!(rgroups_after.len(), 3, "expected 1 host + 2 per-device TP2 canonical gids: {rgroups_after:?}");
        });
    }

    #[test]
    fn bucketed_group_directory_roundtrips_high_u64_strict_leases_withdraw_cleanup_and_cuts_memory() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::replicas::{Location, ReplicaKey, StorageMedium};
            let server = fixture::Server::new();
            let writer0 = RedisMetadata::new(&server.url, "gbucket-ns", 4, Duration::from_secs(5)).unwrap();
            writer0.set_matching(MatchingConfig::default()).unwrap();
            writer0.set_group_bucket_count(16).unwrap();
            let writer1 = RedisMetadata::new(&server.url, "gbucket-ns", 4, Duration::from_secs(5)).unwrap();
            writer1.set_matching(MatchingConfig::default()).unwrap();
            writer1.set_group_bucket_count(16).unwrap();
            // Fresh reader without explicit bucket count override discovers `__buckets` automatically from `:rgroups`.
            let reader = RedisMetadata::new(&server.url, "gbucket-ns", 4, Duration::from_secs(5)).unwrap();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "v1".into(),
                schema: "mla".into(),
                component: comp.into(),
                page_id: pid,
            };
            let p0 = mk_page("layer.0.k", 1);
            writer0.configure(&p0, vec!["ml-d-0".into()], vec![vec!["ml-d-0".into()]]).await.unwrap();
            writer0.heartbeat(&p0, "10.0.1.1:41001", 100, 60_000).await.unwrap();
            writer1.heartbeat(&p0, "10.0.1.2:41002", 200, 60_000).await.unwrap();

            let mut locs0 = Vec::new();
            let mut locs1 = Vec::new();
            for layer in 0..8usize {
                locs0.push(Location {
                    endpoint: "10.0.1.1:41001".into(),
                    epoch: 100,
                    pool: format!("m0-l{layer}"),
                    storage: StorageMedium::Device { device: 0 },
                });
                locs1.push(Location {
                    endpoint: "10.0.1.2:41002".into(),
                    epoch: 200,
                    pool: format!("m1-l{layer}"),
                    storage: StorageMedium::Device { device: 0 },
                });
            }
            writer0.register_aligned_pool_group(&locs0);
            writer1.register_aligned_pool_group(&locs1);

            // Include full u64 page_id and generation > 2^53 to verify exact bit preservation.
            let test_pids = [1u64, 2, 17, 33, 999999, (1u64 << 55) + 7, u64::MAX - 3, u64::MAX];
            let high_gen = (1u64 << 56) + 12345;
            let mut local_headers0 = HashMap::with_hasher(ahash::RandomState::new());
            let mut local_headers1 = HashMap::with_hasher(ahash::RandomState::new());
            let mut rows0 = Vec::new();
            let mut rows1 = Vec::new();
            for (idx, &pid) in test_pids.iter().enumerate() {
                for layer in 0..8usize {
                    let comp = format!("layer.{layer}.k");
                    let rk0 = ReplicaKey { location: locs0[layer].clone(), layout: "ml-d-0".into() };
                    let hdr0 = writer0.resolve_native_header(&rk0, &mut local_headers0).unwrap();
                    rows0.push((
                        mk_page(&comp, pid),
                        DirectoryDescriptor::Native(NativeDescriptor {
                            header: hdr0,
                            generation: if idx == 0 { high_gen } else { 5 + idx as u64 },
                            slot: 100 + idx as u64,
                            bytes: 73728,
                        }),
                    ));
                    let rk1 = ReplicaKey { location: locs1[layer].clone(), layout: "ml-d-0".into() };
                    let hdr1 = writer1.resolve_native_header(&rk1, &mut local_headers1).unwrap();
                    rows1.push((
                        mk_page(&comp, pid),
                        DirectoryDescriptor::Native(NativeDescriptor {
                            header: hdr1,
                            generation: 10 + idx as u64,
                            slot: 200 + idx as u64,
                            bytes: 73728,
                        }),
                    ));
                }
            }
            writer0.queue_directory_owned(rows0.clone(), true).await.unwrap();
            while writer0.sync_directory_updates().await.unwrap() {}
            writer1.queue_directory_owned(rows1.clone(), true).await.unwrap();
            while writer1.sync_directory_updates().await.unwrap() {}

            let legacy_keys: Vec<String> = redis::cmd("KEYS").arg("*:page:*").query(&mut server.raw()).unwrap();
            let gpage_keys: Vec<String> = redis::cmd("KEYS").arg("*:gpage:*").query(&mut server.raw()).unwrap();
            let gbucket_keys: Vec<String> = redis::cmd("KEYS").arg("*:gb:*").query(&mut server.raw()).unwrap();
            assert!(legacy_keys.is_empty(), "bucketed mode must not emit :page: keys");
            assert!(gpage_keys.is_empty(), "bucketed mode must not emit :gpage: keys");
            assert!(!gbucket_keys.is_empty() && gbucket_keys.len() <= 16);

            // Verify compact v2 `:rgroups` template format is significantly smaller than full base64 member list.
            let prefix = writer0.resource_keys(&p0).unwrap()[0].trim_end_matches(":config").to_owned();
            let rgroups: std::collections::BTreeMap<String, String> = redis::cmd("HGETALL")
                .arg(RedisMetadata::group_catalog_key(&prefix))
                .query(&mut server.raw())
                .unwrap();
            assert_eq!(rgroups.get("__buckets").map(String::as_str), Some("16"));
            let spec_entry = rgroups.iter().find(|(k, _)| k.starts_with("g_")).unwrap().1;
            assert!(spec_entry.contains("\"v\":2"), "expected compact v2 rgroup spec: {spec_entry}");
            assert!(spec_entry.len() < 600, "compact 8-layer spec should be <600B, got {}B", spec_entry.len());

            // Fresh reader auto-discovers bucket count and recovers every replica including full u64 page_id and >2^53 generation.
            let query_pages: Vec<PageIdentity> = test_pids.iter().map(|&pid| mk_page("layer.3.k", pid)).collect();
            let found = reader.query_ready_batch(&query_pages).await.unwrap();
            assert_eq!(found.len(), test_pids.len());
            for (idx, rows) in found.iter().enumerate() {
                assert_eq!(rows.len(), 2, "page idx {idx} must return both providers");
                let expected_gen0 = if idx == 0 { high_gen.to_string() } else { (5 + idx as u64).to_string() };
                assert!(rows.iter().any(|r| r.provider == "10.0.1.1:41001" && r.generation == expected_gen0 && r.slot == (100 + idx).to_string()));
                assert!(rows.iter().any(|r| r.provider == "10.0.1.2:41002" && r.generation == (10 + idx).to_string() && r.slot == (200 + idx).to_string()));
            }

            // confirm_published_row works against bucketed `:gb:` entries.
            reader.confirm_published_row(&rows0[0].0, &rows0[0].1.materialize()).await.unwrap();

            // strict.lua atomic checkpoint lease + content retention + release work transparently against `:gb:` entries.
            let strict_descriptors: Vec<Arc<JointDescriptor>> = (0..8usize)
                .map(|layer| Arc::new(JointDescriptor {
                    page: rows0[layer].0.clone(),
                    row: rows0[layer].1.materialize(),
                }))
                .collect();
            let groups = writer0.groups(&strict_descriptors, "00112233445566778899aabbccddeeff").unwrap();
            let retained_pages: Vec<PageIdentity> = strict_descriptors.iter().map(|d| d.page.clone()).collect();
            let retained = writer0.content_groups(&retained_pages, "ffeeddccbbaa99887766554433221100").unwrap();
            writer0.session_command(
                "dfv2:{gbucket-ns}:ckpt:s1",
                "commit",
                None,
                Some(r#"{"v":1}"#),
                session_publication::SessionEffects {
                    acquire: &groups,
                    release: &groups,
                    retain: &retained,
                    ..Default::default()
                },
            ).await.unwrap();
            let snap_groups = reader.groups(&strict_descriptors, "11223344556677889900aabbccddeeff").unwrap();
            reader.session_command(
                "dfv2:{gbucket-ns}:ckpt:s1",
                "snapshot",
                Some(r#"{"v":1}"#),
                None,
                session_publication::SessionEffects {
                    acquire: &snap_groups,
                    ..Default::default()
                },
            ).await.unwrap();
            reader.session_command(
                "dfv2:{gbucket-ns}:ckpt:s1",
                "release",
                Some(r#"{"v":1}"#),
                None,
                session_publication::SessionEffects {
                    release: &snap_groups,
                    release_content: &retained,
                    ..Default::default()
                },
            ).await.unwrap();

            // Stale lower generation publish must not overwrite higher generation.
            let mut stale_rows = Vec::new();
            for layer in 0..8usize {
                let comp = format!("layer.{layer}.k");
                let rk0 = ReplicaKey { location: locs0[layer].clone(), layout: "ml-d-0".into() };
                let hdr0 = writer0.resolve_native_header(&rk0, &mut local_headers0).unwrap();
                stale_rows.push((
                    mk_page(&comp, test_pids[0]),
                    DirectoryDescriptor::Native(NativeDescriptor {
                        header: hdr0,
                        generation: 1,
                        slot: 999,
                        bytes: 73728,
                    }),
                ));
            }
            writer0.queue_directory_owned(stale_rows, true).await.unwrap();
            while writer0.sync_directory_updates().await.unwrap() {}
            let after_stale = reader.query_directory_uncached(&[mk_page("layer.0.k", test_pids[0])]).await.unwrap();
            assert!(after_stale[0].iter().any(|r| r.provider == "10.0.1.1:41001" && r.generation == high_gen.to_string()));

            // Exact withdrawal removes only writer0's entry on page 0 while preserving writer1.
            let withdraw_p0: Vec<_> = rows0.iter().filter(|(p, _)| p.page_id == test_pids[0]).cloned().collect();
            writer0.queue_directory_owned(withdraw_p0, false).await.unwrap();
            while writer0.sync_directory_updates().await.unwrap() {}
            let after_w0 = reader.query_directory_uncached(&[mk_page("layer.0.k", test_pids[0])]).await.unwrap();
            assert_eq!(after_w0[0].len(), 1);
            assert_eq!(after_w0[0][0].provider, "10.0.1.2:41002");

            // Dead-provider sweep removes expired writer0 from remaining buckets while keeping writer1 alive.
            let live_key = writer0.resource_keys(&p0).unwrap()[1].clone();
            redis::cmd("HSET")
                .arg(&live_key)
                .arg("10.0.1.1:41001")
                .arg(r#"{"epoch":"100","expires":0}"#)
                .query::<()>(&mut server.raw())
                .unwrap();
            let mut cursor = 0u64;
            let mut total_removed = 0u64;
            loop {
                let step = reader.sweep_namespace_step(cursor, 1).await.unwrap();
                assert_eq!(step.failures, 0);
                total_removed += step.cleanup.removed;
                cursor = step.cursor;
                if cursor == 0 { break; }
            }
            assert_eq!(total_removed, (test_pids.len() - 1) as u64, "all remaining dead writer0 entries must be swept");
            for &pid in &test_pids {
                let res = reader.query_directory_uncached(&[mk_page("layer.0.k", pid)]).await.unwrap();
                assert_eq!(res[0].len(), 1);
                assert_eq!(res[0][0].provider, "10.0.1.2:41002");
            }

            // Expiring writer1 as well sweeps all `:gb:*` keys completely to zero.
            redis::cmd("HSET")
                .arg(&live_key)
                .arg("10.0.1.2:41002")
                .arg(r#"{"epoch":"200","expires":0}"#)
                .query::<()>(&mut server.raw())
                .unwrap();
            let mut cursor = 0u64;
            loop {
                let step = reader.sweep_namespace_step(cursor, 1).await.unwrap();
                assert_eq!(step.failures, 0);
                cursor = step.cursor;
                if cursor == 0 { break; }
            }
            let leftover_gb: Vec<String> = redis::cmd("KEYS").arg("*:gb:*").query(&mut server.raw()).unwrap();
            assert!(leftover_gb.is_empty(), "all empty :gb: keys must be deleted after sweep: {leftover_gb:?}");
        });
    }

    #[test]
    fn macro_page_end_to_end_sub_macro_local_publish_dynamic_pull_refcount_eviction_and_session_credit() {
        use crate::global_param::local_transport::LocalTransport;
        use crate::global_param::metadata::redis::PrefixAffinityQuery;
        use crate::global_param::replicas::{macro_page::MacroPagePolicy, ReplicaStore};
        use crate::memory::{Location, StorageMedium};
        use crate::transport::Transport;
        use std::collections::{BTreeMap, HashSet};

        omni_native_runtime::task::block_on(async {
            let server = fixture::Server::new();
            let p1_meta = Arc::new(RedisMetadata::new(&server.url, "macro-e2e", 2, Duration::from_secs(5)).unwrap());
            p1_meta.set_group_bucket_count(16).unwrap();
            let router_meta = Arc::new(RedisMetadata::new(&server.url, "macro-e2e", 2, Duration::from_secs(5)).unwrap());
            router_meta.set_group_bucket_count(16).unwrap();

            let p1_transport = Arc::new(LocalTransport::for_endpoint("10.0.10.1:41001", 10).unwrap());
            let p1_k = Location {
                endpoint: "10.0.10.1:41001".into(),
                epoch: 10,
                pool: "p1-k".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let p1_v = Location {
                endpoint: "10.0.10.1:41001".into(),
                epoch: 10,
                pool: "p1-v".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            p1_transport.register_location(p1_k.clone(), 64, 8).unwrap();
            p1_transport.register_location(p1_v.clone(), 64, 8).unwrap();
            p1_transport.bind_aligned_group(&[p1_k.clone(), p1_v.clone()]).unwrap();
            p1_meta.register_aligned_pool_group(&[p1_k.clone(), p1_v.clone()]);

            let p1_store = Arc::new(ReplicaStore::with_metadata(p1_transport.clone(), Some(p1_meta.clone())));
            // Configure 4 fine pages per logical macro page (e.g. 8K = 64*128 scaled to 4 for test).
            p1_store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());

            let rk_k = ReplicaKey { location: p1_k.clone(), layout: "tp1".into() };
            let rk_v = ReplicaKey { location: p1_v.clone(), layout: "tp1".into() };
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv_cache".into(),
                revision: "v1".into(),
                schema: "native-paged-v2".into(),
                component: comp.into(),
                page_id: pid,
            };
            p1_meta
                .configure(&mk_page("layer.0.k", 1), vec!["tp1".into()], vec![vec!["tp1".into()]])
                .await
                .unwrap();
            p1_meta
                .heartbeat(&mk_page("layer.0.k", 1), "10.0.10.1:41001", 10, 60_000)
                .await
                .unwrap();

            let mut raw = server.raw();

            // 1. Sub-macro prompt (3 fine pages < 4): stored locally, ZERO Redis keys written!
            let short_allocs = p1_transport
                .allocate_aligned_group(&[(p1_k.clone(), 8, 3), (p1_v.clone(), 8, 3)])
                .unwrap();
            let mut short_rows = Vec::new();
            for i in 0..3usize {
                let pid = (i + 1) as u64;
                let _ = p1_transport.write_replica(&short_allocs[0][i], &[pid as u8; 8]);
                let _ = p1_transport.write_replica(&short_allocs[1][i], &[pid as u8 + 100; 8]);
                short_rows.push((mk_page("layer.0.k", pid), rk_k.clone(), short_allocs[0][i].clone()));
                short_rows.push((mk_page("layer.0.v", pid), rk_v.clone(), short_allocs[1][i].clone()));
            }
            drop(
                p1_store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &short_rows,
                        &[1, 2, 3],
                        None,
                        None,
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            while p1_meta.sync_directory_updates().await.unwrap() {}
            let gb_after_short: Vec<String> = redis::cmd("KEYS").arg("*:gb:*").query(&mut raw).unwrap();
            assert!(gb_after_short.is_empty(), "sub-macro prompt (<4 fine pages) must NOT publish to Redis");
            assert!(p1_store.acquire(&mk_page("layer.0.k", 1), &rk_k).is_ok(), "sub-macro fine pages remain locally cached");

            // 2. Turn 2 extends [1,2,3] -> [1,2,3,4,5,6] (6 fine pages = 1 complete macro block [1..=4] + 2-page tail [5,6]).
            //    ONLY boundary page_id=4 is published to Redis `:gb:`!
            let ext_allocs = p1_transport
                .allocate_aligned_group(&[(p1_k.clone(), 8, 3), (p1_v.clone(), 8, 3)])
                .unwrap();
            let mut ext_rows = Vec::new();
            for i in 0..3usize {
                let pid = (i + 4) as u64;
                let _ = p1_transport.write_replica(&ext_allocs[0][i], &[pid as u8; 8]);
                let _ = p1_transport.write_replica(&ext_allocs[1][i], &[pid as u8 + 100; 8]);
                ext_rows.push((mk_page("layer.0.k", pid), rk_k.clone(), ext_allocs[0][i].clone()));
                ext_rows.push((mk_page("layer.0.v", pid), rk_v.clone(), ext_allocs[1][i].clone()));
            }
            drop(
                p1_store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &ext_rows,
                        &[1, 2, 3, 4, 5, 6],
                        None,
                        None,
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            while p1_meta.sync_directory_updates().await.unwrap() {}
            let gb_keys: Vec<String> = redis::cmd("KEYS").arg("*:gb:*").query(&mut raw).unwrap();
            let mut total_gb_fields = 0u64;
            for k in &gb_keys {
                let n: u64 = redis::cmd("HLEN").arg(k).query(&mut raw).unwrap();
                total_gb_fields += n;
            }
            assert_eq!(total_gb_fields, 1, "only the single boundary macro_page_id=4 must be published to Redis :gb:");

            // 3. Sibling Request B shares prefix [1, 2] and diverges on [13, 14] -> mounts Macro B (boundary=14).
            let b_allocs = p1_transport
                .allocate_aligned_group(&[(p1_k.clone(), 8, 2), (p1_v.clone(), 8, 2)])
                .unwrap();
            let b_rows = vec![
                (mk_page("layer.0.k", 13), rk_k.clone(), b_allocs[0][0].clone()),
                (mk_page("layer.0.v", 13), rk_v.clone(), b_allocs[1][0].clone()),
                (mk_page("layer.0.k", 14), rk_k.clone(), b_allocs[0][1].clone()),
                (mk_page("layer.0.v", 14), rk_v.clone(), b_allocs[1][1].clone()),
            ];
            drop(
                p1_store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &b_rows,
                        &[1, 2, 13, 14],
                        None,
                        None,
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            while p1_meta.sync_directory_updates().await.unwrap() {}

            // 4. Dynamic source-side fine-page export: caller discovers macro boundary=4
            //    from Redis, projects dynamic `generation="0", slot="0"` onto fine pages
            //    [1, 2, 3, 4], and source MM resolves exact local allocations!
            let boundary_hit = router_meta
                .query_directory_uncached(&[mk_page("layer.0.k", 4)])
                .await
                .unwrap();
            assert_eq!(boundary_hit[0].len(), 1);
            let mut dyn_desc = boundary_hit[0][0].clone();
            dyn_desc.generation = "0".into();
            dyn_desc.slot = "0".into();
            let dynamic_req: Vec<_> = (1..=4u64)
                .map(|pid| (mk_page("layer.0.k", pid), rk_k.clone(), dyn_desc.clone()))
                .collect();
            let acquired = p1_store
                .acquire_export_source_batch(&dynamic_req, &p1_meta)
                .await
                .unwrap();
            assert_eq!(acquired.len(), 4, "source MM must resolve all 4 fine pages locally via dynamic slot lookup");
            drop(acquired);

            // 5. Cache-aware macro + session routing credit:
            //    - Sub-macro 3000-tok prompt on session-routed ep2 gets credit min(8192, 3000) = 3000 (0 Redis RTT).
            //    - 12000-tok prompt hitting macro boundary=4 on ep1 (8192 tok) + session ep2 (8192 floor).
            let mut endpoint_roles = BTreeMap::new();
            endpoint_roles.insert("10.0.10.1:41001".into(), vec!["llm_prefill".into()]);
            endpoint_roles.insert("10.0.10.2:41002".into(), vec!["llm_prefill".into()]);
            let mut session_eps = BTreeMap::new();
            session_eps.insert("llm_prefill".into(), "10.0.10.2:41002".into());

            let sub_aff = router_meta
                .query_prefix_affinity(&PrefixAffinityQuery {
                    pages: Vec::new(),
                    page_tokens: 8192,
                    total_tokens: 3000,
                    endpoint_roles: endpoint_roles.clone(),
                    endpoint_aliases: std::collections::BTreeMap::new(),
                    top_k: 3,
                    timeout_ms: 1000,
                    session_affinity_endpoints: session_eps.clone(),
                    session_assumed_hit_tokens: 8192,
                    session_observed_tokens: std::collections::BTreeMap::new(),
                })
                .await;
            assert_eq!(sub_aff.by_role["llm_prefill"][0].endpoint, "10.0.10.2:41002");
            assert_eq!(sub_aff.by_role["llm_prefill"][0].matched_tokens, 3000);

            let macro_aff = router_meta
                .query_prefix_affinity(&PrefixAffinityQuery {
                    pages: vec![mk_page("*", 4)],
                    page_tokens: 8192,
                    total_tokens: 12000,
                    endpoint_roles,
                    endpoint_aliases: std::collections::BTreeMap::new(),
                    top_k: 3,
                    timeout_ms: 1000,
                    session_affinity_endpoints: session_eps,
                    session_assumed_hit_tokens: 8192,
                    session_observed_tokens: std::collections::BTreeMap::new(),
                })
                .await;
            assert_eq!(macro_aff.by_role["llm_prefill"].len(), 2);
            assert!(macro_aff.by_role["llm_prefill"].iter().any(|h| h.endpoint == "10.0.10.1:41001" && h.matched_tokens == 8192));
            assert!(macro_aff.by_role["llm_prefill"].iter().any(|h| h.endpoint == "10.0.10.2:41002" && h.matched_tokens == 8192));

            // 6. Macro-atomic eviction of Macro A (boundary=4):
            //    - Withdraws ONLY boundary=4 from Redis `:gb:`;
            //    - Frees ONLY private pages [3, 4];
            //    - Preserves shared prefix pages [1, 2] still mounted by Macro B (boundary=14)!
            let scope = crate::global_param::replicas::macro_page::MacroScope {
                parameter: "kv_cache".into(),
                revision: "v1".into(),
                schema: "native-paged-v2".into(),
                anchor_location: p1_k.clone(),
            };
            let freed = p1_store
                .evict_macro_block(&scope, 4, &HashSet::new(), false)
                .await
                .unwrap();
            assert_eq!(freed, 2, "evicting Macro A must free only private fine pages [3, 4]");
            while p1_meta.sync_directory_updates().await.unwrap() {}
            assert!(p1_store.acquire(&mk_page("layer.0.k", 3), &rk_k).is_err());
            assert!(p1_store.acquire(&mk_page("layer.0.k", 4), &rk_k).is_err());
            assert!(p1_store.acquire(&mk_page("layer.0.k", 1), &rk_k).is_ok(), "shared prefix page 1 must survive");
            assert!(p1_store.acquire(&mk_page("layer.0.k", 2), &rk_k).is_ok(), "shared prefix page 2 must survive");
            let after_evict = router_meta
                .query_directory_uncached(&[mk_page("layer.0.k", 4), mk_page("layer.0.k", 14)])
                .await
                .unwrap();
            assert!(after_evict[0].is_empty(), "Macro A boundary=4 must be withdrawn from Redis");
            assert_eq!(after_evict[1].len(), 1, "Macro B boundary=14 must remain intact in Redis");

            // 7. Evicting Macro B (boundary=14) frees [1, 2, 13, 14] and empties Redis `:gb:` completely!
            let freed_b = p1_store
                .evict_macro_block(&scope, 14, &HashSet::new(), false)
                .await
                .unwrap();
            assert_eq!(freed_b, 4);
            while p1_meta.sync_directory_updates().await.unwrap() {}
            let gb_final: Vec<String> = redis::cmd("KEYS").arg("*:gb:*").query(&mut raw).unwrap();
            assert!(gb_final.is_empty(), "all :gb: keys must be deleted after all macro blocks evicted");
        });
    }

    #[test]
    fn striped_dcp2_macro_page_publishes_single_boundary_and_exports_all_stripes_dynamically() {
        use crate::global_param::local_transport::LocalTransport;
        use crate::global_param::replicas::macro_page::MacroPagePolicy;
        use crate::global_param::replicas::ReplicaStore;
        use crate::memory::{Location, StorageMedium};
        use crate::service::models::PageStripe;
        use crate::transport::Transport;
        omni_native_runtime::task::block_on(async {
            let server = fixture::Server::new();
            let meta = Arc::new(RedisMetadata::new(&server.url, "macro-dcp2-e2e", 2, Duration::from_secs(5)).unwrap());
            meta.set_group_bucket_count(16).unwrap();
            let transport = Arc::new(LocalTransport::for_endpoint("10.0.10.2:41002", 10).unwrap());
            let loc_r0 = Location {
                endpoint: "10.0.10.2:41002".into(),
                epoch: 10,
                pool: "gpu_dcp0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let loc_r1 = Location {
                endpoint: "10.0.10.2:41002".into(),
                epoch: 10,
                pool: "gpu_dcp1".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(loc_r0.clone(), 8, 64).unwrap();
            transport.register_location(loc_r1.clone(), 8, 64).unwrap();
            let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), Some(meta.clone())));
            store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
            let rk_r0 = ReplicaKey { location: loc_r0.clone(), layout: "kv_full".into() };
            let rk_r1 = ReplicaKey { location: loc_r1.clone(), layout: "kv_full".into() };
            store.register_target_page_stripe(&rk_r0, PageStripe { stride: 2, first: 0 });
            store.register_target_page_stripe(&rk_r1, PageStripe { stride: 2, first: 1 });
            let mk_page = |pid: u64| PageIdentity {
                parameter: "kv_cache".into(),
                revision: "rev1".into(),
                schema: "v1".into(),
                component: "layer.0.k".into(),
                page_id: pid,
            };
            meta.configure(&mk_page(10), vec!["kv_full".into()], vec![vec!["kv_full".into()]]).await.unwrap();
            meta.heartbeat(&mk_page(10), "10.0.10.2:41002", 10, 60_000).await.unwrap();
            // DCP rank 0 owns even pages [10, 12] -> per-stripe block len = 4/2 = 2, dp_master_publish = false.
            let allocs_r0 = transport.allocate_group(&[(loc_r0.clone(), 64, 2)]).unwrap().remove(0);
            let r0_rows: Vec<_> = [10u64, 12]
                .into_iter()
                .zip(allocs_r0)
                .map(|(pid, alloc)| (mk_page(pid), rk_r0.clone(), alloc))
                .collect();
            let _l0 = store
                .adopt_completed_macro_striped_gated_with_diagnostics(
                    &r0_rows, &[10, 12], None, None, Some(2), false, || Ok(()), |_| {}, None,
                )
                .await
                .unwrap();
            // DCP rank 1 owns odd pages [11, 13] -> per-stripe block len = 2, dp_master_publish = true (owns boundary 13).
            let allocs_r1 = transport.allocate_group(&[(loc_r1.clone(), 64, 2)]).unwrap().remove(0);
            let r1_rows: Vec<_> = [11u64, 13]
                .into_iter()
                .zip(allocs_r1)
                .map(|(pid, alloc)| (mk_page(pid), rk_r1.clone(), alloc))
                .collect();
            let _l1 = store
                .adopt_completed_macro_striped_gated_with_diagnostics(
                    &r1_rows, &[11, 13], None, None, Some(2), true, || Ok(()), |_| {}, None,
                )
                .await
                .unwrap();
            while meta.sync_directory_updates().await.unwrap() {}
            // Redis must contain ONLY boundary page 13 (neither 10, 11, nor 12).
            let q = meta
                .query_directory_uncached(&[mk_page(10), mk_page(11), mk_page(12), mk_page(13)])
                .await
                .unwrap();
            assert!(q[0].is_empty() && q[1].is_empty() && q[2].is_empty());
            assert_eq!(q[3].len(), 1);
            // Remote reader projects dynamic generation="0" from boundary 13 onto ALL 4 fine pages [10..=13];
            // source MM must serve [11, 13] from gpu_dcp1 and [10, 12] from gpu_dcp0 transparently.
            let mut dyn_desc = q[3][0].clone();
            dyn_desc.generation = "0".into();
            dyn_desc.slot = "0".into();
            let req: Vec<_> = [10u64, 11, 12, 13]
                .into_iter()
                .map(|pid| (mk_page(pid), rk_r1.clone(), dyn_desc.clone()))
                .collect();
            let leases = store.acquire_export_source_batch(&req, &meta).await.unwrap();
            assert_eq!(leases.len(), 4);
            assert_eq!(leases[0].allocation().location.pool, "gpu_dcp0");
            assert_eq!(leases[1].allocation().location.pool, "gpu_dcp1");
            assert_eq!(leases[2].allocation().location.pool, "gpu_dcp0");
            assert_eq!(leases[3].allocation().location.pool, "gpu_dcp1");
        });
    }

    #[test]
    fn aligned_group_hot_cache_folds_components_and_async_refresh_tracks_peers() {
        omni_native_runtime::task::block_on(async {
            use crate::{
                global_param::{
                    local_transport::LocalTransport,
                    replicas::{Location, ReplicaKey, StorageMedium},
                },
                transport::Transport,
            };
            let server = fixture::Server::new();
            let writer1 = RedisMetadata::new(&server.url, "group-hot-cache", 2, Duration::from_secs(2)).unwrap();
            let writer2 = RedisMetadata::new(&server.url, "group-hot-cache", 2, Duration::from_secs(2)).unwrap();
            let reader = RedisMetadata::new(&server.url, "group-hot-cache", 2, Duration::from_secs(2)).unwrap();
            writer1.set_matching(MatchingConfig::default()).unwrap();
            writer2.set_matching(MatchingConfig::default()).unwrap();
            reader.set_matching(MatchingConfig::default()).unwrap();

            let comps: Vec<String> = (0..8).map(|i| format!("layer.{i}.kv")).collect();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: pid,
            };
            let mk_locs = |endpoint: &str, epoch: u64| -> Vec<Location> {
                (0..8usize)
                    .map(|layer| Location {
                        endpoint: endpoint.into(),
                        epoch,
                        pool: format!("host-{layer}"),
                        storage: StorageMedium::Host { numa: None, pinned: false },
                    })
                    .collect()
            };
            let locs1 = mk_locs("10.0.1.1:41001", 11);
            let locs2 = mk_locs("10.0.1.2:41002", 22);
            writer1.register_aligned_pool_group(&locs1);
            writer2.register_aligned_pool_group(&locs2);
            let sample = mk_page(&comps[0], 100);
            writer1.configure(&sample, vec!["tp1".into()], vec![vec!["tp1".into()]]).await.unwrap();
            writer1.heartbeat(&sample, "10.0.1.1:41001", 11, 60_000).await.unwrap();
            writer2.heartbeat(&sample, "10.0.1.2:41002", 22, 60_000).await.unwrap();

            let build_group = |locs: &[Location], pid: u64| {
                let transport = LocalTransport::for_endpoint(&locs[0].endpoint, locs[0].epoch).unwrap();
                for loc in locs {
                    transport.register_location(loc.clone(), 4, 64).unwrap();
                }
                let group_locs: Vec<_> = locs.iter().map(|l| (l.clone(), 64usize, 1usize)).collect();
                let allocs: Vec<_> = transport
                    .allocate_aligned_group(&group_locs)
                    .unwrap()
                    .into_iter()
                    .map(|mut v| v.remove(0))
                    .collect();
                let pages: Vec<PageIdentity> = comps.iter().map(|c| mk_page(c, pid)).collect();
                let items: Vec<(PageIdentity, ReplicaKey, Allocation)> = pages
                    .iter()
                    .zip(locs)
                    .zip(allocs)
                    .map(|((p, loc), alloc)| {
                        let rk = ReplicaKey { layout: "tp1".into(), location: loc.clone() };
                        (p.clone(), rk, alloc)
                    })
                    .collect();
                (pages, items)
            };

            // Writer1 publishes logical page 100 across 8 aligned components.
            let (pages100, items1) = build_group(&locs1, 100);
            <RedisMetadata as ReplicaMetadata>::publish_batch(&writer1, &items1).await.unwrap();
            while writer1.sync_directory_updates().await.unwrap() {}

            // Cold miss page 999 must NOT pollute `refresh` or `group_cached`.
            let miss_pages: Vec<PageIdentity> = comps.iter().map(|c| mk_page(c, 999)).collect();
            let miss_res = reader.query_directory(&miss_pages).await.unwrap();
            assert!(miss_res.iter().all(Vec::is_empty));
            {
                let state = reader.directory.read();
                assert!(state.refresh.is_empty(), "empty cold misses must not pollute background refresh");
                assert!(state.group_cached.is_empty());
            }

            // First read of page 100 (even just 2 components) warms ONE compact
            // group_records entry covering all 8 components without exploding `state.cached`.
            let hit_initial = reader.query_directory(&pages100[..2]).await.unwrap();
            assert_eq!(hit_initial[0].len(), 1);
            assert_eq!(hit_initial[0][0].provider, "10.0.1.1:41001");
            {
                let state = reader.directory.read();
                assert_eq!(state.group_cached.len(), 1, "all 8 components collapse into 1 logical group cache entry");
                assert!(state.cached.is_empty(), "aligned group hit must not explode into per-component cached records");
                assert!(state.refresh.is_empty(), "aligned group hit refreshes via group_cached, not per-component refresh");
            }

            // Querying remaining 6 components hits local `group_records` with ZERO Redis round trips:
            // prove it by publishing writer2 to Redis without refreshing reader yet; reader must
            // still see only writer1 from its local group hot cache across all 8 components!
            let (_, items2) = build_group(&locs2, 100);
            <RedisMetadata as ReplicaMetadata>::publish_batch(&writer2, &items2).await.unwrap();
            while writer2.sync_directory_updates().await.unwrap() {}

            let all_cached = reader.query_directory(&pages100).await.unwrap();
            assert_eq!(all_cached.len(), 8);
            for rows in &all_cached {
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].provider, "10.0.1.1:41001");
            }

            // Background async refresh pulls the logical page in one batched EVALSHA
            // and picks up writer2 automatically across all 8 components!
            reader.refresh_directory().await.unwrap();
            let refreshed = reader.query_directory(&pages100).await.unwrap();
            for rows in &refreshed {
                assert_eq!(rows.len(), 2, "async refresh must discover peer writer2 for all components");
            }

            // After both peers withdraw page 100, background refresh retires the dead
            // logical page from `group_cached` and `group_records` cleanly.
            <RedisMetadata as ReplicaMetadata>::withdraw_batch(&writer1, &items1).await.unwrap();
            while writer1.sync_directory_updates().await.unwrap() {}
            <RedisMetadata as ReplicaMetadata>::withdraw_batch(&writer2, &items2).await.unwrap();
            while writer2.sync_directory_updates().await.unwrap() {}
            reader.refresh_directory().await.unwrap();
            {
                let state = reader.directory.read();
                assert!(state.group_cached.is_empty(), "refresh must evict dead logical pages");
                assert!(state.group_records.is_empty());
            }
        });
    }

    #[test]
    fn aligned_group_local_publish_ack_stays_visible_in_cached_group_records() {
        omni_native_runtime::task::block_on(async {
            use crate::{
                global_param::{
                    local_transport::LocalTransport,
                    replicas::{Location, ReplicaKey, StorageMedium},
                },
                transport::Transport,
            };
            let server = fixture::Server::new();
            let peer = RedisMetadata::new(&server.url, "group-publish-ack", 2, Duration::from_secs(2)).unwrap();
            let local = RedisMetadata::new(&server.url, "group-publish-ack", 2, Duration::from_secs(2)).unwrap();
            peer.set_matching(MatchingConfig::default()).unwrap();
            local.set_matching(MatchingConfig::default()).unwrap();

            let comps: Vec<String> = (0..4).map(|i| format!("layer.{i}.kv")).collect();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: pid,
            };
            let mk_locs = |endpoint: &str, epoch: u64| -> Vec<Location> {
                (0..4usize)
                    .map(|layer| Location {
                        endpoint: endpoint.into(),
                        epoch,
                        pool: format!("host-{layer}"),
                        storage: StorageMedium::Host { numa: None, pinned: false },
                    })
                    .collect()
            };
            let peer_locs = mk_locs("10.0.2.1:42001", 11);
            let local_locs = mk_locs("10.0.2.2:42002", 22);
            peer.register_aligned_pool_group(&peer_locs);
            local.register_aligned_pool_group(&local_locs);
            let sample = mk_page(&comps[0], 200);
            peer.configure(&sample, vec!["tp1".into()], vec![vec!["tp1".into()]]).await.unwrap();
            peer.heartbeat(&sample, "10.0.2.1:42001", 11, 60_000).await.unwrap();
            local.heartbeat(&sample, "10.0.2.2:42002", 22, 60_000).await.unwrap();

            let build = |locs: &[Location], pid: u64| {
                let transport = LocalTransport::for_endpoint(&locs[0].endpoint, locs[0].epoch).unwrap();
                for loc in locs {
                    transport.register_location(loc.clone(), 4, 64).unwrap();
                }
                let group_locs: Vec<_> = locs.iter().map(|l| (l.clone(), 64usize, 1usize)).collect();
                let allocs: Vec<_> = transport
                    .allocate_aligned_group(&group_locs)
                    .unwrap()
                    .into_iter()
                    .map(|mut v| v.remove(0))
                    .collect();
                let pages: Vec<PageIdentity> = comps.iter().map(|c| mk_page(c, pid)).collect();
                let items: Vec<(PageIdentity, ReplicaKey, Allocation)> = pages
                    .iter()
                    .zip(locs)
                    .zip(allocs)
                    .map(|((p, loc), alloc)| (p.clone(), ReplicaKey { layout: "tp1".into(), location: loc.clone() }, alloc))
                    .collect();
                (pages, items)
            };

            // Peer publishes page 200 and local caches it into `group_records`.
            let (pages200, peer_items) = build(&peer_locs, 200);
            <RedisMetadata as ReplicaMetadata>::publish_batch(&peer, &peer_items).await.unwrap();
            while peer.sync_directory_updates().await.unwrap() {}
            let before = local.query_directory(&pages200).await.unwrap();
            assert!(before.iter().all(|rows| rows.len() == 1 && rows[0].provider == "10.0.2.1:42001"));
            assert_eq!(local.directory.read().group_cached.len(), 1);
            assert!(local.directory.read().cached.is_empty());

            // Local publishes its own aligned replica and flushes ACK to Redis.
            let (_, local_items) = build(&local_locs, 200);
            <RedisMetadata as ReplicaMetadata>::publish_batch(&local, &local_items).await.unwrap();
            let epoch_before_ack = local.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire);
            while local.sync_directory_updates().await.unwrap() {}
            let epoch_after_ack = local.directory_withdraw_epoch.load(std::sync::atomic::Ordering::Acquire);
            assert!(epoch_after_ack > epoch_before_ack, "publish ACK updating cached group_records must bump epoch");

            // Immediately after ACK (WITHOUT calling `refresh_directory`), both
            // peer and local replicas must remain visible across all components.
            let after_ack = local.query_directory(&pages200).await.unwrap();
            for rows in &after_ack {
                assert_eq!(rows.len(), 2, "locally ACKed aligned-group publish must not disappear from group_records");
                assert!(rows.iter().any(|r| r.provider == "10.0.2.1:42001"));
                assert!(rows.iter().any(|r| r.provider == "10.0.2.2:42002"));
            }
        });
    }

    #[test]
    fn query_logical_hot_pages_uses_short_ttl_cache_and_skips_wildcard_legacy_fallback() {
        omni_native_runtime::task::block_on(async {
            use crate::{
                global_param::{
                    local_transport::LocalTransport,
                    replicas::{Location, ReplicaKey, StorageMedium},
                },
                transport::Transport,
            };
            let server = fixture::Server::new();
            let publisher = RedisMetadata::new(&server.url, "hot-cache-ttl", 2, Duration::from_secs(2)).unwrap();
            let entry = RedisMetadata::new(&server.url, "hot-cache-ttl", 2, Duration::from_secs(2)).unwrap();
            publisher.set_matching(MatchingConfig::default()).unwrap();

            let comps: Vec<String> = (0..2).map(|i| format!("layer.{i}.kv")).collect();
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: pid,
            };
            let locs: Vec<Location> = (0..2usize)
                .map(|layer| Location {
                    endpoint: "10.0.3.1:43001".into(),
                    epoch: 31,
                    pool: format!("host-{layer}"),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                })
                .collect();
            publisher.register_aligned_pool_group(&locs);
            let sample = mk_page(&comps[0], 300);
            publisher.configure(&sample, vec!["tp1".into()], vec![vec!["tp1".into()]]).await.unwrap();
            publisher.heartbeat(&sample, "10.0.3.1:43001", 31, 60_000).await.unwrap();

            let transport = LocalTransport::for_endpoint("10.0.3.1:43001", 31).unwrap();
            for loc in &locs {
                transport.register_location(loc.clone(), 4, 64).unwrap();
            }
            let group_locs: Vec<_> = locs.iter().map(|l| (l.clone(), 64usize, 1usize)).collect();
            let allocs: Vec<_> = transport
                .allocate_aligned_group(&group_locs)
                .unwrap()
                .into_iter()
                .map(|mut v| v.remove(0))
                .collect();
            let items: Vec<(PageIdentity, ReplicaKey, Allocation)> = comps
                .iter()
                .zip(&locs)
                .zip(allocs)
                .map(|((c, loc), alloc)| (mk_page(c, 300), ReplicaKey { layout: "tp1".into(), location: loc.clone() }, alloc))
                .collect();
            <RedisMetadata as ReplicaMetadata>::publish_batch(&publisher, &items).await.unwrap();
            while publisher.sync_directory_updates().await.unwrap() {}

            // Populate Entry's short-TTL logical hot cache (default 500ms).
            let wild_hit = mk_page("*", 300);
            let wild_miss = mk_page("*", 999);
            let first = entry.query_logical_hot_pages(&[wild_hit.clone(), wild_miss.clone()]).await.unwrap();
            assert_eq!(first[0].len(), 1);
            assert_eq!(first[0][0].provider, "10.0.3.1:43001");
            assert!(first[1].is_empty());
            assert_eq!(entry.directory.read().group_cached.len(), 1);

            // Withdraw from Redis; within short TTL, Entry serves the hit from local RAM with 0 Redis RTT.
            <RedisMetadata as ReplicaMetadata>::withdraw_batch(&publisher, &items).await.unwrap();
            while publisher.sync_directory_updates().await.unwrap() {}
            let cached_second = entry.query_logical_hot_pages(&[wild_hit.clone()]).await.unwrap();
            assert_eq!(cached_second[0].len(), 1, "within short TTL, hot query must serve from local RAM cache");

            // Age the cached timestamp past TTL -> must re-query Redis and observe withdrawal.
            {
                let mut state = entry.directory.write();
                for by_page in state.group_records.values_mut() {
                    for rec in by_page.values_mut() {
                        rec.cached_at = std::time::Instant::now() - Duration::from_secs(5);
                    }
                }
            }
            let refreshed = entry.query_logical_hot_pages(&[wild_hit]).await.unwrap();
            assert!(refreshed[0].is_empty(), "expired hot-cache entry must refresh from Redis");
            assert!(
                entry.directory.read().group_cached.is_empty(),
                "expired withdrawn entry must be purged from local group_records/group_cached"
            );
        });
    }

    #[test]
    fn mixed_gpage_and_legacy_page_replicas_merge_for_same_logical_page() {
        omni_native_runtime::task::block_on(async {
            use crate::transport::Transport;
            let server = fixture::Server::new();
            let pub_aligned = RedisMetadata::new(&server.url, "mixed-gpage-page", 1, Duration::from_secs(2)).unwrap();
            let pub_unaligned = RedisMetadata::new(&server.url, "mixed-gpage-page", 1, Duration::from_secs(2)).unwrap();
            let reader = RedisMetadata::new(&server.url, "mixed-gpage-page", 1, Duration::from_secs(2)).unwrap();
            for meta in [&pub_aligned, &pub_unaligned, &reader] {
                meta.set_matching(MatchingConfig::default()).unwrap();
            }
            let comps = ["k0", "v0", "k1", "v1"];
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: pid,
            };
            pub_aligned
                .configure(&mk_page("k0", 1), vec!["tp2_r0".into(), "tp2_r1".into()], vec![vec!["tp2_r0".into(), "tp2_r1".into()]])
                .await
                .unwrap();
            pub_aligned.heartbeat(&mk_page("k0", 1), "10.0.4.1:43001", 1, 60_000).await.unwrap();
            pub_unaligned.heartbeat(&mk_page("k0", 1), "10.0.4.2:43002", 1, 60_000).await.unwrap();

            let transport_aligned = crate::global_param::local_transport::LocalTransport::for_endpoint("10.0.4.1:43001", 1).unwrap();
            let transport_unaligned = crate::global_param::local_transport::LocalTransport::for_endpoint("10.0.4.2:43002", 1).unwrap();
            let aligned_locs: Vec<crate::memory::Location> = comps.iter().map(|c| crate::memory::Location {
                endpoint: "10.0.4.1:43001".into(),
                epoch: 1,
                pool: format!("r0_{c}"),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            }).collect();
            let unaligned_locs: Vec<crate::memory::Location> = comps.iter().map(|c| crate::memory::Location {
                endpoint: "10.0.4.2:43002".into(),
                epoch: 1,
                pool: format!("r1_{c}"),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            }).collect();
            for loc in &aligned_locs {
                transport_aligned.register_location(loc.clone(), 4, 64).unwrap();
            }
            for loc in &unaligned_locs {
                transport_unaligned.register_location(loc.clone(), 4, 64).unwrap();
            }
            pub_aligned.register_aligned_pool_group(&aligned_locs);
            let aligned_specs: Vec<_> = aligned_locs.iter().map(|loc| (loc.clone(), 64usize, 1usize)).collect();
            let aligned_allocs: Vec<_> = transport_aligned.allocate_aligned_group(&aligned_specs).unwrap().into_iter().map(|mut slots| slots.remove(0)).collect();
            let aligned_items: Vec<_> = comps.iter().zip(&aligned_locs).zip(aligned_allocs)
                .map(|((c, loc), alloc)| (mk_page(c, 500), ReplicaKey { layout: "tp2_r0".into(), location: loc.clone() }, alloc))
                .collect();
            let unaligned_items: Vec<_> = comps.iter().zip(&unaligned_locs)
                .map(|(c, loc)| {
                    let alloc = transport_unaligned.allocate_replica(loc, 64).unwrap();
                    (mk_page(c, 500), ReplicaKey { layout: "tp2_r1".into(), location: loc.clone() }, alloc)
                })
                .collect();

            <RedisMetadata as ReplicaMetadata>::publish_batch(&pub_aligned, &aligned_items).await.unwrap();
            while pub_aligned.sync_directory_updates().await.unwrap() {}
            <RedisMetadata as ReplicaMetadata>::publish_batch(&pub_unaligned, &unaligned_items).await.unwrap();
            while pub_unaligned.sync_directory_updates().await.unwrap() {}

            let queries: Vec<PageIdentity> = comps.iter().map(|c| mk_page(c, 500)).collect();
            let found = reader.read_directory(&queries).await.unwrap();
            assert_eq!(found.len(), comps.len());
            for (idx, replicas) in found.iter().enumerate() {
                let providers: std::collections::BTreeSet<&str> = replicas.iter().map(|r| r.provider.as_str()).collect();
                assert_eq!(
                    providers,
                    std::collections::BTreeSet::from(["10.0.4.1:43001", "10.0.4.2:43002"]),
                    "component {} must merge both :gpage: and :page: providers",
                    comps[idx]
                );
            }
        });
    }

}

#[cfg(test)]
#[path="lazy_ledger_tests.rs"]
mod lazy_ledger_tests;
