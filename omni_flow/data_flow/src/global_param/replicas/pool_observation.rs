//! Explicit, bounded inspection of original canonical entries. No lease,
//! allocation, cache protection or derived reclaim view is acquired or changed.
use super::*;
#[derive(Default,serde::Serialize)]
struct Counts {
    sampled_records:usize,live_records:usize,stale_locators:usize,
    public_ready_records:usize,read_held_records:usize,host_protected_records:usize,
    both_read_and_host_records:usize,idle_eligible_records:usize,
    allocating_records:usize,writing_records:usize,removing_records:usize,quarantined_records:usize,
    unpublished_ready_records:usize,reader_holders:u64,session_holders:u64}
impl ReplicaStore {
    pub(crate) async fn inspect_pool_records(&self,location:&Location,limit:usize)->Result<serde_json::Value> {
        if limit>65536 {return Err(DataFlowError::Invalid("pool inspection record bound".into()));}
        let begin=crate::util::monotonic_ns();
        let before=self.pool_usage(location)?;
        let inventory=self.replica_index.lock().get(location).map(|pool|pool.inventory.clone());
        let mut indexed_slots=0;let mut truncated=false;let mut rows=Vec::new();
        if let Some(inventory)=inventory {
            let inventory=inventory.lock();indexed_slots=inventory.rows.len();
            'snapshot:for (slot,locators) in &inventory.rows {for ((_,key),row) in locators.iter() {
                if rows.len()==limit {truncated=true;break 'snapshot;}
                rows.push((*slot,key.clone(),row.clone()));
            }}
        }
        // Weak locators prevent address ABA but grant no physical access. The
        // canonical membership token and live allocation are checked per row.
        // Never nest inventory/registry locks with original Page locks.
        let mut counts=Counts::default();let mut slots=std::collections::HashSet::new();
        for (index,(slot,key,row)) in rows.into_iter().enumerate() {
            counts.sampled_records+=1;
            let observed=(|| {
                let handle=row.page.upgrade()?;let page=handle.lock();
                let entry=page.replicas.get(&key)?;
                if !entry._scan_membership.owns(&row) || entry._scan_membership.slot.get()!=Some(slot)
                    || key.location!=*location || entry.allocation.as_ref().is_none_or(|a|a.slot!=slot || a.location!=*location) {return None;}
                let readers=entry.readers();let hosted=page.protection_count()!=0;
                counts.live_records+=1;counts.reader_holders+=u64::from(readers);
                counts.session_holders+=page.protection_count() as u64;
                counts.read_held_records+=usize::from(readers!=0);counts.host_protected_records+=usize::from(hosted);
                counts.both_read_and_host_records+=usize::from(readers!=0 && hosted);
                counts.idle_eligible_records+=usize::from(page.idle_replica(&key).is_some());
                match entry.phase() {
                    ReplicaPhase::Ready if entry.publication_owner.is_none()=>counts.public_ready_records+=1,
                    ReplicaPhase::Ready=>counts.unpublished_ready_records+=1,
                    ReplicaPhase::Allocating=>counts.allocating_records+=1,
                    ReplicaPhase::Writing=>counts.writing_records+=1,
                    ReplicaPhase::Removing=>counts.removing_records+=1,
                    ReplicaPhase::Quarantined=>counts.quarantined_records+=1}
                slots.insert(slot);Some(())
            })();
            counts.stale_locators+=usize::from(observed.is_none());
            if index%256==255 {omni_native_runtime::task::yield_once().await;}
        }
        let after=self.pool_usage(location)?;
        Ok(serde_json::json!({"location":location,"usage_before":before,"usage_after":after,
            "indexed_slots":indexed_slots,"sampled_live_slots":slots.len(),"truncated":truncated,
            "records":counts,"begin_monotonic_ns":begin,"end_monotonic_ns":crate::util::monotonic_ns(),
            "scope":"one pool only; row counts can overlap; not an atomic allocator snapshot; private/unindexed backing is absent from canonical record counts"}))
    }

    /// Advisory count of currently idle, unprotected, ready physical slots in
    /// `location` that can be reclaimed immediately without waiting on active
    /// readers or session/handoff protections.
    ///
    /// Bounded by `max_slots` (typically pool capacity) so periodic load
    /// sampling stays strictly O(min(indexed_slots, max_slots)) and never nests
    /// `PoolInventory` locks with `PageCell` locks.
    pub(crate) fn advisory_reclaimable_slots(&self, location: &Location, max_slots: usize) -> usize {
        if max_slots == 0 {
            return 0;
        }
        let inventory = self
            .replica_index
            .lock()
            .get(location)
            .map(|pool| pool.inventory.clone());
        let Some(inventory) = inventory else {
            return 0;
        };
        let rows: Vec<(u32, Arc<ReplicaKey>, IndexedPage)> = {
            let guard = inventory.lock();
            let mut sampled = Vec::with_capacity(guard.rows.len().min(max_slots));
            'collect: for (&slot, locators) in &guard.rows {
                if sampled.len() >= max_slots {
                    break 'collect;
                }
                if let Some(((_, key), row)) = locators.iter().next() {
                    sampled.push((slot, key.clone(), row.clone()));
                }
            }
            sampled
        };
        let mut reclaimable = 0usize;
        for (slot, key, row) in rows {
            let Some(handle) = row.page.upgrade() else {
                continue;
            };
            if handle
                .protection_count
                .load(std::sync::atomic::Ordering::Acquire)
                != 0
            {
                continue;
            }
            let page = handle.lock();
            if let Some(entry) = page.idle_replica(&key) {
                if entry._scan_membership.owns(&row)
                    && entry._scan_membership.slot.get() == Some(slot)
                {
                    reclaimable += 1;
                }
            }
        }
        reclaimable
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,memory::{StorageMedium,FileDurability}};
    #[test]
    fn pool_inspection_preserves_real_readers_hosts_and_unindexed_private_backing() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {
                let directory=tempfile::tempdir().unwrap();let backend=Arc::new(LocalTransport::default());
                let location=Location {endpoint:"local".into(),epoch:1,pool:"inspection".into(),storage:if file {StorageMedium::File {volume:"test".into()}}else{StorageMedium::Host {numa:None,pinned:false}}};
                if file {backend.register_temporary_file_location(location.clone(),directory.path(),4,8,FileDurability::SyncData).unwrap();}
                else {backend.register_location(location.clone(),4,8).unwrap();}
                let key=ReplicaKey {location:location.clone(),layout:"full".into()};
                let store=ReplicaStore::new(backend.clone());let id=|page_id|PageIdentity {parameter:"inspect".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id};
                for i in 0..3 {drop(store.initialize(&id(i),&key,&[i as u8;8]).await.unwrap());}
                let reader=store.acquire(&id(1),&key).unwrap();let guard=store.protect_session_page("session",&id(2)).unwrap();
                let private=backend.allocate_replicas(&location,8,1).unwrap().remove(0);
                let snapshot=store.inspect_pool_records(&location,16).await.unwrap();let counts=&snapshot["records"];
                assert_eq!(snapshot["indexed_slots"],3);assert_eq!(snapshot["sampled_live_slots"],3);
                assert_eq!(counts["public_ready_records"],3);assert_eq!(counts["read_held_records"],1);
                assert_eq!(counts["host_protected_records"],1);assert_eq!(counts["idle_eligible_records"],1);
                assert_eq!(store.advisory_reclaimable_slots(&location, 16), 1);
                assert_eq!(store.pool_usage(&location).unwrap().available,0);
                let limited=store.inspect_pool_records(&location,1).await.unwrap();assert_eq!(limited["records"]["sampled_records"],1);assert_eq!(limited["truncated"],true);
                assert!(store.inspect_pool_records(&location,65537).await.is_err());
                // Inspection retained no pin, and it did not withdraw guards.
                store.evict(&id(0),&key).await.unwrap();assert!(store.evict(&id(1),&key).await.is_err());assert!(store.evict(&id(2),&key).await.is_err());
                drop(reader);drop(guard);store.evict(&id(1),&key).await.unwrap();store.evict(&id(2),&key).await.unwrap();
                assert_eq!(store.advisory_reclaimable_slots(&location, 16), 0);
                backend.free_replica(&private).unwrap();assert_eq!(store.pool_usage(&location).unwrap().available,4);
            }
        });
    }
}
