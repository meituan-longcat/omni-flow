//! Copy one physical slot using the canonical slot index. The index supplies
//! candidates only: each source is pinned and its complete allocation rechecked.
use super::*;

impl ReplicaStore {
    async fn copy_replica_pairs_chunked(
        &self,
        copies: Vec<(Allocation, Allocation)>,
        components_per_page: usize,
    ) -> Completion {
        let mut guards = self.begin_local_copy_guards(copies.iter().map(|(s, _)| (&s.location, s.bytes)));
        if copies.len() <= crate::memory::MAX_COPY_BATCH_PAIRS {
            let outcome = self.transport.clone().copy_replicas_async(copies).await;
            if matches!(outcome, Completion::Complete) {
                for g in &mut guards { g.mark_completed(); }
            }
            return outcome;
        }
        // Align physical chunk cuts to complete logical page boundaries so
        // multi-component PackedFileVolume pages are never split across two
        // separate copy_replicas_async calls.
        let chunk_pairs = if components_per_page > 1 && components_per_page <= crate::memory::MAX_COPY_BATCH_PAIRS {
            (crate::memory::MAX_COPY_BATCH_PAIRS / components_per_page) * components_per_page
        } else {
            crate::memory::MAX_COPY_BATCH_PAIRS
        };
        for chunk in copies.chunks(chunk_pairs) {
            let outcome = self
                .transport
                .clone()
                .copy_replicas_async(chunk.to_vec())
                .await;
            if !matches!(outcome, Completion::Complete) {
                return outcome;
            }
        }
        for g in &mut guards { g.mark_completed(); }
        Completion::Complete
    }
    pub(crate) async fn copy_aligned_with_gate(
        self:&Arc<Self>,identity:&PageIdentity,source:&ReplicaKey,
        routes:&[(ReplicaKey,ReplicaKey)],gate:impl FnOnce()->bool,
    )->Result<Vec<ReplicaLease>> {
        let anchor=self.pin_replica(identity,source)?;
        let members=self.aligned_locations(&source.location)?;
        let mut locations=std::collections::HashSet::with_capacity(routes.len());
        let mut destinations=HashMap::with_capacity(routes.len());
        for (from,to) in routes {
            from.validate()?;to.validate()?;
            if !locations.insert(&from.location) || destinations.insert(from,to).is_some() {
                return Err(DataFlowError::Invalid("aligned copy duplicate source route".into()));
            }
        }
        if members.len()!=routes.len() || members.iter().any(|location|!locations.contains(location)) {
            return Err(DataFlowError::Invalid("aligned copy route coverage".into()));
        }
        let records=self.slot_records(identity,source)?;
        if records.len()!=routes.len() {
            return Err(DataFlowError::Busy("aligned components not all published".into()));
        }
        let mut readers=Vec::with_capacity(records.len());
        let mut target_rows=Vec::with_capacity(records.len());
        let mut target_readers=HashMap::with_capacity(records.len());
        for (id,key,allocation) in records {
            let target=destinations.remove(&key)
                .ok_or_else(||DataFlowError::Busy("aligned slot route membership changed".into()))?;
            if id.parameter!=identity.parameter || id.revision!=identity.revision || id.schema!=identity.schema
                || id.page_id!=identity.page_id || allocation.slot!=anchor.allocation().slot {
                return Err(DataFlowError::Busy("aligned slot identity changed".into()));
            }
            let reader=self.pin_replica(&id,&key)?;
            if reader.allocation()!=&allocation || (&id==identity && &key==source && reader.allocation()!=anchor.allocation()) {
                return Err(DataFlowError::Busy("aligned source allocation changed".into()));
            }
            if target_readers.insert((id.clone(),target.clone()),readers.len()).is_some() {
                return Err(DataFlowError::Invalid("aligned copy duplicate target".into()));
            }
            target_rows.push((id,target.clone(),allocation.bytes));
            readers.push(reader);
        }
        if !destinations.is_empty() {
            return Err(DataFlowError::Busy("aligned slot route coverage changed".into()));
        }
        let mut incoming=self.prepare_incoming(&target_rows)?;
        let mut copied_readers=vec![false;readers.len()];
        let copies=incoming.targets().map(|(id,key,allocation)| {
            let index=*target_readers.get(&(id.clone(),key.clone()))
                .ok_or_else(||DataFlowError::Invalid("aligned incoming target mapping".into()))?;
            copied_readers[index]=true;
            Ok((readers[index].allocation().clone(),allocation.clone()))
        }).collect::<Result<Vec<_>>>()?;
        if !copies.is_empty() {
            incoming.arm_with_sources(readers.into_iter().zip(copied_readers)
                .filter_map(|(reader,used)|used.then(||Arc::new(reader))));
            drop(anchor);
            incoming.complete_io(self.copy_replica_pairs_chunked(copies, routes.len()).await)?;
        }
        if !gate() {return Err(DataFlowError::Cancelled);}
        incoming.publish().await?;
        target_rows.iter().map(|(id,target,_)|self.acquire(id,target)).collect()
    }

    /// Coalesced multi-page aligned slot copy for a homogeneous tier wave.
    /// All pages share the same aligned source/target route set and are copied
    /// in one `copy_replicas_async` batch and published in packed metadata
    /// transactions (up to 256 rows per `EVALSHA`). If any page cannot be
    /// prepared cleanly (e.g. concurrent busy/capacity/cancellation), callers
    /// fall back to per-page `copy_aligned_with_gate` so independent jobs keep
    /// independent admission, capacity reclaim, and cancellation outcomes.
    pub(crate) async fn copy_aligned_batch_with_gate(
        self:&Arc<Self>,
        anchors:&[(PageIdentity,ReplicaKey)],
        routes:&[(ReplicaKey,ReplicaKey)],
        gate:impl FnOnce()->bool,
    )->Result<Vec<Vec<ReplicaLease>>> {
        if anchors.is_empty() {return Ok(Vec::new());}
        if anchors.len()==1 {
            return Ok(vec![self.copy_aligned_with_gate(&anchors[0].0,&anchors[0].1,routes,gate).await?]);
        }
        let first_source=&anchors[0].1;
        if anchors.iter().any(|(_,src)|src!=first_source) {
            return Err(DataFlowError::Invalid("aligned batch copy source differs".into()));
        }
        let members=self.aligned_locations(&first_source.location)?;
        let mut locations=std::collections::HashSet::with_capacity(routes.len());
        let mut destinations=HashMap::with_capacity(routes.len());
        for (from,to) in routes {
            from.validate()?;to.validate()?;
            if !locations.insert(&from.location) || destinations.insert(from,to).is_some() {
                return Err(DataFlowError::Invalid("aligned copy duplicate source route".into()));
            }
        }
        if members.len()!=routes.len() || members.iter().any(|location|!locations.contains(location)) {
            return Err(DataFlowError::Invalid("aligned copy route coverage".into()));
        }
        let member_inventories=self.resolve_slot_member_inventories(&first_source.location)?;
        let total_rows=anchors.len().checked_mul(routes.len())
            .ok_or_else(||DataFlowError::Invalid("aligned batch copy row overflow".into()))?;
        let mut anchor_leases=Vec::with_capacity(anchors.len());
        let mut readers=Vec::with_capacity(total_rows);
        let mut target_rows=Vec::with_capacity(total_rows);
        let mut target_readers:HashMap<(PageIdentity,ReplicaKey),usize,ahash::RandomState>=
            HashMap::with_capacity_and_hasher(total_rows,Default::default());
        let mut page_ranges=Vec::with_capacity(anchors.len());
        for (identity,source) in anchors {
            let anchor=self.pin_replica(identity,source)?;
            let records=self.slot_records_with_inventories(identity,source,&member_inventories,false,true)?;
            if records.len()!=routes.len() {
                return Err(DataFlowError::Busy("aligned components not all published".into()));
            }
            let range_start=target_rows.len();
            let mut seen_sources=std::collections::HashSet::with_capacity(routes.len());
            for (id,key,allocation,_) in records {
                let target=destinations.get(key.as_ref())
                    .ok_or_else(||DataFlowError::Busy("aligned slot route membership changed".into()))?;
                if !seen_sources.insert(key.clone()) {
                    return Err(DataFlowError::Busy("aligned slot duplicate source component".into()));
                }
                if id.parameter!=identity.parameter || id.revision!=identity.revision || id.schema!=identity.schema
                    || id.page_id!=identity.page_id || allocation.slot!=anchor.allocation().slot {
                    return Err(DataFlowError::Busy("aligned slot identity changed".into()));
                }
                let reader=self.pin_replica(&id,key.as_ref())?;
                if reader.allocation()!=allocation.as_ref() || (&id==identity && key.as_ref()==source && reader.allocation()!=anchor.allocation()) {
                    return Err(DataFlowError::Busy("aligned source allocation changed".into()));
                }
                if target_readers.insert((id.clone(),(*target).clone()),readers.len()).is_some() {
                    return Err(DataFlowError::Invalid("aligned copy duplicate target".into()));
                }
                target_rows.push((id,(*target).clone(),allocation.bytes));
                readers.push(reader);
            }
            if seen_sources.len()!=destinations.len() {
                return Err(DataFlowError::Busy("aligned slot route coverage changed".into()));
            }
            page_ranges.push(range_start..target_rows.len());
            anchor_leases.push(anchor);
        }
        let mut incoming=self.prepare_incoming(&target_rows)?;
        let mut copied_readers=vec![false;readers.len()];
        let copies=incoming.targets().map(|(id,key,allocation)| {
            let index=*target_readers.get(&(id.clone(),key.clone()))
                .ok_or_else(||DataFlowError::Invalid("aligned incoming target mapping".into()))?;
            copied_readers[index]=true;
            Ok((readers[index].allocation().clone(),allocation.clone()))
        }).collect::<Result<Vec<_>>>()?;
        if !copies.is_empty() {
            incoming.arm_with_sources(readers.into_iter().zip(copied_readers)
                .filter_map(|(reader,used)|used.then(||Arc::new(reader))));
            drop(anchor_leases);
            incoming.complete_io(self.copy_replica_pairs_chunked(copies, routes.len()).await)?;
        }
        if !gate() {return Err(DataFlowError::Cancelled);}
        incoming.publish().await?;
        page_ranges.into_iter().map(|range| {
            target_rows[range].iter().map(|(id,target,_)|self.acquire(id,target)).collect::<Result<Vec<_>>>()
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,memory::StorageMedium};
    struct InterruptedCopy {local:LocalTransport,mode:u8}
    impl Transport for InterruptedCopy {
        fn aligned_group_locations(&self,l:&Location)->Result<Vec<Location>> {self.local.aligned_group_locations(l)}
        fn allocate_group(&self,r:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.local.allocate_group(r)}
        fn allocate_aligned_group(&self,r:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.local.allocate_aligned_group(r)}
        fn free_group(&self,a:&[Allocation])->Result<()> {self.local.free_group(a)}
        fn copy_replicas_async(self:Arc<Self>,_:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
            if self.mode==3 {panic!("submission unwound");}
            Box::pin(async move {match self.mode {
                0=>Completion::Unknown("missing completion".into()),
                1=>std::future::pending().await,
                _=>panic!("copy future unwound"),
            }})
        }
    }
    #[test]
    fn aligned_copy_retains_sources_on_unknown_drop_and_unwind() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        omni_native_runtime::task::block_on(async {
            for mode in 0..4 {
                let transport=Arc::new(InterruptedCopy {local:LocalTransport::default(),mode});
                let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {
                    endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false},
                }};
                let source=key("source");let target=key("target");
                for key in [&source,&target] {transport.local.register_location(key.location.clone(),1,8).unwrap();}
                transport.local.bind_aligned_group(std::slice::from_ref(&source.location)).unwrap();
                let store=Arc::new(ReplicaStore::new(transport.clone()));
                let page=PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:7};
                let allocation=transport.local.allocate_aligned_group(&[(source.location.clone(),8,1)]).unwrap().remove(0).remove(0);
                assert!(matches!(transport.local.write_replica(&allocation,&[7;8]),Completion::Complete));
                let content=allocation.content().clone();
                drop(store.adopt_completed(&[(page.clone(),source.clone(),allocation)],||{}).await.unwrap());
                let routes=[(source.clone(),target.clone())];
                let mut operation=Box::pin(store.copy_aligned_with_gate(&page,&source,&routes,||true));
                let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                    operation.as_mut().poll(&mut Context::from_waker(Waker::noop()))));
                match mode {
                    0=>assert!(matches!(result,Ok(Poll::Ready(Err(DataFlowError::Quarantined(_)))))),
                    1=>assert!(matches!(result,Ok(Poll::Pending))),
                    _=>assert!(result.is_err()),
                }
                drop(operation);
                assert_eq!(content.count(),1,"the original incoming owner retains the actual source lease");
                assert_eq!(transport.local.pool_usage(&target.location).unwrap().available,0);
                assert!(store.evict(&page,&source).await.is_err());
                assert!(matches!(store.deferred_releases.drain().await,Err(DataFlowError::Quarantined(_))));
                assert_eq!(content.count(),1);
            }
        });
    }

    #[test]
    fn indexed_slot_copy_maps_reordered_targets_and_preserves_cancel_fence() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {
            endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false},
        }};
        let source=[key("source-z"),key("source-a")];let target=[key("target-a"),key("target-z")];
        for key in source.iter().chain(&target) {transport.register_location(key.location.clone(),4,8).unwrap();}
        for group in [&source,&target] {transport.bind_aligned_group(&group.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let page=|component:&str|PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:component.into(),page_id:7};
        let pages=[page("z"),page("a")];
        let allocations=transport.allocate_aligned_group(&source.iter().map(|key|(key.location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
        let rows=(0..2).map(|index| {
            let allocation=allocations[index][0].clone();
            assert!(matches!(transport.write_replica(&allocation,&[index as u8+3;8]),Completion::Complete));
            (pages[index].clone(),source[index].clone(),allocation)
        }).collect::<Vec<_>>();
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        let routes=vec![(source[1].clone(),target[1].clone()),(source[0].clone(),target[0].clone())];
        assert!(store.copy_aligned_with_gate(&pages[0],&source[0],&routes,||false).await.is_err());
        for key in &target {assert_eq!(transport.pool_usage(&key.location).unwrap().available,4);}
        assert!(store.copy_aligned_with_gate(&pages[0],&source[0],&[routes[0].clone(),routes[0].clone()],||true).await.is_err());
        let copied=store.copy_aligned_with_gate(&pages[0],&source[0],&routes,||true).await.unwrap();
        assert_eq!(copied.len(),2);
        for index in 0..2 {
            assert_eq!(store.acquire(&pages[index],&target[index]).unwrap().read().unwrap(),vec![index as u8+3;8]);
        }
        assert_eq!(copied[0].allocation().slot,copied[1].allocation().slot);
        drop(copied);
        // Existing destinations are retained without allocating or copying them.
        drop(store.copy_aligned_with_gate(&pages[0],&source[0],&routes,||true).await.unwrap());
        for key in &target {assert_eq!(transport.pool_usage(&key.location).unwrap().available,3);}
    })}

    #[test]
    fn aligned_batch_copy_chunks_beyond_max_copy_batch_pairs() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:String|ReplicaKey {layout:"full".into(),location:Location {
            endpoint:"local".into(),epoch:1,pool,storage:StorageMedium::Host {numa:None,pinned:false},
        }};
        // 33 aligned components x 20 pages = 660 copy pairs (> MAX_COPY_BATCH_PAIRS = 512).
        let components = 33usize;
        let pages_count = 20usize;
        let sources: Vec<_> = (0..components).map(|c| key(format!("src-{c:02}"))).collect();
        let targets: Vec<_> = (0..components).map(|c| key(format!("dst-{c:02}"))).collect();
        for k in sources.iter().chain(&targets) {
            transport.register_location(k.location.clone(), pages_count, 8).unwrap();
        }
        transport.bind_aligned_group(&sources.iter().map(|k| k.location.clone()).collect::<Vec<_>>()).unwrap();
        transport.bind_aligned_group(&targets.iter().map(|k| k.location.clone()).collect::<Vec<_>>()).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let page = |c: usize, pid: u64| PageIdentity {
            parameter: "kv".into(), revision: "r".into(), schema: "s".into(),
            component: format!("c{c:02}").into(), page_id: pid,
        };
        let mut anchors = Vec::with_capacity(pages_count);
        for pid in 0..pages_count as u64 {
            let allocs = transport.allocate_aligned_group(
                &sources.iter().map(|k| (k.location.clone(), 8, 1)).collect::<Vec<_>>()
            ).unwrap();
            let mut rows = Vec::with_capacity(components);
            for c in 0..components {
                let a = allocs[c][0].clone();
                assert!(matches!(transport.write_replica(&a, &[(pid as u8).wrapping_add(c as u8); 8]), Completion::Complete));
                rows.push((page(c, pid), sources[c].clone(), a));
            }
            drop(store.adopt_completed(&rows, ||{}).await.unwrap());
            anchors.push((page(0, pid), sources[0].clone()));
        }
        let routes: Vec<_> = sources.iter().cloned().zip(targets.iter().cloned()).collect();
        let copied = store.copy_aligned_batch_with_gate(&anchors, &routes, || true).await.unwrap();
        assert_eq!(copied.len(), pages_count);
        assert!(copied.iter().all(|leases| leases.len() == components));
        drop(copied);
        for pid in [0u64, 10, (pages_count - 1) as u64] {
            for c in [0usize, 16, components - 1] {
                assert_eq!(
                    store.acquire(&page(c, pid), &targets[c]).unwrap().read().unwrap(),
                    vec![(pid as u8).wrapping_add(c as u8); 8]
                );
            }
        }
    })}
}
