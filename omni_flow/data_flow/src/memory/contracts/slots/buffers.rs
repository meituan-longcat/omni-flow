//! Variable buffers consume contiguous units of the same slot arena. The run
//! capability pins/frees every constituent unit; no facade-side allocator.
use super::*;
impl SlotArena {
    pub(super) fn insert_free_run(runs:&mut std::collections::BTreeMap<u32,u32>,mut start:u32,mut len:u32) {
        if len==0 {return;}
        if let Some((&prev_start,&prev_len))=runs.range(..start).next_back() {
            if prev_start+prev_len==start {
                runs.remove(&prev_start);
                start=prev_start;
                len+=prev_len;
            }
        }
        let end=start+len;
        if let Some(&next_len)=runs.get(&end) {
            runs.remove(&end);
            len+=next_len;
        }
        runs.insert(start,len);
    }
    fn remove_free_run(runs:&mut std::collections::BTreeMap<u32,u32>,run_start:u32,run_len:u32,alloc_start:u32,alloc_len:u32) {
        runs.remove(&run_start);
        let left=alloc_start-run_start;
        if left>0 {runs.insert(run_start,left);}
        let alloc_end=alloc_start+alloc_len;
        let run_end=run_start+run_len;
        if run_end>alloc_end {runs.insert(alloc_end,run_end-alloc_end);}
    }
    fn ensure_free_runs(state:&mut State)->&mut std::collections::BTreeMap<u32,u32> {
        state.free_runs.get_or_insert_with(|| {
            let mut sorted=state.free.clone();
            sorted.sort_unstable();
            let mut runs=std::collections::BTreeMap::new();
            let mut iter=sorted.into_iter();
            if let Some(mut start)=iter.next() {
                let mut len=1u32;
                for slot in iter {
                    if slot==start+len {len+=1;}
                    else {runs.insert(start,len);start=slot;len=1;}
                }
                runs.insert(start,len);
            }
            runs
        })
    }
    fn sync_free_vec(state:&mut State,allocated:&[SlotKey]) {
        let total_units:usize=allocated.iter().map(|k|k.span as usize).sum();
        let new_len=state.free.len()-total_units;
        state.free.truncate(new_len);
    }
    /// Cold-path capacity snapshot. Free units and contiguous space differ
    /// after variable-sized buffers are released in a different order.
    pub fn free_buffer_capacity(&self)->(usize,usize) {
        let owner=self.inner.binding.read();let mut state=owner.state.lock();
        let runs=Self::ensure_free_runs(&mut state);
        let mut total=0usize;let mut longest=0usize;
        for &len in runs.values() {
            total+=len as usize;
            longest=longest.max(len as usize);
        }
        (total*self.inner.bytes,longest*self.inner.bytes)
    }
    pub fn reserve_buffers(&self,requests:&[(usize,usize)])->Result<Vec<SlotKey>,ArenaError> {
        if requests.is_empty() || requests.len()>self.inner.max_batch {return Err(ArenaError::Invalid);}
        let mut specs=Vec::with_capacity(requests.len());
        for &(bytes,alignment) in requests {
            if bytes==0 || !alignment.is_power_of_two() {return Err(ArenaError::Invalid);}
            let units=bytes.checked_add(self.inner.bytes-1).ok_or(ArenaError::Invalid)?/self.inner.bytes;
            if units>self.inner.capacity {return Err(ArenaError::Capacity);}
            specs.push((bytes,alignment,units));
        }
        let mut selected=Vec::with_capacity(specs.len());
        let owner=self.inner.binding.read();let mut state=owner.state.lock();
        if owner.aligned {return Err(ArenaError::Invalid);}
        let unit_bytes=self.inner.bytes;
        let mut runs=std::mem::take(Self::ensure_free_runs(&mut state));
        let mut rollback:Vec<(u32,u32)>=Vec::with_capacity(specs.len());
        let base=state.generation_clock;
        for &(bytes,alignment,units) in &specs {
            let units_u32=units as u32;
            let mut found=None;
            for (&run_start,&run_len) in &runs {
                if run_len<units_u32 {continue;}
                let offset_bytes=(run_start as usize)*unit_bytes;
                let rem=offset_bytes%alignment;
                let align_units=if rem==0 {0u32} else {
                    let mut step=((alignment-rem).div_ceil(unit_bytes)) as u32;
                    while step<=run_len-units_u32 && (((run_start+step) as usize)*unit_bytes)%alignment!=0 {
                        step+=1;
                    }
                    step
                };
                if align_units<=run_len && run_len-align_units>=units_u32
                    && (((run_start+align_units) as usize)*unit_bytes)%alignment==0 {
                    found=Some((run_start,run_len,run_start+align_units));
                    break;
                }
            }
            let Some((run_start,run_len,start))=found else {
                for (s,l) in rollback {Self::insert_free_run(&mut runs,s,l);}
                state.free_runs=Some(runs);
                return Err(ArenaError::Capacity);
            };
            Self::remove_free_run(&mut runs,run_start,run_len,start,units_u32);
            rollback.push((start,units_u32));
            let next_gen=state.slots[start as usize].generation.max(base).saturating_add(1);
            selected.push(SlotKey {arena:self.inner.id,slot:start,generation:next_gen,bytes,span:units as u32});
        }
        // Everything fits; no partial allocation or rollback was observable.
        state.free_runs=Some(runs);
        Self::sync_free_vec(&mut state,&selected);
        let mut max_non_max=base;
        for key in &selected {
            for slot in key.slot..key.slot+key.span {
                let entry=&mut state.slots[slot as usize];
                let next_gen=entry.generation.max(base).saturating_add(1);
                entry.generation=next_gen;entry.phase=SlotPhase::Allocated;entry.head=key.slot;
                if next_gen<u64::MAX {max_non_max=max_non_max.max(next_gen);}
            }
        }
        state.generation_clock=max_non_max;
        Ok(selected)
    }
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn capacity_snapshot_distinguishes_fragmentation_from_exhaustion() {
        let arena=SlotArena::new(8,16,8).unwrap();
        let keys=arena.reserve_buffers(&[(32,16);4]).unwrap();
        assert_eq!(arena.free_buffer_capacity(),(0,0));
        arena.free_batch(&[keys[0],keys[2]]).unwrap();
        assert_eq!(arena.free_buffer_capacity(),(64,32));
        assert_eq!(arena.reserve_buffers(&[(48,16)]),Err(ArenaError::Capacity));
        arena.free_batch(&[keys[1],keys[3]]).unwrap();
        assert_eq!(arena.free_buffer_capacity(),(128,128));
    }
    #[test] fn variable_runs_are_aligned_atomic_pinned_and_stale_after_reuse() {
        let arena=SlotArena::new(16,16,64).unwrap();
        let keys=arena.reserve_buffers(&[(17,64),(33,64),(1,16)]).unwrap();
        assert_eq!(keys.iter().map(|k|(k.slot(),k.bytes(),k.span())).collect::<Vec<_>>(),vec![(0,17,2),(4,33,3),(2,1,1)]);
        let before=arena.available();assert!(arena.reserve_buffers(&[(64,16),(256,16)]).is_err());assert_eq!(arena.available(),before);
        let pin=arena.pin_batch(&[(keys[0],Access::Write)]).unwrap();assert_eq!(arena.free_batch(&keys),Err(ArenaError::Busy));drop(pin);
        arena.free_batch(&keys).unwrap();assert_eq!(arena.available(),16);assert!(arena.validate(keys[0]).is_err());
        let full=arena.reserve_buffers(&[(256,16)]).unwrap();let pin=arena.pin_batch(&[(full[0],Access::Read)]).unwrap();pin.quarantine();drop(pin);
        assert_eq!(arena.free_batch(&full),Err(ArenaError::Quarantined));assert_eq!(arena.available(),0);
    }
}
