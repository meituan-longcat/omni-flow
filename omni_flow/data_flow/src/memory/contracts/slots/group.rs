//! One allocation state per registered owner. Physical member views never
//! duplicate allocation generations, free inventory, quarantine or retirement.
use super::*;
const MAX_POOLS:usize=256;
const MAX_KEYS:usize=1_048_576;

pub(super) fn order(arenas:&[&SlotArena],mut counts:impl Iterator<Item=usize>)->Result<Vec<usize>,ArenaError> {
    let total=counts.try_fold(0usize,|sum,n|sum.checked_add(n));
    if arenas.is_empty() || arenas.len()>MAX_POOLS || total.is_none_or(|n|n==0 || n>MAX_KEYS) {return Err(ArenaError::Invalid);}
    let mut order:Vec<_>=(0..arenas.len()).collect();order.sort_unstable_by_key(|i|arenas[*i].inner.id);
    if order.windows(2).any(|w|arenas[w[0]].inner.id==arenas[w[1]].inner.id) {return Err(ArenaError::Invalid);}
    Ok(order)
}
// Registration locks precede owner locks everywhere. Owner locks are acquired
// by the smallest registered member identity, independent of caller order.
fn owners(bindings:&[parking_lot::RwLockReadGuard<'_,Arc<SlotOwner>>],ids:&[u64])->Result<Vec<Arc<SlotOwner>>,ArenaError> {
    let mut owners=BTreeMap::new();
    for owner in bindings {owners.entry(owner.members[0]).or_insert_with(||Arc::clone(owner));}
    for owner in owners.values() {

        if owner.members.iter().any(|id|ids.binary_search(id).is_err()) {return Err(ArenaError::Invalid);}
    }
    Ok(owners.into_values().collect())
}
impl SlotArena {
    pub fn reserve_group(requests:&[(&Self,usize,usize)])->Result<Vec<Vec<SlotKey>>,ArenaError> {
        Self::reserve_slot_group(requests,false)
    }
    pub fn reserve_aligned_group(requests:&[(&Self,usize,usize)])->Result<Vec<Vec<SlotKey>>,ArenaError> {
        Self::reserve_slot_group(requests,true)
    }
    pub fn reserve_aligned_group_with_content(requests:&[(&Self,usize,usize)])->Result<Vec<Vec<(SlotKey,Arc<SlotContent>)>>,ArenaError> {
        let arenas:Vec<_>=requests.iter().map(|(a,_,_)|*a).collect();
        let order=order(&arenas,requests.iter().map(|(_,n,_)|*n))?;
        if requests.iter().any(|(a,n,b)|*n==0 || *n>a.inner.max_batch || *b!=a.inner.bytes) {return Err(ArenaError::Invalid);}
        let ids:Vec<_>=order.iter().map(|i|arenas[*i].inner.id).collect();
        let bindings:Vec<_>=order.iter().map(|i|arenas[*i].inner.binding.read()).collect();
        let owners=owners(&bindings,&ids)?;
        let owner_indices:BTreeMap<_,_>=owners.iter().enumerate().map(|(i,o)|(o.members[0],i)).collect();
        let mut routes=vec![0;requests.len()];
        let mut member_indices=vec![0;requests.len()];
        for (i,binding) in order.iter().zip(&bindings) {
            let route=owner_indices[&binding.members[0]];
            routes[*i]=route;
            member_indices[*i]=owners[route].member_index(arenas[*i].inner.id);
        }
        let mut counts=vec![None;owners.len()];
        for (i,(_,count,_)) in requests.iter().enumerate() {
            let previous=counts[routes[i]].replace(*count);
            if previous.is_some_and(|n|n!=*count) {return Err(ArenaError::Invalid);}
        }
        let counts:Vec<_>=counts.into_iter().map(Option::unwrap).collect();
        let mut choices:Vec<Vec<u32>>=counts.iter().map(|count|Vec::with_capacity(*count)).collect();
        let mut results:Vec<Vec<(SlotKey,Arc<SlotContent>)>>=requests.iter().map(|(_,count,_)|Vec::with_capacity(*count)).collect();
        let mut states:Vec<_>=owners.iter().map(|o|o.state.lock()).collect();
        if states.iter().zip(&counts).any(|(s,n)|*n>s.slots.len()-s.retired) {return Err(ArenaError::Exhausted);}
        if states.iter().zip(&counts).any(|(state,count)|state.free.len()<*count) {
            return Err(ArenaError::Capacity);
        }
        for ((choice,state),count) in choices.iter_mut().zip(&states).zip(&counts) {
            choice.extend(state.free.iter().rev().take(*count).copied());
        }
        for ((state,choice),owner) in states.iter_mut().zip(&choices).zip(&owners) {
            let member_count=owner.members.len();
            let remaining=state.free.len()-choice.len();state.free.truncate(remaining);
            let base=state.generation_clock;
            let mut max_non_max=base;
            for &slot in choice {
                let entry=&mut state.slots[slot as usize];
                let next_gen=entry.generation.max(base).saturating_add(1);
                entry.generation=next_gen;entry.phase=SlotPhase::Allocated;entry.head=slot;
                if next_gen<u64::MAX {max_non_max=max_non_max.max(next_gen);}
                entry.members.bind(member_count);
            }
            state.generation_clock=max_non_max;
        }
        for (i,(arena,_,bytes)) in requests.iter().enumerate() {
            let route=routes[i];
            let member=member_indices[i];
            let owner=&owners[route];
            let state=&mut states[route];
            let member_count=owner.members.len();
            results[i].extend(choices[route].iter().map(|&slot| {
                let entry=&mut state.slots[slot as usize];
                let generation=entry.generation;
                let group_gate = owner.aligned.then(|| {
                    entry.group_gate.get_or_insert_with(|| Arc::new(AlignedSlotGate::new())).clone()
                });
                let content=entry.member_mut(member,member_count).content.get_or_insert_with(||Arc::new(SlotContent::new_writing(Arc::downgrade(owner),group_gate))).clone();
                (SlotKey {arena:arena.inner.id,slot,generation,bytes:*bytes,span:1}, content)
            }));
        }
        Ok(results)
    }
    fn reserve_slot_group(requests:&[(&Self,usize,usize)],allow_aligned:bool)->Result<Vec<Vec<SlotKey>>,ArenaError> {
        let arenas:Vec<_>=requests.iter().map(|(a,_,_)|*a).collect();
        let order=order(&arenas,requests.iter().map(|(_,n,_)|*n))?;
        if requests.iter().any(|(a,n,b)|*n==0 || *n>a.inner.max_batch || (!allow_aligned && *n>a.inner.capacity) || *b!=a.inner.bytes) {return Err(ArenaError::Invalid);}
        let ids:Vec<_>=order.iter().map(|i|arenas[*i].inner.id).collect();
        let bindings:Vec<_>=order.iter().map(|i|arenas[*i].inner.binding.read()).collect();
        let owners=owners(&bindings,&ids)?;
        if !allow_aligned && owners.iter().any(|o|o.aligned) {return Err(ArenaError::Invalid);}
        let owner_indices:BTreeMap<_,_>=owners.iter().enumerate().map(|(i,o)|(o.members[0],i)).collect();
        let mut routes=vec![0;requests.len()];
        for (i,binding) in order.iter().zip(&bindings) {routes[*i]=owner_indices[&binding.members[0]];}
        let mut counts=vec![None;owners.len()];
        for (i,(_,count,_)) in requests.iter().enumerate() {
            let previous=counts[routes[i]].replace(*count);
            if previous.is_some_and(|n|n!=*count) {return Err(ArenaError::Invalid);}
        }
        let counts:Vec<_>=counts.into_iter().map(Option::unwrap).collect();
        // Storage is independent of the allocation decision. Reserve it before
        // acquiring physical owner locks so competing requests do not wait on
        // result-buffer allocation.
        let mut choices:Vec<Vec<u32>>=counts.iter().map(|count|Vec::with_capacity(*count)).collect();
        let mut results:Vec<Vec<SlotKey>>=requests.iter().map(|(_,count,_)|Vec::with_capacity(*count)).collect();
        let mut states:Vec<_>=owners.iter().map(|o|o.state.lock()).collect();
        if states.iter().zip(&counts).any(|(s,n)|*n>s.slots.len()-s.retired) {return Err(ArenaError::Exhausted);}
        // Registered owners each have one free inventory. There is no
        // request-level intersection or membership rebinding.
        if states.iter().zip(&counts).any(|(state,count)|state.free.len()<*count) {
            return Err(ArenaError::Capacity);
        }
        for ((choice,state),count) in choices.iter_mut().zip(&states).zip(&counts) {
            choice.extend(state.free.iter().rev().take(*count).copied());
        }
        // No fallible operation follows the preflight. Mutate each owner once,
        // then project immutable capabilities into the requested member layouts.
        for (state,choice) in states.iter_mut().zip(&choices) {
            let remaining=state.free.len()-choice.len();state.free.truncate(remaining);
            let base=state.generation_clock;
            let mut max_non_max=base;
            for slot in choice {
                let entry=&mut state.slots[*slot as usize];
                let next_gen=entry.generation.max(base).saturating_add(1);
                entry.generation=next_gen;entry.phase=SlotPhase::Allocated;entry.head=*slot;
                if next_gen<u64::MAX {max_non_max=max_non_max.max(next_gen);}
            }
            state.generation_clock=max_non_max;
        }
        for (i,(arena,_,bytes)) in requests.iter().enumerate() {
            let route=routes[i];results[i].extend(choices[route].iter().map(|slot|SlotKey {
                arena:arena.inner.id,slot:*slot,generation:states[route].slots[*slot as usize].generation,bytes:*bytes,span:1,
            }));
        }
        Ok(results)
    }

    pub fn free_group(groups:&[(&Self,&[SlotKey])])->Result<(),ArenaError> {
        Self::begin_free_group(groups)?.complete();Ok(())
    }
    pub fn begin_free_group(groups:&[(&Self,&[SlotKey])])->Result<SlotRelease,ArenaError> {
        let arenas:Vec<_>=groups.iter().map(|(a,_)|*a).collect();
        let order=order(&arenas,groups.iter().map(|(_,keys)|keys.len()))?;
        let ids:Vec<_>=order.iter().map(|i|arenas[*i].inner.id).collect();
        let bindings:Vec<_>=order.iter().map(|i|arenas[*i].inner.binding.read()).collect();
        let owners=owners(&bindings,&ids)?;
        let owner_indices:BTreeMap<_,_>=owners.iter().enumerate().map(|(i,o)|(o.members[0],i)).collect();
        let mut representatives:Vec<Option<usize>>=vec![None;owners.len()];
        let mut receipts:Vec<Option<Vec<(u32,u64,u32)>>>=vec![None;owners.len()];
        for (i,binding) in order.iter().zip(&bindings) {
            let (arena,keys)=groups[*i];
            let route=owner_indices[&binding.members[0]];
            if let Some(rep_index)=representatives[route] {
                let rep_keys=groups[rep_index].1;
                let arena_id=arena.inner.id;
                let arena_bytes=arena.inner.bytes;
                let exact_same_order=keys.len()==rep_keys.len()
                    && keys.iter().zip(rep_keys).all(|(k,r)| {
                        k.arena==arena_id && k.span!=0 && k.bytes!=0 && k.bytes<=k.span as usize*arena_bytes
                            && k.slot==r.slot && k.generation==r.generation && k.span==r.span
                    });
                if !exact_same_order {
                    arena.unique(keys.iter().copied(),keys.len())?;
                    for key in keys {
                        if key.arena!=arena_id || key.span==0 || key.bytes==0 || key.bytes>key.span as usize*arena_bytes {return Err(ArenaError::Stale);}
                    }
                    let mut receipt:Vec<_>=keys.iter().map(|k|(k.slot,k.generation,k.span)).collect();receipt.sort_unstable();
                    let expected=receipts[route].get_or_insert_with(|| {
                        let mut r:Vec<_>=rep_keys.iter().map(|k|(k.slot,k.generation,k.span)).collect();
                        r.sort_unstable();
                        r
                    });
                    if *expected!=receipt {return Err(ArenaError::Invalid);}
                }
            } else {
                arena.unique(keys.iter().copied(),keys.len())?;
                for key in keys {
                    if key.arena!=arena.inner.id || key.span==0 || key.bytes==0 || key.bytes>key.span as usize*arena.inner.bytes {return Err(ArenaError::Stale);}
                }
                representatives[route]=Some(*i);
            }
        }
        let mut states:Vec<_>=owners.iter().map(|o|o.state.lock()).collect();
        for (state,index) in states.iter().zip(&representatives) {
            let (arena,keys)=groups[index.unwrap()];arena.check_free_locked(state,keys)?;
        }
        Self::close_content_references(states.iter().zip(&representatives).map(|(state,index)|(&**state,groups[index.unwrap()].1)))?;
        let mut releases=Vec::with_capacity(owners.len());
        for ((state,index),owner) in states.iter_mut().zip(representatives).zip(&owners) {
            let keys=groups[index.unwrap()].1;
            for key in keys {for slot in key.slot..key.slot+key.span {state.slots[slot as usize].phase=SlotPhase::Releasing;}}
            releases.push((owner.clone(),keys.to_vec()));
        }
        Ok(SlotRelease {groups:releases,completed:false})
    }

    /// Registration is the only point at which ownership changes. Binding
    /// cannot race a reservation and can never merge previously used owners.
    pub fn bind_aligned_group(arenas:&[&Self])->Result<(),ArenaError> {
        let order=order(arenas,arenas.iter().map(|_|1))?;
        let ids:Vec<_>=order.iter().map(|i|arenas[*i].inner.id).collect();
        let mut bindings:Vec<_>=order.iter().map(|i|arenas[*i].inner.binding.write()).collect();
        if bindings.iter().all(|b|b.aligned && b.members==ids && Arc::ptr_eq(b,&bindings[0])) {return Ok(());}
        if bindings.iter().any(|b|b.aligned) {return Err(ArenaError::Invalid);}
        let old:Vec<_>=bindings.iter().map(|b|Arc::clone(b)).collect();
        let mut states:Vec<_>=old.iter().map(|o|o.state.lock()).collect();
        for state in &states {
            if state.slots.len()!=states[0].slots.len() || state.prefix!=states[0].prefix {return Err(ArenaError::Invalid);}
            if state.slots.iter().any(|s|s.phase.allocated() || s.generation!=state.floor) {return Err(ArenaError::Busy);}
        }
        let floor=states.iter().map(|state|state.floor).max().unwrap();
        let first=&mut states[0];
        let mut slots=std::mem::take(&mut first.slots);
        for slot in &mut slots {slot.generation=floor;}
        let state=State {slots,free:std::mem::take(&mut first.free),free_runs:None,retired:first.retired,prefix:first.prefix,floor,generation_clock:floor};
        let owner=Arc::new(SlotOwner {members:ids,aligned:true,state:Mutex::new(state)});
        for binding in &mut bindings {**binding=owner.clone();}
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_owners_allow_distinct_counts_and_fail_atomically() {
        let a=SlotArena::new(4,8,32).unwrap();let b=SlotArena::new(4,16,32).unwrap();
        let c=SlotArena::new(2,24,32).unwrap();let d=SlotArena::new(2,32,32).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        SlotArena::bind_aligned_group(&[&c,&d]).unwrap();
        let held=SlotArena::reserve_aligned_group(&[(&a,1,8),(&b,1,16)]).unwrap();
        let requests=[(&d,1,32),(&b,2,16),(&c,1,24),(&a,2,8)];
        let pressure=SlotArena::reserve_aligned_group(&[(&c,2,24),(&d,2,32)]).unwrap();
        assert_eq!(SlotArena::reserve_aligned_group(&requests),Err(ArenaError::Capacity));
        assert_eq!((a.available(),b.available(),c.available(),d.available()),(3,3,0,0));
        SlotArena::free_group(&[(&c,&pressure[0]),(&d,&pressure[1])]).unwrap();
        assert_eq!(SlotArena::reserve_aligned_group(&[(&a,1,8),(&c,1,24)]),Err(ArenaError::Invalid));
        assert_eq!(SlotArena::reserve_aligned_group(&[(&a,1,8),(&b,2,16)]),Err(ArenaError::Invalid));
        let keys=SlotArena::reserve_aligned_group(&requests).unwrap();
        let slots=|index:usize|keys[index].iter().map(|key|key.slot()).collect::<Vec<_>>();
        assert_eq!(slots(0),slots(2));assert_eq!(slots(1),slots(3));
        assert!(!slots(1).contains(&held[0][0].slot()));
        let frees=requests.iter().zip(&keys).map(|((arena,_,_),keys)|(*arena,keys.as_slice())).collect::<Vec<_>>();
        SlotArena::free_group(&frees).unwrap();
        SlotArena::free_group(&[(&a,&held[0]),(&b,&held[1])]).unwrap();
        assert_eq!((a.available(),b.available(),c.available(),d.available()),(4,4,2,2));
    }

    #[test]
    fn qwen_sized_aligned_group_reserves_and_frees_all_components() {
        let arenas=(0..96).map(|_|SlotArena::new(4,8,4).unwrap()).collect::<Vec<_>>();
        let refs=arenas.iter().collect::<Vec<_>>();
        SlotArena::bind_aligned_group(&refs).unwrap();
        let requests=refs.iter().map(|arena|(*arena,2,8)).collect::<Vec<_>>();
        let keys=SlotArena::reserve_aligned_group(&requests).unwrap();
        assert_eq!(keys.len(),96);
        assert!(keys.iter().all(|row|row.iter().map(|key|key.slot()).collect::<Vec<_>>()==vec![0,1]));
        let releases=refs.iter().zip(&keys).map(|(arena,row)|(*arena,row.as_slice())).collect::<Vec<_>>();
        SlotArena::free_group(&releases).unwrap();
        assert!(arenas.iter().all(|arena|arena.available()==4));
    }

    #[test]
    fn mixed_complete_aligned_groups_and_independent_pool_are_one_atomic_decision() {
        let a=SlotArena::new(4,8,32).unwrap();let b=SlotArena::new(4,16,32).unwrap();
        let c=SlotArena::new(3,24,32).unwrap();let d=SlotArena::new(3,32,32).unwrap();let history=SlotArena::new(2,8,32).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();SlotArena::bind_aligned_group(&[&c,&d]).unwrap();
        let held=history.reserve_batch(2,8).unwrap();
        let requests=[(&a,3,8),(&history,1,8),(&d,2,32),(&b,3,16),(&c,2,24)];
        assert_eq!(SlotArena::reserve_aligned_group(&requests),Err(ArenaError::Capacity));
        assert_eq!(a.available(),4);assert_eq!(b.available(),4);assert_eq!(c.available(),3);assert_eq!(d.available(),3);
        history.free_batch(&held).unwrap();let keys=SlotArena::reserve_aligned_group(&requests).unwrap();
        assert_eq!(keys[0].iter().map(|k|k.slot()).collect::<Vec<_>>(),keys[3].iter().map(|k|k.slot()).collect::<Vec<_>>());
        assert_eq!(keys[2].iter().map(|k|k.slot()).collect::<Vec<_>>(),keys[4].iter().map(|k|k.slot()).collect::<Vec<_>>());
        assert!(SlotArena::free_group(&[(&a,&keys[0]),(&history,&keys[1]),(&d,&keys[2]),(&b,&keys[3])]).is_err());
        assert_eq!(a.available(),1);assert_eq!(history.available(),1);
        SlotArena::free_group(&[(&a,&keys[0]),(&history,&keys[1]),(&d,&keys[2]),(&b,&keys[3]),(&c,&keys[4])]).unwrap();
        assert_eq!(a.available(),4);assert_eq!(history.available(),2);
    }

    #[test]
    fn aligned_components_reserve_same_indices_and_forbid_partial_mutation() {
        let a=SlotArena::new(5,8,32).unwrap();let b=SlotArena::new(5,24,32).unwrap();
        a.reserve_prefix(1).unwrap();b.reserve_prefix(1).unwrap();
        SlotArena::bind_aligned_group(&[&b,&a]).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        assert!(a.reserve_batch(1,8).is_err());
        assert!(SlotArena::reserve_group(&[(&a,1,8),(&b,1,24)]).is_err());
        let keys=SlotArena::reserve_aligned_group(&[(&a,3,8),(&b,3,24)]).unwrap();
        assert_eq!(keys[0].iter().map(|k|k.slot()).collect::<Vec<_>>(),vec![1,2,3]);
        assert_eq!(keys[1].iter().map(|k|k.slot()).collect::<Vec<_>>(),vec![1,2,3]);
        assert!(a.free_batch(&keys[0]).is_err());
        assert!(SlotArena::free_group(&[(&a,&keys[0])]).is_err());
        assert!(SlotArena::free_group(&[(&a,&keys[0][..1]),(&b,&keys[1][1..2])]).is_err());
        let pin=b.pin_batch(&[(keys[1][0],Access::Read)]).unwrap();
        assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]),Err(ArenaError::Busy));
        assert_eq!(a.available(),1);drop(pin);
        SlotArena::free_group(&[(&b,&keys[1]),(&a,&keys[0])]).unwrap();
        assert_eq!(a.available(),4);assert_eq!(b.available(),4);
        let again=SlotArena::reserve_aligned_group(&[(&a,4,8),(&b,4,24)]).unwrap();
        assert!(again.iter().flatten().all(|key|key.slot()!=0));
        assert_eq!(again[0].iter().map(|k|k.slot()).collect::<Vec<_>>(),again[1].iter().map(|k|k.slot()).collect::<Vec<_>>());
    }

    #[test]
    fn aligned_binding_rejects_live_or_incompatible_pools_without_partial_bind() {
        let a=SlotArena::new(3,8,32).unwrap();let b=SlotArena::new(3,8,32).unwrap();
        let held=a.reserve_batch(1,8).unwrap();
        assert_eq!(SlotArena::bind_aligned_group(&[&a,&b]),Err(ArenaError::Busy));
        assert!(b.reserve_batch(1,8).is_ok());a.free_batch(&held).unwrap();
        let c=SlotArena::new(3,8,32).unwrap();let d=SlotArena::new(3,8,32).unwrap();
        c.reserve_prefix(1).unwrap();assert_eq!(SlotArena::bind_aligned_group(&[&c,&d]),Err(ArenaError::Invalid));
        assert!(d.reserve_batch(1,8).is_ok());assert!(d.reserve_prefix(1).is_err());
    }

    #[test]
    fn retired_generation_rejects_whole_group_without_consuming_other_arena() {
        let a=SlotArena::new(1,8,4).unwrap();let b=SlotArena::new(2,8,4).unwrap();
        b.inner.binding.read().state.lock().slots[0].generation=u64::MAX-1;
        let last=b.reserve_batch(1,8).unwrap();b.free_batch(&last).unwrap();
        assert_eq!(SlotArena::reserve_group(&[(&a,1,8),(&b,2,8)]).unwrap_err(),ArenaError::Exhausted);
        assert_eq!(a.available(),1);assert_eq!(a.reserve_batch(1,8).unwrap()[0].generation(),1);
        // Permanent impossibility must not be hidden by an earlier full pool.
        assert_eq!(SlotArena::reserve_group(&[(&a,1,8),(&b,2,8)]).unwrap_err(),ArenaError::Exhausted);
    }

    #[test]
    fn group_free_retires_max_generation_without_recycling_it() {
        let a=SlotArena::new(2,8,4).unwrap();let b=SlotArena::new(1,8,4).unwrap();
        a.inner.binding.read().state.lock().slots[0].generation=u64::MAX-1;
        let keys=SlotArena::reserve_group(&[(&b,1,8),(&a,1,8)]).unwrap();
        SlotArena::free_group(&[(&b,&keys[0]),(&a,&keys[1])]).unwrap();
        assert_eq!(a.available(),1);assert_eq!(b.available(),1);
        let next=a.reserve_batch(1,8).unwrap();assert_ne!(next[0].slot(),keys[1][0].slot());
    }
}

#[cfg(test)]
mod shared_domain_tests {
    use super::*;

    #[test]
    fn shared_owner_matches_single_arena_under_fragmentation_and_failed_frees() {
        let arenas=(1..=4).map(|i|SlotArena::with_generation_floor(17,i*8,17,9).unwrap()).collect::<Vec<_>>();
        let reference=SlotArena::with_generation_floor(17,8,17,9).unwrap();
        for arena in arenas.iter().chain(std::iter::once(&reference)) {arena.reserve_prefix(1).unwrap();}
        SlotArena::bind_aligned_group(&arenas.iter().collect::<Vec<_>>()).unwrap();
        let mut live:Vec<(Vec<Vec<SlotKey>>,Vec<SlotKey>)>=Vec::new();
        let mut seed=7u64;
        for _ in 0..1000 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if live.is_empty() || seed%3!=0 {
                let count=1+(seed>>32) as usize%5;
                let actual=SlotArena::reserve_aligned_group(&arenas.iter().enumerate().map(|(i,a)|(a,count,(i+1)*8)).collect::<Vec<_>>());
                let expected=reference.reserve_batch(count,8);
                match (actual,expected) {
                    (Ok(keys),Ok(reference_keys))=>{
                        for row in &keys {assert_eq!(row.iter().map(|k|(k.slot,k.generation)).collect::<Vec<_>>(),
                            reference_keys.iter().map(|k|(k.slot,k.generation)).collect::<Vec<_>>());}
                        live.push((keys,reference_keys));
                    },
                    (Err(a),Err(b))=>assert_eq!(a,b),
                    other=>panic!("domain/reference allocation diverged: {other:?}"),
                }
            } else {
                let (mut keys,reference_keys)=live.swap_remove((seed>>32) as usize%live.len());
                let pin=arenas[2].pin_batch(&[(keys[2][0],Access::Read)]).unwrap();
                let free=|keys:&Vec<Vec<SlotKey>>|SlotArena::free_group(&arenas.iter().zip(keys).map(|(a,k)|(a,k.as_slice())).collect::<Vec<_>>());
                assert_eq!(free(&keys),Err(ArenaError::Busy));
                assert!(keys.iter().zip(&arenas).all(|(row,a)|row.iter().all(|k|a.validate(*k).is_ok())));
                drop(pin);
                // Only the owner's free order matters; other receipt orders
                // must neither duplicate inventory nor change future choices.
                keys[1].reverse();keys[3].reverse();free(&keys).unwrap();
                reference.free_batch(&reference_keys).unwrap();
                assert!(keys.iter().zip(&arenas).all(|(row,a)|row.iter().all(|k|a.validate(*k).is_err())));
            }
            assert!(arenas.iter().all(|a|a.available()==reference.available()));
        }
    }

    #[test]
    fn permanently_retired_domain_rejects_without_waiting_or_consuming_other_groups() {
        let a=SlotArena::with_generation_floor(2,8,8,u64::MAX-1).unwrap();
        let b=SlotArena::with_generation_floor(2,16,8,7).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        let keys=SlotArena::reserve_aligned_group(&[(&a,2,8),(&b,2,16)]).unwrap();
        assert!(keys.iter().flatten().all(|key|key.generation==u64::MAX));
        SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]).unwrap();
        assert_eq!((a.usable_capacity(),b.usable_capacity()),(0,0));
        let c=SlotArena::new(2,24,8).unwrap();
        let requests=[(&c,1,24),(&b,1,16),(&a,1,8)];
        assert_eq!(SlotArena::reserve_aligned_group(&requests),Err(ArenaError::Exhausted));
        assert_eq!(c.available(),2);
        assert_eq!(c.reserve_batch(1,24).unwrap()[0].generation(),1);
    }

    #[test]
    fn rebuilt_domains_preserve_prefixes_and_advance_all_member_generation_floors() {
        let a=SlotArena::with_generation_floor(3,8,8,7).unwrap();
        let b=SlotArena::with_generation_floor(3,16,8,11).unwrap();
        a.reserve_prefix(1).unwrap();b.reserve_prefix(1).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        assert_eq!((a.generation_floor(),b.generation_floor()),(11,11));
        let keys=SlotArena::reserve_aligned_group(&[(&a,2,8),(&b,2,16)]).unwrap();
        assert!(keys.iter().flatten().all(|key|key.slot>=1 && key.generation==12));
        SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]).unwrap();
        assert_eq!((a.available(),b.available()),(2,2));
        assert!(a.validate(keys[0][0]).is_err());
        SlotArena::bind_aligned_group(&[&b,&a]).unwrap();
        let next=SlotArena::reserve_aligned_group(&[(&a,2,8),(&b,2,16)]).unwrap();
        assert!(next.iter().flatten().all(|key|key.generation==13));
        SlotArena::free_group(&[(&a,&next[0]),(&b,&next[1])]).unwrap();
        let used=SlotArena::with_generation_floor(3,8,8,7).unwrap();
        let prior=used.reserve_batch(1,8).unwrap();used.free_batch(&prior).unwrap();
        assert_eq!(used.reserve_prefix(1),Err(ArenaError::Busy));
        assert_eq!(SlotArena::bind_aligned_group(&[&used]),Err(ArenaError::Busy));
    }
    #[test]
    fn aligned_members_have_one_free_owner_and_keep_independent_io_pins() {
        let a=SlotArena::new(8,8,8).unwrap();let b=SlotArena::new(8,16,8).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        let da=a.inner.binding.read().clone();
        let db=b.inner.binding.read().clone();
        assert!(Arc::ptr_eq(&da,&db));
        assert_eq!(da.state.lock().slots.len(),8);
        assert_eq!(Arc::strong_count(&da),4);
        let keys=SlotArena::reserve_aligned_group(&[(&a,2,8),(&b,2,16)]).unwrap();
        let pa=a.pin_batch(&[(keys[0][0],Access::Write)]).unwrap();
        let pb=b.pin_batch(&[(keys[1][0],Access::Write)]).unwrap();
        assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]),Err(ArenaError::Busy));
        drop(pa);drop(pb);
        let mut reverse=keys[1].clone();reverse.reverse();
        SlotArena::free_group(&[(&a,&keys[0]),(&b,&reverse)]).unwrap();
        assert_eq!(da.state.lock().free.len(),8);
        let c=SlotArena::new(8,8,8).unwrap();
        assert!(!c.inner.binding.read().aligned);
        assert_eq!(c.available(),8);
    }
}

#[cfg(test)]
mod owner_fence_tests {
    use super::*;
    #[test]
    fn physical_release_keeps_capacity_and_rejects_new_access_until_completion() {
        let a=SlotArena::new(2,8,4).unwrap();let b=SlotArena::new(2,16,4).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        let keys=SlotArena::reserve_aligned_group(&[(&a,2,8),(&b,2,16)]).unwrap();
        let release=SlotArena::begin_free_group(&[(&a,&keys[0]),(&b,&keys[1])]).unwrap();
        assert_eq!((a.available(),b.available()),(0,0));
        assert_eq!(SlotArena::reserve_aligned_group(&[(&a,1,8),(&b,1,16)]),Err(ArenaError::Capacity));
        assert!(matches!(a.pin_batch(&[(keys[0][0],Access::Read)]),Err(ArenaError::Busy)));
        assert!(matches!(b.retain_batch(&keys[1]),Err(ArenaError::Busy)));
        assert!(matches!(SlotArena::begin_free_group(&[(&a,&keys[0]),(&b,&keys[1])]),Err(ArenaError::Busy)));
        release.complete();assert_eq!((a.available(),b.available()),(2,2));
        assert_eq!(a.validate(keys[0][0]),Err(ArenaError::Stale));
    }
    #[test]
    fn abandoned_release_quarantines_only_its_logical_extent() {
        let a=SlotArena::new(3,8,4).unwrap();let b=SlotArena::new(3,16,4).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        let keys=SlotArena::reserve_aligned_group(&[(&a,2,8),(&b,2,16)]).unwrap();
        drop(SlotArena::begin_free_group(&[(&a,&keys[0][..1]),(&b,&keys[1][..1])]).unwrap());
        assert_eq!(a.validate(keys[0][0]),Err(ArenaError::Quarantined));
        assert_eq!(b.validate(keys[1][0]),Err(ArenaError::Quarantined));
        SlotArena::free_group(&[(&a,&keys[0][1..]),(&b,&keys[1][1..])]).unwrap();
        assert_eq!((a.available(),b.available()),(2,2));
    }
    #[test]
    fn member_writes_are_independent_but_retention_and_unknown_fences_are_shared() {
        let a=SlotArena::new(1,8,4).unwrap();let b=SlotArena::new(1,16,4).unwrap();
        SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
        let keys=SlotArena::reserve_aligned_group(&[(&a,1,8),(&b,1,16)]).unwrap();
        let writer=a.pin_batch(&[(keys[0][0],Access::Write)]).unwrap();
        let reader=b.pin_batch(&[(keys[1][0],Access::Read)]).unwrap();
        assert!(matches!(a.pin_batch(&[(keys[0][0],Access::Read)]),Err(ArenaError::Busy)));
        assert!(matches!(b.pin_batch(&[(keys[1][0],Access::Write)]),Err(ArenaError::Busy)));
        let retained=b.retain_batch(&keys[1]).unwrap();drop(writer);drop(reader);
        assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]),Err(ArenaError::Busy));
        retained.quarantine();drop(retained);
        assert_eq!(a.validate(keys[0][0]),Err(ArenaError::Quarantined));
    }
    #[test]
    fn concurrent_bind_and_first_reservation_cannot_lose_an_allocation() {
        for _ in 0..100 {
            let a=SlotArena::new(1,8,4).unwrap();let b=SlotArena::new(1,16,4).unwrap();
            let ready=Arc::new(std::sync::Barrier::new(2));let other=a.clone();let go=ready.clone();
            let task=std::thread::spawn(move || {go.wait();other.reserve_batch(1,8)});
            ready.wait();let bound=SlotArena::bind_aligned_group(&[&a,&b]);let reserved=task.join().unwrap();
            match (bound,reserved) {
                (Ok(()),Err(ArenaError::Invalid))=>assert_eq!(a.available(),1),
                (Err(ArenaError::Busy),Ok(keys))=>{assert_eq!(a.available(),0);a.free_batch(&keys).unwrap();},
                other=>panic!("binding/reservation race lost ownership: {other:?}"),
            }
        }
    }
}

#[cfg(test)]
mod member_storage_tests {
    use super::*;
    #[test]
    fn sparse_member_access_preserves_peer_content_and_reuse_fences() {
        let arenas=(0..8).map(|i|SlotArena::new(2,(i+1)*8,8).unwrap()).collect::<Vec<_>>();
        SlotArena::bind_aligned_group(&arenas.iter().rev().collect::<Vec<_>>()).unwrap();
        let requests=arenas.iter().enumerate().map(|(i,a)|(a,2,(i+1)*8)).collect::<Vec<_>>();
        let keys=SlotArena::reserve_aligned_group(&requests).unwrap();
        // Touch the last member first, then a lower member; their IO is independent.
        let last=arenas[7].content_records(&keys[7]).unwrap();
        let first=arenas[0].content_records(&keys[0]).unwrap();
        assert!(!Arc::ptr_eq(&last[0],&first[0]));
        last[0].handoff();last[0].set_phase(ReplicaPhase::Ready);
        assert!(first[0].writable());assert_eq!(first[0].phase(),ReplicaPhase::Writing);
        let read=arenas[7].pin_batch(&[(keys[7][0],Access::Read)]).unwrap();
        let write=arenas[0].pin_batch(&[(keys[0][0],Access::Write)]).unwrap();
        let groups=arenas.iter().zip(&keys).map(|(a,k)|(a,k.as_slice())).collect::<Vec<_>>();
        assert_eq!(SlotArena::free_group(&groups),Err(ArenaError::Busy));
        drop(write);assert_eq!(SlotArena::free_group(&groups),Err(ArenaError::Busy));drop(read);
        first[0].acquire().unwrap();assert_eq!(SlotArena::free_group(&groups),Err(ArenaError::Busy));first[0].release();
        SlotArena::free_group(&groups).unwrap();
        assert!(arenas.iter().all(|a|a.available()==2));
        assert_eq!(last[0].acquire(),Err(ArenaError::Stale));
        assert!(!first[0].writable());
        let fresh=SlotArena::reserve_aligned_group(&requests).unwrap();
        let current=arenas[0].content_records(&fresh[0]).unwrap();
        assert!(current.iter().all(|c|c.writable() && c.count()==0 && c.phase()==ReplicaPhase::Writing));
        assert!(current.iter().all(|c|first.iter().all(|old|!Arc::ptr_eq(c,old))));
        let writer=arenas[7].pin_batch(&[(fresh[7][0],Access::Write)]).unwrap();drop(writer);
        SlotArena::free_group(&arenas.iter().zip(&fresh).map(|(a,k)|(a,k.as_slice())).collect::<Vec<_>>()).unwrap();
    }
    #[test]
    #[ignore="explicit registered slot member lifecycle benchmark"]
    fn slot_member_lifecycle_local_cost() {
        for ranks in [1,8,32] {for pages in [256,2048] {
            let arenas=(0..ranks).map(|i|SlotArena::new(pages,(i+1)*8,pages).unwrap()).collect::<Vec<_>>();
            SlotArena::bind_aligned_group(&arenas.iter().collect::<Vec<_>>()).unwrap();
            let requests=arenas.iter().enumerate().map(|(i,a)|(a,pages,(i+1)*8)).collect::<Vec<_>>();
            for round in 0..3 {
                let started=std::time::Instant::now();let keys=SlotArena::reserve_aligned_group(&requests).unwrap();
                let records=arenas.iter().zip(&keys).map(|(a,k)|a.content_records(k).unwrap()).collect::<Vec<_>>();
                let content_us=started.elapsed().as_micros();
                let access=keys.iter().map(|keys|keys.iter().map(|k|(*k,Access::Write)).collect::<Vec<_>>()).collect::<Vec<_>>();
                let started=std::time::Instant::now();
                let pins=arenas.iter().zip(&access).map(|(a,k)|a.pin_batch(k).unwrap()).collect::<Vec<_>>();drop(pins);
                let pins_us=started.elapsed().as_micros();
                let groups=arenas.iter().zip(&keys).map(|(a,k)|(a,k.as_slice())).collect::<Vec<_>>();
                let started=std::time::Instant::now();SlotArena::free_group(&groups).unwrap();let free_us=started.elapsed().as_micros();
                assert!(arenas.iter().all(|a|a.available()==pages));
                assert!(records.iter().flatten().all(|c|!c.writable() && c.acquire()==Err(ArenaError::Stale)));
                eprintln!("member_lifecycle ranks={ranks} pages={pages} round={round} content_us={content_us} pins_us={pins_us} free_us={free_us}");
            }
        }}
    }
}
