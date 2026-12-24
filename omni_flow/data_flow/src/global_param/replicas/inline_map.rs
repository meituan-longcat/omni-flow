//! Small native metadata maps keep their sole entry inline. Cardinality, keys
//! and values retain ordinary map semantics; this is no ownership registry.
use std::{borrow::Borrow, collections::HashMap, hash::Hash, ops::Index};

pub(super) enum InlineMap<K,V> {
    Empty,
    One((K,V)),
    Many(HashMap<K,V,ahash::RandomState>),
}
impl<K,V> Default for InlineMap<K,V> {fn default()->Self {Self::Empty}}
impl<K:Eq+Hash,V> InlineMap<K,V> {
    pub(super) fn len(&self)->usize {match self {Self::Empty=>0,Self::One(_)=>1,Self::Many(rows)=>rows.len()}}
    pub(super) fn is_empty(&self)->bool {self.len()==0}
    pub(super) fn iter(&self)->impl Iterator<Item=(&K,&V)> {
        let single=match self {Self::One(row)=>Some(row),_=>None};
        let many=match self {Self::Many(rows)=>Some(rows),_=>None};
        single.into_iter().map(|(key,row)|(key,row)).chain(many.into_iter().flat_map(|rows|rows.iter()))
    }
    pub(super) fn values(&self)->impl Iterator<Item=&V> {self.iter().map(|(_,value)|value)}
    pub(super) fn into_values(self)->impl Iterator<Item=V> {
        let (one,many)=match self {
            Self::Empty=>(None,None),Self::One((_,value))=>(Some(value),None),Self::Many(rows)=>(None,Some(rows)),
        };
        one.into_iter().chain(many.into_iter().flat_map(|rows|rows.into_values()))
    }
    pub(super) fn keys(&self)->impl Iterator<Item=&K> {self.iter().map(|(key,_)|key)}
    pub(super) fn get<Q:Eq+Hash+?Sized>(&self,key:&Q)->Option<&V> where K:Borrow<Q> {match self {
        Self::Empty=>None,Self::One((held,value))=>(held.borrow()==key).then_some(value),Self::Many(rows)=>rows.get(key),
    }}
    pub(super) fn get_mut<Q:Eq+Hash+?Sized>(&mut self,key:&Q)->Option<&mut V> where K:Borrow<Q> {match self {
        Self::Empty=>None,Self::One((held,value))=>((*held).borrow()==key).then_some(value),Self::Many(rows)=>rows.get_mut(key),
    }}
    pub(super) fn contains_key<Q:Eq+Hash+?Sized>(&self,key:&Q)->bool where K:Borrow<Q> {self.get(key).is_some()}
    pub(super) fn insert(&mut self,key:K,value:V)->Option<V> {
        match self {
            Self::Empty=>{*self=Self::One((key,value));None},
            Self::One((held,row)) if *held==key=>Some(std::mem::replace(row,value)),
            Self::One(_)=>{
                let Self::One((held,row))=std::mem::take(self) else {unreachable!()};
                let mut rows=HashMap::with_capacity_and_hasher(2,ahash::RandomState::new());
                rows.insert(held,row);rows.insert(key,value);*self=Self::Many(rows);None
            },
            Self::Many(rows)=>rows.insert(key,value),
        }
    }
    pub(super) fn remove<Q:Eq+Hash+?Sized>(&mut self,key:&Q)->Option<V> where K:Borrow<Q> {
        match self {
            Self::Empty=>None,
            Self::One((held,_))=>if (*held).borrow()==key {
                let Self::One((_,value))=std::mem::take(self) else {unreachable!()};Some(value)
            } else {None},
            Self::Many(rows)=>{
                let removed=rows.remove(key);
                if rows.len()<=1 {*self=std::mem::take(rows).into_iter().next().map_or(Self::Empty,Self::One);}
                removed
            },
        }
    }
}
impl<K:Eq+Hash,V,Q:Eq+Hash+?Sized> Index<&Q> for InlineMap<K,V> where K:Borrow<Q> {
    type Output=V;
    fn index(&self,key:&Q)->&Self::Output {self.get(key).expect("present native metadata key")}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc,Mutex};
    struct Owned {id:u64,dropped:Arc<Mutex<Vec<u64>>>}
    impl Drop for Owned {fn drop(&mut self) {self.dropped.lock().unwrap().push(self.id);}}
    #[test]
    fn consuming_values_transfers_each_value_and_drops_unconsumed_values_once() {
        for count in [0u64,1,4] {
            let dropped=Arc::new(Mutex::new(Vec::new()));let mut map=InlineMap::default();
            for id in 0..count {map.insert(id,Owned {id,dropped:dropped.clone()});}
            let mut values=map.into_values();let first=values.next();
            assert!(dropped.lock().unwrap().is_empty());
            drop(values);assert_eq!(dropped.lock().unwrap().len(),count.saturating_sub(1) as usize);
            drop(first);let mut ids=dropped.lock().unwrap().clone();ids.sort_unstable();
            assert_eq!(ids,(0..count).collect::<Vec<_>>());
        }
    }
    #[test]
    fn representation_transitions_preserve_borrowed_keys_and_exact_value_drop() {
        let dropped=Arc::new(Mutex::new(Vec::new()));
        let mut map=InlineMap::default();let mut reference=HashMap::new();let mut created=0u64;
        let mut state=17u64;
        for step in 0..3000 {
            state=state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let key=format!("key-{}",(state>>32)%5);
            match step%3 {
                0=>{let id=created;created+=1;reference.insert(key.clone(),id);drop(map.insert(key,Owned {id,dropped:dropped.clone()}));},
                1=>assert_eq!(map.remove(key.as_str()).map(|value|value.id),reference.remove(&key)),
                _=>assert_eq!(map.get_mut(key.as_str()).map(|value|value.id),reference.get(&key).copied()),
            }
            assert_eq!(map.len(),reference.len());
            assert_eq!(map.iter().map(|(key,value)|(key.clone(),value.id)).collect::<HashMap<_,_>>(),reference);
        }
        for key in reference.keys().cloned().collect::<Vec<_>>() {drop(map.remove(key.as_str()));}
        assert!(matches!(map,InlineMap::Empty));
        drop(map);
        let mut observed=dropped.lock().unwrap().clone();observed.sort_unstable();
        assert_eq!(observed,(0..created).collect::<Vec<_>>());
    }
}
