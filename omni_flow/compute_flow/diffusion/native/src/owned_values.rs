//! Opaque business payload retention, shared by compute requests and tensor
//! projections. This is local ownership only; it cannot complete an MM fence.
use std::collections::HashMap;
struct Entry<T> {group:String,ordinal:u64,value:T}
pub struct OwnedValues<T> {entries:HashMap<String,Entry<T>>,ordinal:u64,draining:bool}
impl<T> Default for OwnedValues<T> {
    fn default()->Self {Self {entries:HashMap::new(),ordinal:0,draining:false}}
}
impl<T:Clone> OwnedValues<T> {
    pub fn draining(&self)->bool {self.draining}
    pub fn begin_drain(&mut self) {self.draining=true;}
    pub fn contains(&self,key:&str)->bool {self.entries.contains_key(key)}
    pub fn len(&self)->usize {self.entries.len()}
    pub fn insert(&mut self,key:String,group:String,value:&T)->Result<(),String> {
        if self.draining {return Err("owner is draining and rejects new values".into());}
        if self.entries.contains_key(&key) {return Err(format!("value already registered: {key}"));}
        let next=self.ordinal.checked_add(1).ok_or("value ordinal overflow")?;
        self.entries.insert(key,Entry {group,ordinal:self.ordinal,value:value.clone()});self.ordinal=next;Ok(())
    }
    pub fn get(&self,key:&str)->Option<&T> {self.entries.get(key).map(|entry|&entry.value)}
    pub fn replace(&mut self,key:String,group:String,value:&T)->Result<Option<T>,String> {
        if self.draining {return Err("owner is draining and rejects new values".into());}
        if let Some(entry)=self.entries.get_mut(&key) {
            entry.group=group;
            return Ok(Some(std::mem::replace(&mut entry.value,value.clone())));
        }
        self.insert(key,group,value)?;Ok(None)
    }
    /// Validate the entire logical handoff before changing the original index.
    /// Returned payloads must be dropped after the caller releases its lock.
    pub fn update_atomic(&mut self, values:&[(String,T)], remove:&[String], replace:bool)->Result<Vec<T>,String> {
        use std::collections::HashSet;
        if self.draining && !values.is_empty() {return Err("owner is draining and rejects new values".into());}
        let removed=remove.iter().collect::<HashSet<_>>();
        let mut names=HashSet::new();
        let mut inserted=0u64;
        for (key,_) in values {
            if !names.insert(key) {return Err(format!("duplicate value in atomic update: {key}"));}
            let exists=self.contains(key);
            if exists && !replace {return Err(format!("value already registered: {key}"));}
            if !exists || removed.contains(key) {inserted=inserted.checked_add(1).ok_or("value ordinal overflow")?;}
        }
        self.ordinal.checked_add(inserted).ok_or("value ordinal overflow")?;
        let mut previous=remove.iter().filter_map(|key|self.remove(key)).collect::<Vec<_>>();
        for (key,value) in values {
            // All admission, duplicate and ordinal checks are complete above.
            if let Some(old)=self.replace(key.clone(),key.clone(),value)? {previous.push(old);}
        }
        Ok(previous)
    }
    pub fn values(&self)->Vec<&T> {
        let mut entries=self.entries.values().collect::<Vec<_>>();entries.sort_by_key(|entry|entry.ordinal);
        entries.into_iter().map(|entry|&entry.value).collect()
    }
    pub fn items(&self)->Vec<(&str,&T)> {
        let mut entries=self.entries.iter().collect::<Vec<_>>();entries.sort_by_key(|(_,entry)|entry.ordinal);
        entries.into_iter().map(|(key,entry)|(key.as_str(),&entry.value)).collect()
    }
    pub fn remove(&mut self,key:&str)->Option<T> {self.entries.remove(key).map(|entry|entry.value)}
    pub fn remove_group(&mut self,group:&str)->Vec<T> {
        let keys=self.entries.iter().filter(|(_,entry)|entry.group==group).map(|(key,_)|key.clone()).collect::<Vec<_>>();
        keys.into_iter().filter_map(|key|self.remove(&key)).collect()
    }
    pub fn clear_values(&mut self)->Vec<T> {self.entries.drain().map(|(_,entry)|entry.value).collect()}
    pub fn clear(&mut self)->Vec<T> {self.draining=true;self.clear_values()}
}

#[cfg(test)]
mod atomic_tests {
    use super::*;
    #[test]
    fn failed_update_preserves_original_and_all_additions() {
        let mut values=OwnedValues::default();
        values.insert("old".into(),"group".into(),&1).unwrap();
        assert!(values.update_atomic(&[("new".into(),2),("old".into(),3)],&["old".into()],false).is_err());
        assert_eq!(values.get("old"),Some(&1));
        assert!(!values.contains("new"));
        values.ordinal=u64::MAX;
        assert!(values.update_atomic(&[("new".into(),2)],&["old".into()],true).is_err());
        assert_eq!(values.get("old"),Some(&1));
    }
    #[test]
    fn replacement_returns_all_old_owners_and_keeps_declared_order() {
        let mut values=OwnedValues::default();
        values.insert("first".into(),"group".into(),&1).unwrap();
        values.insert("second".into(),"group".into(),&2).unwrap();
        assert_eq!(values.update_atomic(&[("second".into(),3),("third".into(),4)],
            &["first".into(),"first".into()],true).unwrap(),vec![1,2]);
        assert_eq!(values.items(),vec![("second",&3),("third",&4)]);
    }
}
