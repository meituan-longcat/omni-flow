//! Native retention of terminal outcomes. Live operations can pin their key;
//! expiry releases values outside locks and never enters Python or owns IO.
use super::Notify;
use std::{collections::{HashMap,HashSet},hash::Hash,sync::{Arc,Mutex,Weak},time::{Duration,Instant}};

type Result<T> = std::result::Result<T, &'static str>;
struct Entry<V> {generation:u64,deadline:Instant,value:V}
struct State<K,V> {entries:HashMap<K,Entry<V>>,protected:HashSet<K>,next:u64,cleaning:bool}
struct Inner<K,V> {pid:u32,state:Mutex<State<K,V>>,changed:Arc<Notify>,expired:Option<Arc<dyn Fn(K,u64,V)+Send+Sync>>}
pub struct RetentionMap<K,V> {inner:Arc<Inner<K,V>>}
impl<K,V> Drop for RetentionMap<K,V> {
    fn drop(&mut self) {
        if self.inner.pid!=crate::process::current_pid() {std::mem::forget(self.inner.clone());}
        else {self.inner.changed.notify_one();}
    }
}
impl<K,V> Default for RetentionMap<K,V>
where K:Eq+Hash+Clone+Send+'static,V:Clone+Send+'static {
    fn default()->Self {Self {inner:Arc::new(Inner {pid:crate::process::current_pid(),changed:Arc::new(Notify::new()),
        expired:None,state:Mutex::new(State {entries:HashMap::new(),protected:HashSet::new(),next:1,cleaning:false})})}}
}
impl<K,V> RetentionMap<K,V>
where K:Eq+Hash+Clone+Send+'static,V:Clone+Send+'static {
    /// Called only on expiry, outside all retention locks. The callback must
    /// validate its domain generation before retiring associated metadata.
    pub fn with_expiry(callback:impl Fn(K,u64,V)+Send+Sync+'static)->Self {
        let mut owner=Self::default();
        Arc::get_mut(&mut owner.inner).unwrap().expired=Some(Arc::new(callback));
        owner
    }
    fn check(&self)->Result<()> {
        if self.inner.pid!=crate::process::current_pid() {Err("retention owner inherited across fork")} else {Ok(())}
    }
    fn expired(state:&State<K,V>,key:&K,now:Instant)->bool {
        !state.protected.contains(key) && state.entries.get(key).is_some_and(|entry|entry.deadline<=now)
    }
    fn start(&self,start:bool) {
        self.inner.changed.notify_one();
        if start {
            let owner=Arc::downgrade(&self.inner);
            let changed=self.inner.changed.clone();
            crate::task::Task::spawn_background(clean(owner,changed));
        }
    }
    pub fn insert_first(&self,key:K,value:V,retention:Duration)->Result<u64> {
        self.insert(key,value,retention,true,None)
    }
    /// A matching token preserves the original deadline when re-observing the
    /// same terminal failure. New outcomes receive a fresh monotonic deadline.
    pub fn replace(&self,key:K,value:V,retention:Duration,preserve:Option<u64>)->Result<u64> {
        self.insert(key,value,retention,false,preserve)
    }
    fn insert(&self,key:K,value:V,retention:Duration,first:bool,preserve:Option<u64>)->Result<u64> {
        self.check()?;
        let now=Instant::now();
        let deadline=now.checked_add(retention).ok_or("retention deadline overflow")?;
        let mut incoming=Some(value);
        let expired_key=key.clone();
        let (generation,retired,start,expired)={
            let mut state=self.inner.state.lock().unwrap();
            let expired=Self::expired(&state,&key,now);
            let existing=state.entries.get(&key).filter(|_|!Self::expired(&state,&key,now));
            let (generation,retired)=if first && existing.is_some() {(existing.unwrap().generation,None)}
            else {
                let deadline=existing.filter(|entry|Some(entry.generation)==preserve)
                    .map_or(deadline,|entry|entry.deadline);
                let generation=state.next;
                // Check before replacing any value, so even exhaustion drops
                // retained values only after the lock has been released.
                state.next=state.next.checked_add(1).ok_or("retention identity exhausted")?;
                let retired=state.entries.insert(key,Entry {generation,deadline,value:incoming.take().unwrap()});
                (generation,retired)
            };
            let start=!state.cleaning;state.cleaning=true;
            (generation,retired,start,expired)
        };
        if expired {if let (Some(callback),Some(entry))=(&self.inner.expired,retired) {callback(expired_key,entry.generation,entry.value);}}
        else {drop(retired);}
        drop(incoming);
        self.start(start);
        Ok(generation)
    }
    pub fn get(&self,key:&K)->Result<Option<(u64,V)>> {
        self.check()?;
        let (value,retired)={
            let mut state=self.inner.state.lock().unwrap();
            if Self::expired(&state,key,Instant::now()) {(None,state.entries.remove(key))}
            else {(state.entries.get(key).map(|entry|(entry.generation,entry.value.clone())),None)}
        };
        if let (Some(callback),Some(entry))=(&self.inner.expired,retired) {callback(key.clone(),entry.generation,entry.value);}
        Ok(value)
    }
    pub fn remove(&self,key:&K)->Result<()> {
        self.check()?;
        let retired=self.inner.state.lock().unwrap().entries.remove(key);
        drop(retired);self.inner.changed.notify_one();Ok(())
    }
    /// Protect only retention, never the resource itself. The domain owner
    /// controls this bit from its real pending-operation ledger.
    pub fn protect(&self,key:K,protected:bool)->Result<()> {
        self.check()?;
        let start={let mut state=self.inner.state.lock().unwrap();
            if protected {state.protected.insert(key);} else {state.protected.remove(&key);}
            let start=!state.cleaning && !state.entries.is_empty();
            if start {state.cleaning=true;}start};
        self.start(start);Ok(())
    }
    pub fn snapshot(&self)->Result<Vec<(K,u64,V)>> {
        self.check()?;
        let state=self.inner.state.lock().unwrap();let now=Instant::now();
        Ok(state.entries.iter().filter(|(key,_)|!Self::expired(&state,key,now))
            .map(|(key,entry)|(key.clone(),entry.generation,entry.value.clone())).collect())
    }
}
async fn clean<K,V>(owner:Weak<Inner<K,V>>,changed:Arc<Notify>)
where K:Eq+Hash+Clone+Send+'static,V:Clone+Send+'static {
    loop {
        let Some(inner)=owner.upgrade() else {break;};
        let (deadline,retired)={
            let mut state=inner.state.lock().unwrap();let now=Instant::now();
            let expired=state.entries.iter().filter(|(key,entry)|entry.deadline<=now && !state.protected.contains(*key))
                .map(|(key,_)|key.clone()).collect::<Vec<_>>();
            let retired=expired.into_iter().filter_map(|key|state.entries.remove(&key).map(|entry|(key,entry))).collect::<Vec<_>>();
            let deadline=state.entries.iter().filter(|(key,_)|!state.protected.contains(*key))
                .map(|(_,entry)|entry.deadline).min();
            // This flag changes under the same lock as insertion. A concurrent
            // signal cannot miss the transition to an idle observer.
            if deadline.is_none() {state.cleaning=false;}
            (deadline,retired)
        };
        for (key,entry) in retired {if let Some(callback)=&inner.expired {callback(key,entry.generation,entry.value);}}
        drop(inner);
        let Some(deadline)=deadline else {break;};
        let signal=changed.clone();
        if super::observe(async move {signal.notified().await;},Some(deadline.saturating_duration_since(Instant::now()))).await.is_err() {
            if let Some(inner)=owner.upgrade() {inner.state.lock().unwrap().cleaning=false;}
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    struct Dropped(mpsc::Sender<()>);
    impl Drop for Dropped {fn drop(&mut self) {let _=self.0.send(());}}
    #[test]
    fn earlier_deadline_wakes_observer_and_expiry_drops_without_lookup() {
        let map=RetentionMap::default();
        let (later,later_drop)=mpsc::channel();let (earlier,early_drop)=mpsc::channel();
        map.insert_first("later",Arc::new(Dropped(later)),Duration::from_secs(30)).unwrap();
        map.insert_first("earlier",Arc::new(Dropped(earlier)),Duration::from_millis(5)).unwrap();
        early_drop.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(later_drop.try_recv().is_err());
        drop(map);
        later_drop.recv_timeout(Duration::from_secs(3)).unwrap();
    }
    #[test]
    fn pending_key_defers_expiry_and_unprotect_restarts_observer() {
        let map=RetentionMap::default();let (done,dropped)=mpsc::channel();
        map.protect("pending",true).unwrap();
        map.insert_first("pending",Arc::new(Dropped(done)),Duration::ZERO).unwrap();
        assert!(map.get(&"pending").unwrap().is_some());
        assert!(dropped.try_recv().is_err());
        map.protect("pending",false).unwrap();
        dropped.recv_timeout(Duration::from_secs(3)).unwrap();
    }
    #[test]
    fn first_failure_is_sticky_and_reobservation_can_preserve_deadline() {
        let map=RetentionMap::default();
        let first=map.insert_first("key",1,Duration::from_secs(30)).unwrap();
        assert_eq!(map.insert_first("key",2,Duration::ZERO).unwrap(),first);
        assert_eq!(map.get(&"key").unwrap(),Some((first,1)));
        let next=map.replace("key",3,Duration::ZERO,Some(first)).unwrap();
        assert_eq!(map.get(&"key").unwrap(),Some((next,3)));
        map.replace("key",4,Duration::ZERO,None).unwrap();
        assert_eq!(map.get(&"key").unwrap(),None);
    }
}
