//! Weak session membership on a physical resource; no request registry.
use crate::types::{DataFlowError,Result};
use parking_lot::Mutex;
use std::{collections::HashMap,ops::Deref,sync::{Arc,Weak}};

pub(crate) trait SessionResource:Sized {
    fn session_users(&self)->&SessionUsers<Self>;
}
pub(crate) struct SessionUsers<T:SessionResource> {
    users:Mutex<HashMap<String,Weak<SessionUse<T>>>>,
}
impl<T:SessionResource> Default for SessionUsers<T> {
    fn default()->Self {Self {users:Mutex::new(HashMap::new())}}
}
struct SessionUse<T:SessionResource> {resource:Arc<T>,session:String}
impl<T:SessionResource> Drop for SessionUse<T> {
    fn drop(&mut self) {
        let mut users=self.resource.session_users().users.lock();
        if users.get(&self.session).is_some_and(|old|old.as_ptr()==self as *const Self) {
            users.remove(&self.session);
        }
    }
}
// A session owns one physical pin. Views/consumers share that session pin;
// unnamed staging and cache resources retain their existing direct pin.
pub(crate) struct SessionRef<T:SessionResource>(Reference<T>);
enum Reference<T:SessionResource> {Direct(Arc<T>),Session(Arc<SessionUse<T>>)}
impl<T:SessionResource> Clone for SessionRef<T> {
    fn clone(&self)->Self {Self(match &self.0 {Reference::Direct(r)=>Reference::Direct(r.clone()),Reference::Session(r)=>Reference::Session(r.clone())})}
}
impl<T:SessionResource> Deref for SessionRef<T> {
    type Target=Arc<T>;
    fn deref(&self)->&Arc<T> {match &self.0 {Reference::Direct(r)=>r,Reference::Session(r)=>&r.resource}}
}
impl<T:SessionResource> SessionRef<T> {
    pub(crate) fn direct(resource:T)->Self {Self(Reference::Direct(Arc::new(resource)))}
    pub(crate) fn unbound(&self)->Self {Self(Reference::Direct(self.deref().clone()))}
    pub(crate) fn is_bound(&self)->bool {matches!(self.0,Reference::Session(_))}
    pub(crate) fn belongs_to(&self,session:&str)->bool {matches!(&self.0,Reference::Session(r) if r.session==session)}
    pub(crate) fn for_session(&self,session:&str)->Result<Self> {
        if session.is_empty() || session.len()>4096 {return Err(DataFlowError::Invalid("resource session identity".into()));}
        if self.belongs_to(session) {return Ok(self.clone());}
        let resource=self.deref();let mut users=resource.session_users().users.lock();
        let pin=match users.get(session).and_then(Weak::upgrade) {
            Some(pin)=>pin,
            None=> {let pin=Arc::new(SessionUse {resource:resource.clone(),session:session.into()});
                users.insert(session.into(),Arc::downgrade(&pin));pin},
        };
        Ok(Self(Reference::Session(pin)))
    }
    /// All distinct view objects of one backing that the cache owns. No clones
    /// are made during inspection, so external views/IO remain observable.
    pub(crate) fn cache_only<'a>(views:impl Iterator<Item=&'a Self>)->bool where T:'a {
        let mut resource:Option<&Arc<T>>=None;let mut physical=0usize;
        let mut sessions:HashMap<usize,(&Arc<SessionUse<T>>,usize)>=HashMap::new();
        for view in views {
            if let Some(first)=resource {if !Arc::ptr_eq(first,view.deref()) {return false;}} else {resource=Some(view.deref());}
            match &view.0 {
                Reference::Direct(_)=>physical+=1,
                Reference::Session(pin)=> {let entry=sessions.entry(Arc::as_ptr(pin) as usize).or_insert_with(|| {physical+=1;(pin,0)});entry.1+=1;},
            }
        }
        resource.is_some_and(|r|Arc::strong_count(r)==physical)
            && sessions.values().all(|(pin,count)|Arc::strong_count(pin)==*count)
    }
    #[cfg(test)]
    pub(crate) fn session_count(&self)->usize {self.session_users().users.lock().len()}
}
