use std::{collections::HashMap,sync::Arc};
use crate::{types::{DataFlowError,Result},lifecycle::RequestScope,memory::session_ref::{SessionRef,SessionUsers,SessionResource}};

struct Bytes {data:Box<[u8]>,used:Arc<parking_lot::Mutex<usize>>,sessions:SessionUsers<Bytes>}
impl SessionResource for Bytes {fn session_users(&self)->&SessionUsers<Self> {&self.sessions}}
impl Drop for Bytes {fn drop(&mut self) {*self.used.lock()-=self.data.len();}}
enum Data {Bytes(SessionRef<Bytes>),Tensor(Arc<super::TensorLease>)}
/// A named buffer view; physical ownership and session membership stay below it.
pub struct BufferLease {data:Data}
pub(super) type ResourceIdentity=(bool,usize);
impl BufferLease {
    /// Diagnostic byte access. Typed consumers use read_bytes/tensor.
    pub fn bytes(&self)->&[u8] {match &self.data {Data::Bytes(bytes)=>&bytes.data,Data::Tensor(_)=>panic!("typed tensor requires read_bytes or tensor lease")}}
    pub fn read_bytes(&self)->Result<Vec<u8>> {match &self.data {Data::Bytes(_)=>Ok(self.bytes().to_vec()),Data::Tensor(t)=>t.read()}}
    pub fn tensor(&self)->Result<&Arc<super::TensorLease>> {match &self.data {Data::Tensor(t)=>Ok(t),Data::Bytes(_)=>Err(DataFlowError::Invalid("output is an untyped diagnostic buffer".into()))}}
    pub fn len(&self)->usize {match &self.data {Data::Bytes(b)=>b.data.len(),Data::Tensor(t)=>t.spec().byte_len().expect("validated tensor")}}
    pub fn is_empty(&self)->bool {self.len()==0}
    pub(super) fn charged_bytes(&self)->usize {match &self.data {Data::Bytes(b)=>b.data.len(),Data::Tensor(t)=>t.reserved_bytes()}}
    pub(super) fn resource_identity(&self)->ResourceIdentity {match &self.data {Data::Bytes(b)=>(false,Arc::as_ptr(b) as usize),Data::Tensor(t)=>(true,t.backing_identity())}}
    pub(super) fn for_request(self:&Arc<Self>,request:Option<&Arc<RequestScope>>)->Result<Arc<Self>> {
        let Some(session)=request.and_then(|r|r.session_id()) else {return Ok(self.clone());};
        let data=match &self.data {
            Data::Bytes(b)=> {if b.belongs_to(session) {return Ok(self.clone());}Data::Bytes(b.for_session(session)?)},
            Data::Tensor(t)=> {let bound=t.for_session(session)?;if Arc::ptr_eq(t,&bound) {return Ok(self.clone());}Data::Tensor(bound)},
        };
        Ok(Arc::new(Self {data}))
    }
    pub(super) fn for_cache(self:&Arc<Self>)->Arc<Self> {
        let data=match &self.data {
            Data::Bytes(b)=> {if !b.is_bound() {return self.clone();}Data::Bytes(b.unbound())},
            Data::Tensor(t)=> {let cached=t.for_cache();if Arc::ptr_eq(t,&cached) {return self.clone();}Data::Tensor(cached)},
        };Arc::new(Self {data})
    }
    /// Distinct cached name wrappers of one physical resource. Cache key aliases
    /// are counted by the caller; TensorLease aliases and views are checked here.
    pub(super) fn cache_only(leases:Vec<&Arc<Self>>)->bool {
        if leases.first().is_some_and(|l|matches!(l.data,Data::Bytes(_))) {
            return SessionRef::cache_only(leases.iter().map(|l|match &l.data {Data::Bytes(b)=>b,Data::Tensor(_)=>unreachable!()}));
        }
        let mut tensors=HashMap::new();
        for lease in leases {
            let Ok(tensor)=lease.tensor() else {return false;};
            let entry=tensors.entry(Arc::as_ptr(tensor) as usize).or_insert((tensor,0usize));entry.1+=1;
        }
        tensors.values().all(|(tensor,count)|Arc::strong_count(tensor)==*count)
            && super::TensorLease::cache_only(tensors.values().map(|(tensor,_)|*tensor))
    }
    pub(super) fn from_tensors(tensors:Vec<Arc<super::TensorLease>>,used:&Arc<parking_lot::Mutex<usize>>,capacity:usize)->Result<Vec<Arc<Self>>> {
        for tensor in &tensors {tensor.charge_tmp(used,capacity)?;}
        Ok(tensors.into_iter().map(|tensor|Arc::new(Self {data:Data::Tensor(tensor)})).collect())
    }
    pub(super) fn batch(bytes:Vec<Vec<u8>>,used:&Arc<parking_lot::Mutex<usize>>,capacity:usize)->Result<Vec<Arc<Self>>> {
        let total=bytes.iter().try_fold(0usize,|n,b|n.checked_add(b.len())).ok_or_else(||DataFlowError::Invalid("temporary batch size overflow".into()))?;
        {
            let mut count=used.lock();
            *count=count.checked_add(total).filter(|v|*v<=capacity)
                .ok_or_else(||DataFlowError::Exhausted("temporary byte budget".into()))?;
        }
        Ok(bytes.into_iter().map(|data|Arc::new(Self {data:Data::Bytes(SessionRef::direct(Bytes {data:data.into_boxed_slice(),used:used.clone(),sessions:SessionUsers::default()}))})).collect())
    }
}
