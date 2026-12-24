//! Bounded decoded values for immutable metadata bytes. No page ownership,
//! visibility, cancellation or resource lifetime is inferred from a cache hit.
use super::*;
use std::{any::{Any,TypeId},collections::HashMap};
use super::super::MAX_ATOMIC_COMMAND_BYTES as BUDGET;
const ENTRIES: usize = 8192;
type Key=(TypeId,[u8;32]);
struct Entry {value:Arc<dyn Any+Send+Sync>,bytes:usize}
#[derive(Default)]
pub(in super::super) struct Projections {entries:HashMap<Key,Entry>,bytes:usize}
impl RedisMetadata {
    pub(in super::super) fn decode_session_value<T:Any+Send+Sync>(&self,raw:&str,
        decode:impl FnOnce(&str)->Result<T>,size:impl FnOnce(&T)->usize)->Result<Arc<T>> {
        let key=(TypeId::of::<T>(),*blake3::hash(raw.as_bytes()).as_bytes());
        if let Some(value)=self.session_projections.lock().entries.get(&key) {
            return value.value.clone().downcast().map_err(|_|DataFlowError::Metadata("session decoded schema".into()));
        }
        let value=Arc::new(decode(raw)?);
        let bytes=size(&value).saturating_add(std::mem::size_of::<Entry>()+std::mem::size_of::<Key>());
        if bytes>BUDGET {return Ok(value);}
        let mut cache=self.session_projections.lock();
        if let Some(existing)=cache.entries.get(&key) {return existing.value.clone().downcast().map_err(|_|DataFlowError::Metadata("session decoded schema".into()));}
        while cache.bytes+bytes>BUDGET || cache.entries.len()>=ENTRIES {
            let Some(key)=cache.entries.keys().next().cloned() else {break};
            let old=cache.entries.remove(&key).unwrap();cache.bytes-=old.bytes;
        }
        cache.entries.insert(key,Entry {value:value.clone(),bytes});cache.bytes+=bytes;Ok(value)
    }
}
