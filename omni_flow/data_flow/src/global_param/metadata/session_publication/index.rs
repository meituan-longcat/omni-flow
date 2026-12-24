//! Native immutable sequence-index storage shared by session schema adapters.
use super::*;
use crate::global_param::sessions::index::{SequenceIndex,ObjectRef};
pub(in super::super) fn object_key(session:&str,digest:&str)->String {format!("index:{session}:{digest}")}
impl RedisMetadata {
    pub(in super::super) async fn read_session_indices<T:Clone+Serialize+serde::de::DeserializeOwned>(
        &self,session:&str,roots:&BTreeMap<String,ObjectRef>,max_items:u64)->Result<(BTreeMap<String,SequenceIndex<T>>,BTreeMap<String,String>)> {
        if roots.values().try_fold(0u64,|n,r|n.checked_add(r.count)).is_none_or(|count|count>max_items) {return Err(DataFlowError::Invalid("session index item bound".into()));}
        let mut pending=roots.values().cloned().collect::<Vec<_>>();let mut objects=BTreeMap::new();
        let mut seen=HashSet::new();
        while !pending.is_empty() {
            let wave=pending.split_off(pending.len().saturating_sub(64));
            let mut refs=Vec::new();
            for r in wave {
                if r.count==0 || r.count>max_items || r.level>8 || r.digest.len()!=64 || !r.digest.bytes().all(|b|b.is_ascii_hexdigit()) {
                    return Err(DataFlowError::Invalid("session index reference".into()));
                }
                if seen.insert(r.digest.clone()) {refs.push(r);}
            }
            if seen.len()>max_items.saturating_mul(9) as usize {return Err(DataFlowError::Invalid("session index node bound".into()));}
            if refs.is_empty() {continue;}
            let wanted=refs.iter().map(|r|object_key(session,&r.digest)).collect::<Vec<_>>();
            let state=self.session_objects(session,&wanted).await?;
            for r in refs {
                let raw=state.objects.get(&object_key(session,&r.digest))
                    .ok_or_else(||DataFlowError::Stale("session index object retired".into()))?;
                let children=SequenceIndex::<T>::child_references(raw.as_bytes())?;
                if children.iter().any(|c|c.level.checked_add(1)!=Some(r.level)) {return Err(DataFlowError::Metadata("session index depth".into()));}
                pending.extend(children);objects.insert(r.digest,raw.as_bytes().to_vec());
            }
        }
        let indices=roots.iter().map(|(stream,root)|SequenceIndex::<T>::restore(Some(root.clone()),&objects).map(|index|(stream.clone(),index))).collect::<Result<_>>()?;
        let objects=objects.into_iter().map(|(digest,raw)|String::from_utf8(raw).map(|raw|(object_key(session,&digest),raw)).map_err(|e|DataFlowError::Metadata(e.to_string()))).collect::<Result<_>>()?;
        Ok((indices,objects))
    }
}
