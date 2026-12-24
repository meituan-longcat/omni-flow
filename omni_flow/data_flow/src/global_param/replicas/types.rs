use crate::types::{DataFlowError, PageId, Result};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, Eq, Hash, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub struct PageIdentity {
    pub parameter: Arc<str>,
    pub revision: Arc<str>,
    pub schema: Arc<str>,
    pub component: Arc<str>,
    pub page_id: PageId,
}

/// All components of a logical page share reclaim protection, while distinct
/// parameter namespaces remain independent even when their caller IDs coincide.
pub(crate) type LogicalPageKey=(Arc<str>,Arc<str>,Arc<str>,PageId);

impl PageIdentity {
    pub(crate) fn logical_key(&self)->LogicalPageKey {
        (self.parameter.clone(),self.revision.clone(),self.schema.clone(),self.page_id)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if [&self.parameter, &self.revision, &self.schema, &self.component]
            .iter().any(|s| s.is_empty()) {
            return Err(DataFlowError::Invalid("incomplete logical page identity".into()));
        }
        Ok(())
    }
}

pub use crate::memory::{Allocation, Completion, Location, StorageMedium};

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct ReplicaKey {
    pub location: Location,
    pub layout: String,
}

impl ReplicaKey {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.location.endpoint.is_empty() || self.location.pool.is_empty() || self.layout.is_empty() {
            return Err(DataFlowError::Invalid("incomplete replica location/layout".into()));
        }
        Ok(())
    }
}

pub use crate::core::memory::ReplicaPhase;

#[derive(Clone, Debug, Serialize)]
pub struct ReplicaSnapshot {
    pub key: ReplicaKey,
    pub phase: ReplicaPhase,
    pub allocation: Option<Allocation>,
    pub readers: u32,
}

#[cfg(test)]
mod shared_identity_tests {
    use super::*;
    use std::{collections::hash_map::DefaultHasher, hash::{Hash,Hasher}};
    #[derive(Clone,Debug,Eq,PartialEq,Hash,Ord,PartialOrd,Serialize,Deserialize)]
    struct OwnedPage {parameter:String,revision:String,schema:String,component:String,page_id:u64}
    fn owned(id:u64)->OwnedPage {OwnedPage {parameter:"resource-namespace-long-enough-for-allocation".into(),revision:"revision-of-the-resource-content".into(),schema:"schema-layout-description".into(),component:format!("component-{}",id%73),page_id:id}}
    fn shared(p:&OwnedPage)->PageIdentity {PageIdentity {parameter:p.parameter.clone().into(),revision:p.revision.clone().into(),schema:p.schema.clone().into(),component:p.component.clone().into(),page_id:p.page_id}}
    fn hash(v:&impl Hash)->u64 {let mut h=DefaultHasher::new();v.hash(&mut h);h.finish()}
    #[test]
    fn shared_identity_preserves_wire_hash_order_and_independence() {
        for id in [0,1,73,u64::MAX] {
            let old=owned(id);let page=shared(&old);let mut copy=page.clone();
            assert!(Arc::ptr_eq(&page.parameter,&copy.parameter));
            assert_eq!(serde_json::to_vec(&page).unwrap(),serde_json::to_vec(&old).unwrap());
            assert_eq!(hash(&page),hash(&old));
            let round:PageIdentity=serde_json::from_slice(&serde_json::to_vec(&old).unwrap()).unwrap();
            assert_eq!(page,round);assert_eq!(page.cmp(&shared(&owned(72))),old.cmp(&owned(72)));
            copy.component="changed".into();assert_ne!(copy,page);assert_eq!(page.component.as_ref(),old.component);
            copy.parameter="".into();assert!(copy.validate().is_err());assert!(page.validate().is_ok());
        }
    }
    #[test]
    #[ignore="isolated shared page identity clone and inventory benchmark"]
    fn shared_identity_local_cost() {
        use std::{hint::black_box,time::Instant,collections::HashMap};
        for count in [256,8192] {
            let old=(0..count).map(owned).collect::<Vec<_>>();let new=old.iter().map(shared).collect::<Vec<_>>();
            for round in 0..6 {
                let mut ms=[0.;4];
                for phase in 0..4 {
                    let start=Instant::now();
                    for _ in 0..40 {
                        match (phase+round)%4 {
                            0=>{black_box(old.clone());},
                            1=>{black_box(new.clone());},
                            2=>{black_box(old.iter().cloned().enumerate().map(|(i,p)|(p,i)).collect::<HashMap<_,_>>());},
                            _=>{black_box(new.iter().cloned().enumerate().map(|(i,p)|(p,i)).collect::<HashMap<_,_>>());},
                        }
                    }
                    ms[(phase+round)%4]=start.elapsed().as_secs_f64()*1000.;
                }
                eprintln!("shared_identity_local_cost count={count} round={round} old_clone_ms={} shared_clone_ms={} old_inventory_ms={} shared_inventory_ms={}",ms[0],ms[1],ms[2],ms[3]);
            }
        }
    }
}
