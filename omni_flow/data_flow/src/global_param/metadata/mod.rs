//! Distributed metadata authority. Physical completion precedes publication;
//! atomic withdrawal authorization precedes any physical free.
pub mod redis;
pub mod backend;
#[cfg(test)]
pub(crate) mod descriptor_blocks;
pub(crate) mod subscriptions;
pub use backend::MetaStore;
use super::replicas::{Allocation, PageIdentity, ReplicaKey};
use crate::types::Result;

/// Explicit logical transaction boundary. Same resource domain alone does not
/// make different requests a transaction. History/KV may put several pages here.
pub struct Publication {
    pub pages: Vec<(PageIdentity, ReplicaKey, Allocation)>}
/// Transaction-local borrowed rows. The completed producer retains every
/// physical capability through the await; this view introduces no new owner.
pub struct PublicationView<'a> {
    pub pages: Vec<&'a (PageIdentity,ReplicaKey,Allocation)>}
impl PublicationView<'_> {
    pub fn to_owned(&self)->Publication {
        Publication {pages:self.pages.iter().map(|row|(**row).clone()).collect()}
    }
}
impl<'a> From<&'a Publication> for PublicationView<'a> {
    fn from(request:&'a Publication)->Self {Self {pages:request.pages.iter().collect()}}
}
/// Borrowed-tuple publication view avoiding owned `(PageIdentity, ReplicaKey, Allocation)`
/// materialization when rows live across separate fields (e.g. `IncomingItem`).
pub struct PublicationRefView<'a> {
    pub pages: Vec<(&'a PageIdentity, &'a ReplicaKey, &'a Allocation)>,
}
impl PublicationRefView<'_> {
    pub fn to_owned(&self) -> Publication {
        Publication {
            pages: self.pages.iter().map(|&(p, k, a)| (p.clone(), k.clone(), a.clone())).collect(),
        }
    }
}
impl<'a> From<&'a PublicationView<'a>> for PublicationRefView<'a> {
    fn from(view: &'a PublicationView<'a>) -> Self {
        Self {
            pages: view.pages.iter().map(|&&(ref p, ref k, ref a)| (p, k, a)).collect(),
        }
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum StageWithdrawal {Withdrawn,Promoted}

#[async_trait::async_trait]
pub trait ReplicaMetadata: Send + Sync {
    /// Immutable layout schemas only; absence never authorizes a source replica.
    async fn typed_layouts(&self, queries:&[(PageIdentity,String)]) -> Result<Vec<Option<crate::core::layout::LayoutSpec>>> {
        Ok(vec![None;queries.len()])
    }
    /// Completed immutable pages can enter cache ownership independently of a
    /// sequence document. Physical producer fences and pins remain mandatory.
    fn independent_publication(&self)->bool {false}
    /// True when this metadata authority is attached to a remote peer transport
    /// capable of serving cross-node session handoff reads (e.g. PD Decode).
    fn has_remote_handoff(&self)->bool {false}
    fn retain_request_pages(&self,_scope:&std::sync::Arc<crate::lifecycle::RequestScope>,
        _store:&std::sync::Arc<super::replicas::ReplicaStore>,_pages:&[PageIdentity])->Result<()> {Ok(())}
    /// Pure descriptor construction may be deferred until a backend has an
    /// actual retention consumer. The default preserves the original slice
    /// contract and materializes exactly once. page_count is diagnostic only.
    fn retain_request_pages_lazy(&self,scope:&std::sync::Arc<crate::lifecycle::RequestScope>,
        store:&std::sync::Arc<super::replicas::ReplicaStore>,_page_count:usize,
        pages:&mut dyn FnMut()->Vec<PageIdentity>)->Result<()> {
        self.retain_request_pages(scope,store,&pages())
    }
    /// Compact Cartesian-product retention `(templates x ids)` avoiding full
    /// `PageIdentity` expansion and reusing already-resolved canonical handles.
    fn retain_request_pages_compact(
        &self,
        scope:&std::sync::Arc<crate::lifecycle::RequestScope>,
        store:&std::sync::Arc<super::replicas::ReplicaStore>,
        templates:&[PageIdentity],
        ids:&[u64],
        _ids_unique:bool,
        _resolved:&mut dyn FnMut(usize,usize)->Option<super::replicas::ResolvedPageHandle>,
    )->Result<()> {
        self.retain_request_pages_lazy(scope,store,templates.len().saturating_mul(ids.len()),&mut || {
            templates.iter().flat_map(|template|ids.iter().map(move |&id| {
                let mut page=template.clone();page.page_id=id;page
            })).collect()
        })
    }
    async fn publish(&self, page: &PageIdentity, key: &ReplicaKey, allocation: &Allocation) -> Result<()>;
    async fn withdraw(&self, page: &PageIdentity, key: &ReplicaKey, allocation: &Allocation) -> Result<()>;
    /// Aligned physical slots must withdraw every component atomically.
    async fn withdraw_batch(&self, _items: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
        Err(crate::types::DataFlowError::Invalid("metadata does not support atomic aligned withdrawal".into()))
    }
    async fn withdraw_shared_batch(
        &self,
        items: &[(PageIdentity, std::sync::Arc<ReplicaKey>, std::sync::Arc<Allocation>)],
    ) -> Result<()> {
        let owned: Vec<(PageIdentity, ReplicaKey, Allocation)> = items
            .iter()
            .map(|(page, key, alloc)| (page.clone(), key.as_ref().clone(), alloc.as_ref().clone()))
            .collect();
        self.withdraw_batch(&owned).await
    }
    /// Revoke an exact failed publication before reclaiming its completed
    /// producer's storage. This is not cache eviction: failed content cannot
    /// satisfy a last-replica guarantee. Existing readers still exclude discard.
    async fn discard_failed_publication(&self,_rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
        Err(crate::types::DataFlowError::Invalid("metadata does not support failed-publication discard".into()))
    }
    /// One atomic domain, not a default loop over individual publications.
    async fn publish_batch(&self, items: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()>;
    /// No MULTI and no cross-request atomicity; one outcome per transaction.
    async fn publish_requests(&self, requests: &[Publication]) -> Result<Vec<Result<()>>>;
    /// Backends may consume immutable rows directly. Existing implementations
    /// preserve the same transactions through the owned interface by default.
    async fn publish_views(&self,requests:&[PublicationView<'_>])->Result<Vec<Result<()>>> {
        let owned=requests.iter().map(PublicationView::to_owned).collect::<Vec<_>>();
        self.publish_requests(&owned).await
    }
    /// Zero-clone borrowed publication entrypoint; defaults through `publish_views`.
    async fn publish_ref_views(&self, requests: &[PublicationRefView<'_>]) -> Result<Vec<Result<()>>> {
        let owned = requests.iter().map(PublicationRefView::to_owned).collect::<Vec<_>>();
        let views = owned.iter().map(PublicationView::from).collect::<Vec<_>>();
        self.publish_views(&views).await
    }
    async fn publish_staged_views(&self,requests:&[PublicationView<'_>],nonce:&str)->Result<Vec<Result<()>>> {
        let owned=requests.iter().map(PublicationView::to_owned).collect::<Vec<_>>();
        self.publish_staged_requests(&owned,nonce).await
    }
    async fn publish_staged_requests(&self,_requests:&[Publication],_nonce:&str)->Result<Vec<Result<()>>> {
        Err(crate::types::DataFlowError::Invalid("metadata does not support owned staging".into()))
    }
    async fn withdraw_staged_batch(&self,_rows:&[(PageIdentity,ReplicaKey,Allocation)],_nonce:&str)->Result<Vec<StageWithdrawal>> {
        Err(crate::types::DataFlowError::Invalid("metadata does not support owned staging withdrawal".into()))
    }
}

#[cfg(test)]
mod lazy_retention_tests {
    use super::*;
    use std::sync::{Arc,atomic::{AtomicBool,Ordering}};
    use crate::{lifecycle::{OwnerToken,RequestScope},types::DataFlowError,global_param::{local_transport::LocalTransport,replicas::ReplicaStore}};
    #[derive(Default)]
    struct Backend {seen:parking_lot::Mutex<Vec<Vec<PageIdentity>>>,fail:AtomicBool}
    #[async_trait::async_trait]
    impl ReplicaMetadata for Backend {
        fn retain_request_pages(&self,_:&Arc<RequestScope>,_:&Arc<ReplicaStore>,pages:&[PageIdentity])->Result<()> {
            self.seen.lock().push(pages.to_vec());
            if self.fail.load(Ordering::Acquire) {Err(DataFlowError::Busy("original backend rejection".into()))} else {Ok(())}
        }
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {unreachable!()}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {unreachable!()}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {unreachable!()}
        async fn publish_requests(&self,_:&[Publication])->Result<Vec<Result<()>>> {unreachable!()}
    }
    #[test]
    fn fallback_backend_materializes_once_and_keeps_slice_order_and_errors() {
        let backend=Backend::default();let erased:&dyn ReplicaMetadata=&backend;
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let store=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let page=|id|PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:id};
        let expected=vec![page(9),page(1),page(9)];let mut calls=0;
        erased.retain_request_pages_lazy(&scope,&store,999,&mut ||{calls+=1;expected.clone()}).unwrap();
        assert_eq!(calls,1);assert_eq!(*backend.seen.lock(),vec![expected.clone()]);
        backend.fail.store(true,Ordering::Release);
        assert!(matches!(erased.retain_request_pages_lazy(&scope,&store,0,&mut ||{calls+=1;expected.clone()}),Err(DataFlowError::Busy(_))));
        assert_eq!(calls,2);assert_eq!(*backend.seen.lock(),vec![expected.clone(),expected]);
    }
}
