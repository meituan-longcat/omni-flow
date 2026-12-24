//! Explicit `MetaStore` abstraction separating logical Data Flow metadata
//! operations (directory queries, prefix-affinity routing, typed layout lookup,
//! and directory flush) from the underlying Redis vs in-process local backend.
use crate::global_param::{
    metadata::redis::{
        MetadataMode, PrefixAffinityQuery, PrefixAffinityResult, PublishedReplica, RedisMetadata,
    },
    replicas::PageIdentity,
};
use crate::types::Result;

#[async_trait::async_trait]
pub trait MetaStore: Send + Sync {
    fn mode(&self) -> MetadataMode;
    fn is_local(&self) -> bool {
        self.mode() == MetadataMode::Local
    }
    async fn query_ready_batch(&self, pages: &[PageIdentity]) -> Result<Vec<Vec<PublishedReplica>>>;
    async fn query_prefix_affinity(&self, query: &PrefixAffinityQuery) -> PrefixAffinityResult;
    async fn sync_directory_updates(&self) -> Result<bool>;
    async fn fetch_typed_layouts(
        &self,
        queries: &[(PageIdentity, String)],
    ) -> Result<Vec<Option<crate::core::layout::LayoutSpec>>>;
}

#[async_trait::async_trait]
impl MetaStore for RedisMetadata {
    #[inline]
    fn mode(&self) -> MetadataMode {
        if RedisMetadata::is_local(self) {
            MetadataMode::Local
        } else {
            MetadataMode::Redis
        }
    }

    async fn query_ready_batch(&self, pages: &[PageIdentity]) -> Result<Vec<Vec<PublishedReplica>>> {
        RedisMetadata::query_ready_batch(self, pages).await
    }

    async fn query_prefix_affinity(&self, query: &PrefixAffinityQuery) -> PrefixAffinityResult {
        RedisMetadata::query_prefix_affinity(self, query).await
    }

    async fn sync_directory_updates(&self) -> Result<bool> {
        RedisMetadata::sync_directory_updates(self).await
    }

    async fn fetch_typed_layouts(
        &self,
        queries: &[(PageIdentity, String)],
    ) -> Result<Vec<Option<crate::core::layout::LayoutSpec>>> {
        <RedisMetadata as super::ReplicaMetadata>::typed_layouts(self, queries).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn meta_store_trait_dispatches_local_mode_operations() {
        omni_native_runtime::task::block_on(async {
            let meta: Arc<dyn MetaStore> = Arc::new(RedisMetadata::new_local("meta-store-test").unwrap());
            assert_eq!(meta.mode(), MetadataMode::Local);
            assert!(meta.is_local());
            let page = PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "l0".into(),
                page_id: 1,
            };
            let ready = meta.query_ready_batch(std::slice::from_ref(&page)).await.unwrap();
            assert_eq!(ready.len(), 1);
            assert!(ready[0].is_empty());
            assert!(!meta.sync_directory_updates().await.unwrap());
            let layouts = meta.fetch_typed_layouts(&[(page, "full".into())]).await.unwrap();
            assert_eq!(layouts, vec![None]);
        });
    }
}
