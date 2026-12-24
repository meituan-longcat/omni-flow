//! Request-local projection of exact sources already pinned during selection.
//! This is not a cache or a Ready authority. SessionPages still owns admission,
//! its weak canonical index, per-session charge and incarnation validation.
use super::{PageIdentity, ReplicaAddress, ReplicaKey, ReplicaLease, ReplicaStore};
use crate::types::Result;
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct SelectedReplicaSources {
    // Grouped by immutable namespace + replica key so per-page lookups only
    // hash `page_id: u64` instead of 7 strings per page across 27 layers.
    namespaces: indexmap::IndexMap<NamespaceKey, std::collections::HashMap<u64, SelectedReplicaSource, ahash::RandomState>, ahash::RandomState>,
    total: usize,
}

#[derive(Hash, PartialEq, Eq)]
struct NamespaceKey {
    parameter: Arc<str>,
    revision: Arc<str>,
    schema: Arc<str>,
    component: Arc<str>,
    replica: Arc<ReplicaKey>,
}
#[derive(Hash)]
struct NamespaceQuery<'a> {
    parameter: &'a str,
    revision: &'a str,
    schema: &'a str,
    component: &'a str,
    replica: &'a ReplicaKey,
}
impl indexmap::Equivalent<NamespaceKey> for NamespaceQuery<'_> {
    fn equivalent(&self, stored: &NamespaceKey) -> bool {
        self.parameter == stored.parameter.as_ref()
            && self.revision == stored.revision.as_ref()
            && self.schema == stored.schema.as_ref()
            && self.component == stored.component.as_ref()
            && self.replica == stored.replica.as_ref()
    }
}
pub(crate) struct SelectedReplicaSource {
    address: Arc<ReplicaAddress>,
    lease: Arc<ReplicaLease>,
}
impl SelectedReplicaSource {
    #[inline]
    pub(crate) fn address(&self) -> &Arc<ReplicaAddress> {
        &self.address
    }
    #[inline]
    pub(crate) fn lease(&self) -> &Arc<ReplicaLease> {
        &self.lease
    }
}

impl SelectedReplicaSources {
    /// Only accepted exact target proofs belong here. Candidate/remote source
    /// leases remain with the original match owner but are not install hints.
    pub(crate) fn from_targets<'a>(
        store: &ReplicaStore,
        targets: impl IntoIterator<Item = &'a Arc<ReplicaLease>>,
    ) -> Result<Self> {
        let targets = targets.into_iter();
        let mut sources = Self {
            namespaces: indexmap::IndexMap::with_hasher(Default::default()),
            total: 0,
        };
        for lease in targets {
            let address = store.address_from_own_lease(lease)?;
            let id = address.identity();
            let page_id = id.page_id;
            let query = NamespaceQuery {
                parameter: id.parameter.as_ref(),
                revision: id.revision.as_ref(),
                schema: id.schema.as_ref(),
                component: id.component.as_ref(),
                replica: lease.replica(),
            };
            let bucket = if let Some(bucket) = sources.namespaces.get_mut(&query) {
                bucket
            } else {
                let ns = NamespaceKey {
                    parameter: id.parameter.clone(),
                    revision: id.revision.clone(),
                    schema: id.schema.clone(),
                    component: id.component.clone(),
                    replica: lease.shared_replica(),
                };
                sources
                    .namespaces
                    .entry(ns)
                    .or_insert_with(|| std::collections::HashMap::with_hasher(Default::default()))
            };
            if let std::collections::hash_map::Entry::Vacant(slot) = bucket.entry(page_id) {
                slot.insert(SelectedReplicaSource {
                    address: Arc::new(address),
                    lease: lease.clone(),
                });
                sources.total += 1;
            }
        }
        Ok(sources)
    }
    pub(crate) fn bucket<'a>(
        &'a self,
        page: &PageIdentity,
        key: &ReplicaKey,
    ) -> Option<&'a std::collections::HashMap<u64, SelectedReplicaSource, ahash::RandomState>> {
        self.namespaces.get(&NamespaceQuery {
            parameter: page.parameter.as_ref(),
            revision: page.revision.as_ref(),
            schema: page.schema.as_ref(),
            component: page.component.as_ref(),
            replica: key,
        })
    }

    /// Reuse only an exact canonical locator. This does not authorize reading:
    /// a missing HeldPage is still acquired through the original store method
    /// after the original quota reservation, including Ready/incarnation checks.
    pub(crate) fn get<'a>(
        &'a self,
        store: &ReplicaStore,
        page: &PageIdentity,
        key: &ReplicaKey,
    ) -> Result<Option<(&'a Arc<ReplicaAddress>, &'a Arc<ReplicaLease>)>> {
        let Some(source) = self.bucket(page, key).and_then(|map| map.get(&page.page_id)) else {
            return Ok(None);
        };
        store.check_lease_authority(&source.lease)?;
        Ok(Some((&source.address, &source.lease)))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.total == 0
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.total
    }
}
