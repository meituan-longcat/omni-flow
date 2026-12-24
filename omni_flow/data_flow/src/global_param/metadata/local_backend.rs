//! Single-MM metadata authority. No sockets, expiry worker or wire command
//! emulator: typed records share one transaction lock and original IO owners.
use super::*;
use std::collections::{BTreeMap,BTreeSet};
#[path="local_transactions.rs"]
mod transactions;

#[derive(Clone,Copy,Debug,Default,Eq,PartialEq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum MetadataMode { #[default] Auto, Local, Redis }
impl MetadataMode {
    pub fn resolve(self,url:Option<&str>)->Result<Self> {
        if self!=Self::Auto {return Ok(self);}
        let url=url.ok_or_else(||DataFlowError::Invalid("auto metadata mode requires a Redis URL".into()))?;
        let config=omni_redis_connection::Config::parse(url)
            .map_err(|_|DataFlowError::Invalid("invalid metadata connection configuration".into()))?;
        let is_loopback=config.is_loopback_direct()
            .map_err(|_|DataFlowError::Invalid("invalid metadata URL".into()))?;
        Ok(if is_loopback {Self::Local} else {Self::Redis})
    }
}
#[derive(Clone,Deserialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Resource {
    layouts:Vec<String>,groups:Vec<Vec<String>>,
    #[serde(default)]canonical_digest:Option<String>,
    #[serde(default)]canonical_components:BTreeMap<String,String>}
impl Resource {
    fn validate(&self)->Result<()> {
        let layouts=self.layouts.iter().collect::<BTreeSet<_>>();
        if layouts.len()!=self.layouts.len() || layouts.is_empty() || layouts.len()>256 || self.groups.is_empty() || self.groups.len()>64
            || layouts.iter().any(|s|s.is_empty() || s.len()>8192)
            || self.groups.iter().any(|g|g.is_empty() || g.len()>256 || g.iter().collect::<BTreeSet<_>>().len()!=g.len() || g.iter().any(|l|!layouts.contains(l)))
            || self.groups.iter().flatten().collect::<BTreeSet<_>>()!=layouts {
            return Err(DataFlowError::Invalid("local resource layout coverage".into()));
        }
        let digest=|v:&str|v.len()==64 && v.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if self.canonical_digest.as_ref().is_some_and(|v|!digest(v)) || self.canonical_components.len()>256
            || (self.canonical_digest.is_some() && !self.canonical_components.is_empty())
            || self.canonical_components.iter().any(|(k,v)|k.is_empty() || k.len()>512 || !digest(v)) {
            return Err(DataFlowError::Invalid("local canonical schema".into()));
        }
        Ok(())
    }
}
#[derive(Default)]
pub(super) struct LocalState {
    resources:BTreeMap<String,Resource>,
    // Exact-key authority: no lifecycle operation depends on page ordering.
    // Avoid repeated long-prefix comparisons across unrelated resident pages.
    pages:ahash::AHashMap<String,transactions::Page>,
    /// Compact aligned-group catalog & directory for single-node local mode:
    /// collapses `L` components of an aligned pool group (`pool_group != 0`)
    /// into ONE `(template_idx, generation, slot)` entry per `(resource_prefix, page_id)`
    /// instead of `L` String-keyed `Page` records. Materializes lazily into
    /// `pages` if strict reader/content leases ever touch that page.
    group_templates:Vec<Arc<transactions::LocalGroupTemplate>>,
    group_template_index:ahash::AHashMap<(Arc<str>,u64,u64),Vec<u32>>,
    group_pages:ahash::AHashMap<Arc<str>,ahash::AHashMap<u64,transactions::LocalGroupEntries>>,
    revoked:BTreeMap<(Arc<str>,String),u64>,
    pub(super) layouts:BTreeMap<String,BTreeMap<(String,String),crate::core::layout::LayoutSpec>>,
    pub(super) registry:super::local_registry::Registry,
    pub(super) sessions:BTreeMap<String,Arc<session_publication::state::State>>,
    pub(super) macro_state_ends: ahash::AHashMap<(Arc<str>, u64), Vec<u64>>}
impl LocalState {
    pub(super) fn check_resource(&self,resource:&str)->Result<()> {
        if !self.resources.contains_key(resource) {return Err(DataFlowError::Invalid("resource not configured".into()));}Ok(())
    }
    pub(super) fn has_resource(&self,resource:&str)->bool {self.resources.contains_key(resource)}

    pub(super) fn configure(&mut self,key:&str,resource:serde_json::Value,extend:bool)->Result<()> {
        let incoming:Resource=serde_json::from_value(resource)?;incoming.validate()?;
        if extend && (incoming.groups.len()!=1 || incoming.groups[0].len()!=incoming.layouts.len()) {return Err(DataFlowError::Invalid("extension must declare one complete layout group".into()));}
        let value=if let Some(old)=self.resources.get(key) {
            if !extend {
                if old!=&incoming {return Err(DataFlowError::Invalid("immutable local resource configuration mismatch".into()));}
                return Ok(());
            }
            if old.canonical_digest!=incoming.canonical_digest
                || old.canonical_components.is_empty()!=incoming.canonical_components.is_empty()
                || incoming.canonical_components.iter().any(|(k,v)|old.canonical_components.get(k).is_some_and(|prior|prior!=v)) {
                return Err(DataFlowError::Invalid("immutable local resource schema mismatch".into()));
            }
            let mut merged=old.clone();
            merged.layouts.extend(incoming.layouts);merged.layouts.sort();merged.layouts.dedup();
            merged.groups.extend(incoming.groups);merged.groups.sort();merged.groups.dedup();
            merged.canonical_components.extend(incoming.canonical_components);merged.validate()?;merged
        } else {incoming};
        if !self.resources.contains_key(key) && self.resources.len()>=4096 {return Err(DataFlowError::Capacity("local resource catalog".into()));}
        self.resources.insert(key.into(),value);Ok(())
    }
    pub(super) fn read_session(&self,key:&str)->Arc<session_publication::state::State> {
        self.sessions.get(key).cloned().unwrap_or_else(||Arc::new(session_publication::state::State {header:None,revision:0,objects:BTreeMap::new()}))
    }
    pub(super) fn remove_session_key(&mut self, key: &str) {
        self.sessions.remove(key);
    }
    /// Validate the whole immutable-object CAS before mutating any field.
    /// Effects are applied by the encompassing transaction, never after this.
    pub(super) fn session_candidate(&self,key:&str,old:Option<&str>,new:Option<&str>,changes:&[session_publication::SessionChange],clear:bool)->Result<Arc<session_publication::state::State>> {
        let prior=self.read_session(key);
        if prior.header.as_deref()!=old {return Err(DataFlowError::Metadata("joint manifest CAS changed".into()));}
        let mut seen=BTreeSet::new();
        for change in changes {
            if change.key.is_empty() || change.key.len()>32768 || !seen.insert(&change.key)
                || prior.objects.get(&change.key).map(AsRef::as_ref)!=change.old.as_deref() {
                return Err(DataFlowError::Metadata("joint block changed".into()));
            }
        }
        if prior.revision>=999_999_999_999_999 {return Err(DataFlowError::Exhausted("session revision".into()));}
        let mut candidate=(*prior).clone();candidate.revision+=1;candidate.header=new.map(str::to_owned);
        for change in changes {if let Some(value)=&change.new {candidate.objects.insert(change.key.clone(),value.clone());}
            else {candidate.objects.remove(&change.key);}}
        if clear {candidate.header=None;candidate.objects.clear();}
        Ok(Arc::new(candidate))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metadata_selection_is_explicit_and_does_not_probe_network() {
        for url in ["redis://127.0.0.1:1/", "redis://localhost:6379/", "redis://user:secret@127.0.0.1:6379/3"] {
            assert_eq!(MetadataMode::Auto.resolve(Some(url)).unwrap(),MetadataMode::Local);
        }
        for url in ["redis://10.0.0.1:6379/", "redis+unix:///tmp/redis.sock"] {
            assert_eq!(MetadataMode::Auto.resolve(Some(url)).unwrap(),MetadataMode::Redis);
        }
        assert_eq!(MetadataMode::Local.resolve(None).unwrap(),MetadataMode::Local);
        assert_eq!(MetadataMode::Redis.resolve(Some("redis://127.0.0.1:1/")).unwrap(),MetadataMode::Redis);
        assert!(MetadataMode::Auto.resolve(None).is_err());
        assert!(MetadataMode::Auto.resolve(Some("invalid")).is_err());
        assert_eq!(MetadataMode::Auto.resolve(Some(r#"{"topology":"direct","url":"redis://127.0.0.1:1/"}"#)).unwrap(),MetadataMode::Local);
        assert_eq!(MetadataMode::Auto.resolve(Some(r#"{"topology":"sentinel","endpoints":["redis://127.0.0.1:26379/"],"service":"mm"}"#)).unwrap(),MetadataMode::Redis);
    }
    #[test]
    fn resource_extension_preserves_policy_and_rejects_partial_updates() {
        let mut state=LocalState::default();
        let resource=|layouts:Vec<&str>,groups:Vec<Vec<&str>>|json!({"layouts":layouts,"groups":groups});
        state.configure("r",resource(vec!["a"],vec![vec!["a"]]),false).unwrap();
        state.configure("r",resource(vec!["b","c"],vec![vec!["b","c"]]),true).unwrap();
        let prior=state.resources["r"].clone();
        for value in [resource(vec!["d","e"],vec![vec!["d"],vec!["e"]]),resource(vec!["d"],vec![vec!["missing"]])] {
            assert!(state.configure("r",value,true).is_err());assert!(state.resources["r"]==prior);
        }
        assert_eq!(prior.layouts,vec!["a","b","c"]);
    }

    #[test]
    fn session_cas_validates_all_changes_before_installation() {
        let mut state=LocalState::default();
        let changes=vec![session_publication::SessionChange::new("a",None,Some("汉字")),session_publication::SessionChange::new("b",None,Some("old"))];
        let candidate=state.session_candidate("s",None,Some("v1"),&changes,false).unwrap();
        state.sessions.insert("s".into(),candidate.clone());
        let invalid=vec![session_publication::SessionChange::new("a",Some("汉字"),Some("new")),session_publication::SessionChange::new("b",Some("wrong"),None)];
        assert!(state.session_candidate("s",Some("v1"),Some("v2"),&invalid,false).is_err());
        assert!(Arc::ptr_eq(&candidate,&state.read_session("s")));
        assert!(state.session_candidate("s",None,Some("stale"),&[],false).is_err());
        let cleared=state.session_candidate("s",Some("v1"),None,&[],true).unwrap();
        assert_eq!(cleared.revision,2);assert!(cleared.header.is_none() && cleared.objects.is_empty());
        assert_eq!(candidate.objects["a"].as_ref(),"汉字");
    }

    #[test]
    fn multi_page_aligned_local_withdrawal_retires_group_entries_without_materializing_pages() {
        use crate::transport::Transport;
        omni_native_runtime::task::block_on(async {
            let metadata = Arc::new(RedisMetadata::new_local("multi-page-aligned-withdraw").unwrap());
            let transport = crate::global_param::local_transport::LocalTransport::default();
            let loc_k = crate::memory::Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "k0".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            let loc_v = crate::memory::Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "v0".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(loc_k.clone(), 16, 16).unwrap();
            transport.register_location(loc_v.clone(), 16, 16).unwrap();
            transport.bind_aligned_group(&[loc_k.clone(), loc_v.clone()]).unwrap();
            let allocated = transport
                .allocate_aligned_group(&[(loc_k.clone(), 16, 8), (loc_v.clone(), 16, 8)])
                .unwrap();
            metadata.register_aligned_pool_group(&[loc_k.clone(), loc_v.clone()]);
            let key_k = ReplicaKey { location: loc_k.clone(), layout: "full".into() };
            let key_v = ReplicaKey { location: loc_v.clone(), layout: "full".into() };
            let page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: pid,
            };
            metadata.configure(&page("k", 1), vec!["full".into()], vec![vec!["full".into()]]).await.unwrap();
            metadata.heartbeat(&page("k", 1), "local", 1, 60000).await.unwrap();
            let mut pubs = Vec::new();
            let mut withdraw_items = Vec::new();
            for idx in 0usize..8 {
                let alloc_k = allocated[0][idx].clone();
                let alloc_v = allocated[1][idx].clone();
                pubs.push(crate::global_param::metadata::Publication {
                    pages: vec![
                        (page("k", 100 + idx as u64), key_k.clone(), alloc_k.clone()),
                        (page("v", 100 + idx as u64), key_v.clone(), alloc_v.clone()),
                    ],
                });
                withdraw_items.push((page("k", 100 + idx as u64), Arc::new(key_k.clone()), Arc::new(alloc_k)));
                withdraw_items.push((page("v", 100 + idx as u64), Arc::new(key_v.clone()), Arc::new(alloc_v)));
            }
            let results = crate::global_param::metadata::ReplicaMetadata::publish_requests(metadata.as_ref(), &pubs).await.unwrap();
            assert!(results.iter().all(Result::is_ok));
            {
                let state = metadata.local_state().unwrap().lock();
                assert!(state.pages.is_empty());
                assert_eq!(state.group_pages.values().map(|map| map.len()).sum::<usize>(), 8);
            }
            crate::global_param::metadata::ReplicaMetadata::withdraw_shared_batch(metadata.as_ref(), &withdraw_items).await.unwrap();
            {
                let state = metadata.local_state().unwrap().lock();
                assert!(state.pages.is_empty());
                assert!(state.group_pages.is_empty());
            }
        });
    }
}
