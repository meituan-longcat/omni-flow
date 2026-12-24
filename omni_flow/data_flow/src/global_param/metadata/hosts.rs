//! Redis owns routing; local page guards own retention. Preload never claims a host.
use super::*;
use crate::{lifecycle::RequestScope,global_param::replicas::{ReplicaStore,SessionPageProtection}};
use std::{borrow::Borrow,collections::{BTreeMap,HashMap},sync::Weak};
type HostKey=(u64,u64,u64,String);
#[derive(Default)]
pub(super) struct Hosts {entries:BTreeMap<HostKey,Arc<Mutex<Host>>>,cursor:Option<HostKey>}
fn host_key(name:&str,scope:&RequestScope)->HostKey {
    (scope.owner().epoch,scope.owner().id,scope.request(),name.to_owned())
}
fn scope_range(scope:&RequestScope)->std::ops::RangeInclusive<HostKey> {
    let (epoch,owner,request)=(scope.owner().epoch,scope.owner().id,scope.request());
    (epoch,owner,request,String::new())..=(epoch,owner,request,"\u{10ffff}".into())
}
#[derive(Clone,Debug,serde::Serialize,serde::Deserialize)]
pub struct SessionService {pub service_id:String,pub state:String,pub master:SessionSubscriber}
#[derive(Clone,Debug,serde::Serialize,serde::Deserialize)]
pub struct SessionRouting {pub service:Option<SessionService>,pub hosts:Vec<SessionSubscriber>}
#[derive(Clone,Debug,PartialEq,Eq)]
struct PageNamespace {
    parameter:Arc<str>,
    revision:Arc<str>,
    schema:Arc<str>,
    component:Arc<str>}
trait NamespaceKey {
    fn key_parts(&self)->(&str,&str,&str,&str);
}
impl NamespaceKey for PageNamespace {
    fn key_parts(&self)->(&str,&str,&str,&str) {
        (&self.parameter,&self.revision,&self.schema,&self.component)
    }
}
impl NamespaceKey for PageIdentity {
    fn key_parts(&self)->(&str,&str,&str,&str) {
        (&self.parameter,&self.revision,&self.schema,&self.component)
    }
}
impl std::hash::Hash for PageNamespace {
    fn hash<H:std::hash::Hasher>(&self,state:&mut H) {
        self.key_parts().hash(state);
    }
}
impl<'a> Borrow<dyn NamespaceKey + 'a> for PageNamespace {
    fn borrow(&self)->&(dyn NamespaceKey + 'a) {self}
}
impl PartialEq for dyn NamespaceKey + '_ {
    fn eq(&self,other:&Self)->bool {self.key_parts()==other.key_parts()}
}
impl Eq for dyn NamespaceKey + '_ {}
impl std::hash::Hash for dyn NamespaceKey + '_ {
    fn hash<H:std::hash::Hasher>(&self,state:&mut H) {self.key_parts().hash(state);}
}
impl PageNamespace {
    fn from_identity(page:&PageIdentity)->Self {
        Self {
            parameter:page.parameter.clone(),
            revision:page.revision.clone(),
            schema:page.schema.clone(),
            component:page.component.clone()}
    }
    fn to_identity(&self,page_id:u64)->PageIdentity {
        PageIdentity {
            parameter:self.parameter.clone(),
            revision:self.revision.clone(),
            schema:self.schema.clone(),
            component:self.component.clone(),
            page_id}
    }
}
struct HostPage {
    guard:Option<SessionPageProtection>,
    resolved:Option<crate::global_param::replicas::ResolvedPageHandle>,
    bindings:Option<Box<std::collections::HashSet<Arc<str>>>>}
impl HostPage {
    fn insert_binding(&mut self,binding:Arc<str>) {
        self.bindings.get_or_insert_with(||Box::new(std::collections::HashSet::new())).insert(binding);
    }
    fn remove_binding_became_empty(&mut self,binding:&str)->bool {
        if let Some(set)=self.bindings.as_mut() {
            set.remove(binding) && set.is_empty()
        } else {false}
    }
}
#[derive(Default)]
struct HostPages {
    namespaces:HashMap<PageNamespace,HashMap<u64,HostPage,ahash::RandomState>,ahash::RandomState>,
    total:usize}
impl HostPages {
    fn len(&self)->usize {self.total}
    fn is_empty(&self)->bool {self.total==0}
    fn contains_key(&self,page:&PageIdentity)->bool {
        let key:&dyn NamespaceKey=page;
        self.namespaces.get(key).is_some_and(|ids|ids.contains_key(&page.page_id))
    }
    fn get(&self,page:&PageIdentity)->Option<&HostPage> {
        let key:&dyn NamespaceKey=page;
        self.namespaces.get(key)?.get(&page.page_id)
    }
    fn get_mut(&mut self,page:&PageIdentity)->Option<&mut HostPage> {
        let key:&dyn NamespaceKey=page;
        self.namespaces.get_mut(key)?.get_mut(&page.page_id)
    }
    fn namespace(&self,template:&PageIdentity)->Option<&HashMap<u64,HostPage,ahash::RandomState>> {
        let key:&dyn NamespaceKey=template;
        self.namespaces.get(key)
    }
    fn namespace_mut(&mut self,template:&PageIdentity)->&mut HashMap<u64,HostPage,ahash::RandomState> {
        let key:&dyn NamespaceKey=template;
        if self.namespaces.contains_key(key) {
            self.namespaces.get_mut(key).unwrap()
        } else {
            self.namespaces.entry(PageNamespace::from_identity(template)).or_default()
        }
    }
    fn insert(&mut self,page:PageIdentity,value:HostPage)->Option<HostPage> {
        let page_id=page.page_id;
        let map=self.namespace_mut(&page);
        let previous=map.insert(page_id,value);
        if previous.is_none() {self.total+=1;}
        previous
    }
    fn remove_unguarded(&mut self,page:&PageIdentity)->bool {
        let key:&dyn NamespaceKey=page;
        let Some(map)=self.namespaces.get_mut(key) else {return false;};
        if map.get(&page.page_id).is_some_and(|entry|entry.guard.is_none() && entry.bindings.is_none()) {
            map.remove(&page.page_id);
            self.total-=1;
            true
        } else {
            false
        }
    }
    fn values(&self)->impl Iterator<Item=&HostPage> {
        self.namespaces.values().flat_map(HashMap::values)
    }
    fn values_mut(&mut self)->impl Iterator<Item=&mut HostPage> {
        self.namespaces.values_mut().flat_map(HashMap::values_mut)
    }
    fn into_values(self)->impl Iterator<Item=HostPage> {
        self.namespaces.into_values().flat_map(HashMap::into_values)
    }
    fn iter_owned(&self)->impl Iterator<Item=(PageIdentity,&HostPage)>+'_ {
        self.namespaces.iter().flat_map(|(ns,ids)|ids.iter().map(move |(&page_id,entry)|(ns.to_identity(page_id),entry)))
    }
    fn retain_by_identity(&mut self,mut keep:impl FnMut(&PageIdentity,&mut HostPage)->bool) {
        let mut kept_total=0usize;
        self.namespaces.retain(|ns,ids| {
            let mut identity=ns.to_identity(0);
            ids.retain(|&page_id,entry| {
                identity.page_id=page_id;
                keep(&identity,entry)
            });
            kept_total+=ids.len();
            !ids.is_empty()
        });
        self.total=kept_total;
    }
    fn protect_unheld_mut(&mut self,name:&str,store:&ReplicaStore)->Result<()> {
        for (ns,ids) in &mut self.namespaces {
            let mut identity=ns.to_identity(0);
            for (&page_id,entry) in ids.iter_mut() {
                if entry.guard.is_none() {
                    identity.page_id=page_id;
                    entry.guard=Some(store.protect_session_page(name,&identity)?);
                }
            }
        }
        Ok(())
    }
}
impl std::ops::Index<&PageIdentity> for HostPages {
    type Output=HostPage;
    fn index(&self,page:&PageIdentity)->&HostPage {
        self.get(page).expect("host page absent")
    }
}
struct Host {scope:Weak<RequestScope>,subscriber:Option<SessionSubscriber>,
    pages:HostPages,grouped:Vec<Arc<crate::global_param::request_refs::SharedGroupProtection>>,grouped_pages:usize,
    published:HashMap<Arc<str>,u64>,primary:bool,last_primary_check:Option<std::time::Instant>,
    activation:Arc<io::AsyncMutex<Option<String>>>}
impl Host {
    fn new(scope:&Arc<RequestScope>)->Self {
        Self {scope:Arc::downgrade(scope),subscriber:None,pages:Default::default(),grouped:Vec::new(),grouped_pages:0,
            published:HashMap::new(),primary:false,last_primary_check:None,activation:Arc::new(io::AsyncMutex::new(None))}
    }
    fn total_pages(&self)->usize {
        self.pages.len().saturating_add(self.grouped_pages)
    }
    fn release_guards(&mut self) {
        let (guards,grouped)=self.take_guards();
        crate::global_param::request_refs::SharedGroupProtection::release_vec(grouped);
        SessionPageProtection::release_vec(guards);
    }
    fn take_guards(&mut self)->(Vec<SessionPageProtection>,Vec<Arc<crate::global_param::request_refs::SharedGroupProtection>>) {
        let guards=self.pages.values_mut().filter_map(|entry|entry.guard.take()).collect();
        let grouped=std::mem::take(&mut self.grouped);
        self.grouped_pages=0;
        (guards,grouped)
    }
    fn protect_unheld_pages(&self,name:&str,store:&ReplicaStore)->Result<Vec<SessionPageProtection>> {
        let mut resolved=Vec::new();
        let mut unresolved=Vec::new();
        for (ns,ids) in &self.pages.namespaces {
            for (&page_id,entry) in ids {
                if entry.guard.is_some() {continue;}
                if let Some(handle)=&entry.resolved {
                    resolved.push(handle.clone());
                } else {
                    unresolved.push(ns.to_identity(page_id));
                }
            }
        }
        let mut guards=if resolved.is_empty() {
            Vec::new()
        } else {
            store.protect_resolved_pages(name,resolved)?
        };
        if !unresolved.is_empty() {
            match store.protect_session_pages(name,unresolved.iter()) {
                Ok(extra)=>guards.extend(extra),
                Err(error)=>{SessionPageProtection::release_vec(guards);return Err(error);}
            }
        }
        Ok(guards)
    }
    fn install_provisional_guards(&mut self,guards:Vec<SessionPageProtection>) {
        for guard in guards {
            // Explicit cache release during the claim must never be resurrected.
            if let Some(current)=self.pages.get_mut(guard.identity()) {current.guard=Some(guard);current.resolved=None;}
        }
    }
}
impl Drop for Host {
    fn drop(&mut self) {self.release_guards();}
}
impl RedisMetadata {
    pub(super) fn share_hosts(&mut self,source:&RedisMetadata) {self.hosts=source.hosts.clone();}
    /// Explicit diagnostics only. Page lengths are inventories, not guard or
    /// reader counts; canonical pool inspection accounts for actual protection.
    pub(crate) fn inspect_host_scopes(&self)->serde_json::Value {
        let hosts=self.hosts.lock().entries.values().cloned().collect::<Vec<_>>();
        let mut total=0usize;let mut expired=0usize;let mut released=0usize;let mut cancelled=0usize;let mut gone=0usize;
        let mut primary=0usize;let mut inventory=0usize;let mut expired_inventory=0usize;
        for host in hosts {let host=host.lock();total+=1;primary+=usize::from(host.primary);let host_len=host.total_pages();inventory+=host_len;
            let inactive=match host.scope.upgrade() {
                None=>{gone+=1;true},Some(scope)=>{let r=scope.released();let c=scope.check().is_err();released+=usize::from(r);cancelled+=usize::from(c);r||c}};
            if inactive {expired+=1;expired_inventory+=host_len;}
        }
        serde_json::json!({"records":total,"primary_records":primary,"expired_records":expired,
            "released_records":released,"cancelled_records":cancelled,"scope_gone_records":gone,
            "inventory_pages":inventory,"expired_inventory_pages":expired_inventory,
            "scope":"non-atomic per-record observation; expired reasons overlap; inventory pages are not actual guard or reader counts"})
    }
    pub fn note_session_pages(&self,name:&str,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,pages:impl IntoIterator<Item=impl Borrow<PageIdentity>>)->Result<()> {
        self.note_session_pages_with(name,scope,store,pages,|page|page.borrow().clone())
    }
    fn note_session_pages_owned(&self,name:&str,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>)->Result<()> {
        self.note_session_pages_with(name,scope,store,pages,|page|page)
    }
    // Both adapters use the same membership checks and accepted-prefix loop.
    // Conversion occurs only for a new, admitted inventory entry.
    fn note_session_pages_with<P:Borrow<PageIdentity>>(&self,name:&str,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,
        pages:impl IntoIterator<Item=P>,mut into_owned:impl FnMut(P)->PageIdentity)->Result<()> {
        scope.check()?;let key=host_key(name,scope);
        let host = self.ensure_host_entry(key, scope)?;
        // The registry only resolves the original Host. Page protection and
        // bounded inventory changes serialize with this Host, never all requests.
        let mut host=host.lock();scope.check()?;
        let pages=pages.into_iter();
        // An inactive inventory has no canonical guard work to batch.
        if !host.primary {
            for page in pages {
                let borrowed=page.borrow();
                let page_id=borrowed.page_id;
                let full=host.pages.total>=65536;
                let map=host.pages.namespace_mut(borrowed);
                if map.contains_key(&page_id) {continue;}
                if full {return Err(DataFlowError::Exhausted("session host page bound".into()));}
                map.insert(page_id,HostPage {guard:None,resolved:None,bindings:None});
                host.pages.total+=1;
                let _=into_owned;
            }
            return Ok(());
        }
        let remaining=65536-host.pages.len();
        let mut pending=indexmap::IndexSet::<PageIdentity,ahash::RandomState>::with_capacity_and_hasher(
            pages.size_hint().0.min(remaining),
            Default::default(),
        );
        let mut exhausted=false;
        for page in pages {
            if host.pages.contains_key(page.borrow()) || pending.contains(page.borrow()) {continue;}
            if pending.len()>=remaining {exhausted=true;break;}
            pending.insert(into_owned(page));
        }
        if !pending.is_empty() {
            store.protect_session_pages_into(name,pending.into_iter().collect(),|page,guard| {
                host.pages.insert(page,HostPage {guard:Some(guard),resolved:None,bindings:None});
            })?;
        }
        if exhausted {return Err(DataFlowError::Exhausted("session host page bound".into()));}
        Ok(())
    }
    fn ensure_host_entry(&self, key: HostKey, scope: &Arc<RequestScope>) -> Result<Arc<Mutex<Host>>> {
        let max_hosts = crate::global_param::limits::DEFAULT_INVENTORY_LIMIT;
        let reclaim_batch = crate::global_param::limits::SUBSCRIPTION_RECLAIM_BATCH;
        {
            let mut hosts = self.hosts.lock();
            if hosts.entries.contains_key(&key) || hosts.entries.len() < max_hosts {
                return Ok(hosts.entries.entry(key).or_insert_with(|| Arc::new(Mutex::new(Host::new(scope)))).clone());
            }
        }
        let candidates = {
            let hosts = self.hosts.lock();
            hosts.entries.iter().map(|(entry_key, entry_host)| (entry_key.clone(), entry_host.clone())).collect::<Vec<_>>()
        };
        let mut reclaimed_keys = Vec::new();
        let mut released_guards = Vec::new();
        let mut released_grouped = Vec::new();
        for (entry_key, entry_host) in candidates {
            let mut guard = entry_host.lock();
            let released = guard.scope.upgrade().is_none_or(|entry_scope| entry_scope.released());
            if released && guard.subscriber.is_none() {
                guard.primary = false;
                let (guards, grouped) = guard.take_guards();
                released_grouped.extend(grouped);
                released_guards.extend(guards);
                reclaimed_keys.push((entry_key, entry_host.clone()));
                if reclaimed_keys.len() >= reclaim_batch {
                    break;
                }
            }
        }
        let result = {
            let mut hosts = self.hosts.lock();
            for (entry_key, entry_host) in reclaimed_keys {
                if hosts.entries.get(&entry_key).is_some_and(|current| Arc::ptr_eq(current, &entry_host)) {
                    hosts.entries.remove(&entry_key);
                }
            }
            if !hosts.entries.contains_key(&key) && hosts.entries.len() >= max_hosts {
                Err(DataFlowError::Exhausted("session host inventory".into()))
            } else {
                Ok(hosts.entries.entry(key).or_insert_with(|| Arc::new(Mutex::new(Host::new(scope)))).clone())
            }
        };
        crate::global_param::request_refs::SharedGroupProtection::release_vec(released_grouped);
        SessionPageProtection::release_vec(released_guards);
        result
    }
    pub fn note_session_resolved_pages<'a>(&self,name:&str,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,
        resolved:impl IntoIterator<Item=(&'a PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>,
        extra:impl IntoIterator<Item=&'a PageIdentity>)->Result<()> {
        scope.check()?;let key=host_key(name,scope);
        let host = self.ensure_host_entry(key, scope)?;
        let mut host=host.lock();scope.check()?;
        if !host.primary {
            for (identity,handle) in resolved {
                let page_id=identity.page_id;
                let full=host.pages.total>=65536;
                let map=host.pages.namespace_mut(identity);
                if let Some(entry)=map.get_mut(&page_id) {
                    if entry.guard.is_none() && entry.resolved.is_none() {
                        entry.resolved=Some(handle);
                    }
                    continue;
                }
                if full {return Err(DataFlowError::Exhausted("session host page bound".into()));}
                map.insert(page_id,HostPage {guard:None,resolved:Some(handle),bindings:None});
                host.pages.total+=1;
            }
            for identity in extra {
                let page_id=identity.page_id;
                let full=host.pages.total>=65536;
                let map=host.pages.namespace_mut(identity);
                if map.contains_key(&page_id) {continue;}
                if full {return Err(DataFlowError::Exhausted("session host page bound".into()));}
                map.insert(page_id,HostPage {guard:None,resolved:None,bindings:None});
                host.pages.total+=1;
            }
            return Ok(());
        }
        let remaining=65536usize.saturating_sub(host.pages.len());
        let mut pending_resolved:Vec<(&'a PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>=Vec::new();
        let mut seen:ahash::AHashMap<(&'a str,&'a str,&'a str,&'a str),ahash::AHashSet<u64>>=ahash::AHashMap::new();
        let mut exhausted=false;
        for (identity,handle) in resolved {
            if host.pages.contains_key(identity) {continue;}
            if !seen.entry(identity.key_parts()).or_default().insert(identity.page_id) {continue;}
            if pending_resolved.len()>=remaining {exhausted=true;break;}
            pending_resolved.push((identity,handle));
        }
        if !pending_resolved.is_empty() {
            let handles=pending_resolved.iter().map(|(_,h)|h.clone()).collect::<Vec<_>>();
            let guards=store.protect_resolved_pages(name,handles)?;
            Self::insert_snapshot_pages(&mut host,pending_resolved,Some(guards));
        }
        if exhausted {return Err(DataFlowError::Exhausted("session host page bound".into()));}
        let remaining=65536usize.saturating_sub(host.pages.len());
        let mut pending_extra=indexmap::IndexSet::<PageIdentity,ahash::RandomState>::with_hasher(Default::default());
        for identity in extra {
            if host.pages.contains_key(identity) || pending_extra.contains(identity) {continue;}
            if pending_extra.len()>=remaining {exhausted=true;break;}
            pending_extra.insert(identity.clone());
        }
        if !pending_extra.is_empty() {
            store.protect_session_pages_into(name,pending_extra.into_iter().collect(),|page,guard| {
                host.pages.insert(page,HostPage {guard:Some(guard),resolved:None,bindings:None});
            })?;
        }
        if exhausted {return Err(DataFlowError::Exhausted("session host page bound".into()));}
        Ok(())
    }
    fn note_session_pages_compact(
        &self,
        name:&str,
        scope:&Arc<RequestScope>,
        store:&Arc<ReplicaStore>,
        templates:&[PageIdentity],
        ids:&[u64],
        ids_unique:bool,
        resolved:&mut dyn FnMut(usize,usize)->Option<crate::global_param::replicas::ResolvedPageHandle>,
    )->Result<()> {
        scope.check()?;let key=host_key(name,scope);
        let host = self.ensure_host_entry(key, scope)?;
        let mut host=host.lock();scope.check()?;
        if templates.is_empty() || ids.is_empty() {return Ok(());}
        if !host.primary {
            for template in templates {
                let room=65536usize.saturating_sub(host.pages.total);
                let map=host.pages.namespace_mut(template);
                if map.is_empty() && room>0 {map.reserve(ids.len().min(room));}
                let mut inserted=0usize;
                let limit=room;
                for &page_id in ids {
                    match map.entry(page_id) {
                        std::collections::hash_map::Entry::Occupied(_)=>{}
                        std::collections::hash_map::Entry::Vacant(slot)=>{
                            if inserted>=limit {
                                host.pages.total+=inserted;
                                return Err(DataFlowError::Exhausted("session host page bound".into()));
                            }
                            slot.insert(HostPage {guard:None,resolved:None,bindings:None});
                            inserted+=1;
                        }
                    }
                }
                host.pages.total+=inserted;
            }
            return Ok(());
        }
        let remaining=65536usize.saturating_sub(host.pages.len());
        let total_hint=templates.len().saturating_mul(ids.len()).min(remaining);
        let mut pending:Vec<(usize,usize,u64)>=Vec::with_capacity(total_hint);
        let mut exhausted=false;
        let mut distinct_templates=true;
        if templates.len()>1 {
            let mut seen_ns:ahash::AHashSet<(&str,&str,&str,&str)>=ahash::AHashSet::with_capacity(templates.len());
            for t in templates {
                if !seen_ns.insert(t.key_parts()) {distinct_templates=false;break;}
            }
        }
        if ids_unique && distinct_templates {
            'outer: for (t_idx,template) in templates.iter().enumerate() {
                let existing=host.pages.namespace(template);
                for (col_idx,&page_id) in ids.iter().enumerate() {
                    if existing.is_some_and(|map|map.contains_key(&page_id)) {continue;}
                    if pending.len()>=remaining {exhausted=true;break 'outer;}
                    pending.push((t_idx,col_idx,page_id));
                }
            }
        } else {
            let mut seen:ahash::AHashMap<(&str,&str,&str,&str),ahash::AHashSet<u64>>=ahash::AHashMap::with_capacity(templates.len());
            'outer: for (t_idx,template) in templates.iter().enumerate() {
                let existing=host.pages.namespace(template);
                let seen_ids=seen.entry(template.key_parts()).or_default();
                for (col_idx,&page_id) in ids.iter().enumerate() {
                    if existing.is_some_and(|map|map.contains_key(&page_id)) || !seen_ids.insert(page_id) {continue;}
                    if pending.len()>=remaining {exhausted=true;break 'outer;}
                    pending.push((t_idx,col_idx,page_id));
                }
            }
        }
        if !pending.is_empty() {
            // Reserve per-namespace target buckets up front before installing guards.
            let mut counts_by_t=vec![0usize;templates.len()];
            for &(t_idx,_,_) in &pending {counts_by_t[t_idx]+=1;}
            for (t_idx,count) in counts_by_t.into_iter().enumerate() {
                if count>0 {host.pages.namespace_mut(&templates[t_idx]).reserve(count);}
            }
            store.protect_session_pages_compact(name,templates,&pending,resolved,|t_idx,page_id,guard| {
                let map=host.pages.namespace_mut(&templates[t_idx]);
                if map.insert(page_id,HostPage {guard:Some(guard),resolved:None,bindings:None}).is_none() {
                    host.pages.total+=1;
                }
            })?;
        }
        if exhausted {return Err(DataFlowError::Exhausted("session host page bound".into()));}
        Ok(())
    }
    /// Reconcile optional residency only after an authoritative publication.
    /// Binding/version order protects late confirmations; other bindings and
    /// request owners retain their guards. Real page leases are independent.
    pub(crate) fn reconcile_session_pages<'a>(&self,name:&str,scope:&Arc<RequestScope>,
        binding:&str,version:u64,pages:impl IntoIterator<Item=&'a PageIdentity>)->Result<usize> {
        scope.check()?;
        let Some(host)=self.host_record(&host_key(name,scope)) else {return Ok(0)};
        let mut host=host.lock();scope.check()?;
        if host.published.get(binding).is_some_and(|previous|*previous>=version) {return Ok(0);}
        if !host.published.contains_key(binding) && host.published.len()>=4096 {
            return Err(DataFlowError::Exhausted("session host publication bindings".into()));
        }
        let binding:Arc<str>=host.published.get_key_value(binding).map_or_else(||Arc::from(binding),|(key,_)|key.clone());
        let mut released=Vec::new();
        if !host.pages.is_empty() {
            let mut by_ns:ahash::AHashMap<(&str,&str,&str,&str),ahash::AHashSet<u64>>=ahash::AHashMap::new();
            for page in pages {
                by_ns.entry(page.key_parts()).or_default().insert(page.page_id);
            }
            let mut kept_total=0usize;
            host.pages.namespaces.retain(|ns,ids| {
                let live=by_ns.get(&ns.key_parts());
                ids.retain(|&page_id,entry| {
                    if live.is_some_and(|set|set.contains(&page_id)) {entry.insert_binding(binding.clone());true}
                    else if entry.remove_binding_became_empty(binding.as_ref()) {
                        if let Some(guard)=entry.guard.take() {released.push(guard);}false
                    } else {true}
                });
                kept_total+=ids.len();
                !ids.is_empty()
            });
            host.pages.total=kept_total;
        }
        host.published.insert(binding,version);
        drop(host);
        let retired=released.len();SessionPageProtection::release_many(released);
        Ok(retired)
    }
    /// Relinquish only this request's optional cache-residency protection.
    /// Actual readers, producers, publication receipts and other host owners
    /// keep their independent physical pins. Future pages join the same live
    /// service normally; routing and its activation receipt are not reset.
    pub fn release_request_cache_protection(&self,name:&str,scope:&Arc<RequestScope>)->Result<usize> {
        scope.check()?;
        if name.is_empty() || name.len()>256 {return Err(DataFlowError::Invalid("cache protection session identity".into()));}
        let key=host_key(name,scope);
        let Some(host)=self.host_record(&key) else {return Ok(0)};
        let (pages,grouped,grouped_count)={let mut host=host.lock();scope.check()?;
            let pages=std::mem::take(&mut host.pages);
            let grouped=std::mem::take(&mut host.grouped);
            let grouped_count=std::mem::take(&mut host.grouped_pages);
            (pages,grouped,grouped_count)};
        let count=pages.values().filter(|page|page.guard.is_some()).count()+grouped_count;
        drop(grouped);
        // Dropping the existing global_param guards publishes real capacity
        // events; it does not force eviction or forge any completion.
        SessionPageProtection::release_many(pages.into_values().filter_map(|entry|entry.guard));Ok(count)
    }
    /// A completed immutable publication may relinquish optional residency for
    /// its own pages without releasing other cache fields or request owners.
    /// Actual readers/producers and explicitly retained content remain
    /// authoritative; recomputability alone does not retain a last replica. This permits ordinary tier offload during a long
    /// request instead of pinning every historical snapshot until request exit.
    pub(crate) fn release_published_cache_protection<'a>(&self,scope:&Arc<RequestScope>,
        pages:impl IntoIterator<Item=&'a PageIdentity>)->Result<usize> {
        scope.check()?;
        let selected=pages.into_iter().collect::<std::collections::HashSet<_>>();
        let mut released=Vec::new();
        {
            let hosts=self.hosts.lock().entries.range(scope_range(scope))
                .map(|(_,host)|host.clone()).collect::<Vec<_>>();
            for host in hosts {
                let mut host=host.lock();scope.check()?;
                for page in &selected {
                    if let Some(entry)=host.pages.get_mut(*page) {
                        if let Some(guard)=entry.guard.take() {released.push(guard);}
                    }
                }
            }
        }
        let count=released.len();SessionPageProtection::release_many(released);Ok(count)
    }
    /// Allocation continues an admitted service; it must not take routing back
    /// from a later stage. This is a receipt tied to the original RequestScope,
    /// not a cache of current Redis primary ownership. Explicit activation still
    /// validates every claim, including rejection of a retired service.
    pub async fn ensure_session_service(&self,name:&str,subscriber:&SessionSubscriber,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,service_id:&str)->Result<()> {
        self.ensure_session_service_with_snapshot(name,subscriber,scope,store,service_id,None).await
    }
    pub(crate) async fn ensure_session_service_with_snapshot(&self,name:&str,subscriber:&SessionSubscriber,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,service_id:&str,
        snapshot:Option<crate::global_param::request_refs::RequestPageSnapshot>)->Result<()> {
        if service_id.is_empty() || service_id.len()>4096 {return Err(DataFlowError::Invalid("session service identity".into()));}
        if (subscriber.epoch,subscriber.owner,subscriber.request)!=(scope.owner().epoch,scope.owner().id,scope.request()) {
            return Err(DataFlowError::Stale("subscriber request scope".into()));
        }
        self.note_session_pages(name,scope,store,std::iter::empty::<PageIdentity>())?;
        let key=host_key(name,scope);
        let activation=self.host_record(&key).ok_or(DataFlowError::Cancelled)?.lock().activation.clone();
        let mut completed=activation.lock().await;
        scope.check()?;
        if let Some(previous)=completed.as_ref() {
            if previous!=service_id {return Err(DataFlowError::Invalid("request service identity changed".into()));}
            if let Some(snapshot)=snapshot {
                let events=store.capacity_events();
                SessionPageProtection::retry_on_removing(scope,events.as_ref(),|| {
                    self.note_session_pages_from_snapshot(name,scope,store,&snapshot)
                }).await?;
            }
            return Ok(());
        }
        self.activate_session_service_owned(name,subscriber,scope,store,service_id,snapshot.as_ref()).await?;
        *completed=Some(service_id.to_owned());
        Ok(())
    }
    pub async fn activate_session_service(&self,name:&str,subscriber:&SessionSubscriber,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,service_id:&str)->Result<()> {
        self.activate_session_service_with_snapshot(name,subscriber,scope,store,service_id,None).await
    }
    pub(crate) async fn activate_session_service_with_snapshot(&self,name:&str,subscriber:&SessionSubscriber,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,service_id:&str,
        snapshot:Option<crate::global_param::request_refs::RequestPageSnapshot>)->Result<()> {
        let metadata=self.clone();let name=name.to_owned();let subscriber=subscriber.clone();
        let scope=scope.clone();let store=store.clone();let service_id=service_id.to_owned();
        // Page protection walks and metadata construction are native CPU work.
        // Keep them off the readiness reactor; Redis still uses its async SDK.
        // The detached original operation retains scope/guards until the claim
        // physically completes, independently of its observing caller.
        omni_native_runtime::task::submit_owned(async move {
            metadata.activate_session_service_owned(&name,&subscriber,&scope,&store,&service_id,snapshot.as_ref()).await
        }).map_err(|_|DataFlowError::Stopping)?.await
            .ok_or_else(||DataFlowError::Metadata("activation owner stopped".into()))?
    }
    fn collect_snapshot_handles<'a>(host:&Host,snapshot:&'a crate::global_param::request_refs::RequestPageSnapshot)
        ->(Vec<(&'a PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>,Vec<(&'a PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>,bool) {
        let mut pending=Vec::with_capacity(snapshot.len_hint().min(65536usize.saturating_sub(host.pages.len())));
        let mut unguarded=Vec::new();
        if host.pages.is_empty() && snapshot.has_unique_grouped_pages() {
            let mut exhausted=false;
            for (identity,handle) in snapshot.resolved_pages() {
                if pending.len()>=65536 {exhausted=true;break;}
                pending.push((identity,handle));
            }
            return (pending,unguarded,exhausted);
        }
        let mut seen:ahash::AHashMap<(&'a str,&'a str,&'a str,&'a str),ahash::AHashSet<u64>>=ahash::AHashMap::new();
        let mut exhausted=false;
        for (identity,handle) in snapshot.resolved_pages() {
            if let Some(existing)=host.pages.get(identity) {
                if existing.guard.is_none() && seen.entry(identity.key_parts()).or_default().insert(identity.page_id) {
                    unguarded.push((identity,handle));
                }
                continue;
            }
            if !seen.entry(identity.key_parts()).or_default().insert(identity.page_id) {continue;}
            if host.pages.len().saturating_add(pending.len())>=65536 {exhausted=true;break;}
            pending.push((identity,handle));
        }
        (pending,unguarded,exhausted)
    }
    fn insert_snapshot_pages(host:&mut Host,pending:Vec<(&PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>,
        guards:Option<Vec<SessionPageProtection>>) {
        let mut counts:ahash::AHashMap<(&str,&str,&str,&str),usize>=ahash::AHashMap::new();
        for (identity,_) in &pending {
            *counts.entry(identity.key_parts()).or_default()+=1;
        }
        let mut reserved:ahash::AHashSet<(&str,&str,&str,&str)>=ahash::AHashSet::with_capacity(counts.len());
        for (identity,_) in &pending {
            let parts=identity.key_parts();
            if reserved.insert(parts) {
                if let Some(&count)=counts.get(&parts) {
                    host.pages.namespace_mut(identity).reserve(count);
                }
            }
        }
        match guards {
            Some(guards)=>{
                for ((identity,_),guard) in pending.into_iter().zip(guards) {
                    let map=host.pages.namespace_mut(identity);
                    if map.insert(identity.page_id,HostPage {guard:Some(guard),resolved:None,bindings:None}).is_none() {
                        host.pages.total+=1;
                    }
                }
            },
            None=>{
                for (identity,_) in pending {
                    let map=host.pages.namespace_mut(identity);
                    if map.insert(identity.page_id,HostPage {guard:None,resolved:None,bindings:None}).is_none() {
                        host.pages.total+=1;
                    }
                }
            }}
    }
    fn note_session_pages_from_snapshot(&self,name:&str,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,
        snapshot:&crate::global_param::request_refs::RequestPageSnapshot)->Result<()> {
        scope.check()?;let key=host_key(name,scope);
        let host = self.ensure_host_entry(key, scope)?;
        let mut host=host.lock();scope.check()?;
        let (pending,unguarded,exhausted)=Self::collect_snapshot_handles(&host,snapshot);
        if host.primary && !unguarded.is_empty() {
            let handles=unguarded.iter().map(|(_,h)|h.clone()).collect::<Vec<_>>();
            let guards=store.protect_resolved_pages(name,handles)?;
            for ((identity,_),guard) in unguarded.into_iter().zip(guards) {
                if let Some(entry)=host.pages.get_mut(identity) {entry.guard=Some(guard);}
            }
        }
        if !pending.is_empty() {
            if host.primary {
                let handles=pending.iter().map(|(_,h)|h.clone()).collect::<Vec<_>>();
                let guards=store.protect_resolved_pages(name,handles)?;
                Self::insert_snapshot_pages(&mut host,pending,Some(guards));
            } else {
                Self::insert_snapshot_pages(&mut host,pending,None);
            }
        }
        if exhausted {return Err(DataFlowError::Exhausted("session host page bound".into()));}
        Ok(())
    }
    async fn activate_session_service_owned(&self,name:&str,subscriber:&SessionSubscriber,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,service_id:&str,
        snapshot:Option<&crate::global_param::request_refs::RequestPageSnapshot>)->Result<()> {
        self.with_request_subscription(name,subscriber,scope,|| async {
            self.note_session_pages(name,scope,store,std::iter::empty::<PageIdentity>())?;
            let key=host_key(name,scope);
            let host=self.host_record(&key).ok_or(DataFlowError::Cancelled)?;
            let events=store.capacity_events();
            let (guards,snapshot_guards)=SessionPageProtection::retry_on_removing(scope,events.as_ref(),||->Result<_> {
                let mut host=host.lock();scope.check()?;
                let mut snapshot_guards=Vec::new();
                if let Some(snapshot)=snapshot {
                    let used_grouped=if self.is_local() && host.grouped.is_empty() && snapshot.len_hint()<=65536 {
                        if let Some((protections,page_count))=snapshot.acquire_grouped_host_protections(name,store)? {
                            if !host.pages.is_empty() {
                                for identity in snapshot.grouped_identities() {
                                    host.pages.remove_unguarded(identity);
                                }
                            }
                            let base_count = host.pages.len().saturating_add(page_count);
                            if base_count > 65536 {return Err(DataFlowError::Exhausted("session host page bound".into()));}
                            let mut direct_pending=Vec::new();
                            let mut direct_unguarded=Vec::new();
                            let mut seen:ahash::AHashSet<(&str,&str,&str,&str,u64)>=ahash::AHashSet::new();
                            let mut direct_exhausted=false;
                            for (identity,handle) in snapshot.direct_resolved_pages() {
                                let parts=identity.key_parts();
                                if !seen.insert((parts.0,parts.1,parts.2,parts.3,identity.page_id)) {continue;}
                                if let Some(existing)=host.pages.get(identity) {
                                    if existing.guard.is_none() {
                                        direct_unguarded.push((identity,handle));
                                    }
                                    continue;
                                }
                                if base_count.saturating_add(direct_pending.len())>=65536 {direct_exhausted=true;break;}
                                direct_pending.push((identity,handle));
                            }
                            if !direct_unguarded.is_empty() {
                                let handles=direct_unguarded.iter().map(|(_,h)|h.clone()).collect::<Vec<_>>();
                                let protected=store.protect_resolved_pages(name,handles)?;
                                for ((identity,_),guard) in direct_unguarded.into_iter().zip(protected) {
                                    if let Some(entry)=host.pages.get_mut(identity) {entry.guard=Some(guard);}
                                }
                            }
                            if !direct_pending.is_empty() {
                                let handles=direct_pending.iter().map(|(_,h)|h.clone()).collect::<Vec<_>>();
                                let protected=store.protect_resolved_pages(name,handles)?;
                                Self::insert_snapshot_pages(&mut host,direct_pending,Some(protected));
                            }
                            host.grouped=protections;
                            host.grouped_pages=page_count;
                            if direct_exhausted {return Err(DataFlowError::Exhausted("session host page bound".into()));}
                            true
                        } else {false}
                    } else {false};
                    if used_grouped {
                    } else {
                        let (pending,unguarded,exhausted)=Self::collect_snapshot_handles(&host,snapshot);
                        if !unguarded.is_empty() {
                            let handles=unguarded.iter().map(|(_,h)|h.clone()).collect::<Vec<_>>();
                            let protected=match store.protect_resolved_pages(name,handles) {
                                Ok(protected)=>protected,
                                Err(error)=>{SessionPageProtection::release_vec(snapshot_guards);return Err(error);}
                            };
                            if self.is_local() {
                                for ((identity,_),guard) in unguarded.into_iter().zip(protected) {
                                    if let Some(entry)=host.pages.get_mut(identity) {entry.guard=Some(guard);}
                                }
                            } else {
                                snapshot_guards.extend(protected);
                            }
                        }
                        if !pending.is_empty() {
                            let handles=pending.iter().map(|(_,h)|h.clone()).collect::<Vec<_>>();
                            let protected=match store.protect_resolved_pages(name,handles) {
                                Ok(protected)=>protected,
                                Err(error)=>{SessionPageProtection::release_vec(snapshot_guards);return Err(error);}
                            };
                            if self.is_local() {
                                Self::insert_snapshot_pages(&mut host,pending,Some(protected));
                            } else {
                                Self::insert_snapshot_pages(&mut host,pending,None);
                                snapshot_guards.extend(protected);
                            }
                        }
                        if exhausted {return Err(DataFlowError::Exhausted("session host page bound".into()));}
                    }
                }
                let guards=match host.protect_unheld_pages(name,store) {
                    Ok(guards)=>guards,
                    Err(error)=>{SessionPageProtection::release_vec(snapshot_guards);return Err(error);}
                };
            // Provisional guards already protect the bytes while Redis changes
            // routing. An uncertain claim stays protected until a fresh host read.
            Ok((guards,snapshot_guards))}).await?;
            let result=self.claim_primary_service(name,subscriber,service_id).await;
            {
                let mut host=host.lock();scope.check()?;
                if !guards.is_empty() {host.install_provisional_guards(guards);}
                if !snapshot_guards.is_empty() {host.install_provisional_guards(snapshot_guards);}
                host.subscriber=Some(subscriber.clone());host.primary=true;
            }
            // Pages recorded during the Redis claim must join the same protection.
            if !self.is_local() || snapshot.is_none() {
                SessionPageProtection::retry_on_removing(scope,events.as_ref(),|| {
                    let mut host=host.lock();scope.check()?;
                    host.pages.protect_unheld_mut(name,store)
                }).await?;
            }
            scope.check()?;result
        }).await
    }
    fn host_record(&self,key:&HostKey)->Option<Arc<Mutex<Host>>> {
        self.hosts.lock().entries.get(key).cloned()
    }
    pub async fn refresh_session_hosts(&self)->Result<()> {
        self.refresh_session_hosts_with_interval(std::time::Duration::ZERO).await
    }
    pub async fn refresh_session_hosts_with_interval(&self, primary_check_interval: std::time::Duration)->Result<()> {
        use std::ops::Bound::{Excluded,Unbounded};
        // Snapshot handles under the registry lock; inspect page inventories
        // under each original record lock, and perform all Redis IO outside both.
        let entries={let mut hosts=self.hosts.lock();
            let mut entries=hosts.entries.range((hosts.cursor.as_ref().map_or(Unbounded,Excluded),Unbounded)).take(64)
                .map(|(k,h)|(k.clone(),h.clone())).collect::<Vec<_>>();
            if entries.is_empty() {entries=hosts.entries.iter().take(64).map(|(k,h)|(k.clone(),h.clone())).collect();}
            hosts.cursor=entries.last().map(|(k,_)|k.clone());entries};
        let mut failure=None;
        let mut released_guards=Vec::new();
        let mut released_grouped=Vec::new();
        let now = std::time::Instant::now();
        for (key,host) in entries {
            let (scope,subscriber,is_primary,last_checked)={let host=host.lock();(host.scope.clone(),host.subscriber.clone(),host.primary,host.last_primary_check)};
            let upgraded=scope.upgrade();
            let cancelled=upgraded.as_ref().is_some_and(|s|!s.released() && s.check().is_err());
            let released=upgraded.is_none_or(|s|s.released());
            if cancelled || released {
                let (guards,grouped)={let mut host=host.lock();host.primary=false;host.take_guards()};
                released_grouped.extend(grouped);
                released_guards.extend(guards);
                // Only unsubscribe from Redis once the scope is physically released
                // (matching registry::cleanup_request_subscriptions). A cancelled
                // scope that has not yet drained still releases its local page guards
                // and drops its host inventory if no live subscriber remains.
                let result=if released {
                    match subscriber.as_ref() {Some(s)=>self.unsubscribe_session(&key.3,s).await,None=>Ok(())}
                } else {Ok(())};
                if released {
                    match result {
                        Ok(())=>{
                            let removed={let mut hosts=self.hosts.lock();
                                if hosts.entries.get(&key).is_some_and(|current|Arc::ptr_eq(current,&host)) {hosts.entries.remove(&key)} else {None}};
                            drop(removed);
                        },Err(e)=>failure=Some(e)}
                } else if subscriber.is_none() {
                    let removed={let mut hosts=self.hosts.lock();
                        if hosts.entries.get(&key).is_some_and(|current|Arc::ptr_eq(current,&host)) {hosts.entries.remove(&key)} else {None}};
                    drop(removed);
                }
                continue;
            }
            let Some(subscriber)=subscriber else {continue;};
            if self.is_local() {
                // Local single-MM mode has no remote Redis primary election;
                // active non-cancelled scopes remain primary on this MM.
                continue;
            }
            if !is_primary {
                continue;
            }
            if !primary_check_interval.is_zero()
                && last_checked.is_some_and(|checked| now.saturating_duration_since(checked) < primary_check_interval)
            {
                continue;
            }
            match self.primary_subscribers(&key.3).await {
                Ok(primary) if !primary.contains(&subscriber)=> {
                    let mut host=host.lock();host.primary=false;host.last_primary_check=Some(now);host.release_guards();
                },
                Ok(_)=>{host.lock().last_primary_check=Some(now);},Err(e)=>failure=Some(e)}
        }
        crate::global_param::request_refs::SharedGroupProtection::release_vec(released_grouped);
        SessionPageProtection::release_vec(released_guards);
        if let Some(error)=failure {return Err(error);}Ok(())
    }
    pub fn request_session_name(&self,scope:&Arc<RequestScope>)->Option<String> {
        let hosts=self.hosts.lock();hosts.entries.range(scope_range(scope)).next().map(|(k,_)|k.3.clone())
    }
    pub fn note_request_pages(&self,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,pages:&[PageIdentity])->Result<()> {
        // Startup-selected diagnostics only. This synchronous window cannot
        // migrate threads; neither its timings nor its counts grant retention.
        static TRACE:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        let timing=(*TRACE.get_or_init(||std::env::var("OMNI_FLOW_RETENTION_DIAGNOSTICS").as_deref()==Ok("1")))
            .then(||(std::time::Instant::now(),crate::util::thread_cpu_ns()));
        let names=self.hosts.lock().entries.range(scope_range(scope)).map(|(k,_)|k.3.clone()).collect::<Vec<_>>();
        let lookup=timing.map(|(start,cpu)|(start.elapsed(),crate::util::thread_cpu_ns().saturating_sub(cpu)));
        let outcome:Result<()>=(|| {
            for name in &names {self.note_session_pages(name,scope,store,pages.iter())?;}Ok(())
        })();
        if let (Some((start,cpu)),Some((lookup_wall,lookup_cpu)))=(timing,lookup) {
            let wall=start.elapsed();let cpu=crate::util::thread_cpu_ns().saturating_sub(cpu);
            eprintln!("[detail.mm.retention.request] owner={} request={} pages={} hosts={} lookup_ms={:.3} lookup_cpu_ms={:.3} retain_ms={:.3} retain_cpu_ms={:.3} ok={}",
                scope.owner().id,scope.request(),pages.len(),names.len(),lookup_wall.as_secs_f64()*1000.,lookup_cpu as f64/1e6,
                wall.saturating_sub(lookup_wall).as_secs_f64()*1000.,cpu.saturating_sub(lookup_cpu) as f64/1e6,outcome.is_ok());
        }
        outcome
    }
    pub fn note_request_pages_lazy(&self,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>,
        page_count:usize,pages:&mut dyn FnMut()->Vec<PageIdentity>)->Result<()> {
        static TRACE:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        let timing=(*TRACE.get_or_init(||std::env::var("OMNI_FLOW_RETENTION_DIAGNOSTICS").as_deref()==Ok("1")))
            .then(||(std::time::Instant::now(),crate::util::thread_cpu_ns()));
        // Snapshot only this operation's actual Host names, exactly as the
        // eager path. No lock is held while pure descriptors are constructed.
        let names=self.hosts.lock().entries.range(scope_range(scope)).map(|(k,_)|k.3.clone()).collect::<Vec<_>>();
        let lookup=timing.map(|(start,cpu)|(start.elapsed(),crate::util::thread_cpu_ns().saturating_sub(cpu)));
        let materialized=(!names.is_empty()).then(||pages());
        let materialized_count=materialized.as_ref().map_or(page_count,Vec::len);
        let constructed=timing.map(|(start,cpu)|(start.elapsed(),crate::util::thread_cpu_ns().saturating_sub(cpu)));
        let outcome:Result<()>=(|| {
            if let Some(pages)=materialized {
                if let Some((last,previous))=names.split_last() {
                    for name in previous {self.note_session_pages(name,scope,store,pages.iter())?;}
                    self.note_session_pages_owned(last,scope,store,pages)?;
                }
            }Ok(())
        })();
        if let (Some((start,cpu)),Some((lookup_wall,lookup_cpu)),Some((built_wall,built_cpu)))=(timing,lookup,constructed) {
            eprintln!("[detail.mm.retention.request] owner={} request={} pages={} hosts={} lookup_ms={:.3} lookup_cpu_ms={:.3} materialize_ms={:.3} materialize_cpu_ms={:.3} materialize_calls={} retain_ms={:.3} retain_cpu_ms={:.3} ok={}",
                scope.owner().id,scope.request(),materialized_count,names.len(),lookup_wall.as_secs_f64()*1000.,lookup_cpu as f64/1e6,
                built_wall.saturating_sub(lookup_wall).as_secs_f64()*1000.,built_cpu.saturating_sub(lookup_cpu) as f64/1e6,usize::from(!names.is_empty()),
                start.elapsed().saturating_sub(built_wall).as_secs_f64()*1000.,crate::util::thread_cpu_ns().saturating_sub(cpu).saturating_sub(built_cpu) as f64/1e6,outcome.is_ok());
        }
        outcome
    }
    pub fn note_request_pages_compact(
        &self,
        scope:&Arc<RequestScope>,
        store:&Arc<ReplicaStore>,
        templates:&[PageIdentity],
        ids:&[u64],
        ids_unique:bool,
        resolved:&mut dyn FnMut(usize,usize)->Option<crate::global_param::replicas::ResolvedPageHandle>,
    )->Result<()> {
        static TRACE:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        let timing=(*TRACE.get_or_init(||std::env::var("OMNI_FLOW_RETENTION_DIAGNOSTICS").as_deref()==Ok("1")))
            .then(||(std::time::Instant::now(),crate::util::thread_cpu_ns()));
        let names=self.hosts.lock().entries.range(scope_range(scope)).map(|(k,_)|k.3.clone()).collect::<Vec<_>>();
        let lookup=timing.map(|(start,cpu)|(start.elapsed(),crate::util::thread_cpu_ns().saturating_sub(cpu)));
        let outcome:Result<()>=(|| {
            for name in &names {
                self.note_session_pages_compact(name,scope,store,templates,ids,ids_unique,resolved)?;
            }
            Ok(())
        })();
        if let (Some((start,cpu)),Some((lookup_wall,lookup_cpu)))=(timing,lookup) {
            let wall=start.elapsed();let cpu=crate::util::thread_cpu_ns().saturating_sub(cpu);
            eprintln!("[detail.mm.retention.request] owner={} request={} pages={} hosts={} lookup_ms={:.3} lookup_cpu_ms={:.3} materialize_ms=0.000 materialize_cpu_ms=0.000 materialize_calls=0 retain_ms={:.3} retain_cpu_ms={:.3} ok={}",
                scope.owner().id,scope.request(),templates.len().saturating_mul(ids.len()),names.len(),
                lookup_wall.as_secs_f64()*1000.,lookup_cpu as f64/1e6,
                wall.saturating_sub(lookup_wall).as_secs_f64()*1000.,cpu.saturating_sub(lookup_cpu) as f64/1e6,outcome.is_ok());
        }
        outcome
    }
    pub async fn claim_primary_service(&self,name:&str,subscriber:&SessionSubscriber,service_id:&str)->Result<()> {
        if service_id.is_empty() || service_id.len()>4096 {return Err(DataFlowError::Invalid("session service identity".into()));}
        let keys=self.subscription_keys(name,subscriber)?;
        let input=json!({"endpoint":subscriber.endpoint,"epoch":subscriber.epoch.to_string(),"member":serde_json::to_string(subscriber)?,"service_id":service_id});
        self.registry_command("claim_primary",&keys,input).await?;Ok(())
    }
    pub async fn retire_session_service(&self,name:&str,subscriber:&SessionSubscriber,service_id:&str)->Result<()> {
        let keys=self.subscription_keys(name,subscriber)?;
        self.registry_command("retire_service",&keys,json!({"service_id":service_id,"member":serde_json::to_string(subscriber)?})).await?;
        self.track_and_prune_retired_host_service(&keys[0], &keys[1], &keys[3]).await;
        Ok(())
    }
    pub async fn session_service(&self,name:&str)->Result<Option<SessionService>> {
        if name.is_empty() || name.len()>256 {return Err(DataFlowError::Invalid("service session identity".into()));}
        let prefix=self.registry_prefix()?;
        let value=self.registry_command("service",&[format!("{prefix}:mm"),format!("{prefix}:subscribers:{}",hex(name.as_bytes())),format!("{prefix}:host-service:{}",hex(name.as_bytes()))],json!({})).await?;
        serde_json::from_value(value).map_err(DataFlowError::from)
    }
    /// All live running MMs for this session, including independent PP stages.
    pub async fn session_routing(&self,name:&str)->Result<SessionRouting> {
        if name.is_empty() || name.len()>256 {return Err(DataFlowError::Invalid("primary session identity".into()));}
        let prefix=self.registry_prefix()?;
        let value=self.registry_command("routing",&[format!("{prefix}:mm"),format!("{prefix}:subscribers:{}",hex(name.as_bytes())),format!("{prefix}:host-service:{}",hex(name.as_bytes()))],json!({})).await?;
        serde_json::from_value(value).map_err(DataFlowError::from)
    }
    pub async fn primary_subscribers(&self,name:&str)->Result<Vec<SessionSubscriber>> {Ok(self.session_routing(name).await?.hosts)}

}

impl RedisMetadata {
    /// Fresh routing identity for custom retention policies; no resource-name inference.
    pub async fn session_primary_endpoints(&self,name:&str)->Result<Vec<String>> {
        Ok(self.primary_subscribers(name).await?.into_iter().map(|s|s.endpoint).collect())
    }
}

#[cfg(test)]
#[path="hosts_owned_tests.rs"]
mod owned_inventory_tests;

#[cfg(test)]
mod cache_protection_tests {
    use super::*;
    use crate::global_param::{local_transport::LocalTransport,replicas::{ReplicaKey,Location,StorageMedium}};
    use crate::lifecycle::OwnerToken;
    use std::sync::atomic::AtomicBool;
    #[test]
    fn activation_guard_projection_preserves_release_new_pages_and_cancellation() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for candidate in [false,true] {for cancel in [false,true] {
                let metadata=RedisMetadata::new_local("activation-projection").unwrap();
                let transport=Arc::new(LocalTransport::default());let directory=tempfile::tempdir().unwrap();
                let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),
                    storage:if file {StorageMedium::File {volume:"fixture".into()}}else{StorageMedium::Host {numa:None,pinned:false}}}};
                if file {transport.register_temporary_file_location(key.location.clone(),directory.path(),3,8,
                    crate::memory::FileDurability::SyncData).unwrap();}else{transport.register_location(key.location.clone(),3,8).unwrap();}
                let store=Arc::new(ReplicaStore::new(transport));let pages=(0..3).map(|page_id|PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),
                    component:"field".into(),page_id}).collect::<Vec<_>>();
                for page in &pages {drop(store.initialize(page,&key,&[73;8]).await.unwrap());}
                let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
                metadata.note_session_pages("s",&scope,&store,pages[..2].iter()).unwrap();
                let host=metadata.host_record(&(1,1,1,"s".into())).unwrap();
                // Exercise the exact production capture/install helpers; retain
                // the old owned-key projection as the full-equality oracle.
                let (old,new)={let host=host.lock();
                    if candidate {(Vec::new(),host.protect_unheld_pages("s",&store).unwrap())}else{
                        let keys=host.pages.iter_owned().filter(|(_,entry)|entry.guard.is_none()).map(|(page,_)|page).collect::<Vec<_>>();
                        let guards=store.protect_session_pages("s",keys.iter()).unwrap();
                        (keys.into_iter().zip(guards).collect::<Vec<_>>(),Vec::new())
                    }};
                assert!(store.evict(&pages[0],&key).await.is_err(),"provisional guard is real before the claim");
                metadata.release_request_cache_protection("s",&scope).unwrap();
                metadata.note_session_pages("s",&scope,&store,[&pages[1],&pages[2]]).unwrap();
                if cancel {scope.cancel();}
                {let mut host=host.lock();
                    if scope.check().is_ok() {
                        if candidate {host.install_provisional_guards(new);}else{
                            for (page,guard) in old {if let Some(entry)=host.pages.get_mut(&page) {entry.guard=Some(guard);}}
                        }
                        host.primary=true;
                        host.pages.protect_unheld_mut("s",&store).unwrap();
                    }else{drop((old,new));}
                    assert!(!host.pages.contains_key(&pages[0]),"explicitly released page must not be resurrected");
                    assert!(host.pages.values().all(|entry|entry.guard.is_some()!=cancel));
                    if candidate && !cancel {for (page,entry) in host.pages.iter_owned() {assert_eq!(entry.guard.as_ref().unwrap().identity(),&page);}}
                    host.release_guards();
                }
                for page in &pages {store.evict(page,&key).await.unwrap();}
            }}}
        });
    }
    #[test]
    fn primary_inventory_batch_preserves_prefix_duplicates_and_page_bound() {
        let metadata=RedisMetadata::new_local("inventory-prefix").unwrap();
        let store=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let page=|page_id|PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id};
        metadata.note_session_pages("s",&scope,&store,[] as [PageIdentity;0]).unwrap();
        let host=metadata.host_record(&(1,1,1,"s".into())).unwrap();host.lock().primary=true;
        let invalid=PageIdentity {parameter:"".into(),..page(99)};
        assert!(matches!(metadata.note_session_pages("s",&scope,&store,[page(0),page(0),invalid,page(1)]),Err(DataFlowError::Invalid(_))));
        {let host=host.lock();assert_eq!(host.pages.len(),1);assert!(host.pages[&page(0)].guard.is_some());}
        // Fill the existing inventory without changing real guards. The final
        // valid new page must be installed before the first capacity error.
        {let mut host=host.lock();for id in 1..65535 {host.pages.insert(page(id),HostPage {guard:None,resolved:None,bindings:Default::default()});}}
        assert!(matches!(metadata.note_session_pages("s",&scope,&store,[page(0),page(65535),page(65535),page(65536)]),Err(DataFlowError::Exhausted(_))));
        {let host=host.lock();assert_eq!(host.pages.len(),65536);assert!(host.pages[&page(65535)].guard.is_some());assert!(!host.pages.contains_key(&page(65536)));}
        metadata.note_session_pages("s",&scope,&store,[page(0),page(65535)]).unwrap();
        scope.cancel();assert!(metadata.note_session_pages("s",&scope,&store,[page(65536)]).is_err());
    }
    #[test]
    fn host_scope_inspection_is_read_only_and_distinguishes_expired_inventories() {
        omni_native_runtime::task::block_on(async {
            let metadata=RedisMetadata::new_local("host-inspection").unwrap();let backend=Arc::new(LocalTransport::default());
            let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            backend.register_location(key.location.clone(),1,8).unwrap();let store=Arc::new(ReplicaStore::new(backend));let page=PageIdentity {parameter:"inspect".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:1};
            drop(store.initialize(&page,&key,&[1;8]).await.unwrap());
            let scope=|id|Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},id,Arc::new(AtomicBool::new(false))));
            let live=scope(1);let released=scope(2);let gone=scope(3);
            for value in [&live,&released,&gone] {metadata.note_session_pages("s",value,&store,std::iter::empty::<PageIdentity>()).unwrap();}
            metadata.host_record(&(1,1,1,"s".into())).unwrap().lock().primary=true;
            metadata.note_session_pages("s",&live,&store,[&page]).unwrap();released.release();drop(gone);
            let value=metadata.inspect_host_scopes();assert_eq!(value["records"],3);assert_eq!(value["expired_records"],2);
            assert_eq!(value["released_records"],1);assert_eq!(value["scope_gone_records"],1);assert_eq!(value["inventory_pages"],1);
            assert!(store.evict(&page,&key).await.is_err(),"inspection does not release live host protection");
            drop(live);metadata.refresh_session_hosts().await.unwrap();store.evict(&page,&key).await.unwrap();
        });
    }
    #[test]
    #[ignore="local real session inventory hashing and capacity benchmark"]
    fn session_inventory_local_cost() {
        use std::{hint::black_box,time::Instant};
        let metadata=RedisMetadata::new("redis://127.0.0.1:1","inventory-cost",1,Duration::from_millis(10)).unwrap();
        let store=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let pages=(0..1024).flat_map(|page_id|(0..27).map(move |component|PageIdentity {
            parameter:"qualified.parameter.with.a.stable.immutable.resource.namespace".into(),
            revision:"revision".into(),schema:"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            component:format!("field.{component}.values").into(),page_id})).collect::<Vec<_>>();
        let mut times=[Vec::new(),Vec::new()];
        for round in 0usize..8 {for mode in [round%2,1-round%2] {
            let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},(round+1) as u64,Arc::new(AtomicBool::new(false))));
            // Former container and insertion sequence, with actual full keys
            // and HostPage values. Candidate includes real registry/scope work.
            let mut former=HashMap::<PageIdentity,HostPage>::new();
            let begin=Instant::now();
            if mode==0 {for page in &pages {if !former.contains_key(page) {
                former.insert(page.clone(),HostPage {guard:None,resolved:None,bindings:Default::default()});
            }}} else {metadata.note_session_pages("session",&scope,&store,&pages).unwrap();}
            times[mode].push(begin.elapsed().as_secs_f64()*1000.);
            if mode==0 {assert_eq!(former.len(),pages.len());black_box(&former);}
            else {
                let host=metadata.hosts.lock().entries.remove(&(1,1,(round+1) as u64,"session".into())).unwrap();
                assert_eq!(host.lock().pages.len(),pages.len());black_box(&host);
            }
        }}
        println!("session_inventory records={} pairs=8 former_container_ms={:?} actual_note_ms={:?}",pages.len(),times[0],times[1]);
    }
    #[test]
    fn unrelated_host_progresses_while_another_inventory_is_busy() {
        let metadata=RedisMetadata::new("redis://127.0.0.1:1","host-record-locks",1,std::time::Duration::from_millis(10)).unwrap();
        let store=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let scopes=[1,2].map(|request|Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},request,Arc::new(AtomicBool::new(false)))));
        let page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"x".into(),page_id:1};
        let (entered,wait)=std::sync::mpsc::channel();let (release,resume)=std::sync::mpsc::channel();
        let first_metadata=metadata.clone();let first_store=store.clone();let first_scope=scopes[0].clone();let first_page=page.clone();
        let first=std::thread::spawn(move ||first_metadata.note_session_pages("s",&first_scope,&first_store,
            std::iter::once_with(||{entered.send(()).unwrap();resume.recv().unwrap();first_page})));
        wait.recv_timeout(Duration::from_secs(2)).unwrap();
        let (completed,result)=std::sync::mpsc::channel();let second_metadata=metadata.clone();let second_store=store.clone();let second_scope=scopes[1].clone();
        let second=std::thread::spawn(move ||completed.send(second_metadata.note_session_pages("s",&second_scope,&second_store,[page])).unwrap());
        let progress=result.recv_timeout(Duration::from_secs(2));
        release.send(()).unwrap();first.join().unwrap().unwrap();second.join().unwrap();
        progress.expect("an unrelated Host must not wait for another page inventory").unwrap();
        for scope in &scopes {assert_eq!(metadata.host_record(&(1,1,scope.request(),"s".into())).unwrap().lock().pages.len(),1);}
        scopes[0].cancel();
        omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
        assert!(metadata.host_record(&(1,1,1,"s".into())).is_none());
        assert!(metadata.note_session_pages("s",&scopes[0],&store,[] as [&PageIdentity;0]).is_err());
        assert!(metadata.host_record(&(1,1,1,"s".into())).is_none(),"cancelled scope cannot recreate a retired record");
        assert_eq!(metadata.host_record(&(1,1,2,"s".into())).unwrap().lock().pages.len(),1);
    }

    #[test]
    fn published_snapshot_release_is_page_scoped_and_keeps_real_readers() {
        omni_native_runtime::task::block_on(async {
            let metadata=RedisMetadata::new("redis://127.0.0.1:1","snapshot-pins",1,std::time::Duration::from_millis(10)).unwrap();
            let transport=Arc::new(LocalTransport::default());
            let key=ReplicaKey {layout:"fields".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),2,8).unwrap();
            let store=Arc::new(ReplicaStore::new(transport));let pages=[1,2].map(|page_id|PageIdentity {parameter:"arbitrary".into(),revision:"r".into(),
                schema:"s".into(),component:"x".into(),page_id});
            for page in &pages {drop(store.initialize(page,&key,&[73;8]).await.unwrap());}
            let scopes=[1,2].map(|request|Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},request,Arc::new(AtomicBool::new(false)))));
            for scope in &scopes {
                metadata.note_session_pages("s",scope,&store,std::iter::empty::<PageIdentity>()).unwrap();
                metadata.hosts.lock().entries.get_mut(&(1,1,scope.request(),"s".into())).unwrap().lock().primary=true;
                metadata.note_session_pages("s",scope,&store,&pages).unwrap();
            }
            let reader=store.acquire(&pages[0],&key).unwrap();
            assert_eq!(metadata.release_published_cache_protection(&scopes[0],[&pages[0]]).unwrap(),1);
            assert_eq!(metadata.release_published_cache_protection(&scopes[0],[&pages[0]]).unwrap(),0);
            assert!(store.evict(&pages[0],&key).await.is_err());
            assert_eq!(metadata.release_published_cache_protection(&scopes[1],[&pages[0]]).unwrap(),1);
            assert!(store.evict(&pages[0],&key).await.is_err());
            assert_eq!(reader.read().unwrap(),vec![73;8]);
            drop(reader);
            store.evict(&pages[0],&key).await.unwrap();
            assert!(store.evict(&pages[1],&key).await.is_err(),"unrelated page keeps its residency");
            scopes[0].cancel();
            assert!(metadata.release_published_cache_protection(&scopes[0],[&pages[1]]).is_err());
        });
    }
    #[test]
    fn committed_inventory_preserves_aliases_readers_and_version_order() {
        omni_native_runtime::task::block_on(async {
            let metadata=RedisMetadata::new("redis://127.0.0.1:1","publication-pins",1,std::time::Duration::from_millis(10)).unwrap();
            let transport=Arc::new(LocalTransport::default());
            let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),2,8).unwrap();
            let store=Arc::new(ReplicaStore::new(transport));let a=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"x".into(),page_id:1};
            let b=PageIdentity {page_id:2,..a.clone()};
            for page in [&a,&b] {drop(store.initialize(page,&key,&[73;8]).await.unwrap());}
            let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
            metadata.note_session_pages("s",&scope,&store,[] as [&PageIdentity;0]).unwrap();
            metadata.hosts.lock().entries.get_mut(&(1,1,1,"s".into())).unwrap().lock().primary=true;
            metadata.note_session_pages("s",&scope,&store,[&a,&b]).unwrap();
            metadata.reconcile_session_pages("s",&scope,"left",1,[&a]).unwrap();
            metadata.reconcile_session_pages("s",&scope,"right",1,[&a]).unwrap();
            metadata.reconcile_session_pages("s",&scope,"left",2,[&b]).unwrap();
            assert!(store.evict(&a,&key).await.is_err(),"other binding keeps its alias");
            metadata.reconcile_session_pages("s",&scope,"left",1,[&a]).unwrap();
            assert!(store.evict(&b,&key).await.is_err(),"late receipt cannot unpin current page");
            let reader=store.acquire(&a,&key).unwrap();
            assert_eq!(metadata.reconcile_session_pages("s",&scope,"right",2,[] as [&PageIdentity;0]).unwrap(),1);
            assert!(store.evict(&a,&key).await.is_err(),"actual reader remains authoritative");
            assert_eq!(reader.read().unwrap(),vec![73;8]);drop(reader);
            store.evict(&a,&key).await.unwrap();
            assert_eq!(metadata.reconcile_session_pages("s",&scope,"left",3,[] as [&PageIdentity;0]).unwrap(),1);
            store.evict(&b,&key).await.unwrap();
            scope.cancel();
            assert!(metadata.reconcile_session_pages("s",&scope,"left",4,[] as [&PageIdentity;0]).is_err());
        });
    }

    #[test]
    fn borrowed_membership_preserves_full_identity_and_page_bound() {
        let metadata=RedisMetadata::new("redis://127.0.0.1:1","membership-bound",1,std::time::Duration::from_millis(10)).unwrap();
        let store=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let mut page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"a".into(),page_id:1};
        metadata.note_session_pages("s",&scope,&store,[&page,&page]).unwrap();
        page.component="b".into();metadata.note_session_pages("s",&scope,&store,[&page]).unwrap();
        assert_eq!(metadata.hosts.lock().entries[&(1,1,1,"s".into())].lock().pages.len(),2);
        metadata.release_request_cache_protection("s",&scope).unwrap();
        let pages=(0..65536).map(|id|PageIdentity {page_id:id,..page.clone()}).collect::<Vec<_>>();
        metadata.note_session_pages("s",&scope,&store,&pages).unwrap();
        metadata.note_session_pages("s",&scope,&store,[&pages[0],&pages[65535]]).unwrap();
        page.page_id=65536;
        assert!(matches!(metadata.note_session_pages("s",&scope,&store,[&page]),Err(DataFlowError::Exhausted(_))));
        assert_eq!(metadata.hosts.lock().entries[&(1,1,1,"s".into())].lock().pages.len(),65536);
        metadata.release_request_cache_protection("s",&scope).unwrap();
        metadata.note_session_pages("s",&scope,&store,[&page]).unwrap();
        assert_eq!(metadata.hosts.lock().entries[&(1,1,1,"s".into())].lock().pages.len(),1);
    }

    #[test]
    fn releasing_cache_pins_preserves_other_owners_real_readers_and_future_pages() {
        omni_native_runtime::task::block_on(async {
            for layout in ["full","packed"] {
                let metadata=RedisMetadata::new("redis://127.0.0.1:1","cache-pins",1,std::time::Duration::from_millis(10)).unwrap();
                let transport=Arc::new(LocalTransport::default());
                let key=ReplicaKey {layout:layout.into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
                transport.register_location(key.location.clone(),1,8).unwrap();
                let store=Arc::new(ReplicaStore::new(transport));let page=PageIdentity {parameter:"arbitrary".into(),revision:"r".into(),schema:"s".into(),component:"x".into(),page_id:1};
                drop(store.initialize(&page,&key,&[73;8]).await.unwrap());
                let scopes=[1,2].map(|request|Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},request,Arc::new(AtomicBool::new(false)))));
                for scope in &scopes {
                    metadata.note_session_pages("s",scope,&store,std::iter::empty::<PageIdentity>()).unwrap();
                    metadata.hosts.lock().entries.get_mut(&(1,1,scope.request(),"s".into())).unwrap().lock().primary=true;
                    metadata.note_session_pages("s",scope,&store,[page.clone()]).unwrap();
                    metadata.note_session_pages("s",scope,&store,[&page,&page]).unwrap();
                }
                assert_eq!(metadata.release_request_cache_protection("s",&scopes[0]).unwrap(),1);
                assert_eq!(metadata.release_request_cache_protection("s",&scopes[0]).unwrap(),0);
                assert!(store.evict(&page,&key).await.is_err(),"another owner still protects its cache");
                let reader=store.acquire(&page,&key).unwrap();
                assert_eq!(metadata.release_request_cache_protection("s",&scopes[1]).unwrap(),1);
                assert_eq!(reader.read().unwrap(),vec![73;8]);
                assert!(store.evict(&page,&key).await.is_err(),"real reader survives cache retirement");
                metadata.note_session_pages("s",&scopes[0],&store,[page.clone()]).unwrap();
                drop(reader);
                assert!(store.evict(&page,&key).await.is_err(),"later pages still join the active service");
                assert_eq!(metadata.release_request_cache_protection("s",&scopes[0]).unwrap(),1);
                store.evict(&page,&key).await.unwrap();
                scopes[0].cancel();
                assert!(metadata.release_request_cache_protection("s",&scopes[0]).is_err());
            }
        });
    }
}
