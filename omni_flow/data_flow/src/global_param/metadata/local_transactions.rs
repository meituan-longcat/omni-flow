//! Native atomic metadata transactions. Publication validates borrowed records
//! before mutation; compound reader/content transactions retain atomic preflight.
use super::*;
use super::super::{leases::LeaseGroup,session_publication::{ContentLeaseGroup,SessionEffects}};

#[derive(Clone,Default)]
pub(super) struct Page {
    resource:Arc<str>,
    rows:PageRows,
    content:Option<Box<BTreeSet<String>>>}
impl Page {
    fn for_resource(resource:Arc<str>)->Self {
        Self {resource,rows:PageRows::default(),content:None}
    }
    #[inline]
    fn content_is_empty(&self)->bool {self.content.as_deref().is_none_or(BTreeSet::is_empty)}
    #[inline]
    fn content_len(&self)->usize {self.content.as_deref().map_or(0,BTreeSet::len)}
    #[inline]
    fn content_contains(&self,owner:&str)->bool {self.content.as_deref().is_some_and(|c|c.contains(owner))}
    #[inline]
    fn content_insert(&mut self,owner:String) {self.content.get_or_insert_with(||Box::new(BTreeSet::new())).insert(owner);}
    #[inline]
    fn content_remove(&mut self,owner:&str) {
        if let Some(set)=self.content.as_deref_mut() {
            set.remove(owner);
            if set.is_empty() {self.content=None;}
        }
    }
}
/// Single-MM local metadata commonly stores one provider per page. Keep that
/// first replica inline to avoid a heap BTreeMap allocation per page while
/// preserving identical multi-provider ordering and semantics when overflowed.
#[derive(Clone,Default)]
struct PageRows {
    first:Option<(Arc<str>,Replica)>,
    more:Option<Box<BTreeMap<Arc<str>,Replica>>>}
impl PageRows {
    fn is_empty(&self)->bool {self.first.is_none()}
    fn len(&self)->usize {usize::from(self.first.is_some())+self.more.as_deref().map_or(0,BTreeMap::len)}
    #[cfg(test)]
    fn contains_key(&self,id:&str)->bool {self.get(id).is_some()}
    fn get(&self,id:&str)->Option<&Replica> {
        if let Some((first_id,first))=&self.first {
            if first_id.as_ref()==id {return Some(first);}
        }
        self.more.as_deref().and_then(|m|m.get(id))
    }
    fn get_mut(&mut self,id:&str)->Option<&mut Replica> {
        if let Some((first_id,first))=&mut self.first {
            if first_id.as_ref()==id {return Some(first);}
        }
        self.more.as_deref_mut().and_then(|m|m.get_mut(id))
    }
    fn insert_if_absent(&mut self,id:Arc<str>,replica:impl FnOnce()->Replica) {
        match self.first.as_mut() {
            None=>self.first=Some((id,replica())),
            Some((first_id,_)) if first_id.as_ref()==id.as_ref()=>{}
            Some(_)=>{self.more.get_or_insert_with(||Box::new(BTreeMap::new())).entry(id).or_insert_with(replica);}
        }
    }
    fn remove(&mut self,id:&str)->Option<Replica> {
        if self.first.as_ref().is_some_and(|(first_id,_)|first_id.as_ref()==id) {
            let removed=self.first.take().map(|(_,r)|r);
            if let Some(more)=self.more.as_deref_mut() {
                self.first=more.pop_first();
                if more.is_empty() {self.more=None;}
            }
            removed
        } else {
            let removed=self.more.as_deref_mut().and_then(|m|m.remove(id));
            if self.more.as_deref().is_some_and(BTreeMap::is_empty) {self.more=None;}
            removed
        }
    }
    fn iter(&self)->impl Iterator<Item=(&Arc<str>,&Replica)> {
        self.first.iter().map(|(k,v)|(k,v)).chain(self.more.as_deref().into_iter().flat_map(BTreeMap::iter))
    }
    fn values(&self)->impl Iterator<Item=&Replica> {
        self.first.iter().map(|(_,v)|v).chain(self.more.as_deref().into_iter().flat_map(BTreeMap::values))
    }
    #[cfg(test)]
    fn values_mut(&mut self)->impl Iterator<Item=&mut Replica> {
        self.first.iter_mut().map(|(_,v)|v).chain(self.more.as_deref_mut().into_iter().flat_map(BTreeMap::values_mut))
    }
}
#[derive(Clone)]
struct Replica {row:DirectoryDescriptor,readers:Option<Box<BTreeSet<String>>>,staging:Option<Box<str>>}
impl Replica {
    #[inline]
    fn new(row:DirectoryDescriptor,staging:Option<&str>)->Self {
        Self {row,readers:None,staging:staging.map(Box::<str>::from)}
    }
    #[inline]
    fn readers_is_empty(&self)->bool {self.readers.as_deref().is_none_or(BTreeSet::is_empty)}
    #[inline]
    fn readers_len(&self)->usize {self.readers.as_deref().map_or(0,BTreeSet::len)}
    #[inline]
    fn readers_contains(&self,token:&str)->bool {self.readers.as_deref().is_some_and(|r|r.contains(token))}
    #[inline]
    fn readers_insert(&mut self,token:String) {self.readers.get_or_insert_with(||Box::new(BTreeSet::new())).insert(token);}
    #[inline]
    fn readers_remove(&mut self,token:&str) {
        if let Some(set)=self.readers.as_deref_mut() {
            set.remove(token);
            if set.is_empty() {self.readers=None;}
        }
    }
}

pub(super) struct LocalGroupTemplate {
    pub(super) resource:Arc<str>,
    pub(super) pool_group:u64,
    pub(super) members:Vec<(Arc<str>,Arc<NativeDescriptorHeader>,u64)>,
}

#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(super) struct LocalGroupSlot {
    pub(super) template_idx:u32,
    pub(super) generation:u64,
    pub(super) slot:u32,
}

#[derive(Clone,Debug)]
pub(super) enum LocalGroupEntries {
    One(LocalGroupSlot),
    Many(Vec<LocalGroupSlot>),
}

impl LocalGroupEntries {
    fn len(&self)->usize {
        match self {Self::One(_)=>1,Self::Many(v)=>v.len()}
    }
    fn iter(&self)->std::slice::Iter<'_,LocalGroupSlot> {
        match self {Self::One(item)=>std::slice::from_ref(item).iter(),Self::Many(v)=>v.iter()}
    }
    fn find_by_template(&self,template_idx:u32)->Option<LocalGroupSlot> {
        self.iter().copied().find(|s|s.template_idx==template_idx)
    }
    fn push(&mut self,entry:LocalGroupSlot) {
        match self {
            Self::One(first)=>{
                let prev=*first;
                *self=Self::Many(vec![prev,entry]);
            }
            Self::Many(v)=>v.push(entry),
        }
    }
    fn remove_exact(&mut self,target:LocalGroupSlot)->Option<bool> {
        match self {
            Self::One(first)=>if *first==target {Some(true)} else {None},
            Self::Many(v)=>{
                let pos=v.iter().position(|s|*s==target)?;
                v.swap_remove(pos);
                if v.len()==1 {*self=Self::One(v[0]);}
                Some(false)
            }
        }
    }
}

fn hash_group_members(members:&[(Arc<str>,Arc<NativeDescriptorHeader>,u64)])->u64 {
    use std::hash::{Hash,Hasher};
    let mut hasher=ahash::AHasher::default();
    members.len().hash(&mut hasher);
    for (comp,header,bytes) in members {
        comp.hash(&mut hasher);
        header.id.hash(&mut hasher);
        header.provider.hash(&mut hasher);
        header.epoch.hash(&mut hasher);
        header.layout.hash(&mut hasher);
        bytes.hash(&mut hasher);
    }
    hasher.finish()
}

fn decode_local_page_key(key:&str)->Option<(&str,String,u64)> {
    let (prefix,b64)=key.rsplit_once(":page:")?;
    let raw=base64::decode_config(b64,base64::URL_SAFE_NO_PAD).ok()?;
    let (comp,page_str):(String,String)=serde_json::from_slice(&raw).ok()?;
    let page_id=page_str.parse::<u64>().ok()?;
    Some((prefix,comp,page_id))
}

fn encode_local_page_key(prefix:&str,component:&str,page_id:u64)->Result<String> {
    let mut scratch=Vec::with_capacity(component.len()+32);
    scratch.push(b'[');
    serde_json::to_writer(&mut scratch,component)?;
    scratch.extend_from_slice(b",\"");
    scratch.extend_from_slice(page_id.to_string().as_bytes());
    scratch.extend_from_slice(b"\"]");
    let mut key=String::with_capacity(prefix.len()+6+scratch.len()*4/3+4);
    key.push_str(prefix);
    key.push_str(":page:");
    base64::encode_config_buf(&scratch,base64::URL_SAFE_NO_PAD,&mut key);
    Ok(key)
}
fn invalid(message:&str)->DataFlowError {DataFlowError::Metadata(message.into())}
fn token(value:&str)->Result<()> {
    if value.len()!=32 || !value.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {return Err(invalid("invalid lease token"));}Ok(())
}
fn uint(value:&str,positive:bool)->Result<u64> {
    // Canonical decimal grammar without allocating a formatted copy. Parsing
    // still checks every remaining byte and overflow, including non-ASCII input.
    if value!="0" && !value.as_bytes().first().is_some_and(|b|matches!(b,b'1'..=b'9')) {
        return Err(invalid("invalid descriptor integer"));
    }
    value.parse::<u64>().ok().filter(|v|!positive || *v>0).ok_or_else(||invalid("invalid descriptor integer"))
}
impl Resource {
    fn validate_row_static(&self,row:&PublishedReplica)->Result<()> {
        uint(&row.epoch,false)?;uint(&row.bytes,true)?;
        if row.state!="ready" || row.provider.is_empty() || row.provider.len()>8192
            || row.id.is_empty() || row.id.as_ref()=="__ledger" || row.id.len()>8192 || !row.id.bytes().all(|b|b.is_ascii_alphanumeric() || b==b'-' || b==b'_')
            || !self.layouts.contains(&row.layout) {return Err(invalid("invalid replica descriptor"));}
        Ok(())
    }
    fn validate_row_dynamic(row:&PublishedReplica)->Result<u64> {
        let generation=uint(&row.generation,true)?;
        if uint(&row.slot,false)?>u32::MAX as u64 {return Err(invalid("invalid replica descriptor"));}
        Ok(generation)
    }
    fn validate_row(&self,row:&PublishedReplica)->Result<()> {
        self.validate_row_static(row)?;
        Self::validate_row_dynamic(row)?;
        Ok(())
    }
    fn validate_native_header(&self,header:&NativeDescriptorHeader)->Result<()> {
        if header.provider.is_empty() || header.provider.len()>8192
            || header.id.is_empty() || header.id.as_ref()=="__ledger" || header.id.len()>8192
            || !header.id.bytes().all(|b|b.is_ascii_alphanumeric() || b==b'-' || b==b'_')
            || !self.layouts.contains(&header.layout) {
            return Err(invalid("invalid replica descriptor"));
        }
        Ok(())
    }
    fn validate_native_dynamic(row:&NativeDescriptor)->Result<()> {
        if row.generation==0 || row.bytes==0 || row.slot>u32::MAX as u64 {
            return Err(invalid("invalid replica descriptor"));
        }
        Ok(())
    }
    fn complete(&self,page:&Page)->bool {
        let available=page.rows.values().filter(|r|r.staging.is_none()).map(|r|r.row.layout()).collect::<BTreeSet<_>>();
        self.groups.iter().any(|group|group.iter().all(|layout|available.contains(layout.as_str())))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Proof {row:PublishedReplica,token:String,#[serde(default)]staging:Option<String>}
fn page_keys<'a>(keys:&'a [String],count:usize)->Result<Vec<&'a str>> {
    if count==0 || count>256 || keys.len()!=2+2*count || keys.iter().collect::<BTreeSet<_>>().len()!=keys.len() {
        return Err(invalid("invalid/aliased local transaction keys"));
    }
    Ok(keys[2..].chunks_exact(2).map(|pair|pair[0].as_str()).collect())
}
impl LocalState {
    fn intern_group_template(
        &mut self,
        resource_prefix:&str,
        resource:&str,
        pool_group:u64,
        mut members:Vec<(Arc<str>,Arc<NativeDescriptorHeader>,u64)>,
    )->u32 {
        members.sort_by(|a,b|a.0.cmp(&b.0).then_with(||a.1.id.cmp(&b.1.id)));
        let h=hash_group_members(&members);
        let prefix_arc:Arc<str>=Arc::from(resource_prefix);
        if let Some(candidates)=self.group_template_index.get(&(prefix_arc.clone(),pool_group,h)) {
            for &idx in candidates {
                let tpl=&self.group_templates[idx as usize];
                if tpl.members.len()==members.len()
                    && tpl.members.iter().zip(&members).all(|((c1,h1,b1),(c2,h2,b2))| {
                        c1==c2 && b1==b2 && h1.id==h2.id && h1.provider==h2.provider && h1.epoch==h2.epoch && h1.layout==h2.layout
                    })
                {
                    return idx;
                }
            }
        }
        let idx=self.group_templates.len() as u32;
        self.group_templates.push(Arc::new(LocalGroupTemplate {
            resource:Arc::from(resource),
            pool_group,
            members,
        }));
        self.group_template_index.entry((prefix_arc,pool_group,h)).or_default().push(idx);
        idx
    }

    /// Promote a compact aligned-group page into `self.pages` if any strict
    /// lease/revoke/wire path touches one of its constituent components.
    fn materialize_group_for_key(&mut self,key:&str) {
        if self.group_pages.is_empty() {return;}
        let Some((prefix,_comp,page_id))=decode_local_page_key(key) else {return;};
        let (entries, remove_prefix) = {
            let Some(by_page) = self.group_pages.get_mut(prefix) else {return;};
            let Some(entries) = by_page.remove(&page_id) else {return;};
            (entries, by_page.is_empty())
        };
        if remove_prefix {
            self.group_pages.remove(prefix);
        }
        for slot_entry in entries.iter() {
            let tpl=self.group_templates[slot_entry.template_idx as usize].clone();
            for (comp,header,bytes) in &tpl.members {
                if let Ok(member_key)=encode_local_page_key(prefix,comp.as_ref(),page_id) {
                    let page=self.pages.entry(member_key).or_insert_with(||Page::for_resource(tpl.resource.clone()));
                    let native=NativeDescriptor {
                        header:header.clone(),
                        generation:slot_entry.generation,
                        slot:slot_entry.slot as u64,
                        bytes:*bytes,
                    };
                    page.rows.insert_if_absent(header.id.clone(),||Replica::new(DirectoryDescriptor::Native(native),None));
                }
            }
        }
    }

    pub(in super::super) fn try_publish_local_aligned_groups(
        &mut self,
        prefix:&str,
        resource:&str,
        buckets:Vec<(u64,u64,u64,u32,Vec<(Arc<str>,Arc<NativeDescriptorHeader>,u64)>)>,
    )->Result<bool> {
        if buckets.is_empty() {
            return Ok(false);
        }
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let check_revoked=!self.revoked.is_empty();
        let mut seen_comp:ahash::AHashSet<(u64,&str,&str)>=ahash::AHashSet::new();
        let mut last_header:*const NativeDescriptorHeader=std::ptr::null();
        let mut page_additions:ahash::AHashMap<u64,usize>=ahash::AHashMap::new();
        for (page_id,pool_group,generation,slot,members) in &buckets {
            if *pool_group==0 || members.is_empty() || members.len()>256 || *generation==0 {
                return Ok(false);
            }
            for (comp,header,bytes) in members {
                if *bytes==0 {return Err(invalid("invalid replica descriptor"));}
                let hptr=Arc::as_ptr(header);
                if hptr!=last_header {
                    config.validate_native_header(header)?;
                    if !self.registry.live_u64(&header.provider,header.epoch) {
                        return Err(invalid("publication provider is not live in this epoch"));
                    }
                    last_header=hptr;
                }
                if !seen_comp.insert((*page_id,comp.as_ref(),header.id.as_ref())) {
                    return Err(invalid("duplicate publication descriptor"));
                }
                if check_revoked && self.revoked.get(&(header.id.clone(),slot.to_string())).is_some_and(|floor|*generation<=*floor) {
                    return Err(invalid("publication generation was revoked"));
                }
            }
            if !self.pages.is_empty() {
                for (comp,_,_) in members {
                    if let Ok(member_key)=encode_local_page_key(prefix,comp.as_ref(),*page_id) {
                        if self.pages.contains_key(&member_key) {
                            return Ok(false);
                        }
                    }
                }
            }
            if let Some(existing)=self.group_pages.get(prefix).and_then(|by_page|by_page.get(page_id)) {
                for prev in existing.iter() {
                    let old_tpl=&self.group_templates[prev.template_idx as usize];
                    for (comp,header,bytes) in members {
                        if let Some((_,_,old_bytes))=old_tpl.members.iter().find(|(old_comp,old_header,_)|old_comp==comp && old_header.id==header.id) {
                            if prev.generation!=*generation || prev.slot!=*slot || bytes!=old_bytes {
                                return Err(invalid("descriptor changed without withdrawal"));
                            }
                        }
                    }
                }
                let added=page_additions.entry(*page_id).or_insert(0);
                *added+=1;
                if existing.len()+*added>256 {
                    return Err(invalid("page provider capacity"));
                }
            } else {
                let added=page_additions.entry(*page_id).or_insert(0);
                *added+=1;
                if *added>256 {
                    return Err(invalid("page provider capacity"));
                }
            }
        }
        for (page_id,pool_group,generation,slot,members) in buckets {
            let template_idx=self.intern_group_template(prefix,resource,pool_group,members);
            let new_entry=LocalGroupSlot {template_idx,generation,slot};
            let by_page = if let Some(map) = self.group_pages.get_mut(prefix) {
                map
            } else {
                self.group_pages.entry(Arc::from(prefix)).or_default()
            };
            if let Some(existing)=by_page.get_mut(&page_id) {
                if let Some(prev)=existing.find_by_template(template_idx) {
                    if prev!=new_entry {
                        return Err(invalid("descriptor changed without withdrawal"));
                    }
                    continue;
                }
                existing.push(new_entry);
            } else {
                by_page.insert(page_id,LocalGroupEntries::One(new_entry));
            }
        }
        Ok(true)
    }

    pub(in super::super) fn try_withdraw_local_aligned_group(
        &mut self,
        prefix:&str,
        resource:&str,
        page_id:u64,
        pool_group:u64,
        generation:u64,
        slot:u32,
        members:&[(Arc<str>,Arc<NativeDescriptorHeader>,u64)],
    )->Result<bool> {
        if self.group_pages.is_empty() || pool_group==0 || members.is_empty() {
            return Ok(false);
        }
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let Some(entries)=self.group_pages.get(prefix).and_then(|by_page|by_page.get(&page_id)) else {
            return Ok(false);
        };
        let mut sorted:Vec<(Arc<str>,Arc<NativeDescriptorHeader>,u64)>=members.to_vec();
        sorted.sort_by(|a,b|a.0.cmp(&b.0).then_with(||a.1.id.cmp(&b.1.id)));
        let mut matched:Option<LocalGroupSlot>=None;
        for candidate in entries.iter() {
            if candidate.generation!=generation || candidate.slot!=slot {
                continue;
            }
            let tpl=&self.group_templates[candidate.template_idx as usize];
            if tpl.pool_group==pool_group
                && tpl.members.len()==sorted.len()
                && tpl.members.iter().zip(&sorted).all(|((c1,h1,b1),(c2,h2,b2))| {
                    c1==c2 && b1==b2 && h1.id==h2.id && h1.provider==h2.provider && h1.epoch==h2.epoch && h1.layout==h2.layout
                })
            {
                matched=Some(*candidate);
                break;
            }
        }
        let Some(target)=matched else {
            return Ok(false);
        };
        for (_,header,_) in &sorted {
            config.validate_native_header(header)?;
        }
        let remove_prefix = if let Some(by_page) = self.group_pages.get_mut(prefix) {
            let remove_page = by_page
                .get_mut(&page_id)
                .and_then(|entries| entries.remove_exact(target))
                .unwrap_or(false);
            if remove_page {
                by_page.remove(&page_id);
            }
            by_page.is_empty()
        } else {
            false
        };
        if remove_prefix {
            self.group_pages.remove(prefix);
        }
        Ok(true)
    }

    pub(in super::super) fn try_withdraw_local_aligned_groups(
        &mut self,
        prefix: &str,
        resource: &str,
        groups: &[(u64, u64, u64, u32, Vec<(Arc<str>, Arc<NativeDescriptorHeader>, u64)>)],
    ) -> Result<Vec<bool>> {
        let mut outcomes = vec![false; groups.len()];
        if self.group_pages.is_empty() || groups.is_empty() {
            return Ok(outcomes);
        }
        let config = self
            .resources
            .get(resource)
            .ok_or_else(|| invalid("resource not configured"))?;
        let mut validated_headers: ahash::AHashSet<usize> = ahash::AHashSet::new();
        let mut cached_tpl_by_group: ahash::AHashMap<u64, (u32, Option<Vec<usize>>)> = ahash::AHashMap::new();
        let mut order_indices: Vec<usize> = Vec::new();
        let mut to_remove: Vec<(usize, u64, LocalGroupSlot)> = Vec::with_capacity(groups.len());
        let Some(by_page) = self.group_pages.get(prefix) else {
            return Ok(outcomes);
        };
        for (group_idx, (page_id, pool_group, generation, slot, members)) in groups.iter().enumerate() {
            if *pool_group == 0 || members.is_empty() {
                continue;
            }
            let Some(entries) = by_page.get(page_id) else {
                continue;
            };
            let mut matched: Option<LocalGroupSlot> = None;
            if let Some((cached_idx, perm)) = cached_tpl_by_group.get(pool_group) {
                if let Some(candidate) = entries.iter().find(|cand| {
                    cand.template_idx == *cached_idx
                        && cand.generation == *generation
                        && cand.slot == *slot
                }) {
                    let tpl = &self.group_templates[*cached_idx as usize];
                    if tpl.pool_group == *pool_group && tpl.members.len() == members.len() {
                        let direct_match = match perm {
                            None => tpl.members.iter().zip(members).all(|((c1, h1, b1), (c2, h2, b2))| {
                                (Arc::ptr_eq(c1, c2) || c1 == c2)
                                    && b1 == b2
                                    && (Arc::ptr_eq(h1, h2)
                                        || (h1.id == h2.id
                                            && h1.provider == h2.provider
                                            && h1.epoch == h2.epoch
                                            && h1.layout == h2.layout))
                            }),
                            Some(indices) => tpl.members.iter().zip(indices.iter()).all(|((c1, h1, b1), &pos)| {
                                let (c2, h2, b2) = &members[pos];
                                (Arc::ptr_eq(c1, c2) || c1 == c2)
                                    && b1 == b2
                                    && (Arc::ptr_eq(h1, h2)
                                        || (h1.id == h2.id
                                            && h1.provider == h2.provider
                                            && h1.epoch == h2.epoch
                                            && h1.layout == h2.layout))
                            }),
                        };
                        if direct_match {
                            matched = Some(*candidate);
                        }
                    }
                }
            }
            if matched.is_none() {
                order_indices.clear();
                order_indices.extend(0..members.len());
                order_indices.sort_by(|&left, &right| {
                    members[left]
                        .0
                        .cmp(&members[right].0)
                        .then_with(|| members[left].1.id.cmp(&members[right].1.id))
                });
                let is_identity_order = order_indices.iter().enumerate().all(|(pos, &idx)| pos == idx);
                for candidate in entries.iter() {
                    if candidate.generation != *generation || candidate.slot != *slot {
                        continue;
                    }
                    let tpl = &self.group_templates[candidate.template_idx as usize];
                    if tpl.pool_group == *pool_group
                        && tpl.members.len() == order_indices.len()
                        && tpl.members.iter().zip(order_indices.iter()).all(|((c1, h1, b1), &pos)| {
                            let (c2, h2, b2) = &members[pos];
                            (Arc::ptr_eq(c1, c2) || c1 == c2)
                                && b1 == b2
                                && (Arc::ptr_eq(h1, h2)
                                    || (h1.id == h2.id
                                        && h1.provider == h2.provider
                                        && h1.epoch == h2.epoch
                                        && h1.layout == h2.layout))
                        })
                    {
                        let perm = if is_identity_order {
                            None
                        } else {
                            Some(order_indices.clone())
                        };
                        cached_tpl_by_group.insert(*pool_group, (candidate.template_idx, perm));
                        matched = Some(*candidate);
                        break;
                    }
                }
            }
            let Some(target) = matched else {
                continue;
            };
            for (_, header, _) in members {
                let ptr = Arc::as_ptr(header) as usize;
                if validated_headers.insert(ptr) {
                    config.validate_native_header(header)?;
                }
            }
            to_remove.push((group_idx, *page_id, target));
        }
        if to_remove.is_empty() {
            return Ok(outcomes);
        }
        let remove_prefix = if let Some(by_page) = self.group_pages.get_mut(prefix) {
            for (group_idx, page_id, target) in to_remove {
                let remove_page = by_page
                    .get_mut(&page_id)
                    .and_then(|entries| entries.remove_exact(target))
                    .unwrap_or(false);
                if remove_page {
                    by_page.remove(&page_id);
                }
                outcomes[group_idx] = true;
            }
            by_page.is_empty()
        } else {
            false
        };
        if remove_prefix {
            self.group_pages.remove(prefix);
        }
        Ok(outcomes)
    }

    pub(in super::super) fn ready_for_page(&self,prefix:&str,page_id:u64,component:&str,page_key:&str)->Vec<PublishedReplica> {
        let mut out=self.ready(page_key);
        if !self.group_pages.is_empty() {
            if let Some(entries)=self.group_pages.get(prefix).and_then(|by_page|by_page.get(&page_id)) {
                for entry in entries.iter() {
                    let tpl=&self.group_templates[entry.template_idx as usize];
                    for (comp,header,bytes) in &tpl.members {
                        if comp.as_ref()==component {
                            let row=DirectoryDescriptor::Native(NativeDescriptor {
                                header:header.clone(),
                                generation:entry.generation,
                                slot:entry.slot as u64,
                                bytes:*bytes,
                            }).materialize();
                            if !out.iter().any(|existing|existing.id==row.id) {
                                out.push(row);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn install_pages(&mut self,pages:BTreeMap<String,Page>) {
        for (key,page) in pages {
            if page.rows.is_empty() && page.content_is_empty() {self.pages.remove(&key);}
            else {self.pages.insert(key,page);}
        }
    }
    fn preflight_publish(&self,resource:&str,items:&[(String,PublishedReplica)],staging:Option<&str>)->Result<()> {
        if items.is_empty() || items.len()>256 {return Err(invalid("publication descriptor bound"));}
        if let Some(nonce)=staging {token(nonce)?;}
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let mut additions=ahash::AHashMap::<&str,usize>::new();
        let mut seen=ahash::AHashSet::with_capacity(items.len());
        let check_revoked=!self.revoked.is_empty();
        let mut last_static:Option<(&str,&str,&str,&str,&str,&str)>=None;
        for (key,row) in items {
            let static_key=(row.provider.as_ref(),row.epoch.as_ref(),row.id.as_ref(),row.layout.as_ref(),row.bytes.as_ref(),row.state.as_ref());
            let generation=if last_static==Some(static_key) {
                Resource::validate_row_dynamic(row)?
            } else {
                config.validate_row_static(row)?;
                let generation=Resource::validate_row_dynamic(row)?;
                if !self.registry.live(&row.provider,&row.epoch) {return Err(invalid("publication provider is not live in this epoch"));}
                last_static=Some(static_key);
                generation
            };
            if check_revoked && self.revoked.get(&(row.id.clone(),row.slot.clone())).is_some_and(|floor|generation<=*floor) {
                return Err(invalid("publication generation was revoked"));
            }
            if !seen.insert((key.as_str(),row.id.as_ref())) {return Err(invalid("duplicate publication descriptor"));}
            let page=self.pages.get(key.as_str());
            if page.is_some_and(|page|page.resource.as_ref()!=resource) {return Err(invalid("page resource mismatch"));}
            if let Some(old)=page.and_then(|page|page.rows.get(&row.id)) {
                if !old.row.matches_published(row) || old.staging.as_deref()!=staging {return Err(invalid("descriptor changed without withdrawal"));}
            } else {
                let added=additions.entry(key.as_str()).or_default();*added+=1;
                if page.map_or(0,|page|page.rows.len())+*added>256 {return Err(invalid("page provider capacity"));}
            }
        }
        Ok(())
    }
    pub(in super::super) fn publish(&mut self,resource:&str,items:&[(String,PublishedReplica)],staging:Option<&str>)->Result<()> {
        if !self.group_pages.is_empty() {
            for (key,_) in items {self.materialize_group_for_key(key);}
        }
        self.preflight_publish(resource,items,staging)?;
        let resource_arc:Arc<str>=Arc::from(resource);
        // The caller retains the original transaction lock across both phases.
        // Preserve existing readers/content and only install new descriptors.
        for (key,row) in items {
            let page=if let Some(page)=self.pages.get_mut(key.as_str()) {page} else {
                self.pages.entry(key.clone()).or_insert_with(||Page::for_resource(resource_arc.clone()))
            };
            page.rows.insert_if_absent(row.id.clone(),||Replica::new(DirectoryDescriptor::wire(row.clone()),staging));
        }
        Ok(())
    }
    pub(in super::super) fn publish_owned(&mut self,resource:&str,items:Vec<(String,PublishedReplica)>,staging:Option<&str>)->Result<()> {
        if !self.group_pages.is_empty() {
            for (key,_) in &items {self.materialize_group_for_key(key);}
        }
        self.preflight_publish(resource,&items,staging)?;
        let resource_arc:Arc<str>=Arc::from(resource);
        self.pages.reserve(items.len());
        for (key,row) in items {
            let page=self.pages.entry(key).or_insert_with(||Page::for_resource(resource_arc.clone()));
            let id=row.id.clone();
            page.rows.insert_if_absent(id,||Replica::new(DirectoryDescriptor::wire(row),staging));
        }
        Ok(())
    }
    pub(in super::super) fn publish_native_owned(&mut self,resource:&str,items:Vec<(String,NativeDescriptor)>,staging:Option<&str>)->Result<()> {
        if items.is_empty() || items.len()>256 {return Err(invalid("publication descriptor bound"));}
        if let Some(nonce)=staging {token(nonce)?;}
        if !self.group_pages.is_empty() {
            for (key,_) in &items {self.materialize_group_for_key(key);}
        }
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let mut additions=ahash::AHashMap::<&str,usize>::new();
        let check_revoked=!self.revoked.is_empty();
        let mut last_header:*const NativeDescriptorHeader=std::ptr::null();
        for (key,row) in &items {
            let header_ptr=Arc::as_ptr(&row.header);
            if header_ptr!=last_header {
                config.validate_native_header(&row.header)?;
                if !self.registry.live_u64(&row.header.provider,row.header.epoch) {
                    return Err(invalid("publication provider is not live in this epoch"));
                }
                last_header=header_ptr;
            }
            Resource::validate_native_dynamic(row)?;
            if check_revoked && self.revoked.get(&(row.header.id.clone(),row.slot.to_string())).is_some_and(|floor|row.generation<=*floor) {
                return Err(invalid("publication generation was revoked"));
            }
            let page=self.pages.get(key.as_str());
            if page.is_some_and(|page|page.resource.as_ref()!=resource) {return Err(invalid("page resource mismatch"));}
            if let Some(old)=page.and_then(|page|page.rows.get(&row.header.id)) {
                if !old.row.matches_native(row) || old.staging.as_deref()!=staging {
                    return Err(invalid("descriptor changed without withdrawal"));
                }
            } else {
                let added=additions.entry(key.as_str()).or_default();*added+=1;
                if page.map_or(0,|page|page.rows.len())+*added>256 {return Err(invalid("page provider capacity"));}
            }
        }
        let resource_arc:Arc<str>=Arc::from(resource);
        self.pages.reserve(items.len());
        for (key,row) in items {
            let page=self.pages.entry(key).or_insert_with(||Page::for_resource(resource_arc.clone()));
            let id=row.header.id.clone();
            page.rows.insert_if_absent(id,||Replica::new(DirectoryDescriptor::Native(row),staging));
        }
        Ok(())
    }
    pub(in super::super) fn withdraw_native(&mut self,resource:&str,items:&[(String,NativeDescriptor)])->Result<()> {
        if items.is_empty() || items.len()>crate::global_param::limits::DEFAULT_INVENTORY_LIMIT {return Err(invalid("withdrawal descriptor bound"));}
        if !self.group_pages.is_empty() {
            for (key,_) in items {self.materialize_group_for_key(key);}
        }
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let mut removed=ahash::AHashSet::<(&str,&str)>::with_capacity(items.len());
        let mut content_keys:Vec<&str>=Vec::new();
        let mut last_header:*const NativeDescriptorHeader=std::ptr::null();
        for (key,row) in items {
            let header_ptr=Arc::as_ptr(&row.header);
            if header_ptr!=last_header {
                config.validate_native_header(&row.header)?;
                last_header=header_ptr;
            }
            Resource::validate_native_dynamic(row)?;
            if !removed.insert((key.as_str(),row.header.id.as_ref())) {return Err(invalid("duplicate withdrawal descriptor"));}
            let page=self.pages.get(key.as_str()).ok_or_else(||invalid("stale withdrawal descriptor"))?;
            if page.resource.as_ref()!=resource {return Err(invalid("page resource mismatch"));}
            let current=page.rows.get(&row.header.id)
                .filter(|r|r.row.matches_native(row))
                .ok_or_else(||invalid("stale withdrawal descriptor"))?;
            if !current.readers_is_empty() || current.staging.is_some() {return Err(DataFlowError::Busy("replica is in use".into()));}
            if !page.content_is_empty() {content_keys.push(key.as_str());}
        }
        if !content_keys.is_empty() {
            content_keys.sort_unstable();content_keys.dedup();
            for key in &content_keys {
                let page=&self.pages[*key];
                let available=page.rows.iter().filter(|(id,row)|!removed.contains(&(*key,id.as_ref())) && row.staging.is_none())
                    .map(|(_,row)|row.row.layout()).collect::<BTreeSet<_>>();
                if !config.groups.iter().any(|group|group.iter().all(|layout|available.contains(layout.as_str()))) {
                    return Err(DataFlowError::Busy("retained content requires a complete replica".into()));
                }
            }
        }
        for (key,row) in items {
            let empty={
                let page=self.pages.get_mut(key.as_str()).unwrap();
                page.rows.remove(&row.header.id);
                page.rows.is_empty() && page.content_is_empty()
            };
            if empty {self.pages.remove(key.as_str());}
        }
        Ok(())
    }
    pub(in super::super) fn ready(&self,key:&str)->Vec<PublishedReplica> {
        self.pages.get(key).into_iter().flat_map(|page|page.rows.values()).filter(|r|r.staging.is_none()).map(|r|r.row.materialize()).collect()
    }
    pub(in super::super) fn withdraw(&mut self,resource:&str,items:&[(String,PublishedReplica)])->Result<()> {
        if items.is_empty() || items.len()>crate::global_param::limits::DEFAULT_INVENTORY_LIMIT {return Err(invalid("withdrawal descriptor bound"));}
        if !self.group_pages.is_empty() {
            for (key,_) in items {self.materialize_group_for_key(key);}
        }
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let mut removed=ahash::AHashSet::<(&str,&str)>::with_capacity(items.len());
        let mut content_keys:Vec<&str>=Vec::new();
        let mut last_static:Option<(&str,&str,&str,&str,&str,&str)>=None;
        // Borrow the existing ledger during preflight. Retirement only removes
        // rows; copying every reader/token and unaffected backup is unnecessary.
        for (key,row) in items {
            let static_key=(row.provider.as_ref(),row.epoch.as_ref(),row.id.as_ref(),row.layout.as_ref(),row.bytes.as_ref(),row.state.as_ref());
            if last_static==Some(static_key) {
                Resource::validate_row_dynamic(row)?;
            } else {
                config.validate_row_static(row)?;
                Resource::validate_row_dynamic(row)?;
                last_static=Some(static_key);
            }
            if !removed.insert((key,&row.id)) {return Err(invalid("duplicate withdrawal descriptor"));}
            let page=self.pages.get(key).ok_or_else(||invalid("stale withdrawal descriptor"))?;
            if page.resource.as_ref()!=resource {return Err(invalid("page resource mismatch"));}
            let current=page.rows.get(&row.id).filter(|r|r.row.matches_published(row)).ok_or_else(||invalid("stale withdrawal descriptor"))?;
            if !current.readers_is_empty() || current.staging.is_some() {return Err(DataFlowError::Busy("replica is in use".into()));}
            if !page.content_is_empty() {content_keys.push(key.as_str());}
        }
        // Keep the original cross-page validation order. The flat membership
        // table replaces temporary per-page trees, never the canonical ledger.
        if !content_keys.is_empty() {
            content_keys.sort_unstable();content_keys.dedup();
            for key in &content_keys {
                let page=&self.pages[*key];
                let available=page.rows.iter().filter(|(id,row)|!removed.contains(&(*key,id.as_ref())) && row.staging.is_none())
                    .map(|(_,row)|row.row.layout()).collect::<BTreeSet<_>>();
                if !config.groups.iter().any(|group|group.iter().all(|layout|available.contains(layout.as_str()))) {
                    return Err(DataFlowError::Busy("retained content requires a complete replica".into()));
                }
            }
        }
        // No fallible operations remain. The original transaction lock still
        // excludes readers between the preflight and exact descriptor removal.
        for (key,row) in items {
            let empty={
                let page=self.pages.get_mut(key.as_str()).unwrap();
                page.rows.remove(&row.id);
                page.rows.is_empty() && page.content_is_empty()
            };
            if empty {self.pages.remove(key.as_str());}
        }
        Ok(())
    }
    pub(in super::super) fn revoke(&mut self,resource:&str,items:&[(String,PublishedReplica)],staging:Option<&str>)->Result<Vec<bool>> {
        if items.is_empty() || items.len()>256 {return Err(invalid("publication withdrawal bound"));}
        if let Some(owner)=staging {token(owner)?;}
        if !self.group_pages.is_empty() {
            for (key,_) in items {self.materialize_group_for_key(key);}
        }
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let mut seen=BTreeSet::new();let mut decisions=Vec::new();
        let mut new_floors=BTreeMap::new();
        for (key,row) in items {
            config.validate_row(row)?;
            if !seen.insert((key,&row.id)) {return Err(invalid("duplicate publication withdrawal"));}
            let page=self.pages.get(key);
            if page.is_some_and(|p|p.resource.as_ref()!=resource) {return Err(invalid("page resource mismatch"));}
            let current=page.and_then(|p|p.rows.get(&row.id));
            let remove=if let Some(current)=current {
                if !current.row.matches_published(row) {return Err(invalid("stale staged descriptor"));}
                if !current.readers_is_empty() {return Err(DataFlowError::Busy("publication still has readers".into()));}
                match (staging,current.staging.as_deref()) {
                    (None,None)=>true,(Some(expected),Some(actual)) if expected==actual=>true,
                    (Some(_),None)=>false,_=>return Err(invalid("staging owner mismatch"))}
            } else {true};
            if remove {
                let floor_key=(row.id.clone(),row.slot.clone());
                let floor=row.generation.parse::<u64>().unwrap().max(self.revoked.get(&floor_key).copied().unwrap_or(0));
                new_floors.entry(floor_key).and_modify(|old:&mut u64|*old=(*old).max(floor)).or_insert(floor);
            }
            decisions.push(remove);
        }
        if self.revoked.len()+new_floors.keys().filter(|key|!self.revoked.contains_key(*key)).count()>1_048_576 {return Err(DataFlowError::Capacity("local revocation ledger".into()));}
        for ((key,row),remove) in items.iter().zip(&decisions) {if *remove {if let Some(page)=self.pages.get_mut(key) {page.rows.remove(&row.id);}}}
        for (key,_) in items {if self.pages.get(key).is_some_and(|page|page.rows.is_empty() && page.content_is_empty()) {self.pages.remove(key);}}
        self.revoked.extend(new_floors);Ok(decisions)
    }
    #[cfg(test)]
    pub(in super::super) fn promote(&mut self,groups:&[LeaseGroup])->Result<()> {
        if !self.group_pages.is_empty() {
            for group in groups {
                for key in page_keys(&group.keys,group.pages.len())? {
                    let owned=key.to_owned();
                    self.materialize_group_for_key(&owned);
                }
            }
        }
        let mut promotions=Vec::new();
        for group in groups {
            let keys=page_keys(&group.keys,group.pages.len())?;
            let config=self.resources.get(&group.keys[0]).ok_or_else(||invalid("resource not configured"))?;
            let mut count=0;
            for (key,proofs) in keys.into_iter().zip(&group.pages) {
                let mut seen=BTreeSet::new();
                if proofs.is_empty() {return Err(invalid("empty publication proof"));}
                let page=self.pages.get(key).ok_or(DataFlowError::MissingReplica)?;
                if page.resource.as_ref()!=group.keys[0] {return Err(invalid("lease resource mismatch"));}
                for raw in proofs {
                    count+=1;if count>256 {return Err(invalid("publication proof bound"));}
                    let proof:Proof=serde_json::from_value(raw.clone())?;token(&proof.token)?;
                    let owner=proof.staging.as_deref().ok_or_else(||invalid("staging proof absent"))?;token(owner)?;config.validate_row(&proof.row)?;
                    if !seen.insert(proof.row.id.clone()) {return Err(invalid("duplicate publication proof"));}
                    let current=page.rows.get(&proof.row.id).ok_or(DataFlowError::MissingReplica)?;
                    if !current.row.matches_published(&proof.row) || current.staging.as_deref().is_some_and(|actual|actual!=owner) {return Err(invalid("stale staging proof"));}
                    if !self.registry.live(&proof.row.provider,&proof.row.epoch) {return Err(invalid("provider is not live"));}
                    promotions.push((key,proof.row.id));
                }
            }
        }
        for (key,id) in promotions {self.pages.get_mut(key).unwrap().rows.get_mut(&id).unwrap().staging=None;}
        Ok(())
    }
    fn transaction_pages<'a>(&mut self,readers:impl Iterator<Item=&'a LeaseGroup>,content:impl Iterator<Item=&'a ContentLeaseGroup>)->Result<BTreeMap<String,Page>> {
        let mut pages=BTreeMap::new();
        for (keys,count) in readers.map(|g|(&g.keys,g.pages.len())).chain(content.map(|g|(&g.keys,g.pages.len()))) {
            for key in page_keys(keys,count)? {
                if !self.resources.contains_key(&keys[0]) {return Err(invalid("lease resource is not configured"));}
                if !self.group_pages.is_empty() {self.materialize_group_for_key(key);}
                if self.pages.get(key).is_some_and(|page|page.resource.as_ref()!=keys[0]) {return Err(invalid("lease resource mismatch"));}
                pages.entry(key.into()).or_insert_with(||self.pages.get(key).cloned().unwrap_or_else(||Page::for_resource(Arc::from(keys[0].as_str()))));
            }
        }
        Ok(pages)
    }
    fn apply_readers(&self,pages:&mut BTreeMap<String,Page>,groups:&[LeaseGroup],acquire:bool)->Result<()> {
        self.apply_readers_decoded(pages,groups,acquire,|raw|Ok(serde_json::from_value(raw.clone())?))
    }
    fn apply_readers_decoded(&self,pages:&mut BTreeMap<String,Page>,groups:&[LeaseGroup],acquire:bool,
        mut decode:impl FnMut(&serde_json::Value)->Result<Proof>)->Result<()> {
        for group in groups {
            let mut present=0;let mut total=0;let mut mutations=Vec::new();
            for (key,proofs) in page_keys(&group.keys,group.pages.len())?.into_iter().zip(&group.pages) {
                if proofs.is_empty() || proofs.len()>256 {return Err(invalid("reader page bound"));}
                let config=self.resources.get(&group.keys[0]).ok_or_else(||invalid("resource not configured"))?;
                let page=&pages[key];let mut seen=BTreeSet::new();
                if acquire && page.rows.values().map(|r|r.readers_len()+usize::from(r.staging.is_some())).sum::<usize>()+page.content_len()+proofs.len()>4095 {
                    return Err(DataFlowError::Capacity("descriptor lease capacity".into()));
                }
                for raw in proofs {
                    let proof=decode(raw)?;token(&proof.token)?;config.validate_row(&proof.row)?;
                    if !seen.insert(proof.row.id.clone()) {return Err(invalid("duplicate reader descriptor"));}
                    total+=1;if total>256 {return Err(invalid("reader batch descriptor bound"));}
                    let current=page.rows.get(&proof.row.id);
                    let held=current.is_some_and(|r|r.readers_contains(&proof.token));
                    if held {present+=1;}
                    if acquire || held {
                        let current=current.ok_or(DataFlowError::MissingReplica)?;
                        if !current.row.matches_published(&proof.row) {return Err(invalid("stale reader descriptor"));}
                        if acquire {
                            if held {return Err(invalid("duplicate lease token"));}
                            if !self.registry.live(&proof.row.provider,&proof.row.epoch) {return Err(invalid("provider is not live"));}
                            if current.staging.is_some() && current.staging.as_deref()!=proof.staging.as_deref() {return Err(invalid("uncommitted descriptor requires staging ownership"));}
                        }
                    }
                    mutations.push((key,proof));
                }
            }
            if !acquire && present!=0 && present!=total {return Err(invalid("partial reader set cannot be reconciled"));}
            for (key,proof) in mutations {
                if let Some(row)=pages.get_mut(key).unwrap().rows.get_mut(&proof.row.id) {
                    if acquire {row.readers_insert(proof.token);} else {row.readers_remove(&proof.token);}
                }
            }
        }Ok(())
    }
    fn apply_content(&self,pages:&mut BTreeMap<String,Page>,groups:&[ContentLeaseGroup],retain:bool)->Result<()> {
        for group in groups {
            let config=self.resources.get(&group.keys[0]).ok_or_else(||invalid("resource not configured"))?;
            for (key,owner) in page_keys(&group.keys,group.pages.len())?.into_iter().zip(&group.pages) {
                token(owner)?;let page=pages.get_mut(key).unwrap();
                if retain {
                    if !config.complete(page) {return Err(DataFlowError::MissingReplica);}
                    if page.content_len()>=4095 && !page.content_contains(owner) {return Err(DataFlowError::Capacity("content lease capacity".into()));}
                    page.content_insert(owner.clone());
                } else {page.content_remove(owner);}
            }
        }Ok(())
    }
    pub(in super::super) fn readers_transaction(&mut self,op:&str,group:&LeaseGroup)->Result<String> {
        if !matches!(op,"acquire"|"release"|"reconcile_release") {return Err(invalid("invalid local reader operation"));}
        let mut pages=self.transaction_pages(std::iter::once(group),std::iter::empty())?;
        let mut present=0;let mut total=0;let mut decoded=Vec::new();
        for (key,proofs) in page_keys(&group.keys,group.pages.len())?.into_iter().zip(&group.pages) {
            for raw in proofs {
                let proof:Proof=serde_json::from_value(raw.clone())?;total+=1;
                if pages[key].rows.get(&proof.row.id).is_some_and(|r|r.readers_contains(&proof.token)) {present+=1;}
                decoded.push(proof);
            }
        }
        if op=="release" && present!=total {return Err(invalid("unknown/already released descriptor lease"));}
        // Reuse the exact preflight decoding; validation and mutations retain
        // their original order inside this same atomic page transaction.
        let mut decoded=decoded.into_iter();
        self.apply_readers_decoded(&mut pages,std::slice::from_ref(group),op=="acquire",
            |_|Ok(decoded.next().expect("preflight reader proof")))?;
        self.install_pages(pages);
        Ok(if op=="reconcile_release" {if present==0 {"already_released"} else {"released_now"}} else {"ok"}.into())
    }
    pub(in super::super) fn session_transaction(&mut self,key:&str,op:&str,old:Option<&str>,new:Option<&str>,effects:SessionEffects<'_>)->Result<String> {
        if !matches!(op,"commit"|"retire"|"close"|"snapshot"|"release"|"cleanup") {return Err(invalid("invalid joint operation"));}
        if effects.dead.is_some() || op=="cleanup" {
            // A single-MM authority cannot outlive its provider. No local
            // session cleanup may manufacture a dead-provider IO fence.
            return Err(invalid("local live provider cannot be cleaned as dead"));
        }
        let mutating=matches!(op,"commit"|"retire"|"close");
        if mutating && new.is_none() {return Err(invalid("missing joint candidate"));}
        if !mutating && !effects.changes.is_empty() {return Err(invalid("read-only session cannot change objects"));}
        let candidate=if mutating {Some(self.session_candidate(key,old,new,effects.changes,false)?)} else {
            if op!="release" && self.read_session(key).header.as_deref()!=old {return Err(invalid("joint manifest CAS changed"));}None
        };
        let mut pages=self.transaction_pages(effects.acquire.iter().chain(effects.release),effects.retain.iter().chain(effects.release_content))?;
        self.apply_content(&mut pages,effects.retain,true)?;
        self.apply_content(&mut pages,effects.release_content,false)?;
        self.apply_readers(&mut pages,effects.acquire,true)?;
        self.apply_readers(&mut pages,effects.release,false)?;
        // All fallible validation finished. Install pages and head together
        // under the caller's single LocalState lock.
        self.install_pages(pages);
        if let Some(candidate)=candidate {self.sessions.insert(key.into(),candidate);}
        Ok("ok".into())
    }
}

#[cfg(test)]
mod tests {
    impl LocalState {
    fn readers_transaction_decode_reference(&mut self,op:&str,group:&LeaseGroup)->Result<String> {
        if !matches!(op,"acquire"|"release"|"reconcile_release") {return Err(invalid("invalid local reader operation"));}
        let mut pages=self.transaction_pages(std::iter::once(group),std::iter::empty())?;
        let mut present=0;let mut total=0;
        for (key,proofs) in page_keys(&group.keys,group.pages.len())?.into_iter().zip(&group.pages) {
            for raw in proofs {
                let proof:Proof=serde_json::from_value(raw.clone())?;total+=1;
                if pages[key].rows.get(&proof.row.id).is_some_and(|r|r.readers_contains(&proof.token)) {present+=1;}
            }
        }
        if op=="release" && present!=total {return Err(invalid("unknown/already released descriptor lease"));}
        self.apply_readers(&mut pages,std::slice::from_ref(group),op=="acquire")?;
        self.install_pages(pages);
        Ok(if op=="reconcile_release" {if present==0 {"already_released"} else {"released_now"}} else {"ok"}.into())
    }
    }

    use super::*;
    #[test]
    fn canonical_integer_matches_formatting_reference() {
        let reference=|s:&str,positive:bool|s.parse::<u64>().ok().filter(|v|v.to_string()==s && (!positive || *v>0));
        let mut values=["","0","00","01","+0","+1","-0","-1"," 1","1 ","1\n","1_0","1.0","١","１２","18446744073709551615","18446744073709551616"].map(str::to_owned).to_vec();
        for number in [1,u32::MAX as u64,u64::MAX/2,u64::MAX] {values.push(number.to_string());}
        let mut random=0x79e37ab42d1329u64;
        for _ in 0..10000 {
            random=random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let s=random.to_string();values.extend([s.clone(),format!("0{s}"),format!("+{s}"),format!("{s}x")]);
        }
        for value in values {for positive in [false,true] {assert_eq!(uint(&value,positive).ok(),reference(&value,positive),"{value:?} positive={positive}");}}
    }
    fn uint_reference(value:&str,positive:bool)->Result<u64> {
        value.parse::<u64>().ok().filter(|v|v.to_string()==value && (!positive || *v>0)).ok_or_else(||invalid("invalid descriptor integer"))
    }
    impl Resource {
    fn validate_row_reference(&self,row:&PublishedReplica)->Result<()> {
        uint_reference(&row.epoch,false)?;uint_reference(&row.generation,true)?;uint_reference(&row.bytes,true)?;
        if uint_reference(&row.slot,false)?>u32::MAX as u64 || row.state!="ready" || row.provider.is_empty() || row.provider.len()>8192
            || row.id.is_empty() || row.id.as_ref()=="__ledger" || row.id.len()>8192 || !row.id.bytes().all(|b|b.is_ascii_alphanumeric() || b==b'-' || b==b'_')
            || !self.layouts.contains(&row.layout) {return Err(invalid("invalid replica descriptor"));}
        Ok(())
    }
    }
    impl LocalState {
    fn withdraw_tree_reference(&mut self,resource:&str,items:&[(String,PublishedReplica)])->Result<()> {
        if items.is_empty() || items.len()>crate::global_param::limits::DEFAULT_INVENTORY_LIMIT {return Err(invalid("withdrawal descriptor bound"));}
        let config=self.resources.get(resource).ok_or_else(||invalid("resource not configured"))?;
        let mut removed=BTreeMap::<&str,BTreeSet<&str>>::new();
        // Borrow the existing ledger during preflight. Retirement only removes
        // rows; copying every reader/token and unaffected backup is unnecessary.
        for (key,row) in items {
            config.validate_row_reference(row)?;
            if !removed.entry(key).or_default().insert(&row.id) {return Err(invalid("duplicate withdrawal descriptor"));}
            let page=self.pages.get(key).ok_or_else(||invalid("stale withdrawal descriptor"))?;
            if page.resource.as_ref()!=resource {return Err(invalid("page resource mismatch"));}
            let current=page.rows.get(&row.id).filter(|r|r.row.matches_published(row)).ok_or_else(||invalid("stale withdrawal descriptor"))?;
            if !current.readers_is_empty() || current.staging.is_some() {return Err(DataFlowError::Busy("replica is in use".into()));}
        }
        for (key,removed) in &removed {
            let page=&self.pages[*key];
            if !page.content_is_empty() {
                let available=page.rows.iter().filter(|(id,row)|!removed.contains(id.as_ref()) && row.staging.is_none())
                    .map(|(_,row)|row.row.layout()).collect::<BTreeSet<_>>();
                if !config.groups.iter().any(|group|group.iter().all(|layout|available.contains(layout.as_str()))) {
                    return Err(DataFlowError::Busy("retained content requires a complete replica".into()));
                }
            }
        }
        // No fallible operations remain. The original transaction lock still
        // excludes readers between the preflight and exact descriptor removal.
        for (key,removed) in removed {
            let page=self.pages.get_mut(key).unwrap();
            for id in removed {page.rows.remove(id);}
            if page.rows.is_empty() && page.content_is_empty() {self.pages.remove(key);}
        }
        Ok(())
    }
    }
    fn reader_snapshot(state:&LocalState)->Vec<(String,Vec<(PublishedReplica,Vec<String>,Option<String>)>,Vec<String>)> {
        state.pages.iter().map(|(key,page)|(key.clone(),page.rows.values().map(|r|
            (r.row.materialize(),r.readers.as_deref().into_iter().flat_map(|s|s.iter().cloned()).collect(),r.staging.as_deref().map(str::to_owned))).collect(),page.content.as_deref().into_iter().flat_map(|s|s.iter().cloned()).collect())).collect()
    }
    fn reader_group(metadata:&RedisMetadata,count:usize)->LeaseGroup {
        let mut keys=metadata.page_keys(&page(0)).unwrap()[..2].to_vec();
        for index in 0..count {keys.extend(metadata.page_keys(&page(index as u64)).unwrap().into_iter().skip(2));}
        LeaseGroup {keys,pages:(0..count).map(|index|vec![json!({"row":row(index as u32),"token":"0123456789abcdef0123456789abcdef"})]).collect()}
    }
    #[test]
    fn reader_single_decode_preserves_failures_and_atomic_pages() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;let local=metadata.local_state().unwrap();let mut state=local.lock();
        let group=reader_group(&metadata,2);
        for mode in 0..2 {
            let run=|state:&mut LocalState,op:&str,g:&LeaseGroup|if mode==0 {state.readers_transaction_decode_reference(op,g)}else{state.readers_transaction(op,g)};
            for kind in 0..4 {
                let mut invalid=group.clone();
                match kind {
                    0=>invalid.pages[1][0]["unexpected"]=json!(true),
                    1=>invalid.pages[1][0]["token"]=json!("invalid"),
                    2=>invalid.pages[1][0]["row"]["generation"]=json!("2"),
                    _=>{let duplicate=invalid.pages[1][0].clone();invalid.pages[1].push(duplicate);}}
                let before=reader_snapshot(&state);
                let reference=state.readers_transaction_decode_reference("acquire",&invalid).unwrap_err().to_string();
                assert_eq!(run(&mut state,"acquire",&invalid).unwrap_err().to_string(),reference);
                assert_eq!(before,reader_snapshot(&state));
            }
            run(&mut state,"acquire",&group).unwrap();
            let held=reader_snapshot(&state);
            assert!(run(&mut state,"acquire",&group).is_err());assert_eq!(held,reader_snapshot(&state));
            let mut partial=group.clone();partial.pages[1][0]["token"]=json!("11111111111111111111111111111111");
            for op in ["release","reconcile_release"] {
                assert!(run(&mut state,op,&partial).is_err());assert_eq!(held,reader_snapshot(&state));
            }
            assert_eq!(run(&mut state,"reconcile_release",&group).unwrap(),"released_now");
            assert_eq!(run(&mut state,"reconcile_release",&group).unwrap(),"already_released");
        }
    });}
    #[test]
    #[ignore="same original local transaction lock A/B; reports lock-held wall CPU proxy, not lock wait"]
    fn reader_single_decode_local_cost() {omni_native_runtime::task::block_on(async {
        use std::hint::black_box;
        fn cpu_ns()->u128 {
            let mut time=libc::timespec {tv_sec:0,tv_nsec:0};
            assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut time)},0);
            time.tv_sec as u128*1_000_000_000+time.tv_nsec as u128
        }
        for count in [1,32,256] {for tokens in [0,64] {
            let metadata=fixture().await;
            if count>2 {metadata.publish_ready_batch(&(2..count).map(|i|(page(i as u64),row(i as u32))).collect::<Vec<_>>()).await.unwrap();}
            let group=reader_group(&metadata,count);let local=metadata.local_state().unwrap();let mut state=local.lock();
            for page in state.pages.values_mut() {for row in page.rows.values_mut() {
                if tokens>0 {row.readers.get_or_insert_with(Default::default).extend((0..tokens).map(|i|format!("{i:032x}")));}
            }}
            let before=reader_snapshot(&state);
            for round in 0..6 {for candidate in if round%2==0 {[false,true]}else{[true,false]} {
                let started=std::time::Instant::now();let cpu=cpu_ns();
                for _ in 0..100 {
                    for op in ["acquire","release"] {
                        let group=black_box(&group);
                        black_box(if candidate {state.readers_transaction(op,group)}else{state.readers_transaction_decode_reference(op,group)}).unwrap();
                    }
                }
                println!("reader_decode count={count} tokens={tokens} round={round} candidate={candidate} held_ns_per_pair={} cpu_ns_per_pair={}",started.elapsed().as_nanos()/100,(cpu_ns()-cpu)/100);
                assert_eq!(before,reader_snapshot(&state));
            }}
        }}
    });}
    fn page(id:u64)->PageIdentity {PageIdentity {parameter:"tensor".into(),revision:"v1".into(),schema:"s".into(),component:"whole".into(),page_id:id}}
    fn row(slot:u32)->PublishedReplica {PublishedReplica {id:"aa".into(),provider:"mm".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:slot.to_string(),bytes:"8".into(),state:"ready".into()}}
    async fn fixture()->RedisMetadata {
        let metadata=RedisMetadata::new_local("native-transactions").unwrap();
        metadata.enable_strict_for_testing();
        metadata.heartbeat_mm("mm",1,1000).await.unwrap();
        metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]]).await.unwrap();
        metadata.publish_ready_batch(&[(page(0),row(0)),(page(1),row(1))]).await.unwrap();
        metadata
    }
    #[test]
    fn flat_withdrawal_matches_tree_for_duplicates_and_invalid_late_rows() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;let keys=metadata.page_keys(&page(0)).unwrap();
        let local=metadata.local_state().unwrap();let mut state=local.lock();
        let items=vec![(keys[2].clone(),row(0)),(metadata.page_keys(&page(1)).unwrap()[2].clone(),row(1))];
        for mode in 0..2 {
            for invalid in [0,1,2] {
                let mut attempt=items.clone();
                if invalid==0 {attempt.push(attempt[0].clone());}
                else if invalid==1 {attempt[1].1.bytes="08".into();}
                else {attempt[1].1.generation="2".into();}
                let result=if mode==0 {state.withdraw_tree_reference(&keys[0],&attempt)} else {state.withdraw(&keys[0],&attempt)};
                assert!(result.is_err());
                for (key,row) in &items {assert_eq!(state.ready(key),vec![row.clone()]);}
            }
        }
        state.withdraw(&keys[0],&items).unwrap();assert!(state.pages.is_empty());
    });}
    #[test]
    #[ignore="isolated real local-ledger transaction; no transport or disk IO"]
    fn flat_withdrawal_local_cost() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;let keys=metadata.page_keys(&page(0)).unwrap();
        let local=metadata.local_state().unwrap();let mut state=local.lock();
        let items=(0..243).map(|slot|(metadata.page_keys(&page(slot)).unwrap()[2].clone(),row(slot as u32))).collect::<Vec<_>>();
        let mut samples=[Vec::new(),Vec::new()];
        for round in 0..12 {for mode in [round%2,1-round%2] {
            let mut total=0.;
            for _ in 0..64 {
                state.publish(&keys[0],&items,None).unwrap();
                let start=std::time::Instant::now();
                if mode==0 {state.withdraw_tree_reference(&keys[0],&items).unwrap();}else {state.withdraw(&keys[0],&items).unwrap();}
                total+=start.elapsed().as_secs_f64()*1000.;assert!(state.pages.is_empty());
            }
            samples[mode].push(total/64.);
        }}
        eprintln!("flat_withdrawal descriptors=243 pairs=12 old_tree_ms={:?} flat_ms={:?}",samples[0],samples[1]);
    });}
    #[test]
    fn publication_preflight_preserves_readers_and_rejects_late_capacity_failure() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;
        let keys=metadata.page_keys(&page(0)).unwrap();
        let lease=metadata.acquire(&page(0),&row(0)).await.unwrap();
        // Replay must leave the existing reader in the original record.
        metadata.publish_ready_batch(&[(page(0),row(0)),(page(2),row(2))]).await.unwrap();
        assert!(metadata.withdraw_batch(&[(page(0),vec![row(0)])]).await.is_err());
        let local=metadata.local_state().unwrap();
        let mut state=local.lock();
        let mut replicas=Vec::new();
        for index in 1..255 {let mut replica=row(index);replica.id=format!("r{index}").into();replicas.push((keys[2].clone(),replica));}
        state.publish(&keys[0],&replicas,None).unwrap();
        let mut first=row(255);first.id="new1".into();
        let mut second=row(256);second.id="new2".into();
        assert!(state.publish(&keys[0],&[(keys[2].clone(),first),(keys[2].clone(),second)],None).is_err());
        assert_eq!(state.pages[&keys[2]].rows.len(),255);
        assert!(!state.pages[&keys[2]].rows.contains_key("new1"));
        drop(state);metadata.release(&lease).await.unwrap();
    });}

    #[test]
    fn promotion_checks_all_original_owners_before_exposing_any_page() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;let nonce="0123456789abcdef0123456789abcdef";
        let other="1123456789abcdef0123456789abcdef";
        let keys=metadata.page_keys(&page(3)).unwrap();let replica=row(3);
        let group=|owner:&str|LeaseGroup {keys:keys.clone(),pages:vec![vec![json!({"row":replica,"token":nonce,"staging":owner})]]};
        let local=metadata.local_state().unwrap();let mut state=local.lock();
        state.publish(&keys[0],&[(keys[2].clone(),replica.clone())],Some(nonce)).unwrap();
        // Previously a copied page was modified while validating groups: the
        // first group cleared staging and hid the second group's wrong owner.
        assert!(state.promote(&[group(nonce),group(other)]).is_err());
        assert!(state.ready(&keys[2]).is_empty());
        assert!(state.promote(&[group(nonce),LeaseGroup {keys:vec![],pages:vec![]}]).is_err());
        assert!(state.ready(&keys[2]).is_empty());
        state.promote(&[group(nonce),group(nonce)]).unwrap();
        assert_eq!(state.ready(&keys[2]),vec![replica.clone()]);
        state.promote(&[group(nonce)]).unwrap();
    });}

    #[test]
    fn native_leases_block_withdrawal_and_reconcile_without_redis() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;
        let found=metadata.query_ready_batch(&[page(0),page(1)]).await.unwrap();
        assert_eq!(found,vec![vec![row(0)],vec![row(1)]]);
        let lease=metadata.acquire_batch(&[(page(0),row(0)),(page(1),row(1))]).await.unwrap();
        assert!(matches!(metadata.withdraw_batch(&[(page(0),vec![row(0)])]).await,Err(DataFlowError::Busy(_))));
        metadata.release(&lease).await.unwrap();
        assert_eq!(metadata.reconcile_release(&lease).await.unwrap(),ReleaseReconciliation::AlreadyReleased);
        let late=metadata.acquire(&page(1),&row(1)).await.unwrap();
        assert!(metadata.withdraw_batch(&[(page(0),vec![row(0)]),(page(1),vec![row(1)])]).await.is_err());
        assert_eq!(metadata.query_ready_batch(&[page(0)]).await.unwrap(),vec![vec![row(0)]],"late failure leaves earlier rows untouched");
        metadata.release(&late).await.unwrap();
        metadata.withdraw_batch(&[(page(0),vec![row(0)]),(page(1),vec![row(1)])]).await.unwrap();
        assert!(metadata.query_ready_batch(&[page(0),page(1)]).await.unwrap().iter().all(Vec::is_empty));
        assert!(metadata.local_state().unwrap().lock().pages.is_empty(),"empty records do not grow with content churn");
        assert_eq!(metadata.reconcile_release(&lease).await.unwrap(),ReleaseReconciliation::AlreadyReleased);
        // There is no Redis connector to fall back to; forgotten network paths
        // fail explicitly instead of silently constructing a socket.
        assert!(metadata.run_commands(vec![redis::cmd("PING")]).await.is_err());
        assert_eq!(metadata.cleanup_dead_batch(&[page(0)],1).await.unwrap().removed,0);
        assert_eq!(metadata.sweep_namespace_step(0,1).await.unwrap().pages,0);
        assert_eq!(metadata.sweep_registry_step(0,1).await.unwrap().retired,0);
        assert!(metadata.sweep_namespace_step(0,0).await.is_err());
    });}
    #[test]
    fn staged_content_is_hidden_and_revocation_fences_late_publication() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;let nonce="0123456789abcdef0123456789abcdef";
        let page=page(3);let row=row(3);let keys=metadata.page_keys(&page).unwrap();
        let local=metadata.local_state().unwrap();
        local.lock().publish(&keys[0],&[(keys[2].clone(),row.clone())],Some(nonce)).unwrap();
        assert!(metadata.query_ready_batch(std::slice::from_ref(&page)).await.unwrap()[0].is_empty());
        assert!(metadata.acquire(&page,&row).await.is_err());
        let proof=LeaseGroup {keys:keys.clone(),pages:vec![vec![json!({"row":row,"token":nonce,"staging":nonce})]]};
        metadata.publish_ready_pages(&[proof]).await.unwrap();
        assert_eq!(metadata.query_ready_batch(std::slice::from_ref(&page)).await.unwrap()[0],vec![row.clone()]);
        assert_eq!(local.lock().revoke(&keys[0],&[(keys[2].clone(),row.clone())],Some(nonce)).unwrap(),vec![false]);
        let lease=metadata.acquire(&page,&row).await.unwrap();
        assert!(local.lock().revoke(&keys[0],&[(keys[2].clone(),row.clone())],None).is_err());
        metadata.release(&lease).await.unwrap();
        assert_eq!(local.lock().revoke(&keys[0],&[(keys[2].clone(),row.clone())],None).unwrap(),vec![true]);
        assert!(metadata.publish_ready(&page,&row).await.is_err());
        let mut next=row.clone();next.generation="2".into();metadata.publish_ready(&page,&next).await.unwrap();
        assert!(local.lock().revoke(&keys[0],&[(keys[2].clone(),row)],None).is_err());
        assert_eq!(metadata.query_ready_batch(&[page]).await.unwrap()[0],vec![next]);
    });}
    #[test]
    fn session_head_and_page_ownership_commit_together() {omni_native_runtime::task::block_on(async {
        let metadata=fixture().await;
        metadata.session_command("session","commit",None,Some("v1"),SessionEffects::default()).await.unwrap();
        let nonce="0123456789abcdef0123456789abcdef";
        let proof=|p:PageIdentity,r:PublishedReplica|LeaseGroup {keys:metadata.page_keys(&p).unwrap(),pages:vec![vec![json!({"row":r,"token":nonce})]]};
        let mut bad=row(1);bad.generation="2".into();
        let invalid=vec![proof(page(0),row(0)),proof(page(1),bad)];
        assert!(metadata.session_command("session","commit",Some("v1"),Some("v2"),SessionEffects {acquire:&invalid,..Default::default()}).await.is_err());
        assert_eq!(metadata.read_session_document("session").await.unwrap().as_deref(),Some("v1"));
        metadata.withdraw_batch(&[(page(0),vec![row(0)])]).await.unwrap();
        metadata.publish_ready(&page(0),&row(0)).await.unwrap();
        let lease=metadata.acquire(&page(0),&row(0)).await.unwrap();metadata.release(&lease).await.unwrap();
        let content=metadata.content_groups(&[page(0)],nonce).unwrap();
        metadata.session_command("session","commit",Some("v1"),Some("v2"),SessionEffects {retain:&content,..Default::default()}).await.unwrap();
        assert!(matches!(metadata.withdraw_batch(&[(page(0),vec![row(0)])]).await,Err(DataFlowError::Busy(_))));
        // A different physical replica can satisfy content ownership; no slot
        // is permanently pinned by a durable content token.
        let mut backup=row(0);backup.id="bb".into();backup.slot="2".into();
        metadata.publish_ready(&page(0),&backup).await.unwrap();
        metadata.withdraw_batch(&[(page(0),vec![row(0)])]).await.unwrap();
        metadata.set_matching(MatchingConfig::default()).unwrap();
        assert_eq!(metadata.resolve_ready_sources(None,&[page(0)],vec![vec![row(0)]]).await.unwrap(),vec![vec![backup.clone()]],
            "local authoritative tier move must replace stale session source hints");
        metadata.session_command("session","close",Some("v2"),Some("closed"),SessionEffects {release_content:&content,..Default::default()}).await.unwrap();
        metadata.withdraw_batch(&[(page(0),vec![backup])]).await.unwrap();
        assert_eq!(metadata.read_session_state("session").await.unwrap().revision,3);
    });}

    #[test]
    fn aligned_group_local_publication_folds_components_and_promotes_on_strict_lease() {omni_native_runtime::task::block_on(async {
        use crate::transport::Transport;
        let metadata = RedisMetadata::new_local("aligned-local-compact").unwrap();
        let comps: Vec<String> = (0..16).map(|i| format!("layer_{i}")).collect();
        let sample = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: comps[0].clone().into(),
            page_id: 42,
        };
        metadata.configure(&sample, vec!["tp1".into()], vec![vec!["tp1".into()]]).await.unwrap();
        metadata.heartbeat(&sample, "local", 1, 60_000).await.unwrap();
        let transport = crate::global_param::local_transport::LocalTransport::default();
        let locs: Vec<crate::memory::Location> = comps
            .iter()
            .map(|c| crate::memory::Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: format!("pool_{c}"),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            })
            .collect();
        for loc in &locs {
            transport.register_location(loc.clone(), 4, 64).unwrap();
        }
        let group_locs: Vec<_> = locs.iter().map(|l| (l.clone(), 64usize, 1usize)).collect();
        let allocs: Vec<_> = transport
            .allocate_aligned_group(&group_locs)
            .unwrap()
            .into_iter()
            .map(|mut v| v.remove(0))
            .collect();
        metadata.register_aligned_pool_group(&locs);
        let pages: Vec<PageIdentity> = comps
            .iter()
            .map(|c| PageIdentity { component: c.clone().into(), ..sample.clone() })
            .collect();
        let keys: Vec<ReplicaKey> = locs
            .iter()
            .map(|loc| ReplicaKey { layout: "tp1".into(), location: loc.clone() })
            .collect();
        let pub_rows: Vec<_> = pages
            .iter()
            .cloned()
            .zip(keys.iter().cloned())
            .zip(allocs.iter().cloned())
            .map(|((p, k), a)| (p, k, a))
            .collect();
        let outcomes = <RedisMetadata as ReplicaMetadata>::publish_views(
            &metadata,
            &[crate::global_param::metadata::PublicationView { pages: pub_rows.iter().collect() }],
        )
        .await
        .unwrap();
        assert!(outcomes[0].is_ok());
        {
            let state = metadata.local_state().unwrap().lock();
            assert!(state.pages.is_empty(), "aligned local group must not allocate per-component String pages");
            let total_group_pages: usize = state.group_pages.values().map(|m| m.len()).sum();
            assert_eq!(total_group_pages, 1, "all 16 components must fold into 1 compact group entry");
        }
        let queried = metadata.query_ready_batch(&pages).await.unwrap();
        assert_eq!(queried.len(), 16);
        for (rows, (k, a)) in queried.iter().zip(keys.iter().zip(&allocs)) {
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0], PublishedReplica::from_allocation(k, a).unwrap());
        }
        let withdraw_rows: Vec<_> = pages
            .iter()
            .cloned()
            .zip(keys.iter().cloned())
            .zip(allocs.iter().cloned())
            .map(|((p, k), a)| (p, k, a))
            .collect();
        <RedisMetadata as ReplicaMetadata>::withdraw_batch(&metadata, &withdraw_rows)
            .await
            .unwrap();
        {
            let state = metadata.local_state().unwrap().lock();
            assert!(state.pages.is_empty() && state.group_pages.is_empty(),
                "relaxed mode must withdraw directly from group_pages without materializing per-component pages");
        }
        metadata.enable_strict_for_testing();
        let outcomes = <RedisMetadata as ReplicaMetadata>::publish_views(
            &metadata,
            &[crate::global_param::metadata::PublicationView { pages: pub_rows.iter().collect() }],
        )
        .await
        .unwrap();
        assert!(outcomes[0].is_ok());
        let lease = metadata.acquire(&pages[0], &queried[0][0]).await.unwrap();
        assert!(matches!(
            <RedisMetadata as ReplicaMetadata>::withdraw_batch(&metadata, &withdraw_rows).await,
            Err(DataFlowError::Busy(_))
        ));
        metadata.release(&lease).await.unwrap();
        <RedisMetadata as ReplicaMetadata>::withdraw_batch(&metadata, &withdraw_rows)
            .await
            .unwrap();
        assert!(metadata.query_ready_batch(&pages).await.unwrap().iter().all(Vec::is_empty));
        let state = metadata.local_state().unwrap().lock();
        assert!(state.pages.is_empty() && state.group_pages.is_empty());
    });}

    #[test]
    fn multi_group_local_publication_folds_distinct_groups_and_falls_back_atomically() {omni_native_runtime::task::block_on(async {
        use crate::transport::Transport;
        let metadata = RedisMetadata::new_local("aligned-local-multi-group").unwrap();
        let sample = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "rank0_layer0".into(),
            page_id: 77,
        };
        metadata.configure(&sample, vec!["tp2".into()], vec![vec!["tp2".into()]]).await.unwrap();
        metadata.heartbeat(&sample, "local", 1, 60_000).await.unwrap();
        let transport = crate::global_param::local_transport::LocalTransport::default();
        let rank0_comps: Vec<String> = (0..4).map(|idx| format!("rank0_layer{idx}")).collect();
        let rank1_comps: Vec<String> = (0..4).map(|idx| format!("rank1_layer{idx}")).collect();
        let make_locs = |names: &[String]| -> Vec<crate::memory::Location> {
            names.iter().map(|name| crate::memory::Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: format!("pool_{name}"),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            }).collect()
        };
        let rank0_locs = make_locs(&rank0_comps);
        let rank1_locs = make_locs(&rank1_comps);
        for loc in rank0_locs.iter().chain(rank1_locs.iter()) {
            transport.register_location(loc.clone(), 4, 64).unwrap();
        }
        let alloc_group = |locs: &[crate::memory::Location]| -> Vec<crate::memory::Allocation> {
            let specs: Vec<_> = locs.iter().map(|loc| (loc.clone(), 64usize, 1usize)).collect();
            transport.allocate_aligned_group(&specs).unwrap().into_iter().map(|mut slots| slots.remove(0)).collect()
        };
        let rank0_allocs = alloc_group(&rank0_locs);
        let rank1_allocs = alloc_group(&rank1_locs);
        metadata.register_aligned_pool_group(&rank0_locs);
        metadata.register_aligned_pool_group(&rank1_locs);
        let mut rows = Vec::new();
        for ((comp, loc), alloc) in rank0_comps.iter().zip(&rank0_locs).zip(&rank0_allocs)
            .chain(rank1_comps.iter().zip(&rank1_locs).zip(&rank1_allocs))
        {
            rows.push((
                PageIdentity { component: comp.clone().into(), ..sample.clone() },
                ReplicaKey { layout: "tp2".into(), location: loc.clone() },
                alloc.clone(),
            ));
        }
        let outcomes = <RedisMetadata as ReplicaMetadata>::publish_views(
            &metadata,
            &[crate::global_param::metadata::PublicationView { pages: rows.iter().collect() }],
        ).await.unwrap();
        assert!(outcomes[0].is_ok());
        {
            let state = metadata.local_state().unwrap().lock();
            assert!(state.pages.is_empty());
            assert_eq!(state.group_pages.values().map(|by_page| by_page.len()).sum::<usize>(), 1);
        }
        <RedisMetadata as ReplicaMetadata>::withdraw_batch(&metadata, &rows).await.unwrap();
        let conflict_page = PageIdentity { component: rank1_comps[0].clone().into(), page_id: 88, ..sample.clone() };
        let single_row = vec![(conflict_page.clone(), ReplicaKey { layout: "tp2".into(), location: rank1_locs[0].clone() }, rank1_allocs[0].clone())];
        let single_out = <RedisMetadata as ReplicaMetadata>::publish_views(
            &metadata,
            &[crate::global_param::metadata::PublicationView { pages: single_row.iter().collect() }],
        ).await.unwrap();
        assert!(single_out[0].is_ok());
        let mixed_rows: Vec<_> = rows.iter().map(|(page, key, alloc)| {
            (PageIdentity { page_id: 88, ..page.clone() }, key.clone(), alloc.clone())
        }).collect();
        let mixed_out = <RedisMetadata as ReplicaMetadata>::publish_views(
            &metadata,
            &[crate::global_param::metadata::PublicationView { pages: mixed_rows.iter().collect() }],
        ).await.unwrap();
        assert!(mixed_out[0].is_ok());
        {
            let state = metadata.local_state().unwrap().lock();
            assert!(state.group_pages.is_empty());
            assert_eq!(state.pages.len(), 8);
        }
        <RedisMetadata as ReplicaMetadata>::withdraw_batch(&metadata, &mixed_rows).await.unwrap();
        let state = metadata.local_state().unwrap().lock();
        assert!(state.pages.is_empty() && state.group_pages.is_empty());
    });}
}
