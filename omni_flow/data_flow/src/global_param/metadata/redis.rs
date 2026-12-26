use super::{Publication,PublicationView,ReplicaMetadata};
use omni_native_runtime::io;
use crate::{global_param::replicas::{Allocation, PageIdentity, ReplicaKey}, types::{DataFlowError, Result}};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::{HashSet,HashMap}, sync::Arc, time::{Duration, Instant}};
pub(super) use crate::global_param::limits::{
    MAX_METADATA_ATOMIC_COMMAND_BYTES as MAX_ATOMIC_COMMAND_BYTES,
    MAX_METADATA_PIPELINE_BYTES as MAX_PIPELINE_BYTES};

#[path="descriptor_codec.rs"]
mod descriptor_codec;

#[path="redis_pool.rs"]
mod pool;
#[path="local_backend.rs"]
mod local_backend;
pub use local_backend::MetadataMode;
#[path="local_registry.rs"]
mod local_registry;
use pool::{ConnectionPool,strict_script};


#[path = "leases.rs"]
mod leases;
pub use leases::{RedisReadLease, ReleaseReconciliation,LeaseOrigin};
#[path = "cleanup.rs"]
mod cleanup;
pub use cleanup::CleanupResult;
#[path = "discovery.rs"]
mod discovery;
#[path = "typed_layouts.rs"]
mod typed_layouts;
#[path = "matching.rs"]
mod matching;
pub use crate::global_param::policy::{MatchingConfig,MatchPolicy};
#[path = "query.rs"]
mod query;
#[path = "prefix_affinity.rs"]
pub mod prefix_affinity;
pub use prefix_affinity::{
    aggregate_prefix_affinity, PrefixAffinityQuery, PrefixAffinityResult, RoleAffinityHit,
    DEFAULT_CACHE_AFFINITY_TIMEOUT_MS, DEFAULT_CACHE_AFFINITY_TOP_K,
};
#[path = "hosts.rs"]
mod hosts;
#[path = "registry.rs"]
mod registry;
pub use registry::{ManagementPhase,ManagementStatus};
pub use registry::{SessionSubscriber,RegistrySweep};
#[path = "session_publication.rs"]
mod session_publication;
#[path = "../checkpoint/metadata.rs"]
mod sequence_checkpoint;
pub use discovery::SweepProgress;

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedReplica {
    // Full immutable identity, shared by rows without sharing slot/lease state.
    pub id: Arc<str>, pub provider: String, pub epoch: String, pub layout: String,
    pub generation: String, pub slot: String, pub bytes: String, pub state: String}
impl PublishedReplica {
    /// Conservative retained-byte charge. Count a shared ID for every row so
    /// sharing can never understate admission; include its Arc allocation.
    pub(crate) fn retained_bytes(&self)->usize {
        std::mem::size_of::<Self>()+self.id.len()+3*std::mem::size_of::<usize>()
            +self.provider.capacity()+self.epoch.capacity()+self.layout.capacity()
            +self.generation.capacity()+self.slot.capacity()+self.bytes.capacity()+self.state.capacity()
    }
    /// Persist only the fields not already owned by the Redis hash field.
    /// When `self.id` is a canonical base64url(JSON(ReplicaKey)) carrying
    /// matching `(provider, epoch, layout)`, emit compact `["gen","bytes","slot"]`
    /// (or 4-element `["gen","bytes","state","slot"]` for non-ready states)
    /// instead of duplicating provider/epoch/layout/ready on every page hash.
    /// Synthetic test IDs that do not encode a matching ReplicaKey fall back
    /// cleanly to the 7-element array.
    pub fn encode_stored(&self)->Result<String> {
        if self.replica_key().is_ok() {
            if self.state == "ready" {
                return Ok(serde_json::to_string(&(&self.generation,&self.bytes,&self.slot))?);
            }
            return Ok(serde_json::to_string(&(&self.generation,&self.bytes,&self.state,&self.slot))?);
        }
        Ok(serde_json::to_string(&(&self.provider,&self.epoch,&self.layout,&self.generation,&self.bytes,&self.state,&self.slot))?)
    }
    /// Decode storage only; acquiring this descriptor still requires the
    /// original resource/lease validation. No numeric conversion loses u64 bits.
    pub fn decode_stored(id:impl AsRef<str>,raw:&str)->Result<Self> {
        let id:Arc<str>=id.as_ref().into();
        Self::decode_stored_with_id(id,raw)
    }
    fn decode_stored_with_id(id:Arc<str>,raw:&str)->Result<Self> {
        let fields: Vec<String> = serde_json::from_str(raw)?;
        let (provider, epoch, layout, generation, bytes, state, slot) = match fields.len() {
            7 => {
                let mut it = fields.into_iter();
                (
                    it.next().unwrap(),
                    it.next().unwrap(),
                    it.next().unwrap(),
                    it.next().unwrap(),
                    it.next().unwrap(),
                    it.next().unwrap(),
                    it.next().unwrap(),
                )
            }
            3 | 4 => {
                let raw_key = decode_key_fragment(&id)
                    .ok_or_else(|| DataFlowError::Metadata("invalid compact stored descriptor identity".into()))?;
                let key: ReplicaKey = serde_json::from_slice(&raw_key)?;
                key.validate()?;
                let mut it = fields.into_iter();
                let generation = it.next().unwrap();
                let bytes = it.next().unwrap();
                let (state, slot) = if let Some(third) = it.next() {
                    if let Some(fourth) = it.next() {
                        (third, fourth)
                    } else {
                        ("ready".to_string(), third)
                    }
                } else {
                    return Err(DataFlowError::Metadata("invalid compact stored descriptor geometry".into()));
                };
                (key.location.endpoint, key.location.epoch.to_string(), key.layout, generation, bytes, state, slot)
            }
            _ => return Err(DataFlowError::Metadata("invalid stored descriptor shape".into()))};
        let decimal=|value:&str,maximum:u64,positive:bool| {
            !value.is_empty() && value.as_bytes()[0].is_ascii_digit()
                && (value.len()==1 || value.as_bytes()[0]!=b'0')
                && value.parse::<u64>().is_ok_and(|n|n<=maximum && (!positive || n!=0))
        };
        if id.is_empty() || provider.is_empty() || layout.is_empty() || state.is_empty()
            || !decimal(&epoch,u64::MAX,false) || !decimal(&generation,u64::MAX,true)
            || !decimal(&bytes,u64::MAX,true) || !decimal(&slot,u32::MAX as u64,false) {
            return Err(DataFlowError::Metadata("invalid stored descriptor geometry".into()));
        }
        Ok(Self {id,provider,epoch,layout,generation,bytes,state,slot})
    }
    pub(super) fn decode_stored_pairs(rows:Vec<String>)->Result<Vec<Self>> {
        if rows.len()%2!=0 {return Err(DataFlowError::Metadata("stored descriptor pair coverage".into()));}
        let mut output=Vec::with_capacity(rows.len()/2);let mut rows=rows.into_iter();
        while let Some(id)=rows.next() {output.push(Self::decode_stored(id,&rows.next().expect("checked pair coverage"))?);}
        Ok(output)
    }
    pub(super) fn decode_stored_pairs_with_catalog(
        rows: Vec<String>,
        short_to_full: Option<&HashMap<String, Arc<str>, ahash::RandomState>>,
        id_cache: &mut HashMap<String, Arc<str>, ahash::RandomState>,
        row_cache: &mut HashMap<(Arc<str>, String), Self, ahash::RandomState>,
    ) -> Result<Vec<Self>> {
        if rows.len() % 2 != 0 {
            return Err(DataFlowError::Metadata("stored descriptor pair coverage".into()));
        }
        let mut output = Vec::with_capacity(rows.len() / 2);
        let mut rows = rows.into_iter();
        while let Some(id_str) = rows.next() {
            let raw = rows.next().expect("checked pair coverage");
            let id = if let Some(full) = short_to_full.and_then(|map| map.get(&id_str)) {
                full.clone()
            } else if is_short_replica_id(&id_str) {
                return Err(DataFlowError::Metadata(format!("unresolved interned replica id: {id_str}")));
            } else if let Some(cached) = id_cache.get(&id_str) {
                cached.clone()
            } else {
                let arc: Arc<str> = id_str.as_str().into();
                if id_cache.len() < 256 {
                    id_cache.insert(id_str, arc.clone());
                }
                arc
            };
            let key = (id.clone(), raw);
            if let Some(cached) = row_cache.get(&key) {
                output.push(cached.clone());
            } else {
                let decoded = Self::decode_stored_with_id(id, &key.1)?;
                if row_cache.len() < 512 {
                    row_cache.insert(key, decoded.clone());
                }
                output.push(decoded);
            }
        }
        Ok(output)
    }
}
/// Immutable content identity and an observed physical replica. This is not a
/// resource hold: callers must acquire the selected row through shared leases.
#[derive(Clone,Debug,Eq,PartialEq,Hash,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointDescriptor {pub page:PageIdentity,pub row:PublishedReplica}
impl JointDescriptor {
    /// Resolve only rows discovered for this exact page. A tier move may change
    /// provider/slot, but never the content's layout or byte extent. Discovery
    /// is advisory; the caller's atomic lease acquisition remains authoritative.
    pub(crate) fn ready_replica<'a>(&self, rows: &'a [PublishedReplica]) -> Option<&'a PublishedReplica> {
        rows.iter().find(|row| **row == self.row && row.state == "ready")
            .or_else(|| rows.iter().find(|row| row.state == "ready"
                && row.layout == self.row.layout && row.bytes == self.row.bytes))
    }
}

#[cfg(test)]
#[derive(Serialize)]
struct WithdrawalRows<'a> { pages: Vec<&'a Vec<PublishedReplica>> }
#[derive(Serialize)]
struct PublicationRows<'a,R=PublishedReplica> { rows: Vec<&'a R> }
#[cfg(test)]
#[derive(Serialize)]
struct StagedPublicationRows<'a> {
    rows: Vec<&'a PublishedReplica>, staging: &'a str}
// Compact wire payloads sharing an explicit `headers` table of
// `[id, provider, epoch, layout, state]` tuples validated once per EVAL by
// `strict.lua`. Every row still carries full `(generation, slot, bytes)`.
pub(super) struct CompactWireHeader<'a> {
    pub(super) id: &'a str,
    pub(super) provider: &'a str,
    pub(super) epoch: &'a str,
    pub(super) layout: &'a str,
    pub(super) state: &'a str}
impl Serialize for CompactWireHeader<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(5))?;
        seq.serialize_element(self.id)?;
        seq.serialize_element(self.provider)?;
        seq.serialize_element(self.epoch)?;
        seq.serialize_element(self.layout)?;
        seq.serialize_element(self.state)?;
        seq.end()
    }
}
pub(super) struct CompactWireRow<'a> {
    pub(super) header: usize,
    pub(super) generation: &'a str,
    pub(super) slot: &'a str,
    pub(super) bytes: &'a str}
impl Serialize for CompactWireRow<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(4))?;
        seq.serialize_element(&self.header)?;
        seq.serialize_element(self.generation)?;
        seq.serialize_element(self.slot)?;
        seq.serialize_element(self.bytes)?;
        seq.end()
    }
}
struct CompactNativeHeader<'a> {
    id: &'a str,
    provider: &'a str,
    epoch: Decimal,
    layout: &'a str}
impl Serialize for CompactNativeHeader<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(5))?;
        seq.serialize_element(self.id)?;
        seq.serialize_element(self.provider)?;
        seq.serialize_element(&self.epoch)?;
        seq.serialize_element(self.layout)?;
        seq.serialize_element("ready")?;
        seq.end()
    }
}
struct CompactNativeRow {
    header: usize,
    generation: Decimal,
    slot: Decimal,
    bytes: Decimal}
impl Serialize for CompactNativeRow {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(4))?;
        seq.serialize_element(&self.header)?;
        seq.serialize_element(&self.generation)?;
        seq.serialize_element(&self.slot)?;
        seq.serialize_element(&self.bytes)?;
        seq.end()
    }
}
#[derive(Serialize)]
struct CompactPublicationPayload<H: Serialize, R: Serialize> {
    headers: Vec<H>,
    rows: Vec<R>}
#[derive(Serialize)]
struct CompactStagedPublicationPayload<'a, H: Serialize, R: Serialize> {
    headers: Vec<H>,
    rows: Vec<R>,
    staging: &'a str}
#[derive(Serialize)]
struct CompactWithdrawalPayload<H: Serialize, R: Serialize> {
    headers: Vec<H>,
    pages: Vec<Vec<R>>}
pub(super) struct CompactWireHeaderTable<'a> {
    pub(super) headers: Vec<CompactWireHeader<'a>>,
    index: HashMap<(&'a str, &'a str, &'a str, &'a str, &'a str), usize, ahash::RandomState>}
impl<'a> CompactWireHeaderTable<'a> {
    pub(super) fn new() -> Self {
        Self {
            headers: Vec::with_capacity(4),
            index: HashMap::with_capacity_and_hasher(4, ahash::RandomState::new())}
    }
    pub(super) fn intern(&mut self, row: &'a PublishedReplica) -> usize {
        let key = (row.id.as_ref(), row.provider.as_str(), row.epoch.as_str(), row.layout.as_str(), row.state.as_str());
        if let Some(&idx) = self.index.get(&key) {
            return idx;
        }
        let idx = self.headers.len() + 1;
        self.headers.push(CompactWireHeader {
            id: key.0,
            provider: key.1,
            epoch: key.2,
            layout: key.3,
            state: key.4});
        self.index.insert(key, idx);
        idx
    }
    pub(super) fn encode_row(&mut self, row: &'a PublishedReplica) -> CompactWireRow<'a> {
        CompactWireRow {
            header: self.intern(row),
            generation: &row.generation,
            slot: &row.slot,
            bytes: &row.bytes}
    }
}

pub(super) struct PageSuffixEncoder {
    scratch: Vec<u8>,
    last_component: Option<(Arc<str>, Vec<u8>)>}
impl PageSuffixEncoder {
    pub(super) fn new() -> Self {
        Self { scratch: Vec::with_capacity(64), last_component: None }
    }
    pub(super) fn encode_suffix_into(&mut self, page: &PageIdentity, out: &mut String) -> Result<()> {
        self.scratch.clear();
        self.scratch.push(b'[');
        if let Some((cached, bytes)) = &self.last_component {
            if Arc::ptr_eq(cached, &page.component) || cached.as_ref() == page.component.as_ref() {
                self.scratch.extend_from_slice(bytes);
            } else {
                let mut comp_bytes = Vec::with_capacity(page.component.len() + 2);
                serde_json::to_writer(&mut comp_bytes, &page.component)?;
                self.scratch.extend_from_slice(&comp_bytes);
                self.last_component = Some((page.component.clone(), comp_bytes));
            }
        } else {
            let mut comp_bytes = Vec::with_capacity(page.component.len() + 2);
            serde_json::to_writer(&mut comp_bytes, &page.component)?;
            self.scratch.extend_from_slice(&comp_bytes);
            self.last_component = Some((page.component.clone(), comp_bytes));
        }
        self.scratch.extend_from_slice(b",\"");
        append_u64_decimal(&mut self.scratch, page.page_id);
        self.scratch.extend_from_slice(b"\"]");
        out.reserve(key_fragment_bytes(self.scratch.len()));
        base64::encode_config_buf(&self.scratch, base64::URL_SAFE_NO_PAD, out);
        Ok(())
    }
    pub(super) fn push_key_pair(&mut self, prefix: &str, page: &PageIdentity, keys: &mut Vec<String>) -> Result<()> {
        page.validate()?;
        let mut page_key = String::with_capacity(prefix.len() + 6 + 48);
        page_key.push_str(prefix);
        page_key.push_str(":page:");
        let suffix_start = page_key.len();
        self.encode_suffix_into(page, &mut page_key)?;
        let suffix = &page_key[suffix_start..];
        let mut lock_key = String::with_capacity(prefix.len() + 7 + suffix.len());
        lock_key.push_str(prefix);
        lock_key.push_str(":locks:");
        lock_key.push_str(suffix);
        keys.push(page_key);
        keys.push(lock_key);
        Ok(())
    }
}

// The same serde encoding as the wire path, retaining exact byte limits without
// allocating a payload that relaxed directory publication would discard.
fn serialized_bytes(value:&(impl Serialize+?Sized))->Result<usize> {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self,bytes:&[u8])->std::io::Result<usize> {self.0=self.0.saturating_add(bytes.len());Ok(bytes.len())}
        fn flush(&mut self)->std::io::Result<()> {Ok(())}
    }
    let mut count=Count(0);serde_json::to_writer(&mut count,value)?;Ok(count.0)
}

impl PublishedReplica {
    /// Canonical wire identity for an already validated replica key.
    /// Lookup and publication must use the identical serializer and encoder.
    pub(crate) fn id_for(key: &ReplicaKey) -> Result<Arc<str>> {
        Ok(key_fragment(&serde_json::to_vec(key)?).into())
    }
    /// Deterministic 18-byte short catalog key (`r_<16-hex>`) derived from a
    /// canonical `base64url(JSON(ReplicaKey))` id for `{prefix}:replicas`
    /// interning. Cuts per-page Redis Hash field size from ~260 B to 18 B.
    pub(crate) fn short_id_for_canonical(full_id: &str) -> Option<String> {
        let bytes = decode_key_fragment(full_id)?;
        let key: ReplicaKey = serde_json::from_slice(&bytes).ok()?;
        key.validate().ok()?;
        let digest = blake3::hash(full_id.as_bytes()).to_hex();
        Some(format!("r_{}", &digest.as_str()[..16]))
    }
    /// Decode the complete canonical identity shared by all source readers.
    /// This is metadata validation; the real source lease/pin is still required.
    pub(crate) fn replica_key(&self)->Result<ReplicaKey> {
        if self.id.is_empty() || self.id.len()>64*1024 {return Err(DataFlowError::Invalid("replica key encoding".into()));}
        let bytes=decode_key_fragment(&self.id).ok_or_else(||DataFlowError::Invalid("replica key encoding".into()))?;
        let key:ReplicaKey=serde_json::from_slice(&bytes)?;key.validate()?;
        if key.location.endpoint!=self.provider || key.location.epoch.to_string()!=self.epoch || key.layout!=self.layout {
            return Err(DataFlowError::Stale("descriptor key/provider mismatch".into()));
        }
        Ok(key)
    }
    pub(crate) fn validate_allocation(key: &ReplicaKey, allocation: &Allocation) -> Result<()> {
        key.validate()?;
        if allocation.location != key.location || allocation.bytes == 0 || allocation.generation == 0 {
            return Err(DataFlowError::Invalid("allocation does not match publication location".into()));
        }
        Ok(())
    }
    pub fn from_allocation(key: &ReplicaKey, allocation: &Allocation) -> Result<Self> {
        Self::validate_allocation(key,allocation)?;
        Ok(Self::with_id(key,allocation,Self::id_for(key)?))
    }
    /// Sentinel `generation == "0"` marks a content-addressed macro-page-derived
    /// source descriptor: the source MM resolves the exact current physical
    /// `(slot, generation)` from its local `ReplicaStore` by immutable `(PageIdentity, ReplicaKey)`
    /// while still validating `(provider, epoch, layout, bytes, state == "ready")` and
    /// holding a real physical `ReplicaLease` pin across RDMA/P2P export.
    #[inline]
    pub fn is_dynamic_slot_lookup(&self) -> bool {
        self.generation == "0"
    }
    fn with_id(key:&ReplicaKey,allocation:&Allocation,id:Arc<str>)->Self {
        Self { id, provider: key.location.endpoint.clone(),
            epoch: key.location.epoch.to_string(), layout: key.layout.clone(), generation: allocation.generation.to_string(),
            slot: allocation.slot.to_string(), bytes: allocation.bytes.to_string(), state: "ready".into() }
    }
}

/// Transaction-local encoding reuse only. The original key/allocation is
/// validated on every row; cached IDs grant no readiness or physical access.
#[derive(Default)]
pub(crate) struct PublicationDescriptors {
    ids:HashMap<ReplicaKey,(Arc<str>,String),ahash::RandomState>,
    bytes_cache:Option<(usize,String)>,
    gen_cache:Option<(u64,String)>}
impl PublicationDescriptors {
    pub(crate) fn precompute_key(&mut self,key:&ReplicaKey)->Result<(Arc<str>,String)> {
        key.validate()?;
        if let Some((id,epoch))=self.ids.get(key) {
            return Ok((id.clone(),epoch.clone()));
        }
        let id=PublishedReplica::id_for(key)?;
        let epoch=key.location.epoch.to_string();
        self.ids.insert(key.clone(),(id.clone(),epoch.clone()));
        Ok((id,epoch))
    }
    pub(crate) fn describe_precomputed(&mut self,key:&ReplicaKey,id:&Arc<str>,epoch:&str,allocation:&Allocation)->Result<PublishedReplica> {
        if allocation.location != key.location || allocation.bytes == 0 || allocation.generation == 0 {
            return Err(DataFlowError::Invalid("allocation does not match publication location".into()));
        }
        let generation=match &self.gen_cache {
            Some((cached,text)) if *cached==allocation.generation => text.clone(),
            _ => {
                let text=allocation.generation.to_string();
                self.gen_cache=Some((allocation.generation,text.clone()));
                text
            }
        };
        let bytes=match &self.bytes_cache {
            Some((cached,text)) if *cached==allocation.bytes => text.clone(),
            _ => {
                let text=allocation.bytes.to_string();
                self.bytes_cache=Some((allocation.bytes,text.clone()));
                text
            }
        };
        Ok(PublishedReplica {
            id: id.clone(),
            provider: key.location.endpoint.clone(),
            epoch: epoch.to_owned(),
            layout: key.layout.clone(),
            generation,
            slot: allocation.slot.to_string(),
            bytes,
            state: "ready".into()})
    }
    pub(crate) fn describe(&mut self,key:&ReplicaKey,allocation:&Allocation)->Result<PublishedReplica> {
        PublishedReplica::validate_allocation(key,allocation)?;
        let (id,epoch)=if let Some((id,epoch))=self.ids.get(key) {
            (id.clone(),epoch.clone())
        } else {
            let id=PublishedReplica::id_for(key)?;
            let epoch=key.location.epoch.to_string();
            self.ids.insert(key.clone(),(id.clone(),epoch.clone()));
            (id,epoch)
        };
        let generation=match &self.gen_cache {
            Some((cached,text)) if *cached==allocation.generation => text.clone(),
            _ => {
                let text=allocation.generation.to_string();
                self.gen_cache=Some((allocation.generation,text.clone()));
                text
            }
        };
        let bytes=match &self.bytes_cache {
            Some((cached,text)) if *cached==allocation.bytes => text.clone(),
            _ => {
                let text=allocation.bytes.to_string();
                self.bytes_cache=Some((allocation.bytes,text.clone()));
                text
            }
        };
        Ok(PublishedReplica {
            id,
            provider: key.location.endpoint.clone(),
            epoch,
            layout: key.layout.clone(),
            generation,
            slot: allocation.slot.to_string(),
            bytes,
            state: "ready".into()})
    }
}

/// Immutable publication metadata only. Native producers already supply typed
/// allocation geometry, so retain it directly and share the constant provider
/// fields. This owns no physical allocation, lease, or resource lifecycle.
#[derive(Clone,Debug,PartialEq,Eq,Hash)]
pub(super) struct NativeDescriptorHeader {
    pub(super) id:Arc<str>,
    pub(super) provider:String,
    pub(super) epoch:u64,
    pub(super) layout:String,
    pub(super) storage:crate::memory::StorageMedium,
    pub(super) pool_group:u64,
}
#[derive(Clone,Debug,PartialEq,Eq)]
pub(super) struct NativeDescriptor {pub(super) header:Arc<NativeDescriptorHeader>,pub(super) generation:u64,pub(super) slot:u64,pub(super) bytes:u64}
#[derive(Clone,Debug)]
pub(super) enum DirectoryDescriptor {Wire(Arc<PublishedReplica>),Native(NativeDescriptor)}
struct Decimal(u64);
impl Serialize for Decimal {
    fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
        let mut bytes=[0u8;20];let mut end=bytes.len();let mut value=self.0;
        loop {end-=1;bytes[end]=b'0'+(value%10) as u8;value/=10;if value==0 {break;}}
        serializer.serialize_str(std::str::from_utf8(&bytes[end..]).expect("decimal digits"))
    }
}
impl Serialize for DirectoryDescriptor {
    fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
        use serde::ser::SerializeStruct;
        let Self::Native(row)=self else {let Self::Wire(row)=self else {unreachable!()};return row.serialize(serializer);};
        let mut value=serializer.serialize_struct("PublishedReplica",8)?;
        value.serialize_field("id",&row.header.id)?;value.serialize_field("provider",&row.header.provider)?;
        value.serialize_field("epoch",&Decimal(row.header.epoch))?;value.serialize_field("layout",&row.header.layout)?;
        value.serialize_field("generation",&Decimal(row.generation))?;value.serialize_field("slot",&Decimal(row.slot))?;
        value.serialize_field("bytes",&Decimal(row.bytes))?;value.serialize_field("state","ready")?;value.end()
    }
}
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub(super) struct DirectoryWireHeader<'a> {
    pub(super) id: &'a Arc<str>,
    pub(super) provider: &'a str,
    pub(super) epoch: u64,
    pub(super) layout: &'a str,
}
impl DirectoryWireHeader<'_> {
    /// A transport-only dictionary entry. The Lua writer removes operation
    /// while persisted rows use the shared seven-field storage codec.
    pub(super) fn encode_geometry(&self,generation:u64,bytes:u64,operation:&str)->Result<String> {
        #[derive(Serialize)]
        struct Header<'a> {id:&'a str,provider:&'a str,epoch:Decimal,layout:&'a str,state:&'a str,
            generation:Decimal,bytes:Decimal,operation:&'a str}
        Ok(serde_json::to_string(&Header {id:self.id,provider:self.provider,epoch:Decimal(self.epoch),
            layout:self.layout,state:"ready",generation:Decimal(generation),bytes:Decimal(bytes),operation})?)
    }
    pub(super) fn encode_geometry_catalog(&self,generation:u64,bytes:u64,operation:&str,short_id:&str)->Result<String> {
        #[derive(Serialize)]
        struct Header<'a> {id:&'a str,short_id:&'a str,provider:&'a str,epoch:Decimal,layout:&'a str,state:&'a str,
            generation:Decimal,bytes:Decimal,operation:&'a str}
        Ok(serde_json::to_string(&Header {id:self.id,short_id,provider:self.provider,epoch:Decimal(self.epoch),
            layout:self.layout,state:"ready",generation:Decimal(generation),bytes:Decimal(bytes),operation})?)
    }
    pub(super) fn encode(&self)->Result<String> {
        #[derive(Serialize)]
        struct Header<'a> {id:&'a str,provider:&'a str,epoch:Decimal,layout:&'a str,state:&'a str}
        Ok(serde_json::to_string(&Header {id:self.id,provider:self.provider,epoch:Decimal(self.epoch),layout:self.layout,state:"ready"})?)
    }
    pub(super) fn encode_catalog(&self,short_id:&str)->Result<String> {
        #[derive(Serialize)]
        struct Header<'a> {id:&'a str,short_id:&'a str,provider:&'a str,epoch:Decimal,layout:&'a str,state:&'a str}
        Ok(serde_json::to_string(&Header {id:self.id,short_id,provider:self.provider,epoch:Decimal(self.epoch),layout:self.layout,state:"ready"})?)
    }
}
#[cfg(test)]
impl NativeDescriptorHeader {
    fn wire_header(&self) -> DirectoryWireHeader<'_> {
        DirectoryWireHeader { id: &self.id, provider: &self.provider, epoch: self.epoch, layout: &self.layout }
    }
    pub(super) fn encode_geometry(&self,generation:u64,bytes:u64,operation:&str)->Result<String> {
        self.wire_header().encode_geometry(generation,bytes,operation)
    }
    pub(super) fn encode(&self)->Result<String> {
        self.wire_header().encode()
    }
}
impl DirectoryDescriptor {
    pub(super) fn native_fields(&self)->Option<(&NativeDescriptorHeader,u64,u64,u64)> {match self {
        Self::Native(row)=>Some((row.header.as_ref(),row.generation,row.slot,row.bytes)),Self::Wire(_)=>None}}
    pub(super) fn typed_directory_fields(&self) -> Option<(DirectoryWireHeader<'_>, u64, u64, u64)> {
        fn parse_canonical_u64(text: &str) -> Option<u64> {
            if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit())
                || (text.len() > 1 && text.starts_with('0')) {
                return None;
            }
            text.parse::<u64>().ok()
        }
        match self {
            Self::Native(row) => Some((DirectoryWireHeader {
                id: &row.header.id, provider: &row.header.provider,
                epoch: row.header.epoch, layout: &row.header.layout,
            }, row.generation, row.slot, row.bytes)),
            Self::Wire(row) => {
                if row.state != "ready" || row.id.is_empty() || row.id.as_ref() == "__ledger"
                    || !row.id.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
                    || row.provider.is_empty() || row.layout.is_empty() {
                    return None;
                }
                let epoch = parse_canonical_u64(&row.epoch)?;
                let generation = parse_canonical_u64(&row.generation).filter(|&value| value > 0)?;
                let slot = parse_canonical_u64(&row.slot).filter(|&value| value <= u32::MAX as u64)?;
                let bytes = parse_canonical_u64(&row.bytes).filter(|&value| value > 0)?;
                Some((DirectoryWireHeader {
                    id: &row.id, provider: &row.provider, epoch, layout: &row.layout,
                }, generation, slot, bytes))
            }
        }
    }
    pub(super) fn id(&self)->&str {match self {Self::Wire(row)=>&row.id,Self::Native(row)=>&row.header.id}}
    pub(super) fn layout(&self)->&str {match self {Self::Wire(row)=>&row.layout,Self::Native(row)=>&row.header.layout}}
    fn shared_id(&self)->Arc<str> {match self {Self::Wire(row)=>row.id.clone(),Self::Native(row)=>row.header.id.clone()}}
    pub(super) fn wire(row:PublishedReplica)->Self {Self::Wire(Arc::new(row))}
    pub(super) fn materialize(&self)->PublishedReplica {match self {
        Self::Wire(row)=>row.as_ref().clone(),
        Self::Native(row)=>PublishedReplica {id:row.header.id.clone(),provider:row.header.provider.clone(),
            epoch:row.header.epoch.to_string(),layout:row.header.layout.clone(),generation:row.generation.to_string(),
            slot:row.slot.to_string(),bytes:row.bytes.to_string(),state:"ready".into()}}}
    pub(super) fn matches_native(&self,other:&NativeDescriptor)->bool {
        match self {
            Self::Native(row)=>row==other,
            Self::Wire(row)=>Self::Native(other.clone()).matches_published(row)}
    }
    pub(super) fn matches_published(&self,other:&PublishedReplica)->bool {
        fn decimal(value:u64,text:&str)->bool {text.parse::<u64>().ok()==Some(value) && text.bytes().all(|b|b.is_ascii_digit()) && (text=="0" || !text.starts_with('0'))}
        match self {
            Self::Wire(row)=>row.as_ref()==other,
            Self::Native(row)=>row.header.id==other.id && row.header.provider==other.provider
                && row.header.layout==other.layout && other.state=="ready" && decimal(row.header.epoch,&other.epoch)
                && decimal(row.generation,&other.generation) && decimal(row.slot,&other.slot) && decimal(row.bytes,&other.bytes)}
    }
    pub(super) fn newer_than(&self,other:&Self)->bool {
        if let (Self::Native(a),Self::Native(b))=(self,other) {
            return (a.header.epoch,a.generation)>(b.header.epoch,b.generation);
        }
        let (a,b)=(self.materialize(),other.materialize());
        let newer=|a:&str,b:&str|a.len()>b.len() || (a.len()==b.len() && a>b);
        newer(&a.epoch,&b.epoch) || (a.epoch==b.epoch && newer(&a.generation,&b.generation))
    }
}
impl PartialEq for DirectoryDescriptor {
    fn eq(&self,other:&Self)->bool {match (self,other) {
        (Self::Native(a),Self::Native(b))=>a==b,
        (_,Self::Wire(row))=>self.matches_published(row),
        (Self::Wire(row),_)=>other.matches_published(row)}}
}
impl Eq for DirectoryDescriptor {}
impl From<PublishedReplica> for DirectoryDescriptor {fn from(row:PublishedReplica)->Self {Self::wire(row)}}

fn decimal_bytes(value:u64)->usize {if value==0 {1} else {value.ilog10() as usize+1}}
trait PublicationDescriptor:Serialize {
    fn descriptor_id(&self)->&str;
    type Cache<'a> where Self: 'a;
    fn encoded_bytes<'a>(&'a self,_previous:&mut Option<Self::Cache<'a>>)->Result<usize> {serialized_bytes(self)}
}
impl PublicationDescriptor for PublishedReplica {
    fn descriptor_id(&self)->&str {&self.id}
    type Cache<'a> = (&'a PublishedReplica, usize);
    fn encoded_bytes<'a>(&'a self, previous: &mut Option<Self::Cache<'a>>) -> Result<usize> {
        if let Some((prior, base)) = *previous {
            if Arc::ptr_eq(&prior.id, &self.id)
                && prior.provider == self.provider
                && prior.epoch == self.epoch
                && prior.layout == self.layout
                && prior.bytes == self.bytes
                && prior.state == self.state
            {
                return Ok(base.saturating_add(self.generation.len()).saturating_add(self.slot.len()));
            }
        }
        let full = serialized_bytes(self)?;
        let base = full.saturating_sub(self.generation.len().saturating_add(self.slot.len()));
        *previous = Some((self, base));
        Ok(full)
    }
}
impl PublicationDescriptor for DirectoryDescriptor {
    fn descriptor_id(&self)->&str {self.id()}
    type Cache<'a> = (&'a NativeDescriptorHeader, usize);
    fn encoded_bytes<'a>(&'a self,previous:&mut Option<(&'a NativeDescriptorHeader,usize)>)->Result<usize> {
        let Self::Native(row)=self else {return serialized_bytes(self)};
        let base=match previous {
            Some((header,size)) if std::ptr::eq(*header,row.header.as_ref())=>*size,
            _=>{
                // Count one exact canonical row with single-digit geometry;
                // all repeated immutable header escaping is paid just once.
                let sample=Self::Native(NativeDescriptor {header:row.header.clone(),generation:0,slot:0,bytes:0});
                let size=serialized_bytes(&sample)?.saturating_sub(3);
                *previous=Some((row.header.as_ref(),size));size
            }};
        Ok(base.saturating_add(decimal_bytes(row.generation)).saturating_add(decimal_bytes(row.slot)).saturating_add(decimal_bytes(row.bytes)))
    }
}
fn publication_payload_bytes<R:PublicationDescriptor>(items:&[(PageIdentity,R)])->Result<usize> {
    let mut count=serialized_bytes(&PublicationRows::<R> {rows:Vec::new()})?;
    let mut previous=None;
    for (index,(_,row)) in items.iter().enumerate() {
        count=count.saturating_add(usize::from(index>0)).saturating_add(row.encoded_bytes(&mut previous)?);
    }
    Ok(count)
}
fn describe_native_batch<'a>(items:impl IntoIterator<Item=&'a (PageIdentity,ReplicaKey,Allocation)>,headers:&mut HashMap<ReplicaKey,Arc<NativeDescriptorHeader>>)->Result<Vec<(PageIdentity,DirectoryDescriptor)>> {
    items.into_iter().map(|(page,key,allocation)| {
        PublishedReplica::validate_allocation(key,allocation)?;
        let header=if let Some(header)=headers.get(key) {header.clone()} else {
            let header=Arc::new(NativeDescriptorHeader {id:PublishedReplica::id_for(key)?,
                provider:key.location.endpoint.clone(),epoch:key.location.epoch,layout:key.layout.clone(),
                storage:key.location.storage.clone(),pool_group:0});
            headers.insert(key.clone(),header.clone());header
        };
        Ok((page.clone(),DirectoryDescriptor::Native(NativeDescriptor {header,generation:allocation.generation,slot:allocation.slot.into(),bytes:allocation.bytes as u64})))
    }).collect()
}

/// A transaction-local encoding cache, never a lease or persistent resource index.
/// Full key equality separates providers, epochs, pools and layouts; every
/// allocation is still validated, including repeated keys in the same batch.
fn describe_batch<'a>(items:impl IntoIterator<Item=&'a (PageIdentity,ReplicaKey,Allocation)>)->Result<Vec<(PageIdentity,PublishedReplica)>> {
    let mut encoding=PublicationDescriptors::default();
    items.into_iter().map(|(page,key,allocation)|Ok((page.clone(),encoding.describe(key,allocation)?))).collect()
}

/// Bounded connection count and bounded pool/connect/read/write waits. Mutations
/// are never retried after an ambiguous network failure. No process-global URL,
/// credentials or shared test namespace is assumed.
#[derive(Clone)]
enum MetadataBackend {
    Redis(Arc<ConnectionPool>),
    Local(Arc<Mutex<local_backend::LocalState>>)}
/// Immutable descriptor template for an aligned group of components sharing one
/// `(provider, epoch, layout, generation, slot)` on a logical page. Stored once
/// per physical pool-group in `{prefix}:rgroups`, reducing Redis `:page:` keys
/// by the component count (e.g. 27x-120x).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GroupCatalogSpec {
    pub(super) gid: Arc<str>,
    pub(super) provider: Arc<str>,
    pub(super) epoch: String,
    pub(super) epoch_u64: Option<u64>,
    pub(super) layout: Arc<str>,
    pub(super) canonical_json: String,
    pub(super) uniform_bytes: Option<u64>,
    pub(super) members: HashMap<Arc<str>, (Arc<str>, String), ahash::RandomState>}

impl GroupCatalogSpec {
    pub(super) fn from_members(
        provider: &str,
        epoch: u64,
        layout: &str,
        mut members: Vec<(Arc<str>, Arc<str>, u64)>,
    ) -> Result<Arc<Self>> {
        members.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let epoch_str = epoch.to_string();
        let mut compact_storage: Option<crate::memory::StorageMedium> = None;
        let mut compact_pools: Vec<(&str, String, u64)> = Vec::with_capacity(members.len());
        let mut can_compact = !members.is_empty();
        for (comp, id, bytes) in &members {
            if !can_compact { break; }
            let parsed = decode_key_fragment(id)
                .and_then(|raw| serde_json::from_slice::<ReplicaKey>(&raw).ok());
            if let Some(rk) = parsed {
                if rk.location.endpoint == provider
                    && rk.location.epoch == epoch
                    && rk.layout == layout
                    && PublishedReplica::id_for(&rk).ok().as_deref() == Some(id.as_ref())
                {
                    if let Some(expected_storage) = &compact_storage {
                        if expected_storage != &rk.location.storage {
                            can_compact = false;
                            break;
                        }
                    } else {
                        compact_storage = Some(rk.location.storage);
                    }
                    compact_pools.push((comp.as_ref(), rk.location.pool, *bytes));
                    continue;
                }
            }
            can_compact = false;
        }
        let canonical_json = if can_compact {
            let storage_json = serde_json::to_string(compact_storage.as_ref().unwrap())?;
            let first_bytes = compact_pools[0].2;
            let uniform_bytes = compact_pools.iter().all(|(_, _, b)| *b == first_bytes);
            if uniform_bytes {
                let shared_bytes = first_bytes.to_string();
                #[derive(Serialize)]
                struct CompactWireUniform<'a> {
                    v: u8,
                    p: &'a str,
                    e: &'a str,
                    l: &'a str,
                    s: &'a str,
                    b: &'a str,
                    m: Vec<(&'a str, &'a str)>}
                let wire = CompactWireUniform {
                    v: 2,
                    p: provider,
                    e: &epoch_str,
                    l: layout,
                    s: &storage_json,
                    b: &shared_bytes,
                    m: compact_pools.iter().map(|(c, pool, _)| (*c, pool.as_str())).collect()};
                serde_json::to_string(&wire)?
            } else {
                #[derive(Serialize)]
                struct CompactWireMixed<'a> {
                    v: u8,
                    p: &'a str,
                    e: &'a str,
                    l: &'a str,
                    s: &'a str,
                    m: Vec<(&'a str, &'a str, String)>}
                let wire = CompactWireMixed {
                    v: 2,
                    p: provider,
                    e: &epoch_str,
                    l: layout,
                    s: &storage_json,
                    m: compact_pools.iter().map(|(c, pool, b)| (*c, pool.as_str(), b.to_string())).collect()};
                serde_json::to_string(&wire)?
            }
        } else {
        #[derive(Serialize)]
        struct Wire<'a> {
            p: &'a str,
            e: &'a str,
            l: &'a str,
            m: Vec<(&'a str, &'a str, String)>}
        let wire = Wire {
            p: provider,
            e: &epoch_str,
            l: layout,
            m: members.iter().map(|(c, id, b)| (c.as_ref(), id.as_ref(), b.to_string())).collect()};
        serde_json::to_string(&wire)?
        };
        let digest = blake3::hash(canonical_json.as_bytes()).to_hex();
        let gid: Arc<str> = format!("g_{}", &digest.as_str()[..16]).into();
        let uniform_bytes = members.first().and_then(|(_, _, first)| {
            members.iter().all(|(_, _, b)| *b == *first).then_some(*first)
        });
        let mut map = HashMap::with_capacity_and_hasher(members.len(), ahash::RandomState::new());
        for (comp, id, bytes) in members {
            map.insert(comp, (id, bytes.to_string()));
        }
        Ok(Arc::new(Self {
            gid,
            provider: provider.into(),
            epoch: epoch_str,
            epoch_u64: Some(epoch),
            layout: layout.into(),
            canonical_json,
            uniform_bytes,
            members: map}))
    }

    pub(super) fn matches_members<'a>(
        &self,
        provider: &str,
        epoch: u64,
        layout: &str,
        count: usize,
        mut items: impl Iterator<Item = (&'a str, &'a str, u64)>,
    ) -> bool {
        if self.members.len() != count
            || self.epoch_u64 != Some(epoch)
            || self.provider.as_ref() != provider
            || self.layout.as_ref() != layout
        {
            return false;
        }
        if let Some(expected_bytes) = self.uniform_bytes {
            items.all(|(comp, id, bytes)| {
                bytes == expected_bytes
                    && self.members.get(comp).is_some_and(|(stored_id, _)| stored_id.as_ref() == id)
            })
        } else {
            items.all(|(comp, id, bytes)| {
                self.members.get(comp).is_some_and(|(stored_id, stored_bytes)| {
                    stored_id.as_ref() == id && stored_bytes.parse::<u64>().ok() == Some(bytes)
                })
            })
        }
    }
    pub(super) fn parse(gid: &str, raw: &str) -> Result<Arc<Self>> {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(default)]
            v: u8,
            p: String,
            e: String,
            l: String,
            #[serde(default)]
            s: Option<String>,
            #[serde(default)]
            b: Option<String>,
            m: Vec<Vec<String>>}
        let wire: Wire = serde_json::from_str(raw)?;
        if wire.p.is_empty() || wire.e.is_empty() || wire.l.is_empty() || wire.m.is_empty() {
            return Err(DataFlowError::Metadata("invalid group catalog spec".into()));
        }
        let mut map = HashMap::with_capacity_and_hasher(wire.m.len(), ahash::RandomState::new());
        if wire.v == 2 {
            let epoch_num = wire.e.parse::<u64>()
                .map_err(|_| DataFlowError::Metadata("invalid compact group catalog epoch".into()))?;
            let storage_raw = wire.s.as_deref()
                .ok_or_else(|| DataFlowError::Metadata("compact group catalog missing storage".into()))?;
            let storage: crate::memory::StorageMedium = serde_json::from_str(storage_raw)?;
            for mut member in wire.m {
                if member.len() != 2 && member.len() != 3 {
                    return Err(DataFlowError::Metadata("invalid compact group catalog member".into()));
                }
                let bytes = if member.len() == 3 {
                    member.pop().unwrap()
                } else {
                    wire.b.clone().ok_or_else(|| DataFlowError::Metadata("compact group catalog missing bytes".into()))?
                };
                let pool = member.pop().unwrap();
                let comp = member.pop().unwrap();
                let rk = ReplicaKey {
                    location: crate::memory::Location {
                        endpoint: wire.p.clone(),
                        epoch: epoch_num,
                        pool,
                        storage: storage.clone(),
                    },
                    layout: wire.l.clone(),
                };
                let full_id = PublishedReplica::id_for(&rk)?;
                map.insert(Arc::<str>::from(comp), (full_id, bytes));
            }
        } else {
            for mut member in wire.m {
                if member.len() != 3 {
                    return Err(DataFlowError::Metadata("invalid group catalog member".into()));
                }
                let bytes = member.pop().unwrap();
                let id = member.pop().unwrap();
                let comp = member.pop().unwrap();
                map.insert(Arc::<str>::from(comp), (Arc::<str>::from(id), bytes));
            }
        }
        let epoch_u64 = wire.e.parse::<u64>().ok();
        let uniform_bytes = map.values().next().and_then(|(_, first)| {
            let parsed = first.parse::<u64>().ok()?;
            map.values().all(|(_, b)| b == first).then_some(parsed)
        });
        Ok(Arc::new(Self {
            gid: gid.into(),
            provider: wire.p.into(),
            epoch: wire.e,
            epoch_u64,
            layout: wire.l.into(),
            canonical_json: raw.to_owned(),
            uniform_bytes,
            members: map}))
    }
    pub(super) fn expand_component(&self, component: &str, generation: &str, slot: &str) -> Option<PublishedReplica> {
        let (id, bytes) = self.members.get(component)?;
        Some(PublishedReplica {
            id: id.clone(),
            provider: self.provider.to_string(),
            epoch: self.epoch.clone(),
            layout: self.layout.to_string(),
            generation: generation.to_owned(),
            bytes: bytes.clone(),
            state: "ready".into(),
            slot: slot.to_owned()})
    }
    pub(super) fn expand_any(&self, generation: &str, slot: &str) -> Option<PublishedReplica> {
        let (_, (id, bytes)) = self.members.iter().min_by(|a, b| a.0.cmp(b.0))?;
        Some(PublishedReplica {
            id: id.clone(),
            provider: self.provider.to_string(),
            epoch: self.epoch.clone(),
            layout: self.layout.to_string(),
            generation: generation.to_owned(),
            bytes: bytes.clone(),
            state: "ready".into(),
            slot: slot.to_owned(),
        })
    }
    /// Expand a component when present, or fall back to any representative
    /// member in this aligned group (used by logical-page prefix affinity
    /// routing where every member of an aligned group shares the exact same
    /// provider, storage tier, slot, and residency).
    pub(super) fn expand_component_or_any(&self, component: &str, generation: &str, slot: &str) -> Option<PublishedReplica> {
        let Some((id, bytes)) = self.members.get(component) else {
            return self.expand_any(generation, slot);
        };
        Some(PublishedReplica {
            id: id.clone(),
            provider: self.provider.to_string(),
            epoch: self.epoch.clone(),
            layout: self.layout.to_string(),
            generation: generation.to_owned(),
            bytes: bytes.clone(),
            state: "ready".into(),
            slot: slot.to_owned(),
        })
    }
}

#[derive(Clone)]
pub struct RedisMetadata {
    namespace: String,
    local_sessions:Arc<Mutex<session_publication::local::Local>>,
    pub(super) sequence_schemas:Arc<Mutex<super::subscriptions::Schemas>>,
    #[cfg(test)]
    session_projections:Arc<Mutex<session_publication::projection::Projections>>,
    session_replicas:Arc<Mutex<session_publication::state::Replicas>>,
    backend: MetadataBackend,
    lease_authority: Arc<()>,
    lease_counts: Arc<leases::LeaseCounters>,
    domain: Option<String>,
    session_scope: Option<String>,
    subscriptions:Arc<Mutex<registry::SubscriptionTracker>>,
    directory:Arc<parking_lot::RwLock<matching::Directory>>,
    directory_sync:Arc<io::AsyncMutex<()>>,
    directory_dirty:Arc<io::Notify>,
    directory_withdraw_epoch:Arc<std::sync::atomic::AtomicU64>,
    hosts:Arc<Mutex<hosts::Hosts>>,
    native_headers:Arc<Mutex<HashMap<ReplicaKey,Arc<NativeDescriptorHeader>,ahash::RandomState>>>,
    /// Per-resource `{prefix}:replicas` cache mapping 18-byte `r_<16-hex>`
    /// short field IDs back to canonical `base64url(JSON(ReplicaKey))` IDs.
    /// Inner maps are immutable snapshots wrapped in `Arc` for O(1) read clones.
    replica_catalog:Arc<parking_lot::RwLock<HashMap<String,Arc<HashMap<String,Arc<str>,ahash::RandomState>>,ahash::RandomState>>>,
    /// Per-resource `{prefix}:rgroups` cache mapping 18-byte `g_<16-hex>`
    /// aligned-group IDs to immutable `GroupCatalogSpec` templates.
    group_catalog:Arc<parking_lot::RwLock<HashMap<String,Arc<HashMap<String,Arc<GroupCatalogSpec>,ahash::RandomState>>,ahash::RandomState>>>,
    /// Per-resource numeric group index (`ig:<gidx>` -> `gid`) cache used by
    /// bucketed `:gb:<bucket_hex>` directory decoding.
    group_index_catalog:Arc<parking_lot::RwLock<HashMap<String,Arc<HashMap<u64,String,ahash::RandomState>>,ahash::RandomState>>>,
    /// Per-resource observed `:gb:` bucket count (`__buckets` in `{prefix}:rgroups`).
    /// `None` means not yet probed; `Some(0)` means legacy `:gpage:` only; `Some(n)` means `n` buckets.
    resource_bucket_counts:Arc<parking_lot::RwLock<HashMap<String,usize,ahash::RandomState>>>,
    /// Set of `(prefix, gid)` already persisted into `{prefix}:rgroups` by this
    /// client so steady-state group flushes omit repeating the JSON `spec` payload.
    registered_groups:Arc<parking_lot::RwLock<HashSet<(String, Arc<str>), ahash::RandomState>>>,
    /// Optional instance-level bucket count override (`Some(0)` forces legacy `:gpage:`,
    /// `Some(power_of_two)` enables `:gb:<bucket>` bucketing with that bucket count,
    /// `None` reads `OMNI_FLOW_REDIS_GPAGE_BUCKETS`, defaulting to 0/legacy unless configured).
    group_bucket_count_override:Arc<std::sync::atomic::AtomicUsize>,
    /// Authoritative local aligned-group ID per physical pool location so
    /// distinct same-host aligned pool groups (e.g. multiple DP/replicas sharing
    /// one MM or same GPU ordinal / Host tier) never collide during directory
    /// batch aggregation and always collapse cleanly into `:gpage:` hashes.
    pool_groups:Arc<parking_lot::RwLock<HashMap<crate::memory::Location, u64, ahash::RandomState>>>,
    pool_group_sizes:Arc<parking_lot::RwLock<HashMap<(u64, String, crate::memory::StorageMedium), usize, ahash::RandomState>>>,
    canonical_group_specs:Arc<parking_lot::RwLock<HashMap<(String, u64, String, crate::memory::StorageMedium, String), Arc<GroupCatalogSpec>, ahash::RandomState>>>,
    short_id_eligibility:Arc<parking_lot::RwLock<HashMap<Arc<str>, bool, ahash::RandomState>>>,
    next_pool_group:Arc<std::sync::atomic::AtomicU64>,
    /// Bounded FIFO of recently retired checkpoint document keys so unique
    /// per-request checkpoint manifests do not grow Redis memory unboundedly
    /// once their physical checkpoint pages have aged out of cache pools.
    retired_checkpoints:Arc<Mutex<std::collections::VecDeque<String>>>,
    /// Bounded LRU of content-addressed checkpoint manifest keys in Redis so
    /// hot shared prefix manifests are not evicted by unrelated session churn.
    content_checkpoints:Arc<Mutex<std::collections::VecDeque<String>>>,
    /// Bounded in-memory LRU of verified content-addressed checkpoint manifests
    /// populated on publish and restore hits to eliminate restore->publish
    /// lineage races if a remote peer prunes Redis keys concurrently.
    content_manifest_cache:Arc<Mutex<std::collections::VecDeque<(String, Arc<crate::global_param::checkpoint::manifest::CheckpointManifest>)>>>,
    /// Bounded FIFO of recently retired `host-service:<sid>` registry keys so
    /// unique per-request sessions keep immediate post-retirement semantics
    /// (`state == "retired"`, `"retired service cannot rejoin"`) without
    /// leaking unbounded persistent Redis keys over long-running clusters.
    retired_host_services:Arc<Mutex<std::collections::VecDeque<(String, String, String)>>>,
    /// Short-TTL cache of live MM endpoints from `{prefix}:mm` used as a
    /// fallback for sub-macro peer page discovery when session-scoped routing
    /// has already unsubscribed after a fast Prefill completion.
    live_mm_cache:Arc<Mutex<Option<(Instant, Vec<String>)>>>,
    /// Explicit opt-in for strict `strict.lua` / local lease verification in tests.
    /// Production paths always leave this `false` (relaxed directory mode).
    strict_metadata:Arc<std::sync::atomic::AtomicBool>,
}
impl RedisMetadata {
    /// Enable strict synchronous `strict.lua` / local reader-lease semantics on
    /// this instance (used by strict metadata regression tests). Production
    /// daemons always run with relaxed directory mode (`strict = false`).
    pub fn enable_strict_for_testing(&self) {
        self.strict_metadata.store(true, std::sync::atomic::Ordering::Release);
    }
    pub(super) fn is_strict_testing(&self) -> bool {
        self.strict_metadata.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn consistency_domain(&self)->Option<&str> {self.domain.as_deref()}
    pub fn register_aligned_pool_group(&self, locations: &[crate::memory::Location]) {
        if locations.len() < 2 {
            return;
        }
        let gid = self.next_pool_group.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        {
            let mut map = self.pool_groups.write();
            for loc in locations {
                map.insert(loc.clone(), gid);
            }
        }
        {
            let mut sizes = self.pool_group_sizes.write();
            for loc in locations {
                *sizes
                    .entry((gid, loc.endpoint.clone(), loc.storage.clone()))
                    .or_insert(0) += 1;
            }
        }
        // Drop any pre-cached headers for these locations so subsequent
        // directory flushes pick up the authoritative aligned `pool_group`.
        let mut headers = self.native_headers.lock();
        headers.retain(|rk, _| !locations.contains(&rk.location));
    }
    pub(super) fn registered_pool_group_size(
        &self,
        pool_group: u64,
        provider: &str,
        storage: &crate::memory::StorageMedium,
    ) -> Option<usize> {
        if pool_group == 0 {
            return None;
        }
        self.pool_group_sizes
            .read()
            .get(&(pool_group, provider.to_owned(), storage.clone()))
            .copied()
    }
    pub(super) fn remember_canonical_group_spec(
        &self,
        prefix: &str,
        pool_group: u64,
        provider: &str,
        storage: &crate::memory::StorageMedium,
        layout: &str,
        spec: Arc<GroupCatalogSpec>,
    ) {
        if pool_group == 0 {
            return;
        }
        self.canonical_group_specs
            .write()
            .entry((prefix.to_owned(), pool_group, provider.to_owned(), storage.clone(), layout.to_owned()))
            .or_insert(spec);
    }
    pub(super) fn cached_canonical_group_spec(
        &self,
        prefix: &str,
        pool_group: u64,
        provider: &str,
        storage: &crate::memory::StorageMedium,
        layout: &str,
    ) -> Option<Arc<GroupCatalogSpec>> {
        if pool_group == 0 {
            return None;
        }
        self.canonical_group_specs
            .read()
            .get(&(prefix.to_owned(), pool_group, provider.to_owned(), storage.clone(), layout.to_owned()))
            .cloned()
    }
    pub(super) fn has_canonical_short_id(&self, id: &Arc<str>) -> bool {
        if let Some(&eligible) = self.short_id_eligibility.read().get(id) {
            return eligible;
        }
        let eligible = PublishedReplica::short_id_for_canonical(id).is_some();
        let mut cache = self.short_id_eligibility.write();
        if cache.len() >= 16_384 {
            cache.clear();
        }
        cache.insert(id.clone(), eligible);
        eligible
    }
    pub fn new(url: &str, namespace: &str, connections: usize, timeout: Duration) -> Result<Self> {
        if namespace.is_empty() || connections == 0 || connections > 64 || timeout.is_zero() {
            return Err(DataFlowError::Invalid("invalid Redis namespace/pool/timeout".into()));
        }
        Ok(Self::with_backend(namespace,MetadataBackend::Redis(ConnectionPool::new(url,connections,timeout)?)))
    }
    fn with_backend(namespace:&str,backend:MetadataBackend)->Self {
        Self {namespace:namespace.into(),backend,local_sessions:Arc::default(),sequence_schemas:Arc::default(),session_replicas:Arc::default(),
            #[cfg(test)]
            session_projections:Arc::default(),
            lease_authority:Arc::new(()),lease_counts:Arc::default(),domain:None,subscriptions:Arc::default(),
            session_scope:None,
            directory:Arc::default(),directory_sync:Arc::default(),directory_dirty:Arc::new(io::Notify::new()),
            directory_withdraw_epoch:Arc::new(std::sync::atomic::AtomicU64::new(0)),hosts:Arc::default(),
            native_headers:Arc::new(Mutex::new(HashMap::with_hasher(ahash::RandomState::new()))),
            replica_catalog:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            group_catalog:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            group_index_catalog:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            resource_bucket_counts:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            registered_groups:Arc::new(parking_lot::RwLock::new(HashSet::with_hasher(ahash::RandomState::new()))),
            group_bucket_count_override:Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX)),
            pool_groups:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            pool_group_sizes:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            canonical_group_specs:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            short_id_eligibility:Arc::new(parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new()))),
            next_pool_group:Arc::new(std::sync::atomic::AtomicU64::new(0)),
            retired_checkpoints:Arc::new(Mutex::new(std::collections::VecDeque::new())),
            content_checkpoints:Arc::new(Mutex::new(std::collections::VecDeque::new())),
            content_manifest_cache:Arc::new(Mutex::new(std::collections::VecDeque::new())),
            retired_host_services:Arc::new(Mutex::new(std::collections::VecDeque::new())),
            live_mm_cache:Arc::new(Mutex::new(None)),
            strict_metadata:Arc::new(std::sync::atomic::AtomicBool::new(false))}
    }
    fn resolve_native_header(&self,key:&ReplicaKey,local_cache:&mut HashMap<ReplicaKey,Arc<NativeDescriptorHeader>,ahash::RandomState>)->Result<Arc<NativeDescriptorHeader>> {
        if let Some(header)=local_cache.get(key) {return Ok(header.clone());}
        let header={
            let mut global=self.native_headers.lock();
            if let Some(header)=global.get(key) {header.clone()} else {
                let pool_group = self.pool_groups.read().get(&key.location).copied().unwrap_or(0);
                let header=Arc::new(NativeDescriptorHeader {
                    id:PublishedReplica::id_for(key)?,
                    provider:key.location.endpoint.clone(),
                    epoch:key.location.epoch,
                    layout:key.layout.clone(),
                    storage:key.location.storage.clone(),
                    pool_group,
                });
                if global.len()<4096 {global.insert(key.clone(),header.clone());}
                header
            }
        };
        local_cache.insert(key.clone(),header.clone());
        Ok(header)
    }
    /// Configure aligned-group hash bucketing (`:gb:<bucket_hex>`) on this
    /// instance. `0` uses legacy per-page `:gpage:<page_id>` keys; a power of
    /// two in `1..=16_777_216` hashes logical pages into `count` listpack
    /// buckets with packed LEB128 `(gidx, gen, slot)` entries.
    pub fn set_group_bucket_count(&self, count: usize) -> Result<()> {
        if count != 0 && (!count.is_power_of_two() || count > (1 << 24)) {
            return Err(DataFlowError::Invalid("group bucket count must be 0 or power of two <= 16777216".into()));
        }
        self.group_bucket_count_override.store(count, std::sync::atomic::Ordering::Release);
        Ok(())
    }
    pub(super) fn configured_group_bucket_count(&self) -> usize {
        let overridden = self.group_bucket_count_override.load(std::sync::atomic::Ordering::Acquire);
        if overridden != usize::MAX {
            return overridden;
        }
        static ENV_BUCKETS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *ENV_BUCKETS.get_or_init(|| {
            std::env::var("OMNI_FLOW_REDIS_GPAGE_BUCKETS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n == 0 || (n.is_power_of_two() && n <= (1 << 24)))
                .unwrap_or(0)
        })
    }
    pub fn new_local(namespace:&str)->Result<Self> {
        if namespace.is_empty() || namespace.len()>512 {return Err(DataFlowError::Invalid("invalid local metadata namespace".into()));}
        Ok(Self::with_backend(namespace,MetadataBackend::Local(Arc::default())))
    }
    pub fn open(mode:MetadataMode,url:Option<&str>,namespace:&str,domain:Option<&str>,connections:usize,timeout:Duration)->Result<Self> {
        if domain.is_some_and(|d|d.is_empty() || d.len()>256) {return Err(DataFlowError::Invalid("joint metadata domain".into()));}
        let mut metadata=match mode.resolve(url)? {
            MetadataMode::Local=>Self::new_local(namespace)?,
            MetadataMode::Redis=>Self::new(url.ok_or_else(||DataFlowError::Invalid("Redis metadata mode requires a URL".into()))?,namespace,connections,timeout)?,
            MetadataMode::Auto=>unreachable!("resolved metadata mode")};
        metadata.domain=domain.map(str::to_owned);Ok(metadata)
    }
    pub fn set_session_scope(&mut self, scope: Option<String>) -> Result<()> {
        if scope.as_deref().is_some_and(|value| {
            value.is_empty()
                || value.len() > 32
                || !value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        }) {
            return Err(DataFlowError::Invalid("session_scope must be 1..=32 ASCII [A-Za-z0-9_-] bytes".into()));
        }
        self.session_scope = scope;
        Ok(())
    }
    pub fn session_scope(&self) -> Option<&str> {
        self.session_scope.as_deref()
    }
    fn local_state(&self)->Option<&Arc<Mutex<local_backend::LocalState>>> {
        match &self.backend {MetadataBackend::Local(state)=>Some(state),_=>None}
    }
    pub fn is_local(&self)->bool {matches!(self.backend,MetadataBackend::Local(_))}
    fn local_rows(&self,items:impl IntoIterator<Item=(PageIdentity,PublishedReplica)>)->Result<(String,Vec<(String,PublishedReplica)>)> {
        let mut items=items.into_iter();
        let first=items.next().ok_or_else(||DataFlowError::Invalid("empty local metadata transaction".into()))?;
        let identity=first.0.clone();let prefix=self.prefix(&identity)?;
        // One resource projection per transaction. Move descriptors into the
        // temporary view; local operations need neither Redis lock/live keys
        // nor a second copy of every descriptor's strings.
        let mut rows=Vec::with_capacity(items.size_hint().0.saturating_add(1));
        let mut scratch=Vec::with_capacity(64);
        let mut last_component:Option<(Arc<str>,Vec<u8>)>=None;
        for (page,row) in std::iter::once(first).chain(items) {
            page.validate()?;
            if page.parameter!=identity.parameter || page.revision!=identity.revision || page.schema!=identity.schema {
                return Err(DataFlowError::Invalid("local transaction crosses resources".into()));
            }
            scratch.clear();
            scratch.push(b'[');
            if let Some((cached,bytes))=&last_component {
                if Arc::ptr_eq(cached,&page.component) || cached.as_ref()==page.component.as_ref() {
                    scratch.extend_from_slice(bytes);
                } else {
                    let mut comp_bytes=Vec::with_capacity(page.component.len()+2);
                    serde_json::to_writer(&mut comp_bytes,&page.component)?;
                    scratch.extend_from_slice(&comp_bytes);
                    last_component=Some((page.component.clone(),comp_bytes));
                }
            } else {
                let mut comp_bytes=Vec::with_capacity(page.component.len()+2);
                serde_json::to_writer(&mut comp_bytes,&page.component)?;
                scratch.extend_from_slice(&comp_bytes);
                last_component=Some((page.component.clone(),comp_bytes));
            }
            scratch.extend_from_slice(b",\"");
            append_u64_decimal(&mut scratch,page.page_id);
            scratch.extend_from_slice(b"\"]");
            let mut key=String::with_capacity(prefix.len()+6+key_fragment_bytes(scratch.len()));
            key.push_str(&prefix);
            key.push_str(":page:");
            base64::encode_config_buf(&scratch,base64::URL_SAFE_NO_PAD,&mut key);
            rows.push((key,row));
        }
        Ok((format!("{prefix}:config"),rows))
    }
    /// Prepare a local metadata publication batch directly from borrowed
    /// `(PageIdentity, ReplicaKey, Allocation)` rows, reusing caller-scoped
    /// descriptor IDs and resource prefixes across requests in the same wave.
    fn prepare_local_native_publication_view(
        &self,
        pages: &[(&PageIdentity, &ReplicaKey, &Allocation)],
        headers: &mut HashMap<ReplicaKey, Arc<NativeDescriptorHeader>, ahash::RandomState>,
        prefixes: &mut HashMap<(Arc<str>, Arc<str>, Arc<str>), (String, String), ahash::RandomState>,
    ) -> Result<(String, Vec<(String, NativeDescriptor)>)> {
        let count = pages.len();
        if count == 0 || count > 256 {
            return Err(DataFlowError::Invalid("publication descriptor count".into()));
        }
        let first = pages[0].0;
        first.validate()?;
        let res_key = (first.parameter.clone(), first.revision.clone(), first.schema.clone());
        let (prefix, config_key) = if let Some(cached) = prefixes.get(&res_key) {
            (cached.0.as_str(), cached.1.as_str())
        } else {
            let prefix = self.prefix(first)?;
            let config_key = format!("{prefix}:config");
            let entry = prefixes.entry(res_key).or_insert((prefix, config_key));
            (entry.0.as_str(), entry.1.as_str())
        };
        let mut seen = HashSet::with_capacity_and_hasher(count, ahash::RandomState::new());
        let mut rows = Vec::with_capacity(count);
        let mut scratch = Vec::with_capacity(64);
        let mut last_component: Option<(Arc<str>, Vec<u8>)> = None;
        let mut payload_bytes = serialized_bytes(&PublicationRows::<PublishedReplica> { rows: Vec::new() })?;
        let mut prev_header: Option<(*const NativeDescriptorHeader, usize)> = None;
        for (index, &(page, key, allocation)) in pages.iter().enumerate() {
            page.validate()?;
            if page.parameter != first.parameter || page.revision != first.revision || page.schema != first.schema {
                return Err(DataFlowError::Invalid("publication duplicate descriptor or different schema".into()));
            }
            PublishedReplica::validate_allocation(key, allocation)?;
            let header = self.resolve_native_header(key, headers)?;
            if !seen.insert((page, header.id.clone())) {
                return Err(DataFlowError::Invalid("publication duplicate descriptor or different schema".into()));
            }
            scratch.clear();
            scratch.push(b'[');
            let comp_len = if let Some((cached, bytes)) = &last_component {
                if Arc::ptr_eq(cached, &page.component) || cached.as_ref() == page.component.as_ref() {
                    scratch.extend_from_slice(bytes);
                    bytes.len()
                } else {
                    let mut comp_bytes = Vec::with_capacity(page.component.len() + 2);
                    serde_json::to_writer(&mut comp_bytes, &page.component)?;
                    let len = comp_bytes.len();
                    scratch.extend_from_slice(&comp_bytes);
                    last_component = Some((page.component.clone(), comp_bytes));
                    len
                }
            } else {
                let mut comp_bytes = Vec::with_capacity(page.component.len() + 2);
                serde_json::to_writer(&mut comp_bytes, &page.component)?;
                let len = comp_bytes.len();
                scratch.extend_from_slice(&comp_bytes);
                last_component = Some((page.component.clone(), comp_bytes));
                len
            };
            let suffix_bytes = comp_len.saturating_add(5).saturating_add(decimal_bytes(page.page_id));
            if prefix.len().saturating_add(7).saturating_add(key_fragment_bytes(suffix_bytes)) > 32 * 1024 {
                return Err(DataFlowError::Invalid("metadata request exceeds safety limits".into()));
            }
            let header_ptr = Arc::as_ptr(&header);
            let base = match prev_header {
                Some((ptr, size)) if ptr == header_ptr => size,
                _ => {
                    let sample = DirectoryDescriptor::Native(NativeDescriptor { header: header.clone(), generation: 0, slot: 0, bytes: 0 });
                    let size = serialized_bytes(&sample)?.saturating_sub(3);
                    prev_header = Some((header_ptr, size));
                    size
                }
            };
            let row_bytes = base
                .saturating_add(decimal_bytes(allocation.generation))
                .saturating_add(decimal_bytes(allocation.slot as u64))
                .saturating_add(decimal_bytes(allocation.bytes as u64));
            payload_bytes = payload_bytes.saturating_add(usize::from(index > 0)).saturating_add(row_bytes);
            if payload_bytes > MAX_PIPELINE_BYTES {
                return Err(DataFlowError::Invalid("metadata request exceeds safety limits".into()));
            }
            scratch.extend_from_slice(b",\"");
            append_u64_decimal(&mut scratch, page.page_id);
            scratch.extend_from_slice(b"\"]");
            let mut page_key = String::with_capacity(prefix.len() + 6 + key_fragment_bytes(scratch.len()));
            page_key.push_str(prefix);
            page_key.push_str(":page:");
            base64::encode_config_buf(&scratch, base64::URL_SAFE_NO_PAD, &mut page_key);
            rows.push((page_key, NativeDescriptor {
                header,
                generation: allocation.generation,
                slot: allocation.slot as u64,
                bytes: allocation.bytes as u64}));
        }
        Ok((config_key.to_owned(), rows))
    }
    fn withdraw_local_native(&self, local: &Mutex<local_backend::LocalState>, items: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
        let refs: Vec<(&PageIdentity, &ReplicaKey, &Allocation)> = items.iter().map(|(page, key, alloc)| (page, key, alloc)).collect();
        self.withdraw_local_native_refs(local, &refs)
    }
    fn withdraw_local_native_refs(
        &self,
        local: &Mutex<local_backend::LocalState>,
        items: &[(&PageIdentity, &ReplicaKey, &Allocation)],
    ) -> Result<()> {
        let first = items.first().ok_or_else(|| DataFlowError::Invalid("empty local metadata transaction".into()))?;
        let identity = first.0;
        let prefix = self.prefix(identity)?;
        let resource = format!("{prefix}:config");
        let mut headers = HashMap::with_hasher(ahash::RandomState::new());
        let mut header_by_key_ptr: HashMap<usize, Arc<NativeDescriptorHeader>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let mut validated_components: HashSet<usize, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::new());
        let mut resolved: Vec<(&PageIdentity, Arc<NativeDescriptorHeader>, &Allocation)> = Vec::with_capacity(items.len());
        let mut aligned_buckets: HashMap<(u64, u64, u64, u32), Vec<usize>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let mut fallback_indices: Vec<usize> = Vec::new();
        for (idx, &(page, key, allocation)) in items.iter().enumerate() {
            if (!Arc::ptr_eq(&page.parameter, &identity.parameter) && page.parameter != identity.parameter)
                || (!Arc::ptr_eq(&page.revision, &identity.revision) && page.revision != identity.revision)
                || (!Arc::ptr_eq(&page.schema, &identity.schema) && page.schema != identity.schema)
            {
                return Err(DataFlowError::Invalid("local transaction crosses resources".into()));
            }
            let comp_ptr = Arc::as_ptr(&page.component).cast::<u8>() as usize;
            if !validated_components.contains(&comp_ptr) {
                page.validate()?;
                validated_components.insert(comp_ptr);
            }
            let key_ptr = (key as *const ReplicaKey) as usize;
            let header = if let Some(cached) = header_by_key_ptr.get(&key_ptr) {
                if allocation.location != key.location || allocation.bytes == 0 || allocation.generation == 0 {
                    return Err(DataFlowError::Invalid("allocation does not match publication location".into()));
                }
                cached.clone()
            } else {
                PublishedReplica::validate_allocation(key, allocation)?;
                let resolved_header = self.resolve_native_header(key, &mut headers)?;
                header_by_key_ptr.insert(key_ptr, resolved_header.clone());
                resolved_header
            };
            let pool_group = header.pool_group;
            resolved.push((page, header, allocation));
            if pool_group != 0 {
                aligned_buckets
                    .entry((page.page_id, pool_group, allocation.generation, allocation.slot))
                    .or_default()
                    .push(idx);
            } else {
                fallback_indices.push(idx);
            }
        }
        let mut candidate_groups: Vec<(u64, u64, u64, u32, Vec<(Arc<str>, Arc<NativeDescriptorHeader>, u64)>)> =
            Vec::new();
        let mut candidate_indices: Vec<Vec<usize>> = Vec::new();
        for ((page_id, pool_group, generation, slot), indices) in aligned_buckets {
            if indices.len() >= 2 {
                let members = indices
                    .iter()
                    .map(|&idx| {
                        let (page, ref header, alloc) = resolved[idx];
                        (page.component.clone(), header.clone(), alloc.bytes as u64)
                    })
                    .collect();
                candidate_groups.push((page_id, pool_group, generation, slot, members));
                candidate_indices.push(indices);
            } else {
                fallback_indices.extend(indices);
            }
        }
        if !candidate_groups.is_empty() {
            let outcomes = {
                let mut state = local.lock();
                state.check_resource(&resource)?;
                state.try_withdraw_local_aligned_groups(&prefix, &resource, &candidate_groups)?
            };
            for (indices, withdrawn) in candidate_indices.into_iter().zip(outcomes) {
                if !withdrawn {
                    fallback_indices.extend(indices);
                }
            }
            if fallback_indices.is_empty() {
                return Ok(());
            }
        }
        let mut rows = Vec::with_capacity(fallback_indices.len());
        let mut scratch = Vec::with_capacity(64);
        let mut last_component: Option<(Arc<str>, Vec<u8>)> = None;
        for idx in fallback_indices {
            let (page, ref header, allocation) = resolved[idx];
            scratch.clear();
            scratch.push(b'[');
            if let Some((cached, bytes)) = &last_component {
                if Arc::ptr_eq(cached, &page.component) || cached.as_ref() == page.component.as_ref() {
                    scratch.extend_from_slice(bytes);
                } else {
                    let mut comp_bytes = Vec::with_capacity(page.component.len() + 2);
                    serde_json::to_writer(&mut comp_bytes, &page.component)?;
                    scratch.extend_from_slice(&comp_bytes);
                    last_component = Some((page.component.clone(), comp_bytes));
                }
            } else {
                let mut comp_bytes = Vec::with_capacity(page.component.len() + 2);
                serde_json::to_writer(&mut comp_bytes, &page.component)?;
                scratch.extend_from_slice(&comp_bytes);
                last_component = Some((page.component.clone(), comp_bytes));
            }
            scratch.extend_from_slice(b",\"");
            append_u64_decimal(&mut scratch, page.page_id);
            scratch.extend_from_slice(b"\"]");
            let mut page_key = String::with_capacity(prefix.len() + 6 + key_fragment_bytes(scratch.len()));
            page_key.push_str(&prefix);
            page_key.push_str(":page:");
            base64::encode_config_buf(&scratch, base64::URL_SAFE_NO_PAD, &mut page_key);
            rows.push((page_key, NativeDescriptor {
                header: header.clone(),
                generation: allocation.generation,
                slot: allocation.slot as u64,
                bytes: allocation.bytes as u64}));
        }
        let mut state = local.lock();
        state.check_resource(&resource)?;
        state.withdraw_native(&resource, &rows)
    }

    fn prefix(&self, page: &PageIdentity) -> Result<String> {
        page.validate()?;
        let resource=key_fragment(&serde_json::to_vec(&(&page.parameter,&page.revision,&page.schema))?);
        if let Some(domain)=&self.domain {
            return Ok(format!("{}:resource:{resource}",domain_prefix(&self.namespace,domain)));
        }
        let mut prefix=resource_scope_prefix(&self.namespace);prefix.push_str(&resource);prefix.push('}');Ok(prefix)
    }
    pub(super) fn cached_prefix(&self, page: &PageIdentity, cache: &mut HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState>) -> Result<String> {
        page.validate()?;
        let key = (page.parameter.clone(), page.revision.clone(), page.schema.clone());
        if let Some(prefix) = cache.get(&key) {
            return Ok(prefix.clone());
        }
        let prefix = self.prefix(page)?;
        cache.insert(key, prefix.clone());
        Ok(prefix)
    }
    /// Explicit consistency domain: different history/KV resources now share
    /// one Redis Cluster hash tag while retaining separate schema/policy keys.
    pub fn with_domain(url:&str,namespace:&str,domain:&str,connections:usize,timeout:Duration)->Result<Self> {
        if domain.is_empty() || domain.len()>256 {return Err(DataFlowError::Invalid("joint metadata domain".into()));}
        let mut result=Self::new(url,namespace,connections,timeout)?;result.domain=Some(domain.into());Ok(result)
    }
    pub fn resource_keys(&self, page: &PageIdentity) -> Result<Vec<String>> {
        let prefix = self.prefix(page)?;
        Ok(vec![format!("{prefix}:config"), format!("{prefix}:live")])
    }
    pub(super) fn replica_catalog_key(prefix: &str) -> String {
        format!("{prefix}:replicas")
    }
    pub(super) fn group_catalog_key(prefix: &str) -> String {
        format!("{prefix}:rgroups")
    }
    pub(super) fn group_page_key(prefix: &str, page_id: u64) -> String {
        format!("{prefix}:gpage:{page_id}")
    }
    pub(super) fn group_bucket_key(prefix: &str, page_id: u64, bucket_count: usize) -> String {
        debug_assert!(bucket_count.is_power_of_two());
        let bucket = (page_id as usize) & (bucket_count - 1);
        format!("{prefix}:gb:{bucket:x}")
    }
    fn macro_state_bucket_key(prefix: &str, macro_page_id: u64) -> String {
        let bucket = (macro_page_id as usize) & (crate::global_param::limits::MACRO_STATE_BUCKET_COUNT - 1);
        format!("{prefix}:mbckpt:{bucket:x}")
    }
    /// Optional compact Meta Server attachment (`{kv_prefix}:mbckpt:<bucket>` ->
    /// `macro_page_id -> "[end1,end2]"`). Pure idempotent `HSET`, zero Lua, zero
    /// bytes for pure Full-Attention models, zero duplication of `:page:`/`:gb:`.
    pub(crate) async fn publish_macro_state_ends(
        &self,
        kv_sample: &PageIdentity,
        items: &[(u64, Vec<u64>)],
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let prefix = self.prefix(kv_sample)?;
        if let Some(local) = self.local_state() {
            let mut guard = local.lock();
            let prefix_arc = Arc::<str>::from(prefix.as_str());
            for (macro_page_id, ends) in items {
                if ends.is_empty() {
                    continue;
                }
                let key = (prefix_arc.clone(), *macro_page_id);
                if !guard.macro_state_ends.contains_key(&key)
                    && guard.macro_state_ends.len() >= crate::global_param::limits::DEFAULT_TABLE_LIMIT
                {
                    continue;
                }
                let entry = guard
                    .macro_state_ends
                    .entry(key)
                    .or_default();
                entry.extend_from_slice(ends);
                entry.sort_unstable();
                entry.dedup();
            }
            return Ok(());
        }
        let mut by_bucket: std::collections::BTreeMap<String, Vec<(u64, Vec<u64>)>> =
            std::collections::BTreeMap::new();
        for (macro_page_id, ends) in items {
            if ends.is_empty() {
                continue;
            }
            let mut sorted = ends.clone();
            sorted.sort_unstable();
            sorted.dedup();
            by_bucket
                .entry(Self::macro_state_bucket_key(&prefix, *macro_page_id))
                .or_default()
                .push((*macro_page_id, sorted));
        }
        if by_bucket.is_empty() {
            return Ok(());
        }
        let mut cmds = Vec::with_capacity(by_bucket.len());
        for (bkey, pairs) in by_bucket {
            let mut cmd = redis::cmd("HSET");
            cmd.arg(&bkey);
            for (pid, ends) in pairs {
                cmd.arg(pid.to_string()).arg(serde_json::to_string(&ends)?);
            }
            cmds.push(cmd);
        }
        let _ = self.run_commands(cmds).await?;
        Ok(())
    }
    pub(crate) async fn query_macro_state_ends_batch(
        &self,
        kv_sample: &PageIdentity,
        macro_page_ids: &[u64],
    ) -> Result<Vec<Vec<u64>>> {
        if macro_page_ids.is_empty() {
            return Ok(Vec::new());
        }
        if macro_page_ids.len() > crate::global_param::limits::MACRO_STATE_QUERY_MAX_BLOCKS {
            return Err(DataFlowError::Invalid("macro state query bound".into()));
        }
        let prefix = self.prefix(kv_sample)?;
        if let Some(local) = self.local_state() {
            let guard = local.lock();
            return Ok(macro_page_ids
                .iter()
                .map(|&pid| {
                    guard
                        .macro_state_ends
                        .get(&(Arc::<str>::from(prefix.as_str()), pid))
                        .cloned()
                        .unwrap_or_default()
                })
                .collect());
        }
        let mut by_bucket: std::collections::BTreeMap<String, Vec<(usize, u64)>> =
            std::collections::BTreeMap::new();
        for (idx, &pid) in macro_page_ids.iter().enumerate() {
            by_bucket
                .entry(Self::macro_state_bucket_key(&prefix, pid))
                .or_default()
                .push((idx, pid));
        }
        let mut cmds = Vec::with_capacity(by_bucket.len());
        let mut mapping = Vec::with_capacity(by_bucket.len());
        for (bkey, entries) in by_bucket {
            let mut cmd = redis::cmd("HMGET");
            cmd.arg(&bkey);
            for &(_, pid) in &entries {
                cmd.arg(pid.to_string());
            }
            cmds.push(cmd);
            mapping.push(entries);
        }
        let replies = self.run_commands(cmds).await?;
        let mut output = vec![Vec::new(); macro_page_ids.len()];
        for (entries, reply) in mapping.into_iter().zip(replies) {
            let vals: Vec<Option<String>> = redis::from_owned_redis_value(
                reply
                    .extract_error()
                    .map_err(|e| DataFlowError::Metadata(e.to_string()))?,
            )
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            for ((idx, _), raw_opt) in entries.into_iter().zip(vals) {
                if let Some(raw) = raw_opt {
                    if let Ok(ends) = serde_json::from_str::<Vec<u64>>(&raw) {
                        output[idx] = ends;
                    }
                }
            }
        }
        Ok(output)
    }
    pub(crate) async fn prune_macro_state_ends(
        &self,
        kv_sample: &PageIdentity,
        macro_page_ids: &[u64],
    ) -> Result<()> {
        if macro_page_ids.is_empty() {
            return Ok(());
        }
        let prefix = self.prefix(kv_sample)?;
        if let Some(local) = self.local_state() {
            let mut guard = local.lock();
            for &pid in macro_page_ids {
                guard
                    .macro_state_ends
                    .remove(&(Arc::<str>::from(prefix.as_str()), pid));
            }
            return Ok(());
        }
        let mut by_bucket: std::collections::BTreeMap<String, Vec<u64>> =
            std::collections::BTreeMap::new();
        for &pid in macro_page_ids {
            by_bucket
                .entry(Self::macro_state_bucket_key(&prefix, pid))
                .or_default()
                .push(pid);
        }
        let mut cmds = Vec::with_capacity(by_bucket.len());
        for (bkey, pids) in by_bucket {
            let mut cmd = redis::cmd("HDEL");
            cmd.arg(&bkey);
            for pid in pids {
                cmd.arg(pid.to_string());
            }
            cmds.push(cmd);
        }
        let _ = self.run_commands(cmds).await?;
        Ok(())
    }
    pub(super) fn remember_resource_bucket_count(&self, prefix: &str, bucket_count: usize) {
        if bucket_count == 0 {
            return;
        }
        let mut guard = self.resource_bucket_counts.write();
        if guard.len() < 4096 {
            guard.insert(prefix.to_owned(), bucket_count);
        }
    }
    pub(super) async fn effective_read_bucket_count(&self, prefix: &str) -> Result<usize> {
        let configured = self.configured_group_bucket_count();
        if configured > 0 {
            return Ok(configured);
        }
        if let Some(&cached) = self.resource_bucket_counts.read().get(prefix) {
            return Ok(cached);
        }
        if self.is_local() {
            return Ok(0);
        }
        let rgroups_key = Self::group_catalog_key(prefix);
        let mut cmd = redis::cmd("HGET");
        cmd.arg(&rgroups_key).arg("__buckets");
        let reply = self.run_commands(vec![cmd]).await?.remove(0)
            .extract_error()
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
        let maybe_raw: Option<String> = redis::from_owned_redis_value(reply)
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
        let discovered = maybe_raw
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n.is_power_of_two() && n <= (1 << 24))
            .unwrap_or(0);
        if discovered > 0 {
            self.remember_resource_bucket_count(prefix, discovered);
        }
        Ok(discovered)
    }
    pub(super) fn cached_group_catalog_for_prefix(&self, prefix: &str) -> Option<Arc<HashMap<String, Arc<GroupCatalogSpec>, ahash::RandomState>>> {
        self.group_catalog.read().get(prefix).cloned()
    }
    pub(super) fn cached_group_index_for_prefix(&self, prefix: &str) -> Option<Arc<HashMap<u64, String, ahash::RandomState>>> {
        self.group_index_catalog.read().get(prefix).cloned()
    }
    fn insert_bounded_map<K, V>(
        map: &mut HashMap<K, V, ahash::RandomState>,
        pending: Vec<(K, V)>,
        limit: usize,
    ) where
        K: Eq + std::hash::Hash,
    {
        if pending.is_empty() || limit == 0 {
            return;
        }
        let new_count = pending.iter().filter(|(k, _)| !map.contains_key(k)).count();
        if map.len().saturating_add(new_count) > limit {
            if new_count >= limit {
                map.clear();
            } else {
                let overflow = map.len() + new_count - limit;
                let evict_target = overflow.max(limit / 4).min(map.len());
                let incoming: std::collections::HashSet<&K, ahash::RandomState> =
                    pending.iter().map(|(k, _)| k).collect();
                let mut evicted = 0usize;
                map.retain(|k, _| {
                    if evicted < evict_target && !incoming.contains(k) {
                        evicted += 1;
                        false
                    } else {
                        true
                    }
                });
            }
        }
        for (k, v) in pending {
            if map.len() < limit || map.contains_key(&k) {
                map.insert(k, v);
            }
        }
    }

    pub(super) fn remember_group_indices(&self, prefix: &str, entries: impl IntoIterator<Item = (u64, String)>) {
        self.remember_group_indices_with_limit(prefix, entries, Self::CATALOG_CACHE_MAX_ENTRIES);
    }
    fn remember_group_indices_with_limit(
        &self,
        prefix: &str,
        entries: impl IntoIterator<Item = (u64, String)>,
        limit: usize,
    ) -> Arc<HashMap<u64, String, ahash::RandomState>> {
        let mut pending: Vec<(u64, String)> = entries.into_iter().collect();
        let mut guard = self.group_index_catalog.write();
        if pending.is_empty() {
            return guard
                .get(prefix)
                .cloned()
                .unwrap_or_else(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new())));
        }
        if let Some(existing) = guard.get(prefix) {
            pending.retain(|(idx, _)| !existing.contains_key(idx));
            if pending.is_empty() {
                return existing.clone();
            }
        }
        let entry = guard.entry(prefix.to_owned())
            .or_insert_with(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new())));
        let map = Arc::make_mut(entry);
        Self::insert_bounded_map(map, pending, limit);
        entry.clone()
    }
    pub(super) async fn resolve_group_indices(&self, prefix: &str, gidxs: &[u64]) -> Result<Arc<HashMap<u64, String, ahash::RandomState>>> {
        let mut missing = Vec::new();
        {
            let guard = self.group_index_catalog.read();
            let existing = guard.get(prefix);
            for &gidx in gidxs {
                if !existing.is_some_and(|m| m.contains_key(&gidx)) && !missing.contains(&gidx) {
                    missing.push(gidx);
                }
            }
            if missing.is_empty() {
                if let Some(map) = existing {
                    return Ok(map.clone());
                }
            }
        }
        if !missing.is_empty() && !self.is_local() {
            let rgroups_key = Self::group_catalog_key(prefix);
            let mut cmd = redis::cmd("HMGET");
            cmd.arg(&rgroups_key);
            for gidx in &missing {
                cmd.arg(format!("ig:{gidx}"));
            }
            let reply = self.run_commands(vec![cmd]).await?.remove(0)
                .extract_error()
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            let vals: Vec<Option<String>> = redis::from_owned_redis_value(reply)
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            if vals.len() != missing.len() {
                return Err(DataFlowError::Metadata("group index catalog HMGET coverage mismatch".into()));
            }
            let mut to_cache = Vec::with_capacity(missing.len());
            for (gidx, maybe_gid) in missing.into_iter().zip(vals) {
                if let Some(gid) = maybe_gid {
                    to_cache.push((gidx, gid));
                }
            }
            let mut snapshot = self.remember_group_indices_with_limit(
                prefix,
                to_cache.iter().cloned(),
                Self::CATALOG_CACHE_MAX_ENTRIES,
            );
            if to_cache.iter().any(|(gidx, _)| !snapshot.contains_key(gidx)) {
                let map = Arc::make_mut(&mut snapshot);
                for (gidx, gid) in to_cache {
                    map.insert(gidx, gid);
                }
            }
            return Ok(snapshot);
        }
        Ok(self.cached_group_index_for_prefix(prefix)
            .unwrap_or_else(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new()))))
    }
    /// Maximum cached entries per resource in `group_catalog`, `group_index_catalog`,
    /// `registered_groups`, and `replica_catalog` (sized for 4,000+ node clusters
    /// with ~10 aligned pool groups per node).
    const CATALOG_CACHE_MAX_ENTRIES: usize = 65_536;
    pub(super) fn remember_group_specs(&self, prefix: &str, specs: impl IntoIterator<Item = Arc<GroupCatalogSpec>>) {
        self.remember_group_specs_with_limit(prefix, specs, Self::CATALOG_CACHE_MAX_ENTRIES);
    }
    fn remember_group_specs_with_limit(
        &self,
        prefix: &str,
        specs: impl IntoIterator<Item = Arc<GroupCatalogSpec>>,
        limit: usize,
    ) -> Arc<HashMap<String, Arc<GroupCatalogSpec>, ahash::RandomState>> {
        let mut pending: Vec<Arc<GroupCatalogSpec>> = specs.into_iter().collect();
        let mut guard = self.group_catalog.write();
        if pending.is_empty() {
            return guard
                .get(prefix)
                .cloned()
                .unwrap_or_else(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new())));
        }
        if let Some(existing) = guard.get(prefix) {
            pending.retain(|spec| !existing.contains_key(spec.gid.as_ref()));
            if pending.is_empty() {
                return existing.clone();
            }
        }
        let entry = guard.entry(prefix.to_owned())
            .or_insert_with(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new())));
        let map = Arc::make_mut(entry);
        let pairs = pending.into_iter().map(|spec| (spec.gid.to_string(), spec)).collect();
        Self::insert_bounded_map(map, pairs, limit);
        entry.clone()
    }
    pub(super) fn is_group_registered(&self, prefix: &str, gid: &str) -> bool {
        self.registered_groups.read().contains(&(prefix.to_owned(), Arc::<str>::from(gid)))
    }
    pub(super) fn mark_groups_registered(&self, prefix: &str, gids: impl IntoIterator<Item = Arc<str>>) {
        let incoming: Vec<(String, Arc<str>)> = gids.into_iter().map(|gid| (prefix.to_owned(), gid)).collect();
        if incoming.is_empty() {
            return;
        }
        let mut guard = self.registered_groups.write();
        if guard.len().saturating_add(incoming.len()) > Self::CATALOG_CACHE_MAX_ENTRIES {
            guard.clear();
        }
        for key in incoming.into_iter().take(Self::CATALOG_CACHE_MAX_ENTRIES) {
            guard.insert(key);
        }
    }
    pub(super) async fn resolve_group_catalog_ids(&self, prefix: &str, gids: &[String]) -> Result<Arc<HashMap<String, Arc<GroupCatalogSpec>, ahash::RandomState>>> {
        let mut missing = Vec::new();
        {
            let guard = self.group_catalog.read();
            let existing = guard.get(prefix);
            for gid in gids {
                if !existing.is_some_and(|m| m.contains_key(gid)) && !missing.contains(gid) {
                    missing.push(gid.clone());
                }
            }
            if missing.is_empty() {
                if let Some(map) = existing {
                    return Ok(map.clone());
                }
            }
        }
        if !missing.is_empty() && !self.is_local() {
            let rgroups_key = Self::group_catalog_key(prefix);
            let mut cmd = redis::cmd("HMGET");
            cmd.arg(&rgroups_key);
            for gid in &missing {
                cmd.arg(gid);
            }
            let reply = self.run_commands(vec![cmd]).await?.remove(0)
                .extract_error()
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            let vals: Vec<Option<String>> = redis::from_owned_redis_value(reply)
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            if vals.len() != missing.len() {
                return Err(DataFlowError::Metadata("group catalog HMGET coverage mismatch".into()));
            }
            let mut to_cache = Vec::with_capacity(missing.len());
            for (gid, maybe_raw) in missing.into_iter().zip(vals) {
                if let Some(raw) = maybe_raw {
                    to_cache.push(GroupCatalogSpec::parse(&gid, &raw)?);
                }
            }
            let mut snapshot = self.remember_group_specs_with_limit(
                prefix,
                to_cache.iter().cloned(),
                Self::CATALOG_CACHE_MAX_ENTRIES,
            );
            if to_cache.iter().any(|spec| !snapshot.contains_key(spec.gid.as_ref())) {
                let map = Arc::make_mut(&mut snapshot);
                for spec in to_cache {
                    map.insert(spec.gid.to_string(), spec);
                }
            }
            return Ok(snapshot);
        }
        Ok(self.cached_group_catalog_for_prefix(prefix)
            .unwrap_or_else(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new()))))
    }
    pub(super) fn cached_catalog_for_prefix(&self, prefix: &str) -> Option<Arc<HashMap<String, Arc<str>, ahash::RandomState>>> {
        self.replica_catalog.read().get(prefix).cloned()
    }
    pub(super) fn remember_catalog_entries(&self, prefix: &str, entries: impl IntoIterator<Item = (String, Arc<str>)>) {
        self.remember_catalog_entries_with_limit(prefix, entries, Self::CATALOG_CACHE_MAX_ENTRIES);
    }
    fn remember_catalog_entries_with_limit(
        &self,
        prefix: &str,
        entries: impl IntoIterator<Item = (String, Arc<str>)>,
        limit: usize,
    ) -> Arc<HashMap<String, Arc<str>, ahash::RandomState>> {
        let mut pending: Vec<(String, Arc<str>)> = entries.into_iter().collect();
        let mut guard = self.replica_catalog.write();
        if pending.is_empty() {
            return guard
                .get(prefix)
                .cloned()
                .unwrap_or_else(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new())));
        }
        if let Some(existing) = guard.get(prefix) {
            pending.retain(|(sid, _)| !existing.contains_key(sid));
            if pending.is_empty() {
                return existing.clone();
            }
        }
        let entry = guard.entry(prefix.to_owned())
            .or_insert_with(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new())));
        let map = Arc::make_mut(entry);
        Self::insert_bounded_map(map, pending, limit);
        entry.clone()
    }
    pub(super) async fn resolve_catalog_short_ids(&self, prefix: &str, short_ids: &[String]) -> Result<Arc<HashMap<String, Arc<str>, ahash::RandomState>>> {
        let mut missing = Vec::new();
        {
            let guard = self.replica_catalog.read();
            let existing = guard.get(prefix);
            for sid in short_ids {
                if !existing.is_some_and(|m| m.contains_key(sid)) && !missing.contains(sid) {
                    missing.push(sid.clone());
                }
            }
            if missing.is_empty() {
                if let Some(map) = existing {
                    return Ok(map.clone());
                }
            }
        }
        if !missing.is_empty() && !self.is_local() {
            let catalog_key = Self::replica_catalog_key(prefix);
            let mut cmd = redis::cmd("HMGET");
            cmd.arg(&catalog_key);
            for sid in &missing {
                cmd.arg(sid);
            }
            let reply = self.run_commands(vec![cmd]).await?.remove(0)
                .extract_error()
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            let vals: Vec<Option<String>> = redis::from_owned_redis_value(reply)
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            if vals.len() != missing.len() {
                return Err(DataFlowError::Metadata("replica catalog HMGET coverage mismatch".into()));
            }
            let mut to_cache = Vec::with_capacity(missing.len());
            for (sid, maybe_full) in missing.into_iter().zip(vals) {
                let full = maybe_full.ok_or_else(|| {
                    DataFlowError::Metadata(format!("missing interned replica id in catalog: {sid}"))
                })?;
                to_cache.push((sid, Arc::<str>::from(full)));
            }
            let mut snapshot = self.remember_catalog_entries_with_limit(
                prefix,
                to_cache.iter().cloned(),
                Self::CATALOG_CACHE_MAX_ENTRIES,
            );
            if to_cache.iter().any(|(sid, _)| !snapshot.contains_key(sid)) {
                let map = Arc::make_mut(&mut snapshot);
                for (sid, full) in to_cache {
                    map.insert(sid, full);
                }
            }
            return Ok(snapshot);
        }
        Ok(self.cached_catalog_for_prefix(prefix)
            .unwrap_or_else(|| Arc::new(HashMap::with_hasher(ahash::RandomState::new()))))
    }
    pub fn page_keys(&self, page: &PageIdentity) -> Result<Vec<String>> {
        let prefix = self.prefix(page)?;
        let [page,locks]=Self::page_key_pair(&prefix,page)?;
        Ok(vec![format!("{prefix}:config"),format!("{prefix}:live"),page,locks])
    }
    // The caller establishes one resource domain; every row still validates
    // its own identity. Strict transactions and relaxed announcements share
    // the same exact page/lease key projection, including repeated pages.
    fn page_key_pair(prefix:&str,page:&PageIdentity)->Result<[String;2]> {
        page.validate()?;
        let suffix=page_suffix(page)?;
        Ok([format!("{prefix}:page:{suffix}"),format!("{prefix}:locks:{suffix}")])
    }
    #[cfg(test)]
    fn directory_keys(&self, pages: &[PageIdentity]) -> Result<Vec<String>> {
        let mut prefixes = HashMap::with_hasher(ahash::RandomState::new());
        let mut encoder = PageSuffixEncoder::new();
        let mut keys = Vec::with_capacity(pages.len());
        for page in pages {
            page.validate()?;
            let resource = (&page.parameter, &page.revision, &page.schema);
            let prefix = match prefixes.entry(resource) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(self.prefix(page)?)};
            let mut key = String::with_capacity(prefix.len() + 6 + 48);
            key.push_str(prefix);
            key.push_str(":page:");
            encoder.encode_suffix_into(page, &mut key)?;
            keys.push(key);
        }
        Ok(keys)
    }
    async fn run(&self, op: &str, keys: &[String], payload: serde_json::Value) -> Result<String> {
        if let Some(local)=self.local_state() {
            let mut state=local.lock();
            match op {
                "configure"|"extend_complete_group"=>state.configure(keys.first().ok_or_else(||DataFlowError::Invalid("resource key absent".into()))?,payload,op=="extend_complete_group")?,
                "heartbeat"=>{
                    let provider=payload["provider"].as_str().ok_or_else(||DataFlowError::Invalid("provider absent".into()))?;
                    let epoch=payload["epoch"].as_str().ok_or_else(||DataFlowError::Invalid("epoch absent".into()))?;
                    state.registry.heartbeat(provider,epoch)?;
                },
                _=>return Err(DataFlowError::Invalid(format!("unexpected local resource operation: {op}")))}
            return Ok("ok".into());
        }
        let command = Self::command(op, keys, payload)?;
        self.run_prepared(op,command).await
    }
    async fn run_prepared(&self,op:&str,command:redis::Cmd)->Result<String> {
        let value = self.run_commands(vec![command]).await?.remove(0).extract_error()
            .map_err(|error| {
                if op=="withdraw" && error.kind()==redis::ErrorKind::ResponseError
                    && (error.to_string().contains("strict metadata: replica is in use")
                        || error.to_string().contains("strict metadata: retained content requires a complete replica")) {
                    DataFlowError::Busy("replica still protects a reader or retained content".into())
                } else {DataFlowError::Metadata(error.to_string())}
            })?;
        redis::from_redis_value(&value).map_err(|error| DataFlowError::Metadata(error.to_string()))
    }
    fn command(op: &str, keys: &[String], payload: impl Serialize) -> Result<redis::Cmd> {
        let payload = serde_json::to_string(&payload)?;
        Self::command_raw_payload(op, keys, &payload)
    }
    pub(super) fn command_raw_payload(op: &str, keys: &[String], payload: &str) -> Result<redis::Cmd> {
        if payload.len() > MAX_PIPELINE_BYTES || keys.iter().any(|key| key.len() > 32 * 1024) {
            return Err(DataFlowError::Invalid("metadata request exceeds safety limits".into()));
        }
        let mut command = redis::cmd("EVALSHA");
        command.arg(strict_script().get_hash()).arg(keys.len()).arg(keys).arg(op).arg(payload);
        Ok(command)
    }
    async fn run_commands(&self, commands: Vec<redis::Cmd>) -> Result<Vec<redis::Value>> {
        self.run_commands_bounded(commands, MAX_PIPELINE_BYTES).await
    }
    async fn run_commands_bounded(&self,commands:Vec<redis::Cmd>,max_single_bytes:usize)->Result<Vec<redis::Value>> {
        match &self.backend {
            MetadataBackend::Redis(pool)=>pool.run(commands,max_single_bytes).await,
            MetadataBackend::Local(_)=>Err(DataFlowError::Invalid("Redis command attempted in local metadata mode".into()))}
    }
    pub async fn configure(&self, page: &PageIdentity, mut layouts: Vec<String>, mut groups: Vec<Vec<String>>) -> Result<()> {
        layouts.sort(); for group in &mut groups { group.sort(); } groups.sort();
        self.run("configure", &self.resource_keys(page)?, json!({"layouts":layouts,"groups":groups})).await?;
        Ok(())
    }
    /// Add an explicitly validated complete TP/layout alternative. Atomic Lua
    /// preserves every existing group.
    /// This method does not infer physical coverage: callers must validate the
    /// registered LayoutSpecs of ALL ranks before declaring this group.
    pub async fn extend_complete_layout_group(&self,page:&PageIdentity,mut layouts:Vec<String>)->Result<()> {
        layouts.sort();
        if layouts.is_empty() || layouts.len()>256 || layouts.windows(2).any(|w|w[0]==w[1]) {return Err(DataFlowError::Invalid("complete layout group".into()));}
        self.run("extend_complete_group",&self.resource_keys(page)?,json!({"layouts":layouts,"groups":[layouts]})).await?;
        Ok(())
    }
    pub async fn extend_complete_layout_group_checked(&self,page:&PageIdentity,mut layouts:Vec<String>,canonical_digest:&str)->Result<()> {
        layouts.sort();
        if layouts.is_empty() || layouts.len()>256 || layouts.windows(2).any(|w|w[0]==w[1])
            || canonical_digest.len()!=64 || !canonical_digest.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {return Err(DataFlowError::Invalid("complete canonical layout group".into()));}
        self.run("extend_complete_group",&self.resource_keys(page)?,json!({"layouts":layouts,"groups":[layouts],"canonical_digest":canonical_digest})).await?;
        Ok(())
    }
    pub async fn extend_complete_model_group(&self,page:&PageIdentity,mut layouts:Vec<String>,canonical_components:&std::collections::BTreeMap<String,String>)->Result<()> {
        layouts.sort();
        if layouts.is_empty() || layouts.len()>256 || layouts.windows(2).any(|w|w[0]==w[1])
            || canonical_components.is_empty() || canonical_components.len()>256
            || canonical_components.iter().any(|(name,digest)|name.is_empty() || name.len()>512 || digest.len()!=64
                || !digest.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b))) {
            return Err(DataFlowError::Invalid("complete canonical component group".into()));
        }
        self.run("extend_complete_group",&self.resource_keys(page)?,json!({
            "layouts":layouts,"groups":[layouts],"canonical_components":canonical_components})).await?;
        Ok(())
    }
    pub async fn heartbeat(&self, page: &PageIdentity, provider: &str, epoch: u64, ttl_ms: u64) -> Result<()> {
        self.run("heartbeat", &self.resource_keys(page)?, json!({"provider":provider,"epoch":epoch.to_string(),"ttl_ms":ttl_ms})).await?;
        Ok(())
    }
    /// Call only after the physical producer/copy fence has completed.
    pub async fn publish_ready(&self, page: &PageIdentity, row: &PublishedReplica) -> Result<()> {
        self.publish_ready_batch(&[(page.clone(), row.clone())]).await
    }
    pub async fn publish_ready_batch(&self, items: &[(PageIdentity, PublishedReplica)]) -> Result<()> {
        // One logical page may contain physical shards on several providers.
        // Use the same atomic descriptor-group contract as request publication;
        // duplicate exact descriptors and cross-schema transactions still fail.
        if let Some(local)=self.local_state() {
            self.validate_publication_request(items)?;
            let (resource,rows)=self.local_rows(items.iter().cloned())?;
            let mut state=local.lock();state.check_resource(&resource)?;
            return state.publish_owned(&resource,rows,None);
        }
        if self.is_strict_testing() {
            let command = self.compact_publication_command(items, None)?;
            let value = self.run_commands(vec![command]).await?.remove(0).extract_error()
                .map_err(|error| DataFlowError::Metadata(error.to_string()))?;
            if redis::from_redis_value::<String>(&value).ok().as_deref() != Some("ok") {
                return Err(DataFlowError::Metadata("unexpected publication acknowledgement".into()));
            }
            return Ok(());
        }
        self.validate_publication_request(items)?;
        self.queue_directory(items,true).await
    }
    #[cfg(test)]
    fn publication_command(&self, items: &[(PageIdentity, PublishedReplica)]) -> Result<redis::Cmd> {
        self.publication_command_with_stage(items,None)
    }
    // Both immutable staging and ready publication share the exact page-key
    // geometry. Prefix reuse is scoped to this validated batch, not a cache.
    #[cfg(test)]
    fn publication_command_with_stage(&self, items:&[(PageIdentity,PublishedReplica)],
        staging:Option<&str>)->Result<redis::Cmd> {
        Self::validate_publication_descriptors(items)?;
        let prefix=self.prefix(&items[0].0)?;
        let mut keys=Vec::with_capacity(2+2*items.len());
        keys.push(format!("{prefix}:config"));
        keys.push(format!("{prefix}:live"));
        let mut encoder=PageSuffixEncoder::new();
        for (page,_) in items {encoder.push_key_pair(&prefix,page,&mut keys)?;}
        let rows=items.iter().map(|(_,row)|row).collect();
        match staging {
            Some(staging)=>Self::command("publish_staged",&keys,StagedPublicationRows {rows,staging}),
            None=>Self::command("publish",&keys,PublicationRows {rows})}
    }
    fn compact_publication_command(&self, items: &[(PageIdentity, PublishedReplica)],
        staging: Option<&str>) -> Result<redis::Cmd> {
        Self::validate_publication_descriptors(items)?;
        let prefix = self.prefix(&items[0].0)?;
        let mut keys = Vec::with_capacity(2 + 2 * items.len());
        keys.push(format!("{prefix}:config"));
        keys.push(format!("{prefix}:live"));
        let mut encoder = PageSuffixEncoder::new();
        let mut table = CompactWireHeaderTable::new();
        let mut rows = Vec::with_capacity(items.len());
        for (page, row) in items {
            encoder.push_key_pair(&prefix, page, &mut keys)?;
            rows.push(table.encode_row(row));
        }
        match staging {
            Some(staging) => Self::command("publish_staged", &keys, CompactStagedPublicationPayload { headers: table.headers, rows, staging }),
            None => Self::command("publish", &keys, CompactPublicationPayload { headers: table.headers, rows })}
    }
    fn compact_native_publication_command(
        &self,
        pages: &[(&PageIdentity, &ReplicaKey, &Allocation)],
        staging: Option<&str>,
        local_headers: &mut HashMap<ReplicaKey, Arc<NativeDescriptorHeader>, ahash::RandomState>,
        prefixes: &mut HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState>,
        encoder: &mut PageSuffixEncoder,
    ) -> Result<redis::Cmd> {
        let count = pages.len();
        if count == 0 || count > 256 {
            return Err(DataFlowError::Invalid("publication descriptor count".into()));
        }
        let first = pages[0].0;
        let prefix = self.cached_prefix(first, prefixes)?;
        let mut seen = HashSet::with_capacity_and_hasher(count, ahash::RandomState::new());
        let mut keys = Vec::with_capacity(2 + 2 * count);
        keys.push(format!("{prefix}:config"));
        keys.push(format!("{prefix}:live"));
        let mut resolved_headers: Vec<Arc<NativeDescriptorHeader>> = Vec::with_capacity(4);
        let mut header_by_ptr: HashMap<*const NativeDescriptorHeader, usize, ahash::RandomState> =
            HashMap::with_capacity_and_hasher(4, ahash::RandomState::new());
        let mut rows = Vec::with_capacity(count);
        for &(page, key, allocation) in pages {
            page.validate()?;
            if page.parameter != first.parameter || page.revision != first.revision || page.schema != first.schema {
                return Err(DataFlowError::Invalid("publication duplicate descriptor or different schema".into()));
            }
            PublishedReplica::validate_allocation(key, allocation)?;
            let header = self.resolve_native_header(key, local_headers)?;
            if !seen.insert((page, header.id.clone())) {
                return Err(DataFlowError::Invalid("publication duplicate descriptor or different schema".into()));
            }
            let ptr = Arc::as_ptr(&header);
            let hdr_idx = if let Some(&idx) = header_by_ptr.get(&ptr) {
                idx
            } else {
                let idx = resolved_headers.len() + 1;
                resolved_headers.push(header);
                header_by_ptr.insert(ptr, idx);
                idx
            };
            encoder.push_key_pair(&prefix, page, &mut keys)?;
            rows.push(CompactNativeRow {
                header: hdr_idx,
                generation: Decimal(allocation.generation),
                slot: Decimal(allocation.slot as u64),
                bytes: Decimal(allocation.bytes as u64)});
        }
        let headers: Vec<CompactNativeHeader<'_>> = resolved_headers.iter().map(|h| CompactNativeHeader {
            id: &h.id,
            provider: &h.provider,
            epoch: Decimal(h.epoch),
            layout: &h.layout}).collect();
        match staging {
            Some(staging) => Self::command("publish_staged", &keys, CompactStagedPublicationPayload {
                headers, rows, staging}),
            None => Self::command("publish", &keys, CompactPublicationPayload {
                headers, rows})}
    }
    /// Request transactions may publish several TP replicas for one logical
    /// page. Strict encoding and relaxed preflight share descriptor validation
    /// and the exact payload representation, without constructing unused commands.
    fn validate_publication_descriptors<R:PublicationDescriptor>(items:&[(PageIdentity,R)])->Result<()> {
        if items.is_empty() || items.len()>256 {return Err(DataFlowError::Invalid("publication descriptor count".into()));}
        let first=&items[0].0;let mut seen=HashSet::with_capacity_and_hasher(items.len(),ahash::RandomState::new());
        for (page,row) in items {
            page.validate()?;
            if page.parameter!=first.parameter || page.revision!=first.revision || page.schema!=first.schema
                || !seen.insert((page,row.descriptor_id())) {
                return Err(DataFlowError::Invalid("publication duplicate descriptor or different schema".into()));
            }
        }
        Ok(())
    }
    fn validate_publication_request<R:PublicationDescriptor>(&self,items:&[(PageIdentity,R)])->Result<()> {
        let mut prefix_cache = HashMap::with_hasher(ahash::RandomState::new());
        let mut comp_bytes_cache = HashMap::with_hasher(ahash::RandomState::new());
        self.validate_publication_request_cached(items, &mut prefix_cache, &mut comp_bytes_cache)
    }
    fn validate_publication_request_cached<R:PublicationDescriptor>(
        &self,
        items:&[(PageIdentity,R)],
        prefix_cache: &mut HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState>,
        comp_bytes_cache: &mut HashMap<Arc<str>, usize, ahash::RandomState>,
    )->Result<()> {
        Self::validate_publication_descriptors(items)?;
        let prefix = self.cached_prefix(&items[0].0, prefix_cache)?;
        for (page,_) in items {
            let component_bytes = match comp_bytes_cache.get(&page.component) {
                Some(&size) => size,
                None => {
                    let size = serialized_bytes(&page.component)?;
                    comp_bytes_cache.insert(page.component.clone(), size);
                    size
                }
            };
            let suffix_bytes=component_bytes.saturating_add(5).saturating_add(decimal_bytes(page.page_id));
            if prefix.len().saturating_add(7).saturating_add(key_fragment_bytes(suffix_bytes))>32*1024 {
                return Err(DataFlowError::Invalid("metadata request exceeds safety limits".into()));
            }
        }
        if publication_payload_bytes(items)?>MAX_PIPELINE_BYTES {
            return Err(DataFlowError::Invalid("metadata request exceeds safety limits".into()));
        }
        Ok(())
    }
    // Both publication and withdrawal use one validated resource prefix per
    // bounded transaction. Typed identity checks avoid re-encoding that prefix
    // for every page while retaining exact namespace and component isolation.
    fn validate_transaction_pages<'a>(mut pages:impl ExactSizeIterator<Item=&'a PageIdentity>)->Result<&'a PageIdentity> {
        let count=pages.len();
        if count==0 || count>256 {return Err(DataFlowError::Invalid("metadata page transaction bounds".into()));}
        let first=pages.next().unwrap();let mut seen=HashSet::with_capacity_and_hasher(count,ahash::RandomState::new());
        for page in std::iter::once(first).chain(pages) {
            page.validate()?;
            if page.parameter!=first.parameter || page.revision!=first.revision || page.schema!=first.schema || !seen.insert(page) {
                return Err(DataFlowError::Invalid("metadata transaction duplicate page or different schema".into()));
            }
        }
        Ok(first)
    }
    fn transaction_page_keys<'a>(&self,pages:impl ExactSizeIterator<Item=&'a PageIdentity>+Clone)->Result<Vec<String>> {
        let first=Self::validate_transaction_pages(pages.clone())?;let prefix=self.prefix(first)?;
        let mut keys=Vec::with_capacity(2+2*pages.len());
        keys.push(format!("{prefix}:config"));keys.push(format!("{prefix}:live"));
        let mut encoder=PageSuffixEncoder::new();
        for page in pages {
            encoder.push_key_pair(&prefix,page,&mut keys)?;
        }
        Ok(keys)
    }
    #[cfg(test)]
    fn withdrawal_command(&self,pages:&[(PageIdentity,Vec<PublishedReplica>)])->Result<redis::Cmd> {
        let keys=self.transaction_page_keys(pages.iter().map(|(page,_)|page))?;
        Self::command("withdraw",&keys,WithdrawalRows {pages:pages.iter().map(|(_,rows)|rows).collect()})
    }
    fn compact_withdrawal_command(&self, pages: &[(PageIdentity, Vec<PublishedReplica>)]) -> Result<redis::Cmd> {
        let keys = self.transaction_page_keys(pages.iter().map(|(page, _)| page))?;
        let mut table = CompactWireHeaderTable::new();
        let compact_pages: Vec<Vec<CompactWireRow<'_>>> = pages.iter()
            .map(|(_, rows)| rows.iter().map(|row| table.encode_row(row)).collect())
            .collect();
        Self::command("withdraw", &keys, CompactWithdrawalPayload {
            headers: table.headers,
            pages: compact_pages})
    }
    fn compact_native_withdrawal_command(
        &self,
        items: &[(PageIdentity, ReplicaKey, Allocation)],
    ) -> Result<redis::Cmd> {
        if items.is_empty() {
            return Err(DataFlowError::Invalid("withdrawal batch must have 1..256 pages".into()));
        }
        let first = &items[0].0;
        first.validate()?;
        let prefix = self.prefix(first)?;
        let mut local_headers = HashMap::with_hasher(ahash::RandomState::new());
        let mut resolved_headers: Vec<Arc<NativeDescriptorHeader>> = Vec::with_capacity(4);
        let mut header_by_ptr: HashMap<*const NativeDescriptorHeader, usize, ahash::RandomState> =
            HashMap::with_capacity_and_hasher(4, ahash::RandomState::new());
        let mut page_positions: HashMap<&PageIdentity, usize, ahash::RandomState> =
            HashMap::with_capacity_and_hasher(items.len(), ahash::RandomState::new());
        let mut ordered_pages: Vec<&PageIdentity> = Vec::with_capacity(items.len());
        let mut compact_pages: Vec<Vec<CompactNativeRow>> = Vec::with_capacity(items.len());
        for (page, key, allocation) in items {
            page.validate()?;
            if page.parameter != first.parameter || page.revision != first.revision || page.schema != first.schema {
                return Err(DataFlowError::Invalid("metadata transaction duplicate page or different schema".into()));
            }
            PublishedReplica::validate_allocation(key, allocation)?;
            let header = self.resolve_native_header(key, &mut local_headers)?;
            let ptr = Arc::as_ptr(&header);
            let hdr_idx = if let Some(&idx) = header_by_ptr.get(&ptr) {
                idx
            } else {
                let idx = resolved_headers.len() + 1;
                resolved_headers.push(header);
                header_by_ptr.insert(ptr, idx);
                idx
            };
            let pos = if let Some(&pos) = page_positions.get(page) {
                pos
            } else {
                let pos = ordered_pages.len();
                if pos >= 256 {
                    return Err(DataFlowError::Invalid("withdrawal batch must have 1..256 pages".into()));
                }
                page_positions.insert(page, pos);
                ordered_pages.push(page);
                compact_pages.push(Vec::with_capacity(1));
                pos
            };
            compact_pages[pos].push(CompactNativeRow {
                header: hdr_idx,
                generation: Decimal(allocation.generation),
                slot: Decimal(allocation.slot as u64),
                bytes: Decimal(allocation.bytes as u64)});
        }
        let mut keys = Vec::with_capacity(2 + 2 * ordered_pages.len());
        keys.push(format!("{prefix}:config"));
        keys.push(format!("{prefix}:live"));
        let mut encoder = PageSuffixEncoder::new();
        for page in ordered_pages {
            encoder.push_key_pair(&prefix, page, &mut keys)?;
        }
        let headers: Vec<CompactNativeHeader<'_>> = resolved_headers.iter().map(|h| CompactNativeHeader {
            id: &h.id,
            provider: &h.provider,
            epoch: Decimal(h.epoch),
            layout: &h.layout}).collect();
        Self::command("withdraw", &keys, CompactWithdrawalPayload {
            headers,
            pages: compact_pages})
    }
    pub async fn withdraw_batch(&self, pages: &[(PageIdentity, Vec<PublishedReplica>)]) -> Result<()> {
        self.withdraw_batch_inner(pages).await
    }
    fn withdraw_local_rows(&self,local:&Mutex<local_backend::LocalState>,items:Vec<(PageIdentity,PublishedReplica)>)->Result<()> {
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let started=trace.then(Instant::now);
        let (resource,rows)=self.local_rows(items)?;
        let keyed=trace.then(Instant::now);
        let mut state=local.lock();
        let locked=trace.then(Instant::now);
        let result=state.check_resource(&resource).and_then(|_|state.withdraw(&resource,&rows));
        drop(state);
        if let Some(started)=started {
            eprintln!("[detail.mm.local.withdraw] rows={} keys_ms={:.3} lock_ms={:.3} transaction_ms={:.3}",
                rows.len(),keyed.unwrap().duration_since(started).as_secs_f64()*1000.0,
                locked.unwrap().duration_since(keyed.unwrap()).as_secs_f64()*1000.0,
                locked.unwrap().elapsed().as_secs_f64()*1000.0);
        }
        result
    }
    async fn withdraw_batch_inner(&self, pages: &[(PageIdentity, Vec<PublishedReplica>)]) -> Result<()> {
        if pages.is_empty() || pages.len() > 256 { return Err(DataFlowError::Invalid("withdrawal batch must have 1..256 pages".into())); }
        if let Some(local)=self.local_state() {
            Self::validate_transaction_pages(pages.iter().map(|(page,_)|page))?;
            let rows=pages.iter().flat_map(|(p,rows)|rows.iter().map(move |r|(p.clone(),r.clone()))).collect();
            return self.withdraw_local_rows(local,rows);
        }
        if self.is_strict_testing() {
            self.run_prepared("withdraw", self.compact_withdrawal_command(pages)?).await?;
            return Ok(());
        }
        Self::validate_transaction_pages(pages.iter().map(|(page,_)|page))?;
        let items=pages.iter().flat_map(|(p,rows)|rows.iter().map(move |r|(p.clone(),r.clone()))).collect::<Vec<_>>();
        self.queue_directory(&items,false).await
    }
}
#[async_trait::async_trait]
impl ReplicaMetadata for RedisMetadata {
    async fn typed_layouts(&self,queries:&[(PageIdentity,String)])->Result<Vec<Option<crate::core::layout::LayoutSpec>>> {
        RedisMetadata::typed_layouts(self,queries).await
    }
    fn independent_publication(&self)->bool {!self.is_strict_testing()}
    fn has_remote_handoff(&self)->bool {self.local_session_publication()}
    fn retain_request_pages(&self,scope:&Arc<crate::lifecycle::RequestScope>,store:&Arc<crate::global_param::replicas::ReplicaStore>,pages:&[PageIdentity])->Result<()> {
        self.note_request_pages(scope,store,pages)
    }
    fn retain_request_pages_lazy(&self,scope:&Arc<crate::lifecycle::RequestScope>,store:&Arc<crate::global_param::replicas::ReplicaStore>,
        page_count:usize,pages:&mut dyn FnMut()->Vec<PageIdentity>)->Result<()> {
        self.note_request_pages_lazy(scope,store,page_count,pages)
    }
    fn retain_request_pages_compact(
        &self,
        scope:&Arc<crate::lifecycle::RequestScope>,
        store:&Arc<crate::global_param::replicas::ReplicaStore>,
        templates:&[PageIdentity],
        ids:&[u64],
        ids_unique:bool,
        resolved:&mut dyn FnMut(usize,usize)->Option<crate::global_param::replicas::ResolvedPageHandle>,
    )->Result<()> {
        self.note_request_pages_compact(scope,store,templates,ids,ids_unique,resolved)
    }

    async fn publish_staged_requests(&self,requests:&[Publication],nonce:&str)->Result<Vec<Result<()>>> {
        let views=requests.iter().map(PublicationView::from).collect::<Vec<_>>();self.publish_staged_views(&views,nonce).await
    }
    async fn publish_staged_views(&self,requests:&[PublicationView<'_>],nonce:&str)->Result<Vec<Result<()>>> {
        if requests.is_empty() || requests.len()>256 || nonce.len()!=32 || !nonce.bytes().all(|b|b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
            return Err(DataFlowError::Invalid("staging publication bounds".into()));
        }
        if let Some(local)=self.local_state() {
            let mut headers=HashMap::with_hasher(ahash::RandomState::new());
            let mut prefixes: HashMap<(Arc<str>, Arc<str>, Arc<str>), (String, String), ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::new());
            let prepared=requests.iter().map(|request| {
                let ref_view = super::PublicationRefView::from(request);
                self.prepare_local_native_publication_view(&ref_view.pages,&mut headers,&mut prefixes)
            }).collect::<Result<Vec<_>>>()?;
            let mut outcomes=Vec::with_capacity(requests.len());
            let mut state=local.lock();
            for (resource,rows) in prepared {
                outcomes.push(state.check_resource(&resource).and_then(|_|state.publish_native_owned(&resource,rows,Some(nonce))));
            }
            return Ok(outcomes);
        }
        let mut local_headers = HashMap::with_hasher(ahash::RandomState::new());
        let mut prefixes = HashMap::with_hasher(ahash::RandomState::new());
        let mut encoder = PageSuffixEncoder::new();
        let commands=requests.iter().map(|request| {
            let ref_view = super::PublicationRefView::from(request);
            self.compact_native_publication_command(&ref_view.pages,Some(nonce),&mut local_headers,&mut prefixes,&mut encoder)
        }).collect::<Result<Vec<_>>>()?;
        self.run_commands(commands).await.map(|values|values.into_iter().map(|value|value.extract_error()
            .and_then(redis::from_owned_redis_value::<String>).map_err(|e|DataFlowError::Metadata(e.to_string()))
            .and_then(|reply|if reply=="ok" {Ok(())} else {Err(DataFlowError::Metadata("staging publication acknowledgement".into()))})).collect())
    }
    async fn discard_failed_publication(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
        if rows.is_empty() || rows.len()>256 {return Err(DataFlowError::Invalid("failed-publication discard bound".into()));}
        if let Some(local)=self.local_state() {
            let (resource,rows)=self.local_rows(describe_batch(rows)?)?;
            local.lock().revoke(&resource,&rows,None)?;return Ok(());
        }
        let mut keys=self.resource_keys(&rows[0].0)?;let domain=keys.clone();let mut values=Vec::new();
        for (page,key,allocation) in rows {
            if self.resource_keys(page)?!=domain {return Err(DataFlowError::Invalid("failed-publication discard resource".into()));}
            keys.extend_from_slice(&self.page_keys(page)?[2..]);values.push(PublishedReplica::from_allocation(key,allocation)?);
        }
        if self.is_strict_testing() {
            let raw=self.run("discard_failed",&keys,json!({"rows":values})).await?;
            let flags:Vec<bool>=serde_json::from_str(&raw)?;
            if flags.len()!=rows.len() || flags.iter().any(|removed|!*removed) {
                return Err(DataFlowError::Metadata("failed-publication discard acknowledgement".into()));
            }
            return Ok(());
        }
        let items=rows.iter().zip(values).map(|((page,_,_),row)|(page.clone(),row)).collect::<Vec<_>>();
        self.discard_failed_directory(&items).await
    }
    async fn withdraw_staged_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],nonce:&str)->Result<Vec<super::StageWithdrawal>> {
        if rows.is_empty() || rows.len()>256 {return Err(DataFlowError::Invalid("staging withdrawal bound".into()));}
        if let Some(local)=self.local_state() {
            let (resource,rows)=self.local_rows(describe_batch(rows)?)?;
            return local.lock().revoke(&resource,&rows,Some(nonce)).map(|flags|flags.into_iter().map(|removed|if removed {super::StageWithdrawal::Withdrawn}else{super::StageWithdrawal::Promoted}).collect());
        }
        let mut keys=self.resource_keys(&rows[0].0)?;let domain=keys.clone();let mut values=Vec::new();
        for (page,key,allocation) in rows {if self.resource_keys(page)?!=domain {return Err(DataFlowError::Invalid("staging withdrawal resource".into()));}
            keys.extend_from_slice(&self.page_keys(page)?[2..]);values.push(PublishedReplica::from_allocation(key,allocation)?);}
        let raw=self.run("withdraw_staged",&keys,json!({"rows":values,"staging":nonce})).await?;
        let flags:Vec<bool>=serde_json::from_str(&raw)?;
        if flags.len()!=rows.len() {return Err(DataFlowError::Metadata("staging withdrawal response coverage".into()));}
        Ok(flags.into_iter().map(|removed|if removed {super::StageWithdrawal::Withdrawn}else{super::StageWithdrawal::Promoted}).collect())
    }
    async fn publish_requests(&self,requests:&[Publication])->Result<Vec<Result<()>>> {
        let views=requests.iter().map(PublicationView::from).collect::<Vec<_>>();self.publish_views(&views).await
    }
    async fn publish_views(&self, requests: &[PublicationView<'_>]) -> Result<Vec<Result<()>>> {
        let refs: Vec<super::PublicationRefView<'_>> = requests.iter().map(super::PublicationRefView::from).collect();
        self.publish_ref_views(&refs).await
    }
    async fn publish_ref_views(&self, requests: &[super::PublicationRefView<'_>]) -> Result<Vec<Result<()>>> {
        if requests.is_empty() || requests.len() > 256 { return Err(DataFlowError::Invalid("publication request count".into())); }
        if let Some(local)=self.local_state() {
            let mut headers=HashMap::with_hasher(ahash::RandomState::new());
            let mut prefixes: HashMap<(Arc<str>, Arc<str>, Arc<str>), (String, String), ahash::RandomState>=HashMap::with_hasher(ahash::RandomState::new());
            let mut outcomes=Vec::with_capacity(requests.len());
            for request in requests {
                let grouped_result = (|| -> Result<Option<(String, String, Vec<(u64, u64, u64, u32, Vec<(Arc<str>, Arc<NativeDescriptorHeader>, u64)>)>)>> {
                    if request.pages.len() < 2 || request.pages.len() > 256 {
                        return Ok(None);
                    }
                    let (first_page, first_key, first_alloc) = request.pages[0];
                    first_page.validate()?;
                    PublishedReplica::validate_allocation(first_key, first_alloc)?;
                    let first_header = self.resolve_native_header(first_key, &mut headers)?;
                    if first_header.pool_group == 0 {
                        return Ok(None);
                    }
                    let pkey = (first_page.parameter.clone(), first_page.revision.clone(), first_page.schema.clone());
                    let (prefix, resource) = match prefixes.get(&pkey) {
                        Some((cached_prefix, cached_resource)) => (cached_prefix.clone(), cached_resource.clone()),
                        None => {
                            let resolved_prefix = self.prefix(first_page)?;
                            let resolved_resource = format!("{resolved_prefix}:config");
                            prefixes.insert(pkey, (resolved_prefix.clone(), resolved_resource.clone()));
                            (resolved_prefix, resolved_resource)
                        }
                    };
                    let mut bucket_index: HashMap<(u64, u64, u64, u32), usize, ahash::RandomState> =
                        HashMap::with_hasher(ahash::RandomState::new());
                    let mut buckets: Vec<(u64, u64, u64, u32, Vec<(Arc<str>, Arc<NativeDescriptorHeader>, u64)>)> =
                        Vec::with_capacity(4);
                    bucket_index.insert((first_page.page_id, first_header.pool_group, first_alloc.generation, first_alloc.slot), 0);
                    buckets.push((
                        first_page.page_id,
                        first_header.pool_group,
                        first_alloc.generation,
                        first_alloc.slot,
                        vec![(first_page.component.clone(), first_header, first_alloc.bytes as u64)],
                    ));
                    for &(page, key, alloc) in &request.pages[1..] {
                        page.validate()?;
                        if page.parameter != first_page.parameter
                            || page.revision != first_page.revision
                            || page.schema != first_page.schema
                        {
                            return Err(DataFlowError::Invalid("publication duplicate descriptor or different schema".into()));
                        }
                        PublishedReplica::validate_allocation(key, alloc)?;
                        let header = self.resolve_native_header(key, &mut headers)?;
                        if header.pool_group == 0 {
                            return Ok(None);
                        }
                        let bucket_key = (page.page_id, header.pool_group, alloc.generation, alloc.slot);
                        if let Some(&position) = bucket_index.get(&bucket_key) {
                            buckets[position].4.push((page.component.clone(), header, alloc.bytes as u64));
                        } else {
                            let position = buckets.len();
                            bucket_index.insert(bucket_key, position);
                            buckets.push((
                                page.page_id,
                                header.pool_group,
                                alloc.generation,
                                alloc.slot,
                                vec![(page.component.clone(), header, alloc.bytes as u64)],
                            ));
                        }
                    }
                    if buckets.iter().any(|(_, _, _, _, members)| members.len() < 2) {
                        return Ok(None);
                    }
                    Ok(Some((prefix, resource, buckets)))
                })();
                match grouped_result {
                    Ok(Some((prefix, resource, buckets))) => {
                        let res = {
                            let mut state = local.lock();
                            state.check_resource(&resource).and_then(|_| {
                                state.try_publish_local_aligned_groups(
                                    &prefix, &resource, buckets,
                                )
                            })
                        };
                        match res {
                            Ok(true) => {
                                outcomes.push(Ok(()));
                                continue;
                            }
                            Err(err) => {
                                outcomes.push(Err(err));
                                continue;
                            }
                            Ok(false) => {}
                        }
                    }
                    Err(err) => {
                        outcomes.push(Err(err));
                        continue;
                    }
                    Ok(None) => {}
                }
                let prepared = self.prepare_local_native_publication_view(&request.pages, &mut headers, &mut prefixes);
                let mut state = local.lock();
                outcomes.push(prepared.and_then(|(resource, rows)| {
                    state.check_resource(&resource)?;
                    state.publish_native_owned(&resource, rows, None)
                }));
            }
            return Ok(outcomes);
        }
        if self.is_strict_testing() {
            let mut commands = Vec::with_capacity(requests.len());
            let mut positions = Vec::new();
            let mut strict_headers=HashMap::with_hasher(ahash::RandomState::new());
            let mut strict_prefixes=HashMap::with_hasher(ahash::RandomState::new());
            let mut strict_encoder=PageSuffixEncoder::new();
            let mut results: Vec<Option<Result<()>>> = (0..requests.len()).map(|_| None).collect();
            for (index, request) in requests.iter().enumerate() {
                match self.compact_native_publication_command(&request.pages, None, &mut strict_headers, &mut strict_prefixes, &mut strict_encoder) {
                    Ok(command) => { positions.push(index); commands.push(command); }
                    Err(error) => results[index] = Some(Err(error)),
                }
            }
            if !commands.is_empty() {
                match self.run_commands(commands).await {
                    Ok(values) if values.len() == positions.len() => {
                        for (index, value) in positions.into_iter().zip(values) {
                            results[index] = Some(value.extract_error().and_then(redis::from_owned_redis_value::<String>)
                                .map_err(|error| DataFlowError::Metadata(error.to_string())).and_then(|reply|
                                    if reply == "ok" { Ok(()) } else { Err(DataFlowError::Metadata("unexpected publication acknowledgement".into())) }));
                        }
                    }
                    result => {
                        let reason = result.err().map_or_else(|| "invalid reply count".into(), |error| error.to_string());
                        for index in positions { results[index] = Some(Err(DataFlowError::Metadata(reason.clone()))); }
                    }
                }
            }
            return Ok(results.into_iter().map(Option::unwrap).collect());
        }
        let mut descriptor_headers=HashMap::with_hasher(ahash::RandomState::new());
        let mut prefix_cache: HashMap<(Arc<str>, Arc<str>, Arc<str>), String, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let mut comp_bytes_cache: HashMap<Arc<str>, usize, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let trace=crate::util::ttft_diagnostics_enabled();
        let wave_started=trace.then(std::time::Instant::now);
        let total_capacity: usize = requests.iter().map(|r| r.pages.len()).sum();
        let mut results=Vec::with_capacity(requests.len());
        let mut batched_rows=Vec::with_capacity(total_capacity);
        let mut batched_indices=Vec::with_capacity(requests.len());
        for (index, request) in requests.iter().enumerate() {
            let prepared=(||->Result<Vec<(PageIdentity,DirectoryDescriptor)>> {
                let mut rows=Vec::with_capacity(request.pages.len());
                for &(page,key,allocation) in &request.pages {
                    PublishedReplica::validate_allocation(key,allocation)?;
                    let header=self.resolve_native_header(key,&mut descriptor_headers)?;
                    rows.push((page.clone(),DirectoryDescriptor::Native(NativeDescriptor {
                        header,generation:allocation.generation,slot:allocation.slot.into(),bytes:allocation.bytes as u64})));
                }
                self.validate_publication_request_cached(&rows, &mut prefix_cache, &mut comp_bytes_cache)?;
                Ok(rows)
            })();
            match prepared {
                Ok(rows)=>{
                    batched_rows.extend(rows);
                    batched_indices.push(index);
                    results.push(Ok(()));
                }
                Err(error)=>results.push(Err(error))}
        }
        if let Some(started)=wave_started {
            if !batched_rows.is_empty() {
                eprintln!("[ttft.v2.publication.enqueue] chunks={} rows={} prepare_ms={:.3}",batched_indices.len(),batched_rows.len(),started.elapsed().as_secs_f64()*1000.0);
            }
        }
        if !batched_rows.is_empty() {
            if let Err(error)=self.queue_directory_owned(batched_rows,true).await {
                let reason=error.to_string();
                for index in batched_indices {results[index]=Err(DataFlowError::Metadata(reason.clone()));}
            }
        }
        Ok(results)
    }
    async fn publish_batch(&self, items: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
        if let Some(local) = self.local_state() {
            let rows = describe_batch(items)?;
            self.validate_publication_request(&rows)?;
            let (resource, local_rows) = self.local_rows(rows)?;
            let mut state = local.lock();
            state.check_resource(&resource)?;
            return state.publish_owned(&resource, local_rows, None);
        }
        if self.is_strict_testing() {
            let rows = describe_batch(items)?;
            return self.publish_ready_batch(&rows).await;
        }
        let mut headers = HashMap::with_hasher(ahash::RandomState::new());
        let mut rows = Vec::with_capacity(items.len());
        for (page, key, allocation) in items {
            PublishedReplica::validate_allocation(key, allocation)?;
            let header = self.resolve_native_header(key, &mut headers)?;
            rows.push((page.clone(), DirectoryDescriptor::Native(NativeDescriptor {
                header,
                generation: allocation.generation,
                slot: allocation.slot.into(),
                bytes: allocation.bytes as u64,
            })));
        }
        self.validate_publication_request(&rows)?;
        self.queue_directory_owned(rows, true).await
    }
    async fn publish(&self, page: &PageIdentity, key: &ReplicaKey, allocation: &Allocation) -> Result<()> {
        <Self as ReplicaMetadata>::publish_batch(self, &[(page.clone(), key.clone(), allocation.clone())]).await
    }
    async fn withdraw(&self, page: &PageIdentity, key: &ReplicaKey, allocation: &Allocation) -> Result<()> {
        <Self as ReplicaMetadata>::withdraw_batch(self, &[(page.clone(), key.clone(), allocation.clone())]).await
    }
    async fn withdraw_batch(&self, items: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
        if let Some(local)=self.local_state() {
            return self.withdraw_local_native(local,items);
        }
        if self.is_strict_testing() {
            let command = self.compact_native_withdrawal_command(items)?;
            self.run_prepared("withdraw", command).await?;
            return Ok(());
        }
        let refs: Vec<(&PageIdentity, &ReplicaKey, &Allocation)> = items.iter().map(|(page, key, alloc)| (page, key, alloc)).collect();
        self.withdraw_relaxed_refs(&refs).await
    }
    async fn withdraw_shared_batch(
        &self,
        items: &[(PageIdentity, Arc<ReplicaKey>, Arc<Allocation>)],
    ) -> Result<()> {
        if let Some(local) = self.local_state() {
            let refs: Vec<(&PageIdentity, &ReplicaKey, &Allocation)> =
                items.iter().map(|(page, key, alloc)| (page, key.as_ref(), alloc.as_ref())).collect();
            return self.withdraw_local_native_refs(local, &refs);
        }
        if self.is_strict_testing() {
            let owned: Vec<(PageIdentity, ReplicaKey, Allocation)> = items
                .iter()
                .map(|(page, key, alloc)| (page.clone(), key.as_ref().clone(), alloc.as_ref().clone()))
                .collect();
            let command = self.compact_native_withdrawal_command(&owned)?;
            self.run_prepared("withdraw", command).await?;
            return Ok(());
        }
        let refs: Vec<(&PageIdentity, &ReplicaKey, &Allocation)> =
            items.iter().map(|(page, key, alloc)| (page, key.as_ref(), alloc.as_ref())).collect();
        self.withdraw_relaxed_refs(&refs).await
    }
}
impl RedisMetadata {
    async fn withdraw_relaxed_refs(&self, items: &[(&PageIdentity, &ReplicaKey, &Allocation)]) -> Result<()> {
        if items.is_empty() || items.len() > crate::global_param::limits::DEFAULT_INVENTORY_LIMIT {
            return Err(DataFlowError::Invalid("withdrawal batch exceeds eviction row bound".into()));
        }
        let first=items[0].0;
        let mut headers=HashMap::with_hasher(ahash::RandomState::new());
        let mut rows=Vec::with_capacity(items.len());
        let mut seen=HashSet::with_capacity_and_hasher(items.len(),ahash::RandomState::new());
        for &(page,key,allocation) in items {
            page.validate()?;
            if page.parameter!=first.parameter || page.revision!=first.revision || page.schema!=first.schema {
                return Err(DataFlowError::Invalid("metadata transaction crosses resources".into()));
            }
            PublishedReplica::validate_allocation(key,allocation)?;
            let header=self.resolve_native_header(key,&mut headers)?;
            if !seen.insert((page,header.id.clone())) {
                return Err(DataFlowError::Invalid("duplicate withdrawal page descriptor".into()));
            }
            rows.push((page.clone(),DirectoryDescriptor::Native(NativeDescriptor {
                header,
                generation:allocation.generation,
                slot:allocation.slot.into(),
                bytes:allocation.bytes as u64})));
        }
        self.queue_directory_owned(rows,false).await
    }
}
fn page_suffix(page: &PageIdentity) -> Result<String> {
    let mut out = String::with_capacity(48);
    PageSuffixEncoder::new().encode_suffix_into(page, &mut out)?;
    Ok(out)
}
fn append_u64_decimal(out: &mut Vec<u8>, mut value: u64) {
    if value == 0 {
        out.push(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    while value > 0 {
        pos -= 1;
        buf[pos] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    out.extend_from_slice(&buf[pos..]);
}
// Exact reversible identities, with no hash/truncation or second index.
// URL-safe unpadded fragments contain no Redis glob/tag/field delimiters.
pub(super) fn is_short_replica_id(id: &str) -> bool {
    id.len() == 18 && id.starts_with("r_") && id.as_bytes()[2..].iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
pub(super) fn is_group_replica_id(id: &str) -> bool {
    id.len() == 18 && id.starts_with("g_") && id.as_bytes()[2..].iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
pub(super) fn parse_group_gen_slot(raw: &str) -> Option<(&str, &str)> {
    let inner = raw.strip_prefix("[\"")?.strip_suffix("\"]")?;
    let (gen, slot) = inner.split_once("\",\"")?;
    if gen.is_empty() || slot.is_empty() { return None; }
    Some((gen, slot))
}
pub(super) fn decode_uvarint_slice(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let byte = buf[*pos];
        *pos += 1;
        if shift >= 64 || (shift == 63 && byte > 1) {
            return None;
        }
        result |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}
pub(super) fn decode_packed_group_replicas(raw: &[u8]) -> Result<Vec<(u64, u64, u64)>> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < raw.len() {
        let gidx = decode_uvarint_slice(raw, &mut pos)
            .ok_or_else(|| DataFlowError::Metadata("corrupt packed group gidx".into()))?;
        let gen = decode_uvarint_slice(raw, &mut pos)
            .ok_or_else(|| DataFlowError::Metadata("corrupt packed group generation".into()))?;
        let slot = decode_uvarint_slice(raw, &mut pos)
            .ok_or_else(|| DataFlowError::Metadata("corrupt packed group slot".into()))?;
        out.push((gidx, gen, slot));
    }
    Ok(out)
}
fn key_fragment(bytes:&[u8])->String {base64::encode_config(bytes,base64::URL_SAFE_NO_PAD)}
fn decode_key_fragment(value:&str)->Option<Vec<u8>> {
    let bytes=base64::decode_config(value,base64::URL_SAFE_NO_PAD).ok()?;
    (key_fragment(&bytes)==value).then_some(bytes)
}
fn key_fragment_bytes(bytes:usize)->usize {
    (bytes/3).saturating_mul(4).saturating_add(match bytes%3 {0=>0,1=>2,_=>3})
}
fn resource_scope_prefix(namespace:&str)->String {format!("dfv2:{{r:{}:",key_fragment(namespace.as_bytes()))}
fn domain_prefix(namespace:&str,domain:&str)->String {
    format!("dfv2:{{d:{}:{}}}",key_fragment(namespace.as_bytes()),key_fragment(domain.as_bytes()))
}
/// Return the URL-safe base64 key fragment shared by every Redis key under `namespace`.
pub fn namespace_key_fragment(namespace: &str) -> String {
    key_fragment(namespace.as_bytes())
}
/// Return Redis SCAN glob patterns covering every key under a Data Flow
/// metadata `namespace`, including session-publication companion keys
/// (`state:`, `events:`, `revision:`, `event-bytes:`, `route:`, `stored-revision:`, `index:`).
pub fn namespace_scan_patterns(namespace: &str, domain: Option<&str>) -> Vec<String> {
    let effective_domain = domain.unwrap_or(namespace);
    let bases = [
        format!("{}:*", domain_prefix(namespace, effective_domain)),
        format!("{}:*", domain_prefix(namespace, "__mm_registry")),
        format!("{}*", resource_scope_prefix(namespace)),
    ];
    let companions = [
        "state:",
        "events:",
        "revision:",
        "event-bytes:",
        "route:",
        "stored-revision:",
        "index:",
    ];
    let mut patterns = Vec::with_capacity(bases.len() * (1 + companions.len()));
    for base in bases {
        patterns.push(base.clone());
        for prefix in companions {
            patterns.push(format!("{prefix}{base}"));
        }
    }
    patterns.sort();
    patterns.dedup();
    patterns
}

/// Return Redis SCAN glob patterns covering ONLY dynamic per-release keys
/// (`:v:{scope}:*` registry/session keys and `:checkpoint:v:{scope}:*` +
/// companion state/event/revision/route keys), leaving shared static KV prefix
/// directories untouched when another active version shares `namespace`.
pub fn session_scope_scan_patterns(
    namespace: &str,
    domain: Option<&str>,
    session_scope: &str,
) -> Vec<String> {
    if session_scope.is_empty()
        || session_scope.len() > 32
        || !session_scope
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Vec::new();
    }
    let effective_domain = domain.unwrap_or(namespace);
    let companions = [
        "state:",
        "events:",
        "revision:",
        "event-bytes:",
        "route:",
        "stored-revision:",
        "index:",
    ];
    let mut patterns = Vec::new();
    for dom in [effective_domain, "__mm_registry"] {
        let dp = domain_prefix(namespace, dom);
        patterns.push(format!("{dp}:v:{session_scope}:*"));
        let ckpt = format!("{dp}:checkpoint:v:{session_scope}:*");
        patterns.push(ckpt.clone());
        for prefix in companions {
            patterns.push(format!("{prefix}{ckpt}"));
        }
    }
    patterns.sort();
    patterns.dedup();
    patterns
}
fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 15) as usize] as char);
    }
    output
}

#[cfg(test)]
mod pipeline_tests {
    // Frozen encoder oracle: acceptance and wire semantics must not change.
    fn prior_publication(metadata:&super::RedisMetadata,items:&[(super::PageIdentity,super::PublishedReplica)])->super::Result<redis::Cmd> {
        use super::*;
        if items.is_empty() || items.len()>256 {return Err(DataFlowError::Invalid("publication descriptor count".into()));}
        let unique=items.iter().map(|(p,_)|p).collect::<HashSet<_>>();
        if unique.len()==items.len() {return metadata.publication_command(items);}
        let domain=metadata.resource_keys(&items[0].0)?;let mut keys=domain.clone();
        let mut pages=std::collections::BTreeMap::<PageIdentity,Vec<PublishedReplica>>::new();let mut seen=HashSet::new();
        for (page,row) in items {
            if metadata.resource_keys(page)?!=domain || !seen.insert((page,row.id.clone())) {return Err(DataFlowError::Invalid("publication duplicate descriptor or different schema".into()));}
            pages.entry(page.clone()).or_default().push(row.clone());
        }
        let mut groups=Vec::new();
        for (page,rows) in pages {keys.extend_from_slice(&metadata.page_keys(&page)?[2..]);groups.push(rows);}
        RedisMetadata::command("publish_group",&keys,json!({"pages":groups}))
    }
    #[test]
    fn publication_preflight_matches_wire_validation() {
        use super::*;
        for domain in [None,Some("shared-domain".into())] {
            let mut metadata=key_fixture();metadata.domain=domain;
            for grouped in [false,true] {
                for count in [1,2,128,256] {
                    let mut rows=staging_rows(count);
                    rows[0].0.page_id=u64::MAX;rows[0].0.component="unicode-汉字-\"\\".into();
                    if grouped && count>1 {rows[1].0=rows[0].0.clone();rows[1].1.id="second".into();}
                    let args=|cmd:redis::Cmd|->Vec<String> {redis::from_redis_value(&redis::parse_redis_value(&cmd.get_packed_command()).unwrap()).unwrap()};
                    let new=args(metadata.publication_command(&rows).unwrap());
                    let payload:serde_json::Value=serde_json::from_str(new.last().unwrap()).unwrap();
                    assert_eq!(payload,json!({"rows":rows.iter().map(|(_,row)|row).collect::<Vec<_>>()}));
                    assert!(new.iter().any(|arg|arg=="publish"));
                    if !grouped {
                        let old=args(prior_publication(&metadata,&rows).unwrap());
                        assert_eq!(old[..old.len()-1],new[..new.len()-1]);
                    }
                    assert!(metadata.validate_publication_request(&rows).is_ok());
                }
            }
            for invalid in 0..8 {
                let mut rows=staging_rows(2);
                match invalid {0=>rows.clear(),1=>rows=staging_rows(257),2=>rows[1]=rows[0].clone(),
                    3=>rows[1].0.schema="other".into(),4=>rows[1].0.component="".into(),
                    5=>rows[1].0.revision="other".into(),6=>rows[1].0.parameter="other".into(),
                    _=>rows[1].1.id="x".repeat(MAX_PIPELINE_BYTES).into()};
                assert!(prior_publication(&metadata,&rows).is_err());
                assert!(metadata.publication_command(&rows).is_err());
                assert!(metadata.validate_publication_request(&rows).is_err());
            }
            metadata.namespace="x".repeat(32*1024);
            let rows=staging_rows(1);
            assert!(metadata.publication_command(&rows).is_err());
            assert!(metadata.validate_publication_request(&rows).is_err());
        }
        let metadata=key_fixture();
        for grouped in [false,true] {
            let mut rows=staging_rows(2);
            if grouped {rows[1].0=rows[0].0.clone();rows[1].1.id="other".into();}
            rows[0].1.id="".into();
            let payload=PublicationRows {rows:rows.iter().map(|(_,row)|row).collect()};
            let remaining=MAX_PIPELINE_BYTES-serialized_bytes(&payload).unwrap();
            rows[0].1.id="x".repeat(remaining).into();
            assert!(metadata.publication_command(&rows).is_ok());
            assert!(metadata.validate_publication_request(&rows).is_ok());
            rows[0].1.id=format!("{}x",rows[0].1.id).into();
            assert!(metadata.publication_command(&rows).is_err());
            assert!(metadata.validate_publication_request(&rows).is_err());
        }
        for text in ["", "汉字", "\"\\\n", "plain"] {
            assert_eq!(serialized_bytes(&text).unwrap(),serde_json::to_vec(text).unwrap().len());
        }
    }
    #[test]
    #[ignore="isolated publication preflight ABBA"]
    fn benchmark_publication_preflight() {
        use super::*;
        let metadata=key_fixture();let rows=staging_rows(256);
        for candidate in [false,true,true,false,false,true] {
            let start=Instant::now();
            for _ in 0..128 {
                if candidate {std::hint::black_box(metadata.validate_publication_request(std::hint::black_box(&rows)).unwrap());}
                else {std::hint::black_box(prior_publication(&metadata,std::hint::black_box(&rows)).unwrap());}
            }
            eprintln!("publication_preflight candidate={candidate} total_ms={:.3}",start.elapsed().as_secs_f64()*1000.0);
        }
    }
    #[test]
    #[ignore="isolated immutable ID clone allocation cost; not a full receipt benchmark"]
    fn benchmark_immutable_replica_id_sharing() {
        use std::{hint::black_box,time::Instant};
        let key=ReplicaKey {location:crate::memory::Location {endpoint:"127.0.0.1:12345".into(),epoch:u64::MAX,pool:"host".into(),
            storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}},layout:"b".repeat(64)};
        let shared=PublishedReplica::id_for(&key).unwrap();let owned=shared.to_string();let count=65536;
        assert_eq!(shared.as_ref(),owned);
        for pair in 0..8 {
            for variant in if pair%2==0 {[0,1]}else{[1,0]} {
                let started=Instant::now();
                if variant==0 {black_box((0..count).map(|_|owned.clone()).collect::<Vec<_>>());}
                else {black_box((0..count).map(|_|shared.clone()).collect::<Vec<_>>());}
                println!("ID_SHARING pair={pair} variant={variant} count={count} id_bytes={} elapsed_ns={}",shared.len(),started.elapsed().as_nanos());
            }
        }
    }
    #[test]
    fn batch_descriptors_preserve_full_identity_and_validate_repeated_allocations() {
        use super::*;
        use crate::{transport::Transport,global_param::local_transport::LocalTransport,memory::{Location,StorageMedium}};
        let transport=LocalTransport::default();let mut rows=Vec::new();
        for pool in ["a","b"] {
            let location=Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}};
            transport.register_location(location.clone(),4,8).unwrap();
            for (i,allocation) in transport.allocate_replicas(&location,8,4).unwrap().into_iter().enumerate() {
                let key=ReplicaKey {location:location.clone(),layout:if i==2 {"other"} else {"full"}.into()};
                rows.push((key_page(i as u64),key,allocation));
            }
        }
        let actual=describe_batch(&rows).unwrap();
        let mut encoding=PublicationDescriptors::default();
        for ((_,key,allocation),(_,expected)) in rows.iter().zip(&actual) {
            let encoded=encoding.describe(key,allocation).unwrap();
            let again=encoding.describe(key,allocation).unwrap();
            assert!(Arc::ptr_eq(&encoded.id,&again.id));
            assert_eq!(encoded,again);
            // Opaque descriptor identity still contains the complete original
            // replica key, including location, pool, epoch and layout.
            assert_eq!(base64::decode_config(&*expected.id,base64::URL_SAFE_NO_PAD).unwrap(),serde_json::to_vec(key).unwrap());
            assert!(expected.id.len()<hex(&serde_json::to_vec(key).unwrap()).len());
            assert_eq!(expected.replica_key().unwrap(),*key);
            let mut padded=expected.clone();padded.id=format!("{}=",padded.id).into();assert!(padded.replica_key().is_err());
            let mut mismatch=expected.clone();mismatch.provider.push('x');assert!(matches!(mismatch.replica_key(),Err(DataFlowError::Stale(_))));
            assert_eq!(serde_json::to_vec(&encoded).unwrap(),serde_json::to_vec(expected).unwrap());
        }
        assert_eq!(encoding.ids.len(),4);
        let mut headers=HashMap::new();let compact=describe_native_batch(&rows,&mut headers).unwrap();
        assert_eq!(headers.len(),4);
        for ((page,wire),(native_page,native)) in actual.iter().zip(&compact) {
            assert_eq!(page,native_page);assert_eq!(serde_json::to_vec(wire).unwrap(),serde_json::to_vec(native).unwrap());
            assert!(native.matches_published(wire));assert_eq!(native.materialize(),*wire);
        }
        key_fixture().validate_publication_request(&compact).unwrap();
        for ((page,key,allocation),(observed,row)) in rows.iter().zip(&actual) {
            assert_eq!(page,observed);assert_eq!(*row,PublishedReplica::from_allocation(key,allocation).unwrap());
        }
        assert_ne!(actual[0].1.id,actual[2].1.id);assert_ne!(actual[0].1.id,actual[4].1.id);
        for invalid in 0..4 {
            let mut changed=rows.clone();
            match invalid {0=>changed[1].2.generation=0,1=>changed[1].2.bytes=0,
                2=>changed[1].2.location.epoch+=1,_=>changed[1].1.layout.clear()};
            assert!(describe_batch(&changed).is_err());
            assert!(encoding.describe(&changed[1].1,&changed[1].2).is_err(),"warm encoding cannot bypass allocation validation");
            assert!(describe_native_batch(&changed,&mut headers).is_err());
        }
    }
    #[test]
    fn compact_descriptor_preserves_decimal_wire_boundaries_and_exact_matches() {
        use super::*;
        for n in [0,1,9,10,999,u32::MAX as u64,u64::MAX] {
            let native=DirectoryDescriptor::Native(NativeDescriptor {header:Arc::new(NativeDescriptorHeader {
                id:"\"id-汉\\".into(),provider:"provider".into(),epoch:n,layout:"dense".into(),
                storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0}),generation:n,slot:n,bytes:n});
            let wire=native.materialize();assert_eq!(serde_json::to_vec(&native).unwrap(),serde_json::to_vec(&wire).unwrap());
            assert_eq!(serialized_bytes(&native).unwrap(),serialized_bytes(&wire).unwrap());assert!(native.matches_published(&wire));
            for alternate in [format!("+{n}"),format!("0{n}"),format!("{n} ")] {
                let mut changed=wire.clone();changed.slot=alternate;assert!(!native.matches_published(&changed));
            }
        }
    }
    fn prior_withdrawal(metadata:&super::RedisMetadata,pages:&[(super::PageIdentity,Vec<super::PublishedReplica>)])->redis::Cmd {
        let mut keys=metadata.resource_keys(&pages[0].0).unwrap();let resource=keys.clone();
        for (page,_) in pages {assert_eq!(metadata.resource_keys(page).unwrap(),resource);keys.extend_from_slice(&metadata.page_keys(page).unwrap()[2..]);}
        super::RedisMetadata::command("withdraw",&keys,serde_json::json!({"pages":pages.iter().map(|(_,rows)|rows).collect::<Vec<_>>()})).unwrap()
    }
    #[test]
    fn withdrawal_encoding_preserves_keys_descriptors_and_validation() {
        for domain in [None,Some("shared-domain".into())] {
            let mut metadata=key_fixture();metadata.domain=domain;
            for count in [1,128,256] {
                let mut pages=staging_rows(count).into_iter().map(|(page,row)|(page,vec![row])).collect::<Vec<_>>();
                pages[0].0.page_id=u64::MAX;
                let mut second=pages[0].1[0].clone();second.id="second".into();second.generation=u64::MAX.to_string();pages[0].1.push(second);
                let args=|cmd:redis::Cmd|->Vec<String> {redis::from_redis_value(&redis::parse_redis_value(&cmd.get_packed_command()).unwrap()).unwrap()};
                let old=args(prior_withdrawal(&metadata,&pages));let new=args(metadata.withdrawal_command(&pages).unwrap());
                assert_eq!(old[..old.len()-1],new[..new.len()-1]);
                assert_eq!(serde_json::from_str::<serde_json::Value>(old.last().unwrap()).unwrap(),serde_json::from_str::<serde_json::Value>(new.last().unwrap()).unwrap());
            }
            let pages=staging_rows(2).into_iter().map(|(page,row)|(page,vec![row])).collect::<Vec<_>>();
            for invalid in 0..6 {
                let mut pages=pages.clone();
                match invalid {0=>pages[1].0.component="".into(),1=>pages[1].0.parameter="".into(),
                    2=>pages[1].0.schema="other".into(),3=>pages[1].0.revision="other".into(),4=>pages[1].0.parameter="other".into(),_=>pages[1].0=pages[0].0.clone()};
                assert!(metadata.withdrawal_command(&pages).is_err());
            }
            assert!(metadata.withdrawal_command(&[]).is_err());
            assert!(metadata.withdrawal_command(&staging_rows(257).into_iter().map(|(p,r)|(p,vec![r])).collect::<Vec<_>>()).is_err());
        }
    }
    #[test]
    #[ignore="isolated production withdrawal encoding ABBA"]
    fn benchmark_withdrawal_encoder() {
        let metadata=key_fixture();let pages=staging_rows(256).into_iter().map(|(page,row)|(page,vec![row])).collect::<Vec<_>>();
        for candidate in [false,true,true,false] {
            let started=std::time::Instant::now();
            for _ in 0..128 {std::hint::black_box(if candidate {metadata.withdrawal_command(&pages).unwrap()} else {prior_withdrawal(&metadata,&pages)});}
            eprintln!("withdrawal_encoder candidate={candidate} pages=256 iterations=128 mean_ms={:.3}",started.elapsed().as_secs_f64()*1000.0/128.0);
        }
    }
    #[test]
    fn borrowed_publication_encoding_preserves_payload_and_bounds() {
        let row=super::PublishedReplica {id:"ab".repeat(128).into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"2".into(),slot:"3".into(),bytes:"4096".into(),state:"ready".into()};
        let rows=vec![&row;128];
        let direct=serde_json::to_value(super::PublicationRows {rows:rows.clone()}).unwrap();
        assert_eq!(direct,serde_json::json!({"rows":rows}));
        let keys=vec!["key".into()];
        assert!(super::RedisMetadata::command("publish",&keys,super::PublicationRows {rows:vec![&row;128]}).is_ok());
        let mut oversized=row;oversized.id="x".repeat(super::MAX_PIPELINE_BYTES).into();
        assert!(super::RedisMetadata::command("publish",&keys,super::PublicationRows {rows:vec![&oversized]}).is_err());
    }
    #[test]
    #[ignore = "local serialization benchmark; run without model CI"]
    fn borrowed_publication_encoding_benchmark() {
        let row=super::PublishedReplica {id:"ab".repeat(128).into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"2".into(),slot:"3".into(),bytes:"4096".into(),state:"ready".into()};
        let keys=vec!["key".into()];
        for trial in 0..3 {for borrowed in [false,true] {
            let started=std::time::Instant::now();
            for _ in 0..128 {
                let rows=vec![&row;128];
                let command=if borrowed {super::RedisMetadata::command("publish",&keys,super::PublicationRows {rows})}
                    else {super::RedisMetadata::command("publish",&keys,serde_json::json!({"rows":rows}))};
                std::hint::black_box(command.unwrap());
            }
            eprintln!("publication_encoding trial={trial} borrowed={borrowed} mean_us={:.3}",started.elapsed().as_secs_f64()*1e6/128.0);
        }}
    }
    use super::*;

    // Frozen staging encoder for wire-equivalence and isolated ABBA evidence.
    fn prior_staging(metadata:&RedisMetadata,rows:&[(PageIdentity,PublishedReplica)],nonce:&str)->redis::Cmd {
        let mut keys=metadata.resource_keys(&rows[0].0).unwrap();let domain=keys.clone();
        for (page,_) in rows {
            assert_eq!(metadata.resource_keys(page).unwrap(),domain);
            keys.extend_from_slice(&metadata.page_keys(page).unwrap()[2..]);
        }
        RedisMetadata::command("publish_staged",&keys,json!({"rows":rows.iter().map(|(_,r)|r).collect::<Vec<_>>(),"staging":nonce})).unwrap()
    }
    fn staging_rows(count:usize)->Vec<(PageIdentity,PublishedReplica)> {
        (0..count).map(|i|(key_page(i as u64),PublishedReplica {
            id:"ab".repeat(320).into(),provider:"127.0.0.1:9000".into(),epoch:u64::MAX.to_string(),
            layout:"whole".into(),generation:"2".into(),slot:i.to_string(),bytes:"448000".into(),
            state:"ready".into()})).collect()
    }
    #[test]
    fn staging_encoder_preserves_wire_semantics_and_validates_each_page() {
        let metadata=key_fixture();let nonce="0123456789abcdef0123456789abcdef";
        for count in [1,128,256] {
            let rows=staging_rows(count);
            let args=|cmd:redis::Cmd|->Vec<String> {
                redis::from_redis_value(&redis::parse_redis_value(&cmd.get_packed_command()).unwrap()).unwrap()
            };
            let old=args(prior_staging(&metadata,&rows,nonce));
            let new=args(metadata.publication_command_with_stage(&rows,Some(nonce)).unwrap());
            assert_eq!(old[..old.len()-1],new[..new.len()-1]);
            assert_eq!(serde_json::from_str::<serde_json::Value>(old.last().unwrap()).unwrap(),
                serde_json::from_str::<serde_json::Value>(new.last().unwrap()).unwrap());
        }
        for invalid in 0..6 {
            let mut rows=staging_rows(2);
            match invalid {
                0=>rows[1].0.parameter="".into(),1=>rows[1].0.component="".into(),
                2=>rows[1].0.schema=format!("{}x",rows[1].0.schema).into(),3=>rows[1].0.revision=format!("{}x",rows[1].0.revision).into(),
                4=>rows[1].0.parameter=format!("{}x",rows[1].0.parameter).into(),_=>rows[1].0=rows[0].0.clone()}
            assert!(metadata.publication_command_with_stage(&rows,Some(nonce)).is_err());
        }
        assert!(metadata.publication_command_with_stage(&[],Some(nonce)).is_err());
        assert!(metadata.publication_command_with_stage(&staging_rows(257),Some(nonce)).is_err());
    }
    #[test]
    #[ignore="isolated production staging encoder ABBA; no concurrent model run"]
    fn benchmark_staging_encoder() {
        let metadata=key_fixture();let rows=staging_rows(4320);
        let nonce="0123456789abcdef0123456789abcdef";
        for candidate in [false,true,true,false] {
            let mut samples=Vec::new();
            for trial in 0..12 {
                let started=Instant::now();
                for batch in rows.chunks(128) {
                    let command=if candidate {metadata.publication_command_with_stage(batch,Some(nonce)).unwrap()}
                        else {prior_staging(&metadata,batch,nonce)};
                    std::hint::black_box(command);
                }
                if trial>=2 {samples.push(started.elapsed().as_secs_f64()*1000.0);}
            }
            eprintln!("staging-encode candidate={candidate} mean_ms={:.6} samples={samples:?}",samples.iter().sum::<f64>()/samples.len() as f64);
        }
    }

    // Frozen pre-optimization encoder, also the local benchmark baseline.
    fn legacy_keys(metadata: &RedisMetadata, page: &PageIdentity) -> Vec<String> {
        fn encode(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }
        let prefix = || {
            page.validate().unwrap();
            if let Some(domain) = &metadata.domain {
                format!("dfv2:{{{}}}:resource:{}",
                    encode(&serde_json::to_vec(&(&metadata.namespace, domain)).unwrap()),
                    encode(&serde_json::to_vec(&(&page.parameter, &page.revision, &page.schema)).unwrap()))
            } else {
                format!("dfv2:{{{}}}", encode(&serde_json::to_vec(
                    &(&metadata.namespace, &page.parameter, &page.revision, &page.schema)).unwrap()))
            }
        };
        let resource = prefix();
        let mut keys = vec![format!("{resource}:config"), format!("{resource}:live")];
        let resource = prefix();
        let suffix = encode(&serde_json::to_vec(&(&page.component, page.page_id.to_string())).unwrap());
        keys.push(format!("{resource}:page:{suffix}"));
        keys.push(format!("{resource}:locks:{suffix}"));
        keys
    }
    fn key_fixture() -> RedisMetadata {
        RedisMetadata::new("redis://127.0.0.1/", "namespace-雪", 1, Duration::from_secs(1)).unwrap()
    }
    fn key_page(id: u64) -> PageIdentity {
        PageIdentity {parameter:"parameter".into(),revision:"revision".into(),schema:"schema".repeat(12).into(),
            component:format!("component-{}", id % 16).into(),page_id:id}
    }
    #[test]
    #[ignore="isolated canonical-byte-count ABBA microbenchmark; no timing gate"]
    fn benchmark_native_preflight_byte_count() {
        let header=Arc::new(NativeDescriptorHeader {id:"abcd".repeat(96).into(),provider:"provider".into(),epoch:19,layout:"full".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0});
        let rows=(0..128).map(|index|(key_page(index),DirectoryDescriptor::Native(NativeDescriptor {header:header.clone(),generation:1,slot:index,bytes:32}))).collect::<Vec<_>>();
        let payload=PublicationRows {rows:rows.iter().map(|(_,row)|row).collect()};
        for optimized in [false,true,true,false] {
            let start=Instant::now();
            for _ in 0..4096 {
                let count=if optimized {publication_payload_bytes(std::hint::black_box(&rows)).unwrap()}
                    else {serialized_bytes(std::hint::black_box(&payload)).unwrap()};
                std::hint::black_box(count);
            }
            eprintln!("PREFLIGHT_BENCH optimized={optimized} rows=128 iterations=4096 us_per_batch={:.3}",start.elapsed().as_secs_f64()*1_000_000.0/4096.0);
        }
    }

    #[test]
    fn native_preflight_byte_counts_equal_canonical_serialization() {
        for value in [0,1,9,10,99,100,u32::MAX as u64,u64::MAX] {
            for text in ["ordinary","雪\"\\\n\u{0000}","long:component"] {
                let header=Arc::new(NativeDescriptorHeader {id:text.into(),provider:text.into(),epoch:value,layout:text.into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0});
                let make=|slot|DirectoryDescriptor::Native(NativeDescriptor {header:header.clone(),generation:value,slot,bytes:value});
                let mut page=key_page(value);page.component=text.into();
                let rows=vec![(page.clone(),make(value)),(page.clone(),make(1)),(page.clone(),DirectoryDescriptor::wire(make(value).materialize())),(page.clone(),make(0))];
                let expected=PublicationRows {rows:rows.iter().map(|(_,row)|row).collect()};
                assert_eq!(publication_payload_bytes(&rows).unwrap(),serde_json::to_vec(&expected).unwrap().len());
                let expected=serialized_bytes(&(&page.component,page.page_id.to_string())).unwrap();
                assert_eq!(expected,serialized_bytes(&page.component).unwrap()+5+decimal_bytes(value));
            }
        }
    }

    #[test]
    fn local_projection_validates_every_identity_and_keeps_repeated_pages() {
        let row=PublishedReplica {id:"aa".into(),provider:"provider".into(),epoch:"1".into(),layout:"layout".into(),
            generation:"1".into(),slot:"0".into(),bytes:"8".into(),state:"ready".into()};
        for domain in [None,Some("domain-雪".into())] {
            let mut metadata=RedisMetadata::new_local("namespace-雪").unwrap();metadata.domain=domain;
            let mut page=key_page(7);page.component="组件:locks:\"".into();
            let expected=metadata.page_keys(&page).unwrap();
            let (resource,rows)=metadata.local_rows(vec![(page.clone(),row.clone()),(page.clone(),row.clone())]).unwrap();
            assert_eq!(resource,expected[0]);assert_eq!(rows.len(),2);
            assert!(rows.iter().all(|(key,value)|key==&expected[2] && value==&row));
            for field in 0..4 {
                let mut invalid=page.clone();
                match field {0=>invalid.parameter="other".into(),1=>invalid.revision="other".into(),
                    2=>invalid.schema="other".into(),_=>invalid.component="".into()}
                assert!(metadata.local_rows(vec![(page.clone(),row.clone()),(invalid,row.clone())]).is_err());
            }
            assert!(metadata.local_rows(Vec::new()).is_err());
        }
    }

    #[test]
    fn announcement_key_pairs_preserve_duplicate_rows_and_domain_bytes() {
        for domain in [None,Some("domain-雪".into())] {
            let mut metadata=key_fixture();metadata.domain=domain;
            for count in [1,16,256] {
                // Repeated identities represent different replica announcements.
                let pages=(0..count).map(|i|key_page((i/2) as u64)).collect::<Vec<_>>();
                let prefix=metadata.prefix(&pages[0]).unwrap();
                let mut old=redis::cmd("EVAL");let mut new=redis::cmd("EVAL");
                old.arg("script").arg(count*2);new.arg("script").arg(count*2);
                for page in &pages {
                    old.arg(&metadata.page_keys(page).unwrap()[2..]);
                    new.arg(RedisMetadata::page_key_pair(&prefix,page).unwrap().as_slice());
                }
                assert_eq!(old.get_packed_command(),new.get_packed_command());
                let mut invalid=pages[0].clone();invalid.component="".into();
                assert!(RedisMetadata::page_key_pair(&prefix,&invalid).is_err());
            }
        }
    }

    #[test]
    #[ignore="isolated announcement key encoding ABBA; no timing gate"]
    fn benchmark_announcement_key_pairs() {
        use std::hint::black_box;
        let metadata=key_fixture();let pages=(0..256).map(key_page).collect::<Vec<_>>();
        for candidate in [false,true,true,false] {
            let started=Instant::now();
            for _ in 0..128 {
                let mut cmd=redis::cmd("EVAL");cmd.arg("script").arg(pages.len()*2);
                if candidate {
                    let prefix=metadata.prefix(&pages[0]).unwrap();
                    for page in &pages {cmd.arg(RedisMetadata::page_key_pair(&prefix,page).unwrap().as_slice());}
                } else {for page in &pages {cmd.arg(&metadata.page_keys(page).unwrap()[2..]);}}
                black_box(cmd);
            }
            eprintln!("announcement_keys candidate={candidate} pages=256 iterations=128 mean_ms={:.3}",started.elapsed().as_secs_f64()*1000.0/128.0);
        }
    }

    #[test]
    fn compact_key_encoding_preserves_scope_and_validates_cached_prefix_pages() {
        let bytes=(0..=255).collect::<Vec<u8>>();
        assert_eq!(hex(&bytes), bytes.iter().map(|b|format!("{b:02x}")).collect::<String>());
        assert_eq!(hex(&[]), "");
        let encoded=key_fragment(&bytes);
        assert_eq!(base64::decode_config(&encoded,base64::URL_SAFE_NO_PAD).unwrap(),bytes);
        assert!(encoded.bytes().all(|b|b.is_ascii_alphanumeric() || b==b'-' || b==b'_'));
        for count in 0..=bytes.len() {assert_eq!(key_fragment_bytes(count),key_fragment(&bytes[..count]).len());}
        for domain in [None, Some("domain-雪".into())] {
            let mut metadata=key_fixture(); metadata.domain=domain;
            let mut pages=Vec::new();
            for name in ["ordinary", "引号\"\\{}\n", "x:y"] {
                for id in [0, 1, u64::MAX] {
                    let mut page=key_page(id);page.parameter=name.into();page.component=name.into();
                    pages.push(page.clone());pages.push(page);
                }
            }
            let expected=pages.iter().map(|p|metadata.page_keys(p).unwrap()).collect::<Vec<_>>();
            for (page,keys) in pages.iter().zip(&expected) {
                let old=legacy_keys(&metadata,page);
                assert!(keys.iter().map(String::len).sum::<usize>()<old.iter().map(String::len).sum::<usize>());
            }
            for (page,keys) in pages.iter().zip(&expected) {assert_eq!(&metadata.page_keys(page).unwrap(),keys);}
            assert_eq!(metadata.directory_keys(&pages).unwrap(),expected.iter().map(|k|k[2].clone()).collect::<Vec<_>>());
            let valid=key_page(7);
            for field in 0..4 {
                let mut invalid=valid.clone();
                match field {0=>invalid.parameter="".into(),1=>invalid.revision="".into(),2=>invalid.schema="".into(),_=>invalid.component="".into()}
                assert!(metadata.page_keys(&invalid).is_err());
                assert!(metadata.directory_keys(&[valid.clone(),invalid]).is_err());
            }
        }
    }
    #[test]
    #[ignore = "explicit release-mode local benchmark, no Redis IO"]
    fn benchmark_directory_key_encoding() {
        use std::hint::black_box;
        let mut metadata=key_fixture();metadata.domain=Some("shared-domain".into());
        let pages=(0..4416).map(key_page).collect::<Vec<_>>();
        let mut baseline=Vec::new();let mut candidate=Vec::new();
        for iteration in 0..22 {
            for mode in if iteration%2==0 {[false,true]} else {[true,false]} {
                let started=Instant::now();let mut bytes=0;
                for wave in pages.chunks(256) {
                    let keys=if mode {metadata.directory_keys(black_box(wave)).unwrap()}
                        else {wave.iter().map(|p|legacy_keys(&metadata,p).remove(2)).collect()};
                    bytes+=black_box(keys).iter().map(String::len).sum::<usize>();
                }
                black_box(bytes);
                if iteration>=2 {(if mode {&mut candidate} else {&mut baseline}).push(started.elapsed().as_secs_f64()*1000.0);}
            }
        }
        eprintln!("directory-key-ms baseline={baseline:?} candidate={candidate:?}");
    }

    #[test]
    fn large_valid_command_set_splits_without_losing_replies() {
        let commands=(0..5).map(|index| {
            let mut cmd=redis::cmd("ECHO");
            cmd.arg(format!("payload-{index}"));
            cmd
        }).collect::<Vec<_>>();
        let single=commands[0].get_packed_command().len();
        let batches=pool::command_batch_counts(&commands,single*2,single*2).unwrap();
        assert_eq!(batches,vec![2,2,1]);
        assert!(batches.iter().all(|count|count*single<=single*2));
        assert!(pool::command_batch_counts(&commands,single-1,single-1).is_err());
    }

    #[test]
    fn large_atomic_command_runs_alone_between_bounded_pipeline_batches() {
        let mut small=redis::cmd("ECHO");small.arg("small");
        let mut large=redis::cmd("ECHO");large.arg("x".repeat(4096));
        let commands=vec![small.clone(),large,small];
        let batches=pool::command_batch_counts(&commands,512,8192).unwrap();
        assert_eq!(batches,vec![1,1,1]);
        assert!(commands[0].get_packed_command().len()<=512 && commands[1].get_packed_command().len()>512 && commands[2].get_packed_command().len()<=512);
        assert!(pool::command_batch_counts(&commands,512,1024).is_err());
        assert!(pool::command_batch_counts(&commands,8192,512).is_err());
    }

    #[test]
    fn atomic_manifest_wire_can_exceed_eight_megabyte_pipeline_budget() {
        let mut command=redis::cmd("ECHO");
        command.arg("x".repeat(MAX_PIPELINE_BYTES));
        let size=command.get_packed_command().len();
        let batches=pool::command_batch_counts(&[command],MAX_PIPELINE_BYTES,MAX_ATOMIC_COMMAND_BYTES).unwrap();
        assert_eq!(batches.len(),1);
        assert_eq!(batches[0],1);
        assert!(size>MAX_PIPELINE_BYTES);
        assert!(size<MAX_ATOMIC_COMMAND_BYTES);
    }
}

pub use hosts::{SessionService,SessionRouting};

pub(crate) use session_publication::local::SessionWireDocument;

#[cfg(test)]
mod descriptor_tests {
    use super::*;
    #[test]
    fn relocation_preserves_extent_layout_and_exact_replica_preference() {
        let row=PublishedReplica { id:"source".into(), provider:"gpu".into(), epoch:"1".into(), layout:"dense".into(),
            generation:"1".into(), slot:"1".into(), bytes:"16".into(), state:"ready".into() };
        let descriptor=JointDescriptor {page:PageIdentity {parameter:"p".into(),revision:"r".into(),
            schema:"s".into(),component:"state".into(),page_id:1},row:row.clone()};
        let mut moved=row.clone();moved.provider="host".into();moved.id="moved".into();moved.slot="2".into();
        assert_eq!(descriptor.ready_replica(&[moved.clone(),row.clone()]),Some(&row));
        assert_eq!(descriptor.ready_replica(&[moved.clone()]),Some(&moved));
        for (layout,bytes,state) in [("sparse","16","ready"),("dense","8","ready"),("dense","16","loading")] {
            let mut incompatible=moved.clone();incompatible.layout=layout.into();incompatible.bytes=bytes.into();incompatible.state=state.into();
            assert!(descriptor.ready_replica(&[incompatible]).is_none());
        }
        assert!(descriptor.ready_replica(&[]).is_none());
    }

    #[test]
    fn bounded_catalog_caches_evict_stale_entries_and_never_blackout_new_groups() {
        let meta = RedisMetadata::new_local("catalog-evict-test").unwrap();
        let prefix = "pfx";
        let limit = 8usize;
        let initial: Vec<(u64, String)> = (1..=8).map(|i| (i, format!("g_{i:016x}"))).collect();
        let snap1 = meta.remember_group_indices_with_limit(prefix, initial, limit);
        assert_eq!(snap1.len(), limit);
        let incoming: Vec<(u64, String)> = (9..=11).map(|i| (i, format!("g_{i:016x}"))).collect();
        let snap2 = meta.remember_group_indices_with_limit(prefix, incoming.clone(), limit);
        assert!(snap2.len() <= limit);
        for (gidx, gid) in &incoming {
            assert_eq!(snap2.get(gidx), Some(gid), "new group index {gidx} must never be dropped");
        }
        let rep_init: Vec<(String, Arc<str>)> = (1..=8).map(|i| (format!("s{i}"), Arc::from(format!("full-{i}")))).collect();
        meta.remember_catalog_entries_with_limit(prefix, rep_init, limit);
        let rep_new = vec![("s99".to_string(), Arc::<str>::from("full-99"))];
        let rep_snap = meta.remember_catalog_entries_with_limit(prefix, rep_new, limit);
        assert!(rep_snap.len() <= limit);
        assert_eq!(rep_snap.get("s99").map(|s| s.as_ref()), Some("full-99"));
    }
}
