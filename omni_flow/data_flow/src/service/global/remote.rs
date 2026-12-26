//! Explicitly enabled trusted-MM control channel for native remote reads.
//! Tensor bytes travel through TE; this channel never accepts caller addresses.
use crate::{global_param::{replicas::{PageIdentity,ReplicaKey},metadata::redis::{RedisMetadata,PublishedReplica},
    transfers::PhysicalTransfers},memory::RemoteDescriptor,types::{DataFlowError,Result}};
use serde::{Serialize,Deserialize};
use std::{net::{TcpListener,TcpStream,SocketAddr,IpAddr,Shutdown},sync::{Arc,atomic::{AtomicBool,AtomicUsize,Ordering}},time::Duration};
#[cfg(test)]
use std::{io::Write,thread,time::Instant};

use crate::global_param::limits::{PEER_CONTROL_KEEPALIVE_IDLE, PEER_CONTROL_POOL_MAX_IDLE_PER_PEER};

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteConfig {
    pub bind:SocketAddr,pub namespace:String,pub token_env:String,pub allowed_peers:Vec<IpAddr>,
    #[serde(default="default_remote_max_connections")]
    pub max_connections:usize,
    #[serde(default="default_remote_handshake_ms")]
    pub handshake_ms:u64,
    #[serde(default)]pub staging_pool:Option<String>,
    /// Per-connection desired-version metadata. Zero disables preload ingress.
    #[serde(default)]pub preload_max_metadata_bytes:usize,
    /// Maximum elapsed time to collect an active preload command (not an IO deadline).
    #[serde(default="default_preload_collection_timeout_ms")]pub preload_collection_timeout_ms:u64,
}
fn default_remote_max_connections()->usize {512}
fn default_remote_handshake_ms()->u64 {5000}
fn default_preload_collection_timeout_ms()->u64 {300_000}
impl RemoteConfig {
    pub fn validate(&self)->Result<()> {
        if self.bind.ip().is_unspecified() || self.namespace.is_empty() || self.token_env.is_empty()
            || self.staging_pool.as_ref().is_some_and(|name|name.is_empty() || name.len()>128)
            || self.preload_max_metadata_bytes>crate::global_param::limits::MAX_METADATA_ATOMIC_COMMAND_BYTES
            || !(1..=86_400_000).contains(&self.preload_collection_timeout_ms)
            || self.allowed_peers.is_empty() || !(1..=1024).contains(&self.max_connections) || !(1..=60000).contains(&self.handshake_ms) {
            return Err(DataFlowError::Invalid("explicit remote bind, namespace, secret, peers and bounded handshake required".into()));
        }
        Ok(())
    }
    pub fn preload_metadata_budget(&self)->Result<usize> {
        if self.preload_max_metadata_bytes==0 {return Ok(0);}
        // Source and target each retain an in-flight version and replacement;
        // the target also has an incoming build. Account for both authenticated
        // wire frames while they are decoded, per connection, before admission.
        self.preload_max_metadata_bytes.checked_mul(5).and_then(|bytes|bytes.checked_add(FRAME_BYTES.checked_mul(2).unwrap()))
            .and_then(|bytes|bytes.checked_mul(self.max_connections))
            .ok_or_else(||DataFlowError::Invalid("remote preload metadata budget overflow".into()))
    }
}

/// Shared peer allowlist seeded from static startup config and dynamically
/// refreshed from Redis namespace membership so existing daemons admit newly
/// scaled-out cluster nodes without weakening token/namespace authentication.
#[derive(Debug)]
pub struct PeerAllowlist {
    static_peers: std::collections::HashSet<IpAddr>,
    dynamic_peers: parking_lot::RwLock<std::collections::HashSet<IpAddr>>,
}
impl PeerAllowlist {
    pub fn from_static(peers: &[IpAddr]) -> Arc<Self> {
        Arc::new(Self {
            static_peers: peers.iter().copied().collect(),
            dynamic_peers: parking_lot::RwLock::new(std::collections::HashSet::new()),
        })
    }
    pub fn empty() -> Arc<Self> {
        Self::from_static(&[])
    }
    pub fn contains(&self, ip: &IpAddr) -> bool {
        self.static_peers.contains(ip) || self.dynamic_peers.read().contains(ip)
    }
    pub fn is_empty(&self) -> bool {
        self.static_peers.is_empty() && self.dynamic_peers.read().is_empty()
    }
    pub fn push(&self, ip: IpAddr) {
        self.dynamic_peers.write().insert(ip);
    }
    pub fn replace_dynamic(&self, peers: impl IntoIterator<Item = IpAddr>) {
        *self.dynamic_peers.write() = peers.into_iter().collect();
    }
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemotePage {pub page:PageIdentity,pub source:ReplicaKey,pub published:PublishedReplica,
    /// Exact physical codec/axes, not merely a user-selected layout alias.
    #[serde(default)]pub layout:Option<crate::core::layout::LayoutSpec>,
    /// Sender gather/permutation into registered temporary memory before export.
    #[serde(default,skip_serializing_if="Option::is_none")]pub transform:Option<RemoteTransform>,
    /// Optional valid-prefix byte cap (`0 < valid_bytes < published.bytes`) for
    /// token-major prefix-contiguous partial pages (`transform == None`).
    /// Omitted (`None`) for full pages so full-page wire frames stay unchanged.
    #[serde(default,skip_serializing_if="Option::is_none")]pub valid_bytes:Option<usize>}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteShard {pub source:ReplicaKey,pub published:PublishedReplica,pub layout:crate::core::layout::LayoutSpec}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteTransform {pub additional_sources:Vec<RemoteShard>,pub target_layout:crate::core::layout::LayoutSpec}
impl RemotePage {
    fn output_bytes(&self)->Result<usize> {
        match &self.transform {
            Some(transform)=> {
                let target = &transform.target_layout;
                if target.version == 2 && matches!(target.codec, crate::core::layout::Codec::L1Block {} | crate::core::layout::Codec::OpaqueBlock {})
                    && target.tensor.page_size > 0 && target.tensor.sliding_window != Some(0)
                    && target.sub_axes.len() <= 16 && target.slice_axes.len() <= 16
                    && target.sub_axes.iter().all(|axis| !axis.is_empty()) && target.slice_axes.iter().all(|axis| !axis.is_empty())
                {
                    let subs: u64 = target.sub_axes.iter().try_fold(1u64, |acc, axis| acc.checked_mul(axis.len() as u64)).ok_or_else(|| DataFlowError::Invalid("remote target extent".into()))?;
                    let slices: u64 = target.slice_axes.iter().try_fold(1u64, |acc, axis| acc.checked_mul(axis.len() as u64)).ok_or_else(|| DataFlowError::Invalid("remote target extent".into()))?;
                    let mid: u64 = target.tensor.mid_shape.iter().try_fold(1u64, |acc, &dim| acc.checked_mul(dim)).ok_or_else(|| DataFlowError::Invalid("remote target extent".into()))?;
                    let post: u64 = target.tensor.post_shape.iter().try_fold(1u64, |acc, &dim| acc.checked_mul(dim)).ok_or_else(|| DataFlowError::Invalid("remote target extent".into()))?;
                    let total = subs.checked_mul(slices).and_then(|count| count.checked_mul(target.tensor.page_size)).and_then(|count| count.checked_mul(mid)).and_then(|count| count.checked_mul(post)).and_then(|count| count.checked_mul(target.tensor.dtype.bytes())).ok_or_else(|| DataFlowError::Invalid("remote target extent".into()))?;
                    return usize::try_from(total).map_err(|_| DataFlowError::Invalid("remote target extent".into()));
                }
                Ok(target.compile(crate::global_param::replicas::layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?.bytes() as usize)
            },
            None=>{
                let full: usize = self.published.bytes.parse().map_err(|_|DataFlowError::Invalid("remote source byte extent".into()))?;
                match self.valid_bytes {
                    Some(valid) if valid > 0 && valid <= full => Ok(valid),
                    Some(_) => Err(DataFlowError::Invalid("remote source valid_bytes out of range".into())),
                    None => Ok(full),
                }
            },
        }
    }
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenRangeDescriptor {
    pub participant:crate::global_param::request_refs::RankComponent,pub branch:u64,pub index:usize,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub canonical_position:Option<usize>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub immutable_identity:Option<PageIdentity>,
    pub replica:ReplicaKey,pub allocation:crate::global_param::transfers::TensorAllocationDescriptor,
}
impl FrozenRangeDescriptor {
    pub(crate) fn matches(&self,row:crate::global_param::request_refs::CompletedRequestRange<'_>)->bool {
        let Self {participant,branch,index,canonical_position,immutable_identity,replica,allocation}=self;
        *participant==row.participant && *branch==row.branch && *index==row.index
            && *canonical_position==row.canonical_position && immutable_identity.as_ref()==row.immutable_identity
            && replica==row.replica && allocation.matches(row.allocation)
    }
}
impl From<crate::global_param::request_refs::CompletedRequestRange<'_>> for FrozenRangeDescriptor {
    fn from(row:crate::global_param::request_refs::CompletedRequestRange<'_>)->Self {
        let allocation=row.allocation;
        Self {participant:row.participant,branch:row.branch,index:row.index,canonical_position:row.canonical_position,immutable_identity:row.immutable_identity.cloned(),replica:row.replica.clone(),
            allocation:crate::global_param::transfers::TensorAllocationDescriptor {location:allocation.location.clone(),
                slot:allocation.slot,generation:allocation.generation,bytes:allocation.bytes}}
    }
}
#[derive(Clone,Serialize,Deserialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FrozenComponentRegistration {
    pub resource:String,pub component:String,pub parameter:String,pub revision:String,pub schema:String,
    pub layout:crate::core::layout::LayoutSpec,
}
/// Identity of an original request source job, plus its immutable receipt.
/// Allocation fields are compared with that job, never used as authority.
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenRemoteSelector {
    pub owner:crate::lifecycle::OwnerToken,pub request:u64,pub operation:u64,
    pub ranges:Vec<FrozenRangeDescriptor>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub components:Option<Vec<FrozenComponentRegistration>>,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteRequest {
    #[serde(default,skip_serializing_if="Option::is_none")]pub frozen:Option<FrozenRemoteSelector>,
    pub namespace:String,pub token:String,pub provider:String,pub epoch:u64,pub pages:Vec<RemotePage>,
    #[serde(default,skip_serializing_if="is_false")]pub allow_device:bool,
    #[serde(default,skip_serializing_if="is_false")]pub speculative:bool,
    #[serde(default,skip_serializing_if="Option::is_none")]pub transfer_protocol:Option<crate::transfer_engine::Protocol>,
    #[serde(default,skip_serializing_if="Option::is_none")]pub allowed_source_media:Option<crate::global_param::tier_cost::AllowedSourceMedia>,
    #[serde(default)]pub typed:Option<Vec<crate::global_param::transfers::RemoteTensorSelector>>}
fn is_false(value:&bool)->bool {!*value}

const COMPACT_REMOTE_WIRE_VERSION: u8 = 2;

fn parse_remote_compact_wire_flag(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF")
    )
}

fn remote_compact_wire_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_remote_compact_wire_flag(std::env::var("OMNI_FLOW_REMOTE_COMPACT_WIRE").ok().as_deref())
    })
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactPublishedHeader {
    id: Arc<str>,
    provider: String,
    epoch: String,
    layout: String,
    state: String,
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactPublishedReplica {
    hdr: u32,
    gen: String,
    slot: String,
    bytes: String,
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactRemoteShard {
    source_idx: u32,
    published: CompactPublishedReplica,
    layout_idx: u32,
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactRemoteTransform {
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    additional_sources: Vec<CompactRemoteShard>,
    target_layout_idx: u32,
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactRemotePage {
    prefix_idx: u32,
    comp_idx: u32,
    page_id: u64,
    source_idx: u32,
    published: CompactPublishedReplica,
    #[serde(default,skip_serializing_if="Option::is_none")]
    layout_idx: Option<u32>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    transform: Option<CompactRemoteTransform>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    valid_bytes: Option<usize>,
}

/// Backward-compatible compact wire encoding for bulk `RemoteRequest` waves.
/// Interns repeated `LayoutSpec`, `ReplicaKey`, page prefix/component, and
/// `PublishedReplica` header strings into per-wave tables while keeping the
/// public `RemoteRequest` API unchanged. Can be disabled via
/// `OMNI_FLOW_REMOTE_COMPACT_WIRE=0` during mixed-version rolling upgrades.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactRemoteRequest {
    wire_version: u8,
    namespace: String,
    token: String,
    provider: String,
    epoch: u64,
    #[serde(default,skip_serializing_if="is_false")]
    allow_device: bool,
    #[serde(default,skip_serializing_if="is_false")]
    speculative: bool,
    #[serde(default,skip_serializing_if="Option::is_none")]
    transfer_protocol: Option<crate::transfer_engine::Protocol>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    allowed_source_media: Option<crate::global_param::tier_cost::AllowedSourceMedia>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    layout_table: Vec<crate::core::layout::LayoutSpec>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    source_table: Vec<ReplicaKey>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    prefix_table: Vec<(Arc<str>, Arc<str>, Arc<str>)>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    component_table: Vec<Arc<str>>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    published_headers: Vec<CompactPublishedHeader>,
    pages: Vec<CompactRemotePage>,
}

impl CompactRemoteRequest {
    fn intern_layout<'a>(
        spec: &'a crate::core::layout::LayoutSpec,
        table: &mut Vec<crate::core::layout::LayoutSpec>,
        index: &mut ahash::AHashMap<&'a crate::core::layout::LayoutSpec, u32>,
    ) -> u32 {
        if let Some(&idx) = index.get(spec) {
            return idx;
        }
        let idx = table.len() as u32;
        table.push(spec.clone());
        index.insert(spec, idx);
        idx
    }

    fn intern_source<'a>(
        source: &'a ReplicaKey,
        table: &mut Vec<ReplicaKey>,
        index: &mut ahash::AHashMap<&'a ReplicaKey, u32>,
    ) -> u32 {
        if let Some(&idx) = index.get(source) {
            return idx;
        }
        let idx = table.len() as u32;
        table.push(source.clone());
        index.insert(source, idx);
        idx
    }

    fn intern_published<'a>(
        p: &'a PublishedReplica,
        table: &mut Vec<CompactPublishedHeader>,
        index: &mut ahash::AHashMap<(&'a str, &'a str, &'a str, &'a str, &'a str), u32>,
    ) -> CompactPublishedReplica {
        let key = (p.id.as_ref(), p.provider.as_str(), p.epoch.as_str(), p.layout.as_str(), p.state.as_str());
        let hdr = match index.get(&key) {
            Some(&idx) => idx,
            None => {
                let idx = table.len() as u32;
                table.push(CompactPublishedHeader {
                    id: p.id.clone(),
                    provider: p.provider.clone(),
                    epoch: p.epoch.clone(),
                    layout: p.layout.clone(),
                    state: p.state.clone(),
                });
                index.insert(key, idx);
                idx
            }
        };
        CompactPublishedReplica {
            hdr,
            gen: p.generation.clone(),
            slot: p.slot.clone(),
            bytes: p.bytes.clone(),
        }
    }

    fn encode(request: &RemoteRequest) -> Self {
        let mut layout_table: Vec<crate::core::layout::LayoutSpec> = Vec::new();
        let mut layout_index: ahash::AHashMap<&crate::core::layout::LayoutSpec, u32> = ahash::AHashMap::new();
        let mut source_table: Vec<ReplicaKey> = Vec::new();
        let mut source_index: ahash::AHashMap<&ReplicaKey, u32> = ahash::AHashMap::new();
        let mut prefix_table: Vec<(Arc<str>, Arc<str>, Arc<str>)> = Vec::new();
        let mut prefix_index: ahash::AHashMap<(&str, &str, &str), u32> = ahash::AHashMap::new();
        let mut component_table: Vec<Arc<str>> = Vec::new();
        let mut component_index: ahash::AHashMap<&str, u32> = ahash::AHashMap::new();
        let mut published_headers: Vec<CompactPublishedHeader> = Vec::new();
        let mut pub_hdr_index: ahash::AHashMap<(&str, &str, &str, &str, &str), u32> = ahash::AHashMap::new();

        let mut pages = Vec::with_capacity(request.pages.len());
        for rp in &request.pages {
            let pkey = (rp.page.parameter.as_ref(), rp.page.revision.as_ref(), rp.page.schema.as_ref());
            let prefix_idx = match prefix_index.get(&pkey) {
                Some(&idx) => idx,
                None => {
                    let idx = prefix_table.len() as u32;
                    prefix_table.push((rp.page.parameter.clone(), rp.page.revision.clone(), rp.page.schema.clone()));
                    prefix_index.insert(pkey, idx);
                    idx
                }
            };
            let comp_idx = match component_index.get(rp.page.component.as_ref()) {
                Some(&idx) => idx,
                None => {
                    let idx = component_table.len() as u32;
                    component_table.push(rp.page.component.clone());
                    component_index.insert(rp.page.component.as_ref(), idx);
                    idx
                }
            };
            let source_idx = Self::intern_source(&rp.source, &mut source_table, &mut source_index);
            let published = Self::intern_published(&rp.published, &mut published_headers, &mut pub_hdr_index);
            let layout_idx = rp
                .layout
                .as_ref()
                .map(|spec| Self::intern_layout(spec, &mut layout_table, &mut layout_index));
            let transform = rp.transform.as_ref().map(|tr| {
                let additional_sources = tr
                    .additional_sources
                    .iter()
                    .map(|shard| CompactRemoteShard {
                        source_idx: Self::intern_source(&shard.source, &mut source_table, &mut source_index),
                        published: Self::intern_published(&shard.published, &mut published_headers, &mut pub_hdr_index),
                        layout_idx: Self::intern_layout(&shard.layout, &mut layout_table, &mut layout_index),
                    })
                    .collect();
                let target_layout_idx = Self::intern_layout(&tr.target_layout, &mut layout_table, &mut layout_index);
                CompactRemoteTransform { additional_sources, target_layout_idx }
            });
            pages.push(CompactRemotePage {
                prefix_idx,
                comp_idx,
                page_id: rp.page.page_id,
                source_idx,
                published,
                layout_idx,
                transform,
                valid_bytes: rp.valid_bytes,
            });
        }
        Self {
            wire_version: COMPACT_REMOTE_WIRE_VERSION,
            namespace: request.namespace.clone(),
            token: request.token.clone(),
            provider: request.provider.clone(),
            epoch: request.epoch,
            allow_device: request.allow_device,
            speculative: request.speculative,
            transfer_protocol: request.transfer_protocol,
            allowed_source_media: request.allowed_source_media,
            layout_table,
            source_table,
            prefix_table,
            component_table,
            published_headers,
            pages,
        }
    }

    fn decode(self) -> Result<RemoteRequest> {
        if self.wire_version != COMPACT_REMOTE_WIRE_VERSION {
            return Err(DataFlowError::Invalid("unsupported compact remote wire version".into()));
        }
        let max_table = crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES * 4;
        if self.pages.len() > crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES
            || self.layout_table.len() > max_table
            || self.source_table.len() > max_table
            || self.prefix_table.len() > max_table
            || self.component_table.len() > max_table
            || self.published_headers.len() > max_table
        {
            return Err(DataFlowError::Invalid("compact remote wire table bound".into()));
        }
        let get_layout = |idx: u32| -> Result<crate::core::layout::LayoutSpec> {
            self.layout_table
                .get(idx as usize)
                .cloned()
                .ok_or_else(|| DataFlowError::Invalid("compact remote layout index out of bounds".into()))
        };
        let get_source = |idx: u32| -> Result<ReplicaKey> {
            self.source_table
                .get(idx as usize)
                .cloned()
                .ok_or_else(|| DataFlowError::Invalid("compact remote source index out of bounds".into()))
        };
        let decode_published = |cp: CompactPublishedReplica| -> Result<PublishedReplica> {
            let hdr = self
                .published_headers
                .get(cp.hdr as usize)
                .ok_or_else(|| DataFlowError::Invalid("compact remote published header out of bounds".into()))?;
            Ok(PublishedReplica {
                id: hdr.id.clone(),
                provider: hdr.provider.clone(),
                epoch: hdr.epoch.clone(),
                layout: hdr.layout.clone(),
                generation: cp.gen,
                slot: cp.slot,
                bytes: cp.bytes,
                state: hdr.state.clone(),
            })
        };
        let mut pages = Vec::with_capacity(self.pages.len());
        for cp in self.pages {
            let (parameter, revision, schema) = self
                .prefix_table
                .get(cp.prefix_idx as usize)
                .ok_or_else(|| DataFlowError::Invalid("compact remote prefix index out of bounds".into()))?;
            let component = self
                .component_table
                .get(cp.comp_idx as usize)
                .ok_or_else(|| DataFlowError::Invalid("compact remote component index out of bounds".into()))?;
            let source = get_source(cp.source_idx)?;
            let published = decode_published(cp.published)?;
            let layout = match cp.layout_idx {
                Some(idx) => Some(get_layout(idx)?),
                None => None,
            };
            let transform = match cp.transform {
                Some(tr) => {
                    let mut additional_sources = Vec::with_capacity(tr.additional_sources.len());
                    for shard in tr.additional_sources {
                        additional_sources.push(RemoteShard {
                            source: get_source(shard.source_idx)?,
                            published: decode_published(shard.published)?,
                            layout: get_layout(shard.layout_idx)?,
                        });
                    }
                    Some(RemoteTransform {
                        additional_sources,
                        target_layout: get_layout(tr.target_layout_idx)?,
                    })
                }
                None => None,
            };
            pages.push(RemotePage {
                page: PageIdentity {
                    parameter: parameter.clone(),
                    revision: revision.clone(),
                    schema: schema.clone(),
                    component: component.clone(),
                    page_id: cp.page_id,
                },
                source,
                published,
                layout,
                transform,
                valid_bytes: cp.valid_bytes,
            });
        }
        Ok(RemoteRequest {
            frozen: None,
            namespace: self.namespace,
            token: self.token,
            provider: self.provider,
            epoch: self.epoch,
            pages,
            allow_device: self.allow_device,
            speculative: self.speculative,
            transfer_protocol: self.transfer_protocol,
            allowed_source_media: self.allowed_source_media,
            typed: None,
        })
    }
}

fn compact_frame_digest(frame: &[u8]) -> [u8; 32] {
    let trimmed = frame.strip_suffix(b"\n").unwrap_or(frame);
    *blake3::hash(trimmed).as_bytes()
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthorizedRequestCopy {
    pub grant:crate::global_param::transfers::RequestCopyGrant,
    pub operation_id:u64,pub action:RequestCopyAction,
}
#[derive(Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum RequestCopyAction {
    Submit {copy:crate::service::transfers::RequestCopy},
    Observe {wait_ms:u64},
    Cancel,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestCopyRequest {
    pub namespace:String,pub token:String,pub provider:String,pub epoch:u64,
    pub request_copy:AuthorizedRequestCopy,
}
fn default_peer_read_page_count() -> usize { 1 }
fn is_unit_peer_read_page_count(value: &usize) -> bool { *value == 1 }
pub const PEER_SESSION_READ_MAX_PAGES: usize = 4096;

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionReadItem {
    pub component:String,
    pub rank:u32,
    pub page_idx:usize,
    #[serde(default="default_peer_read_page_count",skip_serializing_if="is_unit_peer_read_page_count")]
    pub page_count:usize,
    pub expected_bytes:usize,
}
impl PeerSessionReadItem {
    pub fn expanded_page_count(&self) -> Result<usize> {
        if self.page_count == 0 {
            return Err(DataFlowError::Invalid("peer session read item page_count must be positive".into()));
        }
        let _ = self.page_idx.checked_add(self.page_count)
            .ok_or_else(|| DataFlowError::Invalid("peer session read item page range overflow".into()))?;
        Ok(self.page_count)
    }
}
impl PeerSessionReadSelector {
    pub fn total_pages(&self) -> Result<usize> {
        let mut total = 0usize;
        for item in &self.items {
            let count = item.expanded_page_count()?;
            total = total.checked_add(count)
                .ok_or_else(|| DataFlowError::Invalid("peer session read page count overflow".into()))?;
        }
        Ok(total)
    }
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionReadSelector {
    pub session_id:String,
    pub parameter:String,
    pub revision:String,
    pub domain_key:String,
    pub epoch:u64,
    pub items:Vec<PeerSessionReadItem>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionReadRequest {
    pub namespace:String,
    pub token:String,
    pub provider:String,
    pub epoch:u64,
    #[serde(default,skip_serializing_if="is_false")]
    pub allow_device:bool,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub transfer_protocol:Option<crate::transfer_engine::Protocol>,
    pub peer_read:PeerSessionReadSelector,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum PeerSessionControlAction {
    EnsureSlots {
        session_id:String,
        parameter:String,
        revision:String,
        #[serde(default)]
        domain_key:String,
        page_size:usize,
        target_pages:usize,
        ttl_ms:u64,
        #[serde(default,skip_serializing_if="Option::is_none")]
        wait_timeout_ms:Option<u64>,
        caller:crate::global_param::peer_session::PeerParticipant,
        #[serde(default)]
        peers:Vec<crate::global_param::peer_session::PeerParticipant>,
    },
    CommitSync {
        session_id:String,
        parameter:String,
        revision:String,
        #[serde(default)]
        domain_key:String,
        source_endpoint:String,
        source_epoch:u64,
        source_domain_key:String,
        source_components:Vec<crate::global_param::peer_session::PeerComponentDescriptor>,
        token_offset:usize,
        token_len:usize,
        page_size:usize,
        epoch:u64,
        sync_mode:crate::global_param::peer_session::PeerSyncMode,
        meta:crate::global_param::peer_session::PeerSessionMeta,
    },
    ReleaseSession {
        session_id:String,
        parameter:String,
        revision:String,
        #[serde(default)]
        domain_key:String,
        cancel:bool,
        reason:String,
    },
    LookupPages {
        parameter:String,
        revision:String,
        schema:String,
        components:Vec<String>,
        page_ids:Vec<u64>,
    },
    AckHandoffExported {
        parameter:String,
        revision:String,
        schema:String,
        components:Vec<String>,
        page_ids:Vec<u64>,
    },
    Ping,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerLookupReplicaTemplate {
    pub id:Arc<str>,
    pub provider:String,
    pub epoch:String,
    pub layout:String,
    pub bytes:String,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerLookupReply {
    pub templates:Vec<PeerLookupReplicaTemplate>,
    pub entries:Vec<(u32,u32,u32,u64,u32)>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionControlRequest {
    pub namespace:String,
    pub token:String,
    pub provider:String,
    #[serde(default)]
    pub epoch:u64,
    #[serde(default,skip_serializing_if="is_false")]
    pub keepalive:bool,
    pub peer_session:PeerSessionControlAction,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionControlReply {
    pub provider:String,
    pub epoch:u64,
    pub result:serde_json::Value,
}
pub type PeerSessionControlHandler=dyn Fn(PeerSessionControlAction)->RemoteFuture<serde_json::Value>+Send+Sync;
pub type PeerSessionReadHandler=dyn Fn(PeerSessionReadRequest,TcpStream)->RemoteFuture<RemoteDescriptor>+Send+Sync;

pub struct PeerSessionRemoteClient {
    namespace:String,
    token:String,
    peers:Arc<PeerAllowlist>,
    timeout:Duration,
    control_pool:parking_lot::Mutex<std::collections::HashMap<SocketAddr,Vec<TcpStream>>>,
}
impl PeerSessionRemoteClient {
    pub fn new(config:&RemoteConfig)->Result<Self> {
        Self::with_allowlist(config,PeerAllowlist::from_static(&config.allowed_peers))
    }
    pub fn with_allowlist(config:&RemoteConfig,peers:Arc<PeerAllowlist>)->Result<Self> {
        config.validate()?;
        let token=std::env::var(&config.token_env).map_err(|_|DataFlowError::Invalid("remote secret environment variable is unavailable".into()))?;
        if !(32..=4096).contains(&token.len()) {
            return Err(DataFlowError::Invalid("remote peer session secret bound".into()));
        }
        Ok(Self {
            namespace:config.namespace.clone(),
            token,
            peers,
            timeout:Duration::from_millis(config.handshake_ms),
            control_pool:parking_lot::Mutex::new(std::collections::HashMap::new()),
        })
    }
    fn parse_peer_address(&self,provider:&str)->Result<SocketAddr> {
        let address:SocketAddr=provider.parse().map_err(|_|DataFlowError::Invalid("peer session control address".into()))?;
        if !self.peers.contains(&address.ip()) {
            return Err(DataFlowError::Invalid("peer session target outside configured peer set".into()));
        }
        Ok(address)
    }
    pub fn idle_control_connections(&self,provider:&str)->usize {
        let Ok(address)=self.parse_peer_address(provider) else {return 0;};
        self.control_pool.lock().get(&address).map_or(0,Vec::len)
    }
    fn pop_pooled_control(&self,address:SocketAddr)->Option<TcpStream> {
        let mut pool=self.control_pool.lock();
        let entries=pool.get_mut(&address)?;
        let stream=entries.pop();
        if entries.is_empty() {
            pool.remove(&address);
        }
        stream
    }
    fn push_pooled_control(&self,address:SocketAddr,stream:TcpStream) {
        let mut pool=self.control_pool.lock();
        let entries=pool.entry(address).or_default();
        if entries.len()<PEER_CONTROL_POOL_MAX_IDLE_PER_PEER {
            entries.push(stream);
        } else {
            let _=stream.shutdown(Shutdown::Both);
        }
    }
    fn clear_pooled_control(&self,address:SocketAddr) {
        if let Some(stale)=self.control_pool.lock().remove(&address) {
            for stream in stale {
                let _=stream.shutdown(Shutdown::Both);
            }
        }
    }
    pub async fn control(
        &self,
        provider:&str,
        expected_epoch:u64,
        action:PeerSessionControlAction,
        timeout_override:Option<Duration>,
    )->Result<PeerSessionControlReply> {
        let address=self.parse_peer_address(provider)?;
        let request=PeerSessionControlRequest {
            namespace:self.namespace.clone(),
            token:self.token.clone(),
            provider:provider.to_owned(),
            epoch:expected_epoch,
            keepalive:true,
            peer_session:action,
        };
        let timeout=timeout_override.unwrap_or(self.timeout);
        if let Some(mut pooled)=self.pop_pooled_control(address) {
            match exchange_peer_session_control(&mut pooled,&request,timeout).await {
                Ok((Ok(reply),reusable))=>{
                    if reusable {
                        self.push_pooled_control(address,pooled);
                    } else {
                        let _=pooled.shutdown(Shutdown::Both);
                    }
                    return Ok(reply);
                }
                Ok((Err(error),reusable))=>{
                    if reusable {
                        self.push_pooled_control(address,pooled);
                    } else {
                        let _=pooled.shutdown(Shutdown::Both);
                        if matches!(error,DataFlowError::Stale(_)) {
                            self.clear_pooled_control(address);
                        }
                    }
                    return Err(error);
                }
                Err(DataFlowError::Io(io_err)) if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::BrokenPipe
                        | std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::UnexpectedEof
                        | std::io::ErrorKind::ConnectionAborted
                ) => {
                    let _=pooled.shutdown(Shutdown::Both);
                }
                Err(error)=>{
                    let _=pooled.shutdown(Shutdown::Both);
                    if matches!(error,DataFlowError::Stale(_)) {
                        self.clear_pooled_control(address);
                    }
                    return Err(error);
                }
            }
        }
        let (reply,stream)=connect_peer_session_control_keepalive(address,&request,timeout).await?;
        if let Some(stream)=stream {
            self.push_pooled_control(address,stream);
        }
        Ok(reply)
    }
    pub async fn connect_read(
        &self,
        provider:&str,
        expected_epoch:u64,
        allow_device:bool,
        transfer_protocol:Option<crate::transfer_engine::Protocol>,
        selector:PeerSessionReadSelector,
    )->Result<(RemoteDescriptor,TcpStream)> {
        let address=self.parse_peer_address(provider)?;
        let request=PeerSessionReadRequest {
            namespace:self.namespace.clone(),
            token:self.token.clone(),
            provider:provider.to_owned(),
            epoch:expected_epoch,
            allow_device,
            transfer_protocol,
            peer_read:selector,
        };
        connect_peer_session_read(address,&request,self.timeout).await
    }
    /// Best-effort post-commit notification releasing bounded PD handoff
    /// protection on `provider` after a multi-wave materialization has fully
    /// verified and published all pages on the receiver.
    pub async fn ack_handoff_exported(
        &self,
        provider: &str,
        expected_epoch: u64,
        parameter: String,
        revision: String,
        schema: String,
        components: Vec<String>,
        page_ids: Vec<u64>,
    ) -> Result<()> {
        if components.is_empty() || page_ids.is_empty() {
            return Ok(());
        }
        let action = PeerSessionControlAction::AckHandoffExported {
            parameter,
            revision,
            schema,
            components,
            page_ids,
        };
        let _ = self
            .control(
                provider,
                expected_epoch,
                action,
                Some(self.timeout.min(Duration::from_secs(2))),
            )
            .await?;
        Ok(())
    }
}
impl crate::global_param::transfers::PeerPageLookup for PeerSessionRemoteClient {
    fn lookup_peer_pages<'a>(
        &'a self,
        mut peers: Vec<String>,
        parameter: String,
        revision: String,
        schema: String,
        components: Vec<String>,
        page_ids: Vec<u64>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = Result<
                        std::collections::HashMap<(Arc<str>, u64), Vec<PublishedReplica>>,
                    >,
                > + Send
                + 'a,
        >,
    > {
        Box::pin(async move {
            let mut merged: std::collections::HashMap<(Arc<str>, u64), Vec<PublishedReplica>> =
                std::collections::HashMap::new();
            if peers.is_empty() || components.is_empty() || page_ids.is_empty() {
                return Ok(merged);
            }
            let max_peers = crate::global_param::limits::PEER_FALLBACK_LOOKUP_MAX_PEERS
                .max(crate::global_param::limits::PEER_SESSION_MAX_PEERS);
            if peers.len() > max_peers {
                peers.truncate(max_peers);
            }
            let comp_arcs: Vec<Arc<str>> = components.iter().map(|c| Arc::<str>::from(c.as_str())).collect();
            let action = PeerSessionControlAction::LookupPages {
                parameter,
                revision,
                schema,
                components,
                page_ids: page_ids.clone(),
            };
            let mut merge_reply = |raw: serde_json::Value| {
                let Ok(parsed) = serde_json::from_value::<PeerLookupReply>(raw) else {
                    return;
                };
                for (comp_idx, page_idx, tpl_idx, generation, slot) in parsed.entries {
                    let Some(comp) = comp_arcs.get(comp_idx as usize) else { continue };
                    let Some(&page_id) = page_ids.get(page_idx as usize) else { continue };
                    let Some(tpl) = parsed.templates.get(tpl_idx as usize) else { continue };
                    let replica = PublishedReplica {
                        id: tpl.id.clone(),
                        provider: tpl.provider.clone(),
                        epoch: tpl.epoch.clone(),
                        layout: tpl.layout.clone(),
                        generation: generation.to_string(),
                        slot: slot.to_string(),
                        bytes: tpl.bytes.clone(),
                        state: "ready".into(),
                    };
                    let list = merged.entry((comp.clone(), page_id)).or_default();
                    if !list.iter().any(|existing| existing.id == replica.id) {
                        list.push(replica);
                    }
                }
            };
            if peers.len() == 1 {
                if let Ok(reply) = self.control(&peers[0], 0, action, None).await {
                    merge_reply(reply.result);
                }
                return Ok(merged);
            }
            let concurrency = std::num::NonZeroUsize::new(peers.len().min(16)).unwrap();
            let results = omni_native_runtime::task::collect_bounded(
                peers.into_iter().map(|peer| {
                    let action = action.clone();
                    async move { self.control(&peer, 0, action, None).await }
                }),
                concurrency,
            )
            .await;
            for res in results {
                if let Ok(reply) = res {
                    merge_reply(reply.result);
                }
            }
            Ok(merged)
        })
    }
    fn ack_handoff_exported<'a>(
        &'a self,
        provider: String,
        expected_epoch: u64,
        parameter: String,
        revision: String,
        schema: String,
        components: Vec<String>,
        page_ids: Vec<u64>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            PeerSessionRemoteClient::ack_handoff_exported(
                self,
                &provider,
                expected_epoch,
                parameter,
                revision,
                schema,
                components,
                page_ids,
            )
            .await
        })
    }
}
/// Immutable outbound transport configuration. The grant stays owned by its
/// original writer; this client has no operation, allocation or lease table.
pub struct RequestCopyClient {
    namespace:String,token:String,peers:Arc<PeerAllowlist>,timeout:Duration,
}
impl RequestCopyClient {
    pub fn new(config:&RemoteConfig)->Result<Self> {
        Self::with_allowlist(config,PeerAllowlist::from_static(&config.allowed_peers))
    }
    pub fn with_allowlist(config:&RemoteConfig,peers:Arc<PeerAllowlist>)->Result<Self> {
        config.validate()?;
        let token=std::env::var(&config.token_env).map_err(|_|DataFlowError::Invalid("remote secret environment variable is unavailable".into()))?;
        if !(32..=4096).contains(&token.len()) {return Err(DataFlowError::Invalid("remote copy secret bound".into()));}
        Ok(Self {namespace:config.namespace.clone(),token,peers,timeout:Duration::from_millis(config.handshake_ms)})
    }
    pub async fn dispatch(&self,provider:String,request_copy:AuthorizedRequestCopy)->Result<serde_json::Value> {
        let address:SocketAddr=provider.parse().map_err(|_|DataFlowError::Invalid("copy target control address".into()))?;
        if !self.peers.contains(&address.ip()) {return Err(DataFlowError::Invalid("copy target outside configured peer set".into()));}
        let request=RequestCopyRequest {namespace:self.namespace.clone(),token:self.token.clone(),provider,
            epoch:request_copy.grant.owner.epoch,request_copy};
        connect_request_copy(address,&request,self.timeout).await
    }
}
pub type RequestCopyHandler=dyn Fn(AuthorizedRequestCopy)->RemoteFuture<serde_json::Value>+Send+Sync;
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreloadSelector {pub session:String,pub target:crate::global_param::transfers::PreloadTarget,
    #[serde(default,skip_serializing_if="Option::is_none")]pub batch:Option<PreloadBatchAttachment>,
    #[serde(default,skip_serializing_if="Option::is_none")]pub install:Option<PreloadBatchInstall>}
/// The publication owner supplies the complete immutable source roster. The
/// receiver creates its ordinary request owner; subsequent sources attach to
/// the returned admission. Observed connections never determine membership.
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreloadBatchInstall {
    pub members:Vec<crate::global_param::transfers::PreloadSourceAssignment>,
    pub member:crate::global_param::transfers::PreloadSourceMember,
}
impl PreloadBatchInstall {
    pub fn validate(&self)->Result<()> {
        if self.members.is_empty() || self.members.len()>64 || !self.members.iter().any(|entry|entry.source==self.member) {
            return Err(DataFlowError::Invalid("preload installation requires complete roster and declared initial source".into()));
        }
        let mut unique=std::collections::BTreeSet::new();
        for entry in &self.members {
            entry.validate()?;
            if !unique.insert(&entry.source.participant) {return Err(DataFlowError::Invalid("duplicate preload installation source".into()));}
        }
        Ok(())
    }
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreloadBatchAttachment {pub receiver:PreloadAdmission,pub member:crate::global_param::transfers::PreloadSourceMember}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreloadRequest {pub namespace:String,pub token:String,pub provider:String,pub epoch:u64,pub preload:PreloadSelector}
#[derive(Clone,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct PreloadAdmission {pub owner:crate::lifecycle::OwnerToken,pub request:u64,pub operation:u64}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetirementSelector {pub owner:crate::lifecycle::OwnerToken,pub request:u64}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetirementRequest {pub namespace:String,pub token:String,pub provider:String,pub epoch:u64,pub retirement:RetirementSelector}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SessionRead {pub key:String,pub nonce:String,pub revision:u64,pub known_revision:Option<u64>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SessionRequest {pub namespace:String,pub token:String,pub provider:String,pub epoch:u64,pub session_state:SessionRead}
type SessionHandler=dyn Fn(&SessionRead)->Result<crate::global_param::metadata::redis::SessionWireDocument>+Send+Sync;
#[derive(Serialize,Deserialize)]
#[serde(tag="status",rename_all="snake_case",deny_unknown_fields)]
enum Reply {CopyResult {provider:String,epoch:u64,operation_id:u64,result:serde_json::Value},PeerSessionResult {provider:String,epoch:u64,result:serde_json::Value},PeerSessionReadOk {provider:String,epoch:u64,request_digest:[u8;32],data:RemoteDescriptor},SessionMoved,Session {provider:String,epoch:u64,offset:usize,chunk:String,complete:bool},Retirement {provider:String,epoch:u64,owner:crate::lifecycle::OwnerToken,request:u64,retired:bool},Ok {provider:String,epoch:u64,#[serde(default,skip_serializing_if="Option::is_none")]request_digest:Option<[u8;32]>,#[serde(default,skip_serializing_if="Vec::is_empty")]pages:Vec<RemotePage>,#[serde(default,skip_serializing_if="Option::is_none")]typed:Option<Vec<crate::global_param::transfers::RemoteTensorSelector>>,#[serde(default,skip_serializing_if="Option::is_none")]frozen:Option<FrozenRemoteSelector>,data:RemoteDescriptor},PreloadAccepted {provider:String,epoch:u64,admission:PreloadAdmission},Busy {message:String},Error {message:String}}
use crate::global_param::limits::PRELOAD_CONTROL_FRAME_BYTES as FRAME_BYTES;
use crate::global_param::limits::REMOTE_REQUEST_FRAME_BYTES;
#[path="remote_materializer.rs"]
mod materializer;
pub use materializer::RemoteMaterializer;
pub type RemoteFuture<T> = std::pin::Pin<Box<dyn std::future::Future<Output=Result<T>>+Send>>;
type Handler=dyn Fn(Arc<RemoteRequest>,TcpStream)->RemoteFuture<RemoteDescriptor>+Send+Sync;
pub struct RemoteConnectionPermit(Arc<AtomicUsize>);
impl Drop for RemoteConnectionPermit {fn drop(&mut self) {self.0.fetch_sub(1,Ordering::AcqRel);}}
pub type RetirementHandler=dyn Fn(crate::lifecycle::OwnerToken,u64)->Result<bool>+Send+Sync;
pub type PreloadHandler=dyn Fn(PreloadRequest,TcpStream,Arc<RemoteConnectionPermit>)->RemoteFuture<PreloadAdmission>+Send+Sync;
struct HandshakePermit {
    live_tasks:Arc<AtomicUsize>,
    handshakes:Arc<AtomicUsize>,
    holding_handshake:bool,
    wake:Arc<omni_native_runtime::io::Notify>,
    failed:Arc<AtomicBool>,
    finished:bool,
}
impl HandshakePermit {
    fn release_for_idle(&mut self) {
        if self.holding_handshake {
            self.holding_handshake = false;
            self.handshakes.fetch_sub(1, Ordering::AcqRel);
        }
    }
    fn reacquire_from_idle(&mut self, max_connections: usize) -> Result<()> {
        if !self.holding_handshake {
            self.handshakes
                .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                    (count < max_connections).then_some(count + 1)
                })
                .map_err(|_| DataFlowError::Capacity("remote connection capacity is full".into()))?;
            self.holding_handshake = true;
        }
        Ok(())
    }
}
impl Drop for HandshakePermit {
    fn drop(&mut self) {
        if !self.finished {self.failed.store(true,Ordering::Release);}
        if self.holding_handshake {
            self.holding_handshake = false;
            self.handshakes.fetch_sub(1,Ordering::AcqRel);
        }
        self.live_tasks.fetch_sub(1,Ordering::AcqRel);
        self.wake.notify_waiters();
    }
}
struct ServerShutdown {
    pending:Option<omni_native_runtime::promise::Promise<std::result::Result<(),String>>>,
    outcome:Option<std::result::Result<(),String>>,
}
pub struct RemoteServer {
    address:SocketAddr,
    listener:omni_native_runtime::io::tcp::Listener,
    closing:Arc<AtomicBool>,
    closing_wake:Arc<omni_native_runtime::io::Notify>,
    done:omni_native_runtime::io::StateMutex<ServerShutdown>,
}
impl RemoteServer {
    /// Startup registration is synchronous; each accepted connection thereafter
    /// runs on the shared Task/owned IO contracts, never a dedicated thread.
    pub fn start(config:RemoteConfig,provider:String,epoch:u64,handler:Arc<Handler>)->Result<Self> {
        Self::start_with_handlers(config,provider,epoch,handler,None,None)
    }
    pub fn start_with_handlers(config:RemoteConfig,provider:String,epoch:u64,handler:Arc<Handler>,preload:Option<Arc<PreloadHandler>>,retirement:Option<Arc<RetirementHandler>>)->Result<Self> {
        Self::start_with_session_handler(config,provider,epoch,handler,preload,retirement,None,None)
    }
    pub(crate) fn start_with_session_handler(config:RemoteConfig,provider:String,epoch:u64,handler:Arc<Handler>,preload:Option<Arc<PreloadHandler>>,retirement:Option<Arc<RetirementHandler>>,session:Option<Arc<SessionHandler>>,copy:Option<Arc<RequestCopyHandler>>)->Result<Self> {
        Self::start_with_session_listener(config,provider,epoch,handler,preload,retirement,session,copy,None)
    }
    pub(crate) fn start_with_peer_session_handlers(
        config:RemoteConfig,
        provider:String,
        epoch:u64,
        handler:Arc<Handler>,
        preload:Option<Arc<PreloadHandler>>,
        retirement:Option<Arc<RetirementHandler>>,
        session:Option<Arc<SessionHandler>>,
        copy:Option<Arc<RequestCopyHandler>>,
        peer_control:Option<Arc<PeerSessionControlHandler>>,
        peer_read:Option<Arc<PeerSessionReadHandler>>,
        bound:Option<TcpListener>,
    )->Result<Self> {
        let allowlist=PeerAllowlist::from_static(&config.allowed_peers);
        Self::start_internal(config,allowlist,provider,epoch,handler,preload,retirement,session,copy,peer_control,peer_read,bound)
    }
    pub(crate) fn start_with_peer_session_handlers_and_allowlist(
        config:RemoteConfig,
        allowlist:Arc<PeerAllowlist>,
        provider:String,
        epoch:u64,
        handler:Arc<Handler>,
        preload:Option<Arc<PreloadHandler>>,
        retirement:Option<Arc<RetirementHandler>>,
        session:Option<Arc<SessionHandler>>,
        copy:Option<Arc<RequestCopyHandler>>,
        peer_control:Option<Arc<PeerSessionControlHandler>>,
        peer_read:Option<Arc<PeerSessionReadHandler>>,
        bound:Option<TcpListener>,
    )->Result<Self> {
        Self::start_internal(config,allowlist,provider,epoch,handler,preload,retirement,session,copy,peer_control,peer_read,bound)
    }
    /// Adopt an already bound listener without releasing its port reservation.
    /// Used when the provider identity must contain the selected ephemeral port.
    pub(crate) fn start_with_session_listener(config:RemoteConfig,provider:String,epoch:u64,handler:Arc<Handler>,preload:Option<Arc<PreloadHandler>>,retirement:Option<Arc<RetirementHandler>>,session:Option<Arc<SessionHandler>>,copy:Option<Arc<RequestCopyHandler>>,bound:Option<TcpListener>)->Result<Self> {
        let allowlist=PeerAllowlist::from_static(&config.allowed_peers);
        Self::start_internal(config,allowlist,provider,epoch,handler,preload,retirement,session,copy,None,None,bound)
    }
    fn start_internal(
        config:RemoteConfig,
        allowlist:Arc<PeerAllowlist>,
        provider:String,
        epoch:u64,
        handler:Arc<Handler>,
        preload:Option<Arc<PreloadHandler>>,
        retirement:Option<Arc<RetirementHandler>>,
        session:Option<Arc<SessionHandler>>,
        copy:Option<Arc<RequestCopyHandler>>,
        peer_control:Option<Arc<PeerSessionControlHandler>>,
        peer_read:Option<Arc<PeerSessionReadHandler>>,
        bound:Option<TcpListener>,
    )->Result<Self> {
        config.validate()?;
        let token=std::env::var(&config.token_env).map_err(|_|DataFlowError::Invalid("remote secret environment variable is unavailable".into()))?;
        if token.len()<32 || token.len()>4096 {return Err(DataFlowError::Invalid("remote secret length must be 32..4096".into()));}
        if provider.is_empty() || epoch==0 {return Err(DataFlowError::Invalid("remote provider identity".into()));}
        let socket=match bound {Some(socket)=>{
            if socket.local_addr()?!=config.bind {return Err(DataFlowError::Invalid("bound remote listener address differs from configuration".into()));}socket
        },None=>TcpListener::bind(config.bind)?};let address=socket.local_addr()?;
        let listener=omni_native_runtime::io::tcp::Listener::from_std(socket)?;
        let accepts=listener.clone();let config=Arc::new(config);let token=Arc::new(token);
        let active=Arc::new(AtomicUsize::new(0));
        let handshakes=Arc::new(AtomicUsize::new(0));
        let live_tasks=Arc::new(AtomicUsize::new(0));
        let max_live_tasks=config.max_connections.saturating_mul(4).max(config.max_connections);
        let drained=Arc::new(omni_native_runtime::io::Notify::new());
        let closing=Arc::new(AtomicBool::new(false));
        let closing_wake=Arc::new(omni_native_runtime::io::Notify::new());
        let loop_closing=closing.clone();
        let loop_closing_wake=closing_wake.clone();
        let (complete,done)=omni_native_runtime::promise::promise();
        let failed=Arc::new(AtomicBool::new(false));
        omni_native_runtime::task::Task::try_spawn_background(async move {
            let listening=omni_native_runtime::task::catch_unwind(async {
            loop {
                let (mut channel,peer)=match accepts.accept().await {Ok(Some(value))=>value,Ok(None)=>break,Err(_)=>{failed.store(true,Ordering::Release);break;}};
                if !allowlist.contains(&peer.ip()) {
                    if crate::util::ttft_diagnostics_enabled() {
                        eprintln!("[ttft.v2.remote.peer_rejected] provider={provider} peer={}",peer.ip());
                    }
                    let _=channel.shutdown(Shutdown::Both);continue;
                }
                if handshakes.try_update(Ordering::AcqRel,Ordering::Acquire,|count|
                    (count<config.max_connections).then_some(count+1)).is_err() {
                    let _=send_reply(&mut channel,&Reply::Busy {message:"remote connection capacity is full".into()},config.handshake_ms.min(100)).await;
                    // Half-close write side only so clients still writing a large
                    // handshake frame can read Reply::Busy instead of getting RST.
                    let _=channel.shutdown(Shutdown::Write);continue;
                }
                if live_tasks.try_update(Ordering::AcqRel,Ordering::Acquire,|count|
                    (count<max_live_tasks).then_some(count+1)).is_err() {
                    handshakes.fetch_sub(1,Ordering::AcqRel);
                    let _=send_reply(&mut channel,&Reply::Busy {message:"remote connection capacity is full".into()},config.handshake_ms.min(100)).await;
                    let _=channel.shutdown(Shutdown::Write);continue;
                }
                let permit=HandshakePermit {live_tasks:live_tasks.clone(),handshakes:handshakes.clone(),holding_handshake:true,wake:drained.clone(),failed:failed.clone(),finished:false};
                let worker_failed=failed.clone();
                let (config,provider,handler,active,token,preload,retirement,session,copy,peer_control,peer_read)=(config.clone(),provider.clone(),handler.clone(),active.clone(),token.clone(),preload.clone(),retirement.clone(),session.clone(),copy.clone(),peer_control.clone(),peer_read.clone());
                let conn_closing=loop_closing.clone();
                let conn_closing_wake=loop_closing_wake.clone();
                if omni_native_runtime::task::Task::try_spawn_background(async move {
                    let mut permit=permit;
                    let result=omni_native_runtime::task::catch_unwind(handle_connection(&mut channel,&config,&token,&provider,epoch,&handler,preload.as_ref(),retirement.as_ref(),session.as_ref(),copy.as_ref(),peer_control.as_ref(),peer_read.as_ref(),active,&mut permit,conn_closing,conn_closing_wake)).await
                        .unwrap_or_else(|_| {worker_failed.store(true,Ordering::Release);Err(DataFlowError::Quarantined("remote handshake unwound before confirmed completion".into()))});
                    if let Err(error)=result {
                        if crate::util::ttft_diagnostics_enabled() {
                            eprintln!("[ttft.v2.remote.handshake_failure] provider={provider} error={error}");
                        }
                        if matches!(error,DataFlowError::Quarantined(_)) {worker_failed.store(true,Ordering::Release);}
                        let reply=if matches!(error,DataFlowError::Capacity(_)|DataFlowError::Busy(_)) {Reply::Busy {message:error.to_string()}} else {Reply::Error {message:error.to_string()}};
                        let _=send_reply(&mut channel,&reply,config.handshake_ms).await;
                        let _=channel.shutdown(Shutdown::Both);
                    }
                    permit.finished=true;
                }).is_err() {failed.store(true,Ordering::Release);break;}
            }
            }).await;
            if listening.is_err() {failed.store(true,Ordering::Release);}
            loop {
                let mut notified=std::pin::pin!(drained.notified());notified.as_mut().enable();
                if live_tasks.load(Ordering::Acquire)==0 {break;}
                notified.await;
            }
            complete.resolve(if failed.load(Ordering::Acquire) {Err("remote admission/handshake task did not finish normally".into())} else {Ok(())});
        }).map_err(|_|DataFlowError::Stopping)?;
        Ok(Self {address,listener,closing,closing_wake,done:omni_native_runtime::io::StateMutex::new(ServerShutdown {pending:Some(done),outcome:None})})
    }
    pub fn address(&self)->SocketAddr {self.address}
    pub async fn shutdown(&self)->Result<()> {
        self.closing.store(true,Ordering::Release);
        self.closing_wake.notify_waiters();
        self.listener.close();
        let mut state=self.done.lock_async().await;
        if state.outcome.is_none() {
            let result=state.pending.as_mut().expect("shutdown receipt").await
                .unwrap_or_else(||Err("remote admission task lost its completion receipt".into()));
            state.pending.take();state.outcome=Some(result);
        }
        state.outcome.as_ref().unwrap().clone().map_err(DataFlowError::Quarantined)
    }
}
impl Drop for RemoteServer {
    fn drop(&mut self) {
        self.closing.store(true,Ordering::Release);
        self.closing_wake.notify_waiters();
        self.listener.close();
    }
}
async fn send_reply(channel:&mut TcpStream,reply:&Reply,timeout_ms:u64)->Result<()> {
    let mut frame=serde_json::to_vec(reply)?;frame.push(b'\n');
    write_frame(channel,&frame,Duration::from_millis(timeout_ms)).await
}
async fn handle_connection(channel:&mut TcpStream,config:&RemoteConfig,token:&str,provider:&str,epoch:u64,
    handler:&Arc<Handler>,preload:Option<&Arc<PreloadHandler>>,retirement:Option<&Arc<RetirementHandler>>,session:Option<&Arc<SessionHandler>>,copy:Option<&Arc<RequestCopyHandler>>,peer_control:Option<&Arc<PeerSessionControlHandler>>,peer_read:Option<&Arc<PeerSessionReadHandler>>,active:Arc<AtomicUsize>,permit:&mut HandshakePermit,
    closing:Arc<AtomicBool>,closing_wake:Arc<omni_native_runtime::io::Notify>)->Result<()> {
    let _=channel.set_nodelay(true);
    let _=omni_native_runtime::io::tcp::configure_keepalive(
        channel,
        omni_native_runtime::io::tcp::DEFAULT_KEEPALIVE_IDLE_SECS,
        omni_native_runtime::io::tcp::DEFAULT_KEEPALIVE_INTERVAL_SECS,
        omni_native_runtime::io::tcp::DEFAULT_KEEPALIVE_COUNT,
        omni_native_runtime::io::tcp::DEFAULT_TCP_USER_TIMEOUT_MS,
    );
    let frame=read_frame_bounded(channel,REMOTE_REQUEST_FRAME_BYTES,Duration::from_millis(config.handshake_ms)).await?;
    active.try_update(Ordering::AcqRel,Ordering::Acquire,|count|(count<config.max_connections).then_some(count+1))
        .map_err(|_|DataFlowError::Capacity("remote active connection budget".into()))?;
    let mut count=Arc::new(RemoteConnectionPermit(active.clone()));
    // Frame IO wakes this native Task; JSON and metadata never execute on the
    // two readiness workers. All accepted resource owners survive IO waits.
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum IncomingFrame {
        PeerSessionControl(PeerSessionControlRequest),
        PeerSessionRead(PeerSessionReadRequest),
        RequestCopy(RequestCopyRequest),
        Session(SessionRequest),
        Retirement(RetirementRequest),
        Preload(PreloadRequest),
        CompactRemote(CompactRemoteRequest),
        Remote(RemoteRequest),
    }
    // Stream-deserialize the hot PeerSessionRead / PeerSessionControl /
    // CompactRemoteRequest / RemoteRequest paths directly without buffering
    // into an untagged serde Content DOM.
    let incoming:IncomingFrame=if frame.windows(11).any(|w| w == b"\"peer_read\"") {
        match serde_json::from_slice::<PeerSessionReadRequest>(&frame) {
            Ok(request)=>IncomingFrame::PeerSessionRead(request),
            Err(_)=>serde_json::from_slice(&frame)?,
        }
    } else if frame.windows(14).any(|w| w == b"\"peer_session\"") {
        match serde_json::from_slice::<PeerSessionControlRequest>(&frame) {
            Ok(request)=>IncomingFrame::PeerSessionControl(request),
            Err(_)=>serde_json::from_slice(&frame)?,
        }
    } else if frame.windows(14).any(|w| w == b"\"wire_version\"") {
        match serde_json::from_slice::<CompactRemoteRequest>(&frame) {
            Ok(compact)=>IncomingFrame::CompactRemote(compact),
            Err(_)=>serde_json::from_slice(&frame)?,
        }
    } else {
        match serde_json::from_slice::<RemoteRequest>(&frame) {
            Ok(request)=>IncomingFrame::Remote(request),
            Err(_)=>serde_json::from_slice(&frame)?,
        }
    };
    if !matches!(incoming, IncomingFrame::CompactRemote(_) | IncomingFrame::Remote(_) | IncomingFrame::Preload(_) | IncomingFrame::PeerSessionControl(_) | IncomingFrame::PeerSessionRead(_)) && frame.len() > FRAME_BYTES {
        return Err(DataFlowError::Invalid("control handshake frame bound".into()));
    }
    if let IncomingFrame::PeerSessionControl(mut request)=incoming {
        let handler=peer_control.ok_or_else(||DataFlowError::Invalid("peer session control service unavailable".into()))?;
        loop {
            authenticate_peer_identity(config,token,provider,epoch,&request.namespace,&request.token,&request.provider,request.epoch)?;
            let keepalive=request.keepalive;
            match handler(request.peer_session).await {
                Ok(result)=>{
                    send_reply(channel,&Reply::PeerSessionResult {provider:provider.into(),epoch,result},config.handshake_ms).await?;
                }
                Err(error)=>{
                    let reply=if matches!(error,DataFlowError::Capacity(_)|DataFlowError::Busy(_)) {
                        Reply::Busy {message:error.to_string()}
                    } else {
                        Reply::Error {message:error.to_string()}
                    };
                    send_reply(channel,&reply,config.handshake_ms).await?;
                    if !keepalive || matches!(error,DataFlowError::Quarantined(_)|DataFlowError::Stopping) {
                        return Ok(());
                    }
                }
            }
            if !keepalive || closing.load(Ordering::Acquire) {
                return Ok(());
            }
            drop(count);
            permit.release_for_idle();
            match omni_native_runtime::io::tcp::read_frame_owned_interruptible(
                channel.try_clone()?,
                REMOTE_REQUEST_FRAME_BYTES,
                PEER_CONTROL_KEEPALIVE_IDLE,
                closing.clone(),
                closing_wake.clone(),
            ).await {
                Ok(Some(next_frame))=>{
                    request=serde_json::from_slice::<PeerSessionControlRequest>(&next_frame)?;
                }
                Ok(None)=>return Ok(()),
                Err(io_err) if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::UnexpectedEof
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::BrokenPipe
                ) => return Ok(()),
                Err(io_err)=>return Err(DataFlowError::Io(io_err)),
            }
            permit.reacquire_from_idle(config.max_connections)?;
            active.try_update(Ordering::AcqRel,Ordering::Acquire,|current|(current<config.max_connections).then_some(current+1))
                .map_err(|_|DataFlowError::Capacity("remote active connection budget".into()))?;
            count=Arc::new(RemoteConnectionPermit(active.clone()));
        }
    }
    if let IncomingFrame::PeerSessionRead(request)=incoming {
        authenticate_identity(config,token,provider,epoch,&request.namespace,&request.token,&request.provider,request.epoch)?;
        let total_pages = request.peer_read.total_pages()?;
        if total_pages == 0 || total_pages > PEER_SESSION_READ_MAX_PAGES {
            return Err(DataFlowError::Invalid("peer session remote read item bounds".into()));
        }
        let request_digest=crate::util::hash_json(&request.peer_read)?;
        let handler=peer_read.ok_or_else(||DataFlowError::Invalid("peer session remote read service unavailable".into()))?;
        let data=handler(request,channel.try_clone()?).await?;
        return send_reply(channel,&Reply::PeerSessionReadOk {provider:provider.into(),epoch,request_digest,data},config.handshake_ms).await;
    }
    if let IncomingFrame::RequestCopy(request)=incoming {
        authenticate_identity(config,token,provider,epoch,&request.namespace,&request.token,&request.provider,request.epoch)?;
        let operation_id=request.request_copy.operation_id;
        let result=copy.ok_or_else(||DataFlowError::Invalid("request copy service unavailable".into()))?(request.request_copy).await?;
        // Submit/cancel responses are not IO-complete receipts. Only an
        // observed terminal result proves physical completion; losing any
        // reply leaves admitted work owned by the original request.
        return send_reply(channel,&Reply::CopyResult {provider:provider.into(),epoch,operation_id,result},config.handshake_ms).await;
    }
    if let IncomingFrame::Session(request)=incoming {
        authenticate_identity(config,token,provider,epoch,&request.namespace,&request.token,&request.provider,request.epoch)?;
        if request.session_state.key.is_empty() || request.session_state.key.len()>32768 || request.session_state.nonce.len()>512 || request.session_state.revision==0 {return Err(DataFlowError::Invalid("session replica selector".into()));}
        let image=match session.ok_or_else(||DataFlowError::Invalid("session replica service unavailable".into()))?(&request.session_state) {
            Ok(image)=>image,
            Err(DataFlowError::Stale(_))=>return send_reply(channel,&Reply::SessionMoved,config.handshake_ms).await,
            Err(error)=>return Err(error),
        };
        let payload=serde_json::to_string(&image)?;
        if payload.len()>crate::global_param::limits::MAX_METADATA_ATOMIC_COMMAND_BYTES {return Err(DataFlowError::Capacity("session replica wire budget".into()));}
        let mut offset=0;
        while offset<payload.len() {
            let mut end=(offset+128*1024).min(payload.len());while !payload.is_char_boundary(end) {end-=1;}
            send_reply(channel,&Reply::Session {provider:provider.into(),epoch,offset,chunk:payload[offset..end].into(),complete:end==payload.len()},config.handshake_ms).await?;
            offset=end;
        }
        return Ok(());
    }
    if let IncomingFrame::Retirement(request)=incoming {
        authenticate_identity(config,token,provider,epoch,&request.namespace,&request.token,&request.provider,request.epoch)?;
        let identity=request.retirement;
        if identity.owner.epoch!=epoch || identity.owner.id==0 || identity.request==0 {return Err(DataFlowError::Invalid("remote retirement request identity".into()));}
        let query=retirement.ok_or_else(||DataFlowError::Invalid("remote retirement query is disabled".into()))?;
        let retired=query(identity.owner,identity.request)?;
        return send_reply(channel,&Reply::Retirement {provider:provider.into(),epoch,owner:identity.owner,request:identity.request,retired},config.handshake_ms).await;
    }
    if let IncomingFrame::Preload(request)=incoming {
        authenticate_identity(config,token,provider,epoch,&request.namespace,&request.token,&request.provider,request.epoch)?;
        request.preload.target.validate()?;
        if request.preload.batch.is_some() && request.preload.install.is_some() {
            return Err(DataFlowError::Invalid("preload install and attachment are mutually exclusive".into()));
        }
        if let Some(install)=&request.preload.install {install.validate()?;}
        if request.preload.target.endpoint!=provider || request.preload.session.is_empty() || request.preload.session.len()>256 {return Err(DataFlowError::Invalid("preload target/session identity".into()));}
        let admit=preload.ok_or_else(||DataFlowError::Invalid("remote preload is disabled".into()))?;
        let admission=admit(request,channel.try_clone()?,count).await?;
        return send_reply(channel,&Reply::PreloadAccepted {provider:provider.into(),epoch,admission},config.handshake_ms).await;
    }
    let (request, request_digest) = match incoming {
        IncomingFrame::CompactRemote(compact) => {
            let digest = compact_frame_digest(&frame);
            (compact.decode()?, digest)
        }
        IncomingFrame::Remote(request) => {
            let digest = crate::util::hash_json(&(&request.pages,&request.typed,&request.frozen))?;
            (request, digest)
        }
        _ => unreachable!(),
    };
    authenticate(config,token,provider,epoch,&request)?;
    let request=Arc::new(request);
    let data=handler(request.clone(),channel.try_clone()?).await?;
    send_reply(channel,&Reply::Ok {provider:provider.into(),epoch,request_digest:Some(request_digest),pages:Vec::new(),typed:None,frozen:None,data},config.handshake_ms).await
}

fn authenticate(config:&RemoteConfig,token:&str,provider:&str,epoch:u64,request:&RemoteRequest)->Result<()> {
    authenticate_identity(config,token,provider,epoch,&request.namespace,&request.token,&request.provider,request.epoch)?;
    if let Some(frozen)=&request.frozen {
        if !request.pages.is_empty() || request.typed.is_some() || frozen.ranges.is_empty() || frozen.ranges.len()>256 {
            return Err(DataFlowError::Invalid("remote source selectors must be one nonempty kind".into()));
        }
        let mut seen=std::collections::HashSet::new();
        for row in &frozen.ranges {
            let allocation=&row.allocation;
            if allocation.location.endpoint!=provider || allocation.location.epoch!=epoch || allocation.bytes==0
                || row.replica.location!=allocation.location
                || !seen.insert((&allocation.location,allocation.slot,allocation.generation)) {
                return Err(DataFlowError::Stale("remote frozen source identity or duplicate".into()));
            }
        }
        return Ok(());
    }
    if request.pages.len()>crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES {return Err(DataFlowError::Invalid("remote source batch coverage".into()));}
    if let Some(typed)=&request.typed {
        if !request.pages.is_empty() || typed.is_empty() || typed.len()>256 {return Err(DataFlowError::Invalid("remote source selectors must be one nonempty kind".into()));}
        for (index,selector) in typed.iter().enumerate() {
            let a=selector.allocation();
            // Distinct completed views may retain the same physical backing.
            // Authenticate each exact selector; allocation identity alone is
            // not a duplicate read capability. Source resolution still checks
            // every binding/spec and stages only its published elements.
            if a.location.endpoint!=provider || a.location.epoch!=epoch || a.bytes==0
                || typed[..index].contains(selector) {return Err(DataFlowError::Stale("remote typed allocation identity or duplicate selector".into()));}
            selector.spec().validate(a.bytes)?;
        }
        return Ok(());
    }
    if request.pages.is_empty() {return Err(DataFlowError::Invalid("empty remote source pages".into()));}
    let mut seen=std::collections::HashSet::new();
    let mut source_count=0usize;
    for page in &request.pages {
        page.page.validate()?;page.source.validate()?;
        if let Some(valid) = page.valid_bytes {
            if page.transform.is_some() {
                return Err(DataFlowError::Invalid("remote valid_bytes is incompatible with sender transform".into()));
            }
            let full: usize = page.published.bytes.parse().map_err(|_| DataFlowError::Invalid("remote source byte extent".into()))?;
            if valid == 0 || valid > full {
                return Err(DataFlowError::Invalid("remote source valid_bytes out of range".into()));
            }
        }
        source_count=source_count.checked_add(1).filter(|n|*n<=crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES).ok_or_else(||DataFlowError::Invalid("remote transform source bound".into()))?;
        if let Some(transform)=&page.transform {
            if page.layout.is_none() {return Err(DataFlowError::Invalid("sender transform requires typed source layout".into()));}
            page.output_bytes()?;
            source_count=source_count.checked_add(transform.additional_sources.len()).filter(|n|*n<=crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES)
                .ok_or_else(||DataFlowError::Invalid("remote transform source bound".into()))?;
            let mut sources=std::collections::HashSet::from([page.source.clone()]);
            for shard in &transform.additional_sources {
                shard.source.validate()?;
                if shard.source.location.endpoint!=provider || shard.source.location.epoch!=epoch || shard.published.provider!=provider
                    || shard.published.epoch!=epoch.to_string() || !sources.insert(shard.source.clone()) || !seen.insert((&page.page,&shard.source)) {
                    return Err(DataFlowError::Stale("remote transform source identity or duplicate".into()));
                }
            }
        }
        if page.source.location.endpoint!=provider || page.source.location.epoch!=epoch || page.published.provider!=provider
            || page.published.epoch!=epoch.to_string() || !seen.insert((&page.page,&page.source)) {
            return Err(DataFlowError::Stale("remote source identity or duplicate descriptor".into()));
        }
    }
    Ok(())
}
fn authenticate_identity(config:&RemoteConfig,token:&str,provider:&str,epoch:u64,namespace:&str,secret:&str,peer_provider:&str,peer_epoch:u64)->Result<()> {
    let expected=blake3::hash(token.as_bytes());let actual=blake3::hash(secret.as_bytes());
    let mismatch=expected.as_bytes().iter().zip(actual.as_bytes()).fold(0u8,|n,(a,b)|n|(a^b));
    if mismatch!=0 || namespace!=config.namespace {return Err(DataFlowError::Invalid("remote peer authentication failed".into()));}
    if peer_provider!=provider || peer_epoch!=epoch {
        return Err(DataFlowError::Stale("remote provider epoch or batch coverage".into()));
    }
    Ok(())
}
fn authenticate_peer_identity(config:&RemoteConfig,token:&str,provider:&str,epoch:u64,namespace:&str,secret:&str,peer_provider:&str,peer_epoch:u64)->Result<()> {
    let expected=blake3::hash(token.as_bytes());let actual=blake3::hash(secret.as_bytes());
    let mismatch=expected.as_bytes().iter().zip(actual.as_bytes()).fold(0u8,|n,(a,b)|n|(a^b));
    if mismatch!=0 || namespace!=config.namespace {return Err(DataFlowError::Invalid("remote peer authentication failed".into()));}
    if peer_provider!=provider || (peer_epoch!=0 && peer_epoch!=epoch) {
        return Err(DataFlowError::Stale("remote peer provider epoch mismatch".into()));
    }
    Ok(())
}
async fn read_frame_bounded(channel:&mut TcpStream,limit:usize,timeout:Duration)->Result<Vec<u8>> {
    Ok(omni_native_runtime::io::tcp::read_frame_owned(channel.try_clone()?,limit,timeout).await?)
}
async fn read_frame(channel:&mut TcpStream,timeout:Duration)->Result<Vec<u8>> {
    read_frame_bounded(channel,FRAME_BYTES,timeout).await
}
async fn write_frame(channel:&mut TcpStream,bytes:&[u8],timeout:Duration)->Result<()> {
    Ok(omni_native_runtime::io::tcp::write_owned(channel.try_clone()?,bytes.to_vec(),timeout).await?)
}
/// A handshake owns one ordinary request and immediately closes admission after
/// exporting. Already-exported IO drains in the shared native watcher; no TCP
/// thread waits for data movement, and no EOF pretends to be completion.
pub async fn serve(scheduler:&PhysicalTransfers,metadata:Arc<RedisMetadata>,request:&RemoteRequest,channel:TcpStream)->Result<RemoteDescriptor> {
    serve_with_staging(scheduler,metadata,request,channel,None).await
}
pub async fn serve_with_staging(scheduler:&PhysicalTransfers,metadata:Arc<RedisMetadata>,request:&RemoteRequest,channel:TcpStream,staging:Option<crate::memory::Location>)->Result<RemoteDescriptor> {
    serve_with_device_staging(scheduler,metadata,request,channel,staging,std::collections::BTreeMap::new()).await
}
pub async fn serve_with_device_staging(scheduler:&PhysicalTransfers,metadata:Arc<RedisMetadata>,request:&RemoteRequest,channel:TcpStream,staging:Option<crate::memory::Location>,device_staging:std::collections::BTreeMap<u32,crate::memory::Location>)->Result<RemoteDescriptor> {
    scheduler.validate_remote_protocol(request.transfer_protocol)?;
    if let Some(frozen)=&request.frozen {
        if !request.pages.is_empty() || request.typed.is_some() {return Err(DataFlowError::Invalid("mixed frozen source selectors".into()));}
        scheduler.validate_frozen_remote_source(frozen.owner,frozen.request,frozen.operation,&frozen.ranges,request.allow_device)?;
        scheduler.wait_remote_source(frozen.owner,frozen.request,frozen.operation,Duration::from_secs(4)).await?;
        // No synthetic source owner: original P serving drain owns this job.
        return scheduler.export_remote_source(frozen.owner,frozen.request,frozen.operation,channel);
    }
    if request.typed.is_some() {return Err(DataFlowError::Invalid("typed sources require resource resolver".into()));}
    fn check_layout_cached<'a>(
        scheduler: &PhysicalTransfers,
        layout_cache: &mut ahash::AHashMap<(&'a str, &'a str), Option<crate::core::layout::LayoutSpec>>,
        id: &'a str,
        component: &'a str,
        expected: Option<&crate::core::layout::LayoutSpec>,
    ) -> Result<()> {
        let actual = if let Some(cached) = layout_cache.get(&(id, component)) {
            cached.as_ref()
        } else {
            let resolved = scheduler.resolve_remote_layout(id, component)?;
            layout_cache.entry((id, component)).or_insert(resolved).as_ref()
        };
        if expected == actual {
            Ok(())
        } else {
            Err(DataFlowError::Invalid("remote physical layout differs from receiver registration".into()))
        }
    }
    let mut plans=Vec::with_capacity(request.pages.len());
    let mut layout_cache: ahash::AHashMap<(&str, &str), Option<crate::core::layout::LayoutSpec>> = ahash::AHashMap::new();
    for page in &request.pages {
        check_layout_cached(scheduler, &mut layout_cache, &page.source.layout, &page.page.component, page.layout.as_ref())?;
        let mut sources=Vec::with_capacity(1 + page.transform.as_ref().map_or(0, |t| t.additional_sources.len()));
        sources.push((page.page.clone(),page.source.clone(),page.published.clone()));
        if let Some(transform)=&page.transform {
            for shard in &transform.additional_sources {
                check_layout_cached(scheduler, &mut layout_cache, &shard.source.layout, &page.page.component, Some(&shard.layout))?;
                sources.push((page.page.clone(),shard.source.clone(),shard.published.clone()));
            }
        }
        plans.push(crate::global_param::transfers::RemoteSourcePlan {
            sources,
            target_layout:page.transform.as_ref().map(|t|t.target_layout.clone()),
            valid_bytes:page.valid_bytes,
        });
    }
    let owner=scheduler.open_owner()?;
    let allowed_media=request.allowed_source_media.unwrap_or(crate::global_param::tier_cost::AllowedSourceMedia::ALL);
    let result=omni_native_runtime::task::catch_unwind(async {
        scheduler.submit_remote_source_plans_with_device_staging_and_media(owner,1,1,plans,metadata,staging,device_staging,request.allow_device,request.speculative,allowed_media)?;
        scheduler.wait_remote_source(owner,1,1,Duration::from_secs(4)).await?;
        scheduler.export_remote_source(owner,1,1,channel)
    }).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("remote source preparation unwound".into())));
    let closed=scheduler.close_owner(owner);result.and_then(|descriptor|closed.map(|_|descriptor))
}
/// Authenticated descriptors only: caller selects the peer using the existing
/// Redis provider metadata and retains that exact snapshot throughout this read.
pub async fn connect(address:SocketAddr,request:&RemoteRequest,timeout:Duration)->Result<(RemoteDescriptor,TcpStream)> {
    if timeout.is_zero() || timeout>Duration::from_secs(60) {return Err(DataFlowError::Invalid("remote connect deadline".into()));}
    let mut channel=omni_native_runtime::io::tcp::connect(address,timeout).await?;channel.set_write_timeout(Some(timeout))?;
    let use_compact = remote_compact_wire_enabled()
        && !request.pages.is_empty()
        && request.typed.is_none()
        && request.frozen.is_none();
    let mut frame = if use_compact {
        serde_json::to_vec(&CompactRemoteRequest::encode(request))?
    } else {
        serde_json::to_vec(request)?
    };
    let compact_digest = use_compact.then(|| *blake3::hash(&frame).as_bytes());
    frame.push(b'\n');
    if frame.len()>REMOTE_REQUEST_FRAME_BYTES {return Err(DataFlowError::Invalid("remote frame bound".into()));}
    if let Err(write_err)=write_frame(&mut channel,&frame,timeout).await {
        let reset=matches!(&write_err,DataFlowError::Io(io_err) if matches!(io_err.kind(),
            std::io::ErrorKind::BrokenPipe|std::io::ErrorKind::ConnectionReset));
        if !reset {return Err(write_err);}
        if let Ok(raw)=read_frame(&mut channel,timeout.min(Duration::from_secs(2))).await {
            if let Ok(Reply::Busy {message})=serde_json::from_slice::<Reply>(&raw) {
                let _=channel.shutdown(Shutdown::Both);
                return Err(DataFlowError::RemoteBusy(message));
            }
        }
        return Err(write_err);
    }
    let reply:Reply=serde_json::from_slice(&read_frame_bounded(&mut channel,REMOTE_REQUEST_FRAME_BYTES,timeout).await?)?;
    let result=match reply {
        Reply::CopyResult {..}|Reply::PeerSessionResult {..}|Reply::PeerSessionReadOk {..}|Reply::SessionMoved|Reply::Session {..}|Reply::PreloadAccepted {..}|Reply::Retirement {..}=>Err(DataFlowError::Stale("control reply is not a native read descriptor".into())),
        Reply::Error {message}=>Err(DataFlowError::Transfer(message)),
        Reply::Busy {message}=>Err(DataFlowError::RemoteBusy(message)),
        Reply::Ok {provider,epoch,request_digest,pages,typed,frozen,data}=>{
            let lengths=if let Some(selection)=&request.frozen {selection.ranges.iter().map(|row|row.allocation.bytes).collect::<Vec<_>>()} else {match &request.typed {Some(t)=>t.iter().map(crate::global_param::transfers::RemoteTensorSelector::transfer_bytes).collect::<Result<Vec<_>>>()?,
                None=>request.pages.iter().map(RemotePage::output_bytes).collect::<Result<Vec<_>>>()?}};
            let matched=match (request_digest, compact_digest) {
                (Some(digest), Some(expected)) => digest == expected,
                (Some(digest), None) => digest == crate::util::hash_json(&(&request.pages,&request.typed,&request.frozen))?,
                (None, _) => serde_json::to_vec(&pages)?==serde_json::to_vec(&request.pages)?
                    && serde_json::to_vec(&typed)?==serde_json::to_vec(&request.typed)?
                    && serde_json::to_vec(&frozen)?==serde_json::to_vec(&request.frozen)?,
            };
            if provider!=request.provider || epoch!=request.epoch || !matched || data.spans.len()!=lengths.len()
                || lengths.iter().zip(&data.spans).any(|(bytes,s)|*bytes!=s.bytes) || (data.device && !request.allow_device) {
                Err(DataFlowError::Stale("remote reply differs from exact requested descriptor set".into()))
            } else {Ok(data)}
        }
    };
    match result {Ok(data)=>{channel.set_write_timeout(None)?;channel.set_read_timeout(None)?;channel.set_nonblocking(true)?;Ok((data,channel))},
        Err(error)=>{let _=channel.shutdown(Shutdown::Both);Err(error)}}
}

/// Admission of a real persistent connection is distinct from a Ready reply.
/// The caller owns this socket in its original request until cancellation/drain.
pub async fn connect_preload(address:SocketAddr,request:&PreloadRequest,timeout:Duration)->Result<(PreloadAdmission,TcpStream)> {
    if timeout.is_zero() || timeout>Duration::from_secs(60) {return Err(DataFlowError::Invalid("preload connect deadline".into()));}
    let mut channel=omni_native_runtime::io::tcp::connect(address,timeout).await?;
    let mut frame=serde_json::to_vec(request)?;frame.push(b'\n');
    if frame.len()>REMOTE_REQUEST_FRAME_BYTES {return Err(DataFlowError::Invalid("preload handshake frame bound".into()));}
    write_frame(&mut channel,&frame,timeout).await?;

    let reply:Reply=serde_json::from_slice(&read_frame(&mut channel,timeout).await?)?;
    let admission=match reply {
        Reply::PreloadAccepted {provider,epoch,admission} if provider==request.provider && epoch==request.epoch
            && admission.owner.epoch==epoch && admission.owner.id!=0 && admission.request!=0 && admission.operation!=0=>admission,
        Reply::Busy {message}=>return Err(DataFlowError::RemoteBusy(message)),
        Reply::Error {message}=>return Err(DataFlowError::Transfer(message)),
        _=>return Err(DataFlowError::Stale("preload target reply epoch/identity".into())),
    };
    if request.preload.batch.as_ref().is_some_and(|batch|batch.receiver!=admission) {
        return Err(DataFlowError::Stale("preload target changed installed batch identity".into()));
    }
    channel.set_read_timeout(None)?;channel.set_write_timeout(None)?;channel.set_nonblocking(true)?;
    Ok((admission,channel))
}

pub(crate) async fn connect_session(address:SocketAddr,request:&SessionRequest,timeout:Duration)->Result<crate::global_param::metadata::redis::SessionWireDocument> {
    let mut channel=omni_native_runtime::io::tcp::connect(address,timeout).await?;
    let mut frame=serde_json::to_vec(request)?;frame.push(b'\n');
    if frame.len()>FRAME_BYTES {return Err(DataFlowError::Invalid("session handshake bound".into()));}
    write_frame(&mut channel,&frame,timeout).await?;
    let mut payload=String::new();
    loop {
        match serde_json::from_slice::<Reply>(&read_frame(&mut channel,timeout).await?)? {
            Reply::SessionMoved=>return Err(DataFlowError::Stale("session replica moved".into())),
            Reply::Session {provider,epoch,offset,chunk,complete} if provider==request.provider && epoch==request.epoch && offset==payload.len()=>{
                if chunk.is_empty() || payload.len().checked_add(chunk.len()).is_none_or(|n|n>crate::global_param::limits::MAX_METADATA_ATOMIC_COMMAND_BYTES) {return Err(DataFlowError::Capacity("session replica reply bound".into()));}
                payload.push_str(&chunk);if complete {return serde_json::from_str(&payload).map_err(DataFlowError::from);}
            },
            Reply::Busy {message}=>return Err(DataFlowError::RemoteBusy(message)),
            Reply::Error {message}=>return Err(DataFlowError::Transfer(message)),
            _=>return Err(DataFlowError::Stale("session replica reply identity/order".into())),
        }
    }
}

/// Submit a copy-only capability. A lost reply leaves the original operation
/// owned at the destination; it is never interpreted as a physical IO fence.
pub async fn connect_request_copy(address:SocketAddr,request:&RequestCopyRequest,timeout:Duration)->Result<serde_json::Value> {
    if timeout.is_zero() || timeout>Duration::from_secs(60) {return Err(DataFlowError::Invalid("request copy connect deadline".into()));}
    let started=std::time::Instant::now();
    let remaining=||timeout.checked_sub(started.elapsed()).filter(|value|!value.is_zero())
        .ok_or_else(||DataFlowError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut,"request copy deadline")));
    let mut frame=serde_json::to_vec(request)?;frame.push(b'\n');
    if frame.len()>FRAME_BYTES {return Err(DataFlowError::Invalid("request copy frame bound".into()));}
    let mut channel=omni_native_runtime::io::tcp::connect(address,remaining()?).await?;
    write_frame(&mut channel,&frame,remaining()?).await?;
    let reply:Reply=serde_json::from_slice(&read_frame(&mut channel,remaining()?).await?)?;
    match reply {
        Reply::CopyResult {provider,epoch,operation_id,result} if provider==request.provider && epoch==request.epoch
            && operation_id==request.request_copy.operation_id=>Ok(result),
        Reply::Busy {message}=>Err(DataFlowError::RemoteBusy(message)),
        Reply::Error {message}=>Err(DataFlowError::Transfer(message)),
        _=>Err(DataFlowError::Stale("request copy reply identity differs".into())),
    }
}

async fn exchange_peer_session_control(
    channel:&mut TcpStream,
    request:&PeerSessionControlRequest,
    timeout:Duration,
)->Result<(Result<PeerSessionControlReply>,bool)> {
    if timeout.is_zero() || timeout>Duration::from_secs(600) {
        return Err(DataFlowError::Invalid("peer session control connect deadline".into()));
    }
    let started=std::time::Instant::now();
    let remaining=||timeout.checked_sub(started.elapsed()).filter(|value|!value.is_zero())
        .ok_or_else(||DataFlowError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut,"peer session control deadline")));
    let mut frame=serde_json::to_vec(request)?;frame.push(b'\n');
    if frame.len()>REMOTE_REQUEST_FRAME_BYTES {
        return Err(DataFlowError::Invalid("peer session control frame bound".into()));
    }
    write_frame(channel,&frame,remaining()?).await?;
    let reply:Reply=serde_json::from_slice(&read_frame_bounded(channel,REMOTE_REQUEST_FRAME_BYTES,remaining()?).await?)?;
    match reply {
        Reply::PeerSessionResult {provider,epoch,result}
            if provider==request.provider && (request.epoch==0 || epoch==request.epoch) =>
        {
            Ok((Ok(PeerSessionControlReply {provider,epoch,result}),request.keepalive))
        }
        Reply::Busy {message}=>Ok((Err(DataFlowError::RemoteBusy(message)),request.keepalive)),
        Reply::Error {message}=>Ok((Err(DataFlowError::Transfer(message)),request.keepalive)),
        _=>Ok((Err(DataFlowError::Stale("peer session control reply identity differs".into())),false)),
    }
}

async fn connect_peer_session_control_keepalive(
    address:SocketAddr,
    request:&PeerSessionControlRequest,
    timeout:Duration,
)->Result<(PeerSessionControlReply,Option<TcpStream>)> {
    if timeout.is_zero() || timeout>Duration::from_secs(600) {
        return Err(DataFlowError::Invalid("peer session control connect deadline".into()));
    }
    let started=std::time::Instant::now();
    let remaining=||timeout.checked_sub(started.elapsed()).filter(|value|!value.is_zero())
        .ok_or_else(||DataFlowError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut,"peer session control deadline")));
    let mut channel=omni_native_runtime::io::tcp::connect(address,remaining()?).await?;
    let _=channel.set_nodelay(true);
    match exchange_peer_session_control(&mut channel,request,remaining()?).await {
        Ok((Ok(reply),true))=>Ok((reply,Some(channel))),
        Ok((Ok(reply),false))=>Ok((reply,None)),
        Ok((Err(error),_))|Err(error)=>{
            let _=channel.shutdown(Shutdown::Both);
            Err(error)
        }
    }
}

pub async fn connect_peer_session_control(
    address:SocketAddr,
    request:&PeerSessionControlRequest,
    timeout:Duration,
)->Result<PeerSessionControlReply> {
    connect_peer_session_control_keepalive(address,request,timeout).await.map(|(reply,_)|reply)
}

pub async fn connect_peer_session_read(
    address:SocketAddr,
    request:&PeerSessionReadRequest,
    timeout:Duration,
)->Result<(RemoteDescriptor,TcpStream)> {
    if timeout.is_zero() || timeout>Duration::from_secs(60) {
        return Err(DataFlowError::Invalid("peer session read connect deadline".into()));
    }
    let mut channel=omni_native_runtime::io::tcp::connect(address,timeout).await?;
    let _=channel.set_nodelay(true);
    channel.set_write_timeout(Some(timeout))?;
    let mut frame=serde_json::to_vec(request)?;frame.push(b'\n');
    if frame.len()>REMOTE_REQUEST_FRAME_BYTES {
        return Err(DataFlowError::Invalid("peer session read frame bound".into()));
    }
    write_frame(&mut channel,&frame,timeout).await?;
    let reply:Reply=serde_json::from_slice(&read_frame_bounded(&mut channel,REMOTE_REQUEST_FRAME_BYTES,timeout).await?)?;
    let expected_digest=crate::util::hash_json(&request.peer_read)?;
    let expected_total_pages=request.peer_read.total_pages()?;
    let result=match reply {
        Reply::PeerSessionReadOk {provider,epoch,request_digest,data}=>{
            let bytes_match = data.spans.len() == expected_total_pages && {
                let mut span_iter = data.spans.iter();
                let mut ok = true;
                'outer: for item in &request.peer_read.items {
                    for _ in 0..item.page_count {
                        if span_iter.next().is_none_or(|span| span.bytes != item.expected_bytes) {
                            ok = false;
                            break 'outer;
                        }
                    }
                }
                ok && span_iter.next().is_none()
            };
            if provider!=request.provider || epoch!=request.epoch || request_digest!=expected_digest
                || !bytes_match
                || (data.device && !request.allow_device)
            {
                Err(DataFlowError::Stale("peer session read reply differs from requested spans".into()))
            } else {
                Ok(data)
            }
        }
        Reply::Busy {message}=>Err(DataFlowError::RemoteBusy(message)),
        Reply::Error {message}=>Err(DataFlowError::Transfer(message)),
        _=>Err(DataFlowError::Stale("unexpected reply to peer session remote read".into())),
    };
    match result {
        Ok(data)=>{
            channel.set_write_timeout(None)?;
            channel.set_read_timeout(None)?;
            channel.set_nonblocking(true)?;
            Ok((data,channel))
        }
        Err(error)=>{
            let _=channel.shutdown(Shutdown::Both);
            Err(error)
        }
    }
}

/// A bounded, authenticated observation. No owner admission, data export,
/// cancellation, or release side effect is performed by this query.
pub async fn connect_retirement(address:SocketAddr,request:&RetirementRequest,timeout:Duration)->Result<bool> {
    if timeout.is_zero() || timeout>Duration::from_secs(60) {return Err(DataFlowError::Invalid("retirement connect deadline".into()));}
    let mut channel=omni_native_runtime::io::tcp::connect(address,timeout).await?;
    let mut frame=serde_json::to_vec(request)?;frame.push(b'\n');
    if frame.len()>FRAME_BYTES {return Err(DataFlowError::Invalid("retirement frame bound".into()));}
    write_frame(&mut channel,&frame,timeout).await?;
    let reply:Reply=serde_json::from_slice(&read_frame(&mut channel,timeout).await?)?;
    match reply {
        Reply::Retirement {provider,epoch,owner,request:id,retired}
            if provider==request.provider && epoch==request.epoch && owner==request.retirement.owner
                && owner.epoch==epoch && owner.id!=0 && id!=0 && id==request.retirement.request=>Ok(retired),
        Reply::Busy {message}=>Err(DataFlowError::RemoteBusy(message)),
        Reply::Error {message}=>Err(DataFlowError::Transfer(message)),
        _=>Err(DataFlowError::Stale("retirement reply differs from exact requested identity".into())),
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::*;
    use crate::{global_param::{local_transport::LocalTransport,replicas::ReplicaStore,transfers::TransferLimits},lifecycle::OwnerToken};

    #[test]
    fn authenticated_retirement_query_uses_original_scheduler_and_rejects_wrong_identity() {
        let key="DFV2_UNIT_RETIREMENT_SECRET";let secret="unit-retirement-token-00000000000000000000";
        std::env::set_var(key,secret);
        let scheduler=Arc::new(PhysicalTransfers::new(17,Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default()))),
            TransferLimits {workers:1,capacity:4,reserved_demand:1,max_records:32,max_active_bytes:1024,aging_ms:100}).unwrap());
        let owner=scheduler.open_owner().unwrap();scheduler.request_scopes(&[(owner,9)]).unwrap();
        let config=RemoteConfig {bind:"127.0.0.1:0".parse().unwrap(),namespace:"retirement".into(),token_env:key.into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],
            max_connections:8,handshake_ms:1000,staging_pool:None,preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0};
        let observed=Arc::new(AtomicUsize::new(0));let queries=observed.clone();let authority=scheduler.clone();
        let mut server=RemoteServer::start_with_handlers(config,"source".into(),17,
            Arc::new(|_,_|panic!("retirement must not export data")),None,
            Some(Arc::new(move|owner,request| {queries.fetch_add(1,Ordering::Relaxed);Ok(authority.request_retired(owner,request))}))).unwrap();
        let mut request=RetirementRequest {namespace:"retirement".into(),token:secret.into(),provider:"source".into(),epoch:17,
            retirement:RetirementSelector {owner,request:9}};
        let query=|request:&RetirementRequest|omni_native_runtime::task::block_on(connect_retirement(server.address(),request,Duration::from_secs(1)));
        assert!(!query(&request).unwrap());
        scheduler.cancel_request(owner,9).unwrap();assert!(!query(&request).unwrap());
        assert!(scheduler.release_request(owner,9).unwrap());assert!(query(&request).unwrap());
        request.retirement.request=8;assert!(!query(&request).unwrap());request.retirement.request=9;
        let count=observed.load(Ordering::Relaxed);
        request.token="wrong-token".into();assert!(query(&request).is_err());request.token=secret.into();
        request.namespace="other".into();assert!(query(&request).is_err());request.namespace="retirement".into();
        request.provider="other".into();assert!(query(&request).is_err());request.provider="source".into();
        request.epoch=18;assert!(query(&request).is_err());request.epoch=17;
        request.retirement.owner=OwnerToken {epoch:18,..owner};assert!(query(&request).is_err());
        assert_eq!(observed.load(Ordering::Relaxed),count,"authenticate before consulting authority");
        request.retirement.owner=owner;request.retirement.request=8;
        scheduler.close_owner(owner).unwrap();
        let deadline=Instant::now()+Duration::from_secs(2);
        while !scheduler.request_retired(owner,8) {
            assert!(Instant::now()<deadline,"closed owner must finish its canonical drain");
            thread::sleep(Duration::from_millis(1));
        }
        assert!(query(&request).unwrap(),"whole-owner drain is also available over the authenticated channel");
        omni_native_runtime::task::block_on(server.shutdown()).unwrap();std::env::remove_var(key);
    }

    #[test]
    fn retirement_client_rejects_mismatched_replies_and_eof() {
        for field in ["provider","epoch","owner","request","eof"] {
            let listener=TcpListener::bind("127.0.0.1:0").unwrap();let address=listener.local_addr().unwrap();
            let peer=thread::spawn(move|| {
                let (mut channel,_)=listener.accept().unwrap();omni_native_runtime::task::block_on(read_frame(&mut channel,Duration::from_secs(1))).unwrap();
                if field=="eof" {return;}
                let mut reply=serde_json::json!({"status":"retirement","provider":"source","epoch":17,"owner":{"epoch":17,"id":1},"request":9,"retired":true});
                match field {
                    "provider"=>reply["provider"]=serde_json::json!("other"),
                    "epoch"=>reply["epoch"]=serde_json::json!(18),
                    "owner"=>reply["owner"]["id"]=serde_json::json!(2),
                    _=>reply["request"]=serde_json::json!(10),
                }
                let mut frame=serde_json::to_vec(&reply).unwrap();frame.push(b'\n');channel.write_all(&frame).unwrap();
            });
            let request=RetirementRequest {namespace:"retirement".into(),token:"token".into(),provider:"source".into(),epoch:17,
                retirement:RetirementSelector {owner:OwnerToken {epoch:17,id:1},request:9}};
            assert!(omni_native_runtime::task::block_on(connect_retirement(address,&request,Duration::from_secs(1))).is_err(),"{field}");
            peer.join().unwrap();
        }
    }
}

#[cfg(test)]
mod request_copy_transport_tests {
    use super::*;

    #[test]
    fn copy_control_uses_native_transport_and_checks_target_incarnation() {
        let key="DFV2_UNIT_COPY_CONTROL_SECRET";
        let secret="unit-copy-control-token-000000000000000000";
        std::env::set_var(key,secret);
        let config=RemoteConfig {bind:"127.0.0.1:0".parse().unwrap(),namespace:"copy-control".into(),token_env:key.into(),
            allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:4,handshake_ms:1000,
            staging_pool:None,preload_max_metadata_bytes:0,preload_collection_timeout_ms:300_000};
        let accepted=Arc::new(AtomicUsize::new(0));let calls=accepted.clone();
        let server=RemoteServer::start_with_session_handler(config,"target".into(),17,
            Arc::new(|_,_|panic!("copy control cannot export a source")),None,None,None,
            Some(Arc::new(move|request| {
                calls.fetch_add(1,Ordering::Relaxed);
                Box::pin(async move {Ok(serde_json::json!({"operation":request.operation_id}))})
            }))).unwrap();
        let mut request=RequestCopyRequest {namespace:"copy-control".into(),token:secret.into(),provider:"target".into(),epoch:17,
            request_copy:AuthorizedRequestCopy {grant:crate::global_param::transfers::RequestCopyGrant {
                owner:crate::lifecycle::OwnerToken {epoch:17,id:1},request:2,allocation_operation:1,writer_operation:2,
                master_endpoint:"master".into(),master_epoch:18,secret:[1;32]},operation_id:3,action:RequestCopyAction::Observe {wait_ms:1}}};
        let query=|request:&RequestCopyRequest|omni_native_runtime::task::block_on(connect_request_copy(server.address(),request,Duration::from_secs(1)));
        assert_eq!(query(&request).unwrap(),serde_json::json!({"operation":3}));
        request.epoch=16;assert!(query(&request).is_err());request.epoch=17;
        request.provider="other-target".into();assert!(query(&request).is_err());request.provider="target".into();
        request.token="wrong-token".into();assert!(query(&request).is_err());
        assert_eq!(accepted.load(Ordering::Relaxed),1);
        omni_native_runtime::task::block_on(server.shutdown()).unwrap();
        std::env::remove_var(key);
    }
}

#[cfg(test)]
mod typed_view_authentication_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn distinct_published_views_share_backing_but_not_selector_identity() {
        let config=RemoteConfig {bind:"127.0.0.1:1".parse().unwrap(),namespace:"views".into(),
            token_env:"unused".into(),allowed_peers:vec![],max_connections:1,handshake_ms:1000,
            staging_pool:Some("cpu".into()),preload_max_metadata_bytes:0,preload_collection_timeout_ms:300_000};
        let owner=json!({"epoch":17,"id":1});
        let allocation=json!({"location":{"endpoint":"source","epoch":17,"pool":"cpu",
            "storage":{"medium":"host","numa":null,"pinned":false}},"slot":0,"generation":1,"bytes":70});
        let selector=|name:&str,generation:u64,offset:usize,shape:usize,stride:usize| -> crate::global_param::transfers::RemoteTensorSelector {
            serde_json::from_value(json!({"resource":"tmp","owner":owner,"request":2,"name":name,
                "binding":{"owner":owner,"name":name,"generation":generation},"allocation":allocation,
                "spec":{"dtype":"u8","shape":[shape],"strides":[stride],"offset":offset}})).unwrap()
        };
        let full=selector("full",1,0,70,1);
        let slice=selector("slice",2,1,23,3);
        let mut request=RemoteRequest {namespace:"views".into(),token:"secret".into(),provider:"source".into(),epoch:17,
            pages:vec![],typed:Some(vec![full.clone(),slice]),frozen:None,allow_device:false,speculative:false,transfer_protocol:None,allowed_source_media:None};
        assert!(authenticate(&config,"secret","source",17,&request).is_ok());
        request.typed=Some(vec![full.clone(),full]);
        assert!(authenticate(&config,"secret","source",17,&request).is_err());
        // Logical byte count fits, but the stride crosses the backing boundary.
        request.typed=Some(vec![selector("outside",3,2,24,3)]);
        assert!(authenticate(&config,"secret","source",17,&request).is_err());
        request.typed=Some(vec![selector("full",1,0,70,1)]);
        request.epoch=18;
        assert!(authenticate(&config,"secret","source",17,&request).is_err());
    }
}

#[cfg(test)]
mod peer_control_keepalive_tests {
    use super::*;

    #[test]
    fn peer_session_control_reuses_pooled_connections_and_recovers_after_restart() {
        let key="DFV2_UNIT_PEER_CONTROL_POOL_SECRET";
        let secret="unit-peer-control-pool-token-00000000000000";
        std::env::set_var(key,secret);
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let address=listener.local_addr().unwrap();
        let provider=address.to_string();
        let config=RemoteConfig {
            bind:address,
            namespace:"peer-pool".into(),
            token_env:key.into(),
            allowed_peers:vec!["127.0.0.1".parse().unwrap()],
            max_connections:8,
            handshake_ms:2000,
            staging_pool:None,
            preload_max_metadata_bytes:0,
            preload_collection_timeout_ms:300_000,
        };
        let calls=Arc::new(AtomicUsize::new(0));
        let calls_first=calls.clone();
        let server=RemoteServer::start_with_peer_session_handlers(
            config.clone(),
            provider.clone(),
            11,
            Arc::new(|_,_|panic!("unused")),
            None,
            None,
            None,
            None,
            Some(Arc::new(move |_| {
                let seq=calls_first.fetch_add(1,Ordering::Relaxed)+1;
                Box::pin(async move {Ok(serde_json::json!({"seq":seq}))})
            })),
            None,
            Some(listener),
        ).unwrap();
        let client=PeerSessionRemoteClient::new(&config).unwrap();
        for expected_seq in 1..=5usize {
            let reply=omni_native_runtime::task::block_on(client.control(
                &provider,
                11,
                PeerSessionControlAction::Ping,
                Some(Duration::from_secs(2)),
            )).unwrap();
            assert_eq!(reply.epoch,11);
            assert_eq!(reply.result["seq"],serde_json::json!(expected_seq));
            assert_eq!(client.idle_control_connections(&provider),1);
        }
        assert_eq!(calls.load(Ordering::Relaxed),5);
        omni_native_runtime::task::block_on(server.shutdown()).unwrap();
        drop(server);
        // Restart a replacement server on the same port with a new epoch.
        let listener_second=TcpListener::bind(address).unwrap();
        let calls_second=calls.clone();
        let server_second=RemoteServer::start_with_peer_session_handlers(
            config,
            provider.clone(),
            12,
            Arc::new(|_,_|panic!("unused")),
            None,
            None,
            None,
            None,
            Some(Arc::new(move |_| {
                let seq=calls_second.fetch_add(1,Ordering::Relaxed)+1;
                Box::pin(async move {Ok(serde_json::json!({"seq":seq}))})
            })),
            None,
            Some(listener_second),
        ).unwrap();
        // Pooled socket from epoch 11 is now closed by peer; client transparently reconnects.
        let reply=omni_native_runtime::task::block_on(client.control(
            &provider,
            0,
            PeerSessionControlAction::Ping,
            Some(Duration::from_secs(2)),
        )).unwrap();
        assert_eq!(reply.epoch,12);
        assert_eq!(reply.result["seq"],serde_json::json!(6));
        assert_eq!(client.idle_control_connections(&provider),1);
        omni_native_runtime::task::block_on(server_second.shutdown()).unwrap();
        std::env::remove_var(key);
    }

    #[test]
    fn peer_lookup_pages_discovers_sub_macro_local_replicas_over_pooled_tcp() {
        use crate::global_param::{
            local_transport::LocalTransport,
            replicas::{macro_page::MacroPagePolicy, Location, ReplicaStore},
            transfers::PeerPageLookup,
        };
        use crate::memory::StorageMedium;
        omni_native_runtime::task::block_on(async {
            let key = "DFV2_UNIT_PEER_LOOKUP_PAGES_SECRET";
            let secret = "unit-peer-lookup-pages-token-00000000000000";
            std::env::set_var(key, secret);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let provider = address.to_string();
            let config = RemoteConfig {
                bind: address,
                namespace: "peer-lookup".into(),
                token_env: key.into(),
                allowed_peers: vec!["127.0.0.1".parse().unwrap()],
                max_connections: 8,
                handshake_ms: 2000,
                staging_pool: None,
                preload_max_metadata_bytes: 0,
                preload_collection_timeout_ms: 300_000,
            };
            let transport = Arc::new(LocalTransport::for_endpoint(&provider, 7).unwrap());
            let location = Location {
                endpoint: provider.clone(),
                epoch: 7,
                pool: "kv_gpu".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(location.clone(), 16, 64).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
            let replica_key = ReplicaKey {
                layout: "tp0".into(),
                location: location.clone(),
            };
            let mk_page = |comp: &str, id: u64| PageIdentity {
                parameter: "m:kv_cache".into(),
                revision: "rev1".into(),
                schema: "v2".into(),
                component: comp.into(),
                page_id: id,
            };
            // Adopt 3 sub-macro pages (< macro_pages=4) locally on prefill MM.
            let mut leases = Vec::new();
            for comp in ["layer.0", "layer.1"] {
                for id in 1..=3u64 {
                    leases.push(store.initialize(&mk_page(comp, id), &replica_key, &[id as u8; 64]).await.unwrap());
                }
            }
            let store_for_server = store.clone();
            let server = RemoteServer::start_with_peer_session_handlers(
                config.clone(),
                provider.clone(),
                7,
                Arc::new(|_, _| panic!("unused")),
                None,
                None,
                None,
                None,
                Some(Arc::new(move |action| {
                    let store = store_for_server.clone();
                    Box::pin(async move {
                        match action {
                            PeerSessionControlAction::LookupPages {
                                parameter,
                                revision,
                                schema,
                                components,
                                page_ids,
                            } => {
                                let (raw_templates, entries) = store.describe_ready_replicas_for_peer(
                                    &parameter,
                                    &revision,
                                    &schema,
                                    &components,
                                    &page_ids,
                                )?;
                                let templates = raw_templates
                                    .into_iter()
                                    .map(|(id, provider, epoch, layout, bytes)| PeerLookupReplicaTemplate {
                                        id,
                                        provider,
                                        epoch,
                                        layout,
                                        bytes,
                                    })
                                    .collect();
                                Ok(serde_json::to_value(PeerLookupReply { templates, entries })?)
                            }
                            PeerSessionControlAction::AckHandoffExported {
                                parameter,
                                revision,
                                schema,
                                components,
                                page_ids,
                            } => {
                                let p_arc: Arc<str> = parameter.into();
                                let r_arc: Arc<str> = revision.into();
                                let s_arc: Arc<str> = schema.into();
                                let mut pages = Vec::with_capacity(components.len() * page_ids.len());
                                for comp in components {
                                    let c_arc: Arc<str> = comp.into();
                                    for &pid in &page_ids {
                                        pages.push(PageIdentity {
                                            parameter: p_arc.clone(),
                                            revision: r_arc.clone(),
                                            schema: s_arc.clone(),
                                            component: c_arc.clone(),
                                            page_id: pid,
                                        });
                                    }
                                }
                                store.note_handoff_pages_exported(&pages);
                                Ok(serde_json::json!({ "acked_pages": pages.len() }))
                            }
                            _ => Err(DataFlowError::Invalid("unexpected action".into())),
                        }
                    })
                })),
                None,
                Some(listener),
            )
            .unwrap();
            let client = PeerSessionRemoteClient::new(&config).unwrap();
            let found = client
                .lookup_peer_pages(
                    vec![provider.clone()],
                    "m:kv_cache".into(),
                    "rev1".into(),
                    "v2".into(),
                    vec!["layer.0".into(), "layer.1".into()],
                    vec![1, 2, 3, 99],
                )
                .await
                .unwrap();
            assert_eq!(found.len(), 6, "all 3 sub-macro pages x 2 layers must resolve; absent page 99 omitted");
            for comp in ["layer.0", "layer.1"] {
                for id in 1..=3u64 {
                    let rows = found.get(&(Arc::<str>::from(comp), id)).expect("page found");
                    assert_eq!(rows.len(), 1);
                    assert_eq!(rows[0].provider, provider);
                    assert_eq!(rows[0].epoch, "7");
                    assert_eq!(rows[0].layout, "tp0");
                    assert_eq!(rows[0].bytes, "64");
                    assert_ne!(rows[0].generation, "0");
                }
                assert!(!found.contains_key(&(Arc::<str>::from(comp), 99)));
            }
            assert_eq!(client.idle_control_connections(&provider), 1);
            // Verify post-commit `ack_handoff_exported` releases source handoff pins over keepalive control channel.
            let owner = crate::lifecycle::OwnerToken { epoch: 7, id: 1 };
            let p1 = PageIdentity { parameter: "m:kv_cache".into(), revision: "rev1".into(), schema: "v2".into(), component: "layer.0".into(), page_id: 1 };
            store.protect_handoff_pages(Some((owner, 1)), std::slice::from_ref(&p1), 1).unwrap();
            assert!(store.has_active_handoff_protections());
            client
                .ack_handoff_exported(
                    &provider,
                    7,
                    "m:kv_cache".into(),
                    "rev1".into(),
                    "v2".into(),
                    vec!["layer.0".into()],
                    vec![1],
                )
                .await
                .unwrap();
            assert!(!store.has_active_handoff_protections());
            assert_eq!(client.idle_control_connections(&provider), 1);
            drop(leases);
            server.shutdown().await.unwrap();
            std::env::remove_var(key);
        });
    }
    #[test]
    fn idle_peer_control_keepalive_connections_do_not_exhaust_handshake_budget() {
        omni_native_runtime::task::block_on(async {
            let key = "DFV2_UNIT_KEEPALIVE_BUDGET_SECRET";
            let secret = "unit-keepalive-budget-token-000000000000000";
            std::env::set_var(key, secret);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let provider = addr.to_string();
            // max_connections = 2: 2 idle keepalive control sockets must NOT
            // block a 3rd fresh handshake on a new connection.
            let config = RemoteConfig {
                bind: addr,
                namespace: "keepalive-budget".into(),
                token_env: key.into(),
                allowed_peers: vec!["127.0.0.1".parse().unwrap()],
                max_connections: 2,
                handshake_ms: 1000,
                staging_pool: None,
                preload_max_metadata_bytes: 0,
                preload_collection_timeout_ms: 300_000,
            };
            let peer_control: Arc<PeerSessionControlHandler> = Arc::new(|action| {
                Box::pin(async move {
                    match action {
                        PeerSessionControlAction::Ping => Ok(serde_json::json!({"ok": true})),
                        _ => Err(DataFlowError::Invalid("unexpected".into())),
                    }
                })
            });
            let server = RemoteServer::start_with_peer_session_handlers(
                config.clone(),
                provider.clone(),
                9,
                Arc::new(|_, _| Box::pin(async { Err(DataFlowError::Invalid("unused".into())) })),
                None,
                None,
                None,
                None,
                Some(peer_control),
                None,
                Some(listener),
            )
            .unwrap();
            // Two distinct clients each hold 1 idle keepalive connection (= max_connections).
            let c1 = PeerSessionRemoteClient::new(&config).unwrap();
            let c2 = PeerSessionRemoteClient::new(&config).unwrap();
            let c3 = PeerSessionRemoteClient::new(&config).unwrap();
            c1.control(&provider, 9, PeerSessionControlAction::Ping, None).await.unwrap();
            c2.control(&provider, 9, PeerSessionControlAction::Ping, None).await.unwrap();
            assert_eq!(c1.idle_control_connections(&provider), 1);
            assert_eq!(c2.idle_control_connections(&provider), 1);
            // Give the two server tasks a brief moment to return to idle wait.
            omni_native_runtime::io::sleep(Duration::from_millis(20)).await.unwrap();
            // A 3rd fresh client must succeed immediately without RemoteBusy!
            c3.control(&provider, 9, PeerSessionControlAction::Ping, None).await.unwrap();
            // Existing pooled keepalive sockets must also remain reusable.
            c1.control(&provider, 9, PeerSessionControlAction::Ping, None).await.unwrap();
            server.shutdown().await.unwrap();
            std::env::remove_var(key);
        });
    }

    #[test]
    fn dynamic_peer_allowlist_admits_scaled_out_peers_and_prunes_stale_entries() {
        let static_ip: IpAddr = "10.0.0.1".parse().unwrap();
        let scaled_ip: IpAddr = "10.0.0.4".parse().unwrap();
        let outsider: IpAddr = "10.0.0.99".parse().unwrap();
        let allowlist = PeerAllowlist::from_static(&[static_ip]);
        assert!(allowlist.contains(&static_ip));
        assert!(!allowlist.contains(&scaled_ip));
        assert!(!allowlist.contains(&outsider));
        allowlist.replace_dynamic([static_ip, scaled_ip]);
        assert!(allowlist.contains(&static_ip));
        assert!(allowlist.contains(&scaled_ip));
        assert!(!allowlist.contains(&outsider));
        // Static startup peers remain allowed even after dynamic set changes;
        // evicted dynamic peers are removed immediately.
        allowlist.replace_dynamic([]);
        assert!(allowlist.contains(&static_ip));
        assert!(!allowlist.contains(&scaled_ip));
    }

    #[test]
    fn compact_wire_roundtrips_pages_transforms_rejects_tampered_digest_and_keeps_legacy_compat() {
        use crate::memory::{Location, RemoteSpan, StorageMedium};
        assert!(parse_remote_compact_wire_flag(None));
        assert!(parse_remote_compact_wire_flag(Some("1")));
        assert!(!parse_remote_compact_wire_flag(Some("0")));
        assert!(!parse_remote_compact_wire_flag(Some("false")));
        let key = "DFV2_UNIT_COMPACT_WIRE_SECRET";
        let secret = "unit-compact-wire-token-0000000000000000";
        std::env::set_var(key, secret);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let provider = address.to_string();
        let src_layout: crate::core::layout::LayoutSpec = serde_json::from_value(serde_json::json!({
            "version": 2,
            "sub_axes": [["k"]],
            "slice_axes": [["h0", "h1"]],
            "tensor": {"dtype": "u8", "page_size": 16, "mid_shape": [2], "post_shape": [4], "dummy_prefix_rows": 0},
            "codec": {"kind": "l1_block"}
        })).unwrap();
        let dst_layout: crate::core::layout::LayoutSpec = serde_json::from_value(serde_json::json!({
            "version": 2,
            "sub_axes": [["k"]],
            "slice_axes": [["h0"]],
            "tensor": {"dtype": "u8", "page_size": 16, "mid_shape": [2], "post_shape": [4], "dummy_prefix_rows": 0},
            "codec": {"kind": "l1_block"}
        })).unwrap();
        let src_key = ReplicaKey {
            location: Location {
                endpoint: provider.clone(),
                epoch: 7,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
            layout: "tp1".into(),
        };
        let mut pages = Vec::with_capacity(64);
        for i in 0..64u64 {
            let comp = if i % 2 == 0 { "l0_k" } else { "l0_v" };
            let published = PublishedReplica {
                id: Arc::from("canon-id-tp1"),
                provider: provider.clone(),
                epoch: "7".into(),
                layout: "tp1".into(),
                generation: "1".into(),
                slot: i.to_string(),
                bytes: "256".into(),
                state: "ready".into(),
            };
            let transform = (i % 4 == 0).then(|| RemoteTransform {
                additional_sources: vec![],
                target_layout: dst_layout.clone(),
            });
            let valid_bytes = (i % 4 == 1).then_some(128usize);
            pages.push(RemotePage {
                page: PageIdentity {
                    parameter: "model_kv".into(),
                    revision: "rev1".into(),
                    schema: "s1".into(),
                    component: Arc::from(comp),
                    page_id: i / 2,
                },
                source: src_key.clone(),
                published,
                layout: Some(src_layout.clone()),
                transform,
                valid_bytes,
            });
        }
        let request = RemoteRequest {
            frozen: None,
            namespace: "compact-wire".into(),
            token: secret.into(),
            provider: provider.clone(),
            epoch: 7,
            pages,
            allow_device: false,
            speculative: true,
            transfer_protocol: None,
            allowed_source_media: None,
            typed: None,
        };
        let legacy_json = serde_json::to_vec(&request).unwrap();
        let compact_a = serde_json::to_vec(&CompactRemoteRequest::encode(&request)).unwrap();
        let compact_b = serde_json::to_vec(&CompactRemoteRequest::encode(&request)).unwrap();
        assert_eq!(compact_a, compact_b, "compact encoding must be deterministic across retries");
        assert!(
            compact_a.len() * 3 < legacy_json.len(),
            "compact wire frame ({}) must shrink significantly vs legacy ({})",
            compact_a.len(),
            legacy_json.len()
        );
        let decoded = serde_json::from_slice::<CompactRemoteRequest>(&compact_a)
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), legacy_json);

        let observed_pages = Arc::new(AtomicUsize::new(0));
        let observed_cb = observed_pages.clone();
        let config = RemoteConfig {
            bind: address,
            namespace: "compact-wire".into(),
            token_env: key.into(),
            allowed_peers: vec!["127.0.0.1".parse().unwrap()],
            max_connections: 8,
            handshake_ms: 2000,
            staging_pool: None,
            preload_max_metadata_bytes: 0,
            preload_collection_timeout_ms: 300_000,
        };
        let server = RemoteServer::start_with_peer_session_handlers(
            config,
            provider.clone(),
            7,
            Arc::new(move |req, _ch| {
                let observed_cb = observed_cb.clone();
                Box::pin(async move {
                    observed_cb.fetch_add(req.pages.len(), Ordering::SeqCst);
                    let spans = req
                        .pages
                        .iter()
                        .enumerate()
                        .map(|(i, rp)| RemoteSpan {
                            address: 0x10000 + (i as u64) * 256,
                            bytes: rp.output_bytes().unwrap(),
                            region: None,
                        })
                        .collect();
                    Ok(RemoteDescriptor {
                        endpoint: "data".into(),
                        spans,
                        device: false,
                        digests: None,
                    })
                })
            }),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(listener),
        )
        .unwrap();

        // 1) Compact v2 client -> new server
        let (desc, _ch) = omni_native_runtime::task::block_on(connect(
            address,
            &request,
            Duration::from_secs(2),
        ))
        .unwrap();
        assert_eq!(desc.spans.len(), 64);
        assert_eq!(observed_pages.load(Ordering::SeqCst), 64);

        // 2) Legacy non-interned client -> new server (backward compatibility)
        let mut legacy_ch = TcpStream::connect(address).unwrap();
        let mut legacy_frame = legacy_json.clone();
        legacy_frame.push(b'\n');
        legacy_ch.write_all(&legacy_frame).unwrap();
        let raw_reply = omni_native_runtime::task::block_on(read_frame_bounded(
            &mut legacy_ch,
            REMOTE_REQUEST_FRAME_BYTES,
            Duration::from_secs(2),
        ))
        .unwrap();
        let reply: Reply = serde_json::from_slice(&raw_reply).unwrap();
        match reply {
            Reply::Ok { request_digest: Some(digest), data, .. } => {
                let expected = crate::util::hash_json(&(&request.pages, &request.typed, &request.frozen)).unwrap();
                assert_eq!(digest, expected);
                assert_eq!(data.spans.len(), 64);
            }
            _ => panic!("expected Reply::Ok for legacy frame"),
        }
        assert_eq!(observed_pages.load(Ordering::SeqCst), 128);
        omni_native_runtime::task::block_on(server.shutdown()).unwrap();

        // 3) Tampered request_digest must fail with Stale
        let bad_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let bad_addr = bad_listener.local_addr().unwrap();
        let mut bad_req = request;
        bad_req.provider = bad_addr.to_string();
        let bad_provider = bad_addr.to_string();
        let bad_spans: Vec<RemoteSpan> = bad_req
            .pages
            .iter()
            .enumerate()
            .map(|(i, rp)| RemoteSpan {
                address: 0x20000 + (i as u64) * 256,
                bytes: rp.output_bytes().unwrap(),
                region: None,
            })
            .collect();
        let mock = thread::spawn(move || {
            let (mut stream, _) = bad_listener.accept().unwrap();
            let raw = omni_native_runtime::task::block_on(read_frame_bounded(
                &mut stream,
                REMOTE_REQUEST_FRAME_BYTES,
                Duration::from_secs(2),
            ))
            .unwrap();
            let mut tampered = compact_frame_digest(&raw);
            tampered[0] ^= 0xff;
            let reply = Reply::Ok {
                provider: bad_provider,
                epoch: 7,
                request_digest: Some(tampered),
                pages: vec![],
                typed: None,
                frozen: None,
                data: RemoteDescriptor {
                    endpoint: "data".into(),
                    spans: bad_spans,
                    device: false,
                    digests: None,
                },
            };
            let mut out = serde_json::to_vec(&reply).unwrap();
            out.push(b'\n');
            stream.write_all(&out).unwrap();
        });
        let err = omni_native_runtime::task::block_on(connect(
            bad_addr,
            &bad_req,
            Duration::from_secs(2),
        ))
        .expect_err("tampered compact digest must be rejected");
        assert!(matches!(err, DataFlowError::Stale(_)), "expected Stale, got {err:?}");
        mock.join().unwrap();
        std::env::remove_var(key);
    }
}
