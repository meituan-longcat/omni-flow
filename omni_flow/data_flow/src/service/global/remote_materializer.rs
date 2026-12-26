use super::*;
use parking_lot::Mutex;
#[cfg(test)]
use crate::service::remote::FrozenRangeDescriptor;
type MaterializerFuture<'a,T> = std::pin::Pin<Box<dyn std::future::Future<Output=Result<T>>+Send+'a>>;
use crate::{global_param::{replicas::{ReplicaStore,IncomingReplicas,StagedIncomingReservation},transfers::{SequenceMaterializer,SequenceMaterialization,SequencePageTarget}},
    lifecycle::RequestScope,memory::{RemoteRead,ReadOutcome,Completion,Allocation,Location}};
use std::{collections::{BTreeMap,VecDeque},task::Poll,time::Instant};
#[cfg(test)]
use crate::memory::StorageMedium;

const DEFAULT_REMOTE_PIPELINE_WAVE_BYTES: usize = 64 * 1024 * 1024;

fn remote_pipeline_wave_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("OMNI_FLOW_REMOTE_PIPELINE_WAVE_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_REMOTE_PIPELINE_WAVE_BYTES)
    })
}

type WaveH2dPairs = Vec<(Allocation, usize, Allocation, usize, usize)>;
type WaveH2dItem = (WaveH2dPairs, Option<crate::global_param::replicas::StagingBuffers>);
type PipelinedH2dFuture = MaterializerFuture<'static, Option<WaveH2dItem>>;

enum PlannedWaveTarget {
    Direct {
        dst: Allocation,
        fanout: Vec<(Allocation, usize)>,
    },
    StagedH2d {
        dst: Allocation,
        copy_bytes: usize,
        extra_dsts: Vec<(Allocation, usize)>,
    },
    StagedTransform {
        storage: crate::memory::StorageMedium,
        consumers: Vec<(usize, String)>,
        bytes: usize,
    },
}

impl PlannedWaveTarget {
    #[cfg(test)]
    fn direct(dst: Allocation) -> Self {
        Self::Direct { dst, fanout: Vec::new() }
    }
}

struct RemoteWave {
    address: SocketAddr,
    request: RemoteRequest,
    allocations: Vec<Allocation>,
    packed_slices: Option<Vec<(usize, usize)>>,
    staging: Option<crate::global_param::replicas::StagingBuffers>,
    selection: Option<Vec<usize>>,
    h2d_pairs: WaveH2dPairs,
}

pub struct RemoteMaterializer {store:Arc<ReplicaStore>,namespace:String,token:String,peers:Arc<PeerAllowlist>,timeout:Duration,max_bytes:usize,source_limit:usize,connect_permits:Arc<tokio::sync::Semaphore>,staging:Option<Location>,peer_control:Option<Arc<PeerSessionRemoteClient>>}
impl RemoteMaterializer {
    /// Local tiers use the same incoming reservations, copy fences and Ready
    /// publication as network fetches. An empty allowlist admits no remote IO.
    pub fn local(store:Arc<ReplicaStore>,max_bytes:usize)->Result<Self> {
        if max_bytes==0 {return Err(DataFlowError::Invalid("materializer byte bound".into()));}
        Ok(Self {store,namespace:String::new(),token:String::new(),peers:PeerAllowlist::empty(),timeout:Duration::from_secs(1),max_bytes,source_limit:1,connect_permits:Arc::new(tokio::sync::Semaphore::new(1)),staging:None,peer_control:None})
    }
    pub fn new(store:Arc<ReplicaStore>,config:&RemoteConfig,max_bytes:usize)->Result<Self> {
        Self::with_allowlist(store,config,PeerAllowlist::from_static(&config.allowed_peers),max_bytes)
    }
    pub fn with_allowlist(store:Arc<ReplicaStore>,config:&RemoteConfig,peers:Arc<PeerAllowlist>,max_bytes:usize)->Result<Self> {
        config.validate()?;
        let token=std::env::var(&config.token_env).map_err(|_|DataFlowError::Invalid("remote secret environment variable is unavailable".into()))?;
        if token.len()<32 || token.len()>4096 || max_bytes==0 {return Err(DataFlowError::Invalid("remote materializer bounds".into()));}
        let max_conns=config.max_connections.max(1);
        Ok(Self {store,namespace:config.namespace.clone(),token,peers,timeout:Duration::from_millis(config.handshake_ms),max_bytes,source_limit:max_conns.min(32),connect_permits:Arc::new(tokio::sync::Semaphore::new(max_conns)),staging:None,peer_control:None})
    }
    pub fn with_staging(mut self,location:Location)->Result<Self> {self.store.staging_bytes(&location,&[1])?;self.staging=Some(location);Ok(self)}
    pub fn with_peer_control(mut self,client:Arc<PeerSessionRemoteClient>)->Self {self.peer_control=Some(client);self}

}
fn source_key(descriptor:&PublishedReplica)->Result<ReplicaKey> {descriptor.replica_key()}
/// Restrict the destination codec to a rectangular fragment, preserving its
/// physical order. Sparse multi-axis groups are exported as individual shards.
fn destination_fragment(target:&crate::core::layout::LayoutSpec,sources:&[crate::core::layout::LayoutSpec])->Result<Option<crate::core::layout::LayoutSpec>> {
    if matches!(target.codec, crate::core::layout::Codec::L1Block {} | crate::core::layout::Codec::OpaqueBlock {})
        && target.slice_axes.len() == 1
        && sources.iter().all(|source| source.version == target.version && source.tensor == target.tensor && source.sub_axes == target.sub_axes && source.codec == target.codec && source.slice_axes.len() == 1)
    {
        let mut present = std::collections::HashSet::new();
        for source in sources {
            for label in &source.slice_axes[0] { present.insert(label.as_str()); }
        }
        let retained: Vec<String> = target.slice_axes[0].iter().filter(|label| present.contains(label.as_str())).cloned().collect();
        if !retained.is_empty() {
            let mut fragment = target.clone();
            fragment.slice_axes[0] = retained;
            return Ok(Some(fragment));
        }
    }
    use crate::core::layout::Codec;
    use std::collections::BTreeSet;
    let limits=crate::global_param::replicas::layout_limits();
    let target_compiled = target.compile(limits).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
    let compiled_sources: Vec<_> = sources
        .iter()
        .map(|source| source.compile(limits).map_err(|e| DataFlowError::Invalid(e.to_string())))
        .collect::<Result<Vec<_>>>()?;
    let target_atoms:BTreeSet<_>=target_compiled.atoms().cloned().collect();
    let mut atoms=BTreeSet::new();
    for compiled in &compiled_sources {
        atoms.extend(compiled.atoms().filter(|a|target_atoms.contains(*a)).cloned());
    }
    if atoms.is_empty() {return Err(DataFlowError::Invalid("empty sender destination fragment".into()));}
    let mut fragment=target.clone();
    for (index,axis) in fragment.sub_axes.iter_mut().enumerate() {axis.retain(|label|atoms.iter().any(|a|a.sub.get(index)==Some(label)));}
    for (index,axis) in fragment.slice_axes.iter_mut().enumerate() {axis.retain(|label|atoms.iter().any(|a|a.slice.get(index)==Some(label)));}
    if let Codec::Universal {atom_order}=&mut fragment.codec {atom_order.retain(|atom|atoms.contains(atom));}
    let compiled=match fragment.compile(limits) {Ok(layout)=>layout,Err(_)=>return Ok(None)};
    if compiled.atoms().cloned().collect::<BTreeSet<_>>()!=atoms {return Ok(None);}
    Ok(Some(fragment))
}
fn remote_extent(waves:&VecDeque<RemoteWave>)->(usize,usize) {
    waves.iter().fold((0,0),|(pages,bytes),wave| {
        let request = &wave.request;
        if let Some(slices) = &wave.packed_slices {
            let wave_bytes = if !request.pages.is_empty() && request.pages.len() == slices.len() {
                request
                    .pages
                    .iter()
                    .zip(slices)
                    .map(|(rp, &(_, b))| rp.valid_bytes.filter(|&v| v > 0 && v <= b).unwrap_or(b))
                    .sum::<usize>()
            } else {
                slices.iter().map(|&(_, b)| b).sum::<usize>()
            };
            return (pages + slices.len(), bytes + wave_bytes);
        }
        let allocations = &wave.allocations;
        let wave_bytes = if !request.pages.is_empty() && request.pages.len() == allocations.len() {
            request
                .pages
                .iter()
                .zip(allocations)
                .map(|(rp, alloc)| rp.valid_bytes.filter(|&b| b > 0 && b <= alloc.bytes).unwrap_or(alloc.bytes))
                .sum::<usize>()
        } else {
            allocations.iter().map(|allocation| allocation.bytes).sum::<usize>()
        };
        (pages+allocations.len(),bytes+wave_bytes)
    })
}
#[cfg(test)]
fn successful_remote_receipt(pages:usize,bytes:usize,receiver_permute:bool)->Option<serde_json::Value> {
    successful_remote_receipt_placement(pages,bytes,if receiver_permute {"receiver_permute"} else {"exact"})
}
fn successful_remote_receipt_placement(pages:usize,bytes:usize,placement:&str)->Option<serde_json::Value> {
    if pages==0 || bytes==0 {return None;}
    Some(serde_json::json!({
        "event":"omni_flow.transfer_batch","operation":"remote_copy_to","status":"success",
        "side":"requester","placement":placement,
        "pages":pages,"bytes":bytes}))
}
enum MaterializationTargets {
    Published(IncomingReplicas),
    Granted(crate::global_param::request_refs::RequestLandingTargets),
    Deferred {
        reservation: Arc<Mutex<StagedIncomingReservation>>,
        targets: Vec<(PageIdentity, ReplicaKey, Allocation)>,
        wave_active: bool},
    AdoptedStaged {
        reservation: Arc<Mutex<StagedIncomingReservation>>,
        remaining: Vec<(PageIdentity, ReplicaKey, Allocation)>,
        extra: Option<IncomingReplicas>,
        /// Retains the published `IncomingReplicas` (and its target `ReplicaLease`
        /// pins) until this `Materialization` drops, matching `Published(IncomingReplicas)`
        /// so concurrent `reclaim_wave` cannot evict newly-published targets before
        /// `PrefixWork::step` installs request references.
        published: Option<IncomingReplicas>}}
impl Drop for MaterializationTargets {
    fn drop(&mut self) {
        if let Self::Deferred { reservation, wave_active, .. } = self {
            if *wave_active {
                *wave_active = false;
                reservation.lock().end_wave();
            }
        }
    }
}
impl MaterializationTargets {
    fn prepare(store:&Arc<ReplicaStore>,scope:&Arc<RequestScope>,rows:&[(PageIdentity,ReplicaKey,usize)],
        granted:Option<crate::global_param::request_refs::RequestLandingTargets>,
        deferred_sink:Option<Arc<Mutex<StagedIncomingReservation>>>)->Result<Self> {
        match (granted, deferred_sink) {
            (Some(targets), None)=>{targets.validate(scope,rows)?;Ok(Self::Granted(targets))},
            (None, Some(reservation))=>{
                let mut guard = reservation.lock();
                guard.begin_wave()?;
                let mut targets = Vec::with_capacity(rows.len());
                for (page, key, bytes) in rows {
                    let Some(alloc) = guard.target_allocation(page, key) else {
                        guard.end_wave();
                        return Err(DataFlowError::Stale("staged target missing from whole-slot reservation".into()));
                    };
                    if alloc.bytes != *bytes {
                        guard.end_wave();
                        return Err(DataFlowError::Invalid("staged target allocation size mismatch".into()));
                    }
                    targets.push((page.clone(), key.clone(), alloc.clone()));
                }
                drop(guard);
                Ok(Self::Deferred { reservation, targets, wave_active: true })
            },
            (None, None)=>{
                if let Some(reservation) = store.adopt_staged_reservation_for_rows(rows) {
                    let (safe, remaining, extra_rows) = {
                        let guard = reservation.lock();
                        let remaining = guard.unwritten_targets();
                        let extra_rows: Vec<(PageIdentity, ReplicaKey, usize)> = rows
                            .iter()
                            .filter(|(p, k, _)| !guard.contains_target(p, k))
                            .cloned()
                            .collect();
                        (guard.is_safe(), remaining, extra_rows)
                    };
                    if !safe {
                        return Ok(Self::Published(store.prepare_incoming(rows)?));
                    }
                    let extra = if extra_rows.is_empty() {
                        None
                    } else {
                        match store.prepare_incoming(&extra_rows) {
                            Ok(incoming) => Some(incoming),
                            Err(err) => {
                                // Preserve the already-written staged reservation
                                // when extra trailing pages hit transient capacity
                                // pressure so the retry still reuses prior layers.
                                store.restore_staged_reservation(reservation);
                                return Err(err);
                            }
                        }
                    };
                    if crate::util::ttft_diagnostics_enabled() {
                        eprintln!(
                            "[ttft.v2.preload.staged_adopt] foreground_decode_takeover=true total_rows={} remaining_rows={} extra_rows={}",
                            rows.len(),
                            remaining.len(),
                            extra_rows.len()
                        );
                    }
                    return Ok(Self::AdoptedStaged { reservation, remaining, extra, published: None });
                }
                Ok(Self::Published(store.prepare_incoming(rows)?))
            },
            (Some(_), Some(_))=>Err(DataFlowError::Invalid("materialization cannot be both granted and deferred".into()))}
    }
    fn targets(&self)->Result<impl Iterator<Item=(&PageIdentity,&ReplicaKey,&Allocation)>> {
        let published=match self {
            Self::Published(targets)=>Some(targets),
            Self::AdoptedStaged { extra, .. }=>extra.as_ref(),
            Self::Deferred { .. }|Self::Granted(_)=>None};
        let granted=match self {
            Self::Granted(targets)=>Some(targets.targets()?),
            Self::Published(_)|Self::Deferred { .. }|Self::AdoptedStaged { .. }=>None};
        let deferred_slice: &[(PageIdentity, ReplicaKey, Allocation)] = match self {
            Self::Deferred { targets, .. } => targets.as_slice(),
            Self::AdoptedStaged { remaining, .. } => remaining.as_slice(),
            Self::Published(_) | Self::Granted(_) => &[]};
        Ok(published.into_iter().flat_map(IncomingReplicas::targets)
            .chain(granted.into_iter().flatten())
            .chain(deferred_slice.iter().map(|(p, k, a)| (p, k, a))))
    }
    fn retain_sources(&mut self,sources:Vec<crate::global_param::replicas::SourceLease>) {match self {
        Self::Published(targets)=>targets.retain_source_leases(sources),
        Self::Deferred { reservation, .. }=>reservation.lock().retain_sources(sources),
        Self::AdoptedStaged { reservation, extra, .. }=>{
            if let Some(extra) = extra.as_mut() {
                extra.retain_source_leases(sources.clone());
            }
            reservation.lock().retain_sources(sources);
        },
        Self::Granted(targets)=>targets.retain_source_leases(sources)}}
    fn arm(&mut self)->Result<()> {match self {
        Self::Published(targets)=>{targets.arm();Ok(())},
        Self::Deferred { reservation, .. }=>reservation.lock().arm(),
        Self::AdoptedStaged { reservation, extra, .. }=>{
            if let Some(extra) = extra.as_mut() {
                extra.arm();
            }
            reservation.lock().arm()
        },
        Self::Granted(targets)=>targets.arm()}}
    fn fenced(&mut self) {match self {
        Self::Published(targets)=>targets.fenced(),
        Self::Deferred { reservation, .. }=>reservation.lock().fenced(),
        Self::AdoptedStaged { reservation, extra, .. }=>{
            if let Some(extra) = extra.as_mut() {
                extra.fenced();
            }
            reservation.lock().fenced();
        },
        Self::Granted(targets)=>targets.fenced()}}
    async fn publish(&mut self)->Result<()> {match self {
        Self::Published(targets)=>targets.publish().await,
        Self::Deferred { reservation, targets, wave_active }=>{
            let mut guard = reservation.lock();
            guard.mark_written(targets.iter().map(|(p, k, _)| (p.clone(), k.clone())));
            if *wave_active {
                *wave_active = false;
                guard.end_wave();
            }
            Ok(())
        },
        Self::AdoptedStaged { reservation, remaining, extra, published }=>{
            let incoming = {
                let mut guard = reservation.lock();
                guard.mark_written(remaining.iter().map(|(p, k, _)| (p.clone(), k.clone())));
                guard.take_incoming()
            };
            let mut incoming = incoming.ok_or_else(|| {
                DataFlowError::Stale("adopted staged incoming reservation lost before publish".into())
            })?;
            incoming.publish().await?;
            *published = Some(incoming);
            if let Some(extra) = extra.as_mut() {
                extra.publish().await?;
            }
            Ok(())
        },
        Self::Granted(targets)=>targets.finish()}}
}
// Busy is an explicit rejection before exporting a descriptor. Retry only
// that handshake, never an accepted read or an ambiguous transport failure.
// This keeps the original destination reservation and batch physical fence.
async fn connect_source(address:SocketAddr,request:&RemoteRequest,timeout:Duration,
    scope:&RequestScope,stopped:&AtomicBool)->Result<(crate::memory::RemoteDescriptor,TcpStream)> {
    let deadline=Instant::now()+timeout;
    let mut delay=Duration::from_millis(10);
    loop {
        scope.check()?;
        if stopped.load(Ordering::Acquire) {return Err(DataFlowError::Cancelled);}
        let Some(remaining)=deadline.checked_duration_since(Instant::now()).filter(|d|!d.is_zero()) else {
            return Err(DataFlowError::RemoteBusy("remote source busy until connect deadline".into()));
        };
        match connect(address,request,remaining).await {
            Err(DataFlowError::RemoteBusy(message))=>{
                let Some(left)=deadline.checked_duration_since(Instant::now()).filter(|d|!d.is_zero()) else {
                    return Err(DataFlowError::RemoteBusy(message));
                };
                omni_native_runtime::io::sleep(delay.min(left)).await?;
                delay=(delay*2).min(Duration::from_millis(100));
            },
            result=>return result}
    }
}

type DeferredHandoffAck = (String, u64, String, String, String, Vec<String>, Vec<u64>);

fn collect_deferred_handoff_acks(
    waves: &VecDeque<RemoteWave>,
    speculative: bool,
) -> Vec<DeferredHandoffAck> {
    if speculative || waves.len() <= 1 {
        return Vec::new();
    }
    // Group exact `(provider, epoch, param, rev, schema, component) -> page_ids`
    // using borrowed keys (zero per-page String clones), then coalesce components
    // sharing the exact same sorted `page_ids` vector so heterogeneous/sparse
    // waves never produce false Cartesian over-acks.
    let mut by_comp: ahash::AHashMap<(&str, u64, &str, &str, &str, &str), Vec<u64>> = ahash::AHashMap::new();
    for wave in waves {
        let provider = wave.request.provider.as_str();
        let epoch = wave.request.epoch;
        for rp in &wave.request.pages {
            by_comp
                .entry((
                    provider,
                    epoch,
                    rp.page.parameter.as_ref(),
                    rp.page.revision.as_ref(),
                    rp.page.schema.as_ref(),
                    rp.page.component.as_ref(),
                ))
                .or_default()
                .push(rp.page.page_id);
        }
    }
    let mut coalesced: BTreeMap<(&str, u64, &str, &str, &str, Vec<u64>), Vec<&str>> = BTreeMap::new();
    for ((provider, epoch, param, rev, schema, comp), mut pids) in by_comp {
        pids.sort_unstable();
        pids.dedup();
        coalesced
            .entry((provider, epoch, param, rev, schema, pids))
            .or_default()
            .push(comp);
    }
    coalesced
        .into_iter()
        .map(|((provider, epoch, param, rev, schema, pids), mut comps)| {
            comps.sort_unstable();
            (
                provider.to_owned(),
                epoch,
                param.to_owned(),
                rev.to_owned(),
                schema.to_owned(),
                comps.into_iter().map(str::to_owned).collect(),
                pids,
            )
        })
        .collect()
}

fn collect_speculative_remote_provenance(
    waves: &VecDeque<RemoteWave>,
    speculative: bool,
) -> Vec<(PageIdentity, String, u64)> {
    if !speculative || waves.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for wave in waves {
        let provider = &wave.request.provider;
        let epoch = wave.request.epoch;
        for rp in &wave.request.pages {
            out.push((rp.page.clone(), provider.clone(), epoch));
        }
    }
    out
}

fn handoff_ack_semaphore() -> &'static Arc<tokio::sync::Semaphore> {
    static SEM: std::sync::OnceLock<Arc<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    SEM.get_or_init(|| {
        Arc::new(tokio::sync::Semaphore::new(
            crate::global_param::limits::HANDOFF_ACK_MAX_INFLIGHT,
        ))
    })
}

type HandshakeOutput = (
    RemoteRead,
    tokio::sync::OwnedSemaphorePermit,
    crate::global_param::tier_cost::InflightTransferGuard,
);
type ConnectingHandshake = (
    MaterializerFuture<'static, HandshakeOutput>,
    Option<WaveH2dPairs>,
    Option<crate::global_param::replicas::StagingBuffers>,
);

struct Materialization {scope:Arc<RequestScope>,incoming:MaterializationTargets,reads:Vec<(RemoteRead,Option<tokio::sync::OwnedSemaphorePermit>,Option<crate::global_param::tier_cost::InflightTransferGuard>,Option<WaveH2dPairs>,Option<crate::global_param::replicas::StagingBuffers>)>,cancelled:bool,outcome:Option<ReadOutcome>,
    waves:VecDeque<RemoteWave>,timeout:Duration,source_limit:usize,connect_permits:Arc<tokio::sync::Semaphore>,connecting:Vec<ConnectingHandshake>,stop_connecting:Arc<AtomicBool>,failure:Option<ReadOutcome>,
    staging:Option<crate::global_param::replicas::StagingBuffers>,completed_stagings:Vec<crate::global_param::replicas::StagingBuffers>,staged_targets:Vec<(Allocation,usize)>,
    h2d_inflight:Vec<PipelinedH2dFuture>,pending_finish_h2d:Vec<WaveH2dItem>,pipelined_h2d:bool,
    local_leases:Vec<crate::global_param::replicas::SourceLease>,local_leases_unknown:bool,local_pages:Vec<PageIdentity>,speculative:bool,
    transforms:Vec<(crate::core::layout::BoundPlan,Vec<crate::memory::PackedLayoutPage>)>,store:Arc<ReplicaStore>,
    peer_control:Option<Arc<PeerSessionRemoteClient>>,deferred_handoff_acks:Vec<DeferredHandoffAck>,speculative_remote_provenance:Vec<(PageIdentity,String,u64)>,
    remote_pages:usize,remote_bytes:usize,full_slot_bytes:usize,sender_permute:bool,receipt_emitted:bool,registered_real_waker:bool}
impl Drop for Materialization {
    fn drop(&mut self) {
        self.stop_connecting.store(true, Ordering::Release);
        if self.local_leases_unknown && !self.local_leases.is_empty() {
            self.store.retain_unknown_source_readers(std::mem::take(&mut self.local_leases));
        }
    }
}
impl SequenceMaterializer for RemoteMaterializer {
    fn request_retired<'a>(&'a self,endpoint:&'a str,owner:crate::lifecycle::OwnerToken,request:u64)->MaterializerFuture<'a,bool> {Box::pin(async move {
        if self.peers.is_empty() {return Ok(false);}
        let address:SocketAddr=endpoint.parse().map_err(|_|DataFlowError::Invalid("remote retirement address".into()))?;
        if !self.peers.contains(&address.ip()) {return Err(DataFlowError::Invalid("remote retirement outside configured peer set".into()));}
        connect_retirement(address,&RetirementRequest {namespace:self.namespace.clone(),token:self.token.clone(),provider:endpoint.into(),epoch:owner.epoch,
            retirement:RetirementSelector {owner,request}},self.timeout).await.map_err(|error| {
                // This is a one-shot control observation, not a partially
                // materialized IO wave. Fail safely; a new snapshot may retry.
                if matches!(error,DataFlowError::RemoteBusy(_)) {DataFlowError::Busy(error.to_string())} else {error}
            })
    })}
    fn capacity_tickets(&self,events:&crate::memory::CapacityEvents,pages:&[SequencePageTarget])->Option<Vec<crate::memory::CapacityTicket>> {
        let mut locations:std::collections::BTreeSet<_>=pages.iter().map(|p|p.target.location.clone()).collect();
        let mut staged=false;
        for p in pages {
            let has_remote = p.sources.iter().any(|s| s.provider != p.target.location.endpoint);
            staged |= has_remote
                && (p.sources.len() != 1
                    || p.sources[0].layout != p.target.layout
                    || !self.store.remote_direct(&p.target.location).ok()?);
        }
        if staged {if let Some(location)=&self.staging {locations.insert(location.clone());}}
        locations.iter().map(|location|events.ticket(location)).collect()
    }
    fn estimate(&self,pages:&[SequencePageTarget])->Result<usize> {
        let mut total=0usize;let mut sizes=Vec::new();
        let batch_transform=pages.iter().any(|page|page.sources.len()!=1 || page.sources[0].layout!=page.target.layout);
        let mut bytes_cache: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
        let mut direct_cache: std::collections::HashMap<Location, bool> = std::collections::HashMap::new();
        for page in pages {
            if page.sources.is_empty() {return Err(DataFlowError::Invalid("empty materialization source set".into()));}
            let transform=page.sources.len()!=1 || page.sources[0].layout!=page.target.layout;
            let bytes=if transform {
                let key = (page.target.layout.clone(), page.page.component.to_string());
                match bytes_cache.get(&key) {
                    Some(&cached) => cached,
                    None => {
                        let computed = self.store.component_layout_bytes(&page.target.layout,&page.page.component)?;
                        bytes_cache.insert(key, computed);
                        computed
                    }
                }
            } else {page.sources[0].bytes.parse::<usize>().map_err(|_|DataFlowError::Invalid("materialization descriptor bytes".into()))?};
            total=total.checked_add(bytes).ok_or_else(||DataFlowError::Exhausted("materialization byte admission".into()))?;
            let target_direct = match direct_cache.get(&page.target.location) {
                Some(&cached) => cached,
                None => {
                    let direct = self.store.remote_direct(&page.target.location)?;
                    direct_cache.insert(page.target.location.clone(), direct);
                    direct
                }
            };
            if batch_transform {
                let all_same_remote_provider = page.sources.iter().all(|source| source.provider != page.target.location.endpoint && source.provider == page.sources[0].provider && source.epoch == page.sources[0].epoch);
                if !(all_same_remote_provider && target_direct) {
                    let target_spec = self.store.component_layout(&page.target.layout, &page.page.component)?;
                    let transfers = self.transfer_sources(page)?;
                    let direct_land = transfers.len() == 1
                        && transfers[0].source.location.endpoint != page.target.location.endpoint
                        && transfers[0].transform.as_ref().map(|tr| &tr.target_layout).unwrap_or_else(|| transfers[0].layout.as_ref().unwrap()) == &target_spec
                        && target_direct;
                    if !direct_land {
                        for source in transfers {
                            if source.source.location.endpoint != page.target.location.endpoint {
                                sizes.push(source.output_bytes()?);
                            }
                        }
                    }
                }
            }
            else if page.sources[0].provider!=page.target.location.endpoint && !target_direct {sizes.push(bytes);}
        }
        if !sizes.is_empty() {
            let location=self.staging.as_ref().ok_or_else(||DataFlowError::Invalid("remote non-Host target requires configured Host staging".into()))?;
            let staging_bytes=self.store.packed_staging_bytes_chunked(
                location,
                &sizes,
                crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES,
                remote_pipeline_wave_bytes(),
            )?;
            let usage=self.store.pool_usage(location)?;
            if staging_bytes > usage.capacity.saturating_mul(usage.page_bytes) {
                return Err(DataFlowError::Exhausted("materialization staging pool capacity".into()));
            }
            total=total.checked_add(staging_bytes).ok_or_else(||DataFlowError::Exhausted("materialization staging admission".into()))?;
        }
        if total>self.max_bytes {return Err(DataFlowError::Exhausted("materialization active byte budget".into()));}Ok(total)
    }
    fn prepare_frozen(self:Arc<Self>,scope:Arc<RequestScope>,sources:Vec<FrozenRemoteSelector>,
        bindings:Vec<crate::global_param::transfers::FrozenLandingTarget>,
        targets:crate::global_param::request_refs::RequestLandingTargets)->Result<crate::global_param::transfers::PreparedMaterialization> {
        targets.check_scope(&scope)?;
        if sources.is_empty() || sources.len()>256 || bindings.is_empty() || bindings.len()>65536
            || bindings.len()!=targets.physical_targets().len() {return Err(DataFlowError::Invalid("frozen graph bounds".into()));}
        let mut operations=std::collections::HashSet::new();let mut offsets=Vec::new();let mut addresses=Vec::new();
        let mut source_count=0usize;
        for source in &sources {
            if source.ranges.is_empty() || source.ranges.len()>256 {return Err(DataFlowError::Invalid("frozen source range bound".into()));}
            offsets.push(source_count);source_count+=source.ranges.len();
            if source_count>65536 {return Err(DataFlowError::Invalid("frozen source total bound".into()));}
            let location=&source.ranges[0].allocation.location;
            let address:SocketAddr=location.endpoint.parse().map_err(|_|DataFlowError::Invalid("frozen source provider address".into()))?;
            if !self.peers.contains(&address.ip()) {return Err(DataFlowError::Invalid("frozen source outside configured peer set".into()));}
            if !operations.insert((address,location.epoch,source.owner,source.request,source.operation)) {
                return Err(DataFlowError::Invalid("duplicate frozen source provider operation".into()));
            }
            if source.components.as_ref().is_some_and(|rows|rows.len()!=source.ranges.len()) {return Err(DataFlowError::Invalid("frozen source component coverage".into()));}
            for row in &source.ranges {
                if row.allocation.bytes==0 || row.allocation.location.endpoint!=location.endpoint
                    || row.allocation.location.epoch!=location.epoch || row.replica.location!=row.allocation.location {
                    return Err(DataFlowError::Invalid("frozen source physical identity".into()));
                }
            }
            addresses.push(address);
        }
        let flat=sources.iter().flat_map(|source|source.ranges.iter()).collect::<Vec<_>>();
        let mut users=vec![0usize;source_count];let mut edges=0usize;let mut conversion=false;
        let mut any_file_target = false;
        // Target programs refer to source indices, not duplicated source jobs.
        let mut programs=Vec::new();let mut target_bytes=0usize;
        for (index,(binding,(target,allocation))) in bindings.iter().zip(targets.physical_targets()).enumerate() {
            if binding.sources.is_empty() || binding.sources.len()>256 {return Err(DataFlowError::Invalid("frozen target source bound".into()));}
            let mut selected=Vec::new();let mut specs=Vec::new();let mut seen=std::collections::BTreeSet::new();
            for reference in &binding.sources {
                edges+=1;if edges>65536 || !seen.insert(reference) {return Err(DataFlowError::Invalid("frozen graph edge bound/duplicate".into()));}
                let selector=sources.get(reference.source).ok_or_else(||DataFlowError::Invalid("frozen source index".into()))?;
                let range=selector.ranges.get(reference.range).ok_or_else(||DataFlowError::Invalid("frozen range index".into()))?;
                let position=offsets[reference.source]+reference.range;
                if let Some(identity)=targets.reused_identity(index) {
                    if range.immutable_identity.as_ref()!=Some(identity) {return Err(DataFlowError::Invalid("frozen readonly landing identity differs".into()));}
                }
                let spec=match selector.components.as_ref().map(|rows|&rows[reference.range]) {
                    Some(component)=>component.layout.clone(),
                    None if binding.sources.len()==1 && range.replica.layout==target.layout=>binding.layout.clone(),
                    None=>return Err(DataFlowError::Invalid("frozen mapping requires registered source layouts".into()))};
                if spec.compile(crate::global_param::replicas::layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?.bytes() as usize!=range.allocation.bytes {
                    return Err(DataFlowError::Invalid("frozen source typed extent".into()));
                }
                selected.push(position);specs.push(spec);
            }
            if binding.layout.compile(crate::global_param::replicas::layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?.bytes() as usize!=allocation.bytes {
                return Err(DataFlowError::Invalid("frozen target typed extent".into()));
            }
            if targets.reused_identity(index).is_some() {continue;}
            target_bytes=target_bytes.checked_add(allocation.bytes).ok_or_else(||DataFlowError::Exhausted("frozen target byte bound".into()))?;
            conversion|=specs.len()!=1 || specs[0]!=binding.layout;
            any_file_target |= matches!(allocation.location.storage, crate::memory::StorageMedium::File { .. });
            for position in &selected {users[*position]+=1;}
            programs.push((selected,specs,binding.layout.clone(),allocation.clone()));
        }
        let has_multi_user = users.iter().any(|&count| count > 1);
        if has_multi_user && (any_file_target || !crate::service::remote_dedup::remote_pull_dedup_enabled()) {
            conversion = true;
        }
        let used=users.iter().enumerate().filter_map(|(i,count)|(*count>0).then_some(i)).collect::<Vec<_>>();
        let sizes=used.iter().map(|index|flat[*index].allocation.bytes).collect::<Vec<_>>();
        let staging_required=conversion || self.store.remote_needs_staging(programs.iter().map(|(_,_,_,allocation)|&allocation.location),self.store.remote_device_allowed())?;
        let mut bytes=target_bytes;
        if staging_required && !sizes.is_empty() {
            let location=self.staging.as_ref().ok_or_else(||DataFlowError::Invalid("frozen mapping requires registered Host staging".into()))?;
            let frozen_staging_bytes = self.store.packed_staging_bytes_chunked(
                location,
                &sizes,
                crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES,
                remote_pipeline_wave_bytes(),
            )?;
            bytes=bytes.checked_add(frozen_staging_bytes).ok_or_else(||DataFlowError::Exhausted("frozen staging byte bound".into()))?;
        }
        if bytes>self.max_bytes {return Err(DataFlowError::Exhausted("frozen landing active byte budget".into()));}
        Ok(crate::global_param::transfers::PreparedMaterialization::new(bytes,Box::pin(async move {
            targets.check_scope(&scope)?;
            // Compile/cache geometry before allocating staging or accepting IO.
            let mut compiled=BTreeMap::new();
            if conversion {for (_,specs,target,_) in &programs {
                let signature=serde_json::to_vec(&(specs,target))?;
                if !compiled.contains_key(&signature) {
                    compiled.insert(signature,self.store.bind_materialization_layout(specs.clone(),target.clone()).await?);
                }
            }}
            let mut direct_groups: Vec<Vec<Allocation>> = vec![Vec::new(); source_count];
            if !conversion {
                let mut local_device_load: std::collections::HashMap<u32, u64, ahash::RandomState> =
                    std::collections::HashMap::with_hasher(ahash::RandomState::default());
                for (selected,_,_,allocation) in &programs {
                    direct_groups[selected[0]].push(allocation.clone());
                }
                // Balance primary target device across local GPUs/NICs for multi-user
                // direct frozen pulls (e.g. MLA / KVP redundancy).
                if !staging_required {
                    for group in &mut direct_groups {
                        if group.len() > 1 {
                            let best = group
                                .iter()
                                .enumerate()
                                .min_by_key(|(pos, alloc)| {
                                    let dev = crate::service::remote_dedup::storage_device_hint(&alloc.location.storage)
                                        .unwrap_or(*pos as u32);
                                    (local_device_load.get(&dev).copied().unwrap_or(0), *pos)
                                })
                                .map(|(pos, _)| pos)
                                .unwrap_or(0);
                            if best != 0 {
                                group.swap(0, best);
                            }
                        }
                        if let Some(primary) = group.first() {
                            let dev = crate::service::remote_dedup::storage_device_hint(&primary.location.storage)
                                .unwrap_or(0);
                            *local_device_load.entry(dev).or_insert(0) += primary.bytes as u64;
                        }
                    }
                }
            }
            let pipelined_h2d = staging_required && !sizes.is_empty() && !conversion;
            let staged_targets=if pipelined_h2d {
                used.iter()
                    .flat_map(|index| direct_groups[*index].iter().map(|a| (a.clone(), a.bytes)))
                    .collect()
            } else {vec![]};
            let mut receive: Vec<Option<crate::memory::LayoutSpan>> = vec![None; source_count];
            let mut waves=VecDeque::new();
            for ((source,address),offset) in sources.into_iter().zip(addresses).zip(offsets) {
                let location=&source.ranges[0].allocation.location;let count=source.ranges.len();
                let indices=(0..count).filter(|index|users[offset+index]>0).collect::<Vec<_>>();
                let (allocations, packed_slices, wave_staging, h2d_pairs) = if staging_required && !indices.is_empty() {
                    let staging_loc = self.staging.as_ref().ok_or_else(|| DataFlowError::Invalid("remote materialization requires Host staging".into()))?;
                    let wave_sizes: Vec<usize> = indices.iter().map(|index| source.ranges[*index].allocation.bytes).collect();
                    let stage = match self.store.reserve_packed_staging(staging_loc, &wave_sizes) {
                        Ok(buf) => buf,
                        Err(DataFlowError::Invalid(_)) => self.store.reserve_staging(staging_loc, &wave_sizes)?,
                        Err(error) => return Err(error),
                    };
                    if let Some((slab, slices)) = stage.packed_spans() {
                        let slab_alloc = slab.clone();
                        let slice_vec = slices.to_vec();
                        for (&index, &(off, len)) in indices.iter().zip(&slice_vec) {
                            receive[offset + index] = Some(crate::memory::LayoutSpan { allocation: slab_alloc.clone(), offset: off, bytes: len });
                        }
                        let h2d: WaveH2dPairs = if pipelined_h2d {
                            let mut pairs = Vec::new();
                            for (&index, &(off, len)) in indices.iter().zip(&slice_vec) {
                                for dst in std::mem::take(&mut direct_groups[offset + index]) {
                                    pairs.push((slab_alloc.clone(), off, dst, 0, len));
                                }
                            }
                            pairs
                        } else { Vec::new() };
                        (vec![slab_alloc], Some(slice_vec), Some(stage), h2d)
                    } else {
                        let stage_allocs = stage.allocations().to_vec();
                        for (&index, alloc) in indices.iter().zip(&stage_allocs) {
                            receive[offset + index] = Some(crate::memory::LayoutSpan { allocation: alloc.clone(), offset: 0, bytes: alloc.bytes });
                        }
                        let h2d: WaveH2dPairs = if pipelined_h2d {
                            let mut pairs = Vec::new();
                            for (&index, stage_alloc) in indices.iter().zip(&stage_allocs) {
                                for dst in std::mem::take(&mut direct_groups[offset + index]) {
                                    let len = dst.bytes;
                                    pairs.push((stage_alloc.clone(), 0, dst, 0, len));
                                }
                            }
                            pairs
                        } else { Vec::new() };
                        (stage_allocs, None, Some(stage), h2d)
                    }
                } else {
                    let mut direct_allocs: Vec<Allocation> = Vec::with_capacity(indices.len());
                    let mut fanout_pairs: WaveH2dPairs = Vec::new();
                    for &index in &indices {
                        let mut group = std::mem::take(&mut direct_groups[offset + index]);
                        let primary = group.remove(0);
                        for sibling in group {
                            let len = sibling.bytes;
                            fanout_pairs.push((primary.clone(), 0, sibling, 0, len));
                        }
                        direct_allocs.push(primary);
                    }
                    for (&index, alloc) in indices.iter().zip(&direct_allocs) {
                        receive[offset + index] = Some(crate::memory::LayoutSpan { allocation: alloc.clone(), offset: 0, bytes: alloc.bytes });
                    }
                    (direct_allocs, None, None, fanout_pairs)
                };
                let selection=(indices.len()!=count).then_some(indices);
                waves.push_back(RemoteWave {
                    address,
                    request: RemoteRequest {namespace:self.namespace.clone(),token:self.token.clone(),provider:location.endpoint.clone(),epoch:location.epoch,
                        pages:vec![],typed:None,allow_device:self.store.remote_device_allowed(),speculative:false,transfer_protocol:self.store.remote_protocol(),allowed_source_media:None,frozen:Some(source)},
                    allocations,
                    packed_slices,
                    staging: wave_staging,
                    selection,
                    h2d_pairs,
                });
            }
            let mut transforms:BTreeMap<Vec<u8>,(crate::core::layout::BoundPlan,Vec<crate::memory::PackedLayoutPage>)>=BTreeMap::new();
            if conversion {
                for (selected,specs,target,allocation) in programs {
                    let signature=serde_json::to_vec(&(&specs,&target))?;
                    let entry=transforms.entry(signature.clone()).or_insert_with(||(compiled.remove(&signature).unwrap(),Vec::new()));
                    entry.1.push(crate::memory::PackedLayoutPage {
                        sources:selected.iter().enumerate().map(|(i,index)|(format!("s{i}"),receive[*index].as_ref().unwrap().clone())).collect(),
                        targets:BTreeMap::from([("target".into(),crate::memory::LayoutSpan { allocation: allocation.clone(), offset: 0, bytes: allocation.bytes })])});
                }
            }
            let (remote_pages,remote_bytes)=remote_extent(&waves);
            let mut io=Materialization {scope,incoming:MaterializationTargets::Granted(targets),reads:vec![],cancelled:false,outcome:None,
                staging:None,completed_stagings:vec![],staged_targets,h2d_inflight:vec![],pending_finish_h2d:vec![],pipelined_h2d,local_leases:vec![],local_leases_unknown:false,local_pages:vec![],speculative:false,transforms:transforms.into_values().collect(),store:self.store.clone(),peer_control:self.peer_control.clone(),deferred_handoff_acks:vec![],speculative_remote_provenance:vec![],waves,timeout:self.timeout,source_limit:self.source_limit,connect_permits:self.connect_permits.clone(),
                connecting:vec![],stop_connecting:Arc::new(AtomicBool::new(false)),failure:None,remote_pages,remote_bytes,full_slot_bytes:remote_bytes,sender_permute:false,receipt_emitted:false,registered_real_waker:false};
            io.start_batch().await?;Ok(Box::new(io) as Box<dyn SequenceMaterialization>)
        })))
    }
    fn prepare(self:Arc<Self>,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->Result<crate::global_param::transfers::PreparedMaterialization> {
        self.prepare_cache_fill(scope, pages, false)
    }

    fn prepare_speculative(
        self: Arc<Self>,
        scope: Arc<RequestScope>,
        pages: Vec<SequencePageTarget>,
    ) -> Result<crate::global_param::transfers::PreparedMaterialization> {
        self.prepare_cache_fill(scope, pages, true)
    }

    fn prepare_deferred(
        self: Arc<Self>,
        scope: Arc<RequestScope>,
        pages: Vec<SequencePageTarget>,
        reservation: Arc<Mutex<StagedIncomingReservation>>,
    ) -> Result<crate::global_param::transfers::PreparedMaterialization> {
        scope.check()?;
        let bytes = self.estimate(&pages)?;
        // Forward staged waves write into an uncommitted, cancellable
        // `StagedIncomingReservation` before terminal commit or foreground
        // Decode adoption. Under downstream capacity pressure the reservation
        // may be aborted before publication, so staged reads MUST stay
        // speculative (`speculative = true`) and never suppress or release
        // source handoff protection prematurely.
        let start = Box::pin(async move {
            self.begin_with_targets_checked(scope, pages, None, Some(reservation), true, true).await
        }) as MaterializerFuture<'static, Box<dyn SequenceMaterialization>>;
        Ok(crate::global_param::transfers::PreparedMaterialization::new(bytes, start))
    }

    fn begin(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
        Box::pin(self.begin_shared(scope,pages))
    }
    fn begin_into(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>,targets:crate::global_param::request_refs::RequestLandingTargets)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
        Box::pin(self.begin_with_targets(scope,pages,Some(targets),None,false))
    }
}
impl RemoteMaterializer {
    fn prepare_cache_fill(
        self: Arc<Self>,
        scope: Arc<RequestScope>,
        pages: Vec<SequencePageTarget>,
        speculative: bool,
    ) -> Result<crate::global_param::transfers::PreparedMaterialization> {
        scope.check()?;
        let (joined, remaining, total_bytes) = self.shared_consumers(pages)?;
        let bytes = if remaining.is_empty() {
            0
        } else if joined.is_empty() {
            total_bytes
        } else {
            self.estimate(&remaining)?
        };
        let start = if remaining.is_empty() { None } else {
            let scope = scope.clone();
            Some(Box::pin(async move {
                self.begin_with_targets_checked(RequestScope::cache_fill(&scope)?, remaining, None, None, speculative, true).await
            }) as MaterializerFuture<'static, Box<dyn SequenceMaterialization>>)
        };
        Ok(crate::global_param::transfers::PreparedMaterialization::cache_fill(bytes, scope, joined, start))
    }
    fn shared_consumers(&self,pages:Vec<SequencePageTarget>)->Result<(Vec<crate::global_param::transfers::SequenceConsumer>,Vec<SequencePageTarget>,usize)> {
        if pages.is_empty() || pages.len()>1_048_576 {return Err(DataFlowError::Invalid("remote materialization page bounds".into()));}
        let total_bytes = self.estimate(&pages)?;
        let mut unique:std::collections::HashSet<(&PageIdentity,&ReplicaKey),ahash::RandomState>=std::collections::HashSet::with_capacity_and_hasher(pages.len(),ahash::RandomState::default());
        let mut validated_targets:std::collections::HashSet<&ReplicaKey,ahash::RandomState>=std::collections::HashSet::with_hasher(ahash::RandomState::default());
        for page in &pages {
            page.page.validate()?;
            if validated_targets.insert(&page.target) {
                page.target.validate()?;
            }
            if !unique.insert((&page.page,&page.target)) {return Err(DataFlowError::Invalid("duplicate remote target".into()));}
        }
        let mut joined=Vec::new();let mut owners=std::collections::HashSet::new();let mut remaining=Vec::new();
        let shared_hits=self.store.shared_copies_batch(pages.iter().map(|page|(&page.page,&page.target)));
        let mut any_joined = false;
        let mut aligned_cache: std::collections::HashMap<Location, Vec<Location>, ahash::RandomState> =
            std::collections::HashMap::with_hasher(ahash::RandomState::default());
        let mut joined_flags: Vec<Option<Arc<crate::global_param::transfers::SequenceFence>>> =
            Vec::with_capacity(pages.len());
        for (page,hit) in pages.iter().zip(shared_hits) {
            if let Some((copy,bytes))=hit {
                let expected=if page.sources.len()==1 && page.sources[0].layout==page.target.layout {
                    page.sources[0].bytes.parse::<usize>().map_err(|_|DataFlowError::Invalid("shared copy source size".into()))?
                } else {self.store.component_layout_bytes(&page.target.layout,&page.page.component)?};
                if bytes!=expected {return Err(DataFlowError::Invalid("shared copy target extent differs".into()));}
                any_joined = true;
                joined_flags.push(Some(copy));
            } else {
                joined_flags.push(None);
            }
        }
        if !any_joined {
            return Ok((Vec::new(), pages, total_bytes));
        }
        // Never split an aligned slot group for the same logical page across
        // `joined` and `remaining`: `shared_copies_batch` reads per-component
        // `PageCell`s without a cross-component lock, so a concurrent
        // `attach_targets` or `SequenceFence` retirement can momentarily expose
        // only part of an aligned logical page as a shared copy. If any member
        // of an aligned group misses `shared_copy`, keep the entire aligned
        // logical page together in `remaining` so `prepare_incoming` preserves
        // exact aligned logical-page coverage.
        let mut unjoined_locs_by_logical: std::collections::HashMap<
            crate::global_param::replicas::LogicalPageKey,
            std::collections::HashSet<Location, ahash::RandomState>,
            ahash::RandomState,
        > = std::collections::HashMap::with_hasher(ahash::RandomState::default());
        for (page, hit) in pages.iter().zip(&joined_flags) {
            if hit.is_none() {
                unjoined_locs_by_logical
                    .entry(page.page.logical_key())
                    .or_default()
                    .insert(page.target.location.clone());
            }
        }
        if !unjoined_locs_by_logical.is_empty() {
            for (page, hit) in pages.iter().zip(&mut joined_flags) {
                if hit.is_none() {
                    continue;
                }
                let Some(unjoined_locs) = unjoined_locs_by_logical.get(&page.page.logical_key()) else {
                    continue;
                };
                let members = if let Some(cached) = aligned_cache.get(&page.target.location) {
                    cached
                } else {
                    let resolved = self.store.aligned_locations(&page.target.location)?;
                    aligned_cache.entry(page.target.location.clone()).or_insert(resolved)
                };
                if members.iter().any(|member| unjoined_locs.contains(member)) {
                    *hit = None;
                }
            }
        }
        // Also guard against a fence closing mid-loop: if `copy.consumer()`
        // yields a closed fence for one component of an aligned logical page,
        // demote every component of that same `(logical_key, aligned_group)`
        // back into `remaining`.
        let mut consumer_cache: std::collections::HashMap<usize, bool, ahash::RandomState> =
            std::collections::HashMap::with_hasher(ahash::RandomState::default());
        let mut newly_unjoined = false;
        for (page, hit) in pages.iter().zip(&mut joined_flags) {
            let Some(copy) = hit.as_ref() else { continue; };
            let ptr = Arc::as_ptr(copy) as usize;
            let active = match consumer_cache.get(&ptr) {
                Some(&val) => val,
                None => {
                    let consumer = copy.consumer();
                    let ok = consumer.fence().is_ok();
                    if ok && owners.insert(ptr) {
                        joined.push(consumer);
                    }
                    consumer_cache.insert(ptr, ok);
                    ok
                }
            };
            if !active {
                *hit = None;
                unjoined_locs_by_logical
                    .entry(page.page.logical_key())
                    .or_default()
                    .insert(page.target.location.clone());
                newly_unjoined = true;
            }
        }
        if newly_unjoined {
            for (page, hit) in pages.iter().zip(&mut joined_flags) {
                if hit.is_none() {
                    continue;
                }
                let Some(unjoined_locs) = unjoined_locs_by_logical.get(&page.page.logical_key()) else {
                    continue;
                };
                let members = if let Some(cached) = aligned_cache.get(&page.target.location) {
                    cached
                } else {
                    let resolved = self.store.aligned_locations(&page.target.location)?;
                    aligned_cache.entry(page.target.location.clone()).or_insert(resolved)
                };
                if members.iter().any(|member| unjoined_locs.contains(member)) {
                    *hit = None;
                }
            }
        }
        for (page, hit) in pages.into_iter().zip(joined_flags) {
            if hit.is_none() {
                remaining.push(page);
            }
        }
        Ok((joined,remaining,total_bytes))
    }
    async fn begin_shared(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->Result<Box<dyn SequenceMaterialization>> {
        use crate::global_param::transfers::SequenceFence;
        scope.check()?;
        let (mut joined,remaining,_)=self.shared_consumers(pages)?;
        if !remaining.is_empty() {
            let io=self.begin_with_targets_checked(RequestScope::cache_fill(&scope)?,remaining,None,None,false,true).await?;
            let original=SequenceFence::new(io);joined.push(original.consumer());original.attach_targets();
        }
        Ok(crate::global_param::transfers::joined_copy(scope,joined))
    }
    async fn begin_with_targets(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>,
        granted:Option<crate::global_param::request_refs::RequestLandingTargets>,
        deferred_sink:Option<Arc<Mutex<StagedIncomingReservation>>>,
        speculative:bool)->Result<Box<dyn SequenceMaterialization>> {
        self.begin_with_targets_checked(scope, pages, granted, deferred_sink, speculative, false).await
    }
    async fn begin_with_targets_checked(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>,
        granted:Option<crate::global_param::request_refs::RequestLandingTargets>,
        deferred_sink:Option<Arc<Mutex<StagedIncomingReservation>>>,
        speculative:bool,
        already_estimated:bool)->Result<Box<dyn SequenceMaterialization>> {
        scope.check()?;
        if pages.is_empty() || pages.len()>1_048_576 {return Err(DataFlowError::Invalid("remote materialization page bounds".into()));}
        if self.peers.is_empty() && pages.iter().any(|page|page.sources.iter().any(|source|source.provider!=page.target.location.endpoint)) {
            return Err(DataFlowError::NotFound("remote materialization is not configured".into()));
        }
        if !already_estimated {
            self.estimate(&pages)?;
        }
        if pages.iter().any(|page|page.sources.len()!=1 || page.sources[0].layout!=page.target.layout) {
            return self.begin_reshard(scope,pages,granted,deferred_sink,speculative).await;
        }
        let mut rows=Vec::with_capacity(pages.len());
        let mut source_rows:std::collections::HashMap<(PageIdentity,ReplicaKey),_,ahash::RandomState>=std::collections::HashMap::with_capacity_and_hasher(pages.len(),ahash::RandomState::default());
        let mut total=0usize;
        let mut any_remote=false;
        let mut source_key_cache:std::collections::HashMap<Arc<str>,ReplicaKey,ahash::RandomState>=std::collections::HashMap::with_hasher(ahash::RandomState::default());
        let mut prefix_contig_cache:std::collections::HashMap<(String,String),bool,ahash::RandomState>=std::collections::HashMap::with_hasher(ahash::RandomState::default());
        for page in pages {
            let published=page.sources.into_iter().next().ok_or_else(|| DataFlowError::Invalid("remote materialization page has no sources".into()))?;
            let bytes=published.bytes.parse::<usize>().map_err(|_|DataFlowError::Invalid("remote descriptor size".into()))?;
            total=total.checked_add(bytes).filter(|n|*n<=self.max_bytes).ok_or_else(||DataFlowError::Exhausted("remote materialization byte admission".into()))?;
            let source=match source_key_cache.get(&published.id) {
                Some(cached) if cached.location.endpoint==published.provider
                    && published.epoch.parse::<u64>().ok()==Some(cached.location.epoch)
                    && cached.layout==published.layout => cached.clone(),
                _ => {
                    let parsed=source_key(&published)?;
                    source_key_cache.insert(published.id.clone(),parsed.clone());
                    parsed
                }
            };
            if source.layout!=page.target.layout {return Err(DataFlowError::Invalid("remote materialization requires exact layout".into()));}
            if source.location.endpoint!=page.target.location.endpoint {any_remote=true;}
            let effective_valid_bytes = match page.valid_bytes {
                Some(valid) if valid > 0 && valid < bytes => {
                    let key = (page.target.layout.clone(), page.page.component.to_string());
                    let contig = match prefix_contig_cache.get(&key) {
                        Some(&cached) => cached,
                        None => {
                            let ok = self
                                .store
                                .compiled_component_layout(&page.target.layout, &page.page.component)
                                .map(|compiled| compiled.is_token_major_prefix_contiguous())
                                .unwrap_or(false);
                            prefix_contig_cache.insert(key, ok);
                            ok
                        }
                    };
                    contig.then_some(valid)
                }
                _ => None,
            };
            let identity=(page.page.clone(),page.target.clone());
            if source_rows.insert(identity,(source,published,effective_valid_bytes)).is_some() {return Err(DataFlowError::Invalid("duplicate remote target".into()));}
            rows.push((page.page,page.target,bytes));
        }
        let mut incoming=MaterializationTargets::prepare(&self.store,&scope,&rows,granted,deferred_sink)?;
        let mut direct_cache:std::collections::HashMap<Location,bool,ahash::RandomState>=std::collections::HashMap::with_hasher(ahash::RandomState::default());
        let mut layout_cache:std::collections::HashMap<(String,String),Option<crate::core::layout::LayoutSpec>,ahash::RandomState>=std::collections::HashMap::with_hasher(ahash::RandomState::default());
        let mut staged_targets:Vec<(Allocation,usize)>=Vec::new();
        if any_remote {
        for (page,target,allocation) in incoming.targets()? {
            let (source,_,valid_bytes)=&source_rows[&(page.clone(),target.clone())];
            if source.location.endpoint!=target.location.endpoint {
                let direct=match direct_cache.get(&target.location) {
                    Some(&cached)=>cached,
                    None=>{let d=self.store.remote_direct(&target.location)?;direct_cache.insert(target.location.clone(),d);d}
                };
                if !direct {
                    let transfer_bytes = valid_bytes.unwrap_or(allocation.bytes);
                    staged_targets.push((allocation.clone(), transfer_bytes));
                }
            }
        }
        }
        let mut local_leases=Vec::new();let mut local_copies:Vec<(Allocation,Allocation,usize)>=Vec::new();
        let mut local_pages=Vec::new();
        let mut pending_local_items:Vec<(PageIdentity,ReplicaKey,crate::global_param::metadata::redis::PublishedReplica)>=Vec::new();
        let mut pending_local_targets:Vec<(Allocation,usize)>=Vec::new();
        let mut full_slot_bytes=0usize;
        let mut groups:BTreeMap<(String,u64),Vec<(RemotePage,PlannedWaveTarget)>>=BTreeMap::new();
        struct ExactRemoteTarget {
            page: PageIdentity,
            allocation: Allocation,
            layout: Option<crate::core::layout::LayoutSpec>,
            valid_bytes: Option<usize>,
            transfer_bytes: usize,
            direct: bool,
        }
        let dedup_enabled = crate::service::remote_dedup::remote_pull_dedup_enabled();
        let mut remote_inputs: Vec<
            crate::service::remote_dedup::DedupTargetInput<
                PageIdentity,
                ExactRemoteTarget,
                (ReplicaKey, crate::global_param::metadata::redis::PublishedReplica),
            >,
        > = Vec::new();
        for (page,target,allocation) in incoming.targets()? {
            let allocation=allocation.clone();
            let (source,published,valid_bytes)=source_rows.remove(&(page.clone(),target.clone()))
                .ok_or_else(|| DataFlowError::Stale("remote materialization target source absent".into()))?;
            if source.location.endpoint==target.location.endpoint {
                let copy_bytes=valid_bytes.unwrap_or(allocation.bytes);
                pending_local_items.push((page.clone(),source,published));
                pending_local_targets.push((allocation,copy_bytes));
                local_pages.push(page.clone());
                continue;
            }
            full_slot_bytes = full_slot_bytes.saturating_add(allocation.bytes);
            let layout_key=(target.layout.clone(),page.component.to_string());
            let layout=if let Some(cached)=layout_cache.get(&layout_key) {cached.clone()} else {
                let resolved=match self.store.component_layout(&target.layout,&page.component) {Ok(spec)=>Some(spec),Err(DataFlowError::NotFound(_))=>None,Err(error)=>return Err(error)};
                layout_cache.insert(layout_key,resolved.clone());
                resolved
            };
            let direct=direct_cache.get(&target.location).copied().unwrap_or(false);
            let transfer_bytes = valid_bytes.unwrap_or(allocation.bytes);
            let token_shard = self.store.registered_target_token_shard(target);
            let page_stripe = self.store.registered_target_page_stripe(target);
            let unique_id = remote_inputs.len();
            let delivery_domain = crate::service::remote_dedup::DedupDeliveryDomain::from_target(
                &target.location.storage,
                direct,
                dedup_enabled,
                unique_id,
            );
            let source_key = format!(
                "{}|{}|{}|{}|{}",
                source.location.endpoint, source.location.epoch, source.location.pool, source.layout, published.id
            );
            let src_rank_hint = crate::service::remote_dedup::storage_device_hint(&source.location.storage);
            let local_device_hint = crate::service::remote_dedup::storage_device_hint(&target.location.storage);
            remote_inputs.push(crate::service::remote_dedup::DedupTargetInput {
                signature: crate::service::remote_dedup::ReplicaPayloadSignature {
                    content: page.clone(),
                    layout: crate::service::remote_dedup::LayoutEquivalence::from_opt(layout.clone(), &target.layout),
                    token_shard,
                    page_stripe,
                    transfer_bytes,
                    delivery_domain,
                },
                local_device_hint,
                target: ExactRemoteTarget {
                    page: page.clone(),
                    allocation,
                    layout,
                    valid_bytes,
                    transfer_bytes,
                    direct,
                },
                sources: vec![crate::service::remote_dedup::DedupSourceCandidate {
                    source_key,
                    rank_hint: src_rank_hint,
                    source: (source, published),
                }],
            });
        }
        if !remote_inputs.is_empty() {
            let plan = crate::service::remote_dedup::plan_remote_replica_dedup(remote_inputs, dedup_enabled)?;
            for group in plan.groups {
                let (source, published) = group.chosen_source;
                let primary = group.primary;
                let extra: Vec<(Allocation, usize)> = group
                    .siblings
                    .into_iter()
                    .map(|sibling| (sibling.allocation, sibling.transfer_bytes))
                    .collect();
                let planned_target = if !primary.direct {
                    PlannedWaveTarget::StagedH2d {
                        dst: primary.allocation,
                        copy_bytes: primary.transfer_bytes,
                        extra_dsts: extra,
                    }
                } else {
                    PlannedWaveTarget::Direct {
                        dst: primary.allocation,
                        fanout: extra,
                    }
                };
                groups
                    .entry((source.location.endpoint.clone(), source.location.epoch))
                    .or_default()
                    .push((
                        RemotePage {
                            page: primary.page,
                            source,
                            published,
                            layout: primary.layout,
                            transform: None,
                            valid_bytes: primary.valid_bytes,
                        },
                        planned_target,
                    ));
            }
        }
        if !pending_local_items.is_empty() {
            let acquired = self.store.acquire_local_export_source_exact_batch(&scope, &pending_local_items).await?;
            local_leases.reserve(acquired.len());
            local_copies.reserve(acquired.len());
            for (lease, (allocation, copy_bytes)) in acquired.into_iter().zip(pending_local_targets) {
                local_copies.push((lease.allocation().clone(), allocation, copy_bytes));
                local_leases.push(lease);
            }
        }
        incoming.retain_sources(local_leases);
        let (waves, _) = self.remote_waves_planned(groups, speculative, remote_pipeline_wave_bytes())?;
        let deferred_handoff_acks=collect_deferred_handoff_acks(&waves,speculative);
        let speculative_remote_provenance=collect_speculative_remote_provenance(&waves,speculative);
        let (remote_pages,remote_bytes)=remote_extent(&waves);
        let pipelined_h2d = !staged_targets.is_empty();
        let mut deferred_local_copies: WaveH2dPairs = Vec::new();
        let mut deferred_local_pages: Vec<PageIdentity> = Vec::new();
        if waves.is_empty() {
            local_copies.sort_unstable_by(|(sa, ta, _), (sb, tb, _)| {
                sa.location.pool.cmp(&sb.location.pool)
                    .then_with(|| ta.location.pool.cmp(&tb.location.pool))
                    .then_with(|| sa.slot.cmp(&sb.slot))
            });
            let any_bounded_local = local_copies.iter().any(|(s, _, b)| *b < s.bytes);
            if any_bounded_local {
                for wave in local_copies.chunks(1024) {
                    incoming.arm()?;match self.store.copy_allocations_bounded(wave).await {
                        Completion::Complete=>incoming.fenced(),
                        Completion::FailedSafe(reason)=>{incoming.fenced();return Err(DataFlowError::Transfer(reason));},
                        Completion::Unavailable(ticket)=>{incoming.fenced();return Err(DataFlowError::DeviceCapacity(ticket));},
                        Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
                    }
                    self.store.verify_materialization_copies_bounded(wave).await?;
                }
            } else {
                let full_copies: Vec<(Allocation, Allocation)> = local_copies.into_iter().map(|(s, t, _)| (s, t)).collect();
                for wave in full_copies.chunks(1024) {
                    incoming.arm()?;match self.store.copy_allocations(wave).await {
                        Completion::Complete=>incoming.fenced(),
                        Completion::FailedSafe(reason)=>{incoming.fenced();return Err(DataFlowError::Transfer(reason));},
                        Completion::Unavailable(ticket)=>{incoming.fenced();return Err(DataFlowError::DeviceCapacity(ticket));},
                        Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
                    }
                    self.store.verify_materialization_copies(wave).await?;
                }
            }
            if !speculative && !local_pages.is_empty() {
                local_pages.sort_unstable();
                local_pages.dedup();
                self.store.note_handoff_pages_exported(&local_pages);
            }
        } else {
            deferred_local_copies = local_copies.into_iter().map(|(s, d, b)| (s, 0, d, 0, b)).collect();
            deferred_local_pages = local_pages;
        }
        scope.check()?;
        let mut io=Materialization {scope,incoming,reads:vec![],cancelled:false,outcome:None,staging:None,completed_stagings:vec![],staged_targets,h2d_inflight:vec![],pending_finish_h2d:vec![],pipelined_h2d,local_leases:vec![],local_leases_unknown:false,local_pages:deferred_local_pages,speculative,transforms:vec![],store:self.store.clone(),peer_control:self.peer_control.clone(),deferred_handoff_acks,speculative_remote_provenance,
            waves,timeout:self.timeout,source_limit:self.source_limit,connect_permits:self.connect_permits.clone(),connecting:vec![],stop_connecting:Arc::new(AtomicBool::new(false)),failure:None,remote_pages,remote_bytes,full_slot_bytes,sender_permute:false,receipt_emitted:false,registered_real_waker:false};
        io.start_batch().await?;
        if !deferred_local_copies.is_empty() {
            io.launch_wave_h2d((deferred_local_copies, None));
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            io.poll_h2d(&mut context, 0);
        }
        Ok(Box::new(io) as Box<dyn SequenceMaterialization>)
    }
}
impl RemoteMaterializer {
    fn transfer_sources(&self,page:&SequencePageTarget)->Result<Vec<RemotePage>> {
        let mut layout_cache = ahash::AHashMap::new();
        let mut key_cache = ahash::AHashMap::new();
        let mut fragment_cache = ahash::AHashMap::new();
        self.transfer_sources_cached(page, &mut layout_cache, &mut key_cache, &mut fragment_cache)
    }
    fn transfer_sources_cached(
        &self,
        page: &SequencePageTarget,
        layout_cache: &mut ahash::AHashMap<(String, String), Arc<crate::core::layout::LayoutSpec>>,
        key_cache: &mut ahash::AHashMap<Arc<str>, ReplicaKey>,
        fragment_cache: &mut ahash::AHashMap<(String, String, Vec<String>), Option<Arc<crate::core::layout::LayoutSpec>>>,
    ) -> Result<Vec<RemotePage>> {
        let mut get_layout = |layout_name: &str, component: &str| -> Result<Arc<crate::core::layout::LayoutSpec>> {
            let key = (layout_name.to_string(), component.to_string());
            if let Some(spec) = layout_cache.get(&key) {
                return Ok(spec.clone());
            }
            let spec = Arc::new(self.store.component_layout(layout_name, component)?);
            layout_cache.insert(key, spec.clone());
            Ok(spec)
        };
        let gather = page.sources.len() > 1;
        let target = get_layout(&page.target.layout, &page.page.component)?;
        let mut groups: BTreeMap<(String, String), Vec<(RemotePage, Arc<crate::core::layout::LayoutSpec>)>> = BTreeMap::new();
        let mut result = Vec::with_capacity(page.sources.len());
        for published in &page.sources {
            let source = match key_cache.get(&published.id) {
                Some(cached) if cached.location.endpoint == published.provider
                    && published.epoch.parse::<u64>().ok() == Some(cached.location.epoch)
                    && cached.layout == published.layout => cached.clone(),
                _ => {
                    let parsed = source_key(published)?;
                    key_cache.insert(published.id.clone(), parsed.clone());
                    parsed
                }
            };
            let layout_arc = get_layout(&source.layout, &page.page.component)?;
            let request = RemotePage { page: page.page.clone(), source, published: published.clone(), layout: Some(layout_arc.as_ref().clone()), transform: None, valid_bytes: None };
            if gather && published.provider != page.target.location.endpoint {
                groups.entry((published.provider.clone(), published.epoch.clone())).or_default().push((request, layout_arc));
            } else {
                let mut request = request;
                if published.provider != page.target.location.endpoint {
                    let fkey = (page.target.layout.clone(), page.page.component.to_string(), vec![request.source.layout.clone()]);
                    let cached_frag = match fragment_cache.get(&fkey) {
                        Some(cached) => cached.clone(),
                        None => {
                            let computed = destination_fragment(target.as_ref(), std::slice::from_ref(layout_arc.as_ref()))?.map(Arc::new);
                            fragment_cache.insert(fkey, computed.clone());
                            computed
                        }
                    };
                    // Only request a sender-side transform when the projected
                    // destination fragment actually differs from the source
                    // layout. When `destination_fragment` returns `None` or the
                    // source already matches the fragment, export verbatim
                    // (`transform = None`) without an unnecessary sender copy.
                    if let Some(projected) = cached_frag {
                        if projected.as_ref() != layout_arc.as_ref() {
                            request.transform = Some(RemoteTransform { additional_sources: vec![], target_layout: projected.as_ref().clone() });
                        }
                    }
                }
                result.push(request);
            }
        }
        for (_, group) in groups {
            let fkey = (page.target.layout.clone(), page.page.component.to_string(), group.iter().map(|(p, _)| p.source.layout.clone()).collect());
            let cached_group_frag = match fragment_cache.get(&fkey) {
                Some(cached) => cached.clone(),
                None => {
                    let specs: Vec<_> = group.iter().map(|(_, spec)| spec.as_ref().clone()).collect();
                    let computed = destination_fragment(target.as_ref(), &specs)?.map(Arc::new);
                    fragment_cache.insert(fkey, computed.clone());
                    computed
                }
            };
            let fragments = match cached_group_frag {
                Some(fragment) => vec![(group, Some(fragment))],
                None => group.into_iter().map(|(p, layout_arc)| {
                    let single_key = (page.target.layout.clone(), page.page.component.to_string(), vec![p.source.layout.clone()]);
                    let computed = match fragment_cache.get(&single_key) {
                        Some(cached) => cached.clone(),
                        None => {
                            let c = destination_fragment(target.as_ref(), std::slice::from_ref(layout_arc.as_ref()))?.map(Arc::new);
                            fragment_cache.insert(single_key, c.clone());
                            c
                        }
                    };
                    match computed {
                        Some(fragment) => Ok((vec![(p, layout_arc)], Some(fragment))),
                        None => {
                            // A shard whose atoms/tokens cannot form a complete
                            // rectangular destination fragment on a single sender
                            // (e.g., multi-node cyclic DCP or partial universal
                            // shards) exports verbatim (`transform = None`) so
                            // the receiver merges all shards in `begin_reshard`.
                            Ok((vec![(p, layout_arc)], None))
                        }
                    }
                }).collect::<Result<Vec<_>>>()?,
            };
            for (mut sources, fragment) in fragments {
                let (mut first, first_layout) = sources.remove(0);
                if let Some(fragment) = fragment {
                    let needs_transform = !sources.is_empty()
                        || first_layout.as_ref() != fragment.as_ref();
                    if needs_transform {
                        first.transform = Some(RemoteTransform {
                            additional_sources: sources
                                .into_iter()
                                .map(|(p, spec)| Ok(RemoteShard {
                                    source: p.source,
                                    published: p.published,
                                    layout: p.layout.unwrap_or_else(|| spec.as_ref().clone()),
                                }))
                                .collect::<Result<Vec<_>>>()?,
                            target_layout: fragment.as_ref().clone(),
                        });
                    }
                }
                result.push(first);
            }
        }
        Ok(result)
    }
    fn remote_waves_planned(
        &self,
        groups: BTreeMap<(String, u64), Vec<(RemotePage, PlannedWaveTarget)>>,
        speculative: bool,
        wave_byte_cap: usize,
    ) -> Result<(VecDeque<RemoteWave>, Vec<(usize, String, crate::memory::LayoutSpan)>)> {
        let mut per_peer_waves: Vec<VecDeque<RemoteWave>> = Vec::with_capacity(groups.len());
        let mut transform_spans: Vec<(usize, String, crate::memory::LayoutSpan)> = Vec::new();
        for ((provider, epoch), items) in groups {
            let address: SocketAddr = provider.parse().map_err(|_| DataFlowError::Invalid("remote provider control address".into()))?;
            if !self.peers.contains(&address.ip()) {
                return Err(DataFlowError::Invalid("remote provider outside configured peer set".into()));
            }
            let mut slice_intern: ahash::AHashMap<Vec<Vec<String>>, usize> = ahash::AHashMap::new();
            let mut by_bucket: BTreeMap<(crate::memory::StorageMedium, u8, Option<usize>), Vec<(RemotePage, PlannedWaveTarget)>> = BTreeMap::new();
            for (req, target) in items {
                let slice_id = req.transform.as_ref().map(|tr| {
                    if let Some(&id) = slice_intern.get(&tr.target_layout.slice_axes) {
                        id
                    } else {
                        let id = slice_intern.len();
                        slice_intern.insert(tr.target_layout.slice_axes.clone(), id);
                        id
                    }
                });
                let (storage, kind_tag) = match &target {
                    PlannedWaveTarget::Direct { dst, .. } => (dst.location.storage.clone(), 0u8),
                    PlannedWaveTarget::StagedH2d { dst, .. } => (dst.location.storage.clone(), 1u8),
                    PlannedWaveTarget::StagedTransform { storage, .. } => (storage.clone(), 2u8),
                };
                by_bucket.entry((storage, kind_tag, slice_id)).or_default().push((req, target));
            }
            let mut per_bucket_waves: Vec<VecDeque<RemoteWave>> = Vec::with_capacity(by_bucket.len());
            for ((_, kind_tag, _), mut bucket_items) in by_bucket {
                // Component-major / target-slot-ascending order keeps strict 1:1
                // `(page, target_allocation)` pairing while aligning consecutive
                // spans within each component MR for longer contiguous RDMA runs
                // and tighter RLE descriptor compression per wave.
                bucket_items.sort_by(|(rp_a, target_a), (rp_b, target_b)| {
                    match (target_a, target_b) {
                        (
                            PlannedWaveTarget::Direct { dst: a, .. },
                            PlannedWaveTarget::Direct { dst: b, .. },
                        )
                        | (
                            PlannedWaveTarget::StagedH2d { dst: a, .. },
                            PlannedWaveTarget::StagedH2d { dst: b, .. },
                        ) => a
                            .location
                            .pool
                            .cmp(&b.location.pool)
                            .then_with(|| a.slot.cmp(&b.slot))
                            .then_with(|| rp_a.page.page_id.cmp(&rp_b.page.page_id)),
                        _ => rp_a
                            .page
                            .component
                            .cmp(&rp_b.page.component)
                            .then_with(|| rp_a.page.page_id.cmp(&rp_b.page.page_id)),
                    }
                });
                let item_bytes = |rp: &RemotePage, target: &PlannedWaveTarget| -> usize {
                    match target {
                        PlannedWaveTarget::Direct { dst, .. } => rp.valid_bytes.filter(|&b| b > 0 && b <= dst.bytes).unwrap_or(dst.bytes),
                        PlannedWaveTarget::StagedH2d { copy_bytes, .. } => *copy_bytes,
                        PlannedWaveTarget::StagedTransform { bytes, .. } => *bytes,
                    }
                };
                let bucket_bytes: usize = bucket_items.iter().map(|(rp, target)| item_bytes(rp, target)).sum();
                let needs_pipeline = !self.store.remote_device_allowed()
                    || kind_tag != 0
                    || bucket_items.iter().any(|(rp, _)| matches!(rp.source.location.storage, crate::memory::StorageMedium::File { .. }));
                let effective_byte_cap = if needs_pipeline && wave_byte_cap > 0 && bucket_bytes > wave_byte_cap {
                    wave_byte_cap
                } else {
                    0
                };
                let mut wave_lens: Vec<usize> = Vec::new();
                let mut first = 0;
                while first < bucket_items.len() {
                    let mut end = first;
                    let mut sources = 0;
                    let mut wave_bytes = 0usize;
                    let mut seen: ahash::AHashSet<(&PageIdentity, &ReplicaKey)> = ahash::AHashSet::new();
                    while end < bucket_items.len() {
                        let (request, target) = &bucket_items[end];
                        let page_bytes = item_bytes(request, target);
                        let count = 1 + request.transform.as_ref().map_or(0, |tr| tr.additional_sources.len());
                        let wave_limit = crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES;
                        let dup = seen.contains(&(&request.page, &request.source))
                            || request.transform.as_ref().is_some_and(|tr| {
                                tr.additional_sources.iter().any(|shard| seen.contains(&(&request.page, &shard.source)))
                            });
                        if end > first
                            && (sources + count > wave_limit
                                || (effective_byte_cap > 0 && wave_bytes.saturating_add(page_bytes) > effective_byte_cap)
                                || dup)
                        {
                            break;
                        }
                        if count > wave_limit {
                            return Err(DataFlowError::Invalid("sender source wave bound".into()));
                        }
                        seen.insert((&request.page, &request.source));
                        if let Some(tr) = &request.transform {
                            for shard in &tr.additional_sources {
                                seen.insert((&request.page, &shard.source));
                            }
                        }
                        sources += count;
                        wave_bytes = wave_bytes.saturating_add(page_bytes);
                        end += 1;
                    }
                    wave_lens.push(end - first);
                    first = end;
                }
                let mut bwaves = VecDeque::with_capacity(wave_lens.len());
                let mut drain_iter = bucket_items.into_iter();
                for wave_len in wave_lens {
                    let wave: Vec<(RemotePage, PlannedWaveTarget)> = drain_iter.by_ref().take(wave_len).collect();
                    let allowed_source_media = wave.first().and_then(|(page, _)| {
                        let policy = self.store.match_policy_for(&page.page.parameter);
                        if !policy.prefix_cost.enabled || policy.require_complete {
                            return None;
                        }
                        let media = crate::global_param::tier_cost::AllowedSourceMedia::from_remote_prefix_cost(&policy.prefix_cost);
                        (!media.is_all()).then_some(media)
                    });
                    let mut wave_pages: Vec<RemotePage> = Vec::with_capacity(wave.len());
                    let (allocations, packed_slices, wave_staging, h2d_pairs) = if kind_tag == 0 {
                        let mut direct_allocs: Vec<Allocation> = Vec::with_capacity(wave.len());
                        let mut fanout_h2d: WaveH2dPairs = Vec::new();
                        for (page, target) in wave {
                            wave_pages.push(page);
                            match target {
                                PlannedWaveTarget::Direct { dst, fanout } => {
                                    for (sibling_dst, copy_bytes) in fanout {
                                        fanout_h2d.push((dst.clone(), 0, sibling_dst, 0, copy_bytes));
                                    }
                                    direct_allocs.push(dst);
                                }
                                _ => unreachable!(),
                            }
                        }
                        (direct_allocs, None, None, fanout_h2d)
                    } else {
                        let staging_loc = self.staging.as_ref().ok_or_else(|| {
                            DataFlowError::Invalid(if kind_tag == 2 {
                                "cross-TP materialization requires common Host staging".into()
                            } else {
                                "remote materialization requires Host staging".into()
                            })
                        })?;
                        let wave_sizes: Vec<usize> = wave.iter().map(|(rp, target)| item_bytes(rp, target)).collect();
                        let stage = match self.store.reserve_packed_staging(staging_loc, &wave_sizes) {
                            Ok(buf) => buf,
                            Err(DataFlowError::Invalid(_)) => self.store.reserve_staging(staging_loc, &wave_sizes)?,
                            Err(error) => return Err(error),
                        };
                        if let Some((slab, slices)) = stage.packed_spans() {
                            let slab_alloc = slab.clone();
                            let slice_vec = slices.to_vec();
                            let mut h2d: WaveH2dPairs = Vec::new();
                            for ((page, target), &(offset, bytes)) in wave.into_iter().zip(&slice_vec) {
                                wave_pages.push(page);
                                match target {
                                    PlannedWaveTarget::StagedH2d { dst, copy_bytes, extra_dsts } => {
                                        h2d.push((slab_alloc.clone(), offset, dst, 0, copy_bytes.min(bytes)));
                                        for (extra_dst, extra_bytes) in extra_dsts {
                                            h2d.push((slab_alloc.clone(), offset, extra_dst, 0, extra_bytes.min(bytes)));
                                        }
                                    }
                                    PlannedWaveTarget::StagedTransform { consumers, bytes: expected_bytes, .. } => {
                                        if expected_bytes != bytes {
                                            return Err(DataFlowError::Invalid("cross-TP source typed extent".into()));
                                        }
                                        for (program_idx, source_id) in consumers {
                                            transform_spans.push((
                                                program_idx,
                                                source_id,
                                                crate::memory::LayoutSpan { allocation: slab_alloc.clone(), offset, bytes },
                                            ));
                                        }
                                    }
                                    PlannedWaveTarget::Direct { .. } => unreachable!(),
                                }
                            }
                            (vec![slab_alloc], Some(slice_vec), Some(stage), h2d)
                        } else {
                            let stage_allocs = stage.allocations().to_vec();
                            let mut h2d: WaveH2dPairs = Vec::new();
                            for ((page, target), stage_alloc) in wave.into_iter().zip(&stage_allocs) {
                                wave_pages.push(page);
                                match target {
                                    PlannedWaveTarget::StagedH2d { dst, copy_bytes, extra_dsts } => {
                                        h2d.push((stage_alloc.clone(), 0, dst, 0, copy_bytes));
                                        for (extra_dst, extra_bytes) in extra_dsts {
                                            h2d.push((stage_alloc.clone(), 0, extra_dst, 0, extra_bytes));
                                        }
                                    }
                                    PlannedWaveTarget::StagedTransform { consumers, bytes: expected_bytes, .. } => {
                                        if expected_bytes != stage_alloc.bytes {
                                            return Err(DataFlowError::Invalid("cross-TP source typed extent".into()));
                                        }
                                        for (program_idx, source_id) in consumers {
                                            transform_spans.push((
                                                program_idx,
                                                source_id,
                                                crate::memory::LayoutSpan { allocation: stage_alloc.clone(), offset: 0, bytes: stage_alloc.bytes },
                                            ));
                                        }
                                    }
                                    PlannedWaveTarget::Direct { .. } => unreachable!(),
                                }
                            }
                            (stage_allocs, None, Some(stage), h2d)
                        }
                    };
                    bwaves.push_back(RemoteWave {
                        address,
                        request: RemoteRequest {
                            frozen: None,
                            typed: None,
                            transfer_protocol: self.store.remote_protocol(),
                            allowed_source_media,
                            allow_device: self.store.remote_device_allowed(),
                            speculative,
                            namespace: self.namespace.clone(),
                            token: self.token.clone(),
                            provider: provider.clone(),
                            epoch,
                            pages: wave_pages,
                        },
                        allocations,
                        packed_slices,
                        staging: wave_staging,
                        selection: None,
                        h2d_pairs,
                    });
                }
                if !bwaves.is_empty() { per_bucket_waves.push(bwaves); }
            }
            let mut peer_waves = VecDeque::new();
            loop {
                let mut progressed = false;
                for bwaves in &mut per_bucket_waves {
                    if let Some(wave) = bwaves.pop_front() {
                        peer_waves.push_back(wave);
                        progressed = true;
                    }
                }
                if !progressed { break; }
            }
            if !peer_waves.is_empty() {
                per_peer_waves.push(peer_waves);
            }
        }
        let mut waves = VecDeque::new();
        loop {
            let mut progressed = false;
            for peer_waves in &mut per_peer_waves {
                if let Some(wave) = peer_waves.pop_front() {
                    waves.push_back(wave);
                    progressed = true;
                }
            }
            if !progressed { break; }
        }
        if !speculative && waves.len() > 1 {
            for wave in &mut waves {
                wave.request.speculative = true;
            }
        }
        Ok((waves, transform_spans))
    }
    async fn begin_reshard(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>,
        granted:Option<crate::global_param::request_refs::RequestLandingTargets>,
        deferred_sink:Option<Arc<Mutex<StagedIncomingReservation>>>,
        speculative:bool)->Result<Box<dyn SequenceMaterialization>> {
        let mut rows=Vec::with_capacity(pages.len());
        let mut sources: ahash::AHashMap<(PageIdentity, ReplicaKey), Vec<RemotePage>> = ahash::AHashMap::with_capacity(pages.len());
        let mut spec_cache: ahash::AHashMap<(String, String), (Arc<crate::core::layout::LayoutSpec>, usize)> = ahash::AHashMap::new();
        let mut layout_cache: ahash::AHashMap<(String, String), Arc<crate::core::layout::LayoutSpec>> = ahash::AHashMap::new();
        let mut key_cache: ahash::AHashMap<Arc<str>, ReplicaKey> = ahash::AHashMap::new();
        let mut fragment_cache: ahash::AHashMap<(String, String, Vec<String>), Option<Arc<crate::core::layout::LayoutSpec>>> = ahash::AHashMap::new();
        let mut direct_cache: ahash::AHashMap<Location, bool> = ahash::AHashMap::new();
        for page in pages {
            if page.sources.len()>256 {return Err(DataFlowError::Invalid("cross-TP source descriptor bound".into()));}
            let key = (page.target.layout.clone(), page.page.component.to_string());
            let bytes = match spec_cache.get(&key) {
                Some((_, cached)) => *cached,
                None => {
                    let spec = Arc::new(self.store.component_layout(&page.target.layout, &page.page.component)?);
                    let compiled_bytes = spec.compile(crate::global_param::replicas::layout_limits()).map_err(|e| DataFlowError::Invalid(e.to_string()))?.bytes() as usize;
                    layout_cache.insert(key.clone(), spec.clone());
                    spec_cache.insert(key, (spec, compiled_bytes));
                    compiled_bytes
                }
            };
            let transfers=self.transfer_sources_cached(&page, &mut layout_cache, &mut key_cache, &mut fragment_cache)?;
            if sources.insert((page.page.clone(),page.target.clone()),transfers).is_some() {return Err(DataFlowError::Invalid("duplicate cross-TP target".into()));}
            rows.push((page.page,page.target,bytes));
        }
        let incoming=MaterializationTargets::prepare(&self.store,&scope,&rows,granted,deferred_sink)?;
        let mut target_direct: Vec<(bool, Arc<crate::core::layout::LayoutSpec>)> = Vec::with_capacity(rows.len());
        let mut any_targets=false;
        for (page,target,allocation) in incoming.targets()? {
            any_targets=true;
            let selected=&sources[&(page.clone(),target.clone())];
            let (target_spec, target_bytes) = spec_cache.get(&(target.layout.clone(), page.component.to_string()))
                .map(|(spec, bytes)| (spec.clone(), *bytes))
                .ok_or_else(|| DataFlowError::NotFound("registered typed component layout".into()))?;
            let loc_direct = match direct_cache.get(&target.location) {
                Some(&cached) => cached,
                None => {
                    let direct = self.store.remote_direct(&target.location)?;
                    direct_cache.insert(target.location.clone(), direct);
                    direct
                }
            };
            let is_direct = selected.len()==1
                && selected[0].source.location.endpoint != target.location.endpoint
                && selected[0].transform.as_ref().map(|tr| &tr.target_layout).unwrap_or_else(|| selected[0].layout.as_ref().unwrap()) == target_spec.as_ref()
                && target_bytes == allocation.bytes
                && loc_direct;
            target_direct.push((is_direct, target_spec));
        }
        if !any_targets {return Ok(Box::new(Materialization {scope,incoming,reads:vec![],cancelled:false,outcome:None,staging:None,completed_stagings:vec![],staged_targets:vec![],h2d_inflight:vec![],pending_finish_h2d:vec![],pipelined_h2d:false,local_leases:vec![],local_leases_unknown:false,local_pages:vec![],speculative,transforms:vec![],store:self.store.clone(),peer_control:self.peer_control.clone(),deferred_handoff_acks:vec![],speculative_remote_provenance:vec![],waves:VecDeque::new(),timeout:self.timeout,source_limit:self.source_limit,connect_permits:self.connect_permits.clone(),connecting:vec![],stop_connecting:Arc::new(AtomicBool::new(false)),failure:None,remote_pages:0,remote_bytes:0,full_slot_bytes:0,sender_permute:false,receipt_emitted:false,registered_real_waker:false}));}
        let mut groups:BTreeMap<(String,u64),Vec<(RemotePage,PlannedWaveTarget)>>=BTreeMap::new();
        let mut leases=Vec::new();let mut local_pages=Vec::new();
        struct PendingTransform {
            specs: Vec<crate::core::layout::LayoutSpec>,
            target_spec: crate::core::layout::LayoutSpec,
            sources: BTreeMap<String, crate::memory::LayoutSpan>,
            target: Allocation,
        }
        let mut pending_transforms: Vec<PendingTransform> = Vec::new();
        let mut sender_permute=false;
        let dedup_enabled = crate::service::remote_dedup::remote_pull_dedup_enabled();
        let mut reshard_direct_inputs: Vec<
            crate::service::remote_dedup::DedupTargetInput<PageIdentity, Allocation, RemotePage>,
        > = Vec::new();
        type StagedTransformDedupKey = (
            String,
            u64,
            PageIdentity,
            ReplicaKey,
            Arc<str>,
            Option<crate::core::layout::LayoutSpec>,
            usize,
            crate::memory::StorageMedium,
        );
        let mut staged_transform_index: std::collections::HashMap<
            StagedTransformDedupKey,
            ((String, u64), usize),
            ahash::RandomState,
        > = std::collections::HashMap::with_hasher(ahash::RandomState::default());
        for ((page,target,allocation),(is_direct,target_spec)) in incoming.targets()?.zip(target_direct) {
            let mut selected=sources.remove(&(page.clone(),target.clone()))
                .ok_or_else(|| DataFlowError::Stale("cross-TP target sources absent".into()))?;
            if is_direct {
                let request=selected.remove(0);
                sender_permute |= request.transform.is_some();
                let token_shard = self.store.registered_target_token_shard(target);
                let page_stripe = self.store.registered_target_page_stripe(target);
                let unique_id = reshard_direct_inputs.len();
                let delivery_domain = crate::service::remote_dedup::DedupDeliveryDomain::from_target(
                    &target.location.storage,
                    true,
                    dedup_enabled,
                    unique_id,
                );
                let source_key = format!(
                    "{}|{}|{}|{}|{}",
                    request.source.location.endpoint,
                    request.source.location.epoch,
                    request.source.location.pool,
                    request.source.layout,
                    request.published.id
                );
                let src_rank_hint =
                    crate::service::remote_dedup::storage_device_hint(&request.source.location.storage);
                let local_device_hint =
                    crate::service::remote_dedup::storage_device_hint(&target.location.storage);
                reshard_direct_inputs.push(crate::service::remote_dedup::DedupTargetInput {
                    signature: crate::service::remote_dedup::ReplicaPayloadSignature {
                        content: page.clone(),
                        layout: crate::service::remote_dedup::LayoutEquivalence::Spec(target_spec.as_ref().clone()),
                        token_shard,
                        page_stripe,
                        transfer_bytes: allocation.bytes,
                        delivery_domain,
                    },
                    local_device_hint,
                    target: allocation.clone(),
                    sources: vec![crate::service::remote_dedup::DedupSourceCandidate {
                        source_key,
                        rank_hint: src_rank_hint,
                        source: request,
                    }],
                });
                continue;
            }
            let program_idx = pending_transforms.len();
            let mut specs=Vec::new();let mut bindings=BTreeMap::new();
            for (i,request) in selected.into_iter().enumerate() {
                sender_permute |= request.transform.is_some();
                let layout=match request.transform.as_ref() {
                    Some(t) => t.target_layout.clone(),
                    None => request.layout.clone().ok_or_else(|| DataFlowError::Invalid("cross-TP source layout absent".into()))?,
                };
                if request.source.location.endpoint==target.location.endpoint {
                    let lease=self.store.acquire_local_export_source_exact(&scope,&page,&request.source,&request.published).await?;
                    if request.output_bytes()?!=lease.allocation().bytes {return Err(DataFlowError::Invalid("cross-TP source typed extent".into()));}
                    let lease_alloc = lease.allocation().clone();
                    specs.push(layout);
                    bindings.insert(format!("s{i}"), crate::memory::LayoutSpan { allocation: lease_alloc.clone(), offset: 0, bytes: lease_alloc.bytes });
                    leases.push(lease);local_pages.push(page.clone());
                } else {
                    let out_bytes = request.output_bytes()?;
                    specs.push(layout);
                    let peer_key = (request.source.location.endpoint.clone(), request.source.location.epoch);
                    let source_id = format!("s{i}");
                    let dedup_key = if dedup_enabled {
                        Some((
                            peer_key.0.clone(),
                            peer_key.1,
                            request.page.clone(),
                            request.source.clone(),
                            request.published.id.clone(),
                            request.transform.as_ref().map(|tr| tr.target_layout.clone()),
                            out_bytes,
                            target.location.storage.clone(),
                        ))
                    } else {
                        None
                    };
                    if let Some(existing_loc) = dedup_key.as_ref().and_then(|k| staged_transform_index.get(k)) {
                        if let Some(entry) = groups.get_mut(&existing_loc.0).and_then(|v| v.get_mut(existing_loc.1)) {
                            if let PlannedWaveTarget::StagedTransform { consumers, .. } = &mut entry.1 {
                                consumers.push((program_idx, source_id));
                                continue;
                            }
                        }
                    }
                    let peer_items = groups.entry(peer_key.clone()).or_default();
                    let item_idx = peer_items.len();
                    peer_items.push((
                        request,
                        PlannedWaveTarget::StagedTransform {
                            storage: target.location.storage.clone(),
                            consumers: vec![(program_idx, source_id)],
                            bytes: out_bytes,
                        },
                    ));
                    if let Some(key) = dedup_key {
                        staged_transform_index.insert(key, (peer_key, item_idx));
                    }
                }
            }
            pending_transforms.push(PendingTransform { specs, target_spec: target_spec.as_ref().clone(), sources: bindings, target: allocation.clone() });
        }
        if !reshard_direct_inputs.is_empty() {
            let plan = crate::service::remote_dedup::plan_remote_replica_dedup(
                reshard_direct_inputs,
                dedup_enabled,
            )?;
            for group in plan.groups {
                let request = group.chosen_source;
                let peer_key = (request.source.location.endpoint.clone(), request.source.location.epoch);
                let fanout: Vec<(Allocation, usize)> = group
                    .siblings
                    .into_iter()
                    .map(|alloc| {
                        let len = alloc.bytes;
                        (alloc, len)
                    })
                    .collect();
                groups.entry(peer_key).or_default().push((
                    request,
                    PlannedWaveTarget::Direct { dst: group.primary, fanout },
                ));
            }
        }
        let (waves, transform_spans) = self.remote_waves_planned(groups, speculative, remote_pipeline_wave_bytes())?;
        for (program_idx, source_id, span) in transform_spans {
            pending_transforms[program_idx].sources.insert(source_id, span);
        }
        let mut programs:std::collections::HashMap<(Vec<crate::core::layout::LayoutSpec>,crate::core::layout::LayoutSpec),(crate::core::layout::BoundPlan,Vec<crate::memory::PackedLayoutPage>),ahash::RandomState>=std::collections::HashMap::default();
        for pending in pending_transforms {
            let signature=(pending.specs,pending.target_spec);
            if !programs.contains_key(&signature) {
                let bound=self.store.bind_materialization_layout(signature.0.clone(),signature.1.clone()).await?;
                programs.insert(signature.clone(),(bound,Vec::new()));
            }
            if let Some(entry) = programs.get_mut(&signature) {
                let target_bytes = pending.target.bytes;
                entry.1.push(crate::memory::PackedLayoutPage {
                    sources: pending.sources,
                    targets: BTreeMap::from([("target".into(), crate::memory::LayoutSpan { allocation: pending.target, offset: 0, bytes: target_bytes })]),
                });
            }
        }
        let deferred_handoff_acks=collect_deferred_handoff_acks(&waves,speculative);
        let speculative_remote_provenance=collect_speculative_remote_provenance(&waves,speculative);
        let (remote_pages,remote_bytes)=remote_extent(&waves);
        scope.check()?;
        let mut io=Materialization {scope,incoming,reads:vec![],cancelled:false,outcome:None,staging:None,completed_stagings:vec![],staged_targets:vec![],h2d_inflight:vec![],pending_finish_h2d:vec![],pipelined_h2d:false,local_leases:leases,local_leases_unknown:false,local_pages,speculative,transforms:programs.into_values().collect(),store:self.store.clone(),peer_control:self.peer_control.clone(),deferred_handoff_acks,speculative_remote_provenance,
            waves,timeout:self.timeout,source_limit:self.source_limit,connect_permits:self.connect_permits.clone(),connecting:vec![],stop_connecting:Arc::new(AtomicBool::new(false)),failure:None,remote_pages,remote_bytes,full_slot_bytes:remote_bytes,sender_permute,receipt_emitted:false,registered_real_waker:false};
        io.start_batch().await?;Ok(Box::new(io) as Box<dyn SequenceMaterialization>)
    }
}
impl Materialization {
    fn emit_success_receipt(&mut self) {
        if self.receipt_emitted || self.remote_pages==0 {return;}
        self.receipt_emitted=true;
        if !crate::util::transfer_diagnostics_enabled() {return;}
        let placement = if !self.transforms.is_empty() { "receiver_permute" } else if self.sender_permute { "sender_permute" } else { "exact" };
        if let Some(mut receipt)=successful_remote_receipt_placement(self.remote_pages,self.remote_bytes,placement) {
            if crate::memory::verify_remote_bytes() {receipt["integrity"]="blake3".into();}
            use std::io::Write;
            let _=std::io::stderr().write_all(format!("[TRANSFER-DIAG] {receipt}\n").as_bytes());
        }
    }
    async fn start_batch(&mut self)->Result<()> {
        self.scope.check()?;
        if !self.waves.is_empty() {
            // One owner protects all destinations before any source exports.
            self.incoming.arm()?;
            if let Some(staging)=&mut self.staging {staging.arm();}
        }
        self.fill_sources();
        // Start all initial TCP handshakes non-blockingly so `begin()` returns
        // immediately once `incoming.arm()` has pinned destination slots and the
        // initial handshake batch has been dispatched onto the native IO reactor.
        // `SequenceFence::poll` drives handshake completion and RDMA submission
        // concurrently with downstream/sibling waves instead of stalling the
        // scheduler worker thread inside `begin()`.
        {
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            self.poll_sources(&mut context);
        }
        Ok(())
    }
    fn poll_sources(&mut self,context:&mut std::task::Context<'_>) {
        let mut index=0;
        while index<self.connecting.len() {
            match self.connecting[index].0.as_mut().poll(context) {
                Poll::Pending=>index+=1,
                Poll::Ready(result)=>{
                    let (fut,h2d_pairs,mut wave_staging)=self.connecting.swap_remove(index);
                    drop(fut);
                    match result {
                        Ok((mut read, permit, guard))=>{
                            let (keep_permit,keep_guard,keep_h2d)=if self.cancelled || self.failure.is_some() {read.cancel();(None,None,None)} else {read.submit();(Some(permit),Some(guard),h2d_pairs)};
                            self.reads.push((read,keep_permit,keep_guard,keep_h2d,wave_staging));
                        },
                        Err(DataFlowError::Quarantined(reason))=>self.fail_batch(ReadOutcome::Unknown(reason)),
                        Err(error)=>{
                            if let Some(stage)=&mut wave_staging {stage.fenced();}
                            drop(wave_staging);
                            self.fail_batch(ReadOutcome::FailedSafe(error.to_string()));
                        }}
                }
            }
        }
    }
    fn poll_h2d(&mut self, context: &mut std::task::Context<'_>, start_index: usize) {
        let mut index = start_index;
        while index < self.h2d_inflight.len() {
            match self.h2d_inflight[index].as_mut().poll(context) {
                Poll::Pending => index += 1,
                Poll::Ready(result) => {
                    let fut = self.h2d_inflight.swap_remove(index);
                    drop(fut);
                    match result {
                        Ok(None) => {}
                        Ok(Some(deferred)) => self.pending_finish_h2d.push(deferred),
                        Err(DataFlowError::Quarantined(reason)) => self.fail_batch(ReadOutcome::Unknown(reason)),
                        Err(error) => self.fail_batch(ReadOutcome::FailedSafe(error.to_string())),
                    }
                }
            }
        }
    }
    fn launch_wave_h2d(&mut self, (pairs, mut wave_staging): WaveH2dItem) {
        if pairs.is_empty() || self.cancelled || self.failure.is_some() {
            if let Some(stage) = &mut wave_staging { stage.fenced(); }
            return;
        }
        let store = self.store.clone();
        self.h2d_inflight.push(Box::pin(async move {
            let mut offset = 0usize;
            while offset < pairs.len() {
                let end = (offset + 128).min(pairs.len());
                let chunk = &pairs[offset..end];
                match store.copy_allocations_sliced(chunk).await {
                    Completion::Complete => {
                        if let Err(err) = store.verify_materialization_copies_sliced(chunk).await {
                            if let Some(stage) = &mut wave_staging { stage.fenced(); }
                            return Err(err);
                        }
                    }
                    Completion::Unavailable(_) => {
                        return Ok(Some((pairs[offset..].to_vec(), wave_staging)));
                    }
                    Completion::FailedSafe(reason) => {
                        if let Some(stage) = &mut wave_staging { stage.fenced(); }
                        return Err(DataFlowError::Transfer(reason));
                    }
                    Completion::Unknown(reason) => {
                        return Err(DataFlowError::Quarantined(reason));
                    }
                }
                offset = end;
            }
            if let Some(stage) = &mut wave_staging { stage.fenced(); }
            Ok(None)
        }));
    }
    fn fail_batch(&mut self,outcome:ReadOutcome) {
        self.stop_connecting.store(true,Ordering::Release);
        if self.failure.is_none() || matches!(outcome,ReadOutcome::Unknown(_)) {self.failure=Some(outcome);}
        for wave in &mut self.waves {
            if let Some(stage)=&mut wave.staging {stage.fenced();}
        }
        self.waves.clear();
        for (_,h2d,_) in &mut self.connecting {h2d.take();}
        for (read,_,guard,h2d,_) in &mut self.reads {read.cancel();guard.take();h2d.take();}
    }
    fn fill_sources(&mut self) {
        if self.cancelled || self.failure.is_some() {return;}
        let active=self.reads.iter().filter(|(read,_,_,_,_)|read.outcome().is_none()).count();
        while active+self.connecting.len()<self.source_limit {
            if self.waves.is_empty() {break;}
            let Ok(permit)=self.connect_permits.clone().try_acquire_owned() else {break};
            let Some(RemoteWave {address,request,allocations,packed_slices,mut staging,selection,h2d_pairs})=self.waves.pop_front() else {break};
            if let Some(stage) = &mut staging { stage.arm(); }
            let wave_bytes: u64 = if let Some(slices) = &packed_slices {
                slices.iter().map(|&(_, b)| b as u64).sum()
            } else {
                allocations.iter().map(|a| a.bytes as u64).sum()
            };
            let remote_tier = request
                .pages
                .first()
                .map(|p| crate::global_param::tier_cost::SourceTier::from_locality_and_storage(false, &p.source.location.storage))
                .unwrap_or(crate::global_param::tier_cost::SourceTier::RemoteHost);
            let inflight_guard = self.store.tier_cost_tracker().begin_transfer(
                remote_tier,
                Some(&request.provider),
                wave_bytes,
            );
            let store=self.store.clone();let timeout=self.timeout;let scope=self.scope.clone();let stopped=self.stop_connecting.clone();
            let keep_h2d = (!h2d_pairs.is_empty()).then_some(h2d_pairs);
            // Move `permit` and `inflight_guard` into the offloaded handshake
            // task so permit/accounting bounds hold until the worker settles
            // even if `Materialization` is dropped before polling to completion.
            let handshake = async move {
                let _permit = permit;
                let _inflight_guard = inflight_guard;
                scope.check()?;
                if stopped.load(Ordering::Acquire) {
                    return Err(DataFlowError::Cancelled);
                }
                let (descriptor,channel)=connect_source(address,&request,timeout,&scope,&stopped).await?;
                let cancel=channel.try_clone()?;
                if stopped.load(Ordering::Acquire) || scope.check().is_err() {
                    let _=omni_native_runtime::io::tcp::write_owned(cancel,b"D".to_vec(),timeout).await;
                    return Err(DataFlowError::Cancelled);
                }
                let prepared=unsafe {match (packed_slices.as_deref(), selection.as_deref()) {
                    (Some(slices), Some(indices))=>store.prepare_remote_read_packed_selected(&allocations[0],slices,descriptor,indices,channel),
                    (Some(slices), None)=>store.prepare_remote_read_packed(&allocations[0],slices,descriptor,channel),
                    (None, Some(indices))=>store.prepare_remote_read_selected(&allocations,descriptor,indices,channel),
                    (None, None)=>store.prepare_remote_read(&allocations,descriptor,channel)}};
                match prepared {
                    Ok(read)=>{
                        if stopped.load(Ordering::Acquire) || scope.check().is_err() {
                            drop(read);
                            return Err(DataFlowError::Cancelled);
                        }
                        Ok((read, _permit, _inflight_guard))
                    },
                    Err(error)=>{
                        // No DMA has been submitted. ACK only this no-IO export;
                        // an error never permits replay of a consumed source.
                        let _=omni_native_runtime::io::tcp::write_owned(cancel,b"D".to_vec(),timeout).await;
                        Err(error)
                    }
                }
            };
            let future: MaterializerFuture<'static, HandshakeOutput> =
                match omni_native_runtime::task::submit_owned(handshake) {
                    Ok(pending) => Box::pin(async move {
                        pending.await.unwrap_or_else(|| Err(DataFlowError::Stopping))
                    }),
                    Err(_) => Box::pin(async { Err(DataFlowError::Stopping) }),
                };
            self.connecting.push((future, keep_h2d, staging));
        }
    }
}

impl SequenceMaterialization for Materialization {
    fn attach_shared_targets(&self,attach:&dyn Fn(&Allocation)) {
        if let MaterializationTargets::Published(incoming)=&self.incoming {
            for (_,_,allocation) in incoming.targets() {attach(allocation);}
            incoming.mark_handles_changed();
        }
    }
    fn detach_initiator(&mut self) {
        if matches!(self.incoming,MaterializationTargets::Published(_)) {self.scope.detach_initiator();}
    }
    fn cancel(&mut self) {
        self.stop_connecting.store(true,Ordering::Release);
        self.cancelled=true;
        for wave in &mut self.waves {
            if let Some(stage)=&mut wave.staging {stage.fenced();}
        }
        self.waves.clear();
        for (_,h2d,_) in &mut self.connecting {h2d.take();}
        for (read,_,guard,h2d,_) in &mut self.reads {read.cancel();guard.take();h2d.take();}
    }
    fn poll(&mut self)->Poll<ReadOutcome> {
        let mut cx = crate::memory::PollContext { waker: std::task::Waker::noop(), sampling: false };
        self.poll_with(&mut cx)
    }
    fn poll_with(&mut self, cx: &mut crate::memory::PollContext<'_>) -> Poll<ReadOutcome> {
        if let Some(outcome)=&self.outcome {return Poll::Ready(outcome.clone());}
        if self.scope.check().is_err() && !self.cancelled {self.cancel();}
        let is_noop_waker = cx.waker.will_wake(std::task::Waker::noop());
        // Never let a diagnostic/noop poll overwrite an already-registered
        // real reactor waker on pending TCP handshakes.
        if !is_noop_waker || !self.registered_real_waker {
            if !is_noop_waker {
                self.registered_real_waker = true;
            }
            let mut context = std::task::Context::from_waker(cx.waker);
            self.poll_sources(&mut context);
            self.poll_h2d(&mut context, 0);
        }
        let mut failure=None;
        let mut ready_h2d: Vec<WaveH2dItem> = Vec::new();
        let has_transforms = !self.transforms.is_empty();
        let read_max_active = self.timeout.max(crate::global_param::limits::PEER_REMOTE_READ_TIMEOUT);
        let read_cancel_grace = self.timeout.clamp(Duration::from_secs(10), Duration::from_secs(30));
        for (read,permit,guard,h2d_pairs,wave_staging) in &mut self.reads {
            if read.outcome().is_none() {let _=read.poll_with_deadline(read_max_active, read_cancel_grace);}
            if let Some(outcome) = read.outcome() {
                permit.take();
                if matches!(outcome, Completion::Complete) {
                    if let Some(g) = guard.as_mut() { g.mark_completed(); }
                    if let Some(pairs) = h2d_pairs.take() {
                        ready_h2d.push((pairs, wave_staging.take()));
                    } else if let Some(mut stage) = wave_staging.take() {
                        stage.fenced();
                        if has_transforms {
                            self.completed_stagings.push(stage);
                        }
                    }
                } else {
                    h2d_pairs.take();
                    if !matches!(outcome, Completion::Unknown(_)) {
                        if let Some(mut stage) = wave_staging.take() {
                            stage.fenced();
                        }
                    } else {
                        wave_staging.take();
                    }
                }
                guard.take();
            }
            match read.outcome() {
                Some(Completion::Unknown(reason))=>failure=Some(ReadOutcome::Unknown(reason.clone())),
                Some(Completion::FailedSafe(reason)) if failure.is_none()=>failure=Some(ReadOutcome::FailedSafe(reason.clone())),
                Some(Completion::Unavailable(_)) if failure.is_none()=>failure=Some(ReadOutcome::FailedSafe("remote execution capacity".into())),
                _=>{}}
        }
        if let Some(failure)=failure {self.fail_batch(failure);}
        let before_h2d = self.h2d_inflight.len();
        if !self.cancelled && self.failure.is_none() {
            for pairs in ready_h2d {
                self.launch_wave_h2d(pairs);
            }
        } else {
            // Each item in `ready_h2d` already finished its RDMA read with
            // `Completion::Complete` and never launched H2D; fence its staging
            // slab before drop so mixed wave completion + sibling failure never
            // falsely quarantines a healthy packed Host staging slab.
            for (_, mut wave_staging) in ready_h2d {
                if let Some(stage) = &mut wave_staging {
                    stage.fenced();
                }
            }
        }
        if self.h2d_inflight.len() > before_h2d {
            let mut context = std::task::Context::from_waker(cx.waker);
            let start = if !is_noop_waker || !self.registered_real_waker { 0 } else { before_h2d };
            self.poll_h2d(&mut context, start);
        }
        let before_connecting=self.connecting.len();
        self.fill_sources();
        if self.connecting.len()>before_connecting {
            // Immediately start newly queued TCP handshakes instead of waiting
            // for the next watcher poll interval.
            if !is_noop_waker || !self.registered_real_waker {
                let mut context = std::task::Context::from_waker(cx.waker);
                self.poll_sources(&mut context);
            }
        }
        let reads_pending = self.reads.iter().any(|(read, _, _, _, _)| read.outcome().is_none());
        let h2d_pending = !self.h2d_inflight.is_empty();
        if !self.connecting.is_empty() || !self.waves.is_empty() || reads_pending || h2d_pending {
            // Hardware RDMA reads expose query-only completion and need
            // periodic sampling; queued waves waiting on connect permits also
            // need periodic re-polling when another batch releases a permit.
            // Pure TCP handshakes wake immediately via `cx.waker`.
            if reads_pending || !self.waves.is_empty() || is_noop_waker {
                cx.sampling = true;
            }
            return Poll::Pending;
        }
        let outcome=if matches!(self.failure,Some(ReadOutcome::Unknown(_))) {self.failure.clone().unwrap()} else {
            self.incoming.fenced();if let Some(staging)=&mut self.staging {staging.fenced();}
            for stage in &mut self.completed_stagings { stage.fenced(); }
            for (_, stage) in &mut self.pending_finish_h2d { if let Some(s) = stage { s.fenced(); } }
            if self.cancelled {ReadOutcome::Cancelled} else {self.failure.clone().unwrap_or(ReadOutcome::Complete)}
        };
        self.outcome=Some(outcome.clone());Poll::Ready(outcome)
    }
    fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async move {
        let trace=crate::util::ttft_diagnostics_enabled();
        let finish_started=Instant::now();
        let staged_pages=self.staged_targets.len();
        self.scope.check()?;
        if !self.waves.is_empty() {return Err(DataFlowError::Busy("remote materialization requires next worker wave".into()));}
        if !matches!(self.outcome,Some(ReadOutcome::Complete)) {return Err(DataFlowError::Busy("remote materialization not complete".into()));}
        if !self.transforms.is_empty() {
            let mut coalesced: BTreeMap<Vec<u8>, (&crate::core::layout::BoundPlan, Vec<crate::memory::PackedLayoutPage>)> = BTreeMap::new();
            for (plan, pages) in &self.transforms {
                let mut key = Vec::new();
                for (shard_id, extent) in plan.source_extents() { key.extend_from_slice(shard_id.as_bytes()); key.push(0); key.extend_from_slice(&extent.to_le_bytes()); }
                key.push(0xff);
                for (shard_id, extent) in plan.target_extents() { key.extend_from_slice(shard_id.as_bytes()); key.push(0); key.extend_from_slice(&extent.to_le_bytes()); }
                key.push(0xfe);
                for run in plan.strided_copies() {
                    key.extend_from_slice(run.source_id.as_bytes()); key.push(0);
                    key.extend_from_slice(run.target_id.as_bytes()); key.push(0);
                    key.extend_from_slice(&run.src_offset.to_le_bytes());
                    key.extend_from_slice(&run.dst_offset.to_le_bytes());
                    key.extend_from_slice(&run.src_stride.to_le_bytes());
                    key.extend_from_slice(&run.dst_stride.to_le_bytes());
                    key.extend_from_slice(&run.row_bytes.to_le_bytes());
                    key.extend_from_slice(&run.num_rows.to_le_bytes());
                }
                let entry = coalesced.entry(key).or_insert_with(|| (plan, Vec::new()));
                for page in pages {
                    entry.1.push(page.clone());
                }
            }
            for (_, (plan, pages)) in coalesced { for wave in pages.chunks(128) {
                self.incoming.arm()?;if let Some(stage)=&mut self.staging {stage.arm();}
                for stage in &mut self.completed_stagings { stage.arm(); }
                if !self.local_leases.is_empty() {self.local_leases_unknown=true;}
                match self.store.transform_packed_materialization(plan,wave) {
                    Completion::Complete=>{},Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
                    result=>{self.incoming.fenced();if let Some(stage)=&mut self.staging {stage.fenced();}
                        for stage in &mut self.completed_stagings { stage.fenced(); }
                        self.local_leases_unknown=false;
                        return Err(match result {Completion::FailedSafe(reason)=>DataFlowError::Transfer(reason),Completion::Unavailable(ticket)=>DataFlowError::DeviceCapacity(ticket),_=>unreachable!()});}
                }
                self.incoming.fenced();if let Some(stage)=&mut self.staging {stage.fenced();}
                for stage in &mut self.completed_stagings { stage.fenced(); }
                self.local_leases_unknown=false;
                self.store.verify_packed_materialization_layout(plan,wave).await?;
            }}
            self.staging.take();
            self.completed_stagings.clear();
            if !self.local_leases.is_empty() {
                for lease in &self.local_leases {lease.validate_read()?;}
                self.local_leases.clear();
            }
            if !self.speculative && !self.local_pages.is_empty() {
                self.local_pages.sort_unstable();
                self.local_pages.dedup();
                self.store.note_handoff_pages_exported(&self.local_pages);
                self.local_pages.clear();
            }
        } else {
            if !self.pending_finish_h2d.is_empty() {
                self.incoming.arm()?;
                if let Some(stage) = &mut self.staging {
                    stage.arm();
                }
                let mut items = std::mem::take(&mut self.pending_finish_h2d);
                let mut unknown = false;
                let mut err: Option<DataFlowError> = None;
                for (pairs, mut wave_stage) in items.drain(..) {
                    if let Some(stage) = &mut wave_stage { stage.arm(); }
                    let mut item_unknown = false;
                    for chunk in pairs.chunks(128) {
                        match self.store.copy_allocations_sliced(chunk).await {
                            Completion::Complete => {
                                if let Err(e) = self.store.verify_materialization_copies_sliced(chunk).await {
                                    err = Some(e);
                                    break;
                                }
                            }
                            Completion::FailedSafe(reason) => {
                                err = Some(DataFlowError::Transfer(reason));
                                break;
                            }
                            Completion::Unavailable(ticket) => {
                                err = Some(DataFlowError::DeviceCapacity(ticket));
                                break;
                            }
                            Completion::Unknown(reason) => {
                                unknown = true;
                                item_unknown = true;
                                err = Some(DataFlowError::Quarantined(reason));
                                break;
                            }
                        }
                    }
                    if !item_unknown {
                        if let Some(stage) = &mut wave_stage { stage.fenced(); }
                    }
                    drop(wave_stage);
                    if err.is_some() { break; }
                }
                if !unknown {
                    self.incoming.fenced();
                    if let Some(stage) = &mut self.staging {
                        stage.fenced();
                    }
                }
                if let Some(error) = err {
                    return Err(error);
                }
            }
            if let Some(stage) = &mut self.staging {
                if !self.pipelined_h2d && !self.staged_targets.is_empty() {
                    self.incoming.arm()?;
                    let result=stage.copy_to_bounded(&self.staged_targets).await;
                    if !matches!(result,Err(DataFlowError::Quarantined(_))) {self.incoming.fenced();}
                    result?;
                }
            }
            self.staging.take();
            self.completed_stagings.clear();
            if !self.speculative && !self.local_pages.is_empty() {
                self.local_pages.sort_unstable();
                self.local_pages.dedup();
                self.store.note_handoff_pages_exported(&self.local_pages);
                self.local_pages.clear();
            }
        }
        let copy_ms=finish_started.elapsed().as_secs_f64()*1000.0;
        if crate::memory::verify_remote_bytes() {
            let verified=self.reads.iter().map(|(read,_,_,_,_)|read.verified_extent())
                .fold((0,0),|(pages,bytes),(count,size)|(pages+count,bytes+size));
            if verified!=(self.remote_pages,self.remote_bytes) {
                return Err(DataFlowError::Invalid("remote integrity coverage differs from materialization".into()));
            }
        }
        let publish_started=Instant::now();
        self.incoming.publish().await?;
        if self.speculative && !self.speculative_remote_provenance.is_empty() {
            self.store.record_preloaded_remote_handoffs(std::mem::take(
                &mut self.speculative_remote_provenance,
            ));
        }
        if trace {eprintln!("[ttft.v2.materialize.finish] request={} remote_pages={} remote_bytes={} full_slot_bytes={} staged_pages={} copy_ms={:.3} publish_ms={:.3} total_ms={:.3}",
            self.scope.request(),self.remote_pages,self.remote_bytes,self.full_slot_bytes,staged_pages,copy_ms,publish_started.elapsed().as_secs_f64()*1000.0,
            finish_started.elapsed().as_secs_f64()*1000.0);}
        // Only a fenced native read followed by successful target publication
        // is physical remote-copy evidence. Local shortcuts and failed reads
        // must never satisfy the distributed CI transfer gate.
        self.emit_success_receipt();
        // Release source PD handoff protection only AFTER the full multi-wave
        // materialization has verified and published on the receiver, dispatched
        // off the TTFT critical path onto the native IO lane.
        if let Some(peer_control) = self.peer_control.clone() {
            let acks = std::mem::take(&mut self.deferred_handoff_acks);
            if !acks.is_empty() {
                if let Ok(permit) = handoff_ack_semaphore().clone().try_acquire_owned() {
                    let _ = omni_native_runtime::io::submit(async move {
                        let _permit = permit;
                        for (provider, epoch, parameter, revision, schema, components, page_ids) in acks {
                            let max_pages = (262_144 / components.len().max(1)).clamp(1, 4096);
                            for page_chunk in page_ids.chunks(max_pages) {
                                let _ = peer_control
                                    .ack_handoff_exported(
                                        &provider,
                                        epoch,
                                        parameter.clone(),
                                        revision.clone(),
                                        schema.clone(),
                                        components.clone(),
                                        page_chunk.to_vec(),
                                    )
                                    .await;
                            }
                        }
                    });
                }
            }
        }
        Ok(())
    })}
    fn advance(&mut self)->MaterializerFuture<'_,bool> {Box::pin(async move {
        // The whole batch has drained. No partial source/page is resumed after
        // failure; only successful publication completes this materialization.
        self.finish().await?;Ok(true)
    })}
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::task::block_on;
type MaterializerFuture<'a,T> = std::pin::Pin<Box<dyn std::future::Future<Output=Result<T>>+Send+'a>>;
    use crate::{global_param::local_transport::LocalTransport,Transport,memory::FileDurability};
    struct InterruptedLocalCopy {local:Arc<LocalTransport>,calls:std::sync::atomic::AtomicUsize,mode:u8}
    impl Transport for InterruptedLocalCopy {
        fn allocate_replicas(&self,l:&Location,n:usize,count:usize)->Result<Vec<Allocation>> {self.local.allocate_replicas(l,n,count)}
        fn free_replicas(&self,a:&[Allocation])->Result<()> {self.local.free_replicas(a)}
        fn capacity_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.local.capacity_events()}
        fn allocate_replica(&self,l:&Location,n:usize)->Result<Allocation> {self.local.allocate_replica(l,n)}
        fn allocate_group(&self,r:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.local.allocate_group(r)}
        fn allocate_buffers(&self,l:&Location,r:&[(usize,usize)])->Result<Vec<Allocation>> {self.local.allocate_buffers(l,r)}
        fn free_group(&self,a:&[Allocation])->Result<()> {self.local.free_group(a)}
        fn free_replica(&self,a:&Allocation)->Result<()> {self.local.free_replica(a)}
        fn pool_usage(&self,l:&Location)->Result<crate::memory::PoolUsage> {self.local.pool_usage(l)}
        fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
        fn retain_allocations(&self,a:&[Allocation],i:&[usize])->Result<crate::memory::AllocationRetention> {self.local.retain_allocations(a,i)}
        fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
            let wave=self.calls.fetch_add(1,std::sync::atomic::Ordering::SeqCst);
            Box::pin(async move {
                if wave==0 {return self.local.clone().copy_replicas_async(copies).await;}
                match self.mode {
                    0=>Completion::Unknown("second wave lacks fence".into()),
                    1=>std::future::pending().await,
                    2=>panic!("second wave unwound"),
                    _=>Completion::FailedSafe("second wave fenced failure".into())}
            })
        }
    }
    #[test]
    fn local_copy_second_wave_preserves_sources_for_cache_private_and_staging() {
        use std::{future::Future,task::{Context,Waker},sync::atomic::{AtomicUsize,Ordering}};
        use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan};
        for kind in 0..3 {for mode in 0..4 {
            let page_count:usize=if kind==2 {129} else {1025};
            let backend=Arc::new(InterruptedLocalCopy {local:Arc::new(LocalTransport::default()),calls:AtomicUsize::new(0),mode});
            let key=|pool:&str|ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let source=key("source");let target=key("target");
            for key in [&source,&target] {backend.local.register_location(key.location.clone(),page_count,64).unwrap();}
            let store=Arc::new(ReplicaStore::new(backend.clone()));
            let mut pages=Vec::new();let mut contents=Vec::new();
            for id in 0..page_count as u64 {
                let page=PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id};
                let lease=block_on(store.initialize(&page,&source,&[7;64])).unwrap();
                contents.push(lease.allocation().content().clone());
                pages.push(SequencePageTarget {page,sources:vec![PublishedReplica::from_allocation(&source,lease.allocation()).unwrap()],target:target.clone(),valid_bytes:None});
            }
            let refs=Arc::new(GlobalRequestRefs::new(1,page_count*2,store.clone()).unwrap());
            let owner=crate::lifecycle::OwnerToken {epoch:1,id:1};let closed=Arc::new(AtomicBool::new(false));
            refs.bind_owner(owner,closed.clone()).unwrap();let scope=Arc::new(RequestScope::new(owner,1,closed));
            let group=(kind==1).then(||refs.prepare_allocation_group(&scope,1,AllocationPlan {target:target.clone(),page_bytes:64,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:page_count, cow_copy_bytes: Vec::new()}.into()).unwrap());
            let granted=group.as_ref().map(|group|group.prepare_landing_targets(&scope,&pages.iter().enumerate()
                .map(|(i,page)|(page.page.clone(),0,i)).collect::<Vec<_>>()).unwrap());
            let materializer=RemoteMaterializer::local(store.clone(),page_count*64).unwrap();
            let mut operation:MaterializerFuture<'_,()>=if kind==2 {
                let mut staging=store.reserve_staging(&target.location,&vec![64;page_count]).unwrap();
                let sources=pages.iter().map(|page|Arc::new(store.acquire(&page.page,&source).unwrap())).collect::<Vec<_>>();
                let copies=sources.iter().zip(staging.allocations()).map(|(s,t)|(s.allocation().clone(),t.clone())).collect();
                Box::pin(async move {staging.copy_from(sources,copies).await})
            } else {Box::pin(async {materializer.begin_with_targets(scope.clone(),pages,granted,None,false).await.map(|_|())})};
            let deadline=Instant::now()+Duration::from_secs(5);
            loop {
                let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||operation.as_mut().poll(&mut Context::from_waker(Waker::noop()))));
                match result {
                    Ok(Poll::Pending) if mode==1 && backend.calls.load(Ordering::SeqCst)==2=>break,
                    Ok(Poll::Pending)=>{assert!(Instant::now()<deadline);std::thread::yield_now();},
                    Ok(Poll::Ready(Err(error)))=>{assert!(mode==0 || mode==3,"unexpected failure: {error}");break;},
                    Err(_)=>{assert_eq!(mode,2);break;},
                    _=>panic!("second wave cannot complete successfully")}
            }
            drop(operation);assert_eq!(backend.calls.load(Ordering::SeqCst),2);
            scope.cancel();refs.release_request(owner,1).unwrap();drop(group);
            let unknown=mode!=3;
            assert!(contents.iter().all(|content|content.count()==u32::from(unknown)),"kind={kind} mode={mode}: first wave must not fence the second");
            assert_eq!(backend.local.pool_usage(&target.location).unwrap().available,if unknown {0}else{page_count},"kind={kind} mode={mode}");
        }}
    }

    fn granted_fixture()->(Arc<LocalTransport>,Arc<ReplicaStore>,Arc<crate::global_param::request_refs::GlobalRequestRefs>,
        Arc<RequestScope>,crate::global_param::request_refs::AllocationBorrow<crate::global_param::request_refs::PreparedAllocationGroup>,SequencePageTarget) {
        granted_fixture_with_pages(1)
    }
    fn granted_fixture_with_pages(pages:usize)->(Arc<LocalTransport>,Arc<ReplicaStore>,Arc<crate::global_param::request_refs::GlobalRequestRefs>,
        Arc<RequestScope>,crate::global_param::request_refs::AllocationBorrow<crate::global_param::request_refs::PreparedAllocationGroup>,SequencePageTarget) {
        use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan};
        let backend=Arc::new(LocalTransport::default());
        let source=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut target=source.clone();target.location.pool="target".into();
        for key in [&source,&target] {backend.register_location(key.location.clone(),pages,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:1};
        let source_lease=block_on(store.initialize(&page,&source,&[77;8])).unwrap();
        let descriptor=PublishedReplica::from_allocation(&source,source_lease.allocation()).unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
        let owner=crate::lifecycle::OwnerToken {epoch:1,id:1};
        let closed=Arc::new(std::sync::atomic::AtomicBool::new(false));
        refs.bind_owner(owner,closed.clone()).unwrap();
        let scope=Arc::new(RequestScope::new(owner,1,closed));
        let group=refs.prepare_allocation_group(&scope,1,AllocationPlan {target:target.clone(),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![],scratch_pages:pages, cow_copy_bytes: Vec::new()}.into()).unwrap();
        (backend,store,refs,scope,group,SequencePageTarget {page,sources:vec![descriptor],target,valid_bytes:None})
    }
    #[test]
    fn granted_local_copy_revalidates_source_before_finishing() {
        let (backend,store,refs,scope,group,page)=granted_fixture();
        let source=source_key(&page.sources[0]).unwrap();
        let lease=store.acquire(&page.page,&source).unwrap();let content=lease.allocation().content().clone();drop(lease);
        let target=page.target.clone();
        let granted=group.prepare_landing_targets(&scope,&[(page.page.clone(),0,0)]).unwrap();
        let materializer=RemoteMaterializer::local(store.clone(),64).unwrap();
        let mut io=block_on(materializer.begin_with_targets(scope.clone(),vec![page],Some(granted),None,false)).unwrap();
        assert!(matches!(io.poll(),Poll::Ready(ReadOutcome::Complete)));
        content.set_phase(crate::global_param::replicas::ReplicaPhase::Quarantined);
        assert!(block_on(io.finish()).is_err(),"a fenced copy cannot publish invalid source content");
        drop(io);scope.cancel();refs.release_request(scope.owner(),scope.request()).unwrap();drop(group);
        assert_eq!(content.count(),0);assert_eq!(backend.pool_usage(&target.location).unwrap().available,1);
    }

    #[test]
    fn frozen_source_operation_identity_is_scoped_to_provider_incarnation() {
        let (backend,store,_refs,scope,group,page)=granted_fixture_with_pages(2);
        let mut second=page.page.clone();second.page_id+=1;
        let selected=[(page.page.clone(),0,0),(second,0,1)];
        let physical=group.prepare_landing_targets(&scope,&selected).unwrap().physical_targets().map(|(key,allocation)|(key.clone(),allocation.clone())).collect::<Vec<_>>();
        let bindings=|| (0..2).map(|index|crate::global_param::transfers::FrozenLandingTarget {
            slot:crate::global_param::transfers::LandingSlot {participant:crate::global_param::request_refs::RankComponent {rank:0,component:0},branch:0,index,readonly:false},
            sources:vec![crate::global_param::transfers::FrozenSourceIndex {source:index,range:0}],
            layout:serde_json::from_value(serde_json::json!({"version":2,"sub_axes":[["k"]],"slice_axes":[["v"]],
                "tensor":{"page_size":8,"mid_shape":[],"post_shape":[],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},"codec":{"kind":"l1_block"}})).unwrap()}).collect();
        let owner=crate::lifecycle::OwnerToken {epoch:1,id:7};
        let make=|endpoint:&str,index:usize| {
            let mut allocation=physical[index].1.clone();allocation.location.endpoint=endpoint.into();
            let mut replica=physical[index].0.clone();replica.location=allocation.location.clone();
            FrozenRemoteSelector {owner,request:9,operation:11,components:None,ranges:vec![FrozenRangeDescriptor {
                participant:crate::global_param::request_refs::RankComponent {rank:0,component:0},branch:0,index,
                canonical_position:Some(index),immutable_identity:None,replica,
                allocation:crate::global_param::transfers::TensorAllocationDescriptor {
                    location:allocation.location,slot:allocation.slot,generation:allocation.generation,bytes:allocation.bytes}}]}
        };
        let mut staging=page.target.location.clone();staging.pool="source-identity-staging".into();
        backend.register_location(staging.clone(),2,64).unwrap();
        let materializer=Arc::new(RemoteMaterializer {store,namespace:"test".into(),token:"unused".into(),
            peers:PeerAllowlist::from_static(&["127.0.0.1".parse().unwrap(),"::1".parse().unwrap()]),timeout:Duration::from_secs(1),max_bytes:256,source_limit:2,connect_permits:Arc::new(tokio::sync::Semaphore::new(2)),staging:Some(staging.clone()),peer_control:None});
        let targets=group.prepare_landing_targets(&scope,&selected).unwrap();
        let prepared=materializer.clone().prepare_frozen(scope.clone(),vec![make("127.0.0.1:31001",0),make("127.0.0.1:31002",1)],bindings(),targets)
            .expect("different providers may use identical local operation numbers");
        assert_eq!(prepared.bytes(),144);
        assert_eq!(backend.pool_usage(&staging).unwrap().available,2,"preparation must not reserve IO staging");
        drop(prepared); // No listener exists: preparation must not connect.
        for (first,second) in [("127.0.0.1:31001","127.0.0.1:31001"),("[::1]:31001","[0:0:0:0:0:0:0:1]:31001")] {
            let targets=group.prepare_landing_targets(&scope,&selected).unwrap();
            assert!(materializer.clone().prepare_frozen(scope.clone(),vec![make(first,0),make(second,1)],bindings(),targets).is_err(),
                "the same provider operation must still be consumed only once, including address aliases");
        }
    }
    #[test]
    fn source_handshake_retries_only_explicit_busy_and_preserves_exact_request() {
        use std::io::{BufRead,BufReader,Write};
        for fail in [false,true] {
            let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address=listener.local_addr().unwrap();
            let server=std::thread::spawn(move || {
                let mut original=None;
                for attempt in 0..3 {
                    let (mut stream,_)=listener.accept().unwrap();
                    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                    let mut line=String::new();BufReader::new(&stream).read_line(&mut line).unwrap();
                    if let Some(first)=&original {assert_eq!(&line,first);}else {original=Some(line);}
                    let reply=if attempt<2 {Reply::Busy {message:"source not admitted".into()}}
                        else if fail {Reply::Error {message:"source invalid".into()}}
                        else {Reply::Ok {provider:address.to_string(),epoch:1,request_digest:None,pages:vec![],typed:None,frozen:None,
                            data:crate::memory::RemoteDescriptor {endpoint:"data".into(),spans:vec![],device:false,digests:None}}};
                    let mut bytes=serde_json::to_vec(&reply).unwrap();bytes.push(b'\n');stream.write_all(&bytes).unwrap();
                }
            });
            let request=RemoteRequest {namespace:"test".into(),token:"secret".into(),provider:address.to_string(),epoch:1,
                pages:vec![],typed:None,frozen:None,allow_device:false,speculative:false,transfer_protocol:None,allowed_source_media:None};
            let scope=RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false)));
            let result=block_on(connect_source(address,&request,Duration::from_secs(1),&scope,&AtomicBool::new(false)));
            if fail {assert!(matches!(result,Err(DataFlowError::Transfer(ref reason)) if reason=="source invalid"));}
            else {assert_eq!(result.unwrap().0.endpoint,"data");}
            server.join().unwrap();
        }
    }
    #[test]
    fn source_busy_retry_stops_on_scope_cancel_and_peer_failure() {
        use std::io::{BufRead,BufReader,Write};
        for cancel_scope in [false,true] {
            let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address=listener.local_addr().unwrap();
            let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
            let stopped=Arc::new(AtomicBool::new(false));let peer_scope=scope.clone();let peer_stop=stopped.clone();
            let server=std::thread::spawn(move || {
                let (mut stream,_)=listener.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut line=String::new();BufReader::new(&stream).read_line(&mut line).unwrap();
                if cancel_scope {peer_scope.cancel();}else {peer_stop.store(true,Ordering::Release);}
                let mut bytes=serde_json::to_vec(&Reply::Busy {message:"not admitted".into()}).unwrap();bytes.push(b'\n');
                stream.write_all(&bytes).unwrap();
            });
            let request=RemoteRequest {namespace:"test".into(),token:"secret".into(),provider:address.to_string(),epoch:1,
                pages:vec![],typed:None,frozen:None,allow_device:false,speculative:false,transfer_protocol:None,allowed_source_media:None};
            assert!(matches!(block_on(connect_source(address,&request,Duration::from_secs(1),&scope,&stopped)),Err(DataFlowError::Cancelled)));
            server.join().unwrap();
        }
    }
    #[test]
    fn granted_landing_writes_original_full_pool_without_publishing_mutable_target() {
        for cancel in [false,true] {
            let (backend,store,refs,scope,group,page)=granted_fixture();
            let targets=group.prepare_landing_targets(&scope,&[(page.page.clone(),0,0)]).unwrap();
            let (identity,key,allocation)=targets.targets().unwrap().next().unwrap();
            let (original_key,original_allocation)=targets.physical_targets().next().unwrap();
            assert!(std::ptr::eq(key,original_key));
            assert!(std::ptr::eq(allocation,original_allocation));
            assert!(std::ptr::eq(identity,targets.targets().unwrap().next().unwrap().0));
            let actual=allocation.clone();
            let materializer=RemoteMaterializer::local(store.clone(),64).unwrap();
            assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,0);
            let mut io=block_on(materializer.begin_into(scope.clone(),vec![page.clone()],targets)).unwrap();
            assert_eq!(backend.read_replica(&actual).unwrap(),vec![77;8]);
            if cancel {
                scope.cancel();assert!(matches!(io.poll(),Poll::Ready(ReadOutcome::Cancelled)));
                assert!(block_on(io.finish()).is_err());
            } else {
                assert!(matches!(io.poll(),Poll::Ready(ReadOutcome::Complete)));
                block_on(io.finish()).unwrap();
            }
            assert!(store.acquire(&page.page,&page.target).is_err(),"landing is not canonical publication");
            scope.cancel();refs.release_request(scope.owner(),scope.request()).unwrap();
            drop(group);
            assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,0,"IO retains original grant");
            drop(io);
            assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,1);
        }
    }
    #[test]
    fn granted_reshard_gathers_sources_into_original_writer_and_drains_on_cancel() {
        use crate::core::layout::*;
        for cancel in [false,true] {
            let (backend,store,refs,scope,group,mut page)=granted_fixture();
            let spec=|heads:Vec<&str>|LayoutSpec {version:2,sub_axes:vec![vec!["k".into()]],
                slice_axes:vec![heads.into_iter().map(str::to_owned).collect()],
                tensor:TensorSchema {page_size:4,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,
                    dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
            store.register_component_layout("rows".into(),"kv".into(),spec(vec!["h0","h1"])).unwrap();
            page.page.page_id=2;
            let mut full=page.target.clone();full.location.pool="seed".into();
            backend.register_location(full.location.clone(),1,8).unwrap();
            drop(block_on(store.initialize(&page.page,&full,&[10,11,20,21,30,31,40,41])).unwrap());
            page.sources.clear();
            for (name,head) in [("left","h0"),("right","h1")] {
                let mut key=page.target.clone();key.layout=name.into();key.location.pool=name.into();
                backend.register_location(key.location.clone(),1,4).unwrap();
                store.register_component_layout(name.into(),"kv".into(),spec(vec![head])).unwrap();
                let leases=block_on(store.reshard(&crate::global_param::replicas::ReshardRequest {
                    sources:vec![(page.page.clone(),full.clone())],targets:vec![(page.page.clone(),key.clone())]})).unwrap();
                let lease=&leases[0];
                page.sources.push(PublishedReplica::from_allocation(&key,lease.allocation()).unwrap());
            }
            let mut staging=page.target.location.clone();staging.pool="staging".into();
            backend.register_location(staging.clone(),2,64).unwrap();
            let targets=group.prepare_landing_targets(&scope,&[(page.page.clone(),0,0)]).unwrap();
            let (identity,key,allocation)=targets.targets().unwrap().next().unwrap();
            let (original_key,original_allocation)=targets.physical_targets().next().unwrap();
            assert!(std::ptr::eq(key,original_key));
            assert!(std::ptr::eq(allocation,original_allocation));
            assert!(std::ptr::eq(identity,targets.targets().unwrap().next().unwrap().0));
            let actual=allocation.clone();
            let before=backend.read_replica(&actual).unwrap();
            let materializer=RemoteMaterializer::local(store.clone(),256).unwrap().with_staging(staging.clone()).unwrap();
            assert_eq!(materializer.estimate(&[page.clone()]).unwrap(),8);
            assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,0);
            let mut io=block_on(materializer.begin_into(scope.clone(),vec![page.clone()],targets)).unwrap();
            assert_eq!(backend.read_replica(&actual).unwrap(),before,"source gather alone must not write target");
            if cancel {
                scope.cancel();assert!(matches!(io.poll(),Poll::Ready(ReadOutcome::Cancelled)));
                assert!(block_on(io.finish()).is_err());
                assert_eq!(backend.read_replica(&actual).unwrap(),before);
            } else {
                assert!(matches!(io.poll(),Poll::Ready(ReadOutcome::Complete)));
                block_on(io.finish()).unwrap();
                assert_eq!(backend.read_replica(&actual).unwrap(),vec![10,11,20,21,30,31,40,41]);
            }
            assert!(store.acquire(&page.page,&page.target).is_err(),"mutable writer is never published Ready");
            scope.cancel();refs.release_request(scope.owner(),scope.request()).unwrap();drop(group);
            assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,0,"original writer remains retained");
            drop(io);
            assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,1);
            assert_eq!(backend.pool_usage(&staging).unwrap().available,2);
        }
    }
    #[test]
    fn granted_landing_rejects_wrong_scope_extent_and_duplicate_private_slots() {
        let (backend,store,refs,scope,group,page)=granted_fixture();
        let selected=vec![(page.page.clone(),0,0)];
        assert!(group.prepare_landing_targets(&scope,&[selected[0].clone(),selected[0].clone()]).is_err());
        assert!(group.prepare_landing_targets(&scope,&[(page.page.clone(),0,1)]).is_err());
        let targets=group.prepare_landing_targets(&scope,&selected).unwrap();
        assert!(targets.validate(&scope,&[(page.page.clone(),page.target.clone(),7)]).is_err());
        let foreign=Arc::new(RequestScope::new(scope.owner(),scope.request(),Arc::new(std::sync::atomic::AtomicBool::new(false))));
        assert!(targets.validate(&foreign,&[(page.page.clone(),page.target.clone(),8)]).is_err());
        let materializer=RemoteMaterializer::local(store,64).unwrap();
        assert!(block_on(materializer.begin_into(foreign,vec![page.clone()],targets)).is_err());
        scope.cancel();refs.release_request(scope.owner(),scope.request()).unwrap();drop(group);
        assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,1);
    }
    #[test]
    fn granted_landing_unconfirmed_io_quarantines_actual_destination() {
        let (backend,_store,refs,scope,group,page)=granted_fixture();
        let mut targets=group.prepare_landing_targets(&scope,&[(page.page.clone(),0,0)]).unwrap();
        targets.arm().unwrap();
        scope.cancel();refs.release_request(scope.owner(),scope.request()).unwrap();drop(group);drop(targets);
        assert_eq!(backend.pool_usage(&page.target.location).unwrap().available,0,"cancel/drop is not a physical fence");
    }
    #[test]
    fn physical_remote_receipts_require_positive_extent() {
        assert!(successful_remote_receipt(0,4096,false).is_none());
        assert!(successful_remote_receipt(1,0,false).is_none());
        let receipt=successful_remote_receipt(2,4096,true).unwrap();
        assert_eq!(receipt["operation"],"remote_copy_to");
        assert_eq!(receipt["status"],"success");
        assert_eq!(receipt["placement"],"receiver_permute");
        assert_eq!(receipt["pages"],2);
        assert_eq!(receipt["bytes"],4096);
    }
    #[test]
    fn canonical_consumers_join_one_copy_and_cancel_independently() {
        let backend=Arc::new(LocalTransport::default());
        let source=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut target=source.clone();target.location.pool="target".into();
        for key in [&source,&target] {backend.register_location(key.location.clone(),1,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:1};
        let held=block_on(store.initialize(&page,&source,&[77;8])).unwrap();
        let pages=vec![SequencePageTarget {page:page.clone(),sources:vec![PublishedReplica::from_allocation(&source,held.allocation()).unwrap()],target:target.clone(),valid_bytes:None}];
        let materializer=RemoteMaterializer {store:store.clone(),namespace:"test".into(),token:"unused".into(),peers:PeerAllowlist::empty(),timeout:Duration::from_secs(1),max_bytes:64,source_limit:1,connect_permits:Arc::new(tokio::sync::Semaphore::new(1)),staging:None,peer_control:None};
        let scope=|request|Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},request,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let mut first=block_on(materializer.begin(scope(1),pages.clone())).unwrap();
        let cancelled=scope(2);
        let mut leaving=block_on(materializer.begin(cancelled.clone(),pages.clone())).unwrap();
        let mut follower=block_on(materializer.begin(scope(3),pages.clone())).unwrap();
        cancelled.cancel();
        assert!(matches!(leaving.poll(),Poll::Ready(ReadOutcome::Cancelled)));
        assert!(matches!(block_on(leaving.finish()),Err(DataFlowError::Cancelled)));
        assert_eq!(backend.pool_usage(&target.location).unwrap().available,0);
        assert!(matches!(follower.poll(),Poll::Ready(ReadOutcome::Complete)));block_on(follower.finish()).unwrap();
        assert!(matches!(first.poll(),Poll::Ready(ReadOutcome::Complete)));block_on(first.finish()).unwrap();
        // An already finished shared owner is also reused without replaying IO.
        let mut late=block_on(materializer.begin(scope(4),pages.clone())).unwrap();
        assert!(matches!(late.poll(),Poll::Ready(ReadOutcome::Complete)));block_on(late.finish()).unwrap();
        assert!(matches!(block_on(materializer.begin(cancelled,pages)),Err(DataFlowError::Cancelled)));
        assert_eq!(store.acquire(&page,&target).unwrap().read().unwrap(),vec![77;8]);
        assert_eq!(backend.pool_usage(&target.location).unwrap().available,0,"one actual canonical allocation only");
    }
    #[test]
    fn overlapping_cache_batches_share_only_matching_targets() {block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let source=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut target=source.clone();target.location.pool="target".into();
        let mut other=source.clone();other.location.pool="other".into();
        for key in [&source,&target,&other] {backend.register_location(key.location.clone(),3,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));let mut pages=Vec::new();
        for id in 0..3 {
            let page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
            let lease=store.initialize(&page,&source,&[id as u8;8]).await.unwrap();
            pages.push(SequencePageTarget {page,sources:vec![PublishedReplica::from_allocation(&source,lease.allocation()).unwrap()],target:target.clone(),valid_bytes:None});
        }
        let scope=|id|Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id},1,Arc::new(AtomicBool::new(false))));
        let materializer=RemoteMaterializer::local(store.clone(),128).unwrap();
        let first_scope=scope(1);
        let mut first=materializer.begin(first_scope.clone(),pages[..2].to_vec()).await.unwrap();
        assert_eq!(backend.pool_usage(&target.location).unwrap().available,1);
        let mut second=materializer.begin(scope(2),pages[1..].to_vec()).await.unwrap();
        assert_eq!(backend.pool_usage(&target.location).unwrap().available,0);
        // Validation failure must release only this attempted participation.
        let mut malformed=pages[1].clone();malformed.sources[0].bytes="7".into();
        assert!(matches!(materializer.begin(scope(3),vec![malformed]).await,Err(DataFlowError::Invalid(_))));
        assert!(matches!(materializer.begin(scope(4),vec![pages[1].clone(),pages[1].clone()]).await,Err(DataFlowError::Invalid(_))));
        // Equal content in another physical target must allocate separately.
        let mut different=pages[1].clone();different.target=other.clone();
        let mut third=materializer.begin(scope(5),vec![different]).await.unwrap();
        assert_eq!(backend.pool_usage(&other.location).unwrap().available,2);
        first_scope.cancel();assert!(matches!(first.poll(),Poll::Ready(ReadOutcome::Cancelled)));
        assert!(matches!(second.poll(),Poll::Ready(ReadOutcome::Complete)));second.finish().await.unwrap();
        assert!(matches!(third.poll(),Poll::Ready(ReadOutcome::Complete)));third.finish().await.unwrap();
        for (id,page) in pages.iter().enumerate() {assert_eq!(store.acquire(&page.page,&target).unwrap().read().unwrap(),vec![id as u8;8]);}
        drop(first);assert!(store.evict(&pages[0].page,&target).await.is_err(),"joined batch retains every original IO target");
        drop(second);
        for page in &pages {store.evict(&page.page,&target).await.unwrap();}
        assert_eq!(backend.pool_usage(&target.location).unwrap().available,3);
        assert_eq!(store.acquire(&pages[1].page,&other).unwrap().read().unwrap(),vec![1;8]);
        drop(third);store.evict(&pages[1].page,&other).await.unwrap();
    });}
    #[test]
    fn source_set_materializer_gathers_tp2_into_real_permuted_ready_bytes() {
        use crate::core::layout::*;
        use crate::global_param::replicas::ReshardRequest;
        let backend=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(backend.clone()));
        let spec=|heads:Vec<&str>|LayoutSpec {version:2,sub_axes:vec![vec!["k".into()]],slice_axes:vec![heads.into_iter().map(str::to_owned).collect()],tensor:TensorSchema {page_size:2,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
        let register=|name:&str,spec:LayoutSpec| {let key=ReplicaKey {layout:name.into(),location:Location {endpoint:"local".into(),epoch:1,pool:name.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            backend.register_location(key.location.clone(),4,spec.slice_axes[0].len()*2).unwrap();store.register_component_layout(name.into(),"kv".into(),spec).unwrap();key};
        let full=register("full",spec(vec!["h0","h1"]));let left=register("left",spec(vec!["h0"]));let right=register("right",spec(vec!["h1"]));let output=register("output",spec(vec!["h1","h0"]));
        let mut staging=full.location.clone();staging.pool="common-tmp".into();backend.register_location(staging.clone(),8,64).unwrap();
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:1};
        drop(block_on(store.initialize(&page,&full,&[10,11,20,21])).unwrap());
        drop(block_on(store.reshard(&ReshardRequest {sources:vec![(page.clone(),full)],targets:vec![(page.clone(),left.clone()),(page.clone(),right.clone())]})).unwrap());
        let sources=[left,right].into_iter().map(|key|PublishedReplica::from_allocation(&key,store.acquire(&page,&key).unwrap().allocation()).unwrap()).collect();
        let target=SequencePageTarget {page:page.clone(),sources,target:output.clone(),valid_bytes:None};
        let materializer=RemoteMaterializer {store:store.clone(),namespace:"test".into(),token:"unused".into(),peers:PeerAllowlist::empty(),timeout:Duration::from_secs(1),max_bytes:1024,source_limit:1,connect_permits:Arc::new(tokio::sync::Semaphore::new(1)),staging:Some(staging.clone()),peer_control:None};
        assert_eq!(materializer.estimate(&[target.clone()]).unwrap(),4);
        let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let mut io=block_on(materializer.begin(scope,vec![target])).unwrap();assert!(matches!(io.poll(),Poll::Ready(ReadOutcome::Complete)));
        assert!(store.acquire(&page,&output).is_err(),"TE completion alone must not publish untransformed target");
        block_on(io.finish()).unwrap();assert_eq!(store.acquire(&page,&output).unwrap().read().unwrap(),vec![11,10,21,20]);
        assert_eq!(backend.pool_usage(&staging).unwrap().available,8);
    }
    #[test]
    fn same_mm_shortcut_crosses_file_tier_in_bounded_waves_without_remote_endpoint() {
        let backend=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();
        let host=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut file=host.clone();file.location.pool="file".into();file.location.storage=StorageMedium::File {volume:"ssd".into()};
        backend.register_location(host.location.clone(),129,8).unwrap();
        backend.register_temporary_file_location(file.location.clone(),dir.path(),129,8,FileDurability::SyncData).unwrap();
        let store=Arc::new(ReplicaStore::new(backend.clone()));let mut pages=Vec::new();
        for id in 0..129 {let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
            let source=block_on(store.initialize(&page,&host,&[id as u8;8])).unwrap();
            pages.push(SequencePageTarget {page,sources:vec![PublishedReplica::from_allocation(&host,source.allocation()).unwrap()],target:file.clone(),valid_bytes:None});}
        let materializer=RemoteMaterializer {store:store.clone(),namespace:"test".into(),token:"unused".into(),peers:PeerAllowlist::empty(),timeout:Duration::from_secs(1),max_bytes:4096,source_limit:1,connect_permits:Arc::new(tokio::sync::Semaphore::new(1)),staging:None,peer_control:None};
        let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let mut io=block_on(materializer.begin(scope,pages.clone())).unwrap();
        assert!(matches!(io.poll(),Poll::Ready(ReadOutcome::Complete)));block_on(io.finish()).unwrap();
        for page in &pages {assert_eq!(store.acquire(&page.page,&file).unwrap().read().unwrap(),vec![page.page.page_id as u8;8]);}
        drop(io);assert_eq!(backend.pool_usage(&host.location).unwrap().available,0);
    }
    #[test]
    fn adopted_staged_materialization_retains_target_leases_until_drop() {
        let backend = Arc::new(LocalTransport::default());
        let source = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "source".into(),
                storage: StorageMedium::Host { numa: None, pinned: false }}};
        let mut target = source.clone();
        target.location.pool = "target".into();
        for key in [&source, &target] {
            backend.register_location(key.location.clone(), 4, 8).unwrap();
        }
        let store = Arc::new(ReplicaStore::new(backend));
        let p0 = PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 1 };
        let p1 = PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "l1".into(), page_id: 1 };
        let l0 = block_on(store.initialize(&p0, &source, &[1u8; 8])).unwrap();
        let l1 = block_on(store.initialize(&p1, &source, &[2u8; 8])).unwrap();
        let d0 = PublishedReplica::from_allocation(&source, l0.allocation()).unwrap();
        let d1 = PublishedReplica::from_allocation(&source, l1.allocation()).unwrap();
        // Pre-allocate whole-slot staged reservation and pre-write p0.
        let incoming = store.prepare_incoming(&[(p0.clone(), target.clone(), 8), (p1.clone(), target.clone(), 8)]).unwrap();
        let res = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
        {
            let mut g = res.lock();
            g.arm().unwrap();
            let dst0 = g.target_allocation(&p0, &target).unwrap().clone();
            assert!(matches!(block_on(store.copy_allocations(&[(l0.allocation().clone(), dst0)])), Completion::Complete));
            g.fenced();
            g.mark_written([(p0.clone(), target.clone())]);
        }
        let _id = store.register_staged_reservation(res);

        let scope = Arc::new(RequestScope::new(
            crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
            1,
            Arc::new(AtomicBool::new(false)),
        ));
        let materializer = RemoteMaterializer::local(store.clone(), 1024).unwrap();
        let mut io = block_on(materializer.begin_with_targets(
            scope,
            vec![
                SequencePageTarget { page: p0.clone(), sources: vec![d0], target: target.clone(), valid_bytes: None },
                SequencePageTarget { page: p1.clone(), sources: vec![d1], target: target.clone(), valid_bytes: None },
            ],
            None,
            None,
            false,
        ))
        .unwrap();
        assert!(matches!(io.poll(), Poll::Ready(ReadOutcome::Complete)));
        block_on(io.finish()).unwrap();
        // Newly published pages MUST remain reader-pinned while `io` is alive
        // so concurrent reclaim cannot evict them before PrefixWork installs refs!
        assert!(block_on(store.evict(&p0, &target)).is_err(), "adopted target p0 must remain pinned until Materialization drop");
        assert!(block_on(store.evict(&p1, &target)).is_err(), "adopted target p1 must remain pinned until Materialization drop");
        drop(io);
        // Once `io` drops, pages become ordinary idle Ready cache entries.
        block_on(store.evict(&p0, &target)).unwrap();
        block_on(store.evict(&p1, &target)).unwrap();
    }

    #[test]
    fn speculative_export_preserves_handoff_protection_while_foreground_releases_it() {
        let backend = Arc::new(LocalTransport::default());
        let source = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "source".into(),
                storage: StorageMedium::Host { numa: None, pinned: false }}};
        let mut target_a = source.clone();
        target_a.location.pool = "target_a".into();
        let mut target_b = source.clone();
        target_b.location.pool = "target_b".into();
        for key in [&source, &target_a, &target_b] {
            backend.register_location(key.location.clone(), 4, 8).unwrap();
        }
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let page = PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 1 };
        let lease = block_on(store.initialize(&page, &source, &[7u8; 8])).unwrap();
        let desc = PublishedReplica::from_allocation(&source, lease.allocation()).unwrap();
        drop(lease);

        let owner = crate::lifecycle::OwnerToken { epoch: 1, id: 1 };
        store.protect_handoff_pages(Some((owner, 10)), std::slice::from_ref(&page), 1).unwrap();
        // Protected last copy cannot be evicted while handoff protection is live.
        assert!(block_on(store.evict(&page, &source)).is_err(), "protected page must resist unbacked eviction");

        let materializer = Arc::new(RemoteMaterializer::local(store.clone(), 1024).unwrap());
        let scope_spec = Arc::new(RequestScope::new(owner, 11, Arc::new(AtomicBool::new(false))));
        let mut spec_io = block_on(materializer.begin_with_targets(
            scope_spec,
            vec![SequencePageTarget { page: page.clone(), sources: vec![desc.clone()], target: target_a.clone(), valid_bytes: None }],
            None,
            None,
            true,
        ))
        .unwrap();
        assert!(matches!(spec_io.poll(), Poll::Ready(ReadOutcome::Complete)));
        block_on(spec_io.finish()).unwrap();
        drop(spec_io);
        // Speculative preload copy must NOT consume handoff protection:
        // even unbacked `evict` on `target_a` or `source` is refused while
        // `protection_count > 0` (only backed reclaim may retire a copy).
        assert!(block_on(store.evict(&page, &target_a)).is_err(), "speculative export must preserve handoff protection on page");
        assert!(block_on(store.evict(&page, &source)).is_err(), "speculative export must preserve handoff protection on source");

        // Deferred staged preload (`prepare_deferred`) into an uncommitted
        // reservation must ALSO preserve source handoff protection if the
        // reservation is later dropped/aborted before commit or adoption.
        let mut target_staged = source.clone();
        target_staged.location.pool = "target_staged".into();
        backend.register_location(target_staged.location.clone(), 4, 8).unwrap();
        {
            let staged_incoming = store
                .prepare_incoming(&[(page.clone(), target_staged.clone(), 8)])
                .unwrap();
            let staged_res = Arc::new(Mutex::new(StagedIncomingReservation::new(staged_incoming)));
            let deferred_prepared = materializer
                .clone()
                .prepare_deferred(
                    Arc::new(RequestScope::new(owner, 13, Arc::new(AtomicBool::new(false)))),
                    vec![SequencePageTarget {
                        page: page.clone(),
                        sources: vec![desc.clone()],
                        target: target_staged.clone(),
                        valid_bytes: None,
                    }],
                    staged_res,
                )
                .unwrap();
            let mut deferred_io = block_on(deferred_prepared.start()).unwrap();
            assert!(matches!(deferred_io.poll(), Poll::Ready(ReadOutcome::Complete)));
            block_on(deferred_io.finish()).unwrap();
            drop(deferred_io);
        }
        assert!(
            block_on(store.evict(&page, &source)).is_err(),
            "aborted deferred staged preload must preserve source handoff protection"
        );

        let scope_fg = Arc::new(RequestScope::new(owner, 12, Arc::new(AtomicBool::new(false))));
        let mut fg_io = block_on(materializer.begin_with_targets(
            scope_fg,
            vec![SequencePageTarget { page: page.clone(), sources: vec![desc], target: target_b.clone(), valid_bytes: None }],
            None,
            None,
            false,
        ))
        .unwrap();
        assert!(matches!(fg_io.poll(), Poll::Ready(ReadOutcome::Complete)));
        block_on(fg_io.finish()).unwrap();
        drop(fg_io);
        // Foreground Decode copy consumes handoff protection cleanly, so all
        // copies become un-protected and evictable immediately.
        block_on(store.evict(&page, &target_a)).unwrap();
        block_on(store.evict(&page, &target_b)).unwrap();
        block_on(store.evict(&page, &source)).unwrap();
    }

    #[test]
    fn shared_consumers_never_splits_aligned_logical_page_across_joined_and_remaining() {
        use crate::global_param::transfers::{SequenceFence, SequenceMaterialization};
        use crate::memory::ReadOutcome;
        struct PendingIo;
        impl SequenceMaterialization for PendingIo {
            fn cancel(&mut self) {}
            fn poll(&mut self) -> Poll<ReadOutcome> { Poll::Pending }
            fn finish(&mut self) -> crate::global_param::transfers::MaterializerFuture<'_, ()> {
                Box::pin(async { Ok(()) })
            }
        }
        let backend = Arc::new(LocalTransport::default());
        let src0 = ReplicaKey {
            layout: "rows".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "src0".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
        let src1 = ReplicaKey {
            layout: "rows".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "src1".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
        let dst0 = ReplicaKey {
            layout: "rows".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "dst0".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
        let dst1 = ReplicaKey {
            layout: "rows".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "dst1".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
        backend.register_location(src0.location.clone(), 4, 8).unwrap();
        backend.register_location(src1.location.clone(), 4, 8).unwrap();
        backend.register_location(dst0.location.clone(), 4, 8).unwrap();
        backend.register_location(dst1.location.clone(), 4, 8).unwrap();
        backend.bind_aligned_group(&[dst0.location.clone(), dst1.location.clone()]).unwrap();
        let store = Arc::new(ReplicaStore::new(backend));let p0 = PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 1 };
        let p1 = PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "l1".into(), page_id: 1 };
        let s0 = block_on(store.initialize(&p0, &src0, &[1u8; 8])).unwrap();
        let s1 = block_on(store.initialize(&p1, &src1, &[2u8; 8])).unwrap();
        let d0 = PublishedReplica::from_allocation(&src0, s0.allocation()).unwrap();
        let d1 = PublishedReplica::from_allocation(&src1, s1.allocation()).unwrap();
        // Simulate concurrent attach_targets race: only dst0 has `shared_copy` bound while dst1 does not yet.
        let incoming = store.prepare_incoming(&[(p0.clone(), dst0.clone(), 8), (p1.clone(), dst1.clone(), 8)]).unwrap();
        let fence = SequenceFence::new(Box::new(PendingIo));
        let _hold = fence.consumer();
        for (page, _, alloc) in incoming.targets() {
            if page.component.as_ref() == "l0" {
                alloc.content().bind_copy(&fence);
            }
        }
        let materializer = Arc::new(RemoteMaterializer::local(store.clone(), 1024).unwrap());
        let (_joined, remaining, _) = materializer
            .shared_consumers(vec![
                SequencePageTarget { page: p0.clone(), sources: vec![d0], target: dst0.clone(), valid_bytes: None },
                SequencePageTarget { page: p1.clone(), sources: vec![d1], target: dst1.clone(), valid_bytes: None },
            ])
            .unwrap();
        assert_eq!(
            remaining.len(),
            2,
            "partial shared_copy visibility must keep the entire aligned logical page in remaining"
        );
        drop(incoming);
    }

    #[test]
    fn bounded_partial_page_materialization_transfers_only_valid_prefix_bytes_on_token_major_layout() {
        use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
        let backend = Arc::new(LocalTransport::default());
        let src = ReplicaKey {
            layout: "l1_tok".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "src".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let dst = ReplicaKey {
            layout: "l1_tok".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "dst".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        // 8-token KV page, 8 bytes/token -> 64B physical slot.
        backend.register_location(src.location.clone(), 4, 64).unwrap();
        backend.register_location(dst.location.clone(), 4, 64).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let token_major = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["kv".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: TensorSchema {
                page_size: 8,
                mid_shape: vec![],
                post_shape: vec![8],
                dtype: DType::U8,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store.register_component_layout("l1_tok".into(), "kv".into(), token_major).unwrap();
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "kv".into(),
            page_id: 77,
        };
        // Source has valid data in [0..24) (3 tokens) and sentinel 0xEE in [24..64).
        let mut src_bytes = vec![0xEEu8; 64];
        for idx in 0..24 {
            src_bytes[idx] = (idx as u8).wrapping_add(1);
        }
        let src_lease = block_on(store.initialize(&page, &src, &src_bytes)).unwrap();
        // Pre-poison dst slot 0 with 0x55 so we can verify [24..64) was NOT copied.
        let probe = backend.allocate_replica(&dst.location, 64).unwrap();
        assert!(matches!(backend.write_replica(&probe, &vec![0x55u8; 64]), Completion::Complete));
        backend.free_replica(&probe).unwrap();

        let desc = PublishedReplica::from_allocation(&src, src_lease.allocation()).unwrap();
        let owner = crate::lifecycle::OwnerToken { epoch: 1, id: 1 };
        let scope = Arc::new(RequestScope::new(owner, 1, Arc::new(AtomicBool::new(false))));
        let materializer = Arc::new(RemoteMaterializer::local(store.clone(), 1024).unwrap());
        let mut io = block_on(materializer.begin_with_targets(
            scope,
            vec![SequencePageTarget {
                page: page.clone(),
                sources: vec![desc],
                target: dst.clone(),
                valid_bytes: Some(24),
            }],
            None,
            None,
            false,
        ))
        .unwrap();
        assert!(matches!(io.poll(), Poll::Ready(ReadOutcome::Complete)));
        block_on(io.finish()).unwrap();
        let dst_lease = store.acquire(&page, &dst).unwrap();
        let copied = backend.read_replica(dst_lease.allocation()).unwrap();
        assert_eq!(&copied[..24], &src_bytes[..24], "valid prefix bytes must match exactly");
        assert_eq!(&copied[24..], &vec![0x55u8; 40][..], "tail beyond valid_bytes must not be redundantly copied");
    }
    #[test]
    fn local_cross_layout_reshard_requires_zero_staging_and_remote_oversize_staging_exhausts() {
        use crate::core::layout::*;
        let backend = Arc::new(LocalTransport::default());
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let spec = |heads: Vec<&str>| LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![heads.into_iter().map(str::to_owned).collect()],
            tensor: TensorSchema {
                page_size: 2,
                mid_shape: vec![],
                post_shape: vec![],
                dtype: DType::U8,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        let register = |name: &str, heads: Vec<&str>| {
            let key = ReplicaKey {
                layout: name.into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: name.into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(key.location.clone(), 4, heads.len() * 2).unwrap();
            store.register_component_layout(name.into(), "kv".into(), spec(heads)).unwrap();
            key
        };
        let src = register("src_layout", vec!["h0", "h1"]);
        let dst = register("dst_layout", vec!["h1", "h0"]);
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "kv".into(),
            page_id: 9,
        };
        let src_lease = block_on(store.initialize(&page, &src, &[10, 11, 20, 21])).unwrap();
        let local_target = SequencePageTarget {
            page: page.clone(),
            sources: vec![PublishedReplica::from_allocation(&src, src_lease.allocation()).unwrap()],
            target: dst.clone(),
            valid_bytes: None,
        };
        let no_staging = RemoteMaterializer::local(store.clone(), 1024).unwrap();
        assert_eq!(no_staging.estimate(&[local_target.clone()]).unwrap(), 4);
        let scope = Arc::new(RequestScope::new(
            crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
            1,
            Arc::new(AtomicBool::new(false)),
        ));
        let mut io = block_on(no_staging.begin(scope, vec![local_target])).unwrap();
        assert!(matches!(io.poll(), Poll::Ready(ReadOutcome::Complete)));
        block_on(io.finish()).unwrap();
        assert_eq!(store.acquire(&page, &dst).unwrap().read().unwrap(), vec![11, 10, 21, 20]);

        let mut tiny_staging = src.location.clone();
        tiny_staging.pool = "tiny-staging".into();
        backend.register_location(tiny_staging.clone(), 1, 64).unwrap();
        let with_tiny_staging = RemoteMaterializer::local(store.clone(), 4096)
            .unwrap()
            .with_staging(tiny_staging)
            .unwrap();
        let shard0 = register("shard0", vec!["h0"]);
        let shard1 = register("shard1", vec!["h1"]);
        let mut remote_page0 = page.clone();
        remote_page0.page_id = 10;
        let mut remote_page1 = page.clone();
        remote_page1.page_id = 11;
        let lease0 = block_on(store.initialize(&remote_page0, &shard0, &[10, 20])).unwrap();
        let lease1 = block_on(store.initialize(&remote_page1, &shard1, &[11, 21])).unwrap();
        let mut remote0_key = shard0.clone();
        remote0_key.location.endpoint = "127.0.0.1:9998".into();
        let mut remote1_key = shard1.clone();
        remote1_key.location.endpoint = "127.0.0.1:9999".into();
        let mut alloc0 = lease0.allocation().clone();
        alloc0.location.endpoint = "127.0.0.1:9998".into();
        let mut alloc1 = lease1.allocation().clone();
        alloc1.location.endpoint = "127.0.0.1:9999".into();
        let remote0 = PublishedReplica::from_allocation(&remote0_key, &alloc0).unwrap();
        let remote1 = PublishedReplica::from_allocation(&remote1_key, &alloc1).unwrap();
        let two_remote = vec![SequencePageTarget {
            page: remote_page0,
            sources: vec![remote0, remote1],
            target: dst,
            valid_bytes: None,
        }];
        let err = with_tiny_staging.estimate(&two_remote).unwrap_err();
        assert!(
            matches!(err, DataFlowError::Exhausted(_)),
            "remote staging exceeding total staging pool capacity must fail fast as Exhausted, got: {err:?}"
        );
    }

    #[test]
    fn remote_waves_chunking_respects_byte_cap_only_for_pipelined_transfers() {
        let backend = Arc::new(LocalTransport::default());
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let stage_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "stage".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let dst_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "dst".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(stage_loc.clone(), 16, 64).unwrap();
        backend.register_location(dst_loc.clone(), 8, 64).unwrap();
        let dst_allocs = backend.allocate_replicas(&dst_loc, 64, 4).unwrap();
        let mat = RemoteMaterializer {
            store: store.clone(),
            namespace: "test".into(),
            token: "unused".into(),
            peers: PeerAllowlist::from_static(&["127.0.0.1".parse().unwrap()]),
            timeout: Duration::from_secs(1),
            max_bytes: 4096,
            source_limit: 4,
            connect_permits: Arc::new(tokio::sync::Semaphore::new(4)),
            staging: Some(stage_loc.clone()),
            peer_control: None,
        };
        let build_groups = || {
            let mut items = Vec::new();
            for idx in 0..4usize {
                let page = PageIdentity {
                    parameter: "kv".into(),
                    revision: "r".into(),
                    schema: "s".into(),
                    component: "c0".into(),
                    page_id: idx as u64,
                };
                let source = ReplicaKey {
                    layout: "l".into(),
                    location: Location {
                        endpoint: "127.0.0.1:9100".into(),
                        epoch: 2,
                        pool: "remote_kv".into(),
                        storage: StorageMedium::Host { numa: None, pinned: false },
                    },
                };
                let mut fake_remote_alloc = dst_allocs[idx].clone();
                fake_remote_alloc.location = source.location.clone();
                let published = PublishedReplica::from_allocation(&source, &fake_remote_alloc).unwrap();
                items.push((
                    RemotePage {
                        page,
                        source,
                        published,
                        layout: None,
                        transform: None,
                        valid_bytes: None,
                    },
                    PlannedWaveTarget::StagedH2d {
                        dst: dst_allocs[idx].clone(),
                        copy_bytes: 64,
                        extra_dsts: Vec::new(),
                    },
                ));
            }
            let mut groups = BTreeMap::new();
            groups.insert(("127.0.0.1:9100".to_string(), 2u64), items);
            groups
        };

        let (w_single, _) = mat.remote_waves_planned(build_groups(), false, 512).unwrap();
        assert_eq!(w_single.len(), 1);
        assert_eq!(w_single[0].h2d_pairs.len(), 4);
        drop(w_single);

        let (w_disabled, _) = mat.remote_waves_planned(build_groups(), false, 0).unwrap();
        assert_eq!(w_disabled.len(), 1);
        drop(w_disabled);

        let (w_chunked, _) = mat.remote_waves_planned(build_groups(), false, 128).unwrap();
        assert_eq!(w_chunked.len(), 2);
        assert_eq!(w_chunked[0].allocations.len(), 1);
        assert_eq!(w_chunked[0].packed_slices.as_ref().unwrap().len(), 2);
        assert_eq!(w_chunked[0].h2d_pairs.len(), 2);
        assert_eq!(w_chunked[1].allocations.len(), 1);
        assert_eq!(w_chunked[1].packed_slices.as_ref().unwrap().len(), 2);
        assert_eq!(w_chunked[1].h2d_pairs.len(), 2);
        assert_ne!(w_chunked[0].allocations[0].slot, w_chunked[1].allocations[0].slot);
        assert_eq!(w_chunked[0].h2d_pairs[0].2.slot, dst_allocs[0].slot);
        assert_eq!(w_chunked[1].h2d_pairs[1].2.slot, dst_allocs[3].slot);
    }

    #[test]
    fn pipelined_wave_h2d_preserves_bytes_defers_unavailable_and_quarantines_unknown() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountingBoundedTransport {
            local: Arc<LocalTransport>,
            calls: Arc<AtomicUsize>,
            mode: u8,
        }
        impl Transport for CountingBoundedTransport {
            fn allocate_replicas(&self, l: &Location, n: usize, c: usize) -> Result<Vec<Allocation>> { self.local.allocate_replicas(l, n, c) }
            fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.local.free_replicas(a) }
            fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { self.local.capacity_events() }
            fn allocate_replica(&self, l: &Location, n: usize) -> Result<Allocation> { self.local.allocate_replica(l, n) }
            fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_group(r) }
            fn allocate_buffers(&self, l: &Location, r: &[(usize, usize)]) -> Result<Vec<Allocation>> { self.local.allocate_buffers(l, r) }
            fn free_group(&self, a: &[Allocation]) -> Result<()> { self.local.free_group(a) }
            fn free_replica(&self, a: &Allocation) -> Result<()> { self.local.free_replica(a) }
            fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.local.pool_usage(l) }
            fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.local.read_replica(a) }
            fn write_replica(&self, a: &Allocation, b: &[u8]) -> Completion { self.local.write_replica(a, b) }
            fn retain_allocations(&self, a: &[Allocation], i: &[usize]) -> Result<crate::memory::AllocationRetention> { self.local.retain_allocations(a, i) }
            fn copy_replicas_bounded_async(
                self: Arc<Self>,
                copies: Vec<(Allocation, Allocation, usize)>,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Completion> + Send>> {
                let call_idx = self.calls.fetch_add(1, Ordering::SeqCst);
                let mode = self.mode;
                let local = self.local.clone();
                Box::pin(async move {
                    if mode == 1 && call_idx == 0 {
                        let ticket = local.capacity_events().unwrap().ticket(&copies[0].1.location).unwrap();
                        return Completion::Unavailable(ticket);
                    }
                    if mode == 2 {
                        return Completion::Unknown("simulated H2D DMA fence lost".into());
                    }
                    local.copy_replicas_bounded_async(copies).await
                })
            }
        }
        block_on(async {
            for mode in [0u8, 1, 2] {
                let local = Arc::new(LocalTransport::default());
                let calls = Arc::new(AtomicUsize::new(0));
                let transport = Arc::new(CountingBoundedTransport {
                    local: local.clone(),
                    calls: calls.clone(),
                    mode,
                });
                let store = Arc::new(ReplicaStore::new(transport.clone()));
                let stage_loc = Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "stage".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                };
                let dst_key = ReplicaKey {
                    layout: "rows".into(),
                    location: Location {
                        endpoint: "local".into(),
                        epoch: 1,
                        pool: "dst".into(),
                        storage: StorageMedium::Host { numa: None, pinned: false },
                    },
                };
                local.register_location(stage_loc.clone(), 4, 64).unwrap();
                local.register_location(dst_key.location.clone(), 4, 64).unwrap();
                let scope = Arc::new(RequestScope::new(
                    crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    1,
                    Arc::new(AtomicBool::new(false)),
                ));
                let pages: Vec<PageIdentity> = (0..2u64)
                    .map(|id| PageIdentity {
                        parameter: "kv".into(),
                        revision: "r".into(),
                        schema: "s".into(),
                        component: "c0".into(),
                        page_id: id,
                    })
                    .collect();
                let rows: Vec<_> = pages.iter().map(|p| (p.clone(), dst_key.clone(), 64usize)).collect();
                let mut incoming = MaterializationTargets::prepare(&store, &scope, &rows, None, None).unwrap();
                let dst_allocs: Vec<Allocation> = incoming.targets().unwrap().map(|(_, _, a)| a.clone()).collect();
                let mut staging = store.reserve_staging(&stage_loc, &[64, 64]).unwrap();
                let p0 = vec![0xA5u8; 64];
                let p1 = vec![0x5Au8; 64];
                assert!(matches!(local.write_replica(&staging.allocations()[0], &p0), Completion::Complete));
                assert!(matches!(local.write_replica(&staging.allocations()[1], &p1), Completion::Complete));
                let wave0 = vec![(staging.allocations()[0].clone(), 0usize, dst_allocs[0].clone(), 0usize, 64usize)];
                let wave1 = vec![(staging.allocations()[1].clone(), 0usize, dst_allocs[1].clone(), 0usize, 64usize)];
                let staged_targets: Vec<(Allocation, usize)> = dst_allocs.iter().map(|a| (a.clone(), 64)).collect();
                incoming.arm().unwrap();
                staging.arm();
                let mut io = Materialization {
                    scope: scope.clone(),
                    incoming,
                    reads: vec![],
                    cancelled: false,
                    outcome: None,
                    staging: Some(staging),
                    completed_stagings: vec![],
                    staged_targets,
                    h2d_inflight: vec![],
                    pending_finish_h2d: vec![],
                    pipelined_h2d: true,
                    local_leases: vec![],
                    local_leases_unknown: false,
                    local_pages: vec![],
                    speculative: false,
                    transforms: vec![],
                    store: store.clone(),
                    peer_control: None,
                    deferred_handoff_acks: vec![],
                    speculative_remote_provenance: vec![],
                    waves: VecDeque::new(),
                    timeout: Duration::from_secs(1),
                    source_limit: 2,
                    connect_permits: Arc::new(tokio::sync::Semaphore::new(2)),
                    connecting: vec![],
                    stop_connecting: Arc::new(AtomicBool::new(false)),
                    failure: None,
                    remote_pages: 0,
                    remote_bytes: 0,
                    full_slot_bytes: 0,
                    sender_permute: false,
                    receipt_emitted: false,
                    registered_real_waker: false,
                };
                io.launch_wave_h2d((wave0, None));
                io.launch_wave_h2d((wave1, None));
                let polled = io.poll();
                match mode {
                    0 => {
                        assert!(matches!(polled, Poll::Ready(ReadOutcome::Complete)));
                        assert_eq!(calls.load(Ordering::SeqCst), 2, "both waves uploaded during poll_with");
                        io.finish().await.unwrap();
                        assert_eq!(calls.load(Ordering::SeqCst), 2, "finish() must not re-copy pipelined waves");
                        assert_eq!(store.acquire(&pages[0], &dst_key).unwrap().read().unwrap(), p0);
                        assert_eq!(store.acquire(&pages[1], &dst_key).unwrap().read().unwrap(), p1);
                        assert_eq!(local.pool_usage(&stage_loc).unwrap().available, 4);
                    }
                    1 => {
                        assert!(matches!(polled, Poll::Ready(ReadOutcome::Complete)));
                        assert_eq!(io.pending_finish_h2d.len(), 1, "unavailable wave deferred to finish()");
                        io.finish().await.unwrap();
                        assert_eq!(calls.load(Ordering::SeqCst), 3, "deferred wave completed in finish()");
                        assert_eq!(store.acquire(&pages[0], &dst_key).unwrap().read().unwrap(), p0);
                        assert_eq!(store.acquire(&pages[1], &dst_key).unwrap().read().unwrap(), p1);
                    }
                    2 => {
                        assert!(matches!(polled, Poll::Ready(ReadOutcome::Unknown(_))));
                        drop(io);
                        assert_eq!(
                            local.pool_usage(&stage_loc).unwrap().available,
                            2,
                            "unknown pipelined H2D must quarantine staging slots"
                        );
                        assert_eq!(
                            local.pool_usage(&dst_key.location).unwrap().available,
                            2,
                            "unknown pipelined H2D must quarantine target slots"
                        );
                    }
                    _ => unreachable!(),
                }
            }
        });
    }

    #[test]
    fn remote_waves_marks_multi_wave_transfers_speculative_to_preserve_handoff_until_commit() {
        let backend = Arc::new(LocalTransport::default());
        let loc0 = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "dst0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let loc1 = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "dst1".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(loc0.clone(), 4, 8).unwrap();
        backend.register_location(loc1.clone(), 4, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "l0".into(),
            page_id: 1,
        };
        let key0 = ReplicaKey { layout: "full".into(), location: loc0 };
        let key1 = ReplicaKey { layout: "full".into(), location: loc1 };
        let lease0 = block_on(store.initialize(&page, &key0, &[1u8; 8])).unwrap();
        let lease1 = block_on(store.copy(&page, &key0, &key1)).unwrap();
        let alloc0 = lease0.allocation().clone();
        let alloc1 = lease1.allocation().clone();
        let mut src_key = key0.clone();
        src_key.location.endpoint = "127.0.0.1:41002".into();
        let mut src_alloc = alloc0.clone();
        src_alloc.location.endpoint = "127.0.0.1:41002".into();
        let pub_row = PublishedReplica::from_allocation(&src_key, &src_alloc).unwrap();
        let rpage = RemotePage {
            page,
            source: src_key,
            published: pub_row,
            layout: None,
            transform: None,
            valid_bytes: None,
        };
        let mut mat = RemoteMaterializer::local(store.clone(), 4096).unwrap();
        mat.peers.push("127.0.0.1".parse().unwrap());
        // Single-wave foreground read keeps `speculative == false`.
        let mut single = BTreeMap::new();
        single.insert(
            ("127.0.0.1:41002".into(), 1u64),
            vec![(rpage.clone(), PlannedWaveTarget::direct(alloc0.clone()))],
        );
        let (single_waves, _) = mat.remote_waves_planned(single, false, remote_pipeline_wave_bytes()).unwrap();
        assert_eq!(single_waves.len(), 1);
        assert!(!single_waves[0].request.speculative);
        // Multi-wave foreground read across 2 distinct target buckets sets `speculative == true` on all waves.
        let mut multi = BTreeMap::new();
        multi.insert(
            ("127.0.0.1:41002".into(), 1u64),
            vec![
                (rpage.clone(), PlannedWaveTarget::direct(alloc0)),
                (rpage, PlannedWaveTarget::direct(alloc1)),
            ],
        );
        let (multi_waves, _) = mat.remote_waves_planned(multi, false, remote_pipeline_wave_bytes()).unwrap();
        assert_eq!(multi_waves.len(), 2);
        assert!(multi_waves.iter().all(|wave| wave.request.speculative));
    }

    #[test]
    fn remote_waves_interleaves_multiple_peers_round_robin() {
        let backend = Arc::new(LocalTransport::default());
        let loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "dst0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(loc.clone(), 8, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let key = ReplicaKey { layout: "full".into(), location: loc };
        let mk_item = |peer: &str, page_id: u64| {
            let page = PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "l0".into(),
                page_id,
            };
            let lease = block_on(store.initialize(&page, &key, &[page_id as u8; 8])).unwrap();
            let alloc = lease.allocation().clone();
            let mut src_key = key.clone();
            src_key.location.endpoint = peer.into();
            let mut src_alloc = alloc.clone();
            src_alloc.location.endpoint = peer.into();
            let pub_row = PublishedReplica::from_allocation(&src_key, &src_alloc).unwrap();
            let rpage = RemotePage {
                page,
                source: src_key,
                published: pub_row,
                layout: None,
                transform: None,
                valid_bytes: None,
            };
            (rpage, PlannedWaveTarget::direct(alloc))
        };
        let mut mat = RemoteMaterializer::local(store.clone(), 4096).unwrap();
        mat.peers.push("127.0.0.1".parse().unwrap());
        let mut groups = BTreeMap::new();
        groups.insert(
            ("127.0.0.1:41011".into(), 1u64),
            vec![
                mk_item("127.0.0.1:41011", 1),
                mk_item("127.0.0.1:41011", 2),
                mk_item("127.0.0.1:41011", 3),
            ],
        );
        groups.insert(
            ("127.0.0.1:41012".into(), 1u64),
            vec![
                mk_item("127.0.0.1:41012", 4),
                mk_item("127.0.0.1:41012", 5),
                mk_item("127.0.0.1:41012", 6),
            ],
        );
        let (waves, _) = mat.remote_waves_planned(groups, false, 8).unwrap();
        let providers: Vec<&str> = waves.iter().map(|w| w.request.provider.as_str()).collect();
        assert_eq!(
            providers,
            vec![
                "127.0.0.1:41011",
                "127.0.0.1:41012",
                "127.0.0.1:41011",
                "127.0.0.1:41012",
                "127.0.0.1:41011",
                "127.0.0.1:41012",
            ]
        );
    }

    #[test]
    fn packed_receiver_staging_admits_high_page_count_non_direct_transfer_and_isolates_per_wave_slabs() {
        let local = Arc::new(LocalTransport::default());
        let stage_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "cpu-tmp".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let dst_key = ReplicaKey {
            layout: "tp2".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "device-dst".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        // 1 MiB staging quantum, 4 MiB total staging pool; 48 pages x 64 KiB = 3 MiB payload.
        // Legacy per-page staging required 48 MiB (12x pool capacity -> Exhausted).
        let quantum = 1024 * 1024;
        let page_bytes = 64 * 1024;
        let page_count = 48usize;
        local.register_location(stage_loc.clone(), 4, quantum).unwrap();
        local.register_location(dst_key.location.clone(), page_count, page_bytes).unwrap();
        let store = Arc::new(ReplicaStore::new(local.clone()));
        let mut mat = RemoteMaterializer::local(store.clone(), 64 * 1024 * 1024)
            .unwrap()
            .with_staging(stage_loc.clone())
            .unwrap();
        mat.peers.push("127.0.0.1".parse().unwrap());
        let remote_src = ReplicaKey {
            layout: "tp2".into(),
            location: Location {
                endpoint: "127.0.0.1:41020".into(),
                epoch: 9,
                pool: "remote-device".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let remote_id = PublishedReplica::id_for(&remote_src).unwrap();
        let seq_pages: Vec<SequencePageTarget> = (0..page_count as u64)
            .map(|pid| SequencePageTarget {
                page: PageIdentity {
                    parameter: "kv".into(),
                    revision: "r".into(),
                    schema: "s".into(),
                    component: "c0".into(),
                    page_id: pid,
                },
                target: dst_key.clone(),
                valid_bytes: None,
                sources: vec![PublishedReplica {
                    id: remote_id.clone(),
                    provider: remote_src.location.endpoint.clone(),
                    epoch: remote_src.location.epoch.to_string(),
                    layout: remote_src.layout.clone(),
                    generation: "1".into(),
                    slot: pid.to_string(),
                    bytes: page_bytes.to_string(),
                    state: "ready".into(),
                }],
            })
            .collect();
        // Packed admission must succeed with total = 3 MiB target + 3 MiB packed staging = 6 MiB.
        let admitted = mat.estimate(&seq_pages).unwrap();
        assert_eq!(admitted, 6 * 1024 * 1024);

        // Per-wave packed staging with 1 MiB wave cap produces 3 independent 1 MiB slabs.
        let dst_allocs = local.allocate_replicas(&dst_key.location, page_bytes, page_count).unwrap();
        let items: Vec<(RemotePage, PlannedWaveTarget)> = seq_pages
            .iter()
            .zip(&dst_allocs)
            .map(|(sp, dst_alloc)| {
                (
                    RemotePage {
                        page: sp.page.clone(),
                        source: remote_src.clone(),
                        published: sp.sources[0].clone(),
                        layout: None,
                        transform: None,
                        valid_bytes: None,
                    },
                    PlannedWaveTarget::StagedH2d {
                        dst: dst_alloc.clone(),
                        copy_bytes: page_bytes,
                        extra_dsts: Vec::new(),
                    },
                )
            })
            .collect();
        let mut groups = BTreeMap::new();
        groups.insert((remote_src.location.endpoint.clone(), remote_src.location.epoch), items);
        let (mut waves, _) = mat.remote_waves_planned(groups, false, 1024 * 1024).unwrap();
        assert_eq!(waves.len(), 3, "3 MiB across 1 MiB wave cap must produce 3 waves");
        assert_eq!(local.pool_usage(&stage_loc).unwrap().available, 1, "3 waves occupy 3 x 1 MiB slabs");
        assert_eq!(remote_extent(&waves), (page_count, page_count * page_bytes));
        for wave in &waves {
            assert_eq!(wave.allocations.len(), 1, "each packed wave owns one contiguous slab");
            assert_eq!(wave.packed_slices.as_ref().unwrap().len(), 16);
            assert_eq!(wave.h2d_pairs.len(), 16);
        }
        // Dropping wave 0 immediately returns its 1 MiB slab while waves 1 & 2 remain reserved.
        drop(waves.pop_front());
        assert_eq!(local.pool_usage(&stage_loc).unwrap().available, 2);
        drop(waves);
        assert_eq!(local.pool_usage(&stage_loc).unwrap().available, 4);
        local.free_replicas(&dst_allocs).unwrap();
    }

    #[test]
    fn connect_source_enforces_overall_deadline_on_persistent_remote_busy() {
        omni_native_runtime::task::block_on(async {
            use std::io::{BufRead, BufReader, Write};
            use std::net::TcpListener;
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let stop_server = Arc::new(AtomicBool::new(false));
            let stop_clone = stop_server.clone();
            let server = std::thread::spawn(move || {
                listener.set_nonblocking(true).unwrap();
                while !stop_clone.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                            let mut line = String::new();
                            let _ = BufReader::new(stream.try_clone().unwrap()).read_line(&mut line);
                            let _ = stream.write_all(b"{\"status\":\"busy\",\"message\":\"remote source staging capacity\"}\n");
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });
            let request = RemoteRequest {
                frozen: None,
                namespace: "ns".into(),
                token: "x".repeat(32),
                provider: addr.to_string(),
                epoch: 1,
                pages: vec![],
                allow_device: false,
                speculative: false,
                transfer_protocol: None,
                allowed_source_media: None,
                typed: None,
            };
            let scope = Arc::new(RequestScope::new(
                crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                1,
                Arc::new(AtomicBool::new(false)),
            ));
            let stopped = AtomicBool::new(false);
            let started = Instant::now();
            let err = connect_source(addr, &request, Duration::from_millis(120), &scope, &stopped)
                .await
                .expect_err("persistent RemoteBusy must fail at deadline rather than looping forever");
            let elapsed = started.elapsed();
            stop_server.store(true, Ordering::Release);
            let _ = server.join();
            assert!(matches!(err, DataFlowError::RemoteBusy(_)), "expected RemoteBusy, got {err:?}");
            assert!(elapsed >= Duration::from_millis(100), "returned before timeout: {elapsed:?}");
            assert!(elapsed < Duration::from_secs(2), "exceeded bounded deadline: {elapsed:?}");
        });
    }

    #[test]
    fn remote_dedup_collapses_mla_and_kvp_while_isolating_dcp_token_shards() {
        use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
        use crate::service::models::{ComponentTokenShard, PageStripe};

        let backend = Arc::new(LocalTransport::default());
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let stage_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "stage".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(stage_loc.clone(), 16, 64).unwrap();
        let make_loc = |pool: &str, idx: u32| Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: pool.into(),
            storage: StorageMedium::Host { numa: Some(idx), pinned: false },
        };
        let loc0 = make_loc("gpu0", 0);
        let loc1 = make_loc("gpu1", 1);
        backend.register_location(loc0.clone(), 8, 64).unwrap();
        backend.register_location(loc1.clone(), 8, 64).unwrap();

        let mla_spec = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["kv".into()]],
            slice_axes: vec![vec!["latent".into()]],
            tensor: TensorSchema {
                page_size: 4,
                mid_shape: vec![],
                post_shape: vec![16],
                dtype: DType::U8,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store
            .register_component_layout("mla_tp2".into(), "l0".into(), mla_spec.clone())
            .unwrap();
        let dst0 = ReplicaKey { layout: "mla_tp2".into(), location: loc0.clone() };
        let dst1 = ReplicaKey { layout: "mla_tp2".into(), location: loc1.clone() };

        let dcp_loc0 = make_loc("dcp_gpu0", 0);
        let dcp_loc1 = make_loc("dcp_gpu1", 1);
        backend.register_location(dcp_loc0.clone(), 8, 64).unwrap();
        backend.register_location(dcp_loc1.clone(), 8, 64).unwrap();
        let dcp0 = ReplicaKey { layout: "mla_tp2".into(), location: dcp_loc0 };
        let dcp1 = ReplicaKey { layout: "mla_tp2".into(), location: dcp_loc1 };
        store.register_target_token_shard(
            &dcp0,
            ComponentTokenShard::Cyclic { stride: 2, first: 0, interleave_size: 1 },
        );
        store.register_target_token_shard(
            &dcp1,
            ComponentTokenShard::Cyclic { stride: 2, first: 1, interleave_size: 1 },
        );
        assert_eq!(store.registered_target_token_shard(&dst0), ComponentTokenShard::Full);
        assert_eq!(
            store.registered_target_token_shard(&dcp0),
            ComponentTokenShard::Cyclic { stride: 2, first: 0, interleave_size: 1 }
        );
        assert_eq!(
            store.registered_target_token_shard(&dcp1),
            ComponentTokenShard::Cyclic { stride: 2, first: 1, interleave_size: 1 }
        );

        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "l0".into(),
            page_id: 7,
        };
        let make_input = |key: &ReplicaKey, rank: u32| {
            crate::service::remote_dedup::DedupTargetInput {
                signature: crate::service::remote_dedup::ReplicaPayloadSignature {
                    content: page.clone(),
                    layout: crate::service::remote_dedup::LayoutEquivalence::Spec(mla_spec.clone()),
                    token_shard: store.registered_target_token_shard(key),
                    page_stripe: store.registered_target_page_stripe(key),
                    transfer_bytes: 64,
                    delivery_domain: crate::service::remote_dedup::DedupDeliveryDomain::Staged,
                },
                local_device_hint: Some(rank),
                target: key.clone(),
                sources: vec![crate::service::remote_dedup::DedupSourceCandidate {
                    source_key: format!("remote_r{rank}"),
                    rank_hint: Some(rank),
                    source: rank,
                }],
            }
        };
        let mla_plan = crate::service::remote_dedup::plan_remote_replica_dedup(
            vec![make_input(&dst0, 0), make_input(&dst1, 1)],
            true,
        )
        .unwrap();
        assert_eq!(mla_plan.stats.remote_pulls, 1);
        assert_eq!(mla_plan.stats.local_fanouts, 1);

        let dcp_plan = crate::service::remote_dedup::plan_remote_replica_dedup(
            vec![make_input(&dcp0, 0), make_input(&dcp1, 1)],
            true,
        )
        .unwrap();
        assert_eq!(dcp_plan.stats.remote_pulls, 2);
        assert_eq!(dcp_plan.stats.local_fanouts, 0);

        let stripe0 = ReplicaKey { layout: "mla_tp2".into(), location: make_loc("stripe0", 0) };
        let stripe1 = ReplicaKey { layout: "mla_tp2".into(), location: make_loc("stripe1", 1) };
        store.register_target_page_stripe(&stripe0, PageStripe { stride: 2, first: 0 });
        store.register_target_page_stripe(&stripe1, PageStripe { stride: 2, first: 1 });
        let stripe_plan = crate::service::remote_dedup::plan_remote_replica_dedup(
            vec![make_input(&stripe0, 0), make_input(&stripe1, 1)],
            true,
        )
        .unwrap();
        assert_eq!(stripe_plan.stats.remote_pulls, 2);
        assert_eq!(stripe_plan.stats.local_fanouts, 0);
    }

    #[test]
    fn offloaded_wave_handshakes_run_concurrently_and_cancel_cleanly_without_leaking_permits() {
        use std::io::{BufRead, BufReader, Write};
        use std::sync::{Barrier, atomic::AtomicUsize};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let barrier = Arc::new(Barrier::new(2));
        let concurrent_seen = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let srv_barrier = barrier.clone();
        let srv_seen = concurrent_seen.clone();
        let srv_release = release.clone();
        let server = std::thread::spawn(move || {
            let mut workers = Vec::new();
            for _ in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                let b = srv_barrier.clone();
                let seen = srv_seen.clone();
                let rel = srv_release.clone();
                workers.push(std::thread::spawn(move || {
                    stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                    let mut line = String::new();
                    let mut reader = BufReader::new(&stream);
                    reader.read_line(&mut line).unwrap();
                    seen.fetch_add(1, Ordering::SeqCst);
                    b.wait();
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !rel.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    let mut s = reader.into_inner();
                    let _ = s.write_all(b"{\"status\":\"busy\",\"message\":\"cancelled\"}\n");
                }));
            }
            for w in workers {
                w.join().unwrap();
            }
        });

        let backend = Arc::new(LocalTransport::default());
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "host".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(loc.clone(), 4, 8).unwrap();
        let allocs = backend.allocate_replicas(&loc, 8, 2).unwrap();
        let scope = Arc::new(RequestScope::new(
            crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
            1,
            Arc::new(AtomicBool::new(false)),
        ));
        let connect_permits = Arc::new(tokio::sync::Semaphore::new(2));
        let mk_wave = |alloc: Allocation| RemoteWave {
            address: addr,
            request: RemoteRequest {
                frozen: None,
                namespace: "ns".into(),
                token: "x".repeat(32),
                provider: addr.to_string(),
                epoch: 1,
                pages: vec![],
                allow_device: false,
                speculative: false,
                transfer_protocol: None,
                allowed_source_media: None,
                typed: None,
            },
            allocations: vec![alloc],
            packed_slices: None,
            staging: None,
            selection: None,
            h2d_pairs: vec![],
        };
        let mut mat = Materialization {
            scope: scope.clone(),
            incoming: MaterializationTargets::Published(store.prepare_incoming(&[(
                PageIdentity { parameter: "p".into(), revision: "r".into(), schema: "s".into(), component: "k".into(), page_id: 99 },
                ReplicaKey { location: loc.clone(), layout: "tp1".into() },
                8,
            )]).unwrap()),
            reads: vec![],
            cancelled: false,
            outcome: None,
            waves: VecDeque::from([mk_wave(allocs[0].clone()), mk_wave(allocs[1].clone())]),
            timeout: Duration::from_secs(3),
            source_limit: 2,
            connect_permits: connect_permits.clone(),
            connecting: vec![],
            stop_connecting: Arc::new(AtomicBool::new(false)),
            failure: None,
            staging: None,
            completed_stagings: vec![],
            staged_targets: vec![],
            h2d_inflight: vec![],
            pending_finish_h2d: vec![],
            pipelined_h2d: false,
            local_leases: vec![],
            local_leases_unknown: false,
            local_pages: vec![],
            speculative: false,
            transforms: vec![],
            store: store.clone(),
            peer_control: None,
            deferred_handoff_acks: vec![],
            speculative_remote_provenance: vec![],
            remote_pages: 0,
            remote_bytes: 0,
            full_slot_bytes: 0,
            sender_permute: false,
            receipt_emitted: false,
            registered_real_waker: false,
        };
        mat.fill_sources();
        assert_eq!(mat.connecting.len(), 2);
        assert_eq!(connect_permits.available_permits(), 0);
        let deadline = Instant::now() + Duration::from_secs(2);
        while concurrent_seen.load(Ordering::SeqCst) < 2 {
            assert!(Instant::now() < deadline, "offloaded handshakes did not execute concurrently");
            std::thread::sleep(Duration::from_millis(5));
        }
        mat.cancel();
        release.store(true, Ordering::Release);
        let poll_deadline = Instant::now() + Duration::from_secs(2);
        while !matches!(mat.poll(), Poll::Ready(ReadOutcome::Cancelled)) {
            assert!(Instant::now() < poll_deadline, "cancelled materialization did not settle");
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(mat);
        assert_eq!(connect_permits.available_permits(), 2, "all connect permits must return after cancel");
        backend.free_replicas(&allocs).unwrap();
        server.join().unwrap();
    }

    #[test]
    fn remote_waves_planned_orders_component_major_preserving_exact_target_pairing() {
        let backend = Arc::new(LocalTransport::default());
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let mut pools = Vec::new();
        for comp in ["l0_k", "l0_v", "l1_k", "l1_v"] {
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: comp.into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            backend.register_location(loc.clone(), 8, 64).unwrap();
            let allocs = backend.allocate_replicas(&loc, 64, 4).unwrap();
            pools.push((comp, loc, allocs));
        }
        let peer: SocketAddr = "127.0.0.1:41234".parse().unwrap();
        let tok_env = "DFV2_UNIT_WAVE_ORDER_SECRET";
        std::env::set_var(tok_env, "unit-wave-order-secret-0000000000000000");
        let cfg = RemoteConfig {
            bind: "127.0.0.1:41235".parse().unwrap(),
            namespace: "ns".into(),
            token_env: tok_env.into(),
            allowed_peers: vec![peer.ip()],
            max_connections: 4,
            handshake_ms: 2000,
            staging_pool: None,
            preload_max_metadata_bytes: 0,
            preload_collection_timeout_ms: 300_000,
        };
        let mat = RemoteMaterializer::new(store.clone(), &cfg, 64 * 1024).unwrap();
        std::env::remove_var(tok_env);
        let mut items = Vec::new();
        let mut expected_pairs = std::collections::HashMap::new();
        for page_idx in (0..4usize).rev() {
            for (comp, _loc, allocs) in &pools {
                let alloc = allocs[page_idx].clone();
                let page = PageIdentity {
                    parameter: "kv".into(),
                    revision: "r1".into(),
                    schema: "s1".into(),
                    component: Arc::from(*comp),
                    page_id: page_idx as u64,
                };
                expected_pairs.insert((page.component.clone(), page.page_id), (alloc.location.pool.clone(), alloc.slot));
                let source = ReplicaKey {
                    location: Location {
                        endpoint: peer.to_string(),
                        epoch: 2,
                        pool: (*comp).into(),
                        storage: StorageMedium::Host { numa: None, pinned: false },
                    },
                    layout: "tp1".into(),
                };
                let rp = RemotePage {
                    page,
                    source,
                    published: PublishedReplica {
                        id: Arc::from(*comp),
                        provider: peer.to_string(),
                        epoch: "2".into(),
                        layout: "tp1".into(),
                        generation: "1".into(),
                        slot: page_idx.to_string(),
                        bytes: "64".into(),
                        state: "ready".into(),
                    },
                    layout: None,
                    transform: None,
                    valid_bytes: None,
                };
                items.push((rp, PlannedWaveTarget::direct(alloc)));
            }
        }
        let mut groups = BTreeMap::new();
        groups.insert((peer.to_string(), 2u64), items);
        let (waves, _) = mat.remote_waves_planned(groups, false, 0).unwrap();
        assert_eq!(waves.len(), 1);
        let wave = &waves[0];
        assert_eq!(wave.request.pages.len(), 16);
        assert_eq!(wave.allocations.len(), 16);
        for pair in wave.allocations.windows(2) {
            assert!(
                (pair[0].location.pool.as_str(), pair[0].slot)
                    < (pair[1].location.pool.as_str(), pair[1].slot),
                "wave allocations must be component-major / slot-ascending"
            );
        }
        for (rp, alloc) in wave.request.pages.iter().zip(&wave.allocations) {
            let expected = &expected_pairs[&(rp.page.component.clone(), rp.page.page_id)];
            assert_eq!((alloc.location.pool.as_str(), alloc.slot), (expected.0.as_str(), expected.1));
        }
        for (_, _, allocs) in pools {
            backend.free_replicas(&allocs).unwrap();
        }
    }
}
