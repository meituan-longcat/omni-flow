//! Published source leases and physical IO have one owner, separate from the
//! metadata completion lane. This is an in-process provider bridge, NOT yet a
//! remote descriptor/RPC authority or a session publication receipt.
use crate::{global_param::{metadata::redis::{RedisMetadata, RedisReadLease, PublishedReplica},
        replicas::{PageIdentity, ReplicaKey, Allocation}},
    memory::{RegisteredRead, ReadOutcome}, transfer_engine::transport::MooncakeTransport,
    types::{DataFlowError, Result}};
use std::{collections::HashMap, sync::Arc, task::Poll};

pub struct PublishedCopy {
    pub page: PageIdentity,
    pub source_key: ReplicaKey,
    pub source: Allocation,
    pub target: Allocation}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LeaseRelease { Held, Released, Unconfirmed(String) }

/// No raw address enters this API. Real pool pins precede Redis acquisition;
/// exact descriptors precede native submission. Only a confirmed IO boundary
/// permits explicit metadata release. Drop never performs network IO/unlock.
#[must_use = "poll IO to completion, then explicitly release its descriptor set"]
pub struct PublishedRead {
    io: RegisteredRead,
    metadata: Arc<RedisMetadata>,
    lease: RedisReadLease,
    outcome: Option<ReadOutcome>,
    release: LeaseRelease}
impl PublishedRead {
    pub async fn prepare(metadata: Arc<RedisMetadata>, source: &MooncakeTransport,
        target: &MooncakeTransport, copies: &[PublishedCopy]) -> Result<Self> {
        if copies.is_empty() || copies.len() > 256 {
            return Err(DataFlowError::Invalid("published read batch size".into()));
        }
        let mut expected: Vec<(PageIdentity, PublishedReplica)> = Vec::new();
        let mut sources: HashMap<(PageIdentity, Arc<str>), usize> = HashMap::new();
        for copy in copies {
            let row = PublishedReplica::from_allocation(&copy.source_key, &copy.source)?;
            let identity = (copy.page.clone(), row.id.clone());
            if let Some(index) = sources.get(&identity) {
                if expected[*index].1 != row {
                    return Err(DataFlowError::Invalid("one read batch contains conflicting source descriptors".into()));
                }
            } else {
                sources.insert(identity, expected.len());
                expected.push((copy.page.clone(), row));
            }
        }
        // Fan-out shares a single source lease but retains every native target
        // span. Distinct requests still need their own PublishedRead ownership.
        let physical = copies.iter().map(|copy| (copy.source.clone(), copy.target.clone())).collect::<Vec<_>>();
        // These pins validate physical capabilities and prevent reuse throughout
        // Redis acquisition. Failure here cannot create a remote reader lock.
        let io = target.prepare_registered_read(source, &physical)?;
        let lease = metadata.acquire_batch_for(&expected,
            crate::global_param::metadata::redis::LeaseOrigin::PublishedRead).await?;
        Ok(Self { io, metadata, lease, outcome: None, release: LeaseRelease::Held })
    }
    pub fn submit(&mut self) { self.io.submit(); }
    pub fn cancel(&mut self) { self.io.cancel(); }
    /// Native polling only: never waits on Redis from the IO completion lane.
    /// Ready is a physical result, NOT metadata release or destination publish.
    pub fn poll(&mut self) -> Poll<ReadOutcome> {
        let outcome = self.io.poll();
        if let Poll::Ready(value) = &outcome { self.outcome = Some(value.clone()); }
        outcome
    }
    pub fn lease_release(&self) -> &LeaseRelease { &self.release }
    fn require_fenced(&self) -> Result<()> {
        match &self.outcome {
            None => Err(DataFlowError::Busy("source release requires a polled IO boundary".into())),
            Some(ReadOutcome::Unknown(_)) => Err(DataFlowError::Quarantined("unknown IO retains source leases".into())),
            Some(_) => Ok(())}
    }
    /// Explicit metadata-lane recovery only. Poll/cancel/Drop never trigger it.
    /// This handles release ACK loss, not process recovery or unknown native IO.
    pub async fn reconcile_sources(&mut self) -> Result<()> {
        self.require_fenced()?;
        match &self.release {
            LeaseRelease::Released => return Ok(()),
            LeaseRelease::Held => return Err(DataFlowError::Invalid("source release has not been attempted".into())),
            LeaseRelease::Unconfirmed(_) => ()}
        self.metadata.reconcile_release(&self.lease).await?;
        self.release = LeaseRelease::Released;
        Ok(())
    }
    /// Run on the metadata lane after poll proves Complete/Cancelled/FailedSafe.
    /// A caller cannot claim completion by supplying its own boolean or fence.
    pub async fn release_sources(&mut self) -> Result<()> {
        match &self.release {
            LeaseRelease::Released => return Ok(()),
            LeaseRelease::Unconfirmed(reason) => return Err(DataFlowError::Quarantined(reason.clone())),
            LeaseRelease::Held => ()}
        self.require_fenced()?;
        match self.metadata.release(&self.lease).await {
            Ok(()) => { self.release = LeaseRelease::Released; Ok(()) }
            Err(error) => {
                let reason = format!("source lease release unconfirmed: {error}");
                self.release = LeaseRelease::Unconfirmed(reason.clone());
                Err(DataFlowError::Quarantined(reason))
            }
        }
    }
}
