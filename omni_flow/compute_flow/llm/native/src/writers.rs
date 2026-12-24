//! Finalization of the original held writer set. The caller first submits and
//! joins publication; this owner preserves tail/private choice and worker ACKs.
use crate::{
    proofs::{HeldProducer, ProofIndex},
    retirement::Retirement,
};
use omni_flow_data_flow_v2::{
    sdk::forward_owner::{Lease, Producer, ProducerGuard},
    DataFlowError, Result,
};
use omni_native_runtime::io::StateMutex;
use std::sync::Arc;
/// One allocation's original writer geometry. Capture performs no producer IO;
/// preparation remains responsible for registering and retaining each writer.
pub struct Span {
    pub first: usize,
    pub slots: Vec<u32>,
    pub pools: Vec<String>,
    pub resource_group: Option<std::collections::BTreeMap<String, String>>,
    pub publishable: bool,
    pub guard: ProducerGuard,
}
#[derive(serde::Deserialize)]
struct AllocationGroup {
    slots: Vec<u32>,
    components: Vec<AllocationComponent>,
    resource_group: Option<std::collections::BTreeMap<String, String>>,
}
#[derive(serde::Deserialize)]
struct AllocationComponent { pool: String }

pub async fn capture_spans(
    client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    lease: Lease,
    first: usize,
) -> Result<Vec<Span>> {
    let (groups,token_workspace)=match &lease {
        Lease::Kv(kv)=>{
            if !Arc::ptr_eq(&kv.client,&client) {return Err(DataFlowError::Invalid("writer allocation belongs to another client".into()));}
            let workspace=kv.token_workspace_slots();
            (kv.forward_groups()?,workspace)
        },
    };
    let groups:Vec<AllocationGroup>=serde_json::from_value(groups)?;
    groups.into_iter().filter(|group|!group.slots.is_empty()).filter_map(|mut group| {
        let pools: Vec<_> = group.components.into_iter().map(|component|component.pool).collect();
        let pool = match pools.first().filter(|pool| !pool.is_empty()) {
            Some(pool)=>pool,
            None=>return Some(Err(DataFlowError::Invalid("writer allocation has no anchor pool".into()))),
        };
        let publishable = group.resource_group.as_ref().is_none_or(|group|
            group.get("kind").is_some_and(|kind|kind == "token_pages"));
        let all_slots = group.slots.clone();
        if publishable && token_workspace > 0 {
            if token_workspace > group.slots.len() {
                return Some(Err(DataFlowError::Invalid("token workspace exceeds writer span slots".into())));
            }
            let split = group.slots.len() - token_workspace;
            group.slots.truncate(split);
            if group.slots.is_empty() {return None;}
        }
        let first = if publishable { first } else { 0 };
        if first.checked_add(group.slots.len()).is_none() {
            return Some(Err(DataFlowError::Invalid("writer span overflow".into())));
        }
        let guard = ProducerGuard::new(client.clone(), lease.clone(), all_slots, pool.clone());
        Some(Ok(Span {first, slots:group.slots, pools, resource_group:group.resource_group, publishable, guard}))
    }).collect()
}

/// Rewind after Sessions retired every delegated writer. The result borrows
/// the original allocations; creating successors starts no MM producer IO.
pub async fn rewind_spans(spans: Vec<Span>, first: usize)
    -> Result<Vec<(usize, Span)>> {
    for span in &spans {
        if !span.publishable || span.resource_group.as_ref().is_some_and(|group|
            group.get("kind").is_none_or(|kind|kind != "token_pages")) {
            return Err(DataFlowError::Invalid("private tail rewind requires token-page writers".into()));
        }
        span.first.checked_add(span.slots.len()).ok_or_else(||
            DataFlowError::Invalid("writer span overflow".into()))?;
    }
    let mut result=Vec::new();
    for (index,mut span) in spans.into_iter().enumerate() {
        let skip=first.saturating_sub(span.first);
        if let Some(guard)=span.guard.successor(&span.slots,skip).await? {
            span.first+=skip;
            span.slots.drain(..skip);
            span.guard=guard;
            result.push((index,span));
        }
    }
    Ok(result)
}

pub struct Writer {
    first: usize,
    count: usize,
    publishable: bool,
    guard: ProducerGuard,
    retirement: Option<Retirement>,
    completion: Option<HeldProducer>,
}
impl Writer {
    pub fn new(
        first: usize,
        count: usize,
        publishable: bool,
        guard: ProducerGuard,
        lease: Lease,
        retirement: Option<Retirement>,
    ) -> Result<Self> {
        first
            .checked_add(count)
            .ok_or_else(|| DataFlowError::Invalid("writer span overflow".into()))?;
        let completion = if let Some(retirement) = &retirement {
            if !retirement
                .writer
                .as_ref()
                .is_some_and(|writer| writer.guard.same_owner(&guard))
            {
                return Err(DataFlowError::Invalid(
                    "held writer retirement belongs to another guard".into(),
                ));
            }
            let producer = guard.producer()?;
            if !lease.owns(&producer) {
                return Err(DataFlowError::Invalid(
                    "held writer belongs to another lease".into(),
                ));
            }
            Some(HeldProducer::new(lease, producer.ticket_json()?))
        } else {
            None
        };
        Ok(Self {
            first,
            count,
            publishable,
            guard,
            retirement,
            completion,
        })
    }
}
pub struct HeldWriters {
    writers: Vec<Writer>,
    lane: StateMutex<()>,
}
impl HeldWriters {
    pub fn new(writers: Vec<Writer>) -> Self {
        Self {
            writers,
            lane: StateMutex::new(()),
        }
    }
    pub async fn stage_tail(
        &self,
        index: &StateMutex<ProofIndex<Producer>>,
        slots: &[u32],
        offset: usize,
        end: usize,
        page_size: usize,
    ) -> Result<()> {
        if page_size == 0 {
            return Err(DataFlowError::Invalid(
                "invalid held tail boundaries".into(),
            ));
        }
        let _lane = self.lane.lock_async().await;
        let first = offset / page_size;
        let stop = end / page_size + usize::from(end % page_size != 0);
        for writer in &self.writers {
            if !writer.publishable {
                continue;
            }
            let Some(completion) = &writer.completion else {
                continue;
            };
            let start = first.max(writer.first);
            let stop = stop.min(writer.first + writer.count).min(slots.len());
            if start < stop {
                completion
                    .stage_tail(index, slots[start..stop].to_vec())
                    .await?;
            }
        }
        Ok(())
    }
    /// Close the original worker's compute fence after tail submissions have
    /// been accepted, before awaiting publication that depends on that fence.
    pub async fn drain_workers(&self)->std::result::Result<(),Arc<DataFlowError>> {
        let _lane=self.lane.lock_async().await;
        let mut first=None;
        for writer in &self.writers {
            if let Some(retirement)=&writer.retirement {
                if let Err(error)=retirement.run().await {first.get_or_insert(Arc::new(error));}
            }
        }
        first.map_or(Ok(()),Err)
    }
    pub async fn finish(&self, cancel: bool) -> std::result::Result<(), Arc<DataFlowError>> {
        let _lane = self.lane.lock_async().await;
        let mut first = None;
        for writer in &self.writers {
            let result: std::result::Result<(), Arc<DataFlowError>> = async {
                if let Some(retirement) = &writer.retirement {
                    // Establish the scheduler's physical fence before private
                    // completion. Failure must retain this writer, but cannot
                    // skip draining independent siblings below.
                    retirement.run().await?;
                    if !cancel && !writer.guard.closed() {
                        writer
                            .completion
                            .as_ref()
                            .expect("validated completion owner")
                            .finish_private()
                            .await?;
                    }
                    // Never release a writer whose private completion failed.
                    retirement.complete_writer(cancel).await?;
                } else {
                    // No descriptor reached a worker; do not invent a ticket.
                    writer.guard.close(cancel).await?;
                }
                Ok(())
            }.await;
            if let Err(error) = result {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
}
/// A fixed preparation batch retains partial results before any subsequent IO.
/// Session registration remains authoritative; these are references to its
/// canonical retirements, not a parallel resource registry.
pub struct Preparation {
    guards: Vec<ProducerGuard>,
    rpc: crate::control::ControlTransport,
    participants: Option<Vec<u64>>,
    rows: std::sync::Mutex<Vec<(Option<Retirement>, bool)>>,
    lane: StateMutex<()>,
}
impl Preparation {
    pub fn new(
        guards: Vec<ProducerGuard>,
        rpc: impl Into<crate::control::ControlTransport>,
        participants: Option<Vec<u64>>,
    ) -> Self {
        let rows = guards.iter().map(|_| (None, false)).collect();
        Self {
            guards,
            rpc: rpc.into(),
            participants,
            rows: std::sync::Mutex::new(rows),
            lane: StateMutex::new(()),
        }
    }
    pub fn matches<R: Clone + Into<crate::control::ControlTransport>>(&self,rpc:&R,
        participants:&Option<Vec<u64>>,index:usize,guard:&ProducerGuard)->bool {
        self.rpc.same_owner(&rpc.clone().into()) && &self.participants==participants
            && self.guards.get(index).is_some_and(|original|original.same_owner(guard))
    }
    pub fn registered(&self, index: usize) -> Result<bool> {
        self.rows
            .lock()
            .unwrap()
            .get(index)
            .map(|row| row.1)
            .ok_or_else(|| DataFlowError::Invalid("writer preparation index out of bounds".into()))
    }
    pub fn snapshot(&self) -> Vec<(Option<Retirement>, bool)> {
        self.rows.lock().unwrap().clone()
    }
    pub async fn handoffs(&self)->Result<Vec<Option<(String,String,String)>>> {
        let _lane=self.lane.lock_async().await;
        let registered=self.snapshot();
        let mut handoffs=Vec::with_capacity(self.guards.len());
        for (guard,(_,registered)) in self.guards.iter().zip(registered) {
            handoffs.push(if registered {Some(guard.handoff().await?)}else{None});
        }
        Ok(handoffs)
    }
    pub async fn prepare<F, Fut>(&self, mut register: F) -> Result<()>
    where
        F: FnMut(Retirement) -> Fut,
        Fut: std::future::Future<Output = Result<Retirement>>,
    {
        let _lane = self.lane.lock_async().await;
        for (index, guard) in self.guards.iter().enumerate() {
            let (retirement, registered) = self.rows.lock().unwrap()[index].clone();
            if registered {
                continue;
            }
            guard.prepare().await?;
            let retirement = match retirement {
                Some(value) => value,
                None => {
                    let value = Retirement::for_writer(
                        self.rpc.clone(),
                        self.participants.clone(),
                        guard.clone(),
                    )?;
                    self.rows.lock().unwrap()[index].0 = Some(value.clone());
                    value
                }
            };
            let canonical = register(retirement).await?;
            self.rows.lock().unwrap()[index] = (Some(canonical), true);
        }
        Ok(())
    }
}
