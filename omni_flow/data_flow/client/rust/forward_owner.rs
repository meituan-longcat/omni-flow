//! Retain one original forward producer through preparation and retirement.
//! The lane is the existing guard's serialization boundary; MM alone confirms
//! physical completion. No Python types or callbacks occur in this owner.
use super::{
    kv_sequence::{self, ForwardPurpose, KvLease, KvProducer},
    RpcClient,
};
use crate::types::{DataFlowError, Result};
use omni_native_runtime::io::StateMutex;
use serde_json::Value;
use parking_lot::Mutex;
use std::sync::{Arc, OnceLock};

#[derive(Clone)]
pub enum Lease {
    Kv(Arc<KvLease>),
}
#[derive(Clone)]
pub enum Producer {
    Kv(KvProducer),
}
impl Lease {
    pub async fn check_open(&self) -> Result<()> {
        match self {
            Self::Kv(lease) => lease.check(),
        }
    }
    /// Reconstruct only a handle to the original producer. The existing lease
    /// validates its allocation and writer scope; this grants no new authority.
    pub async fn import_producer(&self, ticket: &str) -> Result<Producer> {
        match self {
            Self::Kv(lease) => Ok(Producer::Kv(
                lease.import_producer(serde_json::from_str(ticket)?)?,
            )),
        }
    }
    pub fn owns(&self, producer: &Producer) -> bool {
        match (self, producer) {
            (Self::Kv(lease), Producer::Kv(producer)) => lease.same_allocation(&producer.lease),
        }
    }
}
impl Producer {
    /// Cancel through the original request and join its real producer fence.
    pub async fn cancel_and_drain(&self) -> Result<()> {
        match self {
            Self::Kv(producer) => producer.cancel_and_drain().await,
        }
    }
    pub fn capabilities(&self) -> &[Value] {
        match self {
            Self::Kv(value) => &value.capabilities,
        }
    }
    pub fn ticket_json(&self) -> Result<String> {
        Ok(match self {
            Self::Kv(value) => serde_json::to_string(&value.ticket())?,
        })
    }
    pub fn ticket_value(&self) -> Result<Value> {
        Ok(match self {
            Self::Kv(value) => serde_json::to_value(value.ticket())?,
        })
    }
    pub fn ticket_value_without_plan(&self) -> Result<Value> {
        Ok(match self {
            Self::Kv(value) => serde_json::to_value(value.ticket_without_plan())?,
        })
    }
}
#[derive(Clone, Copy, PartialEq)]
enum PrivateRetirement { Unselected, Pending, Sealed }
struct State {
    private_retirement: PrivateRetirement,
    closing: bool,
    closed: bool,
}
struct Inner {
    client: Arc<RpcClient>,
    lease: Lease,
    slots: Vec<u32>,
    pool: String,
    lane: StateMutex<()>,
    // The lane serializes all IO. Snapshots only read immutable data set
    // under that lane. Retirement flags never span IO or invoke callbacks.
    producer: OnceLock<Producer>,
    completion_templates: OnceLock<String>,
    state: Mutex<State>,
}
pub struct ProducerGuard {
    inner: Arc<Inner>,
}
impl Clone for ProducerGuard {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl ProducerGuard {
    pub fn new(client: Arc<RpcClient>, lease: Lease, slots: Vec<u32>, pool: String) -> Self {
        Self {
            inner: Arc::new(Inner {
                client,
                lease,
                slots,
                pool,
                lane: StateMutex::new(()),
                producer: OnceLock::new(),
                completion_templates: OnceLock::new(),
                state: Mutex::new(State {
                    private_retirement: PrivateRetirement::Unselected,
                    closing: false,
                    closed: false,
                }),
            }),
        }
    }
    pub fn uses_lease(&self, lease:&Lease)->bool {
        match (&self.inner.lease,lease) {
            (Lease::Kv(original),Lease::Kv(other))=>original.same_allocation(other),
        }
    }
    pub fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
    pub fn closed(&self) -> bool {
        self.inner.state.lock().closed
    }
    pub fn producer(&self) -> Result<Producer> {
        self.inner
            .producer
            .get()
            .cloned()
            .ok_or_else(|| DataFlowError::Stale("forward producer not prepared".into()))
    }
    /// Snapshot one prepared producer and its original lease under the same
    /// guard lane as prepare/close. No SDK projection or Python callback.
    pub async fn handoff(&self)->Result<(String,String,String)> {
        let _lane=self.inner.lane.lock_async().await;
        {
            let state=self.inner.state.lock();
            if state.closing || state.closed {
                return Err(DataFlowError::Stale("forward producer retirement already started".into()));
            }
        }
        let producer=self.producer()?;
        let authority=match &self.inner.lease {
            Lease::Kv(lease)=>serde_json::to_string(&lease.export_forward_view()?)?,
        };
        Ok((authority,producer.ticket_json()?,serde_json::to_string(producer.capabilities())?))
    }
/// Reserve one fresh child on the original master for this invocation's
/// final suffix. Send this exact plan to every physical participant.
pub async fn plan_context_completion(&self,slots:Vec<u32>)->Result<super::publication::PublicationPlan> {
    let _lane=self.inner.lane.lock_async().await;
    {let state=self.inner.state.lock();
        if state.closing || state.closed {return Err(DataFlowError::Stale("writer retirement already started".into()));}
    }
    validate_context_completion_slots(&self.inner.slots,&slots)?;
    let parent=self.producer()?;
    let operation=match &parent {Producer::Kv(value)=>value.operation};
    let plan=match &self.inner.lease {
        Lease::Kv(lease)=>lease.plan_publication_for_pool(slots,&self.inner.pool,operation)?.publication_plan,
    };
    let mut plan=plan.ok_or_else(||DataFlowError::Invalid("original final publication plan absent".into()))?;
    // Original planners may own a delegated local ID range. This final
    // controller plan explicitly obtains its fresh ID from the master.
    plan.producer_operation=self.inner.client.next_operation_id(plan.request)?;
    // A retained writer's lease can belong to an earlier activation. The
    // final-publication endpoint binds this child to its explicit current
    // context, after validating the physically completed activation.
    plan.publication_context=None;
    plan.check()?;
    Ok(plan)
}
    /// Plan once on the original master; repeated held activations reuse the
    /// same identities. Reserving IDs performs no MM allocation or submission.
    pub async fn completion_templates(&self)->Result<String> {
        let _lane=self.inner.lane.lock_async().await;
        {let state=self.inner.state.lock();
            if state.closing || state.closed {return Err(DataFlowError::Stale("writer retirement already started".into()));}
        }
        if let Some(templates) = self.inner.completion_templates.get() { return Ok(templates.clone()); }
        let parent = self.producer()?;
        let operation=match &parent {Producer::Kv(value)=>value.operation};
        let mut templates=Vec::new();
        for (index,slots) in self.inner.slots.chunks(256).enumerate() {
            let producer=match &self.inner.lease {
                Lease::Kv(lease)=>Producer::Kv(lease.plan_publication_for_pool(slots.to_vec(),&self.inner.pool,operation)?),
            };
            let mut plan=match &producer {Producer::Kv(value)=>value.publication_plan.clone()}
                .ok_or_else(||DataFlowError::Invalid("completion template plan absent".into()))?;
            let operation_base=self.inner.client.reserve_request_operation_ids(plan.request,(slots.len() as u64)*256)?;
            let canonical_slots=match &producer {
                Producer::Kv(value)=>value.canonical_slots()?,
            };
            let ticket=producer.ticket_value_without_plan()?;
            let rank_stripes = match &self.inner.lease {
                Lease::Kv(lease) => lease.rank_stripes_for_plan(&plan.ranks),
            };
            let shared_indices=if rank_stripes.is_none()
                && plan.ranks.len()>1
                && !plan.ranks[0].indices.is_empty()
                && plan.ranks[1..].iter().all(|rank|rank.indices==plan.ranks[0].indices)
            {
                let indices=std::mem::take(&mut plan.ranks[0].indices);
                for rank in &mut plan.ranks[1..] {rank.indices.clear();}
                Some(indices)
            } else {None};
            templates.push(super::publication::CompletionTemplate {first:index*256,operation_base,canonical_slots,
                ticket,plan,shared_indices,rank_stripes});
        }
        // Keep the immutable wire projection on its original writer. Passing
        // text avoids rebuilding/cloning its nested plan on every activation.
        let templates=serde_json::to_string(&templates)?;
        self.inner.completion_templates.set(templates.clone()).map_err(|_|
            DataFlowError::Invalid("completion templates already set under writer lane".into()))?;
        Ok(templates)
    }
    pub async fn prepare(&self) -> Result<()> {
        let owner = &self.inner;
        let _lane = owner.lane.lock_async().await;
        {
            let state = owner.state.lock();
            if state.closing || state.closed {
                return Err(DataFlowError::Stale("forward producer retirement already started".into()));
            }
            if owner.producer.get().is_some() {
                return Ok(());
            }
        }
        let producer = match &owner.lease {
            Lease::Kv(lease) => Producer::Kv(
                lease
                    .begin_forward_for_pool_async(
                        owner.slots.clone(),
                        &owner.pool,
                        ForwardPurpose::Request,
                    )
                    .await?,
            ),
        };
        owner.producer.set(producer).map_err(|_|
            DataFlowError::Invalid("producer already set under writer lane".into()))?;
        Ok(())
    }
    async fn close_locked(&self, cancel: bool) -> Result<()> {
        let private_retirement = {
            let mut state = self.inner.state.lock();
            if state.closed {
                return Ok(());
            }
            // Freeze the retirement choice before the first physical IO wait.
            // A concurrent completion callback must not change the snapshot.
            state.closing = true;
            state.private_retirement
        };
        let producer = self.inner.producer.get();
        let mut already_retired = false;
        if private_retirement == PrivateRetirement::Pending && !cancel {
            if let Some(producer) = producer {
                already_retired = match producer {
                    Producer::Kv(value) => value.finish_private_and_retire_async().await?,
                };
            }
            // Keep a successful seal across an interrupted physical drain.
            self.inner.state.lock().private_retirement = PrivateRetirement::Sealed;
        }
        let caps = producer.map(|producer| producer.capabilities().to_vec());
        if !already_retired {
            if let Some(caps) = caps {
                kv_sequence::drain_forward_producer_async(&self.inner.client, &caps, cancel).await?;
            }
        }
        self.inner.state.lock().closed = true;
        Ok(())
    }
    pub async fn close(&self, cancel: bool) -> Result<()> {
        let _lane = self.inner.lane.lock_async().await;
        self.close_locked(cancel).await
    }
    /// Renew a suffix only after the original writer's physical retirement.
    /// Keep its original client/lease/pool; an SDK projection cannot substitute
    /// another allocation or enlarge the writable slot range.
    pub async fn successor(&self, expected: &[u32], skip: usize) -> Result<Option<Self>> {
        let _lane = self.inner.lane.lock_async().await;
        if !self.inner.state.lock().closed {
            return Err(DataFlowError::Busy("writer successor requires retired producer".into()));
        }
        if expected != self.inner.slots {
            return Err(DataFlowError::Invalid("writer successor slot projection changed".into()));
        }
        self.inner.lease.check_open().await?;
        if skip >= expected.len() { return Ok(None); }
        Ok(Some(Self::new(self.inner.client.clone(), self.inner.lease.clone(),
            expected[skip..].to_vec(), self.inner.pool.clone())))
    }
    /// Record a completion choice on the original guard, without MM IO.
    /// The caller closes it only after child publications have settled.
    /// A wire receipt cannot select a different allocation/writer.
    pub fn defer_private_retirement(&self, ticket: &str) -> Result<bool> {
        let expected: Value = serde_json::from_str(ticket)?;
        let producer = self.inner.producer.get()
            .ok_or_else(|| DataFlowError::Stale("forward producer not prepared".into()))?;
        if serde_json::from_str::<Value>(&producer.ticket_json()?)? != expected {
            return Ok(false);
        }
        let mut state = self.inner.state.lock();
        if state.closed {
            return Err(DataFlowError::Stale("forward producer already closed".into()));
        }
        if state.private_retirement == PrivateRetirement::Unselected {
            if state.closing {
                return Err(DataFlowError::Stale("forward producer retirement already started".into()));
            }
            state.private_retirement = PrivateRetirement::Pending;
        }
        Ok(true)
    }
    pub async fn retire_private(&self) -> Result<()> {
        let _lane = self.inner.lane.lock_async().await;
        {
            let mut state = self.inner.state.lock();
            if state.closed { return Ok(()); }
            if state.private_retirement == PrivateRetirement::Unselected {
                if state.closing {
                    return Err(DataFlowError::Stale("forward producer retirement already started".into()));
                }
                state.private_retirement = PrivateRetirement::Pending;
            }
        }
        self.close_locked(false).await
    }
}

fn validate_context_completion_slots(original:&[u32],selected:&[u32])->Result<()> {
    if selected.is_empty() || selected.len()>256 || selected.iter().collect::<std::collections::BTreeSet<_>>().len()!=selected.len()
        || selected.iter().any(|slot|!original.contains(slot)) {
        return Err(DataFlowError::Invalid("final publication slots differ from original writer".into()));
    }
    Ok(())
}
#[cfg(test)]
mod context_completion_tests {
    use super::*;
    #[test]
    fn final_suffix_cannot_acquire_another_writer_or_repeat_a_slot() {
        validate_context_completion_slots(&[8,3,11],&[3,11]).unwrap();
        assert!(validate_context_completion_slots(&[8,3,11],&[3,12]).is_err());
        assert!(validate_context_completion_slots(&[8,3,11],&[3,3]).is_err());
        assert!(validate_context_completion_slots(&[8,3,11],&[]).is_err());
        let slots=(0..257).collect::<Vec<_>>();
        assert!(validate_context_completion_slots(&slots,&slots).is_err());
    }
}
