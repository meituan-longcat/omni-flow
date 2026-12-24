//! Native publication ordering/error authority shared by every lease of a writer.
use std::{collections::HashMap, future::Future, sync::Arc};
use parking_lot::Mutex;
use omni_native_runtime::{io::ordered::OrderedLane, promise::Promise};
use crate::types::{DataFlowError, Result};

pub struct PublicationWriter<E=DataFlowError> {
    lane: Arc<OrderedLane>,
    failure: Mutex<Option<Arc<E>>>,
}
impl<E:Send+Sync+'static> PublicationWriter<E> {
    pub fn new() -> Result<Arc<Self>> {
        Ok(Arc::new(Self { lane:OrderedLane::new(256)?, failure:Mutex::new(None) }))
    }
    pub fn submit<T, F>(self:&Arc<Self>, operation:F) -> Result<Promise<std::result::Result<T,Arc<E>>>>
    where T:Send+'static, F:Future<Output=std::result::Result<T,E>>+Send+'static {
        self.submit_with_discard(operation, |operation| operation, |_| async { Ok(()) })
    }
    /// Accepted jobs can already retain source IO before publication starts.
    /// A poisoned predecessor forbids their mutation, but does not make their
    /// sources physically complete. Discard runs in the same ordered lane and
    /// must join those sources before this job's receipt resolves.
    /// Rejected admission still belongs to the caller's capture/error owner.
    pub fn submit_with_discard<W,T,Run,RunFuture,Discard,DiscardFuture>(
        self:&Arc<Self>, work:W, run:Run, discard:Discard,
    ) -> Result<Promise<std::result::Result<T,Arc<E>>>>
    where
        W:Send+'static, T:Send+'static,
        Run:FnOnce(W)->RunFuture+Send+'static,
        RunFuture:Future<Output=std::result::Result<T,E>>+Send+'static,
        Discard:FnOnce(W)->DiscardFuture+Send+'static,
        DiscardFuture:Future<Output=std::result::Result<(),E>>+Send+'static,
    {
        let writer=self.clone();
        self.lane.submit(async move {
            let failed=writer.failure.lock().clone();
            let result=match failed {
                Some(original)=>match discard(work).await {
                    Ok(())=>Err(original),
                    // Physical cleanup uncertainty must not be hidden by an
                    // earlier validation error. The original failure remains
                    // retained in the predecessor's own completion receipt.
                    Err(error)=>Err(Arc::new(error)),
                },
                None=>run(work).await.map_err(Arc::new),
            };
            if let Err(error)=&result { *writer.failure.lock()=Some(error.clone()); }
            result
        }).map_err(|error|if error.kind()==std::io::ErrorKind::WouldBlock {DataFlowError::Busy(error.to_string())} else {DataFlowError::Io(error)})
    }

}
/// One registry per provider; identity is only an ordering/ownership key, never
/// an optimization selector. Explicit retirement preserves sticky errors across
/// lease replacement and prevents an old request from poisoning a later one.
pub struct PublicationWriters<E=DataFlowError> {
    pid:u32,
    writers:Mutex<HashMap<(String,String),Arc<PublicationWriter<E>>>>,
}
impl<E> Default for PublicationWriters<E> {
    fn default()->Self { Self {pid:std::process::id(),writers:Mutex::new(HashMap::new())} }
}
impl<E:Send+Sync+'static> PublicationWriters<E> {
    fn check(&self)->Result<()> {
        if self.pid!=std::process::id() {return Err(DataFlowError::Stale("publication registry inherited across fork".into()));}
        Ok(())
    }
    pub fn writer(&self,request:&str,session:&str)->Result<Arc<PublicationWriter<E>>> {
        self.check()?;
        if request.is_empty() || session.is_empty() || request.len()>1024 || session.len()>1024 || request.contains('\0') || session.contains('\0') {
            return Err(DataFlowError::Invalid("publication writer identity".into()));
        }
        let mut writers=self.writers.lock();
        let key=(request.into(),session.into());
        if let Some(writer)=writers.get(&key) {return Ok(writer.clone());}
        if writers.len()>=65536 {return Err(DataFlowError::Exhausted("publication writer registry".into()));}
        let writer=PublicationWriter::new()?;
        writers.insert(key,writer.clone());
        Ok(writer)
    }
    pub fn release(&self,request:&str,session:&str)->Result<()> {
        self.check()?;
        let key=(request.into(),session.into());
        let removed={
            let mut writers=self.writers.lock();
            if let Some(writer)=writers.get(&key) {
                if !writer.lane.idle() {return Err(DataFlowError::Busy("publication submissions have not drained".into()));}
                writer.lane.close();
            }
            writers.remove(&key)
        };
        drop(removed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize,Ordering};
    #[test]
    fn skipped_publication_joins_its_source_before_receipt_and_retirement() {
        let registry=PublicationWriters::default();
        let writer=registry.writer("request","session").unwrap();
        let original=writer.submit(async {Err::<(),_>(DataFlowError::Invalid("prior failure".into()))}).unwrap();
        let original=original.blocking_wait().unwrap().unwrap_err();
        let (entered,entry)=omni_native_runtime::promise::promise();
        let (release,pending)=omni_native_runtime::promise::promise();
        let ran=Arc::new(AtomicUsize::new(0));
        let invoked=ran.clone();
        let skipped=writer.submit_with_discard(pending,
            move |_| async move {invoked.fetch_add(1,Ordering::SeqCst);Ok(())},
            move |source| async move {entered.resolve(());source.await;Ok(())},
        ).unwrap();
        entry.blocking_wait().unwrap();
        assert!(!skipped.is_ready());
        assert!(registry.release("request","session").is_err());
        release.resolve(());
        let failure=skipped.blocking_wait().unwrap().unwrap_err();
        assert!(Arc::ptr_eq(&original,&failure));
        assert_eq!(ran.load(Ordering::SeqCst),0);
        registry.release("request","session").unwrap();
    }
    #[test]
    fn skipped_source_failure_is_not_hidden_and_later_sources_still_drain() {
        let registry=PublicationWriters::default();
        let writer=registry.writer("request","session").unwrap();
        let original=writer.submit(async {Err::<(),_>(DataFlowError::Invalid("prior failure".into()))}).unwrap();
        original.blocking_wait().unwrap().unwrap_err();
        let failed=writer.submit_with_discard((),
            |_| async {panic!("failed writer must never publish");#[allow(unreachable_code)] Ok(())},
            |_| async {Err(DataFlowError::Quarantined("unknown source fence".into()))},
        ).unwrap();
        let drained=Arc::new(AtomicUsize::new(0));
        let counter=drained.clone();
        let later=writer.submit_with_discard((),
            |_| async {panic!("failed writer must never publish");#[allow(unreachable_code)] Ok(())},
            move |_| async move {counter.fetch_add(1,Ordering::SeqCst);Ok(())},
        ).unwrap();
        let failed=failed.blocking_wait().unwrap().unwrap_err();
        assert!(matches!(&*failed,DataFlowError::Quarantined(_)));
        assert!(Arc::ptr_eq(&failed,&later.blocking_wait().unwrap().unwrap_err()));
        assert_eq!(drained.load(Ordering::SeqCst),1);
        registry.release("request","session").unwrap();
    }
    #[test]
    fn failure_is_ordered_and_sticky_across_lease_replacement_until_retirement() {
        let registry=PublicationWriters::default();
        let first=registry.writer("request","session").unwrap();
        let replacement=registry.writer("request","session").unwrap();
        assert!(Arc::ptr_eq(&first,&replacement));
        let (release,pending)=omni_native_runtime::promise::promise();
        let completed=Arc::new(AtomicUsize::new(0));
        let counter=completed.clone();
        let prior=first.submit(async move {pending.await;counter.fetch_add(1,Ordering::SeqCst);Ok(1)}).unwrap();
        let invalid=replacement.submit(async {Err::<usize,_>(DataFlowError::Invalid("invalid proof".into()))}).unwrap();
        let counter=completed.clone();
        let later=replacement.submit(async move {counter.fetch_add(100,Ordering::SeqCst);Ok(2)}).unwrap();
        assert!(registry.release("request","session").is_err());
        assert!(!invalid.is_ready());
        release.resolve(());
        assert_eq!(prior.blocking_wait().unwrap().unwrap(),1);
        assert!(matches!(&*invalid.blocking_wait().unwrap().unwrap_err(),DataFlowError::Invalid(message) if message=="invalid proof"));
        assert!(later.blocking_wait().unwrap().is_err());
        assert_eq!(completed.load(Ordering::SeqCst),1);
        registry.release("request","session").unwrap();
        assert!(first.submit(async {Ok(3)}).is_err());
        let next=registry.writer("request","session").unwrap();
        assert_eq!(next.submit(async {Ok(4)}).unwrap().blocking_wait().unwrap().unwrap(),4);
        registry.release("request","session").unwrap();
    }
}

/// Immutable admission command for one reserved publication child. This is a
/// plan, not a completion proof or resource owner. All imports submit the exact
/// original operation through the daemon's existing replay/ownership ledger.
#[derive(Clone,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationPlan {
    pub owner:crate::lifecycle::OwnerToken,
    pub request:u64,
    pub producer_operation:u64,
    pub allocation_operation:u64,
    pub parent_operation:u64,
    pub ranks:Vec<crate::global_param::request_refs::RankSelection>,
    pub request_staging:bool,
    /// Per-call original context. Reusable completion templates clear this;
    /// mounted calls bind their current activation explicitly at submission.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub publication_context:Option<crate::global_param::transfers::PublicationContextLane>,
}
impl PublicationPlan {
    pub fn check(&self)->Result<()> {
        let unique=self.ranks.iter().map(|rank|rank.participant).collect::<std::collections::BTreeSet<_>>();
        if self.request==0 || self.producer_operation==0 || self.parent_operation==0
            || self.allocation_operation==0 || self.parent_operation==self.producer_operation
            || self.ranks.is_empty() || self.ranks.len()>crate::types::MAX_MODEL_COMPONENTS
            || unique.len()!=self.ranks.len() || self.ranks.iter().all(|rank|rank.indices.is_empty())
            || self.ranks.iter().map(|rank|rank.indices.len()).sum::<usize>()>65536
            || self.ranks.iter().any(|rank|
                rank.indices.len()>256
                || rank.indices.iter().collect::<std::collections::BTreeSet<_>>().len()!=rank.indices.len()) {
            return Err(DataFlowError::Invalid("planned publication scope or geometry".into()));
        }
        if self.publication_context.is_some_and(|context|context.owner!=self.owner || context.request!=self.request) {
            return Err(DataFlowError::Invalid("planned publication context identity".into()));
        }
        Ok(())
    }
    pub fn check_identity(&self,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,allocation:u64)->Result<()> {
        self.check()?;
        if (self.owner,self.request,self.producer_operation,self.allocation_operation)!=(owner,request,operation,allocation) {
            return Err(DataFlowError::Invalid("planned publication differs from original producer".into()));
        }
        Ok(())
    }
    fn command(&self)->Result<serde_json::Value> {
        self.check()?;
        let mut body=serde_json::to_value(self)?;
        body["operation"]=serde_json::json!("submit_publication_fence_v1");
        Ok(body)
    }
    /// Confirm that an admitted child whose attachment was rejected has drained.
    pub async fn confirm_cancellation(&self,client:&super::RpcClient)->Result<()> {
        loop {
            let mut reply=client.observe_operations_projection_async(self.owner,self.request,&[self.producer_operation],true).await?;
            match super::operations::operation_status(&mut reply,self.producer_operation) {
                Ok(std::task::Poll::Pending)=>continue,
                Err(DataFlowError::Cancelled)=>return Ok(()),
                Err(failure)=>return Err(failure),
                Ok(std::task::Poll::Ready(_))=>return Err(DataFlowError::Invalid("cancelled attachment lacks a cancelled publication receipt".into())),
            }
        }
    }
    pub async fn submit(&self,client:&super::RpcClient)->Result<()> {
        self.submit_with_context(client,None).await
    }
    /// Register affiliation with the original MM request ledger in the same
    /// admission as the publication producer. This is not a completion proof.
    pub async fn submit_with_context(&self,client:&super::RpcClient,
        context:Option<crate::global_param::transfers::PublicationContextLane>)->Result<()> {
        let _=self.submit_with_context_and_participants(client,context,false).await?;
        Ok(())
    }
    /// Register affiliation with the original MM request ledger in the same
    /// admission as the publication producer. When `joined_completion` is true,
    /// MM coalesces all components on the same rank/device onto one physical
    /// completion channel and returns the exact physical participants to attach.
    pub async fn submit_with_context_and_participants(&self,client:&super::RpcClient,
        context:Option<crate::global_param::transfers::PublicationContextLane>,
        joined_completion:bool)->Result<Option<Vec<crate::global_param::request_refs::RankComponent>>> {
        let mut body=self.command()?;
        if joined_completion {
            body["joined_completion"]=serde_json::json!(true);
        }
        if self.publication_context.zip(context).is_some_and(|(bound,current)|bound!=current) {
            return Err(DataFlowError::Invalid("publication changed its bound invocation context".into()));
        }
        if let Some(context)=context.or(self.publication_context) {
            if context.owner!=self.owner || context.request!=self.request {
                return Err(DataFlowError::Invalid("publication context differs from original producer owner/request".into()));
            }
            body["publication_context"]=serde_json::to_value(context)?;
        }
        let reply=client.call_async(serde_json::json!({"method":"transfer","request":body})).await?;
        if joined_completion {
            let participants:Vec<crate::global_param::request_refs::RankComponent>=
                serde_json::from_value(reply["participants"].clone())?;
            if participants.is_empty() {
                return Err(DataFlowError::Invalid("joined publication fence returned empty participants".into()));
            }
            Ok(Some(participants))
        } else {
            Ok(None)
        }
    }

}

#[cfg(test)]
mod plan_tests {
    use super::*;
    #[test]
    fn planned_publication_wire_preserves_empty_members_and_order() {
        use crate::global_param::request_refs::{RankSelection,RankComponent};
        let plan=PublicationPlan {owner:crate::lifecycle::OwnerToken {epoch:1,id:2},request:3,
            producer_operation:6,allocation_operation:4,parent_operation:5,request_staging:false,publication_context:None,
            ranks:vec![RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:vec![]},
                RankSelection {participant:RankComponent {rank:1,component:0},branch:1,indices:vec![3,1]}]};
        let command=plan.command().unwrap();
        let parsed:crate::service::transfers::TransferRequest=serde_json::from_value(command).unwrap();
        match parsed {
            crate::service::transfers::TransferRequest::SubmitPublicationFenceV1 {ranks,parent_operation,request_staging,..}=>{
                assert_eq!(parent_operation,5);assert!(!request_staging);
                assert!(ranks[0].indices.is_empty());assert_eq!(ranks[1].indices,vec![3,1]);
            },_=>panic!("wrong publication command"),
        }
        let restored:PublicationPlan=serde_json::from_value(serde_json::to_value(&plan).unwrap()).unwrap();
        restored.check_identity(plan.owner,3,6,4).unwrap();
        assert!(restored.check_identity(plan.owner,3,6,99).is_err());
    }
}

/// Master-issued operation identities and geometry for one bounded writer span.
/// Workers select a completed subrange locally; MM still validates every child
/// against the original parent and joins all physical participants.
#[derive(Clone,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionTemplate {
    pub first: usize,
    pub operation_base: u64,
    pub canonical_slots: Vec<u32>,
    pub ticket: serde_json::Value,
    pub plan: PublicationPlan,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub shared_indices: Option<Vec<usize>>,
    /// Optional per-rank periodic page ownership (`PageStripe`), parallel to
    /// `plan.ranks`, when token pages are striped across DCP ranks. Each rank's
    /// `indices` then holds only its owned subset in ascending order, and
    /// `select_geometry(first, stop)` slices by ownership of global canonical
    /// slot `canonical_slots[pos]`.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub rank_stripes: Option<Vec<crate::service::models::PageStripe>>,
}
impl CompletionTemplate {
    pub fn check(&self)->Result<()> {
        if let Some(stripes) = &self.rank_stripes {
            if stripes.len() != self.plan.ranks.len() || self.shared_indices.is_some() {
                return Err(DataFlowError::Invalid("striped completion template geometry".into()));
            }
            for stripe in stripes {
                stripe.validate()?;
            }
            return self.plan.check();
        }
        if let Some(shared)=&self.shared_indices {
            let unique=self.plan.ranks.iter().map(|rank|rank.participant).collect::<std::collections::BTreeSet<_>>();
            let unique_indices=shared.iter().copied().collect::<std::collections::BTreeSet<_>>();
            if self.plan.request==0 || self.plan.producer_operation==0 || self.plan.parent_operation==0
                || self.plan.allocation_operation==0 || self.plan.parent_operation==self.plan.producer_operation
                || self.plan.ranks.is_empty() || self.plan.ranks.len()>crate::types::MAX_MODEL_COMPONENTS
                || unique.len()!=self.plan.ranks.len()
                || shared.is_empty() || shared.len()>256 || unique_indices.len()!=shared.len()
                || self.plan.ranks.len().saturating_mul(shared.len())>65536
                || self.plan.ranks.iter().any(|rank|!rank.indices.is_empty()) {
                return Err(DataFlowError::Invalid("planned publication scope or geometry".into()));
            }
            if self.plan.publication_context.is_some_and(|context|context.owner!=self.plan.owner || context.request!=self.plan.request) {
                return Err(DataFlowError::Invalid("planned publication context identity".into()));
            }
            return Ok(());
        }
        self.plan.check()
    }
    fn select_geometry(&self, first:usize, stop:usize)->Result<(PublicationPlan,usize,usize)> {
        self.check()?;
        let source=self.ticket["slots"].as_array().ok_or_else(||DataFlowError::Invalid("completion template slots".into()))?;
        let start=first.checked_sub(self.first).ok_or_else(||DataFlowError::Invalid("completion range precedes template".into()))?;
        let end=stop.checked_sub(self.first).filter(|end|*end>start && *end<=source.len())
            .ok_or_else(||DataFlowError::Invalid("completion range outside template".into()))?;
        if source.len()>256 || self.canonical_slots.len()!=source.len() {
            return Err(DataFlowError::Invalid("completion template component geometry".into()));
        }
        if let Some(shared)=&self.shared_indices {
            if shared.len()!=source.len() {
                return Err(DataFlowError::Invalid("completion template component geometry".into()));
            }
        } else if let Some(stripes) = &self.rank_stripes {
            if stripes.len() != self.plan.ranks.len() {
                return Err(DataFlowError::Invalid("completion template component geometry".into()));
            }
            for (rank, stripe) in self.plan.ranks.iter().zip(stripes) {
                let owned_total = self.canonical_slots.iter().filter(|&&c| stripe.decode_local_slot(c).is_some()).count();
                if rank.indices.len() != owned_total {
                    return Err(DataFlowError::Invalid("striped completion template component geometry".into()));
                }
            }
        } else if self.plan.ranks.iter().any(|rank|!rank.indices.is_empty() && rank.indices.len()!=source.len()) {
            return Err(DataFlowError::Invalid("completion template component geometry".into()));
        }
        let offset=(start as u64)*256+(end-start-1) as u64;
        let operation=self.operation_base.checked_add(offset)
            .ok_or_else(||DataFlowError::Invalid("completion operation overflow".into()))?;
        let mut plan=self.plan.clone();plan.producer_operation=operation;
        // Templates outlive activations; only the actual request mount may
        // affiliate their selected child with a publication context.
        plan.publication_context=None;
        if let Some(shared)=&self.shared_indices {
            let slice=shared[start..end].to_vec();
            for rank in &mut plan.ranks {rank.indices=slice.clone();}
        } else if let Some(stripes) = &self.rank_stripes {
            for (rank, stripe) in plan.ranks.iter_mut().zip(stripes) {
                if rank.indices.is_empty() { continue; }
                let mut local_cursor = 0usize;
                let mut selected = Vec::new();
                for (pos, &slot) in self.canonical_slots.iter().enumerate() {
                    if stripe.decode_local_slot(slot).is_some() {
                        if pos >= start && pos < end {
                            selected.push(rank.indices[local_cursor]);
                        }
                        local_cursor += 1;
                    }
                }
                rank.indices = selected;
            }
        } else {
            for rank in &mut plan.ranks {
                if !rank.indices.is_empty() {rank.indices=rank.indices[start..end].to_vec();}
            }
        }
        plan.check()?;
        if self.ticket.get("canonical_slots").and_then(serde_json::Value::as_array).is_some_and(|values|values.len()!=source.len()) {
            return Err(DataFlowError::Invalid("completion canonical slot coverage".into()));
        }
        Ok((plan,start,end))
    }
    pub fn select_descriptor(&self,first:usize,stop:usize)->Result<String> {
        let (plan,_,_)=self.select_geometry(first,stop)?;
        Ok(serde_json::to_string(&plan)?)
    }
    pub fn select(&self,first:usize,stop:usize)->Result<(String,String,Vec<u32>)> {
        use serde_json::{Value,json};
        let (plan,start,end)=self.select_geometry(first,stop)?;
        let operation=plan.producer_operation;
        let source=self.ticket["slots"].as_array().expect("validated completion geometry");
        let mut ticket=self.ticket.clone();
        ticket["operation"]=json!(operation);
        ticket["slots"]=json!(&source[start..end]);
        // History tickets retain canonical coordinates separately; KV tickets
        // reconstruct them through the original allocation on import.
        if let Some(values)=self.ticket.get("canonical_slots").and_then(Value::as_array) {
            if values.len()!=source.len(){return Err(DataFlowError::Invalid("completion canonical slot coverage".into()));}
            ticket["canonical_slots"]=json!(&values[start..end]);
        }
        if let Some(caps)=ticket.get_mut("capabilities").and_then(Value::as_array_mut) {
            for cap in caps {cap["operation"]=json!(operation);}
        }
        ticket["publication_plan"]=serde_json::to_value(&plan)?;
        let slots=self.canonical_slots[start..end].to_vec();
        Ok((serde_json::to_string(&ticket)?,serde_json::to_string(&plan)?,slots))
    }
}

#[cfg(test)]
mod completion_template_tests {
    use super::*;
    use crate::global_param::request_refs::{RankComponent,RankSelection};
    fn template() -> CompletionTemplate {
        let plan=PublicationPlan {owner:crate::lifecycle::OwnerToken {epoch:1,id:2},request:3,
            producer_operation:6,allocation_operation:4,parent_operation:5,request_staging:false,publication_context:None,
            ranks:vec![RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:vec![7,8,9]},
                RankSelection {participant:RankComponent {rank:1,component:0},branch:1,indices:vec![7,8,9]}]};
        CompletionTemplate {first:256,operation_base:1000,canonical_slots:vec![20,21,22],
            ticket:serde_json::json!({"operation":6,"slots":[40,41,42]}),plan,shared_indices:None,rank_stripes:None}
    }
    #[test]
    fn subranges_share_identity_and_keep_physical_and_canonical_slots_distinct() {
        let value=template();
        let mut operations=std::collections::BTreeSet::new();
        for first in 256..259 {for stop in first+1..=259 {
            let (ticket,plan,slots)=value.select(first,stop).unwrap();
            assert_eq!(value.select_descriptor(first,stop).unwrap(),plan);
            assert_eq!((ticket.clone(),plan.clone(),slots.clone()),value.clone().select(first,stop).unwrap());
            let ticket:serde_json::Value=serde_json::from_str(&ticket).unwrap();
            let plan:PublicationPlan=serde_json::from_str(&plan).unwrap();
            assert!(operations.insert(plan.producer_operation));
            assert_eq!(ticket["operation"],plan.producer_operation);
            assert_eq!(ticket["slots"],serde_json::json!((first-216..stop-216).collect::<Vec<_>>()));
            assert_eq!(slots,(first as u32-236..stop as u32-236).collect::<Vec<_>>());
            for rank in plan.ranks {assert_eq!(rank.indices,(first-249..stop-249).collect::<Vec<_>>());}
        }}
        for (first,stop) in [(255,257),(256,256),(256,260),(259,260)] {
            assert!(value.select(first,stop).is_err());
            assert_eq!(value.select(first,stop).unwrap_err().to_string(),value.select_descriptor(first,stop).unwrap_err().to_string());
        }
    }
    #[test]
    fn reusable_template_does_not_replay_an_earlier_activation_context() {
        let mut value=template();
        value.plan.publication_context=Some(crate::global_param::transfers::PublicationContextLane {
            owner:value.plan.owner,request:value.plan.request,context:99,lane:0,
        });
        let (ticket,descriptor,_)=value.select(256,258).unwrap();
        let selected:PublicationPlan=serde_json::from_str(&descriptor).unwrap();
        assert!(selected.publication_context.is_none());
        let ticket:serde_json::Value=serde_json::from_str(&ticket).unwrap();
        assert!(ticket["publication_plan"].get("publication_context").is_none());
        assert_eq!(value.plan.publication_context.unwrap().context,99);
    }
    #[test]
    fn empty_members_and_invalid_geometry_are_preserved_or_rejected() {
        let mut value=template();
        value.plan.ranks[1].indices.clear();
        let (_,plan,_)=value.select(257,259).unwrap();
        assert!(serde_json::from_str::<PublicationPlan>(&plan).unwrap().ranks[1].indices.is_empty());
        assert_eq!(value.select_descriptor(257,259).unwrap(),plan);
        value.canonical_slots.pop();assert!(value.select(256,257).is_err());
        assert!(value.select_descriptor(256,257).is_err());
        let mut value=template();value.operation_base=u64::MAX;
        assert!(value.select(257,258).is_err());
        assert!(value.select_descriptor(257,258).is_err());
        let mut value=template();value.ticket["canonical_slots"]=serde_json::json!([1]);
        assert_eq!(value.select(256,257).unwrap_err().to_string(),value.select_descriptor(256,257).unwrap_err().to_string());
    }
}
