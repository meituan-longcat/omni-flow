//! One retained batch of delegated prefill receipts. Token callbacks describe
//! submitted positions only; this owner joins the original physical receipts.
use omni_flow_data_flow_v2::{
    sdk::{
        forward_owner::Producer,
        kv_receipt::KvReceipt,
    },
    DataFlowError, Result,
};
use omni_native_runtime::io::StateMutex;
use std::sync::Arc;

fn retain_failure(first:&mut Option<Arc<DataFlowError>>,error:Arc<DataFlowError>) {
    fn severity(error:&DataFlowError)->u8 {match error {DataFlowError::Cancelled=>0,DataFlowError::Quarantined(_)=>2,_=>1}}
    if first.as_ref().is_none_or(|prior|severity(&error)>severity(prior)) {*first=Some(error);}
}

struct Progress {
    receipt: usize,
    verified: usize,
    receipt_done: Vec<bool>,
    cancelled: Option<std::result::Result<(),Arc<DataFlowError>>>,
}

struct PrivateProgress {
    done: bool,
    receipt: Option<KvReceipt>,
}

/// Own private producer completion receipts through retry. In particular,
/// failure of a later producer must not seal an earlier retired producer again.
pub struct PrivateReceipts {
    producers: Vec<Producer>,
    progress: StateMutex<Vec<PrivateProgress>>,
}
impl PrivateReceipts {
    pub fn new(producers: Vec<Producer>) -> Self {
        let progress = producers.iter().map(|_| PrivateProgress {
            done: false,
            receipt: None,
        }).collect();
        Self { producers, progress: StateMutex::new(progress) }
    }
    pub async fn finish(&self, cancelled: bool) -> std::result::Result<(), Arc<DataFlowError>> {
        let mut progress = self.progress.lock_async().await;
        let mut first = None;
        // These are independent original producers. Failure of one producer
        // cannot skip physical completion of its siblings. Keep each receipt
        // across failure; successful siblings must never be sealed again.
        for (producer, row) in self.producers.iter().zip(progress.iter_mut()) {
            if row.done {
                continue;
            }
            let result: std::result::Result<(), Arc<DataFlowError>> = async {
                if cancelled {
                    // Cancellation must join the original producer fence, not
                    // try to seal/publish a request already cancelled in MM.
                    producer.cancel_and_drain().await?;
                    return Ok(());
                }
                if row.receipt.is_none() {
                    row.receipt = Some(match producer {
                        Producer::Kv(producer) => {
                            producer.finish_private_async().await?;
                            KvReceipt::new(
                                producer.lease.clone(),
                                vec![producer.operation],
                                true,
                            )
                        }
                    });
                }
                row.receipt.as_ref().expect("retained receipt").confirm().await?;
                Ok(())
            }.await;
            match result {
                Ok(()) => {
                    row.done = true;
                    row.receipt = None;
                }
                Err(error) => { retain_failure(&mut first,error); }
            }
        }
        first.map_or(Ok(()), Err)
    }

}

pub struct PrefillReceipts {
    receipts: Vec<KvReceipt>,
    submitted_end: usize,
    progress: StateMutex<Progress>,
}

impl PrefillReceipts {
    pub fn new(
        receipts: Vec<KvReceipt>,
        submitted_end: usize,
        verified: usize,
    ) -> Result<Self> {
        Ok(Self {
            receipts,
            submitted_end,
            progress: StateMutex::new(Progress {
                receipt: 0,
                verified,
                receipt_done: Vec::new(),
                cancelled: None,
            }),
        })
    }

    /// The caller retains this batch on error and retries the same owner. Each
    /// successful bounded chunk advances before the next await, so a later
    /// failure cannot replay operations evicted from the lease's ACK cache.
    /// Cancellation of an observer does not cancel the underlying IO owner.
    pub async fn finish(&self) -> std::result::Result<usize, Arc<DataFlowError>> {
        self.finish_from(0).await
    }
    // The caller has joined the original producers and compute input copies.
    // Observe every original submission, but cancellation is not publication
    // and must never advance the verified frontier. Cache all outcomes so a
    // failed sibling cannot replay already-retired operation IDs on retry.
    async fn finish_cancelled(&self)->std::result::Result<(),Arc<DataFlowError>> {
        let mut progress=self.progress.lock_async().await;
        if matches!(progress.cancelled,Some(Ok(()))) {return Ok(());}
        progress.receipt_done.resize(self.receipts.len(),false);
        let mut failure=progress.cancelled.as_ref().and_then(|result|result.as_ref().err()).cloned();
        for (index,receipt) in self.receipts.iter().enumerate().skip(progress.receipt) {
            if progress.receipt_done.get(index)==Some(&true) {continue;}
            match receipt.confirm().await {
                Ok(())=>progress.receipt_done[index]=true,
                Err(error) if matches!(error.as_ref(),DataFlowError::Cancelled)=>progress.receipt_done[index]=true,
                Err(error)=>retain_failure(&mut failure,error),
            }
        }
        let result=failure.map_or(Ok(()),Err);
        // Failed observations retain the original owners and error, but do not
        // skip another attempt to drain unresolved siblings on retry.
        progress.cancelled=Some(result.clone());
        result
    }
    async fn finish_from(&self, verified: usize) -> std::result::Result<usize, Arc<DataFlowError>> {
        let mut progress = self.progress.lock_async().await;
        if let Some(result)=&progress.cancelled {
            return Err(result.as_ref().err().cloned().unwrap_or_else(||Arc::new(DataFlowError::Cancelled)));
        }
        progress.verified = progress.verified.max(verified);
        progress.receipt_done.resize(self.receipts.len(),false);
        let mut failure=None;
        for index in progress.receipt..self.receipts.len() {
            if progress.receipt_done[index] {continue;}
            match self.receipts[index].confirm().await {
                Ok(())=>progress.receipt_done[index]=true,
                Err(error)=>retain_failure(&mut failure,error),
            }
        }
        while progress.receipt<self.receipts.len() && progress.receipt_done[progress.receipt] {progress.receipt+=1;}
        if let Some(error)=failure {return Err(error);}
        if !self.receipts.is_empty() {progress.verified=progress.verified.max(self.submitted_end);}
        Ok(progress.verified)
    }
}
struct LedgerState {
    tickets: std::collections::HashSet<String>,
    pending: std::collections::VecDeque<Arc<PrefillReceipts>>,
    verified: usize,
}
/// Per-bookkeeper receipt retention, not another MM resource owner. Every
/// entry references the original native lease and original completion receipt.
pub struct PrefillLedger {
    allocations:StateMutex<Vec<omni_flow_data_flow_v2::sdk::forward_owner::Lease>>,
    lease: omni_flow_data_flow_v2::sdk::forward_owner::Lease,
    state: StateMutex<LedgerState>,
    drain: StateMutex<()>,
}
impl PrefillLedger {
    pub fn new(
        lease: omni_flow_data_flow_v2::sdk::forward_owner::Lease,
        verified: usize,
    ) -> Self {
        Self {
            allocations:StateMutex::new(vec![lease.clone()]),lease,
            state: StateMutex::new(LedgerState {
                tickets: Default::default(),
                pending: Default::default(),
                verified,
            }),
            drain: StateMutex::new(()),
        }
    }
    pub async fn allocations(&self)->Vec<omni_flow_data_flow_v2::sdk::forward_owner::Lease> {
        self.allocations.lock_async().await.clone()
    }
    pub async fn retain_allocation(&self,lease:omni_flow_data_flow_v2::sdk::forward_owner::Lease)->Result<()> {
        use omni_flow_data_flow_v2::sdk::forward_owner::Lease;
        lease.check_open().await?;
        let mut allocations=self.allocations.lock_async().await;
        match (&self.lease,&lease) {
            (Lease::Kv(root),Lease::Kv(value)) if std::sync::Arc::ptr_eq(&root.client,&value.client) && root.request==value.request=>{
                if !allocations.iter().any(|lease|matches!(lease,Lease::Kv(old) if old.same_allocation(value))) {allocations.push(lease);}
            },
            _=>return Err(DataFlowError::Invalid("prefill allocation belongs to another request".into())),
        }
        Ok(())
    }
    pub fn uses_lease(&self, lease: &omni_flow_data_flow_v2::sdk::forward_owner::Lease) -> bool {
        use omni_flow_data_flow_v2::sdk::forward_owner::Lease;
        match (&self.lease, lease) {
            (Lease::Kv(a), Lease::Kv(b)) => a.same_allocation(b),
        }
    }
    /// Register submission only, without waiting for a publication receipt.
    /// Group KV rank receipts; retain valid predecessors even if a later ticket
    /// fails validation, without claiming that failed callback's new frontier.
    pub async fn stage(
        &self,
        operations: Vec<u64>,
        tickets: Vec<String>,
        submitted_end: usize,
    ) -> Result<()> {
        let allocations=self.allocations().await;
        let mut state = self.state.lock_async().await;
        if !operations.is_empty() {
            return Err(DataFlowError::Invalid(
                "KV prefill requires original producer tickets".into(),
            ));
        }
        let mut fresh = std::collections::HashSet::new();
        let mut receipts = Vec::new();
        for ticket in tickets {
            if state.tickets.contains(&ticket) || fresh.contains(&ticket) {
                continue;
            }
            let producer = match crate::proofs::import_from_leases(&allocations, &ticket).await {
                Ok(Producer::Kv(producer)) => producer,
                Err(error) => {
                    if !receipts.is_empty() {
                        let batch = Arc::new(PrefillReceipts::new(
                            receipts,
                            state.verified,
                            state.verified,
                        )?);
                        state.tickets.extend(fresh);
                        state.pending.push_back(batch);
                    }
                    return Err(error);
                }
            };
            receipts.push(KvReceipt::new(
                producer.lease.clone(),
                vec![producer.operation],
                false,
            ));
            fresh.insert(ticket);
        }
        if !receipts.is_empty() {
            let batch = Arc::new(PrefillReceipts::new(
                receipts,
                submitted_end,
                state.verified,
            )?);
            state.tickets.extend(fresh);
            state.pending.push_back(batch);
        }
        Ok(())
    }
    /// A single drain lane joins each retained batch once. Ingestion may append
    /// while IO is pending. Failed batches stay at the head with their original
    /// observation progress; later batches are still observed, without advancing
    /// the verified frontier across a failed batch. Retry never reseals a producer.
    pub async fn finish(&self) -> std::result::Result<usize, Arc<DataFlowError>> {
        finish_pending(&self.state, &self.drain).await
    }
    /// Requires successful retirement of the original producer guards and
    /// physical join of their input copies. It only settles publications;
    /// unknown IO/failed receipts remain errors and retain this same ledger.
    pub async fn finish_cancelled(&self)->std::result::Result<usize,Arc<DataFlowError>> {
        let _lane=self.drain.lock_async().await;
        let mut visited=0;
        let mut failure=None;
        loop {
            let batches={
                let mut state=self.state.lock_async().await;
                let batches=state.pending.iter().skip(visited).cloned().collect::<Vec<_>>();
                if batches.is_empty() {
                    if let Some(error)=failure {return Err(error);}
                    state.pending.clear();
                    return Ok(state.verified);
                }
                batches
            };
            visited+=batches.len();
            for batch in batches {
                if let Err(error)=batch.finish_cancelled().await {retain_failure(&mut failure,error);}
            }
        }
    }
    pub async fn rewind_verified(&self, target: usize) -> Result<()> {
        let _lane = self.drain.lock_async().await;
        let mut state = self.state.lock_async().await;
        if !state.pending.is_empty() {
            return Err(DataFlowError::Invalid(
                "cannot rewind prefill ledger while batches are pending".into(),
            ));
        }
        state.verified = state.verified.min(target);
        Ok(())
    }
}

#[cfg(test)]
async fn rewind_state(
    state: &StateMutex<LedgerState>,
    drain: &StateMutex<()>,
    target: usize,
) -> Result<()> {
    let _lane = drain.lock_async().await;
    let mut state = state.lock_async().await;
    if !state.pending.is_empty() {
        return Err(DataFlowError::Invalid(
            "cannot rewind prefill ledger while batches are pending".into(),
        ));
    }
    state.verified = state.verified.min(target);
    Ok(())
}

async fn finish_pending(
    state: &StateMutex<LedgerState>,
    drain: &StateMutex<()>,
) -> std::result::Result<usize, Arc<DataFlowError>> {
    let _drain = drain.lock_async().await;
    let mut failure = None;
    let mut retained = 0;
    loop {
        let (batch, verified) = {
            let state = state.lock_async().await;
            match state.pending.get(retained) {
                Some(batch) => (batch.clone(), state.verified),
                None => return failure.map_or(Ok(state.verified), Err),
            }
        };
        match batch.finish_from(verified).await {
            Ok(verified) if failure.is_none() => {
                let retired = {
                    let mut state = state.lock_async().await;
                    state.verified = state.verified.max(verified);
                    state.pending.pop_front()
                };
                drop(retired);
            }
            result => {
                if let Err(error) = result { retain_failure(&mut failure,error); }
                // Keep the failed head and its successors in original order.
                // Successful successors retain their own observation progress;
                // their frontier cannot conceal a gap on the next drain.
                retained += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Resume immediately after the original operation observation: no fake
    // lease, MM ACK, tensor copy or producer authority is fabricated here.
    fn observed(end: usize, verified: usize, cancelled: Option<std::result::Result<(), Arc<DataFlowError>>>) -> Arc<PrefillReceipts> {
        Arc::new(PrefillReceipts {
            receipts: vec![],
            submitted_end: end,
            progress: StateMutex::new(Progress {
                receipt: 0,
                verified,
                receipt_done: Vec::new(),
                cancelled,
            }),
        })
    }
    fn queue(batches: Vec<Arc<PrefillReceipts>>) -> StateMutex<LedgerState> {
        StateMutex::new(LedgerState {
            tickets: Default::default(),
            pending: batches.into(),
            verified: 0,
        })
    }
    #[test]
    fn cancelled_observation_does_not_invent_a_publication_frontier() {
        omni_native_runtime::task::block_on(async {
            let batch=observed(128,64,None);
            batch.finish_cancelled().await.unwrap();
            batch.finish_cancelled().await.unwrap();
            assert_eq!(batch.progress.lock_async().await.verified,64);
            assert!(matches!(batch.finish().await.unwrap_err().as_ref(),DataFlowError::Cancelled));
            let failed=observed(128,64,Some(Err(Arc::new(DataFlowError::Quarantined("lost producer fence".into())))));
            assert!(matches!(failed.finish_cancelled().await.unwrap_err().as_ref(),DataFlowError::Quarantined(_)));
            assert!(matches!(failed.finish().await.unwrap_err().as_ref(),DataFlowError::Quarantined(_)));
        });
    }
    #[test]
    fn failed_head_retains_progress_and_prevents_later_batch_from_masking_error() {
        let failed = observed(128, 64, Some(Err(Arc::new(DataFlowError::Invalid("failed head".into())))));
        let later = observed(256, 256, None);
        let state = queue(vec![observed(64, 64, None), failed.clone(), later.clone()]);
        let lane = StateMutex::new(());
        omni_native_runtime::task::block_on(async {
            for _ in 0..2 {
                assert!(finish_pending(&state, &lane).await.is_err());
                let state = state.lock_async().await;
                assert_eq!(state.verified, 64);
                assert_eq!(state.pending.len(), 2);
                assert!(Arc::ptr_eq(state.pending.front().unwrap(), &failed));
                assert!(Arc::ptr_eq(state.pending.back().unwrap(), &later));
            }
        });
    }
    #[test]
    fn failed_head_still_waits_for_later_batch_observation() {
        use std::{future::Future, task::Poll};
        omni_native_runtime::task::block_on(async {
            let failed = observed(128, 64, Some(Err(Arc::new(DataFlowError::Invalid("failed head".into())))));
            let later = observed(256, 256, None);
            let state = queue(vec![failed.clone(), later.clone()]);
            let lane = StateMutex::new(());
            // Hold the original later batch's observation lane. A failed head
            // must not let finish return before this lane can be joined.
            let held = later.progress.lock_async().await;
            let mut finish = Box::pin(finish_pending(&state, &lane));
            std::future::poll_fn(|cx| {
                assert!(matches!(finish.as_mut().poll(cx), Poll::Pending));
                Poll::Ready(())
            }).await;
            drop(held);
            let error = finish.await.unwrap_err();
            assert!(matches!(error.as_ref(), DataFlowError::Invalid(_)));
            let state = state.lock_async().await;
            assert_eq!(state.verified, 0);
            assert_eq!(state.pending.len(), 2);
            assert!(Arc::ptr_eq(state.pending.front().unwrap(), &failed));
        });
    }
    #[test]
    fn multiple_drainers_share_monotonic_verified_frontier() {
        let state = queue(vec![observed(128, 128, None), observed(64, 64, None)]);
        let lane = StateMutex::new(());
        omni_native_runtime::task::block_on(async {
            let (one, two) =
                tokio::join!(finish_pending(&state, &lane), finish_pending(&state, &lane));
            assert_eq!(one.unwrap(), 128);
            assert_eq!(two.unwrap(), 128);
            assert!(state.lock_async().await.pending.is_empty());
            state
                .lock_async()
                .await
                .pending
                .push_back(observed(128, 64, None));
            assert_eq!(finish_pending(&state, &lane).await.unwrap(), 128);
        });
    }
    #[test]
    fn rewind_verified_clamps_drained_frontier_and_rejects_pending_batches() {
        let state = queue(vec![observed(128, 128, None)]);
        let lane = StateMutex::new(());
        omni_native_runtime::task::block_on(async {
            assert!(rewind_state(&state, &lane, 64).await.is_err());
            assert_eq!(finish_pending(&state, &lane).await.unwrap(), 128);
            rewind_state(&state, &lane, 64).await.unwrap();
            assert_eq!(finish_pending(&state, &lane).await.unwrap(), 64);
            rewind_state(&state, &lane, 200).await.unwrap();
            assert_eq!(finish_pending(&state, &lane).await.unwrap(), 64);
        });
    }
}
