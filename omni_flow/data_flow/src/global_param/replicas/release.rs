//! Completed unpublished allocations retain their original owner through a
//! safe physical Busy. The existing owner sweep drives retries; no worker,
//! allocator, publication authority or inferred IO fence lives here.
use super::*;
use std::collections::VecDeque;

pub(super) enum DeferredOwner {
    Private(private::Owned),
    Readers(Vec<Arc<ReplicaLease>>),
    SourceReaders(Vec<SourceLease>),
    Staging {transport:Arc<dyn Transport>,allocations:Vec<Allocation>},
}
impl DeferredOwner {
    fn try_free(&self)->Result<()> {match self {
        Self::Private(owned)=>owned.try_free(),
        Self::Readers(readers)=>Err(DataFlowError::Quarantined(format!("{} source readers lack a physical IO fence",readers.len()))),
        Self::SourceReaders(readers)=>Err(DataFlowError::Quarantined(format!("{} source readers lack a physical IO fence",readers.len()))),
        Self::Staging {transport,allocations}=>transport.free_group(allocations),
    }}
    fn allocation_count(&self) -> usize {
        match self {
            Self::Private(owned) => owned.allocation_count(),
            Self::Readers(readers) => readers.len(),
            Self::SourceReaders(readers) => readers.len(),
            Self::Staging { allocations, .. } => allocations.len(),
        }
    }
}
struct Pending {owner:DeferredOwner,uncertain:bool}
#[derive(Default)]
pub(super) struct DeferredReleases {pending:Mutex<VecDeque<Pending>>,execution:tokio::sync::Mutex<()>}
impl DeferredReleases {
    // Caller transfers the one original owner only after IO is fenced and the
    // transport reported Busy (guaranteeing no allocation changed).
    pub(super) fn retain_busy(&self,owner:DeferredOwner) {
        self.pending.lock().push_back(Pending {owner,uncertain:false});
    }
    pub(super) fn retain_unknown(&self,owner:DeferredOwner) {
        self.pending.lock().push_back(Pending {owner,uncertain:true});
    }
    pub(super) fn counts(&self) -> (usize, usize) {
        let pending = self.pending.lock();
        let mut busy = 0usize;
        let mut unknown = 0usize;
        for row in pending.iter() {
            let count = row.owner.allocation_count();
            if row.uncertain {
                unknown = unknown.saturating_add(count);
            } else {
                busy = busy.saturating_add(count);
            }
        }
        (busy, unknown)
    }
    pub(super) async fn reap(&self,limit:usize)->Result<usize> {
        let _execution=self.execution.lock().await;
        self.reap_locked(limit).await
    }
    async fn reap_locked(&self,limit:usize)->Result<usize> {
        let count=self.pending.lock().len().min(limit);let mut released=0;let mut failure=None;
        for _ in 0..count {
            let Some(mut pending)=self.pending.lock().pop_front() else {break;};
            // No await occurs while an obligation is outside its original queue.
            // Cancellation can only happen after release or after re-enqueue.
            if pending.uncertain {self.pending.lock().push_back(pending);continue;}
            match pending.owner.try_free() {
                Ok(())=>{drop(pending.owner);released+=1;},
                Err(DataFlowError::Busy(_))=>self.pending.lock().push_back(pending),
                Err(error)=>{
                    // A later error is not the original no-change Busy proof.
                    // Keep ownership and refuse terminal success; recovery needs
                    // a typed physical reconciliation result, never a timeout.
                    pending.uncertain=true;self.pending.lock().push_back(pending);
                    failure.get_or_insert(error);
                },
            }
            omni_native_runtime::task::yield_once().await;
        }
        match failure {Some(error)=>Err(error),None=>Ok(released)}
    }
    pub(super) async fn drain(&self)->Result<usize> {
        // A parallel native reaper may own a popped allocation while inside
        // physical free. Serialize through its real return, not queue emptiness.
        let _execution=self.execution.lock().await;
        let count=self.pending.lock().len();let released=self.reap_locked(count).await?;
        let pending=self.pending.lock();
        if pending.iter().any(|row|row.uncertain) {return Err(DataFlowError::Quarantined("unpublished free completion requires physical reconciliation".into()));}
        if !pending.is_empty() {return Err(DataFlowError::Busy("completed unpublished allocations retain physical pins".into()));}
        Ok(released)
    }
}

impl Drop for DeferredReleases {
    fn drop(&mut self) {
        // Terminal drain reports unresolved ownership. Destroying the facade
        // is not physical completion: retain the original backing and readers
        // until the supervising process group rebuilds its registered backing.
        for pending in self.pending.get_mut().drain(..) {std::mem::forget(pending.owner);}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    struct PausedFree {entered:crossbeam_channel::Sender<()>,resume:crossbeam_channel::Receiver<()>}
    impl Transport for PausedFree {
        fn free_group(&self,_:&[Allocation])->Result<()> {self.entered.send(()).unwrap();self.resume.recv().unwrap();Ok(())}
    }
    #[test]
    fn terminal_drain_waits_for_popped_native_release_on_another_thread() {
        let (entered,observed)=crossbeam_channel::bounded(1);let (release,resume)=crossbeam_channel::bounded(1);
        let queue=Arc::new(DeferredReleases::default());
        queue.retain_busy(DeferredOwner::Staging {transport:Arc::new(PausedFree {entered,resume}),allocations:vec![]});
        std::thread::scope(|threads| {
            let pending=queue.clone();let reaper=threads.spawn(move ||omni_native_runtime::task::block_on(pending.reap(1)));
            observed.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
            assert!(queue.pending.lock().is_empty(),"original obligation is inside physical free");
            let mut drain=Box::pin(queue.drain());
            assert!(drain.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
            release.send(()).unwrap();assert_eq!(reaper.join().unwrap().unwrap(),1);
            assert_eq!(omni_native_runtime::task::block_on(drain).unwrap(),0);
        });
    }
}
