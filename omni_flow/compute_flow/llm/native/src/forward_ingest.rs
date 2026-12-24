//! Ingest one scheduler metadata batch without returning each packet to Python.
//! This retains the original publication ledger and proof index through physical
//! submission. Submission progress is observable even if the caller is cancelled;
//! publication verification remains the final generate fence.
use crate::{
    forward_metadata::{self, Frontier, Value},
    prefill::PrefillLedger,
    proofs::{self, ProofIndex},
};
use omni_flow_data_flow_v2::{
    sdk::forward_owner::{Lease, Producer},
    DataFlowError, Result,
};
use omni_native_runtime::io::{receipt::Receipt, StateMutex};
use std::{future::Future, pin::Pin, sync::{Arc, Mutex}};

#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub offset: usize,
    pub rows: usize,
    pub pages: usize,
    pub last_page_index: Option<usize>,
}
type Outcome = std::result::Result<(), Arc<DataFlowError>>;
type Work = Pin<Box<dyn Future<Output = Outcome> + Send>>;
enum Submission {
    /// Fully preflighted metadata with no work or frontier mutation. This is
    /// local completion, never a substitute for an accepted IO receipt.
    Completed,
    Prepared(Work),
    Running(Receipt<Outcome>),
    Failed(Arc<DataFlowError>),
}
fn empty_packets(packets:&[(forward_metadata::Packet,forward_metadata::Advance)])->bool {
    packets.iter().all(|(packet,advance)|advance.rows==0
        && packet.operations.is_empty() && packet.prefill_tickets.is_empty()
        && packet.records.is_empty())
}
pub struct Ingest {
    pid: u32,
    progress: Arc<Mutex<Progress>>,
    submission: Mutex<Option<Submission>>,
}
impl Ingest {
    /// Validate without starting IO. The first registered observer accepts work;
    /// dropping an unobserved preparation cannot race request cleanup.
    /// The metadata borrow ends before return: parsing owns every packet field,
    /// and the stored 'static work never borrows the caller's batch or Python.
    pub fn prepare(
        info: &Value,
        pp: usize,
        tp: usize,
        frontier: Frontier,
        lease: Lease,
        ledger: Arc<PrefillLedger>,
        index: Arc<StateMutex<ProofIndex<Producer>>>,
    ) -> Result<Self> {
        if !ledger.uses_lease(&lease) {
            return Err(DataFlowError::Invalid(
                "forward ledger belongs to another lease".into(),
            ));
        }
        let progress = Arc::new(Mutex::new(Progress {
            offset: frontier.offset,
            rows: 0,
            pages: 0,
            last_page_index: None,
        }));
        // Parse and preflight the entire envelope before any mutation.
        let packets = forward_metadata::prepare(
            forward_metadata::parse(info, pp, tp)
                .map_err(|e| DataFlowError::Invalid(e.to_string()))?,
            frontier,
        )
        .map_err(|e| DataFlowError::Invalid(e.to_string()))?;
        // All envelope, roster, frontier and lease/ledger checks above remain
        // mandatory even when no owned asynchronous work needs registration.
        if empty_packets(&packets) {
            return Ok(Self {
                pid:std::process::id(),progress,
                submission:Mutex::new(Some(Submission::Completed)),
            });
        }
        let observer = progress.clone();
        let work: Work = Box::pin(async move {
            async {
                for (packet, advance) in packets {
                    let offset = observer.lock().unwrap().offset;
                    let Lease::Kv(_) = &lease;
                    let tickets = packet.prefill_tickets;
                    if !tickets.is_empty() {
                        ledger
                            .stage(Vec::new(), tickets, packet.end.max(offset))
                            .await?;
                    }
                    let submitted_end = {
                        let mut state = observer.lock().unwrap();
                        if advance.rows != 0 {
                            state.offset = packet.end;
                            state.rows += advance.rows;
                            state.pages += advance.pages;
                            state.last_page_index = advance.last_page_index;
                        }
                        state.offset
                    };
                    if !packet.records.is_empty() {
                        proofs::import_records_from(&index, &ledger.allocations().await, packet.records, submitted_end).await?;
                    }
                }
                Ok(())
            }
            .await
            .map_err(Arc::new)
        });
        Ok(Self {
            pid: std::process::id(),
            progress,
            submission: Mutex::new(Some(Submission::Prepared(work))),
        })
    }
    /// Capture and advance the same cursor used by generate. The transition is
    /// inside the original receipt, so observer cancellation/retry cannot omit
    /// or repeat it and a later proof error still preserves accepted progress.
    pub fn prepare_bookkeeping(
        info:&Value,pp:usize,tp:usize,prefill_len:usize,page_size:usize,
        book:Arc<Mutex<crate::bookkeeping::Bookkeeping>>,lease:Lease,
        ledger:Arc<PrefillLedger>,index:Arc<StateMutex<ProofIndex<Producer>>>,
    )->Result<Self> {
        let (frontier,revision)={
            let state=book.lock().unwrap();
            (Frontier {offset:state.submitted_kv,prefill_len,page_size,
                hash_rows:state.prefix_hashes,pending_pages:state.pending_pages.len(),
                full_page_ids:state.pages.len()},state.revision())
        };
        let owner=Self::prepare(info,pp,tp,frontier,lease,ledger,index)?;
        owner.bind_bookkeeping(book,revision);
        Ok(owner)
    }
    fn bind_bookkeeping(&self,book:Arc<Mutex<crate::bookkeeping::Bookkeeping>>,revision:u64) {
        let mut submission=self.submission.lock().unwrap();
        let work=match submission.take().expect("unobserved ingestion") {
            Submission::Completed=>{
                // accept_prefill returns immediately for zero-row progress;
                // no revision, frontier or publication state can change here.
                debug_assert_eq!(self.progress.lock().unwrap().rows,0);
                *submission=Some(Submission::Completed);
                return;
            },
            Submission::Prepared(work)=>work,
            _=>unreachable!("bookkeeping must be bound before IO registration"),
        };
        let progress=self.progress.clone();
        *submission=Some(Submission::Prepared(Box::pin(async move {
            let result=work.await;
            let progress=*progress.lock().unwrap();
            let applied=book.lock().unwrap().accept_prefill(revision,progress);
            match (result,applied) {
                (result,Ok(()))=>result,
                (Ok(()),Err(error))=>Err(Arc::new(DataFlowError::Quarantined(error.to_string()))),
                (Err(original),Err(error))=>Err(Arc::new(DataFlowError::Quarantined(
                    format!("{original}; prefill bookkeeping failed: {error}")))),
            }
        })));
    }
    pub fn progress(&self) -> Result<Progress> {
        self.check()?;
        Ok(*self.progress.lock().unwrap())
    }
    fn check(&self) -> Result<()> {
        if self.pid != std::process::id() {
            return Err(DataFlowError::Invalid(
                "forward ingestion inherited across fork".into(),
            ));
        }
        Ok(())
    }
    pub async fn join(&self) -> std::result::Result<(), Arc<DataFlowError>> {
        self.check()?;
        let receipt = {
            let mut submission = self.submission.lock().unwrap();
            let state = submission.take().expect("ingest submission state");
            let state = match state {
                Submission::Prepared(work) => match omni_native_runtime::io::submit(work) {
                    Ok(pending) => Submission::Running(Receipt::new(pending)),
                    Err(error) => Submission::Failed(Arc::new(DataFlowError::Io(error))),
                },
                state => state,
            };
            let result = match &state {
                Submission::Completed=>Ok(None),
                Submission::Running(receipt) => Ok(Some(receipt.clone())),
                Submission::Failed(error) => Err(error.clone()),
                Submission::Prepared(_) => unreachable!(),
            };
            *submission = Some(state);
            result?
        };
        let Some(receipt)=receipt else {return Ok(());};
        receipt
            .observe(true)
            .await
            .map_err(|e| Arc::new(DataFlowError::Io(e)))?
            .ok_or_else(|| {
                Arc::new(DataFlowError::Quarantined(
                    "forward ingestion receipt absent".into(),
                ))
            })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::atomic::{AtomicUsize, Ordering}, task::{Context, Wake, Waker}};
    struct Noop;
    impl Wake for Noop { fn wake(self: Arc<Self>) {} }

    fn validated_packets(value:serde_json::Value)->std::io::Result<Vec<(forward_metadata::Packet,forward_metadata::Advance)>> {
        forward_metadata::prepare(forward_metadata::parse(&crate::wire::json_value(value),1,1)?,
            Frontier {offset:64,prefill_len:192,page_size:64,hash_rows:128,
                pending_pages:2,full_page_ids:3})
    }
    #[test]
    fn only_fully_validated_no_mutation_envelopes_are_locally_complete() {
        for value in [serde_json::json!({}),serde_json::json!({"native_prefill_end":64}),
            serde_json::json!({"native_output_rows":[{"output":"synthetic-notification"}]})] {
            assert!(empty_packets(&validated_packets(value).unwrap()));
        }
        // All receipt/proof kinds keep the original owned-work path, including
        // kinds that a particular lease may not use and zero-row frontiers.
        for value in [serde_json::json!({"native_prefill_publications":[17]}),
            serde_json::json!({"native_prefill_proofs":["synthetic-ticket"]}),
            serde_json::json!({"native_complete_proofs":[{"ticket":"synthetic-ticket","end":128}]}),
            serde_json::json!({"native_sequence_producer":"synthetic-ticket","native_sequence_slots":[1],"native_sequence_end":64}),
            serde_json::json!({"native_prefill_end":128})] {
            assert!(!empty_packets(&validated_packets(value).unwrap()));
        }
        for value in [serde_json::json!({"native_prefill_publications":[0]}),
            serde_json::json!({"native_complete_proofs":[{"end":64}]}),
            serde_json::json!({"native_prefill_end":65}),
            serde_json::json!({"pp_stage_extra_infos":[]})] {
            assert!(validated_packets(value).is_err());
        }
    }
    #[test]
    fn completed_local_ingest_rejoins_without_io_and_preserves_zero_progress() {
        let book=Arc::new(Mutex::new(crate::bookkeeping::Bookkeeping::default()));
        let revision=book.lock().unwrap().revision();
        let mut owner=Ingest {pid:std::process::id(),
            progress:Arc::new(Mutex::new(Progress {offset:64,rows:0,pages:0,last_page_index:None})),
            submission:Mutex::new(Some(Submission::Completed))};
        owner.bind_bookkeeping(book.clone(),revision);
        let waker=Waker::from(Arc::new(Noop));
        let mut cx=Context::from_waker(&waker);
        for _ in 0..2 {
            let mut observer=Box::pin(owner.join());
            assert!(matches!(observer.as_mut().poll(&mut cx),std::task::Poll::Ready(Ok(()))));
        }
        assert!(matches!(*owner.submission.lock().unwrap(),Some(Submission::Completed)));
        assert_eq!(book.lock().unwrap().revision(),revision);
        assert_eq!(owner.progress().unwrap().offset,64);
        owner.pid=owner.pid.wrapping_add(1);
        assert!(owner.progress().is_err());
        let mut observer=Box::pin(owner.join());
        assert!(matches!(observer.as_mut().poll(&mut cx),std::task::Poll::Ready(Err(_))));
    }
    #[test]
    #[cfg(target_os="linux")]
    #[ignore = "isolated synthetic empty-ingest join A/B; run alone, never beside integration or GPU measurements"]
    fn empty_ingest_join_cpu_benchmark() {
        use std::{num::NonZeroUsize,sync::atomic::AtomicU64,time::Instant};
        // Linux process CPU includes the original native IO/future workers.
        // Run this test alone: unrelated process threads otherwise contaminate it.
        fn process_cpu_ns()->u64 {
            #[repr(C)]
            struct Timespec {seconds:std::os::raw::c_long,nanos:std::os::raw::c_long}
            unsafe extern "C" {fn clock_gettime(clock:std::os::raw::c_int,time:*mut Timespec)->std::os::raw::c_int;}
            let mut time=Timespec {seconds:0,nanos:0};
            assert_eq!(unsafe {clock_gettime(2,&mut time)},0,"CLOCK_PROCESS_CPUTIME_ID");
            time.seconds as u64*1_000_000_000+time.nanos as u64
        }
        // Warm the unchanged native runtime before clocks; no custom executor,
        // worker count or lifecycle is introduced by this synthetic fixture.
        omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(||()).unwrap()).unwrap();
        omni_native_runtime::task::block_on(omni_native_runtime::io::submit(async {}).unwrap()).unwrap();
        eprintln!("empty_ingest_join scope=synthetic_join_only native_future_workers=original_8 parse_and_bind=outside_clock old_reference=Prepared_Ok_no_ledger_allocations_no_MM queue_metric=join_start_to_work_entry_mixed_not_pure_queue cpu=whole_process_run_alone");
        for concurrency in [1,128] {
            for count in [256,1024] {
                for pair in 0..6 {
                    for offset in 0..2 {
                        let local=(pair+offset)%2==1;
                        let entered=Arc::new(AtomicUsize::new(0));
                        let to_work_ns=Arc::new(AtomicU64::new(0));
                        let mut owners=Vec::with_capacity(count);
                        for index in 0..count {
                            // Vary realistic envelope shapes outside the clock.
                            // These are explicitly synthetic metadata fixtures,
                            // not producer tickets, actual MM IO or full ingestion.
                            let metadata=match index%3 {
                                0=>serde_json::json!({}),
                                1=>serde_json::json!({"native_output_rows":[{"output":index}]}),
                                _=>serde_json::json!({"native_prefill_end":64}),
                            };
                            assert!(empty_packets(&validated_packets(metadata).unwrap()));
                            let began=Arc::new(Mutex::new(None::<Instant>));
                            let submission=if local {Submission::Completed}else {
                                let began=began.clone();let entered=entered.clone();let total=to_work_ns.clone();
                                Submission::Prepared(Box::pin(async move {
                                    let elapsed=began.lock().unwrap().as_ref().unwrap().elapsed();
                                    total.fetch_add(elapsed.as_nanos().min(u64::MAX as u128) as u64,Ordering::Relaxed);
                                    entered.fetch_add(1,Ordering::Relaxed);
                                    Ok(())
                                }))
                            };
                            let owner=Ingest {pid:std::process::id(),
                                progress:Arc::new(Mutex::new(Progress {offset:64,rows:0,pages:0,last_page_index:None})),
                                submission:Mutex::new(Some(submission))};
                            owner.bind_bookkeeping(Arc::new(Mutex::new(crate::bookkeeping::Bookkeeping::default())),0);
                            owners.push((owner,began));
                        }
                        let cpu=process_cpu_ns();let began=Instant::now();
                        // Drive the same join contract on the original eight
                        // native future workers, with bounded C1/C128 admission.
                        let results=omni_native_runtime::task::block_on(
                            omni_native_runtime::task::submit_owned(async move {
                                omni_native_runtime::task::collect_bounded(owners.into_iter().map(|(owner,began)|async move {
                                    *began.lock().unwrap()=Some(Instant::now());
                                    owner.join().await
                                }),NonZeroUsize::new(concurrency).unwrap()).await
                            }).unwrap()).unwrap();
                        let wall=began.elapsed().as_nanos();let cpu=process_cpu_ns()-cpu;
                        assert_eq!(results.len(),count);
                        for result in results {result.unwrap();}
                        assert_eq!(entered.load(Ordering::Relaxed),if local {0}else{count},"every original Work must physically finish");
                        eprintln!("empty_ingest_join pair={pair} C={concurrency} count={count} local={local} wall_ns_per_join={:.1} process_cpu_ns_per_join={:.1} join_to_work_mixed_ns_per_join={:.1}",
                            wall as f64/count as f64,cpu as f64/count as f64,to_work_ns.load(Ordering::Relaxed) as f64/count as f64);
                    }
                }
            }
        }
    }
    #[test]
    fn registration_precedes_work_and_cancelled_observers_rejoin_original_receipt() {
        let calls = Arc::new(AtomicUsize::new(0));
        let invoked = calls.clone();
        let (entered, entry) = omni_native_runtime::promise::promise();
        let (release, released) = omni_native_runtime::promise::promise();
        let ingest = Ingest {
            pid: std::process::id(),
            progress: Arc::new(Mutex::new(Progress {
                offset: 0, rows: 0, pages: 0, last_page_index: None,
            })),
            submission: Mutex::new(Some(Submission::Prepared(Box::pin(async move {
                invoked.fetch_add(1, Ordering::SeqCst);
                entered.resolve(());
                released.await;
                Err(Arc::new(DataFlowError::Invalid("accepted failure".into())))
            })))),
        };
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let waker = Waker::from(Arc::new(Noop));
        let mut cx = Context::from_waker(&waker);
        let mut observer = Box::pin(ingest.join());
        assert!(observer.as_mut().poll(&mut cx).is_pending());
        omni_native_runtime::task::block_on(entry).unwrap();
        drop(observer);
        release.resolve(());
        let first = omni_native_runtime::task::block_on(ingest.join()).unwrap_err();
        let replay = omni_native_runtime::task::block_on(ingest.join()).unwrap_err();
        assert!(Arc::ptr_eq(&first, &replay));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn bound_cursor_advances_once_after_observer_loss_including_partial_failure() {
        for fail in [false,true] {
            let mut state=crate::bookkeeping::Bookkeeping::default();
            state.pages=vec![101,102];state.pending_pages=vec![101,102];state.prefix_hashes=5;
            let book=Arc::new(Mutex::new(state));
            let progress=Arc::new(Mutex::new(Progress {offset:0,rows:0,pages:0,last_page_index:None}));
            let output=progress.clone();
            let (entered,entry)=omni_native_runtime::promise::promise();
            let (release,released)=omni_native_runtime::promise::promise();
            let owner=Ingest {pid:std::process::id(),progress,
                submission:Mutex::new(Some(Submission::Prepared(Box::pin(async move {
                    entered.resolve(());released.await;
                    *output.lock().unwrap()=Progress {offset:2,rows:2,pages:1,last_page_index:Some(0)};
                    if fail {Err(Arc::new(DataFlowError::Invalid("later proof failed".into())))}else{Ok(())}
                }))))};
            owner.bind_bookkeeping(book.clone(),0);
            let waker=Waker::from(Arc::new(Noop));
            let mut observer=Box::pin(owner.join());
            assert!(observer.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
            omni_native_runtime::task::block_on(entry).unwrap();
            drop(observer);release.resolve(());
            let first=omni_native_runtime::task::block_on(owner.join());
            let replay=omni_native_runtime::task::block_on(owner.join());
            assert_eq!(first.is_err(),fail);
            assert_eq!(replay.is_err(),fail);
            if let (Err(first),Err(replay))=(first,replay) {assert!(Arc::ptr_eq(&first,&replay));}
            let state=book.lock().unwrap();
            assert_eq!(state.revision(),1);
            assert_eq!((state.submitted_kv,state.prefix_hashes,state.next_slot,state.last_page),(2,3,1,Some(101)));
            assert_eq!(state.pending_pages,vec![102]);
            assert_eq!(state.verified_kv,0,"submission does not prove publication completion");
        }
    }
    #[test]
    fn stale_bound_cursor_retains_both_errors_without_partial_mutation() {
        let mut state=crate::bookkeeping::Bookkeeping::default();
        state.pages=vec![101];state.pending_pages=vec![101];state.prefix_hashes=2;
        let book=Arc::new(Mutex::new(state));
        let owner=Ingest {pid:std::process::id(),
            progress:Arc::new(Mutex::new(Progress {offset:2,rows:2,pages:1,last_page_index:Some(0)})),
            submission:Mutex::new(Some(Submission::Prepared(Box::pin(async {
                Err(Arc::new(DataFlowError::Invalid("proof failure".into())))
            }))))};
        owner.bind_bookkeeping(book.clone(),0);
        book.lock().unwrap().mutation().unwrap();
        let failure=omni_native_runtime::task::block_on(owner.join()).unwrap_err();
        assert!(matches!(&*failure,DataFlowError::Quarantined(_)));
        assert!(failure.to_string().contains("proof failure"));
        assert!(failure.to_string().contains("cursor changed"));
        let state=book.lock().unwrap();
        assert_eq!(state.pending_pages,vec![101]);
        assert_eq!((state.revision(),state.submitted_kv,state.prefix_hashes,state.next_slot),(1,0,2,0));
    }

}
