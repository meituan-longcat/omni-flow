//! Held execution retirement. The referenced IO owners remain authoritative;
//! this state only remembers completed stages across observer loss and retries.
use omni_native_runtime::io::StateMutex;
use std::{future::Future,sync::atomic::{AtomicBool,Ordering}};

pub trait Execution: Send + Sync {
    type Error: Send;
    type Confirmation: Clone + Send;
    fn drain(&self) -> impl Future<Output = Result<(), Self::Error>> + Send;
    fn discard(&self, target: usize) -> impl Future<Output = Result<bool, Self::Error>> + Send;
    fn stage_tail(&self) -> impl Future<Output = Result<(), Self::Error>> + Send;
    fn submit(&self) -> impl Future<Output = Result<(), Self::Error>> + Send;
    fn settle(&self) -> impl Future<Output = Result<Self::Confirmation, Self::Error>> + Send;
    fn cancel(&self) -> impl Future<Output = Result<(), Self::Error>> + Send;
}
#[derive(Default)]
struct Progress {
    discarded: bool,
    inspected: bool,
    staged: bool,
    submitted: bool,
    cancelled: bool,
}
pub struct Finalizer<E: Execution> {
    execution: E,
    progress: StateMutex<Progress>,
    cancellation_requested: AtomicBool,
}
impl<E: Execution> Finalizer<E> {
    pub fn new(execution: E, terminal_submitted: bool) -> Self {
        Self {
            execution,
            cancellation_requested: AtomicBool::new(false),
            progress: StateMutex::new(Progress {
                submitted: terminal_submitted,
                ..Default::default()
            }),
        }
    }
    pub async fn finish(
        &self,
        cancelled: bool,
        truncate_to: Option<usize>,
    ) -> Result<Option<E::Confirmation>, E::Error> {
        // Cancellation must survive observer loss while a predecessor owns
        // the finalization lane. Never wait for IO before recording this latch.
        if cancelled {self.cancellation_requested.store(true,Ordering::SeqCst);}
        let mut progress = self.progress.lock_async().await;
        if progress.cancelled {return Ok(None);}
        if self.cancel_if_requested(&mut progress).await? {return Ok(None);}
        if !progress.submitted {
            if !progress.inspected {
                if let Some(target) = truncate_to {
                    self.execution.drain().await?;
                    if self.cancel_if_requested(&mut progress).await? {return Ok(None);}
                    progress.discarded = self.execution.discard(target).await?;
                }
                progress.inspected = true;
            }
            if self.cancel_if_requested(&mut progress).await? {return Ok(None);}
            if !progress.staged && !progress.discarded {
                self.execution.stage_tail().await?;
                progress.staged = true;
            }
            if self.cancel_if_requested(&mut progress).await? {return Ok(None);}
            self.execution.submit().await?;
            progress.submitted = true;
        }
        // A submission already accepted must remain recorded even if cancel
        // raced it. Its original cancel implementation joins those receipts.
        if self.cancel_if_requested(&mut progress).await? {return Ok(None);}
        let result=self.execution.settle().await?;
        if self.cancel_if_requested(&mut progress).await? {return Ok(None);}
        Ok(Some(result))
    }
    async fn cancel_if_requested(&self,progress:&mut Progress)->Result<bool,E::Error> {
        if !self.cancellation_requested.load(Ordering::SeqCst) {return Ok(false);}
        if !progress.cancelled {
            self.execution.cancel().await?;
            progress.cancelled=true;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    struct Probe {
        calls: Arc<Mutex<Vec<&'static str>>>,
        fail: Mutex<Option<&'static str>>,
        discard: bool,
    }
    impl Probe {
        fn call(&self, name: &'static str) -> Result<(), ()> {
            self.calls.lock().unwrap().push(name);
            let mut fail = self.fail.lock().unwrap();
            if *fail == Some(name) {
                *fail = None;
                Err(())
            } else {
                Ok(())
            }
        }
    }
    impl Execution for Probe {
        type Error = ();
        type Confirmation = usize;
        async fn drain(&self) -> Result<(), ()> {
            self.call("drain")
        }
        async fn discard(&self, _: usize) -> Result<bool, ()> {
            self.call("discard")?;
            Ok(self.discard)
        }
        async fn stage_tail(&self) -> Result<(), ()> {
            self.call("stage")
        }
        async fn submit(&self) -> Result<(), ()> {
            self.call("submit")
        }
        async fn settle(&self) -> Result<usize, ()> {
            self.call("settle")?;
            Ok(17)
        }
        async fn cancel(&self) -> Result<(), ()> {
            self.call("cancel")
        }
    }
    #[test]
    fn retries_do_not_resubmit_successful_stages() {
        omni_native_runtime::task::block_on(async {
            for failure in ["drain", "discard", "stage", "submit", "settle"] {
                let calls = Arc::new(Mutex::new(vec![]));
                let owner = Finalizer::new(
                    Probe {
                        calls: calls.clone(),
                        fail: Mutex::new(Some(failure)),
                        discard: false,
                    },
                    false,
                );
                assert!(owner.finish(false, Some(3)).await.is_err());
                assert_eq!(owner.finish(false, Some(3)).await.unwrap(), Some(17));
                let actual = calls.lock().unwrap();
                let submit_count = actual.iter().filter(|&&v| v == "submit").count();
                assert_eq!(submit_count, if failure == "submit" { 2 } else { 1 });
                assert_eq!(actual.last(), Some(&"settle"));
            }
        });
    }
    #[test]
    fn cancellation_never_reenters_publication_release() {
        omni_native_runtime::task::block_on(async {
            let calls = Arc::new(Mutex::new(vec![]));
            let owner = Finalizer::new(
                Probe {
                    calls: calls.clone(),
                    fail: Mutex::new(Some("cancel")),
                    discard: false,
                },
                false,
            );
            assert!(owner.finish(true, Some(3)).await.is_err());
            assert_eq!(owner.finish(false, None).await.unwrap(), None);
            assert_eq!(owner.finish(true, None).await.unwrap(), None);
            assert_eq!(owner.finish(false, Some(3)).await.unwrap(), None);
            assert_eq!(*calls.lock().unwrap(), vec!["cancel", "cancel"]);
        });
    }
    #[test]
    fn discarded_tail_and_terminal_submission_skip_staging() {
        omni_native_runtime::task::block_on(async {
            for terminal in [false, true] {
                let calls = Arc::new(Mutex::new(vec![]));
                let owner = Finalizer::new(
                    Probe {
                        calls: calls.clone(),
                        fail: Mutex::new(None),
                        discard: true,
                    },
                    terminal,
                );
                assert_eq!(owner.finish(false, Some(0)).await.unwrap(), Some(17));
                assert_eq!(
                    *calls.lock().unwrap(),
                    if terminal {
                        vec!["settle"]
                    } else {
                        vec!["drain", "discard", "submit", "settle"]
                    }
                );
            }
        });
    }
    #[test]
    fn queued_cancel_survives_observer_loss_at_every_io_boundary() {
        use omni_native_runtime::promise::{promise,Promise,Resolver};
        struct Paused {
            probe:Probe,
            phase:&'static str,
            gate:Mutex<Option<(Resolver<()>,Promise<()>)>>,
        }
        impl Paused {
            async fn call(&self,name:&'static str)->Result<(),()> {
                self.probe.call(name)?;
                if name==self.phase {
                    let (entered,gate)=self.gate.lock().unwrap().take().unwrap();
                    entered.resolve(());gate.await.unwrap();
                }
                Ok(())
            }
        }
        impl Execution for Paused {
            type Error=();type Confirmation=usize;
            async fn drain(&self)->Result<(),()> {self.call("drain").await}
            async fn discard(&self,_:usize)->Result<bool,()> {self.call("discard").await?;Ok(false)}
            async fn stage_tail(&self)->Result<(),()> {self.call("stage").await}
            async fn submit(&self)->Result<(),()> {self.call("submit").await}
            async fn settle(&self)->Result<usize,()> {self.call("settle").await?;Ok(17)}
            async fn cancel(&self)->Result<(),()> {self.call("cancel").await}
        }
        struct Wake;
        impl std::task::Wake for Wake {fn wake(self:Arc<Self>) {}}
        omni_native_runtime::task::block_on(async {
            for phase in ["drain","discard","stage","submit","settle"] {
                let calls=Arc::new(Mutex::new(vec![]));
                let (entered,waiting)=promise();let (release,gate)=promise();
                let owner=Arc::new(Finalizer::new(Paused {probe:Probe {calls:calls.clone(),fail:Mutex::new(None),discard:false},
                    phase,gate:Mutex::new(Some((entered,gate)))},false));
                let running=owner.clone();let (done,completion)=promise();
                omni_native_runtime::task::Task::spawn_background(async move {
                    done.resolve(running.finish(false,Some(3)).await);
                });
                waiting.await.unwrap();
                let mut cancelled=Box::pin(owner.finish(true,None));
                let waker=std::task::Waker::from(Arc::new(Wake));
                assert!(cancelled.as_mut().poll(&mut std::task::Context::from_waker(&waker)).is_pending());
                drop(cancelled); // cancellation observer disappears before acquiring lane
                release.resolve(());
                assert_eq!(completion.await.unwrap().unwrap(),None);
                assert_eq!(owner.finish(false,None).await.unwrap(),None);
                let calls=calls.lock().unwrap();
                assert_eq!(calls.last(),Some(&"cancel"));
                assert_eq!(calls.iter().filter(|&&name|name=="cancel").count(),1);
                assert_eq!(calls.iter().position(|&name|name==phase).unwrap()+2,calls.len());
            }
        });
    }

}
