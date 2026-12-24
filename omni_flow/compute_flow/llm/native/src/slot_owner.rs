//! Same-crate scheduler-side slot owner. All observations use the shared native
//! runtime; Python bindings and native callers refer to the very same request.
use crate::slot::{ReadyRows, SlotCancellation, SlotRequest};
use omni_flow_data_flow_v2::{DataFlowError, Result};
use omni_native_runtime::io::{receipt::Receipt, StateMutex};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

type Outcome<T> = std::result::Result<T, Arc<DataFlowError>>;
pub type Completion<T> = Receipt<Outcome<T>>;
pub struct SlotOwner {
    state: Arc<StateMutex<Option<SlotRequest>>>,
    cancellation: SlotCancellation,
    closing: AtomicBool,
    observations: Mutex<Observations>,
}
struct Observations {
    checkpoint: Option<Completion<Vec<ReadyRows>>>,
    checkpoint_pending: bool,
    terminal: Option<Completion<serde_json::Value>>,
    terminal_finalizing: bool,
}
impl SlotOwner {
    pub fn new(request: SlotRequest) -> Arc<Self> {
        Arc::new(Self {
            cancellation: request.cancellation(),
            state: Arc::new(StateMutex::new(Some(request))),
            closing: AtomicBool::new(false),
            observations: Mutex::new(Observations {
                checkpoint: None,
                checkpoint_pending: false,
                terminal: None,
                terminal_finalizing: false,
            }),
        })
    }
    pub fn check_process(&self) -> Result<()> {
        self.cancellation.check_process()
    }
    /// No lock wait, MM IO, or dispatch to another compute thread. Busy/closing
    /// rejection happens before the closure captures any source for native IO.
    /// The binding can keep its tensor owner outside the lock through return.
    pub fn with_submission<T>(
        &self,
        submit: impl FnOnce(&mut SlotRequest) -> Result<T>,
    ) -> Result<T> {
        self.check_process()?;
        if self.closing.load(Ordering::Acquire) {
            return Err(DataFlowError::Stale("slot submission closed".into()));
        }
        let observations = self
            .observations
            .try_lock()
            .map_err(|_| DataFlowError::Busy("slot observation admission in progress".into()))?;
        if observations.checkpoint_pending {
            return Err(DataFlowError::Busy("slot checkpoint in progress".into()));
        }
        let mut state = self
            .state
            .try_lock()
            .ok_or_else(|| DataFlowError::Busy("slot checkpoint in progress".into()))?;
        if self.closing.load(Ordering::Acquire) {
            return Err(DataFlowError::Stale("slot submission closed".into()));
        }
        drop(observations);
        submit(
            state
                .as_mut()
                .ok_or_else(|| DataFlowError::Stale("slot request drained".into()))?,
        )
    }
    pub fn checkpoint(self: &Arc<Self>) -> Result<Completion<Vec<ReadyRows>>> {
        self.check_process()?;
        let mut observations = self.observations.lock().unwrap();
        if self.closing.load(Ordering::Acquire) {
            return Err(DataFlowError::Stale("slot submission closed".into()));
        }
        if observations.checkpoint_pending {
            return Ok(observations
                .checkpoint
                .as_ref()
                .expect("accepted checkpoint receipt")
                .clone());
        }
        let owner = self.clone();
        let pending = omni_native_runtime::io::submit(async move {
            let result = {
                let mut state = owner.state.lock_async().await;
                match state.as_mut() {
                    Some(request) => request.checkpoint().await.map_err(Arc::new),
                    None => Err(Arc::new(DataFlowError::Stale(
                        "slot request drained".into(),
                    ))),
                }
            };
            owner.observations.lock().unwrap().checkpoint_pending = false;
            result
        })
        .map_err(|error| DataFlowError::Invalid(error.to_string()))?;
        let receipt = Receipt::new(pending);
        observations.checkpoint_pending = true;
        observations.checkpoint = Some(receipt.clone());
        Ok(receipt)
    }
    /// Closing is immediate; the owned drain waits for any accepted checkpoint.
    /// Repeated callers observe the exact same physical result, including errors.
    /// Observer cancellation cannot take or discard the underlying request.
    pub fn drain(self: &Arc<Self>) -> Result<Completion<serde_json::Value>> {
        self.check_process()?;
        let mut observations = self.observations.lock().unwrap();
        if let Some(receipt) = observations.terminal.as_ref() {
            return Ok(receipt.clone());
        }
        self.closing.store(true, Ordering::Release);
        let owner = self.clone();
        let checkpoint = observations.checkpoint.clone();
        let pending = omni_native_runtime::io::submit(async move {
            // Establish API submission order even if drain's task is polled
            // before an earlier checkpoint task. Never skip actual drain on a
            // failed observation; raw SlotRequest still owns physical fences.
            let checkpoint_error = match checkpoint {
                Some(receipt) => match receipt.observe(true).await {
                    Ok(Some(Ok(_))) => None,
                    Ok(Some(Err(error))) => Some(error.to_string()),
                    Ok(None) => Some("slot checkpoint completion absent".to_owned()),
                    Err(error) => Some(error.to_string()),
                },
                None => None,
            };
            let request = owner.state.lock_async().await.take();
            let result = match request {
                Some(request) => {
                    let result = request.drain(false).await.map_err(Arc::new);
                    match checkpoint_error {
                        None => result,
                        Some(error) => Err(Arc::new(DataFlowError::Quarantined(format!(
                            "checkpoint: {error}; drain: {:?}",
                            result.err()
                        )))),
                    }
                }
                None => Err(Arc::new(DataFlowError::Quarantined(
                    "slot drain owner absent".into(),
                ))),
            };
            // Close cancellation admission before observing its original receipt.
            // This prevents a late cancel RPC from surviving terminal completion
            // or targeting a successor reusing the same canonical request.
            owner.observations.lock().unwrap().terminal_finalizing = true;
            if let Err(error) = owner.cancellation.join_submitted().await {
                return Err(Arc::new(DataFlowError::Quarantined(format!(
                    "slot cancellation: {error}; drain: {:?}",
                    result.err()
                ))));
            }
            result
        })
        .map_err(|error| DataFlowError::Invalid(error.to_string()))?;
        let receipt = Receipt::new(pending);
        observations.terminal = Some(receipt.clone());
        Ok(receipt)
    }
    /// Signal canonical cancellation independently of a checkpoint's lock, then
    /// start/join the same drain. Even a failed cancellation submission does not
    /// skip the drain attempt; both failures remain observable to the caller.
    pub fn cancel(self: &Arc<Self>) -> Result<Completion<serde_json::Value>> {
        self.check_process()?;
        let cancellation = {
            let observations = self.observations.lock().unwrap();
            if observations.terminal_finalizing {
                Ok(())
            } else {
                self.cancellation.submit()
            }
        };
        let drain = self.drain();
        match (cancellation, drain) {
            (Ok(()), drain) => drain,
            (Err(error), Ok(_)) => Err(error),
            (Err(cancel), Err(drain)) => Err(DataFlowError::Quarantined(format!(
                "slot cancel: {cancel}; drain: {drain}"
            ))),
        }
    }
}
