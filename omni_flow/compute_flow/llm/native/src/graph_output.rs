//! Shared producer side of Control Flow's graph ACK protocol.
//! One outstanding delivery uses the existing physical ACK; there is no
//! independent queue capacity, retry policy, or MM resource authority here.
use omni_native_runtime::graph_protocol::Response;
use omni_flow_data_flow_v2::{DataFlowError, Result};
use omni_native_runtime::{io::Notify, promise::{promise, Resolver}};
use serde_json::{Map, Value};
use std::collections::VecDeque;
use std::sync::{atomic::{AtomicBool, Ordering}, Mutex};
type Fields = Map<String, Value>;
type Reply = Response<Fields>;
#[derive(Debug)]
pub enum DeliveryFailure {
    Cancelled,
    Uncertain(String),
}
impl DeliveryFailure {
    fn into_error(self) -> DataFlowError {
        match self {
            Self::Cancelled => DataFlowError::Cancelled,
            Self::Uncertain(error) => DataFlowError::Quarantined(error),
        }
    }
}
struct Frame {
    sequence: u64,
    fields: Option<Fields>,
    completed: Option<Resolver<std::result::Result<(), DeliveryFailure>>>,
}
#[derive(Default)]
struct OutputState {
    sequence: u64,
    frames: VecDeque<Frame>,
    cancelled: bool,
    ended: bool,
    uncertain: Option<String>,
    pending_error: Option<DeliveryFailure>,
}
fn env_pipeline_depth() -> usize {
    std::env::var("OMNI_FLOW_GRAPH_OUTPUT_PIPELINE_DEPTH")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&depth| depth >= 1)
        .unwrap_or(1)
}
/// Bounded graph delivery channel. When `pipeline_depth == 1` (default), `emit`
/// awaits settlement synchronously (lockstep). When `pipeline_depth > 1`, `emit`
/// decouples producer generation from downstream delivery ACK up to the bounded
/// queue depth, while `drain_pending()` strictly joins all outstanding ACKs before
/// final lifecycle retirement so cancellation and physical-fence contracts hold.
pub struct GraphOutput {
    state: Mutex<OutputState>,
    changed: Notify,
    reading: AtomicBool,
    discard: bool,
    pipeline_depth: usize,
}
impl Default for GraphOutput {
    fn default() -> Self {
        Self {
            state: Mutex::new(OutputState::default()),
            changed: Notify::new(),
            reading: AtomicBool::new(false),
            discard: false,
            pipeline_depth: 1,
        }
    }
}
struct Reader<'a>(&'a AtomicBool);
impl Drop for Reader<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
impl GraphOutput {
    /// Internal compute companions have no graph edges. Their frames contain
    /// only original request-owned values and can be discarded synchronously;
    /// scheduler receipts and resource publication still drain in Lifecycle.
    pub fn discarded()->Self {Self {discard:true,..Default::default()}}
    pub fn with_pipeline_depth(depth: usize) -> Self {
        Self {
            pipeline_depth: depth.max(1),
            ..Default::default()
        }
    }
    pub fn from_env() -> Self {
        Self::with_pipeline_depth(env_pipeline_depth())
    }
    pub async fn emit(&self, fields: Fields) -> Result<()> {
        if self.discard {
            let state=self.state.lock().unwrap();
            return if state.cancelled {Err(DataFlowError::Cancelled)}
                else if state.ended {Err(DataFlowError::Stale("graph output ended".into()))}
                else {Ok(())};
        }
        if self.pipeline_depth <= 1 {
            let (complete, pending) = promise();
            {
                let mut state = self.state.lock().unwrap();
                if let Some(error) = &state.uncertain {
                    return Err(DataFlowError::Quarantined(error.clone()));
                }
                if state.cancelled {
                    return Err(DataFlowError::Cancelled);
                }
                if state.ended {
                    return Err(DataFlowError::Stale("graph output ended".into()));
                }
                if !state.frames.is_empty() {
                    return Err(DataFlowError::Busy(
                        "previous graph delivery is unacknowledged".into(),
                    ));
                }
                let sequence = state.sequence;
                state.sequence = sequence
                    .checked_add(1)
                    .ok_or_else(|| DataFlowError::Invalid("graph sequence overflow".into()))?;
                state.frames.push_back(Frame {
                    sequence,
                    fields: Some(fields),
                    completed: Some(complete),
                });
            }
            self.changed.notify_waiters();
            return pending
                .await
                .ok_or_else(|| {
                    DataFlowError::Quarantined("graph delivery completion disappeared".into())
                })?
                .map_err(DeliveryFailure::into_error);
        }
        let mut fields = Some(fields);
        loop {
            let changed = self.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            {
                let mut state = self.state.lock().unwrap();
                if let Some(error) = &state.uncertain {
                    return Err(DataFlowError::Quarantined(error.clone()));
                }
                if let Some(failure) = state.pending_error.take() {
                    return Err(failure.into_error());
                }
                if state.cancelled {
                    return Err(DataFlowError::Cancelled);
                }
                if state.ended {
                    return Err(DataFlowError::Stale("graph output ended".into()));
                }
                if state.frames.len() < self.pipeline_depth {
                    let sequence = state.sequence;
                    state.sequence = sequence
                        .checked_add(1)
                        .ok_or_else(|| DataFlowError::Invalid("graph sequence overflow".into()))?;
                    state.frames.push_back(Frame {
                        sequence,
                        fields: fields.take(),
                        completed: None,
                    });
                    drop(state);
                    self.changed.notify_waiters();
                    return Ok(());
                }
            }
            changed.await;
        }
    }
    /// Wait until all pipelined frames have been settled (ACK / Discard / FrameFailed).
    /// Must be called before retiring activation resources in Lifecycle::finish.
    pub async fn drain_pending(&self) -> Result<()> {
        if self.discard || self.pipeline_depth <= 1 {
            return Ok(());
        }
        loop {
            let changed = self.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            {
                let mut state = self.state.lock().unwrap();
                if state.frames.is_empty() {
                    if let Some(error) = &state.uncertain {
                        return Err(DataFlowError::Quarantined(error.clone()));
                    }
                    if let Some(failure) = state.pending_error.take() {
                        return Err(failure.into_error());
                    }
                    return Ok(());
                }
            }
            changed.await;
        }
    }
    pub async fn next(&self) -> Result<Reply> {
        if self.reading.swap(true, Ordering::AcqRel) {
            return Err(DataFlowError::Busy("concurrent graph Next".into()));
        }
        let _reader = Reader(&self.reading);
        loop {
            let changed = self.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            {
                let mut state = self.state.lock().unwrap();
                if let Some(frame) = state.frames.front_mut() {
                    let fields = frame.fields.take().ok_or_else(|| {
                        DataFlowError::Busy("graph frame requires settlement before Next".into())
                    })?;
                    return Ok(Response::Frame {
                        sequence: frame.sequence,
                        fields,
                    });
                }
                if state.ended || state.cancelled {
                    return Ok(Response::End);
                }
            }
            changed.await;
        }
    }
    pub fn settle(&self, sequence: u64, failure: Option<DeliveryFailure>) -> Result<()> {
        let frame = {
            let mut state = self.state.lock().unwrap();
            let frame = state.frames.front().ok_or_else(|| {
                DataFlowError::Stale("graph frame is absent or already settled".into())
            })?;
            if frame.sequence != sequence || frame.fields.is_some() {
                return Err(DataFlowError::Invalid(
                    "graph settlement does not match delivered frame".into(),
                ));
            }
            if let Some(DeliveryFailure::Uncertain(error)) = &failure {
                state.uncertain = Some(error.clone());
            } else if let Some(DeliveryFailure::Cancelled) = &failure {
                if state.pending_error.is_none() {
                    state.pending_error = Some(DeliveryFailure::Cancelled);
                }
            }
            state.frames.pop_front().unwrap()
        };
        // Resolver delivery can reenter; never wake a continuation under state.
        if let Some(completed) = frame.completed {
            completed.resolve(failure.map_or(Ok(()), Err));
        }
        self.changed.notify_waiters();
        Ok(())
    }
    /// Wake native producers/readers without acknowledging a delivered frame.
    pub fn cancel(&self) {
        let mut undispatched = Vec::new();
        {
            let mut state = self.state.lock().unwrap();
            state.cancelled = true;
            let mut kept = VecDeque::new();
            while let Some(frame) = state.frames.pop_front() {
                if frame.fields.is_some() {
                    undispatched.push(frame);
                } else {
                    kept.push_back(frame);
                }
            }
            state.frames = kept;
        }
        for frame in undispatched {
            if let Some(completed) = frame.completed {
                completed.resolve(Err(DeliveryFailure::Cancelled));
            }
        }
        self.changed.notify_waiters();
    }
    pub fn end(&self) {
        self.state.lock().unwrap().ended = true;
        self.changed.notify_waiters();
    }
    pub fn validate_drained(&self) -> Result<()> {
        let state = self.state.lock().unwrap();
        if let Some(error) = &state.uncertain {
            return Err(DataFlowError::Quarantined(error.clone()));
        }
        if !state.frames.is_empty() {
            return Err(DataFlowError::Quarantined(
                "generate finished with unsettled graph frame".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    #[test]
    fn pipelined_output_decouples_emit_and_drains_strictly() {
        let output = Arc::new(GraphOutput::with_pipeline_depth(4));
        omni_native_runtime::task::block_on(async move {
            output.emit(Fields::from_iter([("k".into(), serde_json::json!(1))])).await.unwrap();
            output.emit(Fields::from_iter([("k".into(), serde_json::json!(2))])).await.unwrap();
            assert!(output.validate_drained().is_err());
            let drain_out = output.clone();
            let drain = omni_native_runtime::io::submit(async move { drain_out.drain_pending().await }).unwrap();
            assert!(matches!(output.next().await.unwrap(), Response::Frame { sequence: 0, .. }));
            output.settle(0, None).unwrap();
            assert!(matches!(output.next().await.unwrap(), Response::Frame { sequence: 1, .. }));
            output.settle(1, None).unwrap();
            drain.await.unwrap().unwrap();
            output.end();
            assert!(output.validate_drained().is_ok());
            assert!(matches!(output.next().await.unwrap(), Response::End));
        });
    }
    #[test]
    fn pipelined_output_propagates_frame_failure_on_drain() {
        let output = Arc::new(GraphOutput::with_pipeline_depth(4));
        omni_native_runtime::task::block_on(async move {
            output.emit(Fields::new()).await.unwrap();
            assert!(matches!(output.next().await.unwrap(), Response::Frame { sequence: 0, .. }));
            output.settle(0, Some(DeliveryFailure::Uncertain("lost fence".into()))).unwrap();
            assert!(matches!(output.drain_pending().await, Err(DataFlowError::Quarantined(_))));
            assert!(matches!(output.validate_drained(), Err(DataFlowError::Quarantined(_))));
        });
    }
}
