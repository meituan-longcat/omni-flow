//! Retire scheduler writers through the original correlated transport and MM
//! producer handle. A control reply, writer drain and release ACK are distinct.
use omni_flow_data_flow_v2::{
    sdk::forward_owner::ProducerGuard,
    types::{DataFlowError, Result},
};
use crate::control::ControlTransport;
use omni_native_runtime::io::StateMutex;
use std::sync::Arc;
#[derive(Default)]
struct Progress {
    drained: bool,
    private_retired: bool,
    released: bool,
    closed: bool,
}
#[derive(Clone)]
pub struct WriterRetirement {
    pub guard: ProducerGuard,
    pub release_payload: Vec<u8>,
}
#[derive(Clone)]
pub struct Retirement {
    pub rpc: ControlTransport,
    pub participants: Option<Vec<u64>>,
    pub payload: Vec<u8>,
    pub writer: Option<WriterRetirement>,
    progress: Arc<StateMutex<Progress>>,
    tp_size: Option<usize>,
}
impl Retirement {
    /// Build control envelopes from the original typed writer. No ticket is
    /// projected through Python, and transport correlation remains actor-owned.
    pub fn for_writer(
        rpc: impl Into<ControlTransport>,
        participants: Option<Vec<u64>>,
        guard: ProducerGuard,
    ) -> Result<Self> {
        let mut parameters = serde_json::Map::new();
        parameters.insert("ticket".into(), guard.producer()?.ticket_json()?.into());
        let scoped = participants.is_some();
        let payload =
            crate::control::encode_request("drain_session_writer", parameters.clone(), scoped)?;
        let release_payload =
            crate::control::encode_request("release_session_writer", parameters, scoped)?;
        Self::new(
            rpc,
            participants,
            payload,
            Some(WriterRetirement {
                guard,
                release_payload,
            }),
        )
    }
    pub fn new(
        rpc: impl Into<ControlTransport>,
        participants: Option<Vec<u64>>,
        payload: Vec<u8>,
        writer: Option<WriterRetirement>,
    ) -> Result<Self> {
        if let Some(ids) = &participants {
            if ids.is_empty()
                || ids.len() > 256
                || ids.iter().any(|id| *id > u32::MAX as u64)
                || ids.iter().collect::<std::collections::BTreeSet<_>>().len() != ids.len()
            {
                return Err(DataFlowError::Invalid(
                    "retirement requires unique 1..256 u32 participants".into(),
                ));
            }
        }
        Ok(Self {
            rpc: rpc.into(),
            participants,
            payload,
            writer,
            progress: Arc::new(StateMutex::new(Progress::default())),
            tp_size: None,
        })
    }
    /// Construct immutable startup geometry before this retirement is shared.
    pub fn new_with_tp_size(rpc: impl Into<ControlTransport>, participants: Option<Vec<u64>>,
        tp_size: usize, payload: Vec<u8>, writer: Option<WriterRetirement>) -> Result<Self> {
        let mut owner = Self::new(rpc, participants, payload, writer)?;
        crate::control::ControlClient::new(owner.rpc.clone(), owner.participants.clone(), tp_size)?;
        owner.tp_size = owner.participants.as_ref().map(|_| tp_size);
        Ok(owner)
    }
    pub fn for_writer_with_tp_size(rpc: impl Into<ControlTransport>, participants: Option<Vec<u64>>,
        tp_size: usize, guard: ProducerGuard) -> Result<Self> {
        let owner = Self::for_writer(rpc, participants, guard)?;
        Self::new_with_tp_size(owner.rpc, owner.participants, tp_size, owner.payload, owner.writer)
    }
    /// The session owner must stop admission before retiring this writer. The
    /// successful physical drain then remains valid for this writer's lifetime;
    /// a successor activation must register a fresh writer/retirement binding.
    pub async fn run(&self) -> Result<()> {
        let mut progress = self.progress.lock_async().await;
        if !progress.drained {
            self.request(self.payload.clone()).await?;
            progress.drained = true;
        }
        Ok(())
    }
    /// Fence the current activation without completing reusable MM grants.
    pub async fn quiesce(&self)->Result<()> {
        let writer=self.writer.as_ref().ok_or_else(||DataFlowError::Invalid(
            "non-retiring graph quiescence requires a typed writer binding".into()))?;
        let parameters=serde_json::Map::from_iter([
            ("ticket".into(),writer.guard.producer()?.ticket_json()?.into()),
            ("quiesce".into(),true.into()),
        ]);
        self.request(crate::control::encode_request("drain_session_writer",parameters,self.participants.is_some())?).await
    }
    /// Idempotent registration must preserve the original endpoint,
    /// participants and physical writer, not just equal serialized payloads.
    pub fn check_same_binding(&self, other: &Self) -> Result<()> {
        if self.payload != other.payload || self.participants != other.participants || self.tp_size != other.tp_size {
            return Err(DataFlowError::Invalid(
                "retirement payload or participant binding changed".into(),
            ));
        }
        let same_writer = match (&self.writer, &other.writer) {
            (None, None) => true,
            (Some(left), Some(right)) => {
                left.guard.same_owner(&right.guard) && left.release_payload == right.release_payload
            }
            _ => false,
        };
        if !self.rpc.same_owner(&other.rpc) || !same_writer {
            return Err(DataFlowError::Invalid(
                "retirement owner binding changed".into(),
            ));
        }
        Ok(())
    }
    pub async fn request(&self, payload: Vec<u8>) -> Result<()> {
        if let Some(tp_size) = self.tp_size {
            let client = crate::control::ControlClient::new(self.rpc.clone(), self.participants.clone(), tp_size)?;
            let outcome = client.exchange_payload_outcome(payload).await?;
            return outcome.failure.map_or(Ok(()), |error| Err(DataFlowError::OperationFailed(error)));
        }
        let responses: Vec<Vec<u8>> = match &self.participants {
            Some(participants) => self
                .rpc
                .request_group(payload, participants.clone())
                .await
                .map(|replies| replies.into_iter().map(|(_, reply)| reply).collect()),
            None => self.rpc.request(payload).await.map(|reply| vec![reply]),
        }
        .map_err(DataFlowError::Quarantined)?;
        crate::control::confirm_replies(&responses)
    }
    /// Caller must first join accepted publication receipts. Keep this binding
    /// on failure so retries still refer to the same physical writer and scope.
    pub async fn retire_writer(&self) -> Result<()> {
        let writer = self.writer.as_ref().ok_or_else(|| {
            DataFlowError::Invalid("retirement has no typed writer binding".into())
        })?;
        self.run().await?;
        let mut progress = self.progress.lock_async().await;
        // Preserve the residency fence: a failed writer retirement cannot be
        // reclassified as an ordinary, safely released publication failure.
        let need_private = !progress.private_retired;
        let need_release = !progress.released;
        if need_private && need_release {
            // GPU drain already settled in self.run(); MM private producer
            // retirement and worker writer-table release are independent.
            let private_fut = async {
                writer
                    .guard
                    .retire_private()
                    .await
                    .map_err(|error| DataFlowError::Quarantined(error.to_string()))
            };
            let release_fut = self.request(writer.release_payload.clone());
            let tasks: [std::pin::Pin<Box<dyn std::future::Future<Output = (bool, Result<()>)> + Send + '_>>; 2] = [
                Box::pin(async move { (true, private_fut.await) }),
                Box::pin(async move { (false, release_fut.await) }),
            ];
            let results = omni_native_runtime::task::collect_bounded(
                tasks,
                std::num::NonZeroUsize::new(2).unwrap(),
            )
            .await;
            let mut private_err = None;
            let mut release_err = None;
            for (is_private, outcome) in results {
                if is_private {
                    match outcome {
                        Ok(()) => {
                            progress.private_retired = true;
                            progress.closed = true;
                        }
                        Err(error) => private_err = Some(error),
                    }
                } else {
                    match outcome {
                        Ok(()) => progress.released = true,
                        Err(error) => release_err = Some(error),
                    }
                }
            }
            if let Some(error) = private_err {
                return Err(error);
            }
            if let Some(error) = release_err {
                return Err(error);
            }
            return Ok(());
        }
        if need_private {
            writer
                .guard
                .retire_private()
                .await
                .map_err(|error| DataFlowError::Quarantined(error.to_string()))?;
            progress.private_retired = true;
            progress.closed = true;
        }
        if need_release {
            self.request(writer.release_payload.clone()).await?;
            progress.released = true;
        }
        Ok(())
    }
    /// After publication/private receipt confirmation, release the worker and
    /// close the original guard. Clones share progress across observer failure;
    /// an acknowledged release is never sent again when guard close is retried.
    pub async fn complete_writer(&self, cancel: bool) -> Result<()> {
        let writer = self.writer.as_ref().ok_or_else(|| {
            DataFlowError::Invalid("retirement has no typed writer binding".into())
        })?;
        let trace=crate::generate::GenerateTrace::new("","","writer_retirement");
        if let Some(trace)=&trace {trace.mark("drain_begin");}
        self.run().await?;
        if let Some(trace)=&trace {trace.mark("drain_returned");}
        let mut progress = self.progress.lock_async().await;
        if !progress.released {
            if let Some(trace)=&trace {trace.mark("release_begin");}
            self.request(writer.release_payload.clone()).await?;
            if let Some(trace)=&trace {trace.mark("release_returned");}
            progress.released = true;
        }
        if !progress.closed {
            if let Some(trace)=&trace {trace.mark("guard_close_begin");}
            writer.guard.close(cancel).await?;
            if let Some(trace)=&trace {trace.mark("guard_close_returned");}
            progress.closed = true;
        }
        Ok(())
    }
    /// Single-RPC terminal drain+release for non-held writers that have not
    /// yet been drained separately. Preserves idempotent fallback to the
    /// separate release payload when drain already ran earlier.
    pub async fn complete_writer_fused(&self, cancel: bool) -> Result<()> {
        let writer = self.writer.as_ref().ok_or_else(|| {
            DataFlowError::Invalid("retirement has no typed writer binding".into())
        })?;
        let mut progress = self.progress.lock_async().await;
        if !progress.drained && !progress.released {
            let parameters = serde_json::Map::from_iter([
                ("ticket".into(), writer.guard.producer()?.ticket_json()?.into()),
                ("close".into(), true.into()),
            ]);
            let fused = crate::control::encode_request(
                "drain_session_writer",
                parameters,
                self.participants.is_some(),
            )?;
            self.request(fused).await?;
            progress.drained = true;
            progress.released = true;
        } else {
            if !progress.drained {
                self.request(self.payload.clone()).await?;
                progress.drained = true;
            }
            if !progress.released {
                self.request(writer.release_payload.clone()).await?;
                progress.released = true;
            }
        }
        if !progress.closed {
            writer.guard.close(cancel).await?;
            progress.closed = true;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path="retirement_protocol_tests.rs"]
mod protocol_tests;
