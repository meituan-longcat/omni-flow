//! Pre-admitted execution storage, with enqueue on the actual compute thread.
//! Each append owns disjoint staging bytes and retains its actual stream fence.
use super::*;
use std::{collections::VecDeque, future::Future, pin::Pin};

#[derive(Clone, Copy)]
pub enum ComputeCopy {
    Download {
        source: u64,
        offset: usize,
        bytes: usize,
    },
    Upload {
        target: u64,
        offset: usize,
        bytes: usize,
    },
    Device {
        source: u64,
        target: u64,
        bytes: usize,
    },
    /// Direct peer DMA into this lane's device; never Host staging.
    Peer { source: u64, source_ordinal: u32, target: u64, bytes: usize },
}
type Fence = Pin<Box<dyn Future<Output = Result<ComputeStreamProof>> + Send>>;
pub struct ComputeCopyLane {
    wave: NativeWave,
    peer_contexts: Vec<Arc<Context>>,
    fences: VecDeque<Fence>,
    proof: Option<ComputeStreamProof>,
    closing: bool,
    submissions: Vec<Result<()>>,
    ranges: Vec<(usize, usize)>,
    unknown: Option<String>,
    drained: bool,
}
impl ComputeCopyLane {
    pub fn new(ordinal: u32, capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(DataFlowError::Invalid(
                "compute copy capacity must be positive".into(),
            ));
        }
        Ok(Self {
            wave: NativeWave::new(Context::shared_auto(ordinal)?, capacity)?,
            peer_contexts: Vec::new(),
            fences: VecDeque::new(),
            proof: None,
            closing: false,
            submissions: Vec::new(),
            ranges: Vec::new(),
            unknown: None,
            drained: false,
        })
    }
    /// A direct D2D/peer lane needs neither pinned staging nor a bounce buffer.
    pub fn new_direct(ordinal: u32) -> Result<Self> {
        Ok(Self { wave: NativeWave::new(Context::shared_auto(ordinal)?, 0)?, peer_contexts:Vec::new(),
            fences: VecDeque::new(), proof: None, closing: false,
            submissions: Vec::new(), ranges: Vec::new(), unknown: None, drained: false })
    }
    pub fn ordinal(&self) -> u32 {
        self.wave.context.ordinal
    }
    pub fn capacity(&self) -> usize {
        self.wave.bytes
    }
    pub fn has_captured_fence(&self) -> bool {
        self.proof.is_some() || !self.fences.is_empty()
    }
    pub fn physical_joined(&self) -> bool {
        !self.wave.pending
    }
    pub fn staging(&mut self) -> Result<&mut [u8]> {
        if self.wave.pending {
            return Err(DataFlowError::Busy(
                "compute staging still has physical users".into(),
            ));
        }
        Ok(self.wave.staging())
    }
    /// Populate one not-yet-enqueued upload region. Outstanding DMA may use
    /// other ranges; never construct a mutable slice over its active bytes.
    pub fn write_staging(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        let end = offset
            .checked_add(bytes.len())
            .filter(|end| *end <= self.capacity())
            .ok_or_else(|| DataFlowError::Invalid("compute staging write range".into()))?;
        if self.closing
            || self.unknown.is_some()
            || self
                .ranges
                .iter()
                .any(|&(left, right)| offset < right && left < end)
        {
            return Err(DataFlowError::Busy(
                "compute staging range already submitted".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.wave.staging.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
        Ok(())
    }
    /// # Safety
    /// All addresses are live, validated and nonaliasing under original grants.
    /// Keep grants and sources through drain, including every failed append.
    /// Invoke on the producing compute thread before its source can be reused.
    pub unsafe fn enqueue(&mut self, stream: u64, copies: &[ComputeCopy]) -> Result<()> {
        if self.closing || self.unknown.is_some() {
            return Err(DataFlowError::Invalid(
                "compute lane closed or uncertain".into(),
            ));
        }
        let context = match completion::compute_context(self.ordinal(), stream) {
            Ok(context) => context,
            Err(error) => {
                self.unknown.get_or_insert_with(|| error.to_string());
                self.wave.pending = true;
                return Err(error);
            }
        };
        let mut ranges = Vec::<(usize, usize, bool)>::new();
        let mut validation = Ok(());
        for copy in copies {
            let (offset, bytes) = match *copy {
                ComputeCopy::Download { offset, bytes, .. }
                | ComputeCopy::Upload { offset, bytes, .. } => (offset, bytes),
                ComputeCopy::Device { .. } | ComputeCopy::Peer { .. } => continue,
            };
            let Some(end) = offset
                .checked_add(bytes)
                .filter(|end| *end <= self.capacity())
            else {
                validation = Err(DataFlowError::Invalid("compute staging range".into()));
                break;
            };
            // Multiple uploads in a single append may share immutable source
            // bytes (history + temporary fanout). Earlier appends cannot.
            if self
                .ranges
                .iter()
                .any(|&(left, right)| offset < right && left < end)
            {
                validation = Err(DataFlowError::Invalid(
                    "compute append reuses active staging".into(),
                ));
                break;
            }
            let upload = matches!(copy, ComputeCopy::Upload { .. });
            if ranges.iter().any(|&(left, right, other_upload)| {
                offset < right && left < end && !(upload && other_upload)
            }) {
                validation = Err(DataFlowError::Invalid(
                    "compute append has conflicting staging accesses".into(),
                ));
                break;
            }
            ranges.push((offset, end, upload));
        }
        // Retain the actual source primary contexts through the submission.
        // Resolve every peer before the first driver access, not halfway through
        // a copy batch; peer addresses never pass through Host staging.
        let kind = self.wave.context.device_kind();
        let peers = copies.iter().filter_map(|copy| match copy {
            ComputeCopy::Peer { source_ordinal, .. } => Some(*source_ordinal), _ => None
        }).map(|ordinal| Context::shared_for_kind(kind, ordinal).map(|context|(ordinal,context)))
          .collect::<Result<std::collections::HashMap<_,_>>>()?;
        self.peer_contexts.extend(peers.values().cloned());
        let submitted = match validation {
            Err(error) => Err(error),
            Ok(()) => {
                self.ranges
                    .extend(ranges.into_iter().map(|(left, right, _)| (left, right)));
                let copies = copies
                    .iter()
                    .map(|copy| match *copy {
                        ComputeCopy::Download {
                            source,
                            offset,
                            bytes,
                        } => Copy::Download {
                            source,
                            staging: offset,
                            bytes,
                        },
                        ComputeCopy::Upload {
                            target,
                            offset,
                            bytes,
                        } => Copy::Upload {
                            target,
                            staging: offset,
                            bytes,
                        },
                        ComputeCopy::Device {
                            source,
                            target,
                            bytes,
                        } => Copy::Device {
                            source,
                            target,
                            bytes,
                        },
                        ComputeCopy::Peer { source, source_ordinal, target, bytes } => Copy::Peer {
                            source, source_context: peers[&source_ordinal].handle as usize, target, bytes,
                        },
                    })
                    .collect::<Vec<_>>();
                self.wave
                    .append_on_stream(&copies, stream as usize as Handle)
            }
        };
        self.wave.pending = true;
        self.submissions.push(submitted);
        // Even rejected geometry owns the source producer's physical boundary.
        match completion::record_compute_context(context, stream) {
            Ok(fence) => self.fences.push_back(Box::pin(fence)),
            Err(error) => {
                self.unknown.get_or_insert_with(|| error.to_string());
                return Err(error);
            }
        }
        Ok(())
    }
    /// Join the submitted prefix without closing the lane or its grants. The
    /// outer result proves physical completion; the inner result reports copy
    /// submission failure. Staging ranges remain reserved so a later append
    /// cannot overwrite an earlier output. No new stream fence is invented.
    ///
    /// Observation is cancellation-safe: futures stay in the lane until ready,
    /// and each completed proof is stored before another await.
    pub async fn checkpoint(&mut self) -> Result<Result<()>> {
        if self.drained {
            return Err(DataFlowError::Invalid(
                "compute lane already drained".into(),
            ));
        }
        while let Some(fence) = self.fences.front_mut() {
            match fence.await {
                Ok(done) => self.proof = Some(done),
                Err(error) => {
                    self.unknown.get_or_insert_with(|| error.to_string());
                }
            }
            self.fences.pop_front();
        }
        if self.unknown.is_some() || (self.wave.pending && self.proof.is_none()) {
            return Err(DataFlowError::Quarantined(
                self.unknown
                    .clone()
                    .unwrap_or_else(|| "compute copy has an unconfirmed physical fence".into()),
            ));
        }
        self.wave.pending = false;
        self.peer_contexts.clear();
        let failure = std::mem::take(&mut self.submissions)
            .into_iter()
            .find_map(Result::err);
        Ok(failure.map_or(Ok(()), Err))
    }
    /// Reuse staging only after this same lane has confirmed every captured
    /// boundary. Existing streaming callers retain append-only ranges unless
    /// they explicitly select this sequential transfer contract.
    pub fn reset_staging_after_checkpoint(&mut self)->Result<()> {
        if self.wave.pending || !self.fences.is_empty() || self.unknown.is_some() || self.closing || self.drained {
            return Err(DataFlowError::Busy("compute staging reset requires its confirmed checkpoint".into()));
        }
        self.ranges.clear();Ok(())
    }
    /// Close submission and join ALL captured streams. An observer may resume
    /// this same drain after cancellation; no fence is moved into that observer.
    pub async fn drain(&mut self) -> Result<(ComputeStreamProof, Result<()>)> {
        if self.drained {
            return Err(DataFlowError::Invalid(
                "compute lane already drained".into(),
            ));
        }
        self.closing = true;
        let result = self.checkpoint().await?;
        let proof = self.proof.take().ok_or_else(|| {
            DataFlowError::Quarantined("compute copy has no captured physical fence".into())
        })?;
        self.drained = true;
        Ok((proof, result))
    }
}

impl Drop for ComputeCopyLane {
    fn drop(&mut self) {
        // The original wave owns uncertain DMA; retain peer primary contexts
        // with it rather than releasing the last driver retain before its fence.
        if self.wave.pending {for context in self.peer_contexts.drain(..) {std::mem::forget(context);}}
    }
}
