//! Actual cross-process registered reads. The service authenticates the source
//! descriptor before this physical capability may submit native addresses.
use super::{Allocation,Completion,MemoryPools,ProducerOutcome,io::IoGuard,pool::StoragePin};
use crate::{core::memory::Access,transfer_engine::{NativeEngine,NativeBuffer,NativeRead,ReadExport,TargetReadSpan},types::{DataFlowError,Result}};
use std::{io::Write, net::TcpStream, sync::OnceLock, task::Poll};

type Digests = Vec<[u8; 32]>;

pub(crate) fn verify_remote_bytes() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("OMNI_FLOW_VERIFY_REMOTE_BYTES").as_deref() == Ok("1"))
}

async fn digest_pins(pins: Vec<StoragePin>, byte_limits: Option<Vec<usize>>) -> Result<Digests> {
    let guard = IoGuard::new(pins);
    let result = async {
        let mut digests = Vec::with_capacity(guard.pins().len());
        for (idx, pin) in guard.pins().iter().enumerate() {
            if let Some(limit) = byte_limits.as_ref().and_then(|v| v.get(idx).copied()) {
                digests.push(pin.content_digest_range(0, limit).await?);
            } else {
                digests.push(pin.content_digest().await?);
            }
        }
        Ok(digests)
    }.await;
    guard.finish(match &result {
        Err(DataFlowError::Quarantined(reason)) => Completion::Unknown(reason.clone()),
        _ => Completion::Complete,
    });
    result
}

async fn digest_packed_pin(pin: StoragePin, ranges: Vec<(usize, usize)>) -> Result<Digests> {
    let guard = IoGuard::new(vec![pin]);
    let result = async {
        let mut digests = Vec::with_capacity(ranges.len());
        for &(offset, bytes) in &ranges {
            digests.push(guard.pins()[0].content_digest_range(offset, bytes).await?);
        }
        Ok(digests)
    }.await;
    guard.finish(match &result {
        Err(DataFlowError::Quarantined(reason)) => Completion::Unknown(reason.clone()),
        _ => Completion::Complete,
    });
    result
}

#[derive(Clone,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteSpan {
    pub address:u64,
    pub bytes:usize,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub region:Option<u64>,
}
#[derive(Clone,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoteSpanRun {
    address:u64,
    bytes:usize,
    count:usize,
    #[serde(default,skip_serializing_if="Option::is_none")]
    region:Option<u64>,
}
const MAX_REMOTE_DESCRIPTOR_SPANS: usize = 65_536;
#[derive(Clone,Debug)]
pub struct RemoteDescriptor {
    pub endpoint:String,pub spans:Vec<RemoteSpan>,pub device:bool,
    pub digests: Option<Digests>,
}
fn is_false(value:&bool)->bool {!*value}

fn compress_remote_spans(spans: &[RemoteSpan]) -> Option<Vec<RemoteSpanRun>> {
    if spans.len() < 2 {
        return None;
    }
    let mut runs: Vec<RemoteSpanRun> = Vec::with_capacity(spans.len().min(64));
    for span in spans {
        let merged = if let Some(prev) = runs.last_mut() {
            let span_bytes = u64::try_from(span.bytes).ok();
            let prev_end = span_bytes
                .and_then(|b| (prev.count as u64).checked_mul(b))
                .and_then(|len| prev.address.checked_add(len));
            if prev.bytes == span.bytes
                && prev.region == span.region
                && prev_end == Some(span.address)
            {
                prev.count += 1;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !merged {
            runs.push(RemoteSpanRun {
                address: span.address,
                bytes: span.bytes,
                count: 1,
                region: span.region,
            });
        }
    }
    (runs.len() < spans.len()).then_some(runs)
}

impl serde::Serialize for RemoteDescriptor {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Wire<'a> {
            endpoint: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            spans: Option<&'a [RemoteSpan]>,
            #[serde(skip_serializing_if = "Option::is_none")]
            span_runs: Option<Vec<RemoteSpanRun>>,
            #[serde(skip_serializing_if = "is_false")]
            device: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            digests: Option<&'a Digests>,
        }
        let (spans, span_runs) = match compress_remote_spans(&self.spans) {
            Some(runs) => (None, Some(runs)),
            None => (Some(self.spans.as_slice()), None),
        };
        Wire {
            endpoint: &self.endpoint,
            spans,
            span_runs,
            device: self.device,
            digests: self.digests.as_ref(),
        }
        .serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for RemoteDescriptor {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            endpoint: String,
            #[serde(default)]
            spans: Option<Vec<RemoteSpan>>,
            #[serde(default)]
            span_runs: Option<Vec<RemoteSpanRun>>,
            #[serde(default)]
            device: bool,
            #[serde(default)]
            digests: Option<Digests>,
        }
        let wire = Wire::deserialize(deserializer)?;
        let spans = match (wire.spans, wire.span_runs) {
            (Some(_), Some(_)) => {
                return Err(serde::de::Error::custom(
                    "remote descriptor cannot specify both spans and span_runs",
                ));
            }
            (Some(spans), None) => {
                if spans.len() > MAX_REMOTE_DESCRIPTOR_SPANS {
                    return Err(serde::de::Error::custom("remote descriptor span bound exceeded"));
                }
                spans
            }
            (None, Some(runs)) => {
                let mut total = 0usize;
                for run in &runs {
                    if run.count == 0 {
                        return Err(serde::de::Error::custom("remote descriptor span_run count must be positive"));
                    }
                    total = total
                        .checked_add(run.count)
                        .filter(|&n| n <= MAX_REMOTE_DESCRIPTOR_SPANS)
                        .ok_or_else(|| serde::de::Error::custom("remote descriptor span_runs bound exceeded"))?;
                }
                let mut expanded = Vec::with_capacity(total);
                for run in runs {
                    let stride = u64::try_from(run.bytes)
                        .map_err(|_| serde::de::Error::custom("remote descriptor span_run stride overflow"))?;
                    for idx in 0..run.count {
                        let offset = (idx as u64)
                            .checked_mul(stride)
                            .ok_or_else(|| serde::de::Error::custom("remote descriptor span_run address overflow"))?;
                        let address = run
                            .address
                            .checked_add(offset)
                            .ok_or_else(|| serde::de::Error::custom("remote descriptor span_run address overflow"))?;
                        expanded.push(RemoteSpan {
                            address,
                            bytes: run.bytes,
                            region: run.region,
                        });
                    }
                }
                expanded
            }
            (None, None) => {
                return Err(serde::de::Error::missing_field("spans"));
            }
        };
        Ok(RemoteDescriptor {
            endpoint: wire.endpoint,
            spans,
            device: wire.device,
            digests: wire.digests,
        })
    }
}

pub struct RemoteSource {
    prepared:Option<Vec<StoragePin>>,active:Option<IoGuard>,exports:Vec<ReadExport>,
    spans_override:Option<Vec<RemoteSpan>>,
    digest_slices:Option<Vec<(usize,usize)>>,
    digest_ranges:Option<Vec<(usize,usize)>>,
    channel:Option<omni_native_runtime::io::unix::CompletionRead>,outcome:Option<ProducerOutcome>,
    digests: Option<Digests>,
}
impl RemoteSource {
    pub(crate) async fn verify_before_export(&mut self) -> Result<()> {
        if verify_remote_bytes() {
            self.capture_digests().await?;
        }
        Ok(())
    }

    async fn capture_digests(&mut self) -> Result<()> {
        let pins = self.prepared.as_ref().ok_or_else(|| DataFlowError::Stale("remote source already exported".into()))?;
        if let Some(slices) = &self.digest_slices {
            let pin = pins[0].retain_completed_read();
            let guard = IoGuard::new(vec![pin]);
            let result = async {
                let mut digests = Vec::with_capacity(slices.len());
                for &(offset, bytes) in slices {
                    digests.push(guard.pins()[0].content_digest_range(offset, bytes).await?);
                }
                Ok::<_, DataFlowError>(digests)
            }.await;
            guard.finish(match &result {
                Err(DataFlowError::Quarantined(reason)) => Completion::Unknown(reason.clone()),
                _ => Completion::Complete,
            });
            self.digests = Some(result?);
            return Ok(());
        }
        if let Some(ranges) = &self.digest_ranges {
            if ranges.iter().any(|&(offset, _)| offset != 0) {
                let retained: Vec<StoragePin> = pins.iter().map(StoragePin::retain_completed_read).collect();
                let guard = IoGuard::new(retained);
                let result = async {
                    let mut digests = Vec::with_capacity(ranges.len());
                    for (pin, &(offset, bytes)) in guard.pins().iter().zip(ranges) {
                        digests.push(pin.content_digest_range(offset, bytes).await?);
                    }
                    Ok::<_, DataFlowError>(digests)
                }.await;
                guard.finish(match &result {
                    Err(DataFlowError::Quarantined(reason)) => Completion::Unknown(reason.clone()),
                    _ => Completion::Complete,
                });
                self.digests = Some(result?);
                return Ok(());
            }
            let limits: Vec<usize> = ranges.iter().map(|&(_, bytes)| bytes).collect();
            self.digests = Some(
                digest_pins(pins.iter().map(StoragePin::retain_completed_read).collect(), Some(limits))
                    .await?,
            );
            return Ok(());
        }
        self.digests = Some(
            digest_pins(pins.iter().map(StoragePin::retain_completed_read).collect(), None)
                .await?,
        );
        Ok(())
    }

    pub fn export(&mut self,channel:TcpStream)->Result<RemoteDescriptor> {
        if self.prepared.is_none() {return Err(DataFlowError::Stale("remote source already exported".into()));}
        if verify_remote_bytes() && self.digests.is_none() {
            return Err(DataFlowError::Invalid("remote source has no integrity digests".into()));
        }
        if omni_native_runtime::io::tcp::is_peer_closed(&channel) {
            return Err(DataFlowError::Transfer("remote receiver closed connection before descriptor export".into()));
        }
        let _ = omni_native_runtime::io::tcp::configure_keepalive(
            &channel,
            omni_native_runtime::io::tcp::DEFAULT_KEEPALIVE_IDLE_SECS,
            omni_native_runtime::io::tcp::DEFAULT_KEEPALIVE_INTERVAL_SECS,
            omni_native_runtime::io::tcp::DEFAULT_KEEPALIVE_COUNT,
            omni_native_runtime::io::tcp::DEFAULT_TCP_USER_TIMEOUT_MS,
        );
        let channel=omni_native_runtime::io::unix::CompletionRead::new_tcp(channel,b"D")?;
        let spans = match self.spans_override.take() {
            Some(spans) => spans,
            None => self.exports.iter().map(|e| RemoteSpan { address: e.address(), bytes: e.len(), region: Some(e.region_id()) }).collect(),
        };
        let descriptor=RemoteDescriptor {endpoint:self.exports[0].endpoint().into(),device:self.exports.iter().any(ReadExport::is_device),
            spans,
            digests:self.digests.take()};
        self.active=Some(IoGuard::new(self.prepared.take().unwrap()));self.channel=Some(channel);Ok(descriptor)
    }
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        if let Some(outcome)=&self.outcome {return Poll::Ready(outcome.clone());}
        let Some(channel)=&mut self.channel else {return Poll::Pending;};
        let outcome=match cx.future(channel) {
            Poll::Pending=>return Poll::Pending,Poll::Ready(Ok(()))=>ProducerOutcome::Complete,
            Poll::Ready(Err(_))=>ProducerOutcome::Unknown("remote receiver lost without native completion fence".into()),
        };
        if matches!(outcome,ProducerOutcome::Unknown(_)) {
            for export in self.exports.drain(..) {std::mem::forget(export);}
        } else {self.exports.clear();}
        self.active.take().unwrap().finish(match &outcome {ProducerOutcome::Unknown(s)=>Completion::Unknown(s.clone()),_=>Completion::Complete});
        self.outcome=Some(outcome.clone());Poll::Ready(outcome)
    }
    pub(crate) async fn drain_async(mut self) -> ProducerOutcome {
        std::future::poll_fn(|cx| {
            let mut poll_cx = crate::memory::PollContext {
                waker: cx.waker(),
                sampling: false,
            };
            self.poll_with(&mut poll_cx)
        })
        .await
    }
}
impl Drop for RemoteSource {
    fn drop(&mut self) {
        if self.active.is_some() {for export in self.exports.drain(..) {std::mem::forget(export);}}
    }
}
pub struct RemoteRead {
    engine:NativeEngine,targets:Vec<NativeBuffer>,descriptor:RemoteDescriptor,source_indices:Vec<usize>,channel:TcpStream,
    packed_slices:Option<Vec<(usize,usize)>>,
    prepared:Option<Vec<StoragePin>>,active:Option<IoGuard>,native:Option<NativeRead>,
    submitted_at:Option<std::time::Instant>,cancelled_at:Option<std::time::Instant>,
    cancelled:bool,outcome:Option<Completion>,
    verification:Option<omni_native_runtime::promise::Promise<Result<Digests>>>,
}
impl RemoteRead {
    /// Completion belongs to the original IO owner, including safe cancellation
    /// and unknown physical outcomes. Batch schedulers only borrow this result.
    pub(crate) fn outcome(&self)->Option<&Completion> {self.outcome.as_ref()}
    pub(crate) fn verified_extent(&self)->(usize,usize) {
        if !matches!(self.outcome,Some(Completion::Complete)) || self.descriptor.digests.is_none() {
            return (0,0);
        }
        (self.source_indices.len(),self.source_indices.iter().map(|index|self.descriptor.spans[*index].bytes).sum())
    }
    pub fn submit(&mut self) {
        let Some(pins)=self.prepared.take() else {return;};
        self.active=Some(IoGuard::new(pins));
        // The upper native owner authenticated every source row and proved
        // skipped rows equivalent to retained immutable target readers.
        if self.source_indices.is_empty() {self.finish(Completion::Complete);return;}
        let spans=if let Some(slices)=&self.packed_slices {
            slices.iter().zip(&self.source_indices).map(|(&(local_offset,_),index)| {
                let s=&self.descriptor.spans[*index];
                TargetReadSpan {target:0,local_offset,remote_address:s.address,bytes:s.bytes,remote_region:s.region}
            }).collect::<Vec<_>>()
        } else {
            self.source_indices.iter().enumerate().map(|(target,index)| {
                let s=&self.descriptor.spans[*index];
                TargetReadSpan {target,local_offset:0,remote_address:s.address,bytes:s.bytes,remote_region:s.region}
            }).collect::<Vec<_>>()
        };
        let submitted=unsafe {self.engine.submit_targets(&self.targets,&self.descriptor.endpoint,&spans)};
        match submitted {Ok(native)=>{self.submitted_at=Some(std::time::Instant::now());self.native=Some(native);},Err(outcome)=>{self.finish(outcome);}}
    }
    pub fn cancel(&mut self) {
        self.cancelled=true;
        self.cancelled_at.get_or_insert_with(std::time::Instant::now);
        if self.prepared.is_some() {
            self.active=Some(IoGuard::new(self.prepared.take().unwrap()));
            self.finish(Completion::FailedSafe("remote read cancelled before native submission".into()));
        }
    }
    /// Poll with bounded active/post-cancel native drain ceilings. If a remote
    /// RDMA peer or RNIC silently blackholes beyond the ceiling, safely
    /// quarantine the native operation and its local buffers instead of hanging
    /// scheduler workers and permits indefinitely.
    pub(crate) fn poll_with_deadline(
        &mut self,
        max_active: std::time::Duration,
        cancel_drain_grace: std::time::Duration,
    ) -> Poll<Completion> {
        match self.poll() {
            Poll::Ready(outcome) => Poll::Ready(outcome),
            Poll::Pending => {
                let reason = if self
                    .cancelled_at
                    .is_some_and(|at| at.elapsed() >= cancel_drain_grace)
                {
                    Some("remote read did not drain after cancellation")
                } else if self
                    .submitted_at
                    .is_some_and(|at| at.elapsed() >= max_active)
                {
                    Some("remote read timed out waiting for native completion fence")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    if let Some(native) = &mut self.native {
                        let outcome = native.quarantine(reason.into());
                        return Poll::Ready(self.finish(outcome));
                    }
                    return Poll::Ready(self.finish(Completion::Unknown(reason.into())));
                }
                Poll::Pending
            }
        }
    }
    pub fn poll(&mut self)->Poll<Completion> {
        if let Some(outcome)=&self.outcome {return Poll::Ready(outcome.clone());}
        if let Some(verification)=&mut self.verification {
            let result=match crate::memory::poll_unobserved(|cx|cx.future(verification)) {
                Poll::Pending=>return Poll::Pending,
                Poll::Ready(result)=>result,
            };
            self.verification.take();
            let outcome=self.verify_result(result);
            let outcome=self.finish(outcome);
            if matches!(outcome,Completion::Complete) {
                let (spans,bytes)=self.verified_extent();
                let record=serde_json::json!({"event":"omni_flow.remote_integrity","algorithm":"blake3",
                    "status":"success","spans":spans,"bytes":bytes});
                let _=std::io::stderr().write_all(format!("[TRANSFER-DIAG] {record}\n").as_bytes());
            }
            return Poll::Ready(outcome);
        }
        let Some(native)=&mut self.native else {return Poll::Pending;};
        let Poll::Ready(outcome)=native.poll() else {return Poll::Pending;};
        if matches!(outcome,Completion::Complete) && self.descriptor.digests.is_some() && !self.cancelled {
            if let Some(slices) = &self.packed_slices {
                let pin = self.active.as_ref().unwrap().pins()[0].retain_completed_read();
                let ranges: Vec<(usize, usize)> = slices
                    .iter()
                    .zip(&self.source_indices)
                    .map(|(&(offset, _), index)| (offset, self.descriptor.spans[*index].bytes))
                    .collect();
                match omni_native_runtime::io::submit(digest_packed_pin(pin, ranges)) {
                    Ok(future)=>{self.verification=Some(future);return Poll::Pending;},
                    Err(error)=>return Poll::Ready(self.finish(Completion::FailedSafe(format!("remote integrity readback could not start: {error}")))),
                }
            } else {
                let pins=self.active.as_ref().unwrap().pins().iter().map(StoragePin::retain_completed_read).collect();
                let limits: Vec<usize> = self
                    .source_indices
                    .iter()
                    .map(|index| self.descriptor.spans[*index].bytes)
                    .collect();
                match omni_native_runtime::io::submit(digest_pins(pins, Some(limits))) {
                    Ok(future)=>{self.verification=Some(future);return Poll::Pending;},
                    Err(error)=>return Poll::Ready(self.finish(Completion::FailedSafe(format!("remote integrity readback could not start: {error}")))),
                }
            }
        }
        Poll::Ready(self.finish(outcome))
    }

    fn verify_result(&self,result:Option<Result<Digests>>)->Completion {
        let actual=match result {
            Some(Ok(digests))=>digests,
            Some(Err(DataFlowError::Quarantined(reason)))=>return Completion::Unknown(reason),
            Some(Err(error))=>return Completion::FailedSafe(format!("remote integrity readback failed: {error}")),
            None=>return Completion::Unknown("remote integrity readback completion lost".into()),
        };
        let expected=self.descriptor.digests.as_ref().expect("verification requires source digests");
        if actual.len()!=self.source_indices.len() {
            return Completion::FailedSafe("remote integrity digest coverage differs from physical read".into());
        }
        for (digest,index) in actual.iter().zip(&self.source_indices) {
            if digest!=&expected[*index] {
                eprintln!("[ERROR] remote transfer integrity mismatch at source span {index}");
                return Completion::FailedSafe(format!("remote transfer integrity mismatch at source span {index}"));
            }
        }
        Completion::Complete
    }
    fn finish(&mut self,mut outcome:Completion)->Completion {
        if !matches!(outcome,Completion::Unknown(_)) {
            // Nonblocking single byte: a failed ACK keeps source pins isolated
            // on the sender. Local native IO completion is already proven for
            // receiver buffers, so report FailedSafe rather than quarantining
            // healthy receiver arenas.
            if let Err(e)=self.channel.write_all(b"D") {
                if matches!(outcome,Completion::Complete) {
                    outcome=Completion::FailedSafe(format!("remote completion delivery failed: {e}"));
                }
            }
        }
        if self.cancelled && matches!(outcome,Completion::Complete) {outcome=Completion::FailedSafe("remote read cancelled after drain".into());}
        self.active.take().unwrap().finish(outcome.clone());self.outcome=Some(outcome.clone());outcome
    }
    pub(crate) async fn drive_to_completion<F>(
        mut self,
        timeout: std::time::Duration,
        mut should_cancel: F,
    ) -> Completion
    where
        F: FnMut() -> bool,
    {
        self.submit();
        let started = std::time::Instant::now();
        let mut cancelled = false;
        let mut poll_step = 0usize;
        loop {
            if !cancelled && (should_cancel() || started.elapsed() >= timeout) {
                self.cancel();
                cancelled = true;
            }
            match self.poll() {
                Poll::Ready(outcome) => return outcome,
                Poll::Pending => {
                    if cancelled && started.elapsed() >= timeout.saturating_add(std::time::Duration::from_secs(5)) {
                        return Completion::Unknown(
                            "remote read did not drain after cancellation/timeout".into(),
                        );
                    }
                    poll_step = poll_step.saturating_add(1);
                    if poll_step <= 8 {
                        omni_native_runtime::task::yield_once().await;
                    } else if poll_step <= 24 {
                        let _ = omni_native_runtime::io::sleep(std::time::Duration::from_micros(20)).await;
                    } else if poll_step <= 40 {
                        let _ = omni_native_runtime::io::sleep(std::time::Duration::from_micros(50)).await;
                    } else {
                        let _ = omni_native_runtime::io::sleep(std::time::Duration::from_micros(100)).await;
                    }
                }
            }
        }
    }
}

impl Drop for RemoteRead {
    fn drop(&mut self) {
        if self.prepared.is_some() {
            // No submit has occurred, so a source-close ACK is a real no-IO
            // proof. Failure remains quarantined on the source connection.
            let _=self.channel.write_all(b"D");
        }
    }
}
impl MemoryPools {
    pub(crate) fn prepare_remote_source(&self,allocations:&[Allocation])->Result<RemoteSource> {
        self.prepare_remote_source_bounded(allocations, None)
    }
    pub(crate) fn prepare_remote_source_bounded(&self,allocations:&[Allocation],byte_limits:Option<&[usize]>)->Result<RemoteSource> {
        let ranges: Option<Vec<(usize, usize)>> = byte_limits.map(|limits| limits.iter().map(|&b| (0, b)).collect());
        self.prepare_remote_source_ranges(allocations, ranges.as_deref())
    }
    pub(crate) fn prepare_remote_source_ranges(&self,allocations:&[Allocation],byte_ranges:Option<&[(usize,usize)]>)->Result<RemoteSource> {
        if let Some(ranges) = byte_ranges {
            if ranges.len() != allocations.len()
                || ranges.iter().zip(allocations).any(|(&(offset, bytes), a)| {
                    bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > a.bytes)
                })
            {
                return Err(DataFlowError::Invalid("remote source byte ranges out of bounds".into()));
            }
        }
        let pins=self.pin_many(&allocations.iter().cloned().map(|a|(a,Access::Read)).collect::<Vec<_>>())?;
        let exports=pins.iter().map(|pin|pin.registered_remote()?.export_read()).collect::<Result<Vec<_>>>()?;
        let spans_override = byte_ranges.map(|ranges| {
            exports
                .iter()
                .zip(ranges)
                .map(|(e, &(offset, bytes))| RemoteSpan { address: e.address() + offset as u64, bytes, region: Some(e.region_id()) })
                .collect()
        });
        let digest_ranges = byte_ranges.map(|ranges| ranges.to_vec());
        Ok(RemoteSource {prepared:Some(pins),active:None,exports,spans_override,digest_slices:None,digest_ranges,channel:None,outcome:None,digests:None})
    }
    pub(crate) fn prepare_remote_source_packed(&self,allocation:&Allocation,slices:&[(usize,usize)])->Result<RemoteSource> {
        if slices.is_empty() {
            return Err(DataFlowError::Invalid("empty packed remote source slices".into()));
        }
        for &(offset, bytes) in slices {
            if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > allocation.bytes) {
                return Err(DataFlowError::Invalid("packed remote source slice bounds".into()));
            }
        }
        let pins = self.pin_many(&[(allocation.clone(), Access::Read)])?;
        let export = pins[0].registered_remote()?.export_read()?;
        let base = export.address();
        let region = Some(export.region_id());
        let spans = slices.iter().map(|&(offset, bytes)| RemoteSpan { address: base + offset as u64, bytes, region }).collect();
        Ok(RemoteSource {
            prepared: Some(pins),
            active: None,
            exports: vec![export],
            spans_override: Some(spans),
            digest_slices: Some(slices.to_vec()),
            digest_ranges: None,
            channel: None,
            outcome: None,
            digests: None,
        })
    }
    /// # Safety
    /// Descriptor/channel were authenticated against exact source epoch and
    /// published physical descriptors by the remote control handshake.
    pub(crate) unsafe fn prepare_remote_read(&self,engine:&NativeEngine,allocations:&[Allocation],
        descriptor:RemoteDescriptor,channel:TcpStream)->Result<RemoteRead> {
        if allocations.is_empty() || allocations.len()!=descriptor.spans.len() {
            return Err(DataFlowError::Invalid("remote source/destination coverage".into()));
        }
        let indices=(0..descriptor.spans.len()).collect::<Vec<_>>();
        self.prepare_remote_read_selected(engine,allocations,descriptor,&indices,channel)
    }
    /// # Safety
    /// The full descriptor/channel are authenticated. The original native
    /// request owner retains immutable target readers and has proved exact
    /// content/component equivalence for every omitted source row. Only the
    /// selected rows may receive Write pins; the original channel is consumed
    /// once, including the all-reused no-IO case.
    pub(crate) unsafe fn prepare_remote_read_selected(&self,engine:&NativeEngine,allocations:&[Allocation],
        descriptor:RemoteDescriptor,source_indices:&[usize],channel:TcpStream)->Result<RemoteRead> {
        if descriptor.spans.is_empty() || allocations.len()!=source_indices.len()
            || source_indices.iter().copied().collect::<std::collections::HashSet<_>>().len()!=source_indices.len()
            || descriptor.spans.iter().any(|s|s.bytes==0 || s.address==0 || s.address.checked_add(s.bytes as u64).is_none())
            || allocations.iter().zip(source_indices).any(|(a,i)|descriptor.spans.get(*i).is_none_or(|s|s.bytes > a.bytes)) {
            return Err(DataFlowError::Invalid("selected remote source/destination coverage".into()));
        }
        if descriptor.digests.as_ref().map_or_else(verify_remote_bytes, |digests|digests.len()!=descriptor.spans.len()) {
            return Err(DataFlowError::Invalid("remote integrity digests missing or incomplete".into()));
        }
        let pins=if allocations.is_empty() {vec![]} else {
            self.pin_many(&allocations.iter().cloned().map(|a|(a,Access::Write)).collect::<Vec<_>>())?
        };
        if descriptor.device && !engine.device_registration_allowed() {return Err(DataFlowError::Invalid("Device remote descriptor requires RDMA receiver".into()));}
        let targets=pins.iter().map(StoragePin::registered_remote).collect::<Result<Vec<_>>>()?;
        channel.set_nonblocking(true)?;
        Ok(RemoteRead {engine:engine.clone(),targets,descriptor,source_indices:source_indices.to_vec(),channel,packed_slices:None,prepared:Some(pins),active:None,native:None,submitted_at:None,cancelled_at:None,cancelled:false,outcome:None,verification:None})
    }
    /// # Safety
    /// Descriptor/channel were authenticated against exact source epoch and
    /// published physical descriptors by the remote control handshake.
    pub(crate) unsafe fn prepare_remote_read_packed(&self,engine:&NativeEngine,allocation:&Allocation,
        slices:&[(usize,usize)],descriptor:RemoteDescriptor,channel:TcpStream)->Result<RemoteRead> {
        if slices.is_empty() || slices.len()!=descriptor.spans.len() {
            return Err(DataFlowError::Invalid("packed remote source/destination coverage".into()));
        }
        let indices=(0..descriptor.spans.len()).collect::<Vec<_>>();
        self.prepare_remote_read_packed_selected(engine,allocation,slices,descriptor,&indices,channel)
    }
    /// # Safety
    /// The full descriptor/channel are authenticated. Selected spans land into
    /// disjoint validated sub-ranges of one contiguous staging allocation.
    pub(crate) unsafe fn prepare_remote_read_packed_selected(&self,engine:&NativeEngine,allocation:&Allocation,
        slices:&[(usize,usize)],descriptor:RemoteDescriptor,source_indices:&[usize],channel:TcpStream)->Result<RemoteRead> {
        if descriptor.spans.is_empty() || slices.len()!=source_indices.len()
            || source_indices.iter().copied().collect::<std::collections::HashSet<_>>().len()!=source_indices.len()
            || descriptor.spans.iter().any(|s|s.bytes==0 || s.address==0 || s.address.checked_add(s.bytes as u64).is_none()) {
            return Err(DataFlowError::Invalid("selected packed remote source/destination coverage".into()));
        }
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(slices.len());
        for (&(offset, bytes), &src_idx) in slices.iter().zip(source_indices) {
            let Some(span) = descriptor.spans.get(src_idx) else {
                return Err(DataFlowError::Invalid("selected packed remote source index out of range".into()));
            };
            let Some(end) = offset.checked_add(bytes) else {
                return Err(DataFlowError::Invalid("packed remote read slice overflow".into()));
            };
            if bytes == 0 || end > allocation.bytes || span.bytes > bytes {
                return Err(DataFlowError::Invalid("packed remote read slice bounds".into()));
            }
            ranges.push((offset, end));
        }
        ranges.sort_unstable_by_key(|&(start, _)| start);
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(DataFlowError::Invalid("packed remote read target slices overlap".into()));
        }
        if descriptor.digests.as_ref().map_or_else(verify_remote_bytes, |digests|digests.len()!=descriptor.spans.len()) {
            return Err(DataFlowError::Invalid("remote integrity digests missing or incomplete".into()));
        }
        let pins = if slices.is_empty() {
            vec![]
        } else {
            self.pin_many(&[(allocation.clone(), Access::Write)])?
        };
        if descriptor.device && !engine.device_registration_allowed() {
            return Err(DataFlowError::Invalid("Device remote descriptor requires RDMA receiver".into()));
        }
        let targets = pins.iter().map(StoragePin::registered_remote).collect::<Result<Vec<_>>>()?;
        channel.set_nonblocking(true)?;
        Ok(RemoteRead {
            engine: engine.clone(),
            targets,
            descriptor,
            source_indices: source_indices.to_vec(),
            channel,
            packed_slices: Some(slices.to_vec()),
            prepared: Some(pins),
            active: None,
            native: None,
            submitted_at: None,
            cancelled_at: None,
            cancelled: false,
            outcome: None,
            verification: None,
        })
    }
}

#[cfg(all(test, feature="native-transfer-tests"))]
mod integrity_tests {
    use super::*;
    use crate::{memory::{Location,StorageMedium}, transfer_engine::Protocol};
    use std::{net::TcpListener,path::Path,time::{Duration,Instant}};

    #[test]
    fn remote_integrity_verifies_selected_bytes_and_rejects_mismatch() {
        let sdk=std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("real TransferEngine");
        let engine=||NativeEngine::new(Path::new(&sdk),"127.0.0.1",0,Protocol::Tcp).unwrap();
        let sender=engine();let receiver=engine();
        let source=MemoryPools::new("source".into(),1).unwrap();
        let target=MemoryPools::new("target".into(),2).unwrap();
        let location=|endpoint:&str,epoch|Location {endpoint:endpoint.into(),epoch,pool:"host".into(),
            storage:StorageMedium::Host {numa:None,pinned:false}};
        let from=location("source",1);let to=location("target",2);
        source.register_registered_host(from.clone(),2,4096,&sender).unwrap();
        target.register_registered_host(to.clone(),2,4096,&receiver).unwrap();
        let payloads=[vec![41;4096],vec![93;4096]];
        let send=source.allocate_batch(&from,4096,2).unwrap();
        let recv=target.allocate_batch(&to,4096,2).unwrap();
        for (allocation,bytes) in send.iter().zip(&payloads) {
            assert!(matches!(source.write(allocation,bytes),Completion::Complete));
        }
        for corrupt in [false,true] {
            let listener=TcpListener::bind("127.0.0.1:0").unwrap();
            let input=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let output=listener.accept().unwrap().0;
            let mut export=source.prepare_remote_source(&send).unwrap();
            omni_native_runtime::task::block_on(export.capture_digests()).unwrap();
            let mut descriptor=export.export(output).unwrap();
            for (digest,bytes) in descriptor.digests.as_ref().unwrap().iter().zip(&payloads) {
                assert_eq!(digest,blake3::hash(bytes).as_bytes());
            }
            if corrupt {descriptor.digests.as_mut().unwrap()[1][0]^=1;}
            let mut read=unsafe {target.prepare_remote_read_selected(&receiver,&recv,descriptor,&[1,0],input)}.unwrap();
            read.submit();
            let until=Instant::now()+Duration::from_secs(10);
            let outcome=loop {
                if let Poll::Ready(outcome)=read.poll() {break outcome;}
                assert!(Instant::now()<until);
                std::thread::yield_now();
            };
            if corrupt {
                assert!(matches!(outcome,Completion::FailedSafe(ref message) if message.contains("integrity mismatch")));
            } else {
                assert!(matches!(outcome,Completion::Complete));
                assert_eq!(target.read(&recv[0]).unwrap(),payloads[1]);
                assert_eq!(target.read(&recv[1]).unwrap(),payloads[0]);
            }
            loop {
                match export.poll() {
                    Poll::Ready(ProducerOutcome::Complete)=>break,
                    Poll::Ready(other)=>panic!("source release failed: {other:?}"),
                    Poll::Pending=>(),
                }
                assert!(Instant::now()<until);
                std::thread::yield_now();
            }
        }
    }
}

#[cfg(test)]
mod wire_codec_tests {
    use super::*;

    #[test]
    fn remote_descriptor_run_length_wire_codec_compresses_contiguous_runs_and_preserves_legacy_compat() {
        let mut spans = Vec::new();
        for layer in 0..14u64 {
            let base = 0x1000_0000 + layer * 0x0100_0000;
            let mr = Some(1000 + layer);
            for page in 0..65u64 {
                spans.push(RemoteSpan {
                    address: base + page * 73_728,
                    bytes: 73_728,
                    region: mr,
                });
            }
        }
        let desc = RemoteDescriptor {
            endpoint: "10.10.0.1:15628".into(),
            spans: spans.clone(),
            device: true,
            digests: None,
        };
        let encoded = serde_json::to_string(&desc).unwrap();
        assert!(encoded.contains("\"span_runs\""), "expected run-length compression on contiguous spans");
        assert!(!encoded.contains("\"spans\""), "compressed wire form should omit raw spans");
        assert!(encoded.len() < 1500, "910 contiguous spans should fit in 1 Ethernet MTU, got {} bytes", encoded.len());
        let decoded: RemoteDescriptor = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.endpoint, desc.endpoint);
        assert!(decoded.device);
        assert_eq!(decoded.spans, spans);

        // Non-contiguous or different-MR spans never merge incorrectly.
        let mixed = RemoteDescriptor {
            endpoint: "peer".into(),
            spans: vec![
                RemoteSpan { address: 0x1000, bytes: 64, region: Some(1) },
                RemoteSpan { address: 0x1040, bytes: 64, region: Some(2) },
                RemoteSpan { address: 0x2000, bytes: 64, region: Some(2) },
                RemoteSpan { address: 0x2040, bytes: 64, region: Some(2) },
            ],
            device: false,
            digests: None,
        };
        let mixed_json = serde_json::to_string(&mixed).unwrap();
        let mixed_back: RemoteDescriptor = serde_json::from_str(&mixed_json).unwrap();
        assert_eq!(mixed_back.spans, mixed.spans);

        // Legacy raw spans JSON deserializes identically.
        let legacy: RemoteDescriptor = serde_json::from_str(
            r#"{"endpoint":"peer","spans":[{"address":4096,"bytes":64}]}"#,
        )
        .unwrap();
        assert_eq!(legacy.spans, vec![RemoteSpan { address: 4096, bytes: 64, region: None }]);

        // Reject invalid / oversized span_runs safely.
        assert!(serde_json::from_str::<RemoteDescriptor>(
            r#"{"endpoint":"peer","span_runs":[{"address":0,"bytes":64,"count":0}]}"#
        ).is_err());
        assert!(serde_json::from_str::<RemoteDescriptor>(
            r#"{"endpoint":"peer","span_runs":[{"address":0,"bytes":64,"count":100000}]}"#
        ).is_err());
    }
}
