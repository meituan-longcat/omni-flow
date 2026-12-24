//! Borrowed framework storage: layout and physical reads, never MM ownership.
use crate::{tmp_param::TensorSpec,types::{DataFlowError,Result}};
use super::backends::device::ExternalDeviceRead;

#[derive(Clone)]
pub struct TensorReadPlan {pub(crate) address:u64,spec:TensorSpec,strides:Vec<usize>,bytes:usize,run_elements:usize,start:usize}
impl TensorReadPlan {
    /// The caller retains immutable storage covering spec.span_end() until read
    /// completion. Pointer validity cannot be inferred from a numeric address.
    pub unsafe fn new(address:u64,spec:TensorSpec)->Result<Self> {
        let bytes=spec.byte_len()?;let span=spec.span_end()?;let strides=spec.strides()?;
        if bytes>0 && address==0 || address.checked_add(span as u64).is_none_or(|v|v>usize::MAX as u64) {
            return Err(DataFlowError::Invalid("external tensor address range".into()));
        }
        let mut run_elements=1usize;
        for (&size,&stride) in spec.shape.iter().zip(&strides).rev() {
            if size!=1 && stride!=run_elements {break;}
            run_elements=run_elements.checked_mul(size).ok_or_else(||DataFlowError::Invalid("external tensor run overflow".into()))?;
        }
        Ok(Self {address,spec,strides,bytes,run_elements:run_elements.max(1),start:0})
    }
    /// Bound a logical contiguous interval while retaining the original
    /// strided storage layout. Used for bounded terminal service replies.
    pub fn window(mut self,start:usize,elements:usize)->Result<Self> {
        let width=self.spec.element_bytes();
        if start.checked_add(elements).is_none_or(|n|n>self.bytes/width) {
            return Err(DataFlowError::Invalid("tensor read window exceeds shape".into()));
        }
        self.start=start;self.bytes=elements*width;Ok(self)
    }
    pub fn bytes(&self)->usize {self.bytes}
    /// Borrowed logical runs only; the caller retains the original storage.
    pub fn ranges(&self)->Ranges<'_> {Ranges {plan:self,linear:0}}
    /// Same immutable borrowed storage contract as new(). CPU copies never
    /// dereference CUDA addresses and do not construct Python lists.
    pub unsafe fn read_cpu(&self)->Vec<u8> {
        let mut output=vec![0;self.bytes];
        for (source,target,bytes) in self.ranges() {
            std::ptr::copy_nonoverlapping(source as *const u8,output.as_mut_ptr().add(target),bytes);
        }
        output
    }
}
pub struct Ranges<'a> {plan:&'a TensorReadPlan,linear:usize}
impl Iterator for Ranges<'_> {
    type Item=(u64,usize,usize);
    fn next(&mut self)->Option<Self::Item> {
        let p=self.plan;let width=p.spec.element_bytes();let count=p.bytes/width;
        if self.linear>=count {return None;}
        let target=self.linear*width;let mut index=p.start+self.linear;let mut offset=p.spec.offset;
        for axis in (0..p.spec.shape.len()).rev() {
            offset+=(index%p.spec.shape[axis])*p.strides[axis]*width;
            index/=p.spec.shape[axis];
        }
        let elements=(p.run_elements-(p.start+self.linear)%p.run_elements).min(count-self.linear).min(super::pool::STAGING_BYTES/width);
        self.linear+=elements;
        Some((p.address+offset as u64,target,elements*width))
    }
}
/// Validated, grant-owned CPU destinations in logical tensor order. This is
/// only a borrowed copy layout; the caller retains all allocation/IO owners.
pub(in crate::memory) struct HostSink<'a> {views:&'a [super::HostView],index:usize,offset:usize,written:usize,bytes:usize}
impl<'a> HostSink<'a> {
    pub(in crate::memory) fn new(views:&'a [super::HostView],bytes:usize)->Result<Self> {
        let mut total=0usize;let mut intervals=Vec::with_capacity(views.len());
        for view in views {
            let end=view.address.checked_add(view.bytes).filter(|_|view.address!=0 && view.bytes!=0)
                .ok_or_else(||DataFlowError::Invalid("external Host destination range".into()))?;
            total=total.checked_add(view.bytes).ok_or_else(||DataFlowError::Invalid("external Host destination bytes".into()))?;
            intervals.push((view.address,end));
        }
        intervals.sort_unstable();
        if total!=bytes || intervals.windows(2).any(|v|v[0].1>v[1].0) {
            return Err(DataFlowError::Invalid("external Host destination coverage/alias".into()));
        }
        Ok(Self {views,index:0,offset:0,written:0,bytes})
    }
    pub(in crate::memory) unsafe fn write(&mut self,target:usize,mut source:&[u8])->Result<()> {
        if target!=self.written || source.len()>self.bytes-self.written {
            return Err(DataFlowError::Invalid("external Host copy order/coverage".into()));
        }
        while !source.is_empty() {
            let view=&self.views[self.index];let count=source.len().min(view.bytes-self.offset);
            std::ptr::copy_nonoverlapping(source.as_ptr(),(view.address+self.offset) as *mut u8,count);
            self.written+=count;self.offset+=count;source=&source[count..];
            if self.offset==view.bytes {self.index+=1;self.offset=0;}
        }
        Ok(())
    }
    pub(in crate::memory) fn finish(&self)->Result<()> {
        if self.written!=self.bytes {return Err(DataFlowError::Invalid("external Host incomplete copy".into()));}Ok(())
    }
}

/// Records the producer stream before handing source ownership to native IO.
/// Retain the source on an unknown DMA fence; an error is not completion proof.
pub struct ExternalTensorRead {plan:TensorReadPlan,device:Option<ExternalDeviceRead>,batch_joined:bool}
impl ExternalTensorRead {
    /// Validate the shared device-copy ABI during engine startup. CPU callers
    /// do not need a CUDA library; declared device history must fail early.
    pub fn validate_batch_device_backend()->Result<()> {
        super::backends::device::batch_copy::validate_backend()
    }
    pub unsafe fn new(plan:TensorReadPlan,device:Option<(u32,u64)>)->Result<Self> {
        let device=device.map(|(ordinal,stream)|ExternalDeviceRead::new(ordinal,stream)).transpose()?;
        Ok(Self {plan,device,batch_joined:true})
    }
    /// The caller owns an immutable, physically ready read grant for the whole
    /// plan and retains it until physical_joined(). No producer stream is
    /// inferred; ready means its actual prior producer fence already completed.
    pub unsafe fn from_ready(plan:TensorReadPlan,device:Option<u32>)->Result<Self> {
        Ok(Self {plan,device:device.map(|d|ExternalDeviceRead::ready(d)).transpose()?,batch_joined:true})
    }
    /// Drain the captured producer even when allocation/cancellation prevents
    /// copying. This does not clear an uncertain DMA completion state.
    pub async fn join_source(&mut self)->Result<()> {
        match &mut self.device {Some(device)=>device.join_source().await,None=>Ok(())}
    }
    pub fn bytes(&self)->usize {self.plan.bytes()}
    pub fn spec(&self)->&TensorSpec {&self.plan.spec}
    /// The declared source device; None identifies an ordinary Host read.
    pub fn device_ordinal(&self)->Option<u32> {self.device.as_ref().map(ExternalDeviceRead::ordinal)}
    pub async unsafe fn read(&mut self)->Result<Vec<u8>> {
        let mut output=vec![0;self.plan.bytes()];
        let views=if output.is_empty() {vec![]} else {vec![super::HostView {address:output.as_mut_ptr() as usize,bytes:output.len()}]};
        self.copy_to_host(&views).await?;Ok(output)
    }
    /// Copy directly into existing CPU write grants without a full-size
    /// intermediate allocation. CUDA still uses the bounded pinned DMA lanes.
    /// # Safety
    /// Retain exclusive, CPU-only destination grants across this Future. Their
    /// storage must not alias the source and must outlive physical completion.
    /// Source ownership follows the same immutable/fence contract as read().
    pub async unsafe fn copy_to_host(&mut self,views:&[super::HostView])->Result<()> {
        if !self.batch_joined {return Err(DataFlowError::Quarantined("previous batch copy fence unknown".into()));}
        let mut sink=HostSink::new(views,self.plan.bytes())?;
        match &mut self.device {
            Some(device)=>device.copy_to_host(&self.plan,&mut sink).await?,
            None=>for (source,target,bytes) in self.plan.ranges() {
                sink.write(target,std::slice::from_raw_parts(source as *const u8,bytes))?;
            },
        }
        sink.finish()
    }
    /// One bulk operator over all request/field spans, with no MM ownership.
    /// Returns actual CUDA kernel launches, or one native operation for a
    /// nonempty Host-only vector copy. Large GPU payloads use bounded waves.
    /// All destinations must be exclusive live Host grants; callers retain
    /// every source and grant through physical completion, including errors.
    /// Destinations must not alias any source; source bytes remain immutable.
    pub async unsafe fn copy_to_host_batch(copies:&mut [(&mut Self,&[super::HostView])],zero:&[super::HostView])->Result<usize> {
        Self::copy_to_host_batch_observed(copies,zero,None).await
    }
    /// Same physical operation with optional diagnostic attribution. The identity
    /// selects no algorithm, grants no access, and is never a lifetime owner.
    pub async unsafe fn copy_to_host_batch_observed(copies:&mut [(&mut Self,&[super::HostView])],zero:&[super::HostView],observation:Option<crate::diagnostics::Identity>)->Result<usize> {
        use super::backends::device::batch_copy::{ByteCopy,execute};
        static DIAGNOSTICS:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        let planning_started=DIAGNOSTICS.get_or_init(||std::env::var("OMNI_FLOW_NATIVE_IO_DIAGNOSTICS").is_ok_and(|v|v=="1"))
            .then(||(std::time::Instant::now(),crate::util::thread_cpu_ns()));
        let mut operations=Vec::new();let mut writes=Vec::new();
        for (reader,views) in copies.iter() {
            if !reader.batch_joined {return Err(DataFlowError::Quarantined("previous batch copy fence unknown".into()));}
            HostSink::new(views,reader.bytes())?;
            let mut index=0;let mut offset=0;
            for (mut source,_,mut bytes) in reader.plan.ranges() {
                while bytes!=0 {
                    let view=&views[index];let count=bytes.min(view.bytes-offset);
                    let target=view.address+offset;
                    operations.push(ByteCopy {source,target:target as u64,bytes:count,device:reader.device.as_ref().map(ExternalDeviceRead::ordinal)});
                    writes.push((target,target+count));
                    bytes-=count;source+=count as u64;offset+=count;
                    if offset==view.bytes {index+=1;offset=0;}
                }
            }
        }
        writes.sort_unstable();
        if writes.windows(2).any(|v|v[0].1>v[1].0) {return Err(DataFlowError::Invalid("batch Host destinations overlap".into()));}
        // Zero only holes: memset and payload descriptors must never race.
        let mut zeros=zero.iter().map(|v|v.address.checked_add(v.bytes).filter(|_|v.address!=0)
            .map(|end|(v.address,end)).ok_or_else(||DataFlowError::Invalid("batch zero range".into()))).collect::<Result<Vec<_>>>()?;
        zeros.sort_unstable();
        if zeros.windows(2).any(|v|v[0].1>v[1].0) {return Err(DataFlowError::Invalid("batch zero destinations overlap".into()));}
        visit_zero_holes(&writes,&zeros,|start,end|operations.push(ByteCopy {
            source:0,target:start as u64,bytes:end-start,device:None}));
        if let Some((started,cpu_started))=planning_started {
            // No await has occurred since the clocks were captured: this is
            // CPU on the same native thread, separate from DMA/fence waiting.
            let cpu_us=crate::util::thread_cpu_ns().saturating_sub(cpu_started)/1000;
            eprintln!("[native.io.batch_copy.plan] sources={} writes={} zeros={} operations={} source_bytes={} zero_hole_bytes={} planning_us={} planning_cpu_us={}",
                copies.len(),writes.len(),zeros.len(),operations.len(),copies.iter().map(|(reader,_)|reader.bytes()).sum::<usize>(),
                operations.iter().filter(|o|o.source==0).map(|o|o.bytes).sum::<usize>(),started.elapsed().as_micros(),cpu_us);
        }
        let joining=copies.iter_mut().map(|(reader,_)|Box::pin(reader.join_source()) as std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send+'_>>).collect::<Vec<_>>();
        let joined=omni_native_runtime::task::collect_bounded(joining,std::num::NonZeroUsize::new(64).unwrap()).await;
        joined.into_iter().collect::<Result<Vec<_>>>()?;
        let mut devices=operations.iter().filter_map(|o|o.device).collect::<Vec<_>>();devices.sort_unstable();devices.dedup();
        if devices.is_empty() {
            // Same-process CPU->CPU copy over already-validated disjoint destinations.
            // Check source/destination non-aliasing before executing fast user-space memcpy
            // (avoiding kernel `process_vm_readv` page-pinning overhead).
            for copy in operations.iter().filter(|copy| copy.source != 0) {
                let src_start = copy.source as usize;
                let src_end = src_start
                    .checked_add(copy.bytes)
                    .ok_or_else(|| DataFlowError::Invalid("batch Host source overflow".into()))?;
                let pos = writes.partition_point(|&(w_start, _)| w_start < src_end);
                if pos > 0 && writes[pos - 1].1 > src_start {
                    return Err(DataFlowError::Invalid("batch Host source aliases destination".into()));
                }
            }
            const PARALLEL_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;
            const CHUNK_SPLIT_BYTES: usize = 2 * 1024 * 1024;
            let total_bytes: usize = operations.iter().map(|copy| copy.bytes).sum();
            if total_bytes >= PARALLEL_THRESHOLD_BYTES {
                let mut chunks: Vec<(u64, u64, usize)> = Vec::with_capacity(operations.len());
                for copy in &operations {
                    let mut rem = copy.bytes;
                    let mut offset = 0usize;
                    while rem > 0 {
                        let take = rem.min(CHUNK_SPLIT_BYTES);
                        let src = if copy.source == 0 { 0 } else { copy.source + offset as u64 };
                        chunks.push((src, copy.target + offset as u64, take));
                        offset += take;
                        rem -= take;
                    }
                }
                let threads = (total_bytes / PARALLEL_THRESHOLD_BYTES).clamp(2, 8).min(chunks.len());
                if threads >= 2 {
                    let per_thread = (chunks.len() + threads - 1) / threads;
                    std::thread::scope(|scope| {
                        for slice in chunks.chunks(per_thread) {
                            scope.spawn(move || {
                                for &(src, dst, bytes) in slice {
                                    if src == 0 {
                                        std::ptr::write_bytes(dst as *mut u8, 0, bytes);
                                    } else {
                                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
                                    }
                                }
                            });
                        }
                    });
                } else {
                    for &(src, dst, bytes) in &chunks {
                        if src == 0 {
                            std::ptr::write_bytes(dst as *mut u8, 0, bytes);
                        } else {
                            std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
                        }
                    }
                }
            } else {
                for copy in operations.iter().filter(|copy|copy.source==0) {std::ptr::write_bytes(copy.target as *mut u8,0,copy.bytes);}
                for copy in operations.iter().filter(|copy|copy.source!=0) {
                    std::ptr::copy_nonoverlapping(copy.source as *const u8, copy.target as *mut u8, copy.bytes);
                }
            }
            return Ok(usize::from(!operations.is_empty()));
        }
        let mut launches=0;
        for ordinal in devices.iter().copied() {
            let group=operations.iter().filter(|o|o.device==Some(ordinal)||(o.device.is_none() && ordinal==devices[0])).copied().collect::<Vec<_>>();
            for (reader,_) in copies.iter_mut().filter(|(r,_)|r.device.as_ref().map(ExternalDeviceRead::ordinal).unwrap_or(devices[0])==ordinal) {
                reader.batch_joined=false;
                if let Some(device)=&mut reader.device {device.set_batch_joined(false);}
            }
            let result=execute(ordinal,&group,observation).await;
            let physical=result.is_ok();
            for (reader,_) in copies.iter_mut().filter(|(r,_)|r.device.as_ref().map(ExternalDeviceRead::ordinal).unwrap_or(devices[0])==ordinal) {
                reader.batch_joined=physical;
                if let Some(device)=&mut reader.device {device.set_batch_joined(physical);}
            }
            launches+=result??;
        }
        Ok(launches)
    }
    pub fn physical_joined(&self)->bool {self.batch_joined && self.device.as_ref().is_none_or(ExternalDeviceRead::physical_joined)}
}

/// Exclusive framework destination, restored from logical contiguous bytes.
/// Uses the same bounded DMA lanes as capture; this owns no MM resources.
pub struct ExternalTensorWrite {
    plan: TensorReadPlan,
    device: Option<ExternalDeviceRead>,
}
impl ExternalTensorWrite {
    /// # Safety
    /// Retain exclusive destination storage through physical completion. The
    /// supplied stream must cover every preceding access to that storage.
    /// On uncertain completion retain/quarantine the storage, even on error.
    pub unsafe fn new(address: u64, spec: TensorSpec, device: Option<(u32, u64)>) -> Result<Self> {
        let plan = TensorReadPlan::new(address, spec)?;
        // Reject overlapping destinations, including broadcast views. Sorting
        // dimensions accepts transposed and padded slots without assuming a
        // backend's layout. Empty tensors have no writable addresses.
        if plan.bytes != 0 {
            let mut axes: Vec<_> = plan
                .spec
                .shape
                .iter()
                .copied()
                .zip(plan.strides.iter().copied())
                .filter(|(size, _)| *size > 1)
                .collect();
            axes.sort_unstable_by_key(|(_, stride)| *stride);
            let mut span = 1usize;
            for (size, stride) in axes {
                if stride < span {
                    return Err(DataFlowError::Invalid(
                        "external tensor destination overlaps".into(),
                    ));
                }
                span = (size - 1)
                    .checked_mul(stride)
                    .and_then(|n| n.checked_add(span))
                    .ok_or_else(|| {
                        DataFlowError::Invalid("external tensor destination span overflow".into())
                    })?;
            }
        }
        let device = device
            .map(|(ordinal, stream)| ExternalDeviceRead::new(ordinal, stream))
            .transpose()?;
        Ok(Self { plan, device })
    }
    /// # Safety
    /// Source must not alias the destination. The destination exclusivity and
    /// lifetime contract of new() applies until physical_joined() is true.
    /// Await through the shared owned-Future bridge; do not drop an active DMA.
    pub async unsafe fn copy_from_host(&mut self, source: &[u8]) -> Result<()> {
        if source.len() != self.plan.bytes() {
            return Err(DataFlowError::Invalid(
                "external tensor restore byte count".into(),
            ));
        }
        match &mut self.device {
            Some(device) => device.copy_from_host(&self.plan, source).await,
            None => {
                for (target, offset, bytes) in self.plan.ranges() {
                    std::ptr::copy_nonoverlapping(
                        source.as_ptr().add(offset),
                        target as *mut u8,
                        bytes,
                    );
                }
                Ok(())
            }
        }
    }
    /// Restore logical tensor bytes from grant-owned physical segments. All
    /// segments are validated before IO; each DMA retains the original fence.
    pub async unsafe fn copy_from_host_views(&mut self,views:&[super::HostView])->Result<()> {
        let width=self.plan.spec.element_bytes();let mut total=0usize;
        for view in views {
            if view.address==0 || view.bytes==0 || view.bytes%width!=0 || view.address.checked_add(view.bytes).is_none() {
                return Err(DataFlowError::Invalid("external segmented restore geometry".into()));
            }
            total=total.checked_add(view.bytes).ok_or_else(||DataFlowError::Invalid("external segmented restore overflow".into()))?;
        }
        if total!=self.plan.bytes() {return Err(DataFlowError::Invalid("external segmented restore coverage".into()));}
        let mut offset=0;
        for view in views {
            let plan=self.plan.clone().window(offset/width,view.bytes/width)?;
            let source=std::slice::from_raw_parts(view.address as *const u8,view.bytes);
            match &mut self.device {
                Some(device)=>device.copy_from_host(&plan,source).await?,
                None=>for (target,start,bytes) in plan.ranges() {std::ptr::copy_nonoverlapping(source.as_ptr().add(start),target as *mut u8,bytes);},
            }
            offset+=view.bytes;
        }
        Ok(())
    }
    /// Coalesce multiple Host->Device segmented restores into shared bounded
    /// DMA waves per GPU ordinal. Preserves all validation and physical fence
    /// guarantees of `copy_from_host_views`.
    pub async unsafe fn copy_from_host_views_batch(
        writes: &mut [(&mut Self, &[super::HostView])],
    ) -> Result<()> {
        if writes.is_empty() {
            return Ok(());
        }
        let mut by_device: std::collections::BTreeMap<u32, Vec<(u64, usize, usize)>> =
            std::collections::BTreeMap::new();
        let mut host_copies: Vec<(u64, usize, usize)> = Vec::new();
        for (writer, views) in writes.iter() {
            let width = writer.plan.spec.element_bytes();
            let mut total = 0usize;
            for view in *views {
                if view.address == 0
                    || view.bytes == 0
                    || view.bytes % width != 0
                    || view.address.checked_add(view.bytes).is_none()
                {
                    return Err(DataFlowError::Invalid(
                        "external segmented restore geometry".into(),
                    ));
                }
                total = total.checked_add(view.bytes).ok_or_else(|| {
                    DataFlowError::Invalid("external segmented restore overflow".into())
                })?;
            }
            if total != writer.plan.bytes() {
                return Err(DataFlowError::Invalid(
                    "external segmented restore coverage".into(),
                ));
            }
            let ordinal = writer.device.as_ref().map(ExternalDeviceRead::ordinal);
            let mut offset = 0usize;
            for view in *views {
                let plan = writer.plan.clone().window(offset / width, view.bytes / width)?;
                for (target, start, bytes) in plan.ranges() {
                    if bytes == 0 {
                        continue;
                    }
                    let src_addr = view.address + start;
                    match ordinal {
                        Some(ord) => by_device.entry(ord).or_default().push((target, src_addr, bytes)),
                        None => host_copies.push((target, src_addr, bytes)),
                    }
                }
                offset += view.bytes;
            }
        }
        let joining = writes
            .iter_mut()
            .map(|(writer, _)| {
                Box::pin(writer.join_destination())
                    as std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + '_>>
            })
            .collect::<Vec<_>>();
        let joined = omni_native_runtime::task::collect_bounded(
            joining,
            std::num::NonZeroUsize::new(64).unwrap(),
        )
        .await;
        joined.into_iter().collect::<Result<Vec<_>>>()?;
        for (target, src_addr, bytes) in host_copies {
            std::ptr::copy_nonoverlapping(src_addr as *const u8, target as *mut u8, bytes);
        }
        for (ordinal, items) in by_device {
            for (writer, _) in writes
                .iter_mut()
                .filter(|(w, _)| w.device.as_ref().map(ExternalDeviceRead::ordinal) == Some(ordinal))
            {
                if let Some(device) = &mut writer.device {
                    device.set_batch_joined(false);
                }
            }
            let result = ExternalDeviceRead::copy_from_host_batch(ordinal, &items).await;
            let ok = result.is_ok();
            for (writer, _) in writes
                .iter_mut()
                .filter(|(w, _)| w.device.as_ref().map(ExternalDeviceRead::ordinal) == Some(ordinal))
            {
                if let Some(device) = &mut writer.device {
                    device.set_batch_joined(ok);
                }
            }
            result?;
        }
        Ok(())
    }
    /// Drain prior compute even if validation/cancellation prevented a copy.
    pub async fn join_destination(&mut self) -> Result<()> {
        match &mut self.device {
            Some(device) => device.join_source().await,
            None => Ok(()),
        }
    }
    pub fn physical_joined(&self) -> bool {
        self.device
            .as_ref()
            .is_none_or(ExternalDeviceRead::physical_joined)
    }
}


/// Both inputs are sorted, internally disjoint intervals, validated before
/// any destination mutation. Keep a write spanning successive zero intervals;
/// discard only writes that end before the next interval starts.
fn visit_zero_holes(writes:&[(usize,usize)],zeros:&[(usize,usize)],mut hole:impl FnMut(usize,usize)) {
    let mut first=0;
    for &(start,end) in zeros {
        while first<writes.len() && writes[first].1<=start {first+=1;}
        let mut cursor=start;
        for &(left,right) in &writes[first..] {
            if right<=cursor {continue;}if left>=end {break;}
            if cursor<left {hole(cursor,left);}
            cursor=cursor.max(right).min(end);
        }
        if cursor<end {hole(cursor,end);}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_share::Dtype;
    #[test]
    fn strided_broadcast_and_offset_preserve_bytes() {
        let source=[10u64,11,12,13,14,15];
        for (shape,strides,offset,expected) in [
            (vec![3,2],vec![1,3],0,vec![10,13,11,14,12,15]),
            (vec![2,3],vec![0,1],8,vec![11,12,13,11,12,13]),
            (vec![0,3],vec![3,1],0,vec![]),
        ] {
            let plan=unsafe {TensorReadPlan::new(source.as_ptr() as u64,TensorSpec {dtype:Dtype::U64,shape,strides,offset})}.unwrap();
            let bytes=unsafe {plan.read_cpu()};
            let values=bytes.chunks_exact(8).map(|v|u64::from_ne_bytes(v.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!(values,expected);
        }
    }
    #[test]
    fn large_dense_read_uses_bounded_runs_and_rejects_overflow() {
        let source=vec![7u8;super::super::pool::STAGING_BYTES+17];
        let plan=unsafe {TensorReadPlan::new(source.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![source.len()]))}.unwrap();
        assert_eq!(plan.ranges().count(),2);assert_eq!(unsafe {plan.read_cpu()},source);
        assert!(unsafe {TensorReadPlan::new(u64::MAX,TensorSpec::contiguous(Dtype::U64,vec![2]))}.is_err());
    }
    #[test]
    fn direct_cpu_scatter_preserves_strides_and_unwritten_bytes() { omni_native_runtime::task::block_on(async {
        let source=[10u64,11,12,13,14,15];let mut destination=[255u8;64];
        let plan=unsafe {TensorReadPlan::new(source.as_ptr() as u64,TensorSpec {
            dtype:Dtype::U64,shape:vec![3,2],strides:vec![1,3],offset:0})}.unwrap();
        let mut reader=unsafe {ExternalTensorRead::from_ready(plan,None)}.unwrap();
        let base=destination.as_mut_ptr() as usize;
        let views=[super::super::HostView {address:base,bytes:8},super::super::HostView {address:base+16,bytes:16},super::super::HostView {address:base+40,bytes:24}];
        unsafe {reader.copy_to_host(&views).await.unwrap();}
        let bytes=[&destination[..8],&destination[16..32],&destination[40..]].concat();
        assert_eq!(bytes.chunks_exact(8).map(|v|u64::from_ne_bytes(v.try_into().unwrap())).collect::<Vec<_>>(),[10,13,11,14,12,15]);
        assert_eq!(&destination[8..16],&[255;8]);assert_eq!(&destination[32..40],&[255;8]);
        assert!(reader.physical_joined());
    }) }
    #[test]
    fn direct_destination_validation_precedes_any_write() { omni_native_runtime::task::block_on(async {
        let source=[7u8;8];let mut destination=[91u8;8];let base=destination.as_mut_ptr() as usize;
        let plan=unsafe {TensorReadPlan::new(source.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![8]))}.unwrap();
        let mut reader=unsafe {ExternalTensorRead::from_ready(plan,None)}.unwrap();
        for views in [vec![super::super::HostView {address:base,bytes:7}],
            vec![super::super::HostView {address:base,bytes:4},super::super::HostView {address:base+2,bytes:4}]] {
            assert!(unsafe {reader.copy_to_host(&views).await}.is_err());assert_eq!(destination,[91;8]);
        }
        let plan=unsafe {TensorReadPlan::new(0,TensorSpec::contiguous(Dtype::U8,vec![0]))}.unwrap();
        let mut reader=unsafe {ExternalTensorRead::from_ready(plan,None)}.unwrap();
        unsafe {reader.copy_to_host(&[]).await.unwrap();}
    }) }
    #[test]
    fn logical_windows_keep_original_strides_and_offset() {
        let source=[10u64,11,12,13,14,15];
        let full=unsafe {TensorReadPlan::new(source.as_ptr() as u64,TensorSpec {
            dtype:Dtype::U64,shape:vec![3,2],strides:vec![1,3],offset:0})}.unwrap();
        for (start,count,expected) in [(0,2,vec![10,13]),(1,3,vec![13,11,14]),(4,2,vec![12,15]),(6,0,vec![])] {
            let bytes=unsafe {full.clone().window(start,count).unwrap().read_cpu()};
            assert_eq!(bytes.chunks_exact(8).map(|b|u64::from_ne_bytes(b.try_into().unwrap())).collect::<Vec<_>>(),expected);
        }
        assert!(full.window(5,2).is_err());
    }

    #[test]
    fn batch_copy_subtracts_spanning_payload_from_disjoint_initialization_ranges() { omni_native_runtime::task::block_on(async {
        let source=(1u8..=20).collect::<Vec<_>>();let mut destination=[91u8;48];
        let base=destination.as_mut_ptr() as usize;
        let plan=unsafe {TensorReadPlan::new(source.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![20]))}.unwrap();
        let mut reader=unsafe {ExternalTensorRead::from_ready(plan,None)}.unwrap();
        let views=[super::super::HostView {address:base+10,bytes:20}];
        let zero=[super::super::HostView {address:base+25,bytes:15},
            super::super::HostView {address:base,bytes:12},super::super::HostView {address:base+15,bytes:7}];
        let mut copies=[(&mut reader,views.as_slice())];
        unsafe {ExternalTensorRead::copy_to_host_batch(&mut copies,&zero).await.unwrap();}
        assert_eq!(&destination[..10],&[0;10]);assert_eq!(&destination[10..30],source.as_slice());
        assert_eq!(&destination[30..40],&[0;10]);assert_eq!(&destination[40..],&[91;8]);
        assert!(reader.physical_joined());
    }) }
    #[test]
    fn batch_invalid_initialization_overlap_rejects_before_payload_mutation() { omni_native_runtime::task::block_on(async {
        let source=[7u8;8];let mut destination=[91u8;16];let base=destination.as_mut_ptr() as usize;
        let plan=unsafe {TensorReadPlan::new(source.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![8]))}.unwrap();
        let mut reader=unsafe {ExternalTensorRead::from_ready(plan,None)}.unwrap();
        let views=[super::super::HostView {address:base,bytes:8}];
        let zeros=[super::super::HostView {address:base,bytes:8},super::super::HostView {address:base+4,bytes:8}];
        let mut copies=[(&mut reader,views.as_slice())];
        assert!(unsafe {ExternalTensorRead::copy_to_host_batch(&mut copies,&zeros).await}.is_err());
        assert_eq!(destination,[91;16]);
    }) }
    #[test]
    #[ignore="controlled planning-only microbenchmark; no MM or DMA cost"]
    fn zero_hole_planning_micro() {
        fn baseline(writes:&[(usize,usize)],zeros:&[(usize,usize)],mut hole:impl FnMut(usize,usize)) {
            for &(start,end) in zeros {
                let mut cursor=start;
                for &(left,right) in writes {
                    if right<=cursor {continue;}if left>=end {break;}
                    if cursor<left {hole(cursor,left);}
                    cursor=cursor.max(right).min(end);
                }
                if cursor<end {hole(cursor,end);}
            }
        }
        for count in [1usize,256,1024,4096,32768] {
            let writes=(0..count).map(|i|(i*32+8,i*32+24)).collect::<Vec<_>>();
            let zeros=(0..count).map(|i|(i*32,i*32+32)).collect::<Vec<_>>();
            let mut expected=Vec::new();baseline(&writes,&zeros,|a,b|expected.push((a,b)));
            let mut actual=Vec::new();visit_zero_holes(&writes,&zeros,|a,b|actual.push((a,b)));assert_eq!(actual,expected);
            let mut old=Vec::new();let mut new=Vec::new();
            for round in 0..7 {
                for optimized in if round%2==0 {[false,true]}else{[true,false]} {
                    let began=std::time::Instant::now();let mut bytes=0usize;
                    let mut hole=|a,b|bytes=bytes.wrapping_add(b-a);
                    if optimized {visit_zero_holes(std::hint::black_box(&writes),std::hint::black_box(&zeros),&mut hole);}
                    else {baseline(std::hint::black_box(&writes),std::hint::black_box(&zeros),&mut hole);}
                    assert_eq!(std::hint::black_box(bytes),count*16);
                    let elapsed=began.elapsed().as_nanos();if optimized {new.push(elapsed);}else{old.push(elapsed);}
                }
            }
            eprintln!("zero_hole_planning count={count} baseline_ns={old:?} sweep_ns={new:?}");
        }
    }
    #[test]
    fn batch_restore_coalesces_segmented_host_views() { omni_native_runtime::task::block_on(async {
        let src_a = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let src_b = [9u8, 10, 11, 12, 13, 14, 15, 16];
        let mut dst_a = [0u8; 8];
        let mut dst_b = [0u8; 8];
        let mut writer_a = unsafe { ExternalTensorWrite::new(dst_a.as_mut_ptr() as u64, TensorSpec::contiguous(Dtype::U8, vec![8]), None) }.unwrap();
        let mut writer_b = unsafe { ExternalTensorWrite::new(dst_b.as_mut_ptr() as u64, TensorSpec::contiguous(Dtype::U8, vec![8]), None) }.unwrap();
        let views_a = [
            super::super::HostView { address: src_a.as_ptr() as usize, bytes: 4 },
            super::super::HostView { address: unsafe { src_a.as_ptr().add(4) } as usize, bytes: 4 },
        ];
        let views_b = [super::super::HostView { address: src_b.as_ptr() as usize, bytes: 8 }];
        let mut batch = [(&mut writer_a, views_a.as_slice()), (&mut writer_b, views_b.as_slice())];
        unsafe { ExternalTensorWrite::copy_from_host_views_batch(&mut batch).await.unwrap(); }
        assert_eq!(dst_a, src_a);
        assert_eq!(dst_b, src_b);
        assert!(writer_a.physical_joined());
        assert!(writer_b.physical_joined());
    }) }
    #[test]
    fn parallel_cpu_copy_to_host_batch_preserves_bytes_and_zero_holes() { omni_native_runtime::task::block_on(async {
        let len = 5 * 1024 * 1024usize;
        let src_a: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let src_b: Vec<u8> = (0..len).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        let hole = 64 * 1024usize;
        let mut dst = vec![0xAAu8; len * 2 + hole];
        let spec = crate::tmp_param::TensorSpec::contiguous(Dtype::U8, vec![len]);
        let mut read_a = unsafe { ExternalTensorRead::new(TensorReadPlan::new(src_a.as_ptr() as u64, spec.clone()).unwrap(), None).unwrap() };
        let mut read_b = unsafe { ExternalTensorRead::new(TensorReadPlan::new(src_b.as_ptr() as u64, spec).unwrap(), None).unwrap() };
        let view_a = [super::super::HostView { address: dst.as_mut_ptr() as usize, bytes: len }];
        let view_b = [super::super::HostView { address: unsafe { dst.as_mut_ptr().add(len + hole) } as usize, bytes: len }];
        let zeros = [super::super::HostView { address: dst.as_mut_ptr() as usize, bytes: dst.len() }];
        let mut batch: Vec<(&mut ExternalTensorRead, &[super::super::HostView])> = vec![(&mut read_a, &view_a), (&mut read_b, &view_b)];
        let launches = unsafe { ExternalTensorRead::copy_to_host_batch(&mut batch, &zeros).await.unwrap() };
        assert_eq!(launches, 1);
        assert_eq!(&dst[..len], &src_a[..]);
        assert!(dst[len..len + hole].iter().all(|&b| b == 0));
        assert_eq!(&dst[len + hole..], &src_b[..]);
    }) }

}
