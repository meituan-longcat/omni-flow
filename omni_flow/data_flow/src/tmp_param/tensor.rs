//! Typed tensor ownership on the common physical pools. A tensor lease owns a
//! slot capability, never an independently allocated CPU/CUDA buffer.
use crate::{memory::{Allocation, Completion, DeviceIpcDescriptor, DeviceRead, DeviceWrite,
    DeviceWriteView, HostWrite, HostRead, HostView, HostIpcDescriptor, Location, ProducerOutcome,StorageMedium}, transport::Transport, types::{DataFlowError, Result}};
use serde::{Deserialize, Serialize};
use crate::memory::session_ref::{SessionRef,SessionUsers,SessionResource};
use std::{ffi::c_void, os::unix::net::UnixStream, sync::Arc, task::Poll};
pub use crate::weight_share::Dtype;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSpec {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Element strides, matching DLPack/PyTorch. Empty means dense contiguous.
    #[serde(default)] pub strides: Vec<usize>,
    /// Byte offset within the retained physical allocation.
    #[serde(default)] pub offset: usize,
}
impl TensorSpec {
    pub fn contiguous(dtype: Dtype, shape: Vec<usize>) -> Self {
        Self {dtype,shape,strides:Vec::new(),offset:0}
    }
    pub fn element_bytes(&self) -> usize {self.dtype.bytes()}
    pub fn byte_len(&self) -> Result<usize> {
        self.validate_shape()?;
        self.shape.iter().try_fold(self.element_bytes(),|n,d|n.checked_mul(*d))
            .filter(|n|*n<=isize::MAX as usize).ok_or_else(||invalid("tensor size overflow"))
    }
    fn validate_shape(&self) -> Result<()> {
        if self.shape.len()>16 || (!self.strides.is_empty() && self.strides.len()!=self.shape.len())
            || self.offset % self.element_bytes()!=0 {
            return Err(invalid("tensor shape/strides/alignment"));
        }
        Ok(())
    }
    pub fn strides(&self) -> Result<Vec<usize>> {
        self.validate_shape()?;
        if !self.strides.is_empty() {return Ok(self.strides.clone());}
        let mut stride=1usize;let mut result=vec![0;self.shape.len()];
        for i in (0..self.shape.len()).rev() {
            result[i]=stride;stride=stride.checked_mul(self.shape[i]).ok_or_else(||invalid("tensor stride overflow"))?;
        }
        Ok(result)
    }
    pub fn span_end(&self) -> Result<usize> {
        self.validate_shape()?;
        if self.shape.contains(&0) {return Ok(self.offset);}
        let elements=self.shape.iter().zip(self.strides()?).try_fold(1usize,|n,(d,s)|
            (d-1).checked_mul(s).and_then(|v|n.checked_add(v))).ok_or_else(||invalid("tensor span overflow"))?;
        elements.checked_mul(self.element_bytes()).and_then(|v|v.checked_add(self.offset))
            .filter(|n|*n<=isize::MAX as usize).ok_or_else(||invalid("tensor span overflow"))
    }
    pub fn validate(&self, bytes: usize) -> Result<()> {
        if self.span_end()?>bytes {return Err(invalid("tensor view exceeds physical allocation"));}
        self.byte_len()?;Ok(())
    }
    pub fn is_contiguous(&self) -> Result<bool> {
        let mut dense=self.clone();dense.strides.clear();Ok(self.strides()?==dense.strides()?)
    }
}
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}

struct TmpCharge {bytes:usize,used:Arc<parking_lot::Mutex<usize>>}
impl Drop for TmpCharge {fn drop(&mut self) {if self.bytes!=0 {*self.used.lock()-=self.bytes;}}}
struct Backing {transport:Arc<dyn Transport>,allocation:Allocation,reserved_bytes:usize,tmp_charge:parking_lot::Mutex<Option<TmpCharge>>,capacity_charges:parking_lot::Mutex<Vec<Arc<dyn Send+Sync>>>,sessions:SessionUsers<Backing>}
impl SessionResource for Backing {fn session_users(&self)->&SessionUsers<Self> {&self.sessions}}
impl Drop for Backing {
    fn drop(&mut self) {
        // Busy/Unknown slots remain owned by the pool and quarantined/pinned.
        // In-flight guards below retain Backing until the real completion.
        // Pool free may wake a new allocator before returning. Serialize its
        // byte admission with this final physical retirement, not with IO.
        let budget=self.tmp_charge.get_mut().as_ref().map(|charge|charge.used.clone());
        let mut used=budget.as_ref().map(|budget|budget.lock());
        if self.transport.free_replica(&self.allocation).is_err() {
            // A failed free is not completion proof. Preserve charged capacity
            // just as MemoryPools preserves its busy/quarantined physical slot.
            if let Some(charge)=self.tmp_charge.get_mut().take() {std::mem::forget(charge);}
            for charge in self.capacity_charges.get_mut().drain(..) {std::mem::forget(charge);}
        } else if let Some(mut charge)=self.tmp_charge.get_mut().take() {
            **used.as_mut().unwrap()-=charge.bytes;
            charge.bytes=0;
        }
    }
}
pub struct TensorLease {completed_read:Option<Arc<crate::memory::CompletedRead>>,backing:SessionRef<Backing>,spec:TensorSpec}
impl TensorLease {
    /// Attach existing domain accounting to the physical allocation, so every
    /// local/remote alias and in-flight read retains it after discovery ends.
    /// The charge must not retain this tensor/backing (which would form a cycle).
    pub(crate) fn retain_capacity_charge(&self,charge:Arc<dyn Send+Sync>) {
        self.backing.capacity_charges.lock().push(charge);
    }
    pub(crate) fn prepare_remote_source(tensors:&[Arc<Self>])->Result<crate::memory::RemoteSource> {
        if tensors.iter().any(|t|t.completed_read.is_some()) {return Err(invalid("completed subviews require a bounded remote read; whole-allocation transfer is forbidden"));}
        let first=tensors.first().ok_or_else(||invalid("remote tensor source batch empty"))?;
        if tensors.len()>256 || tensors.iter().any(|t|!Arc::ptr_eq(&t.backing.transport,&first.backing.transport)) {return Err(invalid("remote tensor source transport/batch"));}
        first.backing.transport.prepare_remote_source(&tensors.iter().map(|t|t.allocation().clone()).collect::<Vec<_>>())
    }
    pub(crate) fn is_completed_subview(&self)->bool {self.completed_read.is_some()}
    /// True when this lease narrows a parent allocation via `TensorLease::view(...)`
    /// (either non-zero offset or smaller byte extent than the backing allocation).
    pub(crate) fn is_subrange_view(&self)->bool {
        !self.is_completed_subview()
            && (self.spec.offset > 0
                || self
                    .spec
                    .byte_len()
                    .is_ok_and(|len| len < self.allocation().bytes))
    }
    async fn read_completed_owned(self:&Arc<Self>)->Result<Vec<u8>> {
        let pin=self.completed_read.as_ref().ok_or_else(||invalid("completed read capability missing"))?;
        let (address,device)=pin.address_device()?;
        let plan=unsafe {crate::memory::TensorReadPlan::new(address,self.spec.clone())}?;
        struct CompletedSource {
            reader:crate::memory::ExternalTensorRead,
            lease:Option<Arc<TensorLease>>,
        }
        impl Drop for CompletedSource {fn drop(&mut self) {
            // Dropping the observer is not a DMA join. Retain the original
            // completed-view pin even if cancellation drops this Future.
            if !self.reader.physical_joined() {if let Some(lease)=self.lease.take() {std::mem::forget(lease);}}
        }}
        let mut source=CompletedSource {reader:unsafe {crate::memory::ExternalTensorRead::from_ready(plan,device)}?,lease:Some(self.clone())};
        unsafe {source.reader.read().await}
    }
    pub fn spec(&self)->&TensorSpec {&self.spec}
    pub fn allocation(&self)->&Allocation {&self.backing.allocation}
    pub fn reserved_bytes(&self)->usize {self.backing.reserved_bytes}
    pub(super) fn backing_identity(&self)->usize {Arc::as_ptr(&self.backing) as usize}
    pub(super) fn for_session(self:&Arc<Self>,session:&str)->Result<Arc<Self>> {
        if self.backing.belongs_to(session) {return Ok(self.clone());}
        Ok(Arc::new(Self {backing:self.backing.for_session(session)?,spec:self.spec.clone(),completed_read:self.completed_read.clone()}))
    }
    pub(super) fn for_cache(self:&Arc<Self>)->Arc<Self> {
        if !self.backing.is_bound() {return self.clone();}
        Arc::new(Self {backing:self.backing.unbound(),spec:self.spec.clone(),completed_read:self.completed_read.clone()})
    }
    pub(super) fn cache_only<'a>(views:impl Iterator<Item=&'a Arc<Self>>)->bool {
        SessionRef::cache_only(views.map(|view|&view.backing))
    }
    #[cfg(test)] pub(super) fn session_count(&self)->usize {self.backing.session_count()}
    pub(super) fn charge_tmp(&self,used:&Arc<parking_lot::Mutex<usize>>,capacity:usize)->Result<()> {
        let mut charge=self.backing.tmp_charge.lock();
        if let Some(charge)=charge.as_ref() {
            if !Arc::ptr_eq(&charge.used,used) {return Err(invalid("tensor belongs to another Tmp accounting domain"));}
            return Ok(());
        }
        let bytes=self.reserved_bytes();
        let mut count=used.lock();
        *count=count.checked_add(bytes).filter(|n|*n<=capacity)
            .ok_or_else(||DataFlowError::Exhausted("temporary tensor byte budget".into()))?;
        *charge=Some(TmpCharge {bytes,used:used.clone()});Ok(())
    }
    pub fn view(self:&Arc<Self>,spec:TensorSpec)->Result<Arc<Self>> {
        spec.validate(self.allocation().bytes)?;
        if self.completed_read.is_some() && !self.spec.is_contiguous()? && spec!=self.spec {
            return Err(invalid("strided completed subviews cannot widen or reinterpret their published element set"));
        }
        // Subviews cannot expose padding or data outside this lease's span.
        if spec.offset<self.spec.offset || spec.span_end()?>self.spec.span_end()? {
            return Err(invalid("tensor subview escapes parent span"));
        }
        Ok(Arc::new(Self {backing:self.backing.clone(),spec,completed_read:self.completed_read.clone()}))
    }
    /// Diagnostic/host staging read. The normal native path borrows registered
    /// views and retains this lease through its real consumer fence.
    pub fn read(&self)->Result<Vec<u8>> {
        // Read only the published spec, never unfinished bytes in its parent.
        if let Some(pin)=&self.completed_read {
            if pin.address_device()?.1.is_some() {
                let owned=Arc::new(Self {completed_read:self.completed_read.clone(),backing:self.backing.clone(),spec:self.spec.clone()});
                return omni_native_runtime::task::block_on(owned.read_completed_owned());
            }
            let count=self.spec.byte_len()?;let width=self.spec.element_bytes();let strides=self.spec.strides()?;
            let mut result=vec![0;count];
            for linear in 0..count/width {
                let mut index=linear;let mut offset=self.spec.offset;
                for axis in (0..self.spec.shape.len()).rev() {offset+=(index%self.spec.shape[axis])*strides[axis]*width;index/=self.spec.shape[axis];}
                pin.read_range(offset,&mut result[linear*width..(linear+1)*width])?;
            }
            return Ok(result);
        }
        let bytes=self.backing.transport.read_replica(self.allocation())?;
        let count=self.spec.byte_len()?;let width=self.spec.element_bytes();
        if self.spec.is_contiguous()? {return Ok(bytes[self.spec.offset..self.spec.offset+count].to_vec());}
        let strides=self.spec.strides()?;let mut result=Vec::with_capacity(count);
        for linear in 0..count/width {
            let mut index=linear;let mut offset=self.spec.offset;
            for axis in (0..self.spec.shape.len()).rev() {
                let coordinate=index%self.spec.shape[axis];index/=self.spec.shape[axis];
                offset+=coordinate*strides[axis]*width;
            }
            result.extend_from_slice(&bytes[offset..offset+width]);
        }
        Ok(result)
    }
    pub fn prepare_device_read(self:&Arc<Self>)->Result<TensorRead> {
        let read=match &self.completed_read {
            Some(pin)=>crate::memory::CompletedRead::device_reader(&[pin])?,
            None=>self.backing.transport.prepare_device_read(std::slice::from_ref(self.allocation()))?,
        };
        Ok(TensorRead {read:Some(ReadBackend::Device(read)),leases:vec![self.clone()]})
    }
    pub fn prepare_host_read(self:&Arc<Self>)->Result<TensorRead> {
        let read=match &self.completed_read {
            Some(pin)=>crate::memory::CompletedRead::host_reader(&[pin])?,
            None=>self.backing.transport.prepare_host_read(std::slice::from_ref(self.allocation()))?,
        };
        Ok(TensorRead {read:Some(ReadBackend::Host(read)),leases:vec![self.clone()]})
    }
    pub fn prepare_native_read(self:&Arc<Self>)->Result<TensorRead> {
        match self.allocation().location.storage {StorageMedium::Device {..}=>self.prepare_device_read(),_=>self.prepare_host_read()}
    }
    pub fn map_pool(&self)->Result<crate::memory::PoolMapping> {self.backing.transport.map_pool(&self.allocation().location)}
}

/// Dedicated resource pool; callers must never give Global's pool to Tmp or
/// Weight. The physical allocator remains Transport/MemoryPools' SlotArena.
#[derive(Clone)]
pub struct TensorArena {transport:Arc<dyn Transport>,location:Location,slot_bytes:usize}
impl TensorArena {
    pub(crate) fn reserve_remote_batch(&self,specs:&[TensorSpec],sizes:&[usize])->Result<Vec<Arc<TensorLease>>> {self.reserve_sizes(specs,sizes)}
    pub(crate) fn prepare_remote_batch(&self,leases:Vec<Arc<TensorLease>>,descriptor:crate::memory::RemoteDescriptor,channel:std::net::TcpStream)->Result<TensorRemoteBatch> {
        // Until a native receiver exists no DMA has been submitted. Report
        // that real no-IO proof even if local capacity/layout preflight fails.
        let mut no_io=channel.try_clone()?;
        let result=(|| {
            if descriptor.spans.len()!=leases.len() || descriptor.spans.iter().zip(&leases).any(|(s,l)|s.bytes!=l.allocation().bytes) {return Err(invalid("remote tensor descriptor coverage"));}
            let read=unsafe {self.transport.prepare_remote_read(&leases.iter().map(|l|l.allocation().clone()).collect::<Vec<_>>(),descriptor,channel)}?;
            Ok(TensorRemoteBatch {read:Some(read),leases:Some(leases),complete:false,submitted:false})
        })();
        if result.is_err() {use std::io::Write;let _=no_io.write_all(b"D");}result
    }
    pub fn new(transport:Arc<dyn Transport>,location:Location,slot_bytes:usize)->Result<Self> {
        if slot_bytes==0 || location.pool.is_empty() {return Err(invalid("tensor arena configuration"));}
        Ok(Self {transport,location,slot_bytes})
    }
    pub fn location(&self)->&Location {&self.location}
    pub fn slot_bytes(&self)->usize {self.slot_bytes}
    pub fn capacity_bytes(&self)->Result<usize> {
        self.transport.pool_usage(&self.location)?.capacity.checked_mul(self.slot_bytes).ok_or_else(||invalid("tensor pool capacity overflow"))
    }
    /// Live `(free_bytes, capacity_bytes)` for this tmp pool from the single MM transport authority.
    pub fn usage_bytes(&self)->Result<(usize,usize)> {
        let usage=self.transport.pool_usage(&self.location)?;
        let page=usage.page_bytes.max(self.slot_bytes);
        let free=usage.available.checked_mul(page).ok_or_else(||invalid("tensor pool free bytes overflow"))?;
        let cap=usage.capacity.checked_mul(page).ok_or_else(||invalid("tensor pool capacity overflow"))?;
        Ok((free,cap))
    }
    pub fn reservation_bytes(&self,spec:&TensorSpec)->Result<usize> {
        spec.validate(self.capacity_bytes()?)?;
        spec.span_end()?.max(1).div_ceil(self.slot_bytes).checked_mul(self.slot_bytes).ok_or_else(||invalid("tensor reservation overflow"))
    }
    pub fn batch_bytes(&self,specs:&[TensorSpec])->Result<usize> {
        specs.iter().try_fold(0usize,|n,s|n.checked_add(self.reservation_bytes(s)?).ok_or_else(||invalid("tensor batch reservation overflow")))
    }
    pub fn copy_reservation_bytes(&self,sources:&[Arc<TensorLease>])->Result<usize> {
        sources.iter().try_fold(0usize,|n,s| {
            let bytes = if s.is_completed_subview() || s.is_subrange_view() { s.spec().byte_len()?.max(1) } else { s.allocation().bytes };
            bytes.div_ceil(self.slot_bytes).checked_mul(self.slot_bytes).and_then(|b|n.checked_add(b)).ok_or_else(||invalid("tensor copy reservation overflow"))
        })
    }
    fn reserve(&self,specs:&[TensorSpec])->Result<Vec<Arc<TensorLease>>> {
        let sizes=specs.iter().map(|s|s.span_end().map(|n|n.max(1))).collect::<Result<Vec<_>>>()?;
        self.reserve_sizes(specs,&sizes)
    }
    fn reserve_sizes(&self,specs:&[TensorSpec],sizes:&[usize])->Result<Vec<Arc<TensorLease>>> {
        if specs.is_empty() || specs.len()>256 || specs.len()!=sizes.len() {return Err(invalid("tensor batch must contain 1..256 matching items"));}
        let capacity=self.capacity_bytes()?;
        let reserved=sizes.iter().try_fold(0usize,|n,b|b.div_ceil(self.slot_bytes).checked_mul(self.slot_bytes).and_then(|b|n.checked_add(b)))
            .ok_or_else(||invalid("tensor reservation overflow"))?;
        if reserved>capacity {return Err(DataFlowError::Exhausted("tensor batch exceeds registered physical pool capacity".into()));}
        for (spec,size) in specs.iter().zip(sizes) {if *size==0 {return Err(invalid("tensor physical reservation is empty"));}spec.validate(*size)?;}
        let allocations=self.transport.allocate_buffers(&self.location,&specs.iter().zip(sizes).map(|(s,n)|(*n,s.dtype.bytes())).collect::<Vec<_>>())?;
        Ok(allocations.into_iter().zip(specs).map(|(allocation,spec)|Arc::new(TensorLease {
            backing:SessionRef::direct(Backing {transport:self.transport.clone(),reserved_bytes:allocation.reserved_slots()*self.slot_bytes,allocation,tmp_charge:parking_lot::Mutex::new(None),capacity_charges:parking_lot::Mutex::new(Vec::new()),sessions:SessionUsers::default()}),spec:spec.clone(),completed_read:None})).collect())
    }
    pub async fn write_batch(&self,specs:&[TensorSpec],bytes:&[Vec<u8>])->Result<Vec<Arc<TensorLease>>> {
        if specs.len()!=bytes.len() {return Err(invalid("tensor write batch length"));}
        // Validate everything before reserving or starting any physical write.
        for (spec,bytes) in specs.iter().zip(bytes) {
            if !spec.is_contiguous()? || spec.byte_len()?!=bytes.len() {return Err(invalid("tensor input must be dense with exact size"));}
            spec.validate(self.capacity_bytes()?)?;
        }
        let leases=self.reserve(specs)?;
        let writes=leases.iter().zip(bytes).map(|(lease,bytes)| {
            let mut padded=vec![0;lease.allocation().bytes];
            padded[lease.spec.offset..lease.spec.offset+bytes.len()].copy_from_slice(bytes);
            (lease.allocation().clone(),padded)
        }).collect::<Vec<_>>();
        match self.transport.clone().write_replicas_async(writes).await {
            Completion::Complete=>Ok(leases),
            Completion::FailedSafe(reason)=>Err(DataFlowError::Transfer(reason)),
            Completion::Unavailable(_)=>Err(DataFlowError::Exhausted("tensor staging capacity".into())),
            Completion::Unknown(reason)=>Err(DataFlowError::Quarantined(reason)),
        }
    }
    pub async fn copy_batch(&self,sources:&[Arc<TensorLease>])->Result<Vec<Arc<TensorLease>>> {
        self.copy_batch_checked(sources,||Ok(())).await
    }
    pub(crate) async fn copy_batch_checked(&self,sources:&[Arc<TensorLease>],mut check:impl FnMut()->Result<()>)->Result<Vec<Arc<TensorLease>>> {
        check()?;
        let mut target_specs=Vec::with_capacity(sources.len());
        let mut target_sizes=Vec::with_capacity(sources.len());
        for source in sources {
            if source.is_completed_subview() || source.is_subrange_view() {
                let spec=TensorSpec::contiguous(source.spec.dtype,source.spec.shape.clone());
                let size=spec.byte_len()?.max(1);
                target_specs.push(spec);
                target_sizes.push(size);
            } else {
                target_specs.push(source.spec.clone());
                target_sizes.push(source.allocation().bytes);
            }
        }
        let leases=self.reserve_sizes(&target_specs,&target_sizes)?;
        // A completed subview authorizes exactly its logical elements. Never
        // send its unfinished parent allocation to a whole-buffer transport.
        // Compact the copied slice into a dense offset-0 destination allocation
        // so packed producer buffers do not amplify target pool footprints.
        let mut writes=Vec::new();
        let mut sliced_copies=Vec::new();
        for (source,target) in sources.iter().zip(&leases) {
            if source.is_completed_subview() {
                check()?;
                let bytes=source.read_completed_owned().await?;
                check()?;
                let mut dense=if bytes.len()==target.allocation().bytes {
                    bytes
                } else {
                    let mut padded=vec![0;target.allocation().bytes];
                    padded[..bytes.len()].copy_from_slice(&bytes);
                    padded
                };
                if dense.is_empty() && target.allocation().bytes>0 {
                    dense.resize(target.allocation().bytes,0);
                }
                writes.push((target.allocation().clone(),dense));
            } else if source.is_subrange_view() {
                check()?;
                let byte_len=source.spec.byte_len()?;
                if source.spec.is_contiguous()? && byte_len>0 {
                    sliced_copies.push((source.allocation().clone(),source.spec.offset,target.allocation().clone(),0,byte_len));
                } else {
                    let bytes=source.read()?;
                    check()?;
                    let mut dense=if bytes.len()==target.allocation().bytes {
                        bytes
                    } else {
                        let mut padded=vec![0;target.allocation().bytes];
                        padded[..bytes.len()].copy_from_slice(&bytes);
                        padded
                    };
                    if dense.is_empty() && target.allocation().bytes>0 {
                        dense.resize(target.allocation().bytes,0);
                    }
                    writes.push((target.allocation().clone(),dense));
                }
            }
        }
        if !writes.is_empty() {match self.transport.clone().write_replicas_async(writes).await {
            Completion::Complete=>(),
            Completion::FailedSafe(reason)=>return Err(DataFlowError::Transfer(reason)),
            Completion::Unavailable(_)=>return Err(DataFlowError::Capacity("completed subview destination staging capacity".into())),
            Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
        }}
        if !sliced_copies.is_empty() {
            check()?;
            match self.transport.clone().copy_replicas_sliced_async(sliced_copies).await {
                Completion::Complete=>(),
                Completion::FailedSafe(reason)=>return Err(DataFlowError::Transfer(reason)),
                Completion::Unavailable(_)=>return Err(DataFlowError::Capacity("bounded subrange copy staging capacity".into())),
                Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
            }
        }
        let copies=sources.iter().zip(&leases).filter(|(s,_)|!s.is_completed_subview() && !s.is_subrange_view()).map(|(s,t)|(s.allocation().clone(),t.allocation().clone())).collect::<Vec<_>>();
        check()?;
        if copies.is_empty() {return Ok(leases);}

        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(5);
        loop {check()?;match self.transport.clone().copy_replicas_async(copies.clone()).await {
            Completion::Complete=>{check()?;return Ok(leases)},
            Completion::FailedSafe(reason)=>return Err(DataFlowError::Transfer(reason)),
            Completion::Unavailable(ticket)=>{
                // Fixed CUDA staging lanes can all be busy for a short time.
                // The ticket changes when a lane finishes; wait for that real
                // release before resubmitting this still-owned copy batch.
                while ticket.unchanged() && std::time::Instant::now()<deadline {
                    check()?;
                    let events=self.transport.capacity_events().ok_or_else(||
                        DataFlowError::Capacity("tensor copy transport has no capacity notification".into()))?;
                    let observed=events.observe();
                    if ticket.unchanged() {events.wait_until_async(observed,Some(deadline)).await;}

                }
                if std::time::Instant::now()>=deadline {
                    return Err(DataFlowError::Exhausted("tensor copy capacity".into()));
                }
            },
            Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
        }
        }
    }
    pub fn prepare_device_batch(&self,specs:&[TensorSpec])->Result<TensorWriteBatch> {
        let leases=self.reserve(specs)?;
        let writer=self.transport.prepare_device_write(&leases.iter().map(|l|l.allocation().clone()).collect::<Vec<_>>())?;
        Ok(TensorWriteBatch {writer:Some(WriteBackend::Device(writer)),leases:Some(leases),participants:Vec::new(),completed_reads:Vec::new(),completed:false,exposed:false,safe:false})
    }
    pub fn prepare_host_batch(&self,specs:&[TensorSpec])->Result<TensorWriteBatch> {
        let leases=self.reserve(specs)?;
        let writer=self.transport.prepare_host_write(&leases.iter().map(|l|l.allocation().clone()).collect::<Vec<_>>())?;
        Ok(TensorWriteBatch {writer:Some(WriteBackend::Host(writer)),leases:Some(leases),participants:Vec::new(),completed_reads:Vec::new(),completed:false,exposed:false,safe:false})
    }
    pub fn prepare_native_batch(&self,specs:&[TensorSpec])->Result<TensorWriteBatch> {
        match self.location.storage {StorageMedium::Device {..}=>self.prepare_device_batch(specs),_=>self.prepare_host_batch(specs)}
    }
    pub fn prepare_read_batch(&self,tensors:&[Arc<TensorLease>])->Result<TensorRead> {
        if tensors.is_empty() || tensors.len()>256 || tensors.iter().any(|t|t.allocation().location!=self.location) {
            return Err(invalid("tensor readers require one registered pool and 1..256 views"));
        }
        if tensors.iter().any(|t|t.completed_read.is_some()) {
            let read=match self.location.storage {
                StorageMedium::Device {..}=> {
                    let reads=tensors.iter().map(|t|match &t.completed_read {
                        Some(pin)=>crate::memory::CompletedRead::device_reader(&[pin]),
                        None=>self.transport.prepare_device_read(std::slice::from_ref(t.allocation())),
                    }).collect::<Result<Vec<_>>>()?;
                    ReadBackend::Device(DeviceRead::merge_prepared(reads)?)
                },
                _=> {
                    let reads=tensors.iter().map(|t|match &t.completed_read {
                        Some(pin)=>crate::memory::CompletedRead::host_reader(&[pin]),
                        None=>self.transport.prepare_host_read(std::slice::from_ref(t.allocation())),
                    }).collect::<Result<Vec<_>>>()?;
                    ReadBackend::Host(HostRead::merge_prepared(reads)?)
                },
            };
            return Ok(TensorRead {read:Some(read),leases:tensors.to_vec()});
        }
        let allocations=tensors.iter().map(|t|t.allocation().clone()).collect::<Vec<_>>();
        let read=match self.location.storage {
            StorageMedium::Device {..}=>ReadBackend::Device(self.transport.prepare_device_read(&allocations)?),
            _=>ReadBackend::Host(self.transport.prepare_host_read(&allocations)?),
        };
        Ok(TensorRead {read:Some(read),leases:tensors.to_vec()})
    }
}

pub(crate) struct TensorRemoteBatch {read:Option<crate::memory::RemoteRead>,leases:Option<Vec<Arc<TensorLease>>>,complete:bool,submitted:bool}
impl TensorRemoteBatch {
    pub(crate) fn leases(&self)->&[Arc<TensorLease>] {self.leases.as_deref().unwrap_or_default()}
    pub fn poll(&mut self,cancelled:bool)->Poll<ProducerOutcome> {
        let Some(read)=self.read.as_mut() else {return Poll::Ready(ProducerOutcome::Unknown("remote tensor read consumed".into()));};
        if cancelled {read.cancel();}
        if !self.submitted {read.submit();self.submitted=true;}
        match read.poll() {
            Poll::Pending=>Poll::Pending,
            Poll::Ready(Completion::Complete)=> {self.complete=true;Poll::Ready(ProducerOutcome::Complete)},
            Poll::Ready(Completion::FailedSafe(_)|Completion::Unavailable(_))=>Poll::Ready(ProducerOutcome::Cancelled),
            Poll::Ready(Completion::Unknown(reason))=>Poll::Ready(ProducerOutcome::Unknown(reason)),
        }
    }
    pub fn take_ready(&mut self)->Result<Vec<Arc<TensorLease>>> {
        if !self.complete {return Err(DataFlowError::Busy("remote tensor copy lacks physical fence".into()));}
        self.read.take();self.leases.take().ok_or_else(||invalid("remote tensor producer consumed"))
    }
}
impl Drop for TensorRemoteBatch {fn drop(&mut self) {drop(self.read.take());drop(self.leases.take());}}

/// The producer guard must outlive every use of its pointers. Only a verified
/// physical completion permits converting the private storage into Ready leases.
enum WriteBackend {Device(DeviceWrite),Host(HostWrite)}
pub struct TensorWriteBatch {writer:Option<WriteBackend>,participants:Vec<WriteBackend>,completed_reads:Vec<Arc<crate::memory::CompletedRead>>,leases:Option<Vec<Arc<TensorLease>>>,completed:bool,exposed:bool,safe:bool}
impl WriteBackend {
    fn joined_participant(&self)->Result<Self> {match self {Self::Device(w)=>Ok(Self::Device(w.joined_participant()?)),Self::Host(w)=>Ok(Self::Host(w.joined_participant()?))}}
    fn cancel(&mut self) {match self {Self::Device(w)=>w.cancel(),Self::Host(w)=>w.cancel()}}
    fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {match self {Self::Device(w)=>w.poll_with(cx),Self::Host(w)=>w.poll_with(cx)}}
}
impl TensorWriteBatch {
    /// # Safety
    /// Every prior write to the exact view has physically completed, and all
    /// participants promise never to modify its bytes again. This is a CPU join
    /// or actual CUDA event proof, not termination of the enclosing producer.
    pub(crate) unsafe fn completed_view(&mut self,index:usize,spec:TensorSpec)->Result<Arc<TensorLease>> {
        let parent=self.leases().get(index).ok_or_else(||invalid("completed tensor index"))?.clone();
        let mut view=parent.view(spec)?;
        // Keep a reader capability for every member of the original pin group.
        // At terminal completion the full leases inherit these pins, so a live
        // earlier snapshot cannot block the parent's normal completed readers.
        if self.completed_reads.is_empty() {
            let writer=self.writer.as_ref().ok_or_else(||invalid("producer consumed"))?;
            self.completed_reads=(0..self.leases().len()).map(|index| {
                let pin=match writer {
                    WriteBackend::Host(writer)=>writer.completed_read(index)?,
                    WriteBackend::Device(writer)=>writer.completed_read(index)?,
                };Ok(Arc::new(pin))
            }).collect::<Result<Vec<_>>>()?;
        } else {
            // Revalidate cancellation/exposure without minting another capability.
            match self.writer.as_ref().ok_or_else(||invalid("producer consumed"))? {
                WriteBackend::Host(writer)=>{writer.completed_read(index)?;},
                WriteBackend::Device(writer)=>{writer.completed_read(index)?;},
            }
        }
        Arc::get_mut(&mut view).unwrap().completed_read=Some(self.completed_reads[index].clone());Ok(view)
    }
    /// Declare the complete set of sequential compute participants before any
    /// pointer exposure. All retain the same exclusive allocation pin; each
    /// must prove its own physical completion before publication or reclamation.
    /// This grants access, not ordering: callers must fence conflicting uses.
    pub(crate) fn declare_participants(&mut self,count:usize)->Result<()> {
        if count==0 || count>256 || self.exposed || !self.participants.is_empty() || self.completed {
            return Err(invalid("tensor participant declaration must precede exposure and contain 1..256 peers"));
        }
        let writer=self.writer.as_ref().ok_or_else(||invalid("producer consumed"))?;
        let mut participants=Vec::with_capacity(count-1);
        for _ in 1..count {participants.push(writer.joined_participant()?);}
        self.participants=participants;Ok(())
    }
    fn participant(&mut self,index:usize)->Result<&mut WriteBackend> {
        if index==0 {self.writer.as_mut()}else{self.participants.get_mut(index-1)}
            .ok_or_else(||invalid("undeclared tensor participant"))
    }
    pub(crate) fn export_participant_ipc(&mut self,index:usize,channel:UnixStream)->Result<DeviceIpcDescriptor> {
        let WriteBackend::Device(writer)=self.participant(index)? else {return Err(invalid("not a Device producer"));};
        let descriptor=writer.export_ipc(channel)?;self.exposed=true;Ok(descriptor)
    }
    pub(crate) fn export_participant_host(&mut self,index:usize,channel:UnixStream)->Result<HostIpcDescriptor> {
        let WriteBackend::Host(writer)=self.participant(index)? else {return Err(invalid("not a Host producer"));};
        let descriptor=writer.export_ipc(channel)?;self.exposed=true;Ok(descriptor)
    }

    pub(crate) fn leases(&self)->&[Arc<TensorLease>] {self.leases.as_deref().unwrap_or_default()}
    pub fn allocations(&self)->Vec<crate::memory::Allocation> {self.leases.as_ref().map(|v|v.iter().map(|l|l.allocation().clone()).collect()).unwrap_or_default()}
    pub fn specs(&self)->Vec<&TensorSpec> {self.leases.as_ref().map(|v|v.iter().map(|l|l.spec()).collect()).unwrap_or_default()}
    pub fn export_ipc(&mut self,channel:UnixStream)->Result<DeviceIpcDescriptor> {
        let Some(WriteBackend::Device(writer))=self.writer.as_mut() else {return Err(invalid("not a Device producer"));};
        let descriptor=writer.export_ipc(channel)?;self.exposed=true;Ok(descriptor)
    }
    pub fn export_host(&mut self,channel:UnixStream)->Result<HostIpcDescriptor> {
        let Some(WriteBackend::Host(writer))=self.writer.as_mut() else {return Err(invalid("not a Host producer"));};
        let descriptor=writer.export_ipc(channel)?;self.exposed=true;Ok(descriptor)
    }
    pub fn requires_quarantine(&self)->bool {self.exposed && !self.safe}
    /// # Safety
    /// Same contract as DeviceWrite::views; spec.offset must be added locally.
    pub unsafe fn views(&mut self)->Result<&[DeviceWriteView]> {
        let Some(WriteBackend::Device(writer))=self.writer.as_mut() else {return Err(invalid("not a Device producer"));};
        let views=unsafe {writer.views()}?;self.exposed=true;Ok(views)
    }
    /// # Safety
    /// Synchronous CPU work only; join every user before finish_host.
    pub unsafe fn host_views(&mut self)->Result<&[HostView]> {
        let Some(WriteBackend::Host(writer))=self.writer.as_mut() else {return Err(invalid("not a Host producer"));};
        let views=unsafe {writer.views()}?;self.exposed=true;Ok(views)
    }
    /// # Safety
    /// Every CPU pointer user must have joined; this does not fence DMA.
    pub unsafe fn finish_host(&mut self)->Result<()> {
        let Some(WriteBackend::Host(writer))=self.writer.as_mut() else {return Err(invalid("not a Host producer"));};
        unsafe {writer.finish()}
    }
    /// # Safety
    /// Stream must cover all accesses; no new access may follow this record.
    pub unsafe fn record_completion(&mut self,stream:*mut c_void)->Result<()> {
        let Some(WriteBackend::Device(writer))=self.writer.as_mut() else {return Err(invalid("not a Device producer"));};
        unsafe {writer.record_completion(stream)}
    }
    pub fn cancel(&mut self) {
        for writer in self.writer.iter_mut().chain(self.participants.iter_mut()) {writer.cancel();}
        self.completed=false;
    }
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        if self.writer.is_none() {return Poll::Ready(ProducerOutcome::Unknown("producer consumed".into()));}
        let mut pending=false;let mut cancelled=false;let mut unknown=None;
        // Poll every participant, including after a failed peer. One unknown
        // peer must not abandon the physical fence of another live participant.
        for writer in self.writer.iter_mut().chain(self.participants.iter_mut()) {match writer.poll_with(cx) {
            Poll::Pending=>pending=true,
            Poll::Ready(ProducerOutcome::Complete)=>(),
            Poll::Ready(ProducerOutcome::Cancelled)=>cancelled=true,
            Poll::Ready(ProducerOutcome::Unknown(reason))=>unknown=Some(reason),
        }}
        self.completed=false;self.safe=false;
        if pending {return Poll::Pending;}
        if let Some(reason)=unknown {return Poll::Ready(ProducerOutcome::Unknown(reason));}
        self.safe=true;self.completed=!cancelled;
        Poll::Ready(if cancelled {ProducerOutcome::Cancelled}else{ProducerOutcome::Complete})
    }
    pub fn take_ready(&mut self)->Result<Vec<Arc<TensorLease>>> {
        if !self.completed {return Err(DataFlowError::Busy("tensor producer has no completed fence".into()));}
        let leases=self.leases.take().ok_or_else(||invalid("producer consumed"))?;
        let leases=if self.completed_reads.is_empty() {leases}else {
            leases.into_iter().zip(&self.completed_reads).map(|(lease,pin)|Arc::new(TensorLease {
                completed_read:Some(pin.clone()),backing:lease.backing.clone(),spec:lease.spec.clone(),
            })).collect()
        };
        self.writer.take();self.participants.clear();self.completed_reads.clear();Ok(leases)
    }
}
impl Drop for TensorWriteBatch {
    fn drop(&mut self) {drop(self.writer.take());self.participants.clear();self.completed_reads.clear();drop(self.leases.take());}
}
enum ReadBackend {Device(DeviceRead),Host(HostRead)}
pub struct TensorRead {read:Option<ReadBackend>,leases:Vec<Arc<TensorLease>>}
impl TensorRead {
    pub fn spec(&self)->&TensorSpec {self.leases[0].spec()}
    pub fn specs(&self)->Vec<&TensorSpec> {self.leases.iter().map(|l|l.spec()).collect()}
    pub fn export_ipc(&mut self,channel:UnixStream)->Result<DeviceIpcDescriptor> {
        let Some(ReadBackend::Device(reader))=self.read.as_mut() else {return Err(invalid("not a Device reader"));};reader.export_ipc(channel)
    }
    pub fn export_host(&mut self,channel:UnixStream)->Result<HostIpcDescriptor> {
        let Some(ReadBackend::Host(reader))=self.read.as_mut() else {return Err(invalid("not a Host reader"));};reader.export_ipc(channel)
    }
    pub fn cancel(&mut self) {match self.read.as_mut().unwrap() {ReadBackend::Device(r)=>r.cancel(),ReadBackend::Host(r)=>r.cancel()}}
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {match self.read.as_mut().unwrap() {ReadBackend::Device(r)=>r.poll_with(cx),ReadBackend::Host(r)=>r.poll_with(cx)}}
}
impl Drop for TensorRead {fn drop(&mut self) {drop(self.read.take());}}

#[cfg(test)]
mod retirement_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    use std::{sync::mpsc,time::Duration};

    #[test]
    fn failed_physical_free_preserves_original_byte_and_capacity_charges() {
        struct RejectFree;
        impl Transport for RejectFree {
            fn free_replica(&self,_:&Allocation)->Result<()> {Err(DataFlowError::Busy("still pinned".into()))}
        }
        let inner=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"failed-retirement".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        inner.register_location(location.clone(),1,32).unwrap();
        let allocation=inner.allocate_replica(&location,32).unwrap();
        let other_charge=Arc::new(());let retained=Arc::downgrade(&other_charge);
        let tensor=Arc::new(TensorLease {completed_read:None,spec:TensorSpec::contiguous(Dtype::U8,vec![32]),
            backing:SessionRef::direct(Backing {transport:Arc::new(RejectFree),allocation:allocation.clone(),reserved_bytes:32,
                tmp_charge:parking_lot::Mutex::new(None),capacity_charges:parking_lot::Mutex::new(vec![other_charge]),sessions:SessionUsers::default()})});
        let used=Arc::new(parking_lot::Mutex::new(0));tensor.charge_tmp(&used,32).unwrap();drop(tensor);
        assert_eq!(*used.lock(),32);assert!(retained.upgrade().is_some());
        assert_eq!(inner.pool_usage(&location).unwrap().available,0);
        inner.free_replica(&allocation).unwrap(); // test backend cleanup, not an IO completion claim
    }

    #[test]
    fn physical_slot_reuse_waits_for_original_byte_charge_retirement() {
        struct PausedFree {
            inner:Arc<LocalTransport>,freed:mpsc::Sender<()>,resume:parking_lot::Mutex<mpsc::Receiver<()>>,
        }
        impl Transport for PausedFree {
            fn free_replica(&self,allocation:&Allocation)->Result<()> {
                self.inner.free_replica(allocation)?;
                self.freed.send(()).unwrap();
                self.resume.lock().recv_timeout(Duration::from_secs(5)).unwrap();
                Ok(())
            }
        }
        let inner=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"retirement".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        inner.register_location(location.clone(),1,32).unwrap();
        let arena=TensorArena::new(inner.clone(),location.clone(),32).unwrap();
        let spec=TensorSpec::contiguous(Dtype::U8,vec![32]);
        let (freed_tx,freed_rx)=mpsc::channel();let (resume_tx,resume_rx)=mpsc::channel();
        let first=Arc::new(TensorLease {completed_read:None,spec:spec.clone(),backing:SessionRef::direct(Backing {
            transport:Arc::new(PausedFree {inner:inner.clone(),freed:freed_tx,resume:parking_lot::Mutex::new(resume_rx)}),
            allocation:inner.allocate_replica(&location,32).unwrap(),reserved_bytes:32,
            tmp_charge:parking_lot::Mutex::new(None),capacity_charges:parking_lot::Mutex::new(vec![]),sessions:SessionUsers::default(),
        })});
        let used=Arc::new(parking_lot::Mutex::new(0));first.charge_tmp(&used,32).unwrap();
        let freeing=std::thread::spawn(move||drop(first));
        freed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let second=arena.reserve(&[spec]).unwrap().remove(0);
        let (result_tx,result_rx)=mpsc::channel();let next_used=used.clone();
        let charging=std::thread::spawn(move||{let result=second.charge_tmp(&next_used,32);result_tx.send(result).unwrap();second});
        let early=result_rx.recv_timeout(Duration::from_millis(50));
        resume_tx.send(()).unwrap();freeing.join().unwrap();
        let second=charging.join().unwrap();
        assert!(matches!(early,Err(mpsc::RecvTimeoutError::Timeout)),"charge must wait for physical retirement, got {early:?}");
        result_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        drop(second);assert_eq!(*used.lock(),0);
        assert_eq!(inner.pool_usage(&location).unwrap().available,1);
    }
}
