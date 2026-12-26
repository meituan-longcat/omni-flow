//! Owned access leases: metadata locks are never held across native IO.
use super::{retain_engine, Inner};
use crate::{core::memory::Access, types::{DataFlowError, Result}};
use parking_lot::Mutex;
use std::sync::{Arc, atomic::Ordering};

struct BufferState {
    bytes: Option<BufferMemory>,
    quarantined: bool,
    active:Vec<(usize,usize,Access)>,
}
pub(crate) trait DeviceMemory: Send+Sync {
    fn remote_write_visible(&self)->Result<()>;
    fn visibility_device_key(&self)->Option<u64> { None }
}
pub(super) enum BufferMemory {Owned(Box<[u8]>),Mapped {address:usize,bytes:usize,_owner:Arc<dyn Send+Sync>},
    Device {address:usize,bytes:usize,owner:Arc<dyn DeviceMemory>}}
impl BufferMemory {
    fn address(&self)->usize {match self {Self::Owned(bytes)=>bytes.as_ptr() as usize,Self::Mapped {address,..}|Self::Device {address,..}=>*address}}
    fn len(&self)->usize {match self {Self::Owned(bytes)=>bytes.len(),Self::Mapped {bytes,..}|Self::Device {bytes,..}=>*bytes}}
    fn host(&self)->Result<()> {if matches!(self,Self::Device {..}) {Err(DataFlowError::Invalid("Device registration cannot use Host byte IO".into()))} else {Ok(())}}
}
struct BufferInner { engine: Arc<Inner>, state: Mutex<BufferState> }

#[derive(Clone)]
pub struct NativeBuffer { inner: Arc<BufferInner>,offset:usize,bytes:usize }

/// Access authority, not a borrowed lock. Its Arc keeps registration and bytes
/// alive when the original buffer or engine facade is dropped.
pub(crate) struct NativePin {
    buffer: NativeBuffer,
    access: Access,
    address: usize,
    bytes: usize,
}
impl NativePin {
    pub fn address(&self) -> u64 { self.address as u64 }
    pub fn len(&self) -> usize { self.bytes }
    pub fn region_id(&self) -> u64 {
        Arc::as_ptr(&self.buffer.inner) as usize as u64
    }
    pub fn visibility_key(&self) -> Option<u64> {
        let state = self.buffer.inner.state.lock();
        match state.bytes.as_ref().unwrap() {
            BufferMemory::Device { owner, .. } => {
                Some(owner.visibility_device_key().unwrap_or_else(|| self.region_id()))
            }
            _ => None,
        }
    }
    pub fn remote_write_visible(&self)->Result<()> {
        let owner={let state=self.buffer.inner.state.lock();
            match state.bytes.as_ref().unwrap() {BufferMemory::Device {owner,..}=>Some(owner.clone()),_=>None}};
        if let Some(owner)=owner {owner.remote_write_visible()?;}
        Ok(())
    }
    pub fn quarantine(&self) {
        eprintln!("[ERROR] [data_flow] native buffer pin quarantined (poisoning engine)");
        self.buffer.inner.state.lock().quarantined = true;
        self.buffer.inner.engine.poisoned.store(true, Ordering::Release);
        retain_engine(&self.buffer.inner.engine);
    }
}
impl Drop for NativePin {
    fn drop(&mut self) {
        let mut state = self.buffer.inner.state.lock();
        let at=state.active.iter().position(|range|*range==(self.buffer.offset,self.buffer.bytes,self.access)).expect("owned native range pin");
        state.active.swap_remove(at);
    }
}

/// Owns immutable registered source bytes. The unsafe raw-address submitter
/// must retain this until remote completion, or quarantine on uncertainty.
pub struct ReadExport { pin: NativePin }
impl ReadExport {
    pub fn is_device(&self)->bool {matches!(self.pin.buffer.inner.state.lock().bytes.as_ref().unwrap(),BufferMemory::Device {..})}
    pub fn address(&self) -> u64 { self.pin.address() }
    pub fn len(&self) -> usize { self.pin.len() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn endpoint(&self) -> &str { &self.pin.buffer.inner.engine.endpoint }
    pub fn region_id(&self) -> u64 { Arc::as_ptr(&self.pin.buffer.inner) as usize as u64 }
    pub fn quarantine(self) { self.pin.quarantine(); }
}

impl NativeBuffer {
    pub(crate) fn retire(&mut self)->Result<()> {
        let inner=Arc::get_mut(&mut self.inner).ok_or_else(||DataFlowError::Busy("registered buffer still has views or IO pins".into()))?;
        let state=inner.state.get_mut();
        if state.bytes.is_none() {return Ok(());}
        if state.quarantined || inner.engine.poisoned.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("registered buffer teardown".into()));}
        if !state.active.is_empty() {return Err(DataFlowError::Busy("registered buffer IO".into()));}
        let memory=state.bytes.as_ref().unwrap();
        let result={let _calls=inner.engine.calls.lock();unsafe {(inner.engine.api.unregister)(inner.engine.handle,memory.address() as *mut std::ffi::c_void)}};
        if result!=0 {
            state.quarantined=true;inner.engine.poisoned.store(true,Ordering::Release);retain_engine(&inner.engine);
            return Err(DataFlowError::Quarantined("native unregister unconfirmed".into()));
        }
        state.bytes.take();Ok(())
    }
    pub(super) fn new(engine: Arc<Inner>, bytes: Box<[u8]>) -> Self {
        Self::with_memory(engine,BufferMemory::Owned(bytes))
    }
    pub(super) fn with_memory(engine:Arc<Inner>,bytes:BufferMemory)->Self {
        let len=bytes.len();
        Self { inner: Arc::new(BufferInner { engine, state: Mutex::new(BufferState {
            bytes: Some(bytes), quarantined: false, active:Vec::new(),
        }) }),offset:0,bytes:len }
    }
    /// Borrow a validated range of one registration. This is access metadata,
    /// not allocation authority; common StoragePins authorize physical runs.
    pub(crate) fn slice(&self,offset:usize,bytes:usize)->Result<Self> {
        if bytes==0 || offset.checked_add(bytes).is_none_or(|end|end>self.bytes) {return Err(DataFlowError::Invalid("native buffer view bounds".into()));}
        Ok(Self {inner:self.inner.clone(),offset:self.offset+offset,bytes})
    }
    pub(super) fn belongs_to(&self, engine: &Arc<Inner>) -> bool { Arc::ptr_eq(&self.inner.engine, engine) }
    fn check_range(&self, state: &BufferState, start: usize, len: usize, access: Access) -> Result<()> {
        if state.bytes.is_none() {return Err(DataFlowError::Stale("retired native registration".into()));}
        if state.quarantined || self.inner.engine.poisoned.load(Ordering::Acquire) {
            return Err(DataFlowError::Quarantined("native buffer".into()));
        }
        if len > 0 && state.active.iter().any(|(offset,bytes,held)|start<offset+bytes && *offset<start+len && (*held==Access::Write || access==Access::Write)) {
            return Err(DataFlowError::Busy("native buffer access conflict".into()));
        }
        Ok(())
    }
    fn check(&self, state: &BufferState, access: Access) -> Result<()> {
        self.check_range(state, self.offset, self.bytes, access)
    }
    pub(crate) fn check_access(&self, access: Access) -> Result<()> {
        let state = self.inner.state.lock();
        self.check(&state, access)
    }
    pub(crate) fn pin(&self, access: Access) -> Result<NativePin> {
        let mut state = self.inner.state.lock();
        self.check(&state, access)?;
        let bytes = self.bytes;
        let address=state.bytes.as_ref().unwrap().address()+self.offset;
        state.active.push((self.offset,self.bytes,access));
        Ok(NativePin { buffer: self.clone(), access, address, bytes })
    }
    pub fn export_read(&self) -> Result<ReadExport> { Ok(ReadExport { pin: self.pin(Access::Read)? }) }
    pub fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        let mut state = self.inner.state.lock();
        let end = offset.checked_add(bytes.len()).filter(|end| *end <= self.bytes)
            .ok_or_else(|| DataFlowError::Invalid("native write bounds".into()))?;
        let _=end;
        self.check_range(&state, self.offset + offset, bytes.len(), Access::Write)?;
        let memory = state.bytes.as_mut().unwrap();
        memory.host()?;
        unsafe {std::ptr::copy_nonoverlapping(bytes.as_ptr(),(memory.address()+self.offset+offset) as *mut u8,bytes.len());}Ok(())
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        let state = self.inner.state.lock();
        self.check(&state, Access::Read)?;
        state.bytes.as_ref().unwrap().host()?;
        let mut bytes=vec![0;self.bytes];
        unsafe {std::ptr::copy_nonoverlapping((state.bytes.as_ref().unwrap().address()+self.offset) as *const u8,bytes.as_mut_ptr(),bytes.len());}Ok(bytes)
    }
    pub(crate) fn read_into(&self, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let state = self.inner.state.lock();
        let end = offset.checked_add(bytes.len()).filter(|end| *end <= self.bytes)
            .ok_or_else(|| DataFlowError::Invalid("native read bounds".into()))?;
        let _=end;
        self.check_range(&state, self.offset + offset, bytes.len(), Access::Read)?;
        let memory = state.bytes.as_ref().unwrap();
        memory.host()?;
        unsafe {std::ptr::copy_nonoverlapping((memory.address()+self.offset+offset) as *const u8,bytes.as_mut_ptr(),bytes.len());}Ok(())
    }
    /// Same-process shortcut; ordering is by shared backing, not facade address.
    pub(crate) fn copy_local_to(&self, target: &Self) -> Result<()> {
        self.inner.state.lock().bytes.as_ref().unwrap().host()?;
        target.inner.state.lock().bytes.as_ref().unwrap().host()?;
        if self.bytes!=target.bytes {return Err(DataFlowError::Invalid("local copy size mismatch".into()));}
        if Arc::ptr_eq(&self.inner,&target.inner) && self.offset==target.offset {return self.check(&self.inner.state.lock(),Access::Read);}
        let source=self.pin(Access::Read)?;let destination=target.pin(Access::Write)?;
        unsafe {std::ptr::copy_nonoverlapping(source.address as *const u8,destination.address as *mut u8,self.bytes);}
        Ok(())
    }
}
impl Drop for BufferInner {
    fn drop(&mut self) {
        let state = self.state.get_mut();
        let Some(memory) = state.bytes.take() else {return;};
        let _calls = self.engine.calls.lock();
        if state.quarantined || self.engine.poisoned.load(Ordering::Acquire)
            || unsafe { (self.engine.api.unregister)(self.engine.handle, memory.address() as *mut std::ffi::c_void) } != 0 {
            self.engine.poisoned.store(true, Ordering::Release);
            retain_engine(&self.engine); std::mem::forget(memory);
        }
    }
}
