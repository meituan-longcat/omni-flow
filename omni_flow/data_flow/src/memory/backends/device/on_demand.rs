//! Weight storage uses the same slot authority and IO pins as fixed arenas.
//! Capacity is logical; each pinned tensor gets one CUDA allocation. The pool
//! serializes materialization/free, and never frees storage while IO is pinned.
use super::*;
use crate::core::memory::SlotKey;
use std::collections::BTreeMap;

struct Segment {key:SlotKey,address:u64}
pub(super) struct Segments(parking_lot::Mutex<BTreeMap<usize,Segment>>);
impl Device {
    #[allow(dead_code)]
    pub fn on_demand(ordinal:u32,page_bytes:usize)->Result<Self> {
        Self::on_demand_with_kind(crate::memory::DeviceKind::Cuda, ordinal, page_bytes)
    }
    pub fn on_demand_with_kind(kind:crate::memory::DeviceKind,ordinal:u32,page_bytes:usize)->Result<Self> {
        if page_bytes==0 {return Err(DataFlowError::Invalid("zero device page size".into()));}
        Self::on_demand_context(Context::shared_for_kind(kind,ordinal)?,page_bytes)
    }
    pub(super) fn on_demand_context(context:Arc<Context>,page_bytes:usize)->Result<Self> {
        let waves=WavePool::shared_for_context(context.clone(),super::DEVICE_WAVE_LANES,crate::memory::pool::device_staging_bytes(),0)?;
        Ok(Self {context,address:0,page_bytes,waves,strided_waves:parking_lot::Mutex::new(None),direct:None,on_demand:Some(Segments(parking_lot::Mutex::new(BTreeMap::new())))})
    }
    pub fn is_on_demand(&self)->bool {self.on_demand.is_some()}
    pub fn ensure_segments(&self,keys:&[SlotKey])->Result<()> {
        let Some(segments)=&self.on_demand else {return Ok(());};
        let mut segments=segments.0.lock();
        let _current=self.context.enter()?;
        for key in keys {
            let slot=key.slot() as usize;
            if let Some(old)=segments.get(&slot) {
                if old.key!=*key {return Err(DataFlowError::Quarantined("weight backing generation mismatch".into()));}
                continue;
            }
            let mut address=0;
            // The logical arena has already checked capacity and contiguous
            // ownership. No full-capacity cudaMalloc occurs at registration.
            // Round allocations >= 2 MiB up to a 2 MiB multiple so NVIDIA Hopper
            // cuIpcOpenMemHandle keeps 2 MiB huge-page TLB mappings instead of
            // falling back to 64 KiB pages (~10-15% HBM bandwidth loss in followers).
            const HUGE_PAGE_ALIGN: usize = 2 * 1024 * 1024;
            let raw_bytes = key.bytes().max(1);
            let alloc_bytes = if raw_bytes >= HUGE_PAGE_ALIGN {
                raw_bytes.checked_add(HUGE_PAGE_ALIGN - 1).map(|v| v & !(HUGE_PAGE_ALIGN - 1)).unwrap_or(raw_bytes)
            } else {
                raw_bytes
            };
            check(unsafe {(self.context.api.allocate)(&mut address,alloc_bytes)},"weight tensor allocation")?;
            segments.insert(slot,Segment {key:*key,address});
        }
        Ok(())
    }
    pub fn release_segments(&self,keys:&[SlotKey])->Result<()> {
        let Some(segments)=&self.on_demand else {return Ok(());};
        let mut segments=segments.0.lock();
        let _current=self.context.enter().map_err(|error| {
            self.context.healthy.store(false,Ordering::Release);
            DataFlowError::Quarantined(format!("weight free context unavailable: {error}"))
        })?;
        for key in keys {
            let slot=key.slot() as usize;
            let Some(segment)=segments.get(&slot) else {continue;}; // Reserved but never accessed.
            if segment.key!=*key {self.context.healthy.store(false,Ordering::Release);return Err(DataFlowError::Quarantined("weight backing free generation mismatch".into()));}
            if unsafe {(self.context.api.free)(segment.address)}!=0 {
                self.context.healthy.store(false,Ordering::Release);
                return Err(DataFlowError::Quarantined("weight tensor free unconfirmed".into()));
            }
            segments.remove(&slot);
        }
        Ok(())
    }
}
impl Segments {
    pub(super) fn address(&self,slot:usize,offset:usize,page_bytes:usize)->u64 {
        // Called only under a validated storage pin, after ensure_segments.
        let segments=self.0.lock();
        let (start,segment)=segments.range(..=slot).next_back().expect("pinned device segment");
        let relative=(slot-start)*page_bytes+offset;
        assert!(relative<=segment.key.bytes(),"pinned device segment bounds");
        segment.address+relative as u64
    }
    pub(super) fn ipc_view(&self,device:&Device,slot:usize)->Result<ipc::IpcView> {
        let segments=self.0.lock();
        let (start,segment)=segments.range(..=slot).next_back().ok_or_else(||DataFlowError::Stale("unmaterialized device tensor".into()))?;
        let offset=(slot-start)*device.page_bytes;
        if offset>=segment.key.bytes() {return Err(DataFlowError::Stale("device tensor IPC bounds".into()));}
        let _current=device.context.enter()?;
        let mut handle=abi::IpcHandle {bytes:[0;64]};
        check(unsafe {(device.context.api.memory_export)(&mut handle,segment.address)},"weight tensor memory export")?;
        Ok(ipc::IpcView {handle:handle.bytes.to_vec(),offset,bytes:segment.key.bytes()-offset})
    }
    pub(super) fn retire(&self,device:&Device)->Result<()> {
        let mut segments=self.0.lock();
        let _current=device.context.enter()?;
        while let Some((&slot,segment))=segments.first_key_value() {
            if unsafe {(device.context.api.free)(segment.address)}!=0 {
                device.context.healthy.store(false,Ordering::Release);
                return Err(DataFlowError::Quarantined("weight storage retirement unconfirmed".into()));
            }
            segments.remove(&slot);
        }
        Ok(())
    }
}
