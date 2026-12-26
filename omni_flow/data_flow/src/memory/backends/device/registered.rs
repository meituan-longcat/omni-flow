//! One registered CUDA arena, owned until TE unregister confirms completion.
use super::*;
use crate::transfer_engine::{DeviceMemory,NativeBuffer,NativeEngine};

fn eligibility(supported:i32,ordering:i32,flush_options:i32)->bool {
    supported!=0 && (ordering>=200 || flush_options&1!=0)
}
impl Device {
    fn prepare_direct(&mut self)->Result<bool> {
        // The pinned SDK is built WITH_NVIDIA_PEERMEM, not DMA-BUF. Absence
        // is an explicit unsupported route before any registration/submission.
        if !std::path::Path::new("/sys/module/nvidia_peermem").is_dir() {return Ok(false);}
        let Some(api)=self.context.api.direct_api() else {return Ok(false);};
        let _current=self.context.enter()?;
        let mut values=[0;3];
        for (value,attribute) in values.iter_mut().zip([116,118,117]) {
            let code=unsafe {(api.attribute)(value,attribute,self.context.device)};
            // Older drivers/unsupported attributes: no MR or DMA was attempted.
            if code==1 || code==801 {return Ok(false);}
            check(code,"GPUDirect capability query")?;
        }
        if !eligibility(values[0],values[1],values[2]) {return Ok(false);}
        if values[1]<200 {
            // Establish support for the actual IPC-consumer visibility scope
            // before registration. This is not a completion claim: no remote
            // operation exists yet, and later writes are flushed again.
            let code=unsafe {(api.flush)(0,200)};
            if code==1 || code==801 {return Ok(false);}
            check(code,"GPUDirect visibility capability")?;
        }
        let enabled:u32=1;
        check(unsafe {(api.sync_memops)((&enabled as *const u32).cast(),6,self.address)},"GPUDirect synchronous memory ordering")?;
        self.direct=Some((api,values[1]<200));
        Ok(true)
    }
}
impl DeviceMemory for Device {
    fn remote_write_visible(&self)->Result<()> {
        let Some((api,flush))=self.direct else {
            return super::runtime::runtime_for(self.kind()).flush_remote_write_visibility(self.ordinal());
        };
        let current=self.context.enter()?;
        if flush {check(unsafe {(api.flush)(0,200)},"GPUDirect remote write visibility")?;}
        drop(current);
        if !self.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("GPUDirect context restore".into()));}
        Ok(())
    }
    fn visibility_device_key(&self)->Option<u64> {
        Some(((self.kind() as u64) << 32) | (self.ordinal() as u64))
    }
}
pub(in crate::memory) struct RegisteredDevice {buffer:NativeBuffer,device:Arc<Device>,page_bytes:usize}
impl RegisteredDevice {
    pub fn backing(mut device:Device,engine:&NativeEngine,slots:usize,bytes:usize)->Result<Box<dyn Backing>> {
        if !engine.device_registration_allowed() {return Ok(Box::new(device));}
        let kind = device.kind();
        let rt = super::runtime::runtime_for(kind);
        if !rt.capabilities(device.ordinal())?.direct_rdma {return Ok(Box::new(device));}
        let total=slots.checked_mul(bytes).ok_or_else(||DataFlowError::Invalid("Device registration size".into()))?;
        let direct_ready = if device.context.api.direct_api().is_some() {
            device.prepare_direct()?
        } else {
            rt.prepare_direct_rdma(device.ordinal(), device.address, total)?
        };
        if !direct_ready {return Ok(Box::new(device));}
        let device=Arc::new(device);
        let buffer={let _current=device.context.enter()?;
            unsafe {engine.register_device_owned_with_kind(device.address as usize,total,kind,device.ordinal(),device.clone())}?};
        Ok(Box::new(Self {buffer,device,page_bytes:bytes}))
    }
}
impl Backing for RegisteredDevice {
    fn retire(&mut self)->Result<()> {
        self.buffer.retire()?;
        Arc::get_mut(&mut self.device).ok_or_else(||DataFlowError::Busy("Device backing owner".into()))?.retire()
    }
    fn healthy(&self)->bool {self.device.healthy()}
    fn device_io(&self)->Option<&Device> {Some(&self.device)}
    fn registered_range(&self,slot:usize,bytes:usize)->Option<NativeBuffer> {
        self.buffer.slice(slot.checked_mul(self.page_bytes)?,bytes).ok()
    }
    fn registered_range_at(&self, byte_offset: usize, bytes: usize) -> Option<NativeBuffer> {
        self.buffer.slice(byte_offset, bytes).ok()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eligibility_requires_device_support_and_cross_context_visibility() {
        assert!(!eligibility(0,200,1));
        assert!(!eligibility(1,0,0));
        assert!(!eligibility(1,100,0));
        assert!(eligibility(1,200,0));
        assert!(eligibility(1,0,1));
        assert!(eligibility(1,100,1));
    }
}
