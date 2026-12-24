use super::*;
use super::ipc_mappings::{Mapping,Mappings};

#[derive(Clone,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DevicePoolDescriptor {
    #[serde(default, skip_serializing_if = "crate::memory::DeviceKind::is_default")]
    pub kind: crate::memory::DeviceKind,
    pub uuid:[u8;16],
    pub handle:Vec<u8>,
    pub bytes:usize,
    pub page_bytes:usize,
    #[serde(default)] pub offset:usize,
}

impl Device {
    pub fn pool_descriptor(&self,slots:usize)->Result<DevicePoolDescriptor> {
        if self.on_demand.is_some() {return Err(DataFlowError::Invalid("on-demand tensors have individual IPC mappings, not a contiguous pool mapping".into()));}
        let view=self.ipc_view(0)?;
        let _current=self.context.enter()?;
        let mut uuid=abi::Uuid {bytes:[0;16]};
        check(unsafe {(self.context.api.uuid)(&mut uuid,self.context.device)},"pool device UUID")?;
        Ok(DevicePoolDescriptor {kind:self.kind(),uuid:uuid.bytes,handle:view.handle,bytes:slots*self.page_bytes,page_bytes:self.page_bytes,offset:view.offset})
    }
}

/// A persistent tensor address, not permission to touch any slot. Per-request
/// producer/reader events continue using the same shared IPC mapping registry.
pub struct ImportedDevicePool {mapping:Option<Mapping>,context:Arc<Context>,view:crate::memory::DeviceWriteView,exposed:bool}
impl ImportedDevicePool {
    /// # Safety
    /// Descriptor belongs to the live trusted MM's retained PoolMapping and
    /// the caller enforces request leases for every access through this base.
    pub unsafe fn open(descriptor:DevicePoolDescriptor,ordinal:u32)->Result<Self> {
        if descriptor.bytes==0 || descriptor.page_bytes==0 || descriptor.bytes%descriptor.page_bytes!=0 {
            return Err(DataFlowError::Invalid("Device pool mapping geometry".into()));
        }
        let handle=abi::IpcHandle {bytes:descriptor.handle.try_into().map_err(|_|DataFlowError::Invalid("device pool IPC handle".into()))?};
        let context=Context::shared_for_kind(descriptor.kind,ordinal)?;
        {let _current=context.enter()?;let mut uuid=abi::Uuid {bytes:[0;16]};
            check((context.api.uuid)(&mut uuid,context.device),"pool import device UUID")?;
            if uuid.bytes!=descriptor.uuid {return Err(DataFlowError::Invalid("pool physical device mismatch".into()));}}
        let mapping=Mappings::shared().acquire(context.clone(),descriptor.uuid,handle)?;
        let address=mapping.base.checked_add(descriptor.offset as u64)
            .ok_or_else(||DataFlowError::Invalid("Device pool IPC offset overflow".into()))?;
        let view=crate::memory::DeviceWriteView {address,bytes:descriptor.bytes,device:ordinal};
        Ok(Self {mapping:Some(mapping),context,view,exposed:false})
    }
    pub fn device_kind(&self) -> crate::memory::DeviceKind {
        self.context.device_kind()
    }
    /// # Safety
    /// Constructing a tensor is permitted; using it requires current per-slot
    /// request capabilities and recording all accesses in those grant events.
    pub unsafe fn view(&mut self)->Result<&crate::memory::DeviceWriteView> {
        if self.mapping.is_none() {return Err(DataFlowError::Stale("closed pool mapping".into()));}
        self.exposed=true;Ok(&self.view)
    }
    /// Join one explicit consumer stream while keeping the authorized mapping
    /// alive. This does not close mappings or release any allocation owner.
    pub async fn wait_stream_completion(&mut self,stream:u64)->Result<()> {
        if self.mapping.is_none() {return Err(DataFlowError::Stale("closed pool mapping".into()));}
        let checked=(|| {
            let _current=self.context.enter()?;
            if stream!=0 {
                let mut actual=std::ptr::null_mut();
                check(unsafe {(self.context.api.stream_context)(stream as usize as Handle,&mut actual)},"model consumer stream context")?;
                if actual!=self.context.handle {return Err(DataFlowError::Invalid("foreign model consumer stream context".into()));}
            }
            Ok(())
        })();
        let result=match checked {
            Ok(())=>super::completion::wait(self.context.clone(),stream as usize).await,
            Err(error)=>Err(error),
        };
        if result.is_err() {
            if let Some(mapping)=&mut self.mapping {mapping.quarantine();}
        }
        result
    }
    /// # Safety
    /// Every tensor/address derived here is dead and every access was fenced.
    /// After success the native rank may send its pool-close ACK to the MM.
    pub unsafe fn close(&mut self)->Result<()> {
        if let Some(mapping)=&mut self.mapping {mapping.release()?;}
        self.mapping.take();self.exposed=false;Ok(())
    }
    /// Final model-pool shutdown only. Caller has retired all derived tensor
    /// objects; the driver itself confirms outstanding device work is drained.
    /// Request completion continues to use its narrow per-grant events.
    pub fn synchronize_and_close(&mut self)->Result<()> {
        if self.mapping.is_none() {return Ok(());}
        let result=(|| {let _current=self.context.enter()?;
            check(unsafe {(self.context.api.context_synchronize)()},"pool shutdown context fence")})();
        if let Err(error)=result {
            if let Some(mapping)=&mut self.mapping {mapping.quarantine();}
            return Err(DataFlowError::Quarantined(error.to_string()));
        }
        unsafe {self.close()}
    }
}
impl Drop for ImportedDevicePool {
    fn drop(&mut self) {if self.exposed {if let Some(mapping)=&mut self.mapping {mapping.quarantine();}}}
}

#[cfg(test)]
mod kind_tests {
    use super::*;
    use crate::memory::DeviceKind;

    #[test]
    fn device_pool_descriptor_preserves_cuda_wire_and_rejects_reserved_npu_open() {
        let cuda_desc = DevicePoolDescriptor {
            kind: DeviceKind::Cuda,
            uuid: [1; 16],
            handle: vec![2; 64],
            bytes: 4096,
            page_bytes: 4096,
            offset: 0,
        };
        let wire = serde_json::to_string(&cuda_desc).unwrap();
        assert!(!wire.contains("\"kind\""));
        let parsed: DevicePoolDescriptor = serde_json::from_str(&wire).unwrap();
        assert_eq!(parsed.kind, DeviceKind::Cuda);

        let npu_desc = DevicePoolDescriptor {
            kind: DeviceKind::Npu,
            uuid: [3; 16],
            handle: vec![4; 32],
            bytes: 4096,
            page_bytes: 4096,
            offset: 0,
        };
        let npu_wire = serde_json::to_string(&npu_desc).unwrap();
        assert!(npu_wire.contains("\"kind\":\"npu\""));
        let opened = unsafe { ImportedDevicePool::open(npu_desc, 0) };
        assert!(matches!(opened, Err(DataFlowError::Invalid(_))));
    }
}
