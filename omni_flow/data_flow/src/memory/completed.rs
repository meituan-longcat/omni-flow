//! Immutable subview access retains the canonical producer pin. It never
//! releases the producer, acquires a competing slot lock, or allocates storage.
use super::{pool::StoragePin,backends::device::ProducerEvent,HostRead,HostWrite,DeviceRead,DeviceWrite};
use crate::types::{Result,DataFlowError};
pub(crate) struct CompletedRead {pin:StoragePin,event:Option<ProducerEvent>,view:Option<super::DeviceWriteView>}
impl CompletedRead {
    pub(super) fn host(pin:&StoragePin)->Self {Self {pin:pin.retain_completed_read(),event:None,view:None}}
    pub(super) fn device(pin:&StoragePin,event:&ProducerEvent,view:super::DeviceWriteView)->Result<Self> {
        Ok(Self {pin:pin.retain_completed_read(),event:Some(event.independent()?),view:Some(view)})
    }
    pub(crate) fn address_device(&self)->Result<(u64,Option<u32>)> {
        match self.view {Some(view)=>Ok((view.address,Some(view.device))),None=>Ok((self.pin.host_view()?.address as u64,None))}
    }
    pub(crate) fn read_range(&self,offset:usize,bytes:&mut [u8])->Result<()> {self.pin.read_range(offset,bytes)}
    pub(crate) fn host_reader(items:&[&Self])->Result<HostRead> {
        if items.iter().any(|i|i.event.is_some()) {return Err(DataFlowError::Invalid("completed CPU reader device mismatch".into()));}
        let pins=items.iter().map(|i|i.pin.retain_completed_read()).collect::<Vec<_>>();
        let views=pins.iter().map(StoragePin::host_view).collect::<Result<Vec<_>>>()?;
        Ok(HostRead::new(HostWrite::new(pins,views,true)))
    }
    pub(crate) fn device_reader(items:&[&Self])->Result<DeviceRead> {
        let event=items.first().and_then(|i|i.event.as_ref()).ok_or_else(||DataFlowError::Invalid("completed CUDA reader device mismatch".into()))?.independent()?;
        let pins=items.iter().map(|i|i.pin.retain_completed_read()).collect::<Vec<_>>();
        let views=items.iter().map(|i|i.view.ok_or_else(||DataFlowError::Invalid("completed CUDA reader device mismatch".into()))).collect::<Result<Vec<_>>>()?;
        Ok(DeviceRead::new(DeviceWrite::new(pins,event,views)))
    }
}
