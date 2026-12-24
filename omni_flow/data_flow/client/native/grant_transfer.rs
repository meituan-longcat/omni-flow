//! Direct numerical tensor transfers under the original imported grant.
//! Planning is local and side-effect free except the original copy reservation;
//! the owned workspace retains this whole object before the first DMA poll.
use super::*;
use super::tensor_copy::CopyReservation;
use omni_flow_data_flow_v2::memory::{ComputeCopy,ComputeCopyLane,ComputeStreamProof,record_compute_stream,TensorReadPlan};
use crate::sequence_cleanup::Failure;

pub(crate) struct GrantTransferBinding {
    pub tensor:Py<PyAny>, pub index:usize, pub spec:TensorSpec,
    pub stream:Option<u64>,
    /// A composite arena references a logical tensor interval without making
    /// a Python contiguous/reshape temporary. Units are logical bytes (arena boundaries may split an element).
    pub logical_window:Option<(usize,usize)>,
}
pub(crate) struct NativeByteBinding {pub bytes:Arc<[u8]>,pub index:usize,pub spec:TensorSpec}
struct Entry {
    _tensor:Option<Py<PyAny>>, _bytes:Option<Arc<[u8]>>, source:TensorReadPlan, target:TensorReadPlan,
    source_device:Option<(u32,u64)>, target_device:Option<(u32,u64)>,
    source_window:Option<(usize,usize)>, target_window:Option<(usize,usize)>,
    producer:Option<std::pin::Pin<Box<dyn std::future::Future<Output=NativeResult<ComputeStreamProof>>+Send>>>,
    source_proof:Option<ComputeStreamProof>, lane:Option<ComputeCopyLane>, started:bool, producer_initializing:bool,
}
pub(crate) struct PreparedGrantTransfer {
    grant:NativeGrant, _reservation:CopyReservation, entries:Vec<Entry>,
    physical_confirmed:bool,
}
impl PreparedGrantTransfer {
    /// Capture writes into the original grant; restore reads it into an
    /// independently allocated numerical destination. No DLPack view escapes.
    pub(crate) fn capture(py:Python<'_>,grant:NativeGrant,bindings:Vec<GrantTransferBinding>,
        grant_stream:Option<u64>,restore:bool)->PyResult<Self> {
        if bindings.is_empty() {return Err(PyValueError::new_err("empty workspace transfer"));}
        if grant.owner.device.is_some()!=grant_stream.is_some() {
            return Err(PyValueError::new_err("workspace transfer requires its actual device stream"));
        }
        if !restore && grant.owner.read_only {return Err(PyValueError::new_err("workspace transfer destination is read-only"));}
        let reservation=grant.reserve_transfer_owned().map_err(error)?;
        let mut entries=Vec::with_capacity(bindings.len());
        for binding in bindings {
            let copy=TensorCopy::capture(py,binding.tensor,binding.stream,restore)?;
            let (tensor,address,mut tensor_spec,tensor_device)=copy.into_pending_parts()?;
            let mut grant_spec=binding.spec;
            if binding.logical_window.is_none() && (tensor_spec.dtype!=grant_spec.dtype || tensor_spec.shape!=grant_spec.shape) {
                return Err(PyValueError::new_err("workspace transfer tensor and declared view differ"));
            }
            // The previous packing contract copies one value for each broadcast
            // axis. Preserve its wire stride without writing aliased destinations.
            let strides=grant_spec.strides().map_err(error)?;
            if !restore {
                for axis in (0..strides.len()).rev() {
                    if strides[axis]==0 && grant_spec.shape[axis]>1 {
                        grant_spec.shape[axis]=1;tensor_spec.shape[axis]=1;
                    }
                }
            }
            let (grant_address,grant_bytes)={
                let mut state=grant.owner.state.lock();state.check_copy_owned().map_err(error)?;
                let backend=state.backend.as_mut().ok_or_else(||PyRuntimeError::new_err("workspace mapping absent"))?;
                unsafe {match backend {
                    Backend::Host(g)=>g.views().map_err(error)?.get(binding.index).map(|v|(v.address as u64,v.bytes)),
                    Backend::DeviceRead(g)=>g.views().map_err(error)?.get(binding.index).map(|v|(v.address,v.bytes)),
                    Backend::DeviceWrite(g)=>g.views().map_err(error)?.get(binding.index).map(|v|(v.address,v.bytes)),
                }}.ok_or_else(||PyValueError::new_err("workspace transfer view index"))?
            };
            crate::tensor::validate_tensor_layout_for_device_owned(&grant_spec,grant_address,grant_bytes,grant.owner.device_target).map_err(error)?;
            let tensor_plan=unsafe {TensorReadPlan::new(address,tensor_spec)}.map_err(error)?;
            if let Some((start,bytes))=binding.logical_window {
                if start.checked_add(bytes).is_none_or(|end|end>tensor_plan.bytes()) || bytes!=grant_spec.byte_len().map_err(error)? {
                    return Err(PyValueError::new_err("workspace logical segment byte coverage"));
                }
            }
            let grant_plan=unsafe {TensorReadPlan::new(grant_address,grant_spec)}.map_err(error)?;
            let grant_device=grant.owner.device.map(|d|(d,grant_stream.unwrap()));
            let (source,target,source_device,target_device)=if restore {
                (grant_plan,tensor_plan,grant_device,tensor_device)
            }else {(tensor_plan,grant_plan,tensor_device,grant_device)};
            // Check actual logical runs, not only allocation bases. The original
            // MM allocation is never a legal source/destination alias.
            if source_device.map(|d|d.0)==target_device.map(|d|d.0) {
                let src=source.ranges().collect::<Vec<_>>();
                let dst=target.ranges().collect::<Vec<_>>();
                if src.iter().any(|(s,_,n)|dst.iter().any(|(t,_,m)|*s<*t+*m as u64&&*t<*s+*n as u64)) {
                    return Err(PyValueError::new_err("workspace transfer aliases the original grant"));
                }
            }
            entries.push(Entry{_tensor:Some(tensor),_bytes:None,source,target,source_device,target_device,
                source_window:if restore {None}else {binding.logical_window}, target_window:if restore {binding.logical_window}else {None},
                producer:None,source_proof:None,lane:None,started:false,producer_initializing:false});
        }
        Ok(Self{grant,_reservation:reservation,entries,physical_confirmed:true})
    }
    /// An owned numerical byte source uses the same grant reservation, bounds
    /// checks, transfer lanes and physical outcome as the Tensor adapter.
    pub(crate) fn capture_bytes(grant:NativeGrant,bindings:Vec<NativeByteBinding>,
        grant_stream:Option<u64>)->NativeResult<Self> {
        if bindings.is_empty() || grant.owner.read_only || grant.owner.device.is_some()!=grant_stream.is_some() {
            return Err(DataFlowError::Invalid("native byte transfer requires writable original grant and actual device stream".into()));
        }
        let reservation=grant.reserve_transfer_owned()?;
        let mut entries=Vec::with_capacity(bindings.len());
        for binding in bindings {
            if binding.bytes.len()!=binding.spec.byte_len()? || !binding.spec.is_contiguous()? {
                return Err(DataFlowError::Invalid("native byte source differs from its declared dense shape".into()));
            }
            let (address,available)={
                let mut state=grant.owner.state.lock();state.check_copy_owned()?;
                let backend=state.backend.as_mut().ok_or_else(||DataFlowError::Stale("workspace mapping absent".into()))?;
                unsafe {match backend {
                    Backend::Host(g)=>g.views()?.get(binding.index).map(|v|(v.address as u64,v.bytes)),
                    Backend::DeviceRead(g)=>g.views()?.get(binding.index).map(|v|(v.address,v.bytes)),
                    Backend::DeviceWrite(g)=>g.views()?.get(binding.index).map(|v|(v.address,v.bytes)),
                }}.ok_or_else(||DataFlowError::Invalid("native byte transfer view index".into()))?
            };
            crate::tensor::validate_tensor_layout_for_device_owned(&binding.spec,address,available,grant.owner.device_target)?;
            let mut source_spec=binding.spec.clone();source_spec.offset=0;
            let source=unsafe {TensorReadPlan::new(binding.bytes.as_ptr() as u64,source_spec)}?;
            let target=unsafe {TensorReadPlan::new(address,binding.spec)}?;
            entries.push(Entry{_tensor:None,_bytes:Some(binding.bytes),source,target,
                source_device:None,target_device:grant.owner.device.map(|ordinal|(ordinal,grant_stream.unwrap())),
                source_window:None,target_window:None,producer:None,source_proof:None,lane:None,started:false,producer_initializing:false});
        }
        Ok(Self{grant,_reservation:reservation,entries,physical_confirmed:true})
    }
    pub(crate) fn physical_confirmed(&self)->bool {self.physical_confirmed}
    /// This exact object is retained on the original NativeWorkspace before
    /// entry. A cancelled Python observer cannot drop its sources or mapping.
    pub(crate) async fn run_owned(&mut self)->Result<(),Failure> {
        let mut failures=Vec::new();
        let can_batch_d2d = self.entries.len() > 1 && {
            let first_sd = self.entries[0].source_device;
            let first_td = self.entries[0].target_device;
            match (first_sd, first_td) {
                (Some((s_ord, s_stream)), Some((t_ord, t_stream))) => {
                    self.entries.iter().all(|e| {
                        e.source_device == Some((s_ord, s_stream))
                            && e.target_device == Some((t_ord, t_stream))
                    })
                }
                _ => false,
            }
        };
        if can_batch_d2d {
            let (s_ord, s_stream) = self.entries[0].source_device.unwrap();
            let (t_ord, t_stream) = self.entries[0].target_device.unwrap();
            self.physical_confirmed = false;
            for entry in &mut self.entries {
                entry.started = true;
            }
            let batch_result: NativeResult<()> = async {
                if s_ord != t_ord || s_stream != t_stream {
                    self.entries[0].producer_initializing = true;
                    self.entries[0].producer = Some(Box::pin(record_compute_stream(s_ord, s_stream)?));
                    self.entries[0].producer_initializing = false;
                    let proof = self.entries[0].producer.as_mut().unwrap().await?;
                    self.entries[0].producer.take();
                    self.entries[0].source_proof = Some(proof);
                }
                let mut copies = Vec::new();
                for entry in &self.entries {
                    let runs = zip_windows(&entry.source, entry.source_window, &entry.target, entry.target_window)?;
                    for (source, target, bytes) in runs {
                        if s_ord == t_ord {
                            copies.push(ComputeCopy::Device { source, target, bytes });
                        } else {
                            copies.push(ComputeCopy::Peer { source, source_ordinal: s_ord, target, bytes });
                        }
                    }
                }
                self.entries[0].lane = Some(ComputeCopyLane::new_direct(t_ord)?);
                let lane = self.entries[0].lane.as_mut().unwrap();
                let submitted = unsafe { lane.enqueue(t_stream, &copies) };
                let drained = lane.checkpoint().await?;
                submitted?;
                drained
            }.await;
            let confirmed = !self.entries[0].producer_initializing
                && (s_ord == t_ord && s_stream == t_stream || self.entries[0].source_proof.is_some())
                && self.entries[0].lane.as_ref().is_none_or(ComputeCopyLane::physical_joined);
            if let Err(failure) = batch_result {
                failures.push(Failure::from(failure));
            }
            if !confirmed {
                self.grant.owner.state.lock_async().await.copy_poisoned = true;
                failures.push(Failure::from(DataFlowError::Quarantined("workspace copy physical fence unconfirmed".into())));
                return Failure::combine("workspace transfer failed", failures, false);
            }
            self.physical_confirmed = true;
            return Failure::combine("workspace transfer failed", failures, false);
        }
        for entry in &mut self.entries {
            entry.started=true;self.physical_confirmed=false;
            let result=entry.run().await;
            let confirmed=entry.confirmed();
            if let Err(failure)=result {failures.push(Failure::from(failure));}
            if !confirmed {
                self.grant.owner.state.lock_async().await.copy_poisoned=true;
                failures.push(Failure::from(DataFlowError::Quarantined("workspace copy physical fence unconfirmed".into())));
                return Failure::combine("workspace transfer failed",failures,false);
            }
        }
        self.physical_confirmed=true;
        Failure::combine("workspace transfer failed",failures,false)
    }
}
impl Entry {
    fn confirmed(&self)->bool {
        let same_stream_d2d = self.source_device.is_some() && self.source_device == self.target_device;
        !self.started || (!self.producer_initializing && (self.source_device.is_none()||same_stream_d2d||self.source_proof.is_some())
            && self.lane.as_ref().is_none_or(ComputeCopyLane::physical_joined))
    }
    async fn run(&mut self)->NativeResult<()> {
        let same_stream_d2d = self.source_device.is_some() && self.source_device == self.target_device;
        if let Some((ordinal,stream))=self.source_device {
            if !same_stream_d2d {
                self.producer_initializing=true;
                self.producer=Some(Box::pin(record_compute_stream(ordinal,stream)?));
                self.producer_initializing=false;
                self.source_proof=Some(self.producer.as_mut().unwrap().await?);
                self.producer.take();
            }
        }
        // Zip logical runs so arbitrary positive strides retain their previous
        // packing semantics; no dense temporary or full-size Host bounce.
        let runs=zip_windows(&self.source,self.source_window,&self.target,self.target_window)?;
        match (self.source_device,self.target_device) {
            (None,None)=>{for (source,target,bytes) in runs {unsafe {
                std::ptr::copy_nonoverlapping(source as *const u8,target as *mut u8,bytes);
            }}Ok(())},
            (Some((source_ordinal,_)),Some((target_ordinal,stream)))=>{
                self.lane=Some(ComputeCopyLane::new_direct(target_ordinal)?);
                let lane=self.lane.as_mut().unwrap();
                let copies=runs.into_iter().map(|(source,target,bytes)|if source_ordinal==target_ordinal {
                    ComputeCopy::Device{source,target,bytes}
                }else {ComputeCopy::Peer{source,source_ordinal,target,bytes}}).collect::<Vec<_>>();
                let submitted=unsafe {lane.enqueue(stream,&copies)};
                let drained=lane.checkpoint().await?;
                submitted?;drained
            },
            (source_device,target_device)=>{
                let (ordinal,stream)=source_device.or(target_device).unwrap();
                // Only genuine CPU/device transfers use bounded pinned staging.
                const CHUNK:usize=64*1024;
                self.lane=Some(ComputeCopyLane::new(ordinal,CHUNK)?);
                let lane=self.lane.as_mut().unwrap();
                for (source,target,bytes) in runs {
                    let mut offset=0;
                    while offset<bytes {
                        let count=(bytes-offset).min(CHUNK);
                        if source_device.is_none() {unsafe {
                            lane.write_staging(0,std::slice::from_raw_parts((source+offset as u64) as *const u8,count))?;
                        }}
                        let copy=if source_device.is_none() {ComputeCopy::Upload{target:target+offset as u64,offset:0,bytes:count}}
                            else {ComputeCopy::Download{source:source+offset as u64,offset:0,bytes:count}};
                        let submitted=unsafe {lane.enqueue(stream,&[copy])};
                        let drained=lane.checkpoint().await?;submitted?;drained?;
                        if target_device.is_none() {unsafe {
                            std::ptr::copy_nonoverlapping(lane.staging()?.as_ptr(),(target+offset as u64) as *mut u8,count);
                        }}
                        // checkpoint releases physical users; this transfer has
                        // no simultaneously active staging interval to preserve.
                        lane.reset_staging_after_checkpoint()?;
                        offset+=count;
                    }
                }
                Ok(())
            },
        }
    }
}
fn zip_windows(source:&TensorReadPlan,source_window:Option<(usize,usize)>,target:&TensorReadPlan,target_window:Option<(usize,usize)>)->NativeResult<Vec<(u64,u64,usize)>> {
    let source_bytes=source_window.map_or(source.bytes(),|w|w.1);
    let target_bytes=target_window.map_or(target.bytes(),|w|w.1);
    if source_bytes!=target_bytes {return Err(DataFlowError::Invalid("workspace transfer byte coverage".into()));}
    let mut sources=window_runs(source,source_window)?.into_iter();let mut targets=window_runs(target,target_window)?.into_iter();
    let mut source=sources.next();let mut target=targets.next();let mut result=Vec::new();
    while let (Some((s,_,sn)),Some((t,_,tn)))=(source,target) {
        let n=sn.min(tn);result.push((s,t,n));
        source=if n==sn {sources.next()} else {Some((s+n as u64,0,sn-n))};
        target=if n==tn {targets.next()} else {Some((t+n as u64,0,tn-n))};
    }
    if source.is_some()||target.is_some() {return Err(DataFlowError::Invalid("workspace transfer incomplete run coverage".into()));}
    Ok(result)
}

fn window_runs(plan:&TensorReadPlan,window:Option<(usize,usize)>)->NativeResult<Vec<(u64,usize,usize)>> {
    let (start,bytes)=window.unwrap_or((0,plan.bytes()));
    let end=start.checked_add(bytes).filter(|end|*end<=plan.bytes()).ok_or_else(||DataFlowError::Invalid("workspace logical byte window".into()))?;
    let mut result=Vec::new();
    for (address,offset,count) in plan.ranges() {
        let left=start.max(offset);let right=end.min(offset+count);
        if left<right {result.push((address+(left-offset) as u64,left-start,right-left));}
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_flow_data_flow_v2::weight_share::Dtype;

    // Metadata-only run planning. No fabricated pointer is dereferenced and
    // these tests do not claim any MM/CUDA physical completion coverage.
    fn plan(address:u64,shape:Vec<usize>,strides:Vec<usize>)->TensorReadPlan {
        let mut spec=TensorSpec::contiguous(Dtype::I16,shape);spec.strides=strides;
        unsafe {TensorReadPlan::new(address,spec)}.unwrap()
    }
    #[test]
    fn strided_copy_preserves_logical_order_without_dense_staging() {
        let source=plan(1000,vec![2,2],vec![3,1]);
        let target=plan(2000,vec![4],vec![]);
        assert_eq!(zip_windows(&source,None,&target,None).unwrap(),
            vec![(1000,2000,4),(1006,2004,4)]);
    }
    #[test]
    fn composite_boundary_can_split_an_element_and_run() {
        let source=plan(1000,vec![2,2],vec![3,1]);
        let target=unsafe {TensorReadPlan::new(2000,TensorSpec::contiguous(Dtype::U8,vec![4]))}.unwrap();
        assert_eq!(window_runs(&source,Some((3,4))).unwrap(),vec![(1003,0,1),(1006,1,3)]);
        assert_eq!(zip_windows(&source,Some((3,4)),&target,None).unwrap(),
            vec![(1003,2000,1),(1006,2001,3)]);
        let left=window_runs(&source,Some((0,3))).unwrap();
        let right=window_runs(&source,Some((3,5))).unwrap();
        assert_eq!(left.iter().map(|run|run.2).sum::<usize>()+right.iter().map(|run|run.2).sum::<usize>(),8);
    }
    #[test]
    fn invalid_window_or_coverage_rejects_before_submission() {
        let source=plan(1000,vec![4],vec![]);
        let target=plan(2000,vec![3],vec![]);
        assert!(zip_windows(&source,None,&target,None).is_err());
        assert!(window_runs(&source,Some((usize::MAX,2))).is_err());
        assert!(window_runs(&source,Some((7,2))).is_err());
        assert!(window_runs(&source,Some((8,0))).unwrap().is_empty());
    }
}
