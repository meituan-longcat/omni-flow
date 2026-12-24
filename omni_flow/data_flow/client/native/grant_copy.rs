//! Borrowed framework tensors copied under the original Host grant reservation.
//! Owned Futures retain work after observer cancellation. No Python IO worker.
use super::*;
use omni_flow_data_flow_v2::{
    memory::{ExternalTensorRead, ExternalTensorWrite, HostView, TensorReadPlan},
    weight_share::Dtype,
};

enum Transfer {
    Pending {
        address: u64,
        spec: TensorSpec,
        device: Option<(u32, u64)>,
        restore: bool,
    },
    Capture(ExternalTensorRead),
    Restore(ExternalTensorWrite),
}
pub(crate) struct TensorCopy {
    transfer: Transfer,
    owner: Option<Py<PyAny>>,
    native_header: Option<Arc<[i64]>>,
    started: bool,
    bytes: usize,
    cpu_range: Option<(u64, u64)>,
    tensor_range: (Option<u32>, u64, u64),
}
impl TensorCopy {
    pub(crate) fn capture(
        py: Python<'_>,
        owner: Py<PyAny>,
        stream: Option<u64>,
        restore: bool,
    ) -> PyResult<Self> {
        Self::capture_rows(py,owner,stream,restore,None)
    }
    pub(crate) fn capture_prefix(py:Python<'_>,owner:Py<PyAny>,stream:Option<u64>,rows:usize)->PyResult<Self> {
        Self::capture_rows(py,owner,stream,false,Some(rows))
    }
    fn capture_rows(py:Python<'_>,owner:Py<PyAny>,stream:Option<u64>,restore:bool,rows:Option<usize>)->PyResult<Self> {
        let tensor = owner.bind(py);
        if !tensor.is_instance(&py.import("torch")?.getattr("Tensor")?)? {
            return Err(PyValueError::new_err("native copy requires a torch tensor"));
        }
        if tensor.call_method0("is_neg")?.extract::<bool>()?
            || tensor.call_method0("is_conj")?.extract::<bool>()?
        {
            return Err(PyValueError::new_err(
                "native copy requires resolved view bits",
            ));
        }
        let dtype = match tensor.getattr("dtype")?.str()?.to_str()? {
            "torch.bool" => Dtype::Bool,
            "torch.uint8" => Dtype::U8,
            "torch.int8" => Dtype::I8,
            "torch.uint16" => Dtype::U16,
            "torch.int16" => Dtype::I16,
            "torch.uint32" => Dtype::U32,
            "torch.int32" => Dtype::I32,
            "torch.uint64" => Dtype::U64,
            "torch.int64" => Dtype::I64,
            "torch.float16" => Dtype::F16,
            "torch.bfloat16" => Dtype::Bf16,
            "torch.float32" => Dtype::F32,
            "torch.float64" => Dtype::F64,
            "torch.float8_e4m3fn" => Dtype::Float8E4m3fn,
            "torch.float8_e5m2" => Dtype::Float8E5m2,
            _ => return Err(PyValueError::new_err("unsupported native copy dtype")),
        };
        let mut spec = TensorSpec {
            dtype,
            shape: tensor.getattr("shape")?.extract()?,
            strides: tensor.call_method0("stride")?.extract()?,
            offset: 0,
        };
        if let Some(rows)=rows {
            let first=spec.shape.first_mut().ok_or_else(||PyValueError::new_err("tensor prefix requires a row axis"))?;
            if rows>*first {return Err(PyValueError::new_err("tensor prefix exceeds source rows"));}
            *first=rows;
        }
        let address = tensor.call_method0("data_ptr")?.extract::<u64>()?;
        let bytes = spec.byte_len().map_err(error)?;
        let span = spec.span_end().map_err(error)?;
        let device = tensor.getattr("device")?;
        let ordinal = match device.getattr("type")?.extract::<String>()?.as_str() {
            "cpu" if stream.is_none() => None,
            "cuda" | "npu" if stream.is_some() => Some(device.getattr("index")?.extract::<u32>()?),
            _ => {
                return Err(PyValueError::new_err(
                    "CPU copy needs no stream; accelerator copy requires its actual stream",
                ))
            }
        };
        if stream.is_some_and(|s| s > usize::MAX as u64) {
            return Err(PyValueError::new_err("CUDA stream exceeds pointer width"));
        }
        let cpu_range = if ordinal.is_none() {
            Some((
                address,
                address
                    .checked_add(span as u64)
                    .ok_or_else(|| PyValueError::new_err("tensor address overflow"))?,
            ))
        } else {
            None
        };
        // Descriptor validation does no CUDA allocation or IO. Even first-use
        // staging/context initialization runs in the native owned Future.
        unsafe { TensorReadPlan::new(address, spec.clone()) }.map_err(error)?;
        if restore {
            // Layout-only validation: no address dereference or CUDA work.
            // Reject overlapping GPU destinations before reserving a fence.
            unsafe { ExternalTensorWrite::new(address, spec.clone(), None) }.map_err(error)?;
        }
        let transfer = Transfer::Pending {
            address,
            spec,
            device: ordinal.map(|d| (d, stream.unwrap())),
            restore,
        };
        Ok(Self {
            transfer,
            owner: Some(owner),
            native_header: None,
            started: false,
            bytes,
            cpu_range,
            tensor_range: (
                ordinal,
                address,
                address
                    .checked_add(span as u64)
                    .ok_or_else(|| PyValueError::new_err("tensor address overflow"))?,
            ),
        })
    }
    /// Transfer only an unsubmitted numerical capture to the original grant's
    /// direct-copy ledger. No IO, view export or source lifetime ends here.
    pub(crate) fn into_pending_parts(mut self)->PyResult<(Py<PyAny>,u64,TensorSpec,Option<(u32,u64)>)> {
        if self.started {return Err(PyRuntimeError::new_err("copy capture already submitted"));}
        let Transfer::Pending {address,spec,device,..}=&self.transfer else {
            return Err(PyRuntimeError::new_err("copy capture is not pending"));
        };
        let values=(*address,spec.clone(),*device);
        Ok((self.owner.take().ok_or_else(||PyRuntimeError::new_err("tensor capture owner absent"))?,values.0,values.1,values.2))
    }
    // A completion header is framework metadata, so do not construct a Python
    // tensor to hold it. This ordinary source buffer is retained by the same
    // TensorCopy physical-fence contract; it grants no MM resource authority.
    fn checkpoint_header(end:usize,row:usize)->PyResult<Self> {
        let header:Arc<[i64]>=vec![i64::try_from(end).map_err(|_|PyValueError::new_err("checkpoint endpoint exceeds i64"))?,
            i64::try_from(row).map_err(|_|PyValueError::new_err("checkpoint row exceeds i64"))?].into();
        let address=header.as_ptr() as usize as u64;
        let spec=TensorSpec::contiguous(Dtype::I64,vec![2]);
        let bytes=spec.byte_len().map_err(error)?;
        let stop=address.checked_add(bytes as u64).ok_or_else(||PyValueError::new_err("checkpoint header address overflow"))?;
        unsafe {TensorReadPlan::new(address,spec.clone())}.map_err(error)?;
        Ok(Self {transfer:Transfer::Pending {address,spec,device:None,restore:false},
            owner:None,native_header:Some(header),started:false,bytes,cpu_range:Some((address,stop)),tensor_range:(None,address,stop)})
    }
    pub(crate) fn pending_spec(&self)->PyResult<&TensorSpec> {
        match &self.transfer {Transfer::Pending {spec,..}=>Ok(spec),_=>Err(PyRuntimeError::new_err("copy source planning already started"))}
    }
    pub(crate) fn reader(&mut self)->PyResult<&mut ExternalTensorRead> {self.reader_owned().map_err(error)}
    pub(crate) fn reader_owned(&mut self)->NativeResult<&mut ExternalTensorRead> {
        self.initialize_owned()?;
        match &mut self.transfer {
            Transfer::Capture(reader)=>Ok(reader),
            _=>Err(DataFlowError::Invalid("checkpoint source must be a tensor reader".into())),
        }
    }
    fn initialize(&mut self)->PyResult<()> {self.initialize_owned().map_err(error)}
    fn initialize_owned(&mut self)->NativeResult<()> {
        if let Transfer::Pending{address,spec,device,restore}=&self.transfer {
            self.started=true;
            let transfer=unsafe {
                if *restore {ExternalTensorWrite::new(*address,spec.clone(),*device).map(Transfer::Restore)}
                else {ExternalTensorRead::new(TensorReadPlan::new(*address,spec.clone())?,*device).map(Transfer::Capture)}
            }?;
            self.transfer=transfer;
        }
        Ok(())
    }
    pub(crate) fn physical_joined(&self)->bool {self.joined()}
    fn joined(&self) -> bool {
        match &self.transfer {
            Transfer::Pending { device, .. } => !self.started || device.is_none(),
            Transfer::Capture(v) => v.physical_joined(),
            Transfer::Restore(v) => v.physical_joined(),
        }
    }
    pub(crate) async fn drain(&mut self)->PyResult<()> {self.drain_owned().await.map_err(error)}
    pub(crate) async fn drain_owned(&mut self)->NativeResult<()> {
        if !self.started {return Ok(());}
        match &mut self.transfer {
            Transfer::Pending{device:None,..}=>Ok(()),
            Transfer::Pending{..}=>Err(DataFlowError::Quarantined("accelerator copy initialization has no physical fence".into())),
            Transfer::Capture(reader)=>reader.join_source().await,
            Transfer::Restore(writer)=>writer.join_destination().await,
        }
    }

}
impl Drop for TensorCopy {
    fn drop(&mut self) {
        if !self.joined() {
            if let Some(owner) = self.owner.take() {
                std::mem::forget(owner);
            }
            if let Some(header)=self.native_header.take() {std::mem::forget(header);}
        }
    }
}
impl NativeGrant {
    pub(super) async fn copy_tensor(&self,copy:TensorCopy,index:usize,offset:usize)->PyResult<()> {
        self.copy_tensor_owned(copy,index,offset).await.map_err(error)
    }
    async fn copy_tensor_owned(
        &self,
        copy: TensorCopy,
        index: usize,
        offset: usize,
    ) -> NativeResult<()> {
        let bytes=copy.bytes;
        self.copy_tensor_segments_owned(copy,vec![(index,offset,bytes)]).await
    }
    async fn copy_tensor_segments_owned(&self,copy:TensorCopy,segments:Vec<(usize,usize,usize)>)->NativeResult<()> {
        self.copy_tensor_segments_outcome(copy,segments).await.map_err(crate::sequence_cleanup::Failure::into_native)
    }
    async fn copy_tensor_segments_outcome(&self,mut copy:TensorCopy,segments:Vec<(usize,usize,usize)>)->Result<(),crate::sequence_cleanup::Failure> {
        use crate::sequence_cleanup::Failure;
        // Reserve before submission; hold the state lock only for local view
        // validation. Getters and the owner event loop never wait on DMA.
        let initialized = copy.initialize_owned();
        let selected = {
            let mut state = self.owner.state.lock_async().await;
            (|| {
                initialized?;
                state.check_copy_owned()?;
                if state.closed || state.recorded || self.owner.views.load(Ordering::Acquire) != 0 {
                    return Err(DataFlowError::Busy("native copy requires an open grant without exported views".into()));
                }
                if matches!(copy.transfer, Transfer::Capture(_)) && self.owner.read_only {
                    return Err(DataFlowError::Invalid("cannot capture into a read-only grant".into()));
                }
                let Backend::Host(grant) = state.backend.as_mut().unwrap() else {
                    return Err(DataFlowError::Invalid("tensor staging requires a Host grant".into()));
                };
                let views=unsafe {grant.views()?};
                let mut selected=Vec::new();let mut total=0usize;
                for (index,offset,bytes) in segments {
                    let view=views.get(index).ok_or_else(||DataFlowError::Invalid("native copy grant index outside allocation".into()))?;
                    let end=offset.checked_add(bytes).filter(|end|*end<=view.bytes)
                        .ok_or_else(||DataFlowError::Invalid("tensor copy exceeds pre-admitted capacity".into()))?;
                    let address=view.address.checked_add(offset).ok_or_else(||DataFlowError::Invalid("grant address overflow".into()))?;
                    if bytes!=0 && copy.cpu_range.is_some_and(|(a,b)|a<(view.address+end) as u64 && (address as u64)<b) {
                        return Err(DataFlowError::Invalid("tensor copy aliases its Host grant".into()));
                    }
                    total=total.checked_add(bytes).ok_or_else(||DataFlowError::Invalid("segment byte overflow".into()))?;
                    if bytes>0 {selected.push(HostView {address,bytes});}
                }
                if total!=copy.bytes {return Err(DataFlowError::Invalid("tensor segment coverage".into()));}
                Ok(selected)
            })()
        };
        let result = match selected {
            Err(error) => Err(error),
            Ok(views) => unsafe {
                match &mut copy.transfer {
                    Transfer::Pending { .. } => unreachable!("successful initialization"),
                    Transfer::Capture(reader) => reader.copy_to_host(&views).await,
                    Transfer::Restore(writer) => writer.copy_from_host_views(&views).await,
                }
            },
        };
        let drained = copy.drain_owned().await;
        if !copy.joined() {
            self.owner.state.lock_async().await.copy_poisoned = true;
            // CopyReservation retains the original mapping on unknown IO;
            // TensorCopy retains its framework source independently.
        }
        let mut failures=Vec::new();
        if let Err(error)=result {failures.push(Failure::from(error));}
        if let Err(error)=drained {failures.push(Failure::from(error));}
        if !copy.joined() {
            failures.push(Failure::from(DataFlowError::Quarantined("tensor copy physical fence unconfirmed".into())));
        }
        Failure::combine("native tensor copy/drain failed",failures,false)
    }
    async fn copy_tensor_batch_outcome(
        &self,
        mut items: Vec<(TensorCopy, Vec<(usize, usize, usize)>)>,
    ) -> Result<(), crate::sequence_cleanup::Failure> {
        use crate::sequence_cleanup::Failure;
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let (copy, segments) = items.pop().unwrap();
            return self.copy_tensor_segments_outcome(copy, segments).await;
        }
        let mut init_err = None;
        for (copy, _) in &mut items {
            if let Err(err) = copy.initialize_owned() {
                init_err.get_or_insert(err);
                break;
            }
        }
        let all_capture = items
            .iter()
            .all(|(copy, _)| matches!(copy.transfer, Transfer::Capture(_)));
        let all_restore = items
            .iter()
            .all(|(copy, _)| matches!(copy.transfer, Transfer::Restore(_)));
        let selected: NativeResult<Vec<Vec<HostView>>> = if let Some(err) = init_err {
            Err(err)
        } else {
            let mut state = self.owner.state.lock_async().await;
            (|| {
                state.check_copy_owned()?;
                if state.closed
                    || state.recorded
                    || self.owner.views.load(Ordering::Acquire) != 0
                {
                    return Err(DataFlowError::Busy(
                        "native copy requires an open grant without exported views".into(),
                    ));
                }
                if !all_restore && self.owner.read_only {
                    return Err(DataFlowError::Invalid(
                        "cannot capture into a read-only grant".into(),
                    ));
                }
                let Backend::Host(grant) = state.backend.as_mut().unwrap() else {
                    return Err(DataFlowError::Invalid(
                        "tensor staging requires a Host grant".into(),
                    ));
                };
                let views = unsafe { grant.views()? };
                let mut all_selected = Vec::with_capacity(items.len());
                for (copy, segments) in &items {
                    let mut chosen = Vec::with_capacity(segments.len());
                    let mut total = 0usize;
                    for &(index, offset, bytes) in segments {
                        let view = views.get(index).ok_or_else(|| {
                            DataFlowError::Invalid(
                                "native copy grant index outside allocation".into(),
                            )
                        })?;
                        let end = offset
                            .checked_add(bytes)
                            .filter(|end| *end <= view.bytes)
                            .ok_or_else(|| {
                                DataFlowError::Invalid(
                                    "tensor copy exceeds pre-admitted capacity".into(),
                                )
                            })?;
                        let address = view
                            .address
                            .checked_add(offset)
                            .ok_or_else(|| DataFlowError::Invalid("grant address overflow".into()))?;
                        if bytes != 0
                            && copy.cpu_range.is_some_and(|(a, b)| {
                                a < (view.address + end) as u64 && (address as u64) < b
                            })
                        {
                            return Err(DataFlowError::Invalid(
                                "tensor copy aliases its Host grant".into(),
                            ));
                        }
                        total = total
                            .checked_add(bytes)
                            .ok_or_else(|| DataFlowError::Invalid("segment byte overflow".into()))?;
                        if bytes > 0 {
                            chosen.push(HostView { address, bytes });
                        }
                    }
                    if total != copy.bytes {
                        return Err(DataFlowError::Invalid("tensor segment coverage".into()));
                    }
                    all_selected.push(chosen);
                }
                Ok(all_selected)
            })()
        };
        let result = match selected {
            Err(err) => Err(err),
            Ok(views_list) => unsafe {
                if all_capture {
                    let mut batch: Vec<(&mut ExternalTensorRead, &[HostView])> = items
                        .iter_mut()
                        .zip(views_list.iter())
                        .map(|((copy, _), views)| match &mut copy.transfer {
                            Transfer::Capture(reader) => (reader, views.as_slice()),
                            _ => unreachable!("validated all capture"),
                        })
                        .collect();
                    ExternalTensorRead::copy_to_host_batch(&mut batch, &[])
                        .await
                        .map(|_| ())
                } else if all_restore {
                    let mut batch: Vec<(&mut ExternalTensorWrite, &[HostView])> = items
                        .iter_mut()
                        .zip(views_list.iter())
                        .map(|((copy, _), views)| match &mut copy.transfer {
                            Transfer::Restore(writer) => (writer, views.as_slice()),
                            _ => unreachable!("validated all restore"),
                        })
                        .collect();
                    ExternalTensorWrite::copy_from_host_views_batch(&mut batch).await
                } else {
                    Err(DataFlowError::Invalid("mixed capture/restore batch".into()))
                }
            },
        };
        let mut failures = Vec::new();
        if let Err(err) = result {
            failures.push(Failure::from(err));
        }
        let mut all_joined = true;
        for (copy, _) in &mut items {
            if let Err(err) = copy.drain_owned().await {
                failures.push(Failure::from(err));
            }
            if !copy.joined() {
                all_joined = false;
            }
        }
        if !all_joined {
            self.owner.state.lock_async().await.copy_poisoned = true;
            failures.push(Failure::from(DataFlowError::Quarantined(
                "tensor copy physical fence unconfirmed".into(),
            )));
        }
        Failure::combine("native tensor copy/drain failed", failures, false)
    }
}

/// Submission-time reservation closes the accepted-copy/close scheduling race.
/// Its Drop runs after the owned Future has physically drained its IO.
pub(super) struct CopyReservation {
    owner: Arc<GrantOwner>,
}
impl Drop for CopyReservation {
    fn drop(&mut self) {
        let poisoned={
            let mut state=self.owner.state.lock();
            state.copy_reserved=false;
            state.copy_poisoned
        };
        if poisoned {std::mem::forget(self.owner.clone());}
        self.owner.copy_changed.notify_waiters();
    }
}
impl NativeGrant {
    pub(super) fn reserve_copy(&self) -> PyResult<CopyReservation> {
        self.reserve_copy_owned().map_err(error)
    }
    pub(super) fn reserve_transfer_owned(&self)->NativeResult<CopyReservation> {
        self.owner.check_pid_owned()?;
        let mut state=self.owner.state.lock();state.check_export_owned()?;
        if state.closed || state.recorded || self.owner.views.load(Ordering::Acquire)!=0 {
            return Err(DataFlowError::Busy("native copy requires an open grant without exported views".into()));
        }
        if state.backend.is_none() {return Err(DataFlowError::Invalid("native grant mapping is absent".into()));}
        state.copy_reserved=true;
        Ok(CopyReservation {owner:self.owner.clone()})
    }
    fn reserve_copy_owned(&self)->NativeResult<CopyReservation> {
        self.owner.check_pid_owned()?;
        let mut state=self.owner.state.lock();
        state.check_export_owned()?;
        if state.closed || state.recorded || self.owner.views.load(Ordering::Acquire)!=0 {
            return Err(DataFlowError::Busy("native copy requires an open grant without exported views".into()));
        }
        if !matches!(state.backend,Some(Backend::Host(_))) {
            return Err(DataFlowError::Invalid("tensor staging requires a Host grant".into()));
        }
        state.copy_reserved=true;
        Ok(CopyReservation {owner:self.owner.clone()})
    }

}

/// One pre-admitted Host grant holds all fields, as capture destination or
/// restore source. Its reservation survives all IO and observer cancellation.
pub(crate) struct PreparedTensorCopy {
    grant: NativeGrant,
    _reservation: CopyReservation,
    entries: Vec<(TensorCopy, usize, usize)>,
}
pub(crate) type TensorCopyBinding = (Py<PyAny>, usize, usize, Option<u64>);
impl PreparedTensorCopy {
    pub(crate) fn capture(
        py: Python<'_>,
        grant: NativeGrant,
        bindings: Vec<TensorCopyBinding>,
    ) -> PyResult<Self> {
        Self::prepare(py, grant, bindings, false)
    }
    pub(crate) fn restore(
        py: Python<'_>,
        grant: NativeGrant,
        bindings: Vec<TensorCopyBinding>,
    ) -> PyResult<Self> {
        Self::prepare(py, grant, bindings, true)
    }
    /// Typed copy planning reuses the actual tensor parser and all original
    /// reservation/alias/bounds checks. Expected dtype/shape come from the
    /// original RequestPlan, never a caller-created resource descriptor.
    pub(crate) fn capture_planned(
        py:Python<'_>,grant:NativeGrant,bindings:Vec<TensorCopyBinding>,expected:Vec<TensorSpec>,
        endpoint:Option<(usize,usize,usize,usize)>,
    )->PyResult<Self> {
        Self::prepare_checked(py,grant,bindings,false,Some(expected),endpoint)
    }
    fn prepare(
        py: Python<'_>, grant: NativeGrant, bindings: Vec<TensorCopyBinding>, restore: bool,
    )->PyResult<Self> {Self::prepare_checked(py,grant,bindings,restore,None,None)}
    fn prepare_checked(
        py: Python<'_>,
        grant: NativeGrant,
        bindings: Vec<TensorCopyBinding>,
        restore: bool,
        expected:Option<Vec<TensorSpec>>,
        endpoint:Option<(usize,usize,usize,usize)>,
    ) -> PyResult<Self> {
        grant.owner.check_pid()?;
        if (bindings.is_empty() && endpoint.is_none()) || bindings.len()+usize::from(endpoint.is_some()) > 4096
            || expected.as_ref().is_some_and(|specs|specs.len()!=bindings.len()) {
            return Err(PyValueError::new_err(
                "checkpoint copy needs 1..4096 fields",
            ));
        }
        let reservation = py.without_gil(|| grant.reserve_copy())?;
        let mut entries = Vec::with_capacity(bindings.len());
        for (position,(tensor,index,offset,stream)) in bindings.into_iter().enumerate() {
            let copy=TensorCopy::capture(py,tensor,stream,restore)?;
            if let Some(expected)=expected.as_ref().map(|specs|&specs[position]) {
                let actual=copy.pending_spec()?;
                if actual.dtype!=expected.dtype || actual.shape!=expected.shape {
                    return Err(PyValueError::new_err("checkpoint source schema differs from admission"));
                }
            }
            entries.push((copy,index,offset));
        }
        if let Some((index,offset,end,row))=endpoint {
            entries.push((TensorCopy::checkpoint_header(end,row)?,index,offset));
        }
        py.without_gil(|| {
            let mut state = grant.owner.state.lock();
            if !restore && grant.owner.read_only {
                return Err(PyValueError::new_err(
                    "checkpoint destination must be writable",
                ));
            }
            let Some(Backend::Host(host)) = state.backend.as_mut() else {
                unreachable!("reserved Host grant")
            };
            let views = unsafe { host.views() }.map_err(error)?;
            // Validate every field before any DMA. Conservative bounding spans
            // reject interleaved aliases too; each destination must be exclusive.
            let mut targets = Vec::new();
            let mut ranges = Vec::new();
            for (copy, index, offset) in &entries {
                if copy.bytes != 0 {
                    if restore {
                        targets.push(copy.tensor_range);
                    }
                    if copy.cpu_range.is_some_and(|(a, b)| {
                        views
                            .iter()
                            .any(|v| a < (v.address + v.bytes) as u64 && (v.address as u64) < b)
                    }) {
                        return Err(PyValueError::new_err("tensor copy aliases its Host grant"));
                    }
                }
                let view = views
                    .get(*index)
                    .ok_or_else(|| PyValueError::new_err("checkpoint field index outside grant"))?;
                let end = offset
                    .checked_add(copy.bytes)
                    .filter(|end| *end <= view.bytes)
                    .ok_or_else(|| {
                        PyValueError::new_err("checkpoint field exceeds pre-admitted capacity")
                    })?;
                if copy.bytes != 0 {
                    ranges.push((*index, *offset, end));
                }
            }
            ranges.sort_unstable();
            targets.sort_unstable();
            if targets
                .windows(2)
                .any(|p| p[0].0 == p[1].0 && p[0].2 > p[1].1)
            {
                return Err(PyValueError::new_err(
                    "checkpoint restore destination tensors overlap",
                ));
            }
            if !restore
                && ranges
                    .windows(2)
                    .any(|pair| pair[0].0 == pair[1].0 && pair[0].2 > pair[1].1)
            {
                return Err(PyValueError::new_err(
                    "checkpoint destination fields overlap",
                ));
            }
            Ok(())
        })?;
        Ok(Self {
            grant,
            _reservation: reservation,
            entries,
        })
    }
    pub(crate) async fn run(self)->(PyResult<()>,bool) {
        let (result,physical)=self.run_owned().await;(result.map_err(error),physical)
    }
    pub(crate) async fn run_owned(self)->(NativeResult<()>,bool) {
        let (result,physical)=self.run_outcome().await;
        (result.map_err(crate::sequence_cleanup::Failure::into_native),physical)
    }
    pub(crate) async fn run_outcome(self)->(Result<(),crate::sequence_cleanup::Failure>,bool) {
        use crate::sequence_cleanup::Failure;
        let Self {
            grant,
            _reservation,
            entries,
        } = self;
        let items = entries
            .into_iter()
            .map(|(copy, index, offset)| {
                let bytes = copy.bytes;
                (copy, vec![(index, offset, bytes)])
            })
            .collect();
        let failures = match grant.copy_tensor_batch_outcome(items).await {
            Ok(()) => Vec::new(),
            Err(error) => vec![error],
        };
        let joined = !grant.owner.state.lock_async().await.copy_poisoned;
        (Failure::combine("native checkpoint tensor copies failed",failures,false), joined)
    }

    /// Synchronous CPU-to-Host-SHM copy when all source tensors already live on
    /// CPU (e.g., after SGLang's overlap `copy_done.synchronize()`). Avoids
    /// spawning an async task and waking the runtime just to memcpy a few bytes.
    pub(crate) fn run_cpu_sync(self) -> NativeResult<()> {
        let Self {
            grant,
            _reservation,
            mut entries,
        } = self;
        let mut state = grant.owner.state.lock();
        state.check_copy_owned()?;
        if state.closed
            || state.recorded
            || grant.owner.views.load(Ordering::Acquire) != 0
        {
            return Err(DataFlowError::Busy(
                "native copy requires an open grant without exported views".into(),
            ));
        }
        if grant.owner.read_only {
            return Err(DataFlowError::Invalid(
                "cannot capture into a read-only grant".into(),
            ));
        }
        let Some(Backend::Host(host)) = state.backend.as_mut() else {
            return Err(DataFlowError::Invalid(
                "tensor staging requires a Host grant".into(),
            ));
        };
        let views = unsafe { host.views()? };
        for (copy, index, offset) in &mut entries {
            let Transfer::Pending { address, spec, device: None, restore: false } = &copy.transfer else {
                return Err(DataFlowError::Invalid(
                    "synchronous CPU capture requires pending CPU source tensors".into(),
                ));
            };
            let view = views.get(*index).ok_or_else(|| {
                DataFlowError::Invalid("native copy grant index outside allocation".into())
            })?;
            let end = offset
                .checked_add(copy.bytes)
                .filter(|end| *end <= view.bytes)
                .ok_or_else(|| {
                    DataFlowError::Invalid("tensor copy exceeds pre-admitted capacity".into())
                })?;
            let dst_base = view
                .address
                .checked_add(*offset)
                .ok_or_else(|| DataFlowError::Invalid("grant address overflow".into()))?;
            if copy.bytes != 0
                && copy
                    .cpu_range
                    .is_some_and(|(a, b)| a < (view.address + end) as u64 && (dst_base as u64) < b)
            {
                return Err(DataFlowError::Invalid(
                    "tensor copy aliases its Host grant".into(),
                ));
            }
            let plan = unsafe { TensorReadPlan::new(*address, spec.clone())? };
            for (src_addr, rel_dst, len) in plan.ranges() {
                if len != 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_addr as *const u8,
                            (dst_base + rel_dst) as *mut u8,
                            len,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

/// Segmented restore shares the same grant reservation and TensorCopy physical
/// drain as contiguous copies. It adds only a checked address projection.
pub(crate) type TensorSegmentBinding=(Py<PyAny>,Vec<(usize,usize,usize)>,Option<u64>);
pub(crate) struct PreparedSegmentCopy {
    grant:NativeGrant,_reservation:CopyReservation,
    entries:Vec<(TensorCopy,Vec<(usize,usize,usize)>)>,
}
impl PreparedSegmentCopy {
    pub(crate) fn restore(py:Python<'_>,grant:NativeGrant,bindings:Vec<TensorSegmentBinding>)->PyResult<Self> {
        grant.owner.check_pid()?;
        if bindings.is_empty() || bindings.len()>4096 {return Err(PyValueError::new_err("segmented restore field count"));}
        let reservation=py.without_gil(||grant.reserve_copy())?;
        let entries=bindings.into_iter().map(|(tensor,segments,stream)|
            Ok((TensorCopy::capture(py,tensor,stream,true)?,segments))).collect::<PyResult<Vec<_>>>()?;
        Self::validate_entries(py,grant,reservation,entries)
    }
    pub(crate) fn restore_planned(py:Python<'_>,grant:NativeGrant,
        bindings:Vec<(Py<PyAny>,usize,usize,Vec<(usize,usize,usize)>,Dtype,Option<u64>)>)->PyResult<Self> {
        grant.owner.check_pid()?;
        if bindings.is_empty() || bindings.len()>4096 {return Err(PyValueError::new_err("segmented restore field count"));}
        let reservation=py.without_gil(||grant.reserve_copy())?;
        let mut entries=Vec::with_capacity(bindings.len());
        for (tensor,logical_offset,field_bytes,source_segments,dtype,stream) in bindings {
            let copy=TensorCopy::capture(py,tensor,stream,true)?;
            if copy.pending_spec()?.dtype!=dtype {return Err(PyValueError::new_err("checkpoint payload geometry differs from backend state"));}
            let segments=project_restore_window(&source_segments,field_bytes,logical_offset,copy.bytes)?;
            entries.push((copy,segments));
        }
        Self::validate_entries(py,grant,reservation,entries)
    }
    fn validate_entries(py:Python<'_>,grant:NativeGrant,reservation:CopyReservation,
        entries:Vec<(TensorCopy,Vec<(usize,usize,usize)>)>)->PyResult<Self> {
        py.without_gil(|| {
            let mut state=grant.owner.state.lock();
            let Some(Backend::Host(host))=state.backend.as_mut() else {unreachable!("reserved Host grant")};
            let views=unsafe {host.views()}.map_err(error)?;let mut targets=Vec::new();
            for (copy,segments) in &entries {
                let width=match &copy.transfer {Transfer::Pending {spec,..}=>spec.element_bytes(),_=>unreachable!("unstarted copy")};
                if segments.is_empty() || segments.len()>256 {return Err(PyValueError::new_err("segmented restore segment count"));}
                let mut total=0usize;
                for (index,offset,bytes) in segments {
                    let view=views.get(*index).ok_or_else(||PyValueError::new_err("restore segment outside grant"))?;
                    if *bytes==0 || *bytes%width!=0 || offset.checked_add(*bytes).is_none_or(|end|end>view.bytes) {
                        return Err(PyValueError::new_err("restore segment exceeds block"));
                    }
                    total=total.checked_add(*bytes).ok_or_else(||PyValueError::new_err("restore segment overflow"))?;
                }
                if total!=copy.bytes {return Err(PyValueError::new_err("restore segment payload coverage"));}
                if copy.cpu_range.is_some_and(|(a,b)|views.iter().any(|v|a<(v.address+v.bytes) as u64 && (v.address as u64)<b)) {
                    return Err(PyValueError::new_err("restore tensor aliases Host grant"));
                }
                if copy.bytes>0 {targets.push(copy.tensor_range);}
            }
            targets.sort_unstable();
            if targets.windows(2).any(|p|p[0].0==p[1].0 && p[0].2>p[1].1) {
                return Err(PyValueError::new_err("segmented restore destinations overlap"));
            }
            Ok(())
        })?;
        Ok(Self {grant,_reservation:reservation,entries})
    }
    pub(crate) async fn run(self)->PyResult<()> {self.run_owned().await.map_err(error)}
    pub(crate) async fn run_owned(self)->NativeResult<()> {
        let (result,physical)=self.run_with_fence().await;
        if physical {result}else{Err(DataFlowError::Quarantined(format!("restore copy fence unconfirmed: {:?}",result.err())))}
    }
    pub(crate) async fn run_with_fence(self)->(NativeResult<()>,bool) {
        let (result,physical)=self.run_outcome().await;
        (result.map_err(crate::sequence_cleanup::Failure::into_native),physical)
    }
    pub(crate) async fn run_outcome(self)->(Result<(),crate::sequence_cleanup::Failure>,bool) {
        use crate::sequence_cleanup::Failure;
        let Self{grant,_reservation,entries}=self;
        let failures = match grant.copy_tensor_batch_outcome(entries).await {
            Ok(()) => Vec::new(),
            Err(error) => vec![error],
        };
        let physical=!grant.owner.state.lock_async().await.copy_poisoned;
        (Failure::combine("native checkpoint restore copies failed",failures,false),physical)
    }

    /// Coalesce multi-grant segmented restores into a single batched
    /// Host->Device DMA wave instead of issuing one CUDA fence per grant.
    pub(crate) async fn run_batch_outcome(
        copies: Vec<Self>,
    ) -> (Result<(), crate::sequence_cleanup::Failure>, bool) {
        use crate::sequence_cleanup::Failure;
        if copies.is_empty() {
            return (Ok(()), true);
        }
        if copies.len() == 1 {
            return copies.into_iter().next().unwrap().run_outcome().await;
        }
        let mut grants = Vec::with_capacity(copies.len());
        let mut reservations = Vec::with_capacity(copies.len());
        let mut items: Vec<(usize, TensorCopy, Vec<(usize, usize, usize)>)> = Vec::new();
        for (grant_idx, copy) in copies.into_iter().enumerate() {
            grants.push(copy.grant);
            reservations.push(copy._reservation);
            for (tensor_copy, segments) in copy.entries {
                items.push((grant_idx, tensor_copy, segments));
            }
        }
        let mut init_err = None;
        for (_, copy, _) in &mut items {
            if let Err(err) = copy.initialize_owned() {
                init_err.get_or_insert(err);
                break;
            }
        }
        let all_restore = items
            .iter()
            .all(|(_, copy, _)| matches!(copy.transfer, Transfer::Restore(_)));
        let selected: NativeResult<Vec<Vec<HostView>>> = if let Some(err) = init_err {
            Err(err)
        } else if !all_restore {
            Err(DataFlowError::Invalid(
                "batched segmented restore requires restore transfers".into(),
            ))
        } else {
            let mut grant_views: Vec<Vec<HostView>> = Vec::with_capacity(grants.len());
            let mut view_err = None;
            for grant in &grants {
                let mut state = grant.owner.state.lock_async().await;
                let res = (|| {
                    state.check_copy_owned()?;
                    if state.closed
                        || state.recorded
                        || grant.owner.views.load(Ordering::Acquire) != 0
                    {
                        return Err(DataFlowError::Busy(
                            "native copy requires an open grant without exported views".into(),
                        ));
                    }
                    let Backend::Host(host) = state.backend.as_mut().unwrap() else {
                        return Err(DataFlowError::Invalid(
                            "tensor staging requires a Host grant".into(),
                        ));
                    };
                    Ok(unsafe { host.views()? }.to_vec())
                })();
                match res {
                    Ok(v) => grant_views.push(v),
                    Err(err) => {
                        view_err = Some(err);
                        break;
                    }
                }
            }
            if let Some(err) = view_err {
                Err(err)
            } else {
                let mut all_selected = Vec::with_capacity(items.len());
                let mut seg_err = None;
                for (grant_idx, copy, segments) in &items {
                    let views = &grant_views[*grant_idx];
                    let mut chosen = Vec::with_capacity(segments.len());
                    let mut total = 0usize;
                    for &(index, offset, bytes) in segments {
                        let Some(view) = views.get(index) else {
                            seg_err = Some(DataFlowError::Invalid(
                                "native copy grant index outside allocation".into(),
                            ));
                            break;
                        };
                        let Some(end) = offset.checked_add(bytes).filter(|e| *e <= view.bytes) else {
                            seg_err = Some(DataFlowError::Invalid(
                                "tensor copy exceeds pre-admitted capacity".into(),
                            ));
                            break;
                        };
                        let Some(address) = view.address.checked_add(offset) else {
                            seg_err = Some(DataFlowError::Invalid("grant address overflow".into()));
                            break;
                        };
                        if bytes != 0
                            && copy.cpu_range.is_some_and(|(a, b)| {
                                a < (view.address + end) as u64 && (address as u64) < b
                            })
                        {
                            seg_err = Some(DataFlowError::Invalid(
                                "tensor copy aliases its Host grant".into(),
                            ));
                            break;
                        }
                        let Some(next_total) = total.checked_add(bytes) else {
                            seg_err = Some(DataFlowError::Invalid("segment byte overflow".into()));
                            break;
                        };
                        total = next_total;
                        if bytes > 0 {
                            chosen.push(HostView { address, bytes });
                        }
                    }
                    if seg_err.is_some() {
                        break;
                    }
                    if total != copy.bytes {
                        seg_err = Some(DataFlowError::Invalid("tensor segment coverage".into()));
                        break;
                    }
                    all_selected.push(chosen);
                }
                match seg_err {
                    Some(err) => Err(err),
                    None => Ok(all_selected),
                }
            }
        };
        let result = match selected {
            Err(err) => Err(err),
            Ok(views_list) => unsafe {
                let mut batch: Vec<(&mut ExternalTensorWrite, &[HostView])> = items
                    .iter_mut()
                    .zip(views_list.iter())
                    .map(|((_, copy, _), views)| match &mut copy.transfer {
                        Transfer::Restore(writer) => (writer, views.as_slice()),
                        _ => unreachable!("validated all restore"),
                    })
                    .collect();
                ExternalTensorWrite::copy_from_host_views_batch(&mut batch).await
            },
        };
        let mut failures = Vec::new();
        if let Err(err) = result {
            failures.push(Failure::from(err));
        }
        let mut poisoned_grants = vec![false; grants.len()];
        for (grant_idx, copy, _) in &mut items {
            if let Err(err) = copy.drain_owned().await {
                failures.push(Failure::from(err));
            }
            if !copy.joined() {
                poisoned_grants[*grant_idx] = true;
            }
        }
        let mut confirmed = true;
        for (grant, poisoned) in grants.iter().zip(poisoned_grants) {
            let mut state = grant.owner.state.lock_async().await;
            if poisoned {
                state.copy_poisoned = true;
            }
            if state.copy_poisoned {
                confirmed = false;
            }
        }
        if !confirmed {
            failures.push(Failure::from(DataFlowError::Quarantined(
                "tensor copy physical fence unconfirmed".into(),
            )));
        }
        drop(reservations);
        (
            Failure::combine("native checkpoint restore copies failed", failures, false),
            confirmed,
        )
    }

}

/// Logical checkpoint byte window onto its already acquired physical blocks.
/// This replaces the Python source_segments calculation; it grants no IO.
fn project_restore_window(segments:&[(usize,usize,usize)],field_bytes:usize,
    offset:usize,bytes:usize)->PyResult<Vec<(usize,usize,usize)>> {
    let stop=offset.checked_add(bytes).filter(|stop|*stop<=field_bytes)
        .ok_or_else(||PyValueError::new_err("checkpoint source window exceeds payload"))?;
    if bytes==0 {return Err(PyValueError::new_err("checkpoint source window exceeds payload"));}
    let mut position=0usize;let mut selected=0usize;let mut result=Vec::new();
    for &(index,physical,count) in segments {
        if count==0 {return Err(PyValueError::new_err("invalid checkpoint source segment"));}
        let segment_stop=position.checked_add(count).ok_or_else(||PyValueError::new_err("checkpoint segment overflow"))?;
        let left=position.max(offset);let right=segment_stop.min(stop);
        if left<right {
            let physical=physical.checked_add(left-position).ok_or_else(||PyValueError::new_err("checkpoint segment overflow"))?;
            result.push((index,physical,right-left));
            selected=selected.checked_add(right-left).ok_or_else(||PyValueError::new_err("checkpoint segment overflow"))?;
        }
        position=segment_stop;
    }
    if position!=field_bytes || selected!=bytes {return Err(PyValueError::new_err("checkpoint segments do not cover payload"));}
    Ok(result)
}
