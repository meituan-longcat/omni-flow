//! Fixed numerical sample projection over the same invocation/borrow. Tensor
//! conversion stays at this boundary; copy selection and completion use the
//! existing native sample helpers and original request receipts.
use super::*;
use super::driver::NativeNumericalInvocation;
use pyo3::types::PyDict;
use std::collections::BTreeSet;

/// Startup-bound numerical implementations only. There is no request map,
/// dispatcher, callback Future, resource capability or completion state here.
pub(crate) struct DeferredOverlapSampleRow {
    state: Arc<PreparedRequestState>,
    rank: u32,
    absolute_start: usize,
    count: usize,
    source_offset: usize,
    metadata: Map<String, Value>,
}

/// Primary sample capture deferred from `sampler.run` (batch N launch) to
/// `consume_request_result` (batch N-1 post-`copy_done.synchronize()`).
/// Holds `pending_overlap_samples` refcounts on every row state so terminal
/// projection retirement waits until D2H CPU copy completes (or drops).
pub(crate) struct DeferredOverlapSample {
    rows: Vec<DeferredOverlapSampleRow>,
    primary_registered: BTreeSet<String>,
    tensor_names: Vec<String>,
    completed: bool,
}

impl DeferredOverlapSample {
    fn release_counts(&mut self) {
        if self.completed {
            return;
        }
        self.completed = true;
        for row in &self.rows {
            row.state.resources.lock().forward.decrement_pending_overlap_sample();
            row.state.notify_resources_changed_owned();
        }
    }
}

impl Drop for DeferredOverlapSample {
    fn drop(&mut self) {
        self.release_counts();
    }
}

#[pyclass(name="NativeNumericalSampler",unsendable)]
pub(crate) struct NativeNumericalSampler {
    standard:Py<PyAny>,custom:Option<Py<PyAny>>,model:Py<PyAny>,outputs:Option<Py<PyAny>>,feedback:Option<Py<PyAny>>,
    enable_overlap:bool,
    torch_tensor:Py<PyAny>,
    accel_modules:std::cell::RefCell<std::collections::HashMap<omni_flow_data_flow_v2::memory::DeviceKind,Py<PyAny>>>,
}

fn torch_sample_accel<'py>(
    torch: &Bound<'py, PyAny>,
    device_kind: omni_flow_data_flow_v2::memory::DeviceKind,
) -> PyResult<(&'static str, Bound<'py, PyAny>)> {
    let kind = device_kind.as_str();
    Ok((kind, torch.getattr(kind)?))
}

fn is_accel_device_type(device: &Bound<'_, PyAny>) -> PyResult<bool> {
    let kind = device.getattr("type")?;
    if let Ok(text) = kind.downcast::<pyo3::types::PyString>() {
        let slice = text.to_str()?;
        return Ok(omni_native_runtime::accelerator::AcceleratorKind::is_known(slice));
    }
    let owned = kind.extract::<String>()?;
    Ok(omni_native_runtime::accelerator::AcceleratorKind::is_known(&owned))
}

impl NativeNumericalSampler {
    fn accel_module<'py>(
        &self,
        py: Python<'py>,
        device_kind: omni_flow_data_flow_v2::memory::DeviceKind,
    ) -> PyResult<(&'static str, Bound<'py, PyAny>)> {
        let kind = device_kind.as_str();
        if let Some(cached) = self.accel_modules.borrow().get(&device_kind) {
            return Ok((kind, cached.bind(py).clone()));
        }
        let torch = py.import("torch")?;
        let (_, module) = torch_sample_accel(&torch, device_kind)?;
        self.accel_modules
            .borrow_mut()
            .insert(device_kind, module.clone().unbind());
        Ok((kind, module))
    }

    fn current_sample_stream(
        &self,
        py: Python<'_>,
        context: ComputeContext,
    ) -> PyResult<(Option<u64>, Option<Py<PyAny>>)> {
        if context.host {
            return Ok((None, None));
        }
        let (kind, accel) = self.accel_module(py, context.device_kind)?;
        let owner = accel.call_method1("current_stream", (context.ordinal,))?;
        let primary = if kind == "npu" { "npu_stream" } else { "cuda_stream" };
        let handle: u64 = owner
            .getattr(primary)
            .or_else(|_| owner.getattr("cuda_stream"))
            .or_else(|_| owner.getattr("npu_stream"))?
            .extract()?;
        Ok((Some(handle), Some(owner.unbind())))
    }
}

fn check_sample_device(batch:&NativeForwardBatch,value:&Bound<'_,PyAny>)->PyResult<()> {
    let device=value.getattr("device")?;
    if is_accel_device_type(&device)? {
        let ordinal=device.getattr("index")?.extract::<u32>()?;
        if batch.rows.iter().any(|row|row.context.host || row.context.ordinal!=ordinal) {
            for row in &batch.rows {NativeForwardBatch::mark_copy_unconfirmed(&row.state,"sampler produced work on an undeclared CUDA device");}
            return Err(omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err("sample Tensor has no original-device completion proof"));
        }
    }
    Ok(())
}

#[pymethods]
impl NativeNumericalSampler {
    #[new]
    #[pyo3(signature=(standard,model,custom=None,outputs=None,feedback=None,enable_overlap=false))]
    fn new(py:Python<'_>,standard:Py<PyAny>,model:Py<PyAny>,custom:Option<Py<PyAny>>,outputs:Option<Py<PyAny>>,feedback:Option<Py<PyAny>>,enable_overlap:bool)->PyResult<Self> {
        if !standard.bind(py).is_callable() || custom.as_ref().is_some_and(|value|!value.bind(py).is_callable())
            || outputs.as_ref().is_some_and(|value|!value.bind(py).is_callable())
            || feedback.as_ref().is_some_and(|value|!value.bind(py).is_callable()) {
            return Err(PyValueError::new_err("sampler startup binding requires numerical callables"));
        }
        let torch_tensor = py.import("torch")?.getattr("Tensor")?.unbind();
        Ok(Self{
            standard,
            custom,
            model,
            outputs,
            feedback,
            enable_overlap,
            torch_tensor,
            accel_modules:std::cell::RefCell::new(std::collections::HashMap::new()),
        })
    }

    fn run(&self,py:Python<'_>,mut invocation:PyRefMut<'_,NativeNumericalInvocation>,
        logits:&Bound<'_,PyAny>,batch:&Bound<'_,PyAny>)->PyResult<(Py<PyAny>,Py<PyAny>)> {
        let context=invocation.execution()?.scope().with_batch(|batch|batch.rows.first()
            .map(|row|row.context).ok_or_else(authority_changed))?;
        let (stream,owner)=self.current_sample_stream(py,context)?;
        let observed_after=std::cell::Cell::new(None);
        let local=invocation.execution()?.run_sample(stream,|| {
            let (tokens,outputs)=if let Some(custom)=&self.custom {
                let result=custom.bind(py).call1((batch,self.standard.bind(py),logits))?;
                (result.get_item(0)?.unbind(),result.get_item(1)?.unbind())
            }else {
                let tokens=self.standard.bind(py).call1((logits,batch))?;
                let outputs=match &self.outputs {
                    Some(outputs)=>outputs.bind(py).call1((self.model.bind(py),&tokens))?.unbind(),None=>py.None(),
                };
                (tokens.unbind(),outputs)
            };
            Ok((tokens,outputs))
        },|| {
            let after=self.current_sample_stream(py,context).map(|(stream,_)|stream)?;
            observed_after.set(Some(after));
            Ok(after)
        });
        // Restore the caller's numerical CUDA context before Tensor.to/copy
        // capture. Changed-stream work was returned by the same native frame.
        let restored=(|| {
            if observed_after.get()!=Some(stream) {
                if let Some(owner)=&owner {
                    self.accel_module(py, context.device_kind)?.1.call_method1("set_stream",(owner.bind(py),))?;
                }
            }
            Ok(())
        })();
        let local=match (local,restored) {
            (Ok(values),Ok(()))=>Ok(values),
            (Err(primary),Err(cleanup))=>crate::sequence_cleanup::grouped("sampler and CUDA context restoration failed",vec![primary,cleanup]).map(|()|unreachable!()),
            (Err(primary),Ok(()))=>Err(primary),(Ok(_),Err(cleanup))=>Err(cleanup),
        };
        match local {
            Ok((tokens,outputs))=>{
                // Record the actual allocator last-use before the native
                // projection can return. This is Tensor bookkeeping only.
                let preparation=(|| {
                    let tensor=self.torch_tensor.bind(py);
                    if let Some(owner)=&owner {
                        if let Ok(values)=batch.getattr("request_cache_input")?.downcast_into::<PyDict>() {
                            for (_,value) in values.iter() {if value.is_instance(&tensor)? && is_accel_device_type(&value.getattr("device")?)? {
                                value.call_method1("record_stream",(owner.bind(py),))?;
                            }}
                        }
                    }
                    let empty=PyDict::new(py);
                    let fields=if outputs.bind(py).is_none() {&empty}else{outputs.bind(py).downcast::<PyDict>()?};
                    let delayed_sample = batch
                        .getattr("_omni_delayed_sample")
                        .ok()
                        .and_then(|value| value.is_truthy().ok())
                        .unwrap_or(false);
                    let deferrable_overlap = batch
                        .getattr("_omni_overlap_sample_deferrable")
                        .ok()
                        .and_then(|value| value.is_truthy().ok())
                        .unwrap_or(false);
                    let can_defer = self.enable_overlap
                        && !invocation.bundle_active
                        && !delayed_sample
                        && deferrable_overlap;
                    if can_defer {
                        let deferred = invocation.execution()?.defer_overlap_sample_output(
                            py,
                            tokens.bind(py),
                            fields,
                            stream,
                            tensor,
                        )?;
                        Ok(deferred)
                    } else {
                        invocation.execution()?.capture_sample_output(py,tokens.bind(py),fields,stream,false,tensor)?;
                        Ok(None)
                    }
                })();
                let (pub_res, mut deferred) = match preparation {
                    Ok(deferred) => (Ok(()), deferred),
                    Err(err) => (Err(err), None),
                };
                if let Err(err) = invocation.finish_sample_publication(py, stream, pub_res) {
                    drop(deferred);
                    return Err(err);
                }
                if let Some(deferred) = deferred.take() {
                    invocation.deferred_sample = Some(deferred);
                }
                Ok((tokens,outputs))
            },
            Err(error)=>{
                let error=invocation.execution()?.scope().record_failure(error);
                invocation.finish_sample_publication(py,stream,Err(error))?;
                unreachable!("failed sample cannot produce a successful publication")
            },
        }
    }

    pub(super) fn run_accepted(&self,py:Python<'_>,mut invocation:PyRefMut<'_,NativeNumericalInvocation>,
        tokens:&Bound<'_,PyAny>,width:usize)->PyResult<Py<PyAny>> {
        let context=invocation.execution()?.scope().with_batch(|batch|batch.rows.first()
            .map(|row|row.context).ok_or_else(authority_changed))?;
        let (stream,owner)=self.current_sample_stream(py,context)?;
        let observed_after=std::cell::Cell::new(None);
        let tensor_type=self.torch_tensor.bind(py);
        let local=invocation.execution()?.run_sample(stream,|| {
            if self.feedback.is_none() {
                invocation.execution()?.scope().with_batch(|batch| {
                    if batch.rows.iter().any(|row|row.state.plan.outputs.iter().filter(|group|group.name=="primary")
                        .flat_map(|group|&group.names).any(|name|!matches!(name.as_str(),"sequence_input_ids"|"sequence_hash_ids"))) {
                        return Err(PyValueError::new_err("accepted custom outputs require an explicit feedback compute contract"));
                    }
                    Ok(())
                })?;
            }
            let (packed,positions,last)=invocation.accepted_sample_inputs(py,tokens,width)?;
            let fields=if let Some(feedback)=&self.feedback {
                feedback.bind(py).call1((packed.bind(py).call_method0("clone")?,positions.bind(py).call_method0("clone")?))?.downcast_into::<PyDict>()?
            }else {PyDict::new(py)};
            if let Some(outputs)=&self.outputs {
                let defaults=outputs.bind(py).call1((self.model.bind(py),packed.bind(py)))?;
                if !defaults.is_none() {for (name,value) in defaults.downcast::<PyDict>()?.iter() {
                    if !fields.contains(&name)? {fields.set_item(name,value)?;}
                }}
            }
            let rows=invocation.execution()?.scope().completion_states()?.len();
            let feedback=if last.bind(py).call_method0("numel")?.extract::<usize>()?==rows {
                let result=PyDict::new(py);
                for (name,value) in fields.iter() {
                    if value.is_instance(tensor_type)? {result.set_item(name,value.call_method1("index_select",(0,last.bind(py)))?)?;}
                }
                result.into_any().unbind()
            }else {py.None()};
            Ok((packed,fields.unbind(),feedback))
        },|| {
            let after=self.current_sample_stream(py,context).map(|(stream,_)|stream)?;
            observed_after.set(Some(after));
            Ok(after)
        });
        let restored=(|| {
            if observed_after.get()!=Some(stream) {
                if let Some(owner)=&owner {
                    self.accel_module(py, context.device_kind)?.1.call_method1("set_stream",(owner.bind(py),))?;
                }
            }
            Ok(())
        })();
        let local=match (local,restored) {
            (Ok(values),Ok(()))=>Ok(values),
            (Err(primary),Err(cleanup))=>crate::sequence_cleanup::grouped("accepted sample and CUDA context restoration failed",vec![primary,cleanup]).map(|()|unreachable!()),
            (Err(primary),Ok(()))=>Err(primary),(Ok(_),Err(cleanup))=>Err(cleanup),
        };
        match local {
            Ok((packed,fields,feedback))=>{
                let capture=invocation.execution()?.capture_sample_output(py,packed.bind(py),fields.bind(py),stream,true,tensor_type);
                invocation.finish_sample_publication(py,stream,capture)?;
                Ok(feedback)
            },
            Err(error)=>{
                invocation.finish_sample_publication(py,stream,Err(error))?;
                unreachable!("failed accepted sample cannot publish")
            },
        }
    }
}

fn accepted_count(row:&RequestRow)->PyResult<usize> {
    if row.failed {return Ok(0);}
    if row.accepted_path.len()!=row.count {return Err(PyValueError::new_err("verified sample has no original accepted path"));}
    let Some(primary)=row.state.plan.outputs.iter().find(|group|group.name=="primary") else {return Ok(row.count);};
    accepted_output_count(row.begin,row.state.plan.prefill_len,primary.max_rows,row.count)
}
fn accepted_output_count(begin:usize,prefill:usize,max_rows:usize,count:usize)->PyResult<usize> {
    let generated=checked_end(begin,1)?.checked_sub(prefill).ok_or_else(authority_changed)?;
    Ok(count.min(max_rows.saturating_sub(generated)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepted_output_budget_clips_only_notification_rows() {
        // A prior first sample already occupies row zero at prefill. The
        // verifier's accepted computation stays intact; only its admitted
        // output extent is clipped before capture/notification.
        assert_eq!(accepted_output_count(128,128,8,4).unwrap(),4);
        assert_eq!(accepted_output_count(134,128,8,4).unwrap(),1);
        assert_eq!(accepted_output_count(135,128,8,4).unwrap(),0);
    }
    #[test]
    fn invalid_accepted_origin_and_overflow_are_preflight_rejections() {
        assert!(accepted_output_count(1,128,8,4).is_err());
        assert!(accepted_output_count(usize::MAX,128,8,4).is_err());
    }
}

impl NativeNumericalExecution {
    pub(crate) fn capture_sample_output(&self,py:Python<'_>,tokens:&Bound<'_,PyAny>,
        outputs:&Bound<'_,PyDict>,stream:Option<u64>,verified:bool,tensor_type:&Bound<'_,PyAny>)->PyResult<()> {
        let result=self.scope().with_batch(|batch| {
            if batch.phase!=Phase::Accepted || batch.verify_proposal {
                return Err(PyRuntimeError::new_err("sample requires accepted native computation"));
            }
            if !tokens.is_instance(tensor_type)? || tokens.getattr("shape")?.extract::<Vec<usize>>()?.len()!=1 {
                return Err(PyValueError::new_err("sample token IDs must be a flat Tensor"));
            }
            check_sample_device(batch,tokens)?;
            let expected=if verified {
                batch.rows.iter().try_fold(0usize,|total,row|total.checked_add(accepted_count(row)?).ok_or_else(authority_changed))?
            }else {batch.rows.len()};
            if tokens.len()?!=expected {return Err(PyValueError::new_err("sample rows differ from the original native cohort"));}
            let registered=batch.rows.iter().flat_map(|row|row.state.plan.outputs.iter()
                .flat_map(|group|group.names.iter().cloned()))
                .collect::<BTreeSet<_>>();
            let primary_registered=batch.rows.iter().flat_map(|row|row.state.plan.outputs.iter().filter(|group|group.name=="primary")
                .flat_map(|group|group.names.iter().cloned())).collect::<BTreeSet<_>>();
            let mut tensors=Vec::new();let mut columns=Vec::new();
            for (key,value) in outputs.iter() {
                let name=key.extract::<String>()?;
                if value.is_instance(tensor_type)? {
                    check_sample_device(batch,&value)?;
                    tensors.push((name,value.unbind()));
                }
                else {
                    if registered.contains(&name) {return Err(PyValueError::new_err("registered sample Tensor cannot be replaced by metadata"));}
                    let Value::Array(values)=crate::value::capture(&value)? else {
                        return Err(PyValueError::new_err("sample metadata must have one JSON value per numerical row"));
                    };
                    if values.len()!=expected {return Err(PyValueError::new_err("sample metadata columns differ from numerical rows"));}
                    columns.push((name,values));
                }
            }
            let mut rows=Vec::new();let mut snapshots=Vec::new();let mut offset=0usize;
            for (index,row) in batch.rows.iter().enumerate() {
                if row.failed {snapshots.push(Map::new());continue;}
                if verified && row.accepted_path.len()!=row.count {
                    return Err(PyValueError::new_err("verified sample has no original accepted path"));
                }
                // Chunked prefill may compute/sample a temporary logit row;
                // it does not own a generated output row before the original
                // prompt boundary. Its KV publication still completes below.
                let count=if verified {accepted_count(row)?}else {
                    usize::from(checked_end(row.begin,row.count)? >= row.state.plan.prefill_len)
                };
                let source_offset=if verified {offset}else {index};
                let absolute_start=if verified {checked_end(row.begin,1)?}else {checked_end(row.begin,row.count)?};
                let mut sources=tensors.iter().map(|(name,tensor)|(name.clone(),tensor.clone_ref(py))).collect::<Vec<_>>();
                if primary_registered.contains("sequence_input_ids") && !sources.iter().any(|(name,_)|name=="sequence_input_ids") {
                    sources.push(("sequence_input_ids".into(),tokens.clone().unbind()));
                }
                if count!=0 && row.state.plan.outputs.iter().any(|group|group.name=="primary") {
                    rows.push(NumericalSampleRow {request:index,absolute_start,count,source_offset,sources});
                }
                let snapshot=if count==0 {Map::new()}else {
                    let last=source_offset.checked_add(count).and_then(|end|end.checked_sub(1)).ok_or_else(authority_changed)?;
                    columns.iter().map(|(name,values)|(name.clone(),values[last].clone())).collect::<Map<_,_>>()
                };
                snapshots.push(snapshot);offset=offset.checked_add(count).ok_or_else(authority_changed)?;
            }
            // All metadata/shape and original accepted-path checks precede the
            // first capture. The original receipt retains the exact borrow if
            // an accepted copy cannot prove physical completion.
            batch.capture_sample_rows(py,stream,rows)?;
            for (row,snapshot) in batch.rows.iter().zip(snapshots) {
                row.state.resources.lock().forward.sample_metadata.extend(snapshot);
            }
            Ok(())
        });
        result
    }

    /// Validate sample outputs synchronously during `sampler.run` (non-blocking)
    /// and record a `DeferredOverlapSample` descriptor so that actual Host SHM
    /// copy runs on CPU after SGLang's `copy_done.synchronize()`.
    pub(crate) fn defer_overlap_sample_output(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        outputs: &Bound<'_, PyDict>,
        stream: Option<u64>,
        tensor_type: &Bound<'_, PyAny>,
    ) -> PyResult<Option<DeferredOverlapSample>> {
        self.scope().with_batch(|batch| {
            if batch.phase != Phase::Accepted || batch.verify_proposal {
                return Err(PyRuntimeError::new_err(
                    "sample requires accepted native computation",
                ));
            }
            if !tokens.is_instance(tensor_type)?
                || tokens.getattr("shape")?.extract::<Vec<usize>>()?.len() != 1
            {
                return Err(PyValueError::new_err(
                    "sample token IDs must be a flat Tensor",
                ));
            }
            check_sample_device(batch, tokens)?;
            let expected = batch.rows.len();
            if tokens.len()? != expected {
                return Err(PyValueError::new_err(
                    "sample rows differ from the original native cohort",
                ));
            }
            let registered = batch
                .rows
                .iter()
                .flat_map(|row| {
                    row.state
                        .plan
                        .outputs
                        .iter()
                        .flat_map(|group| group.names.iter().cloned())
                })
                .collect::<BTreeSet<_>>();
            let primary_registered = batch
                .rows
                .iter()
                .flat_map(|row| {
                    row.state
                        .plan
                        .outputs
                        .iter()
                        .filter(|group| group.name == "primary")
                        .flat_map(|group| group.names.iter().cloned())
                })
                .collect::<BTreeSet<_>>();
            let locally_written_primary = batch
                .rows
                .iter()
                .flat_map(|row| {
                    let rank = row.context.rank;
                    row.state
                        .plan
                        .outputs
                        .iter()
                        .filter(|group| group.name == "primary")
                        .flat_map(move |group| {
                            group
                                .field_writers
                                .iter()
                                .filter(move |(_, &writer)| writer == rank)
                                .map(|(name, _)| name.clone())
                        })
                })
                .collect::<BTreeSet<_>>();
            let mut tensor_names = Vec::new();
            let mut tensors = Vec::new();
            let mut columns = Vec::new();
            for (key, value) in outputs.iter() {
                let name = key.extract::<String>()?;
                if value.is_instance(tensor_type)? {
                    check_sample_device(batch, &value)?;
                    if locally_written_primary.contains(&name) {
                        tensor_names.push(name.clone());
                    }
                    tensors.push((name, value.unbind()));
                } else {
                    if registered.contains(&name) {
                        return Err(PyValueError::new_err(
                            "registered sample Tensor cannot be replaced by metadata",
                        ));
                    }
                    let Value::Array(values) = crate::value::capture(&value)? else {
                        return Err(PyValueError::new_err(
                            "sample metadata must have one JSON value per numerical row",
                        ));
                    };
                    if values.len() != expected {
                        return Err(PyValueError::new_err(
                            "sample metadata columns differ from numerical rows",
                        ));
                    }
                    columns.push((name, values));
                }
            }
            let mut validation_sources = tensors
                .iter()
                .map(|(name, tensor)| (name.clone(), tensor.clone_ref(py)))
                .collect::<Vec<_>>();
            if primary_registered.contains("sequence_input_ids")
                && !validation_sources.iter().any(|(name, _)| name == "sequence_input_ids")
            {
                validation_sources.push(("sequence_input_ids".into(), tokens.clone().unbind()));
            }
            let mut deferred_rows = Vec::new();
            let mut immediate_metadata = Vec::new();
            for (index, row) in batch.rows.iter_mut().enumerate() {
                if row.failed {
                    continue;
                }
                let count = usize::from(checked_end(row.begin, row.count)? >= row.state.plan.prefill_len);
                let absolute_start = checked_end(row.begin, row.count)?;
                let has_primary = count != 0
                    && row
                        .state
                        .plan
                        .outputs
                        .iter()
                        .any(|group| group.name == "primary");
                let metadata = if count == 0 {
                    Map::new()
                } else {
                    columns
                        .iter()
                        .map(|(name, values)| (name.clone(), values[index].clone()))
                        .collect::<Map<_, _>>()
                };
                if has_primary {
                    let pending_overlap_samples = row
                        .state
                        .resources
                        .lock()
                        .forward
                        .pending_overlap_sample_count();
                    row._borrowed
                        .as_mut()
                        .ok_or_else(authority_changed)?
                        .projection()
                        .validate_deferred_sample_owned(
                            py,
                            row.context.rank,
                            absolute_start,
                            count,
                            index,
                            &validation_sources,
                            stream,
                            pending_overlap_samples,
                        )?;
                    deferred_rows.push(DeferredOverlapSampleRow {
                        state: row.state.clone(),
                        rank: row.context.rank,
                        absolute_start,
                        count,
                        source_offset: index,
                        metadata,
                    });
                } else if !metadata.is_empty() {
                    immediate_metadata.push((row.state.clone(), metadata));
                }
            }
            for (state, metadata) in immediate_metadata {
                state.resources.lock().forward.sample_metadata.extend(metadata);
            }
            if deferred_rows.is_empty() {
                return Ok(None);
            }
            for row in &deferred_rows {
                row.state
                    .resources
                    .lock()
                    .forward
                    .increment_pending_overlap_sample();
            }
            Ok(Some(DeferredOverlapSample {
                rows: deferred_rows,
                primary_registered,
                tensor_names,
                completed: false,
            }))
        })
    }
}

impl NativeNumericalInvocation {
    pub(super) fn finish_sample_publication(&mut self,py:Python<'_>,stream:Option<u64>,local:PyResult<()>)->PyResult<()> {
        // Target sampling is not auxiliary last-use. Only the original native
        // outer continuation may complete this execution after every stage.
        if self.bundle_active {return local.map_err(|error|self.execution().expect("active bundle").scope().record_failure(error));}
        let states=self.execution()?.scope().completion_states()?;
        let mut primary=local.err().map(|error|self.execution().expect("active numerical completion").scope().record_failure(error));
        let mut errors=Vec::new();
        if primary.is_none() {
            let layout=self.layout().map(|value|value.borrow(py));
            let local=self.execution()?.scope().with_batch(|batch| {
                if !self.checkpoints_captured {if let Some(layout)=layout.as_deref() {batch.capture_layout(py,layout,self.state_slots())?;}}
                batch.submit_local(stream)
            });
            match local {Ok(local)=>errors=local,Err(error)=>primary=Some(self.execution()?.scope().record_failure(error))}
        }
        if let Some(error)=&primary {errors.push(error.to_string());}
        // The whole original ordered cohort participates even when this peer
        // failed locally. No Python collective or local-success substitute is
        // permitted here. The shared scheduler preserves the original owner,
        // ProcessGroup, sequence and fail-closed transport outcome.
        let agreed=self.scheduler().borrow(py).publication_agreement_owned(py,&states,errors);
        let result=match agreed {
            Ok(agreed)=>match primary {
                Some(primary)=>Err(primary),
                None=>self.execution()?.scope().with_batch(|batch|batch.finish_publication_owned(agreed).map(|_|()))
                    .map_err(|error|self.execution().expect("active numerical finish").scope().record_failure(error)),
            },
            Err(error)=>{
                let error=self.execution()?.scope().record_failure(error);
                match primary {Some(primary)=>crate::sequence_cleanup::grouped("numerical sample and publication agreement failed",vec![primary,error]),None=>Err(error)}
            },
        };
        // Accepted copy/unknown receipts remain on their original states;
        // RequestRow::Drop transfers an unconfirmed exact borrow to its receipt.
        // Python may still retain this numerical shell without retaining the
        // execution/locator or authorizing another resource operation.
        self.finish_execution();
        result
    }
}

#[pymethods]
impl NativeNumericalInvocation {
    #[staticmethod]
    fn bind_result(py:Python<'_>, batch:&Bound<'_,PyAny>, result:&Bound<'_,PyAny>)->PyResult<()> {
        Self::bind_result_owned(py,batch,result)
    }
    #[staticmethod]
    fn validate_result(py:Python<'_>, batch:&Bound<'_,PyAny>, result:&Bound<'_,PyAny>)->PyResult<()> {
        Self::validate_result_owned(py,batch,result)
    }
    fn bind_result_iteration(&self,iteration:u64)->PyResult<()> {
        self.bind_result_iteration_owned(iteration)
    }
    fn consume_input_outcome(&self,py:Python<'_>,requests:Vec<Py<PyAny>>,iteration:u64)
        ->PyResult<super::driver::consumption::Consumption> {
        self.consume_input_outcome_owned(py,requests,iteration)
    }
    fn deferred_sample_tensor_names(&self) -> Vec<String> {
        match &self.deferred_sample {
            Some(deferred) => deferred.tensor_names.clone(),
            None => Vec::new(),
        }
    }
    #[pyo3(signature=(tokens=None,outputs=None))]
    fn commit_deferred_sample(
        &mut self,
        py: Python<'_>,
        tokens: Option<&Bound<'_, PyAny>>,
        outputs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let Some(mut deferred) = self.deferred_sample.take() else {
            return Ok(());
        };
        let result = (|| -> PyResult<()> {
            let tokens = tokens
                .filter(|value| !value.is_none())
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "deferred sample tokens must be provided as a torch.Tensor",
                    )
                })?;
            let tensor_type = py.import("torch")?.getattr("Tensor")?;
            if !tokens.is_instance(&tensor_type)? {
                return Err(PyValueError::new_err(
                    "deferred sample tokens must be a torch.Tensor",
                ));
            }
            // Ensure tokens and output tensors are on CPU (already moved by
            // SGLang's async copy_to_cpu() and fenced by copy_done.synchronize()).
            let tokens_cpu = if tokens.getattr("device")?.getattr("type")?.extract::<String>()? == "cpu" {
                tokens.clone()
            } else {
                tokens.call_method0("cpu")?
            };
            let empty = PyDict::new(py);
            let output_dict = match outputs {
                Some(v) if !v.is_none() => v.downcast::<PyDict>()?,
                _ => &empty,
            };
            let mut cpu_tensors: Vec<(String, Py<PyAny>)> = Vec::with_capacity(deferred.tensor_names.len() + 1);
            for name in &deferred.tensor_names {
                if let Some(val) = output_dict.get_item(name)? {
                    if val.is_instance(&tensor_type)? {
                        let t_cpu = if val.getattr("device")?.getattr("type")?.extract::<String>()? == "cpu" {
                            val
                        } else {
                            val.call_method0("cpu")?
                        };
                        cpu_tensors.push((name.clone(), t_cpu.unbind()));
                    }
                }
            }
            if deferred.primary_registered.contains("sequence_input_ids")
                && !cpu_tensors.iter().any(|(name, _)| name == "sequence_input_ids")
            {
                cpu_tensors.push(("sequence_input_ids".into(), tokens_cpu.clone().unbind()));
            }
            for row in &deferred.rows {
                if row.count == 0
                    || row.state.is_retired()
                    || row.state.compute_admission_closed()
                    || row.state.generation_unsuccessful_owned().unwrap_or(false)
                {
                    continue;
                }
                let mut borrowed = match row.state.borrow_for_deferred_sample_owned() {
                    Ok(b) => b,
                    Err(error) => {
                        if row.state.is_retired()
                            || row.state.compute_admission_closed()
                            || row.state.generation_unsuccessful_owned().unwrap_or(false)
                        {
                            continue;
                        }
                        return Err(crate::client::error(error));
                    }
                };
                let sources = cpu_tensors
                    .iter()
                    .map(|(n, t)| (n.clone(), t.clone_ref(py)))
                    .collect::<Vec<_>>();
                let mut _retained_sources: Vec<Py<PyAny>> = Vec::new();
                let write = borrowed.projection().capture_sample_owned(
                    py,
                    row.rank,
                    row.absolute_start,
                    row.count,
                    row.source_offset,
                    sources,
                    None,
                    &mut |source| _retained_sources.push(source),
                )?;
                let completion = write.run_cpu_sync().map_err(crate::client::error)?;
                borrowed
                    .projection()
                    .complete_sample_owned(completion)
                    .map_err(crate::client::error)?;
                let sample = borrowed
                    .projection()
                    .sample_notification_owned()
                    .map_err(crate::client::error)?;
                {
                    let mut resources = row.state.resources.lock();
                    if let Some(sample) = sample {
                        resources
                            .forward
                            .output_metadata
                            .entry("native_output_rows")
                            .or_insert_with(|| json!([]))
                            .as_array_mut()
                            .ok_or_else(authority_changed)?
                            .push(sample);
                    }
                    if !row.metadata.is_empty() {
                        resources
                            .forward
                            .sample_metadata
                            .extend(row.metadata.clone());
                    }
                }
                borrowed.projection().commit_sample_notification_owned();
                drop(_retained_sources);
                drop(borrowed);
            }
            Ok(())
        })();
        if let Err(ref error) = result {
            let diagnostic = format!("deferred overlap sample commit failed: {error}");
            for row in &deferred.rows {
                let _ = row.state.record_numerical_failure(&diagnostic);
                row.state.close_compute_admission();
            }
        }
        deferred.release_counts();
        result
    }
    fn commit_verified(&mut self,py:Python<'_>,batch:&Bound<'_,PyAny>,counts:&Bound<'_,PyAny>,
        paths:&Bound<'_,PyAny>,width:usize,scratch_rows:Vec<usize>)->PyResult<()> {
        let bases=batch.getattr("seq_lens")?.call_method0("detach")?.call_method0("cpu")?.call_method0("tolist")?.extract()?;
        let counts:Vec<usize>=counts.call_method0("detach")?.call_method0("cpu")?.call_method0("tolist")?.extract()?;
        let raw_paths:Vec<Vec<i64>>=paths.call_method0("detach")?.call_method0("cpu")?.call_method0("tolist")?.extract()?;
        let paths=raw_paths.into_iter().enumerate().map(|(index,row)| {
            let take=counts.get(index).copied().unwrap_or(row.len()).min(row.len());
            row.into_iter().take(take).map(|step|usize::try_from(step).map_err(|_|PyValueError::new_err("accepted verify cursor/path contains negative index"))).collect::<PyResult<Vec<_>>>()
        }).collect::<PyResult<Vec<_>>>()?;
        self.commit_verified_owned(py,bases,counts,paths,width,scratch_rows)
    }
    fn fill_inputs(&self,py:Python<'_>,buffers:&Bound<'_,PyDict>,names:Vec<String>,
        model_ids:Vec<Py<PyAny>>)->PyResult<Vec<(usize,usize,usize,usize)>> {
        let execution=self.execution()?;
        execution.scope().with_batch(|batch|batch.fill_native_inputs(py,buffers,&names,&model_ids))
            .map_err(|error|execution.scope().record_failure(error))
    }
    #[pyo3(signature=(stream=None))]
    fn finish_without_sample(&mut self,py:Python<'_>,stream:Option<u64>)->PyResult<()> {
        self.finish_sample_publication(py,stream,Ok(()))
    }
}

impl NativeNumericalInvocation {
    /// Only the fixed native sampler packs accepted verifier output rows,
    /// inside the original admitted budget and original accepted path.
    fn accepted_sample_inputs(&self,py:Python<'_>,tokens:&Bound<'_,PyAny>,width:usize)->PyResult<(Py<PyAny>,Py<PyAny>,Py<PyAny>)> {
        self.execution()?.scope().with_batch(|batch| {
            if batch.phase!=Phase::Accepted || batch.verify_proposal || width==0 {
                return Err(PyRuntimeError::new_err("verifier sample requires accepted native computation"));
            }
            let expected=batch.rows.len().checked_mul(width).ok_or_else(authority_changed)?;
            if tokens.getattr("numel")?.call0()?.extract::<usize>()?!=expected {
                return Err(PyValueError::new_err("verifier token storage differs from original batch width"));
            }
            let mut selected=Vec::new();let mut positions=Vec::new();let mut last=Vec::new();
            for (index,row) in batch.rows.iter().enumerate() {
                let count=accepted_count(row)?;
                if row.failed {continue;}
                if row.count>width {return Err(authority_changed());}
                let first=index.checked_mul(width).ok_or_else(authority_changed)?;
                for offset in 0..count {
                    selected.push(first.checked_add(offset).ok_or_else(authority_changed)?);
                    positions.push(checked_end(checked_end(row.begin,1)?,offset)?);
                }
                if count!=0 {last.push(selected.len()-1);}
            }
            let torch=py.import("torch")?;let kwargs=pyo3::types::PyDict::new(py);
            kwargs.set_item("device",tokens.getattr("device")?)?;kwargs.set_item("dtype",torch.getattr("int64")?)?;
            let indices=torch.call_method("tensor",(selected,),Some(&kwargs))?;
            let packed=tokens.call_method1("reshape",(-1,))?.call_method1("index_select",(0,indices))?;
            let positions=torch.call_method("tensor",(positions,),Some(&kwargs))?;
            let last=torch.call_method("tensor",(last,),Some(&kwargs))?;
            Ok((packed.unbind(),positions.unbind(),last.unbind()))
        })
    }
}
