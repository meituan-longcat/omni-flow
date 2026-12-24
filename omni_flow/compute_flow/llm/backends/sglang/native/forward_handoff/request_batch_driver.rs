//! Numerical invocation retained by the actual SGLang batch/result until its
//! last sample/accepted-state consumer. This is a projection of the original
//! execution, not a request index, MM owner or publication completion receipt.
#[path="request_batch_input_contract.rs"]
mod input_contract;
use input_contract::{StateTranslation,merge_input_updates};
use super::*;
use crate::compute_control::scheduler_binding::NativeGenerationScheduler;
#[path="request_batch_coordinates.rs"]
mod coordinates;
#[path="request_batch_publish.rs"]
mod publish;
#[path="request_batch_consumption.rs"]
pub(super) mod consumption;

/// No Python constructor or resource methods. The startup-bound native driver
/// constructs this only after preparing the original request batch. SGLang may
/// carry the handle alongside logits/delayed sampling as numerical lifetime
/// state; only native adapters can consume its original execution.
#[pyclass(name="NativeNumericalInvocation",unsendable)]
pub(crate) struct NativeNumericalInvocation {
    execution: Option<NativeNumericalExecution>,
    scheduler: Py<NativeGenerationScheduler>,
    pub(super) layout: Option<Py<NativeNumericalLayout>>,
    state_slots: Vec<NumericalStateSlots>,
    pub(super) bundle_active: bool,
    /// Only this numerical continuation's checkpoint stage, never resource state.
    pub(super) input_checkpoint_attempted:std::cell::Cell<bool>,
    pub(super) checkpoints_captured: bool,
    pub(super) layout_restored: bool,
    pub(super) verifier_layout:Option<Py<super::verify::NativeVerifierLayout>>,
    pub(super) scratch_rows:Vec<usize>,
    pub(super) target_layout:Option<Py<NativeNumericalLayout>>,
    pub(super) pending_outputs:Vec<super::outputs::PendingNumericalOutput>,
    pub(super) pending_token_output:Option<super::token_outputs::PendingTokenOutput>,
    pub(super) deferred_sample: Option<super::sample::DeferredOverlapSample>,
    consumption: Option<Arc<consumption::Snapshot>>,
}
impl NativeNumericalInvocation {
    pub(crate) fn new(py:Python<'_>,scheduler:Py<NativeGenerationScheduler>,batch: NativeForwardBatch, layout: Option<Py<NativeNumericalLayout>>,
        state_slots: Vec<NumericalStateSlots>) -> PyResult<Self> {
        if state_slots.len()!=batch.rows.len() {return Err(authority_changed());}
        let physical_failure_types=scheduler.borrow(py).physical_failure_types.clone();
        Ok(Self {execution:Some(NativeNumericalExecution::enter(batch,physical_failure_types)?),scheduler,layout,state_slots,bundle_active:false,input_checkpoint_attempted:std::cell::Cell::new(false),checkpoints_captured:false,layout_restored:false,verifier_layout:None,scratch_rows:Vec::new(),target_layout:None,pending_outputs:Vec::new(),pending_token_output:None,deferred_sample:None,consumption:None})
    }
    pub(crate) fn scheduler(&self)->&Py<NativeGenerationScheduler> {&self.scheduler}
    pub(crate) fn execution(&self)->PyResult<&NativeNumericalExecution> {
        self.execution.as_ref().ok_or_else(||PyRuntimeError::new_err("numerical invocation already completed"))
    }
    pub(crate) fn finish_execution(&mut self) {
        // SG may retain the completed numerical shell. Release its compute
        // projections before final scope Drop notifies the original owner.
        // Accepted/Unknown work retains its exact sources on CopyReceipt;
        // neither this projection cleanup nor Arc Drop is a physical fence.
        self.pending_outputs.clear();self.pending_token_output.take();
        self.layout.take();self.target_layout.take();self.verifier_layout.take();
        self.scratch_rows.clear();self.state_slots.clear();
        self.execution.take();
    }
    pub(crate) fn layout(&self)->Option<&Py<NativeNumericalLayout>> {self.layout.as_ref()}
    pub(crate) fn state_slots(&self)->&[NumericalStateSlots] {&self.state_slots}
}

/// Read the actual engine CPU scheduling snapshot once. No device-to-host
/// fallback is allowed here: a missing snapshot is a broken engine binding,
/// not permission to introduce an implicit GPU synchronization in preparation.
fn engine_ranges(py:Python<'_>,batch:&Bound<'_,PyAny>,requests:&[Py<NativePreparedRequest>],auxiliary:bool)
    ->PyResult<(Vec<(usize,usize)>,bool)>
{
    let mode=batch.getattr("forward_mode")?;
    let verify=mode.call_method0("is_target_verify")?.extract::<bool>()?;
    if verify {
        let count=batch.getattr("spec_info")?.getattr("draft_token_num")?.extract::<usize>()?;
        if count==0 {return Err(PyValueError::new_err("verify requires actual draft tokens"));}
        let ranges=requests.iter().map(|request| {
            let begin=request.borrow(py).state.accepted_end();
            checked_end(begin,count)?;Ok((begin,count))
        }).collect::<PyResult<Vec<_>>>()?;
        return Ok((ranges,true));
    }
    if auxiliary && mode.call_method0("is_decode")?.extract::<bool>()? {
        // The original SG draft loop advances actual positions while keeping
        // its sequence-length CPU mirror unchanged. Only its numerical step
        // coordinate crosses here; native ownership bounds remain independent.
        let step=batch.getattr("_omni_auxiliary_step")?.extract::<usize>()?;
        let count=batch.getattr("spec_info")?.getattr("num_tokens_per_req")?.extract::<usize>()?;
        if count==0 {return Err(PyValueError::new_err("draft numerical width must be positive"));}
        return requests.iter().map(|request| {
            let begin=checked_end(request.borrow(py).state.accepted_end(),step)?;
            checked_end(begin,count).map(|_|(begin,count))
        }).collect::<PyResult<Vec<_>>>().map(|ranges|(ranges,false));
    }
    let keywords=pyo3::types::PyDict::new(py);
    keywords.set_item("include_draft_extend_v2",true)?;
    let extend=mode.call_method("is_extend",(),Some(&keywords))?.extract::<bool>()?;
    let (begins,counts)=if extend {
        (batch.getattr("extend_prefix_lens_cpu")?.extract::<Vec<usize>>()?,
         batch.getattr("extend_seq_lens_cpu")?.extract::<Vec<usize>>()?)
    } else {
        let lengths=batch.getattr("seq_lens_cpu")?;
        if lengths.is_none() {return Err(PyValueError::new_err("numerical driver requires the scheduled CPU sequence snapshot"));}
        coordinates::decode_ranges(lengths.call_method0("tolist")?.extract()?)?
    };
    if begins.len()!=requests.len() {return Err(PyValueError::new_err("scheduled coordinates differ from the actual request cohort"));}
    let encoder=batch.getattr("encoder_lens_cpu")?.extract::<Option<Vec<usize>>>()?;
    let cached=if encoder.is_some() && extend {
        Some(batch.getattr("encoder_cached")?.extract::<Vec<bool>>()?)
    }else{None};
    Ok((coordinates::scheduled_ranges(begins,counts,encoder,cached,extend)?,false))
}

impl NativeNumericalInvocation {
    /// One native continuation owns preparation and binding before any model
    /// callback. Callers supply numerical engine coordinates, never grants or
    /// a second request registry. All original owner checks run without GIL.
    pub(crate) fn prepare_engine_batch(py:Python<'_>,scheduler:Py<NativeGenerationScheduler>,ranges:Vec<(usize,usize)>,verify:bool,
        requests:Vec<Py<NativePreparedRequest>>,engine_slots:Vec<Vec<u32>>,
        rank:u32,device:String,page_size:usize,kv_enabled:bool,
        stream:Option<u64>,stream_owner:Option<Py<PyAny>>,
        layout:Option<Py<NativeNumericalLayout>>,state_slots:Vec<NumericalStateSlots>)
        ->PyResult<Self>
    {
        let handles=requests.iter().map(|request|request.borrow(py).state.clone()).collect::<Vec<_>>();
        let progress=handles.first().ok_or_else(||PyValueError::new_err("numerical invocation requires actual requests"))?.progress()?;
        let _host=progress.checked_compute_host()?;
        let mut prepared=py.without_gil(||prepare(handles,ranges,engine_slots,rank,device,page_size,verify,kv_enabled,progress))?;
        let owners=prepared.rows.iter().map(|row|row.activations.iter()
            .map(|_|stream_owner.as_ref().map(|value|value.clone_ref(py))).collect()).collect();
        if let Err(error)=py.without_gil(||prepared.bind(stream,owners)) {
            for row in &prepared.rows {row.state.close_compute_admission();}
            return Err(error);
        }
        Self::new(py,scheduler,prepared,layout,state_slots)
    }
}

/// Startup-bound numerical implementation. Python callables here are only the
/// explicitly registered model forward and numerical clear/COW operations.
/// Request admission, resource preparation and physical return remain Rust.
#[pyclass(name="NativeNumericalDriver",unsendable)]
pub(crate) struct NativeNumericalDriver {
    pub(super) scheduler:Py<NativeGenerationScheduler>,
    kernel:Py<PyAny>,pub(super) initialize:Py<PyAny>,pub(super) layout:Option<Py<NativeNumericalLayout>>,
    rank:u32,pub(super) device:String,page_size:usize,kv_enabled:bool,
    stream_module:Option<Py<PyAny>>,
    stream_attr:String,
    pub(super) state_group:Option<String>,translate_state:Option<Py<PyAny>>,
    input_names:Vec<String>,resource_input_names:Vec<String>,allocate_inputs:Option<Py<PyAny>>,
    fill_prefill:Option<Py<PyAny>>,fill_decode:Option<Py<PyAny>>,
    fill_decode_batch:Option<Py<PyAny>>,
    prepare_speculative_inputs:Option<Py<PyAny>>,
    pad_ids:Vec<i64>,
    pad_ids_cache:std::cell::RefCell<std::collections::HashMap<String,Py<PyAny>>>,
    sample_embedding:bool,
    pub(super) auxiliary:bool,
    pub(super) auxiliaries:Vec<Py<NativeNumericalDriver>>,
    output_bindings:Vec<super::outputs::NumericalOutputBinding>,
    token_output_layout:Option<Py<super::token_outputs::NativeTokenOutputLayout>>,
    publish_binding:Option<publish::NumericalPublishBinding>,
    state_translation:Option<StateTranslation>,
    overlap_feedback_names:HashSet<String>,
    staged_forward_hook:Option<Py<PyAny>>,
}
#[pymethods]
impl NativeNumericalDriver {
    #[new]
    #[pyo3(signature=(scheduler,kernel,initialize,layout,rank,device,page_size,kv_enabled,state_group=None,translate_state=None,input_names=Vec::new(),allocate_inputs=None,fill_prefill=None,fill_decode=None,pad_ids=Vec::new(),sample_embedding=false,auxiliary=false,output_bindings=Vec::new(),token_output_layout=None,resource_input_names=None,state_translation=None,overlap_feedback=false,overlap_feedback_names=Vec::new(),fill_decode_batch=None,staged_forward_hook=None,prepare_speculative_inputs=None))]
    fn new(py:Python<'_>,scheduler:Py<NativeGenerationScheduler>,kernel:Py<PyAny>,initialize:Py<PyAny>,layout:Option<Py<NativeNumericalLayout>>,
        rank:u32,device:String,page_size:usize,kv_enabled:bool,
        state_group:Option<String>,translate_state:Option<Py<PyAny>>,
        input_names:Vec<String>,allocate_inputs:Option<Py<PyAny>>,
        fill_prefill:Option<Py<PyAny>>,fill_decode:Option<Py<PyAny>>,pad_ids:Vec<i64>,sample_embedding:bool,auxiliary:bool,output_bindings:Vec<(String,Vec<String>,bool,String)>,token_output_layout:Option<Py<super::token_outputs::NativeTokenOutputLayout>>,resource_input_names:Option<Vec<String>>,state_translation:Option<(Py<PyAny>,String,usize,Vec<(usize,usize)>,usize)>,overlap_feedback:bool,overlap_feedback_names:Vec<String>,fill_decode_batch:Option<Py<PyAny>>,staged_forward_hook:Option<Py<PyAny>>,prepare_speculative_inputs:Option<Py<PyAny>>)->PyResult<Self> {
        if !kernel.bind(py).is_callable() || !initialize.bind(py).is_callable() || page_size==0
            || state_group.as_ref().is_some_and(String::is_empty)
            || translate_state.as_ref().is_some_and(|v|!v.bind(py).is_callable()) {
            return Err(PyValueError::new_err("invalid startup numerical implementation binding"));
        }
        if (!input_names.is_empty() && allocate_inputs.is_none())
            || input_names.iter().collect::<HashSet<_>>().len()!=input_names.len()
            || input_names.iter().any(String::is_empty)
            || [&allocate_inputs,&fill_prefill,&fill_decode,&fill_decode_batch,&staged_forward_hook,&prepare_speculative_inputs].iter().any(|value|value.as_ref().is_some_and(|value|!value.bind(py).is_callable())) {
            return Err(PyValueError::new_err("invalid numerical input implementation binding"));
        }
        let resource_input_names=resource_input_names.unwrap_or_else(||input_names.clone());
        if resource_input_names.iter().any(|name|!input_names.contains(name))
            || resource_input_names.iter().collect::<HashSet<_>>().len()!=resource_input_names.len() {
            return Err(PyValueError::new_err("resource input fields must be distinct declared numerical buffers"));
        }
        let state_translation=state_translation.map(|binding|StateTranslation::capture(py,binding,state_group.as_deref(),&device)).transpose()?;
        let overlap_feedback_names=if overlap_feedback {
            if overlap_feedback_names.is_empty() {
                resource_input_names.iter().cloned().collect()
            } else {
                overlap_feedback_names.into_iter().collect()
            }
        } else {
            HashSet::new()
        };
        let device_type=device.split(':').next().unwrap_or(device.as_str());
        let stream_attr=format!("{device_type}_stream");
        let stream_module=if device=="cpu" {
            None
        } else {
            device_module(py,&device).ok().map(Bound::unbind)
        };
        Ok(Self{scheduler,kernel,initialize,layout,rank,device,page_size,kv_enabled,stream_module,stream_attr,state_group,translate_state,
            input_names,resource_input_names,allocate_inputs,fill_prefill,fill_decode,fill_decode_batch,prepare_speculative_inputs,pad_ids,pad_ids_cache:std::cell::RefCell::new(std::collections::HashMap::new()),sample_embedding,auxiliary,auxiliaries:Vec::new(),output_bindings:super::outputs::parse_bindings(output_bindings)?,token_output_layout,publish_binding:None,state_translation,overlap_feedback_names,staged_forward_hook})
    }
    /// Startup-only binding of the actual numerical FutureMap implementation.
    /// Overrides are preserved by exact callable/receiver identity, never by
    /// selecting a standard implementation based on its class or method name.
    fn bind_future_map(&mut self,py:Python<'_>,future_map:&Bound<'_,PyAny>)->PyResult<()> {
        if self.publish_binding.is_some() {return Err(PyValueError::new_err("numerical publish binding already installed"));}
        self.publish_binding=Some(publish::NumericalPublishBinding::capture(py,&future_map.getattr("publish")?)?);
        Ok(())
    }

    pub(super) fn forward(&self,py:Python<'_>,batch:Py<PyAny>,args:&Bound<'_,pyo3::types::PyTuple>,
        kwargs:&Bound<'_,pyo3::types::PyDict>)->PyResult<Py<PyAny>> {
        let batch=batch.bind(py);
        let reqs=batch.getattr("reqs")?.extract::<Vec<Py<PyAny>>>()?;
        let requests=reqs.iter().map(|req|req.bind(py).getattr("native_prepared_request")?.extract())
            .collect::<PyResult<Vec<Py<NativePreparedRequest>>>>()?;
        let states=requests.iter().map(|request|request.borrow(py).state.clone()).collect::<Vec<_>>();
        let mut installed:Option<Py<NativeNumericalInvocation>>=None;
        let result=(|| {
        // Capture an existing bundle continuation before local numerical DTO
        // validation so all nested primary attempts share its stage fact.
        let existing=match batch.getattr("_omni_numerical_invocation") {
            Ok(value) if !value.is_none()=>Some(value.extract::<Py<NativeNumericalInvocation>>()?),
            Ok(_)=>None,
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)=>None,
            Err(error)=>return Err(error),
        };
        installed=existing.as_ref().map(|value|value.clone_ref(py));
        if !self.auxiliary && self.token_output_layout.is_none() {
            for request in &reqs {
                let requested=match request.bind(py).getattr("return_routed_experts") {
                    Ok(value)=>value.extract::<bool>()?,
                    Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)=>false,
                    Err(error)=>return Err(error),
                };
                if requested {return Err(PyValueError::new_err("requested token output has no bound numerical capturer"));}
            }
        }
        let (ranges,verify)=engine_ranges(py,batch,&requests,self.auxiliary)?;
        let (stream,stream_owner)=self.driver_current_stream(py)?;
        let invocation=match existing {
            Some(value)=>value,
            None if self.auxiliary=>return Err(PyRuntimeError::new_err("auxiliary forward requires the original numerical bundle")),
            None=>self.prepare_ranges_with_stream(py,&reqs,requests,ranges.clone(),verify,stream,stream_owner.as_ref().map(|owner|owner.clone_ref(py)))?,
        };
        installed=Some(invocation.clone_ref(py));
        batch.setattr("_omni_numerical_invocation",invocation.clone_ref(py))?;
        let captured=invocation.clone_ref(py);
        let invocation=invocation.borrow(py);
        let coordinates=scope::NumericalForwardCoordinates{
            states:states.clone(),
            ranges:ranges.clone(),stream,
            state_slots:self.actual_state_slots(py,&reqs,Some(&invocation))?,
        };
        let layout=if self.auxiliary {self.layout.as_ref()}else{invocation.layout.as_ref()}.map(|layout|layout.borrow(py));
        let positional=pyo3::types::PyTuple::new(py,std::iter::once(batch.clone()).chain(args.iter()).collect::<Vec<_>>())?;
        let observed_after=std::cell::Cell::new(None);
        let result=invocation.execution()?.run_forward(py,if self.auxiliary {scope::NumericalForwardKind::Auxiliary}else{scope::NumericalForwardKind::Primary},coordinates,
            layout.as_deref(),!invocation.layout_restored,|| {
                if self.auxiliary {
                    if !invocation.layout_restored {self.initialize.bind(py).call1((batch,))?;}
                    batch.setattr("request_cache_input",py.None())?;Ok(())
                }else{self.fill_bound_inputs(py,&invocation,batch,&reqs,&invocation.input_checkpoint_attempted)}
            },
            || {
                let inputs=batch.getattr("request_cache_input")?;
                let required=if inputs.is_none(){false}else{inputs.call_method1("get",("custom_mask_required",false))?.extract::<bool>()?};
                if required {
                    let backend=self.kernel.bind(py).getattr("__self__")?.getattr("attn_backend")?;
                    if !backend.getattr("supports_external_extend_mask")?.extract::<bool>()? {
                        return Err(PyRuntimeError::new_err("selected attention backend cannot apply the required external extend mask"));
                    }
                }
                let staged_ctx = match &self.staged_forward_hook {
                    Some(hook) if !self.auxiliary => {
                        let ctx = hook.bind(py).call1((batch, &reqs, &ranges))?;
                        if ctx.is_none() { None } else { Some(ctx.unbind()) }
                    }
                    _ => None,
                };
                if let Some(ctx) = &staged_ctx {
                    let _ = ctx.bind(py).call_method0("__enter__");
                }
                let out = self.kernel.bind(py).call(positional,Some(kwargs)).map(Bound::unbind);
                if let Some(ctx) = &staged_ctx {
                    match &out {
                        Ok(_) => {
                            let _ = ctx.bind(py).call_method0("commit");
                            let _ = ctx.bind(py).call_method1("__exit__", (py.None(), py.None(), py.None()));
                        }
                        Err(_) => {
                            let _ = ctx.bind(py).call_method0("abort");
                            let _ = ctx.bind(py).call_method1("__exit__", (py.None(), py.None(), py.None()));
                        }
                    }
                }
                out
            },|| {
                let after=self.driver_current_stream(py).map(|(stream,_)|stream)?;
                observed_after.set(Some(after));
                Ok(after)
            });
        let restored=if observed_after.get()==Some(stream) {
            Ok(())
        } else {
            self.driver_restore_stream(py,stream_owner.as_ref())
        };
        let result=match (result,restored) {
            (Ok(value),Ok(()))=>Ok(value),(Err(error),Ok(()))=>Err(error),(Ok(_),Err(error))=>Err(error),
            (Err(primary),Err(cleanup))=>crate::sequence_cleanup::grouped("numerical forward and CUDA context restoration failed",vec![primary,cleanup]).map(|()|unreachable!()),
        };
        drop(layout);drop(invocation);
        let output=result?;
        if !self.auxiliary {
            captured.borrow_mut(py).snapshot_consumption()?;
            if let Some(layout)=&self.token_output_layout {captured.borrow_mut(py).capture_token_outputs(py,layout,output.bind(py),&reqs)?;}
            captured.borrow_mut(py).capture_bound_outputs(py,output.bind(py),&self.output_bindings)?;
        }
        Ok(output)
        })();
        match result {
            Ok(output)=>Ok(output),
            Err(primary)=>{
                // Numerical getters/translation may fail before run_forward
                // has installed a scope, or after its Input stage. Preserve
                // their typed uncertainty on these same original states.
                let diagnostic=primary.to_string();
                let types=self.scheduler.borrow(py).physical_failure_types.clone();
                let (primary,physical_unconfirmed)=match scope::record_state_uncertainty(&types,&states,&primary,&diagnostic) {
                    Ok(unconfirmed)=>(primary,unconfirmed),
                    Err(classifier)=>(crate::sequence_cleanup::grouped("numerical failure classification failed",vec![primary,classifier]).unwrap_err(),true),
                };
                // Every primary attempt enters the same Input checkpoint once.
                // A local failure before preparation/initialization must meet
                // peers there before any rank proceeds to terminal publication.
                let attempted=!self.auxiliary && installed.as_ref().is_some_and(|invocation|invocation.borrow(py).input_checkpoint_attempted.replace(true));
                let primary=if !self.auxiliary && !attempted {
                    let diagnostic=primary.to_string();
                    let physical=physical_unconfirmed.then(||diagnostic.clone());
                    let agreed=self.scheduler.borrow(py).input_stage_agreement_owned(py,&states,
                        vec![None;states.len()],physical,Some(diagnostic));
                    match agreed {
                        Ok(_)=>primary,
                        Err(peer)=>crate::sequence_cleanup::grouped("pre-input numerical failure and original cohort agreement failed",vec![primary,peer]).unwrap_err(),
                    }
                }else{primary};
                // Includes preparation/bind/handle attachment failures before
                // run_forward installed its numerical-frame error handling.
                let diagnostic=primary.to_string();let mut errors=vec![primary];
                for state in &states {
                    if let Err(error)=state.record_numerical_failure(&diagnostic) {errors.push(crate::client::error(error));}
                    state.close_compute_admission();
                }
                let primary=crate::sequence_cleanup::grouped("native numerical driver failed",errors).unwrap_err();
                if let Some(invocation)=installed {
                    // run_forward has already returned its real numerical
                    // frame. Do not leave a failed ForwardBatch retaining a
                    // live scope until Python GC happens to discard it.
                    if invocation.borrow(py).bundle_active {return Err(primary);}
                    invocation.borrow_mut(py).finish_sample_publication(py,None,Err(primary))?;
                    unreachable!("failed forward cannot publish successfully")
                }else {
                    // Preparation accepted no numerical scope. Participate
                    // only as failure on the ORIGINAL Entry cohort; never
                    // manufacture a bound scope or a successful fence.
                    let outcome=self.scheduler.borrow(py).publication_agreement_owned(py,&states,vec![primary.to_string()]);
                    match outcome {
                        Ok(_)=>Err(primary),
                        Err(cleanup)=>crate::sequence_cleanup::grouped("numerical preparation and agreement failed",vec![primary,cleanup]).map(|()|unreachable!()),
                    }
                }
            },
        }
    }
}

pub(super) fn extract_stream_ptr(stream:&Bound<'_,PyAny>,device_type:&str)->PyResult<u64> {
    let typed_attr=format!("{device_type}_stream");
    for attr in [typed_attr.as_str(),"cuda_stream","stream_id"] {
        if let Ok(value)=stream.getattr(attr) {
            if !value.is_none() {
                if let Ok(handle)=value.extract::<u64>() {return Ok(handle);}
            }
        }
    }
    Err(PyValueError::new_err("accelerator stream exposes no native stream handle"))
}

fn device_module<'py>(py:Python<'py>,device:&str)->PyResult<Bound<'py,PyAny>> {
    let device_type=device.split(':').next().unwrap_or(device);
    let torch=py.import("torch")?;
    if let Ok(module)=torch.getattr(device_type) {
        if !module.is_none() {return Ok(module);}
    }
    torch.call_method1("get_device_module",(device,))
}

pub(super) fn current_stream(py:Python<'_>,device:&str)->PyResult<(Option<u64>,Option<Py<PyAny>>)> {
    if device=="cpu" {return Ok((None,None));}
    let device_type=device.split(':').next().unwrap_or(device);
    let module=device_module(py,device)?;
    let owner=module.call_method1("current_stream",(device,))?;
    Ok((Some(extract_stream_ptr(&owner,device_type)?),Some(owner.unbind())))
}

pub(super) fn restore_stream(py:Python<'_>,owner:Option<&Py<PyAny>>)->PyResult<()> {
    if let Some(owner)=owner {
        let bound=owner.bind(py);
        let device=bound.getattr("device")?;
        let device_str=device.getattr("type")
            .and_then(|value|value.extract::<String>())
            .unwrap_or_else(|_|device.to_string());
        device_module(py,&device_str)?.call_method1("set_stream",(bound,))?;
    }
    Ok(())
}

impl NativeNumericalDriver {
    fn driver_current_stream(&self,py:Python<'_>)->PyResult<(Option<u64>,Option<Py<PyAny>>)> {
        if self.device=="cpu" {return Ok((None,None));}
        let owner=if let Some(module)=&self.stream_module {
            module.bind(py).call_method1("current_stream",(self.device.as_str(),))?
        } else {
            device_module(py,&self.device)?.call_method1("current_stream",(self.device.as_str(),))?
        };
        for attr in [self.stream_attr.as_str(),"cuda_stream","stream_id"] {
            if let Ok(value)=owner.getattr(attr) {
                if !value.is_none() {
                    if let Ok(handle)=value.extract::<u64>() {
                        return Ok((Some(handle),Some(owner.unbind())));
                    }
                }
            }
        }
        Err(PyValueError::new_err("accelerator stream exposes no native stream handle"))
    }
    fn driver_restore_stream(&self,py:Python<'_>,owner:Option<&Py<PyAny>>)->PyResult<()> {
        if let Some(owner)=owner {
            let bound=owner.bind(py);
            if let Some(module)=&self.stream_module {
                module.bind(py).call_method1("set_stream",(bound,))?;
                return Ok(());
            }
            return restore_stream(py,Some(owner));
        }
        Ok(())
    }
    pub(super) fn prepare_ranges(&self,py:Python<'_>,reqs:&[Py<PyAny>],requests:Vec<Py<NativePreparedRequest>>,
        ranges:Vec<(usize,usize)>,verify:bool)->PyResult<Py<NativeNumericalInvocation>> {
        let (stream,owner)=self.driver_current_stream(py)?;
        self.prepare_ranges_with_stream(py,reqs,requests,ranges,verify,stream,owner)
    }
    fn prepare_ranges_with_stream(&self,py:Python<'_>,reqs:&[Py<PyAny>],requests:Vec<Py<NativePreparedRequest>>,
        ranges:Vec<(usize,usize)>,verify:bool,stream:Option<u64>,owner:Option<Py<PyAny>>)->PyResult<Py<NativeNumericalInvocation>> {
        let mut slots=Vec::with_capacity(reqs.len());let mut state_slots=Vec::with_capacity(reqs.len());
        for (req,(begin,count)) in reqs.iter().zip(&ranges) {
            let req=req.bind(py);
            let mut raw=req.getattr("input_extra_infos")?;
            if let Ok(list)=raw.downcast::<pyo3::types::PyList>() {raw=list.get_item(0)?;}
            let first=*begin/self.page_size;
            let end=checked_end(*begin,*count)?;
            let stop=if *count==0 {first}else{end/self.page_size+usize::from(end%self.page_size!=0)};
            if self.kv_enabled {
                let raw_slots=raw.get_item("omni_flow")?.get_item("slots")?;
                if let Ok(list)=raw_slots.downcast::<pyo3::types::PyList>() {
                    let list_len=list.len();
                    if stop>list_len || first>stop {return Err(authority_changed());}
                    let mut slice=Vec::with_capacity(stop-first);
                    for idx in first..stop {
                        slice.push(list.get_item(idx)?.extract::<u32>()?);
                    }
                    slots.push(slice);
                } else {
                    let table=raw_slots.extract::<Vec<u32>>()?;
                    slots.push(table.get(first..stop).ok_or_else(authority_changed)?.to_vec());
                }
            } else {
                slots.push(Vec::new());
            }
            let selected=NumericalStateSlots::new();
            state_slots.push(selected);
        }
        let mut invocation=NativeNumericalInvocation::prepare_engine_batch(py,self.scheduler.clone_ref(py),ranges,verify,requests,slots,
            self.rank,self.device.clone(),self.page_size,self.kv_enabled,stream,owner,
            self.layout.as_ref().map(|layout|layout.clone_ref(py)),state_slots)?;
        self.bind_state_translations(py,&invocation)?;
        invocation.state_slots=self.actual_state_slots(py,reqs,Some(&invocation))?;
        Py::new(py,invocation)
    }
    fn actual_state_slots(&self,py:Python<'_>,reqs:&[Py<PyAny>],invocation:Option<&NativeNumericalInvocation>)->PyResult<Vec<NumericalStateSlots>> {
        reqs.iter().enumerate().map(|(index,request)| {
            let mut result=NumericalStateSlots::new();
            // A settled row failure still joins the original Input checkpoint.
            // Its absent translation must not abort another rank before it.
            if let Some(invocation)=invocation {
                if invocation.execution()?.scope().with_batch(|batch|Ok(batch.rows[index].failed))? {return Ok(result);}
            }
            let mut project=|driver:&NativeNumericalDriver|->PyResult<()> {
                if let Some(group)=&driver.state_group {
                    let index=request.bind(py).getattr("kv")?.getattr("mamba_pool_idx")?;
                    let index=if let Some(translate)=&driver.translate_state {translate.bind(py).call1((index,))?}else{index};
                    if result.insert(group.clone(),index.call_method0("item")?.extract()?).is_some() {return Err(authority_changed());}
                } Ok(())
            };
            project(self)?;for auxiliary in &self.auxiliaries {project(&auxiliary.borrow(py))?;}Ok(result)
        }).collect()
    }
}

impl NativeNumericalDriver {
    fn fill_bound_inputs(&self,py:Python<'_>,invocation:&NativeNumericalInvocation,
        batch:&Bound<'_,PyAny>,requests:&[Py<PyAny>],input_attempted:&std::cell::Cell<bool>)->PyResult<()> {
        let scope=invocation.execution()?.scope();
        let states=scope.completion_states()?;
        // Every primary input stage reaches exactly this original checkpoint,
        // including buffer allocation/descriptor/initialization failures. A
        // typed uncertainty still retains the original physical boundary.
        let local=(|| {
            if !invocation.layout_restored {self.initialize.bind(py).call1((batch,))?;}
            self.fill_bound_inputs_local(py,invocation,batch,requests)
        })();
        let diagnostics=states.iter().map(|state|state.settled_input_failure_diagnostic_owned().map_err(crate::client::error)).collect::<PyResult<Vec<_>>>();
        let local=match (local,diagnostics) {
            (Ok(buffers),Ok(errors))=>Ok((buffers,errors)),
            (Err(primary),Ok(_))|(Ok(_),Err(primary))=>Err(primary),
            (Err(primary),Err(cleanup))=>Err(crate::sequence_cleanup::grouped("input preparation and row outcome inspection failed",vec![primary,cleanup]).unwrap_err()),
        };
        let types=self.scheduler.borrow(py).physical_failure_types.clone();
        let classified=match &local {
            Ok(_)=>Ok(false),
            Err(primary)=>scope::record_state_uncertainty(&types,&states,primary,&primary.to_string()),
        };
        let (local,unconfirmed)=match classified {
            Ok(unconfirmed)=>(local,unconfirmed),
            Err(classifier)=> {
                let primary=local.err().expect("only a failed numerical input is classified");
                (Err(crate::sequence_cleanup::grouped("input failure classification failed",vec![primary,classifier]).unwrap_err()),true)
            },
        };
        let (errors,physical,abort)=match &local {
            Ok((_,errors))=>(errors.clone(),None,None),
            Err(primary)=>{
                let diagnostic=primary.to_string();
                (vec![None;states.len()],unconfirmed.then(||diagnostic.clone()),Some(diagnostic))
            },
        };
        input_attempted.set(true);
        let agreed=self.scheduler.borrow(py).input_stage_agreement_owned(py,&states,errors,physical,abort);
        let (buffers,agreed)=match (local,agreed) {
            (Ok((buffers,_)),Ok(agreed))=>(buffers,agreed),
            (Err(primary),Err(peer))=>return crate::sequence_cleanup::grouped("local input stage and original cohort agreement failed",vec![primary,peer]),
            (Err(primary),Ok(_))=>return Err(primary),
            (Ok(_),Err(peer))=>return Err(peer),
        };
        // No rank may enter the model's own collectives after its peer failed
        // the whole local stage. Per-row settled failures remain isolated.
        if !agreed.abort.is_empty() {
            return Err(PyRuntimeError::new_err(format!("original numerical input stage aborted: {:?}",agreed.abort)));
        }
        let agreed=agreed.rows;
        if let Some(buffers)=buffers {
            let buffers=buffers.bind(py);
            scope.with_batch(|batch|batch.apply_input_agreement(py,buffers,&self.input_names,agreed))?;
            batch.setattr("request_cache_input",buffers)?;
        }else if agreed.iter().any(|errors|!errors.is_empty()) {
            // No numerical columns still carries the original per-row outcome.
            // The empty adapter dictionary grants or allocates no resource.
            let empty=pyo3::types::PyDict::new(py);
            scope.with_batch(|batch|batch.apply_input_agreement(py,&empty,&[],agreed))?;
        }
        Ok(())
    }
    fn fill_bound_inputs_local(&self,py:Python<'_>,invocation:&NativeNumericalInvocation,
        batch:&Bound<'_,PyAny>,requests:&[Py<PyAny>])->PyResult<Option<Py<pyo3::types::PyDict>>> {
        if self.input_names.is_empty() {return Ok(None);}
        let (total,verify_proposal)=invocation.execution()?.scope().with_batch(|batch| {
            let total=batch.rows.iter()
                .try_fold(0usize,|sum,row|sum.checked_add(row.count).ok_or_else(authority_changed))?;
            Ok((total,batch.verify_proposal))
        })?;
        if verify_proposal {
            if let Some(prepare_speculative)=&self.prepare_speculative_inputs {
                prepare_speculative.bind(py).call1((batch,))?;
            } else {
                batch.setattr("request_cache_input",py.None())?;
            }
        }
        let existing=batch.getattr("request_cache_input")?;
        let buffers=if existing.is_none() {
            self.allocate_inputs.as_ref().ok_or_else(authority_changed)?.bind(py).call1((total,))?
        }else{existing};
        let buffers=buffers.downcast_into::<pyo3::types::PyDict>()?;
        let ids=requests.iter().map(|request|request.bind(py).getattr("origin_input_ids").map(Bound::unbind)).collect::<PyResult<Vec<_>>>()?;
        let rows=invocation.execution()?.scope().with_batch(|batch|batch.fill_native_inputs_with_overlap(py,&buffers,&self.resource_input_names,&ids,&self.overlap_feedback_names))?;
        let mut batch_decode_handled = false;
        if let Some(batch_cb) = &self.fill_decode_batch {
            let scope = invocation.execution()?.scope();
            let all_single_decode = !requests.is_empty()
                && rows.iter().enumerate().all(|(i, &(_begin, input, output, offset))| {
                    input == 0 && output == 1 && offset == i
                })
                && !scope.with_batch(|b| Ok(b.rows.iter().any(|r| r.failed)))?;
            if all_single_decode {
                let seq_lens: Vec<usize> = rows.iter().map(|&(begin, _, output, _)| begin + output).collect();
                let py_reqs = pyo3::types::PyList::new(py, requests.iter().map(|r| r.bind(py)))?;
                let kwargs = pyo3::types::PyDict::new(py);
                kwargs.set_item("buffers", &buffers)?;
                kwargs.set_item("reqs", py_reqs)?;
                kwargs.set_item("seq_lens", seq_lens)?;
                let handled = batch_cb.bind(py).call((), Some(&kwargs))?.is_truthy()?;
                if handled {
                    batch_decode_handled = true;
                }
            }
        }
        if batch_decode_handled {
            return Ok(Some(buffers.unbind()));
        }
        for (index,(request,(begin,input,output,offset))) in requests.iter().zip(rows).enumerate() {
            if input==0 && (output==0 || self.fill_decode.is_none()) {continue;}
            let scope=invocation.execution()?.scope();
            if scope.with_batch(|batch|Ok(batch.rows[index].failed))? {continue;}
            let (_,entry_stream_owner)=current_stream(py,&self.device)?;
            scope.run_input_hook(py,index,|receipt| {
                // Projection failures are settled on this original row and
                // converge with peers at the one existing Input checkpoint.
                let direct_mask=if input>0 {scope.with_batch(|batch|input_contract::direct_prompt_mask(py,batch,index,begin,input))?}else{None};
                let passthrough_inputs=if input>0 {scope.with_batch(|batch|input_contract::passthrough_prompt_inputs(py,batch,index))?}else{None};
                // Retain exact buffer values before the model hook can enqueue
                // numerical writes or return an error. The dictionary itself
                // also holds additions made before a failing callback returns.
                if let Some(source)=&direct_mask {receipt.retain_numerical_sources(vec![source.clone_ref(py)]);}
                if let Some(pt)=&passthrough_inputs {
                    receipt.retain_numerical_sources(vec![pt.clone_ref(py).into_any()]);
                }
                receipt.retain_numerical_sources(std::iter::once(buffers.clone().into_any().unbind())
                    .chain(buffers.iter().map(|(_,value)|value.unbind())).collect());
                for (callback,is_prefill,count,buffer_offset) in [(&self.fill_prefill,true,input,offset),(&self.fill_decode,false,output,offset+input)] {
                    if count==0 {continue;}
                    let Some(callback)=callback else {
                        if is_prefill {self.fill_prompt_mask(py,&buffers,request,begin,input,offset,direct_mask.as_ref())?;}
                        continue;
                    };
                    let mut injected_pt_keys: Vec<Py<PyAny>> = Vec::new();
                    let mut installed_pt_map = false;
                    let mut req_omni_dict: Option<Bound<'_, pyo3::types::PyDict>> = None;
                    if is_prefill {
                        if let Some(pt) = &passthrough_inputs {
                            let extra = request.bind(py).getattr("input_extra_infos")?;
                            let first_extra = if let Ok(list) = extra.downcast::<pyo3::types::PyList>() {
                                if list.is_empty() { None } else { list.get_item(0).ok().and_then(|v| v.downcast_into::<pyo3::types::PyDict>().ok()) }
                            } else {
                                extra.downcast_into::<pyo3::types::PyDict>().ok()
                            };
                            if let Some(extra_dict) = first_extra {
                                if let Some(omni_val) = extra_dict.get_item("omni_flow")? {
                                    if let Ok(omni_dict) = omni_val.downcast_into::<pyo3::types::PyDict>() {
                                        let direct_map = match omni_dict.get_item("request_cache_input_tensors")? {
                                            Some(existing) if !existing.is_none() => existing.downcast_into::<pyo3::types::PyDict>()?,
                                            _ => {
                                                let created = pyo3::types::PyDict::new(py);
                                                omni_dict.set_item("request_cache_input_tensors", &created)?;
                                                installed_pt_map = true;
                                                created
                                            }
                                        };
                                        for (k, v) in pt.bind(py).iter() {
                                            direct_map.set_item(&k, &v)?;
                                            injected_pt_keys.push(k.unbind());
                                        }
                                        req_omni_dict = Some(omni_dict);
                                    }
                                }
                            }
                        }
                    }
                    let kwargs=pyo3::types::PyDict::new(py);
                    kwargs.set_item("buffers",&buffers)?;kwargs.set_item("req",request.bind(py))?;
                    kwargs.set_item("history_offset",if is_prefill{begin}else{begin+input})?;
                    kwargs.set_item("buffer_offset",buffer_offset)?;kwargs.set_item("length",count)?;
                    if !is_prefill {
                        let prepared=request.bind(py).getattr("native_prepared_request")?.extract::<Py<NativePreparedRequest>>()?;
                        let origin=prepared.borrow(py).state.plan.prefill_len;
                        let decode=(begin+input).checked_sub(origin).ok_or_else(authority_changed)?;
                        kwargs.set_item("decode_offset",decode)?;kwargs.set_item("generation_step",checked_end(decode,count)?)?;
                    }
                    // This actual numerical hook is invoked once. Its failure
                    // is not propagated as settled until the original receipt
                    // has joined the real numerical frontier below.
                    let call_result=callback.bind(py).call((),Some(&kwargs));
                    if let Some(omni_dict) = req_omni_dict {
                        if installed_pt_map {
                            let _ = omni_dict.del_item("request_cache_input_tensors");
                        } else if let Ok(Some(direct_val)) = omni_dict.get_item("request_cache_input_tensors") {
                            if let Ok(direct_map) = direct_val.downcast::<pyo3::types::PyDict>() {
                                for k in &injected_pt_keys {
                                    let _ = direct_map.del_item(k.bind(py));
                                }
                            }
                        }
                    }
                    let updates=call_result?;
                    if !updates.is_none() {
                        receipt.retain_numerical_sources(vec![updates.clone().unbind()]);
                        merge_input_updates(py,&buffers,&updates)?;
                    }
                    // The original prompt hook runs before framework mask derivation.
                    if is_prefill {self.fill_prompt_mask(py,&buffers,request,begin,input,offset,direct_mask.as_ref())?;}
                }
                Ok(())
            },|| {
                let actual=current_stream(py,&self.device).map(|(stream,_)|stream);
                let restored=restore_stream(py,entry_stream_owner.as_ref());
                match (actual,restored) {
                    (Ok(actual),Ok(()))=>Ok(actual),(Err(error),Ok(()))|(Ok(_),Err(error))=>Err(error),
                    (Err(primary),Err(cleanup))=>crate::sequence_cleanup::grouped("input hook stream observation and context restoration failed",vec![primary,cleanup]).map(|()|unreachable!()),
                }
            }, entry_stream_owner.as_ref())?;
        }
        Ok(Some(buffers.unbind()))
    }
}

impl NativeNumericalDriver {
    fn fill_prompt_mask(&self,py:Python<'_>,buffers:&Bound<'_,pyo3::types::PyDict>,
        request:&Py<PyAny>,begin:usize,count:usize,offset:usize,direct_mask:Option<&Py<PyAny>>)->PyResult<()> {
        if self.pad_ids.is_empty() {return Ok(());}
        let Some(mask)=buffers.get_item("multimodal_fill_mask")? else{return Ok(());};
        let prepared=request.bind(py).getattr("native_prepared_request")?.extract::<Py<NativePreparedRequest>>()?;
        let prepared=prepared.borrow(py);let plan=&prepared.state.plan;
        let end=checked_end(begin,count)?;
        let slice=|left:usize,right:usize|->PyResult<Bound<'_,PyAny>> {
            mask.get_item(pyo3::types::PySlice::new(py,isize::try_from(left).map_err(|_|authority_changed())?,
                isize::try_from(right).map_err(|_|authority_changed())?,1))
        };
        if let Some(source)=direct_mask {
            let target=slice(offset,checked_end(offset,count)?)?;
            let source=source.bind(py).call_method1("reshape",(target.getattr("shape")?,))?;
            target.call_method1("copy_",(source,))?;
        }else {
            let mask_dev=mask.getattr("device")?;
            let dev_key=mask_dev.str()?.to_str()?.to_owned();
            let torch=py.import("torch")?;
            let cached_pad = self.pad_ids_cache.borrow().get(&dev_key).map(|v| v.clone_ref(py));
            let pads = match cached_pad {
                Some(cached) => cached.into_bound(py),
                None => {
                    let kwargs=pyo3::types::PyDict::new(py);
                    kwargs.set_item("device",&mask_dev)?;
                    kwargs.set_item("dtype",torch.getattr("int64")?)?;
                    let tensor=torch.call_method("tensor",(self.pad_ids.clone(),),Some(&kwargs))?;
                    self.pad_ids_cache.borrow_mut().insert(dev_key,tensor.clone().unbind());
                    tensor
                }
            };
            let ids=request.bind(py).getattr("origin_input_ids")?;
            if ids.len()?!=plan.prefill_len {return Err(PyValueError::new_err("modality mask IDs differ from logical prompt extent"));}
            let ids=ids.get_item(pyo3::types::PySlice::new(py,isize::try_from(begin).map_err(|_|authority_changed())?,
                isize::try_from(end).map_err(|_|authority_changed())?,1))?;
            let cpu_kw=pyo3::types::PyDict::new(py);
            cpu_kw.set_item("dtype",torch.getattr("int64")?)?;
            let ids_cpu=torch.call_method("tensor",(ids,),Some(&cpu_kw))?;
            let to_kw=pyo3::types::PyDict::new(py);
            to_kw.set_item("device",&mask_dev)?;
            to_kw.set_item("non_blocking",true)?;
            let ids=ids_cpu.call_method("to",(),Some(&to_kw))?;
            let membership=torch.call_method1("isin",(ids,pads))?;
            let target=slice(offset,checked_end(offset,count)?)?;
            let membership=membership.call_method1("reshape",(target.getattr("shape")?,))?;
            let copy_kw=pyo3::types::PyDict::new(py);
            copy_kw.set_item("non_blocking",true)?;
            target.call_method("copy_",(membership,),Some(&copy_kw))?;
        }
        if let Some(ranges)=plan.metadata.get("history_extra_metadata").and_then(|value|value.get("history_output_ranges")) {
            let ranges=ranges.as_array().ok_or_else(||PyValueError::new_err("history output ranges must be an array"))?;
            for range in ranges {
                let pair=range.as_array().filter(|pair|pair.len()==2).ok_or_else(authority_changed)?;
                let start=pair[0].as_u64().and_then(|value|usize::try_from(value).ok()).ok_or_else(authority_changed)?;
                let stop=pair[1].as_u64().and_then(|value|usize::try_from(value).ok()).ok_or_else(authority_changed)?;
                if start>stop {return Err(authority_changed());}
                let left=start.max(begin);let right=stop.min(end);
                if left<right {slice(offset+left-begin,offset+right-begin)?.call_method1("fill_",(self.sample_embedding,))?;}
            }
        }
        Ok(())
    }
}

impl NativeNumericalDriver {
    pub(super) fn validate_publish(&self,py:Python<'_>,callback:&Bound<'_,PyAny>,batch:&Bound<'_,PyAny>)->PyResult<()> {
        if callback.is_none() {return Ok(());}
        self.publish_binding.as_ref().ok_or_else(||PyValueError::new_err("numerical FutureMap publish was not bound at startup"))?
            .validate(py,callback,&batch.getattr("req_pool_indices")?)
    }
}
