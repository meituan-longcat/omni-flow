//! One original numerical execution across a complete target/draft stage.
//! The bound SG function is scheduler/numerical code only. Resource admission,
//! checkpoint selection, partial-field ledger and final agreement stay native.
use super::*;
use super::driver::{NativeNumericalDriver,NativeNumericalInvocation,current_stream,restore_stream};
use super::sample::NativeNumericalSampler;
use super::verify::NativeVerifierLayout;
use pyo3::{types::{PyDict,PyTuple},exceptions::PyTypeError};
use std::collections::BTreeMap;

#[pyclass(name="NativeNumericalBundleDriver",unsendable)]
pub(crate) struct NativeNumericalBundleDriver {
    primary:Py<NativeNumericalDriver>,kernel:Py<PyAny>,runner:Py<PyAny>,
    auxiliary:Vec<(Py<NativeNumericalDriver>,Py<PyAny>,Py<NativeNumericalLayout>)>,
    target_layout:Py<NativeNumericalLayout>,verifier:Option<Py<NativeVerifierLayout>>,
    sampler:Py<NativeNumericalSampler>,build_step:Py<PyAny>,finish_logits:Py<PyAny>,
    width_owner:Py<PyAny>,select_width:Option<Py<PyAny>>,
}

#[pymethods]
impl NativeNumericalBundleDriver {
    #[new]
    #[pyo3(signature=(primary,kernel,runner,auxiliary,target_layout,verifier,sampler,build_step,finish_logits,width))]
    fn new(py:Python<'_>,primary:Py<NativeNumericalDriver>,kernel:Py<PyAny>,runner:Py<PyAny>,
        auxiliary:Vec<(Py<NativeNumericalDriver>,Py<PyAny>,Py<NativeNumericalLayout>)>,
        target_layout:Py<NativeNumericalLayout>,verifier:Option<Py<NativeVerifierLayout>>,
        sampler:Py<NativeNumericalSampler>,build_step:Py<PyAny>,finish_logits:Py<PyAny>,width:usize)->PyResult<Self> {
        if width==0 || !kernel.bind(py).is_callable() || !build_step.bind(py).is_callable() || !finish_logits.bind(py).is_callable()
            || auxiliary.iter().any(|(driver,_,_)|!driver.borrow(py).auxiliary) {
            return Err(PyValueError::new_err("invalid numerical bundle startup binding"));
        }
        let mut driver=primary.borrow_mut(py);
        if driver.auxiliary || !driver.auxiliaries.is_empty() {return Err(PyValueError::new_err("numerical bundle binding already installed"));}
        drop(driver);
        // Validate field provenance globally before any request IO. Missing,
        // duplicate or independently owned layouts cannot be merged at finish.
        let combined=primary.borrow(py).layout.as_ref().ok_or_else(authority_changed)?.borrow(py).schema();
        let mut selected=target_layout.borrow(py).schema();
        for (_,_,layout) in &auxiliary {for (key,spec) in layout.borrow(py).schema() {
            if selected.insert(key,spec).is_some() {return Err(PyValueError::new_err("bundle checkpoint field provenance overlaps"));}
        }}
        if selected!=combined {return Err(PyValueError::new_err("bundle checkpoint sources do not cover the admitted numerical layout"));}
        if let Some(verifier)=&verifier {for (key,spec) in verifier.borrow(py).schema() {
            if target_layout.borrow(py).schema().get(&key)!=Some(&spec) {return Err(PyValueError::new_err("verifier source schema differs from target layout"));}
        }}
        let width_owner=kernel.bind(py).getattr("__self__")?.unbind();
        let select_width=width_owner.bind(py).getattr("activate_step_by_batch").ok().map(Bound::unbind);
        if select_width.as_ref().is_some_and(|value|!value.bind(py).is_callable()) {return Err(PyTypeError::new_err("actual draft width selector must be numerical callable"));}
        primary.borrow_mut(py).auxiliaries=auxiliary.iter().map(|(driver,_,_)|driver.clone_ref(py)).collect();
        Ok(Self{primary,kernel,runner,auxiliary,target_layout,verifier,sampler,build_step,finish_logits,width_owner,select_width})
    }

    fn forward(&self,py:Python<'_>,batch:&Bound<'_,PyAny>,args:&Bound<'_,PyTuple>,kwargs:&Bound<'_,PyDict>)->PyResult<Py<PyAny>> {
        let reqs=batch.getattr("reqs")?.extract::<Vec<Py<PyAny>>>()?;
        if reqs.is_empty() {
            let positional=PyTuple::new(py,std::iter::once(batch.clone()).chain(args.iter()).collect::<Vec<_>>())?;
            return self.kernel.bind(py).call(positional,Some(kwargs)).map(Bound::unbind);
        }
        let requests=reqs.iter().map(|request|request.bind(py).getattr("native_prepared_request")?.extract())
            .collect::<PyResult<Vec<Py<NativePreparedRequest>>>>()?;
        let states=requests.iter().map(|request|request.borrow(py).state.clone()).collect::<Vec<_>>();
        let mut installed=None;
        // No SG numerical stage (draft-first decode included) may run before
        // the original cohort agrees on every framework preparation result.
        let prepared=(|| {
        if args.len()>3 {return Err(PyTypeError::new_err("too many numerical stage arguments"));}
        let options=kwargs.copy()?;
        for (index,name) in ["on_publish","grammar_barrier","pp_proxy_tensors"].iter().enumerate().take(args.len()) {
            if options.contains(*name)? {return Err(PyTypeError::new_err("numerical stage argument supplied twice"));}
            options.set_item(*name,args.get_item(index)?)?;
        }
        let publish=options.get_item("on_publish")?.map(Bound::unbind).unwrap_or_else(||py.None());
        self.primary.borrow(py).validate_publish(py,publish.bind(py),batch)?;
        options.set_item("on_publish",py.None())?;
        if batch.getattr("_omni_numerical_invocation").is_ok_and(|value|!value.is_none()) {
            return Err(PyRuntimeError::new_err("numerical bundle cannot replace an active invocation"));
        }
        let extend=batch.getattr("forward_mode")?.call_method0("is_extend")?.extract::<bool>()?;
        if !extend {if let Some(select)=&self.select_width {select.bind(py).call1((reqs.len(),))?;}}
        let width=self.width_owner.bind(py).getattr("speculative_num_draft_tokens")?.extract::<usize>()?;
        if width==0 {return Err(PyValueError::new_err("actual numerical verifier width must be positive"));}
        let ranges=if extend {
            let begins=batch.getattr("prefix_lens")?.extract::<Vec<usize>>()?;
            let counts=batch.getattr("extend_lens")?.extract::<Vec<usize>>()?;
            if begins.len()!=requests.len() || counts.len()!=requests.len() {return Err(authority_changed());}
            begins.into_iter().zip(counts).map(|(begin,count)|checked_end(begin,count).map(|_|(begin,count))).collect::<PyResult<Vec<_>>>()?
        }else {requests.iter().map(|request| {
            let begin=request.borrow(py).state.accepted_end();checked_end(begin,width).map(|_|(begin,width))
        }).collect::<PyResult<Vec<_>>>()?};
        let invocation=self.primary.borrow(py).prepare_ranges(py,&reqs,requests,ranges,!extend)?;
        installed=Some(invocation.clone_ref(py));
        {
            let mut invocation=invocation.borrow_mut(py);
            invocation.bundle_active=true;
            invocation.target_layout=Some(self.target_layout.clone_ref(py));
            invocation.verifier_layout=self.verifier.as_ref().map(|value|value.clone_ref(py));
        }
        batch.setattr("_omni_numerical_invocation",invocation.clone_ref(py))?;
        let scope=invocation.borrow(py).execution()?.scope().clone();
        let device=self.primary.borrow(py).device.clone();
        let stream=scope.with_batch(|batch|batch.rows.first().map(|row|
            if row.context.host {None}else{Some(row.context.stream)}).ok_or_else(authority_changed))?;
            let (actual,entry_owner)=current_stream(py,&device)?;
            if actual!=stream {return Err(authority_changed());}
            // Only target prefill has deferred COW/clear. Execute it once,
            // before restoring the whole cohort's original checkpoint.
            if extend {
                let options=PyDict::new(py);options.set_item("return_hidden_states_before_norm",false)?;
                let fb=py.import("sglang.srt.model_executor.forward_batch_info")?.getattr("ForwardBatch")?
                    .call_method("init_new",(batch,self.runner.bind(py)),Some(&options))?;
                self.primary.borrow(py).initialize.bind(py).call1((fb,))?;
            }
            let handle=invocation.borrow(py);
            let layout=handle.layout().ok_or_else(authority_changed)?.borrow(py);
            scope.with_batch(|batch| {
                for (driver,_,auxiliary) in &self.auxiliary {
                    let driver=driver.borrow(py);let Some(group)=&driver.state_group else{continue;};
                    for index in 0..batch.rows.len() {if batch.rows[index].failed {continue;}auxiliary.borrow(py).initialize_auxiliary(py,batch,index,group,&handle.state_slots()[index])?;}
                }
                batch.restore_layout(py,&layout,handle.state_slots())
            })?;
            drop(layout);drop(handle);
            invocation.borrow_mut(py).layout_restored=true;
            if !extend {self.save_auxiliary_bases(py,&invocation,false)?;}
            Ok((invocation,scope,device,stream,entry_owner,extend,width,publish,options))
        })();
        let (prepared,mut primary)=match prepared {Ok(value)=>(Some(value),None),Err(error)=>(None,Some(error))};
        let types=self.primary.borrow(py).scheduler.borrow(py).physical_failure_types.clone();
        let mut physical=false;
        if let Some(error)=primary.take() {
            let diagnostic=error.to_string();
            match super::scope::record_state_uncertainty(&types,&states,&error,&diagnostic) {
                Ok(unconfirmed)=>{physical=unconfirmed;primary=Some(error);},
                Err(classifier)=>{physical=true;primary=Some(crate::sequence_cleanup::grouped("bundle preparation failure classification failed",vec![error,classifier]).unwrap_err());},
            }
        }
        let diagnostic=primary.as_ref().map(ToString::to_string);
        let agreement=self.primary.borrow(py).scheduler.borrow(py).numerical_preparation_agreement_owned(py,&states,
            physical.then(||diagnostic.clone().unwrap_or_default()),diagnostic);
        match agreement {
            Ok(outcome) if !outcome.abort.is_empty() && primary.is_none()=>primary=Some(PyRuntimeError::new_err(format!("original numerical bundle preparation aborted: {:?}",outcome.abort))),
            Ok(_)=>{},
            Err(peer)=>primary=Some(match primary {Some(error)=>crate::sequence_cleanup::grouped("bundle preparation and cohort checkpoint failed",vec![error,peer]).unwrap_err(),None=>peer}),
        }
        if let Some(primary)=primary {
            let cleanup=batch.setattr("_omni_numerical_invocation",py.None());
            let primary=match cleanup {Ok(())=>primary,Err(cleanup)=>crate::sequence_cleanup::grouped("bundle preparation and handle detach failed",vec![primary,cleanup]).unwrap_err()};
            return self.fail_prepared(py,&states,installed.as_ref(),primary,false);
        }
        let (invocation,scope,device,stream,entry_owner,extend,width,publish,options)=prepared.expect("agreed bundle preparation has a local result");
        let local=(|| {
            // The SG stage keeps its scheduling algorithm. Its early ready
            // callback is deferred until native auxiliary completion below.
            let positional=PyTuple::new(py,[batch.clone()])?;
            let result=scope.run_stage(stream,||self.kernel.bind(py).call(positional,Some(&options)).map(Bound::unbind),
                ||current_stream(py,&device).map(|(stream,_)|stream));
            let result=match (result,restore_stream(py,entry_owner.as_ref())) {
                (Ok(value),Ok(()))=>Ok(value),(Err(error),Ok(()))=>Err(error),(Ok(_),Err(error))=>Err(error),
                (Err(primary),Err(cleanup))=>crate::sequence_cleanup::grouped("numerical stage and CUDA context restoration failed",vec![primary,cleanup]).map(|()|unreachable!()),
            }?;
            // The complete target/draft stage, not an inner target-only result,
            // supplies the original row failure snapshot and final result token.
            invocation.borrow_mut(py).snapshot_consumption()?;
            result.bind(py).setattr("_omni_numerical_invocation",invocation.clone_ref(py))?;
            if !extend {self.finish_accepted_auxiliary(py,&invocation,batch,result.bind(py),width)?;}
            else {
                let handle=invocation.borrow(py);let layout=handle.layout().ok_or_else(authority_changed)?.borrow(py);
                scope.with_batch(|batch|batch.capture_layout(py,&layout,handle.state_slots()))?;
            }
            {
                let mut handle=invocation.borrow_mut(py);handle.checkpoints_captured=true;handle.bundle_active=false;
            }
            if !extend {
                let tokens=result.bind(py).getattr("next_token_ids")?;
                let feedback=self.sampler.borrow(py).run_accepted(py,invocation.borrow_mut(py),&tokens,width)?;
                result.bind(py).setattr("output_tensor_dict",feedback)?;
            }else {invocation.borrow_mut(py).finish_sample_publication(py,stream,Ok(()))?;}
            if !publish.bind(py).is_none() {publish.bind(py).call1((result.bind(py).getattr("new_seq_lens")?,))?;}
            Ok(result)
        })();
        // The original numerical shell may survive on SG objects. It no longer
        // owns an execution after the actual final numerical/PG checkpoint.
        let cleanup=batch.setattr("_omni_numerical_invocation",py.None());
        drop(scope);
        let local=match (local,cleanup) {
            (Ok(value),Ok(()))=>Ok(value),(Err(error),Ok(()))=>Err(error),(Ok(_),Err(error))=>Err(error),
            (Err(primary),Err(cleanup))=>crate::sequence_cleanup::grouped("numerical bundle and handle detach failed",vec![primary,cleanup]).map(|()|unreachable!()),
        };
        match local {
            Ok(result)=>Ok(result),
            Err(error)=> {
                // If the numerical stage returned before its primary Input,
                // meet peers there once; never replay it after auxiliary work.
                self.fail_prepared(py,&states,Some(&invocation),error,true)

            }
        }
    }
}

impl NativeNumericalBundleDriver {
    fn fail_prepared(&self,py:Python<'_>,states:&[Arc<crate::retained_forward::request_state::PreparedRequestState>],invocation:Option<&Py<NativeNumericalInvocation>>,primary:PyErr,input_if_missing:bool)->PyResult<Py<PyAny>> {
        let types=self.primary.borrow(py).scheduler.borrow(py).physical_failure_types.clone();
        let diagnostic=primary.to_string();
        let (mut primary,physical)=match super::scope::record_state_uncertainty(&types,states,&primary,&diagnostic) {
            Ok(physical)=>(primary,physical),
            Err(classifier)=>(crate::sequence_cleanup::grouped("bundle failure classification failed",vec![primary,classifier]).unwrap_err(),true),
        };
        if input_if_missing && invocation.is_some_and(|value|!value.borrow(py).input_checkpoint_attempted.replace(true)) {
            let diagnostic=primary.to_string();
            let agreed=self.primary.borrow(py).scheduler.borrow(py).input_stage_agreement_owned(py,states,vec![None;states.len()],
                physical.then(||diagnostic.clone()),Some(diagnostic));
            if let Err(peer)=agreed {primary=crate::sequence_cleanup::grouped("bundle numerical failure and input agreement failed",vec![primary,peer]).unwrap_err();}
        }
        for state in states {let _=state.record_numerical_failure(&primary.to_string());state.close_compute_admission();}
        if let Some(invocation)=invocation {
            let mut handle=invocation.borrow_mut(py);handle.bundle_active=false;
            if handle.execution().is_ok() {handle.finish_sample_publication(py,None,Err(primary))?;unreachable!()}
            return Err(primary);
        }
        let agreed=self.primary.borrow(py).scheduler.borrow(py).publication_agreement_owned(py,states,vec![primary.to_string()]);
        match agreed {Ok(_)=>Err(primary),Err(peer)=>crate::sequence_cleanup::grouped("bundle preparation and publication agreement failed",vec![primary,peer]).map(|()|unreachable!())}
    }
    fn save_auxiliary_bases(&self,py:Python<'_>,invocation:&Py<NativeNumericalInvocation>,restore:bool)->PyResult<()> {
        let handle=invocation.borrow(py);
        handle.execution()?.scope().with_batch(|batch| {
            for (driver,_,layout) in &self.auxiliary {
                let driver=driver.borrow(py);let Some(group)=&driver.state_group else{continue;};
                let layout=layout.borrow(py);
                for index in 0..batch.rows.len() {if batch.rows[index].failed {continue;}layout.copy_auxiliary_base(py,batch,index,group,&handle.state_slots()[index],restore)?;}
            }Ok(())
        })
    }

    fn finish_accepted_auxiliary(&self,py:Python<'_>,invocation:&Py<NativeNumericalInvocation>,
        batch:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>,width:usize)->PyResult<()> {
        let rows=invocation.borrow(py).execution()?.scope().with_batch(|batch| {
            if batch.verify_proposal {return Err(PyRuntimeError::new_err("verifier did not commit its actual accepted path"));}
            Ok(batch.rows.iter().map(|row|(row.begin,if row.failed {0}else{row.count},row.failed)).collect::<Vec<_>>())
        })?;
        let reqs=batch.getattr("reqs")?.extract::<Vec<Py<PyAny>>>()?;
        let tokens=result.getattr("next_token_ids")?.call_method1("reshape",(rows.len(),width))?;
        let hidden=result.getattr("logits_output")?.getattr("hidden_states")?;
        let mut last_outputs=Vec::new();
        for (driver,runner,layout) in &self.auxiliary {
            let group=driver.borrow(py).state_group.clone();
            if group.is_some() {
                if hidden.is_none() {return Err(PyValueError::new_err("accepted auxiliary recurrence requires actual target hidden rows"));}
                let hidden=hidden.call_method1("reshape",(rows.len(),width,-1))?;
                let handle=invocation.borrow(py);
                handle.execution()?.scope().with_batch(|batch| {
                    for index in 0..rows.len() {if rows[index].2 {continue;}layout.borrow(py).copy_auxiliary_base(py,batch,index,group.as_ref().unwrap(),&handle.state_slots()[index],true)?;}
                    Ok(())
                })?;drop(handle);
                for (index,(base,count,failed)) in rows.iter().copied().enumerate() {
                    if failed {last_outputs.push(py.None());continue;}
                    let mut last=None;
                    for offset in 0..count {
                        let options=PyDict::new(py);options.set_item("token_id",tokens.get_item((index,offset))?)?;
                        options.set_item("target_hidden",hidden.get_item((index,offset))?)?;
                        options.set_item("base_end",checked_end(base,offset)?)?;
                        let forward=self.build_step.bind(py).call((runner.bind(py),batch,reqs[index].bind(py)),Some(&options))?;
                        let output=runner.bind(py).call_method1("forward",(forward,))?.getattr("logits_output")?.unbind();
                        self.capture_auxiliary_endpoint(py,invocation,layout,index,checked_end(base,offset+1)?)?;
                        last=Some(output);
                    }
                    last_outputs.push(last.ok_or_else(authority_changed)?);
                }
            }else {
                for (index,(base,count,failed)) in rows.iter().copied().enumerate() {if failed {continue;}for offset in 1..=count {
                    self.capture_auxiliary_endpoint(py,invocation,layout,index,checked_end(base,offset)?)?;
                }}
            }
        }
        if !last_outputs.is_empty() {self.finish_logits.bind(py).call1((batch,result,last_outputs))?;}
        let handle=invocation.borrow(py);
        handle.execution()?.scope().with_batch(|batch| {
            if batch.rows.iter().any(|row|!row.failed && !row.state.resources.lock().forward.pending_checkpoints.is_empty()) {
                return Err(PyRuntimeError::new_err("auxiliary checkpoint fields remain incomplete"));
            }Ok(())
        })
    }

    fn capture_auxiliary_endpoint(&self,py:Python<'_>,invocation:&Py<NativeNumericalInvocation>,
        layout:&Py<NativeNumericalLayout>,index:usize,end:usize)->PyResult<()> {
        let handle=invocation.borrow(py);
        handle.execution()?.scope().with_batch(|batch| {
            let Some((_,_,anchor))=batch.checkpoint_plan()?.into_iter().find(|(row,point,_)|*row==index && *point==end) else{return Ok(());};
            let sources=layout.borrow(py).sources(py,batch,index,end,&handle.state_slots()[index])?;
            let request=NativePreparedRequest{state:batch.rows[index].state.clone()};
            checkpoint::capture(batch,py,&request,end,sources,anchor,None,None)?;Ok(())
        })
    }
}

impl NativeNumericalInvocation {
    pub(super) fn commit_verified_owned(&mut self,py:Python<'_>,bases:Vec<usize>,counts:Vec<usize>,
        paths:Vec<Vec<usize>>,width:usize,scratch_rows:Vec<usize>)->PyResult<()> {
        let scope=self.execution()?.scope().clone();
        scope.with_batch(|batch| {
            batch.accept_verified(bases,counts,paths,width)?;
            let plan=batch.checkpoint_plan()?;
            let target=self.target_layout.as_ref().ok_or_else(||PyRuntimeError::new_err("verify requires its startup target layout"))?.borrow(py);
            let mut scratch=if let Some(layout)=&self.verifier_layout {layout.borrow(py).accepted_sources(py,batch,&scratch_rows)?}
                else {plan.iter().map(|(index,end,_)|(*index,*end,Vec::new())).collect()};
            if scratch.len()!=plan.len() {return Err(authority_changed());}
            for ((index,end,sources),(_,_,anchor)) in scratch.iter_mut().zip(plan) {
                let mut selected=target.sources(py,batch,*index,*end,&self.state_slots()[*index])?.into_iter().collect::<BTreeMap<_,_>>();
                for (name,source) in std::mem::take(sources) {selected.insert(name,source);}
                let request=NativePreparedRequest{state:batch.rows[*index].state.clone()};
                if !selected.is_empty() {checkpoint::capture(batch,py,&request,*end,selected.into_iter().collect(),anchor,None,None)?;}
            }
            Ok(())
        }).map_err(|error|scope.record_failure(error))?;
        self.capture_verified_outputs(py)?;
        self.capture_accepted_token_outputs(py)?;
        self.scratch_rows=scratch_rows;Ok(())
    }
}
