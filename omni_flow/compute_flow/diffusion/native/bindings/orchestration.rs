//! Immutable Compute plan projection. Native scheduler and resource owners
//! remain the only mutable admission / physical completion authorities.
use pyo3::{prelude::*,types::{PyDict,PyTuple}};
use std::collections::HashMap;
pyo3::create_exception!(omni_flow_data_flow_v2_native,NativeOrchestrationError,pyo3::exceptions::PyRuntimeError);
fn error(message:&str)->PyErr {NativeOrchestrationError::new_err(message.to_owned())}
pub(crate) fn executor_abort_calls(py:Python<'_>,bindings:&Bound<'_,PyDict>,generation:Py<PyAny>)
    ->PyResult<Vec<omni_native_runtime::bindings::work_group::Call>> {
    use omni_native_runtime::bindings::work_group::Call;
    let args=PyTuple::new(py,[generation])?.unbind();
    bindings.values().iter().map(|binding|Ok(Call::with_args(
        binding.getattr("executor")?.getattr("abort")?.unbind(),args.clone_ref(py),None))).collect()
}
#[pyfunction]
fn start_executor_abort(py:Python<'_>,group:&omni_native_runtime::bindings::work_group::Group,
    bindings:&Bound<'_,PyDict>,generation:Py<PyAny>,event_loop:Py<PyAny>)
    ->PyResult<omni_native_runtime::bindings::work_group::Work> {
    group.start_bound_calls(py,executor_abort_calls(py,bindings,generation)?,event_loop)
}
#[pyfunction]
#[pyo3(signature=(group,entries,bindings,abort,reason,started,prior,unknown,settled,event_loop))]
fn start_orchestrator_close(py:Python<'_>,group:&omni_native_runtime::bindings::work_group::Group,
    entries:&crate::owned_values::Owner,bindings:&Bound<'_,PyDict>,
    abort:Py<PyAny>,reason:Py<PyAny>,started:bool,prior:Option<&omni_native_runtime::bindings::work_group::Work>,
    unknown:Vec<Py<PyAny>>,settled:Vec<Py<PyAny>>,event_loop:Py<PyAny>)
    ->PyResult<omni_native_runtime::bindings::work_group::Work> {
    use omni_native_runtime::bindings::work_group::Call;
    let kwargs=PyDict::new(py);kwargs.set_item("reason",reason)?;let kwargs=kwargs.unbind();
    let entries=entries.snapshot();
    let mut chains=Vec::with_capacity(entries.len());
    for entry in entries {
        let entry=entry.extract::<PyRef<'_,crate::orchestrated_request::Request>>(py)?;
        let generation=entry.request(py)?.getattr(py,"request_generation")?;
        chains.push(vec![
            (true,Call::with_args(abort.clone_ref(py),PyTuple::new(py,[generation])?.unbind(),Some(kwargs.clone_ref(py)))),
            (false,Call::new(entry.transport(py)?.getattr(py,"disconnect")?)),
        ]);
    }
    let mut after=Vec::new();
    if started || prior.is_some() {
        for binding in bindings.values().iter().rev() {
            after.push(vec![(true,Call::new(binding.getattr("executor")?.getattr("stop")?.unbind()))]);
        }
    }
    group.cleanup_bound_chains(py,prior,chains,unknown,settled,event_loop,after)
}
/// One executor binding contract; callers supply their actual exception/enum
/// types rather than resolving Python package identities inside Rust.
#[pyfunction]
fn validate_executor_plan_native(py:Python<'_>,plan:&Bound<'_,PyAny>,domain:&Bound<'_,PyAny>,
    handles:&Bound<'_,PyTuple>,contract:&Bound<'_,PyTuple>)->PyResult<()> {
    let fail=|kind:usize,message:String|->PyErr {
        match contract.get_item(kind).and_then(|class|class.call1((message,))) {
            Ok(value)=>PyErr::from_value(value),Err(error)=>error,
        }
    };
    if !plan.getattr("execution_domain_id")?.eq(domain.getattr("domain_id")?)? {
        return Err(fail(0,"forward plan targets another domain".into()));
    }
    if !plan.getattr("execution_domain_digest")?.eq(domain.getattr("digest")?)? {
        return Err(fail(0,"forward plan domain digest mismatch".into()));
    }
    let mut available=HashMap::new();
    for component in domain.getattr("component_refs")?.try_iter()? {
        let component=component?;available.insert(component.getattr("component_id")?.extract::<String>()?,component);
    }
    let operation=plan.getattr("operation")?;let mut expected=HashMap::new();
    for id in operation.getattr("component_ids")?.try_iter()? {
        let id=id?.extract::<String>()?;
        expected.insert(id.clone(),available.get(&id).ok_or_else(||pyo3::exceptions::PyKeyError::new_err(id))?.clone());
    }
    let mut actual=HashMap::new();
    for handle in plan.getattr("component_handles")?.try_iter()? {
        let handle=handle?;let id=handle.getattr("component_id")?.extract::<String>()?;
        if actual.insert(id,handle).is_some() {return Err(fail(1,"component handles contain duplicate component_id".into()));}
    }
    if actual.len()!=expected.len() || actual.keys().any(|id|!expected.contains_key(id)) {
        return Err(fail(1,"component handle set does not match binding".into()));
    }
    // Preserve caller order for diagnostics when more than one handle is bad.
    for handle in plan.getattr("component_handles")?.try_iter()? {
        let handle=handle?;let id=handle.getattr("component_id")?.extract::<String>()?;
        let quoted=pyo3::types::PyString::new(py,&id).repr()?.to_string();
        if !handle.getattr("state")?.is(&contract.get_item(3)?) {
            return Err(fail(1,format!("component {quoted} is not ready")));
        }
        if !handle.getattr("component_ref")?.eq(&expected[&id])? {
            return Err(fail(1,format!("component {quoted} identity does not match binding")));
        }
    }
    let mut bound=HashMap::new();
    for handle in handles.iter() {bound.insert(handle.getattr("component_id")?.extract::<String>()?,handle);}
    for handle in plan.getattr("component_handles")?.try_iter()? {
        let handle=handle?;let id=handle.getattr("component_id")?.extract::<String>()?;
        let original=bound.get(&id).ok_or_else(||pyo3::exceptions::PyKeyError::new_err(id))?;
        if !original.getattr("digest")?.eq(handle.getattr("digest")?)? {
            return Err(fail(0,"forward plan component handle mismatch".into()));
        }
    }
    let manifest=domain.getattr("capabilities")?;let mut capabilities=HashMap::new();
    for pair in manifest.getattr("capabilities")?.try_iter()? {
        let pair=pair?;capabilities.insert(pair.get_item(0)?.extract::<String>()?,pair.get_item(1)?);
    }
    let mut failures=Vec::new();let mut count=0;
    for name in operation.getattr("required_capabilities")?.try_iter()? {
        let name=name?.extract::<String>()?;count+=1;
        match capabilities.get(&name) {
            None=>failures.push(format!("{name}: not declared")),
            Some(result) if !result.getattr("status")?.is(&contract.get_item(4)?)=>{
                failures.push(format!("{name}: {} ({})",result.getattr("status")?.getattr("value")?.extract::<String>()?,result.getattr("reason")?.extract::<String>()?));
            },_=>{}
        }
    }
    if count==0 {return Err(pyo3::exceptions::PyValueError::new_err("at least one required capability must be provided"));}
    if !failures.is_empty() {return Err(fail(2,format!("capability requirements failed for {}: {}",
        manifest.getattr("name")?.extract::<String>()?,failures.join("; "))));}
    Ok(())
}
pub(crate) fn compute_fence<'py>(py:Python<'py>,fence_type:&Bound<'py,PyAny>,
    namespace:&str,prefix:&str,part:String,producer:&str)->PyResult<Bound<'py,PyAny>> {
    let digest=py.allow_threads(||omni_flow_diffusion_v2::identity::digest(namespace,
        serde_json::json!(["tuple",[["str",part]]])));
    let kwargs=PyDict::new(py);kwargs.set_item("producer",producer)?;
    fence_type.call((format!("{prefix}{digest}"),),Some(&kwargs))
}
/// Project the business batch using the existing physical batch owner. Tokens
/// are borrowed boundary objects; no cancellation or membership state is copied.
fn select_compute_batch(py:Python<'_>,plans:&Bound<'_,PyTuple>,tokens:&Bound<'_,PyTuple>,
    owner:&crate::batch_lifecycle::Owner)->PyResult<(Py<PyTuple>,Py<PyTuple>)> {
    let mut by_generation=HashMap::new();
    for token in tokens.iter() {
        let generation=token.getattr("request_generation")?.getattr("digest")?.extract::<String>()?;
        if by_generation.insert(generation,token).is_some() {
            return Err(error("abort tokens contain duplicate request generations"));
        }
    }
    let mut active=Vec::new();let mut aborted=Vec::new();
    for plan in plans.iter() {
        let generation=plan.getattr("request_generation")?;
        let digest=generation.getattr("digest")?.extract::<String>()?;
        let token=by_generation.remove(&digest).ok_or_else(||error("abort tokens do not exactly cover the physical batch"))?;
        let native=token.getattr("_native")?;
        let abort=native.extract::<PyRef<'_,crate::abort_state::Abort>>()?;
        let requested=abort.state.lock().request.is_some();
        if requested || owner.is_aborted(&digest) {
            aborted.push(generation);
        } else {active.push(plan);}
    }
    if !by_generation.is_empty() {return Err(error("abort tokens do not exactly cover the physical batch"));}
    Ok((PyTuple::new(py,active)?.unbind(),PyTuple::new(py,aborted)?.unbind()))
}

/// Construct the immutable numerical boundary before admission, so a failing
/// DTO constructor cannot leave accepted work without a physical completion.
#[pyfunction]
fn prepare_compute_batch(py:Python<'_>,plan:&Bound<'_,PyAny>,tokens:&Bound<'_,PyTuple>,
    owner:&crate::batch_lifecycle::Owner,batch_type:&Bound<'_,PyAny>)->PyResult<(u64,Py<PyAny>)> {
    let plans=plan.getattr("plans")?;
    let (active,_)=select_compute_batch(py,plans.downcast::<PyTuple>()?,tokens,owner)?;
    let id=plan.getattr("batch_id")?.extract::<String>()?;
    let generations=plans.try_iter()?.map(|item|item?.getattr("request_generation")?
        .getattr("digest")?.extract::<String>()).collect::<PyResult<Vec<_>>>()?;
    let active_batch=if active.bind(py).is_empty() {py.None()} else {
        batch_type.call1((format!("{id}:active"),active))?.unbind()
    };
    let ticket=owner.begin(id,generations)?;
    Ok((ticket,active_batch))
}

/// Numerical output crosses back once. Keep legacy immutable DTOs at this
/// boundary, but perform coverage, cancellation and result assembly here.
#[pyfunction]
fn finish_compute_batch(py:Python<'_>,plan:&Bound<'_,PyAny>,active:&Bound<'_,PyTuple>,
    tokens:&Bound<'_,PyTuple>,owner:&crate::batch_lifecycle::Owner,
    output:&Bound<'_,PyAny>,types:&Bound<'_,PyTuple>,ticket:u64)->PyResult<Py<PyAny>> {
    let id=plan.getattr("batch_id")?.extract::<String>()?;
    let result=assemble_compute_batch(py,plan,active,tokens,owner,output,types);
    let primary=result.as_ref().err().map(|error|error.value(py).clone().unbind());
    // Classification and notification remain with the original physical owner,
    // including failed validation and Unknown errors from boundary objects.
    owner.complete(py,&id,ticket,primary)?;
    result
}

fn assemble_compute_batch(py:Python<'_>,plan:&Bound<'_,PyAny>,active:&Bound<'_,PyTuple>,
    tokens:&Bound<'_,PyTuple>,owner:&crate::batch_lifecycle::Owner,
    output:&Bound<'_,PyAny>,types:&Bound<'_,PyTuple>)->PyResult<Py<PyAny>> {
    use pyo3::types::PySet;
    if !output.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
        return Err(error("model batch forward must return a mapping"));
    }
    let expected=PySet::empty(py)?;
    for item in active.iter() {expected.add(item.getattr("plan_id")?)?;}
    let actual=PySet::empty(py)?;
    for key in output.try_iter()? {actual.add(key?)?;}
    if !actual.eq(&expected)? {return Err(error("model batch forward returned the wrong plan IDs"));}
    let plans=plan.getattr("plans")?;
    let (live,aborted)=select_compute_batch(py,plans.downcast::<PyTuple>()?,tokens,owner)?;
    let row_type=types.get_item(0)?;let result_type=types.get_item(1)?;
    let batch_type=types.get_item(2)?;let fence_type=types.get_item(3)?;
    let params_type=types.get_item(4)?;
    let artifact_type=types.get_item(5)?;
    let fence=|namespace:&str,prefix:&str,digest:Bound<'_,PyAny>|->PyResult<Bound<'_,PyAny>> {
        compute_fence(py,&fence_type,namespace,prefix,digest.extract()?,"sglang.external_forward")
    };
    let mut completed=Vec::new();
    for request in live.bind(py).iter() {
        let id=request.getattr("plan_id")?;
        // Abort membership can retire on another physical batch; never admit a
        // request which was omitted from this numerical invocation.
        if !expected.contains(&id)? {continue;}
        let values=output.get_item(&id)?.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let rows=request.getattr("rows")?;
        if values.len()!=rows.len()? {return Err(error("model batch forward returned the wrong row count"));}
        let mut result_rows=Vec::new();
        for (row,values) in rows.try_iter()?.zip(values) {
            let values=PyTuple::new(py,values.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
            result_rows.push(row_type.call1((row?.getattr("row_key")?,values))?);
        }
        let metadata=PyDict::new(py);metadata.set_item("physical_rows",result_rows.len())?;
        let result=result_type.call1((id,PyTuple::new(py,result_rows)?,
            fence("diffusion-v2/sglang-forward-fence","sglang-forward:",request.getattr("digest")?)?,
            params_type.call1((metadata,))?))?;
        completed.push(result);
    }
    // Preserve initially omitted requests even if another batch retired the
    // shared generation's abort marker during computation.
    let mut all_aborted=Vec::new();
    for request in plans.try_iter()? {
        let request=request?;let generation=request.getattr("request_generation")?;
        if !expected.contains(request.getattr("plan_id")?)? {
            all_aborted.push(generation);
        }
    }
    let active_generations=PySet::empty(py)?;
    for request in active.iter() {active_generations.add(request.getattr("request_generation")?.getattr("digest")?)?;}
    for generation in aborted.bind(py).iter() {
        if active_generations.contains(generation.getattr("digest")?)? {all_aborted.push(generation);}
    }
    let metadata=PyDict::new(py);metadata.set_item("request_count",plans.len()?)?;
    metadata.set_item("completed_requests",completed.len())?;metadata.set_item("aborted_requests",all_aborted.len())?;
    let result=batch_type.call1((plan.getattr("batch_id")?,
        PyTuple::new(py,completed)?,PyTuple::new(py,all_aborted)?,
        fence("diffusion-v2/sglang-batch-fence","sglang-batch:",plan.getattr("digest")?)?,
        params_type.call1((metadata,))?))?;
    validate_batched_forward_result_native(py,plan,&result,&artifact_type)?;
    Ok(result.unbind())
}
/// Validate the immutable physical batch without adding an admission owner.
/// Python DTO equality/hash semantics are retained for physical row identities.
#[pyfunction]
fn validate_forward_batch_native(py:Python<'_>,plans:&Bound<'_,PyTuple>,plan_type:&Bound<'_,PyAny>)->PyResult<()> {
    use pyo3::types::PySet;
    if plans.is_empty() {return Err(error("batched forward plan requires BackboneForwardPlan entries"))}
    for plan in plans.iter() {
        if !plan.is_instance(plan_type)? {return Err(error("batched forward plan requires BackboneForwardPlan entries"))}
    }
    let ids=PySet::empty(py)?;
    let generations=PySet::empty(py)?;
    for plan in plans.iter() {
        ids.add(plan.getattr("plan_id")?)?;
        generations.add(plan.getattr("request_generation")?.getattr("digest")?)?;
    }
    if ids.len()!=plans.len() {return Err(error("batched forward plan IDs must be unique"))}
    if generations.len()!=plans.len() {return Err(error("batched forward may contain each request generation only once"))}
    let anchor=plans.get_item(0)?;
    let components=|plan:&Bound<'_,PyAny>|->PyResult<Py<PyTuple>> {
        let values=plan.getattr("component_handles")?.try_iter()?
            .map(|item|item?.getattr("digest")).collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py,values)?.unbind())
    };
    let anchor_components=components(&anchor)?;
    for plan in plans.iter().skip(1) {
        if !plan.getattr("operation")?.getattr("digest")?.eq(anchor.getattr("operation")?.getattr("digest")?)? {
            return Err(error("batched forward operations must have the same ABI"))
        }
        if !plan.getattr("execution_domain_id")?.eq(anchor.getattr("execution_domain_id")?)?
            || !plan.getattr("execution_domain_digest")?.eq(anchor.getattr("execution_domain_digest")?)? {
            return Err(error("batched forward plans must target the same execution domain"))
        }
        if !components(&plan)?.bind(py).eq(anchor_components.bind(py))? {
            return Err(error("batched forward plans must bind the same components"))
        }
        if !plan.getattr("collective_signature")?.eq(anchor.getattr("collective_signature")?)? {
            return Err(error("batched forward plans must share a collective signature"))
        }
    }
    let rows=PySet::empty(py)?;
    let mut count=0usize;
    for plan in plans.iter() {for row in plan.getattr("rows")?.try_iter()? {
        rows.add(row?.getattr("row_key")?)?;
        count+=1;
    }}
    if rows.len()!=count {return Err(error("batched forward contains duplicate physical row identities"))}
    if count.into_pyobject(py)?.gt(anchor.getattr("operation")?.getattr("batch")?.getattr("max_rows")?)? {
        return Err(error("batched forward exceeds operation max_rows"))
    }
    Ok(())
}
pub(crate) fn forward_result(py:Python<'_>,plan:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>,artifact_type:&Bound<'_,PyAny>)->PyResult<()> {
    use pyo3::types::{PySet,PyList,PyString};
    if !result.getattr("plan_id")?.eq(plan.getattr("plan_id")?)? {return Err(error("forward result plan_id mismatch"))}
    let keys=|rows:Bound<'_,PyAny>|->PyResult<Bound<'_,PySet>> {
        let set=PySet::empty(py)?;
        for row in rows.try_iter()? {set.add(row?.getattr("row_key")?)?;} Ok(set)
    };
    if !keys(plan.getattr("rows")?)?.eq(keys(result.getattr("rows")?)?)? {return Err(error("forward result row set mismatch"))}
    let mut declared=HashMap::new();let mut required=std::collections::BTreeSet::new();
    for spec in plan.getattr("operation")?.getattr("outputs")?.try_iter()? {
        let spec=spec?;let name=spec.getattr("name")?.extract::<String>()?;
        if !spec.getattr("optional")?.extract::<bool>()? {required.insert(name.clone());}
        declared.insert(name,spec);
    }
    for row in result.getattr("rows")?.try_iter()? {
        let mut actual=HashMap::new();
        for value in row?.getattr("outputs")?.try_iter()? {
            let value=value?;
            if !value.is_instance(artifact_type)? {return Err(error("row outputs must contain ArtifactValue"))}
            let spec=value.getattr("spec")?;let name=spec.getattr("name")?.extract::<String>()?;
            if actual.insert(name,spec).is_some() {return Err(error("row outputs contains duplicate artifact names"))}
        }
        let missing=required.iter().filter(|name|!actual.contains_key(*name)).collect::<Vec<_>>();
        if !missing.is_empty() {return Err(error(&format!("row outputs missing ports: {}",PyList::new(py,missing)?.repr()?)))}
        let mut unknown=actual.keys().filter(|name|!declared.contains_key(*name)).collect::<Vec<_>>();unknown.sort();
        if !unknown.is_empty() {return Err(error(&format!("row outputs has unknown ports: {}",PyList::new(py,unknown)?.repr()?)))}
        for (name,spec) in actual {
            for field in ["kind","shape","dtype","layout","metadata"] {
                if !declared[&name].getattr(field)?.eq(spec.getattr(field)?)? {
                    return Err(error(&format!("row outputs port {} has incompatible ABI",PyString::new(py,&name).repr()?)))
                }
            }
        }
    } Ok(())
}
#[pyfunction]
fn validate_forward_result_native(py:Python<'_>,plan:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>,artifact_type:&Bound<'_,PyAny>)->PyResult<()> {
    forward_result(py,plan,result,artifact_type)
}
#[pyfunction]
pub(crate) fn validate_batched_forward_result_native(py:Python<'_>,plan:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>,artifact_type:&Bound<'_,PyAny>)->PyResult<()> {
    if !result.getattr("batch_id")?.eq(plan.getattr("batch_id")?)? {return Err(error("batched forward result batch_id mismatch"))}
    let mut plans=Vec::new();let mut identities=Vec::new();
    for item in plan.getattr("plans")?.try_iter()? {
        let item=item?;let id=item.getattr("plan_id")?.extract::<String>()?;
        let generation=item.getattr("request_generation")?.getattr("digest")?.extract::<String>()?;
        identities.push((id,generation));plans.push(item);
    }
    let mut aborted=Vec::new();
    for item in result.getattr("aborted")?.try_iter()? {aborted.push(item?.getattr("digest")?.extract::<String>()?);}
    let mut ids=Vec::new();let mut results=Vec::new();
    for item in result.getattr("results")?.try_iter()? {
        let item=item?;let id=item.getattr("plan_id")?.extract::<String>()?;
        ids.push(id);results.push(item);
    }
    let routes=omni_flow_diffusion_v2::batch_lifecycle::route_results(&identities,&ids,&aborted).map_err(|e|error(&e))?;
    for (plan,route) in plans.iter().zip(routes) {if let Some(index)=route {forward_result(py,plan,&results[index],artifact_type)?;}}
    Ok(())
}
#[pyfunction]
fn stream_has_live_peer(py:Python<'_>,entries:&crate::owned_values::Owner,generation:&str)->PyResult<bool> {
    for entry in entries.snapshot_except(generation) {
        if entry.extract::<PyRef<'_,crate::orchestrated_request::Request>>(py)?.active_program(py)?.is_some() {
            return Ok(true)
        }
    }
    Ok(false)
}
#[pyfunction]
fn stream_should_handoff(py:Python<'_>,target:PyRef<'_,crate::orchestrated_request::Request>,
    entries:&crate::owned_values::Owner,generation:&str)->PyResult<bool> {
    if target.active_program(py)?.is_none() {return Ok(true)}
    let buffer=target.transport(py)?.getattr(py,"buffer")?.getattr(py,"_native")?;
    if buffer.extract::<PyRef<'_,crate::output_buffer::Output>>(py)?.retained_frames()>0 {return Ok(true)}
    stream_has_live_peer(py,entries,generation)
}
#[pyfunction]
fn plan_local_work_wait(py:Python<'_>,target:PyRef<'_,crate::orchestrated_request::Request>,entries:&crate::owned_values::Owner,now:u64)->PyResult<(bool,Option<f64>)> {
    if target.active_program(py)?.is_none() {return Ok((false,None))}
    let mut pending=false;let mut deadline:Option<u64>=None;
    for entry in entries.snapshot() {
        let (status,expires)=entry.extract::<PyRef<'_,crate::orchestrated_request::Request>>(py)?.local_wait_row(py)?;
        match status {"ready"=>return Ok((false,None)),"pending"=>pending=true,_=>{}}
        if let Some(expires)=expires {deadline=Some(deadline.map_or(expires,|prior|prior.min(expires)));}
    }
    Ok((pending,deadline.map(|expires|expires.saturating_sub(now) as f64/1_000_000_000.0)))
}
#[pyfunction]
fn orchestrator_work_wait(py:Python<'_>,target:PyRef<'_,Request>,entries:&crate::owned_values::Owner,
    group:&omni_native_runtime::bindings::work_group::Group,now:u64)->PyResult<Option<(u64,Option<f64>)>> {
    // Capture before checking readiness so a submission cannot be lost between
    // the scan and installation of the original WorkGroup change receipt.
    let revision=group.revision()?;
    let (wait,timeout)=plan_local_work_wait(py,target,entries,now)?;
    if !wait {return Ok(None)}
    // Do not create a CompletionPort for a ready request. The SDK only adapts
    // the existing group observer when there is actual waiting to perform.
    Ok(Some((revision,timeout)))
}
#[pyfunction]
fn validate_orchestrator_capacity(py:Python<'_>,entries:&crate::owned_values::Owner,capacity:usize)->PyResult<()> {
    let entries=requests(py,entries)?;
    let mut active=0;
    for entry in entries {if entry.borrow(py).active_program(py)?.is_some() {active+=1;}}
    if active>=capacity {return Err(error("max_inflight_requests exceeded"))} Ok(())
}
#[pyfunction]
fn validate_program_bindings(program:&Bound<'_,PyAny>,bindings:&Bound<'_,PyDict>)->PyResult<()> {
    let mut domains=HashMap::new();
    for domain in program.getattr("execution_domains")?.try_iter()? {
        let domain=domain?;
        domains.insert(domain.getattr("domain_id")?.extract::<String>()?,domain);
    }
    let mut missing=Vec::new();
    for id in domains.keys() {if !bindings.contains(id)? {missing.push(id.clone());}}
    missing.sort();
    if !missing.is_empty() {
        let names=pyo3::types::PyList::new(program.py(),missing)?.repr()?;
        return Err(error(&format!("program references unavailable execution domains: {names}")))
    }
    let mut mismatched=Vec::new();
    for (id,domain) in domains {
        let binding=bindings.get_item(&id)?.ok_or_else(||pyo3::exceptions::PyKeyError::new_err(id.clone()))?;
        if !binding.getattr("domain")?.eq(domain)? {
            mismatched.push(id);
        }
    }
    mismatched.sort();
    if !mismatched.is_empty() {
        let names=pyo3::types::PyList::new(program.py(),mismatched)?.repr()?;
        return Err(error(&format!("program execution domain differs from ready binding: {names}")))
    }
    Ok(())
}
#[pyfunction]
fn validate_domain_inflight(py:Python<'_>,entries:&crate::owned_values::Owner,program:&Bound<'_,PyAny>)->PyResult<()> {
    let entries=requests(py,entries)?;
    let mut counts=HashMap::<String,usize>::new();
    for entry in entries {
        if let Some(active)=entry.borrow(py).active_program(py)? {
            let mut seen=std::collections::HashSet::new();
            for domain in active.bind(py).getattr("execution_domains")?.try_iter()? {
                seen.insert(domain?.getattr("domain_id")?.extract::<String>()?);
            }
            for id in seen {*counts.entry(id).or_default()+=1;}
        }
    }
    for domain in program.getattr("execution_domains")?.try_iter()? {
        let domain=domain?;let id=domain.getattr("domain_id")?.extract::<String>()?;
        let limit=domain.getattr("batch")?.getattr("max_inflight_requests")?.extract::<usize>()?;
        if counts.get(&id).copied().unwrap_or(0)>=limit {
            return Err(error(&format!("execution domain {} max_inflight_requests exceeded",pyo3::types::PyString::new(py,&id).repr()?)))
        }
    } Ok(())
}
#[pyfunction]
#[pyo3(signature=(entries,capacity,now))]
fn plan_orchestrator_admission(py:Python<'_>,entries:&crate::owned_values::Owner,capacity:Option<usize>,now:u64)->PyResult<Vec<(Py<crate::orchestrated_request::Request>,&'static str)>> {
    let entries=entries.snapshot().into_iter().map(|entry|entry.extract::<Py<crate::orchestrated_request::Request>>(py)).collect::<PyResult<Vec<_>>>()?;
    let mut rows=Vec::with_capacity(entries.len());
    for entry in &entries {
        rows.push(entry.borrow(py).admission_row(py)?);
    }
    Ok(crate::resource_admission::plan_request_admission(py,rows,capacity,now)?.into_iter()
        .map(|(index,action)|(entries[index].clone_ref(py),action)).collect())
}
#[pyfunction]
fn has_pending_local_work(py:Python<'_>,entries:&crate::owned_values::Owner)->PyResult<bool> {
    for entry in entries.snapshot() {
        if entry.extract::<PyRef<'_,crate::orchestrated_request::Request>>(py)?.has_pending_local_work(py)? {return Ok(true)}
    }
    Ok(false)
}
#[pyfunction]
pub(crate) fn project_leaf_candidate(py:Python<'_>,request:&Bound<'_,PyAny>,invocation:&Bound<'_,PyAny>,
    binding:&Bound<'_,PyAny>,leaf:&Bound<'_,PyAny>,observed:u64,compatibility_type:&Bound<'_,PyAny>,
    candidate_type:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    let operation=invocation.getattr("context")?.getattr("operation")?;
    let domain=binding.getattr("domain")?;
    let batch=operation.getattr("batch")?;let domain_batch=domain.getattr("batch")?;
    let fusible=batch.getattr("fusible")?.extract::<bool>()?;
    let maximum=if fusible {domain_batch.getattr("max_request_batch_size")?.extract::<u64>()?}else{1};
    let rows=batch.getattr("max_rows")?.extract::<u64>()?.min(domain_batch.getattr("max_model_batch_rows")?.extract()?);
    let compatibility=compatibility_type.call1((operation.getattr("kind")?,operation.getattr("version")?,
        domain.getattr("digest")?,leaf.getattr("compatibility_fields")?))?;
    let kwargs=PyDict::new(py);
    kwargs.set_item("collective_signature",operation.getattr("parallel")?.getattr("collective_signature")?)?;
    kwargs.set_item("chunk_index",leaf.getattr("chunk_index")?)?;
    kwargs.set_item("priority",request.getattr("priority")?)?;
    kwargs.set_item("deadline_ns",request.getattr("deadline_ns")?)?;
    kwargs.set_item("enqueued_ns",observed)?;kwargs.set_item("fusible",fusible)?;
    kwargs.set_item("max_fused_requests",maximum)?;kwargs.set_item("max_fused_rows",rows)?;
    kwargs.set_item("max_fused_tokens",domain_batch.getattr("max_total_tokens")?)?;
    Ok(candidate_type.call((request.getattr("request_generation")?,invocation.getattr("invocation_id")?,
        compatibility,leaf.getattr("scheduler_rows")?,leaf.getattr("demand")?),Some(&kwargs))?.unbind())
}
#[pyfunction]
fn project_forward_plan(py:Python<'_>,request:&Bound<'_,PyAny>,invocation:&Bound<'_,PyAny>,
    binding:&Bound<'_,PyAny>,leaf:&Bound<'_,PyAny>,plan_type:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    let operation=invocation.getattr("context")?.getattr("operation")?;
    if operation.getattr("execution_domain_id")?.is_none() {return Err(error("local operation cannot produce a forward plan"))}
    let mut handles=HashMap::new();
    for handle in binding.getattr("component_handles")?.try_iter()? {
        let handle=handle?;handles.insert(handle.getattr("component_id")?.extract::<String>()?,handle);
    }
    let mut selected=Vec::new();
    for id in operation.getattr("component_ids")?.try_iter()? {
        selected.push(handles.get(&id?.extract::<String>()?).ok_or_else(||error("operation references an unbound component"))?.clone());
    }
    let domain=binding.getattr("domain")?;
    let id=format!("diffusion-plan:{}",invocation.getattr("invocation_id")?.extract::<String>()?);
    Ok(plan_type.call1((id,request.getattr("request_generation")?,&operation,
        domain.getattr("domain_id")?,domain.getattr("digest")?,PyTuple::new(py,selected)?,
        leaf.getattr("forward_rows")?,operation.getattr("parallel")?.getattr("collective_signature")?))?.unbind())
}
/// Assemble the scheduler's selected request work without re-entering Python
/// per-request orchestration. Numerical forward remains the business executor.
#[pyfunction]
fn project_forward_batch(py:Python<'_>,entries:Vec<Py<crate::orchestrated_request::Request>>,
    bindings:&Bound<'_,PyAny>,digest:String,plan_type:&Bound<'_,PyAny>,batch_type:&Bound<'_,PyAny>)
    ->PyResult<(Py<PyTuple>,Py<PyAny>)> {
    let mut invocations=Vec::with_capacity(entries.len());
    let mut plans=Vec::with_capacity(entries.len());
    for entry in entries {
        let (request,invocation,leaf)=entry.borrow(py).dispatch_input(py)?;
        let domain=invocation.getattr(py,"context")?.getattr(py,"operation")?.getattr(py,"execution_domain_id")?;
        if domain.bind(py).is_none() {return Err(error("local operation cannot produce a forward plan"))}
        let binding=bindings.get_item(domain)?;
        plans.push(project_forward_plan(py,request.bind(py),invocation.bind(py),&binding,leaf.bind(py),plan_type)?);
        invocations.push(invocation);
    }
    let batch=batch_type.call1((format!("diffusion-batch:{digest}"),PyTuple::new(py,plans)?))?.unbind();
    Ok((PyTuple::new(py,invocations)?.unbind(),batch))
}
/// Dispatch returned work directly to original request/lifecycle owners. Only
/// result and output projections invoke business Python; there is no Python
/// framework callback for routing, abort progression or cursor completion.
#[pyfunction]
fn apply_forward_batch_results(py:Python<'_>,entries:Vec<Py<crate::orchestrated_request::Request>>,
    invocations:Vec<Py<PyAny>>,plans:Vec<Py<PyAny>>,result:&Bound<'_,PyAny>,now:u64,
    consume:&Bound<'_,PyAny>,output:&Bound<'_,PyAny>,result_type:&Bound<'_,PyAny>,metadata:Py<PyAny>,
    scheduler:&crate::resource_scheduler::Scheduler,
    terminal_types:(Py<PyAny>,Py<pyo3::types::PyType>,Py<PyAny>,Py<PyAny>))
    ->PyResult<Vec<(Py<crate::orchestrated_request::Request>,Py<PyAny>)>> {
    if entries.len()!=plans.len() || entries.len()!=invocations.len() {
        return Err(error("batch request, invocation and plan counts differ"));
    }
    let mut identities=Vec::with_capacity(plans.len());
    for (entry,plan) in entries.iter().zip(&plans) {
        let generation=entry.borrow(py).request(py)?.getattr(py,"request_generation")?.getattr(py,"digest")?.extract::<String>(py)?;
        if generation!=plan.getattr(py,"request_generation")?.getattr(py,"digest")?.extract::<String>(py)? {
            return Err(error("batch plan belongs to another request"));
        }
        identities.push((plan.getattr(py,"plan_id")?.extract::<String>(py)?,generation));
    }
    let results=result.getattr("results")?.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let ids=results.iter().map(|item|item.getattr("plan_id")?.extract::<String>()).collect::<PyResult<Vec<_>>>()?;
    let aborted=result.getattr("aborted")?.try_iter()?.map(|item|item?.getattr("digest")?.extract::<String>()).collect::<PyResult<Vec<_>>>()?;
    let routes=omni_flow_diffusion_v2::batch_lifecycle::route_results(&identities,&ids,&aborted).map_err(|e|error(&e))?;
    let mut failures=Vec::new();
    for ((entry,invocation),route) in entries.into_iter().zip(invocations).zip(routes) {
        let request=entry.borrow(py);
        let managed=request.managed(py)?;
        let state=managed.getattr(py,"state")?;
        let Some(index)=route else {
            request.progress_terminal_native(py,now,&terminal_types,
                Some(("client".into(),"request aborted during batched leaf execution".into())),false)?;
            continue;
        };
        let applied=(||->PyResult<()> {
            let input=request.request(py)?;
            let operation=consume.call1((&input,&state,&invocation,&results[index]))?;
            if !operation.is_instance(result_type)? {return Err(error("adapter returned an invalid leaf result"));}
            let kwargs=PyDict::new(py);
            kwargs.set_item("next_sequence",request.output_sequence()?)?;
            kwargs.set_item("observed_ns",now)?;
            let frames=output.call((&input,&state,&invocation,&operation),Some(&kwargs))?
                .try_iter()?.map(|frame|frame.map(Bound::unbind)).collect::<PyResult<Vec<_>>>()?;
            request.complete_operation(py,invocation,operation.unbind(),frames,metadata.clone_ref(py))?;
            Ok(())
        })();
        if let Err(failure)=applied {
            if !failure.is_instance_of::<pyo3::exceptions::PyException>(py) {return Err(failure)}
            request.record_failure(py,failure.value(py),now,scheduler)?;
            failures.push((entry.clone_ref(py),failure.into_value(py).into_any()));
        }
    }
    Ok(failures)
}
#[pyfunction]
fn progress_orchestrator_terminals(py:Python<'_>,entries:&crate::owned_values::Owner,
    now:u64,final_frame:&Bound<'_,PyAny>,metadata:Py<PyAny>,
    scheduler:&crate::resource_scheduler::Scheduler,group:&omni_native_runtime::bindings::work_group::Group,
    terminal_types:(Py<PyAny>,Py<pyo3::types::PyType>,Py<PyAny>,Py<PyAny>))
    ->PyResult<(Vec<Py<PyAny>>,Vec<(Py<crate::orchestrated_request::Request>,Py<PyAny>)>)> {
    let mut events=Vec::new();let mut failures=Vec::new();
    for entry in requests(py,entries)? {
        let request=entry.borrow(py);
        match request.terminal_tick(py,now,final_frame,metadata.clone_ref(py),&terminal_types,group) {
            Ok(Some(event))=>events.push(event),Ok(None)=>{},
            Err(failure)=>{
                if !failure.is_instance_of::<pyo3::exceptions::PyException>(py) {return Err(failure)}
                request.record_failure(py,failure.value(py),now,scheduler)?;
                if let Some(event)=request.progress_terminal_native(py,now,&terminal_types,None,false)? {
                    request.publish_terminal_native(py,&event,group)?;
                    events.push(event);
                }
                failures.push((entry.clone_ref(py),failure.into_value(py).into_any()));
            }
        }
    }
    Ok((events,failures))
}
type Request=crate::orchestrated_request::Request;
/// Local output release only. MM IO is never submitted through this callback.
/// The resource ledger remains the sole ownership authority.
#[pyclass(name="NativeOutputResourceReleaser",frozen)]
struct OutputReleaser {
    resources:Py<crate::request_lifecycle::Resources>,sink:Py<PyAny>,released:Py<PyAny>,
    business:Option<(Py<PyAny>,Py<PyAny>)>,
}
#[pymethods]
impl OutputReleaser {
    #[new]
    #[pyo3(signature=(resources,sink,released,business=None))]
    fn new(resources:Py<crate::request_lifecycle::Resources>,sink:Py<PyAny>,released:Py<PyAny>,business:Option<(Py<PyAny>,Py<PyAny>)>)->Self {
        Self {resources,sink,released,business}
    }
    fn __call__(&self,py:Python<'_>,record:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        if let Some((callback,resources))=&self.business {return callback.call1(py,(resources,record))}
        if let Some(handle)=self.resources.borrow(py).retained(py,&record.getattr("resource_id")?.extract::<String>()?)? {
            let kwargs=PyDict::new(py);kwargs.set_item("reason","lifecycle_cleanup")?;
            self.sink.bind(py).call_method("release",(handle,),Some(&kwargs))?;
        }
        Ok(self.released.clone_ref(py))
    }
    fn __traverse__(&self,visit:pyo3::class::gc::PyVisit<'_>)->Result<(),pyo3::class::gc::PyTraverseError> {
        visit.call(&self.resources)?;visit.call(&self.sink)?;visit.call(&self.released)?;
        if let Some((callback,resources))=&self.business {visit.call(callback)?;visit.call(resources)?;}Ok(())
    }
}
type TerminalTypes=crate::orchestrated_request::TerminalTypes;
type Failures=Vec<(Py<Request>,Py<PyAny>)>;
type PrepareTimings=Vec<(String,String,f64,f64,f64,f64)>;
fn requests(py:Python<'_>,entries:&crate::owned_values::Owner)->PyResult<Vec<Py<Request>>> {
    entries.snapshot().into_iter().map(|entry|entry.extract::<Py<Request>>(py)).collect()
}
fn record_request_failure(py:Python<'_>,entry:&Py<Request>,failure:PyErr,now:u64,
    scheduler:&crate::resource_scheduler::Scheduler,failures:&mut Failures)->PyResult<()> {
    if !failure.is_instance_of::<pyo3::exceptions::PyException>(py) {return Err(failure)}
    entry.borrow(py).record_failure(py,failure.value(py),now,scheduler)?;
    failures.push((entry.clone_ref(py),failure.into_value(py).into_any()));Ok(())
}
/// Poll original physical receipts without waiting for a blocked allocator.
/// The original admission owner and cursor perform every state transition.
#[pyfunction]
#[pyo3(signature=(entries,capacity,now,bindings,scheduler,group,event_loop,callbacks,factories,metadata,terminal_types,profile,observer,binding_failure,local_sync=None))]
fn prepare_orchestrator_tick(py:Python<'_>,entries:&crate::owned_values::Owner,capacity:Option<usize>,now:u64,
    bindings:&Bound<'_,PyDict>,scheduler:&crate::resource_scheduler::Scheduler,
    group:&omni_native_runtime::bindings::work_group::Group,event_loop:Py<PyAny>,
    callbacks:(Py<PyAny>,Py<PyAny>,Py<PyAny>),factories:(Py<PyAny>,Py<PyAny>,Py<PyAny>),
    metadata:Py<PyAny>,terminal_types:TerminalTypes,profile:bool,observer:(Py<PyAny>,Py<PyAny>),binding_failure:Option<Py<PyAny>>,
    local_sync:Option<Py<PyAny>>)
    ->PyResult<(Failures,PrepareTimings,bool)> {
    let mut failures=Vec::new();let mut timings=Vec::new();
    for entry in requests(py,entries)? {
        let request=entry.borrow(py);
        match request.poll_deadline_drain(py) {
            Err(failure)=>record_request_failure(py,&entry,failure,now,scheduler,&mut failures)?,
            Ok(true) if request.active_program(py)?.is_some()=>{
                request.progress_terminal_native(py,now,&terminal_types,
                    Some(("deadline".into(),"request expired during deferred local prepare".into())),false)?;
            },_=>{}
        }
    }
    // Build all actions before invoking business projection, as before. A
    // callback may reenter other APIs; no registry/state lock spans callbacks.
    let actions=plan_orchestrator_admission(py,entries,capacity,now)?;
    let mut preparable=Vec::new();
    for (entry,action) in actions {
        let request=entry.borrow(py);
        match action {
            "expire"=>{request.progress_terminal_native(py,now,&terminal_types,
                Some(("deadline".into(),"request expired before active admission".into())),false)?;},
            "drain"=>{let work=request.start_resource_drain(py,group,bindings,event_loop.clone_ref(py))?;
                request.set_pending_deadline_drain_task(Py::new(py,work)?.into_any())?;},
            _=>preparable.push(entry.clone_ref(py)),
        }
    }
    for entry in preparable {
        if let Some(failure)=&binding_failure {
            record_request_failure(py,&entry,PyErr::from_value(failure.bind(py).clone()),now,scheduler,&mut failures)?;
            continue;
        }
        let result=(|| {
        let scope=if observer.1.bind(py).is_none() {None}else {
            let scope=observer.1.call1(py,(entry.getattr(py,"observation_links")?,"diffusion/prepare_candidate"))?;
            scope.call_method0(py,"__enter__")?;Some(scope)
        };
        let result=entry.borrow(py).drive_candidate(py,now,
            (callbacks.0.clone_ref(py),callbacks.1.clone_ref(py),callbacks.2.clone_ref(py)),
            (factories.0.clone_ref(py),factories.1.clone_ref(py),factories.2.clone_ref(py)),
            bindings,scheduler,group,event_loop.clone_ref(py),metadata.clone_ref(py),profile,observer.0.clone_ref(py),
            local_sync.as_ref().map(|f|f.clone_ref(py)));
        if let Some(scope)=scope {
            match &result {
                Ok(_)=>{scope.call_method1(py,"__exit__",(py.None(),py.None(),py.None()))?;},
                Err(failure)=>{scope.call_method1(py,"__exit__",(failure.get_type(py),failure.value(py),failure.traceback(py)))?;},
            }
        }
        result
        })();
        match result {Ok(rows)=>timings.extend(rows),Err(failure)=>record_request_failure(py,&entry,failure,now,scheduler,&mut failures)?}
    }
    Ok((failures,timings,has_pending_local_work(py,entries)?))
}
/// Join queued-expiry aborts natively, preserving callback order and physical
/// fences. No Python task list or second receipt is used for MM operations.
#[pyfunction]
fn expire_orchestrator_requests_async(py:Python<'_>,entries:&crate::owned_values::Owner,expired:Vec<Py<PyAny>>,
    bindings:Py<PyDict>,group:Py<omni_native_runtime::bindings::work_group::Group>,
    now:u64,terminal_types:TerminalTypes,event_loop:Py<PyAny>,
    port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    use omni_native_runtime::bindings::future::{bound_cancellable_owned_future_to_python_with_priority,OwnerCancelPriority};
    let mut selected=Vec::with_capacity(expired.len());
    for candidate in expired {
        let generation=candidate.getattr(py,"request_generation")?;
        let key=generation.getattr(py,"digest")?.extract::<String>(py)?;
        let entry=entries.get(py,&key).ok_or_else(||error("request generation is not registered"))?.extract::<Py<Request>>(py)?;
        selected.push((std::sync::Arc::new(entry),generation));
    }
    let sender=group.borrow(py).sender(py,&event_loop)?;
    let activity=sender.hold_native().map_err(expiry_unconfirmed)?;
    let group=std::sync::Arc::new(group);let bindings=std::sync::Arc::new(bindings);
    let terminal_types=std::sync::Arc::new(terminal_types);
    let context=std::sync::Arc::new(py.import("contextvars")?.call_method0("copy_context")?.unbind());
    let owner_loop=std::sync::Arc::new(event_loop.clone_ref(py));
    bound_cancellable_owned_future_to_python_with_priority(py,event_loop.clone_ref(py),port,async move {
        for (entry,generation) in selected {
            let start_group=group.clone();let start_bindings=bindings.clone();
            let start_loop=owner_loop.clone();let start_entry=entry.clone();
            let start_context=context.clone();
            let receipt=sender.call_value(move|py| {
                let request=start_entry.borrow(py);
                request.set_queued_invocation_id(py.None())?;request.set_queued_leaf_plan(py.None())?;
                let calls=executor_abort_calls(py,start_bindings.bind(py),generation)?;
                start_group.borrow(py).start_bound_calls_in_context(py,calls,start_loop.clone_ref(py),
                    start_context.call_method0(py,"copy")?)?.completion()
            }).map_err(expiry_unconfirmed)?.await.ok_or_else(||expiry_unconfirmed("expiry callback completion was lost"))??;
            let outcome=receipt.observe(true).await.map_err(|e|expiry_unconfirmed(e.to_string()))?
                .ok_or_else(||expiry_unconfirmed("expiry physical receipt was lost"))?;
            let types=terminal_types.clone();
            let finish_context=context.clone();
            sender.call_value(move|py| {
                if let Err(failure)=outcome.as_ref() {return Err(failure.clone_ref(py))}
                entry.borrow(py).progress_terminal_in_context(py,now,&types,
                    Some(("deadline".into(),"request expired before leaf dispatch".into())),false,Some(&finish_context))?;
                Ok(())
            }).map_err(expiry_unconfirmed)?.await.ok_or_else(||expiry_unconfirmed("expiry transition completion was lost"))??;
        }
        drop(activity);Ok(())
    },|(),py|Ok(py.None()),|failure:PyErr|failure,||Ok(()),std::sync::Arc::new(||{}),OwnerCancelPriority::FailureFirst)
}
fn expiry_unconfirmed(message:impl Into<String>)->PyErr {
    omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(message.into())
}
#[pyfunction]
fn rollback_orchestrator_dispatch(py:Python<'_>,entries:&crate::owned_values::Owner,plan:&Bound<'_,PyAny>,
    scheduler:&crate::resource_scheduler::Scheduler)->PyResult<()> {
    for candidate in plan.getattr("candidates")?.try_iter()? {
        let key=candidate?.getattr("request_generation")?.getattr("digest")?.extract::<String>()?;
        if let Some(entry)=entries.get(py,&key) {
            let entry=entry.extract::<PyRef<'_,Request>>(py)?;
            entry.set_queued_invocation_id(py.None())?;entry.set_queued_leaf_plan(py.None())?;
        }
    }
    scheduler.complete(py,&plan.getattr("digest")?.extract::<String>()?,None)?;Ok(())
}
/// Temporary references for one dispatch, not a second batch/lifecycle owner.
#[pyfunction]
fn begin_orchestrator_dispatch(py:Python<'_>,entries:&crate::owned_values::Owner,plan:&Bound<'_,PyAny>,
    bindings:&Bound<'_,PyDict>,scheduler:&crate::resource_scheduler::Scheduler,now:u64,
    plan_type:&Bound<'_,PyAny>,batch_type:&Bound<'_,PyAny>)
    ->PyResult<(Option<(Vec<Py<Request>>,Py<PyTuple>,Py<PyAny>,Py<PyAny>,Py<PyTuple>)>,Failures)> {
    let mut selected=Vec::new();
    for candidate in plan.getattr("candidates")?.try_iter()? {
        let key=candidate?.getattr("request_generation")?.getattr("digest")?.extract::<String>()?;
        selected.push(entries.get(py,&key).ok_or_else(||error("request generation is not registered"))?.extract::<Py<Request>>(py)?);
    }
    let digest=plan.getattr("digest")?.extract::<String>()?;
    let mut entered:Vec<Py<crate::abort_state::Abort>>=Vec::new();let mut batch_id=String::new();
    let projected:PyResult<_>=(|| {
        let (invocations,batch)=project_forward_batch(py,selected.iter().map(|entry|entry.clone_ref(py)).collect(),
            bindings.as_any(),digest.clone(),plan_type,batch_type)?;
        batch_id=batch.getattr(py,"batch_id")?.extract(py)?;
        let mut tokens=Vec::new();
        // Resolve every fallible projection before entering unsafe sections.
        for entry in &selected {tokens.push(entry.borrow(py).managed(py)?.getattr(py,"lifecycle")?.getattr(py,"abort_token")?);}
        let native=tokens.iter().map(|token|token.getattr(py,"_native")?.extract::<Py<crate::abort_state::Abort>>(py)).collect::<PyResult<Vec<_>>>()?;
        let first=batch.getattr(py,"plans")?.bind(py).get_item(0)?;
        let domain=first.getattr("execution_domain_id")?;
        let executor=bindings.get_item(domain)?.ok_or_else(||error("execution domain is not bound"))?.getattr("executor")?.unbind();
        let tokens=PyTuple::new(py,tokens)?.unbind();
        for token in native {token.borrow(py).enter(batch_id.clone())?;entered.push(token);}
        Ok((invocations,batch,executor,tokens))
    })();
    match projected {
        Ok((invocations,batch,executor,tokens))=>Ok((Some((selected,invocations,batch,executor,tokens)),Vec::new())),
        Err(failure)=>{
            for token in entered {token.borrow(py).leave(&batch_id)?;}
            scheduler.complete(py,&digest,None)?;
            let mut failures=Vec::new();
            for entry in selected {
                entry.borrow(py).set_queued_invocation_id(py.None())?;entry.borrow(py).set_queued_leaf_plan(py.None())?;
                record_request_failure(py,&entry,failure.clone_ref(py),now,scheduler,&mut failures)?;
            }
            Ok((None,failures))
        }
    }
}
#[pyfunction]
#[pyo3(signature=(entries,batch_id,digest,scheduler,now,failure))]
fn finish_orchestrator_dispatch(py:Python<'_>,entries:Vec<Py<Request>>,batch_id:&str,digest:&str,
    scheduler:&crate::resource_scheduler::Scheduler,now:u64,failure:Option<Py<PyAny>>)->PyResult<Failures> {
    let mut failures=Vec::new();
    // Failure is recorded while unsafe ownership remains, exactly as in the
    // old try/except/finally. BaseException cancellation still runs cleanup.
    let recorded:PyResult<()>=(|| {
        if let Some(failure)=failure {
            for entry in &entries {record_request_failure(py,entry,PyErr::from_value(failure.bind(py).clone()),now,scheduler,&mut failures)?;}
        }
        Ok(())
    })();
    let mut cleanup_error=None;
    for entry in entries {
        let cleaned=(|| {
            let token=entry.borrow(py).managed(py)?.getattr(py,"lifecycle")?.getattr(py,"abort_token")?.getattr(py,"_native")?
                .extract::<Py<crate::abort_state::Abort>>(py)?;
            token.borrow(py).leave(batch_id)?;
            entry.borrow(py).set_queued_invocation_id(py.None())?;entry.borrow(py).set_queued_leaf_plan(py.None())?;Ok(())
        })();
        if let Err(error)=cleaned {cleanup_error.get_or_insert(error);}
    }
    let completed=scheduler.complete(py,digest,None);
    recorded?;if let Some(error)=cleanup_error {return Err(error)}completed?;Ok(failures)
}
#[pyfunction]
fn orchestrator_all_terminal(py:Python<'_>,entries:&crate::owned_values::Owner)->PyResult<bool> {
    for entry in requests(py,entries)? {if entry.borrow(py).active_program(py)?.is_some() {return Ok(false)}}Ok(true)
}
#[pyfunction]
fn remove_orchestrator_request(py:Python<'_>,entries:&crate::owned_values::Owner,key:&str,
    group:&omni_native_runtime::bindings::work_group::Group)->PyResult<Py<PyAny>> {
    let entry=entries.get(py,key).ok_or_else(||error("request generation is not registered"))?;
    let event=entry.extract::<PyRef<'_,Request>>(py)?.retire(py)?;
    entries.remove(py,key);group.set()?;Ok(event)
}
/// Replaces the SDK's start/close booleans and task references. Accepted work,
/// cancellation and shutdown dependency chains remain owned by WorkGroup.
#[pyclass(name="NativeOrchestratorService",frozen)]
struct Service {state:parking_lot::Mutex<ServiceState>}
struct ServiceState {
    started:bool,closing:bool,closed:bool,
    start:Option<Py<omni_native_runtime::bindings::work_group::Work>>,
    close:Option<Py<omni_native_runtime::bindings::work_group::Work>>,
}
#[pymethods]
impl Service {
    #[new]
    fn new()->Self {Self {state:parking_lot::Mutex::new(ServiceState {
        started:false,closing:false,closed:false,start:None,close:None})}}
    #[getter] fn started(&self)->bool {self.state.lock().started}
    #[getter] fn closed(&self)->bool {self.state.lock().closed}
    fn ensure_open(&self)->PyResult<()> {
        let state=self.state.lock();
        if state.closing || state.closed {return Err(error("orchestrator is closing or closed"))}Ok(())
    }
    fn begin_start(&self,py:Python<'_>,group:&omni_native_runtime::bindings::work_group::Group,
        bindings:&Bound<'_,PyDict>,event_loop:Py<PyAny>)->PyResult<Option<Py<omni_native_runtime::bindings::work_group::Work>>> {
        self.ensure_open()?;
        {let state=self.state.lock();
            if state.started {return Ok(None)}
            if let Some(work)=&state.start {return Ok(Some(work.clone_ref(py)))}
        }
        let calls=bindings.values().iter().map(|binding|Ok(omni_native_runtime::bindings::work_group::Call::new(
            binding.getattr("executor")?.getattr("start")?.unbind()))).collect::<PyResult<Vec<_>>>()?;
        let work=Py::new(py,group.start_bound_calls(py,calls,event_loop)?)?;
        self.state.lock().start=Some(work.clone_ref(py));Ok(Some(work))
    }
    fn finish_start(&self,py:Python<'_>)->PyResult<()> {
        let work=self.state.lock().start.as_ref().map(|work|work.clone_ref(py));
        if let Some(work)=work {self.state.lock().started=work.borrow(py).succeeded()?;}Ok(())
    }
    fn begin_close(&self,py:Python<'_>,group:&omni_native_runtime::bindings::work_group::Group,
        entries:&crate::owned_values::Owner,bindings:&Bound<'_,PyDict>,abort:Py<PyAny>,reason:Py<PyAny>,
        unknown:Vec<Py<PyAny>>,settled:Vec<Py<PyAny>>,event_loop:Py<PyAny>)
        ->PyResult<Option<Py<omni_native_runtime::bindings::work_group::Work>>> {
        let (started,prior,current)={let mut state=self.state.lock();
            if state.closed {return Ok(None)}state.closing=true;
            (state.started,state.start.as_ref().map(|work|work.clone_ref(py)),state.close.as_ref().map(|work|work.clone_ref(py)))};
        if let Some(work)=current {if !work.borrow(py).done()? {return Ok(Some(work))}}
        let prior=prior.as_ref().map(|work|work.borrow(py));
        let work=Py::new(py,start_orchestrator_close(py,group,entries,bindings,abort,reason,started,
            prior.as_deref(),unknown,settled,event_loop)?)?;
        let previous=self.state.lock().close.replace(work.clone_ref(py));drop(previous);Ok(Some(work))
    }
    fn finish_close(&self,py:Python<'_>,work:&omni_native_runtime::bindings::work_group::Work,report:bool)->PyResult<()> {
        if !work.succeeded()? {return Ok(())}
        let failures=work.result(py)?;
        if !failures.bind(py).is_truthy()? {self.state.lock().closed=true;return Ok(())}
        if report {return Err(PyErr::from_value(py.import("builtins")?.getattr("BaseExceptionGroup")?
            .call1(("diffusion shutdown failed; ownership retained",failures))?));}Ok(())
    }
    fn __traverse__(&self,visit:pyo3::class::gc::PyVisit<'_>)->Result<(),pyo3::class::gc::PyTraverseError> {
        let state=self.state.lock();if let Some(work)=&state.start {visit.call(work)?;}if let Some(work)=&state.close {visit.call(work)?;}Ok(())
    }
    fn __clear__(&self) {
        let previous={let mut state=self.state.lock();(state.start.take(),state.close.take())};drop(previous);
    }
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_function(wrap_pyfunction!(orchestrator_work_wait,module)?)?;
    module.add_class::<Service>()?;
    module.add_class::<OutputReleaser>()?;
    module.add_function(wrap_pyfunction!(remove_orchestrator_request,module)?)?;
    module.add_function(wrap_pyfunction!(rollback_orchestrator_dispatch,module)?)?;
    module.add_function(wrap_pyfunction!(prepare_orchestrator_tick,module)?)?;
    module.add_function(wrap_pyfunction!(expire_orchestrator_requests_async,module)?)?;
    module.add_function(wrap_pyfunction!(begin_orchestrator_dispatch,module)?)?;
    module.add_function(wrap_pyfunction!(finish_orchestrator_dispatch,module)?)?;
    module.add_function(wrap_pyfunction!(orchestrator_all_terminal,module)?)?;
    module.add_function(wrap_pyfunction!(apply_forward_batch_results,module)?)?;
    module.add_function(wrap_pyfunction!(prepare_compute_batch,module)?)?;
    module.add_function(wrap_pyfunction!(validate_executor_plan_native,module)?)?;
    module.add_function(wrap_pyfunction!(start_executor_abort,module)?)?;
    module.add_function(wrap_pyfunction!(start_orchestrator_close,module)?)?;
    module.add_function(wrap_pyfunction!(finish_compute_batch,module)?)?;
    module.add_function(wrap_pyfunction!(progress_orchestrator_terminals,module)?)?;
    module.add_function(wrap_pyfunction!(validate_forward_batch_native,module)?)?;
    module.add_function(wrap_pyfunction!(project_forward_batch,module)?)?;
    module.add_function(wrap_pyfunction!(validate_forward_result_native,module)?)?;
    module.add_function(wrap_pyfunction!(validate_batched_forward_result_native,module)?)?;
    module.add_function(wrap_pyfunction!(plan_local_work_wait,module)?)?;
    module.add_function(wrap_pyfunction!(stream_has_live_peer,module)?)?;
    module.add_function(wrap_pyfunction!(stream_should_handoff,module)?)?;
    module.add_function(wrap_pyfunction!(validate_orchestrator_capacity,module)?)?;
    module.add_function(wrap_pyfunction!(validate_domain_inflight,module)?)?;
    module.add_function(wrap_pyfunction!(validate_program_bindings,module)?)?;
    module.add_function(wrap_pyfunction!(plan_orchestrator_admission,module)?)?;
    module.add_function(wrap_pyfunction!(has_pending_local_work,module)?)?;
    module.add_function(wrap_pyfunction!(project_leaf_candidate,module)?)?;
    module.add_function(wrap_pyfunction!(project_forward_plan,module)?)?;
    module.add("NativeOrchestrationError",module.py().get_type::<NativeOrchestrationError>())
}
