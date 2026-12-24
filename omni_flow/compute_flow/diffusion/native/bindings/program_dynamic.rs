// Dynamic program decisions over the original cursor, map state and artifact
// owner. Python objects here are immutable schema/value DTOs; no Python
// interpreter, state lookup/bind or traversal implementation is called.
fn dynamic_error(message:impl Into<String>)->PyErr {
    crate::execution_state::NativeExecutionStateError::new_err(message.into())
}
fn artifact(py:Python<'_>,owner:&crate::owned_values::Owner,name:&str)->PyResult<Py<PyAny>> {
    owner.get(py,name).ok_or_else(||dynamic_error(format!("artifact is not bound: {name}")))
}
fn target(region:&Bound<'_,PyAny>)->PyResult<String> {
    // Region declarations already passed the typed compiler and Traversal.
    let kind:String=region.getattr("kind")?.getattr("value")?.extract()?;
    region.getattr(if kind=="operation" {"node_id"}else{"region_id"})?.extract()
}
fn artifact_handoff(py:Python<'_>,owner:&crate::owned_values::Owner,artifact_type:&Bound<'_,PyAny>,
    values:Vec<(Py<PyAny>,Py<PyAny>)>,remove:Vec<String>,replace:bool)->PyResult<()> {
    let mut prepared=Vec::with_capacity(values.len());
    for (spec,value) in values {
        let name:String=spec.getattr(py,"name")?.extract(py)?;
        let payload=if value.bind(py).is_instance(artifact_type)? {
            let original=value.getattr(py,"spec")?;
            for field in ["kind","shape","dtype","layout","metadata"] {
                if !spec.getattr(py,field)?.bind(py).eq(original.getattr(py,field)?.bind(py))? {
                    return Err(dynamic_error(format!("artifact value schema mismatch for {name}")));
                }
            }
            value.getattr(py,"value")?
        } else {value};
        // Construct only the immutable public DTO, after native validation.
        prepared.push((name,artifact_type.call1((spec,payload))?.unbind()));
    }
    owner.update_atomic(prepared,remove,replace)
}
fn advance_execution_inner(program:&Program,py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,
    artifacts:&crate::owned_values::Owner,parameters:&Bound<'_,PyAny>,
    regions:&Bound<'_,pyo3::types::PyDict>,artifact_type:&Bound<'_,PyAny>,frozen_type:&Bound<'_,PyAny>)->PyResult<Option<String>> {
    use pyo3::types::{PyBool,PyInt,PyTuple,PyDict,PyString,PyBytes,PyByteArray};
    loop {
        let boundary=program.inner.advance(&mut *cursor.state.lock()).map_err(error)?;
        let frame=match boundary {
            Boundary::Operation(id)=>return Ok(Some(id)),Boundary::End=>return Ok(None),Boundary::Dynamic(frame)=>frame,
        };
        let region=regions.get_item(&frame.target)?.ok_or_else(||error("program declaration disappeared".into()))?;
        let action=program.inner.dynamic_action(&frame).map_err(error)?;
        let mut limit=None;
        let mut selection=None;
        let mut selected_case=None;
        match action {
            "select"=>{
                let cases=region.getattr("cases")?.extract::<Vec<Py<PyAny>>>()?;
                let tests=cases.iter().map(|case| {
                    let predicate=case.getattr(py,"predicate")?;
                    Ok((predicate.getattr(py,"field_path")?.extract(py)?,
                        predicate.getattr(py,"operator")?.getattr(py,"value")?.extract(py)?,
                        predicate.getattr(py,"parameters")?))
                }).collect::<PyResult<Vec<_>>>()?;
                let (body,label)=match state.select_case(py,parameters,tests)? {
                    Some(index)=>(cases[index].getattr(py,"body")?,cases[index].getattr(py,"case_id")?.extract::<String>(py)?),
                    None=>(region.getattr("default")?.unbind(),"default".into()),
                };
                selection=Some((target(body.bind(py))?,label.clone()));selected_case=Some(label);
            },
            "leave"=>{},
            "map_initialize"|"map_item"|"map_collect"|"map_finish"=>{
                let key=format!("map:{}",frame.target);
                let outputs=region.getattr("outputs")?.extract::<Vec<Py<PyAny>>>()?;
                if action=="map_initialize" {
                    let source=artifact(py,artifacts,&region.getattr("source_artifact")?.extract::<String>()?)?.getattr(py,"value")?;
                    let source=source.bind(py);
                    let sequence=py.import("collections.abc")?.getattr("Sequence")?;
                    if source.is_instance_of::<PyString>() || source.is_instance_of::<PyBytes>() || source.is_instance_of::<PyByteArray>() || !source.is_instance(&sequence)? {
                        return Err(dynamic_error("map source runtime value must be a sequence"));
                    }
                    let count=u64::try_from(source.len()?).map_err(|_|dynamic_error("map source length overflow"))?;
                    program.inner.validate_limit(&frame,count).map_err(error)?;
                    let values=source.try_iter()?.map(|value|value.map(Bound::unbind)).collect::<PyResult<Vec<_>>>()?;
                    let names=outputs.iter().map(|output|output.getattr(py,"result")?.getattr(py,"name")?.extract::<String>(py)).collect::<PyResult<Vec<_>>>()?;
                    state.begin_map(key,values,names)?;limit=Some(count);
                }else if action=="map_collect" {
                    let values=outputs.iter().map(|output| {
                        let name=output.getattr(py,"result")?.getattr(py,"name")?.extract::<String>(py)?;
                        let source=output.getattr(py,"body_artifact")?.extract::<String>(py)?;
                        Ok((name,artifact(py,artifacts,&source)?.getattr(py,"value")?))
                    }).collect::<PyResult<Vec<_>>>()?;
                    state.collect_map(&key,frame.index as usize,values)?;
                }else {
                    let item=region.getattr("item_artifact")?;
                    let mut remove=vec![item.getattr("name")?.extract::<String>()?];
                    let body=target(&region.getattr("body")?)?;
                    remove.extend(program.produced_names(&body)?);
                    if action=="map_item" {
                        artifact_handoff(py,artifacts,artifact_type,vec![(item.unbind(),state.map_item(py,&key,frame.index as usize)?)],remove,true)?;
                    }else {
                        let values=state.map_outputs(py,&key)?.into_iter().collect::<std::collections::HashMap<_,_>>();
                        let projected=outputs.iter().map(|output| {
                            let spec=output.getattr(py,"result")?;
                            let name=spec.getattr(py,"name")?.extract::<String>(py)?;
                            let rows=values.get(&name).ok_or_else(||dynamic_error("map output declaration mismatch"))?;
                            Ok((spec,PyTuple::new(py,rows.iter().map(|value|value.bind(py)))?.into_any().unbind()))
                        }).collect::<PyResult<Vec<_>>>()?;
                        artifact_handoff(py,artifacts,artifact_type,projected,remove,false)?;
                        state.remove_map(&key)?;
                    }
                }
            },
            "loop_initialize"|"loop_item"|"loop_next"|"loop_finish"=>{
                let carried=region.getattr("carried")?.extract::<Vec<Py<PyAny>>>()?;
                if action=="loop_initialize" {
                    let path:String=region.getattr("iteration_source")?.extract()?;
                    let value=state.lookup_parameter(parameters,&path)?;
                    if value.bind(py).is_instance_of::<PyBool>() || !value.bind(py).is_instance_of::<PyInt>() || value.bind(py).lt(0)? {
                        return Err(dynamic_error(format!("loop iteration source {path} must be non-negative")));
                    }
                    let count=value.extract::<u64>(py)?;
                    program.inner.validate_limit(&frame,count).map_err(error)?;
                    if count==0 {
                        let values=carried.iter().map(|carry|Ok((carry.getattr(py,"result")?,
                            artifact(py,artifacts,&carry.getattr(py,"initial_artifact")?.extract::<String>(py)?)?))).collect::<PyResult<Vec<_>>>()?;
                        artifact_handoff(py,artifacts,artifact_type,values,vec![],false)?;
                    }
                    limit=Some(count);
                }else {
                    let source=if action=="loop_item" && frame.iteration==0 {"initial_artifact"}else{"body_output"};
                    // Validate all body outputs even when only advancing to the
                    // next iteration, exactly as the original data contract.
                    let values=carried.iter().map(|carry|artifact(py,artifacts,&carry.getattr(py,source)?.extract::<String>(py)?)).collect::<PyResult<Vec<_>>>()?;
                    if action!="loop_next" {
                        let mut remove=carried.iter().map(|carry|carry.getattr(py,"body_input")?.getattr(py,"name")?.extract::<String>(py)).collect::<PyResult<Vec<_>>>()?;
                        remove.extend(program.produced_names(&target(&region.getattr("body")?)?)?);
                        let field=if action=="loop_item" {"body_input"}else{"result"};
                        let projected=carried.iter().zip(values).map(|(carry,value)|Ok((carry.getattr(py,field)?,value))).collect::<PyResult<Vec<_>>>()?;
                        artifact_handoff(py,artifacts,artifact_type,projected,remove,action=="loop_item")?;
                    }
                }
            },
            _=>return Err(error(format!("unsupported dynamic action: {action}"))),
        }
        program.inner.complete_dynamic(&mut *cursor.state.lock(),&frame,limit,selection).map_err(error)?;
        if let Some(label)=selected_case {
            let details=PyDict::new(py);details.set_item("case",label)?;
            state.append_trace("conditional.selected".into(),Some(frame.target),None,frozen_type.call1((details,))?.unbind())?;
        }
    }
}

fn schema(spec:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    let fields=["kind","shape","dtype","layout","metadata"].into_iter()
        .map(|name|spec.getattr(name)).collect::<PyResult<Vec<_>>>()?;
    Ok(pyo3::types::PyTuple::new(spec.py(),fields)?.into_any().unbind())
}
fn complete_execution(py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,
    artifacts:&crate::owned_values::Owner,rng:&crate::execution_state::NamedCounters,
    invocation:&Bound<'_,PyAny>,result:&Bound<'_,PyAny>,artifact_type:&Bound<'_,PyAny>,frozen_type:&Bound<'_,PyAny>)->PyResult<()> {
    cursor.progressing.compare_exchange(false,true,std::sync::atomic::Ordering::AcqRel,
        std::sync::atomic::Ordering::Acquire)
        .map_err(|_|error("cursor is advancing an original dynamic boundary".into()))?;
    let _progress=Progress(&cursor.progressing);
    let context=invocation.getattr("context")?;
    let id:String=context.getattr("invocation_id")?.extract()?;
    let (pending_id,pending_op,pending)={let state=cursor.state.lock();
        let pending=state.pending.as_ref().ok_or_else(||error("invocation does not match cursor pending state".into()))?;
        (pending.id.clone(),pending.operation.clone(),pending.payload.clone())};
    if id!=pending_id {return Err(error("invocation does not match cursor pending state".into()));}
    let operation=context.getattr("operation")?;
    let op_id:String=operation.getattr("op_id")?.extract()?;
    if pending_op!=op_id {return Err(error("pending operation identity changed".into()));}
    let kind:String=operation.getattr("kind")?.extract()?;
    let effects=operation.getattr("effects")?.try_iter()?.map(|value|value?.getattr("value")?.extract::<String>()).collect::<PyResult<Vec<_>>>()?;
    let actual_effects=result.getattr("effects")?.try_iter()?.map(|value|value?.getattr("value")?.extract::<String>()).collect::<PyResult<Vec<_>>>()?;
    let specs=operation.getattr("outputs")?.extract::<Vec<Py<PyAny>>>()?;
    let outputs=result.getattr("outputs")?.extract::<Vec<Py<PyAny>>>()?;
    let expected=specs.iter().map(|spec|Ok((spec.getattr(py,"name")?.extract::<String>(py)?,
        spec.getattr(py,"optional")?.extract::<bool>(py)?,schema(spec.bind(py))?))).collect::<PyResult<Vec<_>>>()?;
    let actual=outputs.iter().map(|value| {
        let spec=value.getattr(py,"spec")?;
        Ok((spec.getattr(py,"name")?.extract::<String>(py)?,schema(spec.bind(py))?))
    }).collect::<PyResult<Vec<_>>>()?;
    crate::execution_state::validate_operation_result(py,&op_id,effects.clone(),actual_effects,expected,actual)
        .map_err(|failure|error(failure.to_string()))?;
    let terminal=if kind.starts_with("system.") {
        if !outputs.is_empty() {return Err(error("system operation cannot return artifacts".into()));}
        let terminal=state.system_operation(&kind,&op_id,frozen_type.call0()?.unbind())?;
        if terminal.as_deref()==Some("aborted") {
            let pending=cursor.state.lock().complete(&id,Some("aborted")).map_err(error)?;
            drop(pending);return Ok(());
        }
        terminal
    }else {
        let specs=specs.into_iter().map(|spec|Ok((spec.getattr(py,"name")?.extract::<String>(py)?,spec)))
            .collect::<PyResult<std::collections::HashMap<_,_>>>()?;
        let values=outputs.into_iter().map(|value| {
            let name=value.getattr(py,"spec")?.getattr(py,"name")?.extract::<String>(py)?;
            let spec=specs.get(&name).ok_or_else(||error("validated output disappeared".into()))?;
            Ok((spec.clone_ref(py),value))
        }).collect::<PyResult<Vec<_>>>()?;
        artifact_handoff(py,artifacts,artifact_type,values,vec![],true)?;
        if effects.iter().any(|effect|matches!(effect.as_str(),"cache_publish"|"history_append")) {
            state.note_transaction_write()?;
        }
        None
    };
    let reservations=pending.getattr(py,"rng_reservations")?.bind(py).try_iter()?.map(|value| {
        let value=value?;
        Ok((value.getattr("stream")?.extract::<String>()?,value.getattr("start_counter")?.extract::<u64>()?,
            u64::try_from(value.getattr("values")?.len()?).map_err(|_|dynamic_error("RNG reservation length overflow"))?))
    }).collect::<PyResult<Vec<_>>>()?;
    rng.commit(reservations)?;
    let details=pyo3::types::PyDict::new(py);details.set_item("kind",kind)?;details.set_item("invocation_id",&id)?;
    state.append_trace("operation.completed".into(),None,Some(op_id),frozen_type.call1((details,))?.unbind())?;
    let previous=cursor.state.lock().complete(&id,terminal.as_deref()).map_err(error)?;
    drop(previous);Ok(())
}

fn project_invocation_inner(program:&Program,py:Python<'_>,cursor:&Owner,artifacts:&crate::owned_values::Owner,
    generation:Py<PyAny>,node:&Bound<'_,PyAny>,reservations:Py<PyAny>,id:String,
    factories:(Py<PyAny>,Py<PyAny>,Py<PyAny>))->PyResult<Py<PyAny>> {
    let operation=node.getattr("operation")?;
    let op_id:String=operation.getattr("op_id")?.extract()?;
    let mut inputs=Vec::new();
    for spec in operation.getattr("inputs")?.try_iter()? {
        let spec=spec?;let name:String=spec.getattr("name")?.extract()?;
        let value=match artifacts.get(py,&name) {
            Some(value)=>value,
            None if spec.getattr("optional")?.extract::<bool>()?=>continue,
            None=>return Err(dynamic_error(format!("artifact is not bound: {name}"))),
        };
        if !schema(&spec)?.bind(py).eq(schema(value.getattr(py,"spec")?.bind(py))?.bind(py))? {
            return Err(error(format!("runtime input schema mismatch for {op_id}:{name}")));
        }
        inputs.push(factories.0.call1(py,(spec,value.getattr(py,"value")?))?);
    }
    let path=program.inner.loop_coordinates(&cursor.state.lock().frames);
    let inputs=pyo3::types::PyTuple::new(py,inputs)?;
    let path=pyo3::types::PyTuple::new(py,path)?;
    let context=factories.1.call1(py,(id,generation,operation,inputs,path,reservations))?;
    factories.2.call1(py,(node.getattr("node_id")?,context))
}

fn prepare_pending_inner(py:Python<'_>,cursor:&Owner,rng:&crate::execution_state::NamedCounters,
    codec:&crate::compute_identity::Codec,generation:&Bound<'_,PyAny>,seed:&Bound<'_,PyAny>,rows:usize,
    node:&Bound<'_,PyAny>,bound:&str,pending_type:&Bound<'_,PyAny>,reservation_type:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    let (count,frames)={let state=cursor.state.lock();
        if state.pending.is_some() {return Err(error("cursor already has a pending invocation".into()))}
        (state.count,state.frames.clone())};
    let operation=node.getattr("operation")?;
    let node_id:String=node.getattr("node_id")?.extract()?;
    let op_id:String=operation.getattr("op_id")?.extract()?;
    let contract=operation.getattr("rng")?;
    let per_row:usize=contract.getattr("values_per_row")?.extract()?;
    let count_values=per_row.checked_mul(rows).ok_or_else(||error("RNG reservation count overflow".into()))?;
    let streams:Vec<String>=contract.getattr("streams")?.extract()?;
    let starts=streams.into_iter().map(|name|Ok((name.clone(),rng.counter(&name)?))).collect::<PyResult<Vec<_>>>()?;
    let generation=codec.capture(py,generation)?;let seed=codec.capture(py,seed)?;
    let coordinate=serde_json::json!(["tuple",frames.into_iter().map(|frame|serde_json::json!(["tuple",[
        ["str",frame.target],["int",frame.iteration.to_string()],["int",frame.index.to_string()]
    ]])).collect::<Vec<_>>()]);
    let material=serde_json::json!(["tuple",[["str",bound],generation,["int",count.to_string()],["str",node_id],coordinate]]);
    let (id,reservations)=py.allow_threads(move ||->Result<_,String> {
        let id=omni_flow_diffusion_v2::identity::digest("diffusion-v2/operation-invocation",material);
        let reservations=starts.into_iter().map(|(name,start)| {
            let values=omni_flow_diffusion_v2::identity::rng_values(generation.clone(),seed.clone(),&name,start,count_values)?;
            Ok((name,start,values))
        }).collect::<Result<Vec<_>,String>>()?;
        Ok((id,reservations))
    }).map_err(error)?;
    let reservations=reservations.into_iter().map(|(name,start,values)| {
        reservation_type.call1((name,start,pyo3::types::PyTuple::new(py,values)?)).map(Bound::unbind)
    }).collect::<PyResult<Vec<_>>>()?;
    let payload=pending_type.call1((&id,&node_id,&op_id,pyo3::types::PyTuple::new(py,reservations)?))?.unbind();
    let pending=Pending {id,node:node_id,operation:op_id,payload:Arc::new(payload.clone_ref(py))};
    let result=cursor.state.lock().prepare(&pending).map_err(error);
    result?;Ok(payload)
}

fn next_execution(program:&Program,py:Python<'_>,cursor:&Owner,state:&crate::execution_state::Owner,
    artifacts:&crate::owned_values::Owner,rng:&crate::execution_state::NamedCounters,
    codec:&crate::compute_identity::Codec,parameters:&Bound<'_,PyAny>,regions:&Bound<'_,pyo3::types::PyDict>,
    generation:&Bound<'_,PyAny>,seed:&Bound<'_,PyAny>,rows:usize,bound:&str,
    factories:(Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>,Py<PyAny>))->PyResult<Option<Py<PyAny>>> {
    let _progress=cursor.progress()?;
    let pending={let mut cursor=cursor.state.lock();
        if cursor.terminal() {return Ok(None)}
        if matches!(cursor.status.as_str(),"ready"|"suspended") {cursor.resume().map_err(error)?;}
        cursor.pending.as_ref().map(|pending|(pending.node.clone(),pending.id.clone(),pending.payload.clone()))};
    let (node,id,reservations)=if let Some((node,id,pending))=pending {
        let node=regions.get_item(&node)?.ok_or_else(||error("pending cursor node is not an operation".into()))?;
        if node.getattr("kind")?.getattr("value")?.extract::<String>()? != "operation" {
            return Err(error("pending cursor node is not an operation".into()))
        }
        (node,id,pending.getattr(py,"rng_reservations")?)
    }else {
        let Some(target)=advance_execution_inner(program,py,cursor,state,artifacts,parameters,regions,
            factories.0.bind(py),factories.1.bind(py))? else{return Ok(None)};
        let node=regions.get_item(&target)?.ok_or_else(||error("program declaration disappeared".into()))?;
        let pending=prepare_pending_inner(py,cursor,rng,codec,generation,seed,rows,&node,bound,
            factories.2.bind(py),factories.3.bind(py))?;
        let id=pending.getattr(py,"invocation_id")?.extract::<String>(py)?;
        (node,id,pending.getattr(py,"rng_reservations")?)
    };
    project_invocation_inner(program,py,cursor,artifacts,generation.clone().unbind(),&node,reservations,id,
        (factories.0,factories.4,factories.5)).map(Some)
}
