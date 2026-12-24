//! Checkpoint metadata and source-copy plans over the SAME forward borrow.
//! Python supplies model source tensors, never a destination/grant/close plan.
use super::*;
use crate::{grant::{NativeGrant,PreparedTensorCopy}, request_plan::CapabilityRef};
use omni_flow_data_flow_v2::tmp_param::TensorSpec;
use std::collections::{BTreeMap,BTreeSet};

#[derive(Clone)]
pub(crate) struct PendingCheckpoint {
    pub(crate) end:usize,
    pub(crate) row:usize,
    pub(crate) remaining:BTreeSet<String>,
    pub(crate) anchor:bool,
}

/// Async on-device snapshot ring that replaces per-decode-step synchronous
/// GPU->Host PCIe checkpoint copies. Only the single selected terminal endpoint
/// is copied GPU->Host once during `clear_terminal_numerical_projection`.
pub(crate) struct DeviceCheckpointRing {
    pub(crate) ring_tensor: Option<Py<PyAny>>,
    pub(crate) ring_base_ptr: u64,
    pub(crate) ordinal: u32,
    pub(crate) stream: u64,
    pub(crate) terminals: usize,
    /// `(end, ring_slot)` where `ring_slot == usize::MAX` denotes live GPU slot.
    pub(crate) recent: Vec<(usize, usize)>,
}
impl DeviceCheckpointRing {
    pub(crate) fn release_to_layout(&mut self, layout: &NativeNumericalLayout) {
        if let Some(tensor) = self.ring_tensor.take() {
            layout.release_device_ring(self.ordinal, self.stream, self.terminals, tensor);
        }
        self.recent.clear();
    }
}

pub(super) fn defer_device_snapshot(
    batch: &mut NativeForwardBatch,
    py: Python<'_>,
    index: usize,
    end: usize,
    layout: &NativeNumericalLayout,
    actual_slots: &NumericalStateSlots,
) -> PyResult<()> {
    batch.check_host()?;
    let row = &batch.rows[index];
    if end == 0 || end > row.state.accepted_end() {
        return Err(PyValueError::new_err("checkpoint source endpoint is not accepted"));
    }
    let info = &row.state.plan.metadata;
    let terminals = metadata_count(info, "native_state_checkpoint_terminal_slots", 1)?;
    if !(1..=256).contains(&terminals) {
        return Err(PyValueError::new_err("invalid admitted terminal state capacity"));
    }
    let need_d2d_ring = terminals > 1 && !layout.window_ring_overshoot_safe(&row.state, terminals)?;
    let ordinal = row.context.ordinal;
    let stream = row.context.stream;
    if !need_d2d_ring {
        let mut resources = row.state.resources.lock();
        let ring = resources.forward.device_checkpoint_ring.get_or_insert_with(|| DeviceCheckpointRing {
            ring_tensor: None,
            ring_base_ptr: 0,
            ordinal,
            stream,
            terminals,
            recent: Vec::with_capacity(terminals),
        });
        ring.recent.retain(|&(pt, _)| pt != end);
        ring.recent.push((end, usize::MAX));
        if ring.recent.len() > terminals {
            let excess = ring.recent.len() - terminals;
            ring.recent.drain(0..excess);
        }
        return Ok(());
    }
    // Lazily acquire a reusable flat GPU ring tensor on (ordinal, stream).
    let (ring_tensor_ref, ring_base_ptr) = {
        let resources = row.state.resources.lock();
        if let Some(existing) = resources.forward.device_checkpoint_ring.as_ref() {
            if existing.ring_tensor.is_some()
                && existing.ordinal == ordinal
                && existing.stream == stream
                && existing.terminals == terminals
            {
                (existing.ring_tensor.as_ref().unwrap().clone_ref(py), existing.ring_base_ptr)
            } else {
                drop(resources);
                let (tensor, ptr) = layout.acquire_device_ring(py, ordinal, stream, terminals)?;
                let mut resources = row.state.resources.lock();
                if let Some(mut old) = resources.forward.device_checkpoint_ring.take() {
                    old.release_to_layout(layout);
                }
                let cloned = tensor.clone_ref(py);
                resources.forward.device_checkpoint_ring = Some(DeviceCheckpointRing {
                    ring_tensor: Some(tensor),
                    ring_base_ptr: ptr,
                    ordinal,
                    stream,
                    terminals,
                    recent: Vec::with_capacity(terminals),
                });
                (cloned, ptr)
            }
        } else {
            drop(resources);
            let (tensor, ptr) = layout.acquire_device_ring(py, ordinal, stream, terminals)?;
            let mut resources = row.state.resources.lock();
            let cloned = tensor.clone_ref(py);
            resources.forward.device_checkpoint_ring = Some(DeviceCheckpointRing {
                ring_tensor: Some(tensor),
                ring_base_ptr: ptr,
                ordinal,
                stream,
                terminals,
                recent: Vec::with_capacity(terminals),
            });
            (cloned, ptr)
        }
    };
    let ring_slot = end % terminals;
    let copies = layout.d2d_snapshot_copies(
        py,
        &row.state,
        end,
        actual_slots,
        &ring_tensor_ref,
        ring_base_ptr,
        ring_slot,
        false,
    )?;
    unsafe {
        omni_flow_data_flow_v2::memory::enqueue_device_to_device_copies(ordinal, stream, &copies)
            .map_err(crate::client::error)?;
    }
    let mut resources = row.state.resources.lock();
    if let Some(ring) = resources.forward.device_checkpoint_ring.as_mut() {
        ring.recent.retain(|&(_, sl)| sl != ring_slot);
        ring.recent.push((end, ring_slot));
    }
    Ok(())
}

/// Flush the single selected terminal checkpoint from the GPU device ring (or
/// live GPU slot) into Host staging once at request completion, before
/// `restore_terminal` and `clear_terminal_numeric`.
pub(super) fn capture_terminal_if_needed(
    py: Python<'_>,
    state: &Arc<PreparedRequestState>,
    mut borrowed: ProjectionBorrow,
) -> PyResult<ProjectionBorrow> {
    if !state.compute_started()
        || state.generation_unsuccessful_owned().map_err(crate::client::error)?
        || !state.plan.outputs.iter().any(|group| group.name == "state_checkpoint")
    {
        return Ok(borrowed);
    }
    let selected = {
        let resources = state.resources.lock();
        resources.forward.ensure_completion_confirmed()?;
        let Some(end) = resources.forward.requested_terminal_end else {
            return Ok(borrowed);
        };
        if resources.forward.checkpoint_recent.iter().any(|&(point, _)| point == end) {
            return Ok(borrowed);
        }
        let Some(ring) = resources.forward.device_checkpoint_ring.as_ref() else {
            return Ok(borrowed);
        };
        let Some(&(_, ring_slot)) = ring.recent.iter().find(|&&(point, _)| point == end) else {
            return Ok(borrowed);
        };
        let Some((layout, slots)) = resources.forward.terminal_layout.as_ref() else {
            return Err(PyValueError::new_err("deferred terminal checkpoint lacks original numerical planes"));
        };
        let context = resources.context.ok_or_else(authority_changed)?;
        let ring_tensor = ring.ring_tensor.as_ref().map(|t| t.clone_ref(py));
        let worker = resources.workers.iter().find(|worker| {
            state.plan.writers[worker.plan_index].resource_group.as_ref().is_some_and(|resource| {
                matches!(
                    resource.kind,
                    omni_flow_data_flow_v2::service::models::ResourceGroupKind::StateSlots
                        | omni_flow_data_flow_v2::service::models::ResourceGroupKind::WindowPages
                )
            })
        }).ok_or_else(|| PyValueError::new_err("checkpoint requires owned state/window resources"))?.guard.clone();
        (end, ring_slot, ring_tensor, layout.clone_numerical(py), slots.clone(), context, worker)
    };
    let (end, ring_slot, ring_tensor, layout, slots, context, worker) = selected;
    let info = &state.plan.metadata;
    let rows = metadata_count(info, "native_state_checkpoint_rows", 1)?;
    let terminals = metadata_count(info, "native_state_checkpoint_terminal_slots", 1)?;
    if rows == 0 || !(1..=256).contains(&terminals) || terminals > rows {
        return Err(PyValueError::new_err("invalid admitted terminal state capacity"));
    }
    let row = rows - terminals + end % terminals;
    let sources = if ring_slot != usize::MAX {
        let tensor = ring_tensor.as_ref().ok_or_else(authority_changed)?;
        layout.slice_ring_sources(py, tensor, ring_slot)?
    } else {
        layout.terminal_live_sources(py, state, end, &slots, context)?
    };
    let target = destination_owned(state, &mut borrowed, context.rank, row)?;
    let source_count = sources.len();
    let mut sources = sources.into_iter().collect::<BTreeMap<_, _>>();
    if sources.len() != source_count {
        return Err(PyValueError::new_err("checkpoint repeats a numerical source field"));
    }
    let names = sources.keys().cloned().collect::<BTreeSet<_>>();
    let all = target.fields.iter().map(|field| field.name.clone()).collect::<BTreeSet<_>>();
    if names != all {
        return Err(PyValueError::new_err("terminal checkpoint source fields differ from admission"));
    }
    worker.check_output_capture_native()?;
    let stream = if context.host { None } else { Some(context.stream) };
    let mut bindings = Vec::with_capacity(target.fields.len());
    let mut specs = Vec::with_capacity(target.fields.len());
    for field in &target.fields {
        let source = sources.remove(&field.name).ok_or_else(authority_changed)?;
        bindings.push((source, field.index, field.offset, stream));
        specs.push(field.spec.clone());
    }
    let endpoint = Some((target.header.0, target.header.1, end, row));
    let copy = PreparedTensorCopy::capture_planned(py, target.grant, bindings, specs, endpoint)?;
    worker.append_output_capture_native(copy)?;
    let owner = worker.inner.clone();
    owner.reserve_output_flush()?;
    let progress = state.progress()?;
    let physical = state.clone();
    let (result, returned) = NativeForwardBatch::join_copy_receipt_on_progress(
        py,
        state.clone(),
        &progress,
        move |receipt| {
            let mut moved = ProjectionOnCopy::new(borrowed, receipt);
            async move {
                let (result, confirmed) = owner.flush_output_copies_with_fence().await;
                let returned = moved.take();
                if let Err(error) = result {
                    return (
                        CopyOutcome {
                            result: Err(error),
                            physical: if confirmed { CopyPhysical::Confirmed } else { CopyPhysical::Unconfirmed },
                        },
                        returned,
                    );
                }
                let mut resources = physical.resources.lock();
                resources.forward.checkpoint_forward_end = resources.forward.checkpoint_forward_end.max(end);
                resources.forward.checkpoint_recent.retain(|(_, prior_row)| *prior_row != row);
                resources.forward.checkpoint_recent.push((end, row));
                (CopyOutcome::with_fence(Ok(Value::Null), confirmed), returned)
            }
        },
    )?;
    result.map_err(Failure::into_python)?;
    returned.ok_or_else(|| PyRuntimeError::new_err("terminal checkpoint capture lost its original numerical projection"))
}
struct Field {name:String,index:usize,offset:usize,spec:TensorSpec}
struct Destination {grant:NativeGrant,fields:Vec<Field>,header:(usize,usize)}

fn row_index(batch:&NativeForwardBatch,py:Python<'_>,request:&RequestRow,end:usize,anchor:bool)->PyResult<usize> {
    let info=&request.state.plan.metadata;
    let rows=metadata_count(info,"native_state_checkpoint_rows",1)?;
    let terminals=metadata_count(info,"native_state_checkpoint_terminal_slots",1)?;
    if rows==0 || !(1..=256).contains(&terminals) || terminals>rows {
        return Err(PyValueError::new_err("invalid admitted terminal state capacity"));
    }
    if !anchor {return Ok(rows-terminals+end%terminals);}
    if info.get("native_checkpoint_staging").is_none_or(Value::is_null) {
        let stride=metadata_count(info,"native_state_checkpoint_stride",0)?;
        let first=metadata_count(info,"native_state_checkpoint_first_anchor",1)?;
        if stride==0 {return Err(PyValueError::new_err("checkpoint anchor requires a stride"));}
        return (end/stride).checked_sub(first).filter(|row|*row<rows)
            .ok_or_else(||PyValueError::new_err("checkpoint row exceeds admitted snapshots"));
    }
    let value=staging(batch,py,request,"acquire_checkpoint_staging",json!({"participant":request.context.rank,"end":end}))?;
    value.get("row").and_then(Value::as_u64).and_then(|value|usize::try_from(value).ok())
        .filter(|row|*row<rows).ok_or_else(||PyValueError::new_err("checkpoint row exceeds admitted snapshots"))
}
fn staging(batch:&NativeForwardBatch,py:Python<'_>,request:&RequestRow,operation:&str,arguments:Value)->PyResult<Value> {
    let descriptor=request.state.plan.metadata.get("native_checkpoint_staging")
        .and_then(Value::as_object).ok_or_else(||PyValueError::new_err("bounded checkpoint staging requires its native request descriptor"))?;
    let mut command=json!({"operation":operation,"owner":descriptor.get("owner"),
        "request":descriptor.get("request"),"stream":descriptor.get("stream")});
    for (name,value) in arguments.as_object().ok_or_else(authority_changed)? {command[name]=value.clone();}
    let client=request.workers.first().ok_or_else(||PyValueError::new_err("checkpoint requires owned state/window resources"))?.guard.inner.client.clone();
    batch.join_copy(py,request.state.clone(),async move {
        let outcome=client.call_observed_async(json!({"method":"transfer","request":command})).await;
        // acquire/complete here are ONLY the original scheduler's locked row
        // metadata operations, not DMA or a grant physical-drain command.
        // ReplyDecoded confirms that metadata call; it never authorizes MM
        // reuse. Original worker/grant terminal fences remain mandatory.
        let confirmed=outcome.progress!=omni_flow_data_flow_v2::sdk::RpcCallProgress::Submitted;
        CopyOutcome::with_fence(outcome.result,confirmed)
    })
}
fn destination(request:&mut RequestRow,_py:Python<'_>,row:usize)->PyResult<Destination> {
    destination_owned(&request.state,request._borrowed.as_mut().ok_or_else(authority_changed)?,request.context.rank,row)
}
fn destination_owned(state:&PreparedRequestState,projection:&mut ProjectionBorrow,rank:u32,row:usize)->PyResult<Destination> {
    let plan=&state.plan;
    let group=plan.outputs.iter().find(|group|group.name=="state_checkpoint")
        .ok_or_else(||PyValueError::new_err("checkpoint output was not admitted"))?;
    let names=plan.metadata.get("native_state_output_names").and_then(Value::as_array)
        .and_then(|values|values.get(rank as usize)).and_then(Value::as_object)
        .ok_or_else(||PyValueError::new_err("checkpoint field-name coverage differs from admission"))?;
    if names.len()!=group.fields.len() || names.values().filter_map(Value::as_str).collect::<BTreeSet<_>>().len()!=names.len() {
        return Err(PyValueError::new_err("checkpoint field-name coverage differs from admission"));
    }
    let rows=metadata_count(&plan.metadata,"native_state_checkpoint_rows",1)?;
    if row>=rows {return Err(PyValueError::new_err("checkpoint row exceeds admitted snapshots"));}
    let mut grant=None;
    let mut fields=Vec::new();
    let mut header=None;
    for (output,view) in &group.fields {
        let logical=names.get(output).and_then(Value::as_str)
            .ok_or_else(||PyValueError::new_err("checkpoint field-name coverage differs from admission"))?;
        let current=projection.projection().grant(view)?.clone();
        if grant.as_ref().is_some_and(|grant:&NativeGrant|!grant.endpoint_same_owner(&current)) || view.spec.shape.first()!=Some(&rows) {
            return Err(PyValueError::new_err("checkpoint requires its admitted snapshot allocation per worker"));
        }
        if !view.spec.is_contiguous().map_err(crate::client::error)? {return Err(PyValueError::new_err("checkpoint snapshot field must be contiguous"));}
        grant=Some(current);
        let spec=TensorSpec::contiguous(view.spec.dtype,view.spec.shape[1..].to_vec());
        let bytes=spec.byte_len().map_err(crate::client::error)?;
        let offset=row.checked_mul(bytes).and_then(|offset|offset.checked_add(view.spec.offset)).ok_or_else(authority_changed)?;
        if logical=="__endpoint__" {
            if spec.dtype!=omni_flow_data_flow_v2::weight_share::Dtype::I64 || spec.shape!=[2] {
                return Err(PyValueError::new_err("checkpoint completion header schema changed"));
            }
            header=Some((view.index,offset));
        }else{fields.push(Field{name:logical.into(),index:view.index,offset,spec});}
    }
    Ok(Destination{grant:grant.ok_or_else(authority_changed)?,fields,
        header:header.ok_or_else(||PyValueError::new_err("checkpoint completion header missing"))?})
}

pub(super) fn capture(batch:&mut NativeForwardBatch,py:Python<'_>,request:&NativePreparedRequest,end:usize,
    sources:Vec<(String,Py<PyAny>)>,anchor:bool,row:Option<usize>,group:Option<&str>)->PyResult<usize> {
    batch.check_host()?;
    let state=batch.numerical_state(request)?;
    let index=batch.rows.iter().position(|request|Arc::ptr_eq(&request.state,&state)).ok_or_else(authority_changed)?;
    if end==0 || end>state.accepted_end() {return Err(PyValueError::new_err("checkpoint source endpoint is not accepted"));}
    let row=match row {Some(row)=>row,None=>row_index(batch,py,&batch.rows[index],end,anchor)?};
    let target=destination(&mut batch.rows[index],py,row)?;
    let source_count=sources.len();
    let mut sources=sources.into_iter().collect::<BTreeMap<_,_>>();
    if sources.len()!=source_count {return Err(PyValueError::new_err("checkpoint repeats a numerical source field"));}
    let names=sources.keys().cloned().collect::<BTreeSet<_>>();
    let all=target.fields.iter().map(|field|field.name.clone()).collect::<BTreeSet<_>>();
    if names.is_empty() || !names.is_subset(&all) {return Err(PyValueError::new_err("checkpoint source fields differ from admission"));}
    let (remaining,prior_anchor)={
        let resources=state.resources.lock();
        match resources.forward.pending_checkpoints.iter().find(|pending|pending.end==end && pending.row==row) {
            Some(pending)=>(pending.remaining.clone(),pending.anchor),
            None=>(all.clone(),false),
        }
    };
    if !names.is_subset(&remaining) {return Err(PyValueError::new_err("checkpoint fields were captured twice"));}
    let after=remaining.difference(&names).cloned().collect::<BTreeSet<_>>();
    let worker=batch.rows[index].workers.iter().find(|worker| {
        state.plan.writers[worker.plan_index].resource_group.as_ref().is_some_and(|resource|
            group.map_or(matches!(resource.kind,omni_flow_data_flow_v2::service::models::ResourceGroupKind::StateSlots|
                omni_flow_data_flow_v2::service::models::ResourceGroupKind::WindowPages),|group|resource.group_id==group))
    }).ok_or_else(||PyValueError::new_err("checkpoint requires owned state/window resources"))?.guard.clone();
    worker.check_output_capture_native()?;
    let mut bindings=Vec::new();let mut specs=Vec::new();
    for field in &target.fields {
        if let Some(source)=sources.remove(&field.name) {
            let stream=if batch.rows[index].context.host {None}else{Some(batch.rows[index].context.stream)};
            bindings.push((source,field.index,field.offset,stream));specs.push(field.spec.clone());
        }
    }
    let endpoint=after.is_empty().then_some((target.header.0,target.header.1,end,row));
    let copy=PreparedTensorCopy::capture_planned(py,target.grant,bindings,specs,endpoint)?;
    worker.append_output_capture_native(copy)?;
    {
        let mut resources=state.resources.lock();
        if !resources.forward.pending_checkpoints.iter().any(|pending|pending.end==end && pending.row==row) {
            resources.forward.pending_checkpoints.push(PendingCheckpoint{end,row,remaining:all,anchor});
        }
    }
    let owner=worker.inner.clone();
    owner.reserve_output_flush()?;
    let physical=state.clone();
    batch.join_copy(py,state.clone(),async move {
        let (result,confirmed)=owner.flush_output_copies_with_fence().await;
        if let Err(error)=result {return CopyOutcome{result:Err(error),physical:if confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}};}
        let mut resources=physical.resources.lock();
        let Some(pending)=resources.forward.pending_checkpoints.iter_mut().find(|pending|pending.end==end && pending.row==row) else {
            return CopyOutcome::confirmed(Err(DataFlowError::Stale("native checkpoint pending row disappeared".into())));
        };
        pending.remaining=after;pending.anchor|=anchor||prior_anchor;
        if pending.remaining.is_empty() {
            resources.forward.pending_checkpoints.retain(|pending|pending.end!=end || pending.row!=row);
            resources.forward.checkpoint_forward_end=resources.forward.checkpoint_forward_end.max(end);
            resources.forward.checkpoint_recent.retain(|(_,prior_row)|*prior_row!=row);
            resources.forward.checkpoint_recent.push((end,row));
        }
        CopyOutcome::with_fence(Ok(Value::Null),confirmed)
    })?;
    if (anchor||prior_anchor) && !state.resources.lock().forward.pending_checkpoints.iter().any(|pending|pending.end==end && pending.row==row) {
        complete_anchor(batch,py,&batch.rows[index],end)?;
    }
    Ok(row)
}
fn complete_anchor(batch:&NativeForwardBatch,py:Python<'_>,request:&RequestRow,end:usize)->PyResult<()> {
    if request.state.plan.metadata.get("native_checkpoint_staging").is_some_and(|value|!value.is_null()) {
        staging(batch,py,request,"complete_checkpoint_staging",json!({"participant":request.context.rank,"end":end,"hashes":null}))?;
    }
    let mut resources=request.state.resources.lock();
    let row=resources.forward.checkpoint_recent.iter().find(|(point,_)|*point==end)
        .map(|(_,row)|*row).ok_or_else(authority_changed)?;
    resources.forward.completed_anchors.insert(end,row);
    resources.forward.checkpoint_anchor_end=resources.forward.checkpoint_anchor_end.max(end);
    Ok(())
}

pub(super) fn restore_required(batch:&NativeForwardBatch,request:&NativePreparedRequest,begin:usize)->PyResult<bool> {
    let state=batch.numerical_state(request)?;
    let Some(restore)=&state.plan.restore else {return Ok(false);};
    if state.resources.lock().forward.restored {return Ok(false);}
    if restore.end==0 {return Ok(false);}
    if restore.end!=begin {return Err(PyValueError::new_err("restored state does not represent the first forward prefix"));}
    Ok(true)
}
pub(super) fn restore(batch:&mut NativeForwardBatch,py:Python<'_>,request:&NativePreparedRequest,begin:usize,
    targets:Vec<(String,Vec<(usize,Py<PyAny>)>)>,schema:&Bound<'_,PyAny>)->PyResult<()> {
    batch.check_host()?;
    if !restore_required(batch,request,begin)? {return Ok(());}
    let schema:BTreeMap<String,TensorSpec>=serde_json::from_value(crate::value::capture(schema)?)
        .map_err(|error|PyValueError::new_err(error.to_string()))?;
    restore_typed(batch,py,request,begin,targets,schema)
}
pub(super) fn restore_typed(batch:&mut NativeForwardBatch,py:Python<'_>,request:&NativePreparedRequest,begin:usize,
    targets:Vec<(String,Vec<(usize,Py<PyAny>)>)>,schema:BTreeMap<String,TensorSpec>)->PyResult<()> {
    batch.check_host()?;
    let state=batch.numerical_state(request)?;
    if !restore_required(batch,request,begin)? {return Ok(());}
    let target_count=targets.len();
    let mut targets=targets.into_iter().collect::<BTreeMap<_,_>>();
    if targets.len()!=target_count {return Err(PyValueError::new_err("restore repeats a numerical state field"));}
    let index=batch.rows.iter().position(|row|Arc::ptr_eq(&row.state,&state)).ok_or_else(authority_changed)?;
    let restore=state.plan.restore.as_ref().expect("validated restore");
    let names=restore.fields.iter().map(|field|field.key.field.as_str()).collect::<BTreeSet<_>>();
    if names.len()!=restore.fields.len() || names!=schema.keys().map(String::as_str).collect::<BTreeSet<_>>()
        || names!=targets.keys().map(String::as_str).collect::<BTreeSet<_>>() {
        return Err(PyValueError::new_err("restore does not cover the complete rank state"));
    }
    let stream=if batch.rows[index].context.host {None}else{Some(batch.rows[index].context.stream)};
    // Preserve first-field capability order from the original acquired restore
    // descriptor; no nondeterministic map order or parallel alias writes.
    let mut groups:Vec<(CapabilityRef,NativeGrant,Vec<_>)>=Vec::new();
    for field in &restore.fields {
        let expected=&schema[&field.key.field];
        if field.spec.dtype!=expected.dtype || field.spec.shape!=expected.shape
            || expected.byte_len().map_err(crate::client::error)?!=field.bytes {
            return Err(PyValueError::new_err("checkpoint payload geometry differs from backend state"));
        }
        let group=match groups.iter().position(|(cap,_,_)|*cap==field.source) {
            Some(index)=>index,
            None=>{
                let grant=batch.rows[index]._borrowed.as_mut().ok_or_else(authority_changed)?.projection().grant_capability(field.source)?.clone();
                groups.push((field.source,grant,Vec::new()));groups.len()-1
            }
        };
        let segments=field.segments.iter().map(|segment|(segment.index,segment.offset,segment.bytes)).collect::<Vec<_>>();
        for (offset,tensor) in targets.remove(&field.key.field).ok_or_else(authority_changed)? {
            groups[group].2.push((tensor,offset,field.bytes,segments.clone(),field.spec.dtype,stream));
        }
    }
    let copies=groups.into_iter().map(|(_,grant,bindings)|crate::grant::PreparedSegmentCopy::restore_planned(py,grant,bindings))
        .collect::<PyResult<Vec<_>>>()?;
    let completed=state.clone();
    batch.join_copy(py,state,async move {
        let (result, confirmed) = crate::grant::PreparedSegmentCopy::run_batch_outcome(copies).await;
        if let Err(error) = result {
            return CopyOutcome{result:Err(error),physical:if confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}};
        }
        completed.resources.lock().forward.restored=true;
        CopyOutcome::with_fence(Ok(Value::Null),confirmed)
    }).map(|_|())
}

/// Restore the selected physically completed terminal row into the SAME model
/// tensor planes. This runs on the original numerical host before it clears
/// projections and before activation checkpoints are recorded. Source grants,
/// row choice, destination slots and copy receipt all remain the original ones.
pub(super) fn restore_terminal(py:Python<'_>,state:&Arc<PreparedRequestState>,borrowed:ProjectionBorrow)
    ->PyResult<ProjectionBorrow> {
    if !state.plan.session_hold || !state.compute_started() || state.generation_unsuccessful_owned().map_err(crate::client::error)? {
        return Ok(borrowed);
    }
    let mut fast_d2d = None;
    let selected={
        let resources=state.resources.lock();
        resources.forward.ensure_completion_confirmed()?;
        if resources.forward.terminal_restored || !state.plan.outputs.iter().any(|g|g.name=="state_checkpoint") {return Ok(borrowed);}
        let end=resources.forward.requested_terminal_end.ok_or_else(||PyValueError::new_err("held terminal lacks numerical endpoint"))?;
        if end==state.accepted_end() {return Ok(borrowed);}
        if !resources.forward.pending_checkpoints.is_empty() {return Err(PyValueError::new_err("held terminal snapshot fields are incomplete"));}
        if let Some(ring) = resources.forward.device_checkpoint_ring.as_ref() {
            if let Some(&(_, ring_slot)) = ring.recent.iter().find(|&&(point, _)| point == end) {
                if ring_slot != usize::MAX && ring.ring_tensor.is_some() {
                    let (layout, slots) = resources.forward.terminal_layout.as_ref()
                        .ok_or_else(|| PyValueError::new_err("held terminal lacks original numerical planes"))?;
                    let context = resources.context.ok_or_else(authority_changed)?;
                    if !context.host && context.ordinal == ring.ordinal && context.stream == ring.stream {
                        fast_d2d = Some((
                            end,
                            ring.ring_base_ptr,
                            ring_slot,
                            layout.clone_numerical(py),
                            slots.clone(),
                            context,
                        ));
                    }
                }
            }
        }
        if fast_d2d.is_some() {
            None
        } else {
            let row=resources.forward.checkpoint_recent.iter().find(|(point,_)|*point==end).map(|(_,row)|*row)
                .ok_or_else(||PyValueError::new_err("accepted terminal state has no completed native snapshot"))?;
            let (layout,slots)=resources.forward.terminal_layout.as_ref().ok_or_else(||PyValueError::new_err("held terminal lacks original numerical planes"))?;
            Some((end,row,layout.clone_numerical(py),slots.clone(),resources.context.ok_or_else(authority_changed)?))
        }
    };
    if let Some((end, ring_base_ptr, ring_slot, layout, slots, context)) = fast_d2d {
        let copies = layout.d2d_restore_copies(state, end, &slots, ring_base_ptr, ring_slot)?;
        unsafe {
            omni_flow_data_flow_v2::memory::enqueue_device_to_device_copies(
                context.ordinal,
                context.stream,
                &copies,
            ).map_err(crate::client::error)?;
        }
        state.resources.lock().forward.terminal_restored = true;
        return Ok(borrowed);
    }
    let (end,row,layout,slots,context)=selected.expect("non-fast-path terminal restore selection");
    let targets=layout.terminal_restore_targets(py,state,end,&slots,context)?;
    let schema=layout.schema();
    let mut borrowed=borrowed;
    let source=destination_owned(state,&mut borrowed,context.rank,row)?;
    let fields=source.fields.into_iter().map(|field|(field.name.clone(),field)).collect::<BTreeMap<_,_>>();
    if fields.keys().ne(schema.keys()) || targets.len()!=fields.len() {
        return Err(PyValueError::new_err("terminal restore does not cover complete recurrent/window/auxiliary state"));
    }
    let stream=if context.host {None}else{Some(context.stream)};
    let mut bindings=Vec::new();
    for (name,targets) in targets {
        let field=fields.get(&name).ok_or_else(authority_changed)?;
        let expected=&schema[&name];
        if field.spec.dtype!=expected.dtype || field.spec.shape!=expected.shape {
            return Err(PyValueError::new_err("terminal snapshot schema differs from original numerical planes"));
        }
        let bytes=expected.byte_len().map_err(crate::client::error)?;
        for (offset,tensor) in targets {
            let parsed=crate::grant::TensorCopy::capture(py,tensor.clone_ref(py),stream,true)?;
            let spec=parsed.pending_spec()?;
            if spec.dtype!=expected.dtype || offset.checked_add(spec.byte_len().map_err(crate::client::error)?).is_none_or(|stop|stop>bytes) {
                return Err(PyValueError::new_err("terminal restore target exceeds original snapshot field"));
            }
            bindings.push((tensor,field.index,field.offset.checked_add(offset).ok_or_else(authority_changed)?,stream));
        }
    }
    let copy=PreparedTensorCopy::restore(py,source.grant,bindings)?;
    let progress=state.progress()?;
    let completed=state.clone();
    let (result,returned)=NativeForwardBatch::join_copy_receipt_on_progress(py,state.clone(),&progress,move |receipt| {
        let mut moved=ProjectionOnCopy::new(borrowed,receipt);
        async move {
            let (result,confirmed)=copy.run_outcome().await;
            if result.is_ok() && confirmed {completed.resources.lock().forward.terminal_restored=true;}
            let returned=moved.take();
            (CopyOutcome{result:result.map(|()|Value::Null),physical:if confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}},returned)
        }
    })?;
    result.map_err(Failure::into_python)?;
    returned.ok_or_else(||PyRuntimeError::new_err("terminal restore lost its original numerical projection"))
}
