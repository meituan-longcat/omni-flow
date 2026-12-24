use super::*;

/// Original decode/mixed hook contract: only declared Tensor identities may be
/// returned. Non-Tensor numerical metadata may be replaced across packed rows.
pub(super) fn merge_input_updates(py:Python<'_>,buffers:&Bound<'_,pyo3::types::PyDict>,updates:&Bound<'_,PyAny>)->PyResult<()> {
    let tensor=py.import("torch")?.getattr("Tensor")?;
    for (key,value) in updates.downcast::<pyo3::types::PyDict>()?.iter() {
        if value.is_instance_of::<pyo3::types::PyBool>() && value.is_truthy()? && buffers.contains(&key)? {continue;}
        if value.is_instance(&tensor)? {
            let current=buffers.get_item(&key)?.ok_or_else(||PyValueError::new_err("model returned undeclared request-cache tensor"))?;
            if !current.is(&value) {return Err(PyValueError::new_err("model request-cache input collision"));}
        }else{buffers.set_item(key,value)?;}
    }
    Ok(())
}

/// A reference to the engine's existing numerical v2p Tensor. This owns no
/// placement map: every write is derived again from the original request grants.
pub(super) struct StateTranslation {
    table:Py<PyAny>, source:String, destination:String, reserved:usize,
    padding:Vec<(usize,usize)>, rows:usize, destination_capacity:usize,
}
impl StateTranslation {
    pub(super) fn capture(py:Python<'_>,binding:(Py<PyAny>,String,usize,Vec<(usize,usize)>,usize),
        destination:Option<&str>,device:&str)->PyResult<Self> {
        let (table,source,reserved,padding,destination_capacity)=binding;
        let destination=destination.filter(|value|!value.is_empty()).ok_or_else(||PyValueError::new_err("state translation requires an actual destination resource group"))?;
        let tensor=table.bind(py);
        let torch=py.import("torch")?;
        let shape=tensor.getattr("shape")?.extract::<Vec<usize>>()?;
        if source.is_empty() || source==destination || !tensor.is_instance(&torch.getattr("Tensor")?)?
            || shape.len()!=1 || shape[0]==0 || !tensor.getattr("dtype")?.is(&torch.getattr("int32")?)
            || tensor.getattr("device")?.str()?.to_str()?!=device
            || padding.len()!=2 || padding[0].0==padding[1].0 || padding[0].1==padding[1].1
            || padding.iter().any(|(left,right)|*left==0 || *left>=shape[0] || *right==0 || *right>destination_capacity) {
            return Err(PyValueError::new_err("invalid original numerical state translation binding"));
        }
        Ok(Self{table,source,destination:destination.into(),reserved,padding,rows:shape[0],destination_capacity})
    }
    fn pairs(&self,state:&crate::retained_forward::request_state::PreparedRequestState)->PyResult<Vec<(usize,usize)>> {
        let source=state_slot_geometry(state,&self.source)?;
        let destination=state_slot_geometry(state,&self.destination)?;
        translation_pairs(source,destination,self.reserved,self.rows,self.destination_capacity,&self.padding)
    }
    fn write(&self,py:Python<'_>,receipt:&Arc<CopyReceipt>,pairs:&[(usize,usize)])->PyResult<()> {
        let table=self.table.bind(py);
        receipt.retain_numerical_sources(vec![self.table.clone_ref(py)]);
        let torch=py.import("torch")?;
        let options=pyo3::types::PyDict::new(py);
        options.set_item("device",table.getattr("device")?)?;
        options.set_item("dtype",torch.getattr("int64")?)?;
        let indices=torch.call_method("tensor",(pairs.iter().map(|(left,_)|*left).collect::<Vec<_>>(),),Some(&options))?;
        receipt.retain_numerical_sources(vec![indices.clone().unbind()]);
        options.set_item("dtype",table.getattr("dtype")?)?;
        let values=torch.call_method("tensor",(pairs.iter().map(|(_,right)|*right).collect::<Vec<_>>(),),Some(&options))?;
        receipt.retain_numerical_sources(vec![values.clone().unbind()]);
        table.call_method1("index_copy_",(0,indices,values))?;
        Ok(())
    }
}
fn translation_pairs(source:(Vec<usize>,Vec<usize>),mut destination:(Vec<usize>,Vec<usize>),
    reserved:usize,rows:usize,destination_capacity:usize,padding:&[(usize,usize)])->PyResult<Vec<(usize,usize)>> {
    if destination.1.len()<reserved {return Err(PyValueError::new_err("auxiliary state lacks reserved compute workspace"));}
    if destination.0.iter().chain(&destination.1).any(|slot|*slot==0 || *slot>destination_capacity
        || padding.iter().any(|(_,destination)|slot==destination)) {
        return Err(PyValueError::new_err("native destination state exceeds capacity or aliases padding"));
    }
    destination.1.truncate(destination.1.len()-reserved);
    if source.0.len()!=1 || destination.0.len()!=1 || source.1.len()!=destination.1.len() {
        return Err(PyValueError::new_err("auxiliary native state role counts differ"));
    }
    let pairs=source.0.into_iter().chain(source.1).zip(destination.0.into_iter().chain(destination.1)).collect::<Vec<_>>();
    if pairs.iter().any(|(left,right)|*left==0 || *left>=rows || *right==0
        || padding.iter().any(|(source,destination)|left==source || right==destination)) {
        return Err(PyValueError::new_err("native state translation aliases padding or exceeds source capacity"));
    }
    Ok(pairs)
}
impl NativeNumericalDriver {
    pub(super) fn bind_state_translations(&self,py:Python<'_>,invocation:&NativeNumericalInvocation)->PyResult<()> {
        if self.state_translation.is_none() && self.auxiliaries.iter().all(|driver|driver.borrow(py).state_translation.is_none()) {return Ok(());}
        let scope=invocation.execution()?.scope();
        let count=scope.with_batch(|batch|Ok(batch.rows.len()))?;
        for index in 0..count {
            let (_,stream_owner)=current_stream(py,&self.device)?;
            // Keep the actual driver/table alive, but derive each request's
            // numerical coordinates inside its original input receipt. Local
            // placement errors then settle on the row before Input agreement.
            let auxiliaries=self.auxiliaries.iter().map(|driver|driver.borrow(py)).collect::<Vec<_>>();
            scope.run_input_hook(py,index,|receipt| {
                if let Some(translation)=&self.state_translation {
                    let pairs=scope.with_batch(|batch|translation.pairs(&batch.rows[index].state))?;
                    translation.write(py,receipt,&pairs)?;
                }
                for auxiliary in &auxiliaries {if let Some(translation)=&auxiliary.state_translation {
                    let pairs=scope.with_batch(|batch|translation.pairs(&batch.rows[index].state))?;
                    translation.write(py,receipt,&pairs)?;
                }}
                Ok(())
            },|| {
                let actual=current_stream(py,&self.device).map(|(stream,_)|stream);
                let restored=restore_stream(py,stream_owner.as_ref());
                match (actual,restored) {
                    (Ok(stream),Ok(()))=>Ok(stream),
                    (Err(error),Ok(()))|(Ok(_),Err(error))=>Err(error),
                    (Err(primary),Err(cleanup))=>crate::sequence_cleanup::grouped("state translation stream observation and restoration failed",vec![primary,cleanup]).map(|()|unreachable!()),
                }
            }, stream_owner.as_ref())?;
        }
        // An invalid placement cannot supply a safe numerical recurrent index
        // for the first draft stage. Unlike a model hook's zeroable input row,
        // this is a whole preparation failure and agrees an abort before any
        // SG model collective. Never let an unfilled -1 table reach a kernel.
        if scope.with_batch(|batch|Ok(batch.rows.iter().any(|row|row.failed)))? {
            return Err(PyValueError::new_err("original numerical state translation preparation failed"));
        }
        Ok(())
    }
}

/// The original complete direct mask is copied again AFTER model_prefill, as
/// before migration. This returns only a numerical view, never another grant.
pub(super) fn direct_prompt_mask(py:Python<'_>,batch:&mut NativeForwardBatch,index:usize,
    begin:usize,count:usize)->PyResult<Option<Py<PyAny>>> {
    let row=batch.rows.get_mut(index).ok_or_else(authority_changed)?;
    let end=checked_end(begin,count)?;
    let direct=match &row.state.plan.inputs {
        Some(crate::request_plan::InputTree::Object(fields))=>fields.iter().any(|(name,value)|name=="multimodal_fill_mask"
            && matches!(value,crate::request_plan::InputTree::Tensor(_)))
            && begin>=row.state.plan.input_range.start && end<=row.state.plan.input_range.end,
        _=>false,
    };
    if !direct {return Ok(None);}
    let segments=row._borrowed.as_mut().ok_or_else(authority_changed)?.projection()
        .numeric_input_segments(py,"multimodal_fill_mask",begin..end,None)?;
    let (_,_,source)=segments.into_iter().rev().find(|(left,right,_)|*left==begin && *right==end).ok_or_else(authority_changed)?;
    source.map(Some).ok_or_else(authority_changed)
}

/// Materialize declared passthrough input tensors for one row inside its
/// active input-hook receipt. No capability leaves Rust; returned values are
/// read-only numerical Tensor views held alive by the same original receipt.
pub(super) fn passthrough_prompt_inputs(
    py: Python<'_>,
    batch: &mut NativeForwardBatch,
    index: usize,
) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
    let row = batch.rows.get_mut(index).ok_or_else(authority_changed)?;
    let names: Vec<String> = match row.state.plan.metadata.get("native_passthrough_input_names") {
        Some(Value::Array(items)) if !items.is_empty() => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        _ => return Ok(None),
    };
    if names.is_empty() {
        return Ok(None);
    }
    let projection = row
        ._borrowed
        .as_mut()
        .ok_or_else(authority_changed)?
        .projection();
    let views = projection.materialize_compute_views(py)?;
    let Some(inputs) = views.inputs.as_ref() else {
        return Ok(None);
    };
    let inputs_dict = inputs.bind(py).downcast::<pyo3::types::PyDict>()?;
    let selected = pyo3::types::PyDict::new(py);
    for name in &names {
        if let Some(value) = inputs_dict.get_item(name)? {
            selected.set_item(name, value)?;
        }
    }
    if selected.is_empty() {
        return Ok(None);
    }
    Ok(Some(selected.unbind()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn translation_uses_each_groups_owned_roles_and_reserved_workspace() {
        assert_eq!(translation_pairs((vec![3],vec![4]),(vec![8],vec![9,10]),1,16,16,&[(1,1),(2,2)]).unwrap(),vec![(3,8),(4,9)]);
        assert!(translation_pairs((vec![3],vec![4]),(vec![8],vec![9]),1,16,16,&[]).is_err());
        assert!(translation_pairs((vec![1],vec![]),(vec![8],vec![]),0,16,16,&[(1,1),(2,2)]).is_err());
        assert!(translation_pairs((vec![16],vec![]),(vec![8],vec![]),0,16,16,&[]).is_err());
    }
}
