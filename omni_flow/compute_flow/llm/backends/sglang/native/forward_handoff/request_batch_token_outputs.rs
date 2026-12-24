//! Explicit token-indexed numerical output planes. The original capturer owns
//! pinned-host allocation and shutdown; this binding supplies only tensor views.
//! Request grants, output frontiers and completion stay on the original batch.
use super::*;
use super::driver::NativeNumericalInvocation;
use omni_flow_data_flow_v2::{tmp_param::TensorSpec,weight_share::Dtype};
use pyo3::types::PySlice;

#[pyclass(name="NativeTokenOutputLayout",frozen)]
pub(crate) struct NativeTokenOutputLayout {
    pid:u32,field:String,host:Py<PyAny>,table:Py<PyAny>,
    host_spec:TensorSpec,table_spec:TensorSpec,host_ptr:usize,table_ptr:usize,
}
#[derive(Clone)]
pub(super) struct TokenOutputCoordinate {pool:usize,start:usize}
pub(super) struct PendingTokenOutput {
    layout:Py<NativeTokenOutputLayout>,coordinates:Vec<Option<TokenOutputCoordinate>>,
}
#[pymethods]
impl NativeTokenOutputLayout {
    #[new]
    #[pyo3(signature=(field,host,table,stream=None))]
    fn new(py:Python<'_>,field:String,host:Py<PyAny>,table:Py<PyAny>,stream:Option<u64>)->PyResult<Self> {
        let host_spec=crate::grant::TensorCopy::capture(py,host.clone_ref(py),None,false)?.pending_spec()?.clone();
        let table_spec=crate::grant::TensorCopy::capture(py,table.clone_ref(py),stream,false)?.pending_spec()?.clone();
        if field.is_empty() || host.bind(py).getattr("device")?.getattr("type")?.extract::<String>()?!="cpu"
            || host_spec.shape.len()<2 || host_spec.shape[0]==0 || table_spec.shape.len()!=2
            || table_spec.shape.contains(&0) || !matches!(table_spec.dtype,Dtype::I32|Dtype::I64) {
            return Err(PyValueError::new_err("invalid token-indexed numerical output planes"));
        }
        let host_ptr=host.bind(py).call_method0("data_ptr")?.extract()?;
        let table_ptr=table.bind(py).call_method0("data_ptr")?.extract()?;
        Ok(Self{pid:std::process::id(),field,host,table,host_spec,table_spec,host_ptr,table_ptr})
    }
}
impl NativeTokenOutputLayout {
    fn check(&self,py:Python<'_>)->PyResult<()> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("token output layout inherited across fork"));}
        for (tensor,spec,pointer) in [(&self.host,&self.host_spec,self.host_ptr),(&self.table,&self.table_spec,self.table_ptr)] {
            if tensor.bind(py).getattr("shape")?.extract::<Vec<usize>>()?!=spec.shape
                || tensor.bind(py).call_method0("data_ptr")?.extract::<usize>()?!=pointer {
                return Err(PyValueError::new_err("token output pool changed; quiescent numerical rebind required"));
            }
        }
        Ok(())
    }
}
fn token_slice<'py>(py:Python<'py>,value:&Bound<'py,PyAny>,start:usize,end:usize)->PyResult<Bound<'py,PyAny>> {
    value.get_item(PySlice::new(py,isize::try_from(start).map_err(|_|authority_changed())?,
        isize::try_from(end).map_err(|_|authority_changed())?,1))
}
impl NativeNumericalInvocation {
    pub(super) fn capture_token_outputs(&mut self,py:Python<'_>,layout:&Py<NativeTokenOutputLayout>,
        output:&Bound<'_,PyAny>,requests:&[Py<PyAny>])->PyResult<()> {
        let binding=layout.borrow(py);binding.check(py)?;
        let coordinates=requests.iter().map(|request| {
            let request=request.bind(py);
            if !request.getattr("return_routed_experts")?.extract::<bool>()? {return Ok(None);}
            let pool=request.getattr("kv")?.getattr("req_pool_idx")?.extract::<usize>()?;
            let start=request.getattr("routed_experts_start_len")?.extract::<usize>()?;
            if pool>=binding.table_spec.shape[0] {return Err(PyValueError::new_err("token output request row is outside actual token table"));}
            Ok(Some(TokenOutputCoordinate{pool,start}))
        }).collect::<PyResult<Vec<_>>>()?;
        let snapshot=output.getattr("routed_experts_output")?;
        self.execution()?.scope().with_batch(|batch| {
            if coordinates.len()!=batch.rows.len() {return Err(authority_changed());}
            // Native forwards explicitly request the original device snapshot.
            // Its tensors must be handed to the original receipt before the
            // result is cleared or another forward can reuse capturer storage.
            if snapshot.is_none() {return Err(PyValueError::new_err("native token output requires its actual forward snapshot"));}
            {
                let locations=snapshot.getattr("out_cache_loc")?;
                let values=snapshot.getattr("topk")?;
                let host=snapshot.getattr("host_cache")?.getattr("buffer")?;
                if host.call_method0("data_ptr")?.extract::<usize>()?!=binding.host_ptr
                    || host.getattr("shape")?.extract::<Vec<usize>>()?!=binding.host_spec.shape {
                    return Err(PyValueError::new_err("actual token snapshot belongs to a replaced capturer"));
                }
                let index=batch.rows.iter().position(|row|!row.failed).unwrap_or(0);
                let context=batch.rows[index].context;
                batch.materialize_numerical_checked(py,index,|receipt| {
                    receipt.retain_numerical_sources(vec![snapshot.clone().unbind(),locations.clone().unbind(),values.clone().unbind(),binding.host.clone_ref(py)]);
                    let mut uncertain=Vec::new();
                    let result=(|| {
                    for source in [&locations,&values] {
                        let device=source.getattr("device")?;
                        if omni_native_runtime::accelerator::AcceleratorKind::is_known(
                            &device.getattr("type")?.extract::<String>()?,
                        )
                            && (context.host || device.getattr("index")?.extract::<u32>()?!=context.ordinal) {
                            uncertain.push(Failure::from(DataFlowError::Quarantined("token snapshot was produced on an undeclared numerical device".into())));
                            return Err(PyRuntimeError::new_err("token snapshot actual device has no original completion proof"));
                        }
                    }
                    // Exact original TopkCaptureOutput.finalize numerical
                    // semantics, after synchronous numerical D2H completion.
                    let locations=locations.call_method0("cpu")?;
                    receipt.retain_numerical_sources(vec![locations.clone().unbind()]);
                    let values=values.call_method0("cpu")?;
                    receipt.retain_numerical_sources(vec![values.clone().unbind()]);
                    binding.host.bind(py).set_item(locations,values)?;
                    Ok(())
                    })();(result,uncertain)
                })?;
            }
            Ok(())
        })?;
        // The original receipt now owns/completed this exact snapshot. Never
        // clear it earlier: error/Unknown paths retain its source evidence.
        output.setattr("routed_experts_output",py.None())?;
        drop(binding);
        let pending=PendingTokenOutput{layout:layout.clone_ref(py),coordinates};
        let verify=self.execution()?.scope().with_batch(|batch|Ok(batch.verify_proposal))?;
        if verify {
            if self.pending_token_output.is_some() {return Err(authority_changed());}
            self.pending_token_output=Some(pending);Ok(())
        }else{self.capture_token_rows(py,pending)}
    }

    pub(super) fn capture_accepted_token_outputs(&mut self,py:Python<'_>)->PyResult<()> {
        if let Some(pending)=self.pending_token_output.take() {self.capture_token_rows(py,pending)?;}
        Ok(())
    }
    fn capture_token_rows(&self,py:Python<'_>,pending:PendingTokenOutput)->PyResult<()> {
        let binding=pending.layout.borrow(py);binding.check(py)?;
        self.execution()?.scope().with_batch(|batch| {
            let mut plans=Vec::new();
            for (index,(row,coordinate)) in batch.rows.iter_mut().zip(&pending.coordinates).enumerate() {
                let Some(coordinate)=coordinate else{continue;};if row.failed {continue;}
                let end=checked_end(row.begin,row.count)?;
                if end>binding.table_spec.shape[1] {return Err(PyValueError::new_err("token output range exceeds actual token table"));}
                let start=coordinate.start.min(end);
                let groups=row.state.plan.outputs.iter().enumerate().filter(|(_,group)|
                    !matches!(group.name.as_str(),"primary"|"state_checkpoint") && group.names.contains(&binding.field))
                    .map(|(index,_)|index).collect::<Vec<_>>();
                if groups.len()!=1 {return Err(PyValueError::new_err("requested token output lacks one admitted field producer"));}
                // Numeric selection uses the ORIGINAL confirmed field cursor.
                // Do not repeatedly gather/clone the already copied prefix on
                // every decode. Core capture still validates every range and
                // advances this same cursor only after its actual copy fence.
                let ready=row._borrowed.as_mut().ok_or_else(authority_changed)?.projection()
                    .output_field_ready_owned(groups[0],&binding.field).map_err(crate::client::error)?;
                let first=start.checked_add(ready).ok_or_else(authority_changed)?.min(end);
                plans.push((index,groups[0],start,first,end,coordinate.pool));
            }
            let mut outputs=Vec::new();
            for (index,group,start,first,end,pool) in plans {
                if end==first {continue;}
                let source=batch.materialize_numerical(py,index,|receipt| {
                    receipt.retain_numerical_sources(vec![binding.host.clone_ref(py),binding.table.clone_ref(py)]);
                    let positions=token_slice(py,&binding.table.bind(py).get_item(pool)?,first,end)?;
                    receipt.retain_numerical_sources(vec![positions.clone().unbind()]);
                    // Preserve the original get_topk CPU clone and token-index
                    // lookup, including all cached-prefix numerical rows.
                    let positions=positions.call_method0("cpu")?.call_method0("clone")?;
                    receipt.retain_numerical_sources(vec![positions.clone().unbind()]);
                    let values=binding.host.bind(py).get_item(positions)?;
                    receipt.retain_numerical_sources(vec![values.clone().unbind()]);Ok(values.unbind())
                })?;
                let mut resources=batch.rows[index].state.resources.lock();
                let destination=NumericalOutputDestination::RoutedExperts{start};
                if resources.forward.output_destinations.get(&binding.field).is_some_and(|old|old!=&destination) {
                    return Err(PyValueError::new_err("token output response origin changed"));
                }
                resources.forward.output_destinations.insert(binding.field.clone(),destination);drop(resources);
                outputs.push(NumericalGroupOutputRow{request:index,group,start:first-start,count:end-first,source_offset:0,sources:vec![(binding.field.clone(),source)]});
            }
            if !outputs.is_empty(){batch.capture_group_rows(py,if batch.rows[0].context.host {None}else{Some(batch.rows[0].context.stream)},outputs)?;}
            Ok(())
        })
    }
}
