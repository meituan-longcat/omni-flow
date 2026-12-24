//! Startup-bound numerical output sources. Original typed output declarations
//! alone select grants, writers, capacities and frontiers; a source binding
//! describes tensor packing and never supplies a resource or close callback.
use super::*;
use super::driver::NativeNumericalInvocation;
use pyo3::types::{PyDict,PySlice};

#[derive(Clone)]
pub(super) struct NumericalOutputBinding {field:String,path:Vec<String>,forward_rows:bool,destination:NumericalOutputDestination}
pub(super) struct PendingNumericalOutput {binding:NumericalOutputBinding,value:Py<PyAny>,widths:Vec<usize>}

pub(super) fn parse_bindings(values:Vec<(String,Vec<String>,bool,String)>)->PyResult<Vec<NumericalOutputBinding>> {
    let mut fields=HashSet::new();
    values.into_iter().map(|(field,path,forward_rows,destination)| {
        let destination=match destination.as_str() {"hidden_states"=>NumericalOutputDestination::HiddenStates,"customized_info"=>NumericalOutputDestination::CustomizedInfo,_=>return Err(PyValueError::new_err("invalid numerical output destination"))};
        if field.is_empty() || path.is_empty() || path.iter().any(String::is_empty)
            || (field=="*" && forward_rows) || !fields.insert(field.clone()) {
            return Err(PyValueError::new_err("invalid numerical output source contract"));
        }
        Ok(NumericalOutputBinding{field,path,forward_rows,destination})
    }).collect()
}
fn slice<'py>(py:Python<'py>,value:&Bound<'py,PyAny>,begin:usize,end:usize)->PyResult<Bound<'py,PyAny>> {
    value.get_item(PySlice::new(py,isize::try_from(begin).map_err(|_|authority_changed())?,isize::try_from(end).map_err(|_|authority_changed())?,1))
}
fn physical_stride(rows:usize,widths:&[usize])->PyResult<Option<usize>> {
    let logical=widths.iter().try_fold(0usize,|sum,width|sum.checked_add(*width).ok_or_else(authority_changed))?;
    if rows==logical {return Ok(None);}
    if !widths.is_empty() && rows%widths.len()==0 && rows/widths.len()>=widths.iter().copied().max().unwrap_or(0) {return Ok(Some(rows/widths.len()));}
    Err(PyValueError::new_err(format!("numerical output is neither dense nor uniformly padded: rows={rows}, forward_widths={widths:?}")))
}
fn is_subscribed_output(batch:&NativeForwardBatch,field:&str)->bool {
    batch.rows.iter().any(|row|!row.failed && row.state.plan.outputs.iter()
        .filter(|group|!matches!(group.name.as_str(),"primary"|"state_checkpoint"))
        .any(|group|group.names.iter().any(|name|name==field)))
}

impl NativeNumericalInvocation {
    pub(super) fn capture_bound_outputs(&mut self,py:Python<'_>,output:&Bound<'_,PyAny>,bindings:&[NumericalOutputBinding])->PyResult<()> {
        let (verify,widths,subscribed_fields)=self.execution()?.scope().with_batch(|batch| {
            let mut subscribed=HashSet::new();
            for row in &batch.rows {
                if row.failed {continue;}
                for group in &row.state.plan.outputs {
                    if !matches!(group.name.as_str(),"primary"|"state_checkpoint") {
                        subscribed.extend(group.names.iter().cloned());
                    }
                }
            }
            let widths=if subscribed.is_empty() {Vec::new()}else{batch.rows.iter().map(|row|row.count).collect::<Vec<_>>()};
            Ok((batch.verify_proposal,widths,subscribed))
        })?;
        let mut sources=Vec::new();let mut seen=HashSet::new();
        for binding in bindings {
            let mut value=output.clone();
            for component in &binding.path {
                if value.is_none() {break;}
                value=match value.getattr(component.as_str()) {
                    Ok(attr)=>attr,
                    Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)=>py.None().into_bound(py),
                    Err(err)=>return Err(err),
                };
            }
            if value.is_none() {
                if subscribed_fields.contains(&binding.field) {return Err(PyValueError::new_err("declared numerical output source is absent"));}
                continue;
            }
            if binding.field=="*" {
                for (field,value) in value.downcast::<PyDict>()?.iter() {
                    let field=field.extract::<String>()?;
                    if !seen.insert(field.clone()) {return Err(PyValueError::new_err("numerical output source field is bound twice"));}
                    let mut binding=binding.clone();binding.field=field;
                    sources.push(PendingNumericalOutput{binding,value:value.unbind(),widths:widths.clone()});
                }
            }else {
                if !seen.insert(binding.field.clone()) {return Err(PyValueError::new_err("numerical output source field is bound twice"));}
                if binding.forward_rows && !subscribed_fields.contains(&binding.field) {continue;}
                sources.push(PendingNumericalOutput{binding:binding.clone(),value:value.unbind(),widths:widths.clone()});
            }
        }
        if verify {if !self.pending_outputs.is_empty() {return Err(authority_changed());}self.pending_outputs=sources;Ok(())}
        else if sources.is_empty() {Ok(())}
        else {self.capture_output_sources(py,sources,false)}
    }

    pub(super) fn capture_verified_outputs(&mut self,py:Python<'_>)->PyResult<()> {
        let sources=std::mem::take(&mut self.pending_outputs);
        if sources.is_empty() {return Ok(());}
        self.capture_output_sources(py,sources,true)
    }

    fn capture_output_sources(&self,py:Python<'_>,sources:Vec<PendingNumericalOutput>,verified:bool)->PyResult<()> {
        self.execution()?.scope().with_batch(|batch| {
            let tensor=py.import("torch")?.getattr("Tensor")?;
            // All source shapes/row packing and field-to-group uniqueness are
            // checked before starting an original numerical/copy receipt.
            let mut planned=Vec::new();let mut metadata=Vec::new();
            for mut source in sources {
                // Startup bindings also describe model-local numerical values
                // (for example one final hidden row used by the sampler). Only
                // an admitted output producer requests a forward-row export.
                // Its presence in any successful row still requires validating
                // the complete cohort's dense/padded source layout below.
                if source.binding.forward_rows && !is_subscribed_output(batch,&source.binding.field) {continue;}
                if source.value.bind(py).is_instance(&py.import("numpy")?.getattr("ndarray")?)? {
                    source.value=py.import("torch")?.call_method1("from_numpy",(source.value.bind(py),))?.unbind();
                }
                let value=source.value.bind(py);
                if !value.is_instance(&tensor)? {
                    if source.binding.forward_rows {return Err(PyValueError::new_err("forward output source must be a Tensor"));}
                    let value=crate::value::capture(value)?;
                    let Value::Array(values)=value else {return Err(PyValueError::new_err("numerical metadata must have one value per request"));};
                    if values.len()!=batch.rows.len() || batch.rows.iter().any(|row|row.state.plan.outputs.iter().any(|group|group.names.contains(&source.binding.field))) {
                        return Err(PyValueError::new_err("metadata cannot replace a declared Tensor output"));
                    }
                    metadata.push((source.binding.field,values));continue;
                }
                let shape=value.getattr("shape")?.extract::<Vec<usize>>()?;
                let rows=*shape.first().ok_or_else(||PyValueError::new_err("numerical output requires a row axis"))?;
                let stride=if source.binding.forward_rows {physical_stride(rows,&source.widths)?}else {
                    if rows!=batch.rows.len() {return Err(PyValueError::new_err("per-request numerical output rows differ from the original cohort"));}Some(1)
                };
                let mut offset=0usize;let mut selections=Vec::new();
                for (index,row) in batch.rows.iter_mut().enumerate() {
                    let physical=stride.unwrap_or(source.widths[index]);let source_offset=offset;
                    offset=offset.checked_add(physical).ok_or_else(authority_changed)?;
                    if row.failed {continue;}
                    let groups=row.state.plan.outputs.iter().enumerate().filter(|(_,group)|!matches!(group.name.as_str(),"primary"|"state_checkpoint")
                        && group.names.contains(&source.binding.field)).map(|(index,_)|index).collect::<Vec<_>>();
                    if groups.len()>1 {return Err(PyValueError::new_err("numerical output field belongs to multiple admitted groups"));}
                    let Some(group)=groups.first().copied() else {if source.binding.forward_rows {continue;}return Err(PyValueError::new_err("numerical Tensor field has no admitted output producer"));};
                    let start=if source.binding.forward_rows {row.begin.checked_sub(row.state.plan.prefix_len).ok_or_else(authority_changed)?}
                        else {row._borrowed.as_mut().ok_or_else(authority_changed)?.projection().output_field_ready_owned(group,&source.binding.field).map_err(crate::client::error)?};
                    let count=if source.binding.forward_rows {row.count}else{1};
                    if count>0 {
                        let mut resources=row.state.resources.lock();
                        if resources.forward.output_destinations.get(&source.binding.field).is_some_and(|old|old!=&source.binding.destination) {return Err(PyValueError::new_err("numerical output destination changed"));}
                        resources.forward.output_destinations.insert(source.binding.field.clone(),source.binding.destination.clone());
                        selections.push((index,group,start,count,source_offset));
                    }
                }
                planned.push((source,selections));
            }
            for (source,selections) in planned {
                let mut rows=Vec::new();
                for (index,group,start,count,offset) in selections {
                    let value=if verified && source.binding.forward_rows {
                        let path=batch.rows[index].accepted_path.clone();
                        if path.len()!=count {return Err(authority_changed());}
                        batch.materialize_numerical(py,index,|receipt| {
                            receipt.retain_numerical_sources(vec![source.value.clone_ref(py)]);
                            let options=PyDict::new(py);options.set_item("device",source.value.bind(py).getattr("device")?)?;
                            options.set_item("dtype",py.import("torch")?.getattr("int64")?)?;
                            let indices=py.import("torch")?.call_method("tensor",(path.iter().map(|step|offset+step).collect::<Vec<_>>(),),Some(&options))?;
                            receipt.retain_numerical_sources(vec![indices.clone().unbind()]);
                            let selected=source.value.bind(py).call_method1("index_select",(0,indices))?;
                            receipt.retain_numerical_sources(vec![selected.clone().unbind()]);Ok(selected.unbind())
                        })?
                    }else {slice(py,source.value.bind(py),offset,checked_end(offset,count)?)?.unbind()};
                    rows.push(NumericalGroupOutputRow{request:index,group,start,count,source_offset:0,sources:vec![(source.binding.field.clone(),value)]});
                }
                if !rows.is_empty() {batch.capture_group_rows(py,if batch.rows[0].context.host {None}else{Some(batch.rows[0].context.stream)},rows)?;}
            }
            for (field,values) in metadata {for (index,row) in batch.rows.iter().enumerate() {if !row.failed {let mut resources=row.state.resources.lock();
                if resources.forward.output_destinations.contains_key(&field) {return Err(PyValueError::new_err("JSON output collides with a numerical Tensor destination"));}
                resources.forward.customized_metadata.entry(field.clone()).or_insert_with(||json!([])).as_array_mut().ok_or_else(authority_changed)?.push(values[index].clone());}}}
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]fn dense_and_padded_numeric_layouts_preserve_row_offsets(){assert_eq!(physical_stride(5,&[3,2]).unwrap(),None);assert_eq!(physical_stride(8,&[3,2]).unwrap(),Some(4));assert!(physical_stride(7,&[3,2]).is_err());}
    #[test]fn one_last_row_per_request_cannot_satisfy_a_declared_forward_export(){
        assert!(physical_stride(1,&[3]).is_err());
        assert!(physical_stride(2,&[3,2]).is_err());
        assert_eq!(physical_stride(5,&[3,2]).unwrap(),None);
        assert_eq!(physical_stride(8,&[3,2]).unwrap(),Some(4));
    }
    #[test]fn numerical_source_contract_rejects_ambiguous_duplicate_and_wildcard_forward(){assert!(parse_bindings(vec![("*".into(),vec!["value".into()],true,"hidden_states".into())]).is_err());assert!(parse_bindings(vec![("x".into(),vec!["value".into()],true,"hidden_states".into()),("x".into(),vec!["other".into()],false,"customized_info".into())]).is_err());}
}
