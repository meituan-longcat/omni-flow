//! Thin Python parameter adapters for the Data Flow client API.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use omni_flow_data_flow_v2::{global_param::sequence::content,global_param::allocation_plan::PageAllocationIntent};
use pyo3::{exceptions::PyValueError,prelude::*};
use crate::{allocation_values,allocation_result};

/// Startup-only static placement compilation. This grants no remote authority.
#[pyfunction]
pub(crate) fn compile_model_management_groups(py:Python<'_>,declarations_json:String)->PyResult<String> {
    py.without_gil(move|| {
        use omni_flow_data_flow_v2::service::models::{ModelDomainDeclaration,compile_management_groups};
        if declarations_json.len()>omni_native_runtime::DEFAULT_MAX_FRAME_BYTES {return Err("management declaration frame bound".to_string());}
        let domains:Vec<ModelDomainDeclaration>=serde_json::from_str(&declarations_json).map_err(|error|error.to_string())?;
        let groups=compile_management_groups(&domains).map_err(|error|error.to_string())?;
        serde_json::to_string(&groups).map_err(|error|error.to_string())
    }).map_err(PyValueError::new_err)
}

#[pyfunction]
pub(crate) fn assemble_local_model_deployment(py:Python<'_>,members_json:String)->PyResult<String> {
    py.without_gil(move|| {
        use omni_flow_data_flow_v2::service::models::ModelDeploymentDeclaration;
        if members_json.len()>omni_native_runtime::DEFAULT_MAX_FRAME_BYTES {return Err("management declaration frame bound".to_string());}
        let members=serde_json::from_str(&members_json).map_err(|error|error.to_string())?;
        let declaration=ModelDeploymentDeclaration::from_local_members(members).map_err(|error|error.to_string())?;
        serde_json::to_string(&declaration).map_err(|error|error.to_string())
    }).map_err(PyValueError::new_err)
}

/// Compile a complete collective result using the shared native topology checks.
#[pyfunction]
pub(crate) fn assemble_model_deployment(py:Python<'_>,members_json:String,masters_json:String,
    expected_machines:usize,master_endpoint:String)->PyResult<String> {
    py.without_gil(move|| {
        use omni_flow_data_flow_v2::service::models::ModelDeploymentDeclaration;
        if members_json.len()>omni_native_runtime::DEFAULT_MAX_FRAME_BYTES || masters_json.len()>65536 {
            return Err("management declaration frame bound".to_string());
        }
        let members=serde_json::from_str(&members_json).map_err(|error|error.to_string())?;
        let masters=serde_json::from_str(&masters_json).map_err(|error|error.to_string())?;
        let deployment=ModelDeploymentDeclaration::from_members(members,masters,expected_machines,master_endpoint)
            .map_err(|error|error.to_string())?;
        serde_json::to_string(&deployment).map_err(|error|error.to_string())
    }).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature=(source, declared, available))]
pub(crate) fn resolve_publication_device(source:&str,declared:Option<&str>,available:bool)->PyResult<String> {
    omni_flow_data_flow_v2::sdk::input::publication_device(source,declared,available)
        .map_err(|e|PyValueError::new_err(e.to_string()))
}

#[pyfunction]
pub(crate) fn layout_token_geometry(py:Python<'_>,layout_json:String)->PyResult<(u64,u64)> {
    py.without_gil(move|| {
        let spec:omni_flow_data_flow_v2::core::layout::LayoutSpec=serde_json::from_str(&layout_json)
            .map_err(|e|e.to_string())?;
        let layout=spec.compile(omni_flow_data_flow_v2::service::models::layout_limits())
            .map_err(|e|e.to_string())?;
        Ok((spec.tensor.page_size,layout.physical_token_rows()))
    }).map_err(|e:String|PyValueError::new_err(e))
}

#[pyfunction]
#[pyo3(signature = (input_ids, page_size, previous_page_id=None))]
pub(crate) fn derive_page_ids(py:Python<'_>,input_ids:Vec<i128>,page_size:usize,previous_page_id:Option<u64>)->PyResult<Vec<u64>> {
    py.without_gil(move||content::derive_page_ids(&input_ids,page_size,previous_page_id))
        .map_err(|e|PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (input_ids, page_size, lookahead, count, previous_page_id=None))]
pub(crate) fn derive_lookahead_page_ids(py:Python<'_>,input_ids:Vec<i128>,page_size:usize,lookahead:usize,count:usize,previous_page_id:Option<u64>)->PyResult<Vec<u64>> {
    py.without_gil(move||content::derive_lookahead_page_ids(&input_ids,page_size,previous_page_id,lookahead,count))
        .map_err(|e|PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (prefix_page_ids, total_pages, partial_prefix_page_id=None, rewrite_last_prefix_page=false))]
pub(crate) fn plan_contiguous_pages(prefix_page_ids:&Bound<'_,PyAny>,total_pages:&Bound<'_,PyAny>,partial_prefix_page_id:Option<&Bound<'_,PyAny>>,
    rewrite_last_prefix_page:bool)->PyResult<(Vec<u64>,Option<u64>,usize)> {
    let prefix_page_ids=allocation_values::ids(prefix_page_ids,"prefix_page_ids")?;
    let total_pages=allocation_values::count(total_pages,"total_pages")?;
    let partial_prefix_page_id=allocation_values::optional(partial_prefix_page_id,"partial_prefix_page_id")?;
    let plan=PageAllocationIntent::contiguous(prefix_page_ids,total_pages,partial_prefix_page_id,rewrite_last_prefix_page)
        .map_err(|e|PyValueError::new_err(e.to_string()))?;
    Ok((plan.read_page_ids,plan.cow_source_page_id,plan.private_pages))
}

#[pyfunction]
pub(crate) fn bind_allocation(read_page_count:&Bound<'_,PyAny>,has_cow_source:bool,private_page_count:&Bound<'_,PyAny>,
    matched_slots:&Bound<'_,PyAny>,new_slots:&Bound<'_,PyAny>)->PyResult<(Vec<u32>,Option<u32>,Vec<u32>)> {
    let read_page_count=allocation_values::count(read_page_count,"read_page_count")?;
    let private_page_count=allocation_values::count(private_page_count,"private_page_count")?;
    let matched_slots=allocation_values::slots(matched_slots,"matched_slots")?;
    let new_slots=allocation_values::slots(new_slots,"new_slots")?;
    // Validate counts before constructing the bounded logical intent. Page IDs
    // here are placeholders only; binding consumes positions, not their values.
    if read_page_count>65536 || private_page_count>65536 {
        return Err(PyValueError::new_err("allocation position limit"));
    }
    let plan=PageAllocationIntent {read_page_ids:vec![0;read_page_count],cow_source_page_id:has_cow_source.then_some(0),
        private_pages:private_page_count, cow_valid_bytes: None};
    let bound=plan.bind(matched_slots,new_slots).map_err(|e|PyValueError::new_err(e.to_string()))?;
    Ok((bound.read_slots,bound.cow_slot,bound.private_slots))
}
