//! Request-owned KV matching and allocation in one native continuation.
use super::*;
use pyo3::types::{PyDict,PyInt};
use omni_flow_data_flow_v2::{sdk::{kv_sequence as sdk,sequence::NativeKvConfig},global_param::allocation_plan::PageAllocationIntent};

enum Input {
    Static(PageAllocationIntent,bool),
    Tokens(crate::value::IdentityRows,crate::value::IdentityRows,usize,Option<usize>),
}

pub(super) fn atomic_prefix(py:Python<'_>,hit:usize,metadata:&Bound<'_,PyAny>)->PyResult<usize> {
    if metadata.is_none() {return Ok(hit);}
    let groups=metadata.call_method1("get",("atomic_groups",py.None()))?;
    if !groups.is_truthy()? {return Ok(hit);}
    let mapping=py.import("collections.abc")?.getattr("Mapping")?;
    let mut ranges=Vec::new();
    for group in groups.try_iter()? {
        let group=group?;
        if !group.is_instance(&mapping)? {return Err(PyValueError::new_err("atomic group must be an object"));}
        let start=group.call_method1("get",("start",))?;let end=group.call_method1("get",("end",))?;
        let invalid=||PyValueError::new_err("atomic groups must be ordered, disjoint token ranges");
        if !start.get_type().is(&py.get_type::<PyInt>()) || !end.get_type().is(&py.get_type::<PyInt>()) {return Err(invalid());}
        let start=start.extract::<usize>().map_err(|_|invalid())?;let end=end.extract::<usize>().map_err(|_|invalid())?;
        ranges.push((start,end));
    }
    omni_flow_data_flow_v2::sdk::sequence_snapshot::constrain_atomic_prefix(hit,ranges).map_err(error)
}

#[pyfunction]
fn constrain_atomic_prefix(py:Python<'_>,hit_len:usize,metadata:&Bound<'_,PyAny>)->PyResult<usize> {
    atomic_prefix(py,hit_len,metadata)
}

#[pyfunction]
#[pyo3(signature=(client,numeric,session,service,request,config_json,page_size,registry,event_loop,port,executor=None,callback_owners=None,dispatcher=None,callback_scope=None,io_context=None))]
fn prepare_kv_prefix_async(py:Python<'_>,client:Py<Client>,numeric:u64,session:String,service:String,
    request:Py<PyAny>,config_json:&str,page_size:usize,registry:&crate::sequence_provider_state::ProviderState,event_loop:Py<PyAny>,
    port:&omni_native_runtime::bindings::future::NativeCompletionPort,executor:Option<Py<PyAny>>,
    callback_owners:Option<Py<PyAny>>,dispatcher:Option<Py<NativeDispatchPort>>,callback_scope:Option<Py<PyAny>>,io_context:Option<&crate::sequence_io_state::PrepareContext>)->PyResult<Py<PyAny>> {
    let context=Arc::new(if dispatcher.is_some() {py.import("contextvars")?.call_method0("copy_context")?.unbind()} else {py.None()});
    let future:std::pin::Pin<Box<dyn std::future::Future<Output=PyResult<Py<PyAny>>>+Send>>=if let Some(io)=io_context {
        io.check_provider(registry)?;
        let io=io.clone();let registry=registry.clone();let config_json=config_json.to_owned();
        Box::pin(async move {
            let input=io.enter(request).await?;
            let future=omni_native_runtime::bindings::python::with_python(|py|capture(py,client,numeric,session,service,
                input.request.clone_ref(py),&config_json,page_size,&registry,executor,callback_owners,dispatcher,callback_scope,Some(context)))?;
            let prepared=future.await?;input.finish()?;Ok(prepared)
        })
    } else {
        Box::pin(capture(py,client,numeric,session,service,request,config_json,page_size,registry,executor,callback_owners,dispatcher,callback_scope,Some(context))?)
    };
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,future,|value,_|Ok(value),|error|error,||Ok(()))
}

fn capture(py:Python<'_>,client:Py<Client>,numeric:u64,session:String,service:String,request:Py<PyAny>,
    config_json:&str,page_size:usize,registry:&crate::sequence_provider_state::ProviderState,
    executor:Option<Py<PyAny>>,callback_owners:Option<Py<PyAny>>,dispatcher:Option<Py<NativeDispatchPort>>,callback_scope:Option<Py<PyAny>>,context:Option<Arc<Py<PyAny>>>)
    ->PyResult<impl std::future::Future<Output=PyResult<Py<PyAny>>>+Send+'static> {
    let mut config:NativeKvConfig=serde_json::from_str(config_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let req=request.bind(py);let metadata=req.getattr("metadata")?;
    let intent=req.getattr("allocation_intent")?;
    let input=if intent.is_none() {
        config.content_lookahead=count(&metadata.call_method1("get",("kv_content_lookahead",0))?)?;
        let output=req.getattr("kv_output_len")?;
        let output=if output.is_none() {req.getattr("history_output_len")?.extract::<Option<usize>>()?.unwrap_or(0)} else {count(&output)?};
        let ids_object=req.getattr("input_ids")?;
        let hashes_object=req.getattr("hash_ids")?;
        let ids=ids_object.extract::<crate::value::IntegerRows>()?.0;
        let hashes=hashes_object.extract::<crate::value::IntegerRows>()?.0;
        Input::Tokens(ids,hashes,output,req.getattr("kv_input_len")?.extract()?)
    } else {
        Input::Static(PageAllocationIntent {read_page_ids:intent.getattr("read_page_ids")?.extract()?,
            cow_source_page_id:intent.getattr("cow_source_page_id")?.extract()?,private_pages:count(&intent.getattr("private_pages")?)?, cow_valid_bytes: None},
            metadata.call_method1("get",("allow_prefix_miss",false))?.is_truthy()?)
    };
    let serving=match (req.getattr("serving_request")?.extract::<Option<u64>>()?,req.getattr("serving_epoch")?.extract::<Option<u64>>()?) {
        (None,None)=>None,(Some(request),Some(epoch))=>Some((request,epoch)),
        _=>return Err(PyValueError::new_err("serving request and epoch must be paired")),
    };
    // Capture on the caller loop, before the native matching await.
    let context=match context {Some(context)=>context,None=>Arc::new(if dispatcher.is_some() {py.import("contextvars")?.call_method0("copy_context")?.unbind()} else {py.None()})};
    let key=(request.bind(py).getattr("request_id")?.extract::<String>()?,session.clone());
    let registry=registry.clone();
    let rpc=client.borrow(py).inner.clone();
    Ok(async move {
        let publication_owner=registry.publication_owner_native(&key,numeric,&rpc).map_err(error)?;
        let _submission=match &publication_owner {Some(owner)=>Some(owner.enter_submission_async().await.map_err(error)?),None=>None};
        let source=match input {
            Input::Static(intent,allow_miss)=>{let input=sdk::KvStatic::prepare_serving_async(rpc,numeric,config,intent,page_size,allow_miss,serving).await.map_err(error)?;let input=match publication_owner {Some(owner)=>input.with_publication_owner(owner).await.map_err(error)?,None=>input};Source::Static(Arc::new(input))},
            Input::Tokens(ids,hashes,budget,end)=>{let input=sdk::KvInput::prepare_serving_async(rpc,numeric,config,ids,hashes,page_size,budget,end,serving).await.map_err(error)?;let input=match publication_owner {Some(owner)=>input.with_publication_owner(owner).await.map_err(error)?,None=>input};Source::Input(Arc::new(input))},
        };
        let plan=omni_native_runtime::bindings::python::with_python(|py| {
            let req=request.bind(py);let kwargs=PyDict::new(py);let metadata=req.getattr("metadata")?;
            let (matched,raw,total,default_output)=match source {
                Source::Input(inner)=>{
                    let (ids,hashes,pages,raw)=inner.snapshot();
                    let total=ids.len();
                    let ids_dto=Py::new(py,crate::sequence::SequenceIds {values:ids.clone()})?;
                    let hashes_dto=if ids==hashes {ids_dto.clone_ref(py)}
                        else {Py::new(py,crate::sequence::SequenceIds {values:hashes.clone()})?};
                    kwargs.set_item("input_ids",ids_dto)?;
                    kwargs.set_item("hash_ids",hashes_dto)?;
                    kwargs.set_item("content_page_ids",PyTuple::new(py,pages.iter().copied())?)?;
                    let matched=KvInput {inner};
                    let output=req.getattr("history_output_len")?.extract::<Option<usize>>()?.unwrap_or(0).into_pyobject(py)?.into_any().unbind();
                    (Py::new(py,matched)?.into_any(),raw,total,output)
                },
                Source::Static(inner)=>{
                    let matched=KvStatic {inner};let snapshot=matched.snapshot(py)?;
                    kwargs.set_item("content_page_ids",snapshot.get_item("content_page_ids")?.unwrap())?;
                    for name in ["input_ids","hash_ids"] {
                        let rows=req.getattr(name)?.extract::<crate::value::IntegerRows>()?.0;
                        kwargs.set_item(name,Py::new(py,crate::sequence::SequenceIds {values:rows})?)?;
                    }
                    let raw=snapshot.get_item("kv_hit_len")?.unwrap().extract::<usize>()?;
                    (Py::new(py,matched)?.into_any(),raw,count(&req.getattr("extend_len")?)?,req.getattr("history_output_len")?.unbind())
                },
            };
            let hit=atomic_prefix(py,raw,&metadata)?;
            kwargs.set_item("lease",matched)?;kwargs.set_item("version",0)?;kwargs.set_item("total_len",total)?;
            kwargs.set_item("kv_hit_len",hit)?;kwargs.set_item("prefix_len",hit)?;
            kwargs.set_item("matched_content_pages",raw/page_size)?;kwargs.set_item("metadata",metadata)?;
            let input=req.getattr("kv_input_len")?;let output=req.getattr("kv_output_len")?;
            kwargs.set_item("kv_input_len",if input.is_none() {total.into_pyobject(py)?.into_any()} else {input})?;
            kwargs.set_item("kv_output_len",if output.is_none() {default_output.into_bound(py)} else {output})?;
            let prepared=py.import("omni_flow.data_flow.client.protocol.sequence")?.getattr("PreparedSequence")?.call((),Some(&kwargs))?.unbind();
            let dispatcher=dispatcher.as_ref().map(|value|value.borrow(py));
            let mut plan=Plan::capture(py,&client.borrow(py),numeric,session,service,request,prepared,None,
                executor.as_ref().map(|value|value.bind(py)),callback_owners,dispatcher.as_deref(),callback_scope)?;
            plan.calls.context=context;
            Ok::<_,PyErr>(plan)
        })?;
        let result=plan.run().await?;
        omni_native_runtime::bindings::python::with_python(|py|finish_result(py,&registry,key,result))
    })
}

#[pyfunction]
#[pyo3(signature=(client,numeric,service,request,config_json,page_size,registry,publications,event_loop,port,io_context=None))]
fn prepare_kv_many_async(py:Python<'_>,client:Py<Client>,numeric:u64,service:String,request:Py<PyAny>,
    config_json:String,page_size:usize,registry:&crate::sequence_provider_state::ProviderState,
    publications:&crate::publication::PublicationRegistry,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    io_context:Option<&crate::sequence_io_state::PrepareContext>)->PyResult<Py<PyAny>> {
    if let Some(io)=io_context {io.check_provider(registry)?;}
    let io_context=io_context.cloned();
    let req=request.bind(py);let session=req.getattr("session_id")?.extract::<String>()?;
    let key=(req.getattr("request_id")?.extract::<String>()?,session.clone());
    let mut pending=vec![];
    for (name,item) in super::prepare_many::page_list_requests(py,req)? {
        let future=capture(py,client.clone_ref(py),numeric,session.clone(),service.clone(),item,&config_json,page_size,registry,None,None,None,None,None)?;
        pending.push((name,future));
    }
    let registry=registry.clone();let publications=publications.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        // The same IO lane owns publication drain through every allocation;
        // batch lists do not consume staged autoregressive history rows.
        let _lane=match io_context {Some(io)=>Some(io.enter_lane(session).await?),None=>None};
        let mut results=vec![];let mut handles=vec![];
        for (name,future) in pending {
            match future.await {
                Ok(prepared)=>{
                    let handle=omni_native_runtime::bindings::python::with_python(|py|
                        crate::sequence_cleanup::Handle::capture(&prepared.bind(py).getattr("lease")?))?;
                    handles.push(handle);results.push((name,prepared));
                },
                Err(primary)=>{
                    // Drain accepted allocations before reporting failure. A
                    // failed close stays registered under its original owner.
                    let mut failures=vec![primary];
                    if handles.is_empty() {
                        if let Err(error)=registry.finish_native(key,&publications,false).await {failures.push(error);}
                    } else {
                        for handle in handles.iter().rev() {if let Err(error)=handle.close().await {failures.push(error);}}
                    }
                    crate::sequence_cleanup::combined("page-list prepare and cleanup failed",failures)?;
                    unreachable!();
                }
            }
        }
        omni_native_runtime::bindings::python::with_python(|py| {
            let result=PyDict::new(py);for (name,prepared) in results {result.set_item(name,prepared)?;}
            Ok(result.into_any().unbind())
        })
    },|value:Py<PyAny>,_|Ok(value),|error|error,||Ok(()))
}

pub(super) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_function(wrap_pyfunction!(prepare_kv_prefix_async,module)?)?;
    module.add_function(wrap_pyfunction!(prepare_kv_many_async,module)?)?;
    module.add_function(wrap_pyfunction!(constrain_atomic_prefix,module)?)
}
