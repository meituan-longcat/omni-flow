//! Thin Python adaptation of the native request-owned media SDK.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use omni_native_runtime::bindings::future::{NativeCompletionPort,bound_owned_future_to_python};
use pyo3::pybacked::{PyBackedBytes, PyBackedStr};
use crate::client::Client;
use omni_flow_data_flow_v2::{sdk::blob::{BlobStore,BlobHandle},tmp_param::blob::BlobRef};
use pyo3::{prelude::*,types::PyBytes,exceptions::{PyValueError,PyIOError}};
use std::sync::Arc;
#[path="media_tree.rs"] mod media_tree;
#[path="blob_encoder.rs"] mod blob_encoder;
use media_tree::{MediaTree, rebuild};
fn error(error:omni_flow_data_flow_v2::types::DataFlowError)->PyErr {
    match error {omni_flow_data_flow_v2::types::DataFlowError::Io(error)=>PyIOError::new_err(error.to_string()),error=>crate::client::error(error)}
}

#[pyclass(name="NativeBlobStore")]
pub struct NativeBlobStore {inner:Arc<BlobStore>}
#[pyclass(name="NativeBlobScope")]
pub struct NativeBlobScope {inner:Arc<BlobHandle>}
pub(crate) fn new(client:&Client,py:Python<'_>,pool:String,capacity_bytes:usize)->PyResult<NativeBlobStore> {
    py.without_gil(||BlobStore::new(client.inner.clone(),pool,capacity_bytes)).map(|inner|NativeBlobStore {inner}).map_err(error)
}
#[pymethods]
impl NativeBlobStore {
    fn materialize_encoder_payload_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,value:&Bound<'_,PyAny>,request:String,session:String)->PyResult<Py<PyAny>> {
        let payload=blob_encoder::EncoderPayload::capture(py,value)?;let store=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {payload.read(store,request,session).await},
            |(payload,bytes),py|payload.rebuild(py,bytes),error,||Ok(()))
    }
    fn close_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let owner=self.inner.clone();
        let service=omni_native_runtime::close_service::export(Arc::new(move || {
            let owner=owner.clone();Box::pin(async move {owner.close_async().await.map_err(|e|e.to_string())})
        }));
        pyo3::types::PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn scope_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        pyo3::types::PyCapsule::new_with_destructor(py,self.inner.scope_service(),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|service,_|py_drop_service(service))
    }
    fn project_localized_uri(&self, py: Python<'_>, request: u64, scope: u64, uri: String) -> PyResult<Py<PyAny>> {
        let reference = BlobRef::from_uri(&uri).map_err(error)?;
        if reference.source.request != request {
            return Err(PyValueError::new_err("localized media request differs from original scope"));
        }
        let handle = self.inner.service_handle(omni_native_runtime::media_scope::Scope { request, id: scope }).map_err(error)?;
        // Necessary Python object conversion only. IO and ownership remain on
        // the same service_handle retained by BlobStore and MediaLeaseSet.
        let handle = Py::new(py, NativeBlobScope { inner: handle })?;
        Ok(py.import("omni_flow.data_flow.client.media")?.getattr("LocalizedMediaUri")?
            .call1((uri, handle))?.unbind())
    }
    fn read_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        pyo3::types::PyCapsule::new_with_destructor(py,self.inner.read_service(),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|service,_|py_drop_service(service))
    }

    fn localize_tree(&self, py: Python<'_>, value: &Bound<'_, PyAny>, request: u64, store: Py<PyAny>) -> PyResult<Py<PyAny>> {
        let plan = MediaTree::capture(py, value)?;
        let result = py.without_gil(|| omni_native_runtime::task::block_on(self.inner.localize_async(request, plan.inputs))).map_err(error)?;
        let converted = rebuild(py, plan.tree, &result, store);
        if converted.is_err() {
            py.without_gil(|| omni_native_runtime::task::block_on(BlobHandle::release_all_async(&result.handles))).map_err(error)?;
        }
        converted
    }
    fn localize_tree_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort, dispatch: &omni_native_runtime::bindings::dispatch::NativeDispatchPort, value: &Bound<'_, PyAny>, request: u64, store: Py<PyAny>) -> PyResult<Py<PyAny>> {
        let plan = MediaTree::capture(py, value)?;
        let inner = self.inner.clone();
        let sender = dispatch.sender()?;
        bound_owned_future_to_python(py, event_loop, port, async move {
            let result = Arc::new(inner.localize_async(request, plan.inputs).await.map_err(error)?);
            let convert_result = result.clone();
            let converted = match sender.call_value(move |py| rebuild(py, plan.tree, &convert_result, store)) {
                Ok(pending) => pending.await.unwrap_or_else(|| Err(PyIOError::new_err("media conversion owner closed"))),
                Err(failure) => Err(PyIOError::new_err(failure)),
            };
            if converted.is_err() {
                // User dataclass constructors can fail. The owner loop must
                // remain free while acquired native holders physically drain.
                BlobHandle::release_all_async(&result.handles).await.map_err(error)?;
            }
            converted
        }, |value, _py| Ok(value), |failure| failure, || Ok(()))
    }
    fn release_scopes(&self, py: Python<'_>, scopes: Vec<Py<NativeBlobScope>>) -> PyResult<()> {
        let handles = scopes.iter().map(|s| s.borrow(py).inner.clone()).collect::<Vec<_>>();
        py.without_gil(|| omni_native_runtime::task::block_on(BlobHandle::release_all_async(&handles))).map_err(error)
    }
    fn release_scopes_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort, scopes: Vec<Py<NativeBlobScope>>) -> PyResult<Py<PyAny>> {
        let handles = scopes.iter().map(|s| s.borrow(py).inner.clone()).collect::<Vec<_>>();
        let store = self.inner.clone();
        bound_owned_future_to_python(py, event_loop, port, async move {
            let _store = store;
            BlobHandle::release_all_async(&handles).await
        }, |(), py| Ok(py.None()), error, || Ok(()))
    }

    fn scope(&self,py:Python<'_>,request:u64)->PyResult<NativeBlobScope> {
        py.without_gil(||self.inner.scope_handle(request)).map(|inner|NativeBlobScope {inner}).map_err(error)
    }
    fn retain_scope(&self,py:Python<'_>,scope:&NativeBlobScope,request:u64,uri:&str)->PyResult<Option<NativeBlobScope>> {
        py.without_gil(||scope.inner.retain_for(&self.inner,request,&BlobRef::from_uri(uri)?))
            .map(|value|value.map(|inner|NativeBlobScope {inner:Arc::new(inner)})).map_err(error)
    }
    fn retain_scope_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,scope:PyRef<'_,NativeBlobScope>,request:u64,uri:String)->PyResult<Py<PyAny>> {
        let inner=self.inner.clone();let handle=scope.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {
            handle.retain_for_async(&inner,request,&BlobRef::from_uri(&uri)?).await
        },|value,py|match value {Some(inner)=>Ok(Py::new(py,NativeBlobScope {inner:Arc::new(inner)})?.into_any()),None=>Ok(py.None())},error,||Ok(()))
    }
    fn release_service<'py>(&self,py:Python<'py>,scopes:Vec<Py<NativeBlobScope>>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let handles=scopes.iter().map(|scope|scope.borrow(py).inner.clone()).collect();
        let service=BlobHandle::release_group_service(handles).map_err(error)?;
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|service,_|py_drop_service(service))
    }
    fn scope_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,request:u64)->PyResult<Py<PyAny>> {
        let inner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {inner.scope_handle_async(request).await},
            |inner,py|Ok(Py::new(py,NativeBlobScope {inner})?.into_any()),error,||Ok(()))
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let inner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {inner.close_async().await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    #[getter]
    fn used_bytes(&self)->usize {self.inner.used_bytes()}
    fn close(&self,py:Python<'_>)->PyResult<()> {py.without_gil(||self.inner.close()).map_err(error)}
}
#[pymethods]
impl NativeBlobScope {
    fn stage_tree(scope: Py<Self>, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let plan = media_tree::StageTree::capture(py, value)?;
        let inner = scope.borrow(py).inner.clone();
        let values = py.without_gil(|| omni_native_runtime::task::block_on(media_tree::stage(inner, plan.inputs))).map_err(stage_error)?;
        media_tree::rebuild_staged(py, plan.tree, values, scope, plan.descriptors)
    }
    fn stage_tree_async(scope: Py<Self>, py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let plan = media_tree::StageTree::capture(py, value)?;
        let inner = scope.borrow(py).inner.clone();
        bound_owned_future_to_python(py, event_loop, port,
            async move { media_tree::stage(inner, plan.inputs).await },
            move |values, py| media_tree::rebuild_staged(py, plan.tree, values, scope, plan.descriptors), stage_error, || Ok(()))
    }

    fn native_release_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let service=self.inner.release_service().map_err(error)?;
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|service,_|py_drop_service(service))
    }
    fn put_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,kind:String,mime_type:String,data:PyBackedBytes,media_id:String)->PyResult<Py<PyAny>> {
        let inner=self.inner.clone();
        // Immutable Python bytes remain owned without copying or holding GIL.
        bound_owned_future_to_python(py,event_loop,port,async move {
            inner.put_async(&kind,&mime_type,&data,&media_id).await?.to_uri()
        },|value,py|Ok(value.into_pyobject(py)?.unbind().into_any()),error,||Ok(()))
    }
    fn put_data_uri_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,source:PyBackedStr,media_id:String)->PyResult<Py<PyAny>> {
        let inner=self.inner.clone();
        // Borrow immutable UTF-8 storage; decode and write on the native runtime,
        // without an encoded-string copy or base64 work on the Python loop.
        bound_owned_future_to_python(py,event_loop,port,async move {
            // Owned futures may be polled eagerly by their submitting thread.
            // Leave that thread before doing payload-sized CPU work.
            omni_native_runtime::task::yield_once().await;
            inner.put_data_uri_async(&source,&media_id).await?.map(|reference|reference.to_uri()).transpose()
        },|value,py|Ok(value.into_pyobject(py)?.unbind().into_any()),error,||Ok(()))
    }
    fn put_data_uri(&self,py:Python<'_>,source:&str,media_id:&str)->PyResult<Option<String>> {
        py.without_gil(||self.inner.put_data_uri(source,media_id).and_then(|value|value.map(|r|r.to_uri()).transpose())).map_err(error)
    }
    fn import_uri_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,uri:String)->PyResult<Py<PyAny>> {
        let reference=BlobRef::from_uri(&uri).map_err(error)?;let inner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {inner.import_async(&reference).await?.to_uri()},
            |value,py|Ok(value.into_pyobject(py)?.unbind().into_any()),error,||Ok(()))
    }
    fn read_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,uri:String)->PyResult<Py<PyAny>> {
        let reference=BlobRef::from_uri(&uri).map_err(error)?;let inner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {inner.read_async(&reference).await},
            |value,py|Ok(PyBytes::new(py,&value).unbind().into_any()),error,||Ok(()))
    }
    fn release_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let inner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {inner.release_async().await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    #[getter]
    fn request(&self)->u64 {self.inner.request()}
    fn put(&self,py:Python<'_>,kind:&str,mime_type:&str,data:&[u8],media_id:&str)->PyResult<String> {
        py.without_gil(||self.inner.put(kind,mime_type,data,media_id).and_then(|reference|reference.to_uri())).map_err(error)
    }
    fn import_uri(&self,py:Python<'_>,uri:&str)->PyResult<String> {
        py.without_gil(||self.inner.import(&BlobRef::from_uri(uri)?).and_then(|reference|reference.to_uri())).map_err(error)
    }
    fn read(&self,py:Python<'_>,uri:&str)->PyResult<Py<PyBytes>> {
        let data=py.without_gil(||self.inner.read(&BlobRef::from_uri(uri)?)).map_err(error)?;
        Ok(PyBytes::new(py,&data).unbind())
    }
    fn release(&self,py:Python<'_>)->PyResult<()> {py.without_gil(||self.inner.release()).map_err(error)}
}
#[pyfunction]
fn contains_media_uri(py:Python<'_>,value:&Bound<'_,PyAny>)->PyResult<bool> {
    omni_native_runtime::bindings::tree::TreeCodec::new(py)?.contains_string_prefix(value,"omniflow-media://v2/")
}
#[pyfunction]
fn parse_media_reference(uri:&str)->PyResult<String> {
    let reference=BlobRef::from_uri(uri).map_err(error)?;
    serde_json::to_string(&reference).map_err(|e|PyValueError::new_err(e.to_string()))
}
#[pyfunction]
fn encode_media_reference(descriptor_json:&str)->PyResult<String> {
    let reference:BlobRef=serde_json::from_str(descriptor_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    reference.to_uri().map_err(error)
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<NativeBlobStore>()?;module.add_class::<NativeBlobScope>()?;
    module.add_function(wrap_pyfunction!(contains_media_uri,module)?)?;
    module.add_function(wrap_pyfunction!(parse_media_reference,module)?)?;
    module.add_function(wrap_pyfunction!(encode_media_reference,module)?)?;Ok(())
}

fn py_drop_service(service:omni_native_runtime::service_abi::ExportedService) {
    omni_native_runtime::bindings::service_abi::drop_capsule_service(service)
}

fn stage_error(failure:omni_flow_data_flow_v2::types::DataFlowError)->PyErr {
    match failure {
        omni_flow_data_flow_v2::types::DataFlowError::Exhausted(message)=>pyo3::exceptions::PyMemoryError::new_err(message),
        failure=>error(failure),
    }
}
