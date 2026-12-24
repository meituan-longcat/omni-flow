//! Fault injection at the exact CUDA operation boundary, not a GPU fence test.
//! The production Rust field selection, original-cache locking, ACK sequencing,
//! reference retention and scope close are exercised without allocating CUDA.
use super::*;
use std::ffi::CString;

fn fixture(py: Python<'_>) -> (TransportCleanup, Bound<'_, PyModule>) {
    let code = CString::new(
        r#"
from types import SimpleNamespace as NS
from threading import Lock
events=[]
fault=OSError('original CUDA ACK failure')
fail_address=None
fail_sync=False
class Storage:
    def __init__(self,address): self.address=address
    def data_ptr(self): return self.address
class Guard:
    def __enter__(self): return self
    def __exit__(self,*args): return False
class Stream:
    cuda_stream=99
    def synchronize(self):
        events.append(('sync',99))
        if fail_sync: raise fault
class Cuda:
    def current_device(self): return 0
    def device(self,device): return Guard()
    def current_stream(self,device): return Stream()
cuda=Cuda()
cache={}
lock=Lock()
class Proxy:
    def __init__(self,address=4096,cached=True):
        self._consumer_acknowledged=False
        self._borrowed_storage=None
        self._pool_storage=None
        self.generation=7
        self.ready_byte_offset=0
        self.ack_byte_offset=4
        self.total_consumer_count=2
        self.proxy_state={'ipc_extra':{'pool_handle':(0,address),'use_pool_handle_cache':cached}}
class Inputs:
    def __init__(self,items): self.mm_items=items
def item(proxy):
    return NS(feature=proxy,precomputed_embeddings=None,model_specific_data={
        '_sglang_retained_cuda_ipc_feature_proxy':proxy,
        '_sglang_cuda_ipc_feature_copy_event':object()})
def request(*items): return NS(mm_inputs=Inputs(items))
def open_storage(device,address):
    events.append(('open',address))
    return Storage(address)
def wait(stream,address,generation,flags):
    events.append(('wait',address))
    return (0,)
def write(stream,address,generation,flags):
    events.append(('write',address))
    if address==fail_address: raise fault
    return (0,)
def check(result,label): assert result==(0,)
def leaves(error):
    children=getattr(error,'exceptions',())
    return [leaf for child in children for leaf in leaves(child)] if children else [error]
"#,
    )
    .unwrap();
    let module = PyModule::from_code(
        py,
        &code,
        c"transport_cleanup_fixture.py",
        c"transport_cleanup_fixture",
    )
    .unwrap();
    let helper = TransportCleanup {
        pid: std::process::id(),
        rank: 1,
        proxy: module.getattr("Proxy").unwrap().unbind(),
        inputs: vec![module.getattr("Inputs").unwrap().unbind()],
        cuda: module.getattr("cuda").unwrap().unbind(),
        open: module.getattr("open_storage").unwrap().unbind(),
        cache: module
            .getattr("cache")
            .unwrap()
            .downcast::<PyDict>()
            .unwrap()
            .clone()
            .unbind(),
        cache_lock: module.getattr("lock").unwrap().unbind(),
        driver: Some(Driver {
            wait: module.getattr("wait").unwrap().unbind(),
            write: module.getattr("write").unwrap().unbind(),
            check: module.getattr("check").unwrap().unbind(),
        }),
    };
    (helper, module)
}

#[test]
fn successful_proxy_aliases_and_repeated_scope_close_ack_once() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (helper, module) = fixture(py);
        let proxy = module.getattr("Proxy").unwrap().call0().unwrap();
        let item = module.getattr("item").unwrap().call1((&proxy,)).unwrap();
        let request = module.getattr("request").unwrap().call1((&item,)).unwrap();
        let helper = Arc::new(helper);
        let mut scope = NativeTransportCleanupScope::new(helper.clone(), request.clone().unbind());
        scope.close(py).unwrap();
        scope.close(py).unwrap();
        helper.cleanup(py, &request).unwrap();
        assert!(proxy
            .getattr("_consumer_acknowledged")
            .unwrap()
            .is_truthy()
            .unwrap());
        assert_eq!(
            module
                .getattr("events")
                .unwrap()
                .extract::<Vec<(String, u64)>>()
                .unwrap(),
            vec![
                ("open".into(), 4096),
                ("wait".into(), 4096),
                ("write".into(), 4104)
            ]
        );
        assert_eq!(
            item.getattr("model_specific_data").unwrap().len().unwrap(),
            0
        );
        assert!(!proxy.getattr("_pool_storage").unwrap().is_none());
        assert!(helper
            .cache
            .bind(py)
            .get_item((0, (0, 4096)))
            .unwrap()
            .is_some());
    });
}

#[test]
fn partial_ack_failure_retains_only_unconfirmed_item_and_exact_original_error() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (helper, module) = fixture(py);
        module.setattr("fail_address", 8200).unwrap();
        let healthy = module.getattr("Proxy").unwrap().call1((4096,)).unwrap();
        let failed = module.getattr("Proxy").unwrap().call1((8192,)).unwrap();
        let good = module.getattr("item").unwrap().call1((&healthy,)).unwrap();
        let bad = module.getattr("item").unwrap().call1((&failed,)).unwrap();
        let request = module
            .getattr("request")
            .unwrap()
            .call1((&bad, &good))
            .unwrap();
        let error = helper.cleanup(py, &request).unwrap_err();
        let leaves = module
            .getattr("leaves")
            .unwrap()
            .call1((error.value(py),))
            .unwrap();
        assert_eq!(leaves.len().unwrap(), 1);
        assert!(leaves
            .get_item(0)
            .unwrap()
            .is(&module.getattr("fault").unwrap()));
        assert!(healthy
            .getattr("_consumer_acknowledged")
            .unwrap()
            .is_truthy()
            .unwrap());
        assert!(!failed
            .getattr("_consumer_acknowledged")
            .unwrap()
            .is_truthy()
            .unwrap());
        assert!(!failed.getattr("_pool_storage").unwrap().is_none());
        assert_eq!(
            good.getattr("model_specific_data").unwrap().len().unwrap(),
            0
        );
        assert_eq!(
            bad.getattr("model_specific_data").unwrap().len().unwrap(),
            2
        );
        assert_eq!(
            module
                .getattr("events")
                .unwrap()
                .extract::<Vec<(String, u64)>>()
                .unwrap(),
            vec![
                ("open".into(), 4096),
                ("wait".into(), 4096),
                ("write".into(), 4104),
                ("open".into(), 8192),
                ("wait".into(), 8192),
                ("write".into(), 8200)
            ]
        );
    });
}

#[test]
fn ack_without_uncached_stream_fence_never_releases_mapping_on_retry() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let (helper, module) = fixture(py);
        module.setattr("fail_sync", true).unwrap();
        let proxy = module
            .getattr("Proxy")
            .unwrap()
            .call1((4096, false))
            .unwrap();
        let item = module.getattr("item").unwrap().call1((&proxy,)).unwrap();
        let request = module.getattr("request").unwrap().call1((&item,)).unwrap();
        assert!(helper.cleanup(py, &request).is_err());
        let storage = proxy.getattr("_pool_storage").unwrap();
        assert!(!storage.is_none());
        assert!(proxy
            .getattr("_consumer_acknowledged")
            .unwrap()
            .is_truthy()
            .unwrap());
        let before = module.getattr("events").unwrap().len().unwrap();
        let error = helper.cleanup(py, &request).unwrap_err();
        // The original cleanup deliberately aggregates item failures. Its
        // outer group message is not the physical-failure classifier.
        let leaves=module.getattr("leaves").unwrap().call1((error.value(py),)).unwrap();
        assert_eq!(leaves.len().unwrap(),1);
        let leaf=leaves.get_item(0).unwrap();
        assert!(leaf.is_instance_of::<crate::client::NativeQuarantined>());
        assert_eq!(leaf.str().unwrap().to_str().unwrap(),
            "original uncached CUDA IPC release stream remains unconfirmed");
        assert_eq!(module.getattr("events").unwrap().len().unwrap(), before);
        assert!(proxy.getattr("_pool_storage").unwrap().is(&storage));
        assert_eq!(
            item.getattr("model_specific_data").unwrap().len().unwrap(),
            2
        );
    });
}
