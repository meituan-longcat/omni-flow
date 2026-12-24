//! Bridges SGLang's self-contained `sglang.ring_sender.v1` C-ABI capsule into
//! OmniFlow's `omni_native_runtime::service_abi::NativeService`, keeping
//! `sglang-server` completely decoupled from OmniFlow crates.

use std::ffi::{c_void, CStr};
use std::sync::Arc;

use omni_native_runtime::{
    bindings::service_abi as omni_abi,
    io::scheduler_transport::Kind,
    promise::{promise, Resolver},
    scheduler_transport::{Command, Failure, Reply},
    service_abi::{ExecutionContract, ExportedService, NativeService, Service, ServiceFuture},
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyCapsule, PyCapsuleMethods},
};

const SGLANG_RING_SENDER_CAPSULE: &CStr = c"sglang.ring_sender.v1";
const SGLANG_RING_SENDER_VERSION: u32 = 1;
const SGLANG_KIND_CONTROL: u32 = 1;
const SGLANG_KIND_GENERATION: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct RingBytes {
    data: *const u8,
    len: usize,
}

type RingReplyFn = unsafe extern "C" fn(ctx: *mut c_void, status: u32, msg: RingBytes);
type RingRetainFn = unsafe extern "C" fn(ctx: *const c_void);
type RingReleaseFn = unsafe extern "C" fn(ctx: *const c_void);
type RingSubmitFn = unsafe extern "C" fn(
    ctx: *const c_void,
    rid: RingBytes,
    payload: RingBytes,
    reply: RingReplyFn,
    reply_ctx: *mut c_void,
);

#[repr(C)]
#[derive(Clone, Copy)]
struct RingSenderPrefix {
    version: u32,
    size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RingSenderV1 {
    version: u32,
    size: u32,
    pid: u32,
    kind: u32,
    context: *const c_void,
    retain: Option<RingRetainFn>,
    release: Option<RingReleaseFn>,
    submit: Option<RingSubmitFn>,
}

unsafe impl Send for RingSenderV1 {}
unsafe impl Sync for RingSenderV1 {}

struct RetainedRingSender {
    api: RingSenderV1,
    kind: Kind,
    // Retains the PyCapsule so the provider cdylib & table stay alive.
    _owner: Arc<dyn std::any::Any + Send + Sync>,
}

unsafe impl Send for RetainedRingSender {}
unsafe impl Sync for RetainedRingSender {}

impl Drop for RetainedRingSender {
    fn drop(&mut self) {
        if let Some(release) = self.api.release {
            unsafe { release(self.api.context) };
        }
    }
}

unsafe extern "C" fn ring_reply_trampoline(ctx: *mut c_void, status: u32, msg: RingBytes) {
    let resolver = unsafe { Box::from_raw(ctx.cast::<Resolver<Result<(), String>>>()) };
    let outcome = if status == 0 {
        Ok(())
    } else if msg.len == 0 || msg.data.is_null() {
        Err("sglang ring sender rejected frame".to_owned())
    } else {
        Err(
            String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(msg.data, msg.len) })
                .into_owned(),
        )
    };
    resolver.resolve(outcome);
}

struct RingSenderService(Arc<RetainedRingSender>);

impl Service for RingSenderService {
    fn execution_contract(&self) -> ExecutionContract {
        ExecutionContract::NATIVE
    }

    fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
        let sender = self.0.clone();
        Box::pin(async move {
            let reply = match Command::decode(&bytes) {
                Ok(Command::Describe) => Reply::Capabilities(sender.kind),
                Ok(Command::Send(frames)) => {
                    if frames.len() != 2 {
                        Reply::Failed(Failure::unknown(
                            "ring sender requires exact rid/body frames",
                        ))
                    } else if sender.api.pid != std::process::id() {
                        Reply::Failed(Failure::unknown("ring sender inherited across fork"))
                    } else {
                        let (resolver, future) = promise::<Result<(), String>>();
                        let ctx = Box::into_raw(Box::new(resolver)).cast::<c_void>();
                        let rid = RingBytes {
                            data: frames[0].as_ptr(),
                            len: frames[0].len(),
                        };
                        let payload = RingBytes {
                            data: frames[1].as_ptr(),
                            len: frames[1].len(),
                        };
                        let submit = sender.api.submit.expect("validated submit callback");
                        unsafe {
                            submit(sender.api.context, rid, payload, ring_reply_trampoline, ctx);
                        }
                        match future.await {
                            Some(Ok(())) => Reply::Accepted,
                            Some(Err(err)) => Reply::Failed(Failure::unknown(err)),
                            None => Reply::Failed(Failure::unknown(
                                "sglang ring sender dropped without reply",
                            )),
                        }
                    }
                }
                Ok(Command::Close) => Reply::Failed(Failure::unknown(
                    "ring sender lifecycle belongs to original RustServer",
                )),
                Err(error) => Reply::Failed(error),
            };
            reply.encode().unwrap_or_default()
        })
    }
}

/// Import either a native `omni.python_rust_bridge.native_service.v2` capsule
/// (e.g. ZMQ `NativeSchedulerSocket`) or SGLang's decoupled `sglang.ring_sender.v1` capsule.
pub(crate) fn import_sender_capsule(
    capsule: &Bound<'_, PyCapsule>,
) -> PyResult<Arc<NativeService>> {
    let name = capsule.name()?;
    if name == Some(omni_abi::CAPSULE_NAME) {
        return omni_abi::import_capsule(capsule);
    }
    if name != Some(SGLANG_RING_SENDER_CAPSULE) || capsule.pointer().is_null() {
        return Err(PyValueError::new_err(
            "expected a versioned native service or sglang ring sender capsule",
        ));
    }
    let raw = capsule.pointer().cast::<RingSenderV1>();
    if (raw as usize) % std::mem::align_of::<RingSenderV1>() != 0 {
        return Err(PyValueError::new_err("unaligned sglang ring sender ABI pointer"));
    }
    let prefix = unsafe { std::ptr::read(raw.cast::<RingSenderPrefix>()) };
    if prefix.version != SGLANG_RING_SENDER_VERSION
        || (prefix.size as usize) < std::mem::size_of::<RingSenderV1>()
    {
        return Err(PyValueError::new_err("unsupported sglang ring sender ABI version/size"));
    }
    let api = unsafe { std::ptr::read(raw) };
    if api.pid != std::process::id()
        || api.context.is_null()
        || api.retain.is_none()
        || api.release.is_none()
        || api.submit.is_none()
    {
        return Err(PyValueError::new_err("invalid sglang ring sender ABI owner or callbacks"));
    }
    let kind = match api.kind {
        SGLANG_KIND_CONTROL => Kind::Ring,
        SGLANG_KIND_GENERATION => Kind::GenerationRing,
        _ => return Err(PyValueError::new_err("unknown sglang ring sender kind")),
    };
    unsafe { (api.retain.unwrap())(api.context) };
    let retained = Arc::new(RetainedRingSender {
        api,
        kind,
        _owner: Arc::new(capsule.clone().unbind()),
    });
    let exported = Arc::new(ExportedService::new(Arc::new(RingSenderService(retained))));
    let table: *const omni_abi::ServiceV2 = exported.table();
    unsafe { NativeService::import_raw(table, exported) }.map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::scheduler_transport::Client;
    use std::sync::Mutex;

    struct MockHost {
        received: Mutex<Vec<(Vec<u8>, Vec<u8>)>>,
        reject: bool,
    }

    unsafe extern "C" fn mock_retain(ctx: *const c_void) {
        unsafe { Arc::increment_strong_count(ctx.cast::<MockHost>()) };
    }
    unsafe extern "C" fn mock_release(ctx: *const c_void) {
        drop(unsafe { Arc::from_raw(ctx.cast::<MockHost>()) });
    }
    unsafe extern "C" fn mock_submit(
        ctx: *const c_void,
        rid: RingBytes,
        payload: RingBytes,
        reply: RingReplyFn,
        reply_ctx: *mut c_void,
    ) {
        let host = unsafe { &*ctx.cast::<MockHost>() };
        let r = unsafe { std::slice::from_raw_parts(rid.data, rid.len) }.to_vec();
        let p = unsafe { std::slice::from_raw_parts(payload.data, payload.len) }.to_vec();
        if host.reject {
            let msg = b"ring closed";
            unsafe {
                reply(
                    reply_ctx,
                    1,
                    RingBytes {
                        data: msg.as_ptr(),
                        len: msg.len(),
                    },
                )
            };
        } else {
            host.received.lock().unwrap().push((r, p));
            unsafe {
                reply(
                    reply_ctx,
                    0,
                    RingBytes {
                        data: std::ptr::null(),
                        len: 0,
                    },
                )
            };
        }
    }

    fn make_capsule<'py>(
        py: Python<'py>,
        kind: u32,
        host: Arc<MockHost>,
    ) -> Bound<'py, PyCapsule> {
        let api = RingSenderV1 {
            version: SGLANG_RING_SENDER_VERSION,
            size: std::mem::size_of::<RingSenderV1>() as u32,
            pid: std::process::id(),
            kind,
            context: Arc::into_raw(host).cast(),
            retain: Some(mock_retain),
            release: Some(mock_release),
            submit: Some(mock_submit),
        };
        PyCapsule::new_with_destructor(
            py,
            api,
            Some(SGLANG_RING_SENDER_CAPSULE.to_owned()),
            |mut v, _| {
                if let Some(release) = v.release.take() {
                    unsafe { release(v.context) };
                }
            },
        )
        .unwrap()
    }

    #[test]
    fn imports_sglang_ring_sender_v1_control_and_generation_capsules() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let ctrl_host = Arc::new(MockHost {
                received: Mutex::new(Vec::new()),
                reject: false,
            });
            let ctrl_cap = make_capsule(py, SGLANG_KIND_CONTROL, ctrl_host.clone());
            let ctrl_svc = import_sender_capsule(&ctrl_cap).unwrap();
            let ctrl_client =
                omni_native_runtime::task::block_on(Client::bind(ctrl_svc)).unwrap();
            assert_eq!(ctrl_client.kind, Kind::Ring);
            let mut receipt = ctrl_client
                .submit(vec![b"rid-1".to_vec(), b"body-1".to_vec()])
                .unwrap();
            let outcome = loop {
                if let Some(res) = receipt.observe() {
                    break res;
                }
                std::thread::yield_now();
            };
            assert!(outcome.is_ok());
            assert_eq!(
                *ctrl_host.received.lock().unwrap(),
                vec![(b"rid-1".to_vec(), b"body-1".to_vec())]
            );

            let gen_host = Arc::new(MockHost {
                received: Mutex::new(Vec::new()),
                reject: true,
            });
            let gen_cap = make_capsule(py, SGLANG_KIND_GENERATION, gen_host);
            let gen_svc = import_sender_capsule(&gen_cap).unwrap();
            let gen_client =
                omni_native_runtime::task::block_on(Client::bind(gen_svc)).unwrap();
            assert_eq!(gen_client.kind, Kind::GenerationRing);
            let mut receipt = gen_client
                .submit(vec![b"rid-2".to_vec(), b"abort-body".to_vec()])
                .unwrap();
            let outcome = loop {
                if let Some(res) = receipt.observe() {
                    break res;
                }
                std::thread::yield_now();
            };
            assert!(outcome.is_err());
        });
    }
}
