//! Bounded device downloads reuse the existing pinned wave pool.
//! Only physically completed staging bytes are scattered into original MM grants.
use super::*;
use std::ffi::{c_void,CString};
#[repr(C)]
#[derive(Clone,Copy)]
pub(in crate::memory) struct ByteCopy {pub source:u64,pub target:u64,pub bytes:usize,pub device:Option<u32>}
#[repr(C)]
#[derive(Clone,Copy)]
struct Descriptor {source:u64,target:u64,bytes:usize}
type Mapped=unsafe extern "C" fn(*mut u64,*mut c_void,u32)->i32;
type Kernel=unsafe extern "C" fn(*const c_void,usize,Handle)->i32;
struct ApiBatch {mapped:Mapped,kernel:Kernel}
unsafe impl Send for ApiBatch {} unsafe impl Sync for ApiBatch {}
impl ApiBatch {
    fn load()->Result<&'static Self> {
        static API:omni_native_runtime::process::ProcessOnce<std::result::Result<ApiBatch,String>>=omni_native_runtime::process::ProcessOnce::new();
        API.get_or_init(||unsafe {
            let driver=libc::dlopen(c"libcuda.so.1".as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL);
            if driver.is_null(){return Err("batch copy CUDA driver unavailable".into());}
            let path=std::env::var("OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY").unwrap_or_else(|_|format!("{}/kernels/tensor_kernels.so",env!("CARGO_MANIFEST_DIR")));
            let path=CString::new(path).map_err(|_|"invalid batch kernel path")?;
            let library=libc::dlopen(path.as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL);
            if library.is_null(){
                let detail=libc::dlerror();
                let detail=if detail.is_null(){"unknown loader error".into()}else{std::ffi::CStr::from_ptr(detail).to_string_lossy().into_owned()};
                libc::dlclose(driver);
                return Err(format!("batch copy requires the shared CUDA byte-scatter v1 kernel library at {}: {detail}",path.to_string_lossy()));
            }
            let mapped=libc::dlsym(driver,c"cuMemHostGetDevicePointer_v2".as_ptr());
            let kernel=libc::dlsym(library,c"omni_flow_byte_scatter_v1".as_ptr());
            let stub=libc::dlsym(library,c"kvbm_kernels_is_stub_build".as_ptr());
            if mapped.is_null()||kernel.is_null()||stub.is_null()
                || std::mem::transmute::<_,unsafe extern "C" fn()->bool>(stub)() {
                libc::dlclose(library);libc::dlclose(driver);return Err("batch copy native ABI unavailable; scalar fallback is forbidden".into());
            }
            Ok(Self {mapped:std::mem::transmute(mapped),kernel:std::mem::transmute(kernel)})
        }).map_err(|e|DataFlowError::Invalid(e.into()))?.as_ref().map_err(|e|DataFlowError::Invalid(e.clone()))
    }
}
pub(in crate::memory) fn validate_backend()->Result<()> {
    let kind = runtime::active_device_kind();
    if !runtime::runtime_for(kind).capabilities(0)?.strided_copy_kernel {
        return runtime::load_driver_api(kind).map(|_|());
    }
    ApiBatch::load().map(|_|())
}

struct Workspace {pool:Arc<WavePool>,events:Arc<crate::memory::CapacityEvents>}
impl Workspace {
    fn shared(ordinal:u32)->Result<Arc<Self>> {
        let kind = runtime::active_device_kind();
        static POOLS:omni_native_runtime::process::ProcessOnce<Mutex<HashMap<(crate::memory::DeviceKind,u32),Arc<Workspace>>>>=omni_native_runtime::process::ProcessOnce::new();
        let mut pools=POOLS.get_or_init(Default::default).map_err(|e|DataFlowError::Invalid(e.into()))?.lock().unwrap();
        if let Some(pool)=pools.get(&(kind,ordinal)){return Ok(pool.clone());}
        let events=Arc::new(crate::memory::CapacityEvents::default());
        let flags = if runtime::runtime_for(kind).capabilities(ordinal)?.host_devicemap_ptr { 3 } else { 0 };
        let pool=WavePool::new_flags(Context::shared_for_kind(kind,ordinal)?,LANES,crate::memory::pool::STAGING_BYTES,flags)?;
        pool.set_events(events.clone());let workspace=Arc::new(Self {pool,events});pools.insert((kind,ordinal),workspace.clone());Ok(workspace)
    }
}
const LANES:usize=4;
fn geometry(count:usize,bytes:usize)->Option<(usize,usize,usize)> {
    let table=count.checked_mul(std::mem::size_of::<Descriptor>())?;
    let payload=table.checked_add(15)? & !15;
    Some((table,payload,payload.checked_add(bytes)?))
}
/// A local descriptor cursor, not a capacity or completion authority. At most
/// LANES chunks are materialized; no task or descriptor array per MiB is queued.
struct Chunks<'a> {copies:&'a [ByteCopy],index:usize,offset:usize}
impl<'a> Chunks<'a> {
    fn new(copies:&'a [ByteCopy])->Self {Self {copies,index:0,offset:0}}
    fn next(&mut self)->Option<Vec<ByteCopy>> {
        let mut chunk=Vec::new();let mut payload_bytes=0;
        while let Some(copy)=self.copies.get(self.index) {
            if copy.device.is_none() || copy.bytes==0 {self.index+=1;self.offset=0;continue;}
            let (_,_,overhead)=geometry(chunk.len()+1,payload_bytes).expect("registered descriptor bound");
            let available=crate::memory::pool::STAGING_BYTES.saturating_sub(overhead);
            if available==0 {break;}
            let bytes=(copy.bytes-self.offset).min(available);
            chunk.push(ByteCopy {source:copy.source+self.offset as u64,target:copy.target+self.offset as u64,bytes,device:copy.device});
            payload_bytes+=bytes;self.offset+=bytes;
            if self.offset==copy.bytes {self.index+=1;self.offset=0;}
        }
        (!chunk.is_empty()).then_some(chunk)
    }
}
/// Inner failure is physically drained. Outer failure is an unknown fence:
/// pooled waves quarantine and callers retain original source/destination owners.
/// Each returned count is a real successful kernel launch, not a device count.
pub(in crate::memory) async unsafe fn execute(ordinal:u32,copies:&[ByteCopy],observation:Option<crate::diagnostics::Identity>)->Result<Result<usize>> {
    let kind = runtime::active_device_kind();
    let caps = match runtime::runtime_for(kind).capabilities(ordinal) {
        Ok(caps) => caps,
        Err(error) => return Ok(Err(error)),
    };
    let api = if caps.strided_copy_kernel {
        match ApiBatch::load(){Ok(api)=>Some(api),Err(error)=>return Ok(Err(error))}
    } else {
        None
    };
    if copies.iter().any(|copy|copy.device.is_some_and(|device|device!=ordinal)
        || copy.target.checked_add(copy.bytes as u64).is_none()
        || (copy.source!=0 && copy.source.checked_add(copy.bytes as u64).is_none())) {
        return Ok(Err(DataFlowError::Invalid("batch copy device or address range".into())));
    }
    let workspace=match Workspace::shared(ordinal){Ok(workspace)=>workspace,Err(error)=>return Ok(Err(error))};
    let device_copies: Vec<&ByteCopy> = copies
        .iter()
        .filter(|copy| copy.device.is_some() && copy.bytes > 0)
        .collect();
    let total_device_bytes: usize = device_copies.iter().map(|c| c.bytes).sum();
    if !device_copies.is_empty()
        && device_copies.len() <= 4096
        && total_device_bytes >= 64 * 1024
        && total_device_bytes >= device_copies.len().saturating_mul(16 * 1024)
        && device_copies.iter().all(|c| {
            crate::memory::host_mapping::ensure_host_range_pinned(ordinal, c.target as usize, c.bytes)
        })
    {
        let trace = std::env::var("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref() == Ok("1");
        let began = trace.then(std::time::Instant::now);
        let mut wave = loop {
            let observed = workspace.events.observe();
            match workspace.pool.checkout(0) {
                Ok(wave) => break wave,
                Err(DataFlowError::DeviceCapacity(_)) => {
                    workspace.events.wait_changed_async(observed).await
                }
                Err(error) => return Ok(Err(error)),
            }
        };
        let direct_copies: Vec<Copy> = device_copies
            .iter()
            .map(|c| Copy::DirectDownload {
                source: c.source,
                host: c.target as usize,
                bytes: c.bytes,
            })
            .collect();
        let outcome = wave.execute_async(&direct_copies).await;
        if let Err(error) = outcome {
            if wave.pending {
                return Err(error);
            }
            return Ok(Err(error));
        }
        for copy in copies.iter().filter(|copy| copy.device.is_none()) {
            if copy.source == 0 {
                std::ptr::write_bytes(copy.target as *mut u8, 0, copy.bytes);
            } else {
                std::ptr::copy_nonoverlapping(copy.source as *const u8, copy.target as *mut u8, copy.bytes);
            }
        }
        if let Some(started) = began {
            eprintln!(
                "[detail.batch_copy.direct] pid={} ordinal={} copies={} bytes={} total_us={}",
                std::process::id(),
                ordinal,
                device_copies.len(),
                total_device_bytes,
                started.elapsed().as_micros(),
            );
        }
        return Ok(Ok(1));
    }
    execute_chunks_with(&workspace,api,copies,observation).await
}
async unsafe fn execute_chunks(workspace:&Workspace,api:&ApiBatch,copies:&[ByteCopy],observation:Option<crate::diagnostics::Identity>)->Result<Result<usize>> {
    execute_chunks_with(workspace,Some(api),copies,observation).await
}
async unsafe fn execute_chunks_with(workspace:&Workspace,api:Option<&ApiBatch>,copies:&[ByteCopy],observation:Option<crate::diagnostics::Identity>)->Result<Result<usize>> {
    let chunks=Mutex::new(Chunks::new(copies));let stopped=AtomicBool::new(false);
    let lanes=(0..LANES).map(|_|async {
        let mut launches=0;
        loop {
            if stopped.load(Ordering::Acquire) {break;}
            let next={chunks.lock().unwrap().next()};let Some(chunk)=next else {break;};
            // Borrowed structured Futures: dropping this caller drops the waves
            // into the original pending quarantine. No detached CPU scatter can
            // outlive borrowed MM grants or run after observer cancellation.
            let wave_result = match api {
                Some(api) => execute_wave(workspace,api,&chunk,observation).await,
                None => execute_wave_dma(workspace,&chunk,observation).await,
            };
            match wave_result {
                Ok(Ok(()))=>launches+=1,
                failure=>{stopped.store(true,Ordering::Release);return failure.map(|inner|inner.map(|_|launches));},
            }
        }
        Ok(Ok(launches))
    });
    // Always join every admitted lane, including known and unknown failures.
    // Unknown takes precedence: a different drained error cannot claim a fence.
    let results=omni_native_runtime::task::collect_bounded(lanes,std::num::NonZeroUsize::new(LANES).unwrap()).await;
    let mut unknown=None;let mut failed=None;let mut launches=0;
    for result in results {match result {Ok(Ok(count))=>launches+=count,Ok(Err(error))=>{failed.get_or_insert(error);},Err(error)=>{unknown.get_or_insert(error);}}}
    if let Some(error)=unknown {return Err(error);}
    if let Some(error)=failed {return Ok(Err(error));}
    // Host copies and the validated zero-hole complement remain disjoint from
    // every device destination. Do these once, after all real device fences.
    for copy in copies.iter().filter(|copy|copy.device.is_none()) {
        if copy.source==0 {std::ptr::write_bytes(copy.target as *mut u8,0,copy.bytes);}
        else {std::ptr::copy_nonoverlapping(copy.source as *const u8,copy.target as *mut u8,copy.bytes);}
    }
    Ok(Ok(launches))
}
async unsafe fn execute_wave(workspace:&Workspace,api:&ApiBatch,copies:&[ByteCopy],observation:Option<crate::diagnostics::Identity>)->Result<Result<()>> {
    use crate::diagnostics::Timer;
    let id=observation.unwrap_or_default();
    let trace=std::env::var("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref()==Ok("1");
    let began=std::time::Instant::now();
    let payload_bytes=copies.iter().try_fold(0usize,|bytes,copy|bytes.checked_add(copy.bytes));
    let Some((table,payload,bytes))=payload_bytes.and_then(|bytes|geometry(copies.len(),bytes)) else {
        return Ok(Err(DataFlowError::Invalid("batch descriptor/payload overflow".into())));
    };
    if bytes>crate::memory::pool::STAGING_BYTES {return Ok(Err(DataFlowError::Invalid("batch chunk exceeds registered capacity".into())));}
    let storage_diagnostic=Timer::wall(id.request,id.operation,"batch.storage_pooled").with_work_bytes(bytes);
    let mut wave=loop {
        let observed=workspace.events.observe();
        match workspace.pool.checkout(bytes) {
            Ok(wave)=>break wave,
            Err(DataFlowError::DeviceCapacity(_))=>workspace.events.wait_changed_async(observed).await,
            Err(error)=>{storage_diagnostic.finish(false);return Ok(Err(error));},
        }
    };
    storage_diagnostic.finish(true);
    let context=wave.context.clone();let mut device=0;
    {let _current=context.enter()?;check((api.mapped)(&mut device,wave.staging,0),"batch staging mapping")?;}
    let mut offset=payload;
    let descriptors=copies.iter().map(|copy| {
        let descriptor=Descriptor {source:copy.source,target:device+offset as u64,bytes:copy.bytes};
        offset+=copy.bytes;descriptor
    }).collect::<Vec<_>>();
    std::ptr::copy_nonoverlapping(descriptors.as_ptr().cast::<u8>(),wave.staging().as_mut_ptr(),table);
    let prepared=began.elapsed();
    let diagnostic=Timer::wall(id.request,id.operation,"batch.kernel_and_callback_fence").with_work_bytes(bytes-payload);
    let submitted=launch_staged(&mut wave,api,device,copies.len()).await;
    diagnostic.finish(submitted.as_ref().is_ok_and(|outcome|outcome.is_ok()));
    let joined=began.elapsed();
    match submitted {Ok(Ok(()))=>{},result=>return result}
    let diagnostic=Timer::sync(id.request,id.operation,"batch.scatter").with_work_bytes(payload_bytes.unwrap());
    let staging=wave.staging();let mut offset=payload;
    for copy in copies {
        std::ptr::copy_nonoverlapping(staging.as_ptr().add(offset),copy.target as *mut u8,copy.bytes);
        offset+=copy.bytes;
    }
    diagnostic.finish(true);
    if trace {eprintln!("[detail.batch_copy] pid={} ordinal={} copies={} bytes={} prepare_us={} join_us={} scatter_us={} total_us={}",
        std::process::id(),context.ordinal,copies.len(),payload_bytes.unwrap(),prepared.as_micros(),
        (joined-prepared).as_micros(),(began.elapsed()-joined).as_micros(),began.elapsed().as_micros());}
    Ok(Ok(()))
}
async unsafe fn launch_staged(wave:&mut NativeWave,api:&ApiBatch,descriptors:u64,count:usize)->Result<Result<()>> {
    let submission={let _current=wave.context.enter()?;
        wave.pending=true;
        check((api.kernel)(descriptors as *const c_void,count,wave.stream),"batch byte-scatter launch")
    };
    // A launch error can follow accepted work. Preserve the same actual stream
    // callback and pending-wave quarantine, including on observer cancellation.
    completion::wait(wave.context.clone(),wave.stream as usize).await?;
    wave.pending=false;
    Ok(submission)
}

#[cfg(all(test,feature="native-device-tests"))]
#[path="../../../../tests/support/cuda_producer.rs"]
mod producer_support;

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::faults::{self,Counts};
    use std::{cell::Cell,future::Future,pin::Pin,task::{Context as TaskContext,Poll,Wake,Waker}};
    unsafe extern "C" fn mapped(out:*mut u64,address:*mut c_void,_:u32)->i32 {*out=address as u64;0}
    unsafe extern "C" fn failed_kernel(_: *const c_void,_:usize,_:Handle)->i32 {700}
    static API:ApiBatch=ApiBatch {mapped,kernel:failed_kernel};
    thread_local! {static CALLS:Cell<usize>=const {Cell::new(0)};static FAIL_AT:Cell<usize>=const {Cell::new(0)};}
    unsafe extern "C" fn copy_kernel(table:*const c_void,count:usize,_:Handle)->i32 {
        let call=CALLS.with(|v|{let n=v.get()+1;v.set(n);n});
        if FAIL_AT.with(|v|v.get()==call) {return 700;}
        for descriptor in std::slice::from_raw_parts(table.cast::<Descriptor>(),count) {
            std::ptr::copy_nonoverlapping(descriptor.source as *const u8,descriptor.target as *mut u8,descriptor.bytes);
        }0
    }
    static COPY_API:ApiBatch=ApiBatch {mapped,kernel:copy_kernel};
    struct Noop;impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    fn poll_once<F:Future>(future:Pin<&mut F>)->Poll<F::Output> {
        let waker=Waker::from(Arc::new(Noop));future.poll(&mut TaskContext::from_waker(&waker))
    }
    fn workspace()->Workspace {
        let context=Context::new(Arc::new(faults::api()),0).unwrap();
        let events=Arc::new(crate::memory::CapacityEvents::default());
        let pool=WavePool::new_flags(context,LANES,crate::memory::pool::STAGING_BYTES,3).unwrap();pool.set_events(events.clone());
        CALLS.with(|v|v.set(0));FAIL_AT.with(|v|v.set(0));Workspace {pool,events}
    }
    #[test]
    fn chunk_cursor_splits_single_span_and_accounts_descriptor_budget() {
        let limit=crate::memory::pool::STAGING_BYTES;
        let copies=[ByteCopy {source:100,target:200,bytes:limit*3+17,device:Some(0)}];
        let mut cursor=Chunks::new(&copies);let mut consumed=0;let mut count=0;
        while let Some(chunk)=cursor.next() {
            assert!(!chunk.is_empty());let bytes=chunk.iter().map(|c|c.bytes).sum();
            assert!(geometry(chunk.len(),bytes).unwrap().2<=limit);
            for copy in chunk {assert_eq!(copy.source,100+consumed as u64);assert_eq!(copy.target,200+consumed as u64);consumed+=copy.bytes;}
            count+=1;
        }assert_eq!(consumed,copies[0].bytes);assert!(count>=4);
        assert!(geometry(usize::MAX,0).is_none());assert!(geometry(1,usize::MAX).is_none());
    }
    #[test]
    fn chunk_cursor_many_tiny_spans_and_zero_payload_make_progress() {
        let spans=((crate::memory::pool::STAGING_BYTES/16)+1000) as u64;
        let mut copies=Vec::new();for index in 0..spans {copies.push(ByteCopy {source:1+index,target:100000+index,bytes:1,device:Some(0)});copies.push(ByteCopy {source:1,target:1,bytes:0,device:Some(0)});}
        copies.push(ByteCopy {source:0,target:1,bytes:17,device:None});
        let mut cursor=Chunks::new(&copies);let mut count=0;let mut parts=0;
        while let Some(chunk)=cursor.next() {assert!(!chunk.is_empty());assert!(geometry(chunk.len(),chunk.iter().map(|c|c.bytes).sum()).unwrap().2<=crate::memory::pool::STAGING_BYTES);count+=chunk.len();parts+=1;}
        assert_eq!(count,spans as usize);assert!(parts>=2);
        let empty=[ByteCopy {source:1,target:1,bytes:0,device:Some(0)}];assert!(Chunks::new(&empty).next().is_none());
    }
    #[test]
    fn bounded_chunks_copy_split_spans_reuse_fixed_pool_and_preserve_host_holes() {
        faults::reset(Counts::default());let workspace=workspace();let bytes=crate::memory::pool::STAGING_BYTES*9+31;
        let source=(0..bytes).map(|i|(i%251) as u8).collect::<Vec<_>>();let mut target=vec![99;bytes+19];let host=[7u8,8,9];
        let copies=[ByteCopy {source:source.as_ptr() as u64,target:target.as_mut_ptr() as u64,bytes,device:Some(0)},
            ByteCopy {source:0,target:target.as_mut_ptr() as u64+bytes as u64,bytes:16,device:None},
            ByteCopy {source:host.as_ptr() as u64,target:target.as_mut_ptr() as u64+bytes as u64+16,bytes:3,device:None}];
        let result=omni_native_runtime::task::block_on(unsafe {execute_chunks(&workspace,&COPY_API,&copies,None)}).unwrap().unwrap();
        assert!(result>=10);assert_eq!(&target[..bytes],&source);assert_eq!(&target[bytes..bytes+16],&[0;16]);assert_eq!(&target[bytes+16..],&host);
        assert_eq!(workspace.pool.counts(),(LANES,0,0));assert_eq!(faults::counts().host_allocations,LANES);assert_eq!(faults::counts().callbacks,result);
        drop(workspace);assert_eq!(faults::counts().host_frees,LANES);
    }
    #[test]
    fn chunk_failure_stops_unstarted_work_and_joins_already_admitted_waves() {
        faults::reset(Counts {callback_pending:true,..Counts::default()});let workspace=workspace();FAIL_AT.with(|v|v.set(2));
        let source=vec![8u8;crate::memory::pool::STAGING_BYTES*12];let mut target=vec![99u8;source.len()];
        let copies=[ByteCopy {source:source.as_ptr() as u64,target:target.as_mut_ptr() as u64,bytes:source.len(),device:Some(0)}];
        let mut future=Box::pin(unsafe {execute_chunks(&workspace,&COPY_API,&copies,None)});
        assert!(poll_once(future.as_mut()).is_pending());assert_eq!(faults::counts().callbacks,LANES);assert_eq!(workspace.pool.counts(),(0,LANES,0));
        for _ in 0..LANES {faults::complete_callback();}
        assert!(poll_once(future.as_mut()).is_pending());let callbacks=faults::counts().callbacks;assert_eq!(callbacks,LANES+1);
        faults::complete_callback();assert!(matches!(poll_once(future.as_mut()),Poll::Ready(Ok(Err(_)))));drop(future);
        assert_eq!(workspace.pool.counts(),(LANES,0,0));assert!(target.contains(&99));assert!(target.contains(&8));drop(workspace);assert_eq!(faults::counts().host_frees,LANES);
    }
    #[test]
    fn unknown_chunk_callbacks_quarantine_every_pending_wave_without_scatter() {
        faults::reset(Counts {callback_pending:true,fail_callback_status:true,..Counts::default()});let workspace=workspace();
        let source=vec![8u8;crate::memory::pool::STAGING_BYTES*5];let mut target=vec![99u8;source.len()];
        let copies=[ByteCopy {source:source.as_ptr() as u64,target:target.as_mut_ptr() as u64,bytes:source.len(),device:Some(0)}];
        let mut future=Box::pin(unsafe {execute_chunks(&workspace,&COPY_API,&copies,None)});assert!(poll_once(future.as_mut()).is_pending());
        for _ in 0..LANES {faults::complete_callback();}
        assert!(matches!(poll_once(future.as_mut()),Poll::Ready(Err(DataFlowError::Quarantined(_)))));drop(future);
        assert_eq!(workspace.pool.counts(),(0,0,LANES));assert!(target.iter().all(|v|*v==99));assert_eq!(faults::counts().host_frees,0);
    }
    #[test]
    fn dropping_borrowed_batch_quarantines_inflight_and_late_callbacks_never_scatter() {
        faults::reset(Counts {callback_pending:true,..Counts::default()});let workspace=workspace();
        let source=vec![8u8;crate::memory::pool::STAGING_BYTES*5];let mut target=vec![99u8;source.len()];
        let copies=[ByteCopy {source:source.as_ptr() as u64,target:target.as_mut_ptr() as u64,bytes:source.len(),device:Some(0)}];
        let mut future=Box::pin(unsafe {execute_chunks(&workspace,&COPY_API,&copies,None)});assert!(poll_once(future.as_mut()).is_pending());drop(future);
        assert_eq!(workspace.pool.counts(),(0,0,LANES));for _ in 0..LANES {faults::complete_callback();}
        assert!(target.iter().all(|v|*v==99));assert_eq!(faults::counts().host_frees,0);
    }
    #[cfg(feature="native-device-tests")]
    #[test]
    fn real_bounded_copy_drop_with_inflight_dma_retains_waves_and_never_scatters_late() {
        use crate::{Transport,global_param::local_transport::LocalTransport,memory::{Location,StorageMedium,Completion,ProducerOutcome}};
        let name="memory::backends::device::batch_copy::tests::real_bounded_copy_drop_with_inflight_dma_retains_waves_and_never_scatters_late";
        if !super::producer_support::isolated(name) {return;}
        let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("explicit real CUDA device").parse().unwrap();
        let bytes=crate::memory::pool::STAGING_BYTES*5;
        let transport=LocalTransport::default();let location=Location {endpoint:"local".into(),epoch:1,pool:"bounded-drop-source".into(),storage:StorageMedium::Device {device:ordinal}};
        transport.register_device_location(location.clone(),1,bytes).unwrap();let pages=transport.allocate_replicas(&location,bytes,1).unwrap();
        assert!(matches!(transport.write_replica(&pages[0],&vec![73;bytes]),Completion::Complete));
        let mut producer=transport.prepare_device_write(&pages).unwrap();let source=unsafe {producer.views().unwrap()[0].address};
        unsafe {producer.record_completion(std::ptr::null_mut()).unwrap();}
        assert_eq!(super::producer_support::ready(||producer.poll()),ProducerOutcome::Complete);
        let context=Context::shared(ordinal).unwrap();let events=Arc::new(crate::memory::CapacityEvents::default());
        let pool=WavePool::new_flags(context.clone(),LANES,crate::memory::pool::STAGING_BYTES,3).unwrap();pool.set_events(events.clone());let workspace=Workspace {pool,events};
        let api=ApiBatch::load().unwrap();let mut warm=[0u8;3];let warm_copy=[ByteCopy {source,target:warm.as_mut_ptr() as u64,bytes:3,device:Some(ordinal)}];
        assert_eq!(omni_native_runtime::task::block_on(unsafe {execute_chunks(&workspace,api,&warm_copy,None)}).unwrap().unwrap(),1);assert_eq!(warm,[73;3]);
        struct Gate {open:Mutex<bool>,ready:std::sync::Condvar}
        unsafe extern "C" fn blocked(_:Handle,_:i32,data:Handle) {let gate=Box::from_raw(data.cast::<Arc<Gate>>());let mut open=gate.open.lock().unwrap();while !*open {open=gate.ready.wait(open).unwrap();}}
        let gate=Arc::new(Gate {open:Mutex::new(false),ready:std::sync::Condvar::new()});
        // Allocate all owners first: blocked CUDA callbacks must not overlap a
        // synchronizing driver allocation/free in this isolated fault process.
        let waves=(0..LANES).map(|_|workspace.pool.checkout(1).unwrap()).collect::<Vec<_>>();let streams=waves.iter().map(|wave|wave.stream as usize).collect::<Vec<_>>();
        for wave in &waves {let _current=context.enter().unwrap();let data=Box::into_raw(Box::new(gate.clone())).cast();assert_eq!(unsafe {(context.api.stream_callback)(wave.stream,blocked,data,0)},0);}
        drop(waves);
        let mut target=vec![99u8;bytes];let copies=[ByteCopy {source,target:target.as_mut_ptr() as u64,bytes,device:Some(ordinal)}];
        let mut future=Box::pin(unsafe {execute_chunks(&workspace,api,&copies,None)});
        assert!(poll_once(future.as_mut()).is_pending());assert_eq!(workspace.pool.counts(),(0,LANES,0));
        drop(future);assert_eq!(workspace.pool.counts(),(0,0,LANES));assert!(target.iter().all(|v|*v==99));
        *gate.open.lock().unwrap()=true;gate.ready.notify_all();
        for stream in streams {let _current=context.enter().unwrap();assert_eq!(unsafe {(context.api.synchronize)(stream as Handle)},0);}
        // Actual late callbacks ran after observer drop. They cannot scatter
        // into the original target or return abandoned waves to the pool.
        assert!(target.iter().all(|v|*v==99));assert_eq!(workspace.pool.counts(),(0,0,LANES));assert!(matches!(workspace.pool.checkout(1),Err(DataFlowError::Exhausted(_))));
        drop(producer);transport.free_replicas(&pages).unwrap();
    }
    #[test]
    fn failed_launch_still_joins_stream_and_returns_failed_receipt() {
        faults::reset(Counts::default());
        let context=Context::new(Arc::new(faults::api()),0).unwrap();
        let mut wave=NativeWave::new_flags(context,128,3).unwrap();
        let result=omni_native_runtime::task::block_on(unsafe {launch_staged(&mut wave,&API,0,1)});
        assert!(result.unwrap().is_err());assert!(!wave.pending);
        assert_eq!(faults::counts().callbacks,1);drop(wave);assert_eq!(faults::counts().host_frees,1);
    }
    #[test]
    fn failed_physical_callback_retains_staging_wave() {
        for registration in [false,true] {
            faults::reset(Counts {fail_callback_register:registration,fail_callback_status:!registration,..Counts::default()});
            let context=Context::new(Arc::new(faults::api()),0).unwrap();
            let mut wave=NativeWave::new_flags(context,128,3).unwrap();
            let result=omni_native_runtime::task::block_on(unsafe {launch_staged(&mut wave,&API,0,1)});
            assert!(matches!(result,Err(DataFlowError::Quarantined(_))));
            assert!(wave.pending);drop(wave);assert_eq!(faults::counts().host_frees,0);
        }
    }
}
async unsafe fn execute_wave_dma(workspace:&Workspace,copies:&[ByteCopy],observation:Option<crate::diagnostics::Identity>)->Result<Result<()>> {
    use crate::diagnostics::Timer;
    let id=observation.unwrap_or_default();
    let payload_bytes=copies.iter().try_fold(0usize,|bytes,copy|bytes.checked_add(copy.bytes));
    let Some(bytes)=payload_bytes else {
        return Ok(Err(DataFlowError::Invalid("batch DMA payload overflow".into())));
    };
    if bytes>crate::memory::pool::STAGING_BYTES {
        return Ok(Err(DataFlowError::Invalid("batch DMA chunk exceeds registered capacity".into())));
    }
    let storage_diagnostic=Timer::wall(id.request,id.operation,"batch.storage_pooled").with_work_bytes(bytes);
    let mut wave=loop {
        let observed=workspace.events.observe();
        match workspace.pool.checkout(bytes) {
            Ok(wave)=>break wave,
            Err(DataFlowError::DeviceCapacity(_))=>workspace.events.wait_changed_async(observed).await,
            Err(error)=>{storage_diagnostic.finish(false);return Ok(Err(error));},
        }
    };
    storage_diagnostic.finish(true);
    let mut offset=0usize;
    let dma_copies:Vec<Copy>=copies.iter().map(|copy| {
        let item=Copy::Download {source:copy.source,staging:offset,bytes:copy.bytes};
        offset+=copy.bytes;
        item
    }).collect();
    let diagnostic=Timer::wall(id.request,id.operation,"batch.dma_and_callback_fence").with_work_bytes(bytes);
    let outcome=wave.execute_async(&dma_copies).await;
    diagnostic.finish(outcome.is_ok());
    if let Err(error)=outcome {
        if wave.pending { return Err(error); }
        return Ok(Err(error));
    }
    let scatter_diag=Timer::sync(id.request,id.operation,"batch.scatter").with_work_bytes(bytes);
    let staging=wave.staging();
    let mut offset=0usize;
    for copy in copies {
        std::ptr::copy_nonoverlapping(staging.as_ptr().add(offset),copy.target as *mut u8,copy.bytes);
        offset+=copy.bytes;
    }
    scatter_diag.finish(true);
    Ok(Ok(()))
}
