use super::*;
use crate::types::{DataFlowError,Result};
use crate::{global_param::local_transport::LocalTransport,lifecycle::RequestScope,
    memory::{FileDurability,Location,StorageMedium},transport::Transport,weight_share::Dtype};
use std::sync::{Arc,atomic::AtomicBool};
fn location(pool:&str)->Location {Location {endpoint:"tensor-test".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}
fn arena(slots:usize)->(Arc<LocalTransport>,TensorArena) {
    let transport=Arc::new(LocalTransport::for_endpoint("tensor-test",1).unwrap());
    let location=location("tmp");transport.register_location(location.clone(),slots,32).unwrap();
    let arena=TensorArena::new(transport.clone(),location,32).unwrap();(transport,arena)
}
fn spec()->TensorSpec {TensorSpec::contiguous(Dtype::U8,vec![2,4])}
fn tensor(arena:&TensorArena,value:u8)->Arc<TensorLease> {omni_native_runtime::task::block_on(arena.write_batch(&[spec()],&[vec![value;8]])).unwrap().remove(0)}
fn store()->TmpParams {TmpParams::new(1,TmpLimits {capacity_bytes:128,max_owners:8,max_outputs_per_owner:16,max_output_bytes:32,max_cache_entries:8}).unwrap()}
fn scope(store:&TmpParams,request:u64)->Arc<RequestScope> {Arc::new(RequestScope::new(store.open().unwrap(),request,Arc::new(AtomicBool::new(false))))}
fn put(store:&TmpParams,scope:&Arc<RequestScope>,op:u64,name:&str,tensor:Arc<TensorLease>)->TmpLease {
    store.publish_tensors(scope,op,vec![NamedTensor {name:name.into(),tensor}]).unwrap().remove(0)
}
#[test]
fn typed_empty_tensor_retains_one_real_quantum_and_duplicate_aliases_charge_once() {
    let (transport,arena)=arena(2);let p=store();let request=scope(&p,1);
    let empty=TensorSpec::contiguous(Dtype::F32,vec![0,3]);
    let tensors=omni_native_runtime::task::block_on(p.write_tensor_batch(&request,&arena,&[empty.clone()],&[vec![]])).unwrap();
    assert_eq!(empty.byte_len().unwrap(),0);assert_eq!(tensors[0].allocation().bytes,1);
    let bindings=p.publish_tensors(&request,1,vec![NamedTensor {name:"empty".into(),tensor:tensors[0].clone()},NamedTensor {name:"alias".into(),tensor:tensors[0].clone()}]).unwrap();
    assert_eq!(p.used_bytes(),32);assert_eq!(transport.pool_usage(arena.location()).unwrap().available,1);
    assert!(bindings[0].read_bytes().unwrap().is_empty());
    let copy=omni_native_runtime::task::block_on(arena.copy_batch(&tensors)).unwrap();assert!(copy[0].read().unwrap().is_empty());
    drop(copy);drop(tensors);request.cancel();p.release_request(request.owner(),1).unwrap();p.release_request(request.owner(),1).unwrap();
    assert_eq!(p.used_bytes(),32);drop(bindings);assert_eq!(p.used_bytes(),0);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,2);
}
#[test]
fn typed_variable_span_uses_common_arena_exact_io_and_rounded_charge() {
    let (transport,arena)=arena(8);
    let p=TmpParams::new(1,TmpLimits {capacity_bytes:256,max_owners:8,max_outputs_per_owner:16,max_output_bytes:256,max_cache_entries:8}).unwrap();
    let request=scope(&p,1);let spec=TensorSpec::contiguous(Dtype::U8,vec![70]);
    let values=(0..70u8).collect::<Vec<_>>();
    let tensors=omni_native_runtime::task::block_on(p.write_tensor_batch(&request,&arena,&[spec.clone()],std::slice::from_ref(&values))).unwrap();
    assert_eq!(tensors[0].allocation().bytes,70);assert_eq!(tensors[0].allocation().reserved_slots(),3);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,5);
    put(&p,&request,1,"large",tensors[0].clone());assert_eq!(p.used_bytes(),96);
    let copy=omni_native_runtime::task::block_on(arena.copy_batch(&tensors)).unwrap();assert_eq!(copy[0].read().unwrap(),values);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,2);
    drop(copy);drop(tensors);request.cancel();p.release_request(request.owner(),1).unwrap();
    assert_eq!(p.used_bytes(),0);assert_eq!(transport.pool_usage(arena.location()).unwrap().available,8);
}
#[test]
fn typed_host_file_batch_copy_strided_views_and_final_reader_reclamation() {
    let (transport,arena)=arena(2);let temporary=tempfile::tempdir().unwrap();
    let mut file=location("tmp-ssd");file.storage=StorageMedium::File {volume:"test".into()};
    transport.register_temporary_file_location(file.clone(),temporary.path(),2,32,FileDurability::Buffered).unwrap();
    let target=TensorArena::new(transport.clone(),file,32).unwrap();
    let tensors=omni_native_runtime::task::block_on(arena.write_batch(&[spec(),spec()],&[vec![0,1,2,3,4,5,6,7],vec![9;8]])).unwrap();
    assert!(omni_native_runtime::task::block_on(arena.write_batch(&[spec()],&[vec![0;8]])).is_err());
    let copies=omni_native_runtime::task::block_on(target.copy_batch(&tensors)).unwrap();assert_eq!(copies[0].read().unwrap(),vec![0,1,2,3,4,5,6,7]);
    let view=tensors[0].view(TensorSpec {dtype:Dtype::U8,shape:vec![2,2],strides:vec![4,2],offset:1}).unwrap();
    assert_eq!(view.read().unwrap(),vec![1,3,5,7]);
    assert!(tensors[0].view(TensorSpec::contiguous(Dtype::U8,vec![9])).is_err());
    drop(tensors);assert!(transport.allocate_replicas(arena.location(),32,2).is_err());
    drop(view);let all=transport.allocate_replicas(arena.location(),32,2).unwrap();transport.free_replicas(&all).unwrap();
    drop(copies);assert!(omni_native_runtime::task::block_on(target.write_batch(&[spec(),spec()],&[vec![1;8],vec![2;8]])).is_ok());
}
#[test]
fn typed_invalid_batch_does_not_reserve_or_mutate_and_global_capacity_is_separate() {
    let (transport,arena)=arena(2);let global=location("global");transport.register_location(global.clone(),1,32).unwrap();
    assert!(omni_native_runtime::task::block_on(arena.write_batch(&[spec(),spec()],&[vec![1;8],vec![2;7]])).is_err());
    let filled=omni_native_runtime::task::block_on(arena.write_batch(&[spec(),spec()],&[vec![1;8],vec![2;8]])).unwrap();
    let global_slot=transport.allocate_replica(&global,32).unwrap();
    assert_eq!(filled[0].read().unwrap(),vec![1;8]);transport.free_replica(&global_slot).unwrap();
}
#[test]
fn typed_request_names_replay_cache_fanout_handoff_and_cancel_share_one_store() {
    let (_,arena)=arena(4);let p=store();let a=scope(&p,1);
    let b=Arc::new(RequestScope::new(a.owner(),2,Arc::new(AtomicBool::new(false))));let c=scope(&p,1);
    let t=tensor(&arena,7);let original=put(&p,&a,1,"x",t.clone());
    let replay=put(&p,&a,1,"x",t.clone());assert_eq!(original.binding,replay.binding);assert_eq!(p.used_bytes(),32);
    assert!(p.publish_tensors(&a,1,vec![NamedTensor {name:"changed".into(),tensor:t}]).is_err());
    put(&p,&b,1,"x",tensor(&arena,8));assert_eq!(p.acquire_tensor(&a,"x").unwrap().read_bytes().unwrap(),vec![7;8]);
    p.publish_tensor_cache(&a,vec![CachePublication {name:"x".into(),key:"cache".into(),aux:Some(serde_json::json!({"shape":[2,4]}))}]).unwrap();
    let targets=vec![(b.clone(),vec![("x".into(),"shared".into())]),(c.clone(),vec![("x".into(),"shared".into())])];
    let bindings=p.transfer_tensors(&a,2,&targets,false).unwrap();assert_eq!(bindings,p.transfer_tensors(&a,2,&targets,false).unwrap());assert_eq!(p.used_bytes(),64);
    let moving=vec![(b.clone(),vec![("x".into(),"moved".into())])];
    let moved=p.transfer_tensors(&a,3,&moving,true).unwrap();assert_eq!(moved,p.transfer_tensors(&a,3,&moving,true).unwrap());
    assert!(p.acquire_tensor(&a,"x").is_err());a.cancel();p.release_request(a.owner(),1).unwrap();
    assert_eq!(p.acquire_tensor(&b,"moved").unwrap().read_bytes().unwrap(),vec![7;8]);
    let hits=p.query_tensor_cache(&c,vec![(CacheQuery {name:"hit".into(),key:"cache".into(),preferred_pools:vec![]},spec()),(CacheQuery {name:"miss".into(),key:"absent".into(),preferred_pools:vec![]},spec())]).unwrap();
    assert!(hits[0].hit);assert!(!hits[1].hit);assert!(p.acquire_tensor(&c,"miss").is_err());
    b.cancel();c.cancel();p.release_request(b.owner(),2).unwrap();p.release_request(c.owner(),1).unwrap();
    assert_eq!(p.clear_cache(),0);drop(original);drop(replay);assert_eq!(p.clear_cache(),1);assert_eq!(p.used_bytes(),0);
}
#[test]
fn typed_cache_mismatch_and_fanout_error_install_nothing() {
    let (_,arena)=arena(2);let p=store();let a=scope(&p,1);let b=scope(&p,1);let c=scope(&p,1);
    put(&p,&a,1,"x",tensor(&arena,1));p.publish_tensor_cache(&a,vec![CachePublication {name:"x".into(),key:"k".into(),aux:None}]).unwrap();
    assert!(p.query_tensor_cache(&b,vec![(CacheQuery {name:"x".into(),key:"k".into(),preferred_pools:vec![]},TensorSpec::contiguous(Dtype::I64,vec![1]))]).is_err());
    assert!(p.acquire_tensor(&b,"x").is_err());c.cancel();
    assert!(p.transfer_tensors(&a,2,&[(b.clone(),vec![("x".into(),"x".into())]),(c,vec![("x".into(),"x".into())])],false).is_err());
    assert!(p.acquire_tensor(&b,"x").is_err());assert_eq!(p.used_bytes(),32);
}
#[test]
fn typed_aliases_charge_one_physical_slot_and_idle_cache_pressure_reclaims_real_storage() {
    let (_,arena)=arena(1);let p=store();let a=scope(&p,1);let t=tensor(&arena,1);
    p.publish_tensors(&a,1,vec![NamedTensor {name:"a".into(),tensor:t.clone()},NamedTensor {name:"b".into(),tensor:t.clone()}]).unwrap();
    assert_eq!(p.used_bytes(),32);
    p.publish_tensor_cache(&a,vec![CachePublication {name:"a".into(),key:"k".into(),aux:None}]).unwrap();
    a.cancel();p.release_request(a.owner(),1).unwrap();assert_eq!(p.used_bytes(),32);
    // A tensor retained outside the name registry is still a real reader.
    assert_eq!(t.read().unwrap(),vec![1;8]);drop(t);
    let b=scope(&p,1);let tensors=omni_native_runtime::task::block_on(p.write_tensor_batch(&b,&arena,&[spec()],&[vec![2;8]])).unwrap();
    assert_eq!(p.cached_entries(),0);put(&p,&b,1,"new",tensors[0].clone());drop(tensors);
    assert_eq!(p.used_bytes(),32);b.cancel();p.release_request(b.owner(),1).unwrap();assert_eq!(p.used_bytes(),0);
}

#[cfg(feature="native-device-tests")]
#[test]
fn tensor_native_device_actual_typed_write_copy_and_final_view_reclamation() {
    let backend=Arc::new(LocalTransport::for_endpoint("typed-cuda",1).unwrap());
    let location=Location {endpoint:"typed-cuda".into(),epoch:1,pool:"tmp-cuda".into(),storage:StorageMedium::Device {device:0}};
    backend.register_device_location(location.clone(),3,4096).unwrap();
    let arena=TensorArena::new(backend.clone(),location,4096).unwrap();
    let spec=TensorSpec::contiguous(Dtype::F32,vec![2,2]);
    let bytes=[1f32,2.,3.,4.].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let tensors=omni_native_runtime::task::block_on(arena.write_batch(&[spec.clone()],std::slice::from_ref(&bytes))).unwrap();
    assert_eq!(tensors[0].read().unwrap(),bytes);
    let copies=omni_native_runtime::task::block_on(arena.copy_batch(&tensors)).unwrap();assert_eq!(copies[0].read().unwrap(),bytes);
    let view=tensors[0].view(TensorSpec {dtype:Dtype::F32,shape:vec![2],strides:vec![2],offset:4}).unwrap();
    assert_eq!(view.read().unwrap(),[2f32,4.].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
    drop(tensors);drop(copies);assert!(backend.allocate_replicas(arena.location(),4096,3).is_err());drop(view);
    let all=backend.allocate_replicas(arena.location(),4096,3).unwrap();backend.free_replicas(&all).unwrap();
}

#[cfg(feature="native-device-tests")]
#[test]
fn tensor_native_device_producer_real_event_cancel_and_abandonment() {
    use std::{ffi::c_void,task::Poll};
    unsafe {
        let library=libc::dlopen(c"libcuda.so.1".as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL);assert!(!library.is_null());
        macro_rules! function {($name:literal,$ty:ty)=> {{let symbol=libc::dlsym(library,concat!($name,"\0").as_ptr().cast());assert!(!symbol.is_null());std::mem::transmute::<*mut c_void,$ty>(symbol)}};}
        let init=function!("cuInit",unsafe extern "C" fn(u32)->i32);
        let retain=function!("cuDevicePrimaryCtxRetain",unsafe extern "C" fn(*mut *mut c_void,i32)->i32);
        let push=function!("cuCtxPushCurrent_v2",unsafe extern "C" fn(*mut c_void)->i32);
        let pop=function!("cuCtxPopCurrent_v2",unsafe extern "C" fn(*mut *mut c_void)->i32);
        let release=function!("cuDevicePrimaryCtxRelease_v2",unsafe extern "C" fn(i32)->i32);
        let create=function!("cuStreamCreate",unsafe extern "C" fn(*mut *mut c_void,u32)->i32);
        let destroy=function!("cuStreamDestroy_v2",unsafe extern "C" fn(*mut c_void)->i32);
        let memset=function!("cuMemsetD8Async",unsafe extern "C" fn(u64,u8,usize,*mut c_void)->i32);
        assert_eq!(init(0),0);let mut context=std::ptr::null_mut();assert_eq!(retain(&mut context,0),0);assert_eq!(push(context),0);
        let mut stream=std::ptr::null_mut();assert_eq!(create(&mut stream,0),0);
        let backend=Arc::new(LocalTransport::for_endpoint("typed-cuda-event",1).unwrap());
        let location=Location {endpoint:"typed-cuda-event".into(),epoch:1,pool:"tmp".into(),storage:StorageMedium::Device {device:0}};
        backend.register_device_location(location.clone(),2,4096).unwrap();let arena=TensorArena::new(backend.clone(),location,4096).unwrap();
        let spec=TensorSpec::contiguous(Dtype::U8,vec![8]);
        for cancelled in [false,true] {
            let mut writer=arena.prepare_device_batch(&[spec.clone()]).unwrap();
            assert!(writer.take_ready().is_err());let view=writer.views().unwrap()[0];
            assert_eq!(memset(view.address,17,8,stream),0);if cancelled {writer.cancel();}
            writer.record_completion(stream).unwrap();let deadline=std::time::Instant::now()+std::time::Duration::from_secs(5);
            let outcome=loop {match writer.poll() {Poll::Ready(outcome)=>break outcome,Poll::Pending=>{assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}}};
            if cancelled {assert_eq!(outcome,crate::memory::ProducerOutcome::Cancelled);assert!(writer.take_ready().is_err());}
            else {assert_eq!(outcome,crate::memory::ProducerOutcome::Complete);let tensors=writer.take_ready().unwrap();assert_eq!(tensors[0].read().unwrap(),vec![17;8]);}
            drop(writer);let all=backend.allocate_replicas(arena.location(),4096,2).unwrap();backend.free_replicas(&all).unwrap();
        }
        let mut abandoned=arena.prepare_device_batch(&[spec]).unwrap();abandoned.views().unwrap();drop(abandoned);
        assert!(backend.allocate_replicas(arena.location(),4096,2).is_err());
        assert_eq!(destroy(stream),0);let mut popped=std::ptr::null_mut();assert_eq!(pop(&mut popped),0);assert_eq!(release(0),0);libc::dlclose(library);
    }
}

#[test]
fn same_session_multiple_tmp_outputs_and_local_consumers_release_independently() {
    let (transport,arena)=arena(4);let p=store();
    let producer=scope(&p,1);let first=scope(&p,2);let second=scope(&p,3);
    for request in [&producer,&first,&second] {request.bind_session("same-business-session").unwrap();}
    drop(put(&p,&producer,1,"audio",tensor(&arena,7)));
    drop(put(&p,&producer,2,"metadata",tensor(&arena,8)));
    let bindings=p.transfer_tensors(&producer,3,&[
        (first.clone(),vec![("audio".into(),"audio".into()),("audio".into(),"audio_alias".into()),("metadata".into(),"metadata".into())]),
        (second.clone(),vec![("audio".into(),"audio".into()),("metadata".into(),"metadata".into())]),
    ],false).unwrap();
    assert_eq!(p.used_bytes(),64,"names and consumers do not allocate or charge copies");
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,2);
    producer.cancel();assert_eq!(p.release_request(producer.owner(),producer.request()).unwrap(),2);
    assert_eq!(p.release_batch(first.owner(),&[bindings[0].clone()]).unwrap(),vec![true]);
    assert_eq!(p.acquire_tensor(&first,"audio_alias").unwrap().read_bytes().unwrap(),vec![7;8]);
    assert_eq!(p.acquire_tensor(&first,"metadata").unwrap().read_bytes().unwrap(),vec![8;8]);
    first.cancel();p.release_request(first.owner(),first.request()).unwrap();
    assert_eq!(p.used_bytes(),64,"another same-session consumer still uses both outputs");
    assert_eq!(p.acquire_tensor(&second,"audio").unwrap().read_bytes().unwrap(),vec![7;8]);
    assert_eq!(p.acquire_tensor(&second,"metadata").unwrap().read_bytes().unwrap(),vec![8;8]);
    second.cancel();p.release_request(second.owner(),second.request()).unwrap();
    assert_eq!(p.used_bytes(),0);assert_eq!(transport.pool_usage(arena.location()).unwrap().available,4);
}

#[test]
fn batch_tmp_handoff_to_distinct_sessions_keeps_remaining_consumer_and_actual_reader() {
    let (transport,arena)=arena(2);let p=store();
    let batch=scope(&p,1);let first=scope(&p,2);let second=scope(&p,3);
    first.bind_session("session-a").unwrap();second.bind_session("session-b").unwrap();
    drop(put(&p,&batch,1,"output",tensor(&arena,9)));
    p.transfer_tensors(&batch,2,&[
        (first.clone(),vec![("output".into(),"member".into())]),
        (second.clone(),vec![("output".into(),"member".into())]),
    ],false).unwrap();
    batch.cancel();p.release_request(batch.owner(),batch.request()).unwrap();
    first.cancel();p.release_request(first.owner(),first.request()).unwrap();
    assert_eq!(p.used_bytes(),32);
    let reader=p.acquire_tensor(&second,"member").unwrap();
    second.cancel();p.release_request(second.owner(),second.request()).unwrap();
    assert_eq!(reader.read_bytes().unwrap(),vec![9;8]);assert_eq!(p.used_bytes(),32);
    drop(reader);assert_eq!(p.used_bytes(),0);assert_eq!(transport.pool_usage(arena.location()).unwrap().available,2);
}

#[test]
fn tmp_session_membership_deduplicates_views_and_failed_fanout_rolls_back() {
    let (_,arena)=arena(2);let p=store();
    let source=scope(&p,1);let same=scope(&p,2);let other=scope(&p,3);
    source.bind_session("session-a").unwrap();same.bind_session("session-a").unwrap();
    other.bind_session("session-b").unwrap();
    let raw=tensor(&arena,7);
    let view=raw.view(TensorSpec {dtype:Dtype::U8,shape:vec![2,2],strides:vec![4,2],offset:1}).unwrap();
    p.publish_tensors(&source,1,vec![NamedTensor {name:"full".into(),tensor:raw.clone()},NamedTensor {name:"view".into(),tensor:view.clone()}]).unwrap();
    assert_eq!(raw.session_count(),1);
    p.transfer_tensors(&source,2,&[(same.clone(),vec![("view".into(),"view".into())])],false).unwrap();
    assert_eq!(raw.session_count(),1,"another view/owner in the same session shares the physical usage pin");
    assert!(p.transfer_tensors(&source,3,&[(other.clone(),vec![("full".into(),"full".into())]),(same.clone(),vec![("full".into(),"view".into())])],false).is_err());
    assert_eq!(raw.session_count(),1,"failed preflight leaves no prospective session usage");
    assert!(p.acquire_tensor(&other,"full").is_err());
    assert_eq!(p.acquire_tensor(&source,"full").unwrap().read_bytes().unwrap(),vec![7;8]);
    p.transfer_tensors(&source,4,&[(other.clone(),vec![("full".into(),"full".into())])],false).unwrap();
    assert_eq!(raw.session_count(),2);
    source.cancel();p.release_request(source.owner(),source.request()).unwrap();
    assert_eq!(raw.session_count(),2);
    assert_eq!(p.acquire_tensor(&same,"view").unwrap().read_bytes().unwrap(),vec![7;4]);
    same.cancel();p.release_request(same.owner(),same.request()).unwrap();assert_eq!(raw.session_count(),1);
    other.cancel();p.release_request(other.owner(),other.request()).unwrap();assert_eq!(raw.session_count(),0);
    drop(view);drop(raw);assert_eq!(p.used_bytes(),0);
}

#[test]
fn tmp_cache_retains_storage_without_retaining_finished_session_usage() {
    let (transport,arena)=arena(1);let p=store();let source=scope(&p,1);let consumer=scope(&p,2);
    source.bind_session("publisher").unwrap();consumer.bind_session("consumer").unwrap();
    let raw=tensor(&arena,8);drop(put(&p,&source,1,"output",raw.clone()));
    p.publish_tensor_cache(&source,vec![CachePublication {name:"output".into(),key:"cached".into(),aux:None}]).unwrap();
    assert_eq!(raw.session_count(),1);
    source.cancel();p.release_request(source.owner(),source.request()).unwrap();assert_eq!(raw.session_count(),0);
    for _ in 0..3 {
        let hits=p.query_tensor_cache(&consumer,vec![(CacheQuery {name:"output".into(),key:"cached".into(),preferred_pools:vec![]},spec())]).unwrap();
        assert!(hits[0].hit);assert_eq!(raw.session_count(),1);
        assert_eq!(p.acquire_tensor(&consumer,"output").unwrap().read_bytes().unwrap(),vec![8;8]);
        p.release_batch(consumer.owner(),&[hits[0].binding.clone().unwrap()]).unwrap();assert_eq!(raw.session_count(),0);
    }
    assert_eq!(p.clear_cache(),0,"an actual external tensor still uses the cached allocation");
    drop(raw);assert_eq!(p.clear_cache(),1);assert_eq!(p.used_bytes(),0);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,1);
}

#[test]
fn tmp_cache_pressure_credits_unique_backing_only_after_all_cached_views_retire() {
    let (transport,arena)=arena(3);
    let p=TmpParams::new(1,TmpLimits {capacity_bytes:96,max_owners:8,max_outputs_per_owner:16,max_output_bytes:32,max_cache_entries:8}).unwrap();
    let source=scope(&p,1);source.bind_session("publisher").unwrap();
    let first=tensor(&arena,1);let view=first.view(TensorSpec {dtype:Dtype::U8,shape:vec![2,2],strides:vec![4,2],offset:1}).unwrap();
    p.publish_tensors(&source,1,vec![NamedTensor {name:"full".into(),tensor:first.clone()},NamedTensor {name:"view".into(),tensor:view.clone()},NamedTensor {name:"second".into(),tensor:tensor(&arena,2)}]).unwrap();
    p.publish_tensor_cache(&source,vec![CachePublication {name:"full".into(),key:"full".into(),aux:None},CachePublication {name:"view".into(),key:"view".into(),aux:None},CachePublication {name:"second".into(),key:"second".into(),aux:None}]).unwrap();
    source.cancel();p.release_request(source.owner(),source.request()).unwrap();drop(view);drop(first);
    assert_eq!(p.used_bytes(),64);
    // A new 96-byte batch needs both physical allocations, despite three cache keys.
    let replacement=scope(&p,2);
    drop(p.publish_request_batch(&replacement,(0..3).map(|i|TmpOutput {name:format!("replacement-{i}"),bytes:vec![3;32]}).collect()).unwrap());
    assert_eq!(p.cached_entries(),0);assert_eq!(p.used_bytes(),96);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,3);
    replacement.cancel();p.release_request(replacement.owner(),replacement.request()).unwrap();assert_eq!(p.used_bytes(),0);
}

#[test]
fn completed_subviews_stream_before_join_retain_parent_and_reject_widening() {
    use crate::memory::{ImportedHostWrite,ImportedHostRead,ProducerOutcome};
    use std::{os::unix::net::UnixStream,task::Poll};
    let (transport,arena)=arena(2);
    let mut writer=arena.prepare_host_batch(&[TensorSpec::contiguous(Dtype::U8,vec![8])]).unwrap();
    writer.declare_participants(2).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let mut worker=unsafe {ImportedHostWrite::open(writer.export_participant_host(1,server).unwrap(),client)}.unwrap();
    let address=unsafe {worker.views().unwrap()[0].address as *mut u8};
    unsafe {*address=31;}
    let first=unsafe {writer.completed_view(0,TensorSpec::contiguous(Dtype::U8,vec![1]))}.unwrap();
    assert_eq!(first.read().unwrap(),vec![31]);
    assert_eq!(writer.poll(),Poll::Pending,"first row must not finish either producer");
    assert!(first.view(TensorSpec::contiguous(Dtype::U8,vec![2])).is_err());
    assert!(unsafe {writer.completed_view(0,TensorSpec::contiguous(Dtype::U8,vec![9]))}.is_err());
    assert!(unsafe {writer.completed_view(1,TensorSpec::contiguous(Dtype::U8,vec![1]))}.is_err());
    let copies=omni_native_runtime::task::block_on(arena.copy_batch(&[first.clone()])).unwrap();
    assert_eq!(copies[0].read().unwrap(),vec![31]);
    let allocation_bytes=transport.read_replica(copies[0].allocation()).unwrap();
    assert_eq!(allocation_bytes,vec![31],"copy must compact completed subview without reading unfinished parent bytes");
    drop(copies);
    assert!(TensorLease::prepare_remote_source(&[first.clone()]).is_err());
    unsafe {*address.add(1)=32;}
    let second=unsafe {writer.completed_view(0,TensorSpec {dtype:Dtype::U8,shape:vec![1],strides:vec![],offset:1})}.unwrap();
    assert_eq!(first.read().unwrap(),vec![31]);assert_eq!(second.read().unwrap(),vec![32]);
    let ordinary=tensor(&arena,7);
    let mut read=arena.prepare_read_batch(&[first.clone(),second.clone(),ordinary.clone()]).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let mut reader=unsafe {ImportedHostRead::open(read.export_host(server).unwrap(),client)}.unwrap();
    let views=unsafe {reader.views()}.unwrap();assert_eq!(views.len(),3);
    assert_eq!(unsafe {*(views[0].address as *const u8)},31);
    assert_eq!(unsafe {*((views[1].address+1) as *const u8)},32);
    unsafe {worker.close().unwrap();writer.host_views().unwrap();writer.finish_host().unwrap();}
    assert_eq!(crate::memory::await_poll(||writer.poll()),ProducerOutcome::Complete);
    let ready=writer.take_ready().unwrap();
    assert_eq!(&ready[0].read().unwrap()[..2],&[31,32],"terminal parent reads coexist with prior snapshots");
    let mut parent_read=ready[0].prepare_host_read().unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let mut parent_reader=unsafe {ImportedHostRead::open(parent_read.export_host(server).unwrap(),client)}.unwrap();
    unsafe {parent_reader.views().unwrap();parent_reader.close().unwrap();}
    assert_eq!(crate::memory::await_poll(||parent_read.poll()),ProducerOutcome::Complete);
    drop(parent_read);drop(ready);drop(writer);drop(first);drop(second);drop(ordinary);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,0,"read fences retain both allocations");
    unsafe {reader.close().unwrap();}
    assert_eq!(crate::memory::await_poll(||read.poll()),ProducerOutcome::Complete);drop(read);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,2,"final reader must free canonical allocation");
}

#[test]
fn completed_subview_cancel_keeps_worker_physical_fence() {
    use crate::memory::{ImportedHostWrite,ProducerOutcome};
    use std::{os::unix::net::UnixStream,task::Poll};
    let (transport,arena)=arena(1);let mut writer=arena.prepare_host_batch(&[spec()]).unwrap();
    writer.declare_participants(2).unwrap();let (server,client)=UnixStream::pair().unwrap();
    let mut worker=unsafe {ImportedHostWrite::open(writer.export_participant_host(1,server).unwrap(),client)}.unwrap();
    let address=unsafe {worker.views().unwrap()[0].address as *mut u8};unsafe {*address=9;}
    let row=unsafe {writer.completed_view(0,TensorSpec::contiguous(Dtype::U8,vec![1]))}.unwrap();
    writer.cancel();assert_eq!(writer.poll(),Poll::Pending);
    assert!(unsafe {writer.completed_view(0,TensorSpec::contiguous(Dtype::U8,vec![1]))}.is_err());
    assert_eq!(row.read().unwrap(),vec![9]);drop(row);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,0);
    unsafe {worker.close().unwrap();}
    assert_eq!(crate::memory::await_poll(||writer.poll()),ProducerOutcome::Cancelled);drop(writer);
    assert_eq!(transport.pool_usage(arena.location()).unwrap().available,1);
}

struct AsyncCapacityTransport {
    local:Arc<LocalTransport>,calls:std::sync::atomic::AtomicUsize,
}
impl Transport for AsyncCapacityTransport {
    fn pool_usage(&self,l:&Location)->Result<crate::memory::PoolUsage> {self.local.pool_usage(l)}
    fn capacity_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.local.capacity_events()}
    fn allocate_buffers(&self,l:&Location,s:&[(usize,usize)])->Result<Vec<crate::memory::Allocation>> {self.local.allocate_buffers(l,s)}
    fn free_replica(&self,a:&crate::memory::Allocation)->Result<()> {self.local.free_replica(a)}
    fn copy_replicas_async(self:Arc<Self>,copies:Vec<(crate::memory::Allocation,crate::memory::Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=crate::memory::Completion>+Send>> {
        Box::pin(async move {
            if self.calls.fetch_add(1,std::sync::atomic::Ordering::SeqCst)==0 {
                crate::memory::Completion::Unavailable(self.local.capacity_events().unwrap().ticket(&copies[0].1.location).unwrap())
            }else{self.local.clone().copy_replicas_async(copies).await}
        })
    }
}
#[test]
fn tensor_copy_capacity_waits_for_original_revision_and_cancels_without_resubmit() {
    use std::{future::Future,task::{Context,Poll,Waker},sync::atomic::Ordering};
    for cancel in [false,true] {
        let (local,source)=arena(4);let sources=vec![tensor(&source,7)];
        let backend=Arc::new(AsyncCapacityTransport {local:local.clone(),calls:std::sync::atomic::AtomicUsize::new(0)});
        let target=TensorArena::new(backend.clone(),source.location().clone(),32).unwrap();
        let cancelled=AtomicBool::new(false);
        let mut copy=Box::pin(target.copy_batch_checked(&sources,||if cancelled.load(Ordering::Acquire) {Err(DataFlowError::Cancelled)}else{Ok(())}));
        let mut cx=Context::from_waker(Waker::noop());
        assert!(matches!(copy.as_mut().poll(&mut cx),Poll::Pending));
        let events=local.capacity_events().unwrap();events.notify();
        assert!(matches!(copy.as_mut().poll(&mut cx),Poll::Pending));
        assert_eq!(backend.calls.load(Ordering::SeqCst),1,"unrelated wake must not resubmit a full-capacity copy");
        if cancel {
            cancelled.store(true,Ordering::Release);events.notify();
            let started=std::time::Instant::now();
            let result=omni_native_runtime::task::block_on(copy);
            assert!(matches!(result,Err(DataFlowError::Cancelled)));
            assert!(started.elapsed()<std::time::Duration::from_secs(1),"cancellation must wake before the 5s capacity deadline");
            assert_eq!(backend.calls.load(Ordering::SeqCst),1);
        }else{
            let temporary=local.allocate_buffers(source.location(),&[(8,1)]).unwrap();local.free_replicas(&temporary).unwrap();
            let result=omni_native_runtime::task::block_on(copy).unwrap();
            assert_eq!(local.read_replica(result[0].allocation()).unwrap(),vec![7;8]);
            assert_eq!(backend.calls.load(Ordering::SeqCst),2);
        }
    }
}

#[test]
fn completed_batch_fields_release_independently_in_both_drop_orders() {
    use crate::memory::ProducerOutcome;
    for reverse in [false,true] {
        let (transport,arena)=arena(2);
        let used=Arc::new(parking_lot::Mutex::new(0));
        let mut writer=arena.prepare_host_batch(&[
            TensorSpec::contiguous(Dtype::U8,vec![8]),
            TensorSpec::contiguous(Dtype::U64,vec![2]),
        ]).unwrap();
        for lease in writer.leases() {lease.charge_tmp(&used,64).unwrap();}
        let views=unsafe {writer.host_views()}.unwrap();
        unsafe {
            *(views[0].address as *mut u8)=31;
            *(views[1].address as *mut u64)=42;
        }
        let mut snapshots=vec![
            unsafe {writer.completed_view(0,TensorSpec::contiguous(Dtype::U8,vec![1]))}.unwrap(),
            unsafe {writer.completed_view(1,TensorSpec::contiguous(Dtype::U64,vec![1]))}.unwrap(),
        ];
        unsafe {writer.finish_host()}.unwrap();
        assert_eq!(crate::memory::await_poll(||writer.poll()),ProducerOutcome::Complete);
        let ready=writer.take_ready().unwrap();
        drop(writer);drop(ready);
        assert_eq!(*used.lock(),64);
        if reverse {snapshots.reverse();}
        drop(snapshots.remove(0));
        assert_eq!(*used.lock(),32,"a live sibling must not pin a retired field");
        assert_eq!(transport.pool_usage(arena.location()).unwrap().available,1);
        assert_eq!(snapshots[0].read().unwrap(),if reverse {vec![31]}else{42u64.to_ne_bytes().to_vec()});
        drop(snapshots);
        assert_eq!(*used.lock(),0);
        assert_eq!(transport.pool_usage(arena.location()).unwrap().available,2);
    }
}

#[test]
fn write_tensor_batch_charges_used_bytes_and_failed_cache_query_preserves_lru() {
    let transport=Arc::new(LocalTransport::default());
    let location=Location {endpoint:"local".into(),epoch:1,pool:"tmp".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    transport.register_location(location.clone(),4,64).unwrap();
    let arena=TensorArena::new(transport,location,64).unwrap();
    let store=TmpParams::new(1,TmpLimits {capacity_bytes:128,max_owners:4,max_outputs_per_owner:8,max_output_bytes:64,max_cache_entries:2}).unwrap();
    let request=scope(&store,1);
    let tensors=omni_native_runtime::task::block_on(store.write_tensor_batch(&request,&arena,&[spec()],&[vec![1;8]])).unwrap();
    assert_eq!(store.used_bytes(),64,"write_tensor_batch must charge TmpParams::used immediately");
    store.publish_tensors(&request,1,vec![NamedTensor {name:"a".into(),tensor:tensors[0].clone()}]).unwrap();
    store.publish_tensor_cache(&request,vec![CachePublication {name:"a".into(),key:"k1".into(),aux:None}]).unwrap();
    let tensors_b=omni_native_runtime::task::block_on(store.write_tensor_batch(&request,&arena,&[spec()],&[vec![2;8]])).unwrap();
    store.publish_tensors(&request,2,vec![NamedTensor {name:"b".into(),tensor:tensors_b[0].clone()}]).unwrap();
    store.publish_tensor_cache(&request,vec![CachePublication {name:"b".into(),key:"k2".into(),aux:None}]).unwrap();
    drop(tensors);drop(tensors_b);
    request.cancel();store.release_request(request.owner(),request.request()).unwrap();
    assert_eq!(store.cached_entries(),2);
    let probe=scope(&store,2);
    let wrong=TensorSpec::contiguous(Dtype::I64,vec![1]);
    assert!(store.query_tensor_cache(&probe,vec![(CacheQuery {name:"hit".into(),key:"k1".into(),preferred_pools:vec![]},wrong)]).is_err());
    let third_req=scope(&store,3);
    let tensors_c=omni_native_runtime::task::block_on(store.write_tensor_batch(&third_req,&arena,&[spec()],&[vec![3;8]])).unwrap();
    store.publish_tensors(&third_req,1,vec![NamedTensor {name:"c".into(),tensor:tensors_c[0].clone()}]).unwrap();
    store.publish_tensor_cache(&third_req,vec![CachePublication {name:"c".into(),key:"k3".into(),aux:None}]).unwrap();
    drop(tensors_c);
    third_req.cancel();store.release_request(third_req.owner(),third_req.request()).unwrap();
    // Because the failed query did not touch k1's LRU stamp, k1 was evicted first and k2 remains cached.
    let verify=scope(&store,4);
    let hits=store.query_tensor_cache(&verify,vec![
        (CacheQuery {name:"q1".into(),key:"k1".into(),preferred_pools:vec![]},spec()),
        (CacheQuery {name:"q2".into(),key:"k2".into(),preferred_pools:vec![]},spec()),
    ]).unwrap();
    assert!(!hits[0].hit,"k1 should have been evicted as oldest entry");
    assert!(hits[1].hit,"k2 should survive eviction");
}

#[test]
fn tiered_tmp_cache_preserves_cold_file_replica_across_hot_eviction_and_prefers_warmer_tier() {
    let (transport, hot) = arena(2);
    let temporary = tempfile::tempdir().unwrap();
    let mut file_loc = location("tmp-ssd");
    file_loc.storage = StorageMedium::File { volume: "tmp-ssd".into() };
    transport
        .register_temporary_file_location(file_loc.clone(), temporary.path(), 4, 32, FileDurability::Buffered)
        .unwrap();
    let cold = TensorArena::new(transport.clone(), file_loc, 32).unwrap();
    let store = TmpParams::new(
        1,
        TmpLimits {
            capacity_bytes: 512,
            max_owners: 8,
            max_outputs_per_owner: 16,
            max_output_bytes: 256,
            max_cache_entries: 16,
        },
    )
    .unwrap();
    let producer = scope(&store, 1);
    let tensor_hot = omni_native_runtime::task::block_on(
        store.write_tensor_batch(&producer, &hot, &[spec()], &[vec![7u8; 8]]),
    )
    .unwrap()
    .remove(0);
    put(&store, &producer, 1, "emb", tensor_hot.clone());
    store
        .publish_tensor_cache(
            &producer,
            vec![CachePublication {
                name: "emb".into(),
                key: "img:1".into(),
                aux: Some(serde_json::json!({"tokens": 4})),
            }],
        )
        .unwrap();
    let tensor_cold = omni_native_runtime::task::block_on(cold.copy_batch(&[tensor_hot]))
        .unwrap()
        .remove(0);
    assert!(store.publish_demoted_tensor_cache(
        "img:1".into(),
        tensor_cold,
        Some(serde_json::json!({"tokens": 4})),
    ));
    assert_eq!(store.cached_entries(), 2);
    assert!(store.cache_has_pool("img:1", "tmp"));
    assert!(store.cache_has_pool("img:1", "tmp-ssd"));

    producer.cancel();
    store.release_request(producer.owner(), 1).unwrap();

    let reader1 = scope(&store, 2);
    let hit_warm = store
        .query_tensor_cache(
            &reader1,
            vec![(
                CacheQuery { name: "q".into(), key: "img:1".into(), preferred_pools: vec![] },
                spec(),
            )],
        )
        .unwrap();
    assert!(hit_warm[0].hit);
    assert_eq!(hit_warm[0].pool.as_deref(), Some("tmp"));
    reader1.cancel();
    store.release_request(reader1.owner(), 2).unwrap();

    let reader2 = scope(&store, 3);
    let hit_pref = store
        .query_tensor_cache(
            &reader2,
            vec![(
                CacheQuery {
                    name: "q".into(),
                    key: "img:1".into(),
                    preferred_pools: vec!["tmp-ssd".into()],
                },
                spec(),
            )],
        )
        .unwrap();
    assert!(hit_pref[0].hit);
    assert_eq!(hit_pref[0].pool.as_deref(), Some("tmp-ssd"));
    reader2.cancel();
    store.release_request(reader2.owner(), 3).unwrap();

    assert_eq!(store.reclaim_location_idle(hot.location(), 2), 1);
    assert!(!store.cache_has_pool("img:1", "tmp"));
    assert!(store.cache_has_pool("img:1", "tmp-ssd"));
    let reader3 = scope(&store, 4);
    let hit_fallback = store
        .query_tensor_cache(
            &reader3,
            vec![(
                CacheQuery {
                    name: "q".into(),
                    key: "img:1".into(),
                    preferred_pools: vec!["tmp".into()],
                },
                spec(),
            )],
        )
        .unwrap();
    assert!(hit_fallback[0].hit);
    assert_eq!(hit_fallback[0].pool.as_deref(), Some("tmp-ssd"));
    assert_eq!(hit_fallback[0].aux, Some(serde_json::json!({"tokens": 4})));
    assert_eq!(
        store
            .acquire_tensor(&reader3, "q")
            .unwrap()
            .tensor()
            .unwrap()
            .read()
            .unwrap(),
        vec![7u8; 8]
    );
    reader3.cancel();
    store.release_request(reader3.owner(), 4).unwrap();
}
