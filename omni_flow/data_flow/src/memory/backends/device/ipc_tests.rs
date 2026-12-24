use super::*;
use crate::memory::backends::device::abi::faults::{self,Counts};
fn open(registry:&Arc<Mappings>)->Result<(ImportedDeviceWrite,UnixStream)> {
    let (local,peer)=UnixStream::pair().unwrap();
    let descriptor=DeviceIpcDescriptor {kind:crate::memory::DeviceKind::Cuda,fence_protocol:0,read_only:false,shared_event:false,uuid:[0;16],event:vec![0;64],views:vec![IpcView {handle:vec![1;64],offset:0,bytes:8}]};
    let context=Context::new(Arc::new(faults::api()),0).unwrap();
    unsafe {ImportedDeviceWrite::open_with(descriptor,context,local,registry.clone()).map(|grant|(grant,peer))}
}
#[test]
fn failed_event_import_rolls_back_only_its_shared_mapping_reference() {
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());let (live,_)=open(&registry).unwrap();
    faults::reset(Counts {fail_event_import:true,..Counts::default()});assert!(open(&registry).is_err());
    assert_eq!((faults::counts().memory_imports,faults::counts().memory_closes),(0,0));
    drop(live);assert_eq!(faults::counts().memory_closes,1);
}
#[test]
fn unknown_event_never_unmaps_other_grants_or_sends_a_false_completion() {
    use std::io::Read;
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());
    let (mut a,mut peer_a)=open(&registry).unwrap();let (mut b,mut peer_b)=open(&registry).unwrap();
    unsafe {a.views().unwrap();a.record_completion(2usize as Handle).unwrap();b.views().unwrap();b.record_completion(2usize as Handle).unwrap();}
    faults::reset(Counts {fail_event_query:true,..Counts::default()});assert!(matches!(a.poll(),Poll::Ready(Err(_))));
    faults::reset(Counts::default());drop(a);
    assert!(matches!(b.poll(),Poll::Ready(Ok(()))));assert!(matches!(b.poll(),Poll::Ready(Ok(()))));drop(b);
    let mut failed=Vec::new();peer_a.read_to_end(&mut failed).unwrap();assert_eq!(failed,b"R");
    let mut healthy=Vec::new();peer_b.read_to_end(&mut healthy).unwrap();assert_eq!(healthy,b"RD");
    assert_eq!(faults::counts().memory_closes,0,"unknown access still owns its mapping");
}
#[test]
fn final_close_failure_suppresses_completion_and_is_not_retried_on_drop() {
    use std::io::Read;
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());let (mut a,mut peer)=open(&registry).unwrap();
    unsafe {a.views().unwrap();a.record_completion(2usize as Handle).unwrap();}
    faults::reset(Counts {fail_memory_close:true,..Counts::default()});assert!(matches!(a.poll(),Poll::Ready(Err(_))));
    assert!(matches!(a.poll(),Poll::Ready(Err(_))));drop(a);
    let mut received=Vec::new();peer.read_to_end(&mut received).unwrap();assert_eq!(received,b"R");
    assert_eq!(faults::counts().memory_closes,1);assert!(open(&registry).is_err());
}

fn open_shared(context:&Arc<Context>,registry:&Arc<Mappings>)->(ImportedDeviceWrite,UnixStream) {
    let (local,peer)=UnixStream::pair().unwrap();
    let descriptor=DeviceIpcDescriptor {kind:crate::memory::DeviceKind::Cuda,fence_protocol:0,read_only:false,shared_event:true,uuid:[0;16],event:vec![0;64],
        views:vec![IpcView {handle:vec![1;64],offset:0,bytes:8}]};
    (unsafe {ImportedDeviceWrite::open_with(descriptor,context.clone(),local,registry.clone())}.unwrap(),peer)
}
#[test]
fn shared_event_import_and_close_wait_for_last_component() {
    use std::io::Read;
    faults::reset(Counts::default());let context=Context::new(Arc::new(faults::api()),0).unwrap();let registry=Arc::new(Mappings::default());
    let (mut a,mut peer_a)=open_shared(&context,&registry);let (mut b,mut peer_b)=open_shared(&context,&registry);
    assert_eq!(faults::counts().event_imports,1);
    unsafe {a.views().unwrap();b.views().unwrap();a.record_completion(2usize as Handle).unwrap();b.record_completion(2usize as Handle).unwrap();}
    faults::reset(Counts {event_pending:true,..Counts::default()});assert!(a.poll().is_pending());assert!(b.poll().is_pending());
    faults::reset(Counts::default());assert!(matches!(a.poll(),Poll::Ready(Ok(()))));drop(a);
    assert_eq!(faults::counts().event_frees,0);assert_eq!(faults::counts().memory_closes,0);
    assert!(matches!(b.poll(),Poll::Ready(Ok(()))));drop(b);
    assert_eq!(faults::counts().event_frees,1);assert_eq!(faults::counts().memory_closes,1);
    for peer in [&mut peer_a,&mut peer_b] {let mut bytes=Vec::new();peer.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"RD");}
}
#[test]
fn shared_event_rejects_other_stream_without_recording_or_fabricating_completion() {
    use std::io::Read;
    faults::reset(Counts::default());let context=Context::new(Arc::new(faults::api()),0).unwrap();let registry=Arc::new(Mappings::default());
    let (mut a,mut peer_a)=open_shared(&context,&registry);let (mut b,mut peer_b)=open_shared(&context,&registry);
    unsafe {a.views().unwrap();b.views().unwrap();a.record_completion(2usize as Handle).unwrap();assert!(b.record_completion(4usize as Handle).is_err());}
    assert_eq!(faults::counts().event_records,1);assert!(matches!(b.poll(),Poll::Ready(Err(_))));drop(b);
    assert!(matches!(a.poll(),Poll::Ready(Ok(()))));drop(a);
    assert_eq!(faults::counts().event_frees,0,"unknown member retains event");
    let mut bytes=Vec::new();peer_b.read_to_end(&mut bytes).unwrap();assert!(bytes.is_empty());
    bytes.clear();peer_a.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"RD");
}
#[test]
fn shared_event_abandoned_unrecorded_member_preserves_healthy_member_and_retains_event() {
    faults::reset(Counts::default());let context=Context::new(Arc::new(faults::api()),0).unwrap();let registry=Arc::new(Mappings::default());
    let (mut a,_peer_a)=open_shared(&context,&registry);let (mut b,_peer_b)=open_shared(&context,&registry);
    unsafe {a.views().unwrap();b.views().unwrap();a.record_completion(2usize as Handle).unwrap();}
    drop(b);assert!(matches!(a.poll(),Poll::Ready(Ok(()))));drop(a);
    assert_eq!(faults::counts().event_frees,0);assert_eq!(faults::counts().memory_closes,0);
}

#[test]
fn shared_event_final_destroy_failure_is_sticky_and_suppresses_last_members_completion() {
    use std::io::Read;
    faults::reset(Counts::default());let context=Context::new(Arc::new(faults::api()),0).unwrap();let registry=Arc::new(Mappings::default());
    let (mut a,mut peer_a)=open_shared(&context,&registry);let (mut b,mut peer_b)=open_shared(&context,&registry);
    unsafe {a.views().unwrap();b.views().unwrap();a.record_completion(2usize as Handle).unwrap();b.record_completion(2usize as Handle).unwrap();}
    assert!(matches!(a.poll(),Poll::Ready(Ok(()))));drop(a);
    faults::reset(Counts {fail_event_free:true,..Counts::default()});
    assert!(matches!(b.poll(),Poll::Ready(Err(_))));assert!(matches!(b.poll(),Poll::Ready(Err(_))));drop(b);
    assert_eq!(faults::counts().event_frees,1,"no unsafe destroy retry");
    let mut bytes=Vec::new();peer_a.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"RD");
    bytes.clear();peer_b.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"R");
}

#[test]
fn retained_mapping_keeps_tensor_address_across_grant_handoff() {
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());
    let (mut producer,_peer)=open(&registry).unwrap();
    let address=unsafe {producer.views().unwrap()[0].address};
    let retained=producer.retain_mappings().unwrap();
    unsafe {producer.record_completion(2usize as Handle).unwrap();}
    assert!(matches!(producer.poll(),Poll::Ready(Ok(()))));
    assert!(producer.retain_mappings().is_err());drop(producer);
    assert_eq!(faults::counts().memory_closes,0);
    let (mut reader,_peer)=open(&registry).unwrap();
    assert_eq!(unsafe {reader.views().unwrap()[0].address},address);
    assert_eq!(faults::counts().memory_imports,1);
    drop(retained);assert_eq!(faults::counts().memory_closes,0);
    unsafe {reader.record_completion(2usize as Handle).unwrap();}
    assert!(matches!(reader.poll(),Poll::Ready(Ok(()))));drop(reader);
    assert_eq!(faults::counts().memory_closes,1);
}

#[test]
fn event_only_completion_requires_real_event_without_importing_memory() {
    use std::io::Read;
    faults::reset(Counts::default());
    let (local,mut peer)=UnixStream::pair().unwrap();
    let descriptor=DeviceIpcDescriptor {kind:crate::memory::DeviceKind::Cuda,fence_protocol:1,read_only:false,shared_event:false,
        uuid:[0;16],event:vec![0;64],views:vec![]};
    let context=Context::new(Arc::new(faults::api()),0).unwrap();
    let mut grant=unsafe {ImportedDeviceWrite::open_with(descriptor,context,local,Arc::new(Mappings::default()))}.unwrap();
    assert_eq!(faults::counts().memory_imports,0);
    assert!(unsafe {grant.views()}.unwrap().is_empty());
    assert!(grant.poll().is_pending());
    unsafe {grant.record_completion(2usize as Handle).unwrap();}
    faults::reset(Counts {event_pending:true,..Counts::default()});
    assert!(grant.poll().is_pending());
    faults::reset(Counts::default());
    assert!(matches!(grant.poll(),Poll::Ready(Ok(()))));drop(grant);
    let mut bytes=Vec::new();peer.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"RD");
    assert_eq!(faults::counts().memory_closes,0);
}

#[test]
fn event_only_unknown_completion_never_acknowledges_success() {
    use std::io::Read;
    faults::reset(Counts::default());
    let (local,mut peer)=UnixStream::pair().unwrap();
    let descriptor=DeviceIpcDescriptor {kind:crate::memory::DeviceKind::Cuda,fence_protocol:1,read_only:false,shared_event:false,
        uuid:[0;16],event:vec![0;64],views:vec![]};
    let context=Context::new(Arc::new(faults::api()),0).unwrap();
    let mut grant=unsafe {ImportedDeviceWrite::open_with(descriptor,context,local,Arc::new(Mappings::default()))}.unwrap();
    unsafe {grant.views().unwrap();grant.record_completion(2usize as Handle).unwrap();}
    faults::reset(Counts {fail_event_query:true,..Counts::default()});
    assert!(matches!(grant.poll(),Poll::Ready(Err(_))));drop(grant);
    let mut bytes=Vec::new();peer.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"R");
    assert_eq!(faults::counts().event_frees,0);
}

#[test]
fn retained_checkpoints_reuse_one_local_event_without_mm_channel_traffic() {
    use std::io::Read;
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());
    let (mut grant,mut peer)=open(&registry).unwrap();peer.set_nonblocking(true).unwrap();
    grant.prepare_checkpoints().unwrap();
    unsafe {grant.views().unwrap();}
    for _ in 0..100 {
        unsafe {grant.record_checkpoint(2usize as Handle).unwrap();}
        faults::reset(Counts {event_pending:true,..faults::counts()});
        assert!(grant.poll_checkpoint().is_pending());
        assert!(unsafe {grant.record_checkpoint(2usize as Handle)}.is_err());
        assert!(unsafe {grant.record_completion(2usize as Handle)}.is_err());
        faults::reset(Counts {event_pending:false,..faults::counts()});
        assert!(matches!(grant.poll_checkpoint(),Poll::Ready(Ok(()))));
        let mut bytes=[0;2];assert_eq!(peer.read(&mut bytes).unwrap_err().kind(),std::io::ErrorKind::WouldBlock);
    }
    assert_eq!(faults::counts().memory_imports,1);assert_eq!(faults::counts().memory_closes,0);
    unsafe {grant.views().unwrap();grant.record_completion(2usize as Handle).unwrap();}
    assert!(matches!(grant.poll(),Poll::Ready(Ok(()))));drop(grant);
    // The no-traffic checks above are nonblocking. Final RD/EOF can arrive
    // after deferred descriptor cleanup; await that real boundary explicitly.
    peer.set_nonblocking(false).unwrap();
    peer.set_read_timeout(Some(std::time::Duration::from_secs(2))).unwrap();
    let mut bytes=Vec::new();peer.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"RD");
}

#[test]
fn failed_local_checkpoint_cannot_be_hidden_by_a_later_terminal_fence() {
    use std::io::Read;
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());let (mut grant,mut peer)=open(&registry).unwrap();
    grant.prepare_checkpoints().unwrap();
    unsafe {grant.views().unwrap();grant.record_checkpoint(2usize as Handle).unwrap();}
    faults::reset(Counts {fail_event_query:true,..Counts::default()});
    assert!(matches!(grant.poll_checkpoint(),Poll::Ready(Err(_))));
    faults::reset(Counts::default());assert!(unsafe {grant.record_completion(2usize as Handle)}.is_err());
    drop(grant);let mut bytes=Vec::new();peer.read_to_end(&mut bytes).unwrap();assert!(bytes.is_empty());
    assert_eq!(faults::counts().memory_closes,0);
}

#[test]
fn prepared_but_unused_checkpoint_allows_real_terminal_completion() {
    use std::io::Read;
    faults::reset(Counts::default());
    let registry=Arc::new(Mappings::default());
    let (mut grant,mut peer)=open(&registry).unwrap();
    grant.prepare_checkpoints().unwrap();
    // Preparation can be cancelled before the first numerical step. The
    // never-recorded local event is not an outstanding DMA operation.
    unsafe {grant.views().unwrap();grant.record_completion(2usize as Handle).unwrap();}
    assert!(matches!(grant.poll(),Poll::Ready(Ok(()))));
    drop(grant);
    let mut bytes=Vec::new();peer.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"RD");
    assert_eq!(faults::counts().memory_closes,1);
}

#[test]
fn pooled_imported_event_reuses_handle_across_clean_grants() {
    faults::reset(Counts::default());
    let context=Context::new_with_kind_pooled(crate::memory::DeviceKind::Cuda,Arc::new(faults::api()),0,true).unwrap();
    let registry=Arc::new(Mappings::default());
    let make_descriptor=||DeviceIpcDescriptor {
        kind:crate::memory::DeviceKind::Cuda,
        fence_protocol:1,
        read_only:false,
        shared_event:false,
        uuid:[0;16],
        event:vec![7u8;64],
        views:Vec::new(),
    };
    let (left_one,_right_one)=UnixStream::pair().unwrap();
    let mut first=unsafe {ImportedDeviceWrite::open_with(make_descriptor(),context.clone(),left_one,registry.clone())}.unwrap();
    unsafe {first.views().unwrap();first.record_completion(2usize as Handle).unwrap();}
    assert!(matches!(first.poll(),Poll::Ready(Ok(()))));
    drop(first);
    let imports_after_first=faults::counts().event_imports;
    let frees_after_first=faults::counts().event_frees;
    let (left_two,_right_two)=UnixStream::pair().unwrap();
    let mut second=unsafe {ImportedDeviceWrite::open_with(make_descriptor(),context.clone(),left_two,registry)}.unwrap();
    unsafe {second.views().unwrap();second.record_completion(4usize as Handle).unwrap();}
    assert!(matches!(second.poll(),Poll::Ready(Ok(()))));
    drop(second);
    assert_eq!(faults::counts().event_imports,imports_after_first);
    assert_eq!(faults::counts().event_frees,frees_after_first);
}
