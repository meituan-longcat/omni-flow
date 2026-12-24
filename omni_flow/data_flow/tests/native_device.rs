//! Explicit hardware gate: missing CUDA/device is a failure, never a skip.
#![cfg(feature = "native-device-tests")]
use omni_flow_data_flow_v2::{Transport, DataFlowError,
    global_param::{local_transport::LocalTransport, replicas::*, transfers::*, FileDurability}, types::TransferKind};
use std::{sync::Arc, time::{Duration, Instant}};
#[path = "support/cuda_producer.rs"]
mod producer_support;
fn location(name: &str, storage: StorageMedium) -> Location {
    Location { endpoint: "local".into(), epoch: 1, pool: name.into(), storage }
}
fn host(name: &str) -> Location { location(name, StorageMedium::Host { numa: None, pinned: false }) }
fn gpu(name: &str) -> Location {
    let ordinal = std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("explicit CUDA device ordinal").parse().unwrap();
    location(name, StorageMedium::Device { device: ordinal })
}
fn complete(value: Completion) { assert!(matches!(value, Completion::Complete), "{value:?}"); }

/// Explicit two-device gate: ordinary one-device CI must not silently substitute
/// two arenas on the same GPU for cross-device context/copy coverage.
#[test]
#[ignore="requires two explicitly selected idle CUDA devices"]
fn real_two_device_copy_topologies_and_concurrent_sentinels() {
    use omni_flow_data_flow_v2::memory::ProducerOutcome;
    let first:u32=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("first CUDA device").parse().unwrap();
    let second:u32=std::env::var("OMNI_FLOW_V2_CUDA_SECOND_DEVICE").expect("second CUDA device").parse().unwrap();
    assert_ne!(first,second,"two distinct devices required");
    let transport=Arc::new(LocalTransport::default());
    let devices=[first,second];let bytes=65539;
    let sources:Vec<_>=devices.iter().enumerate().map(|(i,&device)|location(&format!("source-{i}"),StorageMedium::Device {device})).collect();
    let targets:Vec<_>=devices.iter().enumerate().map(|(i,&device)|location(&format!("target-{i}"),StorageMedium::Device {device})).collect();
    for loc in sources.iter().chain(&targets) {transport.register_device_location(loc.clone(),2,bytes).unwrap();}
    let source:Vec<_>=sources.iter().map(|loc|transport.allocate_replicas(loc,bytes,2).unwrap()).collect();
    let target:Vec<_>=targets.iter().map(|loc|transport.allocate_replicas(loc,bytes,2).unwrap()).collect();
    // Produce on actual streams and poll actual recorded events before exposing
    // immutable sources to the transport; never use a host-written completion.
    for rank in 0..2 {
        let stream=producer_support::Stream::new(devices[rank]);
        let mut producer=transport.prepare_device_write(&source[rank]).unwrap();
        unsafe {
            for (i,view) in producer.views().unwrap().iter().enumerate() {
                stream.fill(view.address,41+(rank*2+i) as u8,view.bytes);
            }
            producer.record_completion(stream.stream).unwrap();
        }
        assert_eq!(producer_support::ready(||producer.poll()),ProducerOutcome::Complete);
    }
    for topology in ["single","mirror","shards"] {for batched in [false,true] {
        let ranks=if topology=="single" {1} else {2};
        let mut copies=Vec::new();
        for dst in 0..ranks {for i in 0..2 {
            let src=if topology=="shards" {dst} else {0};
            copies.push((source[src][i].clone(),target[dst][i].clone()));
        }}
        if batched {complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async((&copies).to_vec())));}
        else {for copy in &copies {complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async((std::slice::from_ref(copy)).to_vec())));}}
        for dst in 0..ranks {for i in 0..2 {
            let src=if topology=="shards" {dst} else {0};
            assert_eq!(transport.read_replica(&target[dst][i]).unwrap(),vec![41+(src*2+i) as u8;bytes]);
            complete(transport.write_replica(&target[dst][i],&vec![99;bytes]));
        }}
        for src in 0..2 {for i in 0..2 {
            assert_eq!(transport.read_replica(&source[src][i]).unwrap(),vec![41+(src*2+i) as u8;bytes],"COW source mutated");
        }}
    }}
    std::thread::scope(|threads| {for rank in 0..2 {
        let transport=&transport;let src=&source[rank][0];let dst=&target[1-rank][0];
        threads.spawn(move || {for iteration in 0..32 {
            let value=111+(rank*32+iteration) as u8;
            complete(transport.write_replica(src,&vec![value;bytes]));
            complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async((&[(src.clone(),dst.clone())]).to_vec())));
            assert_eq!(transport.read_replica(dst).unwrap(),vec![value;bytes]);
        }});
    }});
    for pages in source.iter().chain(&target) {transport.free_replicas(pages).unwrap();}
    for loc in sources.iter().chain(&targets) {
        let all=transport.allocate_replicas(loc,bytes,2).unwrap();transport.free_replicas(&all).unwrap();
    }
}

#[test]
fn real_variable_device_runs_batch_copy_and_cross_process_ipc_cover_exact_ranges() {
    use std::{io::Write,os::unix::net::UnixListener,process::Command};
    use omni_flow_data_flow_v2::memory::ProducerOutcome;
    let transport=Arc::new(LocalTransport::default());let d=gpu("variable-device");let h=host("variable-host");
    transport.register_device_location(d.clone(),2048,4096).unwrap();transport.register_location(h.clone(),2048,4096).unwrap();
    let sizes=[17,65539,1024*1024+137];let specs:Vec<_>=sizes.iter().map(|n|(*n,256)).collect();
    let device=transport.allocate_buffers(&d,&specs).unwrap();let host=transport.allocate_buffers(&h,&specs).unwrap();
    let data:Vec<_>=sizes.iter().enumerate().map(|(i,n)|vec![i as u8+51;*n]).collect();
    complete(omni_native_runtime::task::block_on(transport.clone().write_replicas_async((&device.iter().cloned().zip(data.clone()).collect::<Vec<_>>()).to_vec())));
    complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async((&device.iter().cloned().zip(host.iter().cloned()).collect::<Vec<_>>()).to_vec())));
    for (a,b) in host.iter().zip(&data) {assert_eq!(&transport.read_replica(a).unwrap(),b);}
    let directory=tempfile::tempdir().unwrap();let path=directory.path().join("variable-ipc.sock");let listener=UnixListener::bind(&path).unwrap();
    let mut child=Command::new(std::env::current_exe().unwrap()).args(["--exact","variable_device_ipc_child","--ignored","--nocapture"])
        .env("OMNI_VARIABLE_IPC_SOCKET",&path).spawn().unwrap();
    let (mut channel,_)=listener.accept().unwrap();let mut writer=transport.prepare_device_write(&device).unwrap();
    let descriptor=writer.export_ipc(channel.try_clone().unwrap()).unwrap();
    serde_json::to_writer(&mut channel,&descriptor).unwrap();channel.write_all(b"\n").unwrap();
    assert_eq!(producer_support::ready(||writer.poll()),ProducerOutcome::Complete);assert!(child.wait().unwrap().success());
    for (i,a) in device.iter().enumerate() {assert_eq!(transport.read_replica(a).unwrap(),vec![i as u8+91;a.bytes]);}
    complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async((&device.iter().cloned().zip(host.iter().cloned()).collect::<Vec<_>>()).to_vec())));
    for (i,a) in host.iter().enumerate() {assert_eq!(transport.read_replica(a).unwrap(),vec![i as u8+91;a.bytes]);}
    transport.free_replicas(&device).unwrap();transport.free_replicas(&host).unwrap();
    let entire=transport.allocate_buffers(&d,&[(2048*4096,256)]).unwrap();assert_eq!(entire[0].reserved_slots(),2048);
    assert!(transport.read_replica(&device[0]).is_err());transport.free_replicas(&entire).unwrap();
}

#[test]
#[ignore="launched by variable Device IPC acceptance test"]
fn variable_device_ipc_child() {
    use std::{io::{BufRead,BufReader},os::unix::net::UnixStream};
    let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").unwrap().parse().unwrap();
    let channel=UnixStream::connect(std::env::var("OMNI_VARIABLE_IPC_SOCKET").unwrap()).unwrap();
    let mut line=String::new();BufReader::new(channel.try_clone().unwrap()).read_line(&mut line).unwrap();
    let descriptor=serde_json::from_str(&line).unwrap();
    let mut imported=unsafe {omni_flow_data_flow_v2::memory::ImportedDeviceWrite::open(descriptor,ordinal,channel).unwrap()};
    let stream=producer_support::Stream::new(ordinal);
    unsafe {for (i,v) in imported.views().unwrap().iter().enumerate() {assert_eq!(v.address%256,0);stream.fill(v.address,i as u8+91,v.bytes);}
        imported.record_completion(stream.stream).unwrap();}
    producer_support::ready(||imported.poll()).unwrap();
}

#[test]
fn real_device_host_ssd_and_same_device_batch_routes_preserve_all_bytes() {
    let transport = Arc::new(LocalTransport::default()); let directory = tempfile::tempdir().unwrap();
    let h = host("host"); let d = gpu("gpu"); let d2 = gpu("gpu-other-arena");
    let f = location("ssd", StorageMedium::File { volume: "test".into() });
    let bytes = 1024 * 1024 + 137; // force bounded staging with a nonaligned tail
    transport.register_location(h.clone(), 4, bytes).unwrap();
    transport.register_device_location(d.clone(), 4, bytes).unwrap();
    transport.register_device_location(d2.clone(), 4, bytes).unwrap();
    transport.register_temporary_file_location(f.clone(), directory.path(), 4, bytes, FileDurability::SyncData).unwrap();
    let hp = transport.allocate_replicas(&h, bytes, 4).unwrap();
    let dp = transport.allocate_replicas(&d, bytes, 4).unwrap();
    let dp2 = transport.allocate_replicas(&d2, bytes, 4).unwrap();
    let fp = transport.allocate_replicas(&f, bytes, 4).unwrap();
    let data: Vec<Vec<u8>> = (0..4).map(|p| (0..bytes).map(|i| ((i + 37*p) % 251) as u8).collect()).collect();
    for (page, bytes) in hp.iter().zip(&data) { complete(transport.write_replica(page, bytes)); }
    for (source, target) in [(&hp, &dp), (&dp, &dp2), (&dp2, &fp), (&fp, &dp), (&dp, &hp)] {
        complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async((&source.iter().cloned().zip(target.iter().cloned()).collect::<Vec<_>>()).to_vec())));
        for (page, expected) in target.iter().zip(&data) { assert_eq!(&transport.read_replica(page).unwrap(), expected); }
    }
    // Intra-batch write aliases reject before DMA and retain original content.
    assert!(matches!(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async((&[(hp[0].clone(), dp[0].clone()), (hp[1].clone(), dp[0].clone())]).to_vec())), Completion::FailedSafe(_)));
    assert_eq!(transport.read_replica(&dp[0]).unwrap(), data[0]);
    for pages in [&hp, &dp, &dp2, &fp] { transport.free_replicas(pages).unwrap(); }
    // Slot reuse is generation checked on Device exactly as on Host/File.
    let next = transport.allocate_replicas(&d, bytes, 4).unwrap();
    assert!(transport.read_replica(&dp[0]).is_err()); transport.free_replicas(&next).unwrap();
}

#[test]
fn real_device_shared_scheduler_capacity_wait_offload_and_preload() {
    let transport = Arc::new(LocalTransport::default()); let directory = tempfile::tempdir().unwrap();
    let h = host("host"); let d = gpu("gpu"); let f = location("ssd", StorageMedium::File { volume: "test".into() });
    transport.register_location(h.clone(), 8, 4096).unwrap();
    transport.register_device_location(d.clone(), 4, 4096).unwrap();
    transport.register_temporary_file_location(f.clone(), directory.path(), 8, 4096, FileDurability::SyncData).unwrap();
    let key = |location: &Location| ReplicaKey { location: location.clone(), layout: "full".into() };
    let page = |id| PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "main".into(), page_id: id };
    let store = Arc::new(ReplicaStore::new(transport.clone()));for id in 1..=4 { drop(omni_native_runtime::task::block_on(store.initialize(&page(id), &key(&h), &vec![id as u8; 4096])).unwrap()); }
    let scheduler = PhysicalTransfers::new(1, store.clone(), TransferLimits { workers: 2, capacity: 16, reserved_demand: 1,
        max_records: 32, max_active_bytes: 1024 * 1024, aging_ms: 1000 }).unwrap();
    let blocked = transport.allocate_replicas(&d, 4096, 4).unwrap();
    let plans = |source: &Location, target: &Location, kind, retire_source| (1..=4).map(|id| TransferPlan {
        page: page(id), source: key(source), target: key(target), kind, retire_source, queue_timeout: None}).collect();
    let pending = scheduler.submit_batch(plans(&h, &d, TransferKind::Demand, false)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !scheduler.status_batch(&pending).unwrap().iter().all(|s| matches!(s, TransferStatus::WaitingCapacity)) {
        assert!(Instant::now() < deadline, "Device request did not enter capacity wait"); std::thread::sleep(Duration::from_millis(1));
    }
    transport.free_replicas(&blocked).unwrap();
    for token in pending { done(&scheduler, token); }
    let offload = scheduler.submit_batch(plans(&d, &f, TransferKind::Offload, true)).unwrap();
    for token in offload { done(&scheduler, token); }
    let preload = scheduler.submit_batch(plans(&f, &d, TransferKind::Preload, false)).unwrap();
    for token in preload { done(&scheduler, token); }
    for id in 1..=4 {
        let lease = store.acquire(&page(id), &key(&d)).unwrap(); assert_eq!(lease.read().unwrap(), vec![id as u8; 4096]);
        assert!(matches!(omni_native_runtime::task::block_on(store.evict(&page(id), &key(&d))), Err(DataFlowError::Busy(_)))); drop(lease);
        for loc in [&d, &h, &f] { omni_native_runtime::task::block_on(store.evict(&page(id), &key(loc))).unwrap(); }
    }
}
fn done(scheduler: &PhysicalTransfers, token: TransferToken) {
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        match scheduler.status(token).unwrap() {
            TransferStatus::Complete { .. } => return,
            TransferStatus::Queued | TransferStatus::Running | TransferStatus::WaitingCapacity => (),
            status => panic!("unexpected native Device status: {status:?}")}
        assert!(Instant::now() < until); std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn real_device_concurrent_threads_use_scoped_context_and_independent_slots() {
    let transport = Arc::new(LocalTransport::default()); let loc = gpu("concurrent");
    transport.register_device_location(loc.clone(), 8, 65537).unwrap();
    let pages = transport.allocate_replicas(&loc, 65537, 8).unwrap();
    std::thread::scope(|scope| {
        for (index, page) in pages.iter().enumerate() {
            let transport = &transport;
            scope.spawn(move || { let bytes = vec![index as u8; page.bytes];
                for _ in 0..16 {
                    // This intentionally bypasses the scheduler: eight native
                    // callers contend for four fixed execution lanes. Capacity
                    // is an explicit safe retry result, not a copy failure.
                    let outcome=producer_support::ready(||match transport.write_replica(page,&bytes) {
                        Completion::Unavailable(_)=>std::task::Poll::Pending,
                        value=>std::task::Poll::Ready(value)});
                    complete(outcome);
                    let read=producer_support::ready(||match transport.read_replica(page) {
                        Err(DataFlowError::DeviceCapacity(_))=>std::task::Poll::Pending,
                        value=>std::task::Poll::Ready(value)}).unwrap();
                    assert_eq!(read,bytes);
                }
            });
        }
    });
    transport.free_replicas(&pages).unwrap();
}

#[test]
fn real_device_producer_event_batches_writes_and_survives_cancel_and_thread_handoff() {
    if !producer_support::isolated("real_device_producer_event_batches_writes_and_survives_cancel_and_thread_handoff") { return; }
    use omni_flow_data_flow_v2::memory::ProducerOutcome;
    use std::task::Poll;
    for cancel in [false, true] {
        let transport = Arc::new(LocalTransport::default()); let loc = gpu("producer");
        let StorageMedium::Device { device } = loc.storage else { unreachable!() };
        transport.register_device_location(loc.clone(), 4, 65537).unwrap();
        let pages = transport.allocate_replicas(&loc, 65537, 4).unwrap();
        let mut producer = transport.prepare_device_write(&pages).unwrap();
        assert_eq!(producer.poll(), Poll::Pending);
        let mut stream = producer_support::Stream::new(device); stream.block();
        for (i, view) in unsafe { producer.views() }.unwrap().iter().enumerate() {
            unsafe { stream.fill(view.address, i as u8 + 41, view.bytes); }
        }
        unsafe { producer.record_completion(stream.stream) }.unwrap();
        if cancel { producer.cancel(); }
        for _ in 0..100 { assert_eq!(producer.poll(), Poll::Pending); }
        assert!(transport.free_replicas(&pages).is_err());
        assert!(transport.read_replica(&pages[0]).is_err());
        // Completion handles can move off the producer thread without relying
        // on its thread-local current context. No stream/device sync in poll.
        stream.open();
        let outcome = std::thread::spawn(move || producer_support::ready(|| producer.poll())).join().unwrap();
        assert_eq!(outcome, if cancel { ProducerOutcome::Cancelled } else { ProducerOutcome::Complete });
        for (i, page) in pages.iter().enumerate() { assert_eq!(transport.read_replica(page).unwrap(), vec![i as u8 + 41; page.bytes]); }
        transport.free_replicas(&pages).unwrap();
    }
}

#[cfg(feature = "native-transfer-tests")]
#[test]
fn real_device_to_registered_host_native_peer_and_back_to_device() {
    use omni_flow_data_flow_v2::{transfer_engine::{NativeEngine, Protocol, transport::MooncakeTransport}, memory::ReadOutcome};
    use std::{path::PathBuf, task::Poll};
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host_ip = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").expect("explicit native host");
    let protocol = match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() {
        Ok("tcp") => Protocol::Tcp, Ok("rdma") => Protocol::Rdma, _ => panic!("explicit native protocol required")};
    let make = |name: &str| {
        let engine = NativeEngine::new(&library, &host_ip, 0, protocol).unwrap();
        let transport = std::sync::Arc::new(MooncakeTransport::new(engine, name.into(), 1, Duration::from_secs(10)).unwrap());
        let h = Location { endpoint: name.into(), ..host("registered") };
        let d = Location { endpoint: name.into(), ..gpu("gpu") };
        transport.register_location(h.clone(), 4, 65537).unwrap();
        transport.register_device_location(d.clone(), 4, 65537).unwrap();
        let hp = transport.allocate_replicas(&h, 65537, 4).unwrap();
        let dp = transport.allocate_replicas(&d, 65537, 4).unwrap(); (transport, hp, dp)
    };
    let (source, hs, ds) = make("source"); let (target, ht, dt) = make("target");
    for (i, page) in ds.iter().enumerate() { complete(source.write_replica(page, &vec![i as u8 + 71; page.bytes])); }
    complete(omni_native_runtime::task::block_on(source.clone().copy_replicas_async((&ds.iter().cloned().zip(hs.clone()).collect::<Vec<_>>()).to_vec())));
    // Explicit two-hop path. Never advertise this as GPUDirect or GPU IPC.
    let mut transfer = target.prepare_registered_read(&source, &hs.iter().cloned().zip(ht.clone()).collect::<Vec<_>>()).unwrap();
    transfer.submit(); let until = Instant::now() + Duration::from_secs(15);
    loop {
        if let Poll::Ready(outcome) = transfer.poll() { assert_eq!(outcome, ReadOutcome::Complete); break; }
        assert!(Instant::now() < until); std::thread::sleep(Duration::from_millis(1));
    }
    complete(omni_native_runtime::task::block_on(target.clone().copy_replicas_async((&ht.iter().cloned().zip(dt.clone()).collect::<Vec<_>>()).to_vec())));
    for (i, page) in dt.iter().enumerate() { assert_eq!(target.read_replica(page).unwrap(), vec![i as u8 + 71; page.bytes]); }
    for (transport, h, d) in [(&source, &hs, &ds), (&target, &ht, &dt)] {
        transport.free_replicas(h).unwrap(); transport.free_replicas(d).unwrap();
    }
}

use omni_flow_data_flow_v2::{memory::{ExternalTensorRead,TensorReadPlan,HostView},tmp_param::TensorSpec,weight_share::Dtype};
    #[test]
    fn real_fused_history_operator_mixed_sizes_strides_host_and_zero_holes() {
        let transport=Arc::new(LocalTransport::default());let location=gpu("fused-history-source");
        let StorageMedium::Device {device}=location.storage else {unreachable!()};
        let large=1024*1024+3;
        transport.register_device_location(location.clone(),1,large).unwrap();
        let pages=transport.allocate_replicas(&location,large,1).unwrap();
        let expected=(0..large).map(|index|(index%251) as u8).collect::<Vec<_>>();
        complete(transport.write_replica(&pages[0],&expected));
        let mut producer=transport.prepare_device_write(&pages).unwrap();
        let address=unsafe {producer.views()}.unwrap()[0].address;
        let stream=producer_support::Stream::new(device);
        let cpu=vec![9u8,7,5,3,1];
        let specs=[TensorSpec::contiguous(Dtype::U8,vec![19]),
            TensorSpec {dtype:Dtype::U8,shape:vec![5,3],strides:vec![7,1],offset:37},
            TensorSpec::contiguous(Dtype::U8,vec![large])];
        let mut readers=specs.iter().map(|spec|unsafe {ExternalTensorRead::from_ready(TensorReadPlan::new(address,spec.clone()).unwrap(),Some(device)).unwrap()}).collect::<Vec<_>>();
        readers.push(unsafe {ExternalTensorRead::from_ready(TensorReadPlan::new(cpu.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![5])).unwrap(),None).unwrap()});
        // Exercise bounded waves, split spans and real MM Host destinations.
        // GPU writes only its owned staging; these original grants stay CPU-only.
        let mut targets=Vec::new();let mut writers=Vec::new();let mut host_views=Vec::new();
        for (i,bytes) in [24,20,large+5,10].into_iter().enumerate() {
            let pool=host(&format!("fused-history-target-{i}"));
            transport.register_location(pool.clone(),1,bytes).unwrap();
            let pages=transport.allocate_replicas(&pool,bytes,1).unwrap();
            let mut writer=transport.prepare_host_write(&pages).unwrap();
            let view=unsafe {writer.views().unwrap()[0]};
            unsafe {std::ptr::write_bytes(view.address as *mut u8,99,view.bytes);}
            targets.push(pages);writers.push(writer);host_views.push(view);
        }
        let mut destinations=host_views.iter().zip([19,15,large,5]).map(|(view,bytes)|vec![HostView {address:view.address+2,bytes}]).collect::<Vec<_>>();
        // Split one tensor across multiple destinations in the same backing.
        let first=destinations[2][0];destinations[2]=vec![HostView {address:first.address,bytes:1000},HostView {address:first.address+1000,bytes:large-1000}];
        let zero=host_views.clone();
        let mut copies=readers.iter_mut().zip(&destinations).map(|(r,v)|(r,v.as_slice())).collect::<Vec<_>>();
        let launches=omni_native_runtime::task::block_on(unsafe {ExternalTensorRead::copy_to_host_batch(&mut copies,&zero)}).unwrap();
        assert!(launches>=2,"oversized payload uses bounded real launches, including a split span");
        drop(copies);assert!(readers.iter().all(ExternalTensorRead::physical_joined));
        let output=host_views.iter().map(|view|unsafe {std::slice::from_raw_parts(view.address as *const u8,view.bytes)}).collect::<Vec<_>>();
        assert_eq!(&output[0][2..21],&(0u8..19).collect::<Vec<_>>());
        assert_eq!(&output[1][2..17],&(0..5).flat_map(|row|(0..3).map(move |col|(37+row*7+col) as u8)).collect::<Vec<_>>());
        assert_eq!(&output[2][2..large+2],&(0..large).map(|i|(i%251) as u8).collect::<Vec<_>>());
        assert_eq!(&output[3][2..7],cpu.as_slice());
        for out in &output {assert_eq!(&out[..2],&[0,0]);assert_eq!(out.last(),Some(&0));}
        drop(readers);
        unsafe {producer.record_completion(stream.stream)}.unwrap();
        assert_eq!(producer_support::ready(||producer.poll()),omni_flow_data_flow_v2::memory::ProducerOutcome::Complete);
        transport.free_replicas(&pages).unwrap();
        drop(output);
        drop(destinations);drop(zero);drop(host_views);
        for writer in &mut writers {unsafe {writer.finish().unwrap();}}
        for pages in targets {transport.free_replicas(&pages).unwrap();}
    }

#[test]
fn real_fused_history_operator_local_comparison_and_producer_fence() {
    use std::{future::Future,pin::Pin};
    let transport=Arc::new(LocalTransport::default());let location=gpu("history-comparison");
    let StorageMedium::Device {device}=location.storage else {unreachable!()};
    transport.register_device_location(location.clone(),1,8192).unwrap();
    let pages=transport.allocate_replicas(&location,8192,1).unwrap();
    let expected=(0..8192).map(|index|(index%251) as u8).collect::<Vec<_>>();
    complete(transport.write_replica(&pages[0],&expected));
    let mut producer=transport.prepare_device_write(&pages).unwrap();
    let address=unsafe {producer.views()}.unwrap()[0].address;
    let mut stream=producer_support::Stream::new(device);stream.block();
    let mut gated=unsafe {ExternalTensorRead::new(TensorReadPlan::new(address,TensorSpec::contiguous(Dtype::U8,vec![19])).unwrap(),Some((device,stream.stream as u64))).unwrap()};
    let mut sentinels=vec![99u8;19];let gated_views=[HostView {address:sentinels.as_mut_ptr() as usize,bytes:19}];
    let (done,ready)=omni_native_runtime::promise::promise();
    omni_native_runtime::task::Task::spawn_background(async move {
        let mut copies=[(&mut gated,gated_views.as_slice())];
        let result=unsafe {ExternalTensorRead::copy_to_host_batch(&mut copies,&[]).await};
        done.resolve((gated,result));
    });
    std::thread::sleep(Duration::from_millis(20));
    assert!(!ready.is_ready());assert_eq!(sentinels,vec![99;19]);
    stream.open();let (gated,result)=ready.blocking_wait().unwrap();assert_eq!(result.unwrap(),1);assert!(gated.physical_joined());
    assert_eq!(sentinels,expected[..19]);
    let sizes=(0..32).map(|i|[64,512,2048,4096][i%4]).collect::<Vec<_>>();
    let mut readers=sizes.iter().map(|&size|unsafe {ExternalTensorRead::from_ready(TensorReadPlan::new(address,TensorSpec::contiguous(Dtype::U8,vec![size])).unwrap(),Some(device)).unwrap()}).collect::<Vec<_>>();
    let mut output=vec![0u8;32*4096];
    let views=sizes.iter().enumerate().map(|(i,&bytes)|[HostView {address:output.as_mut_ptr() as usize+i*4096,bytes}]).collect::<Vec<_>>();
    // One unreported warmup round, then alternate both paths on the same
    // actual source/destination geometry. No model/E2E benefit is inferred.
    for round in 0..4 {
        let mut elapsed=[Duration::ZERO;2];
        let samples=if round==0 {100}else{30};
        for iteration in 0..samples {
            for path in [iteration%2,1-iteration%2] {
                output.fill(0);
                let start=Instant::now();
                if path==0 {
                    let copies=readers.iter_mut().zip(&views).map(|(r,v)|Box::pin(unsafe {r.copy_to_host(v)}) as Pin<Box<dyn Future<Output=omni_flow_data_flow_v2::Result<()>>+Send+'_>>).collect::<Vec<_>>();
                    omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(copies,std::num::NonZeroUsize::new(32).unwrap())).into_iter().collect::<omni_flow_data_flow_v2::Result<Vec<_>>>().unwrap();
                } else {
                    let mut copies=readers.iter_mut().zip(&views).map(|(r,v)|(r,v.as_slice())).collect::<Vec<_>>();
                    assert_eq!(omni_native_runtime::task::block_on(unsafe {ExternalTensorRead::copy_to_host_batch(&mut copies,&[])}).unwrap(),1);
                }
                elapsed[path]+=start.elapsed();
                for (i,&size) in sizes.iter().enumerate() {assert_eq!(&output[i*4096..i*4096+size],&expected[..size]);}
            }
        }
        if round!=0 {eprintln!("history copy local round={round} samples={samples} requests=32 bytes={} concurrent_scalar_avg_us={:.1} fused_avg_us={:.1} source_copies=32 fused_launches=1",sizes.iter().sum::<usize>(),elapsed[0].as_secs_f64()*1e6/samples as f64,elapsed[1].as_secs_f64()*1e6/samples as f64);}
    }
    drop(readers);drop(gated);
    unsafe {producer.record_completion(stream.stream)}.unwrap();
    assert_eq!(producer_support::ready(||producer.poll()),omni_flow_data_flow_v2::memory::ProducerOutcome::Complete);
    transport.free_replicas(&pages).unwrap();
}

#[test]
#[ignore="requires two explicitly selected idle CUDA devices"]
fn real_fused_history_operator_two_contexts_partition_without_peer_fallback() {
    let devices=[std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").unwrap().parse::<u32>().unwrap(),
        std::env::var("OMNI_FLOW_V2_CUDA_SECOND_DEVICE").unwrap().parse::<u32>().unwrap()];
    assert_ne!(devices[0],devices[1]);
    let transport=Arc::new(LocalTransport::default());let mut sources=vec![];let mut readers=vec![];
    for (i,device) in devices.into_iter().enumerate() {
        let loc=location(&format!("fused-device-{i}"),StorageMedium::Device {device});
        transport.register_device_location(loc.clone(),1,257).unwrap();
        let pages=transport.allocate_replicas(&loc,257,1).unwrap();
        complete(transport.write_replica(&pages[0],&vec![41+i as u8;257]));
        let mut producer=transport.prepare_device_write(&pages).unwrap();
        let address=unsafe {producer.views()}.unwrap()[0].address;
        readers.push(unsafe {ExternalTensorRead::from_ready(TensorReadPlan::new(address,TensorSpec::contiguous(Dtype::U8,vec![257])).unwrap(),Some(device)).unwrap()});
        sources.push((pages,producer,producer_support::Stream::new(device)));
    }
    let mut output=vec![0u8;514];let base=output.as_mut_ptr() as usize;
    let views=[[HostView {address:base,bytes:257}],[HostView {address:base+257,bytes:257}]];
    let mut copies=readers.iter_mut().zip(&views).map(|(r,v)|(r,v.as_slice())).collect::<Vec<_>>();
    assert_eq!(omni_native_runtime::task::block_on(unsafe {ExternalTensorRead::copy_to_host_batch(&mut copies,&[])}).unwrap(),2);
    assert_eq!(&output[..257],&[41;257]);assert_eq!(&output[257..],&[42;257]);
    drop(copies);drop(readers);
    for (pages,mut producer,stream) in sources {
        unsafe {producer.record_completion(stream.stream)}.unwrap();
        assert_eq!(producer_support::ready(||producer.poll()),omni_flow_data_flow_v2::memory::ProducerOutcome::Complete);
        transport.free_replicas(&pages).unwrap();
    }
}

#[test]
#[ignore = "requires an explicitly selected idle CUDA device and local NVMe"]
fn real_nvme_to_cuda_zero_copy_multi_wave_bandwidth_and_correctness() {
    let ordinal: u32 = std::env::var("OMNI_FLOW_V2_CUDA_DEVICE")
        .expect("explicit CUDA device ordinal")
        .parse()
        .unwrap();
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let ssd_path = dir.path().join("nvme_cuda_bench.bin");
    let transport = Arc::new(LocalTransport::default());
    let slot_bytes = 4 * 1024 * 1024usize;
    let count = 128usize; // 512 MiB
    let total_bytes = slot_bytes * count;
    let floc = location("nvme-bench", StorageMedium::File { volume: "nvme".into() });
    let dloc = location("cuda-bench", StorageMedium::Device { device: ordinal });
    transport
        .register_file_location(floc.clone(), &ssd_path, count, slot_bytes, FileDurability::Buffered)
        .unwrap();
    transport.register_device_location(dloc.clone(), count, slot_bytes).unwrap();
    let f_pages = transport.allocate_replicas(&floc, slot_bytes, count).unwrap();
    let d_pages = transport.allocate_replicas(&dloc, slot_bytes, count).unwrap();

    let mut buf = vec![0u8; slot_bytes];
    for (idx, page) in f_pages.iter().enumerate() {
        let tag = ((idx * 17 + 3) & 0xff) as u8;
        buf.fill(tag);
        complete(transport.write_replica(page, &buf));
    }

    let up_pairs: Vec<_> = f_pages.iter().cloned().zip(d_pages.iter().cloned()).collect();
    let down_pairs: Vec<_> = d_pages.iter().cloned().zip(f_pages.iter().cloned()).collect();
    // Warmup wave pool and CUDA context
    complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async(up_pairs[..4].to_vec())));

    for round in 1..=3 {
        let t0 = Instant::now();
        complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async(up_pairs.clone())));
        let dt = t0.elapsed();
        let gib_s = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0) / dt.as_secs_f64();
        eprintln!(
            "[nvme->cuda] round={round} bytes={total_bytes} elapsed_ms={:.2} throughput={gib_s:.2} GiB/s",
            dt.as_secs_f64() * 1000.0
        );
    }
    // Verify sampled GPU pages byte-exact
    for idx in [0usize, 1, 63, 127] {
        let tag = ((idx * 17 + 3) & 0xff) as u8;
        let got = transport.read_replica(&d_pages[idx]).unwrap();
        assert!(got.iter().all(|&b| b == tag), "GPU page {idx} byte mismatch");
    }

    // Measure GPU -> NVMe zero-copy multi-wave writeback and verify byte-exact
    let zeros = vec![0u8; slot_bytes];
    for idx in [0usize, 63, 127] {
        complete(transport.write_replica(&f_pages[idx], &zeros));
    }
    let t0 = Instant::now();
    complete(omni_native_runtime::task::block_on(transport.clone().copy_replicas_async(down_pairs.clone())));
    let dt = t0.elapsed();
    let gib_s = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0) / dt.as_secs_f64();
    eprintln!(
        "[cuda->nvme] bytes={total_bytes} elapsed_ms={:.2} throughput={gib_s:.2} GiB/s",
        dt.as_secs_f64() * 1000.0
    );
    for idx in [0usize, 63, 127] {
        let tag = ((idx * 17 + 3) & 0xff) as u8;
        let got = transport.read_replica(&f_pages[idx]).unwrap();
        assert!(got.iter().all(|&b| b == tag), "SSD page {idx} byte mismatch after GPU->SSD");
    }

    transport.free_replicas(&d_pages).unwrap();
    transport.free_replicas(&f_pages).unwrap();
}
