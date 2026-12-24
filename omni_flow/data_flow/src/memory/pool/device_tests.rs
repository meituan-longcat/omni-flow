use super::*;
use crate::memory::backends::device::{tests::fake, faults::{self, Counts}};
fn host(name: &str) -> Location { Location { endpoint: "local".into(), epoch: 1, pool: name.into(), storage: StorageMedium::Host { numa: None, pinned: false } } }
fn device(pools: &MemoryPools, name: &str, ordinal: u32, bytes: usize) -> Location {
    let location = Location { storage: StorageMedium::Device { device: ordinal }, ..host(name) };
    pools.register(location.clone(), 4, bytes, || Ok(Box::new(fake(ordinal, 4, bytes)))).unwrap(); location
}
#[test]
fn device_batch_reuses_common_pins_and_one_fence_not_one_per_page() {
    faults::reset(Counts::default()); let pools = MemoryPools::default();
    let host = host("host"); pools.register_host(host.clone(), 4, 64).unwrap();
    let loc = device(&pools, "device", 0, 64);
    let h = pools.allocate_batch(&host, 64, 4).unwrap(); let d = pools.allocate_batch(&loc, 64, 4).unwrap();
    for (i, page) in h.iter().enumerate() { assert!(matches!(pools.write(page, &[i as u8 + 1; 64]), Completion::Complete)); }
    assert!(matches!(pools.copy_batch(&h.iter().cloned().zip(d.clone()).collect::<Vec<_>>()), Completion::Complete));
    assert_eq!((faults::counts().submits, faults::counts().callbacks), (4, 1));
    assert!(matches!(pools.copy_batch(&d.iter().cloned().zip(h.clone()).collect::<Vec<_>>()), Completion::Complete));
    assert_eq!(faults::counts().callbacks, 2);
    for (i, page) in h.iter().enumerate() { assert_eq!(pools.read(page).unwrap(), vec![i as u8 + 1; 64]); }
    pools.free_batch(&d).unwrap(); pools.free_batch(&h).unwrap();
}
#[test]
fn peer_route_and_host_route_share_one_batch_without_staging_the_peer_copy() {
    faults::reset(Counts::default()); let pools = MemoryPools::default();
    let hloc = host("host"); pools.register_host(hloc.clone(), 2, 64).unwrap();
    let dloc = device(&pools, "gpu0", 0, 64); let other = device(&pools, "gpu1", 1, 64);
    let h = pools.allocate_batch(&hloc, 64, 2).unwrap();
    let d = pools.allocate_batch(&dloc, 64, 1).unwrap(); let peer = pools.allocate_batch(&other, 64, 1).unwrap();
    pools.write(&h[0], &[23; 64]); pools.write(&h[1], &[9; 64]);
    assert!(matches!(pools.write(&d[0], &[42; 64]), Completion::Complete));
    let before = faults::counts();
    assert!(matches!(pools.copy_batch(&[(h[0].clone(), h[1].clone()), (d[0].clone(), peer[0].clone())]), Completion::Complete));
    let after = faults::counts();
    assert_eq!(after.submits - before.submits, 1);
    assert_eq!(after.callbacks - before.callbacks, 1);
    assert_eq!(pools.read(&h[1]).unwrap(), vec![23; 64]);
    assert_eq!(pools.read(&peer[0]).unwrap(), vec![42; 64]);
    pools.free_batch(&d).unwrap(); pools.free_batch(&peer).unwrap(); pools.free_batch(&h).unwrap();
}
#[test]
fn uncertain_peer_copy_quarantines_both_gpu_slots() {
    faults::reset(Counts::default()); let pools = MemoryPools::default();
    let source = device(&pools, "source-gpu", 0, 64);
    let target = device(&pools, "target-gpu", 1, 64);
    let source_page = pools.allocate_batch(&source, 64, 1).unwrap();
    let target_page = pools.allocate_batch(&target, 64, 1).unwrap();
    assert!(matches!(pools.write(&source_page[0], &[42; 64]), Completion::Complete));
    faults::reset(Counts { fail_callback_status: true, ..Counts::default() });
    assert!(matches!(pools.copy_batch(&[(source_page[0].clone(), target_page[0].clone())]), Completion::Unknown(_)));
    assert!(matches!(pools.free_batch(&source_page), Err(DataFlowError::Quarantined(_))));
    assert!(matches!(pools.free_batch(&target_page), Err(DataFlowError::Quarantined(_))));
}
#[test]
fn uncertain_device_batch_quarantines_source_target_and_retains_backing() {
    faults::reset(Counts { fail_callback_status: true, ..Counts::default() }); let pools = MemoryPools::default();
    let hloc = host("host"); pools.register_host(hloc.clone(), 2, 64).unwrap();
    let dloc = device(&pools, "gpu", 0, 64);
    let h = pools.allocate_batch(&hloc, 64, 1).unwrap(); let d = pools.allocate_batch(&dloc, 64, 1).unwrap();
    assert!(matches!(pools.copy_batch(&[(h[0].clone(), d[0].clone())]), Completion::Unknown(_)));
    assert!(matches!(pools.free_batch(&h), Err(DataFlowError::Quarantined(_))));
    assert!(matches!(pools.free_batch(&d), Err(DataFlowError::Quarantined(_))));
    // Unrelated slots retain capacity/progress; no context reset/global mutex.
    assert!(pools.allocate_batch(&dloc, 64, 3).is_ok());
    drop(pools); let c = faults::counts(); assert_eq!((c.device_frees, c.host_frees, c.stream_frees, c.releases), (0, 0, 0, 0));
}
#[test]
fn partial_submit_error_with_fence_is_safe_and_whole_batch_reusable() {
    faults::reset(Counts { fail_submit: Some(2), ..Counts::default() }); let pools = MemoryPools::default();
    let hloc = host("host"); pools.register_host(hloc.clone(), 2, 64).unwrap();
    let dloc = device(&pools, "gpu", 0, 64);
    let h = pools.allocate_batch(&hloc, 64, 2).unwrap(); let d = pools.allocate_batch(&dloc, 64, 2).unwrap();
    assert!(matches!(pools.copy_batch(&h.iter().cloned().zip(d.clone()).collect::<Vec<_>>()), Completion::FailedSafe(_)));
    pools.free_batch(&h).unwrap(); pools.free_batch(&d).unwrap();
    assert_eq!(faults::counts().callbacks, 1); assert_eq!(faults::counts().host_frees, 0);
}
#[test]
fn uncertain_device_read_retains_real_backing_instead_of_returning_safe_error() {
    faults::reset(Counts::default()); let pools = MemoryPools::default(); let loc = device(&pools, "gpu", 0, 64);
    let d = pools.allocate_batch(&loc, 64, 1).unwrap();
    assert!(matches!(pools.write(&d[0], &[7; 64]), Completion::Complete));
    faults::reset(Counts { fail_fence: true, ..Counts::default() });
    assert!(matches!(pools.read(&d[0]), Err(DataFlowError::Quarantined(_))));
    assert!(matches!(pools.free_batch(&d), Err(DataFlowError::Quarantined(_))));
    drop(pools); assert_eq!(faults::counts().device_frees, 0);
}
#[test]
fn large_pages_split_into_bounded_staging_waves_and_preserve_offsets() {
    faults::reset(Counts::default()); let pools = MemoryPools::default(); let bytes = STAGING_BYTES + 17;
    let loc = device(&pools, "gpu", 0, bytes); let d = pools.allocate_batch(&loc, bytes, 1).unwrap();
    let data: Vec<_> = (0..bytes).map(|i| (i % 251) as u8).collect();
    assert!(matches!(pools.write(&d[0], &data), Completion::Complete));
    assert_eq!(pools.read(&d[0]).unwrap(), data); assert_eq!(faults::counts().fences, 4);
    pools.free_batch(&d).unwrap();
}

fn weight_pool(pools:&MemoryPools)->Location {
    let loc=Location {storage:StorageMedium::Device {device:0},..host("weight")};
    pools.register(loc.clone(),1024,64,||Ok(Box::new(crate::memory::backends::device::tests::fake_on_demand(64)))).unwrap();loc
}
#[test]
fn on_demand_weights_materialize_per_tensor_and_free_only_after_reader_drain() {
    faults::reset(Counts::default());let pools=MemoryPools::default();let loc=weight_pool(&pools);
    assert_eq!(faults::counts().device_allocations,0);
    let tensors=pools.allocate_buffers(&loc,&[(120,4),(192,4)]).unwrap();
    assert_eq!(faults::counts().device_allocations,0);
    assert!(matches!(pools.write(&tensors[0],&[17;120]),Completion::Complete));
    assert_eq!(faults::counts().device_allocations,1);
    assert!(matches!(pools.write(&tensors[1],&[29;192]),Completion::Complete));
    assert_eq!(pools.read(&tensors[0]).unwrap(),vec![17;120]);
    assert_eq!(pools.read(&tensors[1]).unwrap(),vec![29;192]);
    assert_eq!(faults::counts().device_allocations,2);
    let reader=pools.pin(&tensors[0],Access::Read).unwrap();
    assert!(pools.free_batch(&tensors).is_err());assert_eq!(faults::counts().device_frees,0);
    drop(reader);pools.free_batch(&tensors).unwrap();assert_eq!(faults::counts().device_frees,2);
    let replacement=pools.allocate_buffers(&loc,&[(320,4)]).unwrap();
    assert!(pools.read(&tensors[0]).is_err());
    assert!(matches!(pools.write(&replacement[0],&[43;320]),Completion::Complete));
    assert_eq!(pools.read(&replacement[0]).unwrap(),vec![43;320]);
    pools.free_group(&replacement).unwrap();assert_eq!(faults::counts().device_frees,3);
    pools.retire(&loc).unwrap();assert_eq!(faults::counts().device_frees,3);
}
#[test]
fn on_demand_weights_keep_budget_and_quarantine_uncertain_io() {
    faults::reset(Counts::default());let pools=MemoryPools::default();let loc=weight_pool(&pools);
    assert!(pools.allocate_buffers(&loc,&[(65537,4)]).is_err());
    assert_eq!(faults::counts().device_allocations,0);
    let tensor=pools.allocate_buffers(&loc,&[(120,4)]).unwrap();
    let pin=pools.pin(&tensor[0],Access::Write).unwrap();pin.quarantine();drop(pin);
    assert!(pools.free_batch(&tensor).is_err());assert!(pools.retire(&loc).is_err());
    assert_eq!(faults::counts().device_frees,0);
    std::mem::forget(pools); // Unknown IO intentionally retains physical storage.
}
#[test]
fn on_demand_weight_allocation_failure_does_not_consume_physical_or_logical_capacity() {
    faults::reset(Counts {fail_device_allocate:true,..Counts::default()});
    let pools=MemoryPools::default();let loc=weight_pool(&pools);
    let tensor=pools.allocate_buffers(&loc,&[(120,4)]).unwrap();
    assert!(matches!(pools.write(&tensor[0],&[17;120]),Completion::FailedSafe(_)));
    pools.free_batch(&tensor).unwrap();assert_eq!(pools.usage(&loc).unwrap().available,1024);
    faults::reset(Counts::default());
    let tensor=pools.allocate_buffers(&loc,&[(120,4)]).unwrap();
    assert!(matches!(pools.write(&tensor[0],&[17;120]),Completion::Complete));
    pools.free_batch(&tensor).unwrap();
}


#[test]
fn native_async_copy_keeps_original_pins_until_callback_and_never_synchronizes_stream() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    faults::reset(Counts {callback_pending:true,..Counts::default()});
    let pools=MemoryPools::default();let hloc=host("async-host");pools.register_host(hloc.clone(),2,64).unwrap();
    let dloc=device(&pools,"async-device",0,64);
    let h=pools.allocate_batch(&hloc,64,2).unwrap();let d=pools.allocate_batch(&dloc,64,2).unwrap();
    pools.write(&h[0],&[31;64]);pools.write(&h[1],&[47;64]);
    let copies=h.iter().cloned().zip(d.clone()).collect::<Vec<_>>();
    let mut future=Box::pin(pools.copy_batch_async(&copies));let mut cx=Context::from_waker(Waker::noop());
    assert!(future.as_mut().poll(&mut cx).is_pending());
    assert!(matches!(pools.free_batch(&h),Err(DataFlowError::Busy(_))));
    assert!(matches!(pools.free_batch(&d),Err(DataFlowError::Busy(_))));
    assert_eq!(faults::counts().fences,0);assert_eq!(faults::counts().callbacks,1);
    faults::complete_callback();assert!(matches!(future.as_mut().poll(&mut cx),Poll::Ready(Completion::Complete)));drop(future);
    assert_eq!(faults::counts().fences,0);
    assert_eq!(pools.read(&d[0]).unwrap(),vec![31;64]);assert_eq!(pools.read(&d[1]).unwrap(),vec![47;64]);
    pools.free_batch(&h).unwrap();pools.free_batch(&d).unwrap();
}
#[test]
fn native_async_copy_safe_partial_submit_and_unknown_callback_keep_distinct_release_rules() {
    for unknown in [false,true] {
        faults::reset(if unknown {Counts {fail_callback_status:true,..Counts::default()}} else {Counts {fail_submit:Some(2),..Counts::default()}});
        let pools=MemoryPools::default();let hloc=host("async-host");pools.register_host(hloc.clone(),2,64).unwrap();
        let dloc=device(&pools,"async-device",0,64);
        let h=pools.allocate_batch(&hloc,64,2).unwrap();let d=pools.allocate_batch(&dloc,64,2).unwrap();
        let result=omni_native_runtime::task::block_on(pools.copy_batch_async(&h.iter().cloned().zip(d.clone()).collect::<Vec<_>>()));
        assert_eq!(faults::counts().fences,0);assert_eq!(faults::counts().callbacks,1);
        if unknown {assert!(matches!(result,Completion::Unknown(_)));assert!(pools.free_batch(&h).is_err());assert!(pools.free_batch(&d).is_err());}
        else {assert!(matches!(result,Completion::FailedSafe(_)));pools.free_batch(&h).unwrap();pools.free_batch(&d).unwrap();}
    }
}

struct DirectPinnedHost {
    inner: crate::memory::backends::host::Host,
}
impl crate::memory::backend::Backing for DirectPinnedHost {
    fn retire(&mut self) -> Result<()> { self.inner.retire() }
    fn byte_io(&self) -> Option<&dyn crate::memory::backend::ByteStorage> { self.inner.byte_io() }
    fn host_file(&self) -> Option<&std::fs::File> { self.inner.host_file() }
    fn host_address(&self) -> Option<usize> { self.inner.host_address() }
    fn cuda_pinned_host_address(&self, _ordinal: u32) -> Option<usize> { self.inner.host_address() }
    fn total_bytes(&self) -> Option<usize> { self.inner.total_bytes() }
}

struct CountingPinnedHost {
    inner: crate::memory::backends::host::Host,
    pin_calls: Arc<std::sync::atomic::AtomicUsize>,
    last_ordinal: Arc<std::sync::atomic::AtomicU32>,
}
impl crate::memory::backend::Backing for CountingPinnedHost {
    fn retire(&mut self) -> Result<()> { self.inner.retire() }
    fn byte_io(&self) -> Option<&dyn crate::memory::backend::ByteStorage> { self.inner.byte_io() }
    fn host_file(&self) -> Option<&std::fs::File> { self.inner.host_file() }
    fn host_address(&self) -> Option<usize> { self.inner.host_address() }
    fn cuda_pinned_host_address(&self, ordinal: u32) -> Option<usize> {
        self.pin_calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.last_ordinal.store(ordinal, std::sync::atomic::Ordering::Release);
        self.inner.host_address()
    }
    fn total_bytes(&self) -> Option<usize> { self.inner.total_bytes() }
}

#[test]
fn host_pools_pre_pin_on_device_and_host_registration_in_either_order() {
    faults::reset(Counts::default());
    let pools = MemoryPools::default();
    let before_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let before_ord = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
    let h_before = host("host-before-device");
    pools.register(h_before.clone(), 2, 4096, || {
        Ok(Box::new(CountingPinnedHost {
            inner: crate::memory::backends::host::Host::try_new(2, 4096)?,
            pin_calls: before_calls.clone(),
            last_ordinal: before_ord.clone(),
        }))
    }).unwrap();
    assert_eq!(before_calls.load(std::sync::atomic::Ordering::Acquire), 0);

    let _dloc = device(&pools, "gpu-ord-3", 3, 4096);
    assert_eq!(before_calls.load(std::sync::atomic::Ordering::Acquire), 1);
    assert_eq!(before_ord.load(std::sync::atomic::Ordering::Acquire), 3);

    let after_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let after_ord = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
    let h_after = host("host-after-device");
    pools.register(h_after.clone(), 2, 4096, || {
        Ok(Box::new(CountingPinnedHost {
            inner: crate::memory::backends::host::Host::try_new(2, 4096)?,
            pin_calls: after_calls.clone(),
            last_ordinal: after_ord.clone(),
        }))
    }).unwrap();
    assert_eq!(after_calls.load(std::sync::atomic::Ordering::Acquire), 1);
    assert_eq!(after_ord.load(std::sync::atomic::Ordering::Acquire), 3);

    pools.retire(&h_before).unwrap();
    pools.retire(&h_after).unwrap();
}

#[test]
fn direct_cuda_pinned_host_copies_multi_wave_payload_in_one_fence_without_staging() {
    faults::reset(Counts::default());
    let pools = MemoryPools::default();
    // 2 slots × 6 MiB > STAGING_BYTES (4 MiB): staged bounce would take 3 callbacks,
    // while direct pinned DMA transfers both 6 MiB slots in a single wave & 1 callback.
    let page_bytes = STAGING_BYTES + 2 * 1024 * 1024;
    let hloc = host("direct-pinned-host");
    pools.register(hloc.clone(), 2, page_bytes, || {
        Ok(Box::new(DirectPinnedHost { inner: crate::memory::backends::host::Host::try_new(2, page_bytes)? }))
    }).unwrap();
    let dloc = device(&pools, "direct-gpu", 0, page_bytes);
    let h = pools.allocate_batch(&hloc, page_bytes, 2).unwrap();
    let d = pools.allocate_batch(&dloc, page_bytes, 2).unwrap();
    let p0 = vec![0x5Au8; page_bytes];
    let p1 = vec![0xA5u8; page_bytes];
    assert!(matches!(pools.write(&h[0], &p0), Completion::Complete));
    assert!(matches!(pools.write(&h[1], &p1), Completion::Complete));
    let before = faults::counts();
    assert!(matches!(pools.copy_batch(&[(h[0].clone(), d[0].clone()), (h[1].clone(), d[1].clone())]), Completion::Complete));
    let after_up = faults::counts();
    assert_eq!(after_up.submits - before.submits, 1, "contiguous direct H2D slots coalesce into 1 DMA submit");
    assert_eq!(after_up.callbacks - before.callbacks, 1, "direct H2D must finish >STAGING_BYTES batch in 1 callback");
    assert!(matches!(pools.write(&h[0], &vec![0u8; page_bytes]), Completion::Complete));
    assert!(matches!(pools.write(&h[1], &vec![0u8; page_bytes]), Completion::Complete));
    assert!(matches!(pools.copy_batch(&[(d[0].clone(), h[0].clone()), (d[1].clone(), h[1].clone())]), Completion::Complete));
    let after_down = faults::counts();
    assert_eq!(after_down.submits - after_up.submits, 1, "contiguous direct D2H slots coalesce into 1 DMA submit");
    assert_eq!(after_down.callbacks - after_up.callbacks, 1, "direct D2H must finish >STAGING_BYTES batch in 1 callback");
    assert_eq!(pools.read(&h[0]).unwrap(), p0);
    assert_eq!(pools.read(&h[1]).unwrap(), p1);
    pools.free_batch(&d).unwrap();
    pools.free_batch(&h).unwrap();
}

#[test]
fn direct_peer_and_device_copies_coalesce_contiguous_runs_only_within_same_backing() {
    faults::reset(Counts::default());
    let pools = MemoryPools::default();
    let src_a = device(&pools, "src-gpu0-a", 0, 64);
    let src_b = device(&pools, "src-gpu0-b", 0, 64);
    let dst_a = device(&pools, "dst-gpu1-a", 1, 64);
    let dst_b = device(&pools, "dst-gpu1-b", 1, 64);
    let sa = pools.allocate_batch(&src_a, 64, 4).unwrap();
    let sb = pools.allocate_batch(&src_b, 64, 2).unwrap();
    let da = pools.allocate_batch(&dst_a, 64, 4).unwrap();
    let db = pools.allocate_batch(&dst_b, 64, 2).unwrap();
    for (idx, slot) in sa.iter().enumerate() {
        assert!(matches!(pools.write(slot, &[0x10 + idx as u8; 64]), Completion::Complete));
    }
    for (idx, slot) in sb.iter().enumerate() {
        assert!(matches!(pools.write(slot, &[0x80 + idx as u8; 64]), Completion::Complete));
    }
    let before = faults::counts();
    assert!(matches!(
        pools.copy_batch(&[
            (sa[1].clone(), da[1].clone()),
            (sb[1].clone(), db[1].clone()),
            (sa[0].clone(), da[0].clone()),
            (sa[3].clone(), da[3].clone()),
            (sb[0].clone(), db[0].clone()),
        ]),
        Completion::Complete
    ));
    let after = faults::counts();
    assert_eq!(after.submits - before.submits, 3);
    assert_eq!(after.callbacks - before.callbacks, 1);
    assert_eq!(pools.read(&da[0]).unwrap(), vec![0x10; 64]);
    assert_eq!(pools.read(&da[1]).unwrap(), vec![0x11; 64]);
    assert_eq!(pools.read(&da[3]).unwrap(), vec![0x13; 64]);
    assert_eq!(pools.read(&db[0]).unwrap(), vec![0x80; 64]);
    assert_eq!(pools.read(&db[1]).unwrap(), vec![0x81; 64]);
    pools.free_batch(&sa).unwrap();
    pools.free_batch(&sb).unwrap();
    pools.free_batch(&da).unwrap();
    pools.free_batch(&db).unwrap();
}
