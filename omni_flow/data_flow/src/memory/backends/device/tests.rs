use super::*;
use abi::faults::{self, Counts};

fn device() -> Device { Device::create(Context::new(Arc::new(faults::api()), 0).unwrap(), 4, 64).unwrap() }

#[test]
fn one_stream_fence_for_a_real_batch_and_staging_not_reused_early() {
    faults::reset(Counts::default());
    let device = device(); let mut wave = device.wave(128).unwrap();
    wave.staging().fill(37);
    wave.execute(&[Copy::Upload { target: device.address(0, 0), staging: 0, bytes: 64 },
        Copy::Upload { target: device.address(1, 0), staging: 64, bytes: 64 }]).unwrap();
    assert_eq!(faults::counts().submits, 2); assert_eq!(faults::counts().fences, 1);
    wave.execute(&[Copy::Device { source: device.address(1, 0), target: device.address(2, 0), bytes: 64 },
        Copy::Download { source: device.address(2, 0), staging: 0, bytes: 64 }]).unwrap();
    assert_eq!(&wave.staging()[..64], &[37; 64]);
    drop(wave); drop(device);
    let c = faults::counts(); assert_eq!((c.fences, c.stream_frees, c.host_frees, c.device_frees, c.releases), (2, DEVICE_WAVE_LANES, DEVICE_WAVE_LANES, 1, 1));
}
#[test]
fn partial_submission_error_still_fences_before_freeing_staging() {
    faults::reset(Counts { fail_submit: Some(2), ..Counts::default() });
    let device = device(); let mut wave = device.wave(64).unwrap(); wave.staging().fill(4);
    assert!(matches!(wave.execute(&[Copy::Upload { target: device.address(0, 0), staging: 0, bytes: 64 },
        Copy::Upload { target: device.address(1, 0), staging: 0, bytes: 64 }]), Err(DataFlowError::Transfer(_))));
    drop(wave); drop(device);
    let c = faults::counts(); assert_eq!((c.submits, c.fences, c.stream_frees, c.host_frees, c.device_frees), (2, 1, DEVICE_WAVE_LANES, DEVICE_WAVE_LANES, 1));
}
#[test]
fn unknown_fence_retains_stream_staging_and_context_not_false_safe_error() {
    faults::reset(Counts { fail_fence: true, ..Counts::default() });
    let device = device(); let mut wave = device.wave(64).unwrap(); wave.staging().fill(4);
    assert!(matches!(wave.execute(&[Copy::Upload { target: device.address(0, 0), staging: 0, bytes: 64 }]), Err(DataFlowError::Quarantined(_))));
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { wave.staging(); })).is_err());
    assert!(matches!(wave.execute(&[]), Err(DataFlowError::Quarantined(_))));
    assert_eq!(faults::counts().fences, 1, "unknown wave cannot be resubmitted");
    drop(wave);
    // Common IoGuard owns backing on this path; pool tests check slot isolation.
    std::mem::forget(device);
    let c = faults::counts(); assert_eq!((c.fences, c.stream_frees, c.host_frees, c.device_frees, c.releases), (1, 0, 0, 0, 0));
}
#[test]
fn allocation_failure_and_invalid_staging_do_not_launch_dma() {
    faults::reset(Counts { fail_host: true, ..Counts::default() });
    assert!(Device::create(Context::new(Arc::new(faults::api()), 0).unwrap(), 4, 64).is_err());
    assert_eq!(faults::counts().stream_frees, 1);
    faults::reset(Counts::default());
    let device = device();
    let mut wave = device.wave(16).unwrap();
    assert!(wave.execute(&[Copy::Upload { target: device.address(0, 0), staging: 15, bytes: 2 }]).is_err());
    assert_eq!(faults::counts().fences, 0); assert_eq!(faults::counts().submits, 0);
}

#[test]
fn staging_checkout_reuses_allocations_and_captures_the_actual_capacity_revision() {
    faults::reset(Counts::default()); let device = device();
    let before = faults::counts();
    let mut held: Vec<_> = (0..DEVICE_WAVE_LANES).map(|_|device.wave(64).unwrap()).collect();
    let Err(DataFlowError::DeviceCapacity(ticket)) = device.wave(64) else {panic!("bounded staging required")};
    assert!(ticket.unchanged());
    drop(held.pop()); assert!(!ticket.unchanged());
    for _ in 0..100 {let mut wave=device.wave(64).unwrap();wave.staging().fill(7);}
    let after = faults::counts();
    assert_eq!((before.host_allocations,before.stream_creates),(after.host_allocations,after.stream_creates));
    assert_eq!((after.host_frees,after.stream_frees),(0,0));
    drop(held);
    faults::reset(Counts {fail_fence:true,..Counts::default()});
    for _ in 0..DEVICE_WAVE_LANES {let mut wave=device.wave(0).unwrap();assert!(wave.execute(&[]).is_err());}
    assert!(matches!(device.wave(0),Err(DataFlowError::Exhausted(_))));
}

pub(in crate::memory) fn fake(ordinal: u32, slots: usize, bytes: usize) -> Device {
    Device::create(Context::new(Arc::new(faults::api()), ordinal).unwrap(), slots, bytes).unwrap()
}

pub(in crate::memory) fn fake_on_demand(bytes:usize)->Device {
    Device::on_demand_context(Context::new(Arc::new(faults::api()),0).unwrap(),bytes).unwrap()
}

#[test]
fn async_wave_joins_partial_submit_without_a_blocking_stream_fence() {
    faults::reset(Counts {fail_submit:Some(2),..Counts::default()});
    let device=device();let mut wave=device.wave(64).unwrap();wave.staging().fill(5);
    let result=omni_native_runtime::task::block_on(wave.execute_async(&[
        Copy::Upload {target:device.address(0,0),staging:0,bytes:64},
        Copy::Upload {target:device.address(1,0),staging:0,bytes:64},
    ]));
    assert!(matches!(result,Err(DataFlowError::Transfer(_))));
    assert!(!wave.pending);assert_eq!(faults::counts().fences,0);
    assert_eq!(faults::counts().callbacks,1);assert_eq!(faults::counts().event_queries,0);
    drop(wave);drop(device);assert_eq!(faults::counts().host_frees,DEVICE_WAVE_LANES);
}
#[test]
fn async_wave_unknown_completion_quarantines_the_existing_lane() {
    faults::reset(Counts {fail_callback_status:true,..Counts::default()});
    let device=device();let mut wave=device.wave(64).unwrap();wave.staging().fill(5);
    let result=omni_native_runtime::task::block_on(wave.execute_async(&[
        Copy::Upload {target:device.address(0,0),staging:0,bytes:64},
    ]));
    assert!(matches!(result,Err(DataFlowError::Quarantined(_))));assert!(wave.pending);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(||wave.staging().fill(0))).is_err());
    drop(wave);std::mem::forget(device);
    assert_eq!(faults::counts().host_frees,0);assert_eq!(faults::counts().event_frees,0);
}

#[test]
fn async_wave_callback_registration_failure_preserves_pending_dma() {
    faults::reset(Counts {fail_callback_register:true,..Counts::default()});
    let device=device();let mut wave=device.wave(64).unwrap();wave.staging().fill(5);
    let result=omni_native_runtime::task::block_on(wave.execute_async(&[
        Copy::Upload {target:device.address(0,0),staging:0,bytes:64},
    ]));
    assert!(matches!(result,Err(DataFlowError::Quarantined(_))));assert!(wave.pending);
    drop(wave);std::mem::forget(device);
    assert_eq!(faults::counts().host_frees,0);
}

#[test]
fn async_wave_waits_for_callback_and_dropped_observer_cannot_recycle_lane() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    for cancel in [false,true] {
        faults::reset(Counts {callback_pending:true,..Counts::default()});
        let device=device();let mut wave=device.wave(64).unwrap();wave.staging().fill(9);
        let copies=[Copy::Upload {target:device.address(0,0),staging:0,bytes:64}];
        let mut pending=Box::pin(wave.execute_async(&copies));
        let mut cx=Context::from_waker(Waker::noop());
        assert!(pending.as_mut().poll(&mut cx).is_pending());
        assert_eq!(faults::counts().host_frees,0);
        if cancel {
            drop(pending);assert!(wave.pending);
            // Drop the original owner BEFORE the late driver callback. The
            // resolver must survive independently and the lane stays pinned.
            drop(wave);std::mem::forget(device);
            assert_eq!(faults::counts().host_frees,0);
            faults::complete_callback();
            // Notification alone cannot acknowledge a cancelled owner's DMA.
            assert_eq!(faults::counts().host_frees,0);
        }else {
            faults::complete_callback();
            assert!(matches!(pending.as_mut().poll(&mut cx),Poll::Ready(Ok(()))));
            drop(pending);assert!(!wave.pending);
            drop(wave);drop(device);assert_eq!(faults::counts().host_frees,DEVICE_WAVE_LANES);
        }
    }
}

#[test]
fn strided_wave_checkout_is_bounded_and_releases_weak_pool_on_device_drop() {
    faults::reset(Counts::default());
    let device = device();
    let pool = device.strided_wave_pool().unwrap();
    let pool2 = device.strided_wave_pool().unwrap();
    assert!(Arc::ptr_eq(&pool, &pool2), "repeated strided_wave_pool calls must reuse cached pool");
    let held: Vec<_> = (0..16).map(|_| pool.checkout(crate::memory::pool::STAGING_BYTES).unwrap()).collect();
    let started = std::time::Instant::now();
    let err = device
        .checkout_strided_bounded(&pool, crate::memory::pool::STAGING_BYTES, std::time::Duration::from_millis(15))
        .err()
        .expect("saturated strided pool must time out instead of spinning forever");
    assert!(matches!(err, DataFlowError::DeviceCapacity(_)));
    assert!(started.elapsed() < std::time::Duration::from_secs(2));
    let weak_pool = Arc::downgrade(&pool);
    drop(held);
    drop(pool2);
    drop(pool);
    let retained = weak_pool
        .upgrade()
        .expect("strided wave pool must stay retained while Device is alive");
    assert!(Arc::ptr_eq(&device.strided_wave_pool().unwrap(), &retained));
    drop(retained);
    drop(device);
    assert!(weak_pool.upgrade().is_none(), "strided wave pool must not leak after Device drop");
}
