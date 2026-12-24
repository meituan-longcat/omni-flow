//! Exercise the production resolver lock/catch/cache path with injected pure
//! policy failures; no socket, alternate registry or replacement executor.
use super::*;
use std::sync::{Barrier,atomic::{AtomicUsize,Ordering}};

#[test]
fn preparation_resolver_panic_is_cached_once_for_concurrent_exact_replays() {
    let cache=Mutex::new(None::<Result<Arc<u64>>>);let starts=AtomicUsize::new(0);let diagnostics=AtomicUsize::new(0);
    let barrier=Barrier::new(8);
    std::thread::scope(|scope| {
        let threads=(0..8).map(|_|scope.spawn(|| {
            barrier.wait();
            let error=resolve_cached_preparation(&cache,|| {starts.fetch_add(1,Ordering::SeqCst);panic!("injected policy panic")},|| |success| {
                assert!(!success);diagnostics.fetch_add(1,Ordering::SeqCst);
            }).unwrap_err();
            assert!(matches!(error,DataFlowError::Invalid(_)));error.to_string()
        })).collect::<Vec<_>>();
        let errors=threads.into_iter().map(|thread|thread.join().unwrap()).collect::<Vec<_>>();
        assert!(errors.iter().all(|error|error==&errors[0]));
    });
    assert_eq!(starts.load(Ordering::SeqCst),1);assert_eq!(diagnostics.load(Ordering::SeqCst),1);assert!(!cache.is_poisoned());
    assert!(resolve_cached_preparation(&cache,||panic!("replay reran policy"),|| |_|panic!("replay reran diagnostics")).is_err());
}
#[test]
fn preparation_resolver_typed_failures_remain_exact_under_concurrent_replay() {
    for mode in 0..4 {
        let cache=Mutex::new(None::<Result<Arc<u64>>>);let starts=AtomicUsize::new(0);let barrier=Barrier::new(8);
        std::thread::scope(|scope| {
            let threads=(0..8).map(|_|scope.spawn(|| {
                barrier.wait();
                let error=resolve_cached_preparation(&cache,|| {starts.fetch_add(1,Ordering::SeqCst);Err(match mode {
                    0=>DataFlowError::Cancelled,1=>DataFlowError::OperationFailed("policy failure".into()),
                    2=>DataFlowError::Capacity("policy capacity".into()),_=>DataFlowError::Quarantined("policy unknown".into()),
                })},|| |_|{}).unwrap_err();
                assert!(match mode {0=>matches!(error,DataFlowError::Cancelled),1=>matches!(error,DataFlowError::OperationFailed(_)),
                    2=>matches!(error,DataFlowError::Capacity(_)),_=>matches!(error,DataFlowError::Quarantined(_))});
                error.to_string()
            })).collect::<Vec<_>>();
            let errors=threads.into_iter().map(|thread|thread.join().unwrap()).collect::<Vec<_>>();assert!(errors.iter().all(|error|error==&errors[0]));
        });
        assert_eq!(starts.load(Ordering::SeqCst),1);
    }
}
#[test]
fn preparation_resolver_success_reuses_original_arc_across_concurrent_replays() {
    let cache=Mutex::new(None::<Result<Arc<u64>>>);let starts=AtomicUsize::new(0);let barrier=Barrier::new(8);
    std::thread::scope(|scope| {
        let threads=(0..8).map(|_|scope.spawn(|| {
            barrier.wait();resolve_cached_preparation(&cache,|| {starts.fetch_add(1,Ordering::SeqCst);Ok(42)},|| |_|{}).unwrap()
        })).collect::<Vec<_>>();
        let results=threads.into_iter().map(|thread|thread.join().unwrap()).collect::<Vec<_>>();
        assert!(results.iter().all(|value|Arc::ptr_eq(value,&results[0])));assert_eq!(*results[0],42);
    });
    assert_eq!(starts.load(Ordering::SeqCst),1);
}
#[test]
fn preparation_resolver_diagnostics_execute_after_unlock() {
    let cache=Mutex::new(None::<Result<Arc<u64>>>);
    resolve_cached_preparation(&cache,||Ok(7),|| |success| {
        assert!(success);let held=cache.try_lock().expect("diagnostics must not hold resolution lock");assert!(held.as_ref().unwrap().is_ok());
    }).unwrap();
}
