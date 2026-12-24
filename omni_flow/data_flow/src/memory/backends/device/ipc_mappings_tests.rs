use super::*;
use crate::memory::backends::device::abi::faults::{self,Counts};
fn context()->Arc<Context> {Context::new(Arc::new(faults::api()),0).unwrap()}
fn handle(id:u8)->abi::IpcHandle {abi::IpcHandle {bytes:[id;64]}}

#[test]
fn shared_mapping_closes_only_last_reference_and_can_be_reimported() {
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());let context=context();
    let mut a=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
    let mut b=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
    assert_eq!(a.base,b.base);assert_eq!(faults::counts().memory_imports,1);
    a.release().unwrap();a.release().unwrap();drop(a);assert_eq!(faults::counts().memory_closes,0);
    b.release().unwrap();drop(b);assert_eq!(faults::counts().memory_closes,1);assert!(registry.entries.lock().is_empty());
    drop(registry.acquire(context,[0;16],handle(1)).unwrap());
    assert_eq!((faults::counts().memory_imports,faults::counts().memory_closes),(2,2));
}
#[test]
fn handles_and_device_uuids_are_distinct_and_import_failure_is_retryable() {
    faults::reset(Counts {fail_memory_import:true,..Counts::default()});let registry=Arc::new(Mappings::default());let context=context();
    assert!(registry.acquire(context.clone(),[0;16],handle(1)).is_err());assert!(registry.entries.lock().is_empty());
    faults::reset(Counts::default());
    let a=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
    let b=registry.acquire(context.clone(),[0;16],handle(2)).unwrap();
    let c=registry.acquire(context,[1;16],handle(1)).unwrap();
    assert_eq!(registry.entries.lock().len(),3);drop((a,b,c));
    assert_eq!((faults::counts().memory_imports,faults::counts().memory_closes),(3,3));
}
#[test]
fn unknown_grant_retains_its_mapping_without_preventing_other_grants_from_draining() {
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());let context=context();
    let mut unknown=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
    let healthy=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
    unknown.quarantine();drop(unknown);drop(healthy);
    drop(registry.acquire(context,[0;16],handle(1)).unwrap());
    assert_eq!((faults::counts().memory_imports,faults::counts().memory_closes),(1,0));
    assert_eq!(registry.entries.lock().len(),1);
}
#[test]
fn failed_last_close_is_sticky_and_never_reimports_or_retries_close() {
    faults::reset(Counts::default());let registry=Arc::new(Mappings::default());let context=context();
    let mut mapping=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
    faults::reset(Counts {fail_memory_close:true,..Counts::default()});
    assert!(mapping.release().is_err());drop(mapping);
    assert!(registry.acquire(context,[0;16],handle(1)).is_err());
    assert_eq!((faults::counts().memory_imports,faults::counts().memory_closes),(0,1));
}
#[test]
fn concurrent_first_import_and_last_release_keep_one_mapping_and_no_idle_entries() {
    let registry=Arc::new(Mappings::default());let context=context();let barrier=Arc::new(std::sync::Barrier::new(8));
    let workers:Vec<_>=(0..8).map(|_| {
        let registry=registry.clone();let context=context.clone();let barrier=barrier.clone();
        std::thread::spawn(move || {
            faults::reset(Counts::default());
            for _ in 0..100 {
                let mapping=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
                barrier.wait();drop(mapping);barrier.wait();
            }
            let c=faults::counts();(c.memory_imports,c.memory_closes)
        })
    }).collect();
    let counts=workers.into_iter().map(|w|w.join().unwrap()).fold((0,0),|(a,b),(c,d)|(a+c,b+d));
    assert_eq!(counts,(100,100));assert!(registry.entries.lock().is_empty());
}

#[test]
fn last_close_racing_new_lookup_never_loses_the_replacement_entry() {
    let registry=Arc::new(Mappings::default());let context=context();
    let workers:Vec<_>=(0..8).map(|_| {
        let registry=registry.clone();let context=context.clone();
        std::thread::spawn(move || {
            faults::reset(Counts::default());
            for _ in 0..2000 {
                let mapping=registry.acquire(context.clone(),[0;16],handle(1)).unwrap();
                std::thread::yield_now();drop(mapping);
            }
            let c=faults::counts();(c.memory_imports,c.memory_closes)
        })
    }).collect();
    let counts=workers.into_iter().map(|w|w.join().unwrap()).fold((0,0),|(a,b),(c,d)|(a+c,b+d));
    assert!(counts.0>0);assert_eq!(counts.0,counts.1);assert!(registry.entries.lock().is_empty());
}
