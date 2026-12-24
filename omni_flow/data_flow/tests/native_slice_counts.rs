//! Dedicated test process: no unrelated tests may retain a TLS cache while
//! checking the SDK's process-wide allocation/deletion totals.
#![cfg(feature="native-transfer-tests")]
use omni_flow_data_flow_v2::{transfer_engine::{NativeEngine,Protocol,ReadSpan},memory::Completion};
use std::{ffi::CString,path::PathBuf,sync::mpsc,task::Poll,thread,time::{Duration,Instant}};

struct Counts {
    library:*mut libc::c_void,
    read:unsafe extern "C" fn(*mut u64,*mut u64)->i32,
}
impl Counts {
    fn new(path:&std::path::Path)->Self {
        let path=CString::new(path.to_str().unwrap()).unwrap();
        let library=unsafe {libc::dlopen(path.as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL)};
        assert!(!library.is_null());
        let symbol=unsafe {libc::dlsym(library,c"omniFlowSliceCounts".as_ptr())};
        assert!(!symbol.is_null(),"SDK must include cross-thread slice accounting");
        Self {library,read:unsafe {std::mem::transmute::<*mut libc::c_void,unsafe extern "C" fn(*mut u64,*mut u64)->i32>(symbol)}}
    }
    fn get(&self)->(u64,u64) {
        let (mut allocated,mut freed)=(0,0);
        assert_eq!(unsafe {(self.read)(&mut allocated,&mut freed)},0);(allocated,freed)
    }
    fn drained(&self) {let (allocated,freed)=self.get();assert!(allocated>0);assert_eq!(allocated,freed,"native slice objects leaked after all TLS owners exited");}
}
impl Drop for Counts {fn drop(&mut self) {unsafe {libc::dlclose(self.library);}}}

#[test]
fn native_cross_thread_batch_release_balances_actual_heap_slices() {
    let library=PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() {
        Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit native protocol required"),
    };
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_|"127.0.0.1".into());
    // Keep counters loaded until every engine, task and thread has drained.
    let counts=Counts::new(&library);assert_eq!(counts.get(),(0,0));
    let source=NativeEngine::new(&library,&host,0,protocol).unwrap();
    let target=NativeEngine::new(&library,&host,0,protocol).unwrap();
    let buffer=source.allocate_host(8*4096).unwrap();buffer.write(0,&vec![73;8*4096]).unwrap();
    let export=buffer.export_read().unwrap();
    for producer_exits_first in [false,true] {
        let before=counts.get().0;
        let (submitted,receive)=mpsc::channel();let (release,wait)=mpsc::channel();
        thread::scope(|threads| {
            let target=&target;let export=&export;
            let producer=threads.spawn(move || {
                for _ in 0..3 {
                    let buffer=target.allocate_host(8*4096).unwrap();
                    let spans:Vec<_>=(0..8).map(|i|ReadSpan {local_offset:i*4096,
                        remote_address:export.address()+(i*4096) as u64,bytes:4096}).collect();
                    // Export remains owned on the main thread through all polls.
                    let operation=unsafe {target.submit_read(&buffer,export.endpoint(),&spans)}.unwrap();
                    submitted.send((operation,buffer)).unwrap();
                }
                if !producer_exits_first {wait.recv().unwrap();}
            });
            let work:Vec<_>=(0..3).map(|_|receive.recv_timeout(Duration::from_secs(10)).unwrap()).collect();
            let producer=if producer_exits_first {producer.join().unwrap();None} else {Some(producer)};
            // Not polled/released yet: the batch owns slices even if the
            // allocating thread has exited. Do not mistake that for a leak.
            let (allocated,freed)=counts.get();assert!(allocated>=before+24);assert!(allocated>freed);
            let consumers:Vec<_>=work.into_iter().map(|(mut operation,buffer)|threads.spawn(move || {
                let until=Instant::now()+Duration::from_secs(10);
                loop {
                    match operation.poll() {
                        Poll::Ready(result)=>{assert!(matches!(result,Completion::Complete),"{result:?}");break;}
                        Poll::Pending=>{assert!(Instant::now()<until,"native batch did not drain");thread::sleep(Duration::from_micros(50));}
                    }
                }
                assert_eq!(buffer.read().unwrap(),vec![73;8*4096]);
            })).collect();
            for consumer in consumers {consumer.join().unwrap();}
            if let Some(producer)=producer {release.send(()).unwrap();producer.join().unwrap();}
        });
        counts.drained();
    }
    drop(export);drop(buffer);drop(target);drop(source);counts.drained();
}
