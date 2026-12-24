//! An execution capability supplied by an existing business worker owner.
//! No threads, resource registries or IO reactors are created here. The scope is
//! captured by owned tasks, and restored for each poll (never across an await).
use std::{cell::RefCell, sync::Arc};
pub type Job = Box<dyn FnOnce() + Send>;
#[derive(Clone)]
pub struct ExecutionDomain {
    pid: u32,
    poll_on_worker: bool,
    dispatch: Arc<dyn Fn(Job,bool) -> Result<(), String> + Send + Sync>,
}
thread_local! {static CURRENT: RefCell<Option<ExecutionDomain>> = const {RefCell::new(None)};}
pub struct Scope(Option<ExecutionDomain>, std::marker::PhantomData<std::rc::Rc<()>>);
impl Drop for Scope {
    fn drop(&mut self) {CURRENT.with(|slot| {slot.replace(self.0.take());});}
}
impl ExecutionDomain {
    /// The owner must accept each job exactly once or drop it on rejection.
    /// Dispatch must be nonblocking; capacity waiting belongs in an async caller.
    pub fn new(dispatch: impl Fn(Job) -> Result<(), String> + Send + Sync + 'static) -> Self {
        Self::with_priority(move |job,_|dispatch(job))
    }
    pub fn with_priority(dispatch:impl Fn(Job,bool)->Result<(),String>+Send+Sync+'static)->Self {
        Self {pid:crate::process::current_pid(),poll_on_worker:true,dispatch:Arc::new(dispatch)}
    }
    /// Only reviewed framework adapters may poll on system workers. The same
    /// capability still routes explicit business computation to its own pool.
    pub fn with_nonblocking_poll(mut self,nonblocking:bool)->Self {self.poll_on_worker=!nonblocking;self}
    pub(crate) fn polls_on_worker(&self)->bool {self.poll_on_worker}
    pub fn current() -> Option<Self> {CURRENT.with(|slot|slot.borrow().clone())}
    pub fn enter(domain:Option<Self>) -> Scope {Scope(CURRENT.with(|slot|slot.replace(domain)),std::marker::PhantomData)}
    pub(crate) fn submit(&self, job:Job,resumed:bool) -> Result<(),String> {
        if self.pid!=crate::process::current_pid() {return Err("business execution domain inherited across fork".into());}
        (self.dispatch)(job,resumed)
    }
}

/// Retained C capability for crossing a service-library boundary. Allocations
/// are destroyed by their originating library; no Rust closure crosses the ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DomainV2 {
    version:u32, size:u32, pid:u32,
    context:*const std::ffi::c_void,
    retain:unsafe extern "C" fn(*const std::ffi::c_void),
    release:unsafe extern "C" fn(*const std::ffi::c_void),
    submit:unsafe extern "C" fn(*const std::ffi::c_void, JobV2)->u32,
}
#[repr(C)]
pub struct JobV2 {
    resumed:u32,
    context:*mut std::ffi::c_void,
    run:unsafe extern "C" fn(*mut std::ffi::c_void),
    discard:unsafe extern "C" fn(*mut std::ffi::c_void),
}
unsafe impl Send for JobV2 {}
struct JobOwner(Option<JobV2>);
impl JobOwner {
    fn run(mut self) {let job=self.0.take().unwrap();unsafe {(job.run)(job.context)}}
}
impl Drop for JobOwner {fn drop(&mut self) {if let Some(job)=self.0.take(){unsafe {(job.discard)(job.context)}}}}
pub struct ExportedDomain(DomainV2);
impl ExportedDomain {
    pub fn new(domain:ExecutionDomain)->Self {
        Self(DomainV2 {version:2,size:std::mem::size_of::<DomainV2>() as u32,pid:crate::process::current_pid(),
            context:Arc::into_raw(Arc::new(domain)).cast(),retain:retain_domain,release:release_domain,submit:dispatch_job})
    }
    pub fn table(&self)->&DomainV2 {&self.0}
}
impl Drop for ExportedDomain {fn drop(&mut self) {unsafe {(self.0.release)(self.0.context)}}}
unsafe extern "C" fn retain_domain(context:*const std::ffi::c_void) {unsafe {Arc::increment_strong_count(context.cast::<ExecutionDomain>())}}
unsafe extern "C" fn release_domain(context:*const std::ffi::c_void) {
    if unsafe {&*context.cast::<ExecutionDomain>()}.pid!=crate::process::current_pid(){return;}
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||drop(unsafe {Arc::from_raw(context.cast::<ExecutionDomain>())})));
}
unsafe extern "C" fn dispatch_job(context:*const std::ffi::c_void,job:JobV2)->u32 {
    let resumed=job.resumed;
    let job=JobOwner(Some(job));
    if resumed>1 {return 1;}
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        unsafe {&*context.cast::<ExecutionDomain>()}.submit(Box::new(move ||job.run()),resumed==1).map_or(1,|()|0)
    })).unwrap_or(1)
}
struct ForeignDomain(DomainV2);
unsafe impl Send for ForeignDomain {}
unsafe impl Sync for ForeignDomain {}
impl Drop for ForeignDomain {fn drop(&mut self) {if self.0.pid==crate::process::current_pid(){unsafe {(self.0.release)(self.0.context)}}}}
unsafe extern "C" fn run_job(context:*mut std::ffi::c_void) {
    let job=unsafe {Box::from_raw(context.cast::<Job>())};
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
}
unsafe extern "C" fn discard_job(context:*mut std::ffi::c_void) {
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||drop(unsafe {Box::from_raw(context.cast::<Job>())})));
}
impl ExecutionDomain {
    /// # Safety
    /// Table and callbacks must remain valid for their retained context lifetime.
    /// The producer consumes every submitted JobV2 exactly once, even on error.
    pub unsafe fn import(table:*const DomainV2)->Result<Self,String> {
        if table.is_null() || (table as usize)%std::mem::align_of::<DomainV2>()!=0 {return Err("invalid business domain ABI pointer".into());}
        let table=unsafe {*table};
        if table.version!=2 || table.size!=std::mem::size_of::<DomainV2>() as u32 || table.pid!=crate::process::current_pid() || table.context.is_null() {
            return Err("unsupported business domain ABI".into());
        }
        unsafe {(table.retain)(table.context)};
        let foreign=Arc::new(ForeignDomain(table));
        Ok(Self::with_priority(move |job,resumed| {
            let table=&foreign.0;
            let job=JobV2 {resumed:u32::from(resumed),context:Box::into_raw(Box::new(job)).cast(),run:run_job,discard:discard_job};
            match unsafe {(table.submit)(table.context,job)} {0=>Ok(()),_=>Err("business domain rejected work".into())}
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{promise::promise, task};
    use std::sync::mpsc;
    fn worker() -> (ExecutionDomain,std::thread::JoinHandle<()>) {
        let (send,recv)=mpsc::channel::<Job>();
        let thread=std::thread::Builder::new().name("test-interface-worker".into()).spawn(move || {
            while let Ok(job)=recv.recv(){job();}
        }).unwrap();
        (ExecutionDomain::new(move |job|send.send(job).map_err(|_|"closed".into())),thread)
    }
    #[test]
    fn wake_and_nested_cpu_return_to_interface_without_occupying_waiting_worker() {
        let (domain,thread)=worker();
        let (release,wait)=promise();
        let (entered,ready)=mpsc::channel();
        let result={
            let _scope=ExecutionDomain::enter(Some(domain.clone()));
            task::submit_in_domain(async move {
                let first=std::thread::current().id();entered.send(()).unwrap();
                wait.await.unwrap();
                let second=std::thread::current().id();
                let cpu=task::submit_business_cpu(||std::thread::current().id()).unwrap().await.unwrap();
                (first,second,cpu)
            }).unwrap()
        };
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let progress={let _scope=ExecutionDomain::enter(Some(domain.clone()));task::submit_business_cpu(||7).unwrap()};
        assert_eq!(progress.blocking_wait(),Some(7));
        release.resolve(());
        let (first,second,cpu)=result.blocking_wait().unwrap();
        assert_eq!(first,second);assert_eq!(first,cpu);assert_ne!(first,std::thread::current().id());
        drop(domain);thread.join().unwrap();
    }
    #[test]
    fn saturated_business_does_not_stall_system_and_rejection_drops_work() {
        let (domain,thread)=worker();
        let (release,wait)=mpsc::channel();let (started,ready)=mpsc::channel();
        let pending={let _scope=ExecutionDomain::enter(Some(domain.clone()));
            task::submit_business_cpu(move || {started.send(()).unwrap();wait.recv().unwrap();}).unwrap()};
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let (send,recv)=mpsc::channel();task::submit_owned(async move {send.send(()).unwrap();}).unwrap();
        let progress=recv.recv_timeout(std::time::Duration::from_secs(5));
        release.send(()).unwrap();pending.blocking_wait().unwrap();assert!(progress.is_ok());
        drop(domain);thread.join().unwrap();
        let _scope=ExecutionDomain::enter(Some(ExecutionDomain::new(|_job|Err("closed".into()))));
        assert!(task::submit_business_cpu(||1).is_err());
    }
    #[test]
    fn system_children_do_not_inherit_a_saturated_business_domain() {
        let (domain,thread)=worker();
        let result={let _scope=ExecutionDomain::enter(Some(domain.clone()));
            task::submit_business_cpu(|| {
                let (done,progress)=mpsc::channel();
                task::submit_owned(async move {
                    assert!(ExecutionDomain::current().is_none());
                    done.send(()).unwrap();
                }).unwrap();
                // Hold the only business worker; framework work must progress.
                progress.recv_timeout(std::time::Duration::from_secs(5)).is_ok()
            }).unwrap()};
        assert_eq!(result.blocking_wait(),Some(true));
        drop(domain);thread.join().unwrap();
    }
    #[test]
    fn nonblocking_orchestration_keeps_cpu_routing_without_waiting_for_busy_worker() {
        let (domain,thread)=worker();
        let (release,wait)=mpsc::channel();let (started,ready)=mpsc::channel();
        let occupied={let _scope=ExecutionDomain::enter(Some(domain.clone()));
            task::submit_business_cpu(move || {started.send(()).unwrap();wait.recv().unwrap();}).unwrap()};
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let (progress,progressed)=mpsc::channel();
        let pending={let _scope=ExecutionDomain::enter(Some(domain.clone().with_nonblocking_poll(true)));
            task::submit_in_domain(async move {
                task::yield_once().await;
                let framework=task::submit_cpu(||std::thread::current().name().unwrap().to_owned()).unwrap().await.unwrap();
                progress.send(framework).unwrap();
                let business=task::submit_business_cpu(||std::thread::current().name().unwrap().to_owned()).unwrap().await.unwrap();
                (business,std::thread::current().name().unwrap().to_owned())
            }).unwrap()};
        let progress=progressed.recv_timeout(std::time::Duration::from_secs(5));
        release.send(()).unwrap();occupied.blocking_wait().unwrap();
        assert!(progress.unwrap().starts_with("bridge-future-"));
        let (business,orchestration)=pending.blocking_wait().unwrap();
        assert_eq!(business,"test-interface-worker");assert!(orchestration.starts_with("bridge-future-"));
        drop(domain);thread.join().unwrap();
    }
    #[test]
    fn service_provider_selects_nonblocking_polls_without_losing_business_capability() {
        use crate::service_abi::{Service,ServiceFuture,ExportedService,NativeService};
        struct Provider;
        impl Service for Provider {
            fn nonblocking_future(&self)->bool {true}
            fn call(&self,_:Vec<u8>)->ServiceFuture {Box::pin(async {
                task::yield_once().await;
                let parent=std::thread::current().name().unwrap().to_owned();
                let cpu=task::submit_business_cpu(||std::thread::current().name().unwrap().to_owned()).unwrap().await.unwrap();
                format!("{parent}|{cpu}").into_bytes()
            })}
        }
        let (domain,thread)=worker();let export=ExportedService::new(Arc::new(Provider));
        let service=unsafe {NativeService::import(export.table(),Arc::new(()))}.unwrap();
        let pending={let _scope=ExecutionDomain::enter(Some(domain.clone()));service.call_in_domain(b"")};
        let text=String::from_utf8(pending.blocking_wait().unwrap().unwrap()).unwrap();
        assert!(text.starts_with("bridge-future-"));assert!(text.ends_with("|test-interface-worker"));
        drop(domain);thread.join().unwrap();
    }
    #[test]
    fn service_business_capability_preserves_domain_but_io_call_does_not() {
        use crate::service_abi::{Service,ServiceFuture,ExportedService,NativeService};
        struct Observe;
        impl Service for Observe {
            fn call(&self,_:Vec<u8>)->ServiceFuture {Box::pin(async {
                task::yield_once().await;
                let name=task::submit_business_cpu(||std::thread::current().name().unwrap().to_owned()).unwrap().await.unwrap();
                name.into_bytes()
            })}
        }
        let (domain,thread)=worker();
        let export=ExportedService::new(Arc::new(Observe));
        let service=unsafe {NativeService::import(export.table(),Arc::new(()))}.unwrap();
        let (business,io)={let _scope=ExecutionDomain::enter(Some(domain.clone()));
            (service.call_in_domain(b""),service.call(b""))};
        assert_eq!(business.blocking_wait().unwrap().unwrap(),b"test-interface-worker");
        assert!(String::from_utf8(io.blocking_wait().unwrap().unwrap()).unwrap().starts_with("bridge-future-"));
        drop(domain);thread.join().unwrap();
    }
}
