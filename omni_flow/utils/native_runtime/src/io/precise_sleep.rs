//! High-resolution relative deadlines on the existing native readiness reactor.
use std::{io,os::fd::{AsRawFd,FromRawFd,OwnedFd},time::Duration};

pub(super) async fn wait(duration:Duration)->io::Result<()> {
    debug_assert!(!duration.is_zero());
    let seconds=libc::time_t::try_from(duration.as_secs())
        .map_err(|_|io::Error::new(io::ErrorKind::InvalidInput,"native timer duration exceeds time_t"))?;
    let raw=unsafe {libc::timerfd_create(libc::CLOCK_MONOTONIC,libc::TFD_NONBLOCK|libc::TFD_CLOEXEC)};
    if raw<0 {return Err(io::Error::last_os_error());}
    let fd=unsafe {OwnedFd::from_raw_fd(raw)};
    let timer=libc::itimerspec {it_interval:libc::timespec {tv_sec:0,tv_nsec:0},it_value:libc::timespec {tv_sec:seconds,tv_nsec:duration.subsec_nanos().into()}};
    if unsafe {libc::timerfd_settime(fd.as_raw_fd(),0,&timer,std::ptr::null_mut())}<0 {return Err(io::Error::last_os_error());}
    let fd=tokio::io::unix::AsyncFd::new(fd)?;
    loop {
        let mut ready=fd.readable().await?;
        let result=ready.try_io(|fd| {
            let mut count=0u64;
            loop {
                let n=unsafe {libc::read(fd.get_ref().as_raw_fd(),(&mut count as *mut u64).cast(),std::mem::size_of::<u64>())};
                if n==std::mem::size_of::<u64>() as isize {return Ok(());}
                if n<0 {let error=io::Error::last_os_error();if error.kind()==io::ErrorKind::Interrupted {continue;}return Err(error);}
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof,"short timerfd expiration"));
            }
        });
        match result {Ok(result)=>return result,Err(_)=>continue}
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration,Instant};
    #[test]
    fn short_backoff_never_completes_before_deadline() {
        for micros in [0,1,50,250,999,1000,2000,10_000,50_000,1_000_000] {
            let duration=Duration::from_micros(micros);let start=Instant::now();
            crate::task::block_on(crate::io::sleep(duration)).unwrap();
            assert!(start.elapsed()>=duration);
        }
    }
    #[test]
    fn dropped_observers_keep_owned_timers_and_release_descriptors() {
        // Other parallel tests create persistent reactors and sockets. A
        // process-wide FD equality check must own its process, otherwise it
        // mistakes those unrelated descriptors for leaked timer resources.
        const CHILD: &str = "OMNI_NATIVE_TIMER_FD_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "io::precise_sleep::tests::dropped_observers_keep_owned_timers_and_release_descriptors", "--nocapture"])
                .env(CHILD, "1")
                .output().unwrap();
            assert!(output.status.success(), "isolated timer ownership test failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        crate::task::block_on(crate::io::sleep(Duration::from_micros(250))).unwrap();
        let count=||std::fs::read_dir("/proc/self/fd").unwrap().count();
        let before=count();
        let completed=std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        for _ in 0..256 {
            let completed=completed.clone();
            let observer=crate::io::submit(async move {
                crate::io::sleep(Duration::from_millis(10)).await.unwrap();
                completed.fetch_add(1,std::sync::atomic::Ordering::Release);
            }).unwrap();
            drop(observer);
        }
        let until=Instant::now()+Duration::from_secs(2);
        let mut high_water=before;
        loop {
            high_water=high_water.max(count());
            crate::task::block_on(crate::io::sleep(Duration::from_millis(1))).unwrap();
            if completed.load(std::sync::atomic::Ordering::Acquire)==256 && count()==before {break;}
            assert!(Instant::now()<until,"timer descriptors retained after owned completion");
        }
        assert!(high_water<=before+257,"timer FD count exceeded owned timer count");
        eprintln!("native_timer_owned_drop completed=256 before_fd={before} peak_fd={high_water} after_fd={}",count());
    }
    #[test]
    fn kernel_failures_return_errors_and_drain_owned_tasks() {
        const CHILD: &str = "OMNI_NATIVE_TIMER_FAILURE_CHILD";
        let Ok(mode)=std::env::var(CHILD) else {
            for mode in ["create","register"] {
                let output=std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact","io::precise_sleep::tests::kernel_failures_return_errors_and_drain_owned_tasks","--nocapture"])
                    .env(CHILD,mode).output().unwrap();
                assert!(output.status.success(),"timer {mode} fault child failed: {}\n{}",
                    String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
                eprint!("{}",String::from_utf8_lossy(&output.stderr));
            }
            return;
        };
        // Establish all persistent runtime descriptors before constraining the
        // target syscall. Faults must exercise timer ownership, not startup.
        crate::task::block_on(crate::io::sleep(Duration::from_millis(1))).unwrap();
        let count=||std::fs::read_dir("/proc/self/fd").unwrap().count();
        let before=count();
        let mut saved=libc::rlimit {rlim_cur:0,rlim_max:0};
        let mut occupied=Vec::new();
        let expected=if mode=="create" {
            assert_eq!(unsafe {libc::getrlimit(libc::RLIMIT_NOFILE,&mut saved)},0);
            let limited=libc::rlimit {rlim_cur:saved.rlim_cur.min(64),rlim_max:saved.rlim_max};
            assert_eq!(unsafe {libc::setrlimit(libc::RLIMIT_NOFILE,&limited)},0);
            loop {match std::fs::File::open("/dev/null") {
                Ok(file)=>occupied.push(file),Err(error)=>{assert_eq!(error.raw_os_error(),Some(libc::EMFILE));break;}
            }}
            libc::EMFILE
        } else {
            // Test-local seccomp applies to existing runtime threads too. Only
            // epoll_ctl is rejected; timerfd_create/settime/read remain real.
            let mut filter=[
                libc::sock_filter {code:(libc::BPF_LD|libc::BPF_W|libc::BPF_ABS) as u16,jt:0,jf:0,k:0},
                libc::sock_filter {code:(libc::BPF_JMP|libc::BPF_JEQ|libc::BPF_K) as u16,jt:0,jf:1,k:libc::SYS_epoll_ctl as u32},
                libc::sock_filter {code:(libc::BPF_RET|libc::BPF_K) as u16,jt:0,jf:0,k:libc::SECCOMP_RET_ERRNO|libc::ENOSPC as u32},
                libc::sock_filter {code:(libc::BPF_RET|libc::BPF_K) as u16,jt:0,jf:0,k:libc::SECCOMP_RET_ALLOW},
            ];
            let program=libc::sock_fprog {len:filter.len() as u16,filter:filter.as_mut_ptr()};
            assert_eq!(unsafe {libc::prctl(libc::PR_SET_NO_NEW_PRIVS,1,0,0,0)},0);
            let result=unsafe {libc::syscall(libc::SYS_seccomp,libc::SECCOMP_SET_MODE_FILTER,
                libc::SECCOMP_FILTER_FLAG_TSYNC,&program)};
            if result!=0 {
                // Explicit diagnostics distinguish missing kernel coverage; the
                // enclosing report must not count this fault as exercised.
                eprintln!("SKIP timer register fault: seccomp TSYNC unavailable: {}",std::io::Error::last_os_error());
                return;
            }
            libc::ENOSPC
        };
        let completed=std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut waits=Vec::new();
        for index in 0..32 {
            let completed=completed.clone();
            let wait=crate::io::submit(async move {
                let error=crate::io::sleep(Duration::from_millis(10)).await.unwrap_err();
                assert_eq!(error.raw_os_error(),Some(expected));
                completed.fetch_add(1,std::sync::atomic::Ordering::Release);
            }).unwrap();
            if index%2==0 {drop(wait);} else {waits.push(wait);}
        }
        for wait in waits {crate::task::block_on(wait).unwrap();}
        let until=Instant::now()+Duration::from_secs(2);
        while completed.load(std::sync::atomic::Ordering::Acquire)!=32 {
            assert!(Instant::now()<until,"failed timer owned body did not settle");
            std::thread::yield_now();
        }
        if mode=="create" {
            assert_eq!(unsafe {libc::setrlimit(libc::RLIMIT_NOFILE,&saved)},0);
            drop(occupied);
            crate::task::block_on(crate::io::sleep(Duration::from_millis(1))).unwrap();
        }
        assert_eq!(count(),before,"failed timer leaked a descriptor");
        eprintln!("native_timer_fault mode={mode} errno={expected} completed=32 dropped_observers=16 before_fd={before} after_fd={}",count());
    }
    #[test]
    #[ignore="explicit native timer precision/concurrency comparison"]
    fn native_backoff_local_cost() {
        fn cpu_ms()->f64 {
            let mut usage=std::mem::MaybeUninit::<libc::rusage>::uninit();
            assert_eq!(unsafe {libc::getrusage(libc::RUSAGE_SELF,usage.as_mut_ptr())},0);
            let usage=unsafe {usage.assume_init()};
            (usage.ru_utime.tv_sec+usage.ru_stime.tv_sec) as f64*1000.
                +(usage.ru_utime.tv_usec+usage.ru_stime.tv_usec) as f64/1000.
        }
        for concurrency in [1,128] {
            for micros in [250,2000,10_000,50_000] {
                let duration=Duration::from_micros(micros);
                for round in 0..4 {
                    for precise in if round%2==0 {[false,true]} else {[true,false]} {
                        let start=Instant::now();let cpu=cpu_ms();let mut values=Vec::new();
                        for _ in 0..20 {
                            let tasks=(0..concurrency).map(|_|crate::io::submit(async move {
                                let tick=Instant::now();
                                if precise {crate::io::sleep(duration).await.unwrap();}
                                else {crate::io::submit(async move {tokio::time::sleep(duration).await;}).unwrap().await.unwrap();}
                                let elapsed=tick.elapsed();assert!(elapsed>=duration);
                                elapsed.as_secs_f64()*1000.
                            }).unwrap()).collect::<Vec<_>>();
                            for task in tasks {values.push(crate::task::block_on(task).unwrap());}
                        }
                        values.sort_by(f64::total_cmp);
                        eprintln!("native_backoff concurrency={concurrency} micros={micros} round={round} precise={precise} n={} mean_ms={} p95_ms={} p99_ms={} max_ms={} cpu_ms={} elapsed_ms={}",values.len(),values.iter().sum::<f64>()/values.len() as f64,values[values.len()*95/100],values[values.len()*99/100],values[values.len()-1],cpu_ms()-cpu,start.elapsed().as_secs_f64()*1000.);
                    }
                }
            }
        }
    }
}
