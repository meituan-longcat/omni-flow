//! Prepare Linux descriptor-table metadata before concurrent native IO begins.
//!
//! Growing a shared files_struct can wait for an RCU grace period in dup/accept,
//! stopping otherwise independent sockets. RLIMIT_NOFILE already declares the
//! process's descriptor capacity; materialize that table once during startup.
//! No descriptors, socket buffers, grants or application resources stay reserved.
use std::{io, os::fd::{AsRawFd, FromRawFd, OwnedFd}};

/// Prepare the current process's declared file-descriptor capacity once.
/// The soft limit must be established before initialization. Raising it later
/// can require another kernel expansion; forked runtime reuse remains rejected.
/// At the usual 1M limit the kernel pointer table is approximately 8 MiB.
pub fn prepare_capacity() -> io::Result<()> {
    static PREPARED: crate::process::ProcessOnce<Result<(), io::Error>> = crate::process::ProcessOnce::new();
    PREPARED.get_or_init(prepare).map_err(io::Error::other)?.as_ref()
        .map(|_|()).map_err(|error|io::Error::new(error.kind(),error.to_string()))
}

fn prepare() -> io::Result<()> {
    let mut limit=libc::rlimit {rlim_cur:0,rlim_max:0};
    if unsafe {libc::getrlimit(libc::RLIMIT_NOFILE,&mut limit)}!=0 {return Err(io::Error::last_os_error());}
    let highest=limit.rlim_cur.checked_sub(1).and_then(|n|libc::c_int::try_from(n).ok())
        .ok_or_else(||io::Error::new(io::ErrorKind::InvalidInput,"native IO requires a finite nonzero descriptor limit"))?;
    // A temporary eventfd provides an owned source without relying on stdin or
    // replacing any caller-owned descriptor. EMFILE means the table is full
    // already, so its metadata necessarily covers the declared limit.
    let raw=unsafe {libc::eventfd(0,libc::EFD_CLOEXEC)};
    if raw<0 {
        let error=io::Error::last_os_error();
        return if error.raw_os_error()==Some(libc::EMFILE) {Ok(())} else {Err(error)};
    }
    let source=unsafe {OwnedFd::from_raw_fd(raw)};
    let raw=unsafe {libc::fcntl(source.as_raw_fd(),libc::F_DUPFD_CLOEXEC,highest)};
    if raw<0 {
        let error=io::Error::last_os_error();
        return if error.raw_os_error()==Some(libc::EMFILE) {Ok(())} else {Err(error)};
    }
    // F_DUPFD never overwrites an existing FD. Closing the temporary highest
    // descriptor preserves table capacity and every caller's ownership/fence.
    drop(unsafe {OwnedFd::from_raw_fd(raw)});
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn isolated_descriptor_capacity() {
        const CHILD:&str="OMNI_BRIDGE_DESCRIPTOR_TEST_CHILD";
        if let Ok(mode)=std::env::var(CHILD) {
            let limit=libc::rlimit {rlim_cur:8192,rlim_max:8192};
            assert_eq!(unsafe {libc::setrlimit(libc::RLIMIT_NOFILE,&limit)},0);
            let source=std::fs::File::open("/dev/null").unwrap();
            let occupied=if mode=="occupied" {
                let raw=unsafe {libc::fcntl(source.as_raw_fd(),libc::F_DUPFD_CLOEXEC,8191)};
                assert_eq!(raw,8191);Some(unsafe {OwnedFd::from_raw_fd(raw)})
            } else {None};
            let before=std::fs::read_dir("/proc/self/fd").unwrap().count();
            prepare_capacity().unwrap();prepare_capacity().unwrap();
            assert_eq!(before,std::fs::read_dir("/proc/self/fd").unwrap().count());
            let status=std::fs::read_to_string("/proc/self/status").unwrap();
            let size=status.lines().find_map(|line|line.strip_prefix("FDSize:")).unwrap().trim().parse::<usize>().unwrap();
            assert!(size>=8192);
            if let Some(fd)=occupied {assert!(unsafe {libc::fcntl(fd.as_raw_fd(),libc::F_GETFD)}>=0);}
            assert!(unsafe {libc::fcntl(source.as_raw_fd(),libc::F_GETFD)}>=0);
            return;
        }
        for mode in ["empty","occupied"] {
            assert!(std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","io::descriptors::tests::isolated_descriptor_capacity"])
                .env(CHILD,mode).status().unwrap().success());
        }
    }
}
