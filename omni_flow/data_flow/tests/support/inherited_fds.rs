//! Hold the fork-before-exec window open without running Rust in the child.
//! Used only for socket lifecycle tests; no production process is affected.
pub struct InheritedFds(libc::pid_t);
impl InheritedFds {
    pub fn fork() -> Self {
        let parent = unsafe { libc::getpid() };
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork: {}", std::io::Error::last_os_error());
        if pid == 0 {
            // Only async-signal-safe syscalls after fork in a threaded test.
            unsafe {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0
                    || libc::getppid() != parent { libc::_exit(125); }
                libc::poll(std::ptr::null_mut(), 0, 10_000);
                libc::_exit(0);
            }
        }
        Self(pid)
    }
}
impl Drop for InheritedFds {
    fn drop(&mut self) {
        unsafe { libc::kill(self.0, libc::SIGKILL); }
        loop {
            let result = unsafe { libc::waitpid(self.0, std::ptr::null_mut(), 0) };
            if result >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted { break; }
        }
    }
}
