//! Process ownership must be checked before entering inherited OnceLock/mutexes.
use std::sync::{OnceLock, atomic::{AtomicU32, Ordering}};

/// Return the current OS process ID with an atomic fast path invalidated in
/// fork children via `pthread_atfork`. Avoids ~300 ns `SYS_getpid` syscalls on
/// every task poll/enqueue under modern glibc (which dropped userspace PID
/// caching) while preserving exact fork-detection semantics.
#[inline]
pub fn current_pid() -> u32 {
    #[cfg(all(feature = "io", unix))]
    {
        static CACHED: AtomicU32 = AtomicU32::new(0);
        let pid = CACHED.load(Ordering::Relaxed);
        if pid != 0 {
            return pid;
        }
        return current_pid_slow(&CACHED);

        #[cold]
        fn current_pid_slow(cached: &AtomicU32) -> u32 {
            extern "C" fn reset_in_child() {
                CACHED.store(0, Ordering::Relaxed);
            }
            static REGISTERED: OnceLock<()> = OnceLock::new();
            REGISTERED.get_or_init(|| {
                // SAFETY: `reset_in_child` is async-signal-safe (single atomic store).
                unsafe {
                    let _ = libc::pthread_atfork(None, None, Some(reset_in_child));
                }
            });
            let pid = std::process::id();
            cached.store(pid, Ordering::Relaxed);
            pid
        }
    }
    #[cfg(not(all(feature = "io", unix)))]
    {
        std::process::id()
    }
}

pub struct ProcessOnce<T> { owner: AtomicU32, value: OnceLock<T> }
impl<T> ProcessOnce<T> {
    pub const fn new() -> Self { Self { owner:AtomicU32::new(0), value:OnceLock::new() } }
    fn claim(&self, pid:u32) -> Result<(), &'static str> {
        let owner=self.owner.compare_exchange(0,pid,Ordering::AcqRel,Ordering::Acquire).unwrap_or_else(|owner|owner);
        if owner==0 || owner==pid { Ok(()) } else { Err("native runtime inherited across fork") }
    }
    pub fn get_or_init(&self, create:impl FnOnce()->T) -> Result<&T, &'static str> {
        let pid = current_pid();
        if self.owner.load(Ordering::Acquire) != pid {
            self.claim(pid)?;
        }
        Ok(self.value.get_or_init(create))
    }
    /// Shutdown in a fork child must not enter parent thread/queue locks.
    pub fn get(&self) -> Option<&T> {
        (self.owner.load(Ordering::Acquire)==current_pid()).then(||self.value.get()).flatten()
    }
}
impl<T> Default for ProcessOnce<T> { fn default()->Self { Self::new() } }
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_an_inherited_owner_even_before_initialization_completes() {
        let value=ProcessOnce::<usize>::new();
        value.claim(std::process::id().wrapping_add(1)).unwrap();
        assert!(value.get_or_init(||panic!("must not enter inherited initializer")).is_err());
        assert!(value.get().is_none());
    }
    #[test]
    fn same_process_shares_exactly_one_value() {
        let value=ProcessOnce::new();
        assert_eq!(*value.get_or_init(||7).unwrap(),7);
        assert_eq!(*value.get_or_init(||panic!("already initialized")).unwrap(),7);
    }
}

/// Open an identity-stable Linux process handle, including on Python builds
/// whose build-time libc headers omit the corresponding standard-library API.
#[cfg(all(feature = "io", target_os = "linux"))]
pub fn open_pidfd(pid: i32) -> std::io::Result<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd;
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 { return Err(std::io::Error::last_os_error()); }
    Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd as i32) })
}

/// Signal only the process referenced by this handle; never fall back to a PID.
#[cfg(all(feature = "io", target_os = "linux"))]
pub fn signal_pidfd(fd: std::os::fd::BorrowedFd<'_>, signal: i32) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let result = unsafe { libc::syscall(libc::SYS_pidfd_send_signal,
        fd.as_raw_fd(), signal, std::ptr::null::<libc::siginfo_t>(), 0) };
    if result < 0 { return Err(std::io::Error::last_os_error()); }
    Ok(())
}

#[cfg(all(feature = "io", target_os = "linux"))]
pub mod drain;
