//! Test-only process ownership. Never apply parent-death termination to a
//! production source whose outstanding remote DMA may still need its memory.
use std::{io, os::unix::process::CommandExt, process::{Child, Command}};

pub struct DisposableChild(pub Child);
impl Drop for DisposableChild {
    fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
}
pub fn spawn(command: &mut Command) -> io::Result<DisposableChild> {
    let parent = unsafe { libc::getpid() };
    // Only async-signal-safe syscalls between fork and exec. Recheck closes the
    // race where the owning process dies before prctl installs its signal.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent { libc::_exit(125); }
            Ok(())
        });
    }
    command.spawn().map(DisposableChild)
}
