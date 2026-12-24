//! Local endpoint ownership only; the empty lock file contains no state to
//! recover. Never unlink it: replacing its inode would split the startup lock.
use crate::types::{DataFlowError, Result};
use std::{fs::{self, File, OpenOptions}, os::{fd::{AsRawFd, FromRawFd, OwnedFd},
    unix::{ffi::OsStrExt, fs::{MetadataExt, OpenOptionsExt, PermissionsExt, FileTypeExt}, net::UnixListener}},
    path::{Path, PathBuf}};

pub(super) struct SocketGuard { path: PathBuf, device: u64, inode: u64 }
impl Drop for SocketGuard {
    fn drop(&mut self) {
        if let Ok(meta) = fs::symlink_metadata(&self.path) {
            if meta.file_type().is_socket() && meta.dev() == self.device && meta.ino() == self.inode {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}
fn validate_directory(path: &Path) -> Result<()> {
    let parent = path.parent().ok_or_else(|| DataFlowError::Invalid("socket needs a parent directory".into()))?;
    let meta = fs::metadata(parent)?;
    if !meta.is_dir() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o022 != 0 {
        return Err(DataFlowError::Invalid("socket directory must be owned by this user and not group/world writable".into()));
    }
    Ok(())
}
pub(super) fn bind(path: &Path) -> Result<(UnixListener, SocketGuard)> {
    validate_directory(path)?;
    let listener = UnixListener::bind(path)?;
    let meta = fs::symlink_metadata(path)?;
    let guard = SocketGuard { path: path.into(), device: meta.dev(), inode: meta.ino() };
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    listener.set_nonblocking(true)?;
    Ok((listener, guard))
}

pub(super) struct EndpointLock { _file: File }
impl Drop for EndpointLock {
    fn drop(&mut self) {
        // End this endpoint ownership scope explicitly. A concurrent unrelated
        // fork can otherwise retain the open-file description until exec.
        // Crash cleanup still relies on the kernel; never unlink the lock inode.
        unsafe { libc::flock(self._file.as_raw_fd(), libc::LOCK_UN); }
    }
}
impl EndpointLock {
    pub fn acquire(socket: &Path) -> Result<Self> {
        validate_directory(socket)?;
        let mut name = socket.as_os_str().to_owned(); name.push(".lock");
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC).open(Path::new(&name))?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0
            || meta.nlink() != 1 || meta.len() != 0 {
            return Err(DataFlowError::Invalid("endpoint lock must be an empty private regular file".into()));
        }
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(DataFlowError::Busy("endpoint already owned or cannot be locked".into()));
        }
        Ok(Self { _file: file })
    }
    pub fn bind(&self, path: &Path) -> Result<(UnixListener, SocketGuard)> {
        validate_directory(path)?;
        match fs::symlink_metadata(path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
            Ok(meta) => {
                if !meta.file_type().is_socket() || meta.uid() != unsafe { libc::geteuid() } {
                    return Err(DataFlowError::Invalid("existing endpoint is not an owned socket".into()));
                }
                // A blocking UnixStream::connect can hang behind a full accept
                // backlog. Only ECONNREFUSED proves there is no listener.
                let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC, 0) };
                if fd < 0 { return Err(std::io::Error::last_os_error().into()); }
                let fd = unsafe { OwnedFd::from_raw_fd(fd) };
                let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
                let bytes = path.as_os_str().as_bytes();
                if bytes.is_empty() || bytes.contains(&0) || bytes.len() >= address.sun_path.len() {
                    return Err(DataFlowError::Invalid("invalid Unix socket path".into()));
                }
                address.sun_family = libc::AF_UNIX as libc::sa_family_t;
                for (slot, byte) in address.sun_path.iter_mut().zip(bytes) { *slot = *byte as libc::c_char; }
                let length = (std::mem::offset_of!(libc::sockaddr_un, sun_path) + bytes.len() + 1) as libc::socklen_t;
                let connected = unsafe { libc::connect(fd.as_raw_fd(), (&address as *const libc::sockaddr_un).cast(), length) };
                if connected == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ECONNREFUSED) {
                    return Err(DataFlowError::Busy("existing endpoint is live or liveness is uncertain".into()));
                }
                let current = fs::symlink_metadata(path)?;
                if !current.file_type().is_socket() || current.dev() != meta.dev() || current.ino() != meta.ino() {
                    return Err(DataFlowError::Busy("endpoint changed during stale check".into()));
                }
                fs::remove_file(path)?;
            }
        }
        bind(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn directory() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap(); dir
    }
    #[test]
    fn lock_excludes_another_owner_and_survives_endpoint_rebinding() {
        let dir = directory(); let path = dir.path().join("service.sock");
        let owner = EndpointLock::acquire(&path).unwrap();
        assert!(EndpointLock::acquire(&path).is_err());
        let (listener, guard) = owner.bind(&path).unwrap(); drop(listener); drop(guard);
        assert!(EndpointLock::acquire(&path).is_err());
        let inherited = owner._file.try_clone().unwrap();
        drop(owner);
        let next = EndpointLock::acquire(&path).unwrap();
        drop(inherited);
        assert!(EndpointLock::acquire(&path).is_err(), "old descriptor must not unlock the new owner");
        drop(next);
        assert!(EndpointLock::acquire(&path).is_ok());
    }
    #[test]
    fn only_a_dead_socket_can_be_replaced_not_live_files_or_symlinks() {
        let dir = directory(); let path = dir.path().join("service.sock");
        let owner = EndpointLock::acquire(&path).unwrap();
        let listener = UnixListener::bind(&path).unwrap();
        let before = fs::symlink_metadata(&path).unwrap().ino();
        assert!(owner.bind(&path).is_err()); assert_eq!(fs::symlink_metadata(&path).unwrap().ino(), before);
        // A duplicate (including one inherited by a parallel fork before exec)
        // keeps a dropped listener live. Model a stopped endpoint explicitly.
        let inherited=listener.try_clone().unwrap();
        drop(listener);
        assert!(owner.bind(&path).is_err());
        assert_eq!(unsafe {libc::shutdown(inherited.as_raw_fd(),libc::SHUT_RDWR)},0);
        let (_listener, guard) = owner.bind(&path).unwrap(); drop(guard);
        let file = dir.path().join("data"); fs::write(&file, b"keep").unwrap();
        assert!(owner.bind(&file).is_err()); assert_eq!(fs::read(&file).unwrap(), b"keep");
        let link = dir.path().join("link"); std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(owner.bind(&link).is_err()); assert!(fs::symlink_metadata(link).unwrap().file_type().is_symlink());
    }
    #[test]
    fn lock_rejects_symlinks_and_user_content() {
        let dir = directory(); let path = dir.path().join("service.sock");
        let lock = dir.path().join("service.sock.lock");
        let file = dir.path().join("user"); fs::write(&file, b"keep").unwrap();
        std::os::unix::fs::symlink(&file, &lock).unwrap(); assert!(EndpointLock::acquire(&path).is_err());
        fs::remove_file(&lock).unwrap(); fs::write(&lock, b"keep").unwrap();
        assert!(EndpointLock::acquire(&path).is_err()); assert_eq!(fs::read(&lock).unwrap(), b"keep");
    }
}
