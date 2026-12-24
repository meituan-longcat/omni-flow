//! Scoped native client connection, shared by RPC and owner handshakes.
use std::{io::{self, Read, Write}, ops::{Deref, DerefMut}, os::unix::net::UnixStream, path::Path};

/// Drop ends this connection, not merely this descriptor. CLOEXEC only closes
/// inherited FDs at exec, so close alone can retain server capacity during fork.
/// Do not transfer this scope to a fork child or keep using cloned descriptors
/// after it ends. Server-side streams must not use this client ownership rule.
pub struct ClientConnection {stream:UnixStream,pid:u32}
impl ClientConnection {
    pub fn connect(path: &Path) -> io::Result<Self> { UnixStream::connect(path).map(Self::from_stream) }
    pub(crate) fn from_stream(stream:UnixStream)->Self {Self {stream,pid:std::process::id()}}

}
impl Drop for ClientConnection {
    fn drop(&mut self) {
        // A child must close its inherited FD without shutting down the
        // parent's socket. The creating process still signals true EOF.
        if self.pid==std::process::id() {let _ = self.stream.shutdown(std::net::Shutdown::Both);}
    }
}
impl Deref for ClientConnection { type Target = UnixStream; fn deref(&self) -> &UnixStream { &self.stream } }
impl DerefMut for ClientConnection { fn deref_mut(&mut self) -> &mut UnixStream { &mut self.stream } }
impl Read for ClientConnection {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> { self.stream.read(bytes) }
}
impl Write for ClientConnection {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> { self.stream.write(bytes) }
    fn flush(&mut self) -> io::Result<()> { self.stream.flush() }
}
