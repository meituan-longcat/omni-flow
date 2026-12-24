//! Native single-frame ZMQ endpoints on the shared readiness runtime.
//! Socket calls are serialized; no Python socket, polling thread or executor.
use std::{
    io,
    os::fd::{FromRawFd, OwnedFd},
    sync::Mutex,
};
pub struct Endpoint {
    pid: u32,
    send_only: bool,
    socket: Mutex<zmq::Socket>,
    ready: tokio::io::unix::AsyncFd<OwnedFd>,
    operation: super::AsyncMutex<()>,
}
fn error(e: zmq::Error) -> io::Error {
    io::Error::other(e.to_string())
}
impl Endpoint {
    /// Nonblocking lifecycle submission. Unlike send(), this never waits for a
    /// peer or a concurrent socket operation. WouldBlock means no frame was
    /// accepted; callers must not interpret it as a remote completion receipt.
    pub fn try_send(&self, bytes: &[u8]) -> io::Result<()> {
        if self.pid != crate::process::current_pid() {
            return Err(io::Error::other("ZMQ endpoint inherited across fork"));
        }
        if !self.send_only {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "cannot send on native PULL endpoint"));
        }
        let busy = || io::Error::from(io::ErrorKind::WouldBlock);
        let _serial = self.operation.try_lock().map_err(|_| busy())?;
        let socket = self.socket.lock().map_err(|_| io::Error::other("ZMQ socket poisoned"))?;
        match socket.send(bytes, zmq::DONTWAIT) {
            Ok(()) => Ok(()),
            Err(zmq::Error::EAGAIN) => Err(busy()),
            Err(e) => Err(error(e)),
        }
    }
    pub fn open(
        context: &zmq::Context,
        kind: zmq::SocketType,
        address: &str,
        bind: bool,
        capacity: i32,
    ) -> io::Result<Self> {
        if !matches!(kind, zmq::PUSH | zmq::PULL) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "native endpoint supports only unidirectional PUSH/PULL",
            ));
        }
        if capacity <= 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ZMQ capacity must be positive",
            ));
        }
        let socket = context.socket(kind).map_err(error)?;
        socket.set_linger(0).map_err(error)?;
        socket.set_sndhwm(capacity).map_err(error)?;
        socket.set_rcvhwm(capacity).map_err(error)?;
        if bind {
            socket.bind(address)
        } else {
            socket.connect(address)
        }
        .map_err(error)?;
        // Duplicate the notification descriptor; never close libzmq's own FD.
        let fd = unsafe { libc::fcntl(socket.get_fd().map_err(error)?, libc::F_DUPFD_CLOEXEC, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let ready = super::register_fd(unsafe { OwnedFd::from_raw_fd(fd) })?;
        Ok(Self {
            pid: crate::process::current_pid(),
            send_only: kind == zmq::PUSH,
            socket: Mutex::new(socket),
            ready,
            operation: super::AsyncMutex::new(()),
        })
    }
    pub async fn send(&self, bytes: &[u8]) -> io::Result<()> {
        if !self.send_only {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot send on native PULL endpoint",
            ));
        }
        if self.pid != crate::process::current_pid() {
            return Err(io::Error::other("ZMQ endpoint inherited across fork"));
        }
        let _serial = self.operation.lock().await;
        loop {
            {
                let socket = self.socket.lock().unwrap();
                match socket.send(bytes, zmq::DONTWAIT) {
                    Ok(()) => return Ok(()),
                    Err(zmq::Error::EAGAIN) => {}
                    Err(e) => return Err(error(e)),
                }
                // ZMQ FD is edge triggered; querying EVENTS rearms it.
                if socket.get_events().map_err(error)?.contains(zmq::POLLOUT) {
                    continue;
                }
            }
            self.ready.readable().await?.clear_ready();
        }
    }
    pub async fn receive(&self) -> io::Result<Vec<u8>> {
        if self.send_only {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot receive on native PUSH endpoint",
            ));
        }
        if self.pid != crate::process::current_pid() {
            return Err(io::Error::other("ZMQ endpoint inherited across fork"));
        }
        let _serial = self.operation.lock().await;
        loop {
            {
                let socket = self.socket.lock().unwrap();
                match socket.recv_bytes(zmq::DONTWAIT) {
                    Ok(bytes) => {
                        if socket.get_rcvmore().map_err(error)? {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "multipart scheduler frame",
                            ));
                        }
                        return Ok(bytes);
                    }
                    Err(zmq::Error::EAGAIN) => {}
                    Err(e) => return Err(error(e)),
                }
                if socket.get_events().map_err(error)?.contains(zmq::POLLIN) {
                    continue;
                }
            }
            self.ready.readable().await?.clear_ready();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplex_types_and_wrong_direction_are_rejected_before_waiting() {
        let context = zmq::Context::new();
        let address = format!("ipc:///tmp/omni-zmq-direction-{}", std::process::id());
        assert!(Endpoint::open(&context, zmq::DEALER, &address, true, 1).is_err());
        let sender = Endpoint::open(&context, zmq::PUSH, &address, true, 1).unwrap();
        assert_eq!(sender.try_send(b"no peer").unwrap_err().kind(), io::ErrorKind::WouldBlock);
        let receiver = Endpoint::open(&context, zmq::PULL, &address, false, 1).unwrap();
        assert_eq!(receiver.try_send(b"wrong direction").unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            crate::task::block_on(sender.receive()).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            crate::task::block_on(receiver.send(b"invalid"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        drop(receiver);
        drop(sender);
        let _ = std::fs::remove_file(address.trim_start_matches("ipc://"));
    }
}
