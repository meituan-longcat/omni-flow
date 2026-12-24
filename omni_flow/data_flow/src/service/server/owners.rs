//! A dedicated liveness socket owns exactly one scheduler owner. No RPC worker,
//! heartbeat timer, reattach, or request timeout. The only deadline bounds the
//! greeting write; after delivery, EOF or the creator's process exit closes it.
use super::*;
use crate::global_param::transfers::OwnerToken;
use std::io::Write;
use std::os::fd::{FromRawFd,OwnedFd};

struct Session<H: Handler> {
    stream: UnixStream, owner: OwnerToken, handler: Arc<H>,
    greeting: Vec<u8>, sent: usize, deadline: Instant,
    process:OwnedFd,
}
impl<H: Handler> Session<H> {
    fn new(stream: UnixStream, handler: Arc<H>, timeout: Duration) -> Result<Self> {
        let mut peer:libc::ucred=unsafe {std::mem::zeroed()};
        let mut length=std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        if unsafe {libc::getsockopt(stream.as_raw_fd(),libc::SOL_SOCKET,libc::SO_PEERCRED,
            (&mut peer as *mut libc::ucred).cast(),&mut length)}!=0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let fd=unsafe {libc::syscall(libc::SYS_pidfd_open,peer.pid,0)};
        if fd<0 {return Err(std::io::Error::last_os_error().into());}
        let process=unsafe {OwnedFd::from_raw_fd(fd as i32)};
        let owner = handler.open_owner()?;
        // Establish the guard before response construction/delivery: even a
        // lost greeting closes the allocated owner when the socket disappears.
        let mut session = Self { stream, owner, handler, greeting: Vec::new(), sent: 0,
            deadline: Instant::now() + timeout,process };
        session.greeting = serde_json::to_vec(&crate::protocol::Response::ok(serde_json::json!({"owner":owner,"endpoint":session.handler.endpoint(),"wire_revision":crate::protocol::SERVICE_WIRE_REVISION})))?;
        session.greeting.push(b'\n'); Ok(session)
    }
    fn writing(&self) -> bool { self.sent < self.greeting.len() }
    fn ready(&mut self, events: i16) -> bool {
        if events & (libc::POLLERR | libc::POLLNVAL | libc::POLLHUP) != 0 {
            return false;
        }
        if events & libc::POLLIN != 0 {
            // This is a one-way greeting/liveness protocol. Incoming RPC bytes
            // are not buffered or dispatched; peer write-half shutdown closes.
            match self.stream.read(&mut [0u8; 1]) {
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => (),
                _ => return false,
            }
        }
        if self.writing() && events & libc::POLLOUT != 0 {
            match self.stream.write(&self.greeting[self.sent..]) {
                Ok(0) => return false,
                Ok(n) => self.sent += n,
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => (),
                Err(_) => return false,
            }
        }
        true
    }
}
impl<H: Handler> Drop for Session<H> {
    fn drop(&mut self) {
        // Same-MM issued identity; close is idempotent and performs no IO. A
        // closed socket never releases outstanding DMA pins or quarantine.
        let _ = self.handler.close_owner(self.owner);
    }
}

pub(super) struct Owners<H: Handler> {
    listener: UnixListener, handler: Arc<H>, sessions: Vec<Session<H>>, limit: usize, timeout: Duration,
}
impl<H: Handler> Owners<H> {
    pub fn new(listener: UnixListener, handler: Arc<H>, config: &ServiceConfig) -> Self {
        Self { listener, handler, sessions: Vec::new(), limit: config.max_owner_connections,
            timeout: Duration::from_millis(config.io_timeout_ms) }
    }
    pub fn maintain(&mut self, now: Instant, stopping: bool) {
        self.sessions.retain(|session| !stopping && !(session.writing() && session.deadline <= now));
    }
    pub fn deadline(&self) -> Option<Instant> {
        self.sessions.iter().filter(|s| s.writing()).map(|s| s.deadline).min()
    }
    pub fn pollfds(&self, stopping: bool) -> Vec<libc::pollfd> {
        let mut fds = vec![libc::pollfd { fd: if stopping { -1 } else { self.listener.as_raw_fd() }, events: libc::POLLIN, revents: 0 }];
        for session in &self.sessions {
            fds.push(libc::pollfd {fd:session.stream.as_raw_fd(),events:libc::POLLIN | if session.writing() {libc::POLLOUT} else {0},revents:0});
            fds.push(libc::pollfd {fd:session.process.as_raw_fd(),events:libc::POLLIN,revents:0});
        }
        fds
    }
    pub fn ready(&mut self, fds: &[libc::pollfd], stopping: bool) {
        let mut index = 1;
        self.sessions.retain_mut(|session| {
            let live=fds[index+1].revents==0 && session.ready(fds[index].revents);
            index+=2;live
        });
        if stopping || fds[0].revents & libc::POLLIN == 0 { return; }
        // Reap EOF before capacity checks; one bounded accept wave per turn.
        for _ in 0..32 {
            let Ok((stream, _)) = self.listener.accept() else { break; };
            // A peer may close after poll captured readiness, then immediately
            // reconnect. Refresh observable EOF before rejecting against stale
            // occupancy. All streams are nonblocking; no wait or over-admission.
            if self.sessions.len() >= self.limit { self.sessions.retain_mut(|s| s.ready(libc::POLLIN)); }
            if self.sessions.len() >= self.limit || stream.set_nonblocking(true).is_err() {
                continue;
            }
            if let Ok(session) = Session::new(stream, self.handler.clone(), self.timeout) { self.sessions.push(session); }
        }
    }
}
