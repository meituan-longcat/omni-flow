use super::executor::Lane;
use crate::{protocol::Response, types::DataFlowError};
use std::{io::{Read, Write}, os::{fd::AsRawFd, unix::net::UnixStream}, time::{Duration, Instant}};

pub(super) enum Phase { Reading, Executing, Writing { bytes: Vec<u8>, offset: usize, close: bool } }
pub(super) struct Connection {
    stream: UnixStream, pub lane: Lane, pub phase: Phase,
    input: Vec<u8>, scanned: usize, end: Option<usize>, limit: usize, deadline: Instant,
    idle_keepalive: bool, handoff: bool, detached: bool, response_fds:Vec<std::fs::File>,
}
impl Connection {
    pub fn new(stream: UnixStream, lane: Lane, limit: usize, timeout: Duration) -> Self {
        Self { stream, lane, phase: Phase::Reading, input: Vec::new(), scanned: 0, end: None,
            limit, deadline: Instant::now() + timeout, idle_keepalive: false, handoff:false, detached:false, response_fds:Vec::new() }
    }
    pub fn producer_channel(&self)->std::io::Result<Option<UnixStream>> {
        if self.lane==Lane::Producer {self.stream.try_clone().map(Some)} else {Ok(None)}
    }
    pub fn complete(&mut self,bytes:Vec<u8>,timeout:Duration,handoff:bool) {
        self.handoff=handoff;
        self.respond(bytes,timeout,self.lane==Lane::Producer);
    }
    pub fn complete_native(&mut self,bytes:Vec<u8>,timeout:Duration,handoff:bool,fds:Vec<std::fs::File>) {
        self.response_fds=fds;self.complete(bytes,timeout,handoff);
    }
    pub fn reading(&self) -> bool { matches!(self.phase, Phase::Reading) }
    /// Admission-time refresh for EOF arriving after the poll snapshot. Never
    /// consume input or retire executing work, buffered frames, or an unsent
    /// response (a peer may half-close its writes and still expect its reply).
    pub fn idle_eof(&self) -> bool {
        if !self.reading() || !self.input.is_empty() { return false; }
        let mut byte = [0u8;1];
        let n = unsafe { libc::recv(self.stream.as_raw_fd(), byte.as_mut_ptr().cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
        n == 0 || (n < 0 && !matches!(std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted))
    }
    pub fn has_pending_input(&self) -> bool {
        if !self.reading() || !self.input.is_empty() { return false; }
        let mut byte = [0u8; 1];
        let n = unsafe { libc::recv(self.stream.as_raw_fd(), byte.as_mut_ptr().cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
        n > 0
    }
    pub fn deadline(&self) -> Option<Instant> { (!matches!(self.phase, Phase::Executing)).then_some(self.deadline) }
    pub fn expired(&self, now: Instant) -> bool { self.deadline().is_some_and(|d| d <= now) }
    pub fn pollfd(&self) -> libc::pollfd {
        let events = match self.phase { Phase::Reading => libc::POLLIN, Phase::Writing { .. } => libc::POLLOUT, Phase::Executing => 0 };
        // HUP is reported even with events=0. Do not spin on an abandoned
        // executing socket; retain its bounded slot until completion.
        libc::pollfd { fd: if events == 0 { -1 } else { self.stream.as_raw_fd() }, events, revents: 0 }
    }
    pub fn respond(&mut self, bytes: Vec<u8>, timeout: Duration, close: bool) {
        self.phase = Phase::Writing { bytes, offset: 0, close };
        self.deadline = Instant::now() + timeout;
    }
    fn reject_frame(&mut self, timeout: Duration) {
        let response = Response::error(&DataFlowError::Invalid("oversized or incomplete request frame".into()));
        let mut bytes = serde_json::to_vec(&response).expect("fixed error response"); bytes.push(b'\n');
        self.input.clear(); self.respond(bytes, timeout, true);
    }
    pub fn frame(&mut self, timeout: Duration) -> Option<Vec<u8>> {
        if !self.reading() { return None; }
        if self.end.is_none() {
            self.end = self.input[self.scanned..].iter().position(|b| *b == b'\n').map(|n| n + self.scanned + 1);
            self.scanned = self.input.len();
        }
        if self.end.is_some_and(|end| end > self.limit) || (self.end.is_none() && self.input.len() > self.limit) {
            self.reject_frame(timeout); return None;
        }
        let end = self.end.take()?;
        if self.lane==Lane::Producer && end!=self.input.len() {
            self.reject_frame(timeout);return None;
        }
        let tail = self.input.split_off(end);
        let frame = std::mem::replace(&mut self.input, tail); self.scanned = 0;
        self.phase = Phase::Executing; Some(frame)
    }
    pub fn read(&mut self, timeout: Duration) -> bool {
        let mut bytes = [0; 8192];
        let capacity = bytes.len().min(self.limit + 1 - self.input.len());
        match self.stream.read(&mut bytes[..capacity]) {
            Ok(0) => {
                if self.input.is_empty() { false } else { self.reject_frame(timeout); true }
            }
            Ok(n) => {
                if self.idle_keepalive && self.input.is_empty() && n > 0 {
                    self.idle_keepalive = false;
                    self.deadline = Instant::now() + timeout;
                }
                self.input.extend_from_slice(&bytes[..n]);
                true
            }
            Err(e) => matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
        }
    }
    pub fn write(&mut self, timeout: Duration) -> bool {
        let Phase::Writing { bytes, offset, close } = &mut self.phase else { return true; };
        let end = bytes.len().min(offset.saturating_add(65536));
        let fd_batch = self.response_fds.len().min(crate::sdk::ancillary::MAX_FDS_PER_MESSAGE);
        let more_fds_after = self.response_fds.len() > fd_batch;
        let slice_end = if more_fds_after { (*offset + 1).min(end) } else { end };
        let sent=if fd_batch > 0 {
            crate::sdk::ancillary::send(&self.stream,&bytes[*offset..slice_end],&self.response_fds[..fd_batch].iter().map(AsRawFd::as_raw_fd).collect::<Vec<_>>())
        } else {self.stream.write(&bytes[*offset..end])};
        match sent {
            Ok(0) => false,
            Ok(n) => {
                if fd_batch > 0 {
                    self.response_fds.drain(..fd_batch);
                }
                *offset += n;
                if *offset == bytes.len() {
                    if *close { self.detached=self.handoff; return false; }
                    self.phase = Phase::Reading; self.idle_keepalive = true; self.deadline = Instant::now() + timeout;
                }
                true
            }
            Err(e) => matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // Closing this descriptor alone would leave the exported native clone
        // alive after a failed/partial handshake. Successful handoff owns it.
        if self.lane==Lane::Producer && !self.detached {
            let _=self.stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn producer_handoff_requires_a_fully_written_successful_descriptor() {
        for mode in ["success","rejected","partial","executing"] {
            let (stream,mut client)=UnixStream::pair().unwrap();stream.set_nonblocking(true).unwrap();
            let timeout=Duration::from_secs(1);
            let mut connection=Connection::new(stream,Lane::Producer,64,timeout);
            let mut native=connection.producer_channel().unwrap().unwrap();
            client.write_all(b"{}\n").unwrap();assert!(connection.read(timeout));assert!(connection.frame(timeout).is_some());
            if mode!="executing" {
                connection.complete(if mode=="partial" {vec![b'x';8*1024*1024]} else {b"ok\n".to_vec()},timeout,mode!="rejected");
                assert_eq!(connection.write(timeout),mode=="partial");
            }
            drop(connection);
            if mode=="success" {
                let mut reply=[0;3];client.read_exact(&mut reply).unwrap();assert_eq!(&reply,b"ok\n");
                client.write_all(b"R").unwrap();let mut event=[0;1];native.read_exact(&mut event).unwrap();assert_eq!(&event,b"R");
            } else {
                assert_eq!(native.read(&mut [0;1]).unwrap(),0,"{mode} must shut down the exported clone too");
            }
        }
    }

    #[test]
    fn producer_cannot_pipeline_event_bytes_before_descriptor_handoff() {
        let (stream,mut client)=UnixStream::pair().unwrap();stream.set_nonblocking(true).unwrap();
        let timeout=Duration::from_secs(1);let mut connection=Connection::new(stream,Lane::Producer,64,timeout);
        client.write_all(b"{}\nR").unwrap();assert!(connection.read(timeout));assert!(connection.frame(timeout).is_none());
        assert!(matches!(connection.phase,Phase::Writing {close:true,..}));
    }

    #[test]
    fn admission_probe_preserves_unread_and_buffered_frames_execution_and_half_closed_response() {
        let (server, mut client) = UnixStream::pair().unwrap(); server.set_nonblocking(true).unwrap();
        let timeout = Duration::from_secs(1);
        let mut c = Connection::new(server,Lane::Data,64,timeout);
        assert!(!c.idle_eof());
        client.write_all(b"{}\n").unwrap(); client.shutdown(std::net::Shutdown::Write).unwrap();
        assert!(!c.idle_eof()); // peek must not consume this valid request
        assert!(c.read(timeout)); assert!(!c.idle_eof()); // buffered but not executed
        assert_eq!(c.frame(timeout).unwrap(),b"{}\n"); assert!(!c.idle_eof());
        c.respond(b"ok\n".to_vec(),timeout,false); assert!(!c.idle_eof());
        assert!(c.write(timeout)); let mut response = [0;3]; client.read_exact(&mut response).unwrap();
        assert_eq!(&response,b"ok\n"); assert!(c.idle_eof());
    }

    #[test]
    fn fragmented_input_keeps_absolute_deadline_but_executing_work_has_none() {
        let (server, mut client) = UnixStream::pair().unwrap(); server.set_nonblocking(true).unwrap();
        let timeout = Duration::from_millis(100);
        let mut c = Connection::new(server, Lane::Data, 32, timeout);
        let deadline = c.deadline().unwrap();
        client.write_all(b"{").unwrap(); assert!(c.read(timeout)); assert!(c.frame(timeout).is_none());
        assert_eq!(c.deadline(), Some(deadline));
        assert!(c.expired(deadline), "receiving an incomplete frame does not extend its absolute deadline");
        client.write_all(b"}\n").unwrap(); assert!(c.read(timeout)); assert_eq!(c.frame(timeout).unwrap(), b"{}\n");
        assert_eq!(c.deadline(), None); assert!(!c.expired(deadline + Duration::from_secs(100)));
        drop(client);
        assert_eq!(c.pollfd().fd, -1, "executing HUP must not spin or cancel the owner");
    }

    #[test]
    fn slow_response_keeps_absolute_deadline_and_retains_only_one_pending_frame() {
        let (server, mut client) = UnixStream::pair().unwrap(); server.set_nonblocking(true).unwrap();
        let timeout = Duration::from_secs(1);
        let mut c = Connection::new(server, Lane::Data, 64, timeout);
        client.write_all(b"{}\n[]\n").unwrap(); assert!(c.read(timeout));
        assert_eq!(c.frame(timeout).unwrap(), b"{}\n");
        c.respond(vec![b'x';8*1024*1024], timeout, false); let deadline = c.deadline().unwrap();
        for _ in 0..32 { assert!(c.write(timeout)); }
        assert!(matches!(c.phase, Phase::Writing { offset, .. } if offset > 0 && offset < 8*1024*1024));
        assert_eq!(c.deadline(), Some(deadline)); assert_eq!(c.input, b"[]\n");
        assert!(c.frame(timeout).is_none());
        assert!(c.expired(deadline + Duration::from_millis(1)));
    }

    #[test]
    fn keepalive_pending_input_refreshes_framing_deadline_at_idle_boundary() {
        let (server, mut client) = UnixStream::pair().unwrap(); server.set_nonblocking(true).unwrap();
        let timeout = Duration::from_millis(50);
        let mut c = Connection::new(server, Lane::Data, 64, timeout);
        client.write_all(b"{}\n").unwrap(); assert!(c.read(timeout)); assert_eq!(c.frame(timeout).unwrap(), b"{}\n");
        c.respond(b"ok\n".to_vec(), timeout, false); assert!(c.write(timeout));
        let mut reply = [0; 3]; client.read_exact(&mut reply).unwrap(); assert_eq!(&reply, b"ok\n");
        let idle_deadline = c.deadline().unwrap();
        assert!(!c.has_pending_input());
        client.write_all(b"{\"second\":1}\n").unwrap();
        assert!(c.has_pending_input());
        assert!(c.read(timeout));
        assert!(c.deadline().unwrap() >= idle_deadline);
        assert_eq!(c.frame(timeout).unwrap(), b"{\"second\":1}\n");
    }
}
