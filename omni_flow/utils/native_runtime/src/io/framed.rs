//! Bounded newline-framed Unix exchanges. Domain validation remains with the SDK.
use std::{io, os::fd::AsRawFd, path::PathBuf, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}, time::{Duration, Instant}};
use tokio::{io::{AsyncReadExt, AsyncWriteExt}, net::UnixStream, sync::{OwnedSemaphorePermit, Semaphore}, time::timeout};
use crate::promise::Promise;

struct Connection { stream: UnixStream, pid: u32 }
impl Connection {
    fn idle_alive(&self) -> bool {
        let mut byte = 0u8;
        loop {
            let n = unsafe { libc::recv(self.stream.as_raw_fd(), (&mut byte as *mut u8).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
            if n >= 0 { return false; }
            match io::Error::last_os_error().kind() {
                io::ErrorKind::Interrupted => continue,
                io::ErrorKind::WouldBlock => return true,
                _ => return false,
            }
        }
    }
}
impl Drop for Connection {
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            unsafe { libc::shutdown(self.stream.as_raw_fd(), libc::SHUT_RDWR); }
        }
    }
}

/// A framing deadline bounds transport progress, not a declared operation's
/// execution time. Long operations have a separate bounded reply deadline.
/// Timeout means uncertain submission, never physical completion or safe replay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ReplyWait { FramingDeadline, OperationDeadline(Duration) }

pub struct Pool {
    path: PathBuf, pid: u32, max_frame: usize, framing_timeout: Duration,
    connections: Arc<Semaphore>, admission: Arc<Semaphore>,
    idle: Mutex<Vec<(Connection, Instant)>>, closed: AtomicBool,
}
/// Holds connection capacity until domain decoding validates the complete reply.
/// Invalid envelopes discard the connection; only explicit acceptance reuses it.
/// Cumulative boundaries from exchange admission start, in monotonic order.
/// Connection setup includes idle validation; it is not purely connect syscall time.
pub struct Response { pub bytes: Vec<u8>, pub admitted: Duration, pub dispatched: Duration, pub permitted: Duration, pub reused: bool, pub borrowed: Duration, pub written: Duration, pub received: Duration, lease: Lease }
impl Response { pub fn accept(&mut self) { self.lease.reusable = true; } }
struct Lease {
    pool: Arc<Pool>, connection: Option<Connection>, reusable: bool,
    _connection_slot: OwnedSemaphorePermit, _admission_slot: OwnedSemaphorePermit,
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(connection) = self.connection.take() {
            let mut idle = self.pool.idle.lock().unwrap();
            if self.reusable && !self.pool.closed.load(Ordering::Acquire) {
                idle.push((connection, Instant::now()));
            } else { drop(idle); drop(connection); }
        }
    }
}
#[derive(Debug)]
pub struct Closed;
impl std::fmt::Display for Closed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("native IO pool closed before submission") }
}
impl std::error::Error for Closed {}
fn closed() -> io::Error { io::Error::new(io::ErrorKind::BrokenPipe, Closed) }
fn elapsed(_: tokio::time::error::Elapsed) -> io::Error { io::Error::new(io::ErrorKind::TimedOut, "native RPC framing timeout; submission may be ambiguous") }
const MAX_IDLE_REUSE_TTL: Duration = crate::limits::FRAMED_POOL_MAX_IDLE_REUSE_TTL;

impl Pool {
    pub fn new(path: PathBuf, connections: usize, max_in_flight: usize, max_frame: usize, framing_timeout: Duration) -> io::Result<Arc<Self>> {
        if !path.is_absolute() || connections == 0 || max_in_flight < connections || max_frame == 0 || framing_timeout.is_zero() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "native IO pool bounds"));
        }
        Ok(Arc::new(Self { path, pid: std::process::id(), max_frame, framing_timeout,
            connections: Arc::new(Semaphore::new(connections)), admission: Arc::new(Semaphore::new(max_in_flight)),
            idle: Mutex::new(Vec::new()), closed: AtomicBool::new(false) }))
    }
    /// Admits before any IO. A full queue is explicitly NotSubmitted, never retried here.
    pub fn exchange(self: &Arc<Self>, frame: Vec<u8>) -> io::Result<Promise<io::Result<Response>>> {
        self.exchange_with_reply_wait(frame, ReplyWait::FramingDeadline)
    }
    /// A separate operation deadline includes admission-to-reply time. Connect,
    /// write and partial-frame progress retain their normal framing deadline.
    /// Dropping the observer retains submitted IO until reply, disconnect or
    /// deadline; the server remains the authority for physical resource drain.
    pub fn exchange_with_reply_wait(self: &Arc<Self>, frame: Vec<u8>, reply_wait: ReplyWait) -> io::Result<Promise<io::Result<Response>>> {
        self.validate_exchange(&frame,reply_wait)?;
        let started=Instant::now();
        let admission = self.admission.clone().try_acquire_owned().map_err(|e| match e {
            tokio::sync::TryAcquireError::Closed => closed(),
            tokio::sync::TryAcquireError::NoPermits => io::Error::new(io::ErrorKind::WouldBlock, "native IO admission full; not submitted"),
        })?;
        self.submit_exchange(frame,reply_wait,admission,started)
    }
    fn validate_exchange(&self,frame:&[u8],reply_wait:ReplyWait)->io::Result<()> {
        if matches!(reply_wait, ReplyWait::OperationDeadline(duration) if duration.is_zero()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "zero native operation reply deadline"));
        }
        if self.pid != std::process::id() { return Err(io::Error::other("native IO pool inherited across fork")); }
        if self.closed.load(Ordering::Acquire) { return Err(closed()); }
        if frame.len() > self.max_frame || frame.last() != Some(&b'\n') || frame[..frame.len()-1].contains(&b'\n') {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "native request frame bound/delimiter"));
        }
        Ok(())
    }
    /// Await bounded transport admission before submitting any bytes. A full
    /// pool is backpressure; dropping this waiter cannot submit a mutation.
    /// Once admitted, the same owned exchange survives observer cancellation.
    pub async fn exchange_async(self:&Arc<Self>,frame:Vec<u8>,reply_wait:ReplyWait)->io::Result<Promise<io::Result<Response>>> {
        self.validate_exchange(&frame,reply_wait)?;
        let started=Instant::now();
        let admission=match self.admission.clone().try_acquire_owned() {
            Ok(permit)=>permit,
            Err(tokio::sync::TryAcquireError::Closed)=>return Err(closed()),
            Err(tokio::sync::TryAcquireError::NoPermits)=>{
                let semaphore=self.admission.clone();
                let bound=match reply_wait {ReplyWait::FramingDeadline=>self.framing_timeout,ReplyWait::OperationDeadline(duration)=>duration};
                super::observe(async move {semaphore.acquire_owned().await},Some(bound)).await?
                    .ok_or_else(||io::Error::new(io::ErrorKind::WouldBlock,"native IO admission timed out; not submitted"))?
                    .map_err(|_|closed())?
            },
        };
        if self.closed.load(Ordering::Acquire) {return Err(closed());}
        self.submit_exchange(frame,reply_wait,admission,started)
    }
    /// Select capacity from protocol-compatible pools, preferring self when
    /// both are ready. Admission and connections retain their existing bounds.
    /// Only capacity acquisition races: one owned IO future submits one frame.
    /// Dropping an admitted observer never interrupts or replays that exchange.
    pub async fn exchange_either_async(self:&Arc<Self>,alternative:&Arc<Self>,frame:Vec<u8>,reply_wait:ReplyWait)
        ->io::Result<Promise<io::Result<Response>>> {
        if Arc::ptr_eq(self,alternative) {return self.exchange_async(frame,reply_wait).await;}
        self.validate_exchange(&frame,reply_wait)?;alternative.validate_exchange(&frame,reply_wait)?;
        let started=Instant::now();
        let attempt=|pool:&Arc<Self>|match pool.admission.clone().try_acquire_owned() {
            Ok(permit)=>Ok(Some(permit)),Err(tokio::sync::TryAcquireError::NoPermits)=>Ok(None),
            Err(tokio::sync::TryAcquireError::Closed)=>Err(closed()),
        };
        let admission=if let Some(permit)=attempt(self)? {permit}
            else if let Some(permit)=attempt(alternative)? {permit}
            else {
                let primary=self.admission.clone();let fallback=alternative.admission.clone();
                let bound=match reply_wait {ReplyWait::FramingDeadline=>self.framing_timeout.min(alternative.framing_timeout),
                    ReplyWait::OperationDeadline(duration)=>duration};
                super::observe(async move {
                    use std::{future::Future,task::Poll};
                    let mut first=std::pin::pin!(primary.acquire_owned());
                    let mut second=std::pin::pin!(fallback.acquire_owned());
                    std::future::poll_fn(|cx| {
                        if let Poll::Ready(permit)=first.as_mut().poll(cx) {return Poll::Ready(permit);}
                        second.as_mut().poll(cx)
                    }).await
                },Some(bound)).await?.ok_or_else(||io::Error::new(io::ErrorKind::WouldBlock,
                    "native IO admission timed out; not submitted"))?.map_err(|_|closed())?
            };
        if self.closed.load(Ordering::Acquire) || alternative.closed.load(Ordering::Acquire) {return Err(closed());}
        self.submit_exchange_in(frame,reply_wait,admission,started,Some(alternative.clone()))
    }
    fn submit_exchange(self:&Arc<Self>,frame:Vec<u8>,reply_wait:ReplyWait,admission:OwnedSemaphorePermit,started:Instant)->io::Result<Promise<io::Result<Response>>> {
        self.submit_exchange_in(frame,reply_wait,admission,started,None)
    }
    fn submit_exchange_in(self:&Arc<Self>,frame:Vec<u8>,reply_wait:ReplyWait,admission:OwnedSemaphorePermit,started:Instant,
        alternative:Option<Arc<Self>>)->io::Result<Promise<io::Result<Response>>> {
        let pool=self.clone();let admitted=started.elapsed();
        super::submit(async move {
            let operation=pool.perform(frame,admission,started,admitted,reply_wait,alternative);
            match reply_wait {
                ReplyWait::FramingDeadline => operation.await,
                ReplyWait::OperationDeadline(duration) => {
                    let deadline = tokio::time::Instant::from_std(started.checked_add(duration).ok_or_else(||
                        io::Error::new(io::ErrorKind::InvalidInput, "native operation deadline overflow"))?);
                    tokio::time::timeout_at(deadline, operation).await.map_err(|_| io::Error::new(
                        io::ErrorKind::TimedOut, "native RPC operation reply deadline; submission may be ambiguous; physical completion is not confirmed"))?
                }
            }
        })
    }
    async fn perform(self: Arc<Self>, frame: Vec<u8>, admission: OwnedSemaphorePermit, started: Instant, admitted: Duration, reply_wait: ReplyWait,
        alternative:Option<Arc<Self>>) -> io::Result<Response> {
        let dispatched=started.elapsed();
        let (pool,permit)=if let Some(alternative)=alternative {
            use std::{future::Future,task::Poll};
            let mut first=std::pin::pin!(self.connections.clone().acquire_owned());
            let mut second=std::pin::pin!(alternative.connections.clone().acquire_owned());
            std::future::poll_fn(|cx| {
                if let Poll::Ready(permit)=first.as_mut().poll(cx) {return Poll::Ready(permit.map(|permit|(self.clone(),permit)));}
                second.as_mut().poll(cx).map(|permit|permit.map(|permit|(alternative.clone(),permit)))
            }).await.map_err(|_|closed())?
        }else{let permit=self.connections.clone().acquire_owned().await.map_err(|_|closed())?;(self,permit)};
        let permitted=started.elapsed();
        if pool.closed.load(Ordering::Acquire) { return Err(closed()); }
        let idle_ttl = MAX_IDLE_REUSE_TTL.min(pool.framing_timeout / 4).max(Duration::from_millis(1));
        let connection = {
            let mut idle = pool.idle.lock().unwrap();
            let mut selected = None;
            while let Some((connection, since)) = idle.pop() {
                if since.elapsed() < idle_ttl && connection.idle_alive() {
                    selected = Some(connection);
                    break;
                }
                drop(connection);
            }
            selected
        };
        let reused=connection.is_some();
        let mut lease = Lease { pool: pool.clone(), connection, reusable: false,
            _connection_slot: permit, _admission_slot: admission };
        if lease.connection.is_none() {
            let stream = timeout(pool.framing_timeout, UnixStream::connect(&pool.path)).await.map_err(elapsed)??;
            lease.connection = Some(Connection { stream, pid: pool.pid });
        }
        let borrowed = started.elapsed();
        let stream = &mut lease.connection.as_mut().unwrap().stream;
        // No retry after any bytes might have reached the peer.
        timeout(pool.framing_timeout, stream.write_all(&frame)).await.map_err(elapsed)??;
        let written = started.elapsed();
        let mut response = Vec::new(); let mut bytes = [0u8; 8192];
        loop {
            let read = if response.is_empty() && matches!(reply_wait, ReplyWait::OperationDeadline(_)) {
                stream.read(&mut bytes).await
            } else { timeout(pool.framing_timeout, stream.read(&mut bytes)).await.map_err(elapsed)? };
            let n = match read {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                result => result?,
            };
            if n == 0 { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "native RPC reply unavailable; submission may be ambiguous")); }
            response.extend_from_slice(&bytes[..n]);
            if response.len() > pool.max_frame { return Err(io::Error::new(io::ErrorKind::InvalidData, "native response frame bound")); }
            if let Some(end) = bytes[..n].iter().position(|b| *b == b'\n') {
                if end+1 != n { return Err(io::Error::new(io::ErrorKind::InvalidData, "unsolicited native response bytes")); }
                break;
            }
        }
        Ok(Response { bytes: response, admitted, dispatched, permitted, reused, borrowed, written, received: started.elapsed(), lease })
    }
    pub fn idle_count(&self) -> usize { self.idle.lock().unwrap().len() }
    pub fn close(&self) {
        if self.pid != std::process::id() || self.closed.swap(true, Ordering::AcqRel) { return; }
        self.admission.close(); self.connections.close();
        let idle = std::mem::take(&mut *self.idle.lock().unwrap()); drop(idle);
    }
}
impl Drop for Pool { fn drop(&mut self) { self.close(); } }
