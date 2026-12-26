//! Owned TCP readiness for native control protocols. Framing interpretation and
//! resource completion belong to callers; socket EOF is never a physical ACK.
use std::{future::{Future,poll_fn},task::Poll,io,net::{SocketAddr,TcpStream as StdStream,TcpListener as StdListener},sync::{Arc,atomic::{AtomicBool,Ordering}},time::Duration};
#[cfg(unix)]
use std::os::fd::AsRawFd;
use tokio::{io::{AsyncReadExt,AsyncWriteExt},net::{TcpStream,TcpListener},sync::Notify};

pub use crate::limits::{
    DEFAULT_KEEPALIVE_COUNT, DEFAULT_KEEPALIVE_IDLE_SECS, DEFAULT_KEEPALIVE_INTERVAL_SECS,
    DEFAULT_TCP_USER_TIMEOUT_MS,
};

/// Enable bounded OS TCP keepalive and user timeout so silent peer hangs or
/// network blackholes surface as socket errors instead of pinning resources for
/// the multi-hour kernel default.
pub fn configure_keepalive(
    stream: &StdStream,
    idle_secs: u32,
    interval_secs: u32,
    count: u32,
    user_timeout_ms: u32,
) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let fd = stream.as_raw_fd();
        let enable: libc::c_int = 1;
        let idle = idle_secs.max(1) as libc::c_int;
        let interval = interval_secs.max(1) as libc::c_int;
        let cnt = count.max(1) as libc::c_int;
        let user_ms = user_timeout_ms.max(1000) as libc::c_uint;
        unsafe {
            if libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_KEEPALIVE,
                (&enable as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            ) != 0
            {
                return Err(io::Error::last_os_error());
            }
            let _ = libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_KEEPIDLE,
                (&idle as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_KEEPINTVL,
                (&interval as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_KEEPCNT,
                (&cnt as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_USER_TIMEOUT,
                (&user_ms as *const libc::c_uint).cast(),
                std::mem::size_of::<libc::c_uint>() as libc::socklen_t,
            );
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (stream, idle_secs, interval_secs, count, user_timeout_ms);
        Ok(())
    }
}

/// Non-blocking peek detecting whether the remote peer has already closed
/// (EOF/FIN) or reset this TCP connection before an irreversible export.
pub fn is_peer_closed(stream: &StdStream) -> bool {
    #[cfg(unix)]
    {
        let mut byte = 0u8;
        let n = unsafe {
            libc::recv(
                stream.as_raw_fd(),
                (&mut byte as *mut u8).cast(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if n == 0 {
            return true;
        }
        if n < 0 {
            let err = io::Error::last_os_error();
            return !matches!(
                err.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            );
        }
        false
    }
    #[cfg(not(unix))]
    {
        let _ = stream;
        false
    }
}
fn stopped()->io::Error {io::Error::new(io::ErrorKind::BrokenPipe,"native TCP runtime stopped")}
fn deadline()->io::Error {io::Error::new(io::ErrorKind::TimedOut,"native TCP deadline")}
fn bounds(timeout:Duration)->io::Result<()> {
    if timeout.is_zero() {Err(io::Error::new(io::ErrorKind::InvalidInput,"native TCP deadline must be positive"))} else {Ok(())}
}
#[derive(Clone)]
pub struct Listener(Arc<ListenerState>);
struct ListenerState {listener:TcpListener,closed:AtomicBool,wake:Notify}
impl Listener {
    /// Startup-only registration; requests use accept's native Future.
    pub fn from_std(listener:StdListener)->io::Result<Self> {
        listener.set_nonblocking(true)?;
        super::submit(async move {Ok(Self(Arc::new(ListenerState {listener:TcpListener::from_std(listener)?,closed:AtomicBool::new(false),wake:Notify::new()})))})?
            .blocking_wait().ok_or_else(stopped)?
    }
    pub fn close(&self) {self.0.closed.store(true,Ordering::Release);self.0.wake.notify_waiters();}
    pub async fn accept(&self)->io::Result<Option<(StdStream,SocketAddr)>> {
        let state=self.0.clone();
        super::submit(async move {
            let mut notified=std::pin::pin!(state.wake.notified());notified.as_mut().enable();
            if state.closed.load(Ordering::Acquire) {return Ok(None);}
            let mut accept=std::pin::pin!(state.listener.accept());
            poll_fn(|cx| {
                if notified.as_mut().poll(cx).is_ready() {return Poll::Ready(Ok(None));}
                match accept.as_mut().poll(cx) {
                    Poll::Pending=>Poll::Pending,
                    Poll::Ready(result)=>Poll::Ready(result.and_then(|(stream,peer)|Ok(Some((stream.into_std()?,peer))))),
                }
            }).await
        })?.await.ok_or_else(stopped)?
    }
}
pub async fn connect(address:SocketAddr,timeout:Duration)->io::Result<StdStream> {
    bounds(timeout)?;
    super::submit(async move {
        let stream = tokio::time::timeout(timeout,TcpStream::connect(address)).await.map_err(|_|deadline())?.and_then(TcpStream::into_std)?;
        let _ = configure_keepalive(
            &stream,
            DEFAULT_KEEPALIVE_IDLE_SECS,
            DEFAULT_KEEPALIVE_INTERVAL_SECS,
            DEFAULT_KEEPALIVE_COUNT,
            DEFAULT_TCP_USER_TIMEOUT_MS,
        );
        Ok(stream)
    })?.await.ok_or_else(stopped)?
}
pub async fn write_owned(stream:StdStream,bytes:Vec<u8>,timeout:Duration)->io::Result<()> {
    bounds(timeout)?;
    super::submit(async move {
        stream.set_nonblocking(true)?;let mut stream=TcpStream::from_std(stream)?;
        tokio::time::timeout(timeout,stream.write_all(&bytes)).await.map_err(|_|deadline())?
    })?.await.ok_or_else(stopped)?
}
async fn read_line_frame(stream: &mut TcpStream, max_bytes: usize) -> io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    let mut small = [0u8; 4096];
    let mut large: Option<Vec<u8>> = None;
    loop {
        let buffer: &mut [u8] = match large.as_mut() {
            Some(buf) => buf.as_mut_slice(),
            None => &mut small[..max_bytes.min(4096)],
        };
        let count = stream.peek(buffer).await?;
        if count == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "native TCP frame EOF"));
        }
        let end = buffer[..count].iter().position(|byte| *byte == b'\n');
        let consumed = end.map_or(count, |pos| pos + 1);
        if frame.len().checked_add(consumed).is_none_or(|bytes| bytes > max_bytes) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "native TCP frame bound"));
        }
        stream.read_exact(&mut buffer[..consumed]).await?;
        frame.extend_from_slice(&buffer[..consumed]);
        if end.is_some() {
            return Ok(frame);
        }
        if large.is_none() && max_bytes > 4096 {
            large = Some(vec![0u8; max_bytes.min(65536)]);
        }
    }
}

/// Bounded newline framing only. JSON/authentication stays on the caller's Task,
/// outside the shared readiness workers. Consume exactly one frame, leaving
/// subsequent protocol ACK/fence bytes on the same owned socket.
pub async fn read_frame_owned(stream:StdStream,max_bytes:usize,timeout:Duration)->io::Result<Vec<u8>> {
    bounds(timeout)?;
    if max_bytes==0 {return Err(io::Error::new(io::ErrorKind::InvalidInput,"native TCP frame bound"));}
    super::submit(async move {
        stream.set_nonblocking(true)?;let mut stream=TcpStream::from_std(stream)?;
        tokio::time::timeout(timeout, read_line_frame(&mut stream, max_bytes))
            .await
            .map_err(|_| deadline())?
    })?.await.ok_or_else(stopped)?
}
pub async fn read_frame_owned_interruptible(
    stream:StdStream,max_bytes:usize,timeout:Duration,
    closing:Arc<AtomicBool>,wake:Arc<super::Notify>,
)->io::Result<Option<Vec<u8>>> {
    bounds(timeout)?;
    if max_bytes==0 {return Err(io::Error::new(io::ErrorKind::InvalidInput,"native TCP frame bound"));}
    super::submit(async move {
        stream.set_nonblocking(true)?;let mut stream=TcpStream::from_std(stream)?;
        let mut closed=std::pin::pin!(wake.notified());closed.as_mut().enable();
        if closing.load(Ordering::Acquire) {return Ok(None);}
        let read_op=async move {
            read_line_frame(&mut stream, max_bytes).await.map(Some)
        };
        let mut timed=std::pin::pin!(tokio::time::timeout(timeout,read_op));
        poll_fn(|cx| {
            if closing.load(Ordering::Acquire) || closed.as_mut().poll(cx).is_ready() {
                return Poll::Ready(Ok(None));
            }
            match timed.as_mut().poll(cx) {
                Poll::Pending=>Poll::Pending,
                Poll::Ready(Ok(res))=>Poll::Ready(res),
                Poll::Ready(Err(_))=>Poll::Ready(Err(deadline())),
            }
        }).await
    })?.await.ok_or_else(stopped)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::{Read,Write},sync::{mpsc,atomic::AtomicUsize}};
    #[test]
    fn c32_pending_handshakes_leave_native_workers_available_and_survive_observer_drop() {
        let socket=StdListener::bind("127.0.0.1:0").unwrap();let address=socket.local_addr().unwrap();
        let (entered_tx,entered)=mpsc::channel();let (release_tx,release)=mpsc::channel();
        let peer=std::thread::spawn(move || {
            let mut streams=Vec::new();
            for _ in 0..32 {
                let (mut stream,_)=socket.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut query=[0];stream.read_exact(&mut query).unwrap();assert_eq!(query,[b'Q']);streams.push(stream);
            }
            entered_tx.send(()).unwrap();release.recv_timeout(Duration::from_secs(5)).unwrap();
            for mut stream in streams {stream.write_all(b"ready\n").unwrap();}
        });
        let count=Arc::new(AtomicUsize::new(0));let mut futures=Vec::new();
        for _ in 0..32 {
            let count=count.clone();
            futures.push(super::super::submit(async move {
                let stream=connect(address,Duration::from_secs(5)).await.unwrap();
                write_owned(stream.try_clone().unwrap(),vec![b'Q'],Duration::from_secs(5)).await.unwrap();
                assert_eq!(read_frame_owned(stream,128,Duration::from_secs(5)).await.unwrap(),b"ready\n");
                count.fetch_add(1,Ordering::SeqCst);
            }).unwrap());
        }
        entered.recv_timeout(Duration::from_secs(5)).unwrap();assert_eq!(count.load(Ordering::SeqCst),0);
        assert_eq!(super::super::submit(async {42}).unwrap().blocking_wait(),Some(42));
        drop(futures.pop());release_tx.send(()).unwrap();
        for future in futures {assert_eq!(future.blocking_wait(),Some(()));}
        peer.join().unwrap();let deadline=std::time::Instant::now()+Duration::from_secs(5);
        while count.load(Ordering::SeqCst)!=32 {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
    }
    #[test]
    fn accept_close_wakes_pending_observation_without_a_timer_or_worker_join() {
        let listener=Listener::from_std(StdListener::bind("127.0.0.1:0").unwrap()).unwrap();
        let owner=listener.clone();let future=super::super::submit(async move {owner.accept().await}).unwrap();
        listener.close();assert!(future.blocking_wait().unwrap().unwrap().is_none());
    }
    #[test]
    fn coalesced_frame_leaves_physical_ack_on_original_socket() {
        let socket=StdListener::bind("127.0.0.1:0").unwrap();let address=socket.local_addr().unwrap();
        let peer=std::thread::spawn(move || {let (mut stream,_)=socket.accept().unwrap();stream.write_all(b"ready\nD").unwrap();});
        crate::task::block_on(async {
            let mut stream=connect(address,Duration::from_secs(1)).await.unwrap();
            assert_eq!(read_frame_owned(stream.try_clone().unwrap(),32,Duration::from_secs(1)).await.unwrap(),b"ready\n");
            let mut ack=[0];stream.read_exact(&mut ack).unwrap();assert_eq!(ack,[b'D']);
        });peer.join().unwrap();
    }
    #[test]
    fn frame_eof_size_and_timeout_never_fabricate_a_complete_response() {
        for (payload,max_bytes) in [(b"".as_slice(),8),(b"123456789\n".as_slice(),8)] {
            let socket=StdListener::bind("127.0.0.1:0").unwrap();let address=socket.local_addr().unwrap();
            let payload=payload.to_vec();let peer=std::thread::spawn(move || {let (mut stream,_)=socket.accept().unwrap();stream.write_all(&payload).unwrap();});
            crate::task::block_on(async {let stream=connect(address,Duration::from_secs(1)).await.unwrap();assert!(read_frame_owned(stream,max_bytes,Duration::from_secs(1)).await.is_err());});
            peer.join().unwrap();
        }
        let socket=StdListener::bind("127.0.0.1:0").unwrap();let address=socket.local_addr().unwrap();
        let (release_tx,release)=mpsc::channel();let peer=std::thread::spawn(move || {let (_stream,_)=socket.accept().unwrap();release.recv_timeout(Duration::from_secs(5)).unwrap();});
        crate::task::block_on(async {let stream=connect(address,Duration::from_secs(1)).await.unwrap();
            assert_eq!(read_frame_owned(stream,8,Duration::from_millis(20)).await.unwrap_err().kind(),io::ErrorKind::TimedOut);});
        release_tx.send(()).unwrap();peer.join().unwrap();
    }
    #[test]
    fn keepalive_and_peer_closed_detect_closed_socket_without_false_positive() {
        let socket = StdListener::bind("127.0.0.1:0").unwrap();
        let address = socket.local_addr().unwrap();
        let client = StdStream::connect(address).unwrap();
        let (server, _) = socket.accept().unwrap();
        configure_keepalive(
            &server,
            DEFAULT_KEEPALIVE_IDLE_SECS,
            DEFAULT_KEEPALIVE_INTERVAL_SECS,
            DEFAULT_KEEPALIVE_COUNT,
            DEFAULT_TCP_USER_TIMEOUT_MS,
        )
        .unwrap();
        assert!(!is_peer_closed(&server), "open peer socket must not report closed");
        drop(client);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !is_peer_closed(&server) {
            assert!(std::time::Instant::now() < deadline, "peer close was not detected");
            std::thread::yield_now();
        }
    }
    #[test]
    fn read_frame_owned_handles_small_and_large_frames_preserving_trailing_bytes() {
        let socket = StdListener::bind("127.0.0.1:0").unwrap();
        let address = socket.local_addr().unwrap();
        let large_body = vec![b'x'; 12_000];
        let mut payload = Vec::with_capacity(large_body.len() + 64);
        payload.extend_from_slice(b"small-ok\n");
        payload.extend_from_slice(&large_body);
        payload.push(b'\n');
        payload.push(b'D');
        let peer = std::thread::spawn(move || {
            let (mut stream, _) = socket.accept().unwrap();
            stream.write_all(&payload).unwrap();
        });
        crate::task::block_on(async {
            let mut stream = connect(address, Duration::from_secs(2)).await.unwrap();
            let first = read_frame_owned(stream.try_clone().unwrap(), 65_536, Duration::from_secs(2))
                .await
                .unwrap();
            assert_eq!(first, b"small-ok\n");
            let second = read_frame_owned(stream.try_clone().unwrap(), 65_536, Duration::from_secs(2))
                .await
                .unwrap();
            assert_eq!(second.len(), large_body.len() + 1);
            assert_eq!(&second[..large_body.len()], large_body.as_slice());
            assert_eq!(second.last(), Some(&b'\n'));
            let mut tail = [0u8; 1];
            stream.read_exact(&mut tail).unwrap();
            assert_eq!(&tail, b"D");
        });
        peer.join().unwrap();
    }
}
