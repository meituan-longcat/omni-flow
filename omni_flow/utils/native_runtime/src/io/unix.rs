//! Owned Unix handshakes for native descriptor protocols. Framing/FD validation
//! belongs to the caller; readiness only means a nonblocking syscall may proceed.
use std::{io, os::fd::{AsRawFd, BorrowedFd}, os::unix::net::UnixStream as StdStream,
    path::PathBuf, time::Duration};
use tokio::{io::{AsyncWriteExt, Interest}, net::UnixStream};

/// Finish an already connected protocol write. The owned socket and bytes stay
/// alive after observer cancellation; an error is never retried implicitly.
pub async fn write_owned(stream:StdStream, bytes:Vec<u8>, deadline:Duration)->io::Result<()> {
    if bytes.is_empty() || bytes.len()>crate::DEFAULT_MAX_FRAME_BYTES || deadline.is_zero() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,"native write bounds"));
    }
    // Most completion frames fit immediately. A real nonblocking send avoids
    // scheduling an IO task for that case, without changing socket flags on a
    // descriptor that may be shared with the grant owner.
    let mut offset=0;
    while offset<bytes.len() {
        let written=unsafe {libc::send(stream.as_raw_fd(),bytes[offset..].as_ptr().cast(),
            bytes.len()-offset,libc::MSG_DONTWAIT|libc::MSG_NOSIGNAL)};
        if written>0 {offset+=written as usize;continue;}
        if written==0 {return Err(io::ErrorKind::WriteZero.into());}
        let error=io::Error::last_os_error();
        match error.kind() {
            io::ErrorKind::Interrupted=>continue,
            io::ErrorKind::WouldBlock=>break,
            _=>return Err(error),
        }
    }
    if offset==bytes.len() {return Ok(());}
    let completed=super::submit(async move {
        stream.set_nonblocking(true)?;
        let mut stream=UnixStream::from_std(stream)?;
        tokio::time::timeout(deadline,stream.write_all(&bytes[offset..])).await
            .map_err(|_|io::Error::new(io::ErrorKind::TimedOut,"native write deadline"))?
    })?;
    completed.await.ok_or_else(||io::Error::new(io::ErrorKind::BrokenPipe,"native write runtime stopped"))?
}

/// Send once, then receive a protocol-defined response without a blocking worker.
/// `receive` must return WouldBlock only after a real syscall, and Some only for
/// a complete response (including protocol errors represented in T). Accepted
/// handshakes survive observer cancellation; dropping an undelivered channel
/// closes it without claiming completion of any resource exposed by the peer.
/// The returned blocking channel belongs to the caller's physical grant fence.
pub async fn handshake<T, F>(path:PathBuf, frame:Vec<u8>, deadline:Duration, mut receive:F)
    ->io::Result<(StdStream,T)>
where T:Send+'static, F:for<'fd> FnMut(BorrowedFd<'fd>)->io::Result<Option<T>>+Send+'static {
    if frame.is_empty() || frame.len()>crate::DEFAULT_MAX_FRAME_BYTES || deadline.is_zero() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,"native handshake bounds"));
    }
    let completed=super::submit(async move {
        tokio::time::timeout(deadline,async move {
            let mut stream=UnixStream::connect(path).await?;
            stream.write_all(&frame).await?;
            loop {
                let result=stream.async_io(Interest::READABLE,|| {
                    // The borrowed FD cannot outlive this callback or the stream.
                    let fd=unsafe {BorrowedFd::borrow_raw(stream.as_raw_fd())};
                    receive(fd)
                }).await;
                match result {
                    Err(error) if error.kind()==io::ErrorKind::Interrupted=>continue,
                    Err(error)=>return Err(error),
                    Ok(None)=>continue,
                    Ok(Some(value))=>{
                        let stream=stream.into_std()?;
                        stream.set_nonblocking(false)?;
                        return Ok((stream,value));
                    },
                }
            }
        }).await.map_err(|_|io::Error::new(io::ErrorKind::TimedOut,"native handshake deadline"))?
    })?;
    completed.await.ok_or_else(||io::Error::new(io::ErrorKind::BrokenPipe,"native handshake runtime stopped"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::{Read,Write}, os::unix::net::UnixListener, sync::{Arc,mpsc,atomic::{AtomicUsize,Ordering}}};
    static NEXT:AtomicUsize=AtomicUsize::new(0);
    #[test]
    fn c32_handshakes_wait_without_occupying_io_workers_and_survive_observer_drop() {
        let path=std::env::temp_dir().join(format!("bridge-handshake-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        let listener=UnixListener::bind(&path).unwrap();
        let (entered_tx,entered)=mpsc::channel();let (release_tx,release)=mpsc::channel();
        let server=std::thread::spawn(move || {
            let mut channels=Vec::new();
            for _ in 0..32 {
                let (mut stream,_)=listener.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut byte=[0];stream.read_exact(&mut byte).unwrap();assert_eq!(byte,[b'Q']);
                channels.push(stream);
            }
            entered_tx.send(()).unwrap();release.recv_timeout(Duration::from_secs(5)).unwrap();
            for mut stream in channels {stream.write_all(b"OK\n").unwrap();}
        });
        let completed=Arc::new(AtomicUsize::new(0));
        let mut observers=Vec::new();
        for _ in 0..32 {
            let path=path.clone();let completed=completed.clone();
            observers.push(super::super::submit(async move {
                let mut frame=Vec::new();
                let (stream,value)=handshake(path,vec![b'Q'],Duration::from_secs(5),move |fd| {
                    let mut byte=0u8;
                    let n=unsafe {libc::recv(fd.as_raw_fd(),(&mut byte as *mut u8).cast(),1,0)};
                    if n<0 {return Err(io::Error::last_os_error());}
                    if n==0 {return Err(io::ErrorKind::UnexpectedEof.into());}
                    frame.push(byte);
                    Ok((byte==b'\n').then(||std::mem::take(&mut frame)))
                }).await.unwrap();
                assert_eq!(value,b"OK\n");drop(stream);
                completed.fetch_add(1,Ordering::SeqCst);
            }).unwrap());
        }
        entered.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(completed.load(Ordering::SeqCst),0);
        assert_eq!(super::super::submit(async {42}).unwrap().blocking_wait(),Some(42));
        drop(observers.pop()); // Observer loss cannot revoke an accepted handshake.
        release_tx.send(()).unwrap();
        for observer in observers {assert_eq!(observer.blocking_wait(),Some(()));}
        server.join().unwrap();
        let until=std::time::Instant::now()+Duration::from_secs(5);
        while completed.load(Ordering::SeqCst)!=32 {
            assert!(std::time::Instant::now()<until);
            std::thread::yield_now();
        }
        std::fs::remove_file(path).unwrap();
    }
}

mod completion;
pub use completion::CompletionRead;
