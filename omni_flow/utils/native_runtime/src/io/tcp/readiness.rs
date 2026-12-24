//! Reactor readiness for bounded synchronous protocol steps. Readiness is only
//! a scheduling hint: EOF and successful writes are not application receipts.
use std::{io::{self,Read,Write},net::{TcpStream,Shutdown},task::{Context,Poll}};
use tokio::io::{Interest,unix::AsyncFd};

pub struct ReadyStream(AsyncFd<TcpStream>);
impl ReadyStream {
    /// Registration is nonblocking; the caller retains protocol/lifecycle ownership.
    pub fn from_std(stream:TcpStream)->io::Result<Self> {
        stream.set_nonblocking(true)?;
        Ok(Self(super::super::register_fd(stream)?))
    }
    pub fn read(&self,bytes:&mut [u8])->io::Result<usize> {
        self.0.try_io(Interest::READABLE,|stream|(&*stream).read(bytes))
    }
    pub fn write(&self,bytes:&[u8])->io::Result<usize> {
        self.0.try_io(Interest::WRITABLE,|stream|(&*stream).write(bytes))
    }
    pub fn poll_read_ready(&self,cx:&mut Context<'_>)->Poll<io::Result<()>> {
        self.0.poll_read_ready(cx).map(|result|result.map(|_guard|()))
    }
    pub fn poll_write_ready(&self,cx:&mut Context<'_>)->Poll<io::Result<()>> {
        self.0.poll_write_ready(cx).map(|result|result.map(|_guard|()))
    }
    pub fn shutdown(&self)->io::Result<()> {self.0.get_ref().shutdown(Shutdown::Both)}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{net::TcpListener,sync::{Arc,atomic::{AtomicUsize,Ordering}},task::{Wake,Waker},time::{Duration,Instant}};
    struct WakeCount(AtomicUsize);
    impl Wake for WakeCount {fn wake(self:Arc<Self>) {self.0.fetch_add(1,Ordering::SeqCst);} fn wake_by_ref(self:&Arc<Self>) {self.0.fetch_add(1,Ordering::SeqCst);}}
    fn pair()->(ReadyStream,TcpStream) {
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (stream,_)=listener.accept().unwrap();(ReadyStream::from_std(stream).unwrap(),peer)
    }
    fn until(mut predicate:impl FnMut()->bool) {
        let deadline=Instant::now()+Duration::from_secs(3);
        while !predicate() {assert!(Instant::now()<deadline,"readiness deadline");std::thread::sleep(Duration::from_millis(1));}
    }
    #[test]
    fn idle_data_rearm_and_eof_notify_without_consuming_protocol_bytes() {
        let (stream,mut peer)=pair();let count=Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker=Waker::from(count.clone());let mut cx=Context::from_waker(&waker);let mut bytes=[0;8];
        assert!(stream.poll_read_ready(&mut cx).is_pending());
        std::thread::sleep(Duration::from_millis(30));assert_eq!(count.0.load(Ordering::SeqCst),0);
        peer.write_all(b"ACK").unwrap();until(||count.0.load(Ordering::SeqCst)>0);
        assert!(stream.poll_read_ready(&mut cx).is_ready());assert_eq!(stream.read(&mut bytes).unwrap(),3);assert_eq!(&bytes[..3],b"ACK");
        assert_eq!(stream.read(&mut bytes).unwrap_err().kind(),io::ErrorKind::WouldBlock);
        assert!(stream.poll_read_ready(&mut cx).is_pending());let old=count.0.load(Ordering::SeqCst);
        peer.write_all(b"NEXT").unwrap();until(||count.0.load(Ordering::SeqCst)>old);
        assert_eq!(stream.read(&mut bytes).unwrap(),4);assert_eq!(&bytes[..4],b"NEXT");
        assert_eq!(stream.read(&mut bytes).unwrap_err().kind(),io::ErrorKind::WouldBlock);
        assert!(stream.poll_read_ready(&mut cx).is_pending());drop(peer);
        until(||stream.poll_read_ready(&mut cx).is_ready());assert_eq!(stream.read(&mut bytes).unwrap(),0);
    }
    #[test]
    fn readiness_registration_can_move_to_another_native_owner_and_shutdown_wakes_it() {
        let (stream,_peer)=pair();let stream=Arc::new(stream);
        let count=Arc::new(WakeCount(AtomicUsize::new(0)));let waker=Waker::from(count.clone());
        assert!(stream.poll_read_ready(&mut Context::from_waker(&waker)).is_pending());
        let other=stream.clone();std::thread::spawn(move||other.shutdown().unwrap()).join().unwrap();
        until(||count.0.load(Ordering::SeqCst)>0);
        assert!(stream.poll_read_ready(&mut Context::from_waker(&waker)).is_ready());
    }
}
