//! Bounded private completion frames. The socket wait runs on the shared IO
//! runtime; polling an idle observer performs no read syscall. This is only a
//! protocol observation, never proof that the caller's memory IO has completed.
use std::{future::Future, io::{self, Read}, os::unix::net::UnixStream,
    pin::Pin, task::{Context, Poll, Waker}};
use tokio::io::AsyncReadExt;

enum Channel {Unix(UnixStream),Tcp(std::net::TcpStream)}
impl Read for Channel {fn read(&mut self,bytes:&mut [u8])->io::Result<usize> {match self {Self::Unix(s)=>s.read(bytes),Self::Tcp(s)=>s.read(bytes)}}}
type Waiting = Pin<Box<dyn Future<Output=io::Result<Option<io::Result<Channel>>>> + Send>>;
async fn receive<R:tokio::io::AsyncRead+Unpin>(stream:&mut R,expected:&[u8])->io::Result<()> {
    for expected in expected {let mut byte=[0];stream.read_exact(&mut byte).await?;
        if byte[0]!=*expected {return Err(io::Error::new(io::ErrorKind::InvalidData,"invalid completion sequence"));}}
    Ok(())
}
enum State {
    Initial {channel:Channel, expected:Vec<u8>, offset:usize},
    Waiting(Waiting),
    Finished(Option<Channel>),
    Failed(io::ErrorKind,String),
}
/// Retain the channel through completion and let the resource owner validate its
/// physical fence. Dropping an observer aborts only the socket observation; it
/// cannot revoke peer access or release any memory owned by the caller.
pub struct CompletionRead {state:State}
impl CompletionRead {
    pub fn new(channel:UnixStream, expected:&[u8])->io::Result<Self> {
        channel.set_nonblocking(true)?;
        Self::from_channel(Channel::Unix(channel),expected)
    }
    pub fn new_tcp(channel:std::net::TcpStream,expected:&[u8])->io::Result<Self> {
        channel.set_nonblocking(true)?;Self::from_channel(Channel::Tcp(channel),expected)
    }
    fn from_channel(channel:Channel,expected:&[u8])->io::Result<Self> {
        if expected.is_empty() || expected.len()>64 {return Err(io::Error::new(io::ErrorKind::InvalidInput,"completion frame bounds"));}
        Ok(Self {state:State::Initial {channel,expected:expected.to_vec(),offset:0}})
    }
    /// Transitional adapter for physical engines which still sample CUDA events.
    /// The network wait is a Rust Future; the engine's existing sampling cadence
    /// remains until its complete poll chain accepts a task Context.
    pub fn poll(&mut self)->Poll<io::Result<()>> {
        Future::poll(Pin::new(self),&mut Context::from_waker(Waker::noop()))
    }
}
impl Future for CompletionRead {
    type Output=io::Result<()>;
    fn poll(self:Pin<&mut Self>,cx:&mut Context<'_>)->Poll<Self::Output> {
        let this=self.get_mut();
        let result=this.poll_inner(cx);
        if let Poll::Ready(Err(error))=&result {this.state=State::Failed(error.kind(),error.to_string());}
        result
    }
}
impl CompletionRead {
    fn poll_inner(&mut self,cx:&mut Context<'_>)->Poll<io::Result<()>> {
        let this=self;
        loop {
            match &mut this.state {
                State::Initial {channel,expected,offset}=>{
                    // Preserve immediate delivery for already queued frames.
                    // Once WouldBlock is observed, only the IO runtime reads.
                    while *offset<expected.len() {
                        let mut byte=[0];
                        match channel.read(&mut byte) {
                            Ok(1) if byte[0]==expected[*offset]=>*offset+=1,
                            Ok(0)=>return Poll::Ready(Err(io::ErrorKind::UnexpectedEof.into())),
                            Ok(_)=>return Poll::Ready(Err(io::Error::new(io::ErrorKind::InvalidData,"invalid completion sequence"))),
                            Err(e) if e.kind()==io::ErrorKind::Interrupted=>continue,
                            Err(e) if e.kind()==io::ErrorKind::WouldBlock=>break,
                            Err(e)=>return Poll::Ready(Err(e)),
                        }
                    }
                    let complete=*offset==expected.len();
                    let State::Initial {channel,expected,offset}=std::mem::replace(&mut this.state,State::Finished(None)) else {unreachable!()};
                    if complete {this.state=State::Finished(Some(channel));return Poll::Ready(Ok(()));}
                    this.state=State::Waiting(Box::pin(super::super::observe(async move {
                        match channel {
                            Channel::Unix(stream)=>{let mut stream=tokio::net::UnixStream::from_std(stream)?;
                                receive(&mut stream,&expected[offset..]).await?;Ok(Channel::Unix(stream.into_std()?))},
                            Channel::Tcp(stream)=>{let mut stream=tokio::net::TcpStream::from_std(stream)?;
                                receive(&mut stream,&expected[offset..]).await?;Ok(Channel::Tcp(stream.into_std()?))},
                        }
                    },None)));
                }
                State::Waiting(wait)=>match wait.as_mut().poll(cx) {
                    Poll::Pending=>return Poll::Pending,
                    Poll::Ready(result)=>{
                        let channel=result?.ok_or_else(||io::Error::other("completion observer stopped"))??;
                        this.state=State::Finished(Some(channel));return Poll::Ready(Ok(()));
                    }
                },
                State::Failed(kind,message)=>return Poll::Ready(Err(io::Error::new(*kind,message.clone()))),
                State::Finished(channel)=>return Poll::Ready(if channel.is_some() {Ok(())} else {Err(io::Error::other("completion reader consumed"))}),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write,sync::{Arc,atomic::{AtomicUsize,Ordering}},task::Wake,time::{Instant,Duration}};
    fn finish(read:&mut CompletionRead)->io::Result<()> {
        let deadline=Instant::now()+Duration::from_secs(3);
        loop {if let Poll::Ready(result)=read.poll() {return result;}
            assert!(Instant::now()<deadline);std::thread::yield_now();}
    }
    #[test]
    fn failed_protocol_is_terminal_even_if_a_valid_frame_follows() {
        for deferred in [false,true] {
            let (server,mut client)=UnixStream::pair().unwrap();let mut read=CompletionRead::new(server,b"D").unwrap();
            if deferred {assert!(read.poll().is_pending());}
            client.write_all(b"XD").unwrap();assert_eq!(finish(&mut read).unwrap_err().kind(),io::ErrorKind::InvalidData);
            assert!(matches!(read.poll(),Poll::Ready(Err(_))));
        }
    }
    #[test]
    fn tcp_completion_uses_same_order_and_wakeup_contract() {
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client=std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();let (server,_)=listener.accept().unwrap();
        let mut read=CompletionRead::new_tcp(server,b"RD").unwrap();assert!(read.poll().is_pending());
        client.write_all(b"R").unwrap();assert!(read.poll().is_pending());client.write_all(b"D").unwrap();finish(&mut read).unwrap();
    }
    #[test]
    fn partial_record_is_not_completion_and_invalid_or_missing_close_is_error() {
        for close in [Some(b'D'),Some(b'X'),None] {
            let (server,mut client)=UnixStream::pair().unwrap();
            let mut read=CompletionRead::new(server,b"RD").unwrap();
            assert!(read.poll().is_pending());client.write_all(b"R").unwrap();
            for _ in 0..100 {assert!(read.poll().is_pending());}
            if let Some(close)=close {client.write_all(&[close]).unwrap();} else {drop(client);}
            assert_eq!(finish(&mut read).is_ok(),close==Some(b'D'));
        }
    }
    #[test]
    fn completed_channel_retained_and_drop_of_pending_observer_closes_channel() {
        let (server,mut client)=UnixStream::pair().unwrap();
        let mut read=CompletionRead::new(server,b"D").unwrap();
        client.write_all(b"D").unwrap();assert!(read.poll().is_ready());
        client.set_nonblocking(true).unwrap();assert_eq!(client.read(&mut [0]).unwrap_err().kind(),io::ErrorKind::WouldBlock);
        drop(read);assert_eq!(client.read(&mut [0]).unwrap(),0);
        let (server,mut client)=UnixStream::pair().unwrap();
        let mut read=CompletionRead::new(server,b"D").unwrap();assert!(read.poll().is_pending());drop(read);
        client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();assert_eq!(client.read(&mut [0]).unwrap(),0);
    }
    struct Count(AtomicUsize);
    impl Wake for Count {fn wake(self:Arc<Self>) {self.0.fetch_add(1,Ordering::SeqCst);}}
    #[test]
    fn many_pending_channels_leave_runtime_available_and_wake_their_observer() {
        let count=Arc::new(Count(AtomicUsize::new(0)));let waker=std::task::Waker::from(count.clone());
        let mut readers=Vec::new();let mut peers=Vec::new();
        for _ in 0..128 {
            let (server,client)=UnixStream::pair().unwrap();let mut read=CompletionRead::new(server,b"D").unwrap();
            assert!(Future::poll(Pin::new(&mut read),&mut Context::from_waker(&waker)).is_pending());readers.push(read);peers.push(client);
        }
        assert_eq!(crate::io::submit(async {7}).unwrap().blocking_wait(),Some(7));
        for peer in &mut peers {peer.write_all(b"D").unwrap();}
        for read in &mut readers {finish(read).unwrap();}
        assert!(count.0.load(Ordering::SeqCst)>0);
    }
    #[test]
    #[ignore = "paired local performance measurement"]
    fn idle_completion_poll_cost() {
        use std::hint::black_box;
        let mut raw=Vec::new();let mut observed=Vec::new();let mut peers=Vec::new();
        for _ in 0..1024 {
            let (server,peer)=UnixStream::pair().unwrap();server.set_nonblocking(true).unwrap();raw.push(server);peers.push(peer);
            let (server,peer)=UnixStream::pair().unwrap();let mut read=CompletionRead::new(server,b"RD").unwrap();
            assert!(read.poll().is_pending());observed.push(read);peers.push(peer);
        }
        crate::io::submit(async {}).unwrap().blocking_wait();
        for round in 0..6 {
            let mut raw_ns=0;let mut async_ns=0;
            for mode in if round%2==0 {[0,1]} else {[1,0]} {
                let start=Instant::now();
                for _ in 0..200 {
                    if mode==0 {for channel in &mut raw {assert_eq!(black_box(channel.read(&mut [0])).unwrap_err().kind(),io::ErrorKind::WouldBlock);}}
                    else {for read in &mut observed {assert!(black_box(read.poll()).is_pending());}}
                }
                if mode==0 {raw_ns=start.elapsed().as_nanos();} else {async_ns=start.elapsed().as_nanos();}
            }
            eprintln!("completion_poll round={round} channels=1024 sweeps=200 raw_ns={raw_ns} async_ns={async_ns}");
        }
    }

}
