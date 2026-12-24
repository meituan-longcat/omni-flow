//! Versioned, bounded, correlated exchanges on one persistent Unix connection.
//! Transport correlation is not a resource ledger. Accepted calls are owned until
//! reply or disconnect; neither observer loss nor disconnect proves physical IO
//! completion, and this transport never reconnects or replays an accepted call.
//!
//! Each frame has a 20-byte network-order header: `OMUX`, u16 version (1),
//! u16 flags (0), u64 correlation, u32 payload length. Payload is opaque.
//! Requests have strictly increasing nonzero correlations; replies may arrive
//! in any order and must identify one outstanding request exactly once. Invalid
//! versions, flags, lengths or correlations fail the entire connection.
use std::{collections::BTreeMap, future::Future, io, path::PathBuf, pin::Pin,
    sync::{Arc, Mutex, atomic::{AtomicBool, AtomicUsize, Ordering}}, time::Duration};
use tokio::{io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt}, net::UnixStream,
    sync::{mpsc, OwnedSemaphorePermit, Semaphore}};
use crate::promise::{promise, Promise, Resolver};

const MAGIC: &[u8;4] = b"OMUX";
const VERSION:u16 = 1;
const HEADER:usize = 20;
#[derive(Clone, Copy)]
pub struct Limits {pub max_in_flight:usize,pub max_frame_bytes:usize,pub framing_timeout:Duration}
impl Limits {
    fn validate(self)->io::Result<()> {
        if self.max_in_flight==0 || self.max_in_flight>Semaphore::MAX_PERMITS || self.max_frame_bytes==0 || self.max_frame_bytes>u32::MAX as usize || self.framing_timeout.is_zero() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,"multiplex bounds"));
        }
        Ok(())
    }
}
fn invalid(message:&str)->io::Error {io::Error::new(io::ErrorKind::InvalidData,message)}
fn stopped()->io::Error {io::Error::new(io::ErrorKind::BrokenPipe,"multiplex disconnected; accepted submission may be uncertain; physical completion is not confirmed")}
fn elapsed(_:tokio::time::error::Elapsed)->io::Error {io::Error::new(io::ErrorKind::TimedOut,"multiplex framing timeout; accepted submission may be uncertain")}

/// Session observation signal only. Domain dispatch decides how to stop waiting;
/// signalling this token never cancels an independently owned physical operation.
#[derive(Default)]
pub struct Disconnect {closed:AtomicBool, changed:super::Notify}
impl Disconnect {
    fn close(&self) {self.closed.store(true,Ordering::Release);self.changed.notify_waiters();}
    pub fn is_closed(&self)->bool {self.closed.load(Ordering::Acquire)}
    pub async fn cancelled(&self) {
        loop {
            let changed=self.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
            if self.is_closed() {return;}
            changed.await;
        }
    }
}

struct Pending {complete:Resolver<io::Result<Vec<u8>>>,permit:OwnedSemaphorePermit}
struct ClientState {next:u64,pending:BTreeMap<u64,Pending>,closed:bool}
struct Shared {state:Mutex<ClientState>, stop:Arc<Disconnect>}
impl Shared {
    fn fail(&self,error:&io::Error) {
        let pending={let mut state=self.state.lock().unwrap();state.closed=true;std::mem::take(&mut state.pending)};
        self.stop.close();
        for (_,Pending {complete,permit}) in pending {
            drop(permit);
            complete.resolve(Err(io::Error::new(error.kind(),format!("{error}; accepted submission may be uncertain; physical completion is not confirmed"))));
        }
    }
}
struct Frame {id:u64,bytes:Vec<u8>}
pub struct Client {pid:u32,limits:Limits,shared:Arc<Shared>,capacity:Arc<Semaphore>,send:mpsc::Sender<Frame>}
impl Client {
    pub async fn connect(path:PathBuf,limits:Limits)->io::Result<Arc<Self>> {
        limits.validate()?;
        if !path.is_absolute() {return Err(io::Error::new(io::ErrorKind::InvalidInput,"multiplex absolute endpoint required"));}
        super::submit(async move {
            let stream=tokio::time::timeout(limits.framing_timeout,UnixStream::connect(path)).await.map_err(elapsed)??;
            let (read,write)=stream.into_split();let (send,receive)=mpsc::channel(limits.max_in_flight);
            let shared=Arc::new(Shared {state:Mutex::new(ClientState {next:1,pending:BTreeMap::new(),closed:false}),stop:Arc::default()});
            let client=Arc::new(Self {pid:std::process::id(),limits,shared:shared.clone(),capacity:Arc::new(Semaphore::new(limits.max_in_flight)),send});
            // The detached IO owner retains every admitted resolver even if its
            // caller drops the returned Promise. One reader routes all replies.
            let _=super::submit(async move {
                let stop=shared.stop.clone();
                let result=race(race(client_read(read,shared.clone(),limits),client_write(write,receive,limits)),async move {stop.cancelled().await;Err(stopped())}).await;
                shared.fail(&result.err().unwrap_or_else(stopped));
            })?;
            Ok(client)
        })?.await.ok_or_else(stopped)?
    }
    /// Admission failure is definitely not submitted. Success transfers the
    /// request to the native IO owner; there is no automatic retry thereafter.
    pub fn exchange(self:&Arc<Self>,bytes:Vec<u8>)->io::Result<Promise<io::Result<Vec<u8>>>> {
        if self.pid!=std::process::id() {return Err(io::Error::other("multiplex client inherited across fork"));}
        if bytes.len()>self.limits.max_frame_bytes {return Err(io::Error::new(io::ErrorKind::InvalidInput,"multiplex request frame bound; not submitted"));}
        if self.shared.stop.is_closed() {return Err(stopped());}
        let permit=self.capacity.clone().try_acquire_owned().map_err(|_|io::Error::new(io::ErrorKind::WouldBlock,"multiplex admission full; not submitted"))?;
        let (complete,result)=promise();
        let mut state=self.shared.state.lock().unwrap();
        if state.closed || self.shared.stop.is_closed() {return Err(stopped());}
        let id=state.next;
        state.next=id.checked_add(1).ok_or_else(||io::Error::other("multiplex correlation exhausted; not submitted"))?;
        // Queue publication and identity assignment are serialized, so IDs are
        // strictly increasing on the wire even for concurrent submitters.
        match self.send.try_send(Frame {id,bytes}) {
            Ok(())=>{state.pending.insert(id,Pending {complete,permit});Ok(result)},
            Err(_)=>{drop(state);drop(permit);drop(complete);Err(io::Error::new(io::ErrorKind::BrokenPipe,"multiplex writer unavailable; not submitted"))},
        }
    }
    pub fn close(&self) {if self.pid==std::process::id() {self.shared.stop.close();}}
}
impl Drop for Client {fn drop(&mut self) {self.close();}}
async fn client_read(mut read:tokio::net::unix::OwnedReadHalf,shared:Arc<Shared>,limits:Limits)->io::Result<()> {
    loop {
        let Frame {id,bytes}=read_frame(&mut read,limits).await?;
        let pending=shared.state.lock().unwrap().pending.remove(&id)
            .ok_or_else(||invalid("multiplex unsolicited or duplicate response correlation"))?;
        let Pending {complete,permit}=pending;drop(permit);complete.resolve(Ok(bytes));
    }
}
async fn client_write(mut write:tokio::net::unix::OwnedWriteHalf,mut receive:mpsc::Receiver<Frame>,limits:Limits)->io::Result<()> {
    while let Some(frame)=receive.recv().await {write_frame(&mut write,frame,limits).await?;}
    Err(stopped())
}

pub type Dispatch = Arc<dyn Fn(Vec<u8>,Arc<Disconnect>)->Pin<Box<dyn Future<Output=io::Result<Vec<u8>>>+Send>>+Send+Sync>;
#[derive(Default)]
struct Drain {active:AtomicUsize,changed:super::Notify}
struct Active(Arc<Drain>);
impl Drop for Active {fn drop(&mut self) {self.0.active.fetch_sub(1,Ordering::AcqRel);self.0.changed.notify_waiters();}}
impl Drain {
    async fn wait(&self) {
        loop {
            let changed=self.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
            if self.active.load(Ordering::Acquire)==0 {return;}
            changed.await;
        }
    }
}
struct Reply {id:u64,result:io::Result<Vec<u8>>,_permit:OwnedSemaphorePermit}
pub struct Server {pid:u32,stop:Arc<Disconnect>,finished:Arc<AtomicBool>,done:super::receipt::Receipt<Result<(),Arc<io::Error>>>}
impl Server {
    pub fn close(&self) {if self.pid==std::process::id() {self.stop.close();}}
    pub fn is_finished(&self)->bool {self.finished.load(Ordering::Acquire)}
    pub async fn join(&self)->io::Result<()> {
        match self.done.observe(true).await?.ok_or_else(stopped)? {
            Ok(())=>Ok(()),Err(error)=>Err(io::Error::new(error.kind(),error.to_string())),
        }
    }
}
impl Drop for Server {fn drop(&mut self) {self.close();}}
/// Runs concurrent opaque dispatch on the shared native IO runtime. Dispatch
/// futures MUST NOT block that runtime. Server storage is bounded by
/// max_in_flight admitted calls plus one frame being written and one being read.
/// Dispatch futures remain owned through return even
/// after disconnect; read-only subscribers may explicitly select `cancelled()`.
/// Server completion includes draining every accepted dispatch. Socket closure
/// and dispatch completion are never substituted for a domain's physical fence.
pub fn serve(stream:std::os::unix::net::UnixStream,limits:Limits,dispatch:Dispatch)->io::Result<Arc<Server>> {
    limits.validate()?;stream.set_nonblocking(true)?;
    let stop=Arc::new(Disconnect::default());let closed=stop.clone();
    let finished=Arc::new(AtomicBool::new(false));let settled=finished.clone();
    let done=super::submit(async move {
        let result=async {
            let stream=UnixStream::from_std(stream)?;let (read,write)=stream.into_split();
            let (send,receive)=mpsc::channel(limits.max_in_flight);
            let drain=Arc::new(Drain::default());
            let result=race(race(server_read(read,limits,dispatch,closed.clone(),send,drain.clone()),server_write(write,receive,limits)),async {closed.cancelled().await;Ok(())}).await;
            closed.close();
            drain.wait().await;
            result
        }.await.map_err(Arc::new);
        settled.store(true,Ordering::Release);result
    })?;
    Ok(Arc::new(Server {pid:std::process::id(),stop,finished,done:super::receipt::Receipt::new(done)}))
}
async fn server_read(mut read:tokio::net::unix::OwnedReadHalf,limits:Limits,dispatch:Dispatch,stop:Arc<Disconnect>,send:mpsc::Sender<Reply>,drain:Arc<Drain>)->io::Result<()> {
    let capacity=Arc::new(Semaphore::new(limits.max_in_flight));let mut last=0;
    loop {
        let Frame {id,bytes}=read_frame(&mut read,limits).await?;
        if id<=last {return Err(invalid("multiplex duplicate or unordered request correlation"));}last=id;
        let permit=capacity.clone().try_acquire_owned().map_err(|_|io::Error::new(io::ErrorKind::WouldBlock,"multiplex peer exceeded in-flight bound"))?;
        let dispatch=dispatch.clone();let stop=stop.clone();let send=send.clone();
        drain.active.fetch_add(1,Ordering::AcqRel);let active=Active(drain.clone());
        let _=super::submit(async move {
            let _active=active;
            // Catch both callback creation and its asynchronous body; one panic
            // must settle this channel rather than strand its correlation.
            let result=crate::task::catch_unwind(async move {(dispatch)(bytes,stop).await}).await
                .unwrap_or_else(|_|Err(io::Error::other("multiplex dispatch panicked")));
            let _=send.send(Reply {id,result,_permit:permit}).await;
        })?;
    }
}
async fn server_write(mut write:tokio::net::unix::OwnedWriteHalf,mut receive:mpsc::Receiver<Reply>,limits:Limits)->io::Result<()> {
    while let Some(reply)=receive.recv().await {
        let Reply {id,result,_permit}=reply;
        // Retire request credit before any reply byte can reach the peer. A
        // caller may immediately reuse its credit after reading the last byte.
        // The serialized writer owns at most one additional bounded frame;
        // dispatch plus queued responses retain the max_in_flight permits.
        drop(_permit);
        write_frame(&mut write,Frame {id,bytes:result?},limits).await?;
    }
    Ok(())
}
async fn read_frame<R:AsyncRead+Unpin>(read:&mut R,limits:Limits)->io::Result<Frame> {
    let mut header=[0u8;HEADER];
    // Waiting for the first byte is a completion subscription, not a framing
    // stall. Once bytes arrive, the complete frame has one absolute deadline.
    read.read_exact(&mut header[..1]).await?;
    tokio::time::timeout(limits.framing_timeout,async {
        read.read_exact(&mut header[1..]).await?;
        if &header[..4]!=MAGIC || u16::from_be_bytes(header[4..6].try_into().unwrap())!=VERSION || header[6..8]!=[0,0] {
            return Err(invalid("unsupported multiplex envelope version/flags"));
        }
        let id=u64::from_be_bytes(header[8..16].try_into().unwrap());
        let len=u32::from_be_bytes(header[16..20].try_into().unwrap()) as usize;
        if id==0 || len>limits.max_frame_bytes {return Err(invalid("multiplex correlation/frame bound"));}
        let mut bytes=vec![0;len];read.read_exact(&mut bytes).await?;Ok(Frame {id,bytes})
    }).await.map_err(elapsed)?
}
async fn write_frame<W:AsyncWrite+Unpin>(write:&mut W,frame:Frame,limits:Limits)->io::Result<()> {
    if frame.bytes.len()>limits.max_frame_bytes {return Err(invalid("multiplex response frame bound"));}
    let mut header=[0u8;HEADER];header[..4].copy_from_slice(MAGIC);header[4..6].copy_from_slice(&VERSION.to_be_bytes());
    header[8..16].copy_from_slice(&frame.id.to_be_bytes());header[16..20].copy_from_slice(&(frame.bytes.len() as u32).to_be_bytes());
    tokio::time::timeout(limits.framing_timeout,async {write.write_all(&header).await?;write.write_all(&frame.bytes).await}).await.map_err(elapsed)?
}
async fn race<A,B,T>(a:A,b:B)->T where A:Future<Output=T>,B:Future<Output=T> {
    let mut a=Box::pin(a);let mut b=Box::pin(b);
    std::future::poll_fn(move |cx| {if let std::task::Poll::Ready(value)=a.as_mut().poll(cx) {return std::task::Poll::Ready(value);}b.as_mut().poll(cx)}).await
}

#[cfg(test)]
mod tests;
