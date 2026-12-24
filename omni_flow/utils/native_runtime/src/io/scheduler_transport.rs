//! One owner for an original scheduler DEALER (both directions) or PUSH socket.
//! Frame buffering is transport only. Request/receipt authority stays in its
//! existing domain owner. Dropping a sender observer never abandons its frame.
use super::correlated_rpc::Socket;
use crate::promise::{promise, Promise, Resolver};
use std::{
    any::Any,
    collections::VecDeque,
    future::Future,
    os::fd::{FromRawFd, OwnedFd},
    sync::{Arc, Mutex},
    task::Poll,
};
pub type Frames = Vec<Vec<u8>>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dealer,
    Push,
    Ring,
    /// Original generation ring; never interchangeable with the control ring.
    GenerationRing,
}
impl Kind {
    pub fn wire(self) -> u8 {
        match self {
            Self::Dealer => 1,
            Self::Push => 2,
            Self::Ring => 3,
            Self::GenerationRing => 4,
        }
    }
}
struct Sending {
    frames: VecDeque<Vec<u8>>,
    complete: Resolver<Result<(), String>>,
    _permit: Option<super::OwnedSemaphorePermit>,
}
struct State {
    incoming: usize,
    sending: VecDeque<Sending>,
    closing: bool,
    terminal: Option<Result<(), String>>,
    processing: bool,
}
struct Owner {
    pid: u32,
    kind: Kind,
    capacity: usize,
    state: Mutex<State>,
    changed: super::Notify,
    finished: super::Notify,
    quiet: super::Notify,
    permits: Option<Arc<super::Semaphore>>,
    ingress: Mutex<crate::completion_port::CompletionPort<Result<Frames, String>>>,
    ingress_submit: crate::completion_port::Submitter<Result<Frames, String>>,
    _keepalive: Arc<dyn Any + Send + Sync>,
}
impl Owner {
    fn check(&self) -> Result<(), String> {
        if self.pid != std::process::id() {
            Err("scheduler transport inherited across fork".into())
        } else {
            Ok(())
        }
    }
    async fn send(self: Arc<Self>, frames: Frames) -> Result<(), String> {
        self.check()?;
        validate(&frames, self.kind)?;
        let permit =
            match &self.permits {
                Some(permits) => Some(permits.clone().acquire_owned().await.map_err(|_| {
                    "scheduler transport closed while waiting for capacity".to_owned()
                })?),
                None => None,
            };
        let (complete, result) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if state.closing || state.terminal.is_some() {
                return Err("scheduler transport is closed".into());
            }
            state.sending.push_back(Sending {
                frames: frames.into(),
                complete,
                _permit: permit,
            });
        }
        self.changed.notify_one();
        result
            .await
            .ok_or_else(|| "scheduler send completion absent".to_owned())?
    }
}
fn validate(frames: &Frames, kind: Kind) -> Result<(), String> {
    if frames.is_empty() || frames.len() > if kind == Kind::Dealer { 2 } else { 1 } {
        return Err("scheduler transport frame count differs".into());
    }
    let size = frames
        .iter()
        .try_fold(0usize, |size, part| size.checked_add(part.len()))
        .ok_or("scheduler frame length overflow")?;
    if size > crate::DEFAULT_MAX_FRAME_BYTES {
        return Err("scheduler transport frame bound".into());
    }
    if frames.len() == 2 && frames[0].len() != 8 {
        return Err("scheduler RPC correlation length differs".into());
    }
    Ok(())
}
#[derive(Clone)]
pub struct Handle {
    owner: Arc<Owner>,
}
impl Handle {
    pub fn kind(&self) -> Kind {
        self.owner.kind
    }
    pub fn fileno(&self) -> Result<i32, String> {
        use std::os::fd::AsRawFd;
        self.owner.check()?;
        Ok(self.owner.ingress.lock().unwrap().as_raw_fd())
    }
    pub fn pending(&self) -> Result<bool, String> {
        self.owner.check()?;
        Ok(self.owner.state.lock().unwrap().incoming != 0)
    }
    pub async fn send(&self, frames: Frames) -> Result<(), String> {
        self.owner.clone().send(frames).await
    }
    pub fn drain(&self, limit: usize) -> Result<Vec<Frames>, String> {
        self.owner.check()?;
        if self.owner.kind != Kind::Dealer {
            return Err("cannot receive on scheduler PUSH sender".into());
        }
        if limit == 0 {
            return Ok(vec![]);
        }
        let mut state = self.owner.state.lock().unwrap();
        if let Some(Err(error)) = &state.terminal {
            return Err(error.clone());
        }
        let frames = self
            .owner
            .ingress
            .lock()
            .unwrap()
            .drain_limit(limit)
            .map_err(|e| e.to_string())?;
        state.incoming = state
            .incoming
            .checked_sub(frames.len())
            .ok_or("scheduler ingress count differs")?;
        drop(state);
        self.owner.changed.notify_one();
        frames.into_iter().collect()
    }
    pub fn close(&self) -> Result<(), String> {
        self.owner.check()?;
        let mut state = self.owner.state.lock().unwrap();
        if state.processing {
            return Err("scheduler transport IO is advancing".into());
        }
        if state.incoming != 0 {
            return Err("scheduler ingress must drain before transport close".into());
        }
        state.closing = true;
        drop(state);
        if let Some(permits) = &self.owner.permits {
            permits.close();
        }
        self.owner.changed.notify_one();
        Ok(())
    }
    pub async fn close_owned(&self) -> Result<(), String> {
        self.owner.check()?;
        loop {
            let quiet = self.owner.quiet.notified();
            tokio::pin!(quiet);
            quiet.as_mut().enable();
            let busy = {
                let mut state = self.owner.state.lock().unwrap();
                if state.incoming != 0 {
                    return Err("scheduler ingress must drain before transport close".into());
                }
                if state.processing {
                    true
                } else {
                    state.closing = true;
                    false
                }
            };
            if !busy {
                if let Some(permits) = &self.owner.permits {
                    permits.close();
                }
                self.owner.changed.notify_one();
                return self.joined().await;
            }
            quiet.await;
        }
    }
    pub async fn joined(&self) -> Result<(), String> {
        self.owner.check()?;
        loop {
            let changed = self.owner.finished.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if let Some(result) = self.owner.state.lock().unwrap().terminal.clone() {
                return result;
            }
            changed.await;
        }
    }
}
pub struct Transport {
    handle: Handle,
}
impl Transport {
    /// # Safety
    /// The socket and ABI addresses must come from the same retained libzmq.
    /// All Python/other native IO must stop BEFORE this handoff; never clone a
    /// second owner of the same socket. FD is duplicated, not closed by actor.
    pub unsafe fn from_raw(
        keepalive: Arc<dyn Any + Send + Sync>,
        raw: usize,
        fd: i32,
        addresses: Vec<usize>,
        kind: Kind,
    ) -> Result<Self, String> {
        if fd < 0 || !matches!(kind, Kind::Dealer | Kind::Push) {
            return Err("scheduler socket type/FD invalid".into());
        }
        let socket = unsafe { Socket::from_addresses(raw, &addresses) }?;
        if socket.option(16)? != if kind == Kind::Dealer { 5 } else { 8 }
            || socket.option(14)? != fd
        {
            return Err("scheduler original socket type/FD mismatch".into());
        }
        // Preserve the endpoint's declared HWM; no model/request-specific queue.
        let send = socket.option(23)?;
        let receive = if kind == Kind::Dealer {
            socket.option(24)?
        } else {
            send
        };
        if send < 0 || receive < 0 {
            return Err("scheduler original socket HWM invalid".into());
        }
        // Zero is the original libzmq unlimited contract, not a new policy.
        let capacity = if receive == 0 {
            usize::MAX
        } else {
            usize::try_from(receive).map_err(|_| "scheduler receive HWM overflow")?
        };
        let duplicate = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if duplicate < 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let descriptor = super::register_fd(unsafe { OwnedFd::from_raw_fd(duplicate) })
            .map_err(|e| e.to_string())?;
        let ingress =
            crate::completion_port::CompletionPort::new(capacity).map_err(|e| e.to_string())?;
        let ingress_submit = ingress.submitter();
        let owner = Arc::new(Owner {
            pid: std::process::id(),
            kind,
            capacity,
            permits: if send == 0 {
                None
            } else {
                Some(Arc::new(super::Semaphore::new(send as usize)))
            },
            state: Mutex::new(State {
                incoming: 0,
                sending: VecDeque::new(),
                closing: false,
                terminal: None,
                processing: false,
            }),
            changed: super::Notify::new(),
            finished: super::Notify::new(),
            quiet: super::Notify::new(),
            ingress: Mutex::new(ingress),
            ingress_submit,
            _keepalive: keepalive,
        });
        let actor = Actor {
            owner: owner.clone(),
            socket: Mutex::new(socket),
            descriptor,
        };
        super::submit(actor.run()).map_err(|e| e.to_string())?;
        Ok(Self {
            handle: Handle { owner },
        })
    }
    pub fn handle(&self) -> Handle {
        self.handle.clone()
    }
}
impl Drop for Transport {
    fn drop(&mut self) {
        let _ = self.handle.close();
    }
}
struct Actor {
    owner: Arc<Owner>,
    socket: Mutex<Socket>,
    descriptor: tokio::io::unix::AsyncFd<OwnedFd>,
}
impl Actor {
    async fn run(self) {
        let mut sending: VecDeque<Sending> = VecDeque::new();
        let mut parts = Vec::new();
        let result:Result<(),String>=async {
            loop {
                let changed=self.owner.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
                let (closing,mut room)={let mut state=self.owner.state.lock().unwrap();sending.extend(state.sending.drain(..));state.processing=true;
                    (state.closing,self.owner.capacity.saturating_sub(state.incoming))};
                let mut accepted=Vec::new();let mut received=Vec::new();let ready_again;
                {
                    let socket=self.socket.lock().unwrap();
                    let mut turns=0;
                    while let Some(message)=sending.front_mut() {
                        if turns>=64 {break;} turns+=1;
                        let frame=message.frames.front().ok_or("empty scheduler send cursor")?;
                        if !socket.send(frame,message.frames.len()>1)? {break}
                        message.frames.pop_front();
                        if message.frames.is_empty() {accepted.push(sending.pop_front().unwrap());}
                    }
                    while self.owner.kind==Kind::Dealer && !closing && room>0 && received.len()<64 {
                        let Some((frame,more))=socket.receive()? else {break};parts.push(frame);
                        if parts.len()>2 || parts.iter().map(Vec::len).try_fold(0usize,usize::checked_add).is_none_or(|size|size>crate::DEFAULT_MAX_FRAME_BYTES) {return Err("scheduler RPC ingress frame extent differs".into())}
                        if !more {validate(&parts,Kind::Dealer)?;received.push(std::mem::take(&mut parts));room-=1;}
                    }
                    let events=socket.option(15)?;
                    ready_again=(!closing && self.owner.kind==Kind::Dealer && room>0 && events&1!=0) || (!sending.is_empty() && events&2!=0);
                }
                {let mut state=self.owner.state.lock().unwrap();for frames in received {self.owner.ingress_submit.submit(Ok(frames)).map_err(|_|"scheduler ingress notification failed; original transport unconfirmed".to_owned())?;state.incoming+=1;}state.processing=false;}
                self.owner.quiet.notify_waiters();
                // Notify only after the FULL multipart message is accepted.
                for message in accepted {message.complete.resolve(Ok(()));}
                if closing && sending.is_empty() {
                    if !parts.is_empty() {return Err("scheduler transport closed with partial incoming RPC".into())}
                    return Ok(())
                }
                if ready_again {tokio::task::yield_now().await;continue}
                let readable=self.descriptor.readable();tokio::pin!(readable);
                std::future::poll_fn(|cx| {
                    if changed.as_mut().poll(cx).is_ready(){return Poll::Ready(Ok(()))}
                    match readable.as_mut().poll(cx) {Poll::Ready(Ok(mut ready))=>{ready.clear_ready();Poll::Ready(Ok(()))},
                        Poll::Ready(Err(error))=>Poll::Ready(Err(error.to_string())),Poll::Pending=>Poll::Pending}
                }).await?;
            }
        }.await;
        let queued = {
            let mut state = self.owner.state.lock().unwrap();
            state.closing = true;
            state.processing = false;
            state.terminal = Some(result.clone());
            std::mem::take(&mut state.sending)
        };
        if let Some(permits) = &self.owner.permits {
            permits.close();
        }
        if let Err(error) = &result {
            // Wake the original scheduler's FD even when failure preceded its
            // first request. A broken transport cannot wait for a poll timer.
            let _ = self.owner.ingress_submit.submit(Err(error.clone()));
        }
        let error = result
            .err()
            .unwrap_or_else(|| "scheduler transport closed before send".into());
        for message in sending.into_iter().chain(queued) {
            message.complete.resolve(Err(error.clone()));
        }
        self.owner.finished.notify_waiters();
        self.owner.quiet.notify_waiters();
    }
}
