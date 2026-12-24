//! Exclusive DEALER socket actor with correlated, physically drained replies.
//! FFI addresses come from the socket's own loaded libzmq, never a second ABI.
//! One actor performs all socket calls. Its mutex provides a full memory barrier
//! when the native readiness runtime migrates the actor between worker threads.
use crate::promise::{promise, Promise, Resolver};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    ffi::c_void,
    future::Future,
    os::fd::{FromRawFd, OwnedFd},
    sync::{Arc, Mutex},
    task::Poll,
};
// A transport error cannot certify that remote accepted work has stopped.
// Callers must retain/poison their resource owner until another physical fence
// proves drain; treating this as a normal RPC application failure is unsafe.
pub type Replies = Vec<(u64, Vec<u8>)>;
pub type Reply = Result<Replies, String>;
type SendFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type MsgFn = unsafe extern "C" fn(*mut c_void) -> i32;
type RecvFn = unsafe extern "C" fn(*mut c_void, *mut c_void, i32) -> i32;
type DataFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type SizeFn = unsafe extern "C" fn(*const c_void) -> usize;
type OptionFn = unsafe extern "C" fn(*mut c_void, i32, *mut c_void, *mut usize) -> i32;
type SetOptionFn = unsafe extern "C" fn(*mut c_void, i32, *const c_void, usize) -> i32;
type ErrnoFn = unsafe extern "C" fn() -> i32;
struct Api {
    send: SendFn,
    init: MsgFn,
    recv: RecvFn,
    data: DataFn,
    size: SizeFn,
    close: MsgFn,
    option: OptionFn,
    errno: ErrnoFn,
}
pub(super) struct Socket {
    raw: usize,
    api: Api,
}
// zmq_msg_t is a 64-byte opaque public ABI object in libzmq 3/4.
#[repr(C, align(8))]
struct Message([u8; 64]);
impl Socket {
    /// Thin shared raw-libzmq adaptation. Each caller must transfer the entire
    /// original socket, retaining its own loaded library and all IO ownership.
    pub(super) unsafe fn from_addresses(raw:usize,addresses:&[usize])->Result<Self,String> {
        if raw==0 || addresses.len()!=8 || addresses.contains(&0) {return Err("native socket ABI requires eight nonzero functions".into());}
        Ok(Self {raw,api:unsafe {Api {
            send:std::mem::transmute::<usize,SendFn>(addresses[0]),init:std::mem::transmute::<usize,MsgFn>(addresses[1]),
            recv:std::mem::transmute::<usize,RecvFn>(addresses[2]),data:std::mem::transmute::<usize,DataFn>(addresses[3]),
            size:std::mem::transmute::<usize,SizeFn>(addresses[4]),close:std::mem::transmute::<usize,MsgFn>(addresses[5]),
            option:std::mem::transmute::<usize,OptionFn>(addresses[6]),errno:std::mem::transmute::<usize,ErrnoFn>(addresses[7]),
        }}})
    }
    pub(super) fn option(&self, key: i32) -> Result<i32, String> {
        let mut value = 0i32;
        let mut size = std::mem::size_of::<i32>();
        let result = unsafe {
            (self.api.option)(
                self.raw as *mut c_void,
                key,
                (&mut value as *mut i32).cast(),
                &mut size,
            )
        };
        if result != 0 {
            return Err(self.error("getsockopt"));
        }
        Ok(value)
    }
    pub(super) fn error(&self, operation: &str) -> String {
        format!("native RPC {operation}: libzmq errno {}", unsafe {
            (self.api.errno)()
        })
    }
    pub(super) fn send(&self, bytes: &[u8], more: bool) -> Result<bool, String> {
        let result = unsafe {
            (self.api.send)(
                self.raw as *mut c_void,
                bytes.as_ptr().cast(),
                bytes.len(),
                1 | if more { 2 } else { 0 },
            )
        };
        if result >= 0 {
            return Ok(true);
        }
        let errno = unsafe { (self.api.errno)() };
        if errno == libc::EAGAIN || errno == libc::EINTR {
            Ok(false)
        } else {
            Err(self.error("send"))
        }
    }
    pub(super) fn receive(&self) -> Result<Option<(Vec<u8>, bool)>, String> {
        let mut message = Message([0; 64]);
        let ptr = (&mut message as *mut Message).cast();
        if unsafe { (self.api.init)(ptr) } != 0 {
            return Err(self.error("message init"));
        }
        let result = unsafe { (self.api.recv)(ptr, self.raw as *mut c_void, 1) };
        let received = if result >= 0 {
            let size = unsafe { (self.api.size)(ptr) };
            let bytes = if size == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts((self.api.data)(ptr).cast::<u8>(), size) }
                    .to_vec()
            };
            self.option(13).map(|more| Some((bytes, more != 0)))
        } else {
            let errno = unsafe { (self.api.errno)() };
            if errno == libc::EAGAIN || errno == libc::EINTR {
                Ok(None)
            } else {
                Err(self.error("receive"))
            }
        };
        unsafe { (self.api.close)(ptr) };
        received
    }
}
// The caller declares the participant set before dispatch. A payload (including
// an application error) is a physical ACK; transport failure is never one.
struct ReplySet {
    participants: Option<BTreeMap<u64, Option<Vec<u8>>>>,
    single: Option<Vec<u8>>,
}
impl ReplySet {
    fn new(participants: Option<Vec<u64>>) -> Result<Self, String> {
        let participants = match participants {
            None => None,
            Some(ids) => {
                if ids.is_empty() || ids.len() > 256 || ids.iter().any(|id| *id > u32::MAX as u64) {
                    return Err("native RPC requires 1..256 u32 participant IDs".into());
                }
                let count = ids.len();
                let ids = ids
                    .into_iter()
                    .map(|id| (id, None))
                    .collect::<BTreeMap<_, _>>();
                if ids.len() != count {
                    return Err("native RPC participant IDs must be unique".into());
                }
                Some(ids)
            }
        };
        Ok(Self {
            participants,
            single: None,
        })
    }
    fn accept(&mut self, participant: Option<u64>, payload: Vec<u8>) -> Result<bool, String> {
        match (&mut self.participants, participant) {
            (None, None) => {
                if self.single.is_some() {
                    return Err("native RPC duplicate reply".into());
                }
                self.single = Some(payload);
                Ok(true)
            }
            (Some(ids), Some(id)) => {
                let slot = ids
                    .get_mut(&id)
                    .ok_or("native RPC unexpected participant")?;
                if slot.is_some() {
                    return Err("native RPC duplicate participant reply".into());
                }
                *slot = Some(payload);
                Ok(ids.values().all(Option::is_some))
            }
            _ => Err("native RPC reply participant framing mismatch".into()),
        }
    }
    fn finish(self) -> Replies {
        match self.participants {
            Some(ids) => ids
                .into_iter()
                .map(|(id, value)| (id, value.expect("all participants acknowledged")))
                .collect(),
            None => vec![(0, self.single.expect("single participant acknowledged"))],
        }
    }
}
struct Request {
    id: u64,
    payload: Vec<u8>,
    complete: Resolver<Reply>,
    replies: ReplySet,
}
struct Sending {
    frames: VecDeque<(Vec<u8>, bool)>,
}
struct Pending {
    complete: Resolver<Reply>,
    replies: ReplySet,
}
struct State {
    next: u64,
    requests: VecDeque<Request>,
    closing: bool,
    terminal: Option<Result<(), String>>,
}
struct Owner {
    pid: u32,
    routed: bool,
    peer_ready_timeout_ms: u64,
    state: Mutex<State>,
    changed: crate::io::Notify,
    finished: crate::io::Notify,
    _keepalive: Arc<dyn std::any::Any + Send + Sync>,
}
impl Owner {
    fn check(&self) -> Result<(), String> {
        if self.pid != std::process::id() {
            Err("native RPC actor inherited across fork".into())
        } else {
            Ok(())
        }
    }
    fn submit(
        &self,
        payload: Vec<u8>,
        participants: Option<Vec<u64>>,
    ) -> Result<Promise<Reply>, String> {
        self.check()?;
        if self.routed && participants.is_none() {
            return Err("routed native RPC requires explicit participants".into());
        }
        let replies = ReplySet::new(participants)?;
        let (complete, result) = promise();
        {
            let mut state = self.state.lock().unwrap();
            if state.closing || state.terminal.is_some() {
                return Err("native RPC actor is closed".into());
            }
            let id = state.next;
            state.next = id
                .checked_add(1)
                .ok_or("native RPC correlation exhausted")?;
            state.requests.push_back(Request {
                id,
                payload,
                complete,
                replies,
            });
        }
        self.changed.notify_one();
        Ok(result)
    }
    fn close(&self) -> Result<(), String> {
        self.check()?;
        self.state.lock().unwrap().closing = true;
        self.changed.notify_one();
        Ok(())
    }
    async fn joined(self: Arc<Self>) -> Result<(), String> {
        loop {
            let changed = self.finished.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if let Some(result) = self.state.lock().unwrap().terminal.clone() {
                return result;
            }
            changed.await;
        }
    }
}
struct Actor {
    owner: Arc<Owner>,
    socket: Mutex<Socket>,
    descriptor: tokio::io::unix::AsyncFd<OwnedFd>,
}
impl Actor {
    async fn run(self) {
        let mut sending = VecDeque::new();
        let mut pending: HashMap<u64, Pending> = HashMap::new();
        let mut parts = Vec::new();
        let mut connected = BTreeSet::new();
        let mut peer_deadline = None;
        let result:Result<(),String>=async {
            loop {
                let changed=self.owner.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
                let closing={let mut state=self.owner.state.lock().unwrap();
                    while let Some(request)=state.requests.pop_front() {
                        let mut frames=VecDeque::new();
                        if self.owner.routed {
                            for participant in request.replies.participants.as_ref().expect("routed participant set").keys() {
                                frames.push_back((participant.to_le_bytes().to_vec(),true));
                                frames.push_back((request.id.to_le_bytes().to_vec(),true));
                                frames.push_back((request.payload.clone(),false));
                            }
                        } else {
                            frames.push_back((request.id.to_le_bytes().to_vec(),true));
                            frames.push_back((request.payload,false));
                        }
                        // Replies may arrive before later participants accept
                        // their dispatch. Track the complete set from the start.
                        pending.insert(request.id,Pending {complete:request.complete,replies:request.replies});
                        sending.push_back(Sending {frames});
                    }
                    state.closing};
                // No mutex is held across an await or a completion wake.
                let mut replies=Vec::new();
                let ready_again;
                let mut waiting_for_peer=false;
                let mut peer_arrived=false;
                {
                    let socket=self.socket.lock().unwrap();
                    while let Some(request)=sending.front_mut() {
                        let (frame,more)=request.frames.front().expect("pending frame");
                        if self.owner.peer_ready_timeout_ms>0 && request.frames.len()%3==0 {
                            let peer=u64::from_le_bytes(frame.as_slice().try_into().expect("routing identity"));
                            if !connected.contains(&peer) {
                                waiting_for_peer=true;
                                peer_deadline.get_or_insert_with(||tokio::time::Instant::now()+std::time::Duration::from_millis(self.owner.peer_ready_timeout_ms));
                                break;
                            }
                        }
                        if !socket.send(frame,*more)? {break;}
                        request.frames.pop_front();
                        if request.frames.is_empty() {sending.pop_front();}
                    }
                    while let Some((frame,more))=socket.receive()? {
                        parts.push(frame);
                        if parts.len()>3 || (!more && !(2..=3).contains(&parts.len())) {return Err("native RPC reply must contain correlation, optional participant and payload".into());}
                        if !more {
                            if self.owner.peer_ready_timeout_ms>0 && parts.len()==2 && parts[1]==b"omni-native-rpc-ready-v1" {
                                if parts[0].len()!=8 {return Err("native RPC ready participant length".into());}
                                let peer=u64::from_le_bytes(parts[0].as_slice().try_into().unwrap());
                                if peer>u32::MAX as u64 || (!connected.contains(&peer) && connected.len()>=256) {
                                    return Err("native RPC ready participant bound".into());
                                }
                                connected.insert(peer);parts.clear();peer_arrived=true;continue;
                            }
                            if self.owner.routed && parts.len()!=3 {return Err("routed native RPC requires peer identity and correlation".into());}
                            let correlation=if self.owner.routed {1}else{0};
                            if parts[correlation].len()!=8 {return Err("native RPC correlation length".into());}
                            let id=u64::from_le_bytes(parts[correlation].as_slice().try_into().unwrap());
                            let participant=if parts.len()==3 {
                                let index=if self.owner.routed {0}else{1};
                                if parts[index].len()!=8 {return Err("native RPC participant length".into());}
                                Some(u64::from_le_bytes(parts[index].as_slice().try_into().unwrap()))
                            }else{None};
                            let payload=parts.pop().unwrap();parts.clear();
                            let entry=pending.get_mut(&id).ok_or("native RPC unknown or duplicate correlation")?;
                            if entry.replies.accept(participant,payload)? {
                                let entry=pending.remove(&id).unwrap();
                                replies.push((entry.complete,entry.replies.finish()));
                            }
                        }
                    }
                    // libzmq's FD is edge-triggered; query EVENTS after draining
                    // to re-arm its notification state before reactor waiting.
                    let events=socket.option(15)?;
                    ready_again=peer_arrived || events&1!=0 || (!waiting_for_peer && !sending.is_empty() && events&2!=0);
                }
                for (complete,payload) in replies {complete.resolve(Ok(payload));}
                if closing && sending.is_empty() && pending.is_empty() {return Ok(());}
                // EVENTS can observe arrivals between EAGAIN and the query;
                // never consume that edge then sleep while work is ready.
                if ready_again {tokio::task::yield_now().await;continue;}
                if !waiting_for_peer {peer_deadline=None;}
                let mut timeout=peer_deadline.map(|deadline|Box::pin(tokio::time::sleep_until(deadline)));
                let readable=self.descriptor.readable();tokio::pin!(readable);
                std::future::poll_fn(|cx| {
                    if timeout.as_mut().is_some_and(|wait|wait.as_mut().poll(cx).is_ready()) {
                        return Poll::Ready(Err("native RPC participant readiness deadline exceeded".into()));
                    }
                    if changed.as_mut().poll(cx).is_ready() {return Poll::Ready(Ok(()));}
                    match readable.as_mut().poll(cx) {
                        Poll::Ready(Ok(mut ready))=>{ready.clear_ready();Poll::Ready(Ok(()))},
                        Poll::Ready(Err(error))=>Poll::Ready(Err(error.to_string())),
                        Poll::Pending=>Poll::Pending,
                    }
                }).await?;
            }
        }.await;
        // Fail closed on a broken/malformed transport; this is not proof that
        // remote business work drained. Preserve the original socket owner.
        let queued = {
            let mut state = self.owner.state.lock().unwrap();
            state.closing = true;
            state.terminal = Some(result.clone());
            std::mem::take(&mut state.requests)
        };
        if let Err(error) = &result {
            for request in queued {
                request.complete.resolve(Err(error.clone()));
            }
            for (_, entry) in pending {
                entry.complete.resolve(Err(error.clone()));
            }
        }
        self.owner.finished.notify_waiters();
    }
}
/// Borrow the existing correlated actor from another Rust runtime owner.
/// This handle does not close the socket or introduce another IO dispatcher.
#[derive(Clone)]
pub struct RpcHandle {
    owner: Arc<Owner>,
}
impl RpcHandle {
    /// Identity of the original socket actor, without creating another owner.
    pub fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner, &other.owner)
    }
    /// Startup protocol capability of this original socket actor.
    pub fn is_routed(&self) -> bool { self.owner.routed }
    pub async fn request(&self, payload: Vec<u8>) -> Result<Vec<u8>, String> {
        single_response(self.owner.submit(payload, None)?).await
    }
    pub async fn request_group(
        &self,
        payload: Vec<u8>,
        participants: Vec<u64>,
    ) -> Result<Replies, String> {
        response(self.owner.submit(payload, Some(participants))?).await
    }
}
pub async fn response(result: Promise<Reply>) -> Reply {
    result
        .await
        .ok_or_else(|| String::from("native RPC response owner stopped"))?
}
pub async fn single_response(result: Promise<Reply>) -> Result<Vec<u8>, String> {
    Ok(response(result).await?.pop().expect("single RPC reply").1)
}
/// Owns the actor lifetime. Borrowed handles never independently close it.
pub struct RpcOwner {
    owner: Arc<Owner>,
}
impl RpcOwner {
    /// Startup-only native socket construction, sharing the exact actor used by
    /// transferred sockets. No Python owner, second dispatcher or polling loop.
    #[cfg(feature = "zmq")]
    pub fn open(
        context: &zmq::Context,
        address: &str,
        bind: bool,
        routed: bool,
        capacity: i32,
        peer_ready_timeout_ms: u64,
    ) -> Result<Self, String> {
        if capacity <= 0 {
            return Err("native RPC capacity must be positive".into());
        }
        let mut socket = context
            .socket(if routed { zmq::ROUTER } else { zmq::DEALER })
            .map_err(|e| e.to_string())?;
        socket.set_linger(0).map_err(|e| e.to_string())?;
        socket.set_sndhwm(capacity).map_err(|e| e.to_string())?;
        socket.set_rcvhwm(capacity).map_err(|e| e.to_string())?;
        if bind {
            socket.bind(address)
        } else {
            socket.connect(address)
        }
        .map_err(|e| e.to_string())?;
        let fd = socket.get_fd().map_err(|e| e.to_string())?;
        let raw = socket.as_mut_ptr() as usize;
        let mut addresses = vec![
            zmq_sys::zmq_send as *const () as usize,
            zmq_sys::zmq_msg_init as *const () as usize,
            zmq_sys::zmq_msg_recv as *const () as usize,
            zmq_sys::zmq_msg_data as *const () as usize,
            zmq_sys::zmq_msg_size as *const () as usize,
            zmq_sys::zmq_msg_close as *const () as usize,
            zmq_sys::zmq_getsockopt as *const () as usize,
            zmq_sys::zmq_errno as *const () as usize,
        ];
        if routed {
            addresses.push(zmq_sys::zmq_setsockopt as *const () as usize);
        }
        // Mutex makes the lifetime holder Sync; all actual IO stays in Actor.
        // Both the socket and function addresses use this linked libzmq.
        unsafe {
            Self::from_raw(
                Arc::new(Mutex::new(socket)),
                raw,
                fd,
                addresses,
                routed,
                peer_ready_timeout_ms,
            )
        }
    }
    /// # Safety
    /// The supplied ABI functions and socket must belong to the same libzmq;
    /// keepalive must retain that library and socket until every handle drops.
    /// No other caller may use the socket after transfer.
    pub unsafe fn from_raw(
        keepalive: Arc<dyn std::any::Any + Send + Sync>,
        socket_ptr: usize,
        fd: i32,
        addresses: Vec<usize>,
        routed: bool,
        peer_ready_timeout_ms: u64,
    ) -> Result<Self, String> {
        if peer_ready_timeout_ms > 300_000 || (peer_ready_timeout_ms > 0 && !routed) {
            return Err(String::from(
                "native RPC peer readiness requires routed mode and a bounded timeout",
            ));
        }
        if socket_ptr == 0
            || fd < 0
            || addresses.len() != if routed { 9 } else { 8 }
            || addresses.contains(&0)
        {
            return Err(String::from(
                "native RPC requires an owned DEALER socket and eight ABI functions",
            ));
        }
        let socket=unsafe {Socket::from_addresses(socket_ptr,&addresses[..8])}?;
        let descriptor = (|| {
            if socket.option(16)? != if routed { 6 } else { 5 } || socket.option(14)? != fd {
                return Err("native RPC socket type/descriptor mismatch".into());
            }
            if routed {
                let set: SetOptionFn = unsafe { std::mem::transmute(addresses[8]) };
                let mandatory = 1i32;
                if unsafe {
                    set(
                        socket_ptr as *mut c_void,
                        33,
                        (&mandatory as *const i32).cast(),
                        std::mem::size_of::<i32>(),
                    )
                } != 0
                {
                    return Err(socket.error("ROUTER_MANDATORY"));
                }
            }
            let duplicate = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            if duplicate < 0 {
                return Err(std::io::Error::last_os_error().to_string());
            }
            let owned = unsafe { OwnedFd::from_raw_fd(duplicate) };
            crate::io::register_fd(owned).map_err(|e| e.to_string())
        })()?;
        let owner = Arc::new(Owner {
            pid: std::process::id(),
            routed,
            peer_ready_timeout_ms,
            state: Mutex::new(State {
                next: 1,
                requests: VecDeque::new(),
                closing: false,
                terminal: None,
            }),
            changed: crate::io::Notify::new(),
            finished: crate::io::Notify::new(),
            _keepalive: keepalive,
        });
        let actor = Actor {
            owner: owner.clone(),
            socket: Mutex::new(socket),
            descriptor,
        };
        crate::io::submit(actor.run()).map_err(|e| e.to_string())?;
        Ok(Self { owner })
    }

    pub fn handle(&self) -> RpcHandle {
        RpcHandle {
            owner: self.owner.clone(),
        }
    }
    pub fn submit(
        &self,
        payload: Vec<u8>,
        participants: Option<Vec<u64>>,
    ) -> Result<Promise<Reply>, String> {
        self.owner.submit(payload, participants)
    }
    /// Defer sealing until this original owner's close stage is polled. Domain
    /// teardown can first await its worker/resource fences without exposing
    /// close authority on borrowed RPC handles or constructing another owner.
    pub fn close_owned(&self) -> impl Future<Output = Result<(), String>> + Send + 'static {
        let owner=self.owner.clone();
        async move {owner.close()?;owner.joined().await}
    }
    pub fn close(&self) -> Result<(), String> {
        self.owner.close()
    }
    pub fn joined(&self) -> impl Future<Output = Result<(), String>> + Send + 'static {
        self.owner.clone().joined()
    }
}
impl Drop for RpcOwner {
    fn drop(&mut self) {
        if self.owner.pid != std::process::id() {
            std::mem::forget(self.owner.clone());
        } else {
            let _ = self.owner.close();
        }
    }
}

#[cfg(test)]
mod participant_tests {
    use super::ReplySet;
    #[test]
    fn group_waits_for_every_physical_ack_in_identity_order() {
        let mut replies = ReplySet::new(Some(vec![9, 3])).unwrap();
        assert!(!replies
            .accept(Some(9), b"application error".to_vec())
            .unwrap());
        assert!(replies.accept(Some(3), b"ok".to_vec()).unwrap());
        assert_eq!(
            replies.finish(),
            vec![(3, b"ok".to_vec()), (9, b"application error".to_vec())]
        );
    }
    #[test]
    fn malformed_or_duplicate_members_are_not_completion() {
        assert!(ReplySet::new(Some(vec![])).is_err());
        assert!(ReplySet::new(Some(vec![1, 1])).is_err());
        assert!(ReplySet::new(Some(vec![u32::MAX as u64 + 1])).is_err());
        let mut replies = ReplySet::new(Some(vec![0, 1])).unwrap();
        assert!(replies.accept(None, vec![]).is_err());
        assert!(replies.accept(Some(2), vec![]).is_err());
        assert!(!replies.accept(Some(0), vec![]).unwrap());
        assert!(replies.accept(Some(0), vec![]).is_err());
        assert!(replies.accept(Some(1), vec![]).unwrap());
    }
    #[test]
    fn legacy_two_frame_contract_is_unchanged() {
        let mut replies = ReplySet::new(None).unwrap();
        assert!(replies.accept(Some(0), vec![]).is_err());
        assert!(replies.accept(None, b"legacy".to_vec()).unwrap());
        assert_eq!(replies.finish(), vec![(0, b"legacy".to_vec())]);
    }
}
