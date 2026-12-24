//! Native owner-lifetime handle. Keep one per client scope, independently of
//! submit/poll sockets. Dropping it closes the owner; it never reconnects or
//! creates a replacement identity behind the caller's back.
use crate::{global_param::transfers::OwnerToken, types::{DataFlowError, Result}};
use serde::Deserialize;
use std::{io::Read, path::Path, time::{Duration, Instant}};
use super::client::ClientConnection;

pub struct OwnerHandle { token: OwnerToken, endpoint:String, _stream: ClientConnection }
#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
enum Greeting { Ok { data: Identity }, Error { kind: String, message: String } }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity { owner: OwnerToken, endpoint:String,#[serde(default)] wire_revision:u32 }

impl OwnerHandle {
    /// Timeout bounds receiving the greeting after Unix connect, not business
    /// operations or the lifetime of an idle owner. No stream clone is exposed.
    pub fn connect(socket: &Path, greeting_timeout: Duration) -> Result<Self> {
        if greeting_timeout.is_zero() || greeting_timeout > Duration::from_secs(60) {
            return Err(DataFlowError::Invalid("owner greeting timeout".into()));
        }
        // Install the disconnect guard before reading so all handshake errors
        // signal abandonment too, even during an unrelated fork/exec.
        let mut stream = ClientConnection::connect(&super::protocol::owner_socket(socket))?;
        let deadline = Instant::now() + greeting_timeout;
        let mut input = Vec::new(); let mut bytes = [0;256];
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() { return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "owner greeting deadline").into()); }
            stream.set_read_timeout(Some(remaining))?;
            let n = match stream.read(&mut bytes) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                result => result?,
            };
            if n == 0 { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "owner greeting unavailable").into()); }
            input.extend_from_slice(&bytes[..n]);
            if input.len() > 4096 { return Err(DataFlowError::Invalid("oversized owner greeting".into())); }
            if let Some(end) = input.iter().position(|b| *b == b'\n') {
                if end + 1 != input.len() { return Err(DataFlowError::Invalid("extra owner greeting bytes".into())); }
                break;
            }
        }
        let identity = Self::parse_greeting(&input)?;
        stream.set_read_timeout(None)?;
        Ok(Self { token:identity.owner, endpoint:identity.endpoint, _stream: stream })
    }
    /// Request-time owner admission uses the shared readiness runtime. The
    /// disconnect guard lives inside the owned IO task, including ACK loss or
    /// observer cancellation; no replacement owner is opened on failure.
    pub async fn connect_async(socket:&Path,greeting_timeout:Duration)->Result<Self> {
        if greeting_timeout.is_zero() || greeting_timeout>Duration::from_secs(60) {
            return Err(DataFlowError::Invalid("owner greeting timeout".into()));
        }
        let path=super::protocol::owner_socket(socket);
        omni_native_runtime::io::submit(async move {
            tokio::time::timeout(greeting_timeout,async move {
                use tokio::io::AsyncReadExt;
                let stream=tokio::net::UnixStream::connect(path).await?.into_std()?;
                let guard=ClientConnection::from_stream(stream);
                // Keep the original disconnect guard while readiness owns a
                // duplicate; cancellation must shutdown even inherited FDs.
                let mut reader=tokio::net::UnixStream::from_std(guard.try_clone()?)?;
                let mut input=Vec::new();let mut bytes=[0u8;256];
                loop {
                    let n=reader.read(&mut bytes).await?;
                    if n==0 {return Err(DataFlowError::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof,"owner greeting unavailable")));}
                    input.extend_from_slice(&bytes[..n]);
                    if input.len()>4096 {return Err(DataFlowError::Invalid("oversized owner greeting".into()));}
                    if let Some(end)=input.iter().position(|b|*b==b'\n') {
                        if end+1!=input.len() {return Err(DataFlowError::Invalid("extra owner greeting bytes".into()));}
                        break;
                    }
                }
                let identity=Self::parse_greeting(&input)?;
                drop(reader);
                guard.set_nonblocking(false)?;
                Ok(Self {token:identity.owner,endpoint:identity.endpoint,_stream:guard})
            }).await.map_err(|_|DataFlowError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut,"owner greeting deadline")))?
        })?.await.ok_or_else(||DataFlowError::Transfer("owner greeting runtime stopped".into()))?
    }
    fn parse_greeting(input:&[u8])->Result<Identity> {
        let identity=match serde_json::from_slice::<Greeting>(input)? {
            Greeting::Ok {data}=>data,
            Greeting::Error {kind,message}=>return Err(DataFlowError::Transfer(format!("owner greeting {kind}: {message}"))),
        };
        if identity.wire_revision!=crate::protocol::SERVICE_WIRE_REVISION {
            return Err(DataFlowError::Invalid(format!("MM service wire revision mismatch: SDK={} daemon={}; deploy matching SDK and daemon",
                crate::protocol::SERVICE_WIRE_REVISION,identity.wire_revision)));
        }
        if identity.owner.epoch==0 || identity.owner.id==0 {return Err(DataFlowError::Invalid("zero owner identity".into()));}
        if identity.endpoint.is_empty() || identity.endpoint.len()>512 {return Err(DataFlowError::Invalid("owner endpoint bounds".into()));}
        Ok(identity)
    }
    /// Observe the original admitted owner connection, never a replacement
    /// socket or request RPC. The duplicate does not own shutdown; dropping
    /// the original handle still wakes this observer through shutdown(2).
    pub fn observe_disconnect(&self)->Result<omni_native_runtime::promise::Promise<Result<()>>> {
        let stream=self._stream.try_clone()?;
        stream.set_nonblocking(true)?;
        Ok(omni_native_runtime::io::submit(async move {
            use tokio::io::AsyncReadExt;
            let mut stream=tokio::net::UnixStream::from_std(stream)?;
            match stream.read(&mut [0u8;1]).await {
                Ok(0)=>Ok(()),
                Err(error) if matches!(error.kind(),std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted)=>Ok(()),
                Ok(_)=>Err(DataFlowError::Invalid("unexpected bytes on admitted owner connection".into())),
                Err(error)=>Err(error.into()),
            }
        })?)
    }
    pub fn endpoint(&self)->&str {&self.endpoint}
    pub fn token(&self) -> OwnerToken { self.token }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write, os::unix::net::{UnixListener, UnixStream}, thread};

    #[test]
    fn greeting_requires_original_endpoint_and_nonzero_incarnation() {
        let valid=serde_json::json!({"status":"ok","data":{"owner":{"epoch":7,"id":3},"endpoint":"10.0.0.1:9000","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}});
        let parsed=OwnerHandle::parse_greeting(&serde_json::to_vec(&valid).unwrap()).unwrap();
        assert_eq!(parsed.endpoint,"10.0.0.1:9000");assert_eq!(parsed.owner.epoch,7);
        for invalid in [serde_json::Value::Null,serde_json::json!(""),serde_json::json!("x".repeat(513))] {
            let mut value=valid.clone();value["data"]["endpoint"]=invalid;
            assert!(OwnerHandle::parse_greeting(&serde_json::to_vec(&value).unwrap()).is_err());
        }
        let mut legacy=valid.clone();legacy["data"].as_object_mut().unwrap().remove("endpoint");
        assert!(OwnerHandle::parse_greeting(&serde_json::to_vec(&legacy).unwrap()).is_err());
        let mut stale=valid;stale["data"]["owner"]["epoch"]=serde_json::json!(0);
        assert!(OwnerHandle::parse_greeting(&serde_json::to_vec(&stale).unwrap()).is_err());
    }

    #[test]
    fn owner_wire_revision_mismatch_closes_original_connection_before_admission() {
        for asynchronous in [false,true] {for revision in [None,Some(0),Some(crate::protocol::SERVICE_WIRE_REVISION+1)] {
            let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("service");
            let listener=UnixListener::bind(super::super::protocol::owner_socket(&socket)).unwrap();
            let server=thread::spawn(move || {
                let (mut stream,_)=listener.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut greeting=serde_json::json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm"}});
                if let Some(revision)=revision {greeting["data"]["wire_revision"]=serde_json::json!(revision);}
                writeln!(stream,"{greeting}").unwrap();
                assert_eq!(stream.read(&mut [0;1]).unwrap(),0,"failed greeting must abandon the original owner");
            });
            let result=if asynchronous {omni_native_runtime::task::block_on(OwnerHandle::connect_async(&socket,Duration::from_secs(5)))}
                else {OwnerHandle::connect(&socket,Duration::from_secs(5))};
            assert!(matches!(result,Err(DataFlowError::Invalid(message)) if message.contains("wire revision mismatch")));
            server.join().unwrap();
        }}
    }

    #[test]
    fn async_owner_c32_delayed_greetings_survive_observer_drop_and_close() {
        use std::future::Future;
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("service");
        let listener=UnixListener::bind(super::super::protocol::owner_socket(&socket)).unwrap();
        let (accepted,ready)=std::sync::mpsc::channel();let (release,wait)=std::sync::mpsc::channel();
        let server=thread::spawn(move || {
            let mut streams=Vec::new();
            for _ in 0..32 {
                let (stream,_)=listener.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();streams.push(stream);
            }
            accepted.send(()).unwrap();wait.recv_timeout(Duration::from_secs(5)).unwrap();
            for (index,stream) in streams.iter_mut().enumerate() {
                writeln!(stream,"{}",serde_json::json!({"status":"ok","data":{"owner":{"epoch":1,"id":index+1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            }
            for mut stream in streams {assert_eq!(stream.read(&mut [0;1]).unwrap(),0);}
        });
        let mut observers=(0..32).map(|_|Box::pin(OwnerHandle::connect_async(&socket,Duration::from_secs(5)))).collect::<Vec<_>>();
        let mut cx=std::task::Context::from_waker(std::task::Waker::noop());
        for observer in &mut observers {assert!(observer.as_mut().poll(&mut cx).is_pending());}
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        // All owner handshakes are parked; readiness workers still run work.
        assert_eq!(omni_native_runtime::io::submit(async {42}).unwrap().blocking_wait(),Some(42));
        drop(observers.pop());
        release.send(()).unwrap();
        let mut ids=std::collections::BTreeSet::new();
        for observer in observers {
            let owner=omni_native_runtime::task::block_on(observer).unwrap();
            assert_eq!(owner.token().epoch,1);assert!(ids.insert(owner.token().id));
            drop(owner);
        }
        assert_eq!(ids.len(),31);server.join().unwrap();
    }
    #[test]
    fn async_owner_rejects_bad_or_unfinished_greetings_and_disconnects() {
        for greeting in [b"not-json\n".to_vec(),vec![b'x';1025],
            b"{\"status\":\"ok\",\"data\":{\"owner\":{\"epoch\":0,\"id\":1}}}\n".to_vec(),b"{".to_vec()] {
            let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("service");
            let listener=UnixListener::bind(super::super::protocol::owner_socket(&socket)).unwrap();
            let server=thread::spawn(move || {
                let (mut stream,_)=listener.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                stream.write_all(&greeting).unwrap();
                let result=stream.read(&mut [0;1]);
                assert!(matches!(result,Ok(0)) || result.is_err_and(|e|e.kind()==std::io::ErrorKind::ConnectionReset));
            });
            assert!(omni_native_runtime::task::block_on(OwnerHandle::connect_async(&socket,Duration::from_millis(100))).is_err());
            server.join().unwrap();
        }
    }
    #[test]
    fn dropping_owner_signals_eof_even_with_a_duplicated_descriptor() {
        use std::os::fd::AsRawFd;
        let (stream, mut peer) = UnixStream::pair().unwrap();
        assert_ne!(unsafe { libc::fcntl(stream.as_raw_fd(), libc::F_GETFD) } & libc::FD_CLOEXEC, 0);
        let owner = OwnerHandle { token: OwnerToken { epoch: 1, id: 1 }, endpoint:"test-mm".into(), _stream: ClientConnection::from_stream(stream) };
        // Same socket reference as fork, without holding unrelated parallel
        // tests' sockets and flock files open. Real fork is tested separately.
        let _inherited = owner._stream.try_clone().unwrap();
        peer.set_nonblocking(true).unwrap();
        assert_eq!(peer.read(&mut [0;1]).unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
        drop(owner);
        assert_eq!(peer.read(&mut [0;1]).unwrap(), 0, "Drop must not wait for the unrelated child to exec");
    }

    #[test]
    fn malformed_or_oversized_greeting_drops_connection_without_reconnect() {
        for greeting in [
            b"{\"status\":\"ok\",\"data\":{\"owner\":{\"epoch\":0,\"id\":1}}}\n".to_vec(),
            b"{\"status\":\"ok\",\"data\":{\"owner\":{\"epoch\":1,\"id\":1,\"extra\":1}}}\n".to_vec(),
            vec![b'x';1025], b"not-json\n".to_vec(),
        ] {
            let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("service");
            let listener = UnixListener::bind(super::super::protocol::owner_socket(&socket)).unwrap();
            let server = thread::spawn(move || {
                let (mut stream,_) = listener.accept().unwrap(); stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                stream.write_all(&greeting).unwrap();
                // Some greetings leave unread bytes: reset or EOF both prove
                // that the failed handle did not keep its owner alive.
                let result = stream.read(&mut [0;1]);
                assert!(matches!(result, Ok(0)) || result.is_err_and(|e| e.kind()==std::io::ErrorKind::ConnectionReset));
            });
            assert!(OwnerHandle::connect(&socket,Duration::from_secs(1)).is_err()); server.join().unwrap();
        }
    }

    #[test]
    fn unfinished_greeting_times_out_and_closes_connection() {
        for delayed in [false,true] {
            let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("service");
            let listener = UnixListener::bind(super::super::protocol::owner_socket(&socket)).unwrap();
            let (expired,wait_expired) = std::sync::mpsc::channel();
            let server = thread::spawn(move || {
                let (mut stream,_) = listener.accept().unwrap(); stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                if delayed { wait_expired.recv_timeout(Duration::from_secs(2)).unwrap(); }
                // The SDK's deadline starts at connect, not at this thread's
                // first write. A late server sees the already-closed client.
                let written = stream.write_all(b"{"); // never finish the greeting
                if delayed { assert!(written.is_err()); }
                if let Err(error) = written {
                    assert!(matches!(error.kind(),std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset));
                }
                assert_eq!(stream.read(&mut [0;1]).unwrap(),0);
            });
            assert!(matches!(OwnerHandle::connect(&socket,Duration::from_millis(30)),
                Err(DataFlowError::Io(error)) if matches!(error.kind(),std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock)));
            if delayed { expired.send(()).unwrap(); }
            server.join().unwrap();
            assert!(OwnerHandle::connect(&socket,Duration::ZERO).is_err());
        }
    }
}
