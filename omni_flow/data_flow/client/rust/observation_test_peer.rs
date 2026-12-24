//! Scriptable observation peer using the production native multiplex transport.
use std::{io, os::unix::net::UnixListener, sync::{Arc,atomic::{AtomicBool,Ordering},mpsc}, thread, time::Duration};
use serde_json::Value;
use omni_native_runtime::{io::multiplex, promise::{promise,Resolver}};

pub(crate) struct Peer {
    requests:mpsc::Receiver<(Value,Resolver<Value>)>,
    reply:Option<Resolver<Value>>,
    // Keep all accepted native observation shard connections alive while the script runs.
    servers:Arc<parking_lot::Mutex<Vec<Arc<multiplex::Server>>>>,
    closing:Arc<AtomicBool>,
    accept_thread:Option<thread::JoinHandle<()>>,
}
impl Peer {
    pub(crate) fn accept(listener:UnixListener)->Self {
        let (stream,_)=listener.accept().unwrap();
        let (send,requests)=mpsc::channel();
        let make_dispatch=move |send:mpsc::Sender<(Value,Resolver<Value>)>| -> multiplex::Dispatch {
            Arc::new(move |bytes,_disconnect| {
                let (reply,response)=promise();
                let request=serde_json::from_slice(&bytes).unwrap();
                let _=send.send((request,reply));
                Box::pin(async move {
                    let value=response.await.ok_or_else(||io::Error::new(io::ErrorKind::UnexpectedEof,"mock response dropped"))?;
                    Ok(serde_json::to_vec(&value).unwrap())
                })
            })
        };
        let first=multiplex::serve(stream,multiplex::Limits {max_in_flight:128,max_frame_bytes:4*1024*1024,
            framing_timeout:Duration::from_secs(5)},make_dispatch(send.clone())).unwrap();
        let servers=Arc::new(parking_lot::Mutex::new(vec![first]));
        let closing=Arc::new(AtomicBool::new(false));
        let _=listener.set_nonblocking(true);
        let servers_bg=servers.clone();
        let closing_bg=closing.clone();
        let accept_thread=thread::spawn(move || {
            while !closing_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream,_))=>{
                        let _=stream.set_nonblocking(false);
                        if let Ok(server)=multiplex::serve(stream,multiplex::Limits {max_in_flight:128,max_frame_bytes:4*1024*1024,
                            framing_timeout:Duration::from_secs(5)},make_dispatch(send.clone())) {
                            servers_bg.lock().push(server);
                        }
                    }
                    Err(err) if err.kind()==io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(1)),
                    Err(_) => break,
                }
            }
        });
        Self {requests,reply:None,servers,closing,accept_thread:Some(accept_thread)}
    }
    pub(crate) fn request(&mut self)->Value {
        self.request_optional().expect("observation peer closed")
    }
    pub(crate) fn request_optional(&mut self)->Option<Value> {
        assert!(self.reply.is_none(),"previous observation must receive a reply");
        let deadline=std::time::Instant::now()+Duration::from_secs(5);
        loop {
            assert!(std::time::Instant::now()<deadline,"observation request timed out");
            match self.requests.recv_timeout(Duration::from_millis(100)) {
                Ok((value,reply))=>{self.reply=Some(reply);return Some(value)},
                Err(mpsc::RecvTimeoutError::Disconnected)=>return None,
                Err(mpsc::RecvTimeoutError::Timeout) if {let guard=self.servers.lock(); !guard.is_empty() && guard.iter().all(|s|s.is_finished())}=>return None,
                Err(mpsc::RecvTimeoutError::Timeout)=>{},
            }
        }
    }
    pub(crate) fn reply(&mut self,value:Value) {
        assert!(self.reply.take().unwrap().resolve(value));
    }
}
impl Drop for Peer {
    fn drop(&mut self) {
        // Resolve/drop all script responders before draining native dispatch.
        self.reply.take();
        while self.requests.try_recv().is_ok() {}
        self.closing.store(true,Ordering::Release);
        if let Some(thread)=self.accept_thread.take() {let _=thread.join();}
        // The script's final reply has only been queued. Keep the connection
        // alive until the client closes it; every fixture closes its client
        // before joining the script thread. Bound failure cleanup as well.
        let deadline=std::time::Instant::now()+Duration::from_secs(5);
        while self.servers.lock().iter().any(|s|!s.is_finished()) && std::time::Instant::now()<deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        for server in self.servers.lock().iter() {server.close();}
    }
}
pub(crate) fn serve_replies(listener:UnixListener,expected:&'static str,replies:Vec<Value>)->std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut peer=Peer::accept(listener);
        for reply in replies {
            let request=peer.request();assert_eq!(request["method"],expected);
            peer.reply(serde_json::json!({"status":"ok","data":reply}));
        }
    })
}
