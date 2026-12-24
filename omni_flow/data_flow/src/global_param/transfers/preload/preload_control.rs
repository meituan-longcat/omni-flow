//! Nonblocking bounded control state polled by the original worker/watcher.
use super::*;
use super::preload_protocol::{Desired,Update,Updates};
use crate::lifecycle::RequestScope;
use std::{io::{Read,Write},net::{TcpStream,Shutdown}};

struct State {channel:TcpStream,input:Vec<u8>,output:Vec<u8>,written:usize,updates:Updates,closed:bool,frame_bound:usize}
pub(super) struct Control {state:Mutex<State>,scope:Arc<RequestScope>,close:Box<dyn Fn()+Send+Sync>}
impl Control {
    pub fn new(channel:TcpStream,scope:Arc<RequestScope>,max_pages:usize,max_bytes:usize,collection_timeout:std::time::Duration,close:Box<dyn Fn()+Send+Sync>)->Result<Arc<Self>> {
        channel.set_nonblocking(true)?;
        Ok(Arc::new(Self {state:Mutex::new(State {channel,input:vec![],output:vec![],written:0,
            updates:Updates::with_timeout(max_pages,max_bytes,collection_timeout)?,closed:false,frame_bound:crate::global_param::limits::PRELOAD_CONTROL_FRAME_BYTES}),scope,close}))
    }
    pub fn session_id(&self)->Option<&str> {self.scope.session_id()}
    pub fn pending_input(&self)->bool {let state=self.state.lock();!state.input.is_empty() || state.updates.pending()}
    pub fn bound_input(&self,bytes:usize) {let mut state=self.state.lock();state.frame_bound=state.frame_bound.min(bytes);}
    pub fn poll(&self)->Result<bool> {
        let result=self.poll_inner();
        if result.is_err() {self.cancel();}
        result
    }
    fn poll_inner(&self)->Result<bool> {
        let mut state=self.state.lock();if state.closed {return Err(DataFlowError::Cancelled);}
        self.scope.check()?;
        state.updates.check_deadline(std::time::Instant::now())?;
        let mut bytes=[0u8;16384];
        let mut read_capped=true;
        // Per-poll bytes/work are bounded even if a trusted peer floods updates.
        for _ in 0..4 {
            match state.channel.read(&mut bytes) {
                Ok(0)=>return Err(DataFlowError::Cancelled),
                Ok(count)=>{
                    state.updates.observe_input(std::time::Instant::now())?;
                    if state.input.len().saturating_add(count)>state.frame_bound {return Err(DataFlowError::Invalid("preload control frame bound".into()));}
                    state.input.extend_from_slice(&bytes[..count]);
                },
                Err(error) if error.kind()==std::io::ErrorKind::WouldBlock=>{read_capped=false;break;},
                Err(error) if error.kind()==std::io::ErrorKind::Interrupted=>continue,
                Err(error)=>return Err(error.into()),
            }
        }
        if state.input.len()>crate::global_param::limits::PRELOAD_CONTROL_FRAME_BYTES {return Err(DataFlowError::Invalid("preload control frame bound".into()));}
        let mut parsed=0usize;
        for _ in 0..16 {
            let Some(end)=state.input.iter().position(|byte|*byte==b'\n') else {break};
            let update:Update=serde_json::from_slice(&state.input[..end])?;
            state.updates.accept(update)?;state.input.drain(..=end);
            parsed+=1;
        }
        let parse_capped=parsed==16 && state.input.contains(&b'\n');
        // Accepting a complete version disarms its collection deadline, but
        // the same read may also contain the start of the next command.
        if !state.input.is_empty() {state.updates.observe_input(std::time::Instant::now())?;}
        while state.written<state.output.len() {
            let State {channel,output,written,..}=&mut *state;
            match channel.write(&output[*written..]) {
                Ok(0)=>return Err(DataFlowError::Cancelled),Ok(count)=>*written+=count,
                Err(error) if error.kind()==std::io::ErrorKind::WouldBlock=>break,
                Err(error) if error.kind()==std::io::ErrorKind::Interrupted=>continue,
                Err(error)=>return Err(error.into()),
            }
        }
        if state.written==state.output.len() {state.output.clear();state.written=0;}
        Ok(read_capped || parse_capped)
    }
    pub fn take(&self)->Option<Desired> {
        let mut state=self.state.lock();
        // Cancellation may race between poll and dispatch. Descriptors still
        // in the collector have no IO fence and must not escape a closed job.
        if state.closed || self.scope.check().is_err() {state.updates.discard();return None;}
        state.updates.take()
    }
    pub fn ready(&self,version:u64)->Result<()> {
        let mut state=self.state.lock();if state.closed {return Err(DataFlowError::Cancelled);}
        self.scope.check()?;
        // A slow peer cannot make completion acknowledgements an unbounded queue.
        if !state.output.is_empty() {return Err(DataFlowError::RemoteBusy("preload completion acknowledgement blocked".into()));}
        state.output=serde_json::to_vec(&serde_json::json!({"state":"ready","version":version}))?;
        state.output.push(b'\n');Ok(())
    }
    pub fn cancel(&self) {
        let mut state=self.state.lock();if state.closed {return;}
        state.closed=true;state.updates.discard();state.input.clear();state.output.clear();state.written=0;
        let _=state.channel.shutdown(Shutdown::Both);drop(state);
        self.scope.cancel();(self.close)();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{net::TcpListener,sync::atomic::{AtomicUsize,Ordering}};

    #[test]
    fn cancellation_between_poll_and_take_cannot_dispatch_collected_commands() {
        for cancel_owner in [false,true] {
            let listener=TcpListener::bind("127.0.0.1:0").unwrap();
            let mut peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (channel,_)=listener.accept().unwrap();
            let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,
                Arc::new(std::sync::atomic::AtomicBool::new(false))));
            let closes=Arc::new(AtomicUsize::new(0));let counter=closes.clone();
            let control=Control::new(channel,scope.clone(),8,16384,std::time::Duration::from_secs(300),
                Box::new(move|| {counter.fetch_add(1,Ordering::SeqCst);})).unwrap();
            peer.write_all(b"{\"version\":1,\"offset\":0,\"pages\":[],\"sources\":[],\"complete\":true}\n").unwrap();
            control.poll().unwrap();
            assert_eq!(control.state.lock().updates.take().unwrap().version,1);
            // Restore the collected command without relying on TCP timing.
            control.state.lock().updates.accept(Update {version:2,offset:0,pages:vec![],sources:vec![],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
            if cancel_owner {scope.cancel();} else {control.cancel();}
            assert!(control.take().is_none(),"cancellation must revoke pending dispatch");
            control.cancel();control.cancel();
            assert_eq!(closes.load(Ordering::SeqCst),1);
            assert!(control.poll().is_err());
            assert!(control.ready(2).is_err());
        }
    }

    #[test]
    fn poll_reports_more_when_read_hits_bounded_cap() {
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (channel,_)=listener.accept().unwrap();
        let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,
            Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let control=Control::new(channel,scope,1024,512*1024,std::time::Duration::from_secs(300),Box::new(||{})).unwrap();
        let mut payload=vec![b' ';80*1024];
        payload.extend_from_slice(b"{\"version\":1,\"offset\":0,\"pages\":[],\"sources\":[],\"complete\":true}\n");
        peer.write_all(&payload).unwrap();
        assert!(control.poll().unwrap(),"capped 64KiB read must report more buffered data");
        assert!(control.take().is_none());
        assert!(!control.poll().unwrap(),"draining to WouldBlock must clear has_more");
        assert_eq!(control.take().unwrap().version,1);
    }
}
