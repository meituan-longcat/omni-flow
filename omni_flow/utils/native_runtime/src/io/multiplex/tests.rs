use super::*;
use std::{io::{Read,Write},os::unix::net::{UnixListener,UnixStream as StdStream},sync::mpsc as channel,thread,time::Instant};
use crate::task::block_on;
struct Directory(PathBuf);
impl Directory {
    fn new()->Self {
        static NEXT:AtomicUsize=AtomicUsize::new(0);
        let path=std::env::temp_dir().join(format!("native-mux-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        std::fs::create_dir(&path).unwrap();Self(path)
    }
}
impl Drop for Directory {fn drop(&mut self) {let _=std::fs::remove_dir_all(&self.0);}}
fn limits(n:usize)->Limits {Limits {max_in_flight:n,max_frame_bytes:1024,framing_timeout:Duration::from_secs(2)}}
fn fixture(limits:Limits,dispatch:Dispatch)->(Directory,Arc<Client>,Arc<Server>) {
    let dir=Directory::new();let path=dir.0.join("socket");let listener=UnixListener::bind(&path).unwrap();
    let client=block_on(Client::connect(path,limits)).unwrap();
    let server=serve(listener.accept().unwrap().0,limits,dispatch).unwrap();(dir,client,server)
}
fn bytes(pending:Promise<io::Result<Vec<u8>>>)->Vec<u8> {pending.blocking_wait().unwrap().unwrap()}
fn wait(mut condition:impl FnMut()->bool) {
    let deadline=Instant::now()+Duration::from_secs(3);
    while !condition() {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));}
}

#[test]
fn c32_ready_responses_bypass_slow_first_subscription_on_one_connection() {
    let (release,gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));
    let (entered,seen)=channel::channel();
    let dispatch:Dispatch=Arc::new(move |value,_| {
        let gate=gate.clone();let entered=entered.clone();
        Box::pin(async move {
            if value==[0] {let pending=gate.lock().unwrap().take().unwrap();entered.send(()).unwrap();pending.await.unwrap();}
            Ok(value)
        })
    });
    let (_dir,client,server)=fixture(limits(32),dispatch);
    let first=client.exchange(vec![0]).unwrap();seen.recv_timeout(Duration::from_secs(2)).unwrap();
    let rest=(1..32).map(|id|(id,client.exchange(vec![id]).unwrap())).collect::<Vec<_>>();
    for (id,pending) in rest {assert_eq!(bytes(pending),vec![id]);}
    assert!(!first.is_ready());release.resolve(());assert_eq!(bytes(first),vec![0]);
    client.close();wait(||server.is_finished());
}

#[test]
fn abandoned_observer_retains_admission_until_reply_and_releases_before_wake() {
    let (release,gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));
    let (entered,seen)=channel::channel();
    let dispatch:Dispatch=Arc::new(move |value,_| {
        let gate=gate.clone();let entered=entered.clone();
        Box::pin(async move {
            if value==[0] {let pending=gate.lock().unwrap().take().unwrap();entered.send(()).unwrap();pending.await.unwrap();}
            Ok(value)
        })
    });
    let (_dir,client,server)=fixture(limits(1),dispatch);
    drop(client.exchange(vec![0]).unwrap());seen.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(client.exchange(vec![1]).err().unwrap().kind(),io::ErrorKind::WouldBlock);
    release.resolve(());wait(||client.capacity.available_permits()==1);
    assert_eq!(bytes(client.exchange(vec![2]).unwrap()),vec![2]);
    client.close();wait(||server.is_finished());
}

#[test]
fn disconnect_notifies_observation_but_server_join_still_drains_accepted_dispatch() {
    let (release,gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));
    let (entered,seen)=channel::channel();let (disconnected,detached)=channel::channel();
    let dispatch:Dispatch=Arc::new(move |_,stop| {
        let gate=gate.clone();let entered=entered.clone();let disconnected=disconnected.clone();
        Box::pin(async move {
            let pending=gate.lock().unwrap().take().unwrap();entered.send(()).unwrap();
            stop.cancelled().await;disconnected.send(()).unwrap();pending.await.unwrap();Ok(vec![])
        })
    });
    let (_dir,client,server)=fixture(limits(1),dispatch);
    let pending=client.exchange(vec![]).unwrap();seen.recv_timeout(Duration::from_secs(2)).unwrap();
    server.close();detached.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(!server.is_finished(),"disconnect must not abandon accepted physical work");
    let failure=pending.blocking_wait().unwrap().unwrap_err();assert!(failure.to_string().contains("physical completion is not confirmed"));
    release.resolve(());block_on(server.join()).unwrap();assert!(server.is_finished());
}

#[test]
fn idle_subscription_has_no_execution_deadline() {
    let (release,gate)=promise();let gate=Arc::new(Mutex::new(Some(gate)));let (entered,seen)=channel::channel();
    let dispatch:Dispatch=Arc::new(move |value,_| {
        let pending=gate.lock().unwrap().take().unwrap();let entered=entered.clone();
        Box::pin(async move {entered.send(()).unwrap();pending.await.unwrap();Ok(value)})
    });
    let mut bounds=limits(1);bounds.framing_timeout=Duration::from_millis(20);
    let (_dir,client,server)=fixture(bounds,dispatch);let pending=client.exchange(vec![7]).unwrap();
    seen.recv_timeout(Duration::from_secs(2)).unwrap();thread::sleep(Duration::from_millis(80));
    assert!(!pending.is_ready());release.resolve(());assert_eq!(bytes(pending),vec![7]);
    client.close();wait(||server.is_finished());
}

fn raw_read(stream:&mut StdStream)->Frame {
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();let mut header=[0;HEADER];stream.read_exact(&mut header).unwrap();
    let mut bytes=vec![0;u32::from_be_bytes(header[16..20].try_into().unwrap()) as usize];stream.read_exact(&mut bytes).unwrap();
    Frame {id:u64::from_be_bytes(header[8..16].try_into().unwrap()),bytes}
}
fn raw_frame(id:u64,body:&[u8])->Vec<u8> {
    let mut result=Vec::new();result.extend(MAGIC);result.extend(VERSION.to_be_bytes());result.extend([0,0]);
    result.extend(id.to_be_bytes());result.extend((body.len() as u32).to_be_bytes());result.extend(body);result
}
#[test]
fn corrupt_or_duplicate_reply_fails_all_unsettled_correlations_without_replay() {
    for mode in ["unknown","duplicate","version","oversized","partial","eof"] {
        let dir=Directory::new();let path=dir.0.join("socket");let listener=UnixListener::bind(&path).unwrap();
        let mut bounds=limits(2);bounds.framing_timeout=Duration::from_millis(30);
        let client=block_on(Client::connect(path,bounds)).unwrap();
        let mut stream=listener.accept().unwrap().0;
        let first=client.exchange(vec![1]).unwrap();let second=client.exchange(vec![2]).unwrap();
        let a=raw_read(&mut stream);let b=raw_read(&mut stream);assert!(a.id<b.id);
        match mode {
            "unknown"=>stream.write_all(&raw_frame(999,b"bad")).unwrap(),
            "duplicate"=>{stream.write_all(&raw_frame(a.id,b"ok")).unwrap();stream.write_all(&raw_frame(a.id,b"again")).unwrap();},
            "version"=>{let mut frame=raw_frame(a.id,b"");frame[5]=2;stream.write_all(&frame).unwrap();},
            "oversized"=>{let mut frame=raw_frame(a.id,b"");frame[16..20].copy_from_slice(&2048u32.to_be_bytes());stream.write_all(&frame).unwrap();},
            "partial"=>stream.write_all(b"O").unwrap(),
            _=>stream.shutdown(std::net::Shutdown::Both).unwrap(),
        }
        let first=first.blocking_wait().unwrap();if mode=="duplicate" {assert_eq!(first.unwrap(),b"ok");} else {assert!(first.is_err(),"{mode}");}
        assert!(second.blocking_wait().unwrap().is_err(),"{mode}");
        assert!(client.exchange(vec![3]).is_err(),"dead channel must not reconnect");
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();assert_eq!(stream.read(&mut [0]).unwrap(),0);
    }
}

#[test]
fn duplicate_request_and_excess_inflight_fail_session_and_drain_subscribers() {
    for duplicate in [false,true] {
        let (a,mut peer)=StdStream::pair().unwrap();let (entered,seen)=channel::channel();
        let dispatch:Dispatch=Arc::new(move |_,stop| {let entered=entered.clone();Box::pin(async move {entered.send(()).unwrap();stop.cancelled().await;Ok(vec![])})});
        let server=serve(a,limits(1),dispatch).unwrap();
        peer.write_all(&raw_frame(1,b"wait")).unwrap();seen.recv_timeout(Duration::from_secs(2)).unwrap();
        peer.write_all(&raw_frame(if duplicate {1} else {2},b"extra")).unwrap();
        assert!(block_on(server.join()).is_err());assert!(server.is_finished());
    }
}

#[test]
fn panic_and_oversized_dispatch_reply_settle_client_and_drain_server() {
    for panic in [false,true] {
        let dispatch:Dispatch=Arc::new(move |_,_|Box::pin(async move {if panic {panic!("injected dispatch panic");}Ok(vec![0;2048])}));
        let (_dir,client,server)=fixture(limits(1),dispatch);
        assert!(client.exchange(vec![]).unwrap().blocking_wait().unwrap().is_err());
        assert!(block_on(server.join()).is_err());assert!(server.is_finished());
    }
}
