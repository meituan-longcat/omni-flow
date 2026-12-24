use super::framed::Pool;
use std::{io::{BufRead, BufReader, Write}, os::unix::net::UnixListener, sync::{mpsc, atomic::{AtomicUsize,Ordering}}, thread, time::Duration};
struct Directory(std::path::PathBuf);
impl Directory {
    fn new()->Self {
        static NEXT:AtomicUsize=AtomicUsize::new(0);
        let path=std::env::temp_dir().join(format!("bridge-io-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        std::fs::create_dir(&path).unwrap();Self(path)
    }
}
impl Drop for Directory {fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
fn pool(path:std::path::PathBuf,n:usize,bound:usize)->std::sync::Arc<Pool>{Pool::new(path,n,bound,1024,Duration::from_secs(3)).unwrap()}
fn read(stream:&mut std::os::unix::net::UnixStream){let mut line=String::new();BufReader::new(stream).read_line(&mut line).unwrap();assert_eq!(line,"request\n");}
#[test]
fn c32_waits_do_not_occupy_io_workers_or_starve_control() {
    let dir=Directory::new();let data_path=dir.0.join("data");let control_path=dir.0.join("control");
    let data=UnixListener::bind(&data_path).unwrap();let control=UnixListener::bind(&control_path).unwrap();
    let (all_tx,all_rx)=mpsc::channel();let (drain_tx,drain_rx)=mpsc::channel();
    let server=thread::spawn(move||{
        let mut streams=Vec::new();
        for _ in 0..32 {let (mut stream,_)=data.accept().unwrap();read(&mut stream);streams.push(stream);}
        all_tx.send(()).unwrap();drain_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        for stream in &mut streams {stream.write_all(b"done\n").unwrap();}
    });
    let control_server=thread::spawn(move||{let (mut stream,_)=control.accept().unwrap();read(&mut stream);stream.write_all(b"control\n").unwrap();});
    let data=pool(data_path,32,32);let control=pool(control_path,1,1);
    let pending=(0..32).map(|_|data.exchange(b"request\n".to_vec()).unwrap()).collect::<Vec<_>>();
    all_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(data.exchange(b"request\n".to_vec()),Err(e) if e.kind()==std::io::ErrorKind::WouldBlock));
    let reply=control.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap();
    assert_eq!(reply.bytes,b"control\n");drop(reply);
    drain_tx.send(()).unwrap();
    for pending in pending {assert_eq!(pending.blocking_wait().unwrap().unwrap().bytes,b"done\n");}
    data.close();control.close();server.join().unwrap();control_server.join().unwrap();
}
#[test]
fn dropped_observer_does_not_abort_submitted_work_or_leak_capacity() {
    let dir=Directory::new();let path=dir.0.join("rpc");let listener=UnixListener::bind(&path).unwrap();
    let (sent,received)=mpsc::channel();let (release,wait)=mpsc::channel();let (drained,done)=mpsc::channel();
    let server=thread::spawn(move||{
        let (mut stream,_)=listener.accept().unwrap();read(&mut stream);sent.send(()).unwrap();
        wait.recv_timeout(Duration::from_secs(3)).unwrap();stream.write_all(b"done\n").unwrap();
        let mut eof=String::new();assert_eq!(BufReader::new(&mut stream).read_line(&mut eof).unwrap(),0);drained.send(()).unwrap();
        let (mut stream,_)=listener.accept().unwrap();read(&mut stream);stream.write_all(b"next\n").unwrap();
    });
    let pool=pool(path,1,2);let first=pool.exchange(b"request\n".to_vec()).unwrap();
    received.recv_timeout(Duration::from_secs(2)).unwrap();drop(first);release.send(()).unwrap();
    done.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(pool.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap().bytes,b"next\n");
    pool.close();server.join().unwrap();
}
#[test]
fn malformed_response_is_not_reused_or_retried() {
    let dir=Directory::new();let path=dir.0.join("rpc");let listener=UnixListener::bind(&path).unwrap();
    let server=thread::spawn(move||{let(mut stream,_)=listener.accept().unwrap();read(&mut stream);stream.write_all(b"one\ntwo\n").unwrap();});
    let pool=pool(path,1,1);let result=pool.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap();
    assert!(matches!(result,Err(e) if e.kind()==std::io::ErrorKind::InvalidData));assert_eq!(pool.idle_count(),0);
    pool.close();server.join().unwrap();
}


#[test]
fn operation_completion_outlives_framing_deadline_without_replay() {
    use super::framed::ReplyWait;
    for wait in [ReplyWait::FramingDeadline,ReplyWait::OperationDeadline(Duration::from_secs(2))] {
        let dir=Directory::new();let path=dir.0.join("rpc");let listener=UnixListener::bind(&path).unwrap();
        let server=thread::spawn(move|| {
            let (mut stream,_)=listener.accept().unwrap();read(&mut stream);
            thread::sleep(Duration::from_millis(250));let _=stream.write_all(b"done\n");
        });
        let pool=Pool::new(path,1,1,1024,Duration::from_millis(100)).unwrap();
        let result=pool.exchange_with_reply_wait(b"request\n".to_vec(),wait).unwrap().blocking_wait().unwrap();
        if wait==ReplyWait::OperationDeadline(Duration::from_secs(2)) {assert_eq!(result.unwrap().bytes,b"done\n");}
        else {assert!(matches!(result,Err(e) if e.kind()==std::io::ErrorKind::TimedOut));}
        pool.close();server.join().unwrap();
    }
}
#[test]
fn long_operation_still_bounds_partial_response_and_reports_peer_exit() {
    use super::framed::ReplyWait;
    for partial in [false,true] {
        let dir=Directory::new();let path=dir.0.join("rpc");let listener=UnixListener::bind(&path).unwrap();
        let server=thread::spawn(move|| {
            let (mut stream,_)=listener.accept().unwrap();read(&mut stream);
            if partial {stream.write_all(b"partial").unwrap();thread::sleep(Duration::from_millis(250));}
        });
        let pool=Pool::new(path,1,1,1024,Duration::from_millis(100)).unwrap();
        let result=pool.exchange_with_reply_wait(b"request\n".to_vec(),ReplyWait::OperationDeadline(Duration::from_secs(2))).unwrap().blocking_wait().unwrap();
        let expected=if partial {std::io::ErrorKind::TimedOut} else {std::io::ErrorKind::UnexpectedEof};
        assert!(matches!(result,Err(e) if e.kind()==expected));assert_eq!(pool.idle_count(),0);
        pool.close();server.join().unwrap();
    }
}
#[test]
fn closed_long_operation_observer_retains_io_until_physical_reply() {
    use super::framed::ReplyWait;
    let dir=Directory::new();let path=dir.0.join("rpc");let listener=UnixListener::bind(&path).unwrap();
    let (sent,received)=mpsc::channel();let (release,wait)=mpsc::channel();let (drained,done)=mpsc::channel();
    let server=thread::spawn(move|| {
        let (mut stream,_)=listener.accept().unwrap();read(&mut stream);sent.send(()).unwrap();
        wait.recv_timeout(Duration::from_secs(3)).unwrap();stream.write_all(b"done\n").unwrap();
        let mut eof=String::new();assert_eq!(BufReader::new(&mut stream).read_line(&mut eof).unwrap(),0);drained.send(()).unwrap();
    });
    let pool=Pool::new(path,1,1,1024,Duration::from_millis(100)).unwrap();
    let pending=pool.exchange_with_reply_wait(b"request\n".to_vec(),ReplyWait::OperationDeadline(Duration::from_secs(2))).unwrap();
    received.recv_timeout(Duration::from_secs(2)).unwrap();drop(pending);
    assert!(matches!(pool.exchange(b"request\n".to_vec()),Err(e) if e.kind()==std::io::ErrorKind::WouldBlock));
    pool.close();thread::sleep(Duration::from_millis(250));
    assert!(matches!(done.try_recv(),Err(mpsc::TryRecvError::Empty)));
    release.send(()).unwrap();done.recv_timeout(Duration::from_secs(2)).unwrap();server.join().unwrap();
}

#[test]
fn silent_operation_peer_has_a_bounded_ambiguous_failure_without_replay() {
    use super::framed::ReplyWait;
    let dir=Directory::new();let path=dir.0.join("rpc");let listener=UnixListener::bind(&path).unwrap();
    let server=thread::spawn(move|| {
        let (mut stream,_)=listener.accept().unwrap();read(&mut stream);
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut eof=String::new();assert_eq!(BufReader::new(&mut stream).read_line(&mut eof).unwrap(),0);
        // A new explicit operation can use the freed transport slot. The old
        // operation was not replayed and no server resource completion inferred.
        let (mut stream,_)=listener.accept().unwrap();read(&mut stream);stream.write_all(b"next\n").unwrap();
    });
    let pool=Pool::new(path,1,1,1024,Duration::from_millis(50)).unwrap();
    let result=pool.exchange_with_reply_wait(b"request\n".to_vec(),ReplyWait::OperationDeadline(Duration::from_millis(150)))
        .unwrap().blocking_wait().unwrap();
    let error=result.err().unwrap();assert_eq!(error.kind(),std::io::ErrorKind::TimedOut);
    assert!(error.to_string().contains("physical completion is not confirmed"));
    assert_eq!(pool.idle_count(),0);
    assert_eq!(pool.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap().bytes,b"next\n");
    pool.close();server.join().unwrap();
}

#[test]
fn abandoned_long_operation_is_bounded_even_when_closed_peer_never_replies() {
    use super::framed::ReplyWait;
    let dir=Directory::new();let path=dir.0.join("rpc");let listener=UnixListener::bind(&path).unwrap();
    let (seen,received)=mpsc::channel();let (drained,done)=mpsc::channel();
    let server=thread::spawn(move|| {
        let (mut stream,_)=listener.accept().unwrap();read(&mut stream);seen.send(()).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut eof=String::new();assert_eq!(BufReader::new(&mut stream).read_line(&mut eof).unwrap(),0);
        drained.send(()).unwrap();
    });
    let pool=Pool::new(path,1,1,1024,Duration::from_millis(50)).unwrap();
    let pending=pool.exchange_with_reply_wait(b"request\n".to_vec(),ReplyWait::OperationDeadline(Duration::from_millis(250))).unwrap();
    received.recv_timeout(Duration::from_secs(2)).unwrap();drop(pending);pool.close();
    assert!(matches!(done.try_recv(),Err(mpsc::TryRecvError::Empty)));
    done.recv_timeout(Duration::from_secs(2)).unwrap();server.join().unwrap();
}

#[test]
fn async_admission_waits_for_response_ownership_without_replaying_io() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    use super::framed::ReplyWait;
    let dir=Directory::new();let path=dir.0.join("admission");let listener=UnixListener::bind(&path).unwrap();
    let (seen,received)=mpsc::channel();let (release,gate)=mpsc::channel();
    let server=thread::spawn(move || {
        for index in 0..2 {
            let (mut stream,_)=listener.accept().unwrap();read(&mut stream);seen.send(index).unwrap();
            if index==0 {gate.recv_timeout(Duration::from_secs(3)).unwrap();}
            stream.write_all(b"done\n").unwrap();
        }
    });
    let pool=pool(path,1,1);
    let first=pool.exchange(b"request\n".to_vec()).unwrap();received.recv_timeout(Duration::from_secs(2)).unwrap();
    let mut next=Box::pin(pool.exchange_async(b"request\n".to_vec(),ReplyWait::FramingDeadline));
    let mut cx=Context::from_waker(Waker::noop());assert!(matches!(next.as_mut().poll(&mut cx),Poll::Pending));
    release.send(()).unwrap();let reply=first.blocking_wait().unwrap().unwrap();
    assert!(matches!(next.as_mut().poll(&mut cx),Poll::Pending),"decoding still owns the admission permit");
    assert!(received.try_recv().is_err());drop(reply);
    let pending=crate::task::block_on(next).unwrap();
    assert_eq!(pending.blocking_wait().unwrap().unwrap().bytes,b"done\n");
    assert_eq!(received.recv_timeout(Duration::from_secs(2)).unwrap(),1);
    pool.close();server.join().unwrap();
}

#[test]
fn unsubmitted_admission_cancellation_close_and_timeout_never_write() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    use super::framed::ReplyWait;
    for action in ["cancel","close","timeout"] {
        let dir=Directory::new();let path=dir.0.join("admission");let listener=UnixListener::bind(&path).unwrap();
        let (seen,received)=mpsc::channel();let (release,gate)=mpsc::channel();
        let server=thread::spawn(move || {
            let (mut stream,_)=listener.accept().unwrap();read(&mut stream);seen.send(()).unwrap();
            gate.recv_timeout(Duration::from_secs(3)).unwrap();stream.write_all(b"done\n").unwrap();
            listener.set_nonblocking(true).unwrap();
            assert!(matches!(listener.accept(),Err(e) if e.kind()==std::io::ErrorKind::WouldBlock));
        });
        let pool=pool(path,1,1);let first=pool.exchange(b"request\n".to_vec()).unwrap();
        received.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut next=Box::pin(pool.exchange_async(b"request\n".to_vec(),ReplyWait::OperationDeadline(Duration::from_millis(50))));
        let mut cx=Context::from_waker(Waker::noop());assert!(matches!(next.as_mut().poll(&mut cx),Poll::Pending));
        match action {
            "cancel"=>drop(next),
            "close"=>{pool.close();assert!(crate::task::block_on(next).is_err());},
            _=>{let error=crate::task::block_on(next).err().unwrap();assert_eq!(error.kind(),std::io::ErrorKind::WouldBlock);assert!(error.to_string().contains("not submitted"));},
        }
        release.send(()).unwrap();assert_eq!(first.blocking_wait().unwrap().unwrap().bytes,b"done\n");
        pool.close();server.join().unwrap();
    }
}

#[test]
fn exchange_boundaries_preserve_order_and_distinguish_reused_connections() {
    let dir=Directory::new();let path=dir.0.join("timing");let listener=UnixListener::bind(&path).unwrap();
    let server=thread::spawn(move || {
        let (mut stream,_)=listener.accept().unwrap();
        for _ in 0..2 {read(&mut stream);stream.write_all(b"done\n").unwrap();}
    });
    let pool=pool(path,1,2);
    for reused in [false,true] {
        let mut reply=pool.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap();
        assert_eq!(reply.reused,reused);
        assert!(reply.admitted<=reply.dispatched && reply.dispatched<=reply.permitted);
        assert!(reply.permitted<=reply.borrowed && reply.borrowed<=reply.written && reply.written<=reply.received);
        assert_eq!(reply.bytes,b"done\n");reply.accept();
    }
    pool.close();server.join().unwrap();
}

#[test]
fn either_pool_prefers_primary_and_same_pool_preserves_reply_ownership() {
    use super::framed::ReplyWait;
    for same in [false,true] {
        let dir=Directory::new();let primary_path=dir.0.join("primary");let alternative_path=dir.0.join("alternative");
        let listener=UnixListener::bind(&primary_path).unwrap();let unused=UnixListener::bind(&alternative_path).unwrap();
        unused.set_nonblocking(true).unwrap();
        let server=thread::spawn(move|| {let (mut stream,_)=listener.accept().unwrap();
            for _ in 0..2 {read(&mut stream);stream.write_all(b"done\n").unwrap();}});
        let primary=pool(primary_path,1,2);let alternative=if same {primary.clone()}else{pool(alternative_path,1,2)};
        for reused in [false,true] {
            let pending=crate::task::block_on(primary.exchange_either_async(&alternative,b"request\n".to_vec(),ReplyWait::FramingDeadline)).unwrap();
            let mut reply=pending.blocking_wait().unwrap().unwrap();
            assert_eq!(reply.bytes,b"done\n");assert_eq!(reply.reused,reused);
            assert!(reply.admitted<=reply.dispatched && reply.dispatched<=reply.permitted);
            assert!(reply.permitted<=reply.borrowed && reply.borrowed<=reply.written && reply.written<=reply.received);
            reply.accept();
        }
        assert!(matches!(unused.accept(),Err(error) if error.kind()==std::io::ErrorKind::WouldBlock));
        primary.close();alternative.close();server.join().unwrap();
    }
}
#[test]
fn either_pool_falls_back_only_before_any_write() {
    use super::framed::ReplyWait;
    let dir=Directory::new();let a=dir.0.join("a");let b=dir.0.join("b");
    let primary_listener=UnixListener::bind(&a).unwrap();let alternative_listener=UnixListener::bind(&b).unwrap();
    let (entered,started)=mpsc::channel();let (release,gate)=mpsc::channel();
    let first=thread::spawn(move|| {let (mut stream,_)=primary_listener.accept().unwrap();read(&mut stream);
        entered.send(()).unwrap();gate.recv_timeout(Duration::from_secs(3)).unwrap();stream.write_all(b"first\n").unwrap();});
    let other=thread::spawn(move|| {let (mut stream,_)=alternative_listener.accept().unwrap();read(&mut stream);
        stream.write_all(b"second\n").unwrap();alternative_listener.set_nonblocking(true).unwrap();
        assert!(matches!(alternative_listener.accept(),Err(error) if error.kind()==std::io::ErrorKind::WouldBlock));});
    let primary=pool(a,1,2);let alternative=pool(b,1,2);let pending=primary.exchange(b"request\n".to_vec()).unwrap();
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    let selected=crate::task::block_on(primary.exchange_either_async(&alternative,b"request\n".to_vec(),ReplyWait::FramingDeadline)).unwrap();
    assert_eq!(selected.blocking_wait().unwrap().unwrap().bytes,b"second\n");
    release.send(()).unwrap();assert_eq!(pending.blocking_wait().unwrap().unwrap().bytes,b"first\n");
    primary.close();alternative.close();first.join().unwrap();other.join().unwrap();
}
#[test]
fn either_pool_uses_first_released_capacity_and_drops_losing_waiter() {
    use super::framed::ReplyWait;
    use std::{future::Future,task::{Context,Poll,Waker}};
    for free_primary in [false,true] {
        let dir=Directory::new();let paths=[dir.0.join("a"),dir.0.join("b")];let mut servers=Vec::new();
        for (index,path) in paths.iter().enumerate() {
            let listener=UnixListener::bind(path).unwrap();let selected=(index==0)==free_primary;
            servers.push(thread::spawn(move|| {
                let (mut first,_)=listener.accept().unwrap();read(&mut first);first.write_all(b"first\n").unwrap();
                if selected {let (mut next,_)=listener.accept().unwrap();read(&mut next);next.write_all(b"selected\n").unwrap();}
                listener.set_nonblocking(true).unwrap();assert!(matches!(listener.accept(),Err(error) if error.kind()==std::io::ErrorKind::WouldBlock));
            }));
        }
        let primary=pool(paths[0].clone(),1,2);let alternative=pool(paths[1].clone(),1,2);
        let mut held=[Some(primary.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap()),
            Some(alternative.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap())];
        let mut next=Box::pin(crate::task::block_on(primary.exchange_either_async(&alternative,b"request\n".to_vec(),ReplyWait::FramingDeadline)).unwrap());
        assert!(matches!(next.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        drop(held[usize::from(!free_primary)].take());
        let selected=crate::task::block_on(next).unwrap().unwrap();
        assert_eq!(selected.bytes,b"selected\n");drop(selected);drop(held);
        // Both the winning and cancelled losing acquisition return capacity.
        primary.close();alternative.close();for server in servers {server.join().unwrap();}
    }
}
#[test]
fn cancelled_closed_and_timed_out_either_admission_never_write() {
    use super::framed::ReplyWait;
    use std::{future::Future,task::{Context,Poll,Waker}};
    for action in ["cancel","close","timeout"] {
        let dir=Directory::new();let paths=[dir.0.join("a"),dir.0.join("b")];let mut servers=Vec::new();let mut releases=Vec::new();let (entered,started)=mpsc::channel();
        for path in &paths {
            let listener=UnixListener::bind(path).unwrap();let (release,gate)=mpsc::channel();releases.push(release);let entered=entered.clone();
            servers.push(thread::spawn(move|| {let (mut stream,_)=listener.accept().unwrap();read(&mut stream);entered.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(3)).unwrap();stream.write_all(b"first\n").unwrap();
                listener.set_nonblocking(true).unwrap();assert!(matches!(listener.accept(),Err(error) if error.kind()==std::io::ErrorKind::WouldBlock));}));
        }
        let primary=pool(paths[0].clone(),1,1);let alternative=pool(paths[1].clone(),1,1);
        let pending=[primary.exchange(b"request\n".to_vec()).unwrap(),alternative.exchange(b"request\n".to_vec()).unwrap()];
        for _ in 0..2 {started.recv_timeout(Duration::from_secs(2)).unwrap();}
        let mut next=Box::pin(primary.exchange_either_async(&alternative,b"request\n".to_vec(),ReplyWait::OperationDeadline(Duration::from_millis(50))));
        assert!(matches!(next.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        match action {
            "cancel"=>drop(next),
            "close"=>{alternative.close();assert!(crate::task::block_on(next).is_err());},
            _=>{let error=crate::task::block_on(next).err().unwrap();assert_eq!(error.kind(),std::io::ErrorKind::WouldBlock);assert!(error.to_string().contains("not submitted"));},
        }
        for release in releases {release.send(()).unwrap();}
        for work in pending {assert_eq!(work.blocking_wait().unwrap().unwrap().bytes,b"first\n");}
        primary.close();alternative.close();for server in servers {server.join().unwrap();}
    }
}

#[test]
fn admitted_either_exchange_survives_observer_drop_and_returns_all_capacity() {
    use super::framed::ReplyWait;
    let dir=Directory::new();let a=dir.0.join("a");let b=dir.0.join("b");
    let primary_listener=UnixListener::bind(&a).unwrap();let alternative_listener=UnixListener::bind(&b).unwrap();
    let (entered,started)=mpsc::channel();let (release,gate)=mpsc::channel();let (drained,finished)=mpsc::channel();
    let first=thread::spawn(move|| {
        let (mut original,_)=primary_listener.accept().unwrap();read(&mut original);original.write_all(b"first\n").unwrap();drop(original);
        let (mut accepted,_)=primary_listener.accept().unwrap();read(&mut accepted);entered.send(()).unwrap();
        gate.recv_timeout(Duration::from_secs(3)).unwrap();accepted.write_all(b"second\n").unwrap();
        let mut eof=String::new();assert_eq!(BufReader::new(&mut accepted).read_line(&mut eof).unwrap(),0);drained.send(()).unwrap();
        let (mut next,_)=primary_listener.accept().unwrap();read(&mut next);next.write_all(b"third\n").unwrap();
    });
    let other=thread::spawn(move|| {let (mut stream,_)=alternative_listener.accept().unwrap();read(&mut stream);stream.write_all(b"first\n").unwrap();
        alternative_listener.set_nonblocking(true).unwrap();assert!(matches!(alternative_listener.accept(),Err(error) if error.kind()==std::io::ErrorKind::WouldBlock));});
    let primary=pool(a,1,2);let alternative=pool(b,1,2);
    let held_primary=primary.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap();
    let held_alternative=alternative.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap();
    let pending=crate::task::block_on(primary.exchange_either_async(&alternative,b"request\n".to_vec(),ReplyWait::FramingDeadline)).unwrap();
    drop(pending);drop(held_primary);
    started.recv_timeout(Duration::from_secs(2)).unwrap();release.send(()).unwrap();finished.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(primary.exchange(b"request\n".to_vec()).unwrap().blocking_wait().unwrap().unwrap().bytes,b"third\n");
    drop(held_alternative);primary.close();alternative.close();first.join().unwrap();other.join().unwrap();
}
