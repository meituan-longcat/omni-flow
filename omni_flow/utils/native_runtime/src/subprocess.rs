//! Owned, bounded exchanges with a persistent compute process.
//!
//! This module owns transport and OS-process reaping only. A reply is not a
//! domain resource fence: the compute service must finish its CUDA/IO access
//! before replying. EOF, timeout and child death report uncertain completion;
//! they never authorize MM reclamation or replay of an accepted computation.
use crate::{io::{self as native_io, ordered::OrderedLane, AsyncMutex}, promise::Promise};
use std::{io, os::fd::{FromRawFd, OwnedFd}, path::PathBuf, process::{Child, Command, Stdio}, sync::Arc};
use tokio::{io::{AsyncReadExt, AsyncWriteExt, unix::AsyncFd}, net::unix::pipe::{Sender, Receiver}};

pub const VERSION: u32 = 1;

struct Connection {
    child: Child,
    exit: Arc<AsyncFd<OwnedFd>>,
    input: Option<Sender>,
    output: Receiver,
    sequence: u64,
    failed: bool,
}

/// One ordered compute lane per child. Callers needing concurrent control use
/// their native service control channel, not this compute lane. No Rust or
/// Python object is serialized; frames contain domain-defined owned bytes.
pub struct ComputeProcess {
    pid: u32,
    exit: Arc<AsyncFd<OwnedFd>>,
    connection: Arc<AsyncMutex<Connection>>,
    lane: Arc<OrderedLane>,
    max_frame_bytes: usize,
}

pub fn invalid(message: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidInput, message) }
pub fn uncertain(message: impl Into<String>) -> io::Error { io::Error::new(io::ErrorKind::BrokenPipe, message.into()) }

impl Drop for ComputeProcess {
    fn drop(&mut self) {
        if self.pid != std::process::id() { return; }
        self.lane.close();
        let connection = self.connection.clone();
        // Accepted exchanges retain Self, so the last handle cannot reach
        // here while a command is in flight. Abandonment reaps only the OS
        // child; it does not manufacture a resource-completion receipt.
        let _ = native_io::submit(async move {
            let mut connection = connection.lock().await;
            connection.input.take();
            let _ = connection.child.kill();
            let _ = connection.exit.readable().await;
            let _ = connection.child.wait();
        });
    }
}

impl ComputeProcess {
    /// Startup is itself native async. The executable must implement the v1
    /// frame protocol on stdin/stdout and send diagnostics to stderr.
    pub fn start(executable: PathBuf, args: Vec<String>, capacity: usize, max_frame_bytes: usize)
        -> io::Result<Promise<io::Result<Arc<Self>>>> {
        if !executable.is_absolute() || capacity == 0 || max_frame_bytes == 0 || max_frame_bytes > crate::DEFAULT_MAX_FRAME_BYTES {
            return Err(invalid("invalid compute process executable or capacity"));
        }
        native_io::submit(async move {
            let lane = OrderedLane::new(capacity)?;
            let mut child = Command::new(executable).args(args)
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit())
                .spawn()?;
            // Setup failures must not orphan a child. Construct all fallible
            // descriptors before handing process ownership to Connection.
            let descriptors = (|| -> io::Result<_> {
                let input = child.stdin.take().ok_or_else(|| uncertain("missing child stdin"))?;
                let output = child.stdout.take().ok_or_else(|| uncertain("missing child stdout"))?;
                let pidfd = unsafe {libc::syscall(libc::SYS_pidfd_open, child.id(), 0) as i32};
                if pidfd < 0 { return Err(io::Error::last_os_error()); }
                let exit = Arc::new(AsyncFd::new(unsafe {OwnedFd::from_raw_fd(pidfd)})?);
                let input = Sender::from_owned_fd(input.into())?;
                let output = Receiver::from_owned_fd(output.into())?;
                Ok((exit, input, output))
            })();
            let (exit, input, output) = match descriptors {
                Ok(descriptors) => descriptors,
                Err(error) => {
                    // Startup has not published a handle or admitted work.
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(error);
                }
            };
            Ok(Arc::new(Self {
                pid: std::process::id(),
                exit: exit.clone(),
                connection: Arc::new(AsyncMutex::new(Connection {child, exit, input: Some(input), output, sequence: 0, failed: false})),
                lane, max_frame_bytes,
            }))
        })
    }

    pub fn is_alive(&self) -> bool {
        use std::os::fd::AsRawFd;
        if self.pid != std::process::id() { return false; }
        let mut event = libc::pollfd { fd: self.exit.get_ref().as_raw_fd(), events: libc::POLLIN, revents: 0 };
        unsafe { libc::poll(&mut event, 1, 0) == 0 }
    }

    pub fn exchange(self: &Arc<Self>, payload: Vec<u8>) -> io::Result<Promise<io::Result<Vec<u8>>>> {
        if self.pid != std::process::id() { return Err(invalid("compute process inherited across fork")); }
        if payload.len() > self.max_frame_bytes { return Err(invalid("compute frame exceeds limit")); }
        let owner = self.clone();
        self.lane.submit(async move {
            let mut connection = owner.connection.lock().await;
            if connection.failed || connection.input.is_none() { return Err(uncertain("compute process is closed or failed")); }
            let result = exchange(&mut connection, payload, owner.max_frame_bytes).await;
            if result.is_err() {
                // No later command may consume a late response as its own.
                connection.failed = true;
                connection.input.take();
                let _ = connection.child.kill();
                let _ = connection.exit.readable().await;
                let _ = connection.child.wait();
            }
            result
        })
    }

    /// Forced shutdown has uncertain domain completion. A caller must quarantine
    /// resource ownership rather than interpreting OS reaping as an MM fence.
    /// pidfd targets this exact child and remains safe after PID reuse.
    pub fn abort(self: &Arc<Self>) -> io::Result<Promise<io::Result<i32>>> {
        use std::os::fd::AsRawFd;
        if self.pid != std::process::id() {return Err(invalid("compute process inherited across fork"));}
        self.lane.close();
        let result = unsafe {libc::syscall(libc::SYS_pidfd_send_signal,
            self.exit.get_ref().as_raw_fd(), libc::SIGKILL, std::ptr::null::<libc::siginfo_t>(), 0)};
        if result < 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {return Err(error);}
        }
        self.close()
    }

    /// Admission closes immediately. Every accepted exchange drains before
    /// stdin closes; wait/reap consumes no Python or native business worker.
    /// A compute service must treat EOF as shutdown after its domain fences.
    pub fn close(self: &Arc<Self>) -> io::Result<Promise<io::Result<i32>>> {
        if self.pid != std::process::id() { return Err(invalid("compute process inherited across fork")); }
        self.lane.close();
        let owner = self.clone();
        native_io::submit(async move {
            // The marker uses the same ordered lane's physical idle contract.
            // There is no sleep/poll loop: queued commands retain the process.
            // Acquire after all accepted commands by awaiting their completion
            // notification rather than racing the connection mutex.
            owner.lane.drain().await?;
            let mut connection = owner.connection.lock().await;
            connection.input.take();
            let _ = connection.exit.readable().await?;
            let status = connection.child.wait()?;
            Ok(status.code().unwrap_or(-1))
        })
    }
}

/// Ordered fanout to one collective execution domain. The group exclusively
/// owns its children: callers cannot inject per-rank work between group waves.
/// Any failed rank poisons the domain and aborts its peers, including peers
/// blocked in GPU collectives. OS exit is still not a domain resource fence.
pub struct ComputeGroup {
    children: Vec<Arc<ComputeProcess>>,
    lane: Arc<OrderedLane>,
    failed: std::sync::atomic::AtomicBool,
    failure: std::sync::Mutex<Option<String>>,
    // The original close owner caches one terminal receipt. Optional domain
    // protocol is bound once at startup, so ordinary close cannot bypass it.
    closing:std::sync::Mutex<CloseState>,
}

#[derive(Clone)]
struct CloseExchange {payloads:Vec<Vec<u8>>,validate:Arc<dyn Fn(&[Vec<u8>])->io::Result<()>+Send+Sync>}
#[derive(Default)]
struct CloseState {exchange:Option<CloseExchange>,receipt:Option<crate::io::receipt::Receipt<Result<Vec<i32>,String>>>}

impl ComputeGroup {
    fn check_owner(&self)->io::Result<()> {
        if self.children.iter().any(|child|child.pid!=std::process::id()) {
            return Err(invalid("compute group inherited across fork"));
        }
        Ok(())
    }
    pub fn size(&self) -> usize { self.children.len() }

    pub fn start(executable: PathBuf, rank_args: Vec<Vec<String>>, capacity: usize, max_frame_bytes: usize)
        -> io::Result<Promise<io::Result<Arc<Self>>>> {
        if rank_args.is_empty() { return Err(invalid("empty compute group")); }
        let lane = OrderedLane::new(capacity)?;
        native_io::submit(async move {
            let mut children = Vec::with_capacity(rank_args.len());
            for args in rank_args {
                let started = match ComputeProcess::start(executable.clone(), args, 1, max_frame_bytes) {
                    Ok(started) => started.await.ok_or_else(|| uncertain("group startup runtime stopped"))?,
                    Err(error) => Err(error),
                };
                match started {
                    Ok(child) => children.push(child),
                    Err(error) => {
                        // All starts are observed before publishing the group.
                        // Drain every child already created on a partial failure.
                        for child in &children { let _ = child.abort(); }
                        for child in &children {
                            if let Ok(stopped) = child.close() { let _ = stopped.await; }
                        }
                        return Err(error);
                    }
                }
            }
            Ok(Arc::new(Self { children, lane, failed: false.into(), failure: std::sync::Mutex::new(None),closing:std::sync::Mutex::new(CloseState::default()) }))
        })
    }

    fn failure(&self) -> io::Error {
        uncertain(self.failure.lock().unwrap_or_else(|error| error.into_inner())
            .as_deref().unwrap_or("compute group has failed"))
    }

    fn poison(&self, reason: String) {
        use std::sync::atomic::Ordering;
        self.failure.lock().unwrap_or_else(|error| error.into_inner())
            .get_or_insert(reason);
        if !self.failed.swap(true, Ordering::AcqRel) {
            self.lane.close();
            // Signal every peer before waiting for any of their drains.
            for child in &self.children { let _ = child.abort(); }
        }
    }

    pub fn is_alive(&self) -> bool {
        !self.failed.load(std::sync::atomic::Ordering::Acquire)
            && self.children.iter().all(|child| child.is_alive())
    }

    pub fn exchange(self: &Arc<Self>, payloads: Vec<Vec<u8>>)
        -> io::Result<Promise<io::Result<Vec<Vec<u8>>>>> {
        self.lane.submit(self.exchange_operation(payloads)?)
    }

    /// Backpressure applies before rank submission; all ranks still receive
    /// one ordered wave, and accepted exchanges retain physical ownership.
    pub async fn exchange_wait(self: &Arc<Self>, payloads: Vec<Vec<u8>>)
        -> io::Result<Promise<io::Result<Vec<Vec<u8>>>>> {
        self.lane.submit_wait(self.exchange_operation(payloads)?).await
    }

    fn exchange_operation(self: &Arc<Self>, payloads: Vec<Vec<u8>>)
        -> io::Result<impl std::future::Future<Output=io::Result<Vec<Vec<u8>>>> + Send + 'static> {
        if payloads.len() != self.children.len() || payloads.iter().zip(&self.children)
            .any(|(payload, child)| payload.len() > child.max_frame_bytes) {
            return Err(invalid("compute group rank count or frame capacity mismatch"));
        }
        if self.failed.load(std::sync::atomic::Ordering::Acquire) {
            return Err(self.failure());
        }
        let owner = self.clone();
        Ok(async move {
            if owner.failed.load(std::sync::atomic::Ordering::Acquire) {
                return Err(owner.failure());
            }
            let replies: Vec<_> = owner.children.iter().zip(payloads)
                .map(|(child, payload)| child.exchange(payload)).collect();
            let limit = std::num::NonZeroUsize::new(replies.len()).unwrap();
            let outcomes = crate::task::collect_bounded(replies.into_iter().enumerate().map(|(rank, reply)| {
                let owner = owner.clone();
                async move {
                    let result = match reply {
                        Ok(reply) => reply.await.unwrap_or_else(|| Err(uncertain("group exchange runtime stopped"))),
                        Err(error) => Err(error),
                    };
                    if let Err(error) = &result {
                        owner.poison(format!("compute rank {rank} failed: {error}"));
                    }
                    result
                }
            }), limit).await;
            if owner.failed.load(std::sync::atomic::Ordering::Acquire) {
                // Retain ownership until all accepted operations and reaping
                // complete. Do not report a resource-completion receipt here.
                let drains = owner.children.iter().map(|child| child.close()).collect::<Vec<_>>();
                for drain in drains { if let Ok(drain) = drain { let _ = drain.await; } }
                // An external abort can race successful replies. Never turn
                // a poisoned execution domain into a successful completion.
                return Err(owner.failure());
            }
            outcomes.into_iter().collect()
        })
    }

    /// Startup-only registration of this owner's terminal protocol. Every
    /// ordinary close, including the Python adapter, uses this SAME contract.
    pub fn bind_close_exchange<F>(&self,payloads:Vec<Vec<u8>>,validate:F)->io::Result<()>
    where F:Fn(&[Vec<u8>])->io::Result<()>+Send+Sync+'static {
        self.check_owner()?;
        if payloads.len()!=self.children.len()||payloads.iter().zip(&self.children)
            .any(|(payload,child)|payload.len()>child.max_frame_bytes) {
            return Err(invalid("compute group terminal rank count or frame size differs"));
        }
        let mut closing=self.closing.lock().unwrap();
        if closing.receipt.is_some()||closing.exchange.is_some() {
            return Err(invalid("compute group close protocol already bound or closing"));
        }
        closing.exchange=Some(CloseExchange {payloads,validate:Arc::new(validate)});Ok(())
    }

    pub fn require_close_exchange(&self)->io::Result<()> {
        self.check_owner()?;
        if self.closing.lock().unwrap().exchange.is_none() {
            return Err(invalid("compute group has no startup-bound domain close protocol"));
        }
        Ok(())
    }

    pub fn close(self: &Arc<Self>) -> io::Result<Promise<io::Result<Vec<i32>>>> {
        self.check_owner()?;
        let receipt={
            let mut closing=self.closing.lock().unwrap();
            if let Some(receipt)=&closing.receipt {receipt.clone()}else{
                self.lane.close();
                let terminal=closing.exchange.clone();let owner=self.clone();
                // Failed submission preserves the startup contract and sealed
                // lane; a retry can submit the genuinely unstarted close.
                let pending=native_io::submit(async move {
                    let result=async move {
                        owner.lane.drain().await?;
                        if let Some(terminal)=terminal {
                            let replies=owner.exchange_operation(terminal.payloads)?.await?;
                            (terminal.validate)(&replies)?;
                        }
                        owner.reap_owned().await
                    }.await;
                    result.map_err(|error:io::Error|error.to_string())
                })?;
                let receipt=crate::io::receipt::Receipt::new(pending);
                closing.receipt=Some(receipt.clone());receipt
            }
        };
        native_io::submit(async move {
            receipt.observe(true).await?.ok_or_else(||uncertain("group close receipt absent"))?
                .map_err(uncertain)
        })
    }

    async fn reap_owned(&self)->io::Result<Vec<i32>> {
        let drains=self.children.iter().map(|child|child.close()).collect::<Vec<_>>();
        let mut results=Vec::with_capacity(drains.len());
        for drain in drains {results.push(match drain {
            Ok(drain)=>drain.await.unwrap_or_else(||Err(uncertain("group close runtime stopped"))),
            Err(error)=>Err(error),
        });}
        results.into_iter().collect()
    }

    /// Explicit OS isolation only: EOF/reap is NOT a domain/MM drain receipt.
    /// Used after unconfirmed domain completion without claiming successful
    /// unload or authorizing release of any retained parent allocation.
    pub fn isolate(self:&Arc<Self>)->io::Result<Promise<io::Result<Vec<i32>>>> {
        self.check_owner()?;
        self.lane.close();let owner=self.clone();
        native_io::submit(async move {owner.lane.drain().await?;owner.reap_owned().await})
    }

    pub fn abort(self: &Arc<Self>) -> io::Result<Promise<io::Result<Vec<i32>>>> {
        self.check_owner()?;
        self.poison("compute group aborted; resource completion is uncertain".into());
        self.isolate()
    }
}


async fn exchange(connection: &mut Connection, payload: Vec<u8>, limit: usize) -> io::Result<Vec<u8>> {
    connection.sequence = connection.sequence.checked_add(1).ok_or_else(|| invalid("compute sequence exhausted"))?;
    let sequence = connection.sequence;
    let input = connection.input.as_mut().ok_or_else(|| uncertain("compute stdin closed"))?;
    use std::{future::Future, task::Poll};
    let mut transaction = std::pin::pin!(exchange_frame(input, &mut connection.output, sequence, payload, limit));
    let mut exit = std::pin::pin!(connection.exit.readable());
    std::future::poll_fn(|cx| {
        if let Poll::Ready(result) = transaction.as_mut().poll(cx) {return Poll::Ready(result);}
        match exit.as_mut().poll(cx) {
            Poll::Ready(_) => Poll::Ready(Err(uncertain("compute child exited with uncertain completion"))),
            Poll::Pending => Poll::Pending,
        }
    }).await
}

async fn exchange_frame(input: &mut Sender, output: &mut Receiver, sequence:u64, payload:Vec<u8>, limit:usize) -> io::Result<Vec<u8>> {
    input.write_u32_le(VERSION).await?;
    input.write_u64_le(sequence).await?;
    input.write_u32_le(payload.len() as u32).await?;
    input.write_all(&payload).await?;
    input.flush().await?;
    let version = output.read_u32_le().await?;
    let response_sequence = output.read_u64_le().await?;
    let length = output.read_u32_le().await? as usize;
    if version != VERSION || response_sequence != sequence || length > limit {
        return Err(uncertain("invalid compute response version, sequence or size"));
    }
    let mut response = vec![0; length];
    output.read_exact(&mut response).await?;
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn start(script: &str, capacity: usize) -> Arc<ComputeProcess> {
        ComputeProcess::start(PathBuf::from("/usr/bin/python3"), vec!["-u".into(), "-c".into(), script.into()], capacity, 1024)
            .unwrap().blocking_wait().unwrap().unwrap()
    }
    const ECHO: &str = "import sys,struct,time\nr=sys.stdin.buffer;w=sys.stdout.buffer\nwhile True:\n h=r.read(16)\n if not h: break\n v,n,s=struct.unpack('<IQI',h);b=r.read(s)\n time.sleep(0.02)\n w.write(h+b);w.flush()\n";

    fn group(scripts: &[&str]) -> Arc<ComputeGroup> {
        ComputeGroup::start(PathBuf::from("/usr/bin/python3"),
            scripts.iter().map(|s| vec!["-u".into(), "-c".into(), (*s).into()]).collect(), 4, 1024)
            .unwrap().blocking_wait().unwrap().unwrap()
    }

    #[test]
    fn group_close_has_one_terminal_exchange_and_receipt_for_concurrent_observers() {
        use std::sync::atomic::{AtomicUsize,Ordering};
        let owner=group(&[ECHO,ECHO]);let calls=Arc::new(AtomicUsize::new(0));let seen=calls.clone();
        owner.bind_close_exchange(vec![b"terminal0".to_vec(),b"terminal1".to_vec()],move |replies| {
            assert_eq!(replies,&[b"terminal0".to_vec(),b"terminal1".to_vec()]);
            seen.fetch_add(1,Ordering::SeqCst);Ok(())
        }).unwrap();
        let accepted=owner.exchange(vec![b"before0".to_vec(),b"before1".to_vec()]).unwrap();
        let first=owner.close().unwrap();let second=owner.close().unwrap();drop(first);
        assert!(owner.exchange(vec![b"late0".to_vec(),b"late1".to_vec()]).is_err());
        assert_eq!(accepted.blocking_wait().unwrap().unwrap(),vec![b"before0".to_vec(),b"before1".to_vec()]);
        assert_eq!(second.blocking_wait().unwrap().unwrap(),vec![0,0]);
        assert_eq!(owner.close().unwrap().blocking_wait().unwrap().unwrap(),vec![0,0]);
        assert_eq!(calls.load(Ordering::SeqCst),1);
    }

    #[test]
    fn terminal_rejection_never_becomes_eof_success_and_isolation_is_explicit() {
        use std::sync::atomic::{AtomicUsize,Ordering};
        let owner=group(&[ECHO,ECHO]);let calls=Arc::new(AtomicUsize::new(0));let seen=calls.clone();
        owner.bind_close_exchange(vec![b"terminal".to_vec();2],move |_| {
            seen.fetch_add(1,Ordering::SeqCst);Err(uncertain("domain physical completion Unknown"))
        }).unwrap();
        let error=owner.close().unwrap().blocking_wait().unwrap().unwrap_err();
        assert!(error.to_string().contains("Unknown"));assert!(owner.is_alive());
        assert!(owner.close().unwrap().blocking_wait().unwrap().is_err());
        assert_eq!(calls.load(Ordering::SeqCst),1);
        assert_eq!(owner.isolate().unwrap().blocking_wait().unwrap().unwrap(),vec![0,0]);
        // Cached domain failure remains failure even after OS-only isolation.
        assert!(owner.close().unwrap().blocking_wait().unwrap().is_err());
    }

    #[test]
    fn group_preserves_rank_and_wave_order_after_observer_drop() {
        let owner = group(&[ECHO, ECHO]);
        let first = owner.exchange(vec![b"a0".to_vec(), b"a1".to_vec()]).unwrap();
        let second = owner.exchange(vec![b"b0".to_vec(), b"b1".to_vec()]).unwrap();
        drop(first);
        let closed = owner.close().unwrap();
        assert_eq!(second.blocking_wait().unwrap().unwrap(), vec![b"b0".to_vec(), b"b1".to_vec()]);
        assert_eq!(closed.blocking_wait().unwrap().unwrap(), vec![0, 0]);
    }

    #[test]
    fn group_waits_for_capacity_without_rejecting_or_mixing_rank_waves() {
        let owner=group(&[ECHO,ECHO]);
        let jobs=(0..32).map(|index| {
            let owner=owner.clone();
            async move {
                let payloads=vec![format!("{index}:0").into_bytes(),format!("{index}:1").into_bytes()];
                let reply=owner.exchange_wait(payloads.clone()).await.unwrap().await.unwrap().unwrap();
                assert_eq!(reply,payloads);
            }
        });
        crate::task::block_on(crate::task::collect_bounded(jobs,std::num::NonZeroUsize::new(32).unwrap()));
        assert!(owner.is_alive());
        assert_eq!(owner.close().unwrap().blocking_wait().unwrap().unwrap(),vec![0,0]);
    }

    #[test]
    fn failed_later_rank_aborts_peer_blocked_in_collective() {
        let owner = group(&["import time;time.sleep(60)", "import sys;sys.exit(3)"]);
        let started = std::time::Instant::now();
        let reply = owner.exchange(vec![vec![1], vec![2]]).unwrap();
        assert!(reply.blocking_wait().unwrap().is_err());
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
        assert!(owner.exchange(vec![vec![3], vec![4]]).is_err());
        assert_eq!(owner.close().unwrap().blocking_wait().unwrap().unwrap(), vec![-1, 3]);
    }

    #[test]
    fn invalid_group_frame_does_not_partially_submit() {
        let owner = group(&[ECHO, ECHO]);
        assert!(owner.exchange(vec![vec![1]]).is_err());
        assert!(owner.exchange(vec![vec![1], vec![0; 1025]]).is_err());
        assert_eq!(owner.exchange(vec![vec![2], vec![3]]).unwrap().blocking_wait().unwrap().unwrap(), vec![vec![2], vec![3]]);
        owner.close().unwrap().blocking_wait().unwrap().unwrap();
    }

    #[test]
    fn explicit_abort_reaps_child_and_drains_accepted_observers() {
        let process = start("import time;time.sleep(60)", 2);
        let first = process.exchange(vec![1]).unwrap();
        let second = process.exchange(vec![2]).unwrap();
        let stopped = process.abort().unwrap();
        assert!(first.blocking_wait().unwrap().is_err());
        assert!(second.blocking_wait().unwrap().is_err());
        assert_eq!(stopped.blocking_wait().unwrap().unwrap(), -1);
    }

    #[test]
    fn persistent_process_preserves_order_and_close_drains_abandoned_observers() {
        let process = start(ECHO, 4);
        let first = process.exchange(b"first".to_vec()).unwrap();
        let second = process.exchange(b"second".to_vec()).unwrap();
        drop(first);
        let closed = process.close().unwrap();
        assert!(process.exchange(b"late".to_vec()).is_err());
        assert_eq!(second.blocking_wait().unwrap().unwrap(), b"second");
        assert_eq!(closed.blocking_wait().unwrap().unwrap(), 0);
    }

    #[test]
    fn malformed_response_fails_all_accepted_work_without_replay() {
        let process = start("import sys\nsys.stdin.buffer.read(16)\nsys.stdout.buffer.write(bytes(16));sys.stdout.buffer.flush()", 2);
        let first = process.exchange(b"a".to_vec()).unwrap();
        let second = process.exchange(b"b".to_vec()).unwrap();
        assert!(first.blocking_wait().unwrap().is_err());
        assert!(second.blocking_wait().unwrap().is_err());
        process.close().unwrap().blocking_wait().unwrap().unwrap();
    }

    #[test]
    fn capacity_and_frame_limits_reject_before_submission() {
        let process = start(ECHO, 1);
        assert!(process.exchange(vec![0; 1025]).is_err());
        let first = process.exchange(vec![1]).unwrap();
        assert_eq!(process.exchange(vec![2]).err().unwrap().kind(), io::ErrorKind::WouldBlock);
        assert_eq!(first.blocking_wait().unwrap().unwrap(), vec![1]);
        process.close().unwrap().blocking_wait().unwrap().unwrap();
    }
}
