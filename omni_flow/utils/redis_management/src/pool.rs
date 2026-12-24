//! Shared transport only: business owners supply complete operations/batches.
use crate::{should_invalidate_error, Connector};
use omni_native_runtime::io;
use redis::{Connection, ConnectionLike, RedisError, RedisResult};
use std::{
    future::Future,
    ops::{Deref, DerefMut},
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
type Operation<'a, T> = Pin<Box<dyn Future<Output = RedisResult<T>> + Send + 'a>>;
type SharedOperation<'a, T> = Pin<Box<dyn Future<Output = RedisResult<T>> + Send + 'a>>;
fn error(message: &'static str) -> RedisError {
    (redis::ErrorKind::ClientError, message).into()
}
fn is_multiplex_safe_cmd(command: &redis::Cmd) -> bool {
    let Some(redis::Arg::Simple(name)) = command.args_iter().next() else {
        return false;
    };
    !(name.eq_ignore_ascii_case(b"BLPOP")
        || name.eq_ignore_ascii_case(b"BRPOP")
        || name.eq_ignore_ascii_case(b"BLMOVE")
        || name.eq_ignore_ascii_case(b"BLMPOP")
        || name.eq_ignore_ascii_case(b"BZPOPMIN")
        || name.eq_ignore_ascii_case(b"BZPOPMAX")
        || name.eq_ignore_ascii_case(b"BZMPOP")
        || name.eq_ignore_ascii_case(b"BRPOPLPUSH")
        || name.eq_ignore_ascii_case(b"XREAD")
        || name.eq_ignore_ascii_case(b"XREADGROUP")
        || name.eq_ignore_ascii_case(b"WAIT")
        || name.eq_ignore_ascii_case(b"WAITAOF")
        || name.eq_ignore_ascii_case(b"CLIENT")
        || name.eq_ignore_ascii_case(b"AUTH")
        || name.eq_ignore_ascii_case(b"SELECT")
        || name.eq_ignore_ascii_case(b"SUBSCRIBE")
        || name.eq_ignore_ascii_case(b"PSUBSCRIBE")
        || name.eq_ignore_ascii_case(b"SSUBSCRIBE")
        || name.eq_ignore_ascii_case(b"UNSUBSCRIBE")
        || name.eq_ignore_ascii_case(b"PUNSUBSCRIBE")
        || name.eq_ignore_ascii_case(b"SUNSUBSCRIBE")
        || name.eq_ignore_ascii_case(b"MONITOR")
        || name.eq_ignore_ascii_case(b"MULTI")
        || name.eq_ignore_ascii_case(b"EXEC")
        || name.eq_ignore_ascii_case(b"DISCARD")
        || name.eq_ignore_ascii_case(b"WATCH")
        || name.eq_ignore_ascii_case(b"UNWATCH")
        || name.eq_ignore_ascii_case(b"QUIT")
        || name.eq_ignore_ascii_case(b"RESET")
        || name.eq_ignore_ascii_case(b"HELLO"))
}
fn is_multiplex_safe_pipeline(pipeline: &redis::Pipeline) -> bool {
    pipeline.cmd_iter().all(is_multiplex_safe_cmd)
}
/// Admission failure means no business command was submitted. Redis errors
/// may describe an ambiguous write and must not be automatically replayed.
#[derive(Debug)]
pub enum PoolError {
    Admission(&'static str),
    Redis(RedisError),
}
impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Admission(message) => f.write_str(message),
            Self::Redis(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for PoolError {}
impl From<RedisError> for PoolError {
    fn from(error: RedisError) -> Self {
        Self::Redis(error)
    }
}
impl From<std::io::Error> for PoolError {
    fn from(error: std::io::Error) -> Self {
        Self::Redis(error.into())
    }
}
enum Socket {
    Sync(Connection),
    Async(redis::aio::MultiplexedConnection),
}
#[derive(Default)]
struct SharedMultiplexed {
    generation: u64,
    sockets: Vec<redis::aio::MultiplexedConnection>,
}
/// Independent pool per business owner; no global batching or mutation replay.
pub struct Pool {
    connector: Connector,
    timeout: Duration,
    pid: u32,
    capacity: usize,
    permits: Arc<io::Semaphore>,
    idle: Mutex<Vec<(u64, Socket)>>,
    shared: Mutex<SharedMultiplexed>,
    next_shared: AtomicUsize,
    connecting: io::StateMutex<()>,
}
impl Pool {
    pub fn new(config: &str, capacity: usize, timeout: Duration) -> RedisResult<Arc<Self>> {
        if capacity == 0 || timeout.is_zero() {
            return Err(error("invalid Redis pool capacity/timeout"));
        }
        Ok(Arc::new(Self {
            connector: Connector::new(config)?,
            timeout,
            pid: omni_native_runtime::process::current_pid(),
            capacity,
            permits: Arc::new(io::Semaphore::new(capacity)),
            idle: Mutex::new(Vec::new()),
            shared: Mutex::new(SharedMultiplexed::default()),
            next_shared: AtomicUsize::new(0),
            connecting: io::StateMutex::new(()),
        }))
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn available_permits(&self) -> usize {
        self.permits.available_permits()
    }
    pub fn generation(&self) -> u64 {
        self.connector.generation()
    }
    pub fn is_sentinel(&self) -> bool {
        self.connector.is_sentinel()
    }
    pub fn invalidate(&self) {
        self.connector.invalidate();
    }
    pub fn invalidate_on_error(&self, error: &RedisError) {
        if should_invalidate_error(error) {
            self.connector.invalidate();
        }
    }
    fn check_pid(&self) -> RedisResult<()> {
        if self.pid != omni_native_runtime::process::current_pid() {
            Err(error("Redis pool inherited across fork"))
        } else {
            Ok(())
        }
    }
    fn take_shared(&self) -> Option<(u64, redis::aio::MultiplexedConnection)> {
        let generation = self.generation();
        let (selected, stale) = {
            let mut shared = self.shared.lock().unwrap();
            if shared.generation != generation {
                let stale = std::mem::take(&mut shared.sockets);
                shared.generation = generation;
                (None, stale)
            } else if !shared.sockets.is_empty() {
                let idx = self.next_shared.fetch_add(1, Ordering::Relaxed) % shared.sockets.len();
                (Some((generation, shared.sockets[idx].clone())), Vec::new())
            } else {
                (None, Vec::new())
            }
        };
        drop(stale);
        selected
    }
    fn invalidate_shared(&self, generation: u64) {
        let stale = {
            let mut shared = self.shared.lock().unwrap();
            if shared.generation == generation {
                std::mem::take(&mut shared.sockets)
            } else {
                Vec::new()
            }
        };
        drop(stale);
    }
    fn take(&self, asynchronous: bool) -> Option<(u64, Socket)> {
        let (cached,retired,stale) = {
            let mut idle = self.idle.lock().unwrap();
            let stale=if idle.first().is_some_and(|(g,_)|*g!=self.generation()) {
                std::mem::take(&mut *idle)
            } else {Vec::new()};
            let index=idle.iter().rposition(|(_,s)|matches!(s,Socket::Async(_))==asynchronous);
            match index {
                Some(index)=>(Some(idle.swap_remove(index)),None,stale),
                None=>(None,idle.pop(),stale),
            }
        };
        // Driver destruction may invoke cancellation: never do it under locks.
        drop(retired);drop(stale);cached
    }

    /// Runs admission and IO in an owned native task. Dropping the observer
    /// cannot release capacity while the operation still owns the socket.
    /// `fresh` lets the business initialize scripts/policies once per socket.
    pub async fn execute<T, F>(self: &Arc<Self>, operation: F) -> Result<T, PoolError>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(&'a mut redis::aio::MultiplexedConnection, bool) -> Operation<'a, T>
            + Send
            + 'static,
    {
        self.check_pid()?;
        let pool = self.clone();
        io::submit(async move {
            let permit = io::timeout(pool.timeout, pool.permits.clone().acquire_owned())
                .await
                .map_err(|_| PoolError::Admission("Redis pool wait timed out"))?
                .map_err(|_| PoolError::Admission("Redis pool closed"))?;
            let cached = pool.take(true);
            let generation = pool.generation();
            let mut lease = Lease {
                pool: pool.clone(),
                socket: cached.filter(|(g,_)|*g==generation).map(|(_, s)| s),
                generation,
                _permit: permit,
                reusable: false,
            };
            // Coordinate pool growth, not business IO. While one socket is
            // being established, returned idle sockets may satisfy other
            // callers; recheck before opening another physical connection.
            let mut fresh = false;
            if lease.socket.is_none() {
                io::timeout(pool.timeout, async {
                    let _connecting = pool.connecting.lock_async().await;
                    lease.generation = pool.generation();
                    lease.socket = pool.take(true).filter(|(g, _)| *g == lease.generation).map(|(_, s)| s);
                    if lease.socket.is_none() {
                        lease.socket = Some(Socket::Async(pool.connector.connect(pool.timeout).await?));
                        // Capture generation after connect(): Sentinel discovery inside connect()
                        // may have observed a failover and advanced generation.
                        lease.generation = pool.generation();
                        fresh = true;
                    }
                    Ok::<(), RedisError>(())
                }).await.map_err(|_| PoolError::Admission("Redis connection setup timed out"))??;
            }
            let Some(Socket::Async(connection)) = lease.socket.as_mut() else {
                unreachable!()
            };
            let result = operation(connection, fresh).await;
            match &result {
                Ok(_) => lease.reusable = true,
                Err(error) => {
                    lease.reusable = false;
                    pool.invalidate_on_error(error);
                }
            }
            result.map_err(PoolError::from)
        })?
        .await
        .ok_or_else(|| error("Redis IO owner stopped"))?
    }
    async fn execute_shared<T, F>(self: &Arc<Self>, operation: F) -> Result<T, PoolError>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(&'a mut redis::aio::MultiplexedConnection) -> SharedOperation<'a, T>
            + Send
            + 'static,
    {
        self.check_pid()?;
        let pool = self.clone();
        io::submit(async move { pool.execute_shared_inline(operation).await })?
            .await
            .ok_or_else(|| error("Redis IO owner stopped"))?
    }
    async fn execute_shared_inline<T, F>(self: &Arc<Self>, operation: F) -> Result<T, PoolError>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(&'a mut redis::aio::MultiplexedConnection) -> SharedOperation<'a, T>
            + Send
            + 'static,
    {
        self.check_pid()?;
        let _permit = io::timeout(self.timeout, self.permits.clone().acquire_owned())
            .await
            .map_err(|_| PoolError::Admission("Redis pool wait timed out"))?
            .map_err(|_| PoolError::Admission("Redis pool closed"))?;
        let (conn_generation, mut connection) = match self.take_shared() {
            Some(pair) => pair,
            None => io::timeout(self.timeout, async {
                let _connecting = self.connecting.lock_async().await;
                if let Some(pair) = self.take_shared() {
                    return Ok::<_, RedisError>(pair);
                }
                let conn = self.connector.connect(self.timeout).await?;
                let generation = self.generation();
                let stale = {
                    let mut shared = self.shared.lock().unwrap();
                    let stale = if shared.generation != generation {
                        std::mem::take(&mut shared.sockets)
                    } else {
                        Vec::new()
                    };
                    shared.generation = generation;
                    shared.sockets.push(conn.clone());
                    stale
                };
                drop(stale);
                Ok((generation, conn))
            })
            .await
            .map_err(|_| PoolError::Admission("Redis connection setup timed out"))??,
        };
        let result = operation(&mut connection).await;
        if let Err(error) = &result {
            if should_invalidate_error(error) {
                self.invalidate_shared(conn_generation);
                self.invalidate_on_error(error);
            }
        }
        result.map_err(PoolError::from)
    }
    pub async fn query_pipeline<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        pipeline: redis::Pipeline,
    ) -> Result<T, PoolError> {
        if is_multiplex_safe_pipeline(&pipeline) {
            self.execute_shared(move |connection| {
                Box::pin(async move { pipeline.query_async(connection).await })
            })
            .await
        } else {
            self.execute(move |connection, _| {
                Box::pin(async move { pipeline.query_async(connection).await })
            })
            .await
        }
    }
    pub async fn query_command<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        command: redis::Cmd,
    ) -> Result<T, PoolError> {
        if is_multiplex_safe_cmd(&command) {
            self.execute_shared(move |connection| {
                Box::pin(async move { command.query_async(connection).await })
            })
            .await
        } else {
            self.execute(move |connection, _| {
                Box::pin(async move { command.query_async(connection).await })
            })
            .await
        }
    }
    /// Execute inside an already-owned Tokio IO lane task (e.g. `KeyedOrderedLanes`),
    /// avoiding a redundant `io::submit` task spawn and promise hop.
    pub async fn query_command_in_runtime<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        command: redis::Cmd,
    ) -> Result<T, PoolError> {
        if is_multiplex_safe_cmd(&command) {
            self.execute_shared_inline(move |connection| {
                Box::pin(async move { command.query_async(connection).await })
            })
            .await
        } else {
            self.execute(move |connection, _| {
                Box::pin(async move { command.query_async(connection).await })
            })
            .await
        }
    }
    pub async fn invoke_script<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        script: &'static redis::Script,
        keys: Vec<String>,
        args: Vec<String>,
    ) -> Result<T, PoolError> {
        self.execute_shared(move |connection| {
            Box::pin(async move {
                let mut invocation = script.prepare_invoke();
                for key in &keys {
                    invocation.key(key);
                }
                for arg in &args {
                    invocation.arg(arg);
                }
                invocation.invoke_async(connection).await
            })
        })
        .await
    }
    /// Execute a script inside an already-owned Tokio IO lane task without a
    /// redundant `io::submit` task spawn and promise hop.
    pub async fn invoke_script_in_runtime<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        script: &'static redis::Script,
        keys: Vec<String>,
        args: Vec<String>,
    ) -> Result<T, PoolError> {
        self.execute_shared_inline(move |connection| {
            Box::pin(async move {
                let mut invocation = script.prepare_invoke();
                for key in &keys {
                    invocation.key(key);
                }
                for arg in &args {
                    invocation.arg(arg);
                }
                invocation.invoke_async(connection).await
            })
        })
        .await
    }
    /// Startup/admin synchronous users share the physical quota. They must not
    /// block an async owner loop waiting for admission.
    pub fn acquire(self: &Arc<Self>) -> RedisResult<PooledConnection> {
        self.check_pid()?;
        let permit = self
            .permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| error("Redis pool max_connections exceeded"))?;
        let cached = self.take(false);
        let generation = self.generation();
        let mut lease = Lease {
            pool: self.clone(),
            socket: cached.filter(|(g,_)|*g==generation).map(|(_, s)| s),
            generation,
            _permit: permit,
            reusable: true,
        };
        if lease.socket.is_none() {
            lease.socket = Some(Socket::Sync(
                self.connector.get_connection_with_timeout(self.timeout)?,
            ));
            lease.generation = self.generation();
        }
        Ok(PooledConnection(lease))
    }
    pub fn dedicated(&self, timeout: Duration) -> RedisResult<Connection> {
        self.check_pid()?;
        self.connector.get_connection_with_timeout(timeout)
    }
}
struct Lease {
    pool: Arc<Pool>,
    socket: Option<Socket>,
    generation: u64,
    _permit: io::OwnedSemaphorePermit,
    reusable: bool,
}
impl Drop for Lease {
    fn drop(&mut self) {
        if self.pool.pid != omni_native_runtime::process::current_pid() {
            std::mem::forget(self.socket.take());
            return;
        }
        let healthy = match &self.socket {
            Some(Socket::Sync(c)) => c.is_open(),
            Some(Socket::Async(_)) => true,
            None => false,
        };
        if self.reusable && healthy && self.generation == self.pool.generation() {
            if let Some(socket) = self.socket.take() {
                self.pool
                    .idle
                    .lock()
                    .unwrap()
                    .push((self.generation, socket));
            }
        }
        // Idle socket is published before the permit wakes the oldest waiter.
    }
}
pub struct PooledConnection(Lease);
impl Deref for PooledConnection {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        match self.0.socket.as_ref().unwrap() {
            Socket::Sync(c) => c,
            _ => unreachable!(),
        }
    }
}
impl DerefMut for PooledConnection {
    fn deref_mut(&mut self) -> &mut Connection {
        match self.0.socket.as_mut().unwrap() {
            Socket::Sync(c) => c,
            _ => unreachable!(),
        }
    }
}

#[cfg(test)]
#[path = "../tests/support/redis.rs"]
mod fixture;
#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::{promise::promise, task::block_on};
    use std::{
        task::{Context, Waker},
        time::Instant,
    };
    #[test]
    #[ignore = "manual cold/warm native Redis pool diagnostic"]
    fn cold_warm_connection_burst_diagnostic() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 64, Duration::from_secs(5)).unwrap();
        block_on(pool.query_command::<String>(redis::cmd("PING"))).unwrap();
        for round in 0..3 {
            let rows = block_on(omni_native_runtime::task::collect_bounded((0..128).map(|_| {
                let pool = pool.clone();
                async move {
                    let start = Instant::now();
                    pool.execute(move |connection, fresh| Box::pin(async move {
                        let ready = start.elapsed().as_secs_f64()*1000.0;
                        let _:String = redis::cmd("PING").query_async(connection).await?;
                        Ok((fresh, ready, start.elapsed().as_secs_f64()*1000.0))
                    })).await.unwrap()
                }
            }),std::num::NonZeroUsize::new(128).unwrap()));
            for fresh in [false,true] {
                let rows:Vec<_>=rows.iter().filter(|r|r.0==fresh).collect();
                if !rows.is_empty() {
                    eprintln!("POOL_BURST round={round} fresh={fresh} n={} ready_avg_ms={} total_avg_ms={} ready_max_ms={}",rows.len(), rows.iter().map(|r|r.1).sum::<f64>()/rows.len() as f64,rows.iter().map(|r|r.2).sum::<f64>()/rows.len() as f64,rows.iter().map(|r|r.1).fold(0.0,f64::max));
                }
            }
        }
    }
    #[test]
    fn queued_connection_setup_times_out_without_submitting_and_recovers() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 2, Duration::from_millis(30)).unwrap();
        let held = block_on(pool.connecting.lock_async());
        let mut increment = redis::cmd("INCR");
        increment.arg("not-submitted");
        assert!(matches!(block_on(pool.query_command::<i64>(increment)), Err(PoolError::Admission(_))));
        assert_eq!(pool.available_permits(), 2);
        assert_eq!(redis::cmd("EXISTS").arg("not-submitted").query::<i64>(&mut server.raw()).unwrap(), 0);
        drop(held);
        assert_eq!(block_on(pool.query_command::<String>(redis::cmd("PING"))).unwrap(), "PONG");
    }
    #[test]
    fn c128_capacity_one_waits_instead_of_rejecting_and_keeps_transactions() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 1, Duration::from_secs(5)).unwrap();
        let start = Instant::now();
        let mut tasks = Vec::new();
        for i in 0..128 {
            let pool = pool.clone();
            tasks.push(
                io::submit(async move {
                    let mut p = redis::pipe();
                    p.atomic()
                        .cmd("SET")
                        .arg(format!("key:{i}"))
                        .arg(i)
                        .ignore()
                        .cmd("GET")
                        .arg(format!("key:{i}"));
                    let (value,): (usize,) = pool.query_pipeline(p).await.unwrap();
                    assert_eq!(value, i);
                })
                .unwrap(),
            );
        }
        for task in tasks {
            block_on(task).unwrap();
        }
        assert_eq!(pool.available_permits(), 1);
        eprintln!(
            "C128 / pool1: 128 atomic SET+GET completed in {:?}",
            start.elapsed()
        );
    }
    #[test]
    fn observer_drop_keeps_capacity_until_physical_completion() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 1, Duration::from_secs(2)).unwrap();
        let (entered, entry) = std::sync::mpsc::channel();
        let (release, wait) = promise();
        let mut observer = Box::pin(pool.execute(move |c, _| {
            Box::pin(async move {
                entered.send(()).unwrap();
                wait.await;
                redis::cmd("INCR")
                    .arg("accepted")
                    .query_async::<i64>(c)
                    .await
            })
        }));
        assert!(observer
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending());
        entry.recv_timeout(Duration::from_secs(2)).unwrap();
        drop(observer);
        assert_eq!(pool.available_permits(), 0);
        release.resolve(());
        let mut get = redis::cmd("GET");
        get.arg("accepted");
        assert_eq!(block_on(pool.query_command::<i64>(get)).unwrap(), 1);
    }
    #[test]
    fn fifo_admission_and_cancelled_waiter() {
        let pool = Pool::new("redis://127.0.0.1:1", 1, Duration::from_secs(1)).unwrap();
        let held = block_on(pool.permits.clone().acquire_owned()).unwrap();
        let mut waits = Vec::new();
        for i in 0..32 {
            let mut wait = Box::pin(pool.permits.clone().acquire_owned());
            assert!(wait
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending());
            if i != 7 {
                waits.push(wait);
            }
        }
        drop(held);
        for wait in waits {
            drop(block_on(wait).unwrap());
        }
        assert_eq!(pool.available_permits(), 1);
    }
    #[test]
    fn lost_reply_is_not_replayed_and_bad_socket_is_retired() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 1, Duration::from_millis(50)).unwrap();
        let mut command = redis::cmd("EVAL");
        command.arg("redis.call('INCR',KEYS[1]); local t=redis.call('TIME'); local now=t[1]*1000000+t[2]; repeat t=redis.call('TIME') until t[1]*1000000+t[2]-now>180000; return 1").arg(1).arg("count");
        assert!(block_on(pool.query_command::<i64>(command)).is_err());
        assert!(pool.idle.lock().unwrap().is_empty());
        assert_eq!(
            redis::cmd("GET")
                .arg("count")
                .query::<i64>(&mut server.raw())
                .unwrap(),
            1
        );
        assert_eq!(
            block_on(pool.query_command::<String>(redis::cmd("PING"))).unwrap(),
            "PONG"
        );
    }
    #[test]
    fn application_error_does_not_invalidate_pool_generation() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 2, Duration::from_secs(1)).unwrap();
        assert_eq!(
            block_on(pool.query_command::<String>(redis::cmd("PING"))).unwrap(),
            "PONG"
        );
        let before = pool.generation();
        let mut set = redis::cmd("SET");
        set.arg("plain-string").arg("v");
        let _: String = block_on(pool.query_command(set)).unwrap();
        let mut wrongtype = redis::cmd("HGETALL");
        wrongtype.arg("plain-string");
        assert!(block_on(pool.query_command::<Vec<String>>(wrongtype)).is_err());
        assert_eq!(pool.generation(), before);
    }
    #[test]
    fn sync_and_async_share_quota_and_reconnect_after_generation_change() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 1, Duration::from_secs(1)).unwrap();
        let held = pool.acquire().unwrap();
        assert_eq!(pool.available_permits(), 0);
        drop(held);
        assert_eq!(
            block_on(pool.query_command::<String>(redis::cmd("PING"))).unwrap(),
            "PONG"
        );
        let old = pool.generation();
        pool.invalidate();
        assert_ne!(pool.generation(), old);
        assert_eq!(
            redis::cmd("PING")
                .query::<String>(&mut *pool.acquire().unwrap())
                .unwrap(),
            "PONG"
        );
    }
    #[test]
    fn shared_multiplexed_path_reuses_single_socket_across_c128_and_retires_on_error() {
        let server = fixture::Server::new();
        let pool = Pool::new(&server.url, 64, Duration::from_secs(5)).unwrap();
        let mut tasks = Vec::new();
        for i in 0..128 {
            let pool = pool.clone();
            tasks.push(
                io::submit(async move {
                    let mut p = redis::pipe();
                    p.atomic()
                        .cmd("SET")
                        .arg(format!("mux:{i}"))
                        .arg(i)
                        .ignore()
                        .cmd("GET")
                        .arg(format!("mux:{i}"));
                    let (value,): (usize,) = pool.query_pipeline(p).await.unwrap();
                    assert_eq!(value, i);
                })
                .unwrap(),
            );
        }
        for task in tasks {
            block_on(task).unwrap();
        }
        assert_eq!(pool.shared.lock().unwrap().sockets.len(), 1);
        assert!(pool.idle.lock().unwrap().is_empty());
        assert_eq!(pool.available_permits(), 64);
        let prev_gen = pool.generation();
        pool.invalidate();
        assert_ne!(pool.generation(), prev_gen);
        assert_eq!(
            block_on(pool.query_command::<String>(redis::cmd("PING"))).unwrap(),
            "PONG"
        );
        assert_eq!(pool.shared.lock().unwrap().generation, pool.generation());
        assert_eq!(pool.shared.lock().unwrap().sockets.len(), 1);
    }
}
