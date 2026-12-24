//! Shared connection discovery for Control Flow and Data Flow. No commands are
//! replayed here. Sentinel is consulted on connection creation, never per key.
use redis::{
    sentinel::SentinelNodeConnectionInfo, AsyncConnectionConfig, Client, Connection,
    IntoConnectionInfo, RedisError, RedisResult,
};
use serde::{Deserialize, Serialize};
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

/// Deployment ownership (remote/resource/local) is deliberately separate from
/// the wire topology. This serialized value may replace a legacy Redis URL.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "topology", rename_all = "snake_case", deny_unknown_fields)]
pub enum Config {
    Direct {
        url: String,
    },
    Sentinel {
        endpoints: Vec<String>,
        service: String,
        #[serde(default)]
        db: i64,
        #[serde(default)]
        username: Option<String>,
        #[serde(default)]
        password: Option<String>,
    },
}
fn invalid(message: &'static str) -> RedisError {
    (redis::ErrorKind::InvalidClientConfig, message).into()
}

/// Exact RESP2 encoded byte length without materializing a temporary buffer.
pub fn packed_command_len(command: &redis::Cmd) -> usize {
    fn digits(value: usize) -> usize {
        if value == 0 {
            1
        } else {
            value.ilog10() as usize + 1
        }
    }
    let args = command.args_iter();
    let mut size = 1 + digits(args.len()) + 2;
    for arg in args {
        match arg {
            redis::Arg::Simple(bytes) => {
                size += 1 + digits(bytes.len()) + 2 + bytes.len() + 2;
            }
            redis::Arg::Cursor => return command.get_packed_command().len(),
        }
    }
    size
}

/// Returns true when a Redis error indicates transport/connection loss or a
/// primary role change, as opposed to an application-level command error
/// (e.g., WRONGTYPE or Lua validation errors) on a healthy socket.
pub fn should_invalidate_error(error: &RedisError) -> bool {
    if error.is_connection_dropped()
        || error.is_io_error()
        || error.is_timeout()
        || error.is_connection_refusal()
        || error.is_cluster_error()
    {
        return true;
    }
    match error.kind() {
        redis::ErrorKind::ReadOnly
        | redis::ErrorKind::MasterDown
        | redis::ErrorKind::BusyLoadingError
        | redis::ErrorKind::TryAgain
        | redis::ErrorKind::ClusterDown => true,
        _ => matches!(
            error.code(),
            Some("READONLY" | "MASTERDOWN" | "LOADING" | "TRYAGAIN" | "CLUSTERDOWN")
        ),
    }
}

impl Config {
    pub fn parse(value: &str) -> RedisResult<Self> {
        let config = if value.trim_start().starts_with('{') {
            serde_json::from_str(value)
                .map_err(|_| invalid("invalid Redis connection configuration"))?
        } else {
            Self::Direct { url: value.into() }
        };
        match &config {
            Self::Direct { url } => {
                Client::open(url.as_str()).map_err(|_| invalid("invalid Redis URL"))?;
            }
            Self::Sentinel {
                endpoints,
                service,
                db,
                ..
            } => {
                if endpoints.is_empty()
                    || endpoints.len() > 64
                    || service.is_empty()
                    || service.len() > 128
                    || !service
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                    || *db < 0
                {
                    return Err(invalid("invalid Sentinel endpoints/service/database"));
                }
                for endpoint in endpoints {
                    let info = endpoint
                        .as_str()
                        .into_connection_info()
                        .map_err(|_| invalid("invalid Sentinel endpoint"))?;
                    if !matches!(info.addr, redis::ConnectionAddr::Tcp(_, _)) {
                        return Err(invalid(
                            "Sentinel endpoints require TCP; TLS is not enabled in this build",
                        ));
                    }
                }
            }
        }
        Ok(config)
    }
    pub fn is_loopback_direct(&self) -> RedisResult<bool> {
        let Self::Direct { url } = self else {
            return Ok(false);
        };
        let info = url
            .as_str()
            .into_connection_info()
            .map_err(|_| invalid("invalid Redis URL"))?;
        Ok(match info.addr {
            redis::ConnectionAddr::Tcp(ref host, _)
            | redis::ConnectionAddr::TcpTls { ref host, .. } => {
                matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1")
            }
            _ => false,
        })
    }
    fn node_info(&self) -> SentinelNodeConnectionInfo {
        match self {
            Self::Sentinel {
                db,
                username,
                password,
                ..
            } => SentinelNodeConnectionInfo {
                tls_mode: None,
                redis_connection_info: Some(redis::RedisConnectionInfo {
                    db: *db,
                    username: username.clone(),
                    password: password.clone(),
                    ..Default::default()
                }),
            },
            _ => SentinelNodeConnectionInfo::default(),
        }
    }
}
struct State {
    generation: AtomicU64,
    watching: AtomicBool,
    address: Mutex<Option<String>>,
    seeds: Mutex<Vec<redis::ConnectionInfo>>,
}
#[derive(Clone)]
pub struct Connector {
    config: Arc<Config>,
    state: Arc<State>,
}
impl Connector {
    pub fn new(value: &str) -> RedisResult<Self> {
        let config = Config::parse(value)?;
        let seeds = match &config {
            Config::Sentinel { endpoints, .. } => endpoints
                .iter()
                .map(|s| s.as_str().into_connection_info())
                .collect::<RedisResult<Vec<_>>>()?,
            _ => Vec::new(),
        };
        Ok(Self {
            config: Arc::new(config),
            state: Arc::new(State {
                generation: AtomicU64::new(0),
                watching: AtomicBool::new(false),
                address: Mutex::new(None),
                seeds: Mutex::new(seeds),
            }),
        })
    }
    pub fn generation(&self) -> u64 {
        self.state.generation.load(Ordering::Acquire)
    }
    pub fn invalidate(&self) {
        self.state.generation.fetch_add(1, Ordering::AcqRel);
    }
    pub fn is_sentinel(&self) -> bool {
        matches!(&*self.config, Config::Sentinel { .. })
    }
    fn remember(&self, client: &Client) {
        let address = client.get_connection_info().addr.to_string();
        let mut old = self.state.address.lock().unwrap();
        if old.as_ref().is_some_and(|value| value != &address) {
            self.invalidate();
        }
        *old = Some(address);
    }
    fn watch(&self) {
        if !self.is_sentinel() || self.state.watching.swap(true, Ordering::AcqRel) {
            return;
        }
        let config = Arc::downgrade(&self.config);
        let state = Arc::downgrade(&self.state);
        let result = omni_native_runtime::io::submit(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                let (Some(config), Some(state)) = (config.upgrade(), state.upgrade()) else {
                    break;
                };
                let connector = Self { config, state };
                // Monitor traffic is independent of the request path. Sentinel
                // unavailability alone must not discard a healthy master socket.
                if connector.resolve(Duration::from_secs(2)).await.is_ok() {
                    let _ =
                        tokio::time::timeout(Duration::from_secs(2), connector.learn_seeds()).await;
                }
            }
        });
        if result.is_err() {
            self.state.watching.store(false, Ordering::Release);
        }
    }
    async fn resolve(&self, timeout: Duration) -> RedisResult<Client> {
        match &*self.config {
            Config::Direct { url } => Client::open(url.as_str()),
            Config::Sentinel { service, .. } => {
                let endpoints = self.state.seeds.lock().unwrap().clone();
                let deadline = Instant::now() + timeout;
                // Bound each seed so a blackholed seed cannot consume the whole
                // deadline, while keeping a minimum floor so accumulated stale
                // seeds do not starve live Sentinels with tiny slices.
                let per_seed = (timeout / endpoints.len().max(1) as u32)
                    .max(Duration::from_millis(500))
                    .min(timeout);
                let mut last = invalid("no reachable Sentinel master");
                for endpoint in &endpoints {
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    let budget = remaining.min(per_seed);
                    let attempt = tokio::time::timeout(budget, async {
                        let mut sentinel =
                            redis::sentinel::Sentinel::build(vec![endpoint.clone()])?;
                        sentinel
                            .async_master_for(service, Some(&self.config.node_info()))
                            .await
                    })
                    .await;
                    match attempt {
                        Ok(Ok(client)) => {
                            self.remember(&client);
                            let mut seeds = self.state.seeds.lock().unwrap();
                            if let Some(index) = seeds.iter().position(|s| s.addr == endpoint.addr)
                            {
                                seeds.swap(0, index);
                            }
                            return Ok(client);
                        }
                        Ok(Err(error)) => last = error,
                        Err(_) => {
                            last = std::io::Error::new(
                                std::io::ErrorKind::TimedOut,
                                "Sentinel discovery timed out",
                            )
                            .into()
                        }
                    }
                }
                Err(last)
            }
        }
    }
    async fn learn_seeds(&self) -> RedisResult<()> {
        let Config::Sentinel { service, .. } = &*self.config else {
            return Ok(());
        };
        let Some(seed) = self.state.seeds.lock().unwrap().first().cloned() else {
            return Ok(());
        };
        let config = AsyncConnectionConfig::new()
            .set_connection_timeout(Duration::from_secs(2))
            .set_response_timeout(Duration::from_secs(2));
        let mut connection = Client::open(seed.clone())?
            .get_multiplexed_async_connection_with_config(&config)
            .await?;
        let peers: Vec<std::collections::HashMap<String, String>> = redis::cmd("SENTINEL")
            .arg("SENTINELS")
            .arg(service)
            .query_async(&mut connection)
            .await?;
        let mut seeds = self.state.seeds.lock().unwrap();
        for peer in peers {
            if peer.get("flags").is_some_and(|flags| {
                flags
                    .split(',')
                    .any(|f| matches!(f, "s_down" | "o_down" | "disconnected"))
            }) {
                continue;
            }
            let (Some(host), Some(port)) = (
                peer.get("ip"),
                peer.get("port").and_then(|s| s.parse::<u16>().ok()),
            ) else {
                continue;
            };
            let mut candidate = seed.clone();
            candidate.addr = redis::ConnectionAddr::Tcp(host.clone(), port);
            if seeds.len() < 64 && !seeds.iter().any(|s| s.addr == candidate.addr) {
                seeds.push(candidate);
            }
        }
        Ok(())
    }
    pub fn get_connection(&self) -> RedisResult<Connection> {
        self.get_connection_with_timeout(Duration::from_secs(5))
    }
    /// Startup-only synchronous bridge; network discovery uses the shared native executor.
    pub fn get_connection_with_timeout(&self, timeout: Duration) -> RedisResult<Connection> {
        self.watch();
        let connector = self.clone();
        let pending =
            omni_native_runtime::io::submit(async move { connector.resolve(timeout).await })?;
        let client = omni_native_runtime::task::block_on(pending)
            .ok_or_else(|| invalid("Redis discovery executor stopped"))??;
        let connection = client.get_connection_with_timeout(timeout)?;
        connection.set_read_timeout(Some(timeout))?;
        connection.set_write_timeout(Some(timeout))?;
        Ok(connection)
    }
    pub async fn connect(
        &self,
        timeout: Duration,
    ) -> RedisResult<redis::aio::MultiplexedConnection> {
        self.watch();
        let config = AsyncConnectionConfig::new()
            .set_connection_timeout(timeout)
            .set_response_timeout(timeout);
        tokio::time::timeout(timeout, async {
            self.resolve(timeout)
                .await?
                .get_multiplexed_async_connection_with_config(&config)
                .await
        })
        .await
        .map_err(|_| {
            RedisError::from(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "Redis discovery/connect timed out",
            ))
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detects_loopback_direct_urls_consistently() {
        assert!(Config::parse("redis://127.0.0.1:6379/0").unwrap().is_loopback_direct().unwrap());
        assert!(Config::parse("redis://localhost:6379/0").unwrap().is_loopback_direct().unwrap());
        assert!(Config::parse("redis://[::1]:6379/0").unwrap().is_loopback_direct().unwrap());
        assert!(!Config::parse("redis://10.0.0.1:6379/0").unwrap().is_loopback_direct().unwrap());
        assert!(!Config::parse(r#"{"topology":"sentinel","endpoints":["redis://127.0.0.1:26379"],"service":"shared"}"#).unwrap().is_loopback_direct().unwrap());
    }
    #[test]
    fn classifies_transport_and_role_errors_separately_from_business_errors() {
        let io_err: RedisError = std::io::Error::new(std::io::ErrorKind::ConnectionReset, "reset").into();
        assert!(should_invalidate_error(&io_err));
        let readonly: RedisError = (redis::ErrorKind::ReadOnly, "READONLY").into();
        assert!(should_invalidate_error(&readonly));
        let masterdown: RedisError = (redis::ErrorKind::MasterDown, "MASTERDOWN").into();
        assert!(should_invalidate_error(&masterdown));
        let wrongtype: RedisError = (redis::ErrorKind::TypeError, "WRONGTYPE").into();
        assert!(!should_invalidate_error(&wrongtype));
    }
    #[test]
    fn packed_command_len_matches_redis_encoder() {
        for length in [0, 1, 9, 10, 99, 100, 1000] {
            let mut command = redis::cmd("SET");
            command.arg("key").arg(vec![b'x'; length]);
            assert_eq!(packed_command_len(&command), command.get_packed_command().len());
        }
    }
    #[test]
    fn validates_topology_without_connecting_or_exposing_credentials() {
        assert!(Config::parse("redis://127.0.0.1:6379/0").is_ok());
        assert!(Config::parse(r#"{"topology":"sentinel","endpoints":["redis://127.0.0.1:26379"],"service":"shared-app"}"#).is_ok());
        for value in [
            r#"{"topology":"sentinel","endpoints":[],"service":"x"}"#,
            r#"{"topology":"sentinel","endpoints":["secret"],"service":"x"}"#,
            r#"{"topology":"direct","url":"secret","unexpected":true}"#,
        ] {
            let err = Config::parse(value).err().unwrap().to_string();
            assert!(!err.contains("secret"));
        }
    }
    #[test]
    fn clones_share_socket_generation_but_not_independent_clients() {
        let a = Connector::new("redis://127.0.0.1").unwrap();
        let b = a.clone();
        let c = Connector::new("redis://127.0.0.1").unwrap();
        a.invalidate();
        assert_eq!(b.generation(), 1);
        assert_eq!(c.generation(), 0);
    }
}

/// Startup/administrative synchronous commands share discovery and socket
/// generations with async users. This never retries an ambiguous mutation.
pub struct StartupClient {
    connector: Connector,
    connection: Mutex<Option<(u64, Connection)>>,
    timeout: Duration,
}
impl StartupClient {
    pub fn new(config: &str, timeout: Duration) -> RedisResult<Self> {
        Ok(Self {
            connector: Connector::new(config)?,
            connection: Mutex::new(None),
            timeout,
        })
    }
    pub fn query<T: redis::FromRedisValue>(&self, command: redis::Cmd) -> RedisResult<T> {
        let mut slot = self
            .connection
            .lock()
            .map_err(|_| invalid("startup connection poisoned"))?;
        let generation = self.connector.generation();
        if slot.as_ref().is_some_and(|(g, _)| *g != generation) {
            *slot = None;
        }
        let result = (|| {
            if slot.is_none() {
                let connection = self.connector.get_connection_with_timeout(self.timeout)?;
                let connected_generation = self.connector.generation();
                *slot = Some((
                    connected_generation,
                    connection,
                ));
            }
            command.query(&mut slot.as_mut().unwrap().1)
        })();
        if let Err(ref error) = result {
            *slot = None;
            if should_invalidate_error(error) {
                self.connector.invalidate();
            }
        }
        result
    }
}

#[cfg(feature = "python")]
pub mod python;

mod pool;
pub use pool::{Pool, PoolError, PooledConnection};
