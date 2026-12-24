//! Business adapter; transport and capacity ownership live in the shared SDK.
use super::{DiscoveryError, Result};
fn sdk_error(error: omni_redis_connection::PoolError) -> DiscoveryError {
    match error {
        omni_redis_connection::PoolError::Redis(e) => e.into(),
        omni_redis_connection::PoolError::Admission(message) => {
            DiscoveryError::Invalid(message.into())
        }
    }
}
pub(super) use omni_redis_connection::PooledConnection;
use redis::Connection;
use std::{sync::Arc, time::Duration};
pub(super) struct RedisPool {
    sdk: Arc<omni_redis_connection::Pool>,
}
impl RedisPool {
    pub fn new(url: &str, capacity: usize) -> Result<Arc<Self>> {
        let sdk=omni_redis_connection::Pool::new(url,capacity,Duration::from_secs(5))?;
        Ok(Arc::new(Self {sdk}))
    }
    pub fn generation(&self) -> u64 {
        self.sdk.generation()
    }
    pub fn is_sentinel(&self) -> bool {
        self.sdk.is_sentinel()
    }
    pub fn invalidate_on_error(&self, error: &DiscoveryError) {
        if let DiscoveryError::Redis(redis_error) = error {
            self.sdk.invalidate_on_error(redis_error);
        }
    }
    pub fn capacity(&self) -> usize {
        self.sdk.capacity()
    }
    pub fn acquire(self: &Arc<Self>) -> Result<PooledConnection> {
        Ok(self.sdk.acquire()?)
    }
    pub fn dedicated(&self, timeout: Duration) -> Result<Connection> {
        Ok(self.sdk.dedicated(timeout)?)
    }
    pub async fn query_pipeline<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        pipeline: redis::Pipeline,
    ) -> Result<T> {
        Ok(self.sdk.query_pipeline(pipeline).await.map_err(sdk_error)?)
    }
    pub async fn query_command<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        command: redis::Cmd,
    ) -> Result<T> {
        // Independent requests use the shared SDK's bounded native IO directly.
        // Ordering is explicit: await dependencies or use a business pipeline/Lua.
        if omni_redis_connection::packed_command_len(&command) > 1024 * 1024 {
            return Err(DiscoveryError::Invalid("control Redis command exceeds 1 MiB".into()));
        }
        self.sdk.query_command(command).await.map_err(sdk_error)
    }
    pub async fn query_command_in_runtime<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        command: redis::Cmd,
    ) -> Result<T> {
        if omni_redis_connection::packed_command_len(&command) > 1024 * 1024 {
            return Err(DiscoveryError::Invalid("control Redis command exceeds 1 MiB".into()));
        }
        self.sdk
            .query_command_in_runtime(command)
            .await
            .map_err(sdk_error)
    }
    pub async fn invoke_script<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        script: &'static redis::Script,
        keys: Vec<String>,
        args: Vec<String>,
    ) -> Result<T> {
        self.sdk
            .invoke_script(script, keys, args)
            .await
            .map_err(sdk_error)
    }
    pub async fn invoke_script_in_runtime<T: redis::FromRedisValue + Send + 'static>(
        self: &Arc<Self>,
        script: &'static redis::Script,
        keys: Vec<String>,
        args: Vec<String>,
    ) -> Result<T> {
        self.sdk
            .invoke_script_in_runtime(script, keys, args)
            .await
            .map_err(sdk_error)
    }
    pub async fn deployment_ready_in(self: &Arc<Self>, key_space: &super::version::KeySpace, generation: &str, timeout: f64) -> Result<super::deployment::Observation> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(super::deployment::READY));
        let started = std::time::Instant::now();
        let keys = vec![super::deployment::key_in(key_space, generation)];
        let args = vec![timeout.to_string(), "snapshot".to_owned()];
        let value: redis::Value = self.invoke_script(script, keys, args).await?;
        super::deployment::Observation::decode(value, started)
    }
    pub async fn scan_async(self: &Arc<Self>, pattern: &str, count: usize) -> Result<Vec<String>> {
        let mut cursor = 0u64;
        let mut keys = Vec::new();
        for _ in 0..crate::hyperparams::discovery::REDIS_SCAN_MAX_ITERATIONS {
            let mut command = redis::cmd("SCAN");
            command
                .arg(cursor)
                .arg("MATCH")
                .arg(pattern)
                .arg("COUNT")
                .arg(count);
            let (next, batch): (u64, Vec<String>) = self.query_command(command).await?;
            keys.extend(batch);
            if next == 0 {
                return Ok(keys);
            }
            cursor = next;
        }
        Err(DiscoveryError::Invalid(format!(
            "redis SCAN exceeded maximum iterations ({}) for pattern {pattern:?}",
            crate::hyperparams::discovery::REDIS_SCAN_MAX_ITERATIONS
        )))
    }
}
pub(super) fn scan(
    connection: &mut Connection,
    pattern: &str,
    count: usize,
) -> Result<Vec<String>> {
    let mut cursor = 0u64;
    let mut result = Vec::new();
    for _ in 0..crate::hyperparams::discovery::REDIS_SCAN_MAX_ITERATIONS {
        let (next, keys): (u64, Vec<String>) = redis::cmd("SCAN")
            .arg(cursor)
            .arg("MATCH")
            .arg(pattern)
            .arg("COUNT")
            .arg(count)
            .query(connection)?;
        result.extend(keys);
        if next == 0 {
            return Ok(result);
        }
        cursor = next;
    }
    Err(DiscoveryError::Invalid(format!(
        "redis SCAN exceeded maximum iterations ({}) for pattern {pattern:?}",
        crate::hyperparams::discovery::REDIS_SCAN_MAX_ITERATIONS
    )))
}
