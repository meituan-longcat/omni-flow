//! Redis-backed system-prompt prefix affinity for load-first cache-aware routing.
//!
//! Records which replicas (`instance_id|boot_id|dp_idx`) recently served a given
//! explicit system-prompt hash. Local-only deployments (`MetadataMode::Local` or
//! loopback Redis under `PrefixAffinityMode::Auto`) skip all Redis IO completely.
use super::load::{PrefixAffinityConfig, PrefixAffinityMode};
use super::redis_pool::RedisPool;
use super::utils::RoleRouteCandidate;
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use omni_flow_data_flow_v2::global_param::metadata::redis::MetadataMode;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const SYSTEM_PROMPT_HASH_KEY: &str = crate::protocol::events::SYSTEM_PROMPT_HASH;
const SYSTEM_PROMPT_HASH_MAX_BYTES: usize =
    crate::hyperparams::discovery::SYSTEM_PROMPT_HASH_MAX_BYTES;

fn feed_bounded(hasher: &mut Blake2bVar, bytes: &[u8], remaining: &mut usize) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    let take = bytes.len().min(*remaining);
    if take > 0 {
        hasher.update(&bytes[..take]);
        *remaining -= take;
    }
}

/// Compute a bounded hash of explicit `role == "system"` messages inside `messages`.
/// Returns `None` when no explicit non-empty system prompt is present.
pub fn hash_system_prompt_from_messages(messages: &[Value]) -> Option<String> {
    let mut hasher = Blake2bVar::new(16).ok()?;
    let mut found = false;
    let mut remaining = SYSTEM_PROMPT_HASH_MAX_BYTES;
    hasher.update(b"omni-flow/sys-prompt/v1\0");
    for message in messages {
        let Some(object) = message.as_object() else {
            continue;
        };
        if object.get("role").and_then(Value::as_str) != Some("system") {
            continue;
        }
        let Some(content) = object.get("content") else {
            continue;
        };
        if content.is_null() {
            continue;
        }
        if let Some(text) = content.as_str() {
            if text.is_empty() {
                continue;
            }
            found = true;
            hasher.update(b"s:");
            feed_bounded(&mut hasher, text.as_bytes(), &mut remaining);
        } else if let Some(parts) = content.as_array() {
            if parts.is_empty() {
                continue;
            }
            hasher.update(b"a:");
            hasher.update(&(parts.len() as u64).to_le_bytes());
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        found = true;
                        hasher.update(b"t:");
                        feed_bounded(&mut hasher, text.as_bytes(), &mut remaining);
                    }
                } else if let Some(text) = part.as_str() {
                    if !text.is_empty() {
                        found = true;
                        hasher.update(b"t:");
                        feed_bounded(&mut hasher, text.as_bytes(), &mut remaining);
                    }
                }
            }
        } else {
            let encoded = serde_json::to_vec(content).ok()?;
            found = true;
            hasher.update(b"v:");
            feed_bounded(&mut hasher, &encoded, &mut remaining);
        }
    }
    if !found {
        return None;
    }
    let mut out = [0u8; 16];
    hasher.finalize_variable(&mut out).ok()?;
    let mut hex = String::with_capacity(32);
    for byte in out {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Some(hex)
}

/// Inspect graph-call source inputs once at graph origin to extract an explicit
/// system prompt hash (supports direct `messages` or `input_request.messages`,
/// including JSON-encoded `input_request`).
pub fn extract_system_prompt_hash_from_source_inputs(inputs: &[Map<String, Value>]) -> Option<String> {
    for frame in inputs {
        if let Some(messages) = frame.get("messages").and_then(Value::as_array) {
            if let Some(hash) = hash_system_prompt_from_messages(messages) {
                return Some(hash);
            }
        }
        let Some(raw_req) = frame.get("input_request") else {
            continue;
        };
        if let Some(obj) = raw_req.as_object() {
            if let Some(messages) = obj.get("messages").and_then(Value::as_array) {
                if let Some(hash) = hash_system_prompt_from_messages(messages) {
                    return Some(hash);
                }
            }
        } else if let Some(raw_str) = raw_req.as_str() {
            if !raw_str.contains("\"system\"") {
                continue;
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(raw_str) {
                if let Some(messages) = parsed.get("messages").and_then(Value::as_array) {
                    if let Some(hash) = hash_system_prompt_from_messages(messages) {
                        return Some(hash);
                    }
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SkipReason {
    Disabled,
    SingleCandidate,
    LocalMode,
    NoSystemPromptHash,
}

pub fn should_skip(
    config: &PrefixAffinityConfig,
    redis_url: &str,
    candidate_count: usize,
) -> Result<(), SkipReason> {
    if config.mode == PrefixAffinityMode::Off {
        return Err(SkipReason::Disabled);
    }
    if candidate_count <= 1 {
        return Err(SkipReason::SingleCandidate);
    }
    if config.mode == PrefixAffinityMode::Auto {
        match MetadataMode::Auto.resolve(Some(redis_url)) {
            Ok(MetadataMode::Redis) => {}
            Ok(MetadataMode::Local) | Ok(MetadataMode::Auto) | Err(_) => {
                return Err(SkipReason::LocalMode);
            }
        }
    }
    Ok(())
}

/// Extract `sys_prompt_hash` from request routing metadata (`inputs.sys_prompt_hash`
/// or top-level `sys_prompt_hash`). Returns `None` when no explicit system prompt exists.
pub fn extract_system_prompt_hash(request_meta: Option<&Value>) -> Option<String> {
    let meta = request_meta?;
    for container in [meta.get("inputs").and_then(Value::as_object), meta.as_object()]
        .into_iter()
        .flatten()
    {
        if let Some(hash) = container
            .get(SYSTEM_PROMPT_HASH_KEY)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty() && s.len() <= 128)
        {
            return Some(hash.to_owned());
        }
    }
    None
}

/// Read the system prompt hash from framework-owned `DataEvent.framework_meta`.
pub fn extract_hash_from_framework_meta(framework_meta: &Map<String, Value>) -> Option<String> {
    framework_meta
        .get(SYSTEM_PROMPT_HASH_KEY)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map(str::to_owned)
}

pub fn redis_key(role: &str, sys_hash: &str) -> String {
    redis_key_in(&super::version::KeySpace::default(), role, sys_hash)
}

pub fn redis_key_in(key_space: &super::version::KeySpace, role: &str, sys_hash: &str) -> String {
    key_space.sys_prefix(role, sys_hash)
}

pub fn replica_member(instance_id: &str, boot_id: &str, dp_idx: i64) -> String {
    format!("{instance_id}|{boot_id}|{dp_idx}")
}

pub fn candidate_member(candidate: &RoleRouteCandidate) -> String {
    replica_member(&candidate.instance_id, &candidate.boot_id, candidate.dp_idx)
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
        * 1000.0
}

struct CachedPrefix {
    refreshed_at: Instant,
    members: HashMap<String, f64>,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<(String, String), CachedPrefix>,
    last_written: HashMap<(String, String, String), Instant>,
}

/// Bounded process-local read cache + write-throttled async Redis recorder.
/// Trades strict per-request freshness for near-zero routing latency.
#[derive(Default)]
pub(super) struct PrefixAffinityCache {
    state: Mutex<CacheState>,
}

impl PrefixAffinityCache {
    fn project_scores(
        members: &HashMap<String, f64>,
        candidates: &[RoleRouteCandidate],
    ) -> Option<Vec<f64>> {
        if members.is_empty() {
            return None;
        }
        let scores: Vec<f64> = candidates
            .iter()
            .map(|candidate| members.get(&candidate_member(candidate)).copied().unwrap_or(0.0))
            .collect();
        if scores.iter().all(|&s| s <= 0.0) {
            None
        } else {
            Some(scores)
        }
    }

    /// Query cached prefix affinity; hits Redis only on local cache miss or TTL expiry.
    #[cfg(test)]
    pub(super) async fn query_scores(
        &self,
        pool: &Arc<RedisPool>,
        config: &PrefixAffinityConfig,
        role: &str,
        sys_hash: &str,
        candidates: &[RoleRouteCandidate],
    ) -> Option<Vec<f64>> {
        self.query_scores_in(
            pool,
            &super::version::KeySpace::default(),
            config,
            role,
            sys_hash,
            candidates,
        )
        .await
    }

    pub(super) async fn query_scores_in(
        &self,
        pool: &Arc<RedisPool>,
        key_space: &super::version::KeySpace,
        config: &PrefixAffinityConfig,
        role: &str,
        sys_hash: &str,
        candidates: &[RoleRouteCandidate],
    ) -> Option<Vec<f64>> {
        let cache_ttl = Duration::from_millis(config.local_cache_ttl_ms);
        if cache_ttl > Duration::ZERO {
            if let Ok(guard) = self.state.lock() {
                if let Some(entry) = guard.entries.get(&(role.to_owned(), sys_hash.to_owned())) {
                    if entry.refreshed_at.elapsed() <= cache_ttl {
                        return Self::project_scores(&entry.members, candidates);
                    }
                }
            }
        }
        let key = redis_key_in(key_space, role, sys_hash);
        let min_score = now_ms() - (config.ttl_seconds as f64) * 1000.0;
        let mut cmd = redis::cmd("ZRANGEBYSCORE");
        cmd.arg(&key)
            .arg(min_score)
            .arg("+inf")
            .arg("WITHSCORES");
        let timeout = Duration::from_millis(config.probe_timeout_ms);
        let raw: Vec<(String, f64)> =
            omni_native_runtime::io::timeout_future(timeout, pool.query_command(cmd))
                .ok()?
                .await
                .ok()?
            .ok()?;
        let members: HashMap<String, f64> = raw.into_iter().collect();
        let scores = Self::project_scores(&members, candidates);
        if cache_ttl > Duration::ZERO {
            if let Ok(mut guard) = self.state.lock() {
                if guard.entries.len() >= config.local_cache_capacity {
                    guard.entries.clear();
                }
                guard.entries.insert(
                    (role.to_owned(), sys_hash.to_owned()),
                    CachedPrefix {
                        refreshed_at: Instant::now(),
                        members,
                    },
                );
            }
        }
        scores
    }

    /// Immediately update local cache and fire-and-forget a throttled Redis ZADD
    /// so routing never waits on Redis write RTT.
    #[cfg(test)]
    pub(super) fn record_async(
        &self,
        pool: &Arc<RedisPool>,
        config: &PrefixAffinityConfig,
        role: &str,
        sys_hash: &str,
        target: &RoleRouteCandidate,
    ) {
        self.record_async_in(
            pool,
            &super::version::KeySpace::default(),
            config,
            role,
            sys_hash,
            target,
        );
    }

    pub(super) fn record_async_in(
        &self,
        pool: &Arc<RedisPool>,
        key_space: &super::version::KeySpace,
        config: &PrefixAffinityConfig,
        role: &str,
        sys_hash: &str,
        target: &RoleRouteCandidate,
    ) {
        let member = candidate_member(target);
        let now = now_ms();
        let should_write_redis = if let Ok(mut guard) = self.state.lock() {
            let entry_key = (role.to_owned(), sys_hash.to_owned());
            if guard.entries.len() >= config.local_cache_capacity && !guard.entries.contains_key(&entry_key) {
                guard.entries.clear();
            }
            let cached = guard.entries.entry(entry_key).or_insert_with(|| CachedPrefix {
                refreshed_at: Instant::now(),
                members: HashMap::new(),
            });
            cached.members.insert(member.clone(), now);

            let write_key = (role.to_owned(), sys_hash.to_owned(), member.clone());
            let throttle = Duration::from_millis(config.write_throttle_ms);
            let allow = guard
                .last_written
                .get(&write_key)
                .is_none_or(|prev| prev.elapsed() >= throttle);
            if allow {
                if guard.last_written.len() >= config.local_cache_capacity * 4 {
                    guard.last_written.clear();
                }
                guard.last_written.insert(write_key, Instant::now());
            }
            allow
        } else {
            false
        };
        if !should_write_redis {
            return;
        }
        let pool = pool.clone();
        let key = redis_key_in(key_space, role, sys_hash);
        let ttl_seconds = config.ttl_seconds;
        let max_members = config.max_replicas_per_prefix as isize;
        let timeout = Duration::from_millis(config.probe_timeout_ms);
        let cutoff = now - (ttl_seconds as f64) * 1000.0;
        let _ = omni_native_runtime::io::submit(async move {
            let mut pipe = redis::pipe();
            pipe.cmd("ZADD").arg(&key).arg(now).arg(&member).ignore()
                .cmd("ZREMRANGEBYSCORE").arg(&key).arg("-inf").arg(cutoff).ignore()
                .cmd("ZREMRANGEBYRANK").arg(&key).arg(0).arg(-(max_members + 1)).ignore()
                .cmd("EXPIRE").arg(&key).arg(ttl_seconds as i64).ignore();
            if let Ok(timed) = omni_native_runtime::io::timeout_future(timeout, pool.query_pipeline::<()>(pipe)) {
                let _ = timed.await;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn local_mode_and_single_candidate_skip_affinity() {
        let cfg = PrefixAffinityConfig::default();
        assert_eq!(
            should_skip(&cfg, "redis://127.0.0.1:6379/0", 4),
            Err(SkipReason::LocalMode)
        );
        assert_eq!(
            should_skip(&cfg, "redis://10.0.0.5:6379/0", 1),
            Err(SkipReason::SingleCandidate)
        );
        assert!(should_skip(&cfg, "redis://10.0.0.5:6379/0", 2).is_ok());

        let off = PrefixAffinityConfig {
            mode: PrefixAffinityMode::Off,
            ..Default::default()
        };
        assert_eq!(
            should_skip(&off, "redis://10.0.0.5:6379/0", 4),
            Err(SkipReason::Disabled)
        );

        let forced = PrefixAffinityConfig {
            mode: PrefixAffinityMode::On,
            ..Default::default()
        };
        assert!(should_skip(&forced, "redis://127.0.0.1:6379/0", 2).is_ok());
    }

    #[test]
    fn extracts_system_prompt_hash_from_messages_and_framework_meta() {
        let req = json!({
            "input_request": {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "hi"}
                ]
            }
        });
        let hash = extract_system_prompt_hash_from_source_inputs(&[req.as_object().unwrap().clone()]);
        assert!(hash.as_ref().is_some_and(|h| h.len() == 32));

        let no_sys = json!({
            "input_request": {
                "messages": [{"role": "user", "content": "hi"}]
            }
        });
        assert_eq!(
            extract_system_prompt_hash_from_source_inputs(&[no_sys.as_object().unwrap().clone()]),
            None
        );

        let mut fw = Map::new();
        fw.insert(SYSTEM_PROMPT_HASH_KEY.into(), json!(hash.as_ref().unwrap()));
        assert_eq!(extract_hash_from_framework_meta(&fw), hash);

        let meta = json!({"inputs": {SYSTEM_PROMPT_HASH_KEY: "abc123"}});
        assert_eq!(extract_system_prompt_hash(Some(&meta)).as_deref(), Some("abc123"));
    }

    #[test]
    fn query_scores_and_record_async_do_not_require_caller_tokio_reactor() {
        let pool = RedisPool::new("redis://127.0.0.1:1/0", 1).expect("lazy pool creation");
        let cache = PrefixAffinityCache::default();
        let cfg = PrefixAffinityConfig {
            mode: PrefixAffinityMode::On,
            probe_timeout_ms: 25,
            local_cache_ttl_ms: 0,
            ..Default::default()
        };
        let candidate = RoleRouteCandidate {
            role: "llm_prefill".into(),
            instance_id: "inst-1".into(),
            boot_id: "boot-1".into(),
            ip: "127.0.0.1".into(),
            port: 10001,
            dp_idx: 0,
            ipc_path: None,
        };
        let result = std::thread::spawn(move || {
            assert!(tokio::runtime::Handle::try_current().is_err());
            let scores = omni_native_runtime::task::block_on(cache.query_scores(
                &pool,
                &cfg,
                "llm_prefill",
                "deadbeef",
                std::slice::from_ref(&candidate),
            ));
            cache.record_async(&pool, &cfg, "llm_prefill", "deadbeef", &candidate);
            scores
        })
        .join()
        .expect("query_scores/record_async must not panic without caller Tokio reactor");
        assert!(result.is_none());
    }
}
