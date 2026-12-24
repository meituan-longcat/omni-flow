//! Monotonic service versioning, version-scoped control-plane key spaces, and
//! cluster-wide readiness/lifecycle coordination for zero-downtime rolling updates.
//!
//! Separates two orthogonal identities:
//! - `service_version` (`u64`, strictly monotonic): isolates control-plane
//!   discovery, routing, session stickiness, cancellation, scheduling config,
//!   resource-conversion journals, and Data Flow dynamic session state so a
//!   request entering a version's Entry stays strictly within that version's
//!   full role graph.
//! - `cache_fingerprint` (`String`, deterministic content/layout hash): scopes
//!   Data Flow static prefix KV directories, RDMA peer allowlists, and 3FS
//!   external KV so compatible framework-only upgrades reuse warm caches while
//!   weight or layout changes cleanly isolate and discard stale data.

use super::redis_pool::RedisPool;
use super::resource_operations::ResourceScope;
use super::{DiscoveryError, Result};
use omni_native_runtime::task::block_on;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

pub const ENV_SERVICE_VERSION: &str = "OMNI_FLOW_SERVICE_VERSION";
pub const ENV_CLUSTER_ID: &str = "OMNI_FLOW_CLUSTER_ID";
pub const DEFAULT_STALE_VERSION_RETIRE_SECS: u64 = 600;

pub fn cache_namespace_scan_patterns(cache_fingerprint: &str) -> Vec<String> {
    omni_flow_data_flow_v2::global_param::metadata::redis::namespace_scan_patterns(
        cache_fingerprint,
        None,
    )
}

pub fn cache_namespace_key_fragment(cache_fingerprint: &str) -> String {
    omni_flow_data_flow_v2::global_param::metadata::redis::namespace_key_fragment(cache_fingerprint)
}

pub fn cache_session_scope_scan_patterns(
    cache_fingerprint: &str,
    session_scope: &str,
) -> Vec<String> {
    omni_flow_data_flow_v2::global_param::metadata::redis::session_scope_scan_patterns(
        cache_fingerprint,
        None,
        session_scope,
    )
}

fn invalid(message: impl Into<String>) -> DiscoveryError {
    DiscoveryError::Invalid(message.into())
}

fn validate_nonempty_bounded(value: &str, name: &str, max_len: usize) -> Result<()> {
    if value.is_empty() || value.len() > max_len || value.contains('\0') {
        return Err(invalid(format!("{name} must be 1..={max_len} non-null bytes")));
    }
    Ok(())
}

/// Resolve the logical physical-cluster identifier shared across all coexisting
/// service versions (`OMNI_FLOW_CLUSTER_ID`, falling back to `OMNI_DEPLOYMENT_ID`).
pub fn cluster_id_from_env() -> Option<String> {
    for var in [ENV_CLUSTER_ID, "OMNI_DEPLOYMENT_ID"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

/// Authoritative control-plane Redis key space.
///
/// `service_version == None` produces the legacy unversioned `omni:*` keys so
/// standalone unit tests and existing unversioned callers remain compatible.
/// `service_version == Some(v)` namespaces every control-plane key under
/// `omni:v{v}:*`, preventing cross-version discovery, routing, stickiness,
/// cancellation, and scheduling collisions even when two versions share the
/// same model weights (`cache_fingerprint`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeySpace {
    pub service_version: Option<u64>,
}

impl KeySpace {
    pub fn for_version(service_version: Option<u64>) -> Result<Self> {
        if service_version == Some(0) {
            return Err(invalid("service_version must be >= 1 when specified"));
        }
        Ok(Self { service_version })
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var(ENV_SERVICE_VERSION) {
            Ok(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Ok(Self { service_version: None });
                }
                let parsed: u64 = trimmed.parse().map_err(|_| {
                    invalid(format!("invalid {ENV_SERVICE_VERSION}: {trimmed:?}"))
                })?;
                Self::for_version(Some(parsed))
            }
            Err(std::env::VarError::NotPresent) => Ok(Self { service_version: None }),
            Err(err) => Err(invalid(format!("{ENV_SERVICE_VERSION}: {err}"))),
        }
    }

    pub fn service_version(&self) -> Option<u64> {
        self.service_version
    }

    pub fn prefix(&self) -> String {
        match self.service_version {
            Some(ver) => format!("omni:v{ver}"),
            None => "omni".to_owned(),
        }
    }

    pub fn role_key(&self, role: &str, ip: &str, port: i64) -> String {
        format!("{}:role:{role}:{ip}:{port}", self.prefix())
    }

    pub fn role_index(&self, role: &str) -> String {
        format!("{}:role_index:{role}", self.prefix())
    }

    pub fn role_index_prefix(&self) -> String {
        format!("{}:role_index:", self.prefix())
    }

    pub fn role_index_pattern(&self) -> String {
        format!("{}:role_index:*", self.prefix())
    }

    pub fn role_all_index(&self, role: &str) -> String {
        format!("{}:role_all_index:{role}", self.prefix())
    }

    pub fn role_names(&self) -> String {
        format!("{}:role_names", self.prefix())
    }

    pub fn topology_rev(&self) -> String {
        format!("{}:discovery:topology_rev", self.prefix())
    }

    pub fn mm_map(&self, ip: &str, port: i64) -> String {
        format!("{}:mm_map:{ip}:{port}", self.prefix())
    }

    pub fn deployment(&self, generation: &str) -> String {
        format!("{}:deployment:{generation}", self.prefix())
    }

    pub fn cancel_gc(&self, session: &str, gc: &str) -> String {
        format!("{}:cancel_gc:{session}:{gc}", self.prefix())
    }

    pub fn cancel_session(&self, session: &str) -> String {
        format!("{}:cancel_session:{session}", self.prefix())
    }

    pub fn cancel_mark(&self, session: &str, gc: &str) -> String {
        format!("{}:cancel_mark:{session}:{gc}", self.prefix())
    }

    pub fn resident_cancel(&self, session: &str) -> String {
        format!("{}:resident_cancel:{session}", self.prefix())
    }

    pub fn session_lb_key(&self, role: &str, interface: &str, session: &str) -> String {
        format!("{}:lb:sess:{role}:{interface}:{session}", self.prefix())
    }

    pub fn session_lb_pattern(&self, role: &str, interface: &str) -> String {
        format!("{}:lb:sess:{role}:{interface}:*", self.prefix())
    }

    pub fn session_lb_count_prefix(&self, role: &str, interface: &str) -> String {
        format!("{}:lb:sess_cnt:{role}:{interface}:", self.prefix())
    }

    pub fn sys_prefix(&self, role: &str, sys_hash: &str) -> String {
        match self.service_version {
            Some(ver) => format!("omni:v{ver}:sys_prefix:{role}:{sys_hash}"),
            None => format!("omni_flow:sys_prefix:{role}:{sys_hash}"),
        }
    }

    pub fn scheduling_config(&self, deployment_id: Option<&str>) -> String {
        if let Some(ver) = self.service_version {
            return format!("omni:v{ver}:scheduling:config");
        }
        if let Some(ns) = deployment_id.map(str::trim).filter(|s| !s.is_empty() && *s != "default") {
            return format!("omni:scheduling:config:{ns}");
        }
        "omni:scheduling:config".to_owned()
    }

    pub fn resource_operations(&self, encoded_scope: &str) -> String {
        format!("{}:resource-operations:{encoded_scope}", self.prefix())
    }

    pub fn resource_operations_prefix(&self) -> String {
        format!("{}:resource-operations:", self.prefix())
    }

    pub fn resource_operations_pattern(&self) -> String {
        format!("{}:resource-operations:*", self.prefix())
    }

    pub fn mm_info(&self, mm_name: &str) -> String {
        format!("{}:launch:mm_info:{mm_name}", self.prefix())
    }

    pub fn role_ready(&self, role_key: &str) -> String {
        format!("{}:launch:role_ready:{role_key}", self.prefix())
    }

    pub fn scan_all_pattern(&self) -> Option<String> {
        self.service_version.map(|ver| format!("omni:v{ver}:*"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VersionState {
    Starting,
    Ready,
    Draining,
    Retired,
}

impl VersionState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Retired => "retired",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionRegistrationSpec {
    /// Optional explicit positive service version (e.g. declared in `resource.yaml`).
    /// When omitted, `VersionRegistry` allocates the next monotonic integer via Redis `INCR`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_version: Option<u64>,
    pub cache_fingerprint: String,
    #[serde(default)]
    pub model_paths: BTreeMap<String, String>,
    #[serde(default)]
    pub min_role_instances: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_scope: Option<ResourceScope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

impl VersionRegistrationSpec {
    pub fn validate(&self) -> Result<()> {
        if self.explicit_version == Some(0) {
            return Err(invalid("explicit_version must be >= 1 when specified"));
        }
        validate_nonempty_bounded(&self.cache_fingerprint, "cache_fingerprint", 256)?;
        if self.model_paths.len() > 256 {
            return Err(invalid("too many declared model_paths"));
        }
        for (name, path) in &self.model_paths {
            validate_nonempty_bounded(name, "model_paths key", 256)?;
            validate_nonempty_bounded(path, "model_paths value", 4096)?;
        }
        if self.min_role_instances.len() > 256 {
            return Err(invalid("too many min_role_instances entries"));
        }
        for role in self.min_role_instances.keys() {
            validate_nonempty_bounded(role, "min_role_instances role", 256)?;
        }
        if let Some(scope) = &self.resource_scope {
            scope.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionRecord {
    pub version: u64,
    pub cluster_id: String,
    pub state: VersionState,
    pub cache_fingerprint: String,
    #[serde(default)]
    pub model_paths: BTreeMap<String, String>,
    #[serde(default)]
    pub min_role_instances: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_scope: Option<ResourceScope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    pub created_ts: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready_ts: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draining_ts: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retired_ts: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purged_ts: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_since_ts: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleReadinessCount {
    pub healthy: usize,
    pub required: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionReadiness {
    pub version: u64,
    pub state: VersionState,
    pub promoted: bool,
    #[serde(default)]
    pub auto_drained: bool,
    pub meets_min_instances: bool,
    pub ready_for_traffic: bool,
    #[serde(default)]
    pub role_counts: BTreeMap<String, RoleReadinessCount>,
    #[serde(default)]
    pub missing_roles: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionPurgeReport {
    pub version: u64,
    pub cache_fingerprint: String,
    pub deleted_control_keys: usize,
    pub deleted_session_keys: usize,
    pub cache_fingerprint_orphaned: bool,
    pub deleted_cache_keys: usize,
    #[serde(default)]
    pub referencing_versions: Vec<u64>,
    pub pruned_retired_records: usize,
}

const REGISTER_VERSION_LUA: &str = r#"
local spec = cjson.decode(ARGV[1])
local ver
if spec.explicit_version ~= nil and spec.explicit_version ~= cjson.null then
    ver = tonumber(spec.explicit_version)
    if not ver or ver < 1 or math.floor(ver) ~= ver then
        return redis.error_reply('explicit_version must be a positive integer')
    end
    if redis.call('HEXISTS', KEYS[2], tostring(ver)) == 1 then
        return redis.error_reply('service_version already registered: ' .. tostring(ver))
    end
    local cur_seq = tonumber(redis.call('GET', KEYS[1]) or '0') or 0
    if ver > cur_seq then
        redis.call('SET', KEYS[1], tostring(ver))
    end
else
    ver = redis.call('INCR', KEYS[1])
end
local clock = redis.call('TIME')
local now = tonumber(clock[1])
local record = {
    version = ver,
    cluster_id = ARGV[2],
    state = 'starting',
    cache_fingerprint = spec.cache_fingerprint,
    created_ts = now,
}
if type(spec.model_paths) == 'table' and next(spec.model_paths) ~= nil then
    record.model_paths = spec.model_paths
end
if type(spec.min_role_instances) == 'table' and next(spec.min_role_instances) ~= nil then
    record.min_role_instances = spec.min_role_instances
end
if spec.resource_scope ~= nil and spec.resource_scope ~= cjson.null then
    record.resource_scope = spec.resource_scope
end
if spec.metadata ~= nil and spec.metadata ~= cjson.null then
    record.metadata = spec.metadata
end
local encoded = cjson.encode(record)
redis.call('HSET', KEYS[2], tostring(ver), encoded)
local prev_latest = tonumber(redis.call('GET', KEYS[3]) or '0') or 0
if ver > prev_latest then
    redis.call('SET', KEYS[3], tostring(ver))
end
return encoded
"#;

const SET_RESOURCE_SCOPE_LUA: &str = r#"
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return redis.error_reply('version not found') end
local record = cjson.decode(raw)
record.resource_scope = cjson.decode(ARGV[2])
local encoded = cjson.encode(record)
redis.call('HSET', KEYS[1], ARGV[1], encoded)
return encoded
"#;

const MARK_PURGED_AND_PRUNE_LUA: &str = r#"
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return 0 end
local record = cjson.decode(raw)
local clock = redis.call('TIME')
record.purged_ts = tonumber(clock[1])
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(record))
local keep = tonumber(ARGV[2]) or 16
if keep < 1 then keep = 1 end
local retired = {}
local all = redis.call('HGETALL', KEYS[1])
for i = 1, #all, 2 do
    local entry = cjson.decode(all[i + 1])
    if entry.state == 'retired' and entry.purged_ts ~= nil and entry.purged_ts ~= cjson.null then
        retired[#retired + 1] = tonumber(entry.version) or 0
    end
end
table.sort(retired)
local pruned = 0
local excess = #retired - keep
for i = 1, excess do
    redis.call('HDEL', KEYS[1], tostring(retired[i]))
    pruned = pruned + 1
end
return pruned
"#;

const REAP_STALE_VERSIONS_LUA: &str = r#"
local stale_after = tonumber(ARGV[1])
local timeout = tonumber(ARGV[2])
local allocated_list = cjson.decode(ARGV[3])
local allocated = {}
if type(allocated_list) == 'table' then
    for _, v in ipairs(allocated_list) do
        local n = tonumber(v)
        if n then allocated[n] = true end
    end
end

local all = redis.call('HGETALL', KEYS[1])
if #all == 0 then
    return '[]'
end

local records = {}
local latest_ready = 0
for i = 1, #all, 2 do
    local rec = cjson.decode(all[i + 1])
    local ver = tonumber(rec.version) or 0
    if ver > 0 then
        records[#records + 1] = rec
        if rec.state == 'ready' and ver > latest_ready then
            latest_ready = ver
        end
    end
end
if latest_ready <= 0 then
    return '[]'
end

local clock = redis.call('TIME')
local now_sec = tonumber(clock[1])
local now = now_sec + tonumber(clock[2]) / 1000000

local function has_live_role(ver, rec)
    local prefix = 'omni:v' .. tostring(ver)
    local seen = {}
    local roles = {}
    local names = redis.call('SMEMBERS', prefix .. ':role_names')
    for _, r in ipairs(names) do
        if not seen[r] then
            seen[r] = true
            roles[#roles + 1] = r
        end
    end
    if type(rec.min_role_instances) == 'table' then
        for r, _ in pairs(rec.min_role_instances) do
            if not seen[r] then
                seen[r] = true
                roles[#roles + 1] = r
            end
        end
    end
    for _, role in ipairs(roles) do
        local members = redis.call('SMEMBERS', prefix .. ':role_index:' .. role)
        for _, rkey in ipairs(members) do
            local row = redis.call('HMGET', rkey, 'status', 'heartbeat_ts')
            local stamp = tonumber(row[2])
            if row[1] == 'healthy' and stamp and stamp == stamp and math.abs(now - stamp) <= timeout then
                return true
            end
        end
    end
    return false
end

table.sort(records, function(a, b) return (tonumber(a.version) or 0) < (tonumber(b.version) or 0) end)
local newly_retired = {}
for _, rec in ipairs(records) do
    local ver = tonumber(rec.version) or 0
    if rec.state ~= 'retired' and ver > 0 and ver < latest_ready then
        local alive = allocated[ver] == true or has_live_role(ver, rec)
        if alive then
            if rec.empty_since_ts ~= nil and rec.empty_since_ts ~= cjson.null then
                rec.empty_since_ts = nil
                redis.call('HSET', KEYS[1], tostring(ver), cjson.encode(rec))
            end
        else
            local since = tonumber(rec.empty_since_ts)
            if not since then
                if stale_after <= 0 then
                    rec.empty_since_ts = now_sec
                    rec.state = 'retired'
                    rec.retired_ts = now_sec
                    redis.call('HSET', KEYS[1], tostring(ver), cjson.encode(rec))
                    newly_retired[#newly_retired + 1] = ver
                else
                    rec.empty_since_ts = now_sec
                    redis.call('HSET', KEYS[1], tostring(ver), cjson.encode(rec))
                end
            elseif (now_sec - since) >= stale_after then
                rec.state = 'retired'
                if not rec.retired_ts then
                    rec.retired_ts = now_sec
                end
                redis.call('HSET', KEYS[1], tostring(ver), cjson.encode(rec))
                newly_retired[#newly_retired + 1] = ver
            end
        end
    end
end
if #newly_retired == 0 then
    return '[]'
end
return cjson.encode(newly_retired)
"#;

const TRANSITION_VERSION_LUA: &str = r#"
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return redis.error_reply('version not found') end
local record = cjson.decode(raw)
local current = record.state
local target = ARGV[2]
local clock = redis.call('TIME')
local now = tonumber(clock[1])

local allowed = false
if current == target then
    allowed = true
elseif current == 'starting' and (target == 'ready' or target == 'draining' or target == 'retired') then
    allowed = true
elseif current == 'ready' and (target == 'draining' or target == 'retired') then
    allowed = true
elseif current == 'draining' and target == 'retired' then
    allowed = true
end
if not allowed then
    return redis.error_reply('invalid version transition: ' .. tostring(current) .. ' -> ' .. tostring(target))
end

if current ~= target then
    record.state = target
    if target == 'ready' and not record.ready_ts then
        record.ready_ts = now
    elseif target == 'draining' and not record.draining_ts then
        record.draining_ts = now
    elseif target == 'retired' and not record.retired_ts then
        record.retired_ts = now
    end
end
local encoded = cjson.encode(record)
redis.call('HSET', KEYS[1], ARGV[1], encoded)

local ver = tonumber(ARGV[1])
local latest_ready = tonumber(redis.call('GET', KEYS[2]) or '0') or 0
if target == 'ready' then
    if ver > latest_ready then
        redis.call('SET', KEYS[2], tostring(ver))
    end
elseif latest_ready == ver then
    local best = 0
    local all = redis.call('HGETALL', KEYS[1])
    for i = 1, #all, 2 do
        local candidate = cjson.decode(all[i + 1])
        local cver = tonumber(candidate.version) or 0
        if candidate.state == 'ready' and cver > best then
            best = cver
        end
    end
    if best > 0 then
        redis.call('SET', KEYS[2], tostring(best))
    else
        redis.call('DEL', KEYS[2])
    end
end
return encoded
"#;

const EVALUATE_READINESS_LUA: &str = r#"
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return redis.error_reply('version not found') end
local record = cjson.decode(raw)
local ver = tonumber(ARGV[1])
local timeout = tonumber(ARGV[2])
local prefix = ARGV[3]
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000

local gang_cache = {}
local function gang_ready(generation, expected_key, expected_boot)
    local cached = gang_cache[generation]
    if cached ~= nil then
        if not cached then return false end
        return cached[expected_key] == expected_boot
    end
    local dep_key = prefix .. ':deployment:' .. generation
    local decl_raw = redis.call('HGET', dep_key, 'declaration')
    if not decl_raw then
        gang_cache[generation] = false
        return false
    end
    local decl = cjson.decode(decl_raw)
    if type(decl.members) ~= 'table' or #decl.members == 0 then
        gang_cache[generation] = false
        return false
    end
    local proof = {}
    for _, member in ipairs(decl.members) do
        local mraw = redis.call('HGET', dep_key, 'member:' .. member.id)
        if not mraw then
            gang_cache[generation] = false
            return false
        end
        local ref = cjson.decode(mraw)
        local row = redis.call('HMGET', ref.key, 'boot_id', 'status', 'heartbeat_ts', 'ip', 'deployment')
        if row[1] ~= ref.boot or row[2] ~= 'healthy' or not row[3] or row[4] ~= member.ip or not row[5] then
            gang_cache[generation] = false
            return false
        end
        local reg = cjson.decode(row[5])
        if reg.generation ~= decl.generation or reg.member ~= member.id then
            gang_cache[generation] = false
            return false
        end
        local stamp = tonumber(row[3])
        if not stamp or stamp ~= stamp or math.abs(now - stamp) > timeout then
            gang_cache[generation] = false
            return false
        end
        proof[ref.key] = ref.boot
    end
    gang_cache[generation] = proof
    return proof[expected_key] == expected_boot
end

local min_roles = record.min_role_instances
local role_counts = {}
local missing_roles = {}
local meets_min = true
local has_any_required = true

if type(min_roles) == 'table' then
    local names = {}
    for role, _ in pairs(min_roles) do
        names[#names + 1] = role
    end
    table.sort(names)
    for _, role in ipairs(names) do
        local required = tonumber(min_roles[role]) or 0
        local members = redis.call('SMEMBERS', prefix .. ':role_index:' .. role)
        local healthy = 0
        for _, rkey in ipairs(members) do
            local row = redis.call('HMGET', rkey, 'status', 'heartbeat_ts', 'dp_size', 'deployment', 'boot_id')
            local status = row[1]
            local stamp = tonumber(row[2])
            local dp = tonumber(row[3]) or 0
            local dep_raw = row[4]
            local boot = row[5] or ''
            if status == 'healthy' and dp > 0 and stamp and stamp == stamp and math.abs(now - stamp) <= timeout then
                local ok = true
                if dep_raw and dep_raw ~= '' then
                    local dep = cjson.decode(dep_raw)
                    if dep and dep.generation then
                        ok = gang_ready(dep.generation, rkey, boot)
                    end
                end
                if ok then
                    healthy = healthy + 1
                end
            end
        end
        role_counts[role] = { healthy = healthy, required = required }
        if healthy < required then
            meets_min = false
            missing_roles[#missing_roles + 1] = role
        end
        if required > 0 and healthy < 1 then
            has_any_required = false
        end
    end
end

local latest_ready = tonumber(redis.call('GET', KEYS[2]) or '0') or 0
local promoted = false
local auto_drained = false
if record.state == 'starting' and meets_min then
    record.state = 'ready'
    record.ready_ts = math.floor(now)
    promoted = true
    redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(record))
    if ver > latest_ready then
        latest_ready = ver
        redis.call('SET', KEYS[2], tostring(ver))
    end
elseif record.state == 'ready' and latest_ready > ver and not meets_min then
    record.state = 'draining'
    if not record.draining_ts then
        record.draining_ts = math.floor(now)
    end
    auto_drained = true
    redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(record))
end

local ready_for_traffic = (record.state == 'ready') and has_any_required
local result = {
    version = ver,
    state = record.state,
    promoted = promoted,
    auto_drained = auto_drained,
    meets_min_instances = meets_min,
    ready_for_traffic = ready_for_traffic,
}
if next(role_counts) ~= nil then
    result.role_counts = role_counts
end
if #missing_roles > 0 then
    result.missing_roles = missing_roles
end
return cjson.encode(result)
"#;

/// Redis-backed monotonic version registry shared by all versions in a cluster.
#[derive(Clone)]
pub struct VersionRegistry {
    pool: Arc<RedisPool>,
    cluster_id: String,
}

impl VersionRegistry {
    pub fn new(redis_url: &str, cluster_id: impl Into<String>) -> Result<Self> {
        let cluster_id = cluster_id.into();
        validate_nonempty_bounded(&cluster_id, "cluster_id", 256)?;
        let pool = RedisPool::new(redis_url, 4)?;
        Ok(Self { pool, cluster_id })
    }

    pub(super) fn from_pool(pool: Arc<RedisPool>, cluster_id: impl Into<String>) -> Result<Self> {
        let cluster_id = cluster_id.into();
        validate_nonempty_bounded(&cluster_id, "cluster_id", 256)?;
        Ok(Self { pool, cluster_id })
    }

    pub fn cluster_id(&self) -> &str {
        &self.cluster_id
    }

    pub fn seq_key(&self) -> String {
        format!("omni:cluster:{}:versions:seq", self.cluster_id)
    }

    pub fn records_key(&self) -> String {
        format!("omni:cluster:{}:versions:records", self.cluster_id)
    }

    pub fn latest_registered_key(&self) -> String {
        format!("omni:cluster:{}:versions:latest_registered", self.cluster_id)
    }

    pub fn latest_ready_key(&self) -> String {
        format!("omni:cluster:{}:versions:latest_ready", self.cluster_id)
    }

    pub async fn register_version_async(&self, spec: &VersionRegistrationSpec) -> Result<VersionRecord> {
        spec.validate()?;
        static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(REGISTER_VERSION_LUA));
        let encoded_spec = serde_json::to_string(spec).map_err(|e| invalid(e.to_string()))?;
        let raw: String = self
            .pool
            .invoke_script(
                script,
                vec![
                    self.seq_key(),
                    self.records_key(),
                    self.latest_registered_key(),
                ],
                vec![encoded_spec, self.cluster_id.clone()],
            )
            .await?;
        serde_json::from_str(&raw).map_err(|e| invalid(format!("invalid VersionRecord JSON: {e}")))
    }

    pub fn register_version(&self, spec: &VersionRegistrationSpec) -> Result<VersionRecord> {
        block_on(self.register_version_async(spec))
    }

    pub async fn set_resource_scope_async(
        &self,
        version: u64,
        scope: &ResourceScope,
    ) -> Result<VersionRecord> {
        if version == 0 {
            return Err(invalid("version must be >= 1"));
        }
        scope.validate()?;
        static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(SET_RESOURCE_SCOPE_LUA));
        let encoded_scope = serde_json::to_string(scope).map_err(|e| invalid(e.to_string()))?;
        let raw: String = self
            .pool
            .invoke_script(
                script,
                vec![self.records_key()],
                vec![version.to_string(), encoded_scope],
            )
            .await?;
        serde_json::from_str(&raw).map_err(|e| invalid(format!("invalid VersionRecord JSON: {e}")))
    }

    pub fn set_resource_scope(&self, version: u64, scope: &ResourceScope) -> Result<VersionRecord> {
        block_on(self.set_resource_scope_async(version, scope))
    }

    pub async fn get_version_async(&self, version: u64) -> Result<Option<VersionRecord>> {
        if version == 0 {
            return Ok(None);
        }
        let mut cmd = redis::cmd("HGET");
        cmd.arg(self.records_key()).arg(version.to_string());
        let raw: Option<String> = self.pool.query_command(cmd).await?;
        raw.map(|text| {
            serde_json::from_str(&text)
                .map_err(|e| invalid(format!("invalid VersionRecord JSON: {e}")))
        })
        .transpose()
    }

    pub fn get_version(&self, version: u64) -> Result<Option<VersionRecord>> {
        block_on(self.get_version_async(version))
    }

    pub async fn list_versions_async(&self) -> Result<Vec<VersionRecord>> {
        let mut cmd = redis::cmd("HVALS");
        cmd.arg(self.records_key());
        let rows: Vec<String> = self.pool.query_command(cmd).await?;
        let mut versions = Vec::with_capacity(rows.len());
        for raw in rows {
            let record: VersionRecord = serde_json::from_str(&raw)
                .map_err(|e| invalid(format!("invalid VersionRecord JSON: {e}")))?;
            versions.push(record);
        }
        versions.sort_by_key(|record| record.version);
        Ok(versions)
    }

    pub fn list_versions(&self) -> Result<Vec<VersionRecord>> {
        block_on(self.list_versions_async())
    }

    pub async fn latest_registered_async(&self) -> Result<Option<VersionRecord>> {
        let mut cmd = redis::cmd("GET");
        cmd.arg(self.latest_registered_key());
        let raw: Option<String> = self.pool.query_command(cmd).await?;
        if let Some(ver) = raw.and_then(|s| s.parse::<u64>().ok()).filter(|v| *v > 0) {
            if let Some(record) = self.get_version_async(ver).await? {
                return Ok(Some(record));
            }
        }
        Ok(self.list_versions_async().await?.into_iter().last())
    }

    pub fn latest_registered(&self) -> Result<Option<VersionRecord>> {
        block_on(self.latest_registered_async())
    }

    pub async fn latest_ready_async(&self) -> Result<Option<VersionRecord>> {
        let mut cmd = redis::cmd("GET");
        cmd.arg(self.latest_ready_key());
        let raw: Option<String> = self.pool.query_command(cmd).await?;
        if let Some(ver) = raw.and_then(|s| s.parse::<u64>().ok()).filter(|v| *v > 0) {
            if let Some(record) = self.get_version_async(ver).await? {
                if record.state == VersionState::Ready {
                    return Ok(Some(record));
                }
            }
        }
        Ok(self
            .list_versions_async()
            .await?
            .into_iter()
            .filter(|record| record.state == VersionState::Ready)
            .last())
    }

    pub fn latest_ready(&self) -> Result<Option<VersionRecord>> {
        block_on(self.latest_ready_async())
    }

    pub async fn transition_version_async(
        &self,
        version: u64,
        target: VersionState,
    ) -> Result<VersionRecord> {
        if version == 0 {
            return Err(invalid("version must be >= 1"));
        }
        static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(TRANSITION_VERSION_LUA));
        let raw: String = self
            .pool
            .invoke_script(
                script,
                vec![self.records_key(), self.latest_ready_key()],
                vec![version.to_string(), target.as_str().to_owned()],
            )
            .await?;
        serde_json::from_str(&raw).map_err(|e| invalid(format!("invalid VersionRecord JSON: {e}")))
    }

    pub fn transition_version(&self, version: u64, target: VersionState) -> Result<VersionRecord> {
        block_on(self.transition_version_async(version, target))
    }

    pub async fn evaluate_readiness_async(
        &self,
        version: u64,
        healthy_timeout_s: f64,
    ) -> Result<VersionReadiness> {
        if version == 0 || !healthy_timeout_s.is_finite() || healthy_timeout_s <= 0.0 {
            return Err(invalid("invalid version or healthy_timeout_s"));
        }
        static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(EVALUATE_READINESS_LUA));
        let prefix = KeySpace::for_version(Some(version))?.prefix();
        let raw: String = self
            .pool
            .invoke_script(
                script,
                vec![self.records_key(), self.latest_ready_key()],
                vec![version.to_string(), healthy_timeout_s.to_string(), prefix],
            )
            .await?;
        serde_json::from_str(&raw)
            .map_err(|e| invalid(format!("invalid VersionReadiness JSON: {e}")))
    }

    pub fn evaluate_readiness(
        &self,
        version: u64,
        healthy_timeout_s: f64,
    ) -> Result<VersionReadiness> {
        block_on(self.evaluate_readiness_async(version, healthy_timeout_s))
    }

    pub async fn active_cache_fingerprints_async(&self) -> Result<BTreeMap<String, Vec<u64>>> {
        let mut refs: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for record in self.list_versions_async().await? {
            if record.state != VersionState::Retired {
                refs.entry(record.cache_fingerprint)
                    .or_default()
                    .push(record.version);
            }
        }
        Ok(refs)
    }

    pub fn active_cache_fingerprints(&self) -> Result<BTreeMap<String, Vec<u64>>> {
        block_on(self.active_cache_fingerprints_async())
    }

    async fn unlink_chunk(&self, keys: &[String]) -> Result<usize> {
        if keys.is_empty() {
            return Ok(0);
        }
        let mut deleted = 0usize;
        for chunk in keys.chunks(200) {
            let mut cmd = redis::cmd("UNLINK");
            for key in chunk {
                cmd.arg(key);
            }
            let count: usize = self.pool.query_command(cmd).await?;
            deleted = deleted.saturating_add(count);
        }
        Ok(deleted)
    }

    /// Stream Redis `SCAN MATCH <scan_pattern> COUNT 500` and immediately `UNLINK`
    /// keys matching exact Rust prefix sets in bounded 200-key batches (O(1) memory).
    /// Returns `(matched_primary_deleted, matched_secondary_deleted)` without double-counting.
    async fn stream_unlink_prefixes(
        &self,
        scan_pattern: &str,
        primary_prefixes: &[String],
        secondary_prefixes: &[String],
    ) -> Result<(usize, usize)> {
        const PURGE_SCAN_COUNT: usize = 500;
        const PURGE_SCAN_MAX_ITERATIONS: usize = 200_000;
        let mut cursor = 0u64;
        let mut primary_deleted = 0usize;
        let mut secondary_deleted = 0usize;
        for _ in 0..PURGE_SCAN_MAX_ITERATIONS {
            let mut command = redis::cmd("SCAN");
            command
                .arg(cursor)
                .arg("MATCH")
                .arg(scan_pattern)
                .arg("COUNT")
                .arg(PURGE_SCAN_COUNT);
            let (next, batch): (u64, Vec<String>) = self.pool.query_command(command).await?;
            if !batch.is_empty() {
                let mut primary_keys = Vec::new();
                let mut secondary_keys = Vec::new();
                for key in batch {
                    if primary_prefixes.iter().any(|p| key.starts_with(p.as_str())) {
                        primary_keys.push(key);
                    } else if secondary_prefixes.iter().any(|p| key.starts_with(p.as_str())) {
                        secondary_keys.push(key);
                    }
                }
                if !primary_keys.is_empty() {
                    primary_deleted = primary_deleted
                        .saturating_add(self.unlink_chunk(&primary_keys).await?);
                }
                if !secondary_keys.is_empty() {
                    secondary_deleted = secondary_deleted
                        .saturating_add(self.unlink_chunk(&secondary_keys).await?);
                }
            }
            if next == 0 {
                return Ok((primary_deleted, secondary_deleted));
            }
            cursor = next;
        }
        Err(invalid(format!(
            "purge SCAN exceeded {PURGE_SCAN_MAX_ITERATIONS} iterations for {scan_pattern:?}"
        )))
    }

    /// Reclaim control-plane Redis keys (`omni:v{version}:*`) for a `Retired`
    /// version, and optionally reclaim Data Flow static metadata keys under its
    /// `cache_fingerprint` when no non-retired version still references it.
    pub async fn purge_retired_version_async(
        &self,
        version: u64,
        purge_orphaned_cache: bool,
    ) -> Result<VersionPurgeReport> {
        let Some(record) = self.get_version_async(version).await? else {
            return Err(invalid(format!("version {version} not found")));
        };
        if record.state != VersionState::Retired {
            return Err(invalid(format!(
                "version {version} must be retired before purge (current state: {})",
                record.state.as_str()
            )));
        }
        let ks = KeySpace::for_version(Some(version))?;
        let deleted_control_keys = if let Some(pattern) = ks.scan_all_pattern() {
            let prefix = format!("{}:", ks.prefix());
            self.stream_unlink_prefixes(&pattern, &[prefix], &[])
                .await?
                .0
        } else {
            0
        };
        let active_refs = self.active_cache_fingerprints_async().await?;
        let referencing_versions = active_refs
            .get(&record.cache_fingerprint)
            .cloned()
            .unwrap_or_default();
        let cache_fingerprint_orphaned = referencing_versions.is_empty();

        // Reclaim this version's dynamic Data Flow session/registry keys and
        // (when orphaned) static namespace keys in ONE single streaming SCAN pass
        // with exact Rust prefix verification instead of 40+ full-DB scans.
        let session_scope = version.to_string();
        let session_prefixes: Vec<String> =
            omni_flow_data_flow_v2::global_param::metadata::redis::session_scope_scan_patterns(
                &record.cache_fingerprint,
                None,
                &session_scope,
            )
            .into_iter()
            .map(|p| p.trim_end_matches('*').to_owned())
            .collect();
        let cache_prefixes: Vec<String> = if cache_fingerprint_orphaned && purge_orphaned_cache {
            omni_flow_data_flow_v2::global_param::metadata::redis::namespace_scan_patterns(
                &record.cache_fingerprint,
                None,
            )
            .into_iter()
            .map(|p| p.trim_end_matches('*').to_owned())
            .collect()
        } else {
            Vec::new()
        };
        let frag = omni_flow_data_flow_v2::global_param::metadata::redis::namespace_key_fragment(
            &record.cache_fingerprint,
        );
        let df_scan_pattern = if !cache_prefixes.is_empty() {
            format!("*{frag}*")
        } else {
            format!("*{frag}*:v:{session_scope}:*")
        };
        let (deleted_session_keys, deleted_cache_keys) = if !session_prefixes.is_empty()
            || !cache_prefixes.is_empty()
        {
            self.stream_unlink_prefixes(&df_scan_pattern, &session_prefixes, &cache_prefixes)
                .await?
        } else {
            (0, 0)
        };
        static MARK_PRUNE_SCRIPT: OnceLock<redis::Script> = OnceLock::new();
        let mark_script =
            MARK_PRUNE_SCRIPT.get_or_init(|| redis::Script::new(MARK_PURGED_AND_PRUNE_LUA));
        let pruned_retired_records: usize = self
            .pool
            .invoke_script(
                mark_script,
                vec![self.records_key()],
                vec![version.to_string(), "16".to_owned()],
            )
            .await?;
        Ok(VersionPurgeReport {
            version,
            cache_fingerprint: record.cache_fingerprint,
            deleted_control_keys,
            deleted_session_keys,
            cache_fingerprint_orphaned,
            deleted_cache_keys,
            referencing_versions,
            pruned_retired_records,
        })
    }

    pub fn purge_retired_version(
        &self,
        version: u64,
        purge_orphaned_cache: bool,
    ) -> Result<VersionPurgeReport> {
        block_on(self.purge_retired_version_async(version, purge_orphaned_cache))
    }

    /// Detect superseded versions (`version < latest_ready`) that have had zero
    /// healthy role heartbeats and zero active `GangAllocation`s for at least
    /// `stale_after_secs` (tracked atomically via Redis `TIME` in `empty_since_ts`),
    /// transition them to `Retired`, and immediately purge their Redis metadata.
    pub async fn reap_stale_versions_async(
        &self,
        stale_after_secs: u64,
        healthy_timeout_s: f64,
        allocated_versions: &[u64],
        purge_orphaned_cache: bool,
    ) -> Result<Vec<VersionPurgeReport>> {
        if !healthy_timeout_s.is_finite() || healthy_timeout_s <= 0.0 {
            return Err(invalid("healthy_timeout_s must be finite and > 0"));
        }
        static REAP_SCRIPT: OnceLock<redis::Script> = OnceLock::new();
        let script = REAP_SCRIPT.get_or_init(|| redis::Script::new(REAP_STALE_VERSIONS_LUA));
        let encoded_allocs =
            serde_json::to_string(allocated_versions).map_err(|e| invalid(e.to_string()))?;
        let raw: String = self
            .pool
            .invoke_script(
                script,
                vec![self.records_key()],
                vec![
                    stale_after_secs.to_string(),
                    healthy_timeout_s.to_string(),
                    encoded_allocs,
                ],
            )
            .await?;
        let retired_versions: Vec<u64> = serde_json::from_str(&raw)
            .map_err(|e| invalid(format!("invalid reap_stale_versions JSON: {e}")))?;
        let mut reports = Vec::with_capacity(retired_versions.len());
        for ver in retired_versions {
            reports.push(
                self.purge_retired_version_async(ver, purge_orphaned_cache)
                    .await?,
            );
        }
        Ok(reports)
    }

    pub fn reap_stale_versions(
        &self,
        stale_after_secs: u64,
        healthy_timeout_s: f64,
        allocated_versions: &[u64],
        purge_orphaned_cache: bool,
    ) -> Result<Vec<VersionPurgeReport>> {
        block_on(self.reap_stale_versions_async(
            stale_after_secs,
            healthy_timeout_s,
            allocated_versions,
            purge_orphaned_cache,
        ))
    }
}
