use super::{DiscoveryError, Result};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

fn one() -> i64 {
    1
}
fn healthy() -> String {
    "healthy".into()
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryManagerAddress {
    pub ip: String,
    pub port: Option<i64>,
    pub ipc_path: Option<String>,
    /// Additional member MM endpoints (`"ip:port"`) for multi-node single-DP
    /// instances (e.g. 2-node TP/PP/DCP) so cache-aware prefix affinity credits
    /// replicas residing on non-Node-0 members to this logical DP instance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_endpoints: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoleMeta {
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub deployment:Option<super::deployment::MemberRef>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub service_version:Option<u64>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub load_policy:Option<String>,
    pub name: String,
    pub ip: String,
    pub port: i64,
    pub instance_id: String,
    pub dp_size: i64,
    #[serde(default = "one")]
    pub node_world_size: i64,
    #[serde(default)]
    pub node_rank: i64,
    #[serde(default = "healthy")]
    pub status: String,
    #[serde(default)]
    pub ipc_path: Option<String>,
    #[serde(default)]
    pub heartbeat_ts: Option<f64>,
    #[serde(default)]
    pub boot_id: String,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub load: Option<super::load::LoadReport>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub memory_manager:Option<MemoryManagerAddress>,
}
impl RoleMeta {
    /// Return the primary MM endpoint (if declared) followed by any distinct
    /// multi-node peer MM endpoints belonging to this logical DP instance.
    pub fn mm_endpoints(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(mm) = &self.memory_manager {
            if let Some(port) = mm.port {
                out.push(format!("{}:{port}", mm.ip));
            }
            for peer in &mm.peer_endpoints {
                if !peer.is_empty() && !out.contains(peer) {
                    out.push(peer.clone());
                }
            }
        }
        out
    }
    pub fn is_healthy(&self, now: f64, timeout_seconds: f64) -> bool {
        self.status != "dead"
            && self
                .heartbeat_ts
                .is_some_and(|heartbeat| !(now - heartbeat > timeout_seconds))
    }
    pub fn from_hash(data: &IndexMap<String, String>, role_name: &str) -> Result<Self> {
        let number = |key: &str, default: i64| -> Result<i64> {
            data.get(key)
                .map(|value| {
                    value.parse().map_err(|_| {
                        DiscoveryError::Invalid(format!("invalid role metadata {key}: {value:?}"))
                    })
                })
                .unwrap_or(Ok(default))
        };
        let ip = data.get("ip").cloned().unwrap_or_default();
        let port = number("port", 0)?;
        let heartbeat_ts = data
            .get("heartbeat_ts")
            .filter(|value| !value.is_empty())
            .map(|value| {
                value.parse::<f64>().map_err(|_| {
                    DiscoveryError::Invalid(format!("invalid heartbeat timestamp {value:?}"))
                })
            })
            .transpose()?;
        let value=Self {
            name: data
                .get("name")
                .cloned()
                .unwrap_or_else(|| role_name.into()),
            instance_id: data
                .get("instance_id")
                .filter(|value| !value.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("{ip}:{port}")),
            deployment:data.get("deployment").filter(|s|!s.is_empty()).map(|s|serde_json::from_str(s).map_err(|e|DiscoveryError::Invalid(format!("deployment reference: {e}")))).transpose()?,
            service_version: data
                .get("service_version")
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse::<u64>()
                        .map_err(|_| DiscoveryError::Invalid(format!("invalid service_version {s:?}")))
                })
                .transpose()?,
            ip,
            port,
            dp_size: number("dp_size", 1)?,
            node_world_size: number("node_world_size", 1)?,
            node_rank: number("node_rank", 0)?,
            status: data.get("status").cloned().unwrap_or_else(healthy),
            ipc_path: data
                .get("ipc_path")
                .filter(|value| !value.is_empty())
                .cloned(),
            heartbeat_ts,
            boot_id: data.get("boot_id").cloned().unwrap_or_default(),
            memory_manager:data.get("memory_manager").filter(|s|!s.is_empty()).map(|s|serde_json::from_str(s)
                .map_err(|e|DiscoveryError::Invalid(format!("memory manager registration: {e}")))).transpose()?,
            load_policy:data.get("load_policy").filter(|s|!s.is_empty()).cloned(),
            load: data.get("load").filter(|s|!s.is_empty()).map(|s|serde_json::from_str(s)
                .map_err(|e|DiscoveryError::Invalid(format!("load report: {e}")))).transpose()?,
        };
        if let Some(report)=&value.load {report.validate(value.dp_size)?;}
        Ok(value)
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleRouteCandidate {
    pub role: String,
    pub instance_id: String,
    pub boot_id: String,
    pub ip: String,
    pub port: i64,
    pub dp_idx: i64,
    pub ipc_path: Option<String>,
}
pub fn role_replicas_hash(replicas: &IndexMap<String, RoleMeta>) -> String {
    let mut names: Vec<_> = replicas.keys().collect();
    names.sort();
    names
        .into_iter()
        .map(|id| {
            let role = &replicas[id];
            format!(
                "{id}:dp{}:boot={}:ipc={}",
                role.dp_size,
                role.boot_id,
                role.ipc_path.as_deref().unwrap_or("None")
            )
        })
        .collect::<Vec<_>>()
        .join(";")
}
pub fn resolve_route_key(
    route_key: &str,
    request_meta: Option<&Value>,
    session_id: &str,
) -> String {
    let Some(mut current) = request_meta else {
        return session_id.into();
    };
    let mut parts = route_key.split('.').peekable();
    if parts.peek() == Some(&"req") {
        parts.next();
    }
    if parts.peek().is_none() {
        return session_id.into();
    }
    for part in parts {
        let Some(value) = current.as_object().and_then(|values| values.get(part)) else {
            return session_id.into();
        };
        current = value;
    }
    match current {
        Value::Null => session_id.into(),
        Value::String(value) => value.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        _ => current.to_string(),
    }
}

/// Strict, typed scalar identity for input-based affinity. JSON preserves
/// arbitrary precision integers; Python's randomized hash is never involved.
pub fn input_affinity_slot(name: &str) -> String {
    serde_json::json!(["input", name]).to_string()
}

pub fn input_affinity_key(name: &str, inputs: Option<&Value>) -> Result<String> {
    if name.trim().is_empty() {
        return Err(DiscoveryError::Invalid("input_key_name must be nonempty".into()));
    }
    let value = inputs.and_then(Value::as_object).and_then(|fields| fields.get(name))
        .ok_or_else(|| DiscoveryError::Invalid(format!("missing routing input {name:?}")))?;
    // Inspect only framework scalar envelopes. Never fetch a tensor or treat
    // an arbitrary business list/dictionary as a routing key.
    let value = value.as_object()
        .filter(|v| {
            v.len() == 2
                && v.get(crate::protocol::constants::PY_OBJECT_REF_KEY)
                    .is_some_and(Value::is_string)
        })
        .and_then(|v| v.get(crate::protocol::constants::CONTROL_SCALAR_KEY))
        .or_else(|| {
            let items = value.as_array().filter(|v| v.len() == 1)?;
            let envelope = items[0].as_object().filter(|v| v.len() == 2)?;
            if !matches!(envelope.get("__omni_transport_adapter_v1__")?.as_str()?,
                "omni.tensor-meta/v1" | "omni.allocation-info/v1") { return None; }
            let allocation = envelope.get("value")?.as_object()?;
            if allocation.get("is_tensor")?.as_bool()? ||
                !allocation.get("source")?.is_null() ||
                !allocation.get("shape")?.as_array()?.is_empty() { return None; }
            allocation.get("value")
        }).unwrap_or(value);
    let identity = match value {
        Value::String(value) => {
            if value.len() > 128 {
                use blake2::{digest::{Update, VariableOutput}, Blake2bVar};
                let mut hasher = Blake2bVar::new(16)
                    .map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
                hasher.update(b"omni-flow/input-affinity/v1\0");
                hasher.update(value.as_bytes());
                let mut out = [0u8; 16];
                hasher
                    .finalize_variable(&mut out)
                    .map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
                let mut hex = String::with_capacity(32);
                for byte in out {
                    use std::fmt::Write as _;
                    let _ = write!(&mut hex, "{byte:02x}");
                }
                format!("h:{hex}")
            } else {
                format!("s:{value}")
            }
        }
        Value::Number(number) => {
            let text = number.to_string();
            if text.contains(['.', 'e', 'E']) {
                return Err(DiscoveryError::Invalid(format!("routing input {name:?} must be int or string")));
            }
            format!("i:{text}")
        }
        _ => return Err(DiscoveryError::Invalid(format!("routing input {name:?} must be int or string"))),
    };
    // Namespace the field as well as the type; independent fields must not
    // collide in the shared Redis affinity owner.
    Ok(serde_json::json!(["input", name, identity]).to_string())
}

#[cfg(test)]
mod input_affinity_tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn scalar_identity_is_typed_and_preserves_large_integers() {
        let string = input_affinity_key("hash_id", Some(&json!({"hash_id":"123"}))).unwrap();
        let integer = input_affinity_key("hash_id", Some(&json!({"hash_id":123}))).unwrap();
        assert_ne!(string, integer);
        let large: Value = serde_json::from_str("{\"hash_id\":123456789012345678901234567890}").unwrap();
        assert!(input_affinity_key("hash_id",Some(&large)).unwrap().contains("123456789012345678901234567890"));
        assert!(input_affinity_key("hash_id",Some(&json!({"hash_id":""}))).is_ok());
    }
    #[test]
    fn native_scalar_envelopes_have_the_same_affinity_as_plain_values() {
        for tag in ["omni.tensor-meta/v1", "omni.allocation-info/v1"] {
            for key in [json!(42), json!("content-sha256")] {
                let mut allocation = json!({"shape":[],"source":null,"is_tensor":false,"value":key});
                let wrap = |a: Value| json!({"hash_id":[{"__omni_transport_adapter_v1__":tag,"value":a}]});
                assert_eq!(input_affinity_key("hash_id",Some(&wrap(allocation.clone()))).unwrap(),
                    input_affinity_key("hash_id",Some(&json!({"hash_id":key}))).unwrap());
                allocation["is_tensor"] = json!(true);
                assert!(input_affinity_key("hash_id",Some(&wrap(allocation.clone()))).is_err());
                allocation["is_tensor"] = json!(false);
                allocation["source"] = json!({"physical":"owner"});
                assert!(input_affinity_key("hash_id",Some(&wrap(allocation))).is_err());
            }
        }
    }

    #[test]
    fn missing_or_non_scalar_inputs_never_fall_back_to_session() {
        for value in [json!({"session_id":"s"}), json!({"hash_id":null}),
            json!({"hash_id":true}), json!({"hash_id":1.0}), json!({"hash_id":[]}),
            json!({"hash_id":{}})] {
            assert!(input_affinity_key("hash_id",Some(&value)).is_err());
        }
        assert!(input_affinity_key("hash_id",None).is_err());
        assert!(input_affinity_key("",Some(&json!({"":"x"}))).is_err());
    }

    #[test]
    fn long_string_affinity_keys_are_hashed_deterministically() {
        let short_val = "short-key";
        assert_eq!(
            input_affinity_key("k", Some(&json!({"k": short_val}))).unwrap(),
            r#"["input","k","s:short-key"]"#
        );
        let long_a = "A".repeat(4096);
        let long_b = format!("{}B", "A".repeat(4095));
        let key_a1 = input_affinity_key("k", Some(&json!({"k": long_a}))).unwrap();
        let key_a2 = input_affinity_key("k", Some(&json!({"k": long_a}))).unwrap();
        let key_b = input_affinity_key("k", Some(&json!({"k": long_b}))).unwrap();
        assert_eq!(key_a1, key_a2);
        assert_ne!(key_a1, key_b);
        assert!(key_a1.contains(r#""h:"#), "{key_a1}");
        assert!(key_a1.len() < 128, "hashed key should stay bounded: len={}", key_a1.len());
    }
}

/// Redis SCAN treats brackets, stars and question marks as patterns. Encode
/// arbitrary declared field names into a stable, glob-safe affinity namespace.
pub fn affinity_namespace(kind:&str,name:&str)->String {
    use sha2::Digest;
    format!("{}-{:x}",kind,sha2::Sha256::digest(name.as_bytes()))
}
