//! Receiving Role/interface DATA observation timeouts. Only Busy permits another attempt.
use crate::{Error, Result};
use serde_json::{Map, Value};
use std::{collections::HashMap, time::Duration};

#[derive(Clone, Debug, PartialEq)]
pub struct AttemptPolicy {
    pub timeout: Duration,
    pub timeout_s: f64,
}
impl Default for AttemptPolicy {
    fn default() -> Self {
        let timeout_s = crate::hyperparams::transport::DEFAULT_DELIVERY_ATTEMPT_TIMEOUT_S;
        Self {
            timeout: Duration::from_secs_f64(timeout_s),
            timeout_s,
        }
    }
}
#[derive(Clone, Default)]
pub struct DeliveryPolicies(HashMap<String, (AttemptPolicy, HashMap<String, AttemptPolicy>)>);
fn invalid(path: &str, message: &str) -> Error {
    Error::Runtime(format!("{path} {message}"))
}
fn limits(
    value: &Value,
    default: &AttemptPolicy,
    path: &str,
    interfaces: bool,
) -> Result<AttemptPolicy> {
    let values = value
        .as_object()
        .ok_or_else(|| invalid(path, "must be a mapping"))?;
    if values.keys().any(|key| {
        !matches!(key.as_str(), "timeout_s") && !(interfaces && key == "interfaces")
    }) {
        return Err(invalid(path, "has unknown fields"));
    }
    let timeout_s = match values.get("timeout_s") {
        None => default.timeout_s,
        Some(Value::Number(value)) => value
            .as_f64()
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| invalid(path, "timeout_s must be finite and positive"))?,
        _ => return Err(invalid(path, "timeout_s must be finite and positive")),
    };
    Ok(AttemptPolicy {
        timeout: crate::support::deadline::duration_from_seconds(timeout_s)?,
        timeout_s,
    })
}
fn merge(base: &mut Map<String, Value>, overlay: &Map<String, Value>) {
    for (key, value) in overlay {
        if let (Some(Value::Object(old)), Value::Object(new)) = (base.get_mut(key), value) {
            merge(old, new);
        } else {
            base.insert(key.clone(), value.clone());
        }
    }
}
impl DeliveryPolicies {
    pub fn parse(role: &str, config: &Value, global: &Value) -> Result<Self> {
        let config = config
            .as_object()
            .ok_or_else(|| invalid(role, "config must be a mapping"))?;
        let mut configs = global
            .as_object()
            .ok_or_else(|| invalid(role, "global config must be a mapping"))?
            .clone();
        let mut local = configs
            .get(role)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        merge(&mut local, config);
        configs.insert(role.into(), Value::Object(local));
        let mut policies = HashMap::new();
        for (name, raw) in &configs {
            if !raw.is_object() {
                continue;
            }
            let resolved =
                crate::roles::config::resolve_role_config(name, &configs)?.unwrap_or_default();
            let policy = resolved
                .get("data_delivery")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let path = format!("{name}.data_delivery");
            let default = limits(&policy, &AttemptPolicy::default(), &path, true)?;
            let interfaces = policy
                .get("interfaces")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let interfaces = interfaces
                .as_object()
                .ok_or_else(|| invalid(&path, "interfaces must be a mapping"))?;
            let mut overrides = HashMap::new();
            for (interface, value) in interfaces {
                if interface.is_empty() {
                    return Err(invalid(&path, "interfaces keys must be nonempty names"));
                }
                overrides.insert(
                    interface.clone(),
                    limits(
                        value,
                        &default,
                        &format!("{path}.interfaces.{interface}"),
                        false,
                    )?,
                );
            }
            policies.insert(name.clone(), (default, overrides));
        }
        Ok(Self(policies))
    }
    pub fn for_node(&self, node: &str) -> AttemptPolicy {
        let Some((role, interface)) = node.split_once(".interface.") else {
            return AttemptPolicy::default();
        };
        self.0
            .get(role)
            .map(|(default, overrides)| overrides.get(interface).unwrap_or(default).clone())
            .unwrap_or_default()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn local_overlay_inheritance_and_interface_defaults_match_existing_roles() {
        let policies=DeliveryPolicies::parse("decoder",&json!({}),&json!({
            "base":{"data_delivery":{"timeout_s":4,"interfaces":{"decode":{"timeout_s":6}}}},
            "decoder":{"__extends__":"base"},"encoder":{"__extends__":"base","data_delivery":{"timeout_s":2}}
        })).unwrap();
        for (node, timeout) in [
            ("decoder.interface.decode", 6.0),
            ("decoder.interface.other", 4.0),
            ("encoder.interface.decode", 6.0),
            ("encoder.interface.other", 2.0),
            ("__result_owner__", 3.0),
        ] {
            let policy = policies.for_node(node);
            assert_eq!(policy.timeout_s, timeout);
        }
    }
    #[test]
    fn invalid_config_is_rejected_at_startup() {
        for invalid in [
            json!(null),
            json!({"timeout_s":true}),
            json!({"timeout_s":0}),
            json!({"timeout_s":-1}),
            json!({"max_retries":0}),
            json!({"max_retries":true}),
            json!({"max_retries":1.0}),
            json!({"max_retries":-1}),
            json!({"unknown":1}),
            json!({"interfaces":[]}),
            json!({"interfaces":{"":{}}}),
        ] {
            let result = DeliveryPolicies::parse(
                "entry",
                &json!({}),
                &json!({"decoder":{"data_delivery":invalid}}),
            );
            assert!(result.is_err());
            assert!(result
                .err()
                .unwrap()
                .to_string()
                .contains("decoder.data_delivery"));
        }
    }
}
