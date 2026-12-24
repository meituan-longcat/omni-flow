//! Existing Role launch topology and lower-order replica readiness barriers.
use crate::{Error, Result};
use num_bigint::BigInt;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};
fn invalid(message: impl Into<String>) -> Error {
    Error::Runtime(message.into())
}
fn integer(value: Option<&Value>, default: i64) -> Result<BigInt> {
    let raw = match value {
        None => return Ok(BigInt::from(default)),
        Some(Value::Bool(value)) => return Ok(BigInt::from(u8::from(*value))),
        Some(Value::String(value)) => value.trim().to_owned(),
        Some(Value::Number(value)) if value.is_f64() => {
            format!("{:.0}", value.as_f64().unwrap().trunc())
        }
        Some(Value::Number(value)) => value.to_string(),
        _ => return Err(invalid("replica and launch-order values must be integral")),
    };
    raw.parse()
        .map_err(|_| invalid("replica and launch-order values must be integral"))
}
pub fn effective_dp_size(
    dp_size: i64,
    node_rank: i64,
    node_world_size: i64,
    only_master_serve: Option<bool>,
    only_master_server: Option<bool>,
) -> Result<i64> {
    let master = only_master_serve
        .or(only_master_server)
        .unwrap_or(dp_size == 1 || node_world_size == 1);
    if master {
        return Ok(if node_rank == 0 { dp_size } else { 0 });
    }
    if node_world_size == 0 {
        return Err(invalid("node_world_size cannot be zero"));
    }
    // Python floor division also defines negative inputs; keep its arithmetic.
    let quotient = dp_size
        .checked_div(node_world_size)
        .ok_or_else(|| invalid("data-parallel size overflow"))?;
    let remainder = dp_size % node_world_size;
    Ok(
        if remainder != 0 && (dp_size < 0) != (node_world_size < 0) {
            quotient - 1
        } else {
            quotient
        },
    )
}
/// Explicit launch placement can place frontends on only a subset of nodes
/// (for example pipeline stage zero). Do not divide DP count by node count.
pub fn explicit_local_dp_size(dp_size:i64,node_rank:i64,node_world_size:i64,ranks:&[i64])->Result<i64> {
    if dp_size<1 || node_world_size<1 || node_rank<0 || node_rank>=node_world_size
        || ranks.iter().any(|rank|*rank<0 || *rank>=dp_size)
        || ranks.iter().collect::<BTreeSet<_>>().len()!=ranks.len() {
        return Err(invalid("invalid explicit local DP placement"));
    }
    Ok(ranks.len() as i64)
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StartupBarrier {
    pub expected: BTreeMap<String, BigInt>,
}
impl StartupBarrier {
    pub fn from_graphs(role: &str, graphs: &Value, resources: &Value) -> Result<Self> {
        let graphs = graphs
            .as_array()
            .ok_or_else(|| invalid("startup graphs must be an array"))?;
        let mut roles = BTreeSet::new();
        let mut orders = BTreeMap::new();
        for graph in graphs {
            if let Some(values) = graph.get("roles").and_then(Value::as_array) {
                for value in values {
                    roles.insert(
                        value
                            .as_str()
                            .ok_or_else(|| invalid("graph roles must be names"))?
                            .to_owned(),
                    );
                }
            }
            if let Some(values) = graph.get("role_launch_orders").and_then(Value::as_object) {
                for (name, value) in values {
                    orders.insert(name.clone(), integer(Some(value), 0)?);
                }
            }
        }
        let default = BigInt::from(0);
        let own = orders.get(role).unwrap_or(&default);
        let lower = roles
            .into_iter()
            .filter(|name| orders.get(name).unwrap_or(&default) < own)
            .collect::<BTreeSet<_>>();
        let mut expected = BTreeMap::new();
        if let Some(groups) = resources
            .get("resources")
            .and_then(|value| value.get("resource_groups"))
            .and_then(Value::as_array)
        {
            for group in groups {
                let count = integer(group.get("min_group_count"), 1)?;
                if count == default {
                    continue;
                }
                if let Some(roles) = group.get("roles").and_then(Value::as_array) {
                    for role in roles {
                        let name = role.get("name").and_then(Value::as_str).unwrap_or("");
                        if !lower.contains(name) {
                            continue;
                        }
                        let replicas = integer(
                            role.get("resource")
                                .and_then(|value| value.get("replicas"))
                                .or_else(|| role.get("replicas")),
                            1,
                        )?;
                        *expected
                            .entry(name.to_owned())
                            .or_insert_with(|| BigInt::from(0)) += &count * replicas;
                    }
                }
            }
        }
        for name in lower {
            expected.entry(name).or_insert_with(|| BigInt::from(1));
        }
        Ok(Self { expected })
    }
    pub fn wait(
        &self,
        timeout_s: f64,
        poll_interval_s: f64,
        mut load: impl FnMut(&str) -> Result<usize>,
    ) -> Result<()> {
        if self.expected.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        loop {
            let mut missing = vec![];
            for (role, required) in &self.expected {
                let actual = load(role)?;
                if BigInt::from(actual) < *required {
                    missing.push(format!("{role}({actual}/{required})"));
                }
            }
            if missing.is_empty() {
                return Ok(());
            }
            if started.elapsed().as_secs_f64() >= timeout_s {
                return Err(Error::RpcTimeout(format!(
                    "lower-order roles not ready: {}",
                    missing.join(", ")
                )));
            }
            if poll_interval_s < 0.0 {
                return Err(invalid("sleep length must be non-negative"));
            }
            if !poll_interval_s.is_finite() {
                return Err(invalid("readiness poll interval must be finite"));
            }
            let interval = Duration::try_from_secs_f64(poll_interval_s)
                .map_err(|_| invalid("readiness poll interval exceeds the sleep range"))?;
            std::thread::sleep(interval);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn data_parallel_master_flag_alias_and_default() {
        for (dp, rank, world, serve, server, expected) in [
            (8, 1, 2, None, None, 4),
            (1, 1, 2, None, None, 0),
            (8, 1, 2, Some(true), Some(false), 0),
            (8, 1, 2, None, Some(false), 4),
            (8, 0, 2, Some(true), None, 8),
        ] {
            assert_eq!(
                effective_dp_size(dp, rank, world, serve, server).unwrap(),
                expected
            );
        }
    }
    #[test]
    fn explicit_dp_placement_handles_pipeline_nonserving_nodes_and_attention_replicas() {
        assert_eq!(explicit_local_dp_size(1,0,2,&[0]).unwrap(),1);
        assert_eq!(explicit_local_dp_size(1,1,2,&[]).unwrap(),0);
        assert_eq!(explicit_local_dp_size(2,1,2,&[1]).unwrap(),1);
        assert_eq!(explicit_local_dp_size(2,0,2,&[0,1]).unwrap(),2);
        for ranks in [vec![0,0],vec![-1],vec![2]] {assert!(explicit_local_dp_size(2,0,2,&ranks).is_err());}
        assert!(explicit_local_dp_size(2,2,2,&[]).is_err());
    }
    #[test]
    fn replica_barrier_only_waits_lower_roles_and_counts_resource_groups() {
        let barrier=StartupBarrier::from_graphs("entry",&json!([{"roles":["worker","entry","preprocessor"],"role_launch_orders":{"worker":0,"preprocessor":1,"entry":2}}]),&json!({"resources":{"resource_groups":[{"min_group_count":2,"roles":[{"name":"worker","resource":{"replicas":3}},{"name":"entry","resource":{"replicas":9}}]},{"min_group_count":0,"roles":[{"name":"worker","replicas":100}]}]}})).unwrap();
        assert_eq!(
            barrier.expected,
            BTreeMap::from([
                ("worker".into(), BigInt::from(6)),
                ("preprocessor".into(), BigInt::from(1))
            ])
        );
        let mut calls = vec![];
        barrier
            .wait(0.1, 0.001, |role| {
                calls.push(role.to_owned());
                Ok(if role == "worker" { 6 } else { 1 })
            })
            .unwrap();
        assert_eq!(calls, vec!["preprocessor", "worker"]);
        let result = barrier.wait(0.0, 0.001, |_| Ok(0));
        assert!(
            matches!(result,Err(Error::RpcTimeout(message)) if message.contains("worker(0/6)"))
        );
    }
    #[test]
    fn readiness_precedes_unused_timeout_and_sleep_validation() {
        let barrier = StartupBarrier {
            expected: BTreeMap::from([("worker".into(), BigInt::from(1))]),
        };
        for timeout in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1.0] {
            barrier.wait(timeout, f64::INFINITY, |_| Ok(1)).unwrap();
        }
        let mut attempts = 0;
        barrier
            .wait(f64::INFINITY, 0.0, |_| {
                attempts += 1;
                Ok(usize::from(attempts == 2))
            })
            .unwrap();
        assert_eq!(attempts, 2);
        assert!(matches!(
            barrier.wait(0.0, f64::INFINITY, |_| Ok(0)),
            Err(Error::RpcTimeout(_))
        ));
        assert!(matches!(
            barrier.wait(f64::INFINITY, f64::INFINITY, |_| Ok(0)),
            Err(Error::Runtime(_))
        ));
        for poll_interval in [1e20, 1e300] {
            barrier
                .wait(f64::INFINITY, poll_interval, |_| Ok(1))
                .unwrap();
            assert!(matches!(
                barrier.wait(f64::INFINITY, poll_interval, |_| Ok(0)),
                Err(Error::Runtime(_))
            ));
        }
    }
}

fn environment_get<'a>(environment: &'a Value, key: &str) -> Option<&'a str> {
    environment
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
}
pub fn environment_paths(environment: &Value) -> Result<Value> {
    let role = environment_get(environment, "OMNI_FLOW_ROLE")
        .ok_or_else(|| invalid("OMNI_FLOW_ROLE is required"))?;
    Ok(
        serde_json::json!({"role":role,"config_path":environment_get(environment,"OMNI_FLOW_CONFIG_PATH"),"resource_path":environment_get(environment,"OMNI_FLOW_RESOURCE_PATH")}),
    )
}
pub fn environment_values(environment: &Value, global: &Value, resources: &Value) -> Result<Value> {
    let paths = environment_paths(environment)?;
    let role = paths["role"].as_str().unwrap();
    let graph = environment_get(environment, "OMNI_FLOW_GRAPH_PATH")
        .unwrap_or("")
        .split(';')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();
    let graph = if graph.len() > 1 {
        serde_json::json!(graph)
    } else {
        serde_json::json!(graph.first().copied().unwrap_or(""))
    };
    let config = if global.is_null() {
        Value::Null
    } else {
        crate::roles::config::resolve_role_config(
            role,
            global
                .as_object()
                .ok_or_else(|| invalid("global config must be a mapping"))?,
        )?
        .map(Value::Object)
        .unwrap_or(Value::Null)
    };
    let number = |key: &str, default: i64| {
        let value = environment_get(environment, key).map(|value| Value::String(value.into()));
        let value = integer(value.as_ref(), default).unwrap_or_else(|_| BigInt::from(default));
        serde_json::from_str::<Value>(&value.to_string()).unwrap()
    };
    let master_port = match environment_get(environment, "OMNI_FLOW_MASTER_PORT") {
        None => Value::Null,
        Some(value) => serde_json::from_str::<Value>(
            &integer(Some(&Value::String(value.into())), 0)?.to_string(),
        )
        .unwrap(),
    };
    Ok(serde_json::json!({
     "name":role,"graph_path":graph,"config":config,"global_config":global,"resource_config":resources,
     "redis_host":environment_get(environment,"OMNI_FLOW_REDIS_HOST").unwrap_or("127.0.0.1"),
     "redis_port":number("OMNI_FLOW_REDIS_PORT",6379),"redis_db":number("OMNI_FLOW_REDIS_DB",0),
     "redis_password":environment_get(environment,"OMNI_FLOW_REDIS_PASSWORD"),
     "master_addr":environment_get(environment,"OMNI_FLOW_MASTER_ADDR"),"master_port":master_port,
     "node_rank":number("OMNI_FLOW_NODE_RANK",0),"node_world_size":number("OMNI_FLOW_NODE_WORLD_SIZE",1),
     "node_num_accelerators":number("OMNI_FLOW_NODE_NUM_ACCELERATORS",0),
    }))
}
