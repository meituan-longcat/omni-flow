//! Native algorithms for the existing injected Redis SDK strategy protocol.
//! Production ServiceRegistry uses balance.rs and atomic Lua assignment.
use super::balance::{BroadcastLoadBalanceStrategy, RoundRobinLoadBalanceStrategy, RouteAddress};
use super::utils::RoleMeta;
use crate::{Error, Result};
use indexmap::IndexMap;
use num_bigint::BigInt;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
pub const SESSION_PREFIX: &str = "omni:lb:sess";
pub const COUNT_PREFIX: &str = "omni:lb:sess_cnt";
pub fn session_key(role: &str, interface: &str, session: &str) -> String {
    format!("{SESSION_PREFIX}:{role}:{interface}:{session}")
}
pub fn count_key(role: &str, interface: &str, ip: &str, port: i64, dp: i64) -> String {
    format!("{COUNT_PREFIX}:{role}:{interface}:{ip}:{port}:{dp}")
}
pub const GET_MIN: &str = r#"local min_idx = 1
local min_val = tonumber(redis.call('GET', KEYS[1]) or '0')
for i = 2, #KEYS do
    local v = tonumber(redis.call('GET', KEYS[i]) or '0')
    if v < min_val or (v == min_val and ARGV[i] < ARGV[min_idx]) then
        min_val = v
        min_idx = i
    end
end
return min_idx"#;
pub const RELEASE: &str = r#"local data = redis.call('HMGET', KEYS[1], 'dest_ip', 'dest_port', 'dest_dp_idx')
if data[1] == false then return 0 end
redis.call('DEL', KEYS[1])
local cur = tonumber(redis.call('GET', KEYS[2]) or '0')
if cur > 0 then redis.call('DECR', KEYS[2]) end
return 1"#;
pub const RELEASE_BY_KEY: &str = r#"local data = redis.call('HMGET', KEYS[1], 'dest_ip', 'dest_port', 'dest_dp_idx')
if data[1] == false then return 0 end
redis.call('DEL', KEYS[1])
local count = ARGV[1] .. data[1] .. ':' .. data[2] .. ':' .. data[3]
local cur = tonumber(redis.call('GET', count) or '0')
if cur > 0 then redis.call('DECR', count) end
return 1"#;
pub trait RedisSdk: Send + Sync {
    fn command(&self, name: &str, args: Value) -> Result<Value>;
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    RoundRobin,
    Broadcast,
    Keyed,
    Abstract,
}
#[derive(Default)]
struct Slots {
    list: Vec<RouteAddress>,
    set: BTreeSet<(String, i64, i64)>,
}
pub struct SdkBalance {
    pub kind: Kind,
    pub role: String,
    pub interface: String,
    pub ttl: i64,
    rr: RoundRobinLoadBalanceStrategy,
    broadcast: BroadcastLoadBalanceStrategy,
    slots: Mutex<Slots>,
    operation: Mutex<()>,
    gate: crate::roles::subscribers::PreloadSubscribers,
}
fn integer(value: &Value) -> Result<i64> {
    value
        .as_i64()
        .or_else(|| value.as_str().and_then(|value| value.trim().parse().ok()))
        .or_else(|| value.as_bool().map(i64::from))
        .ok_or_else(|| Error::Runtime("invalid Redis affinity integer".into()))
}
// Redis may retain obsolete integer identities outside live address ranges.
// Preserve their canonical values so stale cleanup can address the right key.
type AffinitySlot = (String, String, String);
fn affinity_integer(value: &Value) -> Result<String> {
    if let Some(value) = value.as_i64() {
        return Ok(value.to_string());
    }
    if let Some(value) = value.as_bool() {
        return Ok(i64::from(value).to_string());
    }
    let raw = match value {
        Value::String(value) => value.trim().to_owned(),
        Value::Number(value) => value.to_string(),
        _ => return Err(Error::Runtime("invalid Redis affinity integer".into())),
    };
    BigInt::parse_bytes(raw.as_bytes(), 10)
        .map(|value| value.to_string())
        .ok_or_else(|| Error::Runtime("invalid Redis affinity integer".into()))
}
fn live_slot(slot: &AffinitySlot) -> Option<(String, i64, i64)> {
    Some((slot.0.clone(), slot.1.parse().ok()?, slot.2.parse().ok()?))
}
fn affinity_slot(slot: &RouteAddress) -> AffinitySlot {
    (slot.0.clone(), slot.1.to_string(), slot.2.to_string())
}
fn decoded_slot(raw: Value) -> Result<Option<AffinitySlot>> {
    let values = raw
        .as_array()
        .ok_or_else(|| Error::Runtime("Redis hmget result must be a sequence".into()))?;
    if values.first().is_none_or(Value::is_null) {
        return Ok(None);
    }
    Ok(Some((
        values[0]
            .as_str()
            .ok_or_else(|| Error::Runtime("invalid Redis affinity IP".into()))?
            .into(),
        affinity_integer(values.get(1).unwrap_or(&Value::Null))?,
        affinity_integer(values.get(2).unwrap_or(&Value::Null))?,
    )))
}
impl SdkBalance {
    pub fn new(kind: Kind, role: String, interface: String, ttl: f64) -> Self {
        Self {
            kind,
            role,
            interface,
            ttl: (ttl as i64).max(1),
            rr: Default::default(),
            broadcast: Default::default(),
            slots: Default::default(),
            operation: Default::default(),
            gate: crate::roles::subscribers::PreloadSubscribers::reentrant_gate(),
        }
    }
    pub fn lock_owner(&self) -> crate::roles::subscribers::PreloadSubscribers {
        self.gate.clone()
    }
    fn session_pattern(&self) -> String {
        session_key(&self.role, &self.interface, "*")
    }
    fn count_prefix(&self) -> String {
        format!("{COUNT_PREFIX}:{}:{}:", self.role, self.interface)
    }
    fn count(&self, slot: &RouteAddress) -> String {
        count_key(&self.role, &self.interface, &slot.0, slot.1, slot.2)
    }
    fn sessions(&self, sdk: &dyn RedisSdk, pattern: &str) -> Result<Vec<String>> {
        let mut cursor = 0;
        let mut output = vec![];
        loop {
            let raw = sdk.command("scan", json!({"cursor":cursor,"match":pattern,"count":200}))?;
            let values = raw
                .as_array()
                .ok_or_else(|| Error::Runtime("Redis scan result must be a pair".into()))?;
            cursor = integer(values.first().unwrap_or(&Value::Null))?;
            output.extend(
                values
                    .get(1)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|value| {
                        value
                            .as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| Error::Runtime("invalid Redis scan key".into()))
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
            if cursor == 0 {
                return Ok(output);
            }
        }
    }
    fn hmget(&self, sdk: &dyn RedisSdk, key: &str) -> Result<Option<AffinitySlot>> {
        decoded_slot(sdk.command("hmget", json!({"key":key}))?)
    }
    pub fn update_role(
        &self,
        roles: &IndexMap<String, RoleMeta>,
        sdk: &dyn RedisSdk,
    ) -> Result<()> {
        let _gate = self.gate.shared_lock();
        if self.kind == Kind::Abstract {
            return Err(Error::Runtime("balance strategy is abstract".into()));
        }
        let _operation = self.operation.lock().unwrap();
        self.rr
            .update_role(roles)
            .map_err(|error| Error::Runtime(error.to_string()))?;
        self.broadcast
            .update_role(roles)
            .map_err(|error| Error::Runtime(error.to_string()))?;
        if self.kind != Kind::Keyed {
            return Ok(());
        }
        let raw = self
            .rr
            .snapshot()
            .map_err(|error| Error::Runtime(error.to_string()))?;
        let replicas: Vec<(String, i64, i64, Option<String>)> =
            serde_json::from_value(raw["ip_port_list"].clone())
                .map_err(|error| Error::Runtime(error.to_string()))?;
        let mut deduplicated = IndexMap::new();
        for (ip, port, dp, ipc) in replicas {
            deduplicated.insert((ip, port), (dp, ipc));
        }
        let list = deduplicated
            .into_iter()
            .flat_map(|((ip, port), (dp, ipc))| {
                (0..dp).map(move |index| (ip.clone(), port, index, ipc.clone()))
            })
            .collect::<Vec<_>>();
        let set = list
            .iter()
            .map(|slot| (slot.0.clone(), slot.1, slot.2))
            .collect::<BTreeSet<_>>();
        *self.slots.lock().unwrap() = Slots {
            list: list.clone(),
            set: set.clone(),
        };
        for key in self.sessions(sdk, &self.session_pattern())? {
            if self
                .hmget(sdk, &key)?
                .is_some_and(|slot| live_slot(&slot).is_none_or(|slot| !set.contains(&slot)))
            {
                sdk.command("delete", json!({"keys":[key]}))?;
            }
        }
        if list.is_empty() {
            let keys = self.sessions(sdk, &format!("{}*", self.count_prefix()))?;
            if !keys.is_empty() {
                sdk.command("delete", json!({"keys":keys}))?;
            }
        } else {
            self.rebuild(sdk)?;
        }
        Ok(())
    }
    fn rebuild(&self, sdk: &dyn RedisSdk) -> Result<()> {
        let mut tally = BTreeMap::<AffinitySlot, usize>::new();
        for key in self.sessions(sdk, &self.session_pattern())? {
            if let Some(slot) = self.hmget(sdk, &key)? {
                *tally.entry(slot).or_default() += 1;
            }
        }
        let slots = self.slots.lock().unwrap().list.clone();
        let commands=slots.iter().map(|slot|json!({"method":"set","args":[self.count(slot),tally.get(&affinity_slot(slot)).copied().unwrap_or(0)],"kwargs":{}})).collect::<Vec<_>>();
        sdk.command("pipeline", json!({"transaction":false,"commands":commands}))?;
        Ok(())
    }
    pub fn rebuild_counts(&self, sdk: &dyn RedisSdk) -> Result<()> {
        let _operation = self.operation.lock().unwrap();
        self.rebuild(sdk)
    }
    pub fn balance(
        &self,
        session: &str,
        count: i64,
        sdk: &dyn RedisSdk,
    ) -> Result<Option<Vec<RouteAddress>>> {
        let _gate = self.gate.shared_lock();
        match self.kind {
            Kind::Abstract => Err(Error::Runtime("balance strategy is abstract".into())),
            Kind::RoundRobin => self
                .rr
                .balance(count)
                .map_err(|error| Error::Runtime(error.to_string())),
            Kind::Broadcast => self
                .broadcast
                .balance()
                .map(Some)
                .map_err(|error| Error::Runtime(error.to_string())),
            Kind::Keyed => {
                if count != 1 {
                    return Err(Error::Protocol(
                        "KeyedLoadBalanceStrategy only supports count==1".into(),
                    ));
                }
                let _operation = self.operation.lock().unwrap();
                let key = session_key(&self.role, &self.interface, session);
                let (slots, valid) = {
                    let slots = self.slots.lock().unwrap();
                    (slots.list.clone(), slots.set.clone())
                };
                if let Some(slot) = self.hmget(sdk, &key)? {
                    if let Some(live) = live_slot(&slot).filter(|slot| valid.contains(slot)) {
                        sdk.command("expire", json!({"key":key,"ttl":self.ttl}))?;
                        return Ok(Some(vec![slots
                            .iter()
                            .find(|value| (value.0.clone(), value.1, value.2) == live)
                            .cloned()
                            .unwrap_or((live.0, live.1, live.2, None))]));
                    }
                    sdk.command("script_release",json!({"keys":[key,format!("{}{}:{}:{}",self.count_prefix(),slot.0,slot.1,slot.2)]}))?;
                }
                if slots.is_empty() {
                    return Ok(None);
                }
                let counts = slots
                    .iter()
                    .map(|slot| self.count(slot))
                    .collect::<Vec<_>>();
                let labels = slots
                    .iter()
                    .map(|slot| format!("{}:{}:{}", slot.0, slot.1, slot.2))
                    .collect::<Vec<_>>();
                let choice =
                    integer(&sdk.command("script_get_min", json!({"keys":counts,"args":labels}))?)?
                        - 1;
                let index = if choice < 0 {
                    slots.len() as i64 + choice
                } else {
                    choice
                };
                let slot = slots
                    .get(usize::try_from(index).unwrap_or(usize::MAX))
                    .ok_or_else(|| Error::Runtime("Redis script selected invalid slot".into()))?
                    .clone();
                sdk.command("pipeline",json!({"transaction":true,"commands":[
                    {"method":"hset","args":[key],"kwargs":{"mapping":{"dest_ip":slot.0,"dest_port":slot.1.to_string(),"dest_dp_idx":slot.2.to_string()}}},
                    {"method":"expire","args":[key,self.ttl],"kwargs":{}},
                    {"method":"incr","args":[counts[usize::try_from(index).unwrap()]],"kwargs":{}}
                ]}))?;
                Ok(Some(vec![slot]))
            }
        }
    }
    pub fn release_session(&self, session: &str, sdk: &dyn RedisSdk) -> Result<()> {
        sdk.command("script_release_by_key",json!({"keys":[session_key(&self.role,&self.interface,session)],"args":[self.count_prefix()]}))?;
        Ok(())
    }
    pub fn snapshot(&self) -> Result<Value> {
        let mut raw = self
            .rr
            .snapshot()
            .map_err(|error| Error::Runtime(error.to_string()))?;
        let slots = self.slots.lock().unwrap();
        raw["valid_slots"] = json!(slots.list);
        raw["valid_slot_set"] = json!(slots.set);
        raw["session_ttl_s"] = json!(self.ttl);
        raw["all_ip_port"] = json!(self
            .broadcast
            .balance()
            .map_err(|error| Error::Runtime(error.to_string()))?);
        Ok(raw)
    }
    pub fn set_slots(&self, list: Vec<RouteAddress>) {
        self.slots.lock().unwrap().list = list;
    }
    pub fn set_valid(&self, set: BTreeSet<(String, i64, i64)>) {
        self.slots.lock().unwrap().set = set;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Redis {
        data: Mutex<Value>,
        calls: Mutex<Vec<(String, Value)>>,
    }
    impl RedisSdk for Redis {
        fn command(&self, name: &str, args: Value) -> Result<Value> {
            self.calls.lock().unwrap().push((name.into(), args));
            Ok(match name {
                "scan" => json!([0, [session_key("worker", "iface", "old")]]),
                "hmget" => self.data.lock().unwrap().clone(),
                "script_get_min" => json!(1),
                _ => Value::Null,
            })
        }
    }

    #[test]
    fn oversized_stale_affinity_is_released_and_deleted_without_widening_live_routes() {
        let large: serde_json::Number = "1208925819614629174706176".parse().unwrap();
        let roles: IndexMap<String, RoleMeta> = serde_json::from_value(json!({"normal": {
            "name":"worker", "ip":"127.0.0.1", "port":8123,
            "instance_id":"normal", "dp_size":1
        }}))
        .unwrap();
        for (port, dp) in [(json!(large), json!(0)), (json!(8123), json!(large))] {
            let sdk = Redis {
                data: Mutex::new(json!([null, null, null])),
                calls: Mutex::new(vec![]),
            };
            let balance = SdkBalance::new(Kind::Keyed, "worker".into(), "iface".into(), 300.0);
            balance.update_role(&roles, &sdk).unwrap();
            *sdk.data.lock().unwrap() = json!(["127.0.0.1", port, dp]);
            sdk.calls.lock().unwrap().clear();
            assert_eq!(
                balance.balance("old", 1, &sdk).unwrap(),
                Some(vec![("127.0.0.1".into(), 8123, 0, None)])
            );
            let calls = sdk.calls.lock().unwrap();
            let released = calls
                .iter()
                .find(|(name, _)| name == "script_release")
                .unwrap();
            assert_eq!(
                released.1["keys"],
                json!([
                    session_key("worker", "iface", "old"),
                    format!("omni:lb:sess_cnt:worker:iface:127.0.0.1:{port}:{dp}")
                ])
            );
            drop(calls);
            sdk.calls.lock().unwrap().clear();
            balance.rebuild_counts(&sdk).unwrap();
            assert_eq!(
                sdk.calls.lock().unwrap().last().unwrap().1["commands"][0]["args"],
                json!([count_key("worker", "iface", "127.0.0.1", 8123, 0), 0])
            );
            balance.update_role(&roles, &sdk).unwrap();
            assert!(sdk
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(name, args)| name == "delete"
                    && args["keys"] == json!([session_key("worker", "iface", "old")])));
            balance.release_session("old", &sdk).unwrap();
            assert_eq!(
                sdk.calls.lock().unwrap().last().unwrap().0,
                "script_release_by_key"
            );
        }
        assert_eq!(
            decoded_slot(json!(["ip", " +0001208925819614629174706176 ", "-0"])).unwrap(),
            Some(("ip".into(), large.to_string(), "0".into()))
        );
    }
}
