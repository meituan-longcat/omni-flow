use super::EndpointNumber;
use crate::protocol::Event;
use crate::protocol::Index;
use serde::{Deserialize, Serialize};
pub const TRANSPORT_VERSION: &str = "token-path-transport/v3";
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageFamily {
    Data,
    Settlement,
    Lease,
    Result,
    Work,
}
impl MessageFamily {
    pub(crate) const COUNT: usize = 5;
    pub(crate) const ALL: [Self; Self::COUNT] = [
        Self::Data,
        Self::Settlement,
        Self::Lease,
        Self::Result,
        Self::Work,
    ];
    #[inline]
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Data => 0,
            Self::Settlement => 1,
            Self::Lease => 2,
            Self::Result => 3,
            Self::Work => 4,
        }
    }
    pub fn for_event(event: &Event) -> Self {
        match event {
            Event::DataEvent(_) | Event::DataEventBatch(_) => Self::Data,
            Event::DeliverySettlement(_)
            | Event::ActivationTerminalSettlement(_)
            | Event::ActivationSettlement(_) => Self::Settlement,
            Event::LeaseSeal(_) | Event::LeaseSealBatch(_) => Self::Lease,
            Event::ResultEnvelope(_) => Self::Result,
            Event::WorkBatch(_) => Self::Work,
        }
    }
}
/// Fixed-size O(1) map keyed by `MessageFamily` with zero heap allocations.
#[derive(Clone, Debug)]
pub struct FamilyMap<T> {
    slots: [Option<T>; MessageFamily::COUNT],
}
impl<T> Default for FamilyMap<T> {
    #[inline]
    fn default() -> Self {
        Self {
            slots: [None, None, None, None, None],
        }
    }
}
impl<T> FamilyMap<T> {
    #[inline]
    pub fn insert(&mut self, family: MessageFamily, value: T) -> Option<T> {
        self.slots[family.index()].replace(value)
    }
    #[inline]
    pub fn get(&self, family: &MessageFamily) -> Option<&T> {
        self.slots[family.index()].as_ref()
    }
    #[inline]
    pub fn remove(&mut self, family: &MessageFamily) -> Option<T> {
        self.slots[family.index()].take()
    }
    #[inline]
    pub fn contains_key(&self, family: &MessageFamily) -> bool {
        self.slots[family.index()].is_some()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }
    pub fn keys(&self) -> impl Iterator<Item = &'static MessageFamily> + '_ {
        MessageFamily::ALL
            .iter()
            .enumerate()
            .filter_map(|(idx, fam)| self.slots[idx].is_some().then_some(fam))
    }
}
impl<T> std::ops::Index<&MessageFamily> for FamilyMap<T> {
    type Output = T;
    #[inline]
    fn index(&self, family: &MessageFamily) -> &Self::Output {
        self.slots[family.index()].as_ref().expect("message family handler missing")
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Endpoint {
    pub role: String,
    pub instance_id: String,
    pub boot_id: String,
    pub ip: String,
    // Endpoint DTOs can be encoded/installed before any socket is opened.
    // Preserve Python's integer, float and boolean endpoint fields here; network
    // address validity belongs to the RPC attempt rather than DTO deserialization.
    pub port: EndpointNumber,
    pub ipc_path: String,
    pub dp_idx: Option<EndpointNumber>,
}
impl Endpoint {
    pub fn process_key(&self) -> String {
        format!("{}/{}", self.instance_id, self.boot_id)
    }
    pub fn same_process(&self, other: &Self) -> bool {
        self.instance_id == other.instance_id && self.boot_id == other.boot_id
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RouteKey {
    pub node_key: String,
    pub ordinal: Index,
}
impl RouteKey {
    pub fn storage_key(&self) -> String {
        format!("{}#{}", self.node_key, self.ordinal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use serde_json::Number;

    #[test]
    fn endpoint_and_route_dtos_preserve_unbounded_integer_fields() {
        for (port, dp) in [
            ("1208925819614629174706176", "-1208925819614629174706176"),
            ("-1", "1208925819614629174706176"),
        ] {
            let value = json!({
                "role":"worker", "instance_id":"instance", "boot_id":"boot",
                "ip":"", "port":port.parse::<Number>().unwrap(), "ipc_path":"",
                "dp_idx":dp.parse::<Number>().unwrap()
            });
            let endpoint: Endpoint = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(serde_json::to_value(&endpoint).unwrap(), value);
            assert_eq!(endpoint.process_key(), "instance/boot");
        }
        let route: RouteKey =
            serde_json::from_str(r#"{"node_key":"node","ordinal":1208925819614629174706176}"#)
                .unwrap();
        assert_eq!(route.storage_key(), "node#1208925819614629174706176");
        assert_eq!(
            serde_json::to_string(&route).unwrap(),
            r#"{"node_key":"node","ordinal":1208925819614629174706176}"#
        );
    }
}

/// Identity of an active physical delivery, never an accepted-result cache key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeliveryKey {
    pub request: crate::protocol::RequestKey,
    pub family: MessageFamily,
    pub message_id: String,
}
impl DeliveryKey {
    pub fn for_event(event: &Event) -> Self {
        Self { request: event.request().clone(), family: MessageFamily::for_event(event), message_id: event.message_id().into() }
    }
}
