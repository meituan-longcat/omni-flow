//! Immutable values shared by the single-owner runtime reducers.
pub use super::predecessor::Milestone;
use crate::graph::compiler::GroupKind;
use crate::protocol::events::{DataEvent, Event, EventFields};
use crate::protocol::ids::{Canonical, RequestKey, TokenPath};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub type Fields = Map<String, Value>;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SharedEvents(std::sync::Arc<Vec<DataEvent>>);
impl SharedEvents {
    pub fn new(events: Vec<DataEvent>) -> Self {
        Self(std::sync::Arc::new(events))
    }
    pub fn as_slice(&self) -> &[DataEvent] {
        self.0.as_slice()
    }
    pub fn into_vec(self) -> Vec<DataEvent> {
        std::sync::Arc::unwrap_or_clone(self.0)
    }
}
impl From<Vec<DataEvent>> for SharedEvents {
    fn from(events: Vec<DataEvent>) -> Self {
        Self::new(events)
    }
}
impl std::iter::FromIterator<DataEvent> for SharedEvents {
    fn from_iter<T: IntoIterator<Item = DataEvent>>(iter: T) -> Self {
        Self::new(iter.into_iter().collect())
    }
}
impl std::iter::FromIterator<Fields> for SharedGroupList {
    fn from_iter<T: IntoIterator<Item = Fields>>(iter: T) -> Self {
        Self::new(iter.into_iter().collect())
    }
}
impl PartialEq<Vec<DataEvent>> for SharedEvents {
    fn eq(&self, other: &Vec<DataEvent>) -> bool {
        self.0.as_slice() == other.as_slice()
    }
}
impl std::ops::Deref for SharedEvents {
    type Target = [DataEvent];
    fn deref(&self) -> &Self::Target {
        self.0.as_slice()
    }
}
impl<'a> IntoIterator for &'a SharedEvents {
    type Item = &'a DataEvent;
    type IntoIter = std::slice::Iter<'a, DataEvent>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SharedGroupList(std::sync::Arc<Vec<Fields>>);
impl SharedGroupList {
    pub fn new(groups: Vec<Fields>) -> Self {
        Self(std::sync::Arc::new(groups))
    }
    pub fn into_vec(self) -> Vec<Fields> {
        std::sync::Arc::unwrap_or_clone(self.0)
    }
}
impl From<Vec<Fields>> for SharedGroupList {
    fn from(groups: Vec<Fields>) -> Self {
        Self::new(groups)
    }
}
impl std::ops::Deref for SharedGroupList {
    type Target = Vec<Fields>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::ops::DerefMut for SharedGroupList {
    fn deref_mut(&mut self) -> &mut Self::Target {
        std::sync::Arc::make_mut(&mut self.0)
    }
}
impl IntoIterator for SharedGroupList {
    type Item = Fields;
    type IntoIter = std::vec::IntoIter<Fields>;
    fn into_iter(self) -> Self::IntoIter {
        self.into_vec().into_iter()
    }
}
impl<'a> IntoIterator for &'a SharedGroupList {
    type Item = &'a Fields;
    type IntoIter = std::slice::Iter<'a, Fields>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BucketState {
    Collecting,
    Ready,
    OrderWait,
    Running,
    Impossible,
    Done,
}

/// Retains ABC's original inputs_or facets. Fields remain lists inside each facet.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GroupedInputs {
    pub groups: SharedGroupList,
    #[serde(default)]
    pub extras: Fields,
}
impl GroupedInputs {
    pub fn new(groups: impl Into<SharedGroupList>) -> Self {
        Self {
            groups: groups.into(),
            extras: Fields::new(),
        }
    }
    pub fn flat(&self) -> Fields {
        self.flat_matching(|_| true)
    }
    fn flat_matching(&self, keep: impl Fn(&str) -> bool) -> Fields {
        let mut collected: Map<String, Value> = Map::new();
        for group in &self.groups {
            for (key, raw) in group {
                if !keep(key) {
                    continue;
                }
                let values = match raw {
                    Value::Array(values) => values.clone(),
                    value => vec![value.clone()],
                };
                if let Value::Array(items) = collected
                    .entry(key.clone())
                    .or_insert_with(|| Value::Array(vec![]))
                {
                    items.extend(values);
                }
            }
        }
        for value in collected.values_mut() {
            if let Value::Array(items) = value {
                if items.len() == 1 {
                    *value = items.pop().unwrap();
                }
            }
        }
        collected.extend(
            self.extras
                .iter()
                .filter(|(key, _)| keep(key))
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        collected
    }
    /// Consume the admitted facets once while preserving their ordering and
    /// singleton/extras semantics. No values or physical capabilities are cloned.
    pub fn into_flat(self) -> Fields {
        let mut collected = Fields::new();
        for group in self.groups {
            for (key, raw) in group {
                let values = match raw {
                    Value::Array(values) => values,
                    value => vec![value],
                };
                if let Value::Array(items) =
                    collected.entry(key).or_insert_with(|| Value::Array(vec![]))
                {
                    items.extend(values);
                }
            }
        }
        for value in collected.values_mut() {
            if let Value::Array(items) = value {
                if items.len() == 1 {
                    *value = items.pop().unwrap();
                }
            }
        }
        collected.extend(self.extras);
        collected
    }
    pub fn with_extras(&self, values: Fields) -> Self {
        let mut result = self.clone();
        for (key, value) in values {
            result.extras.entry(key).or_insert(value);
        }
        result
    }
}


/// A local immutable mapping projection. Only names/overlays are copied when
/// an activation snapshot is retained; business leaves stay on their original
/// owned map. This is data ownership, never a resource/lease authority.
#[derive(Clone, Debug)]
pub struct SharedMapping {
    base: std::sync::Arc<Fields>,
    projection: Option<std::sync::Arc<indexmap::IndexMap<String, SharedField>>>,
}
#[derive(Clone, Debug)]
enum SharedField { Base(String), Overlay(std::sync::Arc<Value>) }
impl SharedMapping {
    pub fn new(fields: Fields) -> Self {
        Self {
            base: std::sync::Arc::new(fields),
            projection: None,
        }
    }
    /// Exact complete projection of one immutable event. Preserve the original
    /// matcher field order and RAW values, including singleton arrays. Reject
    /// missing/filtered fields; their original matcher remains authoritative.
    pub fn from_complete_event<'a>(event:&EventFields,required:impl IntoIterator<Item=&'a str>)->Option<Self> {
        let mut req_iter = required.into_iter();
        let mut base_keys = event.keys();
        let mut in_order = true;
        let mut matched = 0usize;
        let mut projection: Option<indexmap::IndexMap<String, SharedField>> = None;
        for name in req_iter.by_ref() {
            if in_order && base_keys.next().is_some_and(|k| k == name) {
                matched += 1;
                continue;
            }
            if !event.contains_key(name) {
                return None;
            }
            if in_order {
                in_order = false;
                let mut map = indexmap::IndexMap::with_capacity(event.len());
                for prev in event.keys().take(matched) {
                    map.insert(prev.clone(), SharedField::Base(prev.clone()));
                }
                map.insert(name.to_owned(), SharedField::Base(name.to_owned()));
                projection = Some(map);
            } else {
                projection
                    .as_mut()
                    .unwrap()
                    .insert(name.to_owned(), SharedField::Base(name.to_owned()));
            }
        }
        if in_order {
            if matched != event.len() {
                return None;
            }
            Some(Self {
                base: event.shared_fields(),
                projection: None,
            })
        } else {
            let map = projection.unwrap();
            if map.len() != event.len() {
                return None;
            }
            Some(Self {
                base: event.shared_fields(),
                projection: Some(std::sync::Arc::new(map)),
            })
        }
    }
    pub fn len(&self) -> usize {
        match &self.projection {
            None => self.base.len(),
            Some(projection) => projection.len(),
        }
    }
    pub fn get(&self,name:&str)->Option<&Value> {
        match &self.projection {
            None => self.base.get(name),
            Some(projection) => projection.get(name).map(|field| match field {
                SharedField::Base(source) => &self.base[source],
                SharedField::Overlay(value) => value.as_ref(),
            }),
        }
    }
    pub fn iter<'a>(&'a self)->Box<dyn Iterator<Item=(&'a str,&'a Value)> + 'a> {
        match &self.projection {
            None => Box::new(self.base.iter().map(|(k, v)| (k.as_str(), v))),
            Some(projection) => Box::new(projection.iter().map(|(name, field)| {
                let value = match field {
                    SharedField::Base(source) => &self.base[source],
                    SharedField::Overlay(value) => value.as_ref(),
                };
                (name.as_str(), value)
            })),
        }
    }
    pub fn renamed(mut self,mapping:&indexmap::IndexMap<String,String>)->Self {
        if mapping.is_empty() {
            return self;
        }
        // IndexMap collect retains the first position and last value on a name
        // collision, exactly like the preserve_order Fields collect oracle.
        let projected: indexmap::IndexMap<String, SharedField> = match self.projection {
            None => self
                .base
                .keys()
                .map(|name| {
                    (
                        mapping.get(name).cloned().unwrap_or_else(|| name.clone()),
                        SharedField::Base(name.clone()),
                    )
                })
                .collect(),
            Some(projection) => std::sync::Arc::unwrap_or_clone(projection)
                .into_iter()
                .map(|(name, value)| (mapping.get(&name).cloned().unwrap_or(name), value))
                .collect(),
        };
        self.projection = Some(std::sync::Arc::new(projected));
        self
    }
    pub fn with_defaults(mut self,defaults:Fields)->Self {
        if defaults.is_empty() {
            return self;
        }
        let mut projected = match self.projection {
            None => self
                .base
                .keys()
                .map(|name| (name.clone(), SharedField::Base(name.clone())))
                .collect(),
            Some(projection) => std::sync::Arc::unwrap_or_clone(projection),
        };
        for (name, value) in defaults {
            projected
                .entry(name)
                .or_insert_with(|| SharedField::Overlay(std::sync::Arc::new(value)));
        }
        self.projection = Some(std::sync::Arc::new(projected));
        self
    }
    /// Explicit owned fallback for mutating/custom consumers. A retained
    /// running snapshot must never be changed by that consumer.
    pub fn materialize(&self)->Fields {
        match &self.projection {
            None => (*self.base).clone(),
            Some(projection) => projection
                .iter()
                .map(|(name, field)| {
                    let value = match field {
                        SharedField::Base(source) => &self.base[source],
                        SharedField::Overlay(value) => value.as_ref(),
                    };
                    (name.clone(), value.clone())
                })
                .collect(),
        }
    }
    pub fn into_shared_fields(self) -> std::sync::Arc<Fields> {
        match &self.projection {
            None => self.base,
            Some(_) => std::sync::Arc::new(self.materialize()),
        }
    }
}
impl serde::Serialize for SharedMapping {
    fn serialize<S:serde::Serializer>(&self,serializer:S)->Result<S::Ok,S::Error> {
        use serde::ser::SerializeMap;
        match &self.projection {
            None => self.base.serialize(serializer),
            Some(projection) => {
                let mut map = serializer.serialize_map(Some(projection.len()))?;
                for (name, field) in projection.iter() {
                    let value = match field {
                        SharedField::Base(source) => &self.base[source],
                        SharedField::Overlay(value) => value.as_ref(),
                    };
                    map.serialize_entry(name, value)?;
                }
                map.end()
            }
        }
    }
}
impl PartialEq for SharedMapping {
    fn eq(&self,other:&Self)->bool {
        // Fields/serde_json::Map equality compares keys, not insertion order.
        // Borrow leaves: equality must never materialize a retained snapshot.
        if self.projection.is_none() && other.projection.is_none() {
            return std::sync::Arc::ptr_eq(&self.base, &other.base) || self.base == other.base;
        }
        self.len()==other.len() && self.iter().all(|(key,value)|other.get(key)==Some(value))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ActivationPayload {
    Mapping(Fields),
    // Local-only representation; the serialized mapping schema is unchanged.
    #[serde(rename="mapping", skip_deserializing)]
    SharedMapping(SharedMapping),
    Grouped(GroupedInputs),
}
impl PartialEq for ActivationPayload {
    fn eq(&self,other:&Self)->bool {match (self,other) {
        (Self::Grouped(a),Self::Grouped(b))=>a==b,
        (Self::Grouped(_),_)|(_,Self::Grouped(_))=>false,
        (Self::Mapping(a),Self::Mapping(b))=>a==b,
        (Self::SharedMapping(a),Self::SharedMapping(b))=>a==b,
        (Self::Mapping(a),Self::SharedMapping(b))
        |(Self::SharedMapping(b),Self::Mapping(a))=>
            a.len()==b.len() && a.iter().all(|(key,value)|b.get(key)==Some(value)),
    }}
}
impl ActivationPayload {
    pub fn shared_mapping(fields:Fields)->Self {Self::SharedMapping(SharedMapping::new(fields))}

    pub fn contains_field(&self, name: &str) -> bool {
        match self {
            Self::Mapping(fields) => fields.contains_key(name),
            Self::SharedMapping(fields) => fields.get(name).is_some(),
            Self::Grouped(groups) => {
                groups.extras.contains_key(name)
                    || groups.groups.iter().any(|group| group.contains_key(name))
            }
        }
    }
    /// Snapshot only explicitly declared passthrough fields before config is
    /// injected. Presence, group flattening and extras precedence are unchanged.
    pub fn selected_fields(&self, names: &std::collections::HashSet<&str>) -> Fields {
        if names.is_empty() {
            return Fields::new();
        }
        match self {
            Self::Mapping(fields) => fields
                .iter()
                .filter(|(name, _)| names.contains(name.as_str()))
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
            Self::SharedMapping(fields) => fields.iter().filter(|(name,_)|names.contains(name))
                .map(|(name,value)|(name.to_owned(),value.clone())).collect(),
            Self::Grouped(groups) => groups.flat_matching(|name| names.contains(name)),
        }
    }
    pub fn into_flat(self) -> Fields {
        match self {
            Self::Mapping(fields) => fields,
            Self::SharedMapping(fields) => {
                if fields.projection.is_none() {
                    std::sync::Arc::unwrap_or_clone(fields.base)
                } else {
                    fields.materialize()
                }
            }
            Self::Grouped(groups) => groups.into_flat(),
        }
    }
    pub fn into_shared_fields(self) -> std::sync::Arc<Fields> {
        match self {
            Self::Mapping(fields) => std::sync::Arc::new(fields),
            Self::SharedMapping(fields) => fields.into_shared_fields(),
            Self::Grouped(groups) => std::sync::Arc::new(groups.into_flat()),
        }
    }
    pub fn flat(&self) -> Fields {
        match self {
            Self::Mapping(fields) => fields.clone(),
            Self::SharedMapping(fields) => fields.materialize(),
            Self::Grouped(groups) => groups.flat(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct BucketKey {
    pub request: RequestKey,
    pub owner_node: String,
    pub group_id: String,
    pub occurrence_key: String,
}
impl BucketKey {
    pub fn canonical(&self) -> Canonical {
        Canonical::Dataclass(
            "omni_flow.control_flow.runtime.models.BucketKey".into(),
            vec![
                ("request".into(), self.request.canonical()),
                ("owner_node".into(), self.owner_node.as_str().into()),
                ("group_id".into(), self.group_id.as_str().into()),
                ("occurrence_key".into(), self.occurrence_key.as_str().into()),
            ],
        )
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContributionRecord {
    pub event: DataEvent,
    pub fields: Fields,
    pub arrival_index: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActivationRequest {
    pub request: RequestKey,
    pub activation_id: String,
    pub node_key: String,
    pub group_id: String,
    pub kind: GroupKind,
    pub payload: ActivationPayload,
    pub base_path: TokenPath,
    pub contributing_events: SharedEvents,
    pub order_lane_id: Option<String>,
    pub order_event_id: Option<String>,
    pub predecessor_delivery_id: Option<String>,
    pub bucket_key: Option<BucketKey>,
    #[serde(default)]
    pub metadata: Fields,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroupSkipped {
    pub request: RequestKey,
    pub node_key: String,
    pub group_id: String,
    pub delivery_id: String,
    pub reason: String,
    pub source_event: Option<DataEvent>,
    pub source_events: Vec<Event>,
    pub bucket_id: Option<String>,
    pub lease_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", content = "value", rename_all = "snake_case")]
pub enum RuntimeAction {
    Activation(ActivationRequest),
    Skipped(GroupSkipped),
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn grouped_fields_keep_facets_and_legacy_view() {
        let groups = GroupedInputs::new(vec![
            json!({"x":[1], "a":[[2,3]]}).as_object().unwrap().clone(),
            json!({"x":[4,5]}).as_object().unwrap().clone(),
        ]);
        assert_eq!(
            groups.flat(),
            json!({"x":[1,4,5], "a":[2,3]}).as_object().unwrap().clone()
        );
        let extras = groups
            .with_extras(json!({"x":9,"session":1}).as_object().unwrap().clone())
            .with_extras(json!({"x":8}).as_object().unwrap().clone());
        assert_eq!(extras.flat()["x"], json!(9));
        assert_eq!(groups.groups.len(), 2);
    }
}

#[cfg(test)]
mod shared_mapping_tests {
    use super::*;
    #[test]
    fn shared_snapshot_wire_and_owned_mutation_preserve_original_values() {
        let fields:Fields=serde_json::from_str(r#"{"input_request":{"input_ids":[1,2,3]},"x":1}"#).unwrap();
        let payload=ActivationPayload::shared_mapping(fields.clone());let running=payload.clone();
        let ActivationPayload::SharedMapping(a)=&payload else {panic!("shared")};
        let ActivationPayload::SharedMapping(b)=&running else {panic!("shared")};
        assert!(std::ptr::eq(a.get("input_request").unwrap(),b.get("input_request").unwrap()));
        let wire=serde_json::to_string(&payload).unwrap();
        assert_eq!(wire,serde_json::to_string(&ActivationPayload::Mapping(fields.clone())).unwrap());
        assert_eq!(serde_json::from_str::<ActivationPayload>(&wire).unwrap(),payload);
        let mut private=payload.into_flat();private["input_request"]["input_ids"][0]=999.into();
        assert_eq!(running.flat(),fields);
    }
    #[test]
    fn overlay_rename_collisions_match_owned_order_and_config_precedence() {
        let fields:Fields=serde_json::from_str(r#"{"a":1,"b":2,"c":3}"#).unwrap();
        let mapping=indexmap::IndexMap::from([("a".into(),"b".into()),("c".into(),"a".into())]);
        let defaults:Fields=serde_json::from_str(r#"{"b":999,"z":4}"#).unwrap();
        let mut oracle:Fields=fields.clone().into_iter().map(|(k,v)|(mapping.get(&k).cloned().unwrap_or(k),v)).collect();
        for (k,v) in defaults.clone() {oracle.entry(k).or_insert(v);}
        let view=SharedMapping::new(fields).renamed(&mapping).with_defaults(defaults);
        assert_eq!(serde_json::to_string(&view).unwrap(),serde_json::to_string(&oracle).unwrap());
    }
}

#[cfg(test)]
mod shared_mapping_equality_tests {
    use super::*;
    fn fields(raw:&str)->Fields {serde_json::from_str(raw).unwrap()}
    #[test]
    fn borrowed_equality_matches_map_oracle_across_order_overlay_and_representation() {
        let ordered=fields(r#"{"tokens":[1,2,3],"a":1,"b":2}"#);
        for raw in [r#"{"b":2,"a":1,"tokens":[1,2,3]}"#,
                    r#"{"tokens":[1,2,4],"a":1,"b":2}"#,
                    r#"{"a":1,"tokens":[1,2,3]}"#,
                    r#"{"b":2,"tokens":[1,2,3],"a":1,"extra":0}"#] {
            let other=fields(raw);let expected=ordered==other;
            let owned=ActivationPayload::Mapping(ordered.clone());
            let shared=ActivationPayload::shared_mapping(ordered.clone());
            let other_owned=ActivationPayload::Mapping(other.clone());
            let other_shared=ActivationPayload::shared_mapping(other.clone());
            assert_eq!(owned==other_owned,expected);
            assert_eq!(owned==other_shared,expected);
            assert_eq!(shared==other_owned,expected);
            assert_eq!(shared==other_shared,expected);
            assert_eq!(other_shared==owned,expected);
            let overlay=SharedMapping::new(fields(r#"{"tokens":[1,2,3]}"#))
                .with_defaults(fields(r#"{"b":2,"a":1,"tokens":[9]}"#));
            assert_eq!(overlay==SharedMapping::new(other.clone()),expected);
            assert_eq!(ActivationPayload::SharedMapping(overlay)==ActivationPayload::Mapping(other),expected);
        }
        let renamed=SharedMapping::new(fields(r#"{"x":1,"b":2}"#))
            .renamed(&indexmap::IndexMap::from([("x".into(),"a".into())]));
        assert_eq!(renamed,SharedMapping::new(fields(r#"{"b":2,"a":1}"#)));
        // Representation parity does not turn a grouped payload into mapping.
        assert_ne!(ActivationPayload::shared_mapping(Fields::new()),
            ActivationPayload::Grouped(GroupedInputs::new(vec![])));
    }
}

#[cfg(test)]
mod shared_large_overlay_tests {
    use super::*;
    #[test]
    fn config_owned_large_values_share_capture_but_materialize_independently() {
        let ids=Value::Array((0..65536u64).map(Value::from).collect());
        let config=Map::from_iter([
            ("input_request".into(),serde_json::json!({"input_ids":ids})),
            ("other_large_config".into(),Value::Array((0..65536u64).map(Value::from).collect())),
        ]);
        let shared=SharedMapping::new(Map::new()).with_defaults(config.clone());
        let captured=shared.clone();
        for name in ["input_request","other_large_config"] {
            assert!(std::ptr::eq(shared.get(name).unwrap(),captured.get(name).unwrap()));
            assert_eq!(shared.get(name),config.get(name));
        }
        let mut private=captured.materialize();private["input_request"]["input_ids"][0]=999.into();
        private["other_large_config"][0]=999.into();
        assert_eq!(shared.get("input_request").unwrap()["input_ids"][0],0);
        assert_eq!(shared.get("other_large_config").unwrap()[0],0);
        assert_eq!(ActivationPayload::SharedMapping(shared),ActivationPayload::Mapping(config));
        let input=Map::from_iter([("input_request".into(),serde_json::json!({"input_ids":[7]}))]);
        let overlay=SharedMapping::new(input).with_defaults(private);
        assert_eq!(overlay.get("input_request").unwrap()["input_ids"][0],7);
    }
}
