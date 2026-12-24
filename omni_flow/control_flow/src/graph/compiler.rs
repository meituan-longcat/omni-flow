//! Field-sensitive, deterministic compilation of structured control-flow graphs.
use super::model::{Dependency, Node, StructuredGraph};
use crate::protocol::ids::{PathToken, TokenPath};
use crate::{Error, Result};
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Number, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

pub const ABC_MERGE_GROUP: &str = "__abc__";
pub const DATA_FORWARD: &str = "DATA_FORWARD";
pub const GC_WAIT: &str = "GC_WAIT";
pub const GC_FINISH: &str = "GC_FINISH";
pub type PortKey = (String, String);

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CompileError {
    #[error("{0}")]
    Graph(String),
    #[error("{0}")]
    AmbiguousJoinScope(String),
    #[error("{0}")]
    DeadStronglyConnectedComponent(String),
    #[error("{0}")]
    FoldedPathAnchor(String),
}
impl CompileError {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Graph(_) => "GraphCompileError",
            Self::AmbiguousJoinScope(_) => "AmbiguousJoinScopeError",
            Self::DeadStronglyConnectedComponent(_) => "DeadStronglyConnectedComponentError",
            Self::FoldedPathAnchor(_) => "FoldedPathAnchorError",
        }
    }
}
type CompileResult<T> = std::result::Result<T, CompileError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupKind {
    #[serde(rename = "DIRECT")]
    Direct,
    #[serde(rename = "PREFIX_JOIN")]
    PrefixJoin,
    #[serde(rename = "ABC")]
    Abc,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ActivationPort {
    pub node_key: String,
    pub group_id: String,
    pub signal_kind: String,
}
impl ActivationPort {
    pub fn new(node: impl Into<String>, group: impl Into<String>) -> Self {
        Self {
            node_key: node.into(),
            group_id: group.into(),
            signal_kind: DATA_FORWARD.into(),
        }
    }
    pub fn key(&self) -> String {
        format!("{}#{}", self.node_key, self.group_id)
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldMapping {
    pub source_field: String,
    pub target_field: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataEdge {
    pub edge_id: String,
    pub source_node: String,
    pub target_port: ActivationPort,
    pub field_mapping: FieldMapping,
    pub signal_kind: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteMatcher {
    pub anchor_node: String,
    pub provider_node: String,
    pub target_slice: BTreeSet<String>,
}
impl RouteMatcher {
    pub fn locate_anchor(&self, path: &[PathToken], provider_node: Option<&str>) -> Result<usize> {
        // Python's `provider_node or self.provider_node` treats empty as default.
        let provider = provider_node
            .filter(|value| !value.is_empty())
            .unwrap_or(&self.provider_node);
        if provider != self.provider_node {
            return Err(Error::Runtime(format!(
                "route provider mismatch: expected {:?}, got {:?}",
                self.provider_node, provider
            )));
        }
        path.iter()
            .rposition(|token| token.node_key() == self.anchor_node)
            .ok_or_else(|| {
                Error::Runtime(format!(
                    "token path has no legal anchor {:?} for provider {:?}; nodes={:?}",
                    self.anchor_node,
                    self.provider_node,
                    path.iter().map(PathToken::node_key).collect::<Vec<_>>()
                ))
            })
    }
    pub fn occurrence_prefix(
        &self,
        path: &[PathToken],
        provider_node: Option<&str>,
    ) -> Result<TokenPath> {
        let index = self.locate_anchor(path, provider_node)?;
        Ok(path[..=index].to_vec())
    }
    pub fn matches(&self, path: &[PathToken], provider_node: Option<&str>) -> bool {
        self.locate_anchor(path, provider_node).is_ok()
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotPlan {
    pub slot_id: String,
    pub source_node: String,
    pub source_group: String,
    pub fields: Vec<FieldMapping>,
    pub route_matcher: Option<RouteMatcher>,
    pub target_slice: BTreeSet<String>,
}
impl SlotPlan {
    pub fn required_fields(&self) -> BTreeSet<String> {
        self.fields
            .iter()
            .map(|field| field.target_field.clone())
            .collect()
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ABCFacetPlan {
    pub group_id: String,
    pub required_fields: BTreeSet<String>,
    pub trigger_fields: BTreeSet<String>,
    pub slot_ids: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JoinScope {
    pub sink_port: ActivationPort,
    pub anchor_port: ActivationPort,
    pub anchor_component: BTreeSet<String>,
    pub slot_matchers: IndexMap<String, RouteMatcher>,
}
impl JoinScope {
    pub fn matcher_for(&self, slot: &str) -> Result<&RouteMatcher> {
        self.slot_matchers.get(slot).ok_or_else(|| {
            Error::Runtime(format!(
                "join {} has no slot {slot:?}; known={:?}",
                self.sink_port.key(),
                self.slot_matchers.keys().collect::<BTreeSet<_>>()
            ))
        })
    }
}

/// Thresholds preserve Python's arbitrary integer precision. BigStatic is only
/// used for integers above u64::MAX; serialization still emits a JSON integer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CountTerm {
    Static(u64),
    BigStatic(String),
    Dynamic(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CountThreshold {
    Static(u64),
    BigStatic(String),
    Dynamic(String),
    Sum(Vec<CountTerm>),
}
impl CountTerm {
    fn value(&self) -> Value {
        match self {
            Self::Static(value) => Value::Number((*value).into()),
            Self::BigStatic(value) => {
                Value::Number(Number::from_str(value).expect("validated integer"))
            }
            Self::Dynamic(value) => Value::String(value.clone()),
        }
    }
    fn from_value(value: Value) -> std::result::Result<Self, String> {
        match value {
            Value::Number(number) => integer_term(&number).map_err(|error| error.to_string()),
            Value::String(value) => Ok(Self::Dynamic(value)),
            _ => Err("count term must be a nonnegative integer or a field name".into()),
        }
    }
}
impl CountThreshold {
    pub fn value(&self) -> Value {
        match self {
            Self::Static(value) => Value::Number((*value).into()),
            Self::BigStatic(value) => {
                Value::Number(Number::from_str(value).expect("validated integer"))
            }
            Self::Dynamic(value) => Value::String(value.clone()),
            Self::Sum(values) => Value::Array(values.iter().map(CountTerm::value).collect()),
        }
    }
    fn into_terms(self) -> Vec<CountTerm> {
        match self {
            Self::Static(value) => vec![CountTerm::Static(value)],
            Self::BigStatic(value) => vec![CountTerm::BigStatic(value)],
            Self::Dynamic(value) => vec![CountTerm::Dynamic(value)],
            Self::Sum(values) => values,
        }
    }
}
impl Serialize for CountTerm {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.value().serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for CountTerm {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Self::from_value(Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
impl Serialize for CountThreshold {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.value().serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for CountThreshold {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        if let Value::Array(values) = value {
            return values
                .into_iter()
                .map(CountTerm::from_value)
                .collect::<std::result::Result<_, _>>()
                .map(Self::Sum)
                .map_err(serde::de::Error::custom);
        }
        Ok(
            match CountTerm::from_value(value).map_err(serde::de::Error::custom)? {
                CountTerm::Static(value) => Self::Static(value),
                CountTerm::BigStatic(value) => Self::BigStatic(value),
                CountTerm::Dynamic(value) => Self::Dynamic(value),
            },
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupPlan {
    pub port: ActivationPort,
    pub kind: GroupKind,
    pub required_fields: BTreeSet<String>,
    pub slots: Vec<SlotPlan>,
    pub join_scope: Option<JoinScope>,
    pub count_thresholds: IndexMap<String, CountThreshold>,
    pub source_groups: Vec<String>,
    pub order_lane_id: Option<String>,
    pub order_expected_groups: Vec<String>,
    pub abc_facets: Vec<ABCFacetPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abc_occurrence_anchor: Option<String>,
}
impl GroupPlan {
    pub fn slot(&self, slot: &str) -> Result<&SlotPlan> {
        self.slots
            .iter()
            .find(|item| item.slot_id == slot)
            .ok_or_else(|| {
                Error::Runtime(format!("group {} has no slot {slot:?}", self.port.key()))
            })
    }
}

/// JSON uses an ordered list of [port-key, value] entries for tuple-key maps.
/// This avoids ambiguous joined-string keys and preserves parser insertion order.
mod port_map {
    use super::*;
    pub fn serialize<S: Serializer, T: Serialize>(
        value: &IndexMap<PortKey, T>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.iter().collect::<Vec<_>>().serialize(serializer)
    }
    pub fn deserialize<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        deserializer: D,
    ) -> std::result::Result<IndexMap<PortKey, T>, D::Error> {
        Ok(Vec::<(PortKey, T)>::deserialize(deserializer)?
            .into_iter()
            .collect())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledGraph {
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub parameter_subscriber_roles:BTreeMap<String,BTreeSet<String>>,
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub parameter_declared_topology:BTreeMap<String,BTreeMap<String,super::collection::RoleSubscriptionRelations>>,
    pub interface_nodes: IndexMap<String, Node>,
    pub graph_call_nodes: IndexMap<String, Node>,
    #[serde(with = "port_map")]
    pub ports: IndexMap<PortKey, ActivationPort>,
    #[serde(with = "port_map")]
    pub groups: IndexMap<PortKey, GroupPlan>,
    pub edges: IndexMap<String, DataEdge>,
    #[serde(with = "port_map")]
    pub edges_into: IndexMap<PortKey, Vec<DataEdge>>,
    pub edges_out_of: IndexMap<String, Vec<DataEdge>>,
    pub sccs: Vec<BTreeSet<String>>,
    pub component_of: IndexMap<String, usize>,
    pub condensation_successors: BTreeMap<usize, BTreeSet<usize>>,
    pub condensation_predecessors: BTreeMap<usize, BTreeSet<usize>>,
    #[serde(rename = "_input_name_map")]
    pub input_name_maps: IndexMap<String, IndexMap<String, String>>,
    #[serde(rename = "_input_devices", with = "port_map")]
    pub input_device_maps: IndexMap<PortKey, IndexMap<String, String>>,
    #[serde(rename = "_output_name_map")]
    pub output_name_maps: IndexMap<String, IndexMap<String, String>>,
    #[serde(rename = "_name_map_pairs")]
    pub name_map_pair_maps: IndexMap<String, Vec<String>>,
    #[serde(rename = "_passthrough")]
    pub passthrough: IndexMap<String, IndexMap<String, IndexMap<String, Value>>>,
    #[serde(rename = "_config")]
    pub config: IndexMap<String, IndexMap<String, Value>>,
    #[serde(rename = "_batching")]
    pub batching: IndexMap<String, String>,
    #[serde(rename = "_slb_nodes")]
    pub slb_nodes: BTreeSet<String>,
    #[serde(rename = "_gc_sink_kind", with = "port_map")]
    pub gc_sink_kinds: IndexMap<PortKey, String>,
}
impl CompiledGraph {
    pub fn nodes(&self) -> BTreeSet<String> {
        self.interface_nodes
            .keys()
            .chain(self.graph_call_nodes.keys())
            .cloned()
            .collect()
    }
    pub fn is_satisfiable_with_roles(&self, present_roles: &BTreeSet<String>) -> bool {
        let role_present = |node_key: &str| {
            node_key
                .split('.')
                .next()
                .is_some_and(|role| present_roles.contains(role))
        };
        if self.graph_call_nodes.is_empty()
            || !self.graph_call_nodes.keys().all(|gc| role_present(gc))
        {
            return false;
        }
        let mut reachable: BTreeSet<&str> = self
            .graph_call_nodes
            .keys()
            .map(String::as_str)
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for node_key in self.interface_nodes.keys() {
                if reachable.contains(node_key.as_str()) || !role_present(node_key) {
                    continue;
                }
                let mut has_groups = false;
                let mut satisfied = false;
                for ((key, group_id), _) in &self.groups {
                    if key != node_key {
                        continue;
                    }
                    has_groups = true;
                    let edges = self
                        .edges_into
                        .get(&(node_key.clone(), group_id.clone()))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    if edges
                        .iter()
                        .filter(|edge| edge.signal_kind == DATA_FORWARD)
                        .all(|edge| reachable.contains(edge.source_node.as_str()))
                    {
                        satisfied = true;
                        break;
                    }
                }
                if !has_groups || satisfied {
                    reachable.insert(node_key.as_str());
                    changed = true;
                }
            }
        }
        for gc_node in self.graph_call_nodes.keys() {
            for sink_kind in ["wait", "finish"] {
                let mut has_sink = false;
                let mut sink_ok = false;
                for ((key, group_id), kind) in &self.gc_sink_kinds {
                    if key != gc_node || kind != sink_kind {
                        continue;
                    }
                    has_sink = true;
                    let edges = self
                        .edges_into
                        .get(&(gc_node.clone(), group_id.clone()))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    if edges
                        .iter()
                        .all(|edge| reachable.contains(edge.source_node.as_str()))
                    {
                        sink_ok = true;
                        break;
                    }
                }
                if has_sink && !sink_ok {
                    return false;
                }
            }
        }
        true
    }
    pub fn or_groups(&self, node: &str) -> Vec<String> {
        self.groups
            .keys()
            .filter(|(key, _)| key == node)
            .map(|(_, group)| group.clone())
            .collect()
    }
    pub fn group_plan(&self, node: &str, group: &str) -> Result<&GroupPlan> {
        self.groups
            .get(&(node.into(), group.into()))
            .ok_or_else(|| {
                Error::Runtime(format!(
                    "unknown activation port {node}#{group}; known={:?}",
                    self.or_groups(node)
                ))
            })
    }
    pub fn group_kind(&self, node: &str, group: &str) -> Result<GroupKind> {
        Ok(self.group_plan(node, group)?.kind)
    }
    pub fn join_scope_for(&self, node: &str, group: &str) -> Result<Option<&JoinScope>> {
        Ok(self.group_plan(node, group)?.join_scope.as_ref())
    }
    pub fn route_matcher(&self, node: &str, group: &str, slot: &str) -> Result<&RouteMatcher> {
        self.join_scope_for(node, group)?
            .ok_or_else(|| Error::Runtime(format!("{node}#{group} is not a prefix join")))?
            .matcher_for(slot)
    }
    pub fn has_bucket(&self, node: &str, group: &str) -> Result<bool> {
        Ok(self.group_kind(node, group)? != GroupKind::Direct)
    }
    pub fn is_join(&self, node: &str, group: &str) -> Result<bool> {
        Ok(self.group_kind(node, group)? == GroupKind::PrefixJoin)
    }
    pub fn is_abc_merge_node(&self, node: &str) -> bool {
        self.groups
            .contains_key(&(node.into(), ABC_MERGE_GROUP.into()))
    }
    pub fn slots(&self, node: &str, group: &str) -> Result<IndexMap<String, String>> {
        Ok(self
            .group_plan(node, group)?
            .slots
            .iter()
            .map(|slot| (slot.slot_id.clone(), slot.source_node.clone()))
            .collect())
    }
    pub fn direct_predecessors(&self, node: &str, group: &str) -> Result<BTreeSet<String>> {
        Ok(self
            .group_plan(node, group)?
            .slots
            .iter()
            .map(|slot| slot.source_node.clone())
            .collect())
    }
    pub fn slot_required_fields(
        &self,
        node: &str,
        group: &str,
    ) -> Result<IndexMap<String, BTreeSet<String>>> {
        Ok(self
            .group_plan(node, group)?
            .slots
            .iter()
            .map(|slot| (slot.slot_id.clone(), slot.required_fields()))
            .collect())
    }
    pub fn dst_input_keys(&self, node: &str, group: &str) -> Result<&BTreeSet<String>> {
        Ok(&self.group_plan(node, group)?.required_fields)
    }
    pub fn is_input_routed(&self, node: &str) -> bool {
        self.interface_nodes.get(node).or_else(|| self.graph_call_nodes.get(node))
            .and_then(|node| node.load_balance.as_ref())
            .and_then(|strategy| strategy.details.get("input_key_name"))
            .is_some_and(|key| key.is_string())
    }
    pub fn is_slb(&self, node: &str) -> bool {
        self.slb_nodes.contains(node)
    }
    pub fn gc_sink_kind(&self, node: &str, group: &str) -> Option<&str> {
        self.gc_sink_kinds
            .get(&(node.into(), group.into()))
            .map(String::as_str)
    }
    pub fn input_name_map(&self, node: &str) -> IndexMap<String, String> {
        self.input_name_maps.get(node).cloned().unwrap_or_default()
    }
    #[inline]
    pub(crate) fn input_name_map_ref(&self, node: &str) -> Option<&IndexMap<String, String>> {
        self.input_name_maps.get(node).filter(|m| !m.is_empty())
    }
    pub fn input_devices(&self, node: &str, group: &str) -> IndexMap<String, String> {
        self.input_device_maps
            .get(&(node.into(), group.into()))
            .cloned()
            .unwrap_or_default()
    }
    pub fn output_name_map(&self, node: &str) -> IndexMap<String, String> {
        self.output_name_maps.get(node).cloned().unwrap_or_default()
    }
    #[inline]
    pub(crate) fn output_name_map_ref(&self, node: &str) -> Option<&IndexMap<String, String>> {
        self.output_name_maps.get(node).filter(|m| !m.is_empty())
    }
    pub fn name_map_pairs(&self, node: &str) -> Vec<String> {
        self.name_map_pair_maps
            .get(node)
            .cloned()
            .unwrap_or_default()
    }
    #[inline]
    pub(crate) fn name_map_pairs_ref(&self, node: &str) -> &[String] {
        self.name_map_pair_maps
            .get(node)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
    pub fn passthrough_keys(&self, node: &str) -> IndexMap<String, IndexMap<String, Value>> {
        self.passthrough.get(node).cloned().unwrap_or_default()
    }
    #[inline]
    pub(crate) fn passthrough_keys_ref(
        &self,
        node: &str,
    ) -> Option<&IndexMap<String, IndexMap<String, Value>>> {
        self.passthrough.get(node).filter(|m| !m.is_empty())
    }
    pub fn config_for(&self, node: &str) -> IndexMap<String, Value> {
        self.config.get(node).cloned().unwrap_or_default()
    }
    #[inline]
    pub(crate) fn config_for_ref(&self, node: &str) -> Option<&IndexMap<String, Value>> {
        self.config.get(node).filter(|m| !m.is_empty())
    }
    pub fn batching_strategy(&self, node: &str) -> &str {
        self.batching
            .get(node)
            .map(String::as_str)
            .unwrap_or("NoBatching")
    }
    pub fn field_count_thresholds(&self, node: &str) -> IndexMap<String, CountThreshold> {
        self.groups
            .get(&(node.into(), ABC_MERGE_GROUP.into()))
            .map(|group| {
                group
                    .count_thresholds
                    .iter()
                    .filter(|(_, value)| {
                        matches!(
                            value,
                            CountThreshold::Static(_) | CountThreshold::BigStatic(_)
                        )
                    })
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }
    pub fn field_dynamic_count(&self, node: &str) -> IndexMap<String, Value> {
        let Some(group) = self.groups.get(&(node.into(), ABC_MERGE_GROUP.into())) else {
            return IndexMap::new();
        };
        group
            .count_thresholds
            .iter()
            .filter_map(|(field, value)| match value {
                CountThreshold::Dynamic(name) => Some((field.clone(), Value::String(name.clone()))),
                CountThreshold::Sum(terms) => {
                    let names: Vec<_> = terms
                        .iter()
                        .filter_map(|term| match term {
                            CountTerm::Dynamic(name) => Some(Value::String(name.clone())),
                            _ => None,
                        })
                        .collect();
                    if names.is_empty() {
                        None
                    } else {
                        Some((field.clone(), Value::Array(names)))
                    }
                }
                _ => None,
            })
            .collect()
    }
    pub fn activation_count_fields(&self, node: &str) -> Vec<String> {
        if !self.is_abc_merge_node(node) {
            return Vec::new();
        }
        let Some(group) = self.groups.get(&(node.into(), ABC_MERGE_GROUP.into())) else {
            return Vec::new();
        };
        let mut names = BTreeSet::new();
        for value in group.count_thresholds.values() {
            match value {
                CountThreshold::Dynamic(name) => {
                    names.insert(name.clone());
                }
                CountThreshold::Sum(terms) => {
                    for term in terms {
                        if let CountTerm::Dynamic(name) = term {
                            names.insert(name.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        names.into_iter().collect()
    }
}

pub fn field(local_name: Option<&str>) -> String {
    let Some(local) = local_name.filter(|value| !value.is_empty()) else {
        return "_unnamed".into();
    };
    if local.starts_with("Placeholder") {
        if let Some(start) = local.find("name=\"") {
            let rest = &local[start + "name=\"".len()..];
            if let Some(end) = rest.find('"') {
                return rest[..end].into();
            }
        }
    }
    local.rsplit('.').next().unwrap_or(local).into()
}
pub fn dependency_source(dependency: &Dependency) -> Option<(String, String)> {
    if dependency.source == "unknown" || dependency.source.starts_with("Placeholder") {
        return None;
    }
    let parts: Vec<_> = dependency.source.split('.').collect();
    if parts.len() >= 3 && matches!(parts[1], "interface" | "graph_call") {
        Some((
            parts[..3].join("."),
            dependency.source_output.clone().unwrap_or_else(|| {
                parts
                    .get(3)
                    .map(|part| (*part).into())
                    .unwrap_or_else(|| field(dependency.local_name.as_deref()))
            }),
        ))
    } else {
        Some((
            dependency.source.clone(),
            dependency
                .source_output
                .clone()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| field(dependency.local_name.as_deref())),
        ))
    }
}
fn input_devices(
    port: &str,
    dependencies: &[Dependency],
) -> CompileResult<IndexMap<String, String>> {
    let mut devices = IndexMap::<String, String>::new();
    for dependency in dependencies {
        let key = field(dependency.local_name.as_deref());
        if !matches!(dependency.device.as_str(), "auto" | "cpu" | "accelerator") {
            return Err(CompileError::Graph(format!(
                "{port} field {key:?} has invalid device {:?}; expected 'auto', 'cpu' or 'accelerator'",
                dependency.device
            )));
        }
        if let Some(previous) = devices.get(&key) {
            if previous != &dependency.device {
                return Err(CompileError::Graph(format!(
                    "{port} field {key:?} has conflicting input devices: {previous:?} and {:?}",
                    dependency.device
                )));
            }
        }
        devices.insert(key, dependency.device.clone());
    }
    Ok(devices)
}

fn integer_term(number: &Number) -> CompileResult<CountTerm> {
    let value = number.to_string();
    if value.starts_with('-') {
        return Err(CompileError::Graph(format!(
            "activate_by_count threshold must be >= 0, got {value}"
        )));
    }
    if !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(CompileError::Graph(format!(
            "dynamic activate_by_count value has no field identity: {value}"
        )));
    }
    Ok(value
        .parse::<u64>()
        .map(CountTerm::Static)
        .unwrap_or_else(|_| CountTerm::BigStatic(value)))
}
fn add_decimal(left: &str, right: &str) -> String {
    let mut output = Vec::with_capacity(left.len().max(right.len()) + 1);
    let mut l = left.bytes().rev();
    let mut r = right.bytes().rev();
    let mut carry = 0u8;
    loop {
        let a = l.next();
        let b = r.next();
        if a.is_none() && b.is_none() && carry == 0 {
            break;
        }
        let sum = a.map(|value| value - b'0').unwrap_or(0)
            + b.map(|value| value - b'0').unwrap_or(0)
            + carry;
        output.push(b'0' + sum % 10);
        carry = sum / 10;
    }
    output.reverse();
    String::from_utf8(output).expect("decimal digits")
}
fn threshold_identity(value: &Value) -> CompileResult<CountThreshold> {
    match value {
        Value::Array(items) => {
            let mut terms = Vec::new();
            for item in items {
                terms.extend(threshold_identity(item)?.into_terms());
            }
            if terms
                .iter()
                .all(|term| !matches!(term, CountTerm::Dynamic(_)))
            {
                let mut total = "0".to_string();
                for term in terms {
                    let value = match term {
                        CountTerm::Static(value) => value.to_string(),
                        CountTerm::BigStatic(value) => value,
                        CountTerm::Dynamic(_) => unreachable!(),
                    };
                    total = add_decimal(&total, &value);
                }
                return Ok(total
                    .parse::<u64>()
                    .map(CountThreshold::Static)
                    .unwrap_or_else(|_| CountThreshold::BigStatic(total)));
            }
            Ok(CountThreshold::Sum(terms))
        }
        Value::Number(number) => Ok(match integer_term(number)? {
            CountTerm::Static(value) => CountThreshold::Static(value),
            CountTerm::BigStatic(value) => CountThreshold::BigStatic(value),
            CountTerm::Dynamic(_) => unreachable!(),
        }),
        Value::Object(values) => {
            let name = values
                .get("local_name")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .or_else(|| {
                    values
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                });
            name.map(|name| CountThreshold::Dynamic(field(Some(name))))
                .ok_or_else(|| {
                    CompileError::Graph(format!(
                        "dynamic activate_by_count value has no field identity: {value}"
                    ))
                })
        }
        _ => Err(CompileError::Graph(format!(
            "dynamic activate_by_count value has no field identity: {value}"
        ))),
    }
}
fn abc_thresholds(node: &Node) -> CompileResult<IndexMap<String, CountThreshold>> {
    let mut normalized = IndexMap::new();
    for (key, value) in &node.activate_by_count {
        normalized.insert(field(Some(key)), threshold_identity(value)?);
    }
    let input_fields: BTreeSet<_> = node
        .inputs_or
        .iter()
        .flatten()
        .map(|dependency| field(dependency.local_name.as_deref()))
        .collect();
    let unknown: Vec<_> = normalized
        .keys()
        .filter(|key| !input_fields.contains(*key))
        .collect();
    if !unknown.is_empty() {
        return Err(CompileError::Graph(format!(
            "{} activate_by_count trigger fields are not present in inputs_or: [{}]",
            node.full_name(),
            unknown
                .iter()
                .map(|value| python_string_repr(value))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    Ok(normalized)
}

fn python_string_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut result = String::new();
    result.push(quote);
    for character in value.chars() {
        match character {
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            value if value == quote => {
                result.push('\\');
                result.push(value);
            }
            value if value.is_control() => {
                let code = value as u32;
                if code <= 255 {
                    result.push_str(&format!("\\x{code:02x}"));
                } else if code <= 65535 {
                    result.push_str(&format!("\\u{code:04x}"));
                } else {
                    result.push_str(&format!("\\U{code:08x}"));
                }
            }
            value => result.push(value),
        }
    }
    result.push(quote);
    result
}

/// Iterative Tarjan has the Python implementation's sorted traversal and SCC
/// numbering, without a call-stack limit for large graphs.
fn tarjan(
    nodes: &IndexMap<String, &Node>,
    successors: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<BTreeSet<String>> {
    let names: Vec<_> = nodes
        .keys()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let node_index: BTreeMap<_, _> = names
        .iter()
        .enumerate()
        .map(|(index, name)| (name.clone(), index))
        .collect();
    let adjacency: Vec<Vec<usize>> = names
        .iter()
        .map(|name| {
            successors
                .get(name)
                .into_iter()
                .flatten()
                .map(|child| node_index[child])
                .collect()
        })
        .collect();
    let mut indices = vec![None; names.len()];
    let mut low = vec![0; names.len()];
    let mut on_stack = vec![false; names.len()];
    let mut counter = 0;
    let mut stack = Vec::new();
    let mut result = Vec::new();
    for root in 0..names.len() {
        if indices[root].is_some() {
            continue;
        }
        indices[root] = Some(counter);
        low[root] = counter;
        counter += 1;
        stack.push(root);
        on_stack[root] = true;
        let mut frames = vec![(root, 0)];
        while let Some((node, position)) = frames.last_mut() {
            if *position < adjacency[*node].len() {
                let child = adjacency[*node][*position];
                *position += 1;
                if indices[child].is_none() {
                    indices[child] = Some(counter);
                    low[child] = counter;
                    counter += 1;
                    stack.push(child);
                    on_stack[child] = true;
                    frames.push((child, 0));
                } else if on_stack[child] {
                    low[*node] = low[*node].min(indices[child].unwrap());
                }
            } else {
                let (node, _) = frames.pop().unwrap();
                if low[node] == indices[node].unwrap() {
                    let mut component = BTreeSet::new();
                    loop {
                        let member = stack.pop().unwrap();
                        on_stack[member] = false;
                        component.insert(names[member].clone());
                        if member == node {
                            break;
                        }
                    }
                    result.push(component);
                }
                if let Some((parent, _)) = frames.last() {
                    low[*parent] = low[*parent].min(low[node]);
                }
            }
        }
    }
    result
}
/// Direction is parameter-specific and relative to an interface occurrence.
/// A target role is cold only when ALL of its consuming occurrences are strict
/// ancestors. Parameter feedback cycles, descendants and unknown
/// subscribers retain highest-tier ingress. Role names are only graph keys.
impl CompiledGraph {
    /// Return the resolved explicit `{ upstream, downstream, peers }` subscription
    /// relations for `(node, parameter)`.
    ///
    /// Priority:
    /// 1. Explicit `topology[role]` authored on `GlobalParameters(..., topology=...)`
    ///    when present for this node's role.
    /// 2. Graph-derived relations from `parameter_preload_directions(node, parameter)`.
    pub fn parameter_subscription_relations(
        &self,
        node: &str,
        parameter: &str,
    ) -> super::collection::RoleSubscriptionRelations {
        let current_role = self
            .interface_nodes
            .get(node)
            .or_else(|| self.graph_call_nodes.get(node))
            .map(|n| n.role.as_str());
        if let Some(role) = current_role {
            if let Some(explicit) = self
                .parameter_declared_topology
                .get(parameter)
                .and_then(|by_role| by_role.get(role))
            {
                return explicit.clone();
            }
        }
        let mut relations = super::collection::RoleSubscriptionRelations::default();
        for (role, dir) in self.parameter_preload_directions(node, parameter) {
            if current_role == Some(role.as_str()) {
                continue;
            }
            match dir.as_str() {
                "forward" => {
                    relations.downstream.insert(role);
                }
                "reverse" => {
                    relations.upstream.insert(role);
                }
                _ => {
                    relations.peers.insert(role);
                }
            }
        }
        relations
    }

    /// Classify each subscribing role's parameter direction relative to `node`:
    /// - `"reverse"` when ALL consuming occurrences of `role` are strict
    ///   ancestors (upstream feedback / cold tier, never staged/layerwise).
    /// - `"forward"` when at least one consuming occurrence of `role` is a
    ///   strict descendant (downstream handoff, eligible for staged/layerwise).
    /// - `"peer"` for in-SCC cyclic peers, self-role, or non-causal siblings /
    ///   unresolved roles (never eligible for staged/layerwise transfer).
    ///
    /// Placement (`parameter_preload_placements`) distinguishes causal peers
    /// (same-role self, cyclic parameter feedback, or unresolved external
    /// subscribers -> `"highest"`) from non-causal disjoint siblings that have
    /// no upstream/downstream path with `node` (e.g. parallel branches like
    /// long-prefill vs short-prefill -> `"below_l1"` cold CPU/L2 preload so
    /// they warm the next turn without pinning GPU L1 capacity in the current
    /// turn).
    pub fn parameter_preload_directions(&self,node:&str,parameter:&str)->BTreeMap<String,String> {
        let Some(roles)=self.parameter_subscriber_roles.get(parameter) else {return BTreeMap::new()};
        let current_role=self.interface_nodes.get(node).or_else(||self.graph_call_nodes.get(node)).map(|n|n.role.as_str());
        if let Some(role) = current_role {
            if let Some(explicit) = self
                .parameter_declared_topology
                .get(parameter)
                .and_then(|by_role| by_role.get(role))
            {
                let mut out = BTreeMap::new();
                for r in &explicit.downstream {
                    out.insert(r.clone(), "forward".into());
                }
                for r in &explicit.upstream {
                    out.entry(r.clone()).or_insert_with(|| "reverse".into());
                }
                for r in &explicit.peers {
                    out.entry(r.clone()).or_insert_with(|| "peer".into());
                }
                return out;
            }
        }
        let current=self.component_of.get(node).copied();
        let ancestors=current.map(|c|reachable(c,&self.condensation_predecessors)).unwrap_or_default();
        let consumers=self.interface_nodes.iter().chain(self.graph_call_nodes.iter())
            .filter(|(_,n)|n.global_parameters.iter().any(|p|p.get("name").and_then(Value::as_str)==Some(parameter)))
            .collect::<BTreeMap<_,_>>();
        // A whole-graph SCC can be closed by an unrelated parameter. Within
        // that SCC infer feedback only along edges whose two endpoints declare
        // this parameter. No read/write direction is guessed from role names.
        let parameter_reachable=|start:&str| {
            let mut seen=BTreeSet::new();let mut todo=vec![start.to_owned()];
            while let Some(key)=todo.pop() {
                if !seen.insert(key.clone()) {continue;}
                for edge in self.edges_out_of.get(&key).into_iter().flatten() {
                    if edge.signal_kind==DATA_FORWARD && consumers.contains_key(&edge.source_node)
                        && consumers.contains_key(&edge.target_port.node_key) {todo.push(edge.target_port.node_key.clone());}
                }
            }
            seen
        };
        let descendants=parameter_reachable(node);
        roles.iter().map(|role| {
            let nodes=consumers.iter().filter(|(_,n)|&n.role==role).map(|(key,_)|key.as_str()).collect::<Vec<_>>();
            let upstream=!nodes.is_empty() && nodes.iter().all(|key| {
                let target=self.component_of.get(*key).copied();
                if target!=current {target.is_some_and(|c|ancestors.contains(&c))}
                else {*key!=node && parameter_reachable(key).contains(node) && !descendants.contains(*key)}
            });
            if upstream {
                return (role.clone(),"reverse".into());
            }
            let downstream=!nodes.is_empty()
                && current_role!=Some(role.as_str())
                && nodes.iter().any(|key| {
                    if *key==node {return false;}
                    let target=self.component_of.get(*key).copied();
                    if target!=current {
                        let target_ancestors=target.map(|c|reachable(c,&self.condensation_predecessors)).unwrap_or_default();
                        current.is_some_and(|c|target_ancestors.contains(&c))
                    } else {
                        descendants.contains(*key) && !parameter_reachable(key).contains(node)
                    }
                });
            (role.clone(),if downstream {"forward"} else {"peer"}.into())
        }).collect()
    }

    pub fn parameter_preload_placements(&self,node:&str,parameter:&str)->BTreeMap<String,String> {
        let directions = self.parameter_preload_directions(node, parameter);
        if directions.is_empty() {
            return BTreeMap::new();
        }
        let current = self.component_of.get(node).copied();
        let consumers = self.interface_nodes.iter().chain(self.graph_call_nodes.iter())
            .filter(|(_, n)| n.global_parameters.iter().any(|p| p.get("name").and_then(Value::as_str) == Some(parameter)))
            .collect::<BTreeMap<_, _>>();
        let parameter_reachable = |start: &str| {
            let mut seen = BTreeSet::new();
            let mut todo = vec![start.to_owned()];
            while let Some(key) = todo.pop() {
                if !seen.insert(key.clone()) {
                    continue;
                }
                for edge in self.edges_out_of.get(&key).into_iter().flatten() {
                    if edge.signal_kind == DATA_FORWARD
                        && consumers.contains_key(&edge.source_node)
                        && consumers.contains_key(&edge.target_port.node_key)
                    {
                        todo.push(edge.target_port.node_key.clone());
                    }
                }
            }
            seen
        };
        let descendants = parameter_reachable(node);
        let current_role = self.interface_nodes.get(node)
            .or_else(|| self.graph_call_nodes.get(node))
            .map(|n| n.role.as_str());
        directions
            .into_iter()
            .map(|(role, direction)| {
                let placement = if direction == "reverse" {
                    "below_l1"
                } else if direction == "forward" || current_role == Some(role.as_str()) {
                    "highest"
                } else {
                    let nodes = consumers.iter()
                        .filter(|(_, n)| &n.role == &role)
                        .map(|(key, _)| key.as_str())
                        .collect::<Vec<_>>();
                    if nodes.is_empty() {
                        "highest"
                    } else {
                        let cyclic_peer = nodes.iter().any(|key| {
                            let target = self.component_of.get(*key).copied();
                            target == current
                                && descendants.contains(*key)
                                && parameter_reachable(key).contains(node)
                        });
                        if cyclic_peer { "highest" } else { "below_l1" }
                    }
                };
                (role, placement.into())
            })
            .collect()
    }
}

fn reachable(start: usize, successors: &BTreeMap<usize, BTreeSet<usize>>) -> BTreeSet<usize> {
    let mut seen = BTreeSet::from([start]);
    let mut todo = vec![start];
    while let Some(current) = todo.pop() {
        for child in successors.get(&current).into_iter().flatten() {
            if seen.insert(*child) {
                todo.push(*child);
            }
        }
    }
    seen
}
fn dominators(
    count: usize,
    predecessors: &BTreeMap<usize, BTreeSet<usize>>,
    roots: &BTreeSet<usize>,
) -> BTreeMap<i64, BTreeSet<i64>> {
    let universe: BTreeSet<_> = (-1..count as i64).collect();
    let mut dom = BTreeMap::from([(-1, BTreeSet::from([-1]))]);
    for component in 0..count {
        dom.insert(
            component as i64,
            if roots.contains(&component) {
                BTreeSet::from([-1, component as i64])
            } else {
                universe.clone()
            },
        );
    }
    loop {
        let mut changed = false;
        for component in 0..count {
            let mut preds: BTreeSet<_> = predecessors[&component]
                .iter()
                .map(|value| *value as i64)
                .collect();
            if roots.contains(&component) || preds.is_empty() {
                preds.insert(-1);
            }
            let mut intersection = universe.clone();
            for pred in preds {
                intersection.retain(|value| dom[&pred].contains(value));
            }
            intersection.insert(component as i64);
            if intersection != dom[&(component as i64)] {
                dom.insert(component as i64, intersection);
                changed = true;
            }
        }
        if !changed {
            return dom;
        }
    }
}
fn common_dominators(providers: &[usize], dom: &BTreeMap<i64, BTreeSet<i64>>) -> BTreeSet<i64> {
    let mut common = dom[&(providers[0] as i64)].clone();
    for provider in &providers[1..] {
        common.retain(|value| dom[&(*provider as i64)].contains(value));
    }
    common
}
fn nearest_common_dominator(
    providers: &[usize],
    dom: &BTreeMap<i64, BTreeSet<i64>>,
) -> CompileResult<usize> {
    let mut common = common_dominators(providers, dom);
    common.remove(&-1);
    if common.is_empty() {
        return Err(CompileError::AmbiguousJoinScope(
            "providers only share the virtual graph root".into(),
        ));
    }
    let closest: Vec<_> = common
        .iter()
        .filter(|candidate| common.is_subset(&dom[candidate]))
        .collect();
    if closest.len() != 1 {
        return Err(CompileError::AmbiguousJoinScope(format!(
            "common dominators have no unique closest member: {common:?}"
        )));
    }
    Ok(*closest[0] as usize)
}

#[derive(Clone)]
struct RawGroup {
    dependencies: Vec<Dependency>,
    source_groups: Vec<String>,
}

/// Routing fields must exist in every alternative, before alternatives are
/// merged by activate_by_count. Use the declared local (renamed) input name.
pub(super) fn validate_input_routing(node_key: &str, node: &Node) -> CompileResult<()> {
    let Some(info) = &node.load_balance else { return Ok(()); };
    let Some(value) = info.details.get("input_key_name").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    if info.name != "KeyedLoadBalance" {
        return Err(CompileError::Graph(format!("{node_key}: input_key_name requires KeyedLoadBalance")));
    }
    if info.details.get("keep_sequential_order").is_some_and(python_truthy) {
        return Err(CompileError::Graph(format!(
            "{node_key}: input affinity cannot preserve session-wide sequential order across replicas; use session affinity or unordered input affinity"
        )));
    }
    let key = value.as_str().filter(|s| !s.trim().is_empty()).ok_or_else(||
        CompileError::Graph(format!("{node_key}: input_key_name must be a nonempty string")))?;
    if node.inputs_or.is_empty() {
        return Err(CompileError::Graph(format!("{node_key}: routing input {key:?} has no inputs_or branch")));
    }
    for (index, inputs) in node.inputs_or.iter().enumerate() {
        if !inputs.iter().any(|dep| field(dep.local_name.as_deref()) == key) {
            return Err(CompileError::Graph(format!(
                "{node_key}: inputs_or[{index}] is missing routing input {key:?}; every branch must contain it"
            )));
        }
    }
    Ok(())
}

pub fn compile_graph(graph: &StructuredGraph) -> CompileResult<CompiledGraph> {
    let nodes = graph.nodes();
    let mut ports = IndexMap::new();
    let mut raw_groups = IndexMap::<PortKey, RawGroup>::new();
    let mut edges = IndexMap::new();
    let mut edges_into = IndexMap::<PortKey, Vec<DataEdge>>::new();
    let mut edges_out_of = IndexMap::<String, Vec<DataEdge>>::new();
    let mut external_roots: BTreeSet<_> = graph.graph_call_nodes.keys().cloned().collect();
    let mut gc_sink_kinds = IndexMap::new();
    let mut input_device_maps = IndexMap::new();
    for (node_key, node) in &nodes {
        validate_input_routing(node_key, node)?;
        let abc = !node.activate_by_count.is_empty();
        let source_groups: Vec<_> = (0..node.inputs_or.len())
            .map(|index| format!("input_{index}"))
            .collect();
        if abc {
            for (group, dependencies) in source_groups.iter().zip(&node.inputs_or) {
                input_device_maps.insert(
                    (node_key.clone(), group.clone()),
                    input_devices(&format!("{node_key}#{group}"), dependencies)?,
                );
            }
        }
        let mut node_groups: Vec<(String, Vec<Dependency>, &str)> = if abc {
            vec![(
                ABC_MERGE_GROUP.into(),
                node.inputs_or.iter().flatten().cloned().collect(),
                DATA_FORWARD,
            )]
        } else {
            node.inputs_or
                .iter()
                .enumerate()
                .map(|(index, dependencies)| {
                    (format!("input_{index}"), dependencies.clone(), DATA_FORWARD)
                })
                .collect()
        };
        node_groups.extend(
            node.wait_outputs_or
                .iter()
                .enumerate()
                .map(|(index, dependencies)| {
                    (format!("wait_{index}"), dependencies.clone(), GC_WAIT)
                }),
        );
        node_groups.extend(
            node.finish_flags_or
                .iter()
                .enumerate()
                .map(|(index, dependencies)| {
                    (format!("finish_{index}"), dependencies.clone(), GC_FINISH)
                }),
        );
        for (group, dependencies, signal) in node_groups {
            let key = (node_key.clone(), group.clone());
            let port = ActivationPort {
                node_key: node_key.clone(),
                group_id: group.clone(),
                signal_kind: signal.into(),
            };
            ports.insert(key.clone(), port.clone());
            raw_groups.insert(
                key.clone(),
                RawGroup {
                    dependencies: dependencies.clone(),
                    source_groups: if group == ABC_MERGE_GROUP {
                        source_groups.clone()
                    } else {
                        vec![group.clone()]
                    },
                },
            );
            if signal == GC_WAIT {
                gc_sink_kinds.insert(key.clone(), "wait".into());
            }
            if signal == GC_FINISH {
                gc_sink_kinds.insert(key.clone(), "finish".into());
            }
            let devices = if group == ABC_MERGE_GROUP {
                IndexMap::new()
            } else {
                input_devices(&port.key(), &dependencies)?
            };
            for (ordinal, dependency) in dependencies.iter().enumerate() {
                let target_field = field(dependency.local_name.as_deref());
                let Some((source_node, source_field)) = dependency_source(dependency) else {
                    external_roots.insert(node_key.clone());
                    continue;
                };
                if !nodes.contains_key(&source_node) {
                    return Err(CompileError::Graph(format!(
                        "{} field {target_field:?} references unknown producer {source_node:?}",
                        port.key()
                    )));
                }
                let edge_id = format!(
                    "{source_node}->{}:{source_field}->{target_field}:{ordinal}",
                    port.key()
                );
                let edge = DataEdge {
                    edge_id: edge_id.clone(),
                    source_node: source_node.clone(),
                    target_port: port.clone(),
                    field_mapping: FieldMapping {
                        source_field,
                        target_field,
                    },
                    signal_kind: signal.into(),
                };
                edges.insert(edge_id, edge.clone());
                edges_into
                    .entry(key.clone())
                    .or_default()
                    .push(edge.clone());
                edges_out_of.entry(source_node).or_default().push(edge);
            }
            if group != ABC_MERGE_GROUP {
                input_device_maps.insert(key, devices);
            }
        }
    }
    // Result-plane feedback does not participate in occurrence topology.
    let mut successors = BTreeMap::<String, BTreeSet<String>>::new();
    for edge in edges.values() {
        if edge.signal_kind == DATA_FORWARD {
            successors
                .entry(edge.source_node.clone())
                .or_default()
                .insert(edge.target_port.node_key.clone());
        }
    }
    let sccs = tarjan(&nodes, &successors);
    let component_of: IndexMap<_, _> = sccs
        .iter()
        .enumerate()
        .flat_map(|(index, members)| members.iter().map(move |member| (member.clone(), index)))
        .collect();
    let mut condensation_successors: BTreeMap<_, _> = (0..sccs.len())
        .map(|index| (index, BTreeSet::new()))
        .collect();
    let mut condensation_predecessors = condensation_successors.clone();
    let mut self_loops = BTreeSet::new();
    for (source, children) in &successors {
        for target in children {
            let from = component_of[source];
            let to = component_of[target];
            if source == target {
                self_loops.insert(source.clone());
            }
            if from != to {
                condensation_successors.get_mut(&from).unwrap().insert(to);
                condensation_predecessors.get_mut(&to).unwrap().insert(from);
            }
        }
    }
    let root_components: BTreeSet<_> = external_roots
        .iter()
        .map(|node| component_of[node])
        .collect();
    for (index, component) in sccs.iter().enumerate() {
        if (component.len() > 1 || component.iter().any(|node| self_loops.contains(node)))
            && condensation_predecessors[&index].is_empty()
            && !root_components.contains(&index)
        {
            return Err(CompileError::DeadStronglyConnectedComponent(format!("cyclic component has no graph-call/external root and can never be activated: nodes={component:?}")));
        }
    }
    let mut dominator_roots = root_components.clone();
    dominator_roots.extend(
        condensation_predecessors
            .iter()
            .filter(|(_, predecessors)| predecessors.is_empty())
            .map(|(index, _)| *index),
    );
    let dom = dominators(sccs.len(), &condensation_predecessors, &dominator_roots);
    let mut preliminary = IndexMap::new();
    for (key, raw) in &raw_groups {
        let node = nodes[&key.0];
        let port = ports[key].clone();
        let required_fields: BTreeSet<_> = raw
            .dependencies
            .iter()
            .map(|dependency| field(dependency.local_name.as_deref()))
            .collect();
        let mut mappings_by_source = BTreeMap::<String, Vec<FieldMapping>>::new();
        for edge in edges_into.get(key).into_iter().flatten() {
            let mappings = mappings_by_source
                .entry(edge.source_node.clone())
                .or_default();
            if !mappings.contains(&edge.field_mapping) {
                mappings.push(edge.field_mapping.clone());
            }
        }
        let kind = if key.1 == ABC_MERGE_GROUP {
            GroupKind::Abc
        } else if mappings_by_source.is_empty()
            || mappings_by_source.values().any(|mappings| {
                required_fields.is_subset(
                    &mappings
                        .iter()
                        .map(|mapping| mapping.target_field.clone())
                        .collect(),
                )
            })
        {
            GroupKind::Direct
        } else {
            GroupKind::PrefixJoin
        };
        let mut slots = Vec::new();
        if kind == GroupKind::Abc {
            for (index, source_group) in raw.source_groups.iter().enumerate() {
                let mut by_source = BTreeMap::<String, Vec<FieldMapping>>::new();
                for dependency in &node.inputs_or[index] {
                    let Some((source, source_field)) = dependency_source(dependency) else {
                        continue;
                    };
                    let mapping = FieldMapping {
                        source_field,
                        target_field: field(dependency.local_name.as_deref()),
                    };
                    let mappings = by_source.entry(source).or_default();
                    if !mappings.contains(&mapping) {
                        mappings.push(mapping);
                    }
                }
                for (source, fields) in by_source {
                    slots.push(SlotPlan {
                        slot_id: format!("SLOT::{}::{source_group}::via::{source}", port.key()),
                        source_node: source,
                        source_group: source_group.clone(),
                        fields,
                        route_matcher: None,
                        target_slice: BTreeSet::new(),
                    });
                }
            }
        } else {
            for (source, fields) in mappings_by_source {
                slots.push(SlotPlan {
                    slot_id: format!("SLOT::{}::via::{source}", port.key()),
                    source_node: source,
                    source_group: key.1.clone(),
                    fields,
                    route_matcher: None,
                    target_slice: BTreeSet::new(),
                });
            }
        }
        let count_thresholds = if kind == GroupKind::Abc {
            abc_thresholds(node)?
        } else {
            IndexMap::new()
        };
        let abc_facets = if kind == GroupKind::Abc {
            raw.source_groups
                .iter()
                .enumerate()
                .map(|(index, group)| {
                    let required_fields: BTreeSet<_> = node.inputs_or[index]
                        .iter()
                        .map(|dependency| field(dependency.local_name.as_deref()))
                        .collect();
                    let trigger_fields = required_fields
                        .iter()
                        .filter(|field| count_thresholds.contains_key(*field))
                        .cloned()
                        .collect();
                    ABCFacetPlan {
                        group_id: group.clone(),
                        required_fields,
                        trigger_fields,
                        slot_ids: slots
                            .iter()
                            .filter(|slot| &slot.source_group == group)
                            .map(|slot| slot.slot_id.clone())
                            .collect(),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        preliminary.insert(
            key.clone(),
            GroupPlan {
                port,
                kind,
                required_fields,
                slots,
                join_scope: None,
                count_thresholds,
                source_groups: raw.source_groups.clone(),
                order_lane_id: None,
                order_expected_groups: Vec::new(),
                abc_facets,
                abc_occurrence_anchor: None,
            },
        );
    }
    let abc_nodes: BTreeSet<_> = preliminary
        .iter()
        .filter(|((_, group), plan)| group == ABC_MERGE_GROUP && plan.kind == GroupKind::Abc)
        .map(|((node, _), _)| node.clone())
        .collect();
    let mut groups = IndexMap::new();
    for (key, mut plan) in preliminary {
        if plan.kind == GroupKind::Abc {
            let count_scope = match nodes[&key.0].config.get("count_scope") {
                None => "graph",
                Some(Value::String(value)) => value.as_str(),
                Some(_) => return Err(CompileError::AmbiguousJoinScope("count_scope must be a string: graph or activation".into())),
            };
            match count_scope {
                "graph" => {},
                "activation" => {
                    let providers: Vec<_> = plan.slots.iter().map(|slot| component_of[&slot.source_node]).collect();
                    let anchor = nearest_common_dominator(&providers, &dom)?;
                    if sccs[anchor].len() != 1 || sccs[anchor].iter().any(|node| self_loops.contains(node)) {
                        return Err(CompileError::AmbiguousJoinScope("count_scope activation requires an acyclic common provider ancestor".into()));
                    }
                    plan.abc_occurrence_anchor = sccs[anchor].iter().next().cloned();
                },
                _ => return Err(CompileError::AmbiguousJoinScope("count_scope must be graph or activation".into())),
            }
        }
        if plan.kind == GroupKind::PrefixJoin {
            let providers: Vec<_> = plan
                .slots
                .iter()
                .map(|slot| slot.source_node.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let provider_components: Vec<_> = providers
                .iter()
                .map(|provider| component_of[provider])
                .collect();
            let mut anchor_component_id = nearest_common_dominator(&provider_components, &dom)
                .map_err(|error| {
                    CompileError::AmbiguousJoinScope(format!(
                        "cannot infer occurrence root for {}; providers={providers:?}: {error}",
                        plan.port.key()
                    ))
                })?;
            let cyclic = sccs[anchor_component_id].len() > 1
                || sccs[anchor_component_id]
                    .iter()
                    .any(|node| self_loops.contains(node));
            if cyclic {
                if plan.port.signal_kind == DATA_FORWARD {
                    return Err(CompileError::AmbiguousJoinScope(format!("cannot infer a unique token anchor for {}; providers={providers:?}; nearest common dominator is cyclic component {:?}", plan.port.key(), sccs[anchor_component_id])));
                }
                let singleton_common: BTreeSet<_> = common_dominators(&provider_components, &dom)
                    .into_iter()
                    .filter(|index| *index != -1 && sccs[*index as usize].len() == 1)
                    .collect();
                let closest: Vec<_> = singleton_common
                    .iter()
                    .filter(|index| singleton_common.is_subset(&dom[index]))
                    .collect();
                if closest.len() != 1 {
                    return Err(CompileError::AmbiguousJoinScope(format!("cannot infer a unique token anchor for {}; nearest common dominator is cyclic component {:?} and no unique singleton loop-entry dominator exists", plan.port.key(), sccs[anchor_component_id])));
                }
                anchor_component_id = *closest[0] as usize;
            }
            let anchor_component = sccs[anchor_component_id].clone();
            let anchor = anchor_component
                .iter()
                .next()
                .expect("nonempty SCC")
                .clone();
            let anchor_group = if ports.contains_key(&(anchor.clone(), ABC_MERGE_GROUP.into())) {
                ABC_MERGE_GROUP.into()
            } else {
                let candidates: Vec<_> = ports
                    .keys()
                    .filter(|(node, group)| node == &anchor && group.starts_with("input_"))
                    .map(|(_, group)| group.clone())
                    .collect();
                if candidates.len() == 1 {
                    candidates[0].clone()
                } else {
                    "*".into()
                }
            };
            let anchor_port = ActivationPort::new(&anchor, anchor_group);
            let from_anchor = reachable(anchor_component_id, &condensation_successors);
            let mut slot_matchers = IndexMap::new();
            for slot in &mut plan.slots {
                let to_provider =
                    reachable(component_of[&slot.source_node], &condensation_predecessors);
                let target_slice: BTreeSet<_> = from_anchor
                    .intersection(&to_provider)
                    .flat_map(|index| sccs[*index].iter().cloned())
                    .collect();
                let risky: Vec<_> = abc_nodes
                    .iter()
                    .filter(|node| *node != &anchor && target_slice.contains(*node))
                    .collect();
                if !risky.is_empty() {
                    return Err(CompileError::FoldedPathAnchor(format!("ABC path folding can erase anchor {anchor:?} required by {} slot {}; ABC nodes on target slice={risky:?}", plan.port.key(), slot.slot_id)));
                }
                let matcher = RouteMatcher {
                    anchor_node: anchor.clone(),
                    provider_node: slot.source_node.clone(),
                    target_slice: target_slice.clone(),
                };
                slot_matchers.insert(slot.slot_id.clone(), matcher.clone());
                slot.route_matcher = Some(matcher);
                slot.target_slice = target_slice;
            }
            plan.join_scope = Some(JoinScope {
                sink_port: plan.port.clone(),
                anchor_port,
                anchor_component,
                slot_matchers,
            });
        }
        groups.insert(key, plan);
    }
    let mut input_name_maps = IndexMap::new();
    let mut output_name_maps = IndexMap::new();
    let mut name_map_pair_maps = IndexMap::new();
    let mut passthrough = IndexMap::new();
    let mut config = IndexMap::new();
    let mut batching = IndexMap::new();
    let mut slb_nodes = BTreeSet::new();
    for (key, node) in &nodes {
        if !node.input_name_map.is_empty() {
            input_name_maps.insert(key.clone(), node.input_name_map.clone());
        }
        if !node.output_name_map.is_empty() {
            output_name_maps.insert(key.clone(), node.output_name_map.clone());
        }
        if !node.name_map_pairs.is_empty() {
            name_map_pair_maps.insert(key.clone(), node.name_map_pairs.clone());
        }
        if !node.passthrough_keys.is_empty() {
            passthrough.insert(key.clone(), node.passthrough_keys.clone());
        }
        if !node.config.is_empty() {
            config.insert(key.clone(), node.config.clone());
        }
        if let Some(strategy) = &node.batching_strategy {
            if !strategy.name.is_empty() {
                batching.insert(
                    key.clone(),
                    strategy.name.rsplit('.').next().unwrap().into(),
                );
            }
        }
        if node
            .load_balance
            .as_ref()
            .and_then(|lb| lb.details.get("keep_sequential_order"))
            .map(python_truthy)
            .unwrap_or(false)
        {
            slb_nodes.insert(key.clone());
        }
    }
    let mut logical_groups = BTreeMap::<(String, String), Vec<String>>::new();
    for plan in groups.values() {
        if plan.kind == GroupKind::PrefixJoin && slb_nodes.contains(&plan.port.node_key) {
            if let Some(scope) = &plan.join_scope {
                logical_groups
                    .entry((
                        plan.port.node_key.clone(),
                        scope.anchor_port.node_key.clone(),
                    ))
                    .or_default()
                    .push(plan.port.group_id.clone());
            }
        }
    }
    for values in logical_groups.values_mut() {
        values.sort();
    }
    for plan in groups.values_mut() {
        if plan.kind == GroupKind::PrefixJoin && slb_nodes.contains(&plan.port.node_key) {
            if let Some(scope) = &plan.join_scope {
                let sink = &plan.port.node_key;
                let anchor = &scope.anchor_port.node_key;
                plan.order_lane_id = Some(format!("PREFIX::{anchor}->{sink}"));
                plan.order_expected_groups =
                    logical_groups[&(sink.clone(), anchor.clone())].clone();
            }
        }
    }
    Ok(CompiledGraph {
        parameter_subscriber_roles:super::collection::parameter_subscriber_roles(graph)?,
        parameter_declared_topology:super::collection::parameter_declared_topology(graph)?,
        interface_nodes: graph.interface_nodes.clone(),
        graph_call_nodes: graph.graph_call_nodes.clone(),
        ports,
        groups,
        edges,
        edges_into,
        edges_out_of,
        sccs,
        component_of,
        condensation_successors,
        condensation_predecessors,
        input_name_maps,
        input_device_maps,
        output_name_maps,
        name_map_pair_maps,
        passthrough,
        config,
        batching,
        slb_nodes,
        gc_sink_kinds,
    })
}

use crate::support::value::python_truthy;

pub fn validate_static_plan(plan: &CompiledGraph) -> Vec<String> {
    let mut errors = Vec::new();
    let nodes = plan.nodes();
    for ((node, group_id), group) in &plan.groups {
        if &group.port.node_key != node || &group.port.group_id != group_id {
            errors.push(format!(
                "group ({node:?}, {group_id:?}) has mismatched activation port"
            ));
        }
        if plan.ports.get(&(node.clone(), group_id.clone())) != Some(&group.port) {
            errors.push(format!(
                "group {:?} has no matching compiled port",
                group.port.key()
            ));
        }
        let mut seen_slots = BTreeSet::new();
        for slot in &group.slots {
            if !seen_slots.insert(slot.slot_id.clone()) {
                errors.push(format!(
                    "group {:?} has duplicate slot {:?}",
                    group.port.key(),
                    slot.slot_id
                ));
            }
            if !nodes.contains(&slot.source_node) {
                errors.push(format!(
                    "group {:?} slot {:?} references unknown source {:?}",
                    group.port.key(),
                    slot.slot_id,
                    slot.source_node
                ));
            }
        }
        if group.kind == GroupKind::Abc {
            let facets: BTreeSet<_> = group
                .abc_facets
                .iter()
                .map(|facet| facet.group_id.clone())
                .collect();
            if facets != group.source_groups.iter().cloned().collect() {
                errors.push(format!(
                    "ABC group {:?} facet inventory does not match its original source groups",
                    group.port.key()
                ));
            }
            let mut trigger_fields = BTreeSet::new();
            for facet in &group.abc_facets {
                if !facet.trigger_fields.is_subset(&facet.required_fields) {
                    errors.push(format!(
                        "ABC facet {:?} has triggers outside its required fields",
                        facet.group_id
                    ));
                }
                if !facet.slot_ids.iter().all(|slot| seen_slots.contains(slot)) {
                    errors.push(format!(
                        "ABC facet {:?} references an unknown slot",
                        facet.group_id
                    ));
                }
                trigger_fields.extend(facet.trigger_fields.iter().cloned());
            }
            if trigger_fields != group.count_thresholds.keys().cloned().collect() {
                errors.push(format!(
                    "ABC group {:?} trigger ownership does not match its count thresholds",
                    group.port.key()
                ));
            }
        }
    }
    for (edge_id, edge) in &plan.edges {
        if !nodes.contains(&edge.source_node) {
            errors.push(format!(
                "edge {edge_id:?} references unknown source {:?}",
                edge.source_node
            ));
        }
        if !plan.groups.contains_key(&(
            edge.target_port.node_key.clone(),
            edge.target_port.group_id.clone(),
        )) {
            errors.push(format!(
                "edge {edge_id:?} references unknown target {:?}",
                edge.target_port.key()
            ));
        }
    }
    errors
}
