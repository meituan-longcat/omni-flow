//! Request-isolated causal lease DAG. A sealed holder resolves only after all
//! of its children resolve; neither arrival order nor activation EOS closes it.
use crate::protocol::ids::root_lease_id;
use crate::protocol::{LeaseSeal, RequestKey};
use crate::{Error, Result};
use ahash::{AHashMap, AHashSet};
use smallvec::SmallVec;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LeaseState {
    #[default]
    Open,
    Sealed,
    Resolved,
}
fn serialize_slice<S, const N: usize>(
    values: &SmallVec<[String; N]>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    use serde::Serialize;
    values.as_slice().serialize(serializer)
}

pub type RootKey = (RequestKey, String, String, String);
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct LeaseRecord {
    pub lease_id: String,
    pub request: Option<RequestKey>,
    pub scope_id: Option<String>,
    pub occurrence_key: Option<String>,
    pub slot_id: Option<String>,
    #[serde(serialize_with = "serialize_slice")]
    pub children: SmallVec<[String; 2]>,
    #[serde(serialize_with = "serialize_slice")]
    pub parents: SmallVec<[String; 1]>,
    pub seal: Option<LeaseSeal>,
    pub state: LeaseState,
    pub root_key: Option<RootKey>,
}

type OccSlots = SmallVec<[(String, String, String); 2]>;

#[derive(Default)]
pub struct LeaseRegistry {
    records: AHashMap<String, LeaseRecord>,
    request_ids: AHashMap<RequestKey, AHashSet<String>>,
    roots: AHashMap<RequestKey, AHashMap<String, OccSlots>>,
    root_ids: AHashMap<RequestKey, AHashMap<String, OccSlots>>,
    unresolved_count: usize,
}
impl LeaseRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn diagnostic_state(&self) -> serde_json::Value {
        let roots: Vec<(RootKey, &String)> = self
            .roots
            .iter()
            .flat_map(|(req, occs)| {
                occs.iter().flat_map(move |(occ, slots)| {
                    slots.iter().map(move |(scope, slot, id)| {
                        ((req.clone(), scope.clone(), occ.clone(), slot.clone()), id)
                    })
                })
            })
            .collect();
        let root_ids: Vec<(RootKey, &String)> = self
            .root_ids
            .iter()
            .flat_map(|(req, occs)| {
                occs.iter().flat_map(move |(occ, slots)| {
                    slots.iter().map(move |(scope, slot, id)| {
                        ((req.clone(), scope.clone(), occ.clone(), slot.clone()), id)
                    })
                })
            })
            .collect();
        serde_json::json!({"records":self.records,
            "request_ids":self.request_ids.iter().collect::<Vec<_>>(),
            "roots":roots,
            "root_ids":root_ids})
    }

    pub fn record(&mut self, id: &str) -> &mut LeaseRecord {
        if !self.records.contains_key(id) {
            self.unresolved_count += 1;
            self.records.insert(
                id.into(),
                LeaseRecord {
                    lease_id: id.into(),
                    ..Default::default()
                },
            );
        }
        self.records.get_mut(id).unwrap()
    }
    fn metadata(&mut self, id: &str, event: &LeaseSeal) -> Result<()> {
        let is_root = if let Some(existing) = self
            .root_ids
            .get(&event.request)
            .and_then(|occs| occs.get(&event.occurrence_key))
            .and_then(|slots| {
                slots
                    .iter()
                    .find(|(s, t, _)| s == &event.scope_id && t == &event.slot_id)
                    .map(|(_, _, rid)| rid)
            })
        {
            id == existing
        } else {
            let computed = root_lease_id(
                &event.request,
                &event.scope_id,
                &event.occurrence_key,
                &event.slot_id,
            );
            let matched = id == computed;
            self.root_ids
                .entry(event.request.clone())
                .or_default()
                .entry(event.occurrence_key.clone())
                .or_default()
                .push((event.scope_id.clone(), event.slot_id.clone(), computed));
            matched
        };
        let record = self.record(id);
        if record.request.as_ref().is_some_and(|v| v != &event.request)
            || record
                .scope_id
                .as_ref()
                .is_some_and(|v| v != &event.scope_id)
            || record
                .occurrence_key
                .as_ref()
                .is_some_and(|v| v != &event.occurrence_key)
            || record.slot_id.as_ref().is_some_and(|v| v != &event.slot_id)
        {
            return Err(Error::Runtime(format!(
                "lease {id:?} has conflicting metadata"
            )));
        }
        if record.request.is_none() {
            record.request = Some(event.request.clone());
            record.scope_id = Some(event.scope_id.clone());
            record.occurrence_key = Some(event.occurrence_key.clone());
            record.slot_id = Some(event.slot_id.clone());
        }
        if is_root {
            if record.root_key.is_none() {
                record.root_key = Some((
                    event.request.clone(),
                    event.scope_id.clone(),
                    event.occurrence_key.clone(),
                    event.slot_id.clone(),
                ));
            }
            let slot_list = self
                .roots
                .entry(event.request.clone())
                .or_default()
                .entry(event.occurrence_key.clone())
                .or_default();
            if let Some(entry) = slot_list
                .iter_mut()
                .find(|(s, t, _)| s == &event.scope_id && t == &event.slot_id)
            {
                if entry.2 != id {
                    entry.2 = id.into();
                }
            } else {
                slot_list.push((event.scope_id.clone(), event.slot_id.clone(), id.into()));
            }
        }
        if let Some(set) = self.request_ids.get_mut(&event.request) {
            if !set.contains(id) {
                set.insert(id.into());
            }
        } else {
            let mut set = AHashSet::new();
            set.insert(id.into());
            self.request_ids.insert(event.request.clone(), set);
        }
        Ok(())
    }
    pub fn seal(&mut self, event: LeaseSeal) -> Result<Vec<String>> {
        event.validate()?;
        self.seal_validated(event)
    }
    pub(crate) fn seal_validated(&mut self, event: LeaseSeal) -> Result<Vec<String>> {
        let mut resolved = Vec::new();
        self.seal_validated_into(event, Some(&mut resolved))?;
        Ok(resolved)
    }
    pub(crate) fn seal_validated_discard(&mut self, event: LeaseSeal) -> Result<()> {
        self.seal_validated_into(event, None)
    }
    fn seal_validated_into(
        &mut self,
        event: LeaseSeal,
        mut resolved_out: Option<&mut Vec<String>>,
    ) -> Result<()> {
        let id = event.lease_id.clone();
        self.metadata(&id, &event)?;
        let record = &self.records[&id];
        if record.seal.as_ref().is_some_and(|old| old != &event) {
            return Err(Error::Protocol(format!(
                "conflicting seal for lease {id:?}: previous={:?}, incoming={event:?}",
                record.seal
            )));
        }
        if record.children.iter().any(|c| !event.child_ids.contains(c)) {
            return Err(Error::Protocol("seal omitted declared children".into()));
        }
        for child_id in &event.child_ids {
            self.metadata(child_id, &event)?;
            if self.records[child_id].root_key.is_some()
                && !self.records[&id].children.iter().any(|c| c == child_id)
            {
                return Err(Error::Runtime(
                    "canonical root lease cannot have a parent".into(),
                ));
            }
            if self.records[&id].children.iter().any(|c| c == child_id) {
                continue;
            }
            if self.reachable(child_id, &id) {
                return Err(Error::Runtime("lease seal creates a cycle".into()));
            }
            self.records
                .get_mut(&id)
                .unwrap()
                .children
                .push(child_id.clone());
            let parents = &mut self.records.get_mut(child_id).unwrap().parents;
            if !parents.iter().any(|p| p == &id) {
                let pos = parents.partition_point(|p| p.as_str() < id.as_str());
                parents.insert(pos, id.clone());
            }
        }
        let record = self.records.get_mut(&id).unwrap();
        record.seal = Some(event);
        if record.state == LeaseState::Open {
            record.state = LeaseState::Sealed;
        }
        let mut queue: SmallVec<[String; 4]> = SmallVec::new();
        queue.push(id);
        let mut head = 0usize;
        while head < queue.len() {
            let cur_id = queue[head].as_str();
            let record = &self.records[cur_id];
            if record.state == LeaseState::Resolved
                || record.seal.is_none()
                || record
                    .children
                    .iter()
                    .any(|child| self.records[child].state != LeaseState::Resolved)
            {
                head += 1;
                continue;
            }
            let record = self.records.get_mut(cur_id).unwrap();
            record.state = LeaseState::Resolved;
            self.unresolved_count = self.unresolved_count.saturating_sub(1);
            for parent in &record.parents {
                queue.push(parent.clone());
            }
            if let Some(out) = resolved_out.as_mut() {
                out.push(queue[head].clone());
            }
            head += 1;
        }
        Ok(())
    }
    fn reachable(&self, start: &str, target: &str) -> bool {
        let Some(start_rec) = self.records.get(start) else {
            return false;
        };
        if start_rec.children.is_empty() {
            return start == target;
        }
        let mut stack = vec![start];
        let mut seen = AHashSet::new();
        while let Some(id) = stack.pop() {
            if id == target {
                return true;
            }
            if !seen.insert(id) {
                continue;
            }
            if let Some(record) = self.records.get(id) {
                stack.extend(record.children.iter().map(String::as_str));
            }
        }
        false
    }
    pub fn state(&mut self, id: &str) -> LeaseState {
        self.record(id).state
    }
    pub fn is_resolved(&self, id: &str) -> bool {
        self.records
            .get(id)
            .is_some_and(|r| r.state == LeaseState::Resolved)
    }
    pub fn scope_slot_resolved(
        &self,
        scope: &str,
        occurrence: &str,
        slot: &str,
        request: Option<&RequestKey>,
    ) -> bool {
        if let Some(request) = request {
            return self
                .roots
                .get(request)
                .and_then(|occs| occs.get(occurrence))
                .and_then(|slots| {
                    slots
                        .iter()
                        .find(|(s, t, _)| s == scope && t == slot)
                        .map(|(_, _, id)| id)
                })
                .is_some_and(|id| self.is_resolved(id));
        }
        let mut found = false;
        for occs in self.roots.values() {
            if let Some(id) = occs
                .get(occurrence)
                .and_then(|slots| {
                    slots
                        .iter()
                        .find(|(s, t, _)| s == scope && t == slot)
                        .map(|(_, _, id)| id)
                })
            {
                found = true;
                if !self.is_resolved(id) {
                    return false;
                }
            }
        }
        found
    }
    pub fn unresolved(&self) -> Vec<&str> {
        self.records
            .iter()
            .filter(|(_, r)| r.state != LeaseState::Resolved)
            .map(|(id, _)| id.as_str())
            .collect()
    }
    pub fn len(&self) -> usize {
        self.unresolved_count
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn discard_request(&mut self, request: &RequestKey) -> usize {
        let mut ids = self.request_ids.remove(request).unwrap_or_default();
        self.roots.remove(request);
        self.root_ids.remove(request);
        let mut queue: VecDeque<_> = ids.iter().cloned().collect();
        while let Some(id) = queue.pop_front() {
            if let Some(record) = self.records.get(&id) {
                for related in record.children.iter().chain(&record.parents) {
                    if ids.insert(related.clone()) {
                        queue.push_back(related.clone());
                    }
                }
            }
        }
        for id in &ids {
            if let Some(record) = self.records.remove(id) {
                if record.state != LeaseState::Resolved {
                    self.unresolved_count = self.unresolved_count.saturating_sub(1);
                }
                if let Some(key) = record.root_key {
                    if let Some(occs) = self.roots.get_mut(&key.0) {
                        if let Some(slots) = occs.get_mut(&key.2) {
                            slots.retain(|(s, t, _)| !(s == &key.1 && t == &key.3));
                        }
                    }
                }
                if let (Some(r), Some(s), Some(o), Some(t)) = (
                    record.request,
                    record.scope_id,
                    record.occurrence_key,
                    record.slot_id,
                ) {
                    if let Some(occs) = self.root_ids.get_mut(&r) {
                        if let Some(slots) = occs.get_mut(&o) {
                            slots.retain(|(sc, sl, _)| !(sc == &s && sl == &t));
                        }
                    }
                    if let Some(related) = self.request_ids.get_mut(&r) {
                        related.remove(id);
                        if related.is_empty() {
                            self.request_ids.remove(&r);
                        }
                    }
                }
            }
        }
        ids.len()
    }
}
