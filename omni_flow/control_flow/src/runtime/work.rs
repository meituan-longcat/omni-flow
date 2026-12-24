use crate::{nonempty, Error, Result};
use ahash::{AHashMap, AHashSet};
use serde::ser::{SerializeSeq, Serializer};
use std::collections::hash_map::Entry;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkState {
    Open,
    ClosedBeforeOpen,
    Settled,
}

#[derive(Clone, PartialEq, Eq)]
enum WorkIds {
    Empty,
    One(String),
    Many(AHashSet<String>),
}
impl WorkIds {
    fn from_iter_checked(iter: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut ids = Self::Empty;
        for id in iter {
            nonempty(&id, "work_id")?;
            match &mut ids {
                Self::Empty => ids = Self::One(id),
                Self::One(existing) => {
                    if existing != &id {
                        let first = std::mem::take(existing);
                        let mut set = AHashSet::with_capacity(4);
                        set.insert(first);
                        set.insert(id);
                        ids = Self::Many(set);
                    }
                }
                Self::Many(set) => {
                    set.insert(id);
                }
            }
        }
        Ok(ids)
    }
    fn contains(&self, id: &str) -> bool {
        match self {
            Self::Empty => false,
            Self::One(one) => one == id,
            Self::Many(set) => set.contains(id),
        }
    }
    fn for_each(&self, mut f: impl FnMut(&String)) {
        match self {
            Self::Empty => {}
            Self::One(one) => f(one),
            Self::Many(set) => {
                for id in set {
                    f(id);
                }
            }
        }
    }
}
impl serde::Serialize for WorkIds {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Empty => serializer.serialize_seq(Some(0))?.end(),
            Self::One(one) => {
                let mut seq = serializer.serialize_seq(Some(1))?;
                seq.serialize_element(one)?;
                seq.end()
            }
            Self::Many(set) => set.serialize(serializer),
        }
    }
}

#[derive(Clone)]
enum RecordKey {
    Local(u64),
    Named(String),
}
impl PartialEq for RecordKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Local(a), Self::Local(b)) => a == b,
            (Self::Named(a), Self::Named(b)) => a == b,
            (Self::Local(n), Self::Named(s)) | (Self::Named(s), Self::Local(n)) => {
                s.strip_prefix("local-")
                    .and_then(|rest| rest.parse::<u64>().ok())
                    .is_some_and(|parsed| parsed == *n && rest_matches_u64(s, *n))
            }
        }
    }
}
impl Eq for RecordKey {}
fn rest_matches_u64(s: &str, n: u64) -> bool {
    let rest = &s[6..];
    !rest.is_empty() && !(rest.len() > 1 && rest.starts_with('0')) && rest.parse::<u64>() == Ok(n)
}
fn parse_local_key(s: &str) -> Option<u64> {
    let rest = s.strip_prefix("local-")?;
    if rest.is_empty() || (rest.len() > 1 && rest.starts_with('0')) {
        return None;
    }
    rest.parse::<u64>().ok()
}
impl Hash for RecordKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Local(n) => {
                0u8.hash(state);
                n.hash(state);
            }
            Self::Named(s) => {
                if let Some(n) = parse_local_key(s) {
                    0u8.hash(state);
                    n.hash(state);
                } else {
                    1u8.hash(state);
                    s.hash(state);
                }
            }
        }
    }
}
impl serde::Serialize for RecordKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Local(n) => serializer.collect_str(&format_args!("local-{n}")),
            Self::Named(s) => serializer.serialize_str(s),
        }
    }
}

/// A request-local causal completion ledger. Closing an unknown work item does
/// not prove idle: its registration can still arrive later over the network.
#[derive(Clone)]
pub struct WorkLedger {
    root_work_id: String,
    max_work_items: usize,
    max_records: usize,
    items: AHashMap<String, WorkState>,
    // These indexes expose the unsettled identities without scanning items.
    pending: AHashSet<String>,
    unknown_closed: AHashSet<String>,
    records: AHashMap<RecordKey, (WorkIds, WorkIds)>,
}
impl WorkLedger {
    pub fn new(root: impl Into<String>, max_work_items: usize, max_records: usize) -> Result<Self> {
        let root = root.into();
        nonempty(&root, "root_work_id")?;
        if max_work_items == 0 || max_records == 0 {
            return Err(Error::Capacity(
                "work ledger capacities must be positive".into(),
            ));
        }
        let mut items = AHashMap::with_capacity(4);
        items.insert(root.clone(), WorkState::Open);
        let mut pending = AHashSet::with_capacity(4);
        pending.insert(root.clone());
        Ok(Self {
            root_work_id: root.clone(),
            max_work_items,
            max_records,
            items,
            pending,
            unknown_closed: AHashSet::new(),
            records: AHashMap::new(),
        })
    }
    pub(crate) fn apply_local_open(&mut self, serial: u64, work_id: String) -> Result<bool> {
        nonempty(&work_id, "work_id")?;
        let key = RecordKey::Local(serial);
        let opened = WorkIds::One(work_id);
        if let Some(previous) = self.records.get(&key) {
            if previous.0 != opened || !matches!(previous.1, WorkIds::Empty) {
                return Err(Error::Runtime(format!(
                    "work record identity reused with different contents: \"local-{serial}\""
                )));
            }
            return Ok(false);
        }
        if self.records.len() >= self.max_records {
            return Err(Error::Capacity(
                "work ledger record capacity exceeded".into(),
            ));
        }
        let WorkIds::One(ref id) = opened else { unreachable!() };
        let new_id = usize::from(!self.items.contains_key(id));
        if self.items.len() + new_id > self.max_work_items {
            return Err(Error::Capacity("work ledger item capacity exceeded".into()));
        }
        match self.items.entry(id.clone()) {
            Entry::Occupied(mut entry) if *entry.get() == WorkState::ClosedBeforeOpen => {
                self.unknown_closed.remove(id);
                entry.insert(WorkState::Settled);
            }
            Entry::Vacant(entry) => {
                self.pending.insert(id.clone());
                entry.insert(WorkState::Open);
            }
            Entry::Occupied(_) => {}
        }
        self.records.insert(key, (opened, WorkIds::Empty));
        Ok(true)
    }
    pub(crate) fn apply_local_close(&mut self, serial: u64, work_id: String) -> Result<bool> {
        nonempty(&work_id, "work_id")?;
        let key = RecordKey::Local(serial);
        let closed = WorkIds::One(work_id);
        if let Some(previous) = self.records.get(&key) {
            if !matches!(previous.0, WorkIds::Empty) || previous.1 != closed {
                return Err(Error::Runtime(format!(
                    "work record identity reused with different contents: \"local-{serial}\""
                )));
            }
            return Ok(false);
        }
        if self.records.len() >= self.max_records {
            return Err(Error::Capacity(
                "work ledger record capacity exceeded".into(),
            ));
        }
        let WorkIds::One(ref id) = closed else { unreachable!() };
        let new_id = usize::from(!self.items.contains_key(id));
        if self.items.len() + new_id > self.max_work_items {
            return Err(Error::Capacity("work ledger item capacity exceeded".into()));
        }
        match self.items.get_mut(id) {
            Some(state) if *state == WorkState::Open => {
                self.pending.remove(id);
                *state = WorkState::Settled;
            }
            None => {
                self.unknown_closed.insert(id.clone());
                self.items.insert(id.clone(), WorkState::ClosedBeforeOpen);
            }
            Some(_) => {}
        }
        self.records.insert(key, (WorkIds::Empty, closed));
        Ok(true)
    }
    pub fn apply(
        &mut self,
        record_id: &str,
        opened: impl IntoIterator<Item = String>,
        closed: impl IntoIterator<Item = String>,
    ) -> Result<bool> {
        nonempty(record_id, "record_id")?;
        let opened = WorkIds::from_iter_checked(opened)?;
        let closed = WorkIds::from_iter_checked(closed)?;
        let key = match parse_local_key(record_id) {
            Some(serial) => RecordKey::Local(serial),
            None => RecordKey::Named(record_id.into()),
        };
        if let Some(previous) = self.records.get(&key) {
            if previous.0 != opened || previous.1 != closed {
                return Err(Error::Runtime(format!(
                    "work record identity reused with different contents: {record_id:?}"
                )));
            }
            return Ok(false);
        }
        if self.records.len() >= self.max_records {
            return Err(Error::Capacity(
                "work ledger record capacity exceeded".into(),
            ));
        }
        let mut new_ids = 0usize;
        opened.for_each(|id| {
            if !self.items.contains_key(id) {
                new_ids += 1;
            }
        });
        closed.for_each(|id| {
            if !opened.contains(id) && !self.items.contains_key(id) {
                new_ids += 1;
            }
        });
        if self.items.len() + new_ids > self.max_work_items {
            return Err(Error::Capacity("work ledger item capacity exceeded".into()));
        }
        // All fallible validation precedes mutation. Apply each direction to
        // the same identity, including close-before-open and overlap.
        opened.for_each(|id| {
            match self.items.entry(id.clone()) {
                Entry::Occupied(mut entry) if *entry.get() == WorkState::ClosedBeforeOpen => {
                    self.unknown_closed.remove(id);
                    entry.insert(WorkState::Settled);
                }
                Entry::Occupied(mut entry) if *entry.get() == WorkState::Open && closed.contains(id) => {
                    self.pending.remove(id);
                    entry.insert(WorkState::Settled);
                }
                Entry::Vacant(entry) => {
                    let state = if closed.contains(id) {
                        WorkState::Settled
                    } else {
                        self.pending.insert(id.clone());
                        WorkState::Open
                    };
                    entry.insert(state);
                }
                Entry::Occupied(_) => {}
            }
        });
        closed.for_each(|id| {
            if opened.contains(id) {
                return;
            }
            match self.items.get_mut(id) {
                Some(state) if *state == WorkState::Open => {
                    self.pending.remove(id);
                    *state = WorkState::Settled;
                }
                None => {
                    self.unknown_closed.insert(id.clone());
                    self.items.insert(id.clone(), WorkState::ClosedBeforeOpen);
                }
                Some(_) => {}
            }
        });
        self.records.insert(key, (opened, closed));
        Ok(true)
    }
    pub fn root_closed(&self) -> bool {
        self.items.get(&self.root_work_id) == Some(&WorkState::Settled)
    }
    pub fn idle(&self) -> bool {
        self.root_closed() && self.pending.is_empty() && self.unknown_closed.is_empty()
    }
    pub fn pending(&self) -> &AHashSet<String> {
        &self.pending
    }
    pub fn unknown_closed(&self) -> &AHashSet<String> {
        &self.unknown_closed
    }
    pub fn record_count(&self) -> usize {
        self.records.len()
    }
    pub fn snapshot(&self) -> serde_json::Value {
        let mut opened = Vec::new();
        let mut closed = Vec::new();
        for (id, state) in &self.items {
            if *state != WorkState::ClosedBeforeOpen {
                opened.push(id);
            }
            if *state != WorkState::Open {
                closed.push(id);
            }
        }
        serde_json::json!({"root_work_id":self.root_work_id,"max_work_items":self.max_work_items,
            "max_records":self.max_records,"opened":opened,"closed":closed,
            "pending":self.pending,"unknown_closed":self.unknown_closed,"records":self.records,
            "idle":self.idle(),"root_closed":self.root_closed()})
    }
}
