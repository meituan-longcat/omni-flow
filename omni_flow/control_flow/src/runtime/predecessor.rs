use crate::{Error, Result};
use ahash::AHashMap;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Milestone {
    Observed,
    ContributionCommitted,
    ActivationSettled,
}

#[derive(Debug)]
pub struct PendingDelivery<T> {
    pub delivery_id: String,
    pub predecessor_delivery_id: String,
    pub required: Milestone,
    pub value: T,
    pub arrival_index: u64,
}
pub struct PredecessorLedger<T> {
    milestones: AHashMap<String, Milestone>,
    pending: IndexMap<String, PendingDelivery<T>>,
    by_predecessor: AHashMap<String, Vec<String>>,
    arrival: u64,
    closed: bool,
}
impl<T> Default for PredecessorLedger<T> {
    fn default() -> Self {
        Self {
            milestones: AHashMap::new(),
            pending: IndexMap::new(),
            by_predecessor: AHashMap::new(),
            arrival: 0,
            closed: false,
        }
    }
}
impl<T> PredecessorLedger<T> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn milestone(&self, id: &str) -> Option<Milestone> {
        self.milestones.get(id).copied()
    }
    pub fn admit(
        &mut self,
        delivery: &str,
        predecessor: Option<&str>,
        required: Milestone,
        value: T,
    ) -> Result<Option<T>> {
        if self.closed {
            return Err(Error::Runtime("predecessor ledger is closed".into()));
        }
        if self.pending.contains_key(delivery) {
            return Err(Error::Runtime(format!(
                "delivery {delivery:?} was admitted twice"
            )));
        }
        let Some(predecessor) = predecessor else {
            return Ok(Some(value));
        };
        if predecessor == delivery {
            return Err(Error::Runtime("a delivery cannot wait on itself".into()));
        }
        if self
            .milestones
            .get(predecessor)
            .copied()
            .unwrap_or(Milestone::Observed)
            >= required
        {
            return Ok(Some(value));
        }
        self.pending.insert(
            delivery.into(),
            PendingDelivery {
                delivery_id: delivery.into(),
                predecessor_delivery_id: predecessor.into(),
                required,
                value,
                arrival_index: self.arrival,
            },
        );
        self.arrival += 1;
        self.by_predecessor
            .entry(predecessor.into())
            .or_default()
            .push(delivery.into());
        Ok(None)
    }
    pub fn mark(&mut self, delivery: &str, milestone: Milestone) -> Vec<T> {
        let current = if let Some(existing) = self.milestones.get_mut(delivery) {
            *existing = (*existing).max(milestone);
            *existing
        } else {
            self.milestones.insert(delivery.to_owned(), milestone);
            milestone
        };
        if self.by_predecessor.is_empty() {
            return Vec::new();
        }
        let mut ready = Vec::new();
        if let Some(waiting) = self.by_predecessor.remove(delivery) {
            let mut retained = Vec::new();
            for successor in waiting {
                if self.pending[&successor].required <= current {
                    ready.push(self.pending.swap_remove(&successor).unwrap().value);
                } else {
                    retained.push(successor);
                }
            }
            if !retained.is_empty() {
                self.by_predecessor.insert(delivery.into(), retained);
            }
        }
        ready
    }
    pub fn settle_all(&mut self, milestone: Milestone) -> Vec<T> {
        let mut ready = Vec::with_capacity(self.pending.len());
        let mut pending: Vec<_> = self.pending.drain(..).map(|(_, item)| item).collect();
        pending.sort_unstable_by_key(|item| item.arrival_index);
        for item in pending {
            self.milestones
                .insert(item.predecessor_delivery_id, milestone);
            ready.push(item.value);
        }
        self.by_predecessor.clear();
        ready
    }
    pub fn unresolved_predecessors(&self) -> HashSet<&str> {
        self.by_predecessor.keys().map(String::as_str).collect()
    }
    pub fn close(&mut self) -> Result<()> {
        self.closed = true;
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(Error::Runtime(format!(
                "predecessor scope closed with unresolved IDs: {:?}",
                self.unresolved_predecessors()
            )))
        }
    }
    pub fn discard(&mut self, delivery: &str) {
        if let Some(item) = self.pending.swap_remove(delivery) {
            let waiting = self
                .by_predecessor
                .get_mut(&item.predecessor_delivery_id)
                .unwrap();
            waiting.retain(|id| id != delivery);
            if waiting.is_empty() {
                self.by_predecessor.remove(&item.predecessor_delivery_id);
            }
        }
    }
    pub fn forget<'a>(&mut self, ids: impl IntoIterator<Item = &'a str>) {
        for id in ids {
            self.discard(id);
            self.milestones.remove(id);
        }
    }
    pub fn pending_values(&self) -> impl Iterator<Item = &T> {
        let mut items: Vec<_> = self.pending.values().collect();
        items.sort_unstable_by_key(|item| item.arrival_index);
        items.into_iter().map(|item| &item.value)
    }
    pub fn pending_value(&self, delivery: &str) -> Option<&T> {
        self.pending.get(delivery).map(|item| &item.value)
    }
    pub fn has_pending<'a>(&self, ids: impl IntoIterator<Item = &'a str>) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        ids.into_iter().any(|id| self.pending.contains_key(id))
    }
    pub fn snapshot(&self) -> serde_json::Value
    where
        T: serde::Serialize,
    {
        let mut pending = self.pending.values().collect::<Vec<_>>();
        pending.sort_unstable_by_key(|item| item.arrival_index);
        serde_json::json!({
            "milestones": self.milestones.iter().map(|(id, value)| (id, *value as u8)).collect::<HashMap<_,_>>(),
            "pending": pending.into_iter().map(|item| serde_json::json!({
                "delivery_id": item.delivery_id, "predecessor_delivery_id": item.predecessor_delivery_id,
                "required": item.required as u8, "value": item.value, "arrival_index": item.arrival_index
            })).collect::<Vec<_>>(),
            "by_predecessor": self.by_predecessor, "closed": self.closed,
        })
    }
    pub fn len(&self) -> usize {
        self.pending.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}
