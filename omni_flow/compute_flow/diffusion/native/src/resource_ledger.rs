//! Request-local ownership records. A release transition records an observed
//! physical completion; this ledger does not execute or replace an IO fence.
use std::collections::BTreeMap;
#[derive(Clone)]
pub struct Record<T> {
    pub id: String,
    pub kind: String,
    pub status: String,
    pub metadata: T,
    pub retained: Option<T>,
}
pub struct Ledger<T> {
    records: BTreeMap<String, Record<T>>,
    closed: bool,
}
impl<T> Default for Ledger<T> {
    fn default() -> Self {
        Self {
            records: BTreeMap::new(),
            closed: false,
        }
    }
}
impl<T: Clone> Ledger<T> {
    pub fn records(&self) -> impl Iterator<Item = &Record<T>> {
        self.records.values()
    }
    pub fn acquire(&mut self, record: &Record<T>) -> Result<(), String> {
        if self.closed {
            return Err("resource ledger projection is closed".into());
        }
        if record.id.is_empty() {
            return Err("resource_id must be non-empty".into());
        }
        if ![
            "admission_lease",
            "tmp_ref",
            "scratch_page",
            "cache_lease",
            "producer_output",
            "other",
        ]
        .contains(&record.kind.as_str())
        {
            return Err("invalid resource kind".into());
        }
        if self.records.contains_key(&record.id) {
            return Err(format!("resource already registered: {}", record.id));
        }
        if record.status != "active" {
            return Err("new resource must be active".into());
        }
        self.records.insert(record.id.clone(), record.clone());
        Ok(())
    }
    pub fn transition(&mut self, id: &str, target: &str) -> Result<Option<T>, String> {
        let record = self
            .records
            .get_mut(id)
            .ok_or_else(|| format!("unknown resource: {id}"))?;
        if record.status != "active" {
            return Err(format!("resource {id} is already {}", record.status));
        }
        if !["released", "quarantined", "transferred"].contains(&target) {
            return Err("invalid resource transition".into());
        }
        if target == "transferred" && record.kind != "producer_output" {
            return Err("only producer outputs may transfer ownership".into());
        }
        record.status = target.into();
        // Transfer/drop the projection only after an observed successful
        // release or handoff. Unknown completion keeps the payload reachable.
        Ok(if target == "quarantined" {
            None
        } else {
            record.retained.take()
        })
    }
    pub fn retained(&self, id: &str) -> Result<Option<&T>, String> {
        self.records
            .get(id)
            .map(|record| record.retained.as_ref())
            .ok_or_else(|| format!("unknown resource: {id}"))
    }
    /// Claim a local release before invoking a potentially reentrant callback.
    pub fn begin_release(&mut self, id: &str) -> Result<bool, String> {
        let record = self
            .records
            .get_mut(id)
            .ok_or_else(|| format!("unknown resource: {id}"))?;
        if record.status != "active" {
            return Ok(false);
        }
        record.status = "releasing".into();
        Ok(true)
    }
    pub fn finish_release(&mut self, id: &str, success: bool) -> Result<Option<T>, String> {
        let record = self
            .records
            .get_mut(id)
            .ok_or_else(|| format!("unknown resource: {id}"))?;
        if record.status != "releasing" {
            return Err("resource has no pending release".into());
        }
        record.status = if success { "released" } else { "quarantined" }.into();
        Ok(if success {
            record.retained.take()
        } else {
            None
        })
    }
    pub fn contains(&self, id: &str) -> bool {
        self.records.contains_key(id)
    }
    pub fn validate_output_transfer(&self, id: &str) -> Result<(), String> {
        let record = self.records.get(id).ok_or_else(|| format!("unknown resource: {id}"))?;
        if self.closed || record.kind != "producer_output" || record.status != "active" {
            return Err(format!("output resource is not transferable: {id}"));
        }
        Ok(())
    }
    pub fn terminal_safe(&self) -> bool {
        !self.closed
            && self
                .records
                .values()
                .all(|record| !matches!(record.status.as_str(), "active" | "releasing"))
    }
    pub fn quarantine_active(&mut self) -> Vec<String> {
        self.records
            .values_mut()
            .filter_map(|record| {
                if record.status != "active" {
                    return None;
                }
                record.status = "quarantined".into();
                Some(record.id.clone())
            })
            .collect()
    }
    pub fn clear_projection(&mut self) -> BTreeMap<String, Record<T>> {
        self.closed = true;
        std::mem::take(&mut self.records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Weak};

    fn owned(kind: &str) -> (Ledger<Arc<()>>, Weak<()>) {
        let payload = Arc::new(());
        let weak = Arc::downgrade(&payload);
        let mut ledger = Ledger::default();
        ledger
            .acquire(&Record {
                id: "resource".into(),
                kind: kind.into(),
                status: "active".into(),
                metadata: Arc::new(()),
                retained: Some(payload),
            })
            .unwrap();
        (ledger, weak)
    }

    #[test]
    fn unknown_completion_preserves_original_payload() {
        let (mut ledger, payload) = owned("producer_output");
        assert!(ledger
            .transition("resource", "quarantined")
            .unwrap()
            .is_none());
        assert!(payload.upgrade().is_some());
        assert!(ledger.retained("resource").unwrap().is_some());
        assert!(ledger.transition("resource", "released").is_err());
        assert!(payload.upgrade().is_some());
    }

    #[test]
    fn successful_handoff_returns_payload_for_lock_free_drop() {
        let (mut ledger, payload) = owned("producer_output");
        let released = ledger.transition("resource", "transferred").unwrap();
        assert!(ledger.retained("resource").unwrap().is_none());
        assert!(payload.upgrade().is_some());
        drop(released);
        assert!(payload.upgrade().is_none());
        assert!(ledger.transition("resource", "released").is_err());
    }

    #[test]
    fn rejected_handoff_does_not_lose_resource() {
        let (mut ledger, payload) = owned("tmp_ref");
        assert!(ledger.transition("resource", "transferred").is_err());
        assert!(!ledger.terminal_safe());
        assert!(payload.upgrade().is_some());
        drop(ledger.transition("resource", "released").unwrap());
        assert!(payload.upgrade().is_none());
        assert!(ledger.terminal_safe());
    }

    #[test]
    fn projection_clear_is_not_physical_completion() {
        let (mut ledger, payload) = owned("tmp_ref");
        let retained = ledger.clear_projection();
        assert!(!ledger.terminal_safe());
        assert!(payload.upgrade().is_some());
        assert!(ledger.acquire(retained.get("resource").unwrap()).is_err());
        drop(retained);
        assert!(payload.upgrade().is_none());
    }

    #[test]
    fn release_callback_is_claimed_once_and_failure_keeps_payload() {
        let (mut ledger, payload) = owned("producer_output");
        assert!(ledger.begin_release("resource").unwrap());
        assert!(!ledger.terminal_safe());
        assert!(!ledger.begin_release("resource").unwrap());
        assert!(ledger.transition("resource", "released").is_err());
        assert!(ledger.finish_release("resource", false).unwrap().is_none());
        assert!(payload.upgrade().is_some());
        assert!(!ledger.begin_release("resource").unwrap());
        assert!(ledger.finish_release("resource", true).is_err());
    }
}
