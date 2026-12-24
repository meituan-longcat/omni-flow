use crate::protocol::{
    make_activation_settlement, ActivationOutcome, ActivationSettlement, RequestKey,
};
use crate::{Error, Result};
use ahash::{AHashMap, AHashSet};

type BarrierKey = (String, String, String);
#[derive(Default, serde::Serialize)]
struct BarrierRecord {
    expected_groups: AHashSet<String>,
    delivery_ids: AHashSet<String>,
    settled_groups: AHashMap<String, ActivationOutcome>,
    activation_ids: AHashSet<String>,
}
#[derive(Default)]
pub struct OrderBarrier {
    records: AHashMap<RequestKey, AHashMap<BarrierKey, BarrierRecord>>,
}
impl OrderBarrier {
    pub fn snapshot(&self) -> serde_json::Value {
        serde_json::Value::Array(self.records.iter().flat_map(|(request,records)|records.iter().map(move |((node,lane,event),record)|
            serde_json::json!({"request":request,"node_key":node,"lane_id":lane,"order_event_id":event,"record":record}))).collect())
    }
    pub fn request_count(&self) -> usize {
        self.records.len()
    }
    pub fn new() -> Self {
        Self::default()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn register(
        &mut self,
        request: &RequestKey,
        node: &str,
        lane: &str,
        event: &str,
        group: &str,
        delivery: &str,
        expected: &[String],
    ) -> Result<()> {
        let record = self
            .records
            .entry(request.clone())
            .or_default()
            .entry((node.into(), lane.into(), event.into()))
            .or_default();
        record.expected_groups.extend(expected.iter().cloned());
        record.expected_groups.insert(group.into());
        record.delivery_ids.insert(delivery.into());
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn settle_group(
        &mut self,
        request: &RequestKey,
        node: &str,
        lane: &str,
        event: &str,
        group: &str,
        outcome: ActivationOutcome,
        activation: Option<&str>,
        reason: Option<&str>,
    ) -> Result<(Option<ActivationSettlement>, Vec<String>)> {
        let key = (node.into(), lane.into(), event.into());
        let record = self
            .records
            .get_mut(request)
            .and_then(|r| r.get_mut(&key))
            .ok_or_else(|| Error::Runtime("unknown order barrier".into()))?;
        if record
            .settled_groups
            .get(group)
            .is_some_and(|old| *old != outcome)
        {
            return Err(Error::Runtime(
                "group settled twice with different outcomes".into(),
            ));
        }
        record.settled_groups.insert(group.into(), outcome);
        if let Some(activation) = activation.filter(|s| !s.is_empty()) {
            record.activation_ids.insert(activation.into());
        }
        if !record
            .expected_groups
            .iter()
            .all(|g| record.settled_groups.contains_key(g))
        {
            return Ok((None, vec![]));
        }
        // This is the per-order barrier outcome, not graph terminal arbitration.
        // Python gives FAILED priority here; graph terminal gives CANCELLED priority.
        let final_outcome = if record
            .settled_groups
            .values()
            .any(|o| *o == ActivationOutcome::Failed)
        {
            ActivationOutcome::Failed
        } else if record
            .settled_groups
            .values()
            .any(|o| *o == ActivationOutcome::Cancelled)
        {
            ActivationOutcome::Cancelled
        } else {
            ActivationOutcome::Done
        };
        let mut activations: Vec<_> = record.activation_ids.iter().cloned().collect();
        activations.sort();
        let settlement = make_activation_settlement(
            request.clone(),
            node.into(),
            lane.into(),
            event.into(),
            final_outcome,
            activations,
            if final_outcome == ActivationOutcome::Failed {
                reason.map(str::to_owned)
            } else {
                None
            },
        )?;
        let deliveries = record.delivery_ids.iter().cloned().collect();
        let records = self.records.get_mut(request).unwrap();
        records.remove(&key);
        if records.is_empty() {
            self.records.remove(request);
        }
        Ok((Some(settlement), deliveries))
    }
    pub fn discard_request(&mut self, request: &RequestKey) -> usize {
        self.records.remove(request).map_or(0, |r| r.len())
    }
    pub fn len(&self) -> usize {
        self.records.values().map(|m| m.len()).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}
