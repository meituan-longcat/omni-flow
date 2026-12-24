//! Lossless per-frame storage and arrival-ordered compatibility merging.
use super::models::{ContributionRecord, Fields};
use crate::protocol::events::DataEvent;
use ahash::AHashSet;
use indexmap::IndexMap;
use serde_json::Value;
use std::collections::HashSet;

#[derive(Clone, Debug, Default)]
pub struct ContributionStore {
    records: IndexMap<String, Vec<ContributionRecord>>,
    delivery_ids: AHashSet<String>,
    arrival: u64,
}
impl ContributionStore {
    pub fn append(
        &mut self,
        slot: &str,
        event: DataEvent,
        fields: Fields,
    ) -> Option<ContributionRecord> {
        if !self.delivery_ids.insert(event.delivery_id.clone()) {
            return None;
        }
        let record = ContributionRecord {
            event,
            fields,
            arrival_index: self.arrival,
        };
        self.arrival += 1;
        let ret = record.clone();
        if let Some(bucket) = self.records.get_mut(slot) {
            bucket.push(record);
        } else {
            self.records.insert(slot.into(), vec![record]);
        }
        Some(ret)
    }
    pub(crate) fn append_discard(&mut self, slot: &str, event: DataEvent, fields: Fields) {
        if !self.delivery_ids.insert(event.delivery_id.clone()) {
            return;
        }
        let record = ContributionRecord {
            event,
            fields,
            arrival_index: self.arrival,
        };
        self.arrival += 1;
        if let Some(bucket) = self.records.get_mut(slot) {
            bucket.push(record);
        } else {
            self.records.insert(slot.into(), vec![record]);
        }
    }
    pub(crate) fn has_field(&self, name: &str) -> bool {
        self.records
            .values()
            .flatten()
            .any(|v| v.fields.contains_key(name))
    }
    pub fn records(&self, slot: Option<&str>) -> Vec<&ContributionRecord> {
        if let Some(slot) = slot {
            return self
                .records
                .get(slot)
                .map(|v| v.iter().collect())
                .unwrap_or_default();
        }
        let mut values: Vec<_> = self.records.values().flat_map(|v| v.iter()).collect();
        values.sort_by_key(|v| v.arrival_index);
        values
    }
    pub fn fields(&self) -> HashSet<&str> {
        self.records
            .values()
            .flatten()
            .flat_map(|v| v.fields.keys().map(String::as_str))
            .collect()
    }
    pub fn merged(&self) -> Fields {
        Self::merge_records(self.records(None))
    }
    pub fn merge_records(mut records: Vec<&ContributionRecord>) -> Fields {
        records.sort_by_key(|v| v.arrival_index);
        Self::merge_records_sorted(&records)
    }
    pub(crate) fn merge_records_sorted(records: &[&ContributionRecord]) -> Fields {
        let mut values: IndexMap<&str, Vec<Value>> = IndexMap::new();
        for record in records {
            for (field, value) in &record.fields {
                values.entry(field).or_default().push(value.clone());
            }
        }
        values
            .into_iter()
            .map(|(field, mut values)| {
                (
                    field.into(),
                    if values.len() == 1 {
                        values.remove(0)
                    } else {
                        Value::Array(values)
                    },
                )
            })
            .collect()
    }
    pub fn clear(&mut self) {
        self.records.clear();
        self.delivery_ids.clear();
    }
    pub fn len(&self) -> usize {
        self.records.values().map(Vec::len).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
