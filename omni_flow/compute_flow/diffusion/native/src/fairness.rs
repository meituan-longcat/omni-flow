//! Stable session fairness, independent of physical row position.
use std::collections::BTreeMap;
pub type Rank = (u8, u64, u64, u128, i128, u64);
pub struct Fairness {
    pub step: u64,
    pub starvation: u64,
    service: BTreeMap<String, u64>,
}
impl Fairness {
    pub fn new(step: u64, starvation: u64) -> Result<Self, String> {
        if step == 0 {
            return Err("priority_weight_step must be positive".into());
        }
        Ok(Self {
            step,
            starvation,
            service: BTreeMap::new(),
        })
    }
    pub fn service(&self, session: &str) -> u64 {
        self.service.get(session).copied().unwrap_or(0)
    }
    pub fn account(&mut self, session: &str, current_tokens: u64) -> Result<(), String> {
        let next = self
            .service(session)
            .checked_add(current_tokens.max(1))
            .ok_or("fairness service accounting overflow")?;
        self.service.insert(session.to_owned(), next);
        Ok(())
    }
    pub fn rank(
        &self,
        session: &str,
        priority: i64,
        deadline: Option<u64>,
        enqueued: u64,
        now: u64,
        sequence: u64,
    ) -> Rank {
        let overdue = deadline.is_some_and(|deadline| deadline <= now);
        let starved = self.starvation == 0 || now.saturating_sub(enqueued) >= self.starvation;
        let weight = 1 + u128::from(priority.max(0) as u64) * u128::from(self.step);
        let virtual_runtime = u128::from(self.service(session)) * 1024 / weight;
        (
            if overdue {
                0
            } else if starved {
                1
            } else {
                2
            },
            deadline.unwrap_or(i64::MAX as u64),
            if starved { enqueued } else { 0 },
            virtual_runtime,
            -i128::from(priority),
            sequence,
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn starvation_preserves_old_session_against_fresh_zero_service() {
        let mut q = Fairness::new(1, 100).unwrap();
        q.account("old", 100).unwrap();
        assert!(q.rank("old", 0, None, 0, 200, 1) < q.rank("new", 0, None, 50, 200, 2));
        assert!(q.rank("old", 0, None, 0, 10, 1) > q.rank("new", 0, None, 5, 10, 2));
        assert!(
            q.rank("old", i64::MIN, Some(9), 0, 10, 1) < q.rank("new", i64::MAX, None, 0, 10, 2)
        );
    }
}
