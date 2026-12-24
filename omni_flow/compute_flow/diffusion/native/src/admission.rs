//! Process-local compute permits. MM remains the page ownership authority.
use std::collections::{BTreeMap, BTreeSet};

pub const FIELDS: [&str; 11] = [
    "current_tokens",
    "physical_rows",
    "private_kv_pages",
    "cow_kv_pages",
    "attention_work",
    "latent_bytes",
    "cache_bytes",
    "workspace_bytes",
    "output_bytes",
    "materializations",
    "uncertainty_bytes",
];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Demand {
    pub values: [u64; 11],
    pub shared: BTreeSet<String>,
    pub estimator: String,
    /// Canonical DTO type tag; content identity only, never a policy selector.
    pub identity_type: String,
}
pub type Result<T> = std::result::Result<T, String>;
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| "resource accounting overflow".into())
}
/// Preserve the existing public lease identity without a Python hashing call.
pub fn lease_identity(generation: u64, count: u64, demand: &Demand) -> Result<String> {
    use serde_json::{json, Value};
    let integer = |value: u64| json!(["int", value.to_string()]);
    let string = |value: &str| json!(["str", value]);
    let mut fields = Vec::<Value>::new();
    for (index, name) in FIELDS.iter().enumerate() {
        if index == 2 {
            fields.push(json!([
                "shared_page_ids",
                [
                    "tuple",
                    demand
                        .shared
                        .iter()
                        .map(|page| string(page))
                        .collect::<Vec<_>>()
                ]
            ]));
        }
        if index == 10 {
            fields.push(json!(["estimator", string(&demand.estimator)]));
        }
        fields.push(json!([name, integer(demand.values[index])]));
    }
    let dto = json!(["dataclass", demand.identity_type, fields]);
    let bytes = serde_json::to_vec(&json!([
        "tuple",
        [
            string("omni-flow/diffusion-v2/identity/v1"),
            string("diffusion-v2/admission-lease"),
            ["tuple", [integer(generation), integer(count), dto]]
        ]
    ]))
    .map_err(|error| error.to_string())?;
    Ok(crate::identity::digest_bytes(&bytes))
}
impl Demand {
    pub fn new(values: [u64; 11], shared: Vec<String>, estimator: String) -> Result<Self> {
        if values[0] > 0 && values[1] == 0 {
            return Err("current_tokens require at least one physical row".into());
        }
        if estimator.is_empty() {
            return Err("estimator must be non-empty".into());
        }
        if shared.iter().any(String::is_empty) {
            return Err("shared_page_ids must contain non-empty strings".into());
        }
        let count = shared.len();
        let shared: BTreeSet<_> = shared.into_iter().collect();
        if shared.len() != count {
            return Err("shared_page_ids must be unique within a demand".into());
        }
        Ok(Self {
            values,
            shared,
            estimator,
            identity_type: "omni_flow.compute_flow.diffusion.runtime.admission.ResourceDemand"
                .into(),
        })
    }
    pub fn combine(demands: &[Self], maximum: bool) -> Result<Self> {
        let mut values = [0; 11];
        let mut shared = BTreeSet::new();
        for demand in demands {
            for (index, value) in values.iter_mut().enumerate() {
                *value = if maximum {
                    (*value).max(demand.values[index])
                } else {
                    add(*value, demand.values[index])?
                };
            }
            shared.extend(demand.shared.iter().cloned());
        }
        Ok(Self {
            identity_type: demands
                .first()
                .map(|d| d.identity_type.clone())
                .unwrap_or_else(|| {
                    "omni_flow.compute_flow.diffusion.runtime.admission.ResourceDemand".into()
                }),
            values,
            shared,
            estimator: if maximum {
                "distributed_capacity_envelope"
            } else if demands.is_empty() {
                "empty"
            } else {
                "combined"
            }
            .into(),
        })
    }
    pub fn private_pages(&self) -> Result<u64> {
        add(self.values[2], self.values[3])
    }
    pub fn total_pages(&self) -> Result<u64> {
        add(self.private_pages()?, self.shared.len() as u64)
    }
    pub fn protected_bytes(&self) -> Result<u64> {
        self.values[5..=8]
            .iter()
            .chain(std::iter::once(&self.values[10]))
            .try_fold(0, |a, b| add(a, *b))
    }
}
// Ordered exactly as the public budget DTO; zero disables optional dimensions.
pub const BUDGET_FIELDS: [&str; 12] = [
    "max_running_requests",
    "max_total_tokens",
    "max_request_batch_size",
    "max_model_batch_rows",
    "max_attention_work",
    "max_batched_kv_pages",
    "max_private_pages_per_request",
    "max_latent_bytes",
    "max_cache_bytes",
    "max_workspace_bytes",
    "max_output_bytes",
    "max_inflight_materializations",
];
#[derive(Clone, Debug)]
pub struct Budget(pub [u64; 12]);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub resource: String,
    pub requested: u64,
    pub limit: u64,
}
impl Budget {
    pub fn new(values: [u64; 12]) -> Result<Self> {
        if values[0] == 0 || values[1] == 0 {
            return Err("max_running_requests and max_total_tokens must be positive".into());
        }
        if values[11] == 0 {
            return Err("max_inflight_materializations must be positive".into());
        }
        Ok(Self(values))
    }
    pub fn check(
        &self,
        demand: &Demand,
        count: u64,
        running: u64,
        individual: &[Demand],
        require_private: bool,
    ) -> Result<Vec<Violation>> {
        if !individual.is_empty() && individual.len() as u64 != count {
            return Err("per_request_demands must match request_count".into());
        }
        if self.0[6] > 0
            && count > 0
            && demand.private_pages()? > 0
            && individual.is_empty()
            && require_private
        {
            return Err("private page admission requires per_request_demands".into());
        }
        let v = &demand.values;
        let b = &self.0;
        let checks = [
            ("running_requests", running, b[0]),
            ("request_batch_size", count, b[2]),
            ("total_tokens", v[0], b[1]),
            ("model_batch_rows", v[1], b[3]),
            ("attention_work", v[4], b[4]),
            ("batched_kv_pages", demand.total_pages()?, b[5]),
            ("latent_bytes", v[5], b[7]),
            ("cache_bytes", v[6], b[8]),
            ("workspace_bytes", add(v[7], v[10])?, b[9]),
            ("output_bytes", v[8], b[10]),
            ("inflight_materializations", v[9], b[11]),
        ];
        let mut violations = checks
            .into_iter()
            .filter(|(_, r, l)| *l > 0 && r > l)
            .map(|(name, requested, limit)| Violation {
                resource: name.into(),
                requested,
                limit,
            })
            .collect::<Vec<_>>();
        if b[6] > 0 {
            for (index, item) in individual.iter().enumerate() {
                let requested = item.private_pages()?;
                if requested > b[6] {
                    violations.push(Violation {
                        resource: format!("private_pages[{index}]"),
                        requested,
                        limit: b[6],
                    });
                }
            }
            if individual.is_empty() && !require_private {
                let requested = demand.private_pages()?;
                let limit = b[6]
                    .checked_mul(count)
                    .ok_or("resource accounting overflow")?;
                if requested > limit {
                    violations.push(Violation {
                        resource: "private_pages".into(),
                        requested,
                        limit,
                    });
                }
            }
        }
        Ok(violations)
    }
}
#[derive(Clone, Debug)]
pub struct Lease {
    pub generation: u64,
    pub count: u64,
    pub demand: Demand,
    pub individual: Vec<Demand>,
    pub released: bool,
}
pub struct Admission {
    pub budget: Budget,
    leases: BTreeMap<String, Lease>,
    generation: u64,
    pub poison: Option<String>,
}
impl Admission {
    pub fn new(budget: Budget) -> Self {
        Self {
            budget,
            leases: BTreeMap::new(),
            generation: 0,
            poison: None,
        }
    }
    pub fn active(&self) -> Vec<(String, Lease)> {
        let mut leases = self
            .leases
            .iter()
            .filter(|(_, v)| !v.released)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect::<Vec<_>>();
        leases.sort_by_key(|(_, lease)| lease.generation);
        leases
    }
    pub fn active_demand(&self) -> Result<Demand> {
        Demand::combine(
            &self
                .leases
                .values()
                .filter(|v| !v.released)
                .map(|v| v.demand.clone())
                .collect::<Vec<_>>(),
            false,
        )
    }
    pub fn check(
        &self,
        demand: &Demand,
        count: u64,
        individual: &[Demand],
    ) -> Result<Vec<Violation>> {
        if let Some(reason) = &self.poison {
            return Err(reason.clone());
        }
        let running = self
            .leases
            .values()
            .filter(|v| !v.released)
            .try_fold(count, |a, v| add(a, v.count))?;
        self.budget.check(
            &Demand::combine(&[self.active_demand()?, demand.clone()], false)?,
            count,
            running,
            individual,
            true,
        )
    }
    pub fn acquire(
        &mut self,
        demand: Demand,
        count: u64,
        individual: Vec<Demand>,
        identity: impl FnOnce(u64, u64, &Demand) -> Result<String>,
    ) -> Result<(String, Lease)> {
        let violations = self.check(&demand, count, &individual)?;
        if !violations.is_empty() {
            return Err(format!(
                "resource budget exceeded: {}",
                violations
                    .iter()
                    .map(|v| format!("{}={}>{}", v.resource, v.requested, v.limit))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let generation = add(self.generation, 1)?;
        let id = identity(generation, count, &demand)?;
        if self.leases.contains_key(&id) {
            return Err("admission lease identity collision".into());
        }
        let lease = Lease {
            generation,
            count,
            demand,
            individual,
            released: false,
        };
        self.generation = generation;
        self.leases.insert(id.clone(), lease.clone());
        Ok((id, lease))
    }
    pub fn release(&mut self, id: &str) -> Result<Lease> {
        let lease = self.leases.get_mut(id).ok_or("unknown admission lease")?;
        if lease.released {
            return Err("admission lease is already released".into());
        }
        lease.released = true;
        Ok(lease.clone())
    }
    pub fn report_actual(&mut self, id: &str, actual: &Demand) -> Result<Vec<Violation>> {
        let lease = self.leases.get(id).ok_or("unknown admission lease")?;
        if lease.released {
            return Err("cannot report usage for a released lease".into());
        }
        let violations = self
            .budget
            .check(actual, lease.count, lease.count, &[], false)?;
        let mut reasons = violations
            .iter()
            .map(|v| format!("{}>{}", v.resource, v.limit))
            .collect::<Vec<_>>();
        for (index, name) in FIELDS[..10].iter().enumerate() {
            let allowance = if name.ends_with("_bytes") {
                lease.demand.values[10]
            } else {
                0
            };
            if u128::from(actual.values[index])
                > u128::from(lease.demand.values[index]) + u128::from(allowance)
            {
                reasons.push(format!("underestimated:{name}"));
            }
        }
        if !actual.shared.is_subset(&lease.demand.shared) {
            reasons.push("underestimated:shared_page_ids".into());
        }
        if !reasons.is_empty() {
            self.poison = Some(format!(
                "admission estimator is unsafe: {}",
                reasons.join(",")
            ));
        }
        Ok(violations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn demand(tokens: u64, pages: &[&str]) -> Demand {
        let mut v = [0; 11];
        v[0] = tokens;
        v[1] = 1;
        Demand::new(
            v,
            pages.iter().map(|s| s.to_string()).collect(),
            "test".into(),
        )
        .unwrap()
    }
    #[test]
    fn union_shared_sum_private_and_max_rank_envelope() {
        let mut a = demand(3, &["a", "b"]);
        a.values[2] = 2;
        let mut b = demand(5, &["b", "c"]);
        b.values[2] = 4;
        let sum = Demand::combine(&[a.clone(), b.clone()], false).unwrap();
        assert_eq!(sum.values[0], 8);
        assert_eq!(sum.total_pages().unwrap(), 9);
        let max = Demand::combine(&[a, b], true).unwrap();
        assert_eq!(max.values[0], 5);
        assert_eq!(max.total_pages().unwrap(), 7);
    }
    #[test]
    fn active_accounting_release_and_poison_are_one_authority() {
        let mut state = Admission::new(Budget::new([2, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]).unwrap());
        let d = demand(4, &[]);
        let (id, _) = state
            .acquire(d.clone(), 1, vec![d.clone()], |g, _, _| Ok(g.to_string()))
            .unwrap();
        assert!(!state.check(&demand(5, &[]), 1, &[]).unwrap().is_empty());
        assert!(state
            .report_actual(&id, &demand(5, &[]))
            .unwrap()
            .is_empty());
        assert!(state.check(&d, 1, &[]).is_err());
        state.release(&id).unwrap();
        assert!(state.release(&id).is_err());
        assert!(state.active().is_empty());
    }
    #[test]
    fn overflow_rejects_without_acquiring() {
        assert!(Demand::combine(&[demand(u64::MAX, &[]), demand(1, &[])], false).is_err());
        let budget = Budget::new([1, 10, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]).unwrap();
        let mut d = demand(1, &[]);
        d.values[2] = 1;
        assert!(budget.check(&d, 1, 1, &[], true).is_err());
        assert!(budget
            .check(&d, 1, 1, &[d.clone()], true)
            .unwrap()
            .is_empty());
    }
}

/// Whole-request admission survives local prepare and terminal output retention.
/// These are compute scheduling slots, never MM pages or physical IO proofs.
#[derive(Clone,Copy)]
pub struct RequestSnapshot {
    pub admitted: bool,
    pub stopped: bool,
    pub queued: bool,
    pub draining: bool,
    pub deadline: Option<u64>,
}
#[derive(Debug,PartialEq,Eq)]
pub enum RequestAction {Expire(usize),Drain(usize),Prepare(usize)}
pub fn plan_requests(rows:&[RequestSnapshot],capacity:Option<usize>,now:u64)
    ->Result<(Vec<usize>,Vec<RequestAction>)> {
    if capacity==Some(0) {return Err("active request capacity must be positive".into());}
    let active=rows.iter().filter(|row|row.admitted).count();
    let mut available=capacity.map_or(rows.len(),|limit|limit.saturating_sub(active));
    let mut admitted=Vec::new();let mut actions=Vec::new();
    for (index,row) in rows.iter().enumerate() {
        if row.stopped {continue;}
        let expired=row.deadline.is_some_and(|deadline|deadline<=now);
        if !row.admitted && expired {actions.push(RequestAction::Expire(index));continue;}
        if row.draining {continue;}
        if row.admitted && expired && !row.queued {actions.push(RequestAction::Drain(index));continue;}
        if !row.admitted {
            if available==0 {continue;}
            available-=1;admitted.push(index);
        }
        actions.push(RequestAction::Prepare(index));
    }
    Ok((admitted,actions))
}
#[cfg(test)]
mod request_tests {
    use super::*;
    fn row(admitted:bool)->RequestSnapshot {RequestSnapshot {admitted,stopped:false,queued:false,draining:false,deadline:None}}
    #[test]
    fn admission_remains_occupied_through_deferred_prepare_and_terminal_retention() {
        let mut rows=[row(true),row(false)];
        assert_eq!(plan_requests(&rows,Some(1),10).unwrap(),(vec![],vec![RequestAction::Prepare(0)]));
        rows[0].stopped=true;
        assert_eq!(plan_requests(&rows,Some(1),10).unwrap(),(vec![],vec![]));
        assert_eq!(plan_requests(&rows[1..],Some(1),10).unwrap(),(vec![0],vec![RequestAction::Prepare(0)]));
    }
    #[test]
    fn expiry_requires_drain_only_after_admission_and_never_restarts_pending_drain() {
        let mut rows=[row(false),row(true)];
        for row in &mut rows {row.deadline=Some(10);}
        assert_eq!(plan_requests(&rows,Some(1),10).unwrap(),(vec![],vec![RequestAction::Expire(0),RequestAction::Drain(1)]));
        rows[1].draining=true;
        assert_eq!(plan_requests(&rows,Some(1),11).unwrap(),(vec![],vec![RequestAction::Expire(0)]));
    }
}
