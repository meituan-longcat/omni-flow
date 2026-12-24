//! Shared bounded compatible-work scheduler. Opaque payloads remain caller owned;
//! queue membership, admission and dispatch ordering are native state.
use crate::{
    admission::{Admission, Demand, Lease},
    fairness::Fairness,
};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone)]
pub struct Candidate<T> {
    pub payload: T,
    pub invocation: String,
    pub request: String,
    pub session: String,
    pub compatibility: String,
    pub collective: Vec<String>,
    pub chunk: Option<u64>,
    pub priority: i64,
    pub deadline: Option<u64>,
    pub enqueued: u64,
    pub ready: u64,
    pub backpressured: bool,
    pub fusible: bool,
    pub initial: bool,
    pub rows: u64,
    pub requests_limit: u64,
    pub rows_limit: u64,
    pub tokens_limit: u64,
    pub demand: Demand,
}
#[derive(Clone)]
struct Entry<T> {
    sequence: u64,
    candidate: Candidate<T>,
}
#[derive(Clone, Copy)]
pub struct Config {
    pub capacity: usize,
    pub scan: usize,
    pub wait: u64,
    pub initial_wait: u64,
}
#[derive(Clone)]
pub struct Plan<T, P> {
    pub generation: u64,
    pub candidates: Vec<Candidate<T>>,
    pub demand: Demand,
    pub lease_id: String,
    pub lease: Lease,
    pub projection: Option<(String, P)>,
}
pub struct Tick<T> {
    pub generation: Option<u64>,
    pub expired: Vec<T>,
    pub skips: usize,
}
#[derive(Debug)]
pub enum Error {
    Invalid(String),
    Full,
    Duplicate(String),
    Order,
    Unschedulable(String),
    Admission(String),
    Poison(String),
}
impl From<String> for Error {
    fn from(value: String) -> Self {
        Self::Admission(value)
    }
}
pub type Result<T> = std::result::Result<T, Error>;
pub struct Scheduler<T, P> {
    pub config: Config,
    queue: Vec<Entry<T>>,
    pub inflight: BTreeMap<u64, Plan<T, P>>,
    sequence: u64,
    generation: u64,
    dispatched: u64,
    requests: u64,
    skips: u64,
    expired: u64,
}
impl<T: Clone, P: Clone> Scheduler<T, P> {
    pub fn new(config: Config) -> Result<Self> {
        if config.capacity == 0 || config.scan == 0 {
            return Err(Error::Invalid(
                "queue size and HOL scan limit must be positive".into(),
            ));
        }
        Ok(Self {
            config,
            queue: vec![],
            inflight: BTreeMap::new(),
            sequence: 0,
            generation: 0,
            dispatched: 0,
            requests: 0,
            skips: 0,
            expired: 0,
        })
    }
    pub fn waiting(&self) -> Vec<T> {
        self.queue
            .iter()
            .map(|e| e.candidate.payload.clone())
            .collect()
    }
    pub fn metrics(&self) -> (usize, usize, u64, u64, u64, u64) {
        (
            self.queue.len(),
            self.inflight.len(),
            self.dispatched,
            self.requests,
            self.skips,
            self.expired,
        )
    }
    pub fn submit(&mut self, candidate: Candidate<T>, admission: &Admission) -> Result<()> {
        if self.queue.len() >= self.config.capacity {
            return Err(Error::Full);
        }
        let existing = self
            .queue
            .iter()
            .map(|e| &e.candidate)
            .chain(self.inflight.values().flat_map(|p| &p.candidates));
        let mut last_chunk = None;
        for original in existing {
            if original.invocation == candidate.invocation {
                return Err(Error::Duplicate(candidate.invocation));
            }
            if original.session == candidate.session {
                last_chunk = last_chunk.max(original.chunk);
            }
        }
        if candidate
            .chunk
            .zip(last_chunk)
            .is_some_and(|(next, prior)| next <= prior)
        {
            return Err(Error::Order);
        }
        let violations = admission.budget.check(
            &candidate.demand,
            1,
            1,
            std::slice::from_ref(&candidate.demand),
            true,
        )?;
        if !violations.is_empty() {
            return Err(Error::Unschedulable(
                violations
                    .iter()
                    .map(|v| format!("{}={}>{}", v.resource, v.requested, v.limit))
                    .collect::<Vec<_>>()
                    .join(", "),
            ));
        }
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("scheduler sequence overflow".into()))?;
        self.queue.push(Entry {
            sequence: self.sequence,
            candidate,
        });
        Ok(())
    }
    pub fn abort_queued(&mut self, request: &str) -> Vec<T> {
        let mut removed = vec![];
        self.queue.retain(|e| {
            if e.candidate.request == request {
                removed.push(e.candidate.payload.clone());
                false
            } else {
                true
            }
        });
        removed
    }
    pub fn schedule(
        &mut self,
        now: u64,
        admission: &mut Admission,
        fairness: &mut Fairness,
    ) -> Result<Tick<T>> {
        let mut expired = vec![];
        self.queue.retain(|e| {
            if e.candidate.deadline.is_some_and(|d| d <= now) {
                expired.push(e.candidate.payload.clone());
                false
            } else {
                true
            }
        });
        self.expired += expired.len() as u64;
        let busy = self
            .inflight
            .values()
            .flat_map(|p| p.candidates.iter().map(|c| c.session.as_str()))
            .collect::<BTreeSet<_>>();
        let mut sessions = BTreeSet::new();
        let mut ranked = self
            .queue
            .iter()
            .filter(|e| sessions.insert(e.candidate.session.as_str()))
            .filter(|e| {
                e.candidate.ready <= now
                    && !e.candidate.backpressured
                    && !busy.contains(e.candidate.session.as_str())
            })
            .cloned()
            .collect::<Vec<_>>();
        ranked.sort_by_key(|e| {
            let c = &e.candidate;
            fairness.rank(
                &c.session, c.priority, c.deadline, c.enqueued, now, e.sequence,
            )
        });
        let Some(first) = ranked.first().map(|e| &e.candidate) else {
            return Ok(Tick {
                generation: None,
                expired,
                skips: 0,
            });
        };
        let wait = if first.initial {
            self.config.wait.max(self.config.initial_wait)
        } else {
            self.config.wait
        };
        let compatible = ranked
            .iter()
            .map(|e| &e.candidate)
            .filter(|c| c.compatibility == first.compatibility)
            .collect::<Vec<_>>();
        let saturated = compatible.len() as u64 >= first.requests_limit
            || compatible.iter().map(|c| u128::from(c.rows)).sum::<u128>()
                >= u128::from(first.rows_limit)
            || compatible
                .iter()
                .map(|c| u128::from(c.demand.values[0]))
                .sum::<u128>()
                >= u128::from(first.tokens_limit);
        let until = u128::from(first.enqueued) + u128::from(wait);
        if wait > 0
            && !saturated
            && u128::from(now) < until
            && first.deadline.is_none_or(|d| u128::from(d) > until)
        {
            return Ok(Tick {
                generation: None,
                expired,
                skips: 0,
            });
        }
        ranked.truncate(self.config.scan);
        if let Some(reason) = &admission.poison {
            return Err(Error::Poison(reason.clone()));
        }
        let mut anchor = None;
        for (index, entry) in ranked.iter().enumerate() {
            let demand = &entry.candidate.demand;
            if admission
                .check(demand, 1, std::slice::from_ref(demand))?
                .is_empty()
            {
                anchor = Some(index);
                break;
            }
        }
        let Some(anchor) = anchor else {
            let skips = ranked.len();
            self.skips += skips as u64;
            return Ok(Tick {
                generation: None,
                expired,
                skips,
            });
        };
        let head = &ranked[anchor].candidate;
        let mut selected = vec![ranked[anchor].clone()];
        let mut combined = head.demand.clone();
        let (mut requests, mut rows, mut tokens) =
            (head.requests_limit, head.rows_limit, head.tokens_limit);
        if head.fusible {
            for entry in &ranked[anchor + 1..] {
                let c = &entry.candidate;
                if !c.fusible
                    || c.compatibility != head.compatibility
                    || c.collective != head.collective
                {
                    continue;
                }
                let limits = (
                    requests.min(c.requests_limit),
                    rows.min(c.rows_limit),
                    tokens.min(c.tokens_limit),
                );
                if selected.len() as u64 + 1 > limits.0
                    || u128::from(combined.values[1]) + u128::from(c.demand.values[1])
                        > u128::from(limits.1)
                    || u128::from(combined.values[0]) + u128::from(c.demand.values[0])
                        > u128::from(limits.2)
                {
                    continue;
                }
                let mut demands = selected
                    .iter()
                    .map(|e| e.candidate.demand.clone())
                    .collect::<Vec<_>>();
                demands.push(c.demand.clone());
                let proposed = Demand::combine(&demands, false)?;
                if !admission
                    .check(&proposed, demands.len() as u64, &demands)?
                    .is_empty()
                {
                    continue;
                }
                selected.push(entry.clone());
                combined = proposed;
                (requests, rows, tokens) = limits;
            }
        }
        let generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("scheduler generation overflow".into()))?;
        // Check service-counter overflow before acquiring the original permit.
        for entry in &selected {
            let c = &entry.candidate;
            fairness
                .service(&c.session)
                .checked_add(c.demand.values[0].max(1))
                .ok_or_else(|| Error::Invalid("fairness service accounting overflow".into()))?;
        }
        let demands = selected
            .iter()
            .map(|e| e.candidate.demand.clone())
            .collect::<Vec<_>>();
        let combined = Demand::combine(&demands, false)?;
        let (lease_id, lease) = admission.acquire(
            combined.clone(),
            demands.len() as u64,
            demands,
            crate::admission::lease_identity,
        )?;
        let sequences = selected.iter().map(|e| e.sequence).collect::<BTreeSet<_>>();
        let skips = anchor
            + ranked[anchor + 1..]
                .iter()
                .filter(|e| !sequences.contains(&e.sequence))
                .count();
        self.queue.retain(|e| !sequences.contains(&e.sequence));
        let candidates = selected
            .into_iter()
            .map(|e| e.candidate)
            .collect::<Vec<_>>();
        for c in &candidates {
            fairness.account(&c.session, c.demand.values[0])?;
        }
        self.generation = generation;
        self.dispatched += 1;
        self.requests += candidates.len() as u64;
        self.skips += skips as u64;
        self.inflight.insert(
            generation,
            Plan {
                generation,
                candidates,
                demand: combined,
                lease_id,
                lease,
                projection: None,
            },
        );
        Ok(Tick {
            generation: Some(generation),
            expired,
            skips,
        })
    }
    pub fn remove(&mut self, digest: &str) -> Result<Plan<T, P>> {
        let generation = self
            .inflight
            .iter()
            .find(|(_, p)| p.projection.as_ref().is_some_and(|(id, _)| id == digest))
            .map(|(g, _)| *g)
            .ok_or_else(|| Error::Invalid("batch plan is not in flight".into()))?;
        Ok(self.inflight.remove(&generation).unwrap())
    }
}
