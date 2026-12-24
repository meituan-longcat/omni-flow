//! Batch membership and physical-drain observations shared by compute adapters.
//! Completion is supplied only after the original owned computation has joined;
//! this registry neither releases MM resources nor creates an executor.
use omni_native_runtime::{
    io::receipt::Receipt,
    promise::{promise, Resolver},
};
use std::collections::{HashMap, HashSet};

/// Resolve one physical batch before any request is advanced. This is an
/// immutable mapping, not a second completion/resource owner. Input order is
/// preserved even when an executor returns results in a different order.
pub fn route_results(
    plans: &[(String, String)],
    results: &[String],
    aborted: &[String],
) -> Result<Vec<Option<usize>>, String> {
    let mut by_plan = HashMap::with_capacity(plans.len());
    let mut by_generation = HashMap::with_capacity(plans.len());
    for (index, (plan, generation)) in plans.iter().enumerate() {
        if by_plan.insert(plan.as_str(), index).is_some()
            || by_generation.insert(generation.as_str(), index).is_some()
        {
            return Err("batch contains duplicate plan or request identity".into());
        }
    }
    let mut resolved = vec![false; plans.len()];
    let mut routes = vec![None; plans.len()];
    for generation in aborted {
        let index = *by_generation.get(generation.as_str())
            .ok_or("batched result contains unknown request work")?;
        if std::mem::replace(&mut resolved[index], true) {
            return Err("batched result resolves a request more than once".into());
        }
    }
    for (result_index, plan) in results.iter().enumerate() {
        let index = *by_plan.get(plan.as_str())
            .ok_or("batched result contains unknown request work")?;
        if std::mem::replace(&mut resolved[index], true) {
            return Err("batched request cannot be both completed and aborted or completed twice".into());
        }
        routes[index] = Some(result_index);
    }
    if resolved.iter().any(|resolved| !resolved) {
        return Err("batched result must resolve every planned request".into());
    }
    Ok(routes)
}

struct Batch {
    ticket: u64,
    generations: HashSet<String>,
    completion: Receipt<Result<(), String>>,
    resolver: Option<Resolver<Result<(), String>>>,
}
#[derive(Default)]
pub struct Batches {
    next: u64,
    active: HashMap<String, Batch>,
    aborted: HashSet<String>,
    sealed: bool,
}
impl Batches {
    pub fn begin(&mut self, id: String, generations: Vec<String>) -> Result<u64, String> {
        if self.sealed {return Err("compute batch admission is sealed".into());}
        if id.is_empty() || generations.is_empty() || generations.iter().any(String::is_empty) {
            return Err("batch and generation identities must be non-empty".into());
        }
        if self.active.contains_key(&id) {
            return Err("batch is already active".into());
        }
        let ticket = self.next.checked_add(1).ok_or("batch ticket overflow")?;
        let (resolver, pending) = promise();
        self.active.insert(
            id,
            Batch {
                ticket,
                generations: generations.into_iter().collect(),
                completion: Receipt::new(pending),
                resolver: Some(resolver),
            },
        );
        self.next = ticket;
        Ok(ticket)
    }
    pub fn complete(
        &mut self,
        id: &str,
        ticket: u64,
    ) -> Result<Resolver<Result<(), String>>, String> {
        if self
            .active
            .get(id)
            .is_none_or(|batch| batch.ticket != ticket || batch.resolver.is_none())
        {
            return Err("batch completion lost original activation".into());
        }
        let batch = self.active.remove(id).expect("validated original batch");
        for generation in &batch.generations {
            if !self
                .active
                .values()
                .any(|other| other.generations.contains(generation))
            {
                self.aborted.remove(generation);
            }
        }
        Ok(batch.resolver.expect("validated original completion"))
    }
    /// An observation failure must wake waiters without retiring physical
    /// membership. Retain the original receipt so later abort/close calls see
    /// the same uncertainty instead of treating the endpoint as idle.
    pub fn quarantine(
        &mut self,
        id: &str,
        ticket: u64,
    ) -> Result<Resolver<Result<(), String>>, String> {
        let resolver = self.active
            .get_mut(id)
            .filter(|batch| batch.ticket == ticket)
            .and_then(|batch| batch.resolver.take())
            .ok_or_else(|| "batch completion lost original activation".to_owned())?;
        // The shared executor may still be using its numerical workspace.
        // Accepted peers retain their own receipts, but no new work may enter.
        self.sealed = true;
        Ok(resolver)
    }
    pub fn abort(&mut self, generation: &str) -> (bool, Vec<Receipt<Result<(), String>>>) {
        let receipts = self
            .active
            .values()
            .filter(|batch| batch.generations.contains(generation))
            .map(|batch| batch.completion.clone())
            .collect::<Vec<_>>();
        let first = !receipts.is_empty() && self.aborted.insert(generation.into());
        (first, receipts)
    }
    pub fn is_aborted(&self, generation: &str) -> bool {
        self.aborted.contains(generation)
    }
    pub fn active(&self) -> Vec<String> {
        self.active.keys().cloned().collect()
    }
    pub fn aborted(&self) -> Vec<String> {
        self.aborted.iter().cloned().collect()
    }
    pub fn seal_idle(&mut self) -> Result<(),String> {
        if !self.active.is_empty() {return Err("cannot stop endpoint with an active physical batch".into());}
        self.sealed=true;Ok(())
    }
    pub fn reopen(&mut self) -> Result<(),String> {
        if !self.active.is_empty() {return Err("cannot reopen active compute batches".into());}
        self.sealed=false;Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::task::block_on;
    #[test]
    fn result_routes_preserve_plan_order_and_reject_partial_or_ambiguous_completion() {
        let plans=vec![("a".into(),"request-a".into()),("b".into(),"request-b".into())];
        assert_eq!(route_results(&plans,&["b".into(),"a".into()],&[]).unwrap(),vec![Some(1),Some(0)]);
        assert_eq!(route_results(&plans,&["b".into()],&["request-a".into()]).unwrap(),vec![None,Some(0)]);
        for (results,aborted) in [
            (vec!["a"],vec![]),
            (vec!["a","a","b"],vec![]),
            (vec!["a","b"],vec!["request-a"]),
            (vec!["b"],vec!["request-a","request-a"]),
            (vec!["a","foreign"],vec![]),
            (vec!["a"],vec!["foreign"]),
        ] {
            assert!(route_results(&plans,&results.into_iter().map(str::to_owned).collect::<Vec<_>>(),
                &aborted.into_iter().map(str::to_owned).collect::<Vec<_>>()).is_err());
        }
        assert!(route_results(&[plans[0].clone(),plans[0].clone()],&["a".into()],&[]).is_err());
    }
    #[test]
    fn unknown_completion_retains_membership_and_original_error() {
        let mut owner = Batches::default();
        let ticket = owner.begin("batch".into(), vec!["request".into()]).unwrap();
        let (_, original) = owner.abort("request");
        owner.quarantine("batch", ticket).unwrap().resolve(Err("unknown IO fence".into()));
        assert_eq!(owner.active(), vec!["batch"]);
        assert!(owner.seal_idle().is_err());
        assert!(owner.reopen().is_err());
        assert!(owner.complete("batch", ticket).is_err());
        assert!(owner.begin("batch".into(), vec!["request".into()]).is_err());
        assert!(owner.begin("new-batch".into(), vec!["peer".into()]).is_err());
        let (_, repeated) = owner.abort("request");
        for receipt in original.into_iter().chain(repeated) {
            assert_eq!(block_on(receipt.observe(true)).unwrap(), Some(Err("unknown IO fence".into())));
        }
    }
    #[test]
    fn quarantined_batch_does_not_prevent_accepted_peer_from_draining() {
        let mut owner = Batches::default();
        let first = owner.begin("unknown".into(), vec!["first".into()]).unwrap();
        let peer = owner.begin("peer".into(), vec!["second".into()]).unwrap();
        let (_, peer_receipts) = owner.abort("second");
        owner.quarantine("unknown", first).unwrap().resolve(Err("unknown IO".into()));
        owner.complete("peer", peer).unwrap().resolve(Ok(()));
        assert_eq!(owner.active(), vec!["unknown"]);
        assert!(!owner.is_aborted("second"));
        assert_eq!(block_on(peer_receipts[0].observe(true)).unwrap(), Some(Ok(())));
        assert!(owner.seal_idle().is_err());
    }
    #[test]
    fn overlapping_batches_keep_abort_until_last_physical_completion() {
        let mut owner = Batches::default();
        let first = owner.begin("a".into(), vec!["request".into()]).unwrap();
        let second = owner.begin("b".into(), vec!["request".into()]).unwrap();
        let (accepted, receipts) = owner.abort("request");
        assert!(accepted);
        assert_eq!(receipts.len(), 2);
        assert!(!owner.abort("request").0);
        owner.complete("a", first).unwrap().resolve(Ok(()));
        assert!(owner.is_aborted("request"));
        assert_eq!(
            receipts
                .iter()
                .filter(|receipt| block_on(receipt.observe(false)).unwrap().is_some())
                .count(),
            1
        );
        owner.complete("b", second).unwrap().resolve(Ok(()));
        assert!(!owner.is_aborted("request"));
        for receipt in receipts {
            assert_eq!(block_on(receipt.observe(true)).unwrap(), Some(Ok(())));
        }
    }
    #[test]
    fn stale_completion_cannot_finish_reused_batch_identity() {
        let mut owner = Batches::default();
        let old = owner.begin("batch".into(), vec!["request".into()]).unwrap();
        owner.complete("batch", old).unwrap().resolve(Ok(()));
        let current = owner.begin("batch".into(), vec!["request".into()]).unwrap();
        assert!(owner.complete("batch", old).is_err());
        assert_eq!(owner.active().len(), 1);
        owner.complete("batch", current).unwrap().resolve(Ok(()));
    }
}
