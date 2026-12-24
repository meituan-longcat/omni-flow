//! Exact-layout local migration through canonical replica IO and session CAS.
use super::*;
impl SessionStore {
    pub async fn relocate_replicas(
        &self,
        scope: &RequestScope,
        token: SessionToken,
        expected: u64,
        source: &ReplicaKey,
        target: &ReplicaKey,
    ) -> Result<u64> {
        self.check_scope(scope)?;
        source.validate()?;
        target.validate()?;
        if source == target || source.layout != target.layout {
            return Err(DataFlowError::Invalid(
                "relocation requires distinct exact-layout replicas".into(),
            ));
        }
        let session = self.session(token)?;
        let (old, epoch) = {
            let state = session.lock();
            CommitVersion::Exact(expected).check(&state, token, Some(scope))?;
            state.pages.require_local_publication()?;
            (state.state.clone(), state.writer_epoch)
        };
        let mut identities = HashSet::new();
        let mut updates = Vec::new();
        for (name, chain) in &old.streams {
            if !chain.iter().any(|p| p.replica() == source) {
                continue;
            }
            let pages = chain
                .iter()
                .map(|p| {
                    let replica = if p.replica() == source {
                        identities.insert(p.page().clone());
                        target.clone()
                    } else {
                        p.replica().clone()
                    };
                    PageRef {
                        page: p.page().clone(),
                        replica,
                    }
                })
                .collect();
            updates.push(StreamUpdate {
                stream: name.clone(),
                start: 0,
                pages,
            });
        }
        if identities.is_empty() {
            return Err(DataFlowError::NotFound("session relocation source".into()));
        }
        self.capacity.check_commit_footprint(
            updates
                .iter()
                .flat_map(|u| u.pages.iter())
                .map(|p| self.replicas.resolve_replica(&p.page,&p.replica).map(Arc::new)).collect::<Result<Vec<_>>>()?,
            0,
            &old,
        )?;
        let copies = identities
            .into_iter()
            .map(|p| (p, source.clone(), target.clone()))
            .collect::<Vec<_>>();
        let mut held = HashMap::new();
        for wave in copies.chunks(128) {
            self.check_scope(scope)?;
            let results = self.replicas.copy_batch(wave).await?;
            for ((identity, _, target), result) in wave.iter().zip(results) {
                let lease=Arc::new(result?);
                held.insert(self.replicas.address_from_source(identity,target,&lease)?,lease);
            }
        }
        self.check_scope(scope)?;
        self.commit_versioned_sources(
            token,
            CommitVersion::Exact(expected),
            updates,
            Some(scope),
            0,
            &held,
            |current, _, _| Ok(current.attachment.clone()),
            || {
                if session.lock().writer_epoch != epoch {
                    return Err(DataFlowError::Stale(
                        "session writer changed during relocation".into(),
                    ));
                }
                Ok(())
            },
        )
    }
}
