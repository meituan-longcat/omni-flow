//! Return only settled terminal-import grants owned by the original request.
use super::*;
use std::collections::BTreeSet;

impl NativeResources {
    pub(super) async fn release_scoped_output_imports_owned(
        &self,
        request: u64,
        names: &[String],
    ) -> Result<()> {
        // Admission may already be closed. Existing physical grants must still
        // be returnable through the original client, like external outputs.
        self.client.owner()?;
        let selected = names.iter().cloned().collect::<BTreeSet<_>>();
        if request == 0 || selected.len() != names.len() || names.len() > 256 {
            return Err(invalid("scoped output import identity/count"));
        }
        if selected.is_empty() {
            return Ok(());
        }
        loop {
            // Include existing peers while establishing the closure of each
            // shared Access. Never hold State while awaiting an entry gate.
            let cells = {
                let state = self.state.lock();
                let mut cells = state.tmp.iter().filter(|((id, _), _)| *id == request)
                    .map(|((_, name), cell)| (name.clone(), cell.clone())).collect::<Vec<_>>();
                cells.sort_by(|a, b| a.0.cmp(&b.0));
                cells
            };
            let mut entries = Vec::with_capacity(cells.len());
            for (_, cell) in &cells {
                entries.push(cell.lock_async().await);
            }
            let unchanged = || {
                let state = self.state.lock();
                state.tmp.iter().filter(|((id, _), _)| *id == request).count() == cells.len()
                    && cells.iter().all(|(name, cell)| state.tmp.get(&(request, name.clone()))
                        .is_some_and(|current| Arc::ptr_eq(current, cell)))
            };
            if !unchanged() {
                continue;
            }
            let mut accesses = Vec::new();
            let mut operations = BTreeSet::new();
            for ((name, _), entry) in cells.iter().zip(&entries) {
                if !selected.contains(name) {
                    continue;
                }
                if let Some(entry) = entry.as_ref() {
                    if entry.request != request || !entry.access_state.is_reading() || entry.view.device.is_some() {
                        return Err(DataFlowError::Busy("scoped output import is not a settled Host reader".into()));
                    }
                    operations.insert(entry.operation);
                    accesses.push(entry.view.access.clone());
                }
            }
            accesses.sort_by_key(|access| Arc::as_ptr(access) as usize);
            accesses.dedup_by(|a, b| Arc::ptr_eq(a, b));
            for ((name, _), entry) in cells.iter().zip(&entries) {
                if !selected.contains(name) && entry.as_ref().is_some_and(|entry|
                    accesses.iter().any(|access| Arc::ptr_eq(access, &entry.view.access))) {
                    return Err(DataFlowError::Busy("scoped output import shares an ordinary input grant".into()));
                }
            }
            let mut grants = Vec::with_capacity(accesses.len());
            for access in &accesses {
                grants.push(access.lock_async().await);
            }
            // A peer may have been installed while these gates were awaited.
            // Retry with its actual Entry rather than inferring exclusivity.
            if !unchanged() {
                continue;
            }
            {
                let state = self.state.lock();
                if state.aliases.iter().any(|((id, logical), physical)| *id == request
                    && ((selected.contains(physical) && !selected.contains(logical))
                        || (selected.contains(logical) && !selected.contains(physical)))) {
                    return Err(DataFlowError::Busy("scoped output import has an external logical alias".into()));
                }
            }
            // Hold every Access gate across this check and physical return.
            // In particular, an existing tensor cannot create a new view in
            // the interval between the zero-view check and grant completion.
            if cells.iter().zip(&entries).any(|((name, _), entry)| selected.contains(name)
                && entry.as_ref().is_some_and(|entry| entry.view.views.load(Ordering::Acquire) != 0)) {
                return Err(DataFlowError::Busy("scoped output imports still have live physical views".into()));
            }
            for grant in &mut grants {
                if let Some(grant) = grant.as_mut() {
                    grant.finish_async(None).await?;
                }
            }
            // These exact borrow operations are independent of ordinary
            // inputs. Failed acknowledgements leave their original entries
            // intact for the request's normal physical cleanup to observe.
            for operation in &operations {
                self.wait_terminal_async(request, *operation, true).await?;
            }
            for batch in operations.into_iter().collect::<Vec<_>>().chunks(256) {
                self.rpc_async("tmp", json!({"operation":"retire_operations",
                    "owner":self.client.owner()?,"request":request,"operations":batch})).await?;
            }
            // A settled copy can have published names before local descriptor
            // export failed. Return those names even if no Entry was installed.
            self.rpc_async("tmp", json!({"operation":"release_names",
                "owner":self.client.owner()?,"request":request,"names":names})).await?;
            for grant in &mut grants {
                grant.take();
            }
            for ((name, _), entry) in cells.iter().zip(&mut entries) {
                if selected.contains(name) {
                    entry.take();
                }
            }
            let mut state = self.state.lock();
            for (name, cell) in &cells {
                if selected.contains(name) && state.tmp.get(&(request, name.clone()))
                    .is_some_and(|current| Arc::ptr_eq(current, cell)) {
                    state.tmp.remove(&(request, name.clone()));
                }
            }
            state.aliases.retain(|(id, logical), physical| *id != request
                || (!selected.contains(logical) && !selected.contains(physical)));
            return Ok(());
        }
    }

    /// Early-release retired CPU prepared-output tmp buffers (e.g., checkpoint
    /// capture groups after durable publication) once no external views remain,
    /// freeing host tmp/staging capacity before downstream remote handoff.
    pub(crate) async fn release_prepared_group_outputs_owned(
        &self,
        request: u64,
        names: &[String],
        expected_views: usize,
    ) -> Result<()> {
        self.client.owner()?;
        let selected = names.iter().cloned().collect::<BTreeSet<_>>();
        if request == 0 || selected.len() != names.len() {
            return Err(invalid("prepared group output identity/count"));
        }
        if selected.is_empty() {
            return Ok(());
        }
        loop {
            let cells = {
                let state = self.state.lock();
                let mut cells = state.tmp.iter().filter(|((id, _), _)| *id == request)
                    .map(|((_, name), cell)| (name.clone(), cell.clone())).collect::<Vec<_>>();
                cells.sort_by(|a, b| a.0.cmp(&b.0));
                cells
            };
            let mut entries = Vec::with_capacity(cells.len());
            for (_, cell) in &cells {
                entries.push(cell.lock_async().await);
            }
            let unchanged = || {
                let state = self.state.lock();
                state.tmp.iter().filter(|((id, _), _)| *id == request).count() == cells.len()
                    && cells.iter().all(|(name, cell)| state.tmp.get(&(request, name.clone()))
                        .is_some_and(|current| Arc::ptr_eq(current, cell)))
            };
            if !unchanged() {
                continue;
            }
            let mut accesses = Vec::new();
            for ((name, _), entry) in cells.iter().zip(&entries) {
                if !selected.contains(name) {
                    continue;
                }
                if let Some(entry) = entry.as_ref() {
                    if entry.request != request
                        || entry.access_state != EntryAccess::Retired
                        || entry.view.device.is_some()
                    {
                        return Err(DataFlowError::Busy(
                            "prepared group output is not a retired Host buffer".into(),
                        ));
                    }
                    accesses.push(entry.view.access.clone());
                }
            }
            accesses.sort_by_key(|access| Arc::as_ptr(access) as usize);
            accesses.dedup_by(|a, b| Arc::ptr_eq(a, b));
            for ((name, _), entry) in cells.iter().zip(&entries) {
                if !selected.contains(name) && entry.as_ref().is_some_and(|entry|
                    accesses.iter().any(|access| Arc::ptr_eq(access, &entry.view.access))) {
                    return Err(DataFlowError::Busy(
                        "prepared group output shares an active grant with another field".into(),
                    ));
                }
            }
            let mut grants = Vec::with_capacity(accesses.len());
            for access in &accesses {
                grants.push(access.lock_async().await);
            }
            if !unchanged() {
                continue;
            }
            let expected_aliases: BTreeSet<(String, String)> = cells.iter().zip(&entries)
                .filter(|((name, _), _)| selected.contains(name))
                .filter_map(|((name, _), entry)| {
                    let op = entry.as_ref()?.operation;
                    let suffix = format!("#{op}");
                    let logical = name.strip_suffix(&suffix)?;
                    Some((logical.to_owned(), name.clone()))
                })
                .collect();
            {
                let state = self.state.lock();
                if state.aliases.iter().any(|((id, logical), physical)| *id == request
                    && ((selected.contains(physical)
                        && !selected.contains(logical)
                        && !expected_aliases.contains(&(logical.clone(), physical.clone())))
                        || (selected.contains(logical) && !selected.contains(physical)))) {
                    return Err(DataFlowError::Busy(
                        "prepared group output has an external logical alias".into(),
                    ));
                }
            }
            if cells.iter().zip(&entries).any(|((name, _), entry)| selected.contains(name)
                && entry.as_ref().is_some_and(|entry| entry.view.views.load(Ordering::Acquire) > expected_views)) {
                return Err(DataFlowError::Busy(
                    "prepared group outputs still have external physical views".into(),
                ));
            }
            for batch in names.chunks(256) {
                self.rpc_async("tmp", json!({"operation":"release_names",
                    "owner":self.client.owner()?,"request":request,"names":batch})).await?;
            }
            for grant in &mut grants {
                grant.take();
            }
            for ((name, _), entry) in cells.iter().zip(&mut entries) {
                if selected.contains(name) {
                    entry.take();
                }
            }
            let mut state = self.state.lock();
            for (name, cell) in &cells {
                if selected.contains(name) && state.tmp.get(&(request, name.clone()))
                    .is_some_and(|current| Arc::ptr_eq(current, cell)) {
                    state.tmp.remove(&(request, name.clone()));
                }
            }
            state.aliases.retain(|(id, logical), physical| *id != request
                || (!selected.contains(logical) && !selected.contains(physical)));
            return Ok(());
        }
    }
}
