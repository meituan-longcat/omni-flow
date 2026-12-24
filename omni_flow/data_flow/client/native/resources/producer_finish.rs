//! Interface completion settles only the original producers named by its owner.
//! Yielded immutable snapshots keep their independent canonical bindings; no
//! replacement reader is needed merely to finish an interface.
use super::*;

impl NativeResources {
    /// Join and retire explicit producer operations after the business interface
    /// (including iterator close) has returned. `streams` must contain the actual
    /// completion stream for each device, including work accepted before cancel.
    /// This does not release names or mappings and never closes another scope's
    /// producers merely because they share a request.
    pub(crate) async fn finish_tmp_producers_owned(
        &self,request:u64,operations:&[u64],streams:&HashMap<u32,u64>,cancel:bool,
    )->Result<()> {
        self.check()?;
        let operations=operations.iter().copied().collect::<std::collections::BTreeSet<_>>();
        if operations.is_empty() {return Ok(());}
        let cells={
            let state=self.state.lock();
            let mut cells=state.tmp.iter().filter(|((r,_),cell)|*r==request
                && cell.published.get().is_some_and(|(operation,_)|operations.contains(operation)))
                .map(|((_,name),cell)|(name.clone(),cell.clone())).collect::<Vec<_>>();
            cells.sort_by(|a,b|a.0.cmp(&b.0));cells
        };
        let mut entries=Vec::with_capacity(cells.len());
        for (_,cell) in &cells {entries.push(cell.lock_async().await);}
        for operation in &operations {
            let indices=cells.iter().enumerate().filter_map(|(index,(_,cell))|
                cell.published.get().is_some_and(|(original,_)|original==operation).then_some(index))
                .collect::<Vec<_>>();
            if indices.is_empty() {return Err(DataFlowError::Stale("interface producer no longer belongs to the original request".into()));}
            // A legacy explicit producer-to-reader transition already validated
            // and retired this producer. Its replacement read grant is unrelated
            // to the scope's remaining write-completion obligation.
            let writing=indices.iter().copied().filter(|index|entries[*index].as_ref()
                .is_some_and(|entry|entry.access_state==EntryAccess::Writing && entry.operation==*operation))
                .collect::<Vec<_>>();
            if writing.is_empty() {continue;}
            if cancel {
                let deadline=Instant::now()+Duration::from_secs(30);
                let mut delay=Duration::from_micros(250);
                loop {
                    match self.rpc_async("tmp",json!({"operation":"cancel_producers","owner":self.client.owner()?,
                        "request":request,"operations":[operation]})).await {
                        Ok(_)=>break,
                        Err(error @ DataFlowError::Busy(_))=> {
                            if Instant::now()>=deadline {return Err(error);}
                            omni_native_runtime::io::sleep(delay).await?;
                            delay=(delay*2).min(Duration::from_millis(10));
                        },
                        Err(error)=>return Err(error),
                    }
                }
            }
            let mut accesses=writing.iter().map(|index| {
                let entry=entries[*index].as_ref().unwrap();
                (entry.view.access.clone(),entry.view.device)
            }).collect::<Vec<_>>();
            accesses.sort_by_key(|(access,_)|Arc::as_ptr(access) as usize);
            accesses.dedup_by(|a,b|Arc::ptr_eq(&a.0,&b.0));
            for (access,device) in &accesses {
                let mut grant=access.lock_async().await;
                grant.as_mut().ok_or_else(||DataFlowError::Stale("interface producer access closed before terminal receipt".into()))?
                    .finish_async(device.and_then(|device|streams.get(&device).copied())).await?;
            }
            // Keep the original completed grant and receipt on every failure.
            // In particular logical cancellation never substitutes for physical
            // drain, and a failed retirement remains retryable by the same owner.
            self.wait_terminal_async(request,*operation,cancel).await?;
            self.retire_tmp_async(request,&[*operation]).await?;
            for index in writing {entries[index].as_mut().unwrap().access_state=EntryAccess::Retired;}
        }
        Ok(())
    }
}
