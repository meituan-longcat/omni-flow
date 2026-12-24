//! Address-free scope and chunked publication over the ORIGINAL BlobStore.
//! A pending writer lives in its original BlobScope.Record, with the same
//! producer operation, quota and Host grant. There is no upload/request map.
use super::*;
use omni_native_runtime::{
    media_scope::{Command, Failure, Reply, Scope, CHUNK_BYTES},
    service_abi::{ExecutionContract, ExportedService, Service, ServiceFuture},
};

pub(super) struct PendingWrite {
    grant: Option<host::HostGrant>,
    written: usize,
    kind: String,
    mime: String,
    media_id: String,
}
impl PendingWrite {
    pub(super) async fn close_grant(&mut self) -> Result<()> {
        if let Some(grant) = self.grant.as_mut() {
            // Chunk copies are synchronous Host writes completed before their
            // service replies. No GPU/foreign address enters this writer.
            unsafe {
                grant.close_async().await?;
            }
        }
        self.grant = None;
        Ok(())
    }
}
fn failure(error: DataFlowError) -> Failure {
    let unconfirmed = !matches!(
        &error,
        DataFlowError::Invalid(_)
            | DataFlowError::OperationFailed(_)
            | DataFlowError::RemoteBusy(_)
            | DataFlowError::MissingReplica
            | DataFlowError::DeviceCapacity(_)
            | DataFlowError::Metadata(_)
            | DataFlowError::NotFound(_)
            | DataFlowError::Capacity(_)
            | DataFlowError::Exhausted(_)
            | DataFlowError::Cancelled
            | DataFlowError::Stale(_)
            | DataFlowError::Busy(_)
    );
    Failure {
        unconfirmed,
        message: error.to_string(),
    }
}
struct ScopeService(Arc<BlobStore>);
impl Service for ScopeService {
    fn execution_contract(&self) -> ExecutionContract {
        ExecutionContract::NATIVE
    }
    fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
        let store = self.0.clone();
        Box::pin(async move {
            let result = async {
                let command = Command::decode(&bytes).map_err(|error| invalid(&error.message))?;
                match command {
                    Command::Describe => Ok(Reply::Capabilities {
                        chunk: CHUNK_BYTES as u64,
                    }),
                    Command::DescribeImport => Ok(Reply::ImportCapabilities {
                        batch: omni_native_runtime::media_scope::IMPORT_BATCH as u64,
                    }),
                    Command::Import { scope, uris } => {
                        let handle = store.service_handle(scope)?;
                        Ok(Reply::References(handle.import_service_uris(uris).await?))
                    }
                    Command::Create { name, session } => {
                        // Never register or resurrect a named request here.
                        let request = store.client.resolve_named_request(&name, Some(&session))?;
                        let handle = store.scope_handle_async(request).await?;
                        let id = handle.scope.id;
                        let mut scopes = store.scopes.lock();
                        let entry = scopes.get_mut(&id).ok_or_else(|| {
                            DataFlowError::Stale(
                                "original media scope disappeared during creation".into(),
                            )
                        })?;
                        if entry.scope.request != request || entry.service_handle.is_some() {
                            return Err(invalid("original media scope identity differs"));
                        }
                        entry.service_handle = Some(handle);
                        Ok(Reply::Scope(Scope { request, id }))
                    }
                    Command::Begin {
                        scope,
                        kind,
                        mime,
                        len,
                        media_id,
                    } => {
                        let handle = store.service_handle(scope)?;
                        let len = usize::try_from(len)
                            .map_err(|_| invalid("media write length overflow"))?;
                        let record = handle
                            .begin_service_write(kind, mime, len, media_id)
                            .await?;
                        Ok(Reply::Writer(record))
                    }
                    Command::Write {
                        scope,
                        record,
                        offset,
                        bytes,
                    } => {
                        store
                            .service_handle(scope)?
                            .write_service_chunk(&record, offset, bytes)
                            .await?;
                        Ok(Reply::Written)
                    }
                    Command::Finish { scope, record } => {
                        let reference = store
                            .service_handle(scope)?
                            .finish_service_write(&record)
                            .await?;
                        Ok(Reply::Reference(reference.to_uri()?))
                    }
                    Command::Release { scope } => {
                        let handle = {
                            let scopes = store.scopes.lock();
                            match scopes.get(&scope.id) {
                                None => None, // original success already removed it; retry is idempotent
                                Some(entry) if entry.scope.request == scope.request => {
                                    Some(entry.service_handle.clone().ok_or_else(|| {
                                        invalid("scope is not owned by this media service")
                                    })?)
                                }
                                Some(_) => {
                                    return Err(DataFlowError::Stale(
                                        "media scope generation differs".into(),
                                    ))
                                }
                            }
                        };
                        if let Some(handle) = handle {
                            handle.release_async().await?;
                        }
                        Ok(Reply::Released)
                    }
                }
            }
            .await;
            let reply = match result {
                Ok(reply) => reply,
                Err(error) => Reply::Failed(failure(error)),
            };
            reply.encode().unwrap_or_else(|error| {
                Reply::Failed(Failure::unknown(error.message))
                    .encode()
                    .unwrap_or_default()
            })
        })
    }
}
impl BlobStore {
    pub fn scope_service(self: &Arc<Self>) -> ExportedService {
        ExportedService::new(Arc::new(ScopeService(self.clone())))
    }
    /// Local object projection only. This returns the same original holder;
    /// it never creates a scope, imports bytes or mints another release owner.
    pub fn service_handle(&self, token: Scope) -> Result<Arc<BlobHandle>> {
        self.check()?;
        let scopes = self.scopes.lock();
        let entry = scopes
            .get(&token.id)
            .filter(|entry| entry.scope.request == token.request)
            .ok_or_else(|| {
                DataFlowError::Stale("original media scope/generation is not live".into())
            })?;
        entry
            .service_handle
            .clone()
            .ok_or_else(|| invalid("scope is not owned by this media service"))
    }
}
impl BlobHandle {
    async fn import_service_uris(&self, uris: Vec<String>) -> Result<Vec<String>> {
        if uris.is_empty() || uris.len() > omni_native_runtime::media_scope::IMPORT_BATCH {
            return Err(invalid("media import batch bound"));
        }
        // Validate the entire frame before the first import. All accepted work
        // is already anchored in this service-owned original scope, including
        // a partially successful frame and an unconfirmed response.
        let references = uris.iter().map(|uri| BlobRef::from_uri(uri)).collect::<Result<Vec<_>>>()?;
        let _active = self.active.enter().map_err(DataFlowError::Stale)?;
        let mut groups: Vec<Vec<(usize, BlobRef)>> = Vec::new();
        for (index, reference) in references.into_iter().enumerate() {
            if let Some(group) = groups.iter_mut().find(|group|
                batch::same_source(&group[0].1, &reference)
                && group.iter().all(|(_, other)| other.source.name != reference.source.name)) {
                group.push((index, reference));
            } else {
                groups.push(vec![(index, reference)]);
            }
        }
        let mut values = vec![String::new(); uris.len()];
        for group in groups {
            let inputs = group.iter().map(|(_, reference)| reference.clone()).collect::<Vec<_>>();
            let imported = self.scope.import_batch_async(&inputs).await?;
            if imported.len() != group.len() {
                return Err(DataFlowError::Quarantined("media import result extent differs; original scope retained".into()));
            }
            for ((index, _), reference) in group.into_iter().zip(imported) {
                values[index] = reference.to_uri()?;
            }
        }
        Ok(values)
    }
    async fn begin_service_write(
        &self,
        kind: String,
        mime: String,
        len: usize,
        media_id: String,
    ) -> Result<String> {
        batch::validate_media_id(&media_id)?;
        if !matches!(kind.as_str(), "image" | "video" | "audio")
            || !mime.starts_with(&format!("{kind}/"))
            || mime.len() > 256
            || mime.chars().any(char::is_control)
        {
            return Err(invalid("blob media type"));
        }
        let _handle_active = self.active.enter().map_err(DataFlowError::Stale)?;
        let _scope_active = self.scope.active.enter().map_err(DataFlowError::Stale)?;
        let store = self.scope.store()?;
        let (record, operation, name) = self.scope.reserve(&store, len).await?;
        let mut record = record.lock_async().await;
        let submitted=store.call("tmp",json!({"operation":"submit_tensor","owner":store.client.owner()?,"request":self.scope.request,
            "operation_id":operation,"pool":store.pool,"names":[name],"specs":[TensorSpec::contiguous(Dtype::U8,vec![len])]})).await;
        let pending = submitted
            .as_ref()
            .is_ok_and(|reply| reply["producer_pending"] == true);
        self.scope.submitted(&store, &record, submitted).await?;
        if pending {
            store
                .client
                .tensor_producer_layout_async(store.client.owner()?, self.scope.request, operation)
                .await?;
        }
        let grant = store.attach(self.scope.request, operation, false).await?;
        // Install the original grant before validating its projection; any
        // accepted but unexpected layout stays attached to this original record
        // and is joined by release, never dropped as a speculative temporary.
        record.writer = Some(PendingWrite {
            grant: Some(grant),
            written: 0,
            kind,
            mime,
            media_id,
        });
        let views = unsafe {
            record
                .writer
                .as_ref()
                .and_then(|writer| writer.grant.as_ref())
                .expect("installed original media grant")
                .views()?
        };
        if views.len() != 1 || views[0].bytes != len.max(1) {
            return Err(invalid("blob write grant extent"));
        }
        Ok(name)
    }
    async fn write_service_chunk(&self, name: &str, offset: u64, bytes: Vec<u8>) -> Result<()> {
        if bytes.len() > CHUNK_BYTES {
            return Err(invalid("media chunk bound"));
        }
        let _handle_active = self.active.enter().map_err(DataFlowError::Stale)?;
        let _scope_active = self.scope.active.enter().map_err(DataFlowError::Stale)?;
        let record = self.scope.record(name).await?;
        let mut record = record.lock_async().await;
        let len = record.bytes;
        let writer = record
            .writer
            .as_mut()
            .ok_or_else(|| DataFlowError::Stale("media writer is not active".into()))?;
        let offset = usize::try_from(offset).map_err(|_| invalid("media write offset overflow"))?;
        if offset != writer.written || offset.checked_add(bytes.len()).is_none_or(|end| end > len) {
            return Err(invalid("media chunk order/range differs"));
        }
        let grant = writer
            .grant
            .as_ref()
            .ok_or_else(|| DataFlowError::Stale("media writer grant already closed".into()))?;
        // Bounded native Host IO copy. Its original grant stays in Record until
        // Finish/release joins it; no address is serialized through the ABI.
        unsafe {
            let views = grant.views()?;
            if views.len() != 1 || views[0].bytes != len.max(1) {
                return Err(invalid("blob write grant extent"));
            }
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (views[0].address as *mut u8).add(offset),
                bytes.len(),
            );
        }
        writer.written += bytes.len();
        Ok(())
    }
    async fn finish_service_write(&self, name: &str) -> Result<BlobRef> {
        let _handle_active = self.active.enter().map_err(DataFlowError::Stale)?;
        let _scope_active = self.scope.active.enter().map_err(DataFlowError::Stale)?;
        let store = self.scope.store()?;
        let record = self.scope.record(name).await?;
        let mut record = record.lock_async().await;
        if let Some(reference) = &record.reference {
            return Ok(reference.clone());
        }
        let len = record.bytes;
        let operation = record.operation;
        let writer = record
            .writer
            .as_mut()
            .ok_or_else(|| DataFlowError::Stale("original media writer missing".into()))?;
        if writer.written != len {
            return Err(invalid("media publication requires every original byte"));
        }
        writer.close_grant().await?;
        let kind = writer.kind.clone();
        let mime = writer.mime.clone();
        let media_id = writer.media_id.clone();
        if let Some(operation) = operation {
            store.wait(self.scope.request, operation, false).await?;
            store.retire(self.scope.request, operation).await?;
            record.operation = None;
        }
        let reference = self
            .scope
            .describe(&store, name, &kind, &mime, len, media_id)
            .await?;
        record.reference = Some(reference.clone());
        record.writer = None;
        Ok(reference)
    }
}
