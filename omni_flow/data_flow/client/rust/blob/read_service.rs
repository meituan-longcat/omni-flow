//! Bounded reads through the existing admitted request and BlobStore authority.
//! A URI is imported and validated by MM; it is never treated as a raw address.
use super::*;
use omni_native_runtime::service_abi::{ExportedService, NativeService, Service, ServiceFuture};
use serde::{Deserialize, Serialize};
const WINDOW: usize = 2 * 1024 * 1024;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    name: String,
    session: String,
    uri: String,
    start: usize,
    count: usize,
}
struct Reader(Arc<BlobStore>);
impl Service for Reader {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self, request: Vec<u8>) -> ServiceFuture {
        let store = self.0.clone();
        Box::pin(async move {
            let result = async {
                let read: Read = serde_json::from_slice(&request)?;
                if read.count > WINDOW {
                    return Err(invalid("media read window exceeds service limit"));
                }
                let reference = BlobRef::from_uri(&read.uri)?;
                read.start
                    .checked_add(read.count)
                    .filter(|end| *end <= reference.byte_length)
                    .ok_or_else(|| invalid("media read range exceeds object"))?;
                // Never admit a request here or revive one after cancellation.
                let request = store
                    .client
                    .resolve_named_request(&read.name, Some(&read.session))?;
                let scope = store.scope_handle_async(request).await?;
                let result = async {
                    let imported = scope.import_async(&reference).await?;
                    scope
                        .scope
                        .read_range_async(&imported, read.start, read.count)
                        .await
                }
                .await;
                // Release is mandatory even after failed import or read.
                let released = scope.release_async().await;
                match (result, released) {
                    (Ok(bytes), Ok(())) => Ok(vec![bytes]),
                    (Err(e), Ok(())) | (Ok(_), Err(e)) => Err(e),
                    (Err(primary), Err(cleanup)) => Err(DataFlowError::Transfer(format!(
                        "media read failed: {primary}; physical scope cleanup failed: {cleanup}"
                    ))),
                }
            }
            .await;
            super::super::output::encode_read_reply(result)
        })
    }
}
impl BlobStore {
    /// Byte-only numerical inputs outlive no MM capability. Import, read and
    /// physical release all finish before handing their copied bytes to codecs.
    pub async fn materialize_media_bytes_async(
        self: &Arc<Self>,
        name: &str,
        session: &str,
        inputs: Vec<MediaInput>,
    ) -> Result<Vec<Vec<u8>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        // Validate every descriptor before the first MM side effect.
        for input in &inputs {
            BlobRef::from_uri(&input.uri)?;
        }
        let request = self.client.resolve_named_request(name, Some(session))?;
        let localized = self.localize_async(request, inputs).await?;
        let result: Result<Vec<Vec<u8>>> = async {
            let mut bytes = Vec::with_capacity(localized.values.len());
            for (uri, handle) in &localized.values {
                bytes.push(handle.read_async(&BlobRef::from_uri(uri)?).await?);
            }
            Ok(bytes)
        }
        .await;
        let released = BlobHandle::release_all_async(&localized.handles).await;
        match (result, released) {
            (Ok(bytes), Ok(())) => Ok(bytes),
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Err(primary), Err(cleanup)) => Err(DataFlowError::Transfer(format!(
                "media read failed: {primary}; physical scope cleanup failed: {cleanup}"
            ))),
        }
    }
    pub fn read_service(self: &Arc<Self>) -> ExportedService {
        ExportedService::new(Arc::new(Reader(self.clone())))
    }
}
#[derive(Clone)]
pub struct BlobReader(Arc<NativeService>);
impl BlobReader {
    pub fn new(service: Arc<NativeService>) -> Self {
        Self(service)
    }
    pub async fn read(&self, name: &str, session: &str, uri: &str) -> Result<Vec<u8>> {
        let reference = BlobRef::from_uri(uri)?;
        let mut bytes = Vec::new();
        let mut start = 0;
        loop {
            let count = WINDOW.min(reference.byte_length - start);
            let reply = self
                .0
                .call(&serde_json::to_vec(&Read {
                    name: name.into(),
                    session: session.into(),
                    uri: uri.into(),
                    start,
                    count,
                })?)
                .await
                .ok_or(DataFlowError::Stopping)?
                .map_err(DataFlowError::Transfer)?;
            let blocks = super::super::output::decode_read_reply(&reply)?;
            if blocks.len() != 1 || blocks[0].len() != count {
                return Err(invalid("media service read length mismatch"));
            }
            // Reserve only after MM has validated the descriptor and range.
            bytes
                .try_reserve(count)
                .map_err(|_| DataFlowError::Exhausted("media read buffer".into()))?;
            bytes.extend_from_slice(blocks[0]);
            start += count;
            if start == reference.byte_length {
                break;
            }
        }
        Ok(bytes)
    }
}
