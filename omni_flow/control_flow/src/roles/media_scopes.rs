//! Request media ownership. The map is the original RoleMediaScopes ledger;
//! bytes, quota, producer operations and grants remain in the original BlobStore.
use crate::{protocol::RequestKey, Error, Result, SdkErrorPayload};
use omni_native_runtime::{
    io::StateMutex,
    media_scope::{Client, Failure, Scope},
};
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

pub fn failure(error: Failure) -> Error {
    Error::Sdk {
        key: "native-media-scope".into(),
        message: error.message.clone(),
        rpc: false,
        uncertain: error.unconfirmed,
        pending_delivery: false,
        detail: SdkErrorPayload::new(error),
    }
}
struct ScopeState {
    token: Option<Scope>,
    unknown_create: Option<Failure>,
    unknown_operation: Option<Failure>,
}
struct MediaScope {
    closed: AtomicBool,
    state: StateMutex<ScopeState>,
}
pub struct MediaScopes {
    closed: AtomicBool,
    client: Client,
    import_capability: OnceLock<()>,
    scopes: Mutex<HashMap<(RequestKey, u64), Arc<MediaScope>>>,
    next_publication: AtomicU64,
}
impl MediaScopes {
    pub fn new(client: Client) -> Arc<Self> {
        Arc::new(Self {
            closed: AtomicBool::new(false),
            client,
            import_capability: OnceLock::new(),
            scopes: Mutex::new(HashMap::new()),
            next_publication: AtomicU64::new(1),
        })
    }
    pub fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        self.client.execution_contract()
    }
    pub fn count(&self) -> usize {
        self.scopes.lock().unwrap().len()
    }
    /// Native-only export negotiates the original service once at startup.
    /// Publication-only providers remain valid for ordinary staging.
    pub fn require_native_import(&self) -> Result<()> {
        self.execution_contract().require_native_framework("role media import", false)
            .map_err(Error::Runtime)?;
        omni_native_runtime::task::block_on(self.require_import()).map_err(failure)
    }
    async fn require_import(&self) -> std::result::Result<(), Failure> {
        if self.import_capability.get().is_none() {
            self.client.require_import().await?;
            let _ = self.import_capability.set(());
        }
        Ok(())
    }
    fn request_scope(&self, request: &RequestKey, publication: u64) -> Result<Arc<MediaScope>> {
        let mut scopes = self.scopes.lock().unwrap();
        if self.closed.load(Ordering::Acquire) {
            return Err(Error::Runtime("media scopes are closed".into()));
        }
        Ok(scopes.entry((request.clone(), publication)).or_insert_with(|| Arc::new(MediaScope {
            closed: AtomicBool::new(false),
            state: StateMutex::new(ScopeState {
                token: None, unknown_create: None, unknown_operation: None,
            }),
        })).clone())
    }
    async fn scope_token(&self, request: &RequestKey, state: &mut ScopeState) -> Result<Scope> {
        if let Some(error) = state.unknown_create.as_ref().or(state.unknown_operation.as_ref()) {
            return Err(failure(error.clone()));
        }
        if let Some(token) = state.token { return Ok(token); }
        match self.client.create(request.gc_id().to_owned(), request.session_id().to_owned()).await {
            Ok(token) => { state.token = Some(token); Ok(token) },
            Err(error) => {
                if error.unconfirmed { state.unknown_create = Some(error.clone()); }
                Err(failure(error))
            },
        }
    }
    /// Import URI grants into the same scope used by publication and terminal
    /// cleanup. Only the original BlobStore owns imported bytes and grants.
    pub async fn import_uris(self: &Arc<Self>, request: RequestKey, uris: Vec<String>) -> Result<Vec<String>> {
        if uris.is_empty() { return Ok(Vec::new()); }
        // Admit on the original ledger before detaching the accepted Future.
        // A racing release either closes this empty scope first or joins its
        // StateMutex through create/import physical completion.
        let scope = self.request_scope(&request, 0)?;
        let owner = self.clone();
        let pending = omni_native_runtime::task::submit_owned(async move {
            let mut state = scope.state.lock_async().await;
            if scope.closed.load(Ordering::Acquire) {
                return Err(Error::Runtime("request media scope is retiring".into()));
            }
            owner.require_import().await.map_err(failure)?;
            let token = owner.scope_token(&request, &mut state).await?;
            let mut imported = Vec::with_capacity(uris.len());
            for batch in uris.chunks(omni_native_runtime::media_scope::IMPORT_BATCH) {
                match owner.client.import(token, batch.to_vec()).await {
                    Ok(values) => imported.extend(values),
                    Err(error) => {
                        if error.unconfirmed { state.unknown_operation = Some(error.clone()); }
                        return Err(failure(error));
                    },
                }
            }
            Ok(imported)
        }).map_err(|error| Error::Runtime(error.into()))?;
        pending.await.ok_or_else(|| Error::Runtime("native media import owner stopped".into()))?
    }
    /// Capture/validate the entire tree before admitting any media operation.
    pub async fn stage(self: &Arc<Self>, request: RequestKey, value: Value) -> Result<Value> {
        let (mut value, jobs) = omni_native_runtime::task::submit_cpu(move || {
            let mut value = value;
            let mut jobs = Vec::new();
            capture(&mut value, &mut Vec::new(), &mut jobs)?;
            Ok::<_, Error>((value, jobs))
        })
        .map_err(|e| Error::Runtime(e.into()))?
        .await
        .ok_or_else(|| Error::Runtime("media tree capture owner stopped".into()))??;
        self.publish(request, 0, &mut value, jobs).await?;
        Ok(value)
    }
    pub async fn prepare_request(
        self: &Arc<Self>,
        request: RequestKey,
        fields: serde_json::Map<String, Value>,
    ) -> Result<serde_json::Map<String, Value>> {
        let (mut fields, jobs) = prepare_fields(fields).await?;
        if !jobs.is_empty() {
            let raw = fields
                .get_mut("input_request")
                .ok_or_else(|| invalid("media request projection changed"))?;
            self.publish(request, 0, raw, jobs).await?;
        }
        Ok(fields)
    }
    /// A parser emission owns only the media it publishes in this activation.
    /// The original request ledger keeps failed/unknown scopes for terminal drain.
    /// Call release_publication only after every emitted DATA handoff is ACKed.
    pub async fn prepare_publication(
        self: &Arc<Self>, request: RequestKey, fields: serde_json::Map<String, Value>,
    ) -> Result<(serde_json::Map<String, Value>, Option<u64>)> {
        let (mut fields, jobs) = prepare_fields(fields).await?;
        if jobs.is_empty() { return Ok((fields, None)); }
        let publication = self.next_publication.try_update(Ordering::Relaxed, Ordering::Relaxed,
            |value|value.checked_add(1)).map_err(|_|invalid("media publication identity exhausted"))?;
        let raw = fields.get_mut("input_request").ok_or_else(||invalid("media request projection changed"))?;
        self.publish(request, publication, raw, jobs).await?;
        Ok((fields, Some(publication)))
    }
    pub async fn release_publication(&self, request: RequestKey, publication: u64) -> Result<()> {
        if publication == 0 { return Err(invalid("publication cannot release shared request media")); }
        self.release_scope((request, publication)).await
    }
    async fn publish(&self, request: RequestKey, publication: u64, value: &mut Value, jobs: Vec<Job>) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let scope = self.request_scope(&request, publication)?;
        let mut state = scope.state.lock_async().await;
        if scope.closed.load(Ordering::Acquire) {
            return Err(Error::Runtime("request media scope is retiring".into()));
        }
        let token = self.scope_token(&request, &mut state).await?;
        for job in jobs {
            // Large base64 decoding runs on the shared CPU owner, never the IO
            // executor or GIL. The accepted scope remains owned on any failure.
            let decoded = omni_native_runtime::task::submit_cpu(move || {
                let (mime, bytes) = omni_native_runtime::media_scope::decode_data_uri(&job.source)?
                    .ok_or_else(|| {
                        Failure::invalid("media data URI requires base64 image/audio/video content")
                    })?;
                Ok::<_, Failure>((job.path, job.identity, mime, bytes))
            })
            .map_err(|e| Error::Runtime(e.into()))?
            .await
            .ok_or_else(|| Error::Runtime("media decoding owner stopped".into()))?
            .map_err(failure)?;
            let (path, identity, mime, bytes) = decoded;
            let kind = mime.split('/').next().unwrap_or("").to_owned();
            let uri = self
                .client
                .put(token, kind, mime, identity, bytes)
                .await
                .map_err(failure)?;
            *at_mut(value, &path)? = Value::String(uri);
        }
        Ok(())
    }
    pub async fn release(&self, request: RequestKey) -> Result<()> {
        let keys = self.scopes.lock().unwrap().keys().filter(|(key,_)|key == &request).cloned().collect::<Vec<_>>();
        let mut failures = Vec::new();
        for key in keys {
            if let Err(error) = self.release_scope(key).await { failures.push(error); }
        }
        cleanup_result(failures)
    }
    async fn release_scope(&self, key: (RequestKey, u64)) -> Result<()> {
        let scope = self.scopes.lock().unwrap().get(&key).cloned();
        if let Some(scope) = scope {
            let mut state = scope.state.lock_async().await;
            scope.closed.store(true, Ordering::Release);
            if let Some(error) = &state.unknown_create {
                return Err(failure(error.clone()));
            }
            if let Some(token) = state.token {
                // Import uncertainty forbids new work, but the original known
                // scope can still confirm its own physical release. A failed
                // release retains this same token and closed scope for retry.
                self.client.release(token).await.map_err(failure)?;
                state.token = None;
            }
            let mut scopes = self.scopes.lock().unwrap();
            if scopes
                .get(&key)
                .is_some_and(|current| Arc::ptr_eq(current, &scope))
            {
                scopes.remove(&key);
            }
        }
        Ok(())
    }
    pub async fn close(&self) -> Result<()> {
        let requests = {
            let scopes = self.scopes.lock().unwrap();
            self.closed.store(true, Ordering::Release);
            scopes.keys().map(|(request,_)|request.clone()).collect::<std::collections::HashSet<_>>()
        };
        let mut failures = Vec::new();
        for request in requests {
            if let Err(error) = self.release(request).await {
                failures.push(error)
            }
        }
        cleanup_result(failures)
    }
}
fn cleanup_result(failures: Vec<Error>) -> Result<()> {
    if failures.is_empty() {
        Ok(())
    } else {
        // Preserve each typed SDK uncertainty; a cleanup aggregate must not
        // turn unknown physical completion into an ordinary protocol error.
        let uncertain = failures.iter().any(|e| {
            matches!(
                e,
                Error::Sdk {
                    uncertain: true,
                    ..
                }
            )
        });
        Err(Error::Sdk {
            key: "native-media-scope".into(),
            message: failures
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
            rpc: false,
            uncertain,
            pending_delivery: false,
            detail: SdkErrorPayload::new(failures),
        })
    }
}
/// No store is needed for ordinary text or external URL descriptors. Encoded
/// media requires an explicitly bound original BlobStore; never leave it to a
/// Python decoder fallback.
pub async fn prepare_without_store(
    fields: serde_json::Map<String, Value>,
) -> Result<serde_json::Map<String, Value>> {
    let (fields, jobs) = prepare_fields(fields).await?;
    if !jobs.is_empty() {
        return Err(invalid(
            "encoded request media requires the native role media scope capability",
        ));
    }
    Ok(fields)
}
async fn prepare_fields(
    fields: serde_json::Map<String, Value>,
) -> Result<(serde_json::Map<String, Value>, Vec<Job>)> {
    // normalize only visits a nonempty messages array. This O(1) shape
    // check avoids admitting an empty CPU operation; strings still require
    // decoding/validation on the worker, and all real media keeps its IO fence.
    let needs_normalization = match fields.get("input_request") {
        Some(Value::String(_)) => true,
        Some(raw) => raw.get("messages").and_then(Value::as_array)
            .is_some_and(|messages| !messages.is_empty()),
        None => false,
    };
    if !needs_normalization { return Ok((fields, Vec::new())); }
    prepare_fields_on_worker(fields).await
}
async fn prepare_fields_on_worker(
    fields: serde_json::Map<String, Value>,
) -> Result<(serde_json::Map<String, Value>, Vec<Job>)> {
    omni_native_runtime::task::submit_cpu(move || {
        let mut fields = fields;
        let mut jobs = Vec::new();
        if let Some(raw) = fields.get_mut("input_request") {
            if let Value::String(encoded) = raw {
                let mut parsed =
                    serde_json::from_str(encoded).map_err(|e| Error::Protocol(e.to_string()))?;
                normalize(&mut parsed, &mut jobs)?;
                // Like the old preprocess contract, leave non-media inputs
                // untouched. The actual text parser owns request decoding.
                if has_media(&parsed) {
                    *raw = parsed;
                }
            } else {
                normalize(raw, &mut jobs)?;
            }
        }
        Ok((fields, jobs))
    })
    .map_err(|e| Error::Runtime(e.into()))?
    .await
    .ok_or_else(|| Error::Runtime("media metadata owner stopped".into()))?
}
fn has_media(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                message
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|content| {
                        content.iter().any(|item| {
                            matches!(
                                item.get("type").and_then(Value::as_str),
                                Some("image_url" | "audio_url" | "video_url")
                            )
                        })
                    })
            })
        })
}
#[derive(Debug)]
enum Part {
    Key(String),
    Index(usize),
}
struct Job {
    path: Vec<Part>,
    source: String,
    identity: String,
}
const MEDIA_URI_PREFIX: &str = "omniflow-media://v2/";

fn parse_media_uri_id(uri: &str) -> Result<String> {
    let encoded = uri
        .strip_prefix(MEDIA_URI_PREFIX)
        .filter(|s| s.len() <= 16384)
        .ok_or_else(|| invalid("media URI prefix or length"))?;
    let bytes = base64::decode_config(encoded, base64::URL_SAFE_NO_PAD)
        .map_err(|_| invalid("media URI encoding"))?;
    let parsed: Value =
        serde_json::from_slice(&bytes).map_err(|e| invalid(&e.to_string()))?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| invalid("media reference identity, layout or content metadata"))?;
    let kind = obj.get("kind").and_then(Value::as_str).unwrap_or("");
    let mime_type = obj.get("mime_type").and_then(Value::as_str).unwrap_or("");
    let media_id = obj.get("media_id").and_then(Value::as_str).unwrap_or("");
    if !matches!(kind, "image" | "video" | "audio")
        || mime_type.len() > 256
        || !mime_type.starts_with(&format!("{kind}/"))
        || mime_type.chars().any(char::is_control)
        || media_id.is_empty()
        || media_id.len() > 1024
        || media_id.chars().any(char::is_control)
    {
        return Err(invalid("media reference identity, layout or content metadata"));
    }
    Ok(media_id.to_owned())
}

fn invalid(message: &str) -> Error {
    Error::Protocol(message.into())
}
fn identity(value: &Value) -> Result<String> {
    value.as_str().filter(|v|!v.is_empty() && v.len()<=1024 && !v.chars().any(char::is_control))
        .map(str::to_owned).ok_or_else(||invalid("media id must be a nonempty string of at most 1024 bytes without control characters"))
}
fn encoded(value: &str) -> bool {
    value
        .strip_prefix("data:")
        .and_then(|v| v.split_once(','))
        .is_some_and(|(header, _)| {
            let header = header.to_ascii_lowercase();
            header.ends_with(";base64")
                && matches!(header.split('/').next(), Some("image" | "audio" | "video"))
        })
}
fn hashed(source: &str) -> String {
    use blake2::{digest::consts::U32, Blake2b, Digest};
    let (domain, material) = match source.strip_prefix("data:").and_then(|s| s.split_once(',')) {
        Some((header, body)) if header.to_ascii_lowercase().ends_with(";base64") => {
            ("base64", body)
        }
        _ => ("uri", source),
    };
    format!(
        "media:{domain}:{:x}",
        Blake2b::<U32>::digest(material.as_bytes())
    )
}
fn copy_path(path: &[Part]) -> Vec<Part> {
    path.iter()
        .map(|p| match p {
            Part::Key(k) => Part::Key(k.clone()),
            Part::Index(i) => Part::Index(*i),
        })
        .collect()
}
fn capture(value: &mut Value, path: &mut Vec<Part>, jobs: &mut Vec<Job>) -> Result<()> {
    match value {
        Value::String(source) if source.starts_with("omniflow-media://") || encoded(source) => {
            return Err(invalid(
                "media URI/data must be carried in a url/id descriptor",
            ))
        }
        Value::Object(map) => {
            if map.get("url").and_then(Value::as_str).is_some_and(encoded) {
                let id = identity(map.get("id").unwrap_or(&Value::Null))?;
                path.push(Part::Key("url".into()));
                let Value::String(source) = map.get_mut("url").unwrap().take() else {
                    unreachable!("validated media url")
                };
                jobs.push(Job {
                    path: copy_path(path),
                    source,
                    identity: id,
                });
                path.pop();
            } else {
                for (key, value) in map {
                    path.push(Part::Key(key.clone()));
                    capture(value, path, jobs)?;
                    path.pop();
                }
            }
        }
        Value::Array(values) => {
            for (index, value) in values.iter_mut().enumerate() {
                path.push(Part::Index(index));
                capture(value, path, jobs)?;
                path.pop();
            }
        }
        _ => {}
    }
    Ok(())
}
fn at_mut<'a>(mut value: &'a mut Value, path: &[Part]) -> Result<&'a mut Value> {
    for part in path {
        value = match part {
            Part::Key(key) => value.get_mut(key),
            Part::Index(index) => value.get_mut(*index),
        }
        .ok_or_else(|| invalid("media staging projection changed"))?;
    }
    Ok(value)
}
fn normalize(value: &mut Value, jobs: &mut Vec<Job>) -> Result<()> {
    let Some(messages) = value.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for (mi, message) in messages.iter_mut().enumerate() {
        let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for (ci, item) in content.iter_mut().enumerate() {
            let Some(item) = item.as_object_mut() else {
                continue;
            };
            if item.get("type").and_then(Value::as_str) == Some("input_audio") {
                if let Some(audio) = item.get("input_audio").and_then(Value::as_object) {
                    let data = audio
                        .get("data")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid("input_audio requires base64 data and format"))?;
                    let format = audio
                        .get("format")
                        .and_then(Value::as_str)
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| invalid("input_audio requires base64 data and format"))?;
                    let mut descriptor = serde_json::Map::new();
                    descriptor.insert(
                        "url".into(),
                        Value::String(format!("data:audio/{format};base64,{data}")),
                    );
                    if let Some(id) = audio.get("id").or_else(|| item.get("id")) {
                        descriptor.insert("id".into(), id.clone());
                    }
                    item.remove("input_audio");
                    item.insert("type".into(), Value::String("audio_url".into()));
                    item.insert("audio_url".into(), Value::Object(descriptor));
                }
            }
            let Some(field) = item
                .get("type")
                .and_then(Value::as_str)
                .filter(|v| matches!(*v, "image_url" | "audio_url" | "video_url"))
                .map(str::to_owned)
            else {
                continue;
            };
            let outer = item.get("id").cloned();
            let descriptor = item.entry(field.clone()).or_insert(Value::Null);
            if !descriptor.is_object() {
                *descriptor = serde_json::json!({"url":descriptor.take()});
            }
            let descriptor = descriptor.as_object_mut().unwrap();
            let source = match descriptor.remove("url") {
                Some(Value::String(source)) if !source.is_empty() => source,
                _ => return Err(invalid("media descriptor requires a nonempty url")),
            };
            let id = match descriptor.get("id").or(outer.as_ref()) {
                Some(value) if !value.is_null() => identity(value)?,
                _ if source.starts_with("omniflow-media://") => {
                    parse_media_uri_id(&source)?
                }
                _ => hashed(&source),
            };
            descriptor.insert("id".into(), Value::String(id.clone()));
            if source.starts_with("data:") {
                if !encoded(&source) {
                    return Err(invalid(
                        "media data URI requires base64 image/audio/video content",
                    ));
                }
                descriptor.insert("url".into(), Value::Null);
                jobs.push(Job {
                    path: vec![
                        Part::Key("messages".into()),
                        Part::Index(mi),
                        Part::Key("content".into()),
                        Part::Index(ci),
                        Part::Key(field),
                        Part::Key("url".into()),
                    ],
                    source,
                    identity: id,
                });
            } else {
                descriptor.insert("url".into(), Value::String(source));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::{
        media_scope::{Command, Reply, CHUNK_BYTES},
        service_abi::{ExecutionContract, ExportedService, NativeService, Service, ServiceFuture},
    };
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;
    struct Provider {
        commands: Arc<Mutex<Vec<String>>>,
        release_fail: AtomicUsize,
    }
    impl Service for Provider {
        fn execution_contract(&self) -> ExecutionContract {
            ExecutionContract::NATIVE
        }
        fn call(&self, frame: Vec<u8>) -> ServiceFuture {
            let command = Command::decode(&frame).unwrap();
            let reply = match command {
                Command::Describe => Reply::Capabilities {
                    chunk: CHUNK_BYTES as u64,
                },
                Command::DescribeImport | Command::Import { .. } =>
                    Reply::Failed(Failure::invalid("test publication provider has no import capability")),
                Command::Create { name, session } => {
                    self.commands
                        .lock()
                        .unwrap()
                        .push(format!("create:{session}:{name}"));
                    Reply::Scope(Scope {
                        request: 11,
                        id: 12,
                    })
                }
                Command::Begin { len, .. } => {
                    self.commands.lock().unwrap().push(format!("begin:{len}"));
                    Reply::Writer("original-record".into())
                }
                Command::Write { offset, bytes, .. } => {
                    self.commands
                        .lock()
                        .unwrap()
                        .push(format!("write:{offset}:{}", bytes.len()));
                    Reply::Written
                }
                Command::Finish { .. } => {
                    Reply::Reference("omniflow-media://v2/test-typed-provider-reference".into())
                }
                Command::Release { .. } => {
                    self.commands.lock().unwrap().push("release".into());
                    if self
                        .release_fail
                        .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
                        .is_ok()
                    {
                        Reply::Failed(Failure::unknown("physical cleanup unconfirmed"))
                    } else {
                        Reply::Released
                    }
                }
            };
            Box::pin(async move { reply.encode().unwrap() })
        }
    }
    fn fixture(fail: usize) -> (Arc<MediaScopes>, Arc<Mutex<Vec<String>>>) {
        let commands = Arc::new(Mutex::new(vec![]));
        let exported = ExportedService::new(Arc::new(Provider {
            commands: commands.clone(),
            release_fail: AtomicUsize::new(fail),
        }));
        let imported = unsafe { NativeService::import(exported.table(), Arc::new(())) }.unwrap();
        let client = omni_native_runtime::task::block_on(Client::bind(imported)).unwrap();
        (MediaScopes::new(client), commands)
    }
    fn publication_fields() -> serde_json::Map<String, Value> {
        json!({"input_request":{"messages":[{"role":"user","content":[
            {"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,YQ=="}}
        ]}]}}).as_object().unwrap().clone()
    }
    #[test]
    fn completed_publications_are_bounded_without_releasing_request_media() {
        let (scopes, commands) = fixture(0);
        let key = RequestKey::new("session", "long-lived-graph").unwrap();
        omni_native_runtime::task::block_on(async {
            scopes.stage(key.clone(), json!({"url":"data:audio/wav;base64,Yg==","id":"retained"})).await.unwrap();
            for _ in 0..256 {
                let (_, publication) = scopes.prepare_publication(key.clone(), publication_fields()).await.unwrap();
                assert_eq!(scopes.count(), 2);
                scopes.release_publication(key.clone(), publication.unwrap()).await.unwrap();
                assert_eq!(scopes.count(), 1);
            }
            scopes.release(key).await.unwrap();
        });
        assert_eq!(scopes.count(), 0);
        assert_eq!(commands.lock().unwrap().iter().filter(|c|*c == "release").count(),257);
    }
    #[test]
    fn failed_publication_release_remains_owned_for_terminal_retry() {
        let (scopes, _) = fixture(1);
        let key = RequestKey::new("session", "graph").unwrap();
        omni_native_runtime::task::block_on(async {
            let (_, first) = scopes.prepare_publication(key.clone(), publication_fields()).await.unwrap();
            let (_, second) = scopes.prepare_publication(key.clone(), publication_fields()).await.unwrap();
            assert_ne!(first, second);
            assert!(scopes.release_publication(key.clone(), first.unwrap()).await.is_err());
            assert_eq!(scopes.count(),2);
            scopes.release_publication(key.clone(), second.unwrap()).await.unwrap();
            assert_eq!(scopes.count(),1);
            scopes.release(key).await.unwrap();
            assert_eq!(scopes.count(),0);
        });
    }
    #[test]
    fn media_noop_shapes_are_ready_without_worker_and_preserve_values() {
        use std::{future::Future, task::{Context, Poll, Waker}};
        for input in [json!({}), json!({"input_request":null}),
            json!({"input_request":{"input_ids":[1,2,3],"messages":[]}}),
            json!({"input_request":{"messages":"invalid shape for downstream parser"}})] {
            let fields=input.as_object().unwrap().clone();
            let mut pending=Box::pin(prepare_without_store(fields.clone()));
            let mut cx=Context::from_waker(Waker::noop());
            let Poll::Ready(Ok(actual))=pending.as_mut().poll(&mut cx) else {
                panic!("normalization no-op must not require CPU admission");
            };
            assert_eq!(actual,fields);
        }
    }
    #[test]
    fn media_noop_selection_keeps_string_validation_and_encoded_media_errors() {
        omni_native_runtime::task::block_on(async {
            let fields=json!({"input_request":"not json"}).as_object().unwrap().clone();
            assert!(prepare_without_store(fields).await.is_err());
            for raw in [json!({"messages":[{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}}]}]}),
                json!({"messages":[{"content":[{"type":"input_audio","input_audio":{"format":"wav"}}]}]})] {
                for value in [raw.clone(),Value::String(raw.to_string())] {
                    let fields=json!({"input_request":value}).as_object().unwrap().clone();
                    assert!(prepare_without_store(fields).await.is_err());
                }
            }
        });
    }
    /// Compare the original worker implementation and the shared shape check.
    #[test]
    #[ignore]
    fn media_noop_admission_diagnostic() {
        use std::time::Instant;
        for count in [1usize,128] {
            for round in 0..5 {
                for queued in [true,false] {
                    let fields:Vec<_>=(0..count).map(|i| json!({"input_request":{"input_ids":[i,2,3]},"session":i}).as_object().unwrap().clone()).collect();
                    let started=Instant::now();
                    let values=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
                        fields.into_iter().map(|fields| async move {
                            if queued {prepare_fields_on_worker(fields).await} else {prepare_fields(fields).await}
                        }),std::num::NonZeroUsize::new(count).unwrap()));
                    assert_eq!(values.len(),count);
                    for value in values {assert!(value.unwrap().1.is_empty());}
                    println!("media_noop count={count} round={round} queued={queued} batch_ms={:.6}",started.elapsed().as_secs_f64()*1000.0);
                }
            }
        }
    }
    #[test]
    fn normalization_preserves_descriptor_options_and_hashes_old_identity_domain() {
        let mut value = json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"file://a.png","quality":"high"}},
            {"type":"input_audio","input_audio":{"data":"YQ==","format":"wav","id":"audio:v1"}}
        ]}]});
        let mut jobs = Vec::new();
        normalize(&mut value, &mut jobs).unwrap();
        assert_eq!(
            value["messages"][0]["content"][0]["image_url"]["quality"],
            "high"
        );
        assert_eq!(
            value["messages"][0]["content"][0]["image_url"]["id"],
            hashed("file://a.png")
        );
        assert_eq!(value["messages"][0]["content"][1]["type"], "audio_url");
        assert!(value["messages"][0]["content"][1]
            .get("input_audio")
            .is_none());
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].identity, "audio:v1");
        assert_eq!(
            hashed("data:image/png;base64,YQ=="),
            hashed("data:audio/wav;base64,YQ==")
        );
    }
    #[test]
    fn stage_validates_all_inputs_before_scope_or_io() {
        let (scopes, commands) = fixture(0);
        let key = RequestKey::new("s", "g").unwrap();
        let result = omni_native_runtime::task::block_on(scopes.stage(
            key,
            json!([
                {"url":"data:image/png;base64,YQ==","id":"first"},
                {"url":"data:audio/wav;base64,Yg==","id":""}
            ]),
        ));
        assert!(result.is_err());
        assert!(commands.lock().unwrap().is_empty());
        assert_eq!(scopes.count(), 0);
        let mut jobs = vec![];
        assert!(capture(
            &mut json!("omniflow-media://v2/raw"),
            &mut vec![],
            &mut jobs
        )
        .is_err());
    }
    #[test]
    fn failed_release_keeps_same_scope_and_retry_is_explicit() {
        let (scopes, commands) = fixture(1);
        let key = RequestKey::new("s", "g").unwrap();
        omni_native_runtime::task::block_on(scopes.stage(
            key.clone(),
            json!({"url":"data:image/png;base64,YQ==","id":"v1"}),
        ))
        .unwrap();
        let failure = omni_native_runtime::task::block_on(scopes.release(key.clone())).unwrap_err();
        assert!(matches!(
            failure,
            Error::Sdk {
                uncertain: true,
                ..
            }
        ));
        assert_eq!(scopes.count(), 1);
        assert!(omni_native_runtime::task::block_on(scopes.stage(
            key.clone(),
            json!({"url":"data:image/png;base64,YQ==","id":"v1"})
        ))
        .is_err());
        omni_native_runtime::task::block_on(scopes.release(key)).unwrap();
        assert_eq!(scopes.count(), 0);
        assert_eq!(
            commands
                .lock()
                .unwrap()
                .iter()
                .filter(|v| v.starts_with("create:"))
                .count(),
            1
        );
        assert_eq!(
            commands
                .lock()
                .unwrap()
                .iter()
                .filter(|v| v.as_str() == "release")
                .count(),
            2
        );
    }
    #[test]
    fn large_staging_uses_bounded_original_record_chunks_without_tree_frames() {
        let (scopes, commands) = fixture(0);
        let key = RequestKey::new("s", "g").unwrap();
        // Metadata fixture only: actual Host/producer ownership has a separate
        // physical test; this verifies bounded ABI extent and original sequence.
        let bytes = vec![7u8; CHUNK_BYTES + 13];
        let source = format!("data:video/mp4;base64,{}", base64::encode(&bytes));
        let value = omni_native_runtime::task::block_on(
            scopes.stage(key.clone(), json!({"url":source,"id":"clip"})),
        )
        .unwrap();
        assert_eq!(
            value["url"],
            "omniflow-media://v2/test-typed-provider-reference"
        );
        let log = commands.lock().unwrap();
        assert!(log.contains(&format!("write:0:{CHUNK_BYTES}")));
        assert!(log.contains(&format!("write:{CHUNK_BYTES}:13")));
        drop(log);
        omni_native_runtime::task::block_on(scopes.release(key)).unwrap();
    }
    #[test]
    fn accepted_stage_is_joined_before_release_and_reactivation_has_fresh_scope() {
        struct Gated {
            base: Provider,
            gate: Mutex<Option<omni_native_runtime::promise::Promise<()>>>,
            entered: std::sync::mpsc::Sender<()>,
        }
        impl Service for Gated {
            fn execution_contract(&self) -> ExecutionContract {
                ExecutionContract::NATIVE
            }
            fn call(&self, frame: Vec<u8>) -> ServiceFuture {
                let gate = if matches!(Command::decode(&frame).unwrap(), Command::Write { .. }) {
                    self.gate.lock().unwrap().take()
                } else {
                    None
                };
                let reply = self.base.call(frame);
                let entered = self.entered.clone();
                Box::pin(async move {
                    if let Some(gate) = gate {
                        entered.send(()).unwrap();
                        assert!(gate.await.is_some());
                    }
                    reply.await
                })
            }
        }
        let commands = Arc::new(Mutex::new(vec![]));
        let (release, gate) = omni_native_runtime::promise::promise();
        let (entered, receiver) = std::sync::mpsc::channel();
        let exported = ExportedService::new(Arc::new(Gated {
            base: Provider {
                commands: commands.clone(),
                release_fail: AtomicUsize::new(0),
            },
            gate: Mutex::new(Some(gate)),
            entered,
        }));
        let imported = unsafe { NativeService::import(exported.table(), Arc::new(())) }.unwrap();
        let scopes =
            MediaScopes::new(omni_native_runtime::task::block_on(Client::bind(imported)).unwrap());
        let key = RequestKey::new("s", "g").unwrap();
        let staging = scopes.clone();
        let stage_key = key.clone();
        let stage = std::thread::spawn(move || {
            omni_native_runtime::task::block_on(staging.stage(
                stage_key,
                json!({"url":"data:audio/wav;base64,YQ==","id":"asset"}),
            ))
        });
        receiver
            .recv_timeout(std::time::Duration::from_secs(3))
            .unwrap();
        let releasing = scopes.clone();
        let release_key = key.clone();
        let (done, completed) = std::sync::mpsc::channel();
        let closing = std::thread::spawn(move || {
            let result = omni_native_runtime::task::block_on(releasing.release(release_key));
            done.send(()).unwrap();
            result
        });
        assert!(completed
            .recv_timeout(std::time::Duration::from_millis(30))
            .is_err());
        assert!(!commands.lock().unwrap().iter().any(|v| v == "release"));
        release.resolve(());
        stage.join().unwrap().unwrap();
        closing.join().unwrap().unwrap();
        assert_eq!(scopes.count(), 0);
        omni_native_runtime::task::block_on(scopes.stage(
            key.clone(),
            json!({"url":"data:audio/wav;base64,Yg==","id":"asset2"}),
        ))
        .unwrap();
        omni_native_runtime::task::block_on(scopes.release(key)).unwrap();
        assert_eq!(
            commands
                .lock()
                .unwrap()
                .iter()
                .filter(|v| v.starts_with("create:"))
                .count(),
            2
        );
    }
    struct ImportProvider {
        base: Provider,
        batches: AtomicUsize,
        fail_batch: usize,
        unknown: bool,
        gated_operation: &'static str,
        gate: Mutex<Option<omni_native_runtime::promise::Promise<()>>>,
        entered: Option<std::sync::mpsc::Sender<()>>,
    }
    impl Service for ImportProvider {
        fn execution_contract(&self) -> ExecutionContract { ExecutionContract::NATIVE }
        fn call(&self, frame: Vec<u8>) -> ServiceFuture {
            let command = Command::decode(&frame).unwrap();
            let operation = match &command {
                Command::Create {..} => "create",
                Command::Import {..} => "import",
                _ => "other",
            };
            let reply = match command {
                Command::DescribeImport => {
                    self.base.commands.lock().unwrap().push("describe_import".into());
                    Box::pin(async { Reply::ImportCapabilities {
                        batch: omni_native_runtime::media_scope::IMPORT_BATCH as u64,
                    }.encode().unwrap() }) as ServiceFuture
                },
                Command::Import {scope, uris} => {
                    assert_eq!((scope.request, scope.id), (11, 12));
                    self.base.commands.lock().unwrap().push(format!("import:{}", uris.len()));
                    let batch = self.batches.fetch_add(1, Ordering::AcqRel) + 1;
                    let reply = if batch == self.fail_batch {
                        Reply::Failed(if self.unknown { Failure::unknown("import physical completion unconfirmed") }
                            else { Failure::invalid("second import batch rejected") })
                    } else { Reply::References(uris) };
                    Box::pin(async move { reply.encode().unwrap() }) as ServiceFuture
                },
                _ => self.base.call(frame),
            };
            let gate = if operation == self.gated_operation { self.gate.lock().unwrap().take() } else { None };
            let entered = self.entered.clone();
            Box::pin(async move {
                if let Some(gate) = gate {
                    entered.unwrap().send(()).unwrap();
                    assert!(gate.await.is_some());
                }
                reply.await
            })
        }
    }
    fn import_fixture(fail_batch: usize, unknown: bool, release_fail: usize,
        gated_operation: &'static str, gate: Option<omni_native_runtime::promise::Promise<()>>,
        entered: Option<std::sync::mpsc::Sender<()>>,
    ) -> (Arc<MediaScopes>, Arc<Mutex<Vec<String>>>) {
        let commands = Arc::new(Mutex::new(Vec::new()));
        let exported = ExportedService::new(Arc::new(ImportProvider {
            base: Provider {commands: commands.clone(), release_fail: AtomicUsize::new(release_fail)},
            batches: AtomicUsize::new(0), fail_batch, unknown, gated_operation,
            gate: Mutex::new(gate), entered,
        }));
        let imported = unsafe { NativeService::import(exported.table(), Arc::new(())) }.unwrap();
        let client = omni_native_runtime::task::block_on(Client::bind(imported)).unwrap();
        (MediaScopes::new(client), commands)
    }
    #[test]
    fn native_import_and_publication_share_the_original_scope_and_single_release() {
        let (scopes, commands) = import_fixture(0, false, 0, "", None, None);
        scopes.require_native_import().unwrap();
        scopes.require_native_import().unwrap();
        let key = RequestKey::new("s", "import").unwrap();
        omni_native_runtime::task::block_on(async {
            assert!(scopes.import_uris(key.clone(), Vec::new()).await.unwrap().is_empty());
            assert_eq!(scopes.count(), 0);
            scopes.stage(key.clone(), json!({"url":"data:image/png;base64,YQ==","id":"asset"})).await.unwrap();
            let uris = vec!["original:first".into(), "original:second".into()];
            assert_eq!(scopes.import_uris(key.clone(), uris.clone()).await.unwrap(), uris);
            assert_eq!(scopes.count(), 1);
            scopes.release(key.clone()).await.unwrap();
            scopes.release(key).await.unwrap();
        });
        let log = commands.lock().unwrap();
        assert_eq!(log.iter().filter(|s|s.starts_with("create:")).count(), 1);
        assert_eq!(log.iter().filter(|s|s.as_str()=="describe_import").count(), 1);
        assert_eq!(log.iter().filter(|s|s.as_str()=="release").count(), 1);
        assert_eq!(scopes.count(), 0);
    }
    #[test]
    fn partial_native_import_failure_retains_original_scope_until_terminal_release() {
        let (scopes, commands) = import_fixture(2, false, 0, "", None, None);
        let key = RequestKey::new("s", "partial").unwrap();
        omni_native_runtime::task::block_on(async {
            let uris = (0..65).map(|index|format!("original:{index}")).collect();
            let error = scopes.import_uris(key.clone(), uris).await.unwrap_err();
            assert!(matches!(error, Error::Sdk {uncertain:false,..}));
            assert_eq!(scopes.count(), 1);
            assert!(!commands.lock().unwrap().iter().any(|s|s=="release"));
            scopes.release(key).await.unwrap();
        });
        let log = commands.lock().unwrap();
        assert!(log.iter().any(|s|s=="import:64"));
        assert!(log.iter().any(|s|s=="import:1"));
        assert_eq!(log.iter().filter(|s|s.starts_with("create:")).count(), 1);
        assert_eq!(log.iter().filter(|s|s.as_str()=="release").count(), 1);
        assert_eq!(scopes.count(), 0);
    }
    #[test]
    fn unknown_native_import_blocks_new_work_and_retains_failed_release_for_retry() {
        let (scopes, commands) = import_fixture(1, true, 1, "", None, None);
        let key = RequestKey::new("s", "unknown").unwrap();
        omni_native_runtime::task::block_on(async {
            let error = scopes.import_uris(key.clone(), vec!["original:one".into()]).await.unwrap_err();
            assert!(matches!(error, Error::Sdk {uncertain:true,..}));
            assert!(scopes.import_uris(key.clone(), vec!["original:two".into()]).await.is_err());
            assert!(scopes.stage(key.clone(), json!({"url":"data:image/png;base64,YQ==","id":"asset"})).await.is_err());
            assert!(scopes.release(key.clone()).await.is_err());
            assert_eq!(scopes.count(), 1);
            scopes.release(key).await.unwrap();
        });
        let log = commands.lock().unwrap();
        assert_eq!(log.iter().filter(|s|s.starts_with("import:")).count(), 1);
        assert_eq!(log.iter().filter(|s|s.as_str()=="release").count(), 2);
        assert!(!log.iter().any(|s|s.starts_with("begin:")));
        assert_eq!(scopes.count(), 0);
    }
    #[test]
    fn dropped_native_import_observer_keeps_create_and_import_physical_fence() {
        use std::{future::Future, task::{Context, Waker}, time::Duration};
        for operation in ["create", "import"] {
            let (ready, physical) = omni_native_runtime::promise::promise();
            let (entered, observed) = std::sync::mpsc::channel();
            let (scopes, commands) = import_fixture(0, false, 0, operation, Some(physical), Some(entered));
            let key = RequestKey::new("s", operation).unwrap();
            let mut observer = Box::pin(scopes.import_uris(key.clone(), vec!["original:one".into()]));
            assert!(observer.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
            observed.recv_timeout(Duration::from_secs(3)).unwrap();
            drop(observer);
            let (owner, request) = (scopes.clone(), key.clone());
            let (done, completed) = std::sync::mpsc::channel();
            let release = std::thread::spawn(move || {
                let result = omni_native_runtime::task::block_on(owner.release(request));
                done.send(()).unwrap(); result
            });
            assert!(completed.recv_timeout(Duration::from_millis(30)).is_err());
            assert_eq!(scopes.count(), 1);
            assert!(!commands.lock().unwrap().iter().any(|s|s=="release"));
            ready.resolve(());
            release.join().unwrap().unwrap();
            assert_eq!(scopes.count(), 0);
            let log = commands.lock().unwrap();
            assert_eq!(log.iter().filter(|s|s.starts_with("create:")).count(), 1);
            assert_eq!(log.iter().filter(|s|s.as_str()=="import:1").count(), 1);
            assert_eq!(log.iter().filter(|s|s.as_str()=="release").count(), 1);
        }
    }
    #[test]
    fn native_import_export_rejects_publication_only_provider_before_resource_admission() {
        let (scopes, commands) = fixture(0);
        assert!(scopes.require_native_import().is_err());
        assert_eq!(scopes.count(), 0);
        assert!(commands.lock().unwrap().is_empty());
    }
}
