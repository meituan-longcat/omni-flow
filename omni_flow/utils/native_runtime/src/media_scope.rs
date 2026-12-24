//! Address-free media operations on an existing BlobStore/request registry.
//! The native service capability supplies authority; scope/record IDs only
//! identify its original entries. Chunks are bytes, never process addresses.
use crate::service_abi::NativeService;
use std::sync::Arc;
pub const CHUNK_BYTES: usize = crate::limits::MEDIA_SCOPE_CHUNK_BYTES;
const MAGIC: &[u8; 4] = b"OMBS";
pub const VERSION: u32 = 1;
pub const IMPORT_BATCH: usize = crate::limits::MEDIA_SCOPE_IMPORT_BATCH;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    pub request: u64,
    pub id: u64,
}
#[derive(Debug, Clone)]
pub struct Failure {
    pub unconfirmed: bool,
    pub message: String,
}
impl Failure {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            unconfirmed: false,
            message: message.into(),
        }
    }
    pub fn unknown(message: impl Into<String>) -> Self {
        Self {
            unconfirmed: true,
            message: message.into(),
        }
    }
}
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Failure {}
pub type Result<T> = std::result::Result<T, Failure>;
#[derive(Debug)]
pub enum Command {
    Describe,
    Create {
        name: String,
        session: String,
    },
    Begin {
        scope: Scope,
        kind: String,
        mime: String,
        len: u64,
        media_id: String,
    },
    Write {
        scope: Scope,
        record: String,
        offset: u64,
        bytes: Vec<u8>,
    },
    Finish {
        scope: Scope,
        record: String,
    },
    Release {
        scope: Scope,
    },
    DescribeImport,
    Import { scope: Scope, uris: Vec<String> },
}
#[derive(Debug)]
pub enum Reply {
    Capabilities { chunk: u64 },
    Scope(Scope),
    Writer(String),
    Written,
    Reference(String),
    Released,
    ImportCapabilities { batch: u64 },
    References(Vec<String>),
    Failed(Failure),
}
fn integer(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}
fn block(output: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
    let len =
        u64::try_from(bytes.len()).map_err(|_| Failure::invalid("media frame length overflow"))?;
    if output
        .len()
        .checked_add(8)
        .and_then(|n| n.checked_add(bytes.len()))
        .is_none_or(|n| n > crate::DEFAULT_MAX_FRAME_BYTES)
    {
        return Err(Failure::invalid("media frame exceeds native service bound"));
    }
    integer(output, len);
    output.extend_from_slice(bytes);
    Ok(())
}
fn text(output: &mut Vec<u8>, value: &str) -> Result<()> {
    block(output, value.as_bytes())
}
fn scope(output: &mut Vec<u8>, value: Scope) {
    integer(output, value.request);
    integer(output, value.id);
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (value, rest) = self
            .0
            .split_at_checked(count)
            .ok_or_else(|| Failure::invalid("truncated media frame"))?;
        self.0 = rest;
        Ok(value)
    }
    fn number(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| Failure::invalid("media integer"))?,
        ))
    }
    fn bytes(&mut self) -> Result<&'a [u8]> {
        let count = usize::try_from(self.number()?)
            .map_err(|_| Failure::invalid("media block length overflow"))?;
        self.take(count)
    }
    fn text(&mut self) -> Result<String> {
        String::from_utf8(self.bytes()?.to_vec()).map_err(|_| Failure::invalid("media frame UTF-8"))
    }
    fn scope(&mut self) -> Result<Scope> {
        let value = Scope {
            request: self.number()?,
            id: self.number()?,
        };
        if value.request == 0 || value.id == 0 {
            return Err(Failure::invalid(
                "media requires original nonzero scope/generation",
            ));
        }
        Ok(value)
    }
    fn done(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(Failure::invalid("trailing media frame bytes"))
        }
    }
}
fn header(kind: u8) -> Vec<u8> {
    let mut output = MAGIC.to_vec();
    output.extend_from_slice(&VERSION.to_le_bytes());
    output.push(kind);
    output
}
fn read_header(bytes: &[u8]) -> Result<(u8, Reader<'_>)> {
    if bytes.len() > crate::DEFAULT_MAX_FRAME_BYTES {
        return Err(Failure::invalid("media service frame bound"));
    }
    let mut input = Reader(bytes);
    if input.take(4)? != MAGIC || input.take(4)? != VERSION.to_le_bytes() {
        return Err(Failure::invalid("media service protocol/version differs"));
    }
    let kind = input.take(1)?[0];
    Ok((kind, input))
}
impl Command {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut output = header(match self {
            Self::Describe => 0,
            Self::Create { .. } => 1,
            Self::Begin { .. } => 2,
            Self::Write { .. } => 3,
            Self::Finish { .. } => 4,
            Self::Release { .. } => 5,
            Self::DescribeImport => 6,
            Self::Import { .. } => 7,
        });
        match self {
            Self::Describe | Self::DescribeImport => {}
            Self::Create { name, session } => {
                text(&mut output, name)?;
                text(&mut output, session)?;
            }
            Self::Begin {
                scope: value,
                kind,
                mime,
                len,
                media_id,
            } => {
                scope(&mut output, *value);
                text(&mut output, kind)?;
                text(&mut output, mime)?;
                integer(&mut output, *len);
                text(&mut output, media_id)?;
            }
            Self::Write {
                scope: value,
                record,
                offset,
                bytes,
            } => {
                if bytes.len() > CHUNK_BYTES {
                    return Err(Failure::invalid("media chunk bound"));
                }
                scope(&mut output, *value);
                text(&mut output, record)?;
                integer(&mut output, *offset);
                block(&mut output, bytes)?;
            }
            Self::Finish {
                scope: value,
                record,
            } => {
                scope(&mut output, *value);
                text(&mut output, record)?;
            }
            Self::Release { scope: value } => scope(&mut output, *value),
            Self::Import { scope: value, uris } => {
                if uris.is_empty() || uris.len() > IMPORT_BATCH {
                    return Err(Failure::invalid("media import batch bound"));
                }
                scope(&mut output, *value);
                integer(&mut output, uris.len() as u64);
                for uri in uris { text(&mut output, uri)?; }
            }
        }
        Ok(output)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (kind, mut input) = read_header(bytes)?;
        let result = match kind {
            0 => Self::Describe,
            1 => Self::Create {
                name: input.text()?,
                session: input.text()?,
            },
            2 => Self::Begin {
                scope: input.scope()?,
                kind: input.text()?,
                mime: input.text()?,
                len: input.number()?,
                media_id: input.text()?,
            },
            3 => {
                let scope = input.scope()?;
                let record = input.text()?;
                let offset = input.number()?;
                let bytes = input.bytes()?;
                if bytes.len() > CHUNK_BYTES {
                    return Err(Failure::invalid("media chunk bound"));
                }
                Self::Write {
                    scope,
                    record,
                    offset,
                    bytes: bytes.to_vec(),
                }
            }
            4 => Self::Finish {
                scope: input.scope()?,
                record: input.text()?,
            },
            5 => Self::Release {
                scope: input.scope()?,
            },
            6 => Self::DescribeImport,
            7 => {
                let scope = input.scope()?;
                let count = input.number()?;
                if count == 0 || count > IMPORT_BATCH as u64 {
                    return Err(Failure::invalid("media import batch bound"));
                }
                let uris = (0..count).map(|_| input.text()).collect::<Result<Vec<_>>>()?;
                Self::Import { scope, uris }
            }
            _ => return Err(Failure::invalid("unknown media service command")),
        };
        input.done()?;
        Ok(result)
    }
}
impl Reply {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut output = header(match self {
            Self::Capabilities { .. } => 64,
            Self::Scope(_) => 65,
            Self::Writer(_) => 66,
            Self::Written => 67,
            Self::Reference(_) => 68,
            Self::Released => 69,
            Self::ImportCapabilities { .. } => 70,
            Self::References(_) => 71,
            Self::Failed(_) => 127,
        });
        match self {
            Self::Capabilities { chunk } => integer(&mut output, *chunk),
            Self::ImportCapabilities { batch } => integer(&mut output, *batch),
            Self::References(uris) => {
                if uris.len() > IMPORT_BATCH { return Err(Failure::invalid("media import reply bound")); }
                integer(&mut output, uris.len() as u64);
                for uri in uris { text(&mut output, uri)?; }
            }
            Self::Scope(value) => scope(&mut output, *value),
            Self::Writer(value) | Self::Reference(value) => text(&mut output, value)?,
            Self::Failed(error) => {
                output.push(u8::from(error.unconfirmed));
                text(&mut output, &error.message)?;
            }
            _ => {}
        };
        Ok(output)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (kind, mut input) = read_header(bytes)?;
        let reply = match kind {
            64 => Self::Capabilities {
                chunk: input.number()?,
            },
            65 => Self::Scope(input.scope()?),
            66 => Self::Writer(input.text()?),
            67 => Self::Written,
            68 => Self::Reference(input.text()?),
            69 => Self::Released,
            70 => Self::ImportCapabilities { batch: input.number()? },
            71 => {
                let count = input.number()?;
                if count > IMPORT_BATCH as u64 { return Err(Failure::unknown("media import reply bound")); }
                Self::References((0..count).map(|_| input.text()).collect::<Result<Vec<_>>>()?)
            }
            127 => {
                let flag = input.take(1)?[0];
                if flag > 1 {
                    return Err(Failure::unknown("invalid media completion flag"));
                }
                Self::Failed(Failure {
                    unconfirmed: flag == 1,
                    message: input.text()?,
                })
            }
            _ => return Err(Failure::unknown("unknown media service reply")),
        };
        input.done()?;
        Ok(reply)
    }
}
#[derive(Clone)]
pub struct Client {
    service: Arc<NativeService>,
}
impl Client {
    pub async fn bind(service: Arc<NativeService>) -> Result<Self> {
        let service = service
            .native_only("media scope provider", false)
            .map_err(Failure::invalid)?;
        let client = Self { service };
        match client.call(Command::Describe).await? {
            Reply::Capabilities { chunk } if chunk == CHUNK_BYTES as u64 => Ok(client),
            _ => Err(Failure::invalid(
                "media scope provider lacks bounded native staging protocol",
            )),
        }
    }
    pub fn execution_contract(&self) -> crate::service_abi::ExecutionContract {
        self.service.execution_contract()
    }
    /// Separate negotiation keeps the original publication protocol intact.
    /// An older/custom provider must explicitly implement native import.
    pub async fn require_import(&self) -> Result<()> {
        match self.call(Command::DescribeImport).await? {
            Reply::ImportCapabilities { batch } if batch == IMPORT_BATCH as u64 => Ok(()),
            _ => Err(Failure::invalid("media provider lacks native scope import capability")),
        }
    }
    pub async fn import(&self, scope: Scope, uris: Vec<String>) -> Result<Vec<String>> {
        let count = uris.len();
        match self.call(Command::Import { scope, uris }).await? {
            Reply::References(values) if values.len() == count => Ok(values),
            _ => Err(Failure::unknown("media import completion extent differs; original scope retained")),
        }
    }
    async fn call(&self, command: Command) -> Result<Reply> {
        let bytes = command.encode()?;
        let reply = self
            .service
            .call(&bytes)
            .await
            .ok_or_else(|| {
                Failure::unknown("media scope completion absent; original owner retained")
            })?
            .map_err(Failure::unknown)?;
        match Reply::decode(&reply).map_err(|error| Failure::unknown(error.message))? {
            Reply::Failed(error) => Err(error),
            reply => Ok(reply),
        }
    }
    pub async fn create(&self, name: String, session: String) -> Result<Scope> {
        match self.call(Command::Create { name, session }).await? {
            Reply::Scope(scope) => Ok(scope),
            _ => Err(Failure::unknown("media scope create reply differs")),
        }
    }
    pub async fn put(
        &self,
        scope: Scope,
        kind: String,
        mime: String,
        media_id: String,
        data: Vec<u8>,
    ) -> Result<String> {
        let len = u64::try_from(data.len())
            .map_err(|_| Failure::invalid("media payload size overflow"))?;
        let record = match self
            .call(Command::Begin {
                scope,
                kind,
                mime,
                len,
                media_id,
            })
            .await?
        {
            Reply::Writer(record) => record,
            _ => return Err(Failure::unknown("media writer reply differs")),
        };
        for (index, bytes) in data.chunks(CHUNK_BYTES).enumerate() {
            let offset = index
                .checked_mul(CHUNK_BYTES)
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| Failure::invalid("media chunk offset overflow"))?;
            if !matches!(
                self.call(Command::Write {
                    scope,
                    record: record.clone(),
                    offset,
                    bytes: bytes.to_vec()
                })
                .await?,
                Reply::Written
            ) {
                return Err(Failure::unknown("media chunk completion differs"));
            }
        }
        match self.call(Command::Finish { scope, record }).await? {
            Reply::Reference(uri) => Ok(uri),
            _ => Err(Failure::unknown("media publication reply differs")),
        }
    }
    pub async fn release(&self, scope: Scope) -> Result<()> {
        match self.call(Command::Release { scope }).await? {
            Reply::Released => Ok(()),
            _ => Err(Failure::unknown("media release completion differs")),
        }
    }
}

/// Exactly the original media data URI decoder contract. This common helper is
/// shared with Data Flow's direct BlobHandle path; chunks do not alter padding,
/// supported MIME families, tolerated trailing bits or passthrough semantics.
pub fn decode_data_uri(source: &str) -> Result<Option<(String, Vec<u8>)>> {
    let Some(source) = source.strip_prefix("data:") else {
        return Ok(None);
    };
    let Some((header, encoded)) = source.split_once(',') else {
        return Ok(None);
    };
    let header = header.to_lowercase();
    if !header.contains(";base64") {
        return Ok(None);
    }
    let mime = header.split(';').next().unwrap_or("");
    if !matches!(mime.split('/').next(), Some("image" | "audio" | "video")) {
        return Ok(None);
    }
    let unpadded = encoded.trim_end_matches('=');
    let padding = encoded.len() - unpadded.len();
    let valid = match unpadded.len() % 4 {
        0 => padding == 0,
        2 => padding == 2,
        3 => padding == 1,
        _ => false,
    };
    if !valid {
        return Err(Failure::invalid("invalid media base64 encoding"));
    }
    let bytes = base64::decode_config(unpadded, base64::STANDARD.decode_allow_trailing_bits(true))
        .map_err(|_| Failure::invalid("invalid media base64 encoding"))?;
    Ok(Some((mime.into(), bytes)))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_import_is_separately_negotiated_and_bounded() {
        let original = Reply::Capabilities { chunk: CHUNK_BYTES as u64 }.encode().unwrap();
        assert_eq!(original.len(), 17, "the original v1 staging reply is unchanged");
        assert!(matches!(Command::decode(&Command::DescribeImport.encode().unwrap()).unwrap(), Command::DescribeImport));
        let command = Command::Import { scope: Scope { request: 3, id: 5 }, uris: vec!["source".into(); IMPORT_BATCH] };
        let encoded = command.encode().unwrap();
        assert!(matches!(Command::decode(&encoded).unwrap(), Command::Import { uris, .. } if uris.len() == IMPORT_BATCH));
        for end in 0..encoded.len() { assert!(Command::decode(&encoded[..end]).is_err()); }
        for count in [0, IMPORT_BATCH + 1] {
            assert!(Command::Import { scope: Scope { request: 3, id: 5 }, uris: vec!["source".into(); count] }.encode().is_err());
        }
        let reply = Reply::References(vec!["localized".into(); IMPORT_BATCH]).encode().unwrap();
        assert!(matches!(Reply::decode(&reply).unwrap(), Reply::References(values) if values.len() == IMPORT_BATCH));
    }
    #[test]
    fn binary_protocol_rejects_version_extent_and_trailing_bytes() {
        let scope = Scope { request: 4, id: 8 };
        let command = Command::Write {
            scope,
            record: "original".into(),
            offset: 0,
            bytes: vec![1, 2, 3],
        };
        let bytes = command.encode().unwrap();
        assert!(matches!(
            Command::decode(&bytes).unwrap(),
            Command::Write {
                scope: Scope { request: 4, id: 8 },
                ..
            }
        ));
        for end in 0..bytes.len() {
            assert!(Command::decode(&bytes[..end]).is_err());
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(Command::decode(&extra).is_err());
        let mut version = bytes;
        version[4] = 9;
        assert!(Command::decode(&version).is_err());
        assert!(Command::Write {
            scope,
            record: "original".into(),
            offset: 0,
            bytes: vec![0; CHUNK_BYTES + 1]
        }
        .encode()
        .is_err());
    }
    #[test]
    fn decoder_preserves_strict_original_padding_and_passthrough() {
        for (encoded, expected) in [
            ("", &b""[..]),
            ("Zg==", &b"f"[..]),
            ("Zh==", &b"f"[..]),
            ("Zm8=", &b"fo"[..]),
            ("Zm9v", &b"foo"[..]),
        ] {
            assert_eq!(
                decode_data_uri(&format!("data:AUDIO/WAV;BASE64,{encoded}"))
                    .unwrap()
                    .unwrap(),
                ("audio/wav".into(), expected.to_vec())
            );
        }
        for encoded in [
            "====",
            "Zm9v=",
            "Zm9v====",
            "Zg",
            "Zg=",
            "Zg===",
            "Zm8",
            "Zm8==",
            "Zm9v=Zg==",
            "Zm=v",
            "Zg==\n",
            "中文",
        ] {
            assert!(decode_data_uri(&format!("data:audio/wav;base64,{encoded}")).is_err());
        }
        for source in [
            "plain",
            "data:text/plain;base64,invalid",
            "data:audio/wav,plain",
        ] {
            assert!(decode_data_uri(source).unwrap().is_none());
        }
    }
}
