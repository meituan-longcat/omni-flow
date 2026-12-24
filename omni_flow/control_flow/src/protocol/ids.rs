//! Type-aware, Python-compatible canonical identities. Python qualified names
//! below are wire constants, not dependencies on Python implementations.
use super::Index;
use crate::{nonempty, Error, Result};
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const PROTOCOL_VERSION: &str = "token-path/v1";

const KEY_HASH_SEED: ahash::RandomState = ahash::RandomState::with_seeds(
    0x517c_c1b7_2722_0a95,
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
);

#[inline]
fn hash_request_key(session_id: &str, gc_id: &str) -> u64 {
    use std::hash::{BuildHasher, Hash, Hasher};
    let mut hasher = KEY_HASH_SEED.build_hasher();
    session_id.hash(&mut hasher);
    gc_id.hash(&mut hasher);
    hasher.finish()
}

#[inline]
fn hash_path_token(node: &str, activation: &str, ordinal: &Index, event: &str) -> u64 {
    use std::hash::{BuildHasher, Hash, Hasher};
    let mut hasher = KEY_HASH_SEED.build_hasher();
    node.hash(&mut hasher);
    activation.hash(&mut hasher);
    ordinal.hash(&mut hasher);
    event.hash(&mut hasher);
    hasher.finish()
}

#[derive(Clone, Eq, Deserialize)]
#[serde(try_from = "RawRequest")]
pub struct RequestKey {
    // Immutable bytes shared by cloned identity values; field boundaries remain explicit.
    storage: std::sync::Arc<str>,
    gc_offset: usize,
    hash: u64,
}
impl PartialEq for RequestKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.gc_offset == other.gc_offset
            && (std::sync::Arc::ptr_eq(&self.storage, &other.storage)
                || *self.storage == *other.storage)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRequest {
    session_id: String,
    gc_id: String,
}
impl TryFrom<RawRequest> for RequestKey {
    type Error = Error;
    fn try_from(raw: RawRequest) -> Result<Self> {
        Self::new(raw.session_id, raw.gc_id)
    }
}
impl RequestKey {
    pub fn from_strs(session_id: &str, gc_id: &str) -> Result<Self> {
        nonempty(session_id, "session_id")?;
        nonempty(gc_id, "gc_id")?;
        let gc_offset = session_id.len();
        let total = gc_offset + gc_id.len();
        let storage: std::sync::Arc<str> = if total <= 256 {
            let mut buf = [0u8; 256];
            buf[..gc_offset].copy_from_slice(session_id.as_bytes());
            buf[gc_offset..total].copy_from_slice(gc_id.as_bytes());
            // SAFETY: Both slices are valid UTF-8.
            let joined = unsafe { std::str::from_utf8_unchecked(&buf[..total]) };
            std::sync::Arc::from(joined)
        } else {
            let mut storage = String::with_capacity(total);
            storage.push_str(session_id);
            storage.push_str(gc_id);
            storage.into()
        };
        let hash = hash_request_key(session_id, gc_id);
        Ok(Self { storage, gc_offset, hash })
    }
    pub fn new(session_id: impl Into<String>, gc_id: impl Into<String>) -> Result<Self> {
        let session_id = session_id.into();
        let gc_id = gc_id.into();
        Self::from_strs(&session_id, &gc_id)
    }
    #[inline]
    pub(crate) fn fast_hash(&self) -> u64 {
        self.hash
    }
    pub fn session_id(&self) -> &str {
        &self.storage[..self.gc_offset]
    }
    pub fn gc_id(&self) -> &str {
        &self.storage[self.gc_offset..]
    }
    pub fn canonical(&self) -> Canonical {
        Canonical::Dataclass(
            "omni_flow.control_flow.protocol.ids.RequestKey".into(),
            vec![
                ("session_id".into(), self.session_id().into()),
                ("gc_id".into(), self.gc_id().into()),
            ],
        )
    }
}

#[derive(Clone, Eq, Deserialize)]
#[serde(try_from = "RawToken")]
pub struct PathToken {
    storage: std::sync::Arc<str>,
    activation_offset: usize,
    event_offset: usize,
    yield_ordinal: Index,
    hash: u64,
}
impl PartialEq for PathToken {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.yield_ordinal == other.yield_ordinal
            && self.activation_offset == other.activation_offset
            && self.event_offset == other.event_offset
            && (std::sync::Arc::ptr_eq(&self.storage, &other.storage)
                || *self.storage == *other.storage)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawToken {
    node_key: String,
    activation_id: String,
    yield_ordinal: Index,
    event_id: String,
}
impl TryFrom<RawToken> for PathToken {
    type Error = Error;
    fn try_from(v: RawToken) -> Result<Self> {
        Self::new(v.node_key, v.activation_id, v.yield_ordinal, v.event_id)
    }
}
impl PathToken {
    pub fn from_strs<I: TryInto<Index>>(
        node: &str,
        activation: &str,
        ordinal: I,
        event: &str,
    ) -> Result<Self>
    where
        I::Error: std::fmt::Display,
    {
        let ordinal = ordinal
            .try_into()
            .map_err(|error| Error::Protocol(error.to_string()))?;
        nonempty(node, "node_key")?;
        nonempty(activation, "activation_id")?;
        nonempty(event, "event_id")?;
        let activation_offset = node.len();
        let event_offset = activation_offset + activation.len();
        let total = event_offset + event.len();
        let storage: std::sync::Arc<str> = if total <= 256 {
            let mut buf = [0u8; 256];
            buf[..activation_offset].copy_from_slice(node.as_bytes());
            buf[activation_offset..event_offset].copy_from_slice(activation.as_bytes());
            buf[event_offset..total].copy_from_slice(event.as_bytes());
            // SAFETY: All three slices are valid UTF-8.
            let joined = unsafe { std::str::from_utf8_unchecked(&buf[..total]) };
            std::sync::Arc::from(joined)
        } else {
            let mut storage = String::with_capacity(total);
            storage.push_str(node);
            storage.push_str(activation);
            storage.push_str(event);
            storage.into()
        };
        let hash = hash_path_token(node, activation, &ordinal, event);
        Ok(Self {
            storage,
            activation_offset,
            event_offset,
            yield_ordinal: ordinal,
            hash,
        })
    }
    pub fn new<I: TryInto<Index>>(
        node: impl Into<String>,
        activation: impl Into<String>,
        ordinal: I,
        event: impl Into<String>,
    ) -> Result<Self>
    where
        I::Error: std::fmt::Display,
    {
        let node = node.into();
        let activation = activation.into();
        let event = event.into();
        Self::from_strs(&node, &activation, ordinal, &event)
    }
    pub fn node_key(&self) -> &str {
        &self.storage[..self.activation_offset]
    }
    pub fn activation_id(&self) -> &str {
        &self.storage[self.activation_offset..self.event_offset]
    }
    pub fn yield_ordinal(&self) -> &Index {
        &self.yield_ordinal
    }
    pub fn event_id(&self) -> &str {
        &self.storage[self.event_offset..]
    }
    pub fn canonical(&self) -> Canonical {
        Canonical::Dataclass(
            "omni_flow.control_flow.protocol.ids.PathToken".into(),
            vec![
                ("node_key".into(), self.node_key().into()),
                ("activation_id".into(), self.activation_id().into()),
                ("yield_ordinal".into(), (&self.yield_ordinal).into()),
                ("event_id".into(), self.event_id().into()),
            ],
        )
    }
}

impl Serialize for RequestKey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = serializer.serialize_struct("RequestKey", 2)?;
        fields.serialize_field("session_id", self.session_id())?;
        fields.serialize_field("gc_id", self.gc_id())?;
        fields.end()
    }
}
impl std::hash::Hash for RequestKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}
impl std::fmt::Debug for RequestKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("RequestKey")
            .field("session_id", &self.session_id())
            .field("gc_id", &self.gc_id())
            .finish()
    }
}

impl Serialize for PathToken {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = serializer.serialize_struct("PathToken", 4)?;
        fields.serialize_field("node_key", self.node_key())?;
        fields.serialize_field("activation_id", self.activation_id())?;
        fields.serialize_field("yield_ordinal", self.yield_ordinal())?;
        fields.serialize_field("event_id", self.event_id())?;
        fields.end()
    }
}
impl std::hash::Hash for PathToken {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}
impl std::fmt::Debug for PathToken {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("PathToken")
            .field("node_key", &self.node_key())
            .field("activation_id", &self.activation_id())
            .field("yield_ordinal", &self.yield_ordinal())
            .field("event_id", &self.event_id())
            .finish()
    }
}

pub type TokenPath = Vec<PathToken>;

/// Explicit type tags preserve tuple/list, bool/int, enum and dataclass identity.
/// Integer strings support Python's arbitrary precision without truncation.
#[derive(Clone, Debug)]
pub enum Canonical {
    None,
    Bool(bool),
    Int(String),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Enum(String, String),
    Dataclass(String, Vec<(String, Canonical)>),
    Mapping(Vec<(Canonical, Canonical)>),
    Tuple(Vec<Canonical>),
    List(Vec<Canonical>),
    Set(Vec<Canonical>),
}
impl From<&str> for Canonical {
    fn from(v: &str) -> Self {
        Self::Str(v.into())
    }
}
impl From<String> for Canonical {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}
impl From<u64> for Canonical {
    fn from(v: u64) -> Self {
        Self::Int(v.to_string())
    }
}
impl From<i64> for Canonical {
    fn from(v: i64) -> Self {
        Self::Int(v.to_string())
    }
}
impl From<i32> for Canonical {
    fn from(v: i32) -> Self {
        Self::Int(v.to_string())
    }
}
impl From<Index> for Canonical {
    fn from(v: Index) -> Self {
        Self::Int(v.to_string())
    }
}
impl From<&Index> for Canonical {
    fn from(v: &Index) -> Self {
        Self::Int(v.to_string())
    }
}

fn float_hex(value: f64) -> Result<String> {
    if !value.is_finite() {
        return Err(Error::Protocol(
            "non-finite floats are not canonical".into(),
        ));
    }
    let bits = value.to_bits();
    let sign = if bits >> 63 == 1 { "-" } else { "" };
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = bits & ((1u64 << 52) - 1);
    if exp == 0 && mantissa == 0 {
        return Ok(format!("{sign}0x0.0p+0"));
    }
    let exponent = if exp == 0 { -1022 } else { exp - 1023 };
    Ok(format!(
        "{sign}0x{}.{mantissa:013x}p{exponent:+}",
        if exp == 0 { 0 } else { 1 }
    ))
}
impl Canonical {
    pub fn value(&self) -> Result<Value> {
        let seq = |values: &[Canonical]| -> Result<Vec<Value>> {
            values.iter().map(Self::value).collect()
        };
        Ok(match self {
            Self::None => json!(["none"]),
            Self::Bool(v) => json!(["bool", v]),
            Self::Int(v) => {
                let digits = v.strip_prefix('-').unwrap_or(v);
                if digits.is_empty()
                    || !digits.bytes().all(|c| c.is_ascii_digit())
                    || (digits.len() > 1 && digits.starts_with('0'))
                    || v == "-0"
                {
                    return Err(Error::Protocol("non-canonical integer".into()));
                }
                json!(["int", v])
            }
            Self::Float(v) => json!(["float", float_hex(*v)?]),
            Self::Str(v) => json!(["str", v]),
            Self::Bytes(v) => json!(["bytes", base64::encode(v)]),
            Self::Enum(typ, name) => json!(["enum", typ, name]),
            Self::Dataclass(typ, fields) => json!([
                "dataclass",
                typ,
                fields
                    .iter()
                    .map(|(k, v)| Ok(json!([k, v.value()?])))
                    .collect::<Result<Vec<_>>>()?
            ]),
            Self::Tuple(v) => json!(["tuple", seq(v)?]),
            Self::List(v) => json!(["list", seq(v)?]),
            Self::Set(v) => {
                let mut encoded: Vec<_> = seq(v)?.into_iter().map(|v| (v.to_string(), v)).collect();
                encoded.sort_by(|a, b| a.0.cmp(&b.0));
                encoded.dedup_by(|a, b| a.0 == b.0);
                json!([
                    "set",
                    encoded.into_iter().map(|(_, v)| v).collect::<Vec<_>>()
                ])
            }
            Self::Mapping(v) => {
                let mut pairs = v
                    .iter()
                    .map(|(k, v)| {
                        let k = k.value()?;
                        Ok((k.to_string(), json!([k, v.value()?])))
                    })
                    .collect::<Result<Vec<_>>>()?;
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
                json!([
                    "mapping",
                    pairs.into_iter().map(|(_, v)| v).collect::<Vec<_>>()
                ])
            }
        })
    }
    pub fn serialize(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.write_json(&mut bytes)?;
        Ok(bytes)
    }

    // Emit the existing canonical JSON bytes without building a second Value
    // tree. Strings still use serde_json escaping. Only unordered containers
    // need temporary encodings, for the protocol's lexical ordering rule.
    fn write_json(&self, bytes: &mut Vec<u8>) -> Result<()> {
        fn string(bytes: &mut Vec<u8>, value: &str) {
            serde_json::to_writer(bytes, value).expect("writing JSON string to Vec");
        }
        fn sequence(bytes: &mut Vec<u8>, values: &[Canonical]) -> Result<()> {
            bytes.push(b'[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 { bytes.push(b','); }
                value.write_json(bytes)?;
            }
            bytes.push(b']');
            Ok(())
        }
        match self {
            Self::None => bytes.extend_from_slice(b"[\"none\"]"),
            Self::Bool(value) => bytes.extend_from_slice(if *value {
                b"[\"bool\",true]"
            } else { b"[\"bool\",false]" }),
            Self::Int(value) => {
                let digits = value.strip_prefix('-').unwrap_or(value);
                if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit())
                    || (digits.len() > 1 && digits.starts_with('0')) || value == "-0" {
                    return Err(Error::Protocol("non-canonical integer".into()));
                }
                bytes.extend_from_slice(b"[\"int\",");
                string(bytes, value);
                bytes.push(b']');
            }
            Self::Float(value) => {
                bytes.extend_from_slice(b"[\"float\",");
                string(bytes, &float_hex(*value)?);
                bytes.push(b']');
            }
            Self::Str(value) => {
                bytes.extend_from_slice(b"[\"str\",");
                string(bytes, value);
                bytes.push(b']');
            }
            Self::Bytes(value) => {
                bytes.extend_from_slice(b"[\"bytes\",");
                string(bytes, &base64::encode(value));
                bytes.push(b']');
            }
            Self::Enum(typ, name) => {
                bytes.extend_from_slice(b"[\"enum\",");
                string(bytes, typ);
                bytes.push(b',');
                string(bytes, name);
                bytes.push(b']');
            }
            Self::Dataclass(typ, fields) => {
                bytes.extend_from_slice(b"[\"dataclass\",");
                string(bytes, typ);
                bytes.extend_from_slice(b",[");
                for (index, (key, value)) in fields.iter().enumerate() {
                    if index != 0 { bytes.push(b','); }
                    bytes.push(b'[');
                    string(bytes, key);
                    bytes.push(b',');
                    value.write_json(bytes)?;
                    bytes.push(b']');
                }
                bytes.extend_from_slice(b"]]");
            }
            Self::Tuple(values) | Self::List(values) => {
                bytes.extend_from_slice(if matches!(self, Self::Tuple(_)) {
                    b"[\"tuple\","
                } else { b"[\"list\"," });
                sequence(bytes, values)?;
                bytes.push(b']');
            }
            Self::Set(values) => {
                let mut encoded = values.iter().map(Self::serialize).collect::<Result<Vec<_>>>()?;
                encoded.sort();
                encoded.dedup();
                bytes.extend_from_slice(b"[\"set\",[");
                for (index, value) in encoded.iter().enumerate() {
                    if index != 0 { bytes.push(b','); }
                    bytes.extend_from_slice(value);
                }
                bytes.extend_from_slice(b"]]");
            }
            Self::Mapping(values) => {
                let mut encoded = values.iter().map(|(key, value)|
                    Ok((key.serialize()?, value.serialize()?)))
                    .collect::<Result<Vec<_>>>()?;
                encoded.sort_by(|a, b| a.0.cmp(&b.0));
                bytes.extend_from_slice(b"[\"mapping\",[");
                for (index, (key, value)) in encoded.iter().enumerate() {
                    if index != 0 { bytes.push(b','); }
                    bytes.push(b'[');
                    bytes.extend_from_slice(key);
                    bytes.push(b',');
                    bytes.extend_from_slice(value);
                    bytes.push(b']');
                }
                bytes.extend_from_slice(b"]]");
            }
        }
        Ok(())
    }
}

struct DigestWriter<'a>(&'a mut CanonicalHasher);
impl std::io::Write for DigestWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write_bytes(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// Stream canonical JSON directly into Blake2b without intermediate Vec<u8> or
// Canonical String allocations, buffering small writes on the stack before
// feeding Blake2bVar::update. Output bytes are identical to Canonical::serialize.
struct CanonicalHasher {
    hasher: Blake2bVar,
    buf: [u8; 256],
    len: usize,
}
impl CanonicalHasher {
    #[inline]
    fn flush(&mut self) {
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
            self.len = 0;
        }
    }
    #[inline]
    fn from_base(base: &Blake2bVar) -> Self {
        Self {
            hasher: base.clone(),
            buf: [0u8; 256],
            len: 0,
        }
    }
    fn prehashed_namespace(namespace: &str) -> Blake2bVar {
        let mut h = Self::new(namespace, PROTOCOL_VERSION);
        h.flush();
        h.hasher
    }
    #[inline]
    fn write_bytes(&mut self, data: &[u8]) {
        let n = data.len();
        if self.len + n <= self.buf.len() {
            self.buf[self.len..self.len + n].copy_from_slice(data);
            self.len += n;
        } else {
            if self.len > 0 {
                self.hasher.update(&self.buf[..self.len]);
                self.len = 0;
            }
            if n <= self.buf.len() {
                self.buf[..n].copy_from_slice(data);
                self.len = n;
            } else {
                self.hasher.update(data);
            }
        }
    }
    fn new(namespace: &str, version: &str) -> Self {
        let mut this = Self {
            hasher: Blake2bVar::new(16).expect("valid digest size"),
            buf: [0u8; 256],
            len: 0,
        };
        this.write_bytes(b"[\"tuple\",[");
        this.str_part(version);
        this.write_bytes(b",");
        this.str_part(namespace);
        this.write_bytes(b",[\"tuple\",[");
        this
    }
    fn write_json_str(&mut self, value: &str) {
        if value
            .bytes()
            .all(|b| b >= 0x20 && b != b'"' && b != b'\\')
        {
            self.write_bytes(b"\"");
            self.write_bytes(value.as_bytes());
            self.write_bytes(b"\"");
        } else {
            serde_json::to_writer(DigestWriter(self), value)
                .expect("writing JSON string to Blake2b");
        }
    }
    fn str_part(&mut self, value: &str) {
        self.write_bytes(b"[\"str\",");
        self.write_json_str(value);
        self.write_bytes(b"]");
    }
    fn comma(&mut self) {
        self.write_bytes(b",");
    }
    fn u64_part(&mut self, value: u64) {
        self.write_bytes(b"[\"int\",\"");
        let mut buf = [0u8; 20];
        let mut n = value;
        let mut pos = buf.len();
        if n == 0 {
            pos -= 1;
            buf[pos] = b'0';
        } else {
            while n > 0 {
                pos -= 1;
                buf[pos] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        self.write_bytes(&buf[pos..]);
        self.write_bytes(b"\"]");
    }
    fn index_part(&mut self, value: &Index) {
        if let Some(small) = value.as_u64() {
            self.u64_part(small);
        } else {
            self.write_bytes(b"[\"int\",\"");
            let text = value.to_string();
            self.write_bytes(text.as_bytes());
            self.write_bytes(b"\"]");
        }
    }
    fn request_part(&mut self, request: &RequestKey) {
        self.write_bytes(
            b"[\"dataclass\",\"omni_flow.control_flow.protocol.ids.RequestKey\",[[\"session_id\",",
        );
        self.str_part(request.session_id());
        self.write_bytes(b"],[\"gc_id\",");
        self.str_part(request.gc_id());
        self.write_bytes(b"]]]");
    }
    fn path_token_part(&mut self, token: &PathToken) {
        self.write_bytes(
            b"[\"dataclass\",\"omni_flow.control_flow.protocol.ids.PathToken\",[[\"node_key\",",
        );
        self.str_part(token.node_key());
        self.write_bytes(b"],[\"activation_id\",");
        self.str_part(token.activation_id());
        self.write_bytes(b"],[\"yield_ordinal\",");
        self.index_part(token.yield_ordinal());
        self.write_bytes(b"],[\"event_id\",");
        self.str_part(token.event_id());
        self.write_bytes(b"]]]");
    }
    fn path_tuple_part(&mut self, path: &[PathToken]) {
        self.write_bytes(b"[\"tuple\",[");
        for (index, token) in path.iter().enumerate() {
            if index != 0 {
                self.write_bytes(b",");
            }
            self.path_token_part(token);
        }
        self.write_bytes(b"]]");
    }
    #[inline]
    fn finish_hex_bytes(mut self) -> [u8; 32] {
        self.write_bytes(b"]]]]");
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
        }
        let mut digest = [0; 16];
        self.hasher
            .finalize_variable(&mut digest)
            .expect("valid digest buffer");
        hex_digest_bytes(&digest)
    }
    #[inline]
    fn finish(self) -> String {
        let bytes = self.finish_hex_bytes();
        // SAFETY: `hex_digest_bytes` produces exclusively ASCII hex digits.
        unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
    }
}

fn event_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("event"))
}
fn delivery_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("delivery"))
}
fn result_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("result"))
}
fn result_event_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("result-event"))
}

#[derive(Clone)]
pub(crate) struct ResultIdPrefix {
    base: Blake2bVar,
}
impl ResultIdPrefix {
    pub(crate) fn new(request: &RequestKey) -> Self {
        let mut h = CanonicalHasher::from_base(result_base());
        h.request_part(request);
        h.comma();
        if h.len > 0 {
            h.hasher.update(&h.buf[..h.len]);
        }
        Self { base: h.hasher }
    }
    #[inline]
    pub(crate) fn finish(&self, sequence: &Index, kind_name: &str) -> String {
        let mut h = CanonicalHasher {
            hasher: self.base.clone(),
            buf: [0; 256],
            len: 0,
        };
        h.index_part(sequence);
        h.comma();
        h.str_part(kind_name);
        h.finish()
    }
}
fn terminal_delivery_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("delivery/terminal"))
}
fn lease_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("lease"))
}
fn lease_seal_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("lease-seal"))
}
fn direct_activation_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("activation/direct"))
}
fn abc_activation_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("activation/abc"))
}
fn work_destination_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("work-destination"))
}
fn execution_work_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("execution-work"))
}

#[derive(Clone)]
pub(crate) struct ExecutionWorkPrefix {
    hasher: Blake2bVar,
}
impl ExecutionWorkPrefix {
    pub(crate) fn new(request: &RequestKey, local_role: &str, work_instance: &str) -> Self {
        let mut h = CanonicalHasher::from_base(execution_work_base());
        h.request_part(request);
        h.comma();
        h.str_part(local_role);
        h.comma();
        h.str_part(work_instance);
        h.comma();
        h.flush();
        Self { hasher: h.hasher }
    }
    #[inline]
    pub(crate) fn finish_serial(&self, serial: u64) -> String {
        let mut h = CanonicalHasher::from_base(&self.hasher);
        h.u64_part(serial);
        h.finish()
    }
}

#[derive(Clone)]
pub(crate) struct LeaseSealPrefix {
    hasher: Blake2bVar,
}
impl LeaseSealPrefix {
    pub(crate) fn new(request: &RequestKey) -> Self {
        let mut h = CanonicalHasher::from_base(lease_seal_base());
        h.request_part(request);
        h.comma();
        h.flush();
        Self { hasher: h.hasher }
    }
    #[inline]
    pub(crate) fn finish_bytes(&self, lease_id: &str) -> [u8; 32] {
        let mut h = CanonicalHasher::from_base(&self.hasher);
        h.str_part(lease_id);
        h.finish_hex_bytes()
    }
}

#[derive(Clone)]
pub(crate) struct OccurrenceBasePrefix {
    hasher: Blake2bVar,
    has_prior: bool,
}
impl OccurrenceBasePrefix {
    pub(crate) fn new(scope: &str, base_path: &[PathToken]) -> Self {
        let mut h = CanonicalHasher::from_base(occurrence_base());
        h.str_part(scope);
        h.comma();
        h.write_bytes(b"[\"tuple\",[");
        for (index, token) in base_path.iter().enumerate() {
            if index != 0 {
                h.write_bytes(b",");
            }
            h.path_token_part(token);
        }
        h.flush();
        Self {
            hasher: h.hasher,
            has_prior: !base_path.is_empty(),
        }
    }
    #[inline]
    pub(crate) fn finish_with_tail(&self, tail: &PathToken) -> String {
        let mut h = CanonicalHasher::from_base(&self.hasher);
        if self.has_prior {
            h.write_bytes(b",");
        }
        h.path_token_part(tail);
        h.write_bytes(b"]]");
        h.finish()
    }
}

#[derive(Clone)]
pub(crate) struct EventIdPrefix {
    hasher: Blake2bVar,
}
impl EventIdPrefix {
    pub(crate) fn new(activation: &str, node: &str) -> Self {
        let mut h = CanonicalHasher::from_base(event_base());
        h.str_part(activation);
        h.comma();
        h.str_part(node);
        h.comma();
        h.flush();
        Self { hasher: h.hasher }
    }
    #[inline]
    pub(crate) fn finish_index_bytes(&self, ordinal: &Index) -> [u8; 32] {
        let mut h = CanonicalHasher::from_base(&self.hasher);
        h.index_part(ordinal);
        h.finish_hex_bytes()
    }
    #[inline]
    pub(crate) fn finish_index(&self, ordinal: &Index) -> String {
        let bytes = self.finish_index_bytes(ordinal);
        unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
    }
}

#[derive(Clone)]
pub(crate) struct RequestLeasePrefix {
    lease_hasher: Blake2bVar,
    seal_hasher: Blake2bVar,
    sink_wait_hasher: Blake2bVar,
    sink_finish_hasher: Blake2bVar,
}
impl RequestLeasePrefix {
    pub(crate) fn new(request: &RequestKey) -> Self {
        let mut lh = CanonicalHasher::from_base(lease_base());
        lh.request_part(request);
        lh.comma();
        lh.flush();
        let mut sh = CanonicalHasher::from_base(lease_seal_base());
        sh.request_part(request);
        sh.comma();
        sh.flush();
        let mut swh = CanonicalHasher::from_base(result_event_base());
        swh.request_part(request);
        swh.comma();
        swh.str_part("wait");
        swh.comma();
        swh.str_part("sink");
        swh.comma();
        swh.flush();
        let mut sfh = CanonicalHasher::from_base(result_event_base());
        sfh.request_part(request);
        sfh.comma();
        sfh.str_part("finish");
        sfh.comma();
        sfh.str_part("sink");
        sfh.comma();
        sfh.flush();
        Self {
            lease_hasher: lh.hasher,
            seal_hasher: sh.hasher,
            sink_wait_hasher: swh.hasher,
            sink_finish_hasher: sfh.hasher,
        }
    }
    #[inline]
    pub(crate) fn root_lease_id(&self, scope: &str, occurrence: &str, slot: &str) -> String {
        let mut h = CanonicalHasher::from_base(&self.lease_hasher);
        h.str_part(scope);
        h.comma();
        h.str_part(occurrence);
        h.comma();
        h.str_part(slot);
        h.comma();
        h.str_part("root");
        h.finish()
    }
    #[inline]
    pub(crate) fn child_lease_id(
        &self,
        parent_lease_id: &str,
        activation_id: &str,
        event_id: &str,
        route_id: &str,
        ordinal: u64,
    ) -> String {
        let mut h = CanonicalHasher::from_base(&self.lease_hasher);
        h.str_part(parent_lease_id);
        h.comma();
        h.str_part(activation_id);
        h.comma();
        h.str_part(event_id);
        h.comma();
        h.str_part(route_id);
        h.comma();
        h.u64_part(ordinal);
        h.finish()
    }
    #[inline]
    pub(crate) fn lease_seal_id(&self, lease_id: &str) -> String {
        let mut h = CanonicalHasher::from_base(&self.seal_hasher);
        h.str_part(lease_id);
        h.finish()
    }
    #[inline]
    pub(crate) fn sink_result_sequence(
        &self,
        is_wait: bool,
        activation_id: &str,
        node_key: &str,
        group_id: &str,
    ) -> u64 {
        let mut h = CanonicalHasher::from_base(if is_wait {
            &self.sink_wait_hasher
        } else {
            &self.sink_finish_hasher
        });
        h.str_part(activation_id);
        h.comma();
        h.str_part(node_key);
        h.comma();
        h.str_part(group_id);
        h.write_bytes(b"]]]]");
        if h.len > 0 {
            h.hasher.update(&h.buf[..h.len]);
        }
        let mut digest = [0u8; 16];
        h.hasher
            .finalize_variable(&mut digest)
            .expect("valid digest buffer");
        u64::from_be_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ])
    }
}

fn occurrence_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("occurrence"))
}
fn prefix_activation_base() -> &'static Blake2bVar {
    static BASE: std::sync::OnceLock<Blake2bVar> = std::sync::OnceLock::new();
    BASE.get_or_init(|| CanonicalHasher::prehashed_namespace("activation/prefix"))
}

#[derive(Clone)]
pub(crate) struct DeliverySuffix {
    bytes: Box<[u8]>,
}
impl DeliverySuffix {
    pub(crate) fn new_zero(route: &str, target: &str, group: &str, slot: &str) -> Self {
        fn push_json_str(out: &mut Vec<u8>, value: &str) {
            if value
                .bytes()
                .all(|b| b >= 0x20 && b != b'"' && b != b'\\')
            {
                out.push(b'"');
                out.extend_from_slice(value.as_bytes());
                out.push(b'"');
            } else {
                serde_json::to_writer(out, value).expect("writing JSON string");
            }
        }
        let cap = 64 + route.len() + target.len() + group.len() + slot.len();
        let mut out = Vec::with_capacity(cap);
        for field in [route, target, group, slot] {
            out.extend_from_slice(b",[\"str\",");
            push_json_str(&mut out, field);
            out.push(b']');
        }
        out.extend_from_slice(b",[\"int\",\"0\"]]]]]");
        Self {
            bytes: out.into_boxed_slice(),
        }
    }
    #[inline]
    pub(crate) fn finish_delivery_bytes(&self, event: &str) -> [u8; 32] {
        let mut h = CanonicalHasher::from_base(delivery_base());
        h.str_part(event);
        h.write_bytes(&self.bytes);
        if h.len > 0 {
            h.hasher.update(&h.buf[..h.len]);
        }
        let mut digest = [0; 16];
        h.hasher
            .finalize_variable(&mut digest)
            .expect("valid digest buffer");
        hex_digest_bytes(&digest)
    }
    #[inline]
    pub(crate) fn finish_delivery(&self, event: &str) -> String {
        let bytes = self.finish_delivery_bytes(event);
        unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
    }
}

pub fn deterministic_id_version(
    namespace: &str,
    parts: Vec<Canonical>,
    version: &str,
) -> Result<String> {
    nonempty(namespace, "namespace")?;
    nonempty(version, "version")?;
    let bytes = Canonical::Tuple(vec![
        version.into(),
        namespace.into(),
        Canonical::Tuple(parts),
    ])
    .serialize()?;
    let mut hasher = Blake2bVar::new(16).expect("valid digest size");
    hasher.update(&bytes);
    let mut digest = [0; 16];
    hasher
        .finalize_variable(&mut digest)
        .expect("valid digest buffer");
    Ok(hex_digest(&digest))
}
pub fn deterministic_id(namespace: &str, parts: Vec<Canonical>) -> Result<String> {
    deterministic_id_version(namespace, parts, PROTOCOL_VERSION)
}
pub fn direct_activation_id(
    request: &RequestKey,
    sink: &str,
    group: &str,
    trigger: &str,
) -> String {
    let mut hasher = CanonicalHasher::from_base(direct_activation_base());
    hasher.request_part(request);
    hasher.comma();
    hasher.str_part(sink);
    hasher.comma();
    hasher.str_part(group);
    hasher.comma();
    hasher.str_part(trigger);
    hasher.finish()
}
pub fn prefix_activation_id(request: &RequestKey, bucket: Canonical) -> Result<String> {
    deterministic_id("activation/prefix", vec![request.canonical(), bucket])
}
pub(crate) fn prefix_activation_id_fields(
    request: &RequestKey,
    owner_node: &str,
    group_id: &str,
    occurrence_key: &str,
) -> String {
    let mut h = CanonicalHasher::from_base(prefix_activation_base());
    h.request_part(request);
    h.comma();
    h.write_bytes(
        b"[\"dataclass\",\"omni_flow.control_flow.runtime.models.BucketKey\",[[\"request\",",
    );
    h.request_part(request);
    h.write_bytes(b"],[\"owner_node\",");
    h.str_part(owner_node);
    h.write_bytes(b"],[\"group_id\",");
    h.str_part(group_id);
    h.write_bytes(b"],[\"occurrence_key\",");
    h.str_part(occurrence_key);
    h.write_bytes(b"]]]");
    h.finish()
}
pub fn abc_activation_id(request: &RequestKey, node: &str) -> String {
    let mut hasher = CanonicalHasher::from_base(abc_activation_base());
    hasher.request_part(request);
    hasher.comma();
    hasher.str_part(node);
    hasher.comma();
    hasher.str_part("ABC");
    hasher.finish()
}
pub fn event_id(activation: &str, node: &str, ordinal: impl Into<Canonical>) -> String {
    deterministic_id(
        "event",
        vec![activation.into(), node.into(), ordinal.into()],
    )
    .unwrap()
}
pub(crate) fn event_id_index_bytes(activation: &str, node: &str, ordinal: &Index) -> [u8; 32] {
    let mut hasher = CanonicalHasher::from_base(event_base());
    hasher.str_part(activation);
    hasher.comma();
    hasher.str_part(node);
    hasher.comma();
    hasher.index_part(ordinal);
    hasher.finish_hex_bytes()
}
pub(crate) fn event_id_index(activation: &str, node: &str, ordinal: &Index) -> String {
    let bytes = event_id_index_bytes(activation, node, ordinal);
    unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
}
pub fn terminal_event_id(activation: &str, node: &str) -> String {
    let mut hasher = CanonicalHasher::new("event/terminal", PROTOCOL_VERSION);
    hasher.str_part(activation);
    hasher.comma();
    hasher.str_part(node);
    hasher.finish()
}
pub fn child_lease_id(
    request: &RequestKey,
    parent_lease_id: &str,
    activation_id: &str,
    event_id: &str,
    route_id: &str,
    ordinal: u64,
) -> String {
    let mut h = CanonicalHasher::from_base(lease_base());
    h.request_part(request);
    h.comma();
    h.str_part(parent_lease_id);
    h.comma();
    h.str_part(activation_id);
    h.comma();
    h.str_part(event_id);
    h.comma();
    h.str_part(route_id);
    h.comma();
    h.u64_part(ordinal);
    h.finish()
}
pub fn lease_seal_id(request: &RequestKey, lease_id: &str) -> String {
    let mut h = CanonicalHasher::from_base(lease_seal_base());
    h.request_part(request);
    h.comma();
    h.str_part(lease_id);
    h.finish()
}
pub(crate) fn lease_seal_id_bytes(request: &RequestKey, lease_id: &str) -> [u8; 32] {
    let mut h = CanonicalHasher::from_base(lease_seal_base());
    h.request_part(request);
    h.comma();
    h.str_part(lease_id);
    h.finish_hex_bytes()
}
pub fn work_destination_id(request: &RequestKey, work_instance: &str, work_id: &str) -> String {
    let mut h = CanonicalHasher::from_base(work_destination_base());
    h.request_part(request);
    h.comma();
    h.str_part(work_instance);
    h.comma();
    h.str_part(work_id);
    h.finish()
}
pub fn delivery_id(
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: impl Into<Canonical>,
) -> String {
    route_identity("delivery", event, route, target, group, slot, ordinal)
}
pub(crate) fn delivery_id_index_bytes(
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: &Index,
) -> [u8; 32] {
    route_identity_index_bytes(delivery_base(), event, route, target, group, slot, ordinal)
}
pub(crate) fn delivery_id_index(
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: &Index,
) -> String {
    let bytes = delivery_id_index_bytes(event, route, target, group, slot, ordinal);
    unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
}
pub fn terminal_delivery_id(
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: impl Into<Canonical>,
) -> String {
    route_identity(
        "delivery/terminal",
        event,
        route,
        target,
        group,
        slot,
        ordinal,
    )
}
pub(crate) fn terminal_delivery_id_index_bytes(
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: &Index,
) -> [u8; 32] {
    route_identity_index_bytes(
        terminal_delivery_base(),
        event,
        route,
        target,
        group,
        slot,
        ordinal,
    )
}
pub(crate) fn terminal_delivery_id_index(
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: &Index,
) -> String {
    let bytes = terminal_delivery_id_index_bytes(event, route, target, group, slot, ordinal);
    unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
}
fn route_identity_index_bytes(
    base: &Blake2bVar,
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: &Index,
) -> [u8; 32] {
    let mut hasher = CanonicalHasher::from_base(base);
    hasher.str_part(event);
    hasher.comma();
    hasher.str_part(route);
    hasher.comma();
    hasher.str_part(target);
    hasher.comma();
    hasher.str_part(group);
    hasher.comma();
    hasher.str_part(slot);
    hasher.comma();
    hasher.index_part(ordinal);
    hasher.finish_hex_bytes()
}
pub(crate) fn result_id_streaming(
    request: &RequestKey,
    sequence: &Index,
    kind_name: &str,
) -> String {
    let bytes = result_id_streaming_bytes(request, sequence, kind_name);
    // SAFETY: `hex_digest_bytes` produces exclusively ASCII hex digits.
    unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
}
#[inline]
pub(crate) fn result_id_streaming_bytes(
    request: &RequestKey,
    sequence: &Index,
    kind_name: &str,
) -> [u8; 32] {
    let mut hasher = CanonicalHasher::from_base(result_base());
    hasher.request_part(request);
    hasher.comma();
    hasher.index_part(sequence);
    hasher.comma();
    hasher.str_part(kind_name);
    hasher.finish_hex_bytes()
}
pub(crate) fn sink_result_identity(
    request: &RequestKey,
    kind_str: &str,
    activation_id: &str,
    node_key: &str,
    group_id: &str,
) -> String {
    let mut hasher = CanonicalHasher::from_base(result_event_base());
    hasher.request_part(request);
    hasher.comma();
    hasher.str_part(kind_str);
    hasher.comma();
    hasher.str_part("sink");
    hasher.comma();
    hasher.str_part(activation_id);
    hasher.comma();
    hasher.str_part(node_key);
    hasher.comma();
    hasher.str_part(group_id);
    hasher.finish()
}
#[inline]
pub(crate) fn sink_result_sequence(
    request: &RequestKey,
    kind_str: &str,
    activation_id: &str,
    node_key: &str,
    group_id: &str,
) -> u64 {
    let mut hasher = CanonicalHasher::from_base(result_event_base());
    hasher.request_part(request);
    hasher.comma();
    hasher.str_part(kind_str);
    hasher.comma();
    hasher.str_part("sink");
    hasher.comma();
    hasher.str_part(activation_id);
    hasher.comma();
    hasher.str_part(node_key);
    hasher.comma();
    hasher.str_part(group_id);
    hasher.write_bytes(b"]]]]");
    if hasher.len > 0 {
        hasher.hasher.update(&hasher.buf[..hasher.len]);
    }
    let mut digest = [0u8; 16];
    hasher
        .hasher
        .finalize_variable(&mut digest)
        .expect("valid digest buffer");
    // First 16 hex digits of lowercase hex digest equal big-endian u64 of digest[..8].
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}
fn route_identity(
    domain: &str,
    event: &str,
    route: &str,
    target: &str,
    group: &str,
    slot: &str,
    ordinal: impl Into<Canonical>,
) -> String {
    deterministic_id(
        domain,
        vec![
            event.into(),
            route.into(),
            target.into(),
            group.into(),
            slot.into(),
            ordinal.into(),
        ],
    )
    .unwrap()
}
pub fn occurrence_id(scope: &str, path: &[PathToken]) -> String {
    let mut h = CanonicalHasher::from_base(occurrence_base());
    h.str_part(scope);
    h.comma();
    h.path_tuple_part(path);
    h.finish()
}
pub fn root_lease_id(request: &RequestKey, scope: &str, occurrence: &str, slot: &str) -> String {
    let mut h = CanonicalHasher::from_base(lease_base());
    h.request_part(request);
    h.comma();
    h.str_part(scope);
    h.comma();
    h.str_part(occurrence);
    h.comma();
    h.str_part(slot);
    h.comma();
    h.str_part("root");
    h.finish()
}

#[cfg(test)]
mod encoding_tests {
    use super::*;

    #[test]
    fn direct_encoding_matches_value_oracle_for_all_types_and_nesting() {
        let mut values = vec![Canonical::None, Canonical::Bool(false), Canonical::Bool(true),
            Canonical::Int("-123456789012345678901234567890".into()),
            Canonical::Enum("scope.Type".into(), "name".into()),
            Canonical::Bytes((0..=255).collect()),
            Canonical::Str((0..=0x7f).map(char::from).collect()),
            Canonical::Str("会话/α\"\\\n\u{2028}😀".into())];
        for number in [0.0, -0.0, f64::from_bits(1), f64::MIN_POSITIVE,
            f64::MAX, f64::MIN, 0.125, -1.234567] {
            values.push(Canonical::Float(number));
        }
        for depth in 0..4 {
            for value in &values {
                assert_eq!(value.serialize().unwrap(), value.value().unwrap().to_string().into_bytes());
            }
            let mut next = Vec::new();
            for (index, value) in values.iter().enumerate() {
                next.push(Canonical::Tuple(vec![value.clone(), (index as i64).into()]));
                next.push(Canonical::List(vec![Canonical::None, value.clone()]));
                next.push(Canonical::Set(vec![value.clone(), Canonical::None, value.clone()]));
                next.push(Canonical::Mapping(vec![("β".into(), value.clone()),
                    ("a".into(), Canonical::Bool(true)), ("β".into(), Canonical::None)]));
                next.push(Canonical::Dataclass(format!("Type{depth}"), vec![
                    ("z".into(), value.clone()), ("a".into(), Canonical::None)]));
            }
            values = next;
        }
    }

    #[test]
    fn invalid_values_remain_rejected_inside_containers() {
        let mut invalid = vec![Canonical::Float(f64::NAN), Canonical::Float(f64::INFINITY),
            Canonical::Float(f64::NEG_INFINITY)];
        for text in ["", "-", "00", "01", "-0", "+1", "1.0", "１"] {
            invalid.push(Canonical::Int(text.into()));
        }
        for value in invalid {
            for nested in [value.clone(), Canonical::List(vec![value.clone()]),
                Canonical::Mapping(vec![("key".into(), value.clone())]),
                Canonical::Set(vec![value])] {
                assert_eq!(nested.serialize().unwrap_err().to_string(),
                    nested.value().unwrap_err().to_string());
            }
        }
    }
}

#[inline]
fn hex_digest_bytes(digest: &[u8; 16]) -> [u8; 32] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 32];
    for (i, &byte) in digest.iter().enumerate() {
        out[i * 2] = HEX[(byte >> 4) as usize];
        out[i * 2 + 1] = HEX[(byte & 15) as usize];
    }
    out
}
fn hex_digest(digest: &[u8; 16]) -> String {
    let bytes = hex_digest_bytes(digest);
    unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
}

#[cfg(test)]
mod hex_tests {
    use super::*;
    fn reference(digest: &[u8;16]) -> String {
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }
    #[test]
    fn digest_hex_matches_formatting_for_every_byte_and_position() {
        for byte in 0..=255u8 {
            for position in 0..16 {
                let mut digest = [0u8;16];
                digest[position] = byte;
                assert_eq!(hex_digest(&digest), reference(&digest));
            }
        }
    }
    #[test]
    #[ignore = "manual release timing; no machine-specific threshold"]
    fn digest_hex_cost() {
        use std::{hint::black_box,time::Instant};
        let digests:Vec<[u8;16]>=(0..256u16).map(|i|std::array::from_fn(|j|i.wrapping_mul(31).wrapping_add(j as u16*17) as u8)).collect();
        for round in 0..4 {
            for mode in if round%2==0 {[0,1]}else{[1,0]} {
                let start=Instant::now();let count=100000;
                for i in 0..count {
                    let d=black_box(&digests[i%digests.len()]);
                    black_box(if mode==0 {reference(d)}else{hex_digest(d)});
                }
                println!("round={round} mode={mode} ns_per_id={:.1}",start.elapsed().as_nanos() as f64/count as f64);
            }
        }
    }
}

#[cfg(test)]
mod shared_identity_tests {
    use super::*;
    use std::collections::HashSet;
    #[test]
    fn shared_identity_keeps_boundaries_and_wire_values() {
        let request = RequestKey::new("雪a", "bc").unwrap();
        let clone = request.clone();
        let different = RequestKey::new("雪ab", "c").unwrap();
        assert_eq!(request, clone);
        assert_ne!(request, different);
        assert_eq!(HashSet::from([request.clone(), clone.clone(), different]).len(),2);
        assert_eq!(serde_json::to_value(&clone).unwrap(),json!({"session_id":"雪a","gc_id":"bc"}));
        let path=PathToken::new("雪", "ab", Index::from(7u64), "cd").unwrap();
        let other=PathToken::new("雪a", "b", Index::from(7u64), "cd").unwrap();
        assert_ne!(path,other);
        assert_eq!(HashSet::from([path.clone(),path.clone(),other]).len(),2);
        let wire=serde_json::to_value(&path).unwrap();
        assert_eq!(wire,json!({"node_key":"雪","activation_id":"ab","yield_ordinal":7,"event_id":"cd"}));
        assert_eq!(serde_json::from_value::<PathToken>(wire).unwrap(),path);
        drop(request);
        assert_eq!(clone.session_id(),"雪a");
    }
    #[test]
    #[ignore = "manual release timing; no machine-specific threshold"]
    fn shared_identity_cost() {
        use std::{hint::black_box,time::Instant};
        // Original String representation, including construction and field boundary.
        #[derive(Clone)] struct Owned { storage:String, boundary:usize }
        fn owned(a:&str,b:&str)->Owned {
            let mut storage=a.to_owned(); let gc=b.to_owned();
            nonempty(&storage,"session_id").unwrap();nonempty(&gc,"gc_id").unwrap();
            let boundary=storage.len();storage.push_str(&gc);
            Owned{storage,boundary}
        }
        for width in [16,128,1024] {
            let a="x".repeat(width);let b="雪".repeat(width/4);
            for clones in [0,1,8,32] {
                for round in 0..4 {
                    for mode in if round%2==0 {[0,1]}else{[1,0]} {
                        let start=Instant::now();let count=10000;
                        for _ in 0..count {
                            if mode==0 {
                                let original=owned(black_box(&a),black_box(&b));
                                for _ in 0..clones {let value=black_box(original.clone());black_box((&value.storage,value.boundary));}
                                black_box(original);
                            } else {
                                let original=RequestKey::new(black_box(a.as_str()),black_box(b.as_str())).unwrap();
                                for _ in 0..clones {let value=black_box(original.clone());black_box((&value.storage,value.gc_offset));}
                                black_box(original);
                            }
                        }
                        println!("width={width} clones={clones} round={round} mode={mode} ns_per_lifetime={:.1}",start.elapsed().as_nanos() as f64/count as f64);
                    }
                }
            }
        }
    }
}
    #[test]
    fn streaming_id_helpers_match_canonical_oracle() {
        let req = RequestKey::new("sess/α\"\\", "gc\n1").unwrap();
        assert_eq!(
            direct_activation_id(&req, "node.a", "grp", "trig\"1"),
            deterministic_id("activation/direct", vec![req.canonical(), "node.a".into(), "grp".into(), "trig\"1".into()]).unwrap()
        );
        assert_eq!(
            abc_activation_id(&req, "node.b"),
            deterministic_id("activation/abc", vec![req.canonical(), "node.b".into(), "ABC".into()]).unwrap()
        );
        for ordinal in [Index::ZERO, Index::from(1u64), Index::from(u64::MAX), "18446744073709551616".parse::<Index>().unwrap()] {
            assert_eq!(event_id_index("act\"1", "node\\x", &ordinal), event_id("act\"1", "node\\x", &ordinal));
            assert_eq!(
                delivery_id_index("ev", "rt", "tgt", "grp", "slot", &ordinal),
                delivery_id("ev", "rt", "tgt", "grp", "slot", &ordinal)
            );
        let prefix = EventIdPrefix::new("act\"1", "node\\x");
        assert_eq!(
            prefix.finish_index(&ordinal),
            event_id("act\"1", "node\\x", &ordinal)
        );
        let suffix = DeliverySuffix::new_zero("rt\"1", "tgt", "grp\\2", "slot");
        assert_eq!(
            suffix.finish_delivery("ev"),
            delivery_id("ev", "rt\"1", "tgt", "grp\\2", "slot", 0u64)
        );
        assert_eq!(
            RequestKey::from_strs("sess", "gc").unwrap(),
            RequestKey::new("sess", "gc").unwrap()
        );
        assert_eq!(
            PathToken::from_strs("node", "act", &ordinal, "ev").unwrap(),
            PathToken::new("node", "act", &ordinal, "ev").unwrap()
        );
            assert_eq!(
                terminal_delivery_id_index("ev", "rt", "tgt", "grp", "slot", &ordinal),
                terminal_delivery_id("ev", "rt", "tgt", "grp", "slot", &ordinal)
            );
            assert_eq!(
                result_id_streaming(&req, &ordinal, "WAIT"),
                deterministic_id("result", vec![req.canonical(), (&ordinal).into(), "WAIT".into()]).unwrap()
            );
        }
        assert_eq!(
            terminal_event_id("act", "node"),
            deterministic_id("event/terminal", vec!["act".into(), "node".into()]).unwrap()
        );
        assert_eq!(
            sink_result_identity(&req, "wait", "act1", "entry.graph_call.run", "default"),
            deterministic_id("result-event", vec![req.canonical(), "wait".into(), "sink".into(), "act1".into(), "entry.graph_call.run".into(), "default".into()]).unwrap()
        );
        assert_eq!(
            child_lease_id(&req, "parent\"1", "act1", "ev1", "rt1", 0),
            deterministic_id("lease", vec![req.canonical(), "parent\"1".into(), "act1".into(), "ev1".into(), "rt1".into(), 0u64.into()]).unwrap()
        );
        assert_eq!(
            lease_seal_id(&req, "lease\\1"),
            deterministic_id("lease-seal", vec![req.canonical(), "lease\\1".into()]).unwrap()
        );
        assert_eq!(
            work_destination_id(&req, "inst\"1", "work\\1"),
            deterministic_id(
                "work-destination",
                vec![req.canonical(), "inst\"1".into(), "work\\1".into()],
            )
            .unwrap()
        );
        let p1 = PathToken::new("entry.parse", "act\"1", 0u64, "ev\\1").unwrap();
        let p2 = PathToken::new("vision.encode", "act2", 31u64, "ev2").unwrap();
        assert_eq!(
            occurrence_id("worker.generate:in", &[p1.clone(), p2.clone()]),
            deterministic_id(
                "occurrence",
                vec![
                    "worker.generate:in".into(),
                    Canonical::Tuple(vec![p1.canonical(), p2.canonical()]),
                ],
            )
            .unwrap()
        );
        assert_eq!(
            root_lease_id(&req, "worker.generate:in", "occ\"1", "slot0"),
            deterministic_id(
                "lease",
                vec![
                    req.canonical(),
                    "worker.generate:in".into(),
                    "occ\"1".into(),
                    "slot0".into(),
                    "root".into(),
                ],
            )
            .unwrap()
        );
    }
