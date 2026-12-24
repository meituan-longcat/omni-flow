//! Media is an immutable U8 tensor, not a second allocator or request owner.
//! URI content identity is independent of its canonical physical binding.
use crate::{lifecycle::OwnerToken,memory::Location,tmp_param::{TensorSpec,TmpBinding},types::{DataFlowError,Result}};
use serde::{Deserialize,Serialize};

pub const URI_PREFIX:&str="omniflow-media://v2/";
/// Diagnostic projection, never an in-process Allocation capability. Any
/// materialization must resolve and compare the original MM binding first.
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlobAllocation {pub location:Location,pub slot:u32,pub generation:u64,pub bytes:usize}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlobSource {
    pub owner:OwnerToken,pub request:u64,pub name:String,pub binding:TmpBinding,
    pub allocation:BlobAllocation,pub spec:TensorSpec,pub endpoint:String,
    pub remote_address:Option<std::net::SocketAddr>,
}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlobRef {
    pub source:BlobSource,pub kind:String,pub mime_type:String,
    pub byte_length:usize,pub media_id:String,
}
impl BlobRef {
    pub fn validate(&self)->Result<()> {
        if !matches!(self.kind.as_str(),"image"|"video"|"audio")
            || self.mime_type.len()>256 || !self.mime_type.starts_with(&format!("{}/",self.kind))
            || self.mime_type.chars().any(|c|c.is_control())
            || self.media_id.is_empty() || self.media_id.len()>1024 || self.media_id.chars().any(char::is_control)
            || self.source.request==0 || self.source.name.is_empty() || self.source.name.len()>480
            || self.source.endpoint.is_empty() || self.source.endpoint.len()>1024
            || self.source.binding.owner!=self.source.owner
            || self.source.spec!=TensorSpec::contiguous(crate::weight_share::Dtype::U8,vec![self.byte_length])
            || self.source.allocation.bytes!=self.byte_length.max(1) {
            return Err(DataFlowError::Invalid("media reference identity, layout or content metadata".into()));
        }
        self.source.spec.validate(self.source.allocation.bytes)?;Ok(())
    }
    pub fn to_uri(&self)->Result<String> {
        self.validate()?;Ok(format!("{URI_PREFIX}{}",base64::encode_config(serde_json::to_vec(self)?,base64::URL_SAFE_NO_PAD)))
    }
    pub fn from_uri(uri:&str)->Result<Self> {
        let encoded=uri.strip_prefix(URI_PREFIX).filter(|s|s.len()<=16384)
            .ok_or_else(||DataFlowError::Invalid("media URI prefix or length".into()))?;
        let bytes=base64::decode_config(encoded,base64::URL_SAFE_NO_PAD)
            .map_err(|_|DataFlowError::Invalid("media URI encoding".into()))?;
        let result:Self=serde_json::from_slice(&bytes)?;result.validate()?;Ok(result)
    }
}

/// Decode an inline media payload before native staging. Unknown URI/media
/// forms are passthrough; recognized media uses the existing strict Python
/// base64 contract: tolerate trailing bits, but reject unnecessary padding.
pub fn decode_data_uri(source: &str) -> Result<Option<(String, Vec<u8>)>> {
    omni_native_runtime::media_scope::decode_data_uri(source)
        .map_err(|error|DataFlowError::Invalid(error.message))
}

#[cfg(test)]
mod data_uri_tests {
    use super::decode_data_uri;
    #[test]
    fn strict_base64_compatibility_and_passthrough() {
        for (encoded, bytes) in [("", &b""[..]), ("Zg==", &b"f"[..]), ("Zh==", &b"f"[..]),
            ("Zm8=", &b"fo"[..]), ("Zm9v", &b"foo"[..])] {
            let (mime, actual) = decode_data_uri(&format!("data:AUDIO/WAV;BASE64,{encoded}")).unwrap().unwrap();
            assert_eq!(mime, "audio/wav"); assert_eq!(actual, bytes);
        }
        for encoded in ["====", "Zm9v=", "Zm9v====", "Zg", "Zg=", "Zg===", "Zm8", "Zm8==", "Zm9v=Zg==",
            "Zm9v==AAAA", "=Zm9v", "Zm=v", "Zg==\n", "Zg-_", "中文"] {
            assert!(decode_data_uri(&format!("data:audio/wav;base64,{encoded}")).is_err(), "{encoded}");
        }
        for source in ["text", "data:audio/wav;base64", "data:audio/wav,plain", "data:text/plain;base64,invalid"] {
            assert!(decode_data_uri(source).unwrap().is_none());
        }
    }
}
