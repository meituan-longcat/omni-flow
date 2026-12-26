use serde::{Deserialize, Serialize};
pub use crate::lifecycle::OwnerToken as OwnerId;

/// Maximum bounded LRU entries allowed in `TmpParams` across all storage tiers
/// (GPU, Host CPU, and optional SSD/File pools).
pub const MAX_TMP_CACHE_ENTRIES: usize = 262_144;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TmpLimits {
    pub capacity_bytes: usize, pub max_owners: usize,
    pub max_outputs_per_owner: usize, pub max_output_bytes: usize,
    /// Zero disables content caching; it does not disable reference sharing.
    pub max_cache_entries: usize,
}
impl TmpLimits {
    pub fn validate(&self) -> crate::types::Result<()> {
        if self.capacity_bytes == 0 || self.max_owners == 0 || self.max_owners > 1_048_576
            || self.max_outputs_per_owner == 0 || self.max_outputs_per_owner > 65536
            || self.max_output_bytes == 0 || self.max_output_bytes > self.capacity_bytes
            || self.max_cache_entries > MAX_TMP_CACHE_ENTRIES {
            return Err(crate::types::DataFlowError::Invalid("invalid temporary limits".into()));
        }
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TmpOutput { pub name: String, pub bytes: Vec<u8> }
pub struct NamedTensor {pub name:String,pub tensor:std::sync::Arc<super::TensorLease>}

/// Identity of one named reference, not of its shared physical allocation.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TmpBinding { pub owner: OwnerId, pub name: String, pub generation: u64 }

/// A read reference and the exact binding observed under the owner lock.
pub struct TmpLease { pub binding: TmpBinding, pub(super) lease: std::sync::Arc<super::BufferLease> }
impl std::ops::Deref for TmpLease {
    type Target = std::sync::Arc<super::BufferLease>;
    fn deref(&self) -> &Self::Target { &self.lease }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareTarget { pub owner: OwnerId, pub names: Vec<String> }
#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CachePublication {
    pub name: String, pub key: String,
    #[serde(default)] pub aux: Option<serde_json::Value>,
}
#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CacheQuery {
    pub name: String,
    pub key: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preferred_pools: Vec<String>,
}
#[derive(Clone,Debug,Serialize)]
pub struct CacheHit {
    pub name: String, pub hit: bool, pub bytes: Option<usize>, pub aux: Option<serde_json::Value>,
    pub binding: Option<TmpBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub pool: Option<String>,
}
