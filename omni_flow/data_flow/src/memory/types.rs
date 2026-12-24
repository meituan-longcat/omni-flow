use crate::types::{DataFlowError, Result};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Accelerator hardware family backing a `StorageMedium::Device` pool.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    #[default]
    Cuda,
    #[serde(alias = "ascend", alias = "ascend_npu")]
    Npu,
}

impl DeviceKind {
    pub const DLPACK_DEVICE_CUDA: i32 = 2;
    pub const DLPACK_DEVICE_EXT_DEV: i32 = 12;

    pub fn is_default(&self) -> bool {
        matches!(self, Self::Cuda)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Npu => "npu",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "cuda" | "gpu" => Some(Self::Cuda),
            "npu" | "ascend" | "ascend_npu" => Some(Self::Npu),
            _ => None,
        }
    }

    pub fn visible_devices_env(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA_VISIBLE_DEVICES",
            Self::Npu => "ASCEND_RT_VISIBLE_DEVICES",
        }
    }

    pub fn transfer_engine_location(self, ordinal: u32) -> String {
        format!("{}:{ordinal}", self.as_str())
    }

    /// Standard DLPack device type code when directly supported by legacy DLPack.
    /// Ascend NPU (`torch_npu` PrivateUse1) uses `kDLExtDev` (`12`), which
    /// `torch.utils.dlpack.from_dlpack` resolves to `npu:<ordinal>` when `torch_npu`
    /// is loaded.
    pub fn dlpack_device_type(self) -> Option<i32> {
        match self {
            Self::Cuda => Some(Self::DLPACK_DEVICE_CUDA),
            Self::Npu => Some(Self::DLPACK_DEVICE_EXT_DEV),
        }
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Typed accelerator address combining hardware family and local ordinal.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceTarget {
    #[serde(default, skip_serializing_if = "DeviceKind::is_default")]
    pub kind: DeviceKind,
    pub ordinal: u32,
}

impl DeviceTarget {
    pub fn parse_spec(value: &str) -> Option<Self> {
        let (prefix, rest) = value.split_once(':')?;
        let kind = DeviceKind::parse(prefix)?;
        let ordinal = rest.parse::<u32>().ok()?;
        Some(Self { kind, ordinal })
    }
}

impl fmt::Display for DeviceTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.kind.as_str(), self.ordinal)
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(tag = "medium", rename_all = "snake_case")]
pub enum StorageMedium {
    Host { numa: Option<u32>, pinned: bool },
    Device { device: u32 },
    File { volume: String },
}

impl StorageMedium {
    pub fn device_ordinal(&self) -> Option<u32> {
        match *self {
            Self::Device { device } => Some(device),
            Self::Host { .. } | Self::File { .. } => None,
        }
    }

    pub fn is_device(&self) -> bool {
        matches!(self, Self::Device { .. })
    }
}

/// Remote is a relationship to the caller, not a storage medium. Epoch changes
/// invalidate descriptors from a previous endpoint process lifetime.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Location {
    pub endpoint: String,
    pub epoch: u64,
    pub pool: String,
    pub storage: StorageMedium,
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(tag="backing",rename_all="snake_case",deny_unknown_fields)]
pub enum PhysicalPoolConfig {
    Host,
    Device {
        #[serde(default, skip_serializing_if = "DeviceKind::is_default")]
        kind: DeviceKind,
    },
    /// Bounded weights: physical storage is allocated per live tensor.
    DeviceOnDemand {
        #[serde(default, skip_serializing_if = "DeviceKind::is_default")]
        kind: DeviceKind,
    },
    File {directory:std::path::PathBuf,durability:super::FileDurability},
}
/// Immutable startup identity of a member backing. These names describe its
/// frozen placement; possession never grants access to any physical slot.
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CopyBackingBinding {
    pub deployment_id:String,pub group_id:String,pub layout_id:String,
    pub master_endpoint:String,pub master_epoch:u64,
}
impl CopyBackingBinding {
    pub(crate) fn validate(&self)->Result<()> {
        if self.master_epoch==0 || [&self.deployment_id,&self.group_id,&self.layout_id,&self.master_endpoint]
            .iter().any(|value|value.is_empty() || value.len()>2048 || value.contains('\0')) {
            return Err(DataFlowError::Invalid("copy backing requires complete startup binding".into()));
        }
        Ok(())
    }
}
#[derive(Clone,Debug,Serialize)]
pub struct PoolUsage {pub capacity:usize,pub available:usize,pub page_bytes:usize}

/// Opaque native allocation identity; no unvalidated peer address crosses the
/// metadata boundary. Each destination has its own allocation and generation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Allocation {
    pub location: Location,
    pub slot: u32,
    pub generation: u64,
    pub bytes: usize,
    /// Private in-process authority. Serialized projections cannot recreate it.
    #[serde(skip)]
    capability: crate::core::memory::SlotKey,
    #[serde(skip)]
    content: std::sync::Arc<crate::core::memory::SlotContent>,
}

impl Allocation {
    /// Number of physical allocation units retained by this unforgeable run.
    pub fn reserved_slots(&self)->usize {self.capability.span()}
    pub(crate) fn from_slots(location:&Location,arena:&crate::core::memory::SlotArena,keys:Vec<crate::core::memory::SlotKey>)->Result<Vec<Self>> {
        let records=arena.content_records(&keys)?;
        Ok(keys.into_iter().zip(records).map(|(capability,content)|Self {
            location:location.clone(),slot:capability.slot(),generation:capability.generation(),
            bytes:capability.bytes(),capability,content,
        }).collect())
    }
    pub(crate) fn from_slot_contents(location:&Location,items:Vec<(crate::core::memory::SlotKey,std::sync::Arc<crate::core::memory::SlotContent>)>)->Vec<Self> {
        items.into_iter().map(|(capability,content)|Self {
            location:location.clone(),slot:capability.slot(),generation:capability.generation(),
            bytes:capability.bytes(),capability,content,
        }).collect()
    }
    pub(crate) fn content(&self)->&std::sync::Arc<crate::core::memory::SlotContent> {&self.content}
    pub(crate) fn writable(&self)->bool {self.content.writable()}
    pub(crate) fn handoff(&self) {self.content.handoff();}
    pub(crate) fn slot_key(&self) -> Result<crate::core::memory::SlotKey> {
        if self.slot != self.capability.slot() || self.generation != self.capability.generation()
            || self.bytes != self.capability.bytes() {
            return Err(DataFlowError::Stale("allocation projection does not match capability".into()));
        }
        Ok(self.capability)
    }
}

/// Complete and FailedSafe guarantee no pending access from this operation.
/// Unknown is not cancellation: backing and source/target leases must remain.
#[derive(Clone, Debug)]
pub enum Completion { Complete, FailedSafe(String), Unavailable(super::CapacityTicket), Unknown(String) }

#[cfg(test)]
mod device_kind_tests {
    use super::*;

    #[test]
    fn device_kind_and_target_parse_and_preserve_cuda_wire_format() {
        assert_eq!(DeviceKind::default(), DeviceKind::Cuda);
        assert_eq!(DeviceKind::parse("cuda"), Some(DeviceKind::Cuda));
        assert_eq!(DeviceKind::parse("GPU"), Some(DeviceKind::Cuda));
        assert_eq!(DeviceKind::parse("npu"), Some(DeviceKind::Npu));
        assert_eq!(DeviceKind::parse("Ascend_NPU"), Some(DeviceKind::Npu));
        assert_eq!(DeviceKind::parse("cpu"), None);
        assert_eq!(DeviceKind::Cuda.transfer_engine_location(1), "cuda:1");
        assert_eq!(DeviceKind::Npu.transfer_engine_location(3), "npu:3");
        assert_eq!(DeviceKind::Cuda.dlpack_device_type(), Some(DeviceKind::DLPACK_DEVICE_CUDA));
        assert_eq!(DeviceKind::Npu.dlpack_device_type(), Some(DeviceKind::DLPACK_DEVICE_EXT_DEV));
        assert_eq!(DeviceKind::Cuda.visible_devices_env(), "CUDA_VISIBLE_DEVICES");
        assert_eq!(DeviceKind::Npu.visible_devices_env(), "ASCEND_RT_VISIBLE_DEVICES");

        let parsed_cuda = DeviceTarget::parse_spec("cuda:2").unwrap();
        assert_eq!(parsed_cuda, DeviceTarget { kind: DeviceKind::Cuda, ordinal: 2 });
        assert_eq!(parsed_cuda.to_string(), "cuda:2");
        let parsed_npu = DeviceTarget::parse_spec("npu:5").unwrap();
        assert_eq!(parsed_npu, DeviceTarget { kind: DeviceKind::Npu, ordinal: 5 });
        assert_eq!(parsed_npu.to_string(), "npu:5");
        assert!(DeviceTarget::parse_spec("cpu").is_none());

        let cuda_cfg = PhysicalPoolConfig::Device { kind: DeviceKind::Cuda };
        assert_eq!(serde_json::to_string(&cuda_cfg).unwrap(), r#"{"backing":"device"}"#);
        assert_eq!(serde_json::from_str::<PhysicalPoolConfig>(r#"{"backing":"device"}"#).unwrap(), cuda_cfg);

        let npu_cfg = PhysicalPoolConfig::Device { kind: DeviceKind::Npu };
        assert_eq!(serde_json::to_string(&npu_cfg).unwrap(), r#"{"backing":"device","kind":"npu"}"#);
        assert_eq!(serde_json::from_str::<PhysicalPoolConfig>(r#"{"backing":"device","kind":"npu"}"#).unwrap(), npu_cfg);
    }
}
