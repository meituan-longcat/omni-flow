use serde::{Deserialize, Serialize};

/// Shared local client scope for resource facades. Issued once per MM epoch,
/// not an authentication credential or a GPU/process completion fence.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct OwnerToken { pub epoch: u64, pub id: u64 }

/// One immutable machine identity shared by MM admission and service routing.
#[derive(Clone,Debug,Deserialize,Serialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct ManagementMember {pub endpoint:String,pub epoch:u64,pub master_endpoint:String}
