//! Incarnation identities for the existing native graph-control owner.
//! A wire identity is not cancellation authority or a proof of physical drain;
//! consumers must match it against the original live Controls entry.
use crate::{Error,Result};
use serde::{Deserialize,Serialize};

#[derive(Clone,Debug,PartialEq,Eq,Hash,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OwnerGeneration {
    boot:String,
    control:u64,
}
impl OwnerGeneration {
    pub(crate) fn new(boot:&str,control:u64)->Result<Self> {
        if boot.is_empty() || control==0 {
            return Err(Error::Protocol("cancel owner requires nonempty boot and nonzero control id".into()));
        }
        Ok(Self {boot:boot.into(),control})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_has_explicit_boot_and_control_identity() {
        assert!(OwnerGeneration::new("",1).is_err());
        assert!(OwnerGeneration::new("boot",0).is_err());
        let original=OwnerGeneration::new("boot",7).unwrap();
        let wire=serde_json::to_vec(&original).unwrap();
        assert_eq!(serde_json::from_slice::<OwnerGeneration>(&wire).unwrap(),original);
        assert_ne!(original,OwnerGeneration::new("next-boot",7).unwrap());
        assert_ne!(original,OwnerGeneration::new("boot",8).unwrap());
        assert!(serde_json::from_str::<OwnerGeneration>(r#"{"boot":"boot","control":7,"drained":true}"#).is_err());
    }
}
