//! Shared data descriptions, not allocation authority. Cloning metadata retains
//! immutable description bytes only; MM leases and physical fences remain separate.
use serde::{Deserialize,Serialize,Serializer};
use serde::ser::SerializeMap;
use serde_json::Value;
use std::sync::Arc;

#[derive(Clone,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllocationInfo {
    pub shape:Vec<usize>,pub dtype:String,pub device:String,
    #[serde(default)] pub source:Option<Value>,#[serde(default)] pub value:Value,
    #[serde(default="yes")] pub is_tensor:bool,
    #[serde(default)] pub replica_group:Option<String>,#[serde(default)] pub replica_index:Option<i64>,
    #[serde(default)] pub cache_hit:bool,#[serde(default)] pub cache_key:Option<String>,#[serde(default)] pub aux:Value,
}
fn yes()->bool {true}

/// Existing materialized-input wire contract. Projection borrows the native
/// description and is only invoked when encoding the service reply.
pub struct MaterializedWire<'a>(pub &'a AllocationInfo);
impl Serialize for MaterializedWire<'_> {
    fn serialize<S:Serializer>(&self,serializer:S)->Result<S::Ok,S::Error> {
        let a=self.0;let mut map=serializer.serialize_map(Some(6))?;
        map.serialize_entry("shape",&a.shape)?;map.serialize_entry("dtype",&a.dtype)?;
        map.serialize_entry("device",&a.device)?;map.serialize_entry("source",&a.source)?;
        map.serialize_entry("value",&a.value)?;map.serialize_entry("is_tensor",&a.is_tensor)?;
        map.end()
    }
}

#[derive(Clone,Debug,PartialEq,Deserialize)]
#[serde(from="WireMeta")]
pub struct MetaInfo {
    pub allocation:Arc<AllocationInfo>,
    pub schema:Option<String>,
}
// Strict flat codec at the existing service boundary. No flatten +
// deny_unknown_fields combination, and no intermediate JSON value tree.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireMeta {
    shape:Vec<usize>,dtype:String,device:String,
    #[serde(default)] source:Option<Value>,#[serde(default)] value:Value,
    #[serde(default="yes")] is_tensor:bool,
    #[serde(default)] replica_group:Option<String>,#[serde(default)] replica_index:Option<i64>,
    #[serde(default)] schema:Option<String>,
    #[serde(default)] cache_hit:bool,#[serde(default)] cache_key:Option<String>,#[serde(default)] aux:Value,
}
impl From<WireMeta> for MetaInfo {
    fn from(v:WireMeta)->Self {
        Self {schema:v.schema,allocation:Arc::new(AllocationInfo {
            shape:v.shape,dtype:v.dtype,device:v.device,source:v.source,value:v.value,
            is_tensor:v.is_tensor,replica_group:v.replica_group,replica_index:v.replica_index,
            cache_hit:v.cache_hit,cache_key:v.cache_key,aux:v.aux,
        })}
    }
}
impl Serialize for MetaInfo {
    fn serialize<S:Serializer>(&self,serializer:S)->Result<S::Ok,S::Error> {
        let a=&self.allocation;let mut map=serializer.serialize_map(Some(12))?;
        map.serialize_entry("shape",&a.shape)?;map.serialize_entry("dtype",&a.dtype)?;
        map.serialize_entry("device",&a.device)?;map.serialize_entry("source",&a.source)?;
        map.serialize_entry("value",&a.value)?;map.serialize_entry("is_tensor",&a.is_tensor)?;
        map.serialize_entry("replica_group",&a.replica_group)?;map.serialize_entry("replica_index",&a.replica_index)?;
        map.serialize_entry("schema",&self.schema)?;map.serialize_entry("cache_hit",&a.cache_hit)?;
        map.serialize_entry("cache_key",&a.cache_key)?;map.serialize_entry("aux",&a.aux)?;
        map.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defaults_and_materialized_projection_match_existing_wire() {
        let minimal=serde_json::json!({"shape":[],"dtype":"json","device":"cpu"});
        let meta:MetaInfo=serde_json::from_value(minimal).unwrap();
        assert!(meta.allocation.is_tensor);
        assert!(!meta.allocation.cache_hit);
        assert!(meta.schema.is_none());
        assert_eq!(serde_json::to_value(MaterializedWire(&meta.allocation)).unwrap(),
            serde_json::json!({"shape":[],"dtype":"json","device":"cpu",
                "value":null,"source":null,"is_tensor":true}));
    }
    #[test]
    fn strict_codec_preserves_business_and_cache_fields() {
        let value=serde_json::json!({"shape":[2],"dtype":"torch.int64","device":"cuda:1",
            "source":{"owner":"a","name":"x"},"value":null,"is_tensor":true,
            "replica_group":"g","replica_index":2,"schema":"data_flow_v2.tensor.v1",
            "cache_hit":true,"cache_key":"k","aux":{"history":[1,2]}});
        let meta:MetaInfo=serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&meta).unwrap(),value);
        let mut bad=value.clone();bad["unknown"]=Value::Null;
        assert!(serde_json::from_value::<MetaInfo>(bad).is_err());
        assert!(serde_json::from_str::<MetaInfo>(r#"{"shape":[],"dtype":"json","device":"cpu","dtype":"json"}"#).is_err());
        let other=meta.clone();assert!(Arc::ptr_eq(&meta.allocation,&other.allocation));
        let mut changed=other;Arc::make_mut(&mut changed.allocation).shape.push(3);
        assert_eq!(meta.allocation.shape,vec![2]);
    }
}
