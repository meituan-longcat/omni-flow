use crate::types::{DataFlowError,Result};
use serde::{Deserialize,Serialize};
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TieringConfig {
    pub interval_ms:u64,
    pub routes:Vec<TierRoute>,
    /// Optional demand-offload timeout (ms) overriding `ServiceConfig::offload_timeout_ms`.
    /// `Some(0)` disables timeout fallback; `None` inherits `ServiceConfig::offload_timeout_ms`.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub offload_timeout_ms:Option<u64>,
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierRoute {#[serde(default="watermark_enabled")]pub watermark_enabled:bool,pub resource:String,pub source:String,pub target:String,pub high_percent:u8,pub low_percent:u8,pub batch_pages:usize}
impl TieringConfig {
    pub fn validate(&self)->Result<()> {
        if !(100..=60000).contains(&self.interval_ms)
            || self.routes.len()>4096
            || self.offload_timeout_ms.is_some_and(|ms| ms > crate::global_param::limits::MAX_OFFLOAD_EVICTION_TIMEOUT_MS)
        {
            return Err(DataFlowError::Invalid("tier maintenance cadence/routes".into()));
        }
        let mut sources=std::collections::HashSet::new();
        for route in &self.routes {
            if [&route.resource,&route.source,&route.target].iter().any(|s|s.is_empty()||s.len()>512)
                || route.source==route.target || route.low_percent>=route.high_percent || route.high_percent>100
                || route.batch_pages==0 || route.batch_pages>128 || !sources.insert((&route.resource,&route.source)) {return Err(DataFlowError::Invalid("tier route/watermark".into()));}
            let mut source=&route.target;let mut seen=std::collections::HashSet::from([&route.source]);
            while let Some(next)=self.routes.iter().find(|r|r.resource==route.resource && &r.source==source) {
                if !seen.insert(source) {return Err(DataFlowError::Invalid("tier route cycle".into()));}source=&next.target;
            }
        }Ok(())
    }
}

/// Shared cold-tier declaration for all paged parameters. Capacity may be
/// declared either as a ratio relative to the primary pool page count, or as
/// an explicit physical byte/GiB budget (`capacity_bytes` / `capacity_gb`).
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheTier {
    pub storage:super::config::PoolStorage,
    #[serde(default,skip_serializing_if="Option::is_none")]pub ratio:Option<f64>,
    #[serde(default,skip_serializing_if="Option::is_none")]pub capacity_bytes:Option<u64>,
    #[serde(default,skip_serializing_if="Option::is_none")]pub capacity_gb:Option<f64>,
    #[serde(default="tier_high")]pub high_percent:u8,
    #[serde(default="tier_low")]pub low_percent:u8,
}
fn tier_high()->u8 {90} fn tier_low()->u8 {80}
const GIB_BYTES_F64:f64 = 1073741824.0;
impl CacheTier {
    pub fn resolved_capacity_bytes(&self)->Result<Option<u64>> {
        match (self.capacity_bytes,self.capacity_gb) {
            (Some(_),Some(_))=>Err(DataFlowError::Invalid("parameter tier cannot set both capacity_bytes and capacity_gb".into())),
            (Some(bytes),None)=>{
                if bytes==0 {return Err(DataFlowError::Invalid("parameter tier capacity_bytes must be positive".into()));}
                Ok(Some(bytes))
            }
            (None,Some(gb))=>{
                if !gb.is_finite() || gb<=0.0 {
                    return Err(DataFlowError::Invalid("parameter tier capacity_gb must be finite and positive".into()));
                }
                let bytes=(gb*GIB_BYTES_F64).round();
                if !(1.0..=(u64::MAX as f64)).contains(&bytes) {
                    return Err(DataFlowError::Invalid("parameter tier capacity_gb out of range".into()));
                }
                Ok(Some(bytes as u64))
            }
            (None,None)=>Ok(None),
        }
    }
    pub fn validate(&self)->Result<()> {
        let explicit_bytes=self.resolved_capacity_bytes()?;
        let has_ratio=self.ratio.is_some();
        let has_capacity=explicit_bytes.is_some();
        if has_ratio==has_capacity {
            return Err(DataFlowError::Invalid("parameter CPU/SSD tier requires exactly one of ratio or capacity_gb/capacity_bytes".into()));
        }
        if let Some(ratio)=self.ratio {
            if !ratio.is_finite() || ratio<=0.0 || ratio>64.0 {
                return Err(DataFlowError::Invalid("parameter CPU/SSD tier geometry or watermark".into()));
            }
        }
        if matches!(self.storage,super::config::PoolStorage::Device {..})
            || self.high_percent>100 || self.low_percent>=self.high_percent {
            return Err(DataFlowError::Invalid("parameter CPU/SSD tier geometry or watermark".into()));
        }
        Ok(())
    }
    pub fn slots(&self,primary:usize)->Result<usize> {
        self.validate()?;
        let ratio=self.ratio.ok_or_else(||DataFlowError::Invalid("byte-sized parameter tier requires page bytes to compute slots".into()))?;
        let count=(primary as f64*ratio).ceil();
        if !(1.0..=1_048_576.0).contains(&count) {return Err(DataFlowError::Invalid("parameter tier slot bound".into()));}
        Ok(count as usize)
    }
    pub fn slots_for_capacity(&self,primary:usize,total_page_bytes:u64)->Result<usize> {
        self.validate()?;
        if let Some(bytes)=self.resolved_capacity_bytes()? {
            if total_page_bytes==0 {
                return Err(DataFlowError::Invalid("parameter tier requires positive page bytes".into()));
            }
            let count=bytes/total_page_bytes;
            if count==0 {
                return Err(DataFlowError::Invalid(format!(
                    "parameter tier capacity_bytes ({bytes}) is smaller than one logical page ({total_page_bytes} bytes)"
                )));
            }
            if count>1_048_576 {
                return Err(DataFlowError::Invalid(format!(
                    "parameter tier slot bound exceeded ({count} > 1048576 for capacity_bytes={bytes}, page_bytes={total_page_bytes})"
                )));
            }
            return Ok(count as usize);
        }
        self.slots(primary)
    }
}

fn watermark_enabled()->bool {true}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::config::PoolStorage;

    #[test]
    fn cache_tier_supports_ratio_and_explicit_capacity_exclusively() {
        let by_ratio=CacheTier {
            storage:PoolStorage::Host,
            ratio:Some(2.0),
            capacity_bytes:None,
            capacity_gb:None,
            high_percent:90,
            low_percent:80,
        };
        assert_eq!(by_ratio.slots_for_capacity(100,4096).unwrap(),200);

        let by_gb=CacheTier {
            storage:PoolStorage::Host,
            ratio:None,
            capacity_bytes:None,
            capacity_gb:Some(1.0),
            high_percent:90,
            low_percent:80,
        };
        assert_eq!(by_gb.slots_for_capacity(100,4*1024*1024).unwrap(),256);

        let by_bytes=CacheTier {
            storage:PoolStorage::Host,
            ratio:None,
            capacity_bytes:Some(10*1024*1024),
            capacity_gb:None,
            high_percent:90,
            low_percent:80,
        };
        assert_eq!(by_bytes.slots_for_capacity(100,4*1024*1024).unwrap(),2);

        let too_small=CacheTier {
            storage:PoolStorage::Host,
            ratio:None,
            capacity_bytes:Some(1024),
            capacity_gb:None,
            high_percent:90,
            low_percent:80,
        };
        assert!(too_small.slots_for_capacity(100,4096).is_err());

        let conflict=CacheTier {
            storage:PoolStorage::Host,
            ratio:Some(2.0),
            capacity_bytes:Some(1024*1024),
            capacity_gb:None,
            high_percent:90,
            low_percent:80,
        };
        assert!(conflict.validate().is_err());

        let missing=CacheTier {
            storage:PoolStorage::Host,
            ratio:None,
            capacity_bytes:None,
            capacity_gb:None,
            high_percent:90,
            low_percent:80,
        };
        assert!(missing.validate().is_err());
    }
}
