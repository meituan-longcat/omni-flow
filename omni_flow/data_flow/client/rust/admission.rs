//! Immutable dependency bindings only. Pressure and resource ownership stay
//! in the daemon's original jobs; no pressure snapshot is cached in the SDK.
use super::RpcClient;
use crate::types::{DataFlowError,Result};
use std::{collections::BTreeSet,sync::Arc};

// The boolean selects KV (true) or history (false); these are dependency
// bindings only, not a second resource lifecycle.
pub struct AdmissionBinding {client:Arc<RpcClient>,pools:BTreeSet<(bool,String)>}
impl Drop for AdmissionBinding {
    fn drop(&mut self) {
        let mut pools=self.client.admission_pools.lock();
        for pool in &self.pools {
            let count=pools.get_mut(pool).expect("owned admission binding");
            *count-=1;if *count==0 {pools.remove(pool);}
        }
    }
}
pub(crate) struct ScopedAdmissionBinding<'a> {
    client: &'a RpcClient,
    pools: BTreeSet<(bool, String)>,
}
impl Drop for ScopedAdmissionBinding<'_> {
    fn drop(&mut self) {
        let mut pools = self.client.admission_pools.lock();
        for pool in &self.pools {
            let count = pools.get_mut(pool).expect("owned scoped admission binding");
            *count -= 1;
            if *count == 0 {
                pools.remove(pool);
            }
        }
    }
}
impl RpcClient {
    /// Startup dependency declaration; it owns no pool or capacity snapshot.
    pub fn configure_load_models(&self,models:Vec<(String,String)>,devices:Option<Vec<u32>>)->Result<()> {
        self.owner()?;
        if models.len()>64 || models.iter().any(|(parameter,revision)|parameter.is_empty() || revision.is_empty()) {
            return Err(DataFlowError::Invalid("invalid load model selectors".into()));
        }
        *self.load_models.lock()=(models,devices.map(|values|values.into_iter().collect()));
        Ok(())
    }
    /// Explicit bounded diagnostic scan; never called during normal admission.
    /// Uses ordinary data capacity so it cannot occupy the control reserve.
    pub async fn inspect_pools(&self,pools:&[String],max_records:usize)->Result<serde_json::Value> {
        self.call_async(serde_json::json!({"method":"inspect_pools","pools":pools,"max_records":max_records})).await
    }
    /// Query exact pool capacities through native asynchronous IO. Callers
    /// group these physical identities by their declared DP/rank bindings.
    pub async fn pool_load(&self, pools:&[String])->Result<crate::memory::PoolLoadSnapshot> {
        if pools.len()>4096 {return Err(DataFlowError::Invalid("load reporting pool bound".into()));}
        let reply=self.call_async(serde_json::json!({"method":"pool_load","pools":pools})).await?;
        serde_json::from_value(reply).map_err(|error|DataFlowError::Invalid(format!("pool load response: {error}")))
    }

    /// Unique physical pools retain all logical resource classes. Consumers
    /// retain original physical units, never sum history and KV capacities.
    pub async fn admission_load(&self)->Result<serde_json::Value> {
        self.owner()?;
        let mut classes=std::collections::BTreeMap::<String,std::collections::BTreeSet<&str>>::new();
        for (kv,pool) in self.admission_pools.lock().keys() {
            classes.entry(pool.clone()).or_default().insert(if *kv {"kv"} else {"history"});
        }
        let (models,devices)=self.load_models.lock().clone();
        if classes.is_empty() && models.is_empty() {return Ok(serde_json::json!({"pools":{}}));}
        // Project selectors in the authoritative registry on every sample.
        // Capacity remains live; no complete model layout crosses this RPC.
        let reply=self.call_async(serde_json::json!({"method":"pool_load",
            "pools":classes.keys().collect::<Vec<_>>(),"models":models,"devices":devices})).await?;
        for pool in reply["model_pools"].as_array().ok_or_else(||DataFlowError::Invalid("load model pools response".into()))? {
            let pool=pool.as_str().ok_or_else(||DataFlowError::Invalid("load model pool".into()))?;
            classes.entry(pool.into()).or_default().insert("kv");
        }
        if classes.is_empty() {return Ok(serde_json::json!({"pools":{}}));}
        let snapshot:crate::memory::PoolLoadSnapshot=serde_json::from_value(reply)?;
        let mut pools=serde_json::Map::new();
        for (name,row) in snapshot.pools {
            pools.insert(name.clone(),serde_json::json!({"kinds":classes[&name],"location":row.location,"load":row.load,"load_scope":row.load_scope}));
        }
        Ok(serde_json::json!({"endpoint":snapshot.endpoint,"epoch":snapshot.epoch,"pools":pools}))
    }

    pub fn bind_admission_pools(self:&Arc<Self>,pools:impl IntoIterator<Item=(bool,String)>)->Arc<AdmissionBinding> {
        let pools:BTreeSet<_>=pools.into_iter().collect();
        let mut bindings=self.admission_pools.lock();
        for pool in &pools {*bindings.entry(pool.clone()).or_default()+=1;}
        Arc::new(AdmissionBinding {client:self.clone(),pools})
    }
    pub(crate) fn bind_scoped_admission_pools<'a>(
        &'a self,
        pools: impl IntoIterator<Item = (bool, String)>,
    ) -> ScopedAdmissionBinding<'a> {
        let pools: BTreeSet<_> = pools.into_iter().collect();
        let mut bindings = self.admission_pools.lock();
        for pool in &pools {
            *bindings.entry(pool.clone()).or_default() += 1;
        }
        ScopedAdmissionBinding { client: self, pools }
    }
    pub async fn check_admission_pressure(&self,check_history:bool,check_kv:bool,recovery_ns:u64)->Result<()> {
        self.check_admission_resources(check_history,check_kv,None,recovery_ns).await
    }
    /// Unified backpressure probe covering both tmp buffer capacity and
    /// global_param pool pressure in a single RPC round-trip.
    pub async fn check_admission_resources(&self,check_history:bool,check_kv:bool,tmp_bytes:Option<usize>,recovery_ns:u64)->Result<()> {
        self.owner()?;
        let pools:Vec<_>=self.admission_pools.lock().keys().filter(|(kv,_)|if *kv {check_kv}else{check_history}).map(|(_,pool)|pool.clone()).collect();
        if pools.is_empty() && tmp_bytes.is_none() {return Ok(());}
        let mut body=serde_json::json!({"method":"admission_pressure","pools":pools,"recovery_ns":recovery_ns});
        if let Some(bytes)=tmp_bytes {
            body["tmp_bytes"]=serde_json::json!(bytes);
        }
        let reply=self.call_async(body).await?;
        if reply.get("tmp_blocked").and_then(serde_json::Value::as_bool)==Some(true) {
            return Err(DataFlowError::Busy("tmp_capacity_pressure".into()));
        }
        let blocked=reply.get("blocked").and_then(serde_json::Value::as_array)
            .ok_or_else(||DataFlowError::Invalid("admission pressure response".into()))?;
        if blocked.is_empty() {Ok(())} else {Err(DataFlowError::Busy("global_param_capacity_pressure".into()))}
    }
}

/// Group the daemon's immutable registration metadata. GPU ordinal is never
/// a DP identity. Legacy unscoped pools are unambiguous only for DP=1.
pub fn group_load_by_dp(dp_size:i64,snapshot:serde_json::Value)->Result<serde_json::Value> {
    if dp_size<1 || dp_size>4096 {return Err(DataFlowError::Invalid("invalid load DP size".into()));}
    let pools=snapshot["pools"].as_object().ok_or_else(||DataFlowError::Invalid("missing load pools".into()))?;
    let mut dp=serde_json::Map::new();
    for index in 0..dp_size {dp.insert(index.to_string(),serde_json::json!({"pools":{}}));}
    for (name,row) in pools {
        let scope:Option<crate::memory::PoolLoadScope>=serde_json::from_value(row["load_scope"].clone())?;
        let owners=match scope {
            Some(crate::memory::PoolLoadScope::DataParallel {index}) if i64::from(index)<dp_size=>vec![index.to_string()],
            Some(crate::memory::PoolLoadScope::DataParallel {..})=>return Err(DataFlowError::Invalid(format!("pool {name:?} DP outside reporting topology"))),
            Some(crate::memory::PoolLoadScope::Shared)=>(0..dp_size).map(|dp|dp.to_string()).collect(),
            None if dp_size==1=>vec!["0".into()],
            None=>return Err(DataFlowError::Invalid(format!("pool {name:?} has no registered DP/shared scope"))),
        };
        for owner in owners {dp.get_mut(&owner).unwrap()["pools"][name]=row.clone();}
    }
    Ok(serde_json::json!({"endpoint":snapshot["endpoint"],"epoch":snapshot["epoch"],"dp":dp}))
}

/// Merge per-DP load snapshots gathered from multiple MM daemons belonging to
/// the same multi-node DP replica (e.g. 2-node TP=16 / PP=2 / split-DCP=8) so
/// Control Flow's `kv_available` observes the true cross-node bottleneck pool
/// rather than being blind to non-Node-0 GPU/checkpoint pressure.
pub fn merge_dp_load_snapshots(dp_size: i64, snapshots: &[serde_json::Value]) -> Result<serde_json::Value> {
    if dp_size < 1 || dp_size > 4096 {
        return Err(DataFlowError::Invalid("invalid load DP size".into()));
    }
    if snapshots.is_empty() {
        return Err(DataFlowError::Invalid("empty multi-node DP load snapshots".into()));
    }
    if snapshots.len() == 1 {
        return Ok(snapshots[0].clone());
    }
    let mut dp = serde_json::Map::new();
    for index in 0..dp_size {
        dp.insert(index.to_string(), serde_json::json!({"pools": {}}));
    }
    let mut endpoints: Vec<String> = Vec::with_capacity(snapshots.len());
    for (snap_idx, snap) in snapshots.iter().enumerate() {
        let ep = snap
            .get("endpoint")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("node{snap_idx}"));
        if !endpoints.contains(&ep) {
            endpoints.push(ep.clone());
        }
        let Some(dp_obj) = snap.get("dp").and_then(serde_json::Value::as_object) else {
            return Err(DataFlowError::Invalid("missing dp map in load snapshot".into()));
        };
        for index in 0..dp_size {
            let key = index.to_string();
            if let Some(pools) = dp_obj
                .get(&key)
                .and_then(|v| v.get("pools"))
                .and_then(serde_json::Value::as_object)
            {
                let target = dp
                    .get_mut(&key)
                    .and_then(|v| v.get_mut("pools"))
                    .and_then(serde_json::Value::as_object_mut)
                    .unwrap();
                for (pool_name, row) in pools {
                    let qualified = format!("{ep}::{pool_name}");
                    target.insert(qualified, row.clone());
                }
            }
        }
    }
    Ok(serde_json::json!({
        "endpoint": snapshots[0]["endpoint"],
        "endpoints": endpoints,
        "epoch": snapshots[0]["epoch"],
        "dp": dp,
    }))
}
impl RpcClient {
    pub async fn admission_load_by_dp(&self,dp_size:i64)->Result<serde_json::Value> {
        group_load_by_dp(dp_size,self.admission_load().await?)
    }
}
#[cfg(test)]
mod load_scope_tests {
    use super::*;
    use serde_json::json;
    #[test] fn same_gpu_different_dp_and_shared_pool_keep_registered_identity() {
        let row=|scope,free|json!({"load_scope":scope,"location":{"storage":{"device":3}},"load":{"available":free,"capacity":10}});
        let snapshot=json!({"endpoint":"mm","epoch":7,"pools":{
            "a":row(json!({"kind":"data_parallel","index":0}),3),
            "b":row(json!({"kind":"data_parallel","index":1}),9),
            "shared":row(json!({"kind":"shared"}),5)}});
        let report=group_load_by_dp(2,snapshot.clone()).unwrap();
        assert_eq!(report["dp"]["0"]["pools"]["a"]["load"]["available"],3);
        assert_eq!(report["dp"]["1"]["pools"]["b"]["load"]["available"],9);
        assert!(report["dp"]["0"]["pools"].get("b").is_none());
        assert_eq!(report["dp"]["0"]["pools"]["shared"],report["dp"]["1"]["pools"]["shared"]);
        assert!(group_load_by_dp(1,snapshot).is_err());
    }
    #[test] fn undeclared_multi_dp_capacity_is_an_error_not_device_inference() {
        let snapshot=json!({"pools":{"p":{"location":{"storage":{"device":0}},"load":{"capacity":10,"available":8}}}});
        assert!(group_load_by_dp(2,snapshot.clone()).is_err());
        assert!(group_load_by_dp(1,snapshot).is_ok());
    }
    #[test] fn merge_dp_load_snapshots_retains_all_member_node_pools_for_bottleneck_aggregation() {
        let node0 = group_load_by_dp(1, json!({
            "endpoint": "10.0.0.1:19001", "epoch": 1,
            "pools": {"gpu0": {"kinds": ["kv"], "location": {"storage": {"device": 0}}, "load": {"capacity": 100, "effective_available": 90}}}
        })).unwrap();
        let node1 = group_load_by_dp(1, json!({
            "endpoint": "10.0.0.2:19001", "epoch": 1,
            "pools": {"gpu0": {"kinds": ["kv"], "location": {"storage": {"device": 0}}, "load": {"capacity": 100, "effective_available": 10}}}
        })).unwrap();
        let merged = merge_dp_load_snapshots(1, &[node0, node1]).unwrap();
        assert_eq!(merged["endpoints"], json!(["10.0.0.1:19001", "10.0.0.2:19001"]));
        let pools = merged["dp"]["0"]["pools"].as_object().unwrap();
        assert_eq!(pools.len(), 2);
        assert_eq!(pools["10.0.0.1:19001::gpu0"]["load"]["effective_available"], 90);
        assert_eq!(pools["10.0.0.2:19001::gpu0"]["load"]["effective_available"], 10);
    }
}
