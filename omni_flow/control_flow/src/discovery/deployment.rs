//! Immutable launcher roster; readiness is derived from existing role heartbeats.
use super::{DiscoveryError,Result};
use serde::{Deserialize,Serialize};

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {pub id:String,pub ip:String}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Declaration {pub generation:String,pub members:Vec<Member>}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registration {pub declaration:Declaration,pub member:String}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberRef {pub generation:String,pub member:String}
impl Registration {
    /// The launcher selects this member's reachable interface. An unrelated
    /// default route is not evidence of the address chosen for this deployment.
    pub fn member_ip(&self)->Result<&str> {
        let ip=self.declaration.members.iter().find(|member|member.id==self.member)
            .map(|member|member.ip.as_str())
            .ok_or_else(||DiscoveryError::Invalid("deployment member absent from roster".into()))?;
        self.validate(ip)?;
        Ok(ip)
    }
    pub fn validate(&self,ip:&str)->Result<()> {
        let d=&self.declaration;
        if d.generation.len()!=32 || !d.generation.bytes().all(|b|b.is_ascii_hexdigit())
            || d.members.is_empty() || d.members.len()>4096
            || d.members.windows(2).any(|p|p[0].id>=p[1].id)
            || d.members.iter().any(|m|m.id.is_empty() || m.id.len()>512 || m.ip.parse::<std::net::IpAddr>().is_err())
            || !d.members.iter().any(|m|m.id==self.member && m.ip==ip) {
            return Err(DiscoveryError::Invalid("invalid deployment member roster or local IP".into()));
        }
        Ok(())
    }
    pub fn reference(&self)->MemberRef {MemberRef {generation:self.declaration.generation.clone(),member:self.member.clone()}}
}
pub fn from_env()->Result<Option<Registration>> {
    match std::env::var("OMNI_FLOW_DEPLOYMENT_MEMBERSHIP") {
        Ok(raw)=>serde_json::from_str(&raw).map(Some)
            .map_err(|error|DiscoveryError::Invalid(format!("deployment registration: {error}"))),
        Err(std::env::VarError::NotPresent)=>Ok(None),
        Err(error)=>Err(DiscoveryError::Invalid(format!("deployment registration: {error}"))),
    }
}
pub fn key(generation:&str)->String {key_in(&super::version::KeySpace::default(), generation)}
pub fn key_in(key_space: &super::version::KeySpace, generation: &str) -> String {
    key_space.deployment(generation)
}
// This root stores references to the original discovery records, not another
// liveness timer. Missing, initializing, stale or mixed-incarnation peers fail
// the whole roster. No sticky Offline: the same ready members may re-register.
pub const READY:&str=r#"
local raw=redis.call('HGET',KEYS[1],'declaration')
if not raw then return 0 end
local declaration=cjson.decode(raw)
-- Sample at execution, after all preceding heartbeat writes. A timestamp
-- captured by the caller before Redis admission can precede a fresh heartbeat.
local clock=redis.call('TIME')
local now=tonumber(clock[1])+tonumber(clock[2])/1000000
local proof={}
local remaining=tonumber(ARGV[1])
for _,member in ipairs(declaration.members) do
  local raw=redis.call('HGET',KEYS[1],'member:'..member.id)
  if not raw then return 0 end
  local ref=cjson.decode(raw)
  local row=redis.call('HMGET',ref.key,'boot_id','status','heartbeat_ts','ip','deployment')
  if row[1]~=ref.boot or row[2]~='healthy' or not row[3] or row[4]~=member.ip or not row[5] then return 0 end
  local registered=cjson.decode(row[5])
  if registered.generation~=declaration.generation or registered.member~=member.id then return 0 end
  local stamp=tonumber(row[3])
  -- Heartbeat writers and Redis need not have identical wall clocks. Bound
  -- skew by the same freshness window as native dispatch, without granting
  -- extra cached lifetime to an ahead-of-clock heartbeat.
  if not stamp or stamp~=stamp then return 0 end
  local distance=math.abs(now-stamp)
  if distance>tonumber(ARGV[1]) then return 0 end
  remaining=math.min(remaining,tonumber(ARGV[1])-distance)
  proof[#proof+1]={ref.key,ref.boot}
end
if ARGV[2]=='snapshot' then return cjson.encode({members=proof,remaining=remaining}) end
return 1
"#;

/// A bounded observation, not a second deployment/liveness authority.
#[derive(Clone,Debug)]
pub(super) struct Observation {
    started:std::time::Instant,
    verified_at:std::time::Instant,
    proof:Option<Proof>,
}
#[derive(Clone,Debug,serde::Deserialize)]
struct Proof {members:Vec<(String,String)>,remaining:f64}
impl Observation {
    pub fn decode(value:redis::Value,started:std::time::Instant)->Result<Self> {
        let proof=if value==redis::Value::Int(0) {None} else {
            let raw:String=redis::from_owned_redis_value(value)?;
            let proof:Proof=serde_json::from_str(&raw).map_err(|e|DiscoveryError::Invalid(format!("invalid readiness proof: {e}")))?;
            if !proof.remaining.is_finite() || proof.remaining<0.0 {return Err(DiscoveryError::Invalid("invalid readiness lease".into()));}
            Some(proof)
        };Ok(Self {started,verified_at:started,proof})
    }
    pub fn touch_verified(&mut self,at:std::time::Instant) {
        self.verified_at=at;
    }
    pub fn lease_remaining(&self)->Option<f64> {
        self.proof.as_ref().map(|p|(p.remaining-self.started.elapsed().as_secs_f64()).max(0.0))
    }
    pub fn fresh(&self,interval:f64)->bool {
        let verified_ok=self.verified_at.elapsed().as_secs_f64()<interval;
        let lease_ok=self.proof.as_ref().map_or(true,|p|self.started.elapsed().as_secs_f64()<p.remaining);
        verified_ok && lease_ok
    }
    pub fn ready(&self)->bool {self.proof.is_some()}
    pub fn allows_in(&self, key_space: &super::version::KeySpace, meta: &super::utils::RoleMeta) -> bool {
        let key = key_space.role_key(&meta.name, &meta.ip, meta.port);
        self.proof.as_ref().is_some_and(|p|self.started.elapsed().as_secs_f64()<p.remaining && p.members.iter().any(|(k,boot)|k==&key && boot==&meta.boot_id))
    }
}
