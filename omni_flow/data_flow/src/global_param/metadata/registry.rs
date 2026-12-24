//! MM/subscriber discovery, including MMs that never published a physical page.
//! Subscriber retirement never removes descriptor readers or proves DMA ended.
use super::*;
use crate::global_param::limits::{
    DEFAULT_INVENTORY_LIMIT as MAX_REQUEST_SUBSCRIPTIONS,
    SUBSCRIPTION_RECLAIM_BATCH,
};
use crate::lifecycle::RequestScope;
use std::{collections::BTreeMap,sync::Weak};
#[derive(Default)]
pub(super) struct SubscriptionTracker {entries:BTreeMap<(String,String),(SessionSubscriber,Weak<RequestScope>,usize)>,cursor:Option<(String,String)>}
struct SubscriptionAdmission<'a> {tracker:&'a Mutex<SubscriptionTracker>,key:(String,String)}
impl Drop for SubscriptionAdmission<'_> {
    fn drop(&mut self) {
        if let Some((_,_,pending))=self.tracker.lock().entries.get_mut(&self.key) {*pending-=1;}
    }
}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct SessionSubscriber {pub endpoint:String,#[serde(with="uint_string")] pub epoch:u64,
    #[serde(with="uint_string")] pub owner:u64,#[serde(with="uint_string")] pub request:u64,pub role:String,pub ipc:String}
mod uint_string {
    use serde::{Deserialize,Serializer,Deserializer,de::Error};
    pub fn serialize<S:Serializer>(value:&u64,serializer:S)->std::result::Result<S::Ok,S::Error> {serializer.serialize_str(&value.to_string())}
    pub fn deserialize<'de,D:Deserializer<'de>>(deserializer:D)->std::result::Result<u64,D::Error> {
        let value=String::deserialize(deserializer)?;let parsed=value.parse::<u64>().map_err(D::Error::custom)?;
        if parsed.to_string()!=value {return Err(D::Error::custom("noncanonical identity"));}Ok(parsed)
    }
}
#[derive(Default,Debug)]
pub struct RegistrySweep {pub cursor:u64,pub retired:usize,pub subscriptions:usize,pub failures:usize}
/// High-bit tag encoding phase 2 (`:host-service:*` SCAN cursor) inside the
/// single opaque `u64` cursor returned by `sweep_registry_step`.
const HOST_SERVICE_SWEEP_TAG: u64 = 1u64 << 63;
impl RedisMetadata {
    /// Connect the existing cleanup lane to the request resource inventory,
    /// while keeping its Redis connection pool independent from request IO.
    pub fn share_subscription_cleanup(&mut self,source:&RedisMetadata) {
        self.subscriptions=source.subscriptions.clone();
        self.retired_host_services=source.retired_host_services.clone();
        self.share_hosts(source);
    }
    pub(super) async fn track_and_prune_retired_host_service(
        &self,
        mm_key: &str,
        subscribers_key: &str,
        host_service_key: &str,
    ) {
        let mut to_prune = Vec::new();
        {
            let mut ring = self.retired_host_services.lock();
            if !ring.iter().any(|(_, _, existing)| existing == host_service_key) {
                ring.push_back((
                    mm_key.to_owned(),
                    subscribers_key.to_owned(),
                    host_service_key.to_owned(),
                ));
            }
            while ring.len() > crate::global_param::limits::SESSION_PUBLICATION_CACHE_SESSIONS {
                if let Some(old) = ring.pop_front() {
                    to_prune.push(old);
                }
            }
        }
        for (mm, subs, hs) in to_prune {
            let _ = self
                .registry_command("prune_retired_service", &[mm, subs, hs], json!({"grace": 0}))
                .await;
        }
    }
    pub async fn subscribe_request_session(&self,name:&str,subscriber:&SessionSubscriber,scope:&Arc<RequestScope>)->Result<()> {
        let metadata=self.clone();let name=name.to_owned();let subscriber=subscriber.clone();let scope=scope.clone();
        // Subscription cleanup admission belongs to the mutation, not to the
        // observer. A cancelled waiter cannot retire a still-running claim.
        io::submit(async move {metadata.with_request_subscription(&name,&subscriber,&scope,
            ||metadata.subscribe_session(&name,&subscriber)).await})?.await
            .ok_or_else(||DataFlowError::Metadata("subscription IO owner stopped".into()))?
    }
    // Claim-primary already creates the subscription and its cleanup index.
    // Keep the same admission guard until that entire mutation has completed:
    // cancellation must not remove its cleanup identity while IO is in flight.
    pub(super) async fn with_request_subscription<F:std::future::Future<Output=Result<()>>>(&self,name:&str,subscriber:&SessionSubscriber,scope:&Arc<RequestScope>,
        apply:impl FnOnce()->F)->Result<()> {
        scope.check()?;
        if (subscriber.epoch,subscriber.owner,subscriber.request)!=(scope.owner().epoch,scope.owner().id,scope.request()) {
            return Err(DataFlowError::Stale("subscriber request scope".into()));
        }
        self.subscription_keys(name,subscriber)?;
        let key=(name.to_owned(),serde_json::to_string(subscriber)?);
        let mut admitted = false;
        for _ in 0..(MAX_REQUEST_SUBSCRIPTIONS / SUBSCRIPTION_RECLAIM_BATCH) {
            {
                let mut tracker = self.subscriptions.lock();
                if tracker.entries.contains_key(&key) || tracker.entries.len() < MAX_REQUEST_SUBSCRIPTIONS {
                    scope.check()?;
                    let entry = tracker.entries.entry(key.clone()).or_insert_with(|| (subscriber.clone(), Arc::downgrade(scope), 0));
                    entry.2 = entry.2.checked_add(1).ok_or_else(|| DataFlowError::Exhausted("subscription admissions".into()))?;
                    admitted = true;
                    break;
                }
            }
            scope.check()?;
            let (found, _) = self.reclaim_released_subscriptions(SUBSCRIPTION_RECLAIM_BATCH, None).await?;
            if found == 0 {
                let tracker = self.subscriptions.lock();
                if !tracker.entries.contains_key(&key) && tracker.entries.len() >= MAX_REQUEST_SUBSCRIPTIONS {
                    return Err(DataFlowError::Exhausted("request subscription inventory".into()));
                }
            }
        }
        if !admitted {
            return Err(DataFlowError::Exhausted("request subscription inventory".into()));
        }
        // An uncertain subscribe still has an exact cleanup identity. It is
        // not discarded merely because the RPC acknowledgement was lost.
        let _admission=SubscriptionAdmission {tracker:&self.subscriptions,key};
        apply().await?;scope.check()
    }
    async fn reclaim_released_subscriptions(
        &self,
        max_remove: usize,
        stop: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(usize, usize)> {
        use std::ops::Bound::{Excluded, Included, Unbounded};
        let candidates = {
            let mut tracker = self.subscriptions.lock();
            if tracker.entries.is_empty() || max_remove == 0 {
                tracker.cursor = None;
                return Ok((0, 0));
            }
            let mut collected = Vec::new();
            let mut last_seen = None;
            let mut inspect = |entry_key: &(String, String), value: &(SessionSubscriber, Weak<RequestScope>, usize)| -> bool {
                last_seen = Some(entry_key.clone());
                if value.2 == 0 && value.1.upgrade().is_none_or(|scope| scope.released()) {
                    collected.push((entry_key.clone(), value.0.clone(), value.1.clone()));
                }
                collected.len() < max_remove
            };
            if let Some(cursor) = tracker.cursor.clone() {
                let mut keep_going = true;
                for (entry_key, value) in tracker.entries.range((Excluded(cursor.clone()), Unbounded)) {
                    if !inspect(entry_key, value) {
                        keep_going = false;
                        break;
                    }
                }
                if keep_going {
                    for (entry_key, value) in tracker.entries.range((Unbounded, Included(cursor))) {
                        if !inspect(entry_key, value) {
                            break;
                        }
                    }
                }
            } else {
                for (entry_key, value) in tracker.entries.iter() {
                    if !inspect(entry_key, value) {
                        break;
                    }
                }
            }
            tracker.cursor = last_seen;
            collected
        };
        let found = candidates.len();
        let mut removed = 0usize;
        let mut failure = None;
        for ((name, member), subscriber, scope) in candidates {
            if stop.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
                break;
            }
            if scope.upgrade().is_some_and(|scope| !scope.released()) {
                continue;
            }
            let still_reclaimable = self
                .subscriptions
                .lock()
                .entries
                .get(&(name.clone(), member.clone()))
                .is_some_and(|(_, _, pending)| *pending == 0);
            if !still_reclaimable {
                continue;
            }
            match self.unsubscribe_session(&name, &subscriber).await {
                Ok(()) => {
                    let mut tracker = self.subscriptions.lock();
                    let can_remove = tracker
                        .entries
                        .get(&(name.clone(), member.clone()))
                        .is_some_and(|(_, _, pending)| *pending == 0);
                    if can_remove {
                        tracker.entries.remove(&(name, member));
                        removed += 1;
                    }
                }
                Err(error) => {
                    let trip_circuit = matches!(
                        error,
                        DataFlowError::Metadata(_) | DataFlowError::Stopping | DataFlowError::Cancelled
                    );
                    failure = Some(error);
                    if trip_circuit {
                        break;
                    }
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok((found, removed))
    }
    pub async fn cleanup_request_subscriptions(&self) -> Result<usize> {
        let (_, removed) = self.reclaim_released_subscriptions(MAX_REQUEST_SUBSCRIPTIONS, None).await?;
        Ok(removed)
    }
    pub async fn cleanup_request_subscriptions_until(
        &self,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Result<usize> {
        let (_, removed) = self
            .reclaim_released_subscriptions(MAX_REQUEST_SUBSCRIPTIONS, Some(stop))
            .await?;
        Ok(removed)
    }
    /// One domain: read-only preflight of every resource and MM, then one Lua
    /// update. Legacy independent domains use a bounded pipeline, not MULTI.
    pub async fn heartbeat_batch(&self,pages:&[PageIdentity],endpoint:&str,epoch:u64,ttl_ms:u64)->Result<()> {
        if pages.len()>64 || endpoint.is_empty() || endpoint.len()>256 || epoch==0 || !(1..=600000).contains(&ttl_ms) {return Err(DataFlowError::Invalid("MM heartbeat batch".into()));}
        if let Some(local)=self.local_state() {
            let resources=pages.iter().map(|page|self.resource_keys(page).map(|keys|keys[0].clone())).collect::<Result<Vec<_>>>()?;
            let mut state=local.lock();
            if resources.iter().any(|key|!state.has_resource(key)) {return Err(DataFlowError::Invalid("resource not configured".into()));}
            return state.registry.heartbeat(endpoint,&epoch.to_string());
        }
        let registry=format!("{}:mm",self.registry_prefix()?);
        let mut resources=Vec::new();let mut seen=HashSet::new();
        for page in pages {let keys=self.resource_keys(page)?;if seen.insert(keys.clone()) {resources.push(keys);}}
        let mm=json!({"endpoint":endpoint,"epoch":epoch.to_string(),"ttl":ttl_ms});
        let heartbeat=json!({"provider":endpoint,"epoch":epoch.to_string(),"ttl_ms":ttl_ms});
        let commands=if self.domain.is_some() {
            let mut keys=vec![registry];keys.extend(resources.into_iter().flatten());
            let mut command=redis::cmd("EVALSHA");command.arg(pool::domain_heartbeat_script().get_hash()).arg(keys.len()).arg(keys).arg(json!({"mm":mm,"heartbeat":heartbeat}).to_string());vec![command]
        } else {
            let mut command=redis::cmd("EVALSHA");command.arg(pool::registry_script().get_hash()).arg(1).arg(registry).arg("heartbeat").arg(mm.to_string());
            let mut commands=vec![command];for keys in resources {commands.push(Self::command("heartbeat",&keys,heartbeat.clone())?);}commands
        };
        let mut commands=commands.into_iter();
        while commands.len()!=0 {let commands=commands.by_ref().take(64).collect();for value in self.run_commands(commands).await? {
            value.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        }}Ok(())
    }
    /// Register this daemon's remote bind IP in the namespace-scoped live peer
    /// ZSET and return all active peers so existing daemons automatically admit
    /// dynamically scaled-out nodes while keeping token/namespace auth intact.
    pub async fn sync_remote_peers(&self, local_ip: std::net::IpAddr, ttl_ms: u64) -> Result<Vec<std::net::IpAddr>> {
        if self.local_state().is_some() {
            return Ok(vec![local_ip]);
        }
        let key = format!("{}:remote_peers", self.peer_registry_prefix()?);
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let ttl = ttl_ms.clamp(5_000, 600_000) as i64;
        let expiry = now_ms.saturating_add(ttl);
        let mut zadd = redis::cmd("ZADD");
        zadd.arg(&key).arg(expiry).arg(local_ip.to_string());
        let mut prune = redis::cmd("ZREMRANGEBYSCORE");
        prune.arg(&key).arg("-inf").arg(now_ms);
        let mut expire = redis::cmd("PEXPIRE");
        expire.arg(&key).arg(ttl.saturating_mul(2));
        let mut range = redis::cmd("ZRANGE");
        range.arg(&key).arg(0).arg(-1);
        let replies = self.run_commands(vec![zadd, prune, expire, range]).await?;
        let raw_list = replies
            .into_iter()
            .last()
            .ok_or_else(|| DataFlowError::Metadata("missing remote_peers reply".into()))?;
        let strings: Vec<String> = redis::from_redis_value(&raw_list)
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
        let mut ips = Vec::with_capacity(strings.len() + 1);
        for item in strings {
            if let Ok(ip) = item.parse::<std::net::IpAddr>() {
                ips.push(ip);
            }
        }
        if !ips.contains(&local_ip) {
            ips.push(local_ip);
        }
        Ok(ips)
    }
    pub(super) fn peer_registry_prefix(&self)->Result<String> {
        let domain=self.domain.as_deref().unwrap_or("__mm_registry");
        Ok(domain_prefix(&self.namespace,domain))
    }
    pub(super) fn registry_prefix(&self)->Result<String> {
        let base = self.peer_registry_prefix()?;
        match self.session_scope.as_deref() {
            Some(scope) => Ok(format!("{base}:v:{scope}")),
            None => Ok(base),
        }
    }
    pub(super) async fn registry_command(&self,op:&str,keys:&[String],input:serde_json::Value)->Result<serde_json::Value> {
        if let Some(local)=self.local_state() {return local.lock().registry.command(op,keys,&input);}
        let mut command=redis::cmd("EVALSHA");command.arg(pool::registry_script().get_hash()).arg(keys.len()).arg(keys).arg(op).arg(input.to_string());
        let value=self.run_commands(vec![command]).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        let raw:String=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;Ok(serde_json::from_str(&raw)?)
    }
    pub async fn heartbeat_mm(&self,endpoint:&str,epoch:u64,ttl_ms:u64)->Result<()> {
        if endpoint.is_empty() || endpoint.len()>256 || epoch==0 || !(1..=600000).contains(&ttl_ms) {return Err(DataFlowError::Invalid("MM heartbeat identity".into()));}
        let prefix=self.registry_prefix()?;let registry=format!("{prefix}:mm");
        let input=json!({"endpoint":endpoint,"epoch":epoch.to_string(),"ttl":ttl_ms});
        match self.registry_command("heartbeat",&[registry.clone()],input.clone()).await {
            Ok(_)=>Ok(()),
            Err(error) if error.to_string().contains("retire previous MM index")=> {
                let mut command=redis::cmd("HGET");command.arg(&registry).arg(endpoint);
                let value=self.run_commands(vec![command]).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                let raw:String=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                let old:serde_json::Value=serde_json::from_str(&raw)?;
                let old_epoch=old["epoch"].as_str().ok_or_else(||DataFlowError::Metadata("MM epoch".into()))?;
                self.registry_command("cleanup",&[registry.clone(),format!("{prefix}:mm-index:{}:{old_epoch}",hex(endpoint.as_bytes()))],
                    json!({"endpoint":endpoint,"raw":raw,"grace":1})).await?;
                self.registry_command("heartbeat",&[registry],input).await?;Ok(())
            },
            Err(error)=>Err(error),
        }
    }
    /// Resolve existing live MM identities using Redis time, never a client's
    /// clock or a stale Role registry's alleged epoch. No identity is created.
    pub async fn mm_epochs(&self,endpoints:&[String])->Result<Vec<Option<u64>>> {
        if endpoints.is_empty() || endpoints.len()>256 || endpoints.iter().any(|e|e.is_empty() || e.len()>256) {
            return Err(DataFlowError::Invalid("MM epoch query bound".into()));
        }
        let values:Vec<Option<String>>=serde_json::from_value(self.registry_command("epochs",
            &[format!("{}:mm",self.registry_prefix()?)],json!({"endpoints":endpoints})).await?)?;
        if values.len()!=endpoints.len() {return Err(DataFlowError::Metadata("MM epoch reply coverage".into()));}
        values.into_iter().map(|epoch|epoch.map(|epoch|epoch.parse::<u64>().ok().filter(|e|*e>0)
            .ok_or_else(||DataFlowError::Metadata("MM epoch value".into()))).transpose()).collect()
    }
    /// Return currently live (non-retired, non-expired) MM endpoints in this
    /// namespace using Redis server time, cached briefly to bound hot-path
    /// sub-macro peer lookup overhead.
    pub async fn live_mm_endpoints(&self)->Result<Vec<String>> {
        const CACHE_TTL: Duration = Duration::from_millis(500);
        {
            let guard = self.live_mm_cache.lock();
            if let Some((cached_at, endpoints)) = guard.as_ref() {
                if !endpoints.is_empty() && cached_at.elapsed() < CACHE_TTL {
                    return Ok(endpoints.clone());
                }
            }
        }
        let endpoints: Vec<String> = serde_json::from_value(
            self.registry_command(
                "live_endpoints",
                &[format!("{}:mm", self.registry_prefix()?)],
                json!({}),
            )
            .await?,
        )?;
        *self.live_mm_cache.lock() = Some((Instant::now(), endpoints.clone()));
        Ok(endpoints)
    }
    pub(super) fn subscription_keys(&self,name:&str,subscriber:&SessionSubscriber)->Result<Vec<String>> {
        if name.is_empty() || name.len()>256 || subscriber.endpoint.is_empty() || subscriber.endpoint.len()>256
            || subscriber.role.is_empty() || subscriber.role.len()>128 || subscriber.ipc.is_empty() || subscriber.ipc.len()>4096
            || subscriber.epoch==0 || subscriber.owner==0 || subscriber.request==0 {return Err(DataFlowError::Invalid("session subscriber identity".into()));}
        let prefix=self.registry_prefix()?;
        Ok(vec![format!("{prefix}:mm"),format!("{prefix}:subscribers:{}",hex(name.as_bytes())),
            format!("{prefix}:mm-index:{}:{}",hex(subscriber.endpoint.as_bytes()),subscriber.epoch),
            format!("{prefix}:host-service:{}",hex(name.as_bytes()))])
    }
    pub async fn subscribe_session(&self,name:&str,subscriber:&SessionSubscriber)->Result<()> {
        let keys=self.subscription_keys(name,subscriber)?;
        let member=serde_json::to_string(subscriber)?;
        self.registry_command("subscribe",&keys,json!({"endpoint":subscriber.endpoint,"epoch":subscriber.epoch.to_string(),"member":member})).await?;Ok(())
    }
    pub async fn unsubscribe_session(&self,name:&str,subscriber:&SessionSubscriber)->Result<()> {
        let keys=self.subscription_keys(name,subscriber)?;
        self.registry_command("unsubscribe",&keys,json!({"member":serde_json::to_string(subscriber)?})).await?;
        self.track_and_prune_retired_host_service(&keys[0], &keys[1], &keys[3]).await;
        Ok(())
    }
    /// Members stay owner-isolated; notification routing can deduplicate this
    /// result by (endpoint,role,ipc), never by endpoint alone.
    pub async fn session_subscribers(&self,name:&str)->Result<Vec<SessionSubscriber>> {
        if name.is_empty() || name.len()>256 {return Err(DataFlowError::Invalid("subscriber session".into()));}
        let prefix=self.registry_prefix()?;
        let result=self.registry_command("query",&[format!("{prefix}:mm"),format!("{prefix}:subscribers:{}",hex(name.as_bytes()))],json!({})).await?;
        let members:Vec<String>=serde_json::from_value(result)?;
        members.into_iter().map(|s|serde_json::from_str(&s).map_err(DataFlowError::from)).collect()
    }
    pub fn local_request_subscriber(&self,name:&str,endpoint:&str,owner:crate::lifecycle::OwnerToken,request:u64)->Option<SessionSubscriber> {
        let tracker=self.subscriptions.lock();
        tracker.entries.iter().find_map(|((session,_),(subscriber,_,_))| {
            (session==name
                && subscriber.endpoint==endpoint
                && subscriber.epoch==owner.epoch
                && subscriber.owner==owner.id
                && subscriber.request==request)
                .then(||subscriber.clone())
        })
    }
    pub async fn sweep_registry_step(&self,cursor:u64,grace_ms:u64)->Result<RegistrySweep> {
        if !(1..=600000).contains(&grace_ms) {return Err(DataFlowError::Invalid("registry grace".into()));}
        if self.is_local() {return Ok(RegistrySweep::default());}
        let prefix=self.registry_prefix()?;let registry=format!("{prefix}:mm");
        let mut result = RegistrySweep::default();
        let host_service_cursor = if (cursor & HOST_SERVICE_SWEEP_TAG) != 0 {
            Some(cursor & !HOST_SERVICE_SWEEP_TAG)
        } else {
            let mut command=redis::cmd("HSCAN");command.arg(&registry).arg(cursor).arg("COUNT").arg(64);
            let value=self.run_commands(vec![command]).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
            let (next_mm,entries):(u64,Vec<(String,String)>)=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
            for (endpoint,raw) in entries {
                let outcome=async {
                    let row:serde_json::Value=serde_json::from_str(&raw)?;
                    let epoch=row["epoch"].as_str().ok_or_else(||DataFlowError::Metadata("MM registry epoch".into()))?;
                    epoch.parse::<u64>().map_err(|_|DataFlowError::Metadata("MM registry epoch".into()))?;
                    let index=format!("{prefix}:mm-index:{}:{epoch}",hex(endpoint.as_bytes()));
                    self.registry_command("cleanup",&[registry.clone(),index],json!({"endpoint":endpoint,"raw":raw,"grace":grace_ms})).await
                }.await;
                match outcome {Ok(value)=> {result.retired+=value["retired"].as_u64().unwrap_or(0) as usize;result.subscriptions+=value["subscriptions"].as_u64().unwrap_or(0) as usize;},Err(_)=>result.failures+=1}
            }
            if next_mm != 0 {
                result.cursor = next_mm;
                None
            } else {
                Some(0)
            }
        };
        if let Some(hs_cursor) = host_service_cursor {
            let pattern = format!("{prefix}:host-service:*");
            let (next_hs, hs_keys) = self.scan_keys(&pattern, hs_cursor).await?;
            result.cursor = if next_hs != 0 {
                HOST_SERVICE_SWEEP_TAG | next_hs
            } else {
                0
            };
            let hs_head = format!("{prefix}:host-service:");
            for hs_key in hs_keys {
                let Some(hex_sid) = hs_key.strip_prefix(&hs_head) else {
                    continue;
                };
                // Keep recently retired entries inside this MM's bounded FIFO
                // window so immediate post-retirement checks remain intact;
                // dead-MM orphans and older retired keys are reclaimed safely.
                let in_recent_fifo = self
                    .retired_host_services
                    .lock()
                    .iter()
                    .any(|(_, _, existing)| existing == &hs_key);
                if in_recent_fifo {
                    continue;
                }
                let subs_key = format!("{prefix}:subscribers:{hex_sid}");
                match self
                    .registry_command(
                        "prune_retired_service",
                        &[registry.clone(), subs_key, hs_key],
                        json!({"grace": grace_ms}),
                    )
                    .await
                {
                    Ok(value) => {
                        result.subscriptions += value["removed"].as_u64().unwrap_or(0) as usize;
                    }
                    Err(_) => {
                        result.failures += 1;
                    }
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
#[path="../../../tests/support/redis.rs"]
mod admission_redis_fixture;
#[cfg(test)]
mod admission_tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    #[test]
    fn late_claim_keeps_cleanup_identity_until_reply_or_failure() { omni_native_runtime::task::block_on(async {
        for lost_reply in [false,true] {
            let server=super::admission_redis_fixture::Server::new();
            let metadata=RedisMetadata::new(&server.url,"claim-admission",1,Duration::from_secs(1)).unwrap();
            let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
            let subscriber=SessionSubscriber {endpoint:"a".into(),epoch:1,owner:1,request:1,role:"runtime".into(),ipc:"local".into()};
            metadata.heartbeat_mm("a",1,60000).await.unwrap();
            let result=metadata.with_request_subscription("s",&subscriber,&scope,|| async {
                // Deterministic interleaving: cleanup races a claim already
                // admitted locally but not yet acknowledged by Redis.
                scope.cancel();scope.release();
                assert_eq!(metadata.cleanup_request_subscriptions().await.unwrap(),0);
                metadata.claim_primary_service("s",&subscriber,"service").await?;
                if lost_reply {Err(DataFlowError::Transfer("lost claim reply".into()))} else {Ok(())}
            }).await;
            if lost_reply {assert!(matches!(result,Err(DataFlowError::Transfer(_))));}
            else {assert!(matches!(result,Err(DataFlowError::Cancelled)));}
            assert_eq!(metadata.primary_subscribers("s").await.unwrap(),vec![subscriber]);
            let mut removed=0;for _ in 0..2 {removed+=metadata.cleanup_request_subscriptions().await.unwrap();}
            assert_eq!(removed,1);
            assert!(metadata.session_subscribers("s").await.unwrap().is_empty());
            assert!(metadata.primary_subscribers("s").await.unwrap().is_empty());
        }
    }) }

    #[test]
    fn retired_host_service_keys_are_bounded_and_dead_mm_orphans_are_swept() {
        omni_native_runtime::task::block_on(async {
            let server = super::admission_redis_fixture::Server::new();
            let metadata =
                RedisMetadata::new(&server.url, "host-service-gc", 1, Duration::from_secs(1))
                    .unwrap();
            metadata.heartbeat_mm("mm-a", 1, 60000).await.unwrap();
            let limit = crate::global_param::limits::SESSION_PUBLICATION_CACHE_SESSIONS;
            let total = limit + 32;
            for idx in 0..total {
                let sid = format!("sess-{idx}");
                let sub = SessionSubscriber {
                    endpoint: "mm-a".into(),
                    epoch: 1,
                    owner: 1,
                    request: idx as u64 + 1,
                    role: "runtime".into(),
                    ipc: "local".into(),
                };
                metadata
                    .claim_primary_service(&sid, &sub, "svc-1")
                    .await
                    .unwrap();
                metadata
                    .retire_session_service(&sid, &sub, "svc-1")
                    .await
                    .unwrap();
                metadata.unsubscribe_session(&sid, &sub).await.unwrap();
            }
            // Most recently retired session still reports `retired` immediately.
            let latest = format!("sess-{}", total - 1);
            assert_eq!(
                metadata
                    .session_service(&latest)
                    .await
                    .unwrap()
                    .unwrap()
                    .state,
                "retired"
            );
            // Keys overflowing the bounded FIFO were pruned automatically.
            let hs_keys: Vec<String> = redis::cmd("KEYS")
                .arg("*:host-service:*")
                .query(&mut server.raw())
                .unwrap();
            assert_eq!(hs_keys.len(), limit);

            // Dead-MM orphan session is reclaimed by `sweep_registry_step` from another MM.
            let orphan_sub = SessionSubscriber {
                endpoint: "mm-dead".into(),
                epoch: 1,
                owner: 9,
                request: 1,
                role: "runtime".into(),
                ipc: "local".into(),
            };
            metadata.heartbeat_mm("mm-dead", 1, 60000).await.unwrap();
            metadata
                .claim_primary_service("orphan-sess", &orphan_sub, "svc-dead")
                .await
                .unwrap();
            // Expire mm-dead in Redis.
            let mm_key = format!("{}:mm", metadata.registry_prefix().unwrap());
            let _: () = redis::cmd("HSET")
                .arg(&mm_key)
                .arg("mm-dead")
                .arg(json!({"epoch":"1","expires":0,"retired":false}).to_string())
                .query(&mut server.raw())
                .unwrap();
            let observer =
                RedisMetadata::new(&server.url, "host-service-gc", 1, Duration::from_secs(1))
                    .unwrap();
            let mut cursor = 0;
            for _ in 0..200 {
                let step = observer.sweep_registry_step(cursor, 1).await.unwrap();
                assert_eq!(step.failures, 0);
                cursor = step.cursor;
                if cursor == 0 {
                    break;
                }
            }
            assert_eq!(cursor, 0);
            assert!(observer.session_service("orphan-sess").await.unwrap().is_none());
        });
    }

    #[test]
    fn live_mm_endpoints_returns_only_non_retired_live_endpoints() {
        omni_native_runtime::task::block_on(async {
            let local = RedisMetadata::new_local("live-mm-local").unwrap();
            local.heartbeat_mm("local-mm:1", 1, 60_000).await.unwrap();
            assert_eq!(local.live_mm_endpoints().await.unwrap(), vec!["local-mm:1".to_string()]);

            let server = admission_redis_fixture::Server::new();
            let meta = RedisMetadata::new(&server.url, "live-mm-redis", 1, Duration::from_secs(1)).unwrap();
            meta.heartbeat_mm("10.0.0.2:40002", 1, 60_000).await.unwrap();
            meta.heartbeat_mm("10.0.0.1:40001", 1, 60_000).await.unwrap();
            meta.heartbeat_mm("10.0.0.3:40003", 1, 60_000).await.unwrap();
            let mm_key = format!("{}:mm", meta.registry_prefix().unwrap());
            let _: () = redis::cmd("HSET")
                .arg(&mm_key)
                .arg("10.0.0.3:40003")
                .arg(json!({"epoch":"1","expires":0,"retired":true}).to_string())
                .query(&mut server.raw())
                .unwrap();
            let observer = RedisMetadata::new(&server.url, "live-mm-redis", 1, Duration::from_secs(1)).unwrap();
            assert_eq!(
                observer.live_mm_endpoints().await.unwrap(),
                vec!["10.0.0.1:40001".to_string(), "10.0.0.2:40002".to_string()]
            );
        });
    }

    #[test]
    fn session_scope_isolates_dynamic_registry_and_checkpoints_while_sharing_remote_peers() {
        omni_native_runtime::task::block_on(async {
            let server = admission_redis_fixture::Server::new();
            let mut v1 = RedisMetadata::open(
                MetadataMode::Redis,
                Some(&server.url),
                "cfp-same-model",
                Some("cfp-same-model"),
                2,
                Duration::from_secs(5),
            )
            .unwrap();
            v1.set_session_scope(Some("sv-1".into())).unwrap();
            let mut v2 = RedisMetadata::open(
                MetadataMode::Redis,
                Some(&server.url),
                "cfp-same-model",
                Some("cfp-same-model"),
                2,
                Duration::from_secs(5),
            )
            .unwrap();
            v2.set_session_scope(Some("sv-2".into())).unwrap();

            v1.heartbeat_mm("10.0.1.1:41001", 10, 60_000).await.unwrap();
            v2.heartbeat_mm("10.0.2.1:41002", 20, 60_000).await.unwrap();
            let sub1 = SessionSubscriber {
                endpoint: "10.0.1.1:41001".into(),
                epoch: 10,
                owner: 1,
                request: 1,
                role: "llm_prefill".into(),
                ipc: "/tmp/v1.sock".into(),
            };
            let sub2 = SessionSubscriber {
                endpoint: "10.0.2.1:41002".into(),
                epoch: 20,
                owner: 1,
                request: 1,
                role: "llm_prefill".into(),
                ipc: "/tmp/v2.sock".into(),
            };
            v1.subscribe_session("shared-sess", &sub1).await.unwrap();
            v2.subscribe_session("shared-sess", &sub2).await.unwrap();
            assert_eq!(v1.session_subscribers("shared-sess").await.unwrap(), vec![sub1]);
            assert_eq!(v2.session_subscribers("shared-sess").await.unwrap(), vec![sub2]);

            let ckpt1 = v1
                .scoped_session_document_key("cfp-same-model", "checkpoint", &("p", "sess", "chain"))
                .unwrap();
            let ckpt2 = v2
                .scoped_session_document_key("cfp-same-model", "checkpoint", &("p", "sess", "chain"))
                .unwrap();
            assert_ne!(ckpt1, ckpt2);
            assert_eq!(ckpt1.split('}').next(), ckpt2.split('}').next());

            let content1 = v1
                .scoped_session_document_key("cfp-same-model", "checkpoint_content", &("p", "chain", "abc"))
                .unwrap();
            let content2 = v2
                .scoped_session_document_key("cfp-same-model", "checkpoint_content", &("p", "chain", "abc"))
                .unwrap();
            assert_eq!(content1, content2);

            let ip1: std::net::IpAddr = "10.0.1.1".parse().unwrap();
            let ip2: std::net::IpAddr = "10.0.2.1".parse().unwrap();
            let _ = v1.sync_remote_peers(ip1, 60_000).await.unwrap();
            let peers = v2.sync_remote_peers(ip2, 60_000).await.unwrap();
            assert!(peers.contains(&ip1) && peers.contains(&ip2));
        });
    }

    #[test]
    fn cleanup_request_subscriptions_drains_large_backlog_past_live_entries() {
        omni_native_runtime::task::block_on(async {
            let metadata = RedisMetadata::new_local("sub-backlog-drain").unwrap();
            metadata.heartbeat_mm("local-mm", 1, 60_000).await.unwrap();
            let mut live_scopes = Vec::new();
            for idx in 0..128u64 {
                let scope = Arc::new(RequestScope::new(
                    crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    idx + 1,
                    Arc::new(AtomicBool::new(false)),
                ));
                let subscriber = SessionSubscriber {
                    endpoint: "local-mm".into(),
                    epoch: 1,
                    owner: 1,
                    request: idx + 1,
                    role: "runtime".into(),
                    ipc: "local".into(),
                };
                metadata
                    .subscribe_request_session(&format!("00-live-{idx:04}"), &subscriber, &scope)
                    .await
                    .unwrap();
                live_scopes.push(scope);
            }
            for idx in 0..512u64 {
                let request_id = 1000 + idx;
                let scope = Arc::new(RequestScope::new(
                    crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    request_id,
                    Arc::new(AtomicBool::new(false)),
                ));
                let subscriber = SessionSubscriber {
                    endpoint: "local-mm".into(),
                    epoch: 1,
                    owner: 1,
                    request: request_id,
                    role: "runtime".into(),
                    ipc: "local".into(),
                };
                metadata
                    .subscribe_request_session(&format!("99-done-{idx:04}"), &subscriber, &scope)
                    .await
                    .unwrap();
                scope.release();
            }
            let removed = metadata.cleanup_request_subscriptions().await.unwrap();
            assert_eq!(removed, 512);
            assert_eq!(metadata.subscriptions.lock().entries.len(), 128);
            drop(live_scopes);
        });
    }

    #[test]
    fn high_churn_subscriptions_reclaim_released_entries_on_demand_while_enforcing_live_bound() {
        omni_native_runtime::task::block_on(async {
            let metadata = RedisMetadata::new_local("sub-inline-reclaim").unwrap();
            metadata.heartbeat_mm("local-mm", 1, 60_000).await.unwrap();
            for idx in 0..(MAX_REQUEST_SUBSCRIPTIONS as u64 + 1024) {
                let request_id = idx + 1;
                let scope = Arc::new(RequestScope::new(
                    crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    request_id,
                    Arc::new(AtomicBool::new(false)),
                ));
                let subscriber = SessionSubscriber {
                    endpoint: "local-mm".into(),
                    epoch: 1,
                    owner: 1,
                    request: request_id,
                    role: "runtime".into(),
                    ipc: "local".into(),
                };
                metadata
                    .subscribe_request_session(&format!("churn-{idx:05}"), &subscriber, &scope)
                    .await
                    .unwrap();
                scope.release();
            }
            metadata.cleanup_request_subscriptions().await.unwrap();
            assert!(metadata.subscriptions.lock().entries.is_empty());

            let mut live_scopes = Vec::with_capacity(MAX_REQUEST_SUBSCRIPTIONS);
            for idx in 0..(MAX_REQUEST_SUBSCRIPTIONS as u64) {
                let request_id = 100_000 + idx;
                let scope = Arc::new(RequestScope::new(
                    crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    request_id,
                    Arc::new(AtomicBool::new(false)),
                ));
                let subscriber = SessionSubscriber {
                    endpoint: "local-mm".into(),
                    epoch: 1,
                    owner: 1,
                    request: request_id,
                    role: "runtime".into(),
                    ipc: "local".into(),
                };
                metadata
                    .subscribe_request_session(&format!("live-{idx:05}"), &subscriber, &scope)
                    .await
                    .unwrap();
                live_scopes.push(scope);
            }
            let overflow_scope = Arc::new(RequestScope::new(
                crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                200_000,
                Arc::new(AtomicBool::new(false)),
            ));
            let overflow_sub = SessionSubscriber {
                endpoint: "local-mm".into(),
                epoch: 1,
                owner: 1,
                request: 200_000,
                role: "runtime".into(),
                ipc: "local".into(),
            };
            let err = metadata
                .subscribe_request_session("overflow-live", &overflow_sub, &overflow_scope)
                .await
                .unwrap_err();
            assert!(matches!(err, DataFlowError::Exhausted(_)));
            drop(live_scopes);
        });
    }

    #[test]
    fn cleanup_request_subscriptions_stops_immediately_on_stop_flag_and_trips_circuit_on_redis_failure() {
        omni_native_runtime::task::block_on(async {
            let metadata = RedisMetadata::new_local("sub-stop-flag").unwrap();
            metadata.heartbeat_mm("local-mm", 1, 60_000).await.unwrap();
            for idx in 0..32u64 {
                let scope = Arc::new(RequestScope::new(
                    crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    idx + 1,
                    Arc::new(AtomicBool::new(false)),
                ));
                let subscriber = SessionSubscriber {
                    endpoint: "local-mm".into(),
                    epoch: 1,
                    owner: 1,
                    request: idx + 1,
                    role: "runtime".into(),
                    ipc: "local".into(),
                };
                metadata
                    .subscribe_request_session(&format!("stop-{idx:03}"), &subscriber, &scope)
                    .await
                    .unwrap();
                scope.release();
            }
            let stop = AtomicBool::new(true);
            let removed = metadata.cleanup_request_subscriptions_until(&stop).await.unwrap();
            assert_eq!(removed, 0, "stopped flag must interrupt cleanup immediately");
            assert_eq!(metadata.subscriptions.lock().entries.len(), 32);

            // Unreachable Redis must trip the circuit on the first failed unsubscribe
            // instead of running N serial timeouts.
            let dead = RedisMetadata::new("redis://127.0.0.1:1/", "sub-circuit", 1, Duration::from_millis(80)).unwrap();
            for idx in 0..20u64 {
                let scope = Arc::new(RequestScope::new(
                    crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    idx + 1,
                    Arc::new(AtomicBool::new(false)),
                ));
                let subscriber = SessionSubscriber {
                    endpoint: "remote-mm".into(),
                    epoch: 1,
                    owner: 1,
                    request: idx + 1,
                    role: "runtime".into(),
                    ipc: "local".into(),
                };
                let member = serde_json::to_string(&subscriber).unwrap();
                scope.release();
                dead.subscriptions.lock().entries.insert(
                    (format!("dead-{idx:03}"), member),
                    (subscriber, Arc::downgrade(&scope), 0),
                );
            }
            let started = std::time::Instant::now();
            let err = dead.cleanup_request_subscriptions().await.unwrap_err();
            assert!(matches!(err, DataFlowError::Metadata(_)));
            assert!(
                started.elapsed() < Duration::from_millis(800),
                "expected immediate circuit trip after first Redis failure, elapsed={:?}",
                started.elapsed()
            );
        });
    }
}


#[derive(Clone,Copy,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ManagementPhase {Collecting,Active}
#[derive(Clone,Debug,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManagementStatus {pub phase:ManagementPhase,pub expected_members:usize,pub registered_members:usize}
impl RedisMetadata {
    /// Both senders and receivers resolve immutable startup geometry here.
    /// This lookup is not a page lease, Ready proof, or transfer capability.
    pub async fn management_layout(&self,layout_id:&str)->Result<serde_json::Value> {
        let (id,_)=layout_id.split_once(':').ok_or_else(||DataFlowError::Invalid("complete management layout identity".into()))?;
        if layout_id.len()>256 || id.len()!=64 || !id.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err(DataFlowError::Invalid("complete management layout identity".into()));
        }
        let prefix=self.registry_prefix()?;
        self.registry_command("management_layout",&[format!("{prefix}:mm"),format!("{prefix}:management")],
            json!({"id":id,"layout_id":layout_id})).await
    }
    /// One startup registration per member. Complete immutable coverage opens
    /// the barrier; there is no second activation ACK or per-request liveness
    /// check. Compute health/restart remains owned by the launcher.
    pub async fn management_barrier(&self,id:&str,members:&[crate::lifecycle::ManagementMember],
        layouts:&std::collections::BTreeMap<String,String>,
        registration:Option<(&str,u64,&str)>)->Result<ManagementStatus> {
        if id.len()!=64 || !id.bytes().all(|byte|byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            || members.is_empty() || members.len()>256
            || members.iter().any(|member|member.endpoint.is_empty() || member.endpoint.len()>256 || member.epoch==0
                || !members.iter().any(|master|master.endpoint==member.master_endpoint && master.master_endpoint==master.endpoint))
            || members.windows(2).any(|pair|pair[0].endpoint>=pair[1].endpoint) {
            return Err(DataFlowError::Invalid("management deployment roster".into()));
        }
        let roster=serde_json::to_string(&members.iter().map(|member|
            json!({"endpoint":member.endpoint,"epoch":member.epoch.to_string(),"master_endpoint":member.master_endpoint})).collect::<Vec<_>>())?;
        // At most 64 DP domains/groups, each with one primary and eight shared tiers.
        if layouts.is_empty() || layouts.len()>64*9 {return Err(DataFlowError::Invalid("complete layout catalog count".into()));}
        let mut bytes=0usize;
        for (layout,descriptor) in layouts {
            bytes=bytes.checked_add(layout.len()+descriptor.len()).filter(|n|*n<=MAX_PIPELINE_BYTES)
                .ok_or_else(||DataFlowError::Exhausted("complete layout catalog bytes".into()))?;
            if layout.len()>256 || !layout.starts_with(&format!("{id}:"))
                || serde_json::from_str::<serde_json::Value>(descriptor)?["layout_id"]!=*layout {
                return Err(DataFlowError::Invalid("complete layout catalog identity".into()));
            }
        }
        // Keep each descriptor opaque to Lua so u64 epochs/offsets never pass
        // through its floating point number representation.
        let mut input=json!({"id":id,"roster":roster,"layouts":serde_json::to_string(layouts)?});
        let operation=match registration {
            Some((endpoint,epoch,proof))=>{
                if proof.len()!=64 || !proof.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                    || !members.iter().any(|member|member.endpoint==endpoint && member.epoch==epoch) {
                    return Err(DataFlowError::Invalid("management startup registration identity/proof".into()));
                }
                input["endpoint"]=json!(endpoint);input["epoch"]=json!(epoch.to_string());input["proof"]=json!(proof);
                "management_ready"
            },None=>"management_observe",
        };
        let prefix=self.registry_prefix()?;
        serde_json::from_value(self.registry_command(operation,&[format!("{prefix}:mm"),format!("{prefix}:management")],input).await?)
            .map_err(DataFlowError::from)
    }
    pub async fn retire_management_deployment(&self,id:&str,endpoint:&str,epoch:u64)->Result<bool> {
        if id.len()!=64 || !id.bytes().all(|byte|byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            || endpoint.is_empty() || endpoint.len()>256 || epoch==0 {
            return Err(DataFlowError::Invalid("management retirement identity".into()));
        }
        let prefix=self.registry_prefix()?;
        let reply=self.registry_command(
            "management_retire",
            &[format!("{prefix}:mm"),format!("{prefix}:management")],
            json!({"id":id,"endpoint":endpoint,"epoch":epoch.to_string()}),
        ).await?;
        Ok(reply.get("retired").and_then(serde_json::Value::as_bool).unwrap_or(false))
    }
}
