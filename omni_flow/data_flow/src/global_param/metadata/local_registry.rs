//! Registry for one MM incarnation. Request subscriptions, not TTLs, own
//! service residency. This authority is discarded with its MM process.
use super::*;
use std::collections::{BTreeMap,BTreeSet};
#[derive(Default)]
pub(super) struct Registry {
    identity:Option<(String,String)>,
    management:BTreeMap<String,Management>,
    sessions:BTreeMap<String,Session>,
}
struct Management {roster:String,layouts:String,proof:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Member {endpoint:String,epoch:String,master_endpoint:String}
#[derive(Default)]
struct Session {members:BTreeMap<String,bool>,service:Option<Service>,retired:BTreeSet<String>}
struct Service {id:String,master:String,active:bool}
fn invalid(message:&str)->DataFlowError {DataFlowError::Metadata(message.into())}
fn text<'a>(input:&'a serde_json::Value,key:&str)->Result<&'a str> {
    input.get(key).and_then(serde_json::Value::as_str).ok_or_else(||invalid("invalid local registry input"))
}
impl Session {
    fn retire(&mut self) {
        if let Some(service)=self.service.as_mut() {service.active=false;self.retired.insert(service.id.clone());}
        for primary in self.members.values_mut() {*primary=false;}
    }
    fn service(&self)->Result<serde_json::Value> {
        self.service.as_ref().map(|s|Ok(json!({"service_id":s.id,"state":if s.active {"active"} else {"retired"},
            "master":serde_json::from_str::<serde_json::Value>(&s.master)?}))).unwrap_or(Ok(serde_json::Value::Null))
    }
}
impl Registry {
    pub(super) fn heartbeat(&mut self,endpoint:&str,epoch:&str)->Result<()> {
        let parsed=epoch.parse::<u64>().ok().filter(|v|*v>0 && v.to_string()==epoch);
        if endpoint.is_empty() || endpoint.len()>256 || parsed.is_none() {return Err(invalid("MM heartbeat identity"));}
        if self.identity.as_ref().is_some_and(|(p,e)|p!=endpoint || e!=epoch) {
            return Err(invalid("local metadata accepts exactly one MM incarnation"));
        }
        self.identity=Some((endpoint.into(),epoch.into()));Ok(())
    }
    pub(super) fn live(&self,endpoint:&str,epoch:&str)->bool {self.identity.as_ref().is_some_and(|(p,e)|p==endpoint && e==epoch)}
    pub(super) fn live_u64(&self,endpoint:&str,epoch:u64)->bool {
        self.identity.as_ref().is_some_and(|(p,e)|p==endpoint && e.parse::<u64>().ok()==Some(epoch))
    }
    pub(super) fn command(&mut self,op:&str,keys:&[String],input:&serde_json::Value)->Result<serde_json::Value> {
        if op=="heartbeat" {self.heartbeat(text(input,"endpoint")?,text(input,"epoch")?)?;return Ok(json!({}));}
        if op=="epochs" {
            let endpoints:Vec<String>=serde_json::from_value(input["endpoints"].clone())?;
            if endpoints.is_empty() || endpoints.len()>256 {return Err(invalid("MM epoch query bound"));}
            return Ok(json!(endpoints.iter().map(|p|self.identity.as_ref().filter(|(id,_)|id==p).map(|(_,e)|e)).collect::<Vec<_>>()));
        }
        if op=="live_endpoints" {
            let eps:Vec<&str>=self.identity.as_ref().map(|(id,_)|vec![id.as_str()]).unwrap_or_default();
            return Ok(json!(eps));
        }
        if op=="management_layout" {
            let record=self.management.get(text(input,"id")?).ok_or_else(||invalid("management deployment is not registered"))?;
            let layouts:BTreeMap<String,String>=serde_json::from_str(&record.layouts)?;
            let descriptor=layouts.get(text(input,"layout_id")?).ok_or_else(||invalid("complete management layout is not registered"))?;
            return Ok(serde_json::from_str(descriptor)?);
        }
        if matches!(op,"management_ready"|"management_observe") {
            let id=text(input,"id")?;let roster=text(input,"roster")?;let layouts=text(input,"layouts")?;
            let members:Vec<Member>=serde_json::from_str(roster)?;
            if members.len()!=1 || members[0].endpoint!=members[0].master_endpoint || !self.live(&members[0].endpoint,&members[0].epoch) {
                return Err(invalid("local metadata requires one live MM management member"));
            }
            if let Some(record)=self.management.get(id) {
                if record.roster!=roster {return Err(invalid("management roster is immutable"));}
                if record.layouts!=layouts {return Err(invalid("management layouts are immutable"));}
            } else if op!="management_ready" {return Err(invalid("management deployment is not registered"));}
            if op!="management_observe" {
                if text(input,"endpoint")?!=members[0].endpoint || text(input,"epoch")?!=members[0].epoch {return Err(invalid("management caller is not in immutable roster"));}
                let proof=text(input,"proof")?;
                if proof.len()!=64 || !proof.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {return Err(invalid("management registration proof"));}
                if self.management.get(id).is_some_and(|r|r.proof!=proof) {return Err(invalid("management registration lifetime changed"));}
                if !self.management.contains_key(id) && self.management.len()>=4096 {return Err(invalid("management deployment bound"));}
                self.management.entry(id.into()).or_insert_with(||Management {roster:roster.into(),layouts:layouts.into(),proof:proof.into()});
            }
            return Ok(json!({"phase":"active","expected_members":1,"registered_members":1}));
        }
        if op=="management_retire" {
            let id=text(input,"id")?;
            if id.len()!=64 || !id.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                return Err(invalid("management identity"));
            }
            let Some(record)=self.management.get(id) else {
                return Ok(json!({"retired":false}));
            };
            let members:Vec<Member>=serde_json::from_str(&record.roster)?;
            let endpoint=text(input,"endpoint")?;
            let epoch=text(input,"epoch")?;
            if !members.iter().any(|member|member.endpoint==endpoint && member.epoch==epoch) {
                return Err(invalid("management caller is not in immutable roster"));
            }
            if !self.live(endpoint,epoch) {
                return Err(invalid("management caller is not live"));
            }
            self.management.remove(id);
            return Ok(json!({"retired":true}));
        }
        let key=keys.get(1).ok_or_else(||invalid("local registry session key"))?;
        if matches!(op,"subscribe"|"claim_primary") {
            if !self.live(text(input,"endpoint")?,text(input,"epoch")?) {return Err(invalid("subscriber MM is not live"));}
            let member=text(input,"member")?;
            let subscriber:SessionSubscriber=serde_json::from_str(member)?;
            if !self.live(&subscriber.endpoint,&subscriber.epoch.to_string()) {return Err(invalid("subscriber identity differs from MM"));}
            let max_live = crate::global_param::limits::DEFAULT_INVENTORY_LIMIT;
            let active_sessions = self.sessions.values().filter(|session| !session.members.is_empty()).count();
            if !self.sessions.contains_key(key)
                && (active_sessions >= max_live
                    || self.sessions.len() >= max_live + crate::global_param::limits::SESSION_PUBLICATION_CACHE_SESSIONS)
            {
                return Err(invalid("local registry session capacity"));
            }
            let session=self.sessions.get(key);
            if session.is_some_and(|s|s.members.len()>=max_live && !s.members.contains_key(member)) {return Err(invalid("session subscriber capacity"));}
            if op=="claim_primary" {
                let id=text(input,"service_id")?;
                if id.is_empty() || id.len()>4096 {return Err(invalid("service identity"));}
                if let Some(session)=session {
                    if session.retired.contains(id) {return Err(invalid("retired service cannot rejoin"));}
                    if session.service.as_ref().is_some_and(|s|s.id==id && !s.active) {return Err(invalid("service master is not live"));}
                    if session.service.as_ref().is_none_or(|s|s.id!=id) && session.retired.len()>=4092 {return Err(invalid("session service history capacity"));}
                }
                let session=self.sessions.entry(key.clone()).or_default();
                if session.service.as_ref().is_none_or(|s|s.id!=id) {session.retire();session.service=Some(Service {id:id.into(),master:member.into(),active:true});}
                session.members.insert(member.into(),true);
            } else {self.sessions.entry(key.clone()).or_default().members.entry(member.into()).or_insert(false);}
            return Ok(json!({}));
        }
        if matches!(op,"unsubscribe"|"retire_service") {
            let member=text(input,"member")?;
            let Some(session)=self.sessions.get_mut(key) else {
                return if op=="unsubscribe" {Ok(json!({}))} else {Err(invalid("only current service master may retire the group"))};
            };
            if op=="retire_service" {
                let id=text(input,"service_id")?;
                if session.service.as_ref().is_none_or(|s|s.id!=id || s.master!=member) {return Err(invalid("only current service master may retire the group"));}
                session.retire();
            } else {
                if session.service.as_ref().is_some_and(|s|s.master==member) {session.retire();}
                session.members.remove(member);
            }
            // Ordinary subscriptions leave no authority behind. Service retirement
            // records must survive so an old service cannot rejoin this MM lifetime.
            if session.members.is_empty() && session.service.is_none() && session.retired.is_empty() {
                self.sessions.remove(key);
            }
            return Ok(json!({}));
        }
        if matches!(op,"service"|"query"|"primary"|"primaries"|"routing") {
            let session=self.sessions.get(key);
            let members=session.into_iter().flat_map(|s|s.members.iter()).filter(|(_,primary)|op=="query" || **primary).map(|(m,_)|m).collect::<Vec<_>>();
            let service=session.map(Session::service).transpose()?.unwrap_or(serde_json::Value::Null);
            return match op {
                "service"=>Ok(service),
                "primary"=>Ok(json!(members.first())),
                "routing"=>Ok(json!({"service":service,"hosts":members.iter().map(|m|serde_json::from_str::<serde_json::Value>(m)).collect::<std::result::Result<Vec<_>,_>>()?})),
                _=>Ok(json!(members)),
            };
        }
        if op=="prune_retired_service" {
            let removed = if let Some(session) = self.sessions.get(key) {
                let inactive = session.service.as_ref().is_none_or(|s| !s.active);
                if inactive && session.members.is_empty() {
                    self.sessions.remove(key);
                    1
                } else {
                    0
                }
            } else {
                0
            };
            return Ok(json!({"removed": removed}));
        }
        Err(invalid("unsupported local registry transaction"))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn request_subscription_churn_releases_session_capacity() {
        let mut registry=Registry::default();
        registry.heartbeat("mm","1").unwrap();
        let member=json!({"endpoint":"mm","epoch":"1","owner":"1","request":"1","role":"compute","ipc":"ipc"}).to_string();
        let input=json!({"endpoint":"mm","epoch":"1","member":member});
        for index in 0..8192 {
            let keys=vec!["mm".into(),format!("session-{index}")];
            registry.command("subscribe",&keys,&input).unwrap();
            registry.command("unsubscribe",&keys,&input).unwrap();
            registry.command("unsubscribe",&keys,&input).unwrap();
            assert!(registry.sessions.is_empty());
        }
    }
    #[test]
    fn service_retirement_is_owner_scoped_and_cannot_rejoin() {
        let mut registry=Registry::default();registry.heartbeat("mm","1").unwrap();
        assert!(registry.heartbeat("other","1").is_err());assert!(registry.heartbeat("mm","2").is_err());
        let keys=vec!["mm".into(),"session".into()];
        let member=json!({"endpoint":"mm","epoch":"1","owner":"1","request":"1","role":"compute","ipc":"ipc"}).to_string();
        let input=json!({"endpoint":"mm","epoch":"1","member":member,"service_id":"service"});
        registry.command("claim_primary",&keys,&input).unwrap();
        let routing=registry.command("routing",&keys,&json!({})).unwrap();assert_eq!(routing["hosts"].as_array().unwrap().len(),1);
        let stranger=json!({"member":"other","service_id":"service"});
        assert!(registry.command("retire_service",&keys,&stranger).is_err());
        registry.command("unsubscribe",&keys,&input).unwrap();
        assert!(registry.command("claim_primary",&keys,&input).is_err());
        let routing=registry.command("routing",&keys,&json!({})).unwrap();
        assert_eq!(routing["service"]["state"],"retired");assert!(routing["hosts"].as_array().unwrap().is_empty());
    }
    #[test]
    fn management_retire_allows_same_epoch_roundtrip_with_new_proof() {
        let mut registry=Registry::default();
        registry.heartbeat("mm","1").unwrap();
        let keys=vec!["mm".into(),"management".into()];
        let id="a".repeat(64);
        let proof_one="1".repeat(64);
        let proof_two="2".repeat(64);
        let roster=json!([{"endpoint":"mm","epoch":"1","master_endpoint":"mm"}]).to_string();
        let layouts=json!({}).to_string();
        let ready_one=json!({"id":id,"roster":roster,"layouts":layouts,"endpoint":"mm","epoch":"1","proof":proof_one});
        let ready_two=json!({"id":id,"roster":roster,"layouts":layouts,"endpoint":"mm","epoch":"1","proof":proof_two});
        registry.command("management_ready",&keys,&ready_one).unwrap();
        assert!(registry.command("management_ready",&keys,&ready_two).is_err());
        let stranger=json!({"id":id,"endpoint":"other","epoch":"1"});
        assert!(registry.command("management_retire",&keys,&stranger).is_err());
        let retired=registry.command("management_retire",&keys,&json!({"id":id,"endpoint":"mm","epoch":"1"})).unwrap();
        assert_eq!(retired["retired"],true);
        let retired_again=registry.command("management_retire",&keys,&json!({"id":id,"endpoint":"mm","epoch":"1"})).unwrap();
        assert_eq!(retired_again["retired"],false);
        registry.command("management_ready",&keys,&ready_two).unwrap();
    }
}
