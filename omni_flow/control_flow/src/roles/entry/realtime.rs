//! Model-independent realtime admission and session state.
use crate::{Error,Result};
use serde::{Deserialize,Serialize};
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(default)]
pub struct PrefillPolicy {
    pub enabled:bool,
    pub interval_ms:i64,
    pub min_audio_ms:i64,
    pub min_audio_growth_ms:i64,
    pub min_video_frames:i64,
    pub min_video_growth_frames:i64,
    pub max_prefills_per_turn:u64,
}
impl Default for PrefillPolicy {
    fn default()->Self {Self {enabled:false,interval_ms:1000,min_audio_ms:1000,min_audio_growth_ms:800,
        min_video_frames:0,min_video_growth_frames:0,max_prefills_per_turn:16}}
}
impl PrefillPolicy {
    pub fn validate(&self)->Result<()> {
        let message=if self.interval_ms<=0 {Some("realtime prefill interval_ms must be positive")}
            else if [self.min_audio_ms,self.min_audio_growth_ms,self.min_video_frames,self.min_video_growth_frames].iter().any(|value|*value<0) {
                Some("realtime prefill thresholds cannot be negative")
            } else if self.max_prefills_per_turn==0 {Some("realtime prefill max_prefills_per_turn must be positive")} else {None};
        if let Some(message)=message {Err(Error::Protocol(message.into()))} else {Ok(())}
    }
}
pub struct PrefillGate {
    pub policy:PrefillPolicy,
    pub started_ms:Option<i64>,
    pub last_prefill_ms:i64,
    pub last_audio_ms:i64,
    pub last_video_frames:i64,
    pub count:u64,
}
impl PrefillGate {
    pub fn new(policy:PrefillPolicy)->Result<Self> {
        policy.validate()?;Ok(Self {policy,started_ms:None,last_prefill_ms:0,last_audio_ms:0,last_video_frames:0,count:0})
    }
    pub fn begin(&mut self,now:i64) {self.started_ms=Some(now);self.last_prefill_ms=now;self.last_audio_ms=0;self.last_video_frames=0;self.count=0;}
    pub fn end(&mut self) {self.started_ms=None;}
    pub fn should_schedule(&self,now:i64,audio:i64,video:i64)->bool {
        let policy=&self.policy;
        policy.enabled && self.started_ms.is_some() && self.count<policy.max_prefills_per_turn
            && i128::from(now)-i128::from(self.last_prefill_ms)>=i128::from(policy.interval_ms)
            && audio>=policy.min_audio_ms
            && i128::from(audio)-i128::from(self.last_audio_ms)>=i128::from(policy.min_audio_growth_ms)
            && video>=policy.min_video_frames
            && (policy.min_video_growth_frames==0 || i128::from(video)-i128::from(self.last_video_frames)>=i128::from(policy.min_video_growth_frames))
    }
    pub fn mark(&mut self,now:i64,audio:i64,video:i64) {self.last_prefill_ms=now;self.last_audio_ms=audio;self.last_video_frames=video;self.count=self.count.saturating_add(1);}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefill_zero_clock_thresholds_budget_and_reset() {
        let mut gate=PrefillGate::new(PrefillPolicy {enabled:true,interval_ms:100,min_audio_ms:50,min_audio_growth_ms:50,
            min_video_frames:1,min_video_growth_frames:1,max_prefills_per_turn:2}).unwrap();
        assert!(!gate.should_schedule(100,50,1));gate.begin(0);
        assert!(!gate.should_schedule(99,50,1));assert!(!gate.should_schedule(100,49,1));assert!(!gate.should_schedule(100,50,0));
        assert!(gate.should_schedule(100,50,1));gate.mark(100,50,1);
        assert!(!gate.should_schedule(200,100,1));assert!(gate.should_schedule(200,100,2));gate.mark(200,100,2);
        assert!(!gate.should_schedule(300,150,3));gate.begin(300);assert!(gate.should_schedule(400,50,1));
        gate.end();assert!(!gate.should_schedule(500,100,2));
    }
    #[test]
    fn invalid_policy_fails_before_turn_admission() {
        assert!(PrefillGate::new(PrefillPolicy {interval_ms:0,..Default::default()}).is_err());
        assert!(PrefillGate::new(PrefillPolicy {min_video_growth_frames:-1,..Default::default()}).is_err());
        assert!(PrefillGate::new(PrefillPolicy {max_prefills_per_turn:0,..Default::default()}).is_err());
    }
}

use std::{collections::HashMap,sync::{Arc,Mutex},time::Duration};
use crate::execution::invocation::CancellationToken;
#[derive(Default)]
struct Attachments {owners:Mutex<HashMap<String,Arc<AttachmentOwner>>>,changed:tokio::sync::Notify}
struct AttachmentOwner {id:String}
#[derive(Clone,Default)]
pub struct SessionRegistry(Arc<Attachments>);
pub struct SessionAttachment {pub registry:SessionRegistry,pub session_id:String,pub attachment_id:String,owner:Arc<AttachmentOwner>}
impl SessionAttachment {
    pub fn release(&self)->bool {
        let removed={let mut owners=self.registry.0.owners.lock().unwrap();
            if owners.get(&self.session_id).is_some_and(|owner|Arc::ptr_eq(owner,&self.owner)) {
                owners.remove(&self.session_id);true
            }else{false}};
        if removed {self.registry.0.changed.notify_waiters();}removed
    }
}
impl Drop for SessionAttachment {fn drop(&mut self){self.release();}}
pub fn session_id(value:&str)->Result<String> {
    let value=value.trim();
    if value.chars().count()>256 {return Err(Error::Protocol("realtime session_id exceeds 256 characters".into()));}
    if value.chars().any(|value|value<' ' || value=='\u{7f}') {return Err(Error::Protocol("realtime session_id contains control characters".into()));}
    if value.is_empty(){crate::random_hex_id()}else{Ok(value.into())}
}
impl SessionRegistry {
    pub fn attach(&self,session:&str,attachment:&str)->Result<bool> {
        if session.is_empty() || attachment.is_empty(){return Err(Error::Protocol("session and attachment ids cannot be empty".into()));}
        let mut owners=self.0.owners.lock().unwrap();
        if let Some(owner)=owners.get(session) {return Ok(owner.id==attachment);}
        owners.insert(session.into(),Arc::new(AttachmentOwner {id:attachment.into()}));Ok(true)
    }
    pub fn detach(&self,session:&str,attachment:&str)->bool {
        let removed={let mut owners=self.0.owners.lock().unwrap();
            if owners.get(session).is_some_and(|owner|owner.id==attachment) {owners.remove(session);true}else{false}};
        if removed {self.0.changed.notify_waiters();}removed
    }
    pub fn claim(&self,session:String,attachment:String)->Result<Option<SessionAttachment>> {
        if session.is_empty() || attachment.is_empty(){return Err(Error::Protocol("session and attachment ids cannot be empty".into()));}
        let mut owners=self.0.owners.lock().unwrap();
        // A claim is an exclusive RAII lifetime, not an idempotent observation.
        // Repeated IDs must not create two independently dropping owners.
        if owners.contains_key(&session){return Ok(None);}
        let owner=Arc::new(AttachmentOwner {id:attachment.clone()});
        owners.insert(session.clone(),owner.clone());
        Ok(Some(SessionAttachment {registry:self.clone(),session_id:session,attachment_id:attachment,owner}))
    }
    pub async fn claim_after_detach(&self,session:String,attachment:String,timeout:Duration,cancel:CancellationToken)->Result<Option<SessionAttachment>> {
        let timer=omni_native_runtime::io::deadline_future(timeout);tokio::pin!(timer);
        loop {
            if cancel.is_cancelled(){return Err(Error::Settled);}
            let changed=self.0.changed.notified();tokio::pin!(changed);changed.as_mut().enable();
            if let Some(owner)=self.claim(session.clone(),attachment.clone())? {return Ok(Some(owner));}
            tokio::select! {biased;
                _=cancel.when_cancelled()=>return Err(Error::Settled),
                _=&mut changed=>{},
                result=&mut timer=>{result.map_err(|error|Error::Runtime(error.to_string()))?;return Ok(None);},
            }
        }
    }
}
#[cfg(test)]
mod session_tests {
    use super::*;
    #[test]
    fn ownership_fences_duplicate_and_foreign_detach() {
        let registry=SessionRegistry::default();let owner=registry.claim("s".into(),"a".into()).unwrap().unwrap();
        assert!(!registry.attach("s","b").unwrap());assert!(!registry.detach("s","b"));
        assert!(owner.release());assert!(!owner.release());assert!(registry.attach("s","b").unwrap());
        drop(owner);assert!(!registry.attach("s","c").unwrap());
        assert!(registry.detach("s","b"));
    }
    #[test]
    fn repeated_ids_do_not_duplicate_claims_or_release_new_lifetimes() {
        let registry=SessionRegistry::default();
        let old=registry.claim("s".into(),"same".into()).unwrap().unwrap();
        assert!(registry.attach("s","same").unwrap());
        assert!(registry.claim("s".into(),"same".into()).unwrap().is_none());
        assert!(old.release());
        let new=registry.claim("s".into(),"same".into()).unwrap().unwrap();
        assert!(!old.release());drop(old);
        assert!(!registry.attach("s","other").unwrap());
        assert!(new.release());
    }
    #[test]
    fn notification_wait_and_cancel_preserve_ownership() {
        crate::support::task::block_on(async {
            let registry=SessionRegistry::default();registry.attach("s","a").unwrap();
            let wait=registry.claim_after_detach("s".into(),"b".into(),Duration::from_secs(1),CancellationToken::default());
            let release=async {omni_native_runtime::task::yield_once().await;registry.detach("s","a");};
            let (claimed,())=futures_util::join!(wait,release);let claimed=claimed.unwrap().unwrap();
            let token=CancellationToken::default();token.cancel();
            assert!(registry.claim_after_detach("s".into(),"c".into(),Duration::ZERO,token).await.is_err());
            assert!(registry.claim_after_detach("s".into(),"c".into(),Duration::ZERO,CancellationToken::default()).await.unwrap().is_none());
            assert!(claimed.release());
        });
    }
    #[test]
    fn identifiers_are_validated_in_characters() {
        assert_eq!(session_id("  hello  ").unwrap(),"hello");assert_eq!(session_id("").unwrap().len(),32);
        assert!(session_id("a\nb").is_err());assert!(session_id(&"中".repeat(256)).is_ok());assert!(session_id(&"中".repeat(257)).is_err());
    }
}
