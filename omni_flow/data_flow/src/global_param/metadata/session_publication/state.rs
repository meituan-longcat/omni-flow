//! Current session state with a bounded delta journal. A replica is only a
//! metadata cache: every read checks Redis's current revision, and page access
//! still requires the independent physical resource/lease authority.
use super::*;
use std::collections::BTreeMap;
use super::super::MAX_ATOMIC_COMMAND_BYTES as CACHE_BYTES;
use crate::global_param::limits::SESSION_PUBLICATION_CACHE_SESSIONS as CACHE_SESSIONS;
pub(in super::super) fn keys(session:&str)->[String;5] {
    [session.into(),format!("state:{session}"),format!("events:{session}"),format!("revision:{session}"),format!("event-bytes:{session}")]
}
#[derive(Clone,Serialize,Deserialize)]
pub(crate) struct State {
    pub header:Option<String>,
    pub revision:u64,
    pub objects:BTreeMap<String,Arc<str>>,
}
impl State {
    pub(super) fn bytes(&self)->usize {self.header.as_ref().map_or(0,String::len)+self.objects.iter().map(|(k,v)|k.len()+v.len()).sum::<usize>()}
}
#[derive(Default)]
pub(in super::super) struct Replicas {entries:BTreeMap<String,Arc<State>>,bytes:usize}
impl Replicas {
    fn insert(&mut self,key:&str,state:Arc<State>) {
        // Concurrent readers may finish out of order; never regress the cache.
        if self.entries.get(key).is_some_and(|old|old.revision>state.revision) {return;}
        if let Some(old)=self.entries.remove(key) {self.bytes-=old.bytes();}
        let bytes=state.bytes();if bytes>CACHE_BYTES {return;}
        while self.bytes+bytes>CACHE_BYTES || self.entries.len()>=CACHE_SESSIONS {
            let Some((_,old))=self.entries.pop_first() else {break};self.bytes-=old.bytes();
        }
        self.bytes+=bytes;self.entries.insert(key.into(),state);
    }
}
struct Change<'a> {key:&'a str,old:Option<&'a str>,new:Option<&'a str>}
struct Delta<'a> {before:&'a str,revision:&'a str,changes:Vec<Change<'a>>,clear:bool}
impl<'a> Delta<'a> {
    // The journal owns opaque object bytes, not a second JSON representation.
    // Lengths are UTF-8 byte lengths, identical to Redis Lua's string length.
    fn decode(raw:&'a str)->Result<Self> {
        fn invalid()->DataFlowError {DataFlowError::Metadata("session delta framing".into())}
        fn atom<'a>(raw:&mut &'a str)->Result<&'a str> {
            let (value,rest)=raw.split_once(':').ok_or_else(invalid)?;*raw=rest;Ok(value)
        }
        fn field<'b>(raw:&mut &'b str)->Result<Option<&'b str>> {
            let size=atom(raw)?;
            if size=="-1" {return Ok(None);}
            let size=size.parse::<usize>().map_err(|_|invalid())?;
            let source=*raw;let value=source.get(..size).ok_or_else(invalid)?;
            *raw=&source[size..];Ok(Some(value))
        }
        let mut raw=raw;
        let before=atom(&mut raw)?;let revision=atom(&mut raw)?;
        let clear=match atom(&mut raw)? {"0"=>false,"1"=>true,_=>return Err(invalid())};
        let count=atom(&mut raw)?.parse::<usize>().map_err(|_|invalid())?;
        if count>raw.len() {return Err(invalid());}
        let mut changes=Vec::new();
        for _ in 0..count {
            let key=field(&mut raw)?.filter(|v|!v.is_empty()).ok_or_else(invalid)?;
            changes.push(Change {key,old:field(&mut raw)?,new:field(&mut raw)?});
        }
        if !raw.is_empty() {return Err(invalid());}
        Ok(Self {before,revision,changes,clear})
    }
}
impl RedisMetadata {
    pub(in super::super) async fn read_session_state(&self,session:&str)->Result<Arc<State>> {
        if let Some(local)=self.local_state() {return Ok(local.lock().read_session(session));}
        for _ in 0..8 {
            match self.read_session_state_once(session).await {
                Err(DataFlowError::Stale(_))|Err(DataFlowError::Busy(_))=>continue,
                result=>return result,
            }
        }
        Err(DataFlowError::Busy("session replica kept advancing".into()))
    }
    async fn read_session_state_once(&self,session:&str)->Result<Arc<State>> {
        let previous=self.session_replicas.lock().entries.get(session).cloned();
        let mut cmd=redis::cmd("EVALSHA");cmd.arg(super::super::pool::session_read_state_script().get_hash()).arg(7).arg(&keys(session)).arg(format!("route:{session}")).arg(format!("stored-revision:{session}"))
            .arg(previous.as_ref().map(|p|p.revision.to_string()).unwrap_or_default());
        let value=self.run_commands(vec![cmd]).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        let (header,revision,mode,rows):(Option<String>,String,String,Vec<String>)=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        let revision=revision.parse::<u64>().map_err(|_|DataFlowError::Metadata("session revision".into()))?;
        // Sentinel can promote a replica behind an already observed commit.
        // A cache hit must never silently turn that rollback into valid state.
        if previous.as_ref().is_some_and(|prior|revision<prior.revision) {
            return Err(DataFlowError::Quarantined("Redis session revision regressed; metadata recovery required".into()));
        }
        let state=match mode.as_str() {
            "owner"=>{
                let route=rows.first().ok_or_else(||DataFlowError::Metadata("session route absent".into()))?;
                let image=self.fetch_session_document(session,route,previous.as_ref()).await?;
                if image.revision!=revision || image.header!=header {return Err(DataFlowError::Busy("session changed while loading index".into()));}
                self.session_replicas.lock().insert(session,image.clone());return Ok(image);
            },
            "same"=>{
                let prior=previous.ok_or_else(||DataFlowError::Metadata("session unchanged without base".into()))?;
                if prior.revision!=revision || prior.header!=header || !rows.is_empty() {return Err(DataFlowError::Metadata("session unchanged mismatch".into()));}
                return Ok(prior);
            },
            "delta"=>{
                let prior=previous.ok_or_else(||DataFlowError::Metadata("session delta without base".into()))?;
                let mut objects=prior.objects.clone();let mut cursor=prior.revision;
                for raw in rows {
                    let delta=Delta::decode(&raw)?;
                    if delta.before!=cursor.to_string() || delta.revision.parse::<u64>().ok().is_none_or(|next|next<=cursor || next>revision) {
                        return Err(DataFlowError::Metadata("session delta discontinuity".into()));
                    }
                    for change in delta.changes {
                        if objects.get(change.key).map(|v|v.as_ref())!=change.old.as_deref() {return Err(DataFlowError::Metadata("session delta object mismatch".into()));}
                        if let Some(value)=change.new {objects.insert(change.key.to_owned(),Arc::from(value));}else{objects.remove(change.key);}
                    }
                    if delta.clear {objects.clear();}
                    cursor=delta.revision.parse().map_err(|_|DataFlowError::Metadata("session delta revision".into()))?;
                }
                if cursor!=revision {return Err(DataFlowError::Metadata("session delta revision coverage".into()));}
                State {header,revision,objects}
            },
            "full"=>{
                if rows.len()%2!=0 {return Err(DataFlowError::Metadata("session object pairs".into()));}
                let mut objects=BTreeMap::new();let mut rows=rows.into_iter();
                while let Some(key)=rows.next() {if objects.insert(key,Arc::from(rows.next().unwrap())).is_some() {return Err(DataFlowError::Metadata("session duplicate object".into()));}}
                State {header,revision,objects}
            },
            _=>return Err(DataFlowError::Metadata("session state response mode".into())),
        };
        let state=Arc::new(state);self.session_replicas.lock().insert(session,state.clone());Ok(state)
    }
    pub(in super::super) async fn read_session_document(&self,session:&str)->Result<Option<String>> {
        if let Some(local)=self.local_state() {return Ok(local.lock().read_session(session).header.clone());}
        // Logical visibility is independent of object-table synchronization.
        // A caller with an exact confirmed projection needs only this small
        // authoritative head; missing immutable objects synchronize on demand.
        let mut cmd=redis::cmd("EVALSHA");
        cmd.arg(super::super::pool::session_read_document_script().get_hash())
            .arg(1).arg(session);
        let value=self.run_commands(vec![cmd]).await?.remove(0).extract_error()
            .map_err(|error|DataFlowError::Metadata(error.to_string()))?;
        redis::from_redis_value(&value).map_err(|error|DataFlowError::Metadata(error.to_string()))
    }
    pub(in super::super) async fn read_session_documents_batch(&self,sessions:&[String])->Result<Vec<Option<String>>> {
        if sessions.is_empty() {return Ok(Vec::new());}
        if let Some(local)=self.local_state() {
            let guard=local.lock();
            return Ok(sessions.iter().map(|session|guard.read_session(session).header.clone()).collect());
        }
        let sha=super::super::pool::session_read_document_script().get_hash();
        let mut cmds=Vec::with_capacity(sessions.len());
        for session in sessions {
            let mut cmd=redis::cmd("EVALSHA");
            cmd.arg(sha).arg(1).arg(session);
            cmds.push(cmd);
        }
        let replies=self.run_commands(cmds).await?;
        let mut out=Vec::with_capacity(replies.len());
        for reply in replies {
            let value=reply.extract_error().map_err(|error|DataFlowError::Metadata(error.to_string()))?;
            out.push(redis::from_redis_value(&value).map_err(|error|DataFlowError::Metadata(error.to_string()))?);
        }
        Ok(out)
    }
    /// Immutable objects may be reused after a head read. This cache proves
    /// bytes only, never visibility, page readiness or physical ownership.
    pub(in super::super) async fn session_objects(&self,session:&str,wanted:&[String])->Result<Arc<State>> {
        if self.is_local() {return self.read_session_state(session).await;}
        let cached=self.session_replicas.lock().entries.get(session).cloned();
        if let Some(cached)=cached {if wanted.iter().all(|key|cached.objects.contains_key(key)) {return Ok(cached);}}
        self.read_session_state(session).await
    }
}

#[cfg(test)]
mod journal_tests {
    use super::*;
    #[test]
    fn framed_delta_preserves_null_empty_and_utf8_bytes() {
        let key="中:key\n";let value="\"quoted\"\0😀:tail";
        let raw=format!("7:8:0:2:{}:{key}-1:{}:{value}1:x0:-1:",key.len(),value.len());
        let delta=Delta::decode(&raw).unwrap();
        assert_eq!((delta.before,delta.revision,delta.clear),("7","8",false));
        assert_eq!(delta.changes[0].key,key);assert!(delta.changes[0].old.is_none());
        assert_eq!(delta.changes[0].new.as_deref(),Some(value));
        assert_eq!(delta.changes[1].old.as_deref(),Some(""));assert!(delta.changes[1].new.is_none());
        assert!(Delta::decode("8:9:1:0:").unwrap().clear);
    }
    #[test]
    fn malformed_lengths_utf8_boundaries_and_trailing_bytes_are_rejected() {
        for raw in ["1:2:0:1:1:x-1:99:short","1:2:0:1:1:x-1:1:中", "1:2:0:1:-1:-1:-1:",
            "1:2:0:0:extra","1:2:2:0:","1:2:0:999999999999999999999999:","1:2:0:1:1:x-2:0:"] {
            assert!(Delta::decode(raw).is_err(),"{raw:?}");
        }
    }
}


#[cfg(test)]
mod failover_tests {
    use super::*;
    use crate::global_param::metadata::redis::pool::redis_fixture::Server;
    #[test]
    fn observed_session_revision_cannot_regress_after_metadata_failover() {
        let server=Server::new();
        let metadata=RedisMetadata::new(&server.url,"rollback-test",1,std::time::Duration::from_secs(1)).unwrap();
        let mut raw=server.raw();
        redis::cmd("SET").arg("revision:session").arg(9).query::<()>(&mut raw).unwrap();
        redis::cmd("HSET").arg("state:session").arg("field").arg("value").query::<()>(&mut raw).unwrap();
        let read=||omni_native_runtime::task::block_on(metadata.read_session_state("session"));
        assert_eq!(read().unwrap().revision,9);
        redis::cmd("SET").arg("revision:session").arg(8).query::<()>(&mut raw).unwrap();
        assert!(matches!(read(),Err(DataFlowError::Quarantined(_))));
        // Ordinary forward progress/cleanup remains legal.
        redis::cmd("SET").arg("revision:session").arg(10).query::<()>(&mut raw).unwrap();
        redis::cmd("DEL").arg("state:session").query::<()>(&mut raw).unwrap();
        assert!(read().unwrap().objects.is_empty());
    }
}

#[cfg(test)]
mod replica_wire_tests {
    use super::*;
    #[test]
    fn existing_delta_reader_accepts_replica_wire_without_format_change() {
        let changes=[SessionChange::new("中文",None,Some("\0😀")),SessionChange::new("tail",Some("old"),Some("")),SessionChange::new("deleted",Some("value"),None)];
        let wire=super::super::wire::encode_replica(17,19,&changes).unwrap();
        let delta=Delta::decode(&wire[2..]).unwrap();
        assert_eq!((delta.before,delta.revision,delta.clear),("17","19",false));
        assert_eq!(delta.changes.len(),changes.len());
        for (actual,expected) in delta.changes.iter().zip(&changes) {
            assert_eq!((actual.key,actual.old,actual.new),(expected.key.as_str(),expected.old.as_deref(),expected.new.as_deref()));
        }
    }
}
