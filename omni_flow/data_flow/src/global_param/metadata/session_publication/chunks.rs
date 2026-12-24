//! Bounded ingress fragments for one atomic visibility CAS. Fragments contain
//! no acquired reader ownership and are not a WAL or a recoverable request.
use super::*;
// Keep each fragment well below the shared 8 MiB pipeline budget. The transport
// still splits by actual RESP bytes, including command/key overhead.
use crate::global_param::limits::{
    METADATA_FRAGMENT_BYTES as FRAGMENT_BYTES,
    METADATA_UPLOAD_CHUNK_BYTES};
const MAX_FRAGMENTS:usize=super::super::MAX_ATOMIC_COMMAND_BYTES/FRAGMENT_BYTES;
// Preserve the existing 4 MiB upload scheduling quantum.
const FRAGMENTS_PER_UPLOAD:usize=METADATA_UPLOAD_CHUNK_BYTES/FRAGMENT_BYTES;
impl RedisMetadata {
    async fn upload_joint_fragments(&self,key:&str,payload:&str)->Result<Vec<String>> {
        let mut nonce=[0u8;16];
        getrandom::fill(&mut nonce).map_err(|error|DataFlowError::Metadata(format!("ingress nonce entropy failed: {error}")))?;
        // Derive ingress keys from the complete authority key, retaining its Redis hash tag.
        // Checkpoint and session visibility use the same fragmented CAS protocol.
        let prefix=key;
        let mut staged=Vec::new();let mut commands=Vec::new();
        // Split bytes (not UTF-8 strings): Redis joins the exact framed payload before
        // parsing. A missing fragment fails before touching authoritative data.
        for (index,bytes) in payload.as_bytes().chunks(FRAGMENT_BYTES).enumerate() {
            let chunk=format!("{prefix}:ingress:{}:{index}",hex(&nonce));
            let mut command=redis::cmd("SET");command.arg(&chunk).arg(bytes).arg("NX").arg("PX").arg(60_000);
            staged.push(chunk);commands.push(command);
        }
        let mut commands=commands.into_iter();
        while commands.len()!=0 {let commands=commands.by_ref().take(FRAGMENTS_PER_UPLOAD).collect();
            for value in self.run_commands(commands).await.map_err(|e|DataFlowError::Transfer(format!("joint ingress not committed: {e}")))? {
                let value=value.extract_error().map_err(|e|DataFlowError::Transfer(format!("joint ingress not committed: {e}")))?;
                let ok:Option<String>=redis::from_redis_value(&value).map_err(|e|DataFlowError::Transfer(e.to_string()))?;
                if ok.as_deref()!=Some("OK") {return Err(DataFlowError::Transfer("joint ingress nonce collision".into()));}
            }
        }
        Ok(staged)
    }
    pub(super) async fn chunked_joint_command_sha(&self,key:&str,op:&str,sha:&str,mut keys:Vec<String>,payload:&str)->Result<redis::Cmd> {
        let staged=self.upload_joint_fragments(key,payload).await?;
        let count=staged.len();keys.extend(staged);
        let mut command=redis::cmd("EVALSHA");command.arg(sha).arg(keys.len()).arg(keys).arg(format!("joint_{op}")).arg(count);Ok(command)
    }
    #[cfg(test)]
    pub(super) async fn chunked_joint_command(&self,key:&str,op:&str,script:&str,mut keys:Vec<String>,payload:&str)->Result<redis::Cmd> {
        let staged=self.upload_joint_fragments(key,payload).await?;
        let count=staged.len();keys.extend(staged);
        let wrapped=format!(r#"
local count=tonumber(ARGV[2])
if not count or count<1 or count>{MAX_FRAGMENTS} then error('joint ingress count') end
local fragments={{}}
for i=#KEYS-count+1,#KEYS do
    local value=redis.call('GET',KEYS[i])
    if not value or #value>{FRAGMENT_BYTES} then error('joint ingress missing fragment') end
    fragments[#fragments+1]=value
end
for i=1,count do redis.call('DEL',KEYS[#KEYS]); table.remove(KEYS) end
ARGV[2]=table.concat(fragments)
{}
"#,script);
        let mut command=redis::cmd("EVAL");command.arg(wrapped).arg(keys.len()).arg(keys).arg(format!("joint_{op}")).arg(count);Ok(command)
    }
}


#[cfg(test)]
#[path="../../../../tests/support/redis.rs"]
mod redis_fixture;
#[cfg(test)]
mod tests {
    use super::*;
    use super::redis_fixture::Server;
    #[test]
    fn fragments_preserve_bytes_and_are_removed_only_after_complete_read() { omni_native_runtime::task::block_on(async {
        let server=Server::new();
        let meta=RedisMetadata::new(&server.url,"ingress",1,Duration::from_secs(5)).unwrap();
        let key="dfv2:{ingress}:session:test";
        let payload=format!("{}中😀tail", "x".repeat(FRAGMENT_BYTES-1));
        let script="redis.call('SET',KEYS[1],ARGV[2]); return ARGV[2]";
        let command=meta.chunked_joint_command(key,"commit",script,vec![key.into()],&payload).await.unwrap();
        let mut c=server.raw();
        let keys:Vec<String>=redis::cmd("KEYS").arg("*:ingress:*").query(&mut c).unwrap();
        assert_eq!(keys.len(),2);
        for k in &keys {let ttl:i64=redis::cmd("PTTL").arg(k).query(&mut c).unwrap();assert!(ttl>0 && ttl<=60_000);}
        assert_eq!(command.query::<String>(&mut c).unwrap(),payload);
        assert!(redis::cmd("KEYS").arg("*:ingress:*").query::<Vec<String>>(&mut c).unwrap().is_empty());
        for fault in ["missing","oversize"] {
            let command=meta.chunked_joint_command(key,"commit",script,vec![key.into()],&payload).await.unwrap();
            let keys:Vec<String>=redis::cmd("KEYS").arg("*:ingress:*").query(&mut c).unwrap();
            if fault=="missing" {redis::cmd("DEL").arg(&keys[0]).query::<()>(&mut c).unwrap();}
            else {redis::cmd("SET").arg(&keys[0]).arg("x".repeat(FRAGMENT_BYTES+1)).query::<()>(&mut c).unwrap();}
            redis::cmd("SET").arg(key).arg("unchanged").query::<()>(&mut c).unwrap();
            assert!(command.query::<String>(&mut c).is_err());
            assert_eq!(redis::cmd("GET").arg(key).query::<String>(&mut c).unwrap(),"unchanged");
            redis::cmd("DEL").arg(keys).query::<()>(&mut c).unwrap();
        }
    }) }
}
