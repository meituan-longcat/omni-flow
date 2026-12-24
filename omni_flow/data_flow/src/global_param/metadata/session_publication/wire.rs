//! Internal transport only: preserve exact CAS/block bytes without JSON escaping
//! them inside another JSON string. Redis persistence and lease validation do
//! not change. Ingress fragments still reconstruct one bounded atomic payload.
use super::*;
use super::super::MAX_ATOMIC_COMMAND_BYTES as MAX_BYTES;
/// Replica transport reuses the persisted delta framing verbatim. The Lua
/// script validates all fields and exact old values before storing this event;
/// readers and mixed-version writers keep the same journal representation.
pub(super) fn encode_replica(before:u64,revision:u64,changes:&[SessionChange])->Result<String> {
    use std::fmt::Write;
    fn field(out:&mut String,value:Option<&str>)->Result<()> {
        let length=value.map_or(3,|v|v.len().saturating_add(v.len().to_string().len()+1));
        if out.len().saturating_add(length)>MAX_BYTES {
            return Err(DataFlowError::Capacity("replica wire byte bound".into()));
        }
        match value {
            Some(value)=>{write!(out,"{}:",value.len()).unwrap();out.push_str(value);}
            None=>out.push_str("-1:"),
        }
        Ok(())
    }
    let mut out=format!("R1{before}:{revision}:0:{}:",changes.len());
    for change in changes {
        if change.key.is_empty() {return Err(DataFlowError::Invalid("replica object key".into()));}
        field(&mut out,Some(&change.key))?;
        field(&mut out,change.old.as_deref())?;
        field(&mut out,change.new.as_deref())?;
    }
    Ok(out)
}
/// Byte accounting for the private wire, without serializing a second copy.
#[derive(Default,Debug)]
pub(in super::super) struct WireSizes {
    pub header_bytes:usize,
    pub manifest_bytes:usize,
    pub block_bytes:usize,
    pub framing_bytes:usize,
}
// Only typed string positions in lease proofs are interned. Numeric fields
// and the persisted CAS/block bytes are never reinterpreted.
const ROW_STRINGS:[&str;3]=["id","provider","layout"];
const ITEM_STRINGS:[&str;2]=["token","staging"];
fn proof_items(input:&serde_json::Value)->impl Iterator<Item=&serde_json::Value> {
    ["acquire","release"].into_iter()
        .filter_map(|key|input.get(key)?.as_array()).flatten()
        .filter_map(|group|group.get("pages")?.as_array()).flatten()
        .filter_map(serde_json::Value::as_array).flatten()
}
fn intern_proof_strings(input:&mut serde_json::Value)->Result<()> {
    let mut counts=std::collections::BTreeMap::<&str,usize>::new();
    for item in proof_items(input) {
        for value in ROW_STRINGS.iter().filter_map(|key|item.get("row")?.get(key))
            .chain(ITEM_STRINGS.iter().filter_map(|key|item.get(key))) {
            let raw=value.as_str().ok_or_else(||DataFlowError::Invalid("joint proof string".into()))?;
            if raw.len()>=16 {*counts.entry(raw).or_default()+=1;}
        }
    }
    let symbols=counts.into_iter().filter(|(_,count)|*count>1).take(65536)
        .map(|(raw,_)|raw.to_owned()).collect::<Vec<_>>();
    let indices=symbols.iter().enumerate().map(|(i,raw)|(raw.as_str(),i+1)).collect::<std::collections::HashMap<_,_>>();
    fn replace(value:Option<&mut serde_json::Value>,indices:&std::collections::HashMap<&str,usize>) {
        if let Some(value)=value {
            if let Some(index)=value.as_str().and_then(|raw|indices.get(raw)).copied() {*value=json!(index);}
        }
    }
    for key in ["acquire","release"] {
        let Some(groups)=input.get_mut(key).and_then(serde_json::Value::as_array_mut) else {continue;};
        for group in groups {
            let Some(pages)=group.get_mut("pages").and_then(serde_json::Value::as_array_mut) else {continue;};
            for page in pages {
                let Some(items)=page.as_array_mut() else {continue;};
                for item in items {
                    for key in ROW_STRINGS {replace(item.get_mut("row").and_then(|row|row.get_mut(key)),&indices);}
                    for key in ITEM_STRINGS {replace(item.get_mut(key),&indices);}
                }
            }
        }
    }
    drop(indices);
    input["symbols"]=json!(symbols);
    Ok(())
}
pub(in super::super) fn encode(mut input:serde_json::Value,sizes:Option<&mut WireSizes>)->Result<String> {
    fn extract(value:&mut serde_json::Value,parts:&mut Vec<String>)->Result<usize> {
        match value.take() {
            serde_json::Value::Null=>Ok(0),
            serde_json::Value::String(raw)=>{let bytes=raw.len();parts.push(raw);*value=json!(true);Ok(bytes)},
            _=>return Err(DataFlowError::Invalid("joint wire string".into())),
        }
    }
    let mut parts=Vec::new();
    let manifest_bytes=extract(&mut input["old"],&mut parts)?+extract(&mut input["new"],&mut parts)?;
    let mut block_bytes=0;
    for block in input["blocks"].as_array_mut().ok_or_else(||DataFlowError::Invalid("joint wire blocks".into()))? {
        block_bytes+=extract(&mut block["old"],&mut parts)?+extract(&mut block["new"],&mut parts)?;
    }
    intern_proof_strings(&mut input)?;
    let header=serde_json::to_string(&input)?;
    let frames=std::iter::once(&header).chain(parts.iter());
    let bytes=frames.clone().try_fold(2usize,|total,raw|total.checked_add(raw.len())?.checked_add(raw.len().to_string().len()+1))
        .filter(|n|*n<=MAX_BYTES).ok_or_else(||DataFlowError::Invalid("joint manifest payload bound".into()))?;
    let mut wire=String::with_capacity(bytes);wire.push_str("J2");
    for raw in frames {wire.push_str(&raw.len().to_string());wire.push(':');wire.push_str(raw);}
    if let Some(sizes)=sizes {
        *sizes=WireSizes {header_bytes:header.len(),manifest_bytes,block_bytes,
            framing_bytes:bytes-header.len()-manifest_bytes-block_bytes};
    }
    Ok(wire)
}

#[cfg(test)]
#[path="../../../../tests/support/redis.rs"]
mod redis_fixture;
#[cfg(test)]
mod tests {
    use super::*;
    fn replica(connection:&mut redis::Connection,payload:&str)->redis::RedisResult<String> {
        redis::cmd("EVAL").arg(include_str!("replicate.lua")).arg(6)
            .arg(&["state","events","bytes","stored","route","revision"])
            .arg(payload).arg(0).arg(1).arg("owner").query(connection)
    }
    fn replica_connection(server:&redis_fixture::Server)->redis::Connection {
        let mut connection=server.raw();
        redis::cmd("MSET").arg(&["route","owner","revision","1"]).query::<()>(&mut connection).unwrap();
        connection
    }
    #[test]
    fn replica_uses_exact_journal_bytes_and_retry_is_idempotent() {
        let server=redis_fixture::Server::new();let mut connection=replica_connection(&server);
        let changes=[SessionChange::new("中文",None,Some("\0\n😀")),SessionChange::new("empty",None,Some(""))];
        let payload=encode_replica(0,1,&changes).unwrap();
        assert_eq!(replica(&mut connection,&payload).unwrap(),"ok");
        assert_eq!(replica(&mut connection,&payload).unwrap(),"ok");
        let events:Vec<String>=redis::cmd("LRANGE").arg("events").arg(0).arg(-1).query(&mut connection).unwrap();
        assert_eq!(events,vec![payload[2..].to_owned()]);
        let objects:BTreeMap<String,String>=redis::cmd("HGETALL").arg("state").query(&mut connection).unwrap();
        assert_eq!(objects,BTreeMap::from([("中文".into(),"\0\n😀".into()),("empty".into(),"".into())]));
    }
    #[test]
    fn replica_rejects_malformed_or_conflicting_deltas_before_any_write() {
        let server=redis_fixture::Server::new();let mut connection=replica_connection(&server);
        let good=encode_replica(0,1,&[SessionChange::new("a",None,Some("value"))]).unwrap();
        let mut invalid=vec!["".into(),"R2".into(),"R10:1:1:0:".into(),"R11:1:0:0:".into(),
            "R10:2:0:0:".into(),"R10:1:0:01:1:a-1:0:".into(),"R10:1:0:1:01:a-1:0:".into(),
            "R10:1:0:1:-1:-1:0:".into(),"R10:1:0:1:0:-1:0:".into(),"R10:1:0:1:1:a-2:0:".into(),
            format!("{good}x"),encode_replica(0,1,&[SessionChange::new("a",Some("missing"),Some("value"))]).unwrap(),
            encode_replica(0,1,&[SessionChange::new("a",None,Some("one")),SessionChange::new("a",None,Some("two"))]).unwrap()];
        for end in 0..good.len() {invalid.push(good[..end].to_owned());}
        for payload in invalid {
            assert!(replica(&mut connection,&payload).is_err(),"{payload:?}");
            let count:u64=redis::cmd("EXISTS").arg(&["state","events","bytes","stored"]).query(&mut connection).unwrap();
            assert_eq!(count,0,"malformed/conflicting input must not partially mutate");
        }
    }
    fn script()->String {format!("{}\nlocal input=decode_joint_wire(ARGV[1]); redis.call('SET',KEYS[1],'decoded'); return cjson.encode(input)",include_str!("wire.lua"))}
    #[test]
    fn exact_cas_bytes_roundtrip_including_unicode_empty_and_null() {
        let server=redis_fixture::Server::new();let mut connection=server.raw();
        let input=json!({"op":"commit","old":"{ \"x\" : \"中文\\n\\u0000\" }","new":"", "blocks":[
            {"key":"一","old":null,"new":"\"\\\n\0😀"},{"key":"二","old":"","new":null}],"acquire":[],"release":[]});
        let mut sizes=WireSizes::default();
        let wire=encode(input.clone(),Some(&mut sizes)).unwrap();
        assert_eq!(wire,encode(input.clone(),None).unwrap());
        assert_eq!(sizes.manifest_bytes,input["old"].as_str().unwrap().len());
        assert_eq!(sizes.block_bytes,input["blocks"][0]["new"].as_str().unwrap().len());
        assert_eq!(wire.len(),sizes.header_bytes+sizes.manifest_bytes+sizes.block_bytes+sizes.framing_bytes);
        let raw:String=redis::cmd("EVAL").arg(script()).arg(1).arg("sentinel").arg(&wire).query(&mut connection).unwrap();
        let restored:serde_json::Value=serde_json::from_str(&raw).unwrap();
        for field in ["op","old","new","blocks"] {assert_eq!(restored[field],input[field],"{field}");}
    }
    #[test]
    fn repeated_proofs_roundtrip_without_changing_rows_or_numeric_fields() {
        let server=redis_fixture::Server::new();let mut connection=server.raw();
        let id="0123456789abcdef".repeat(40);
        let row=json!({"id":id,"provider":"worker-endpoint-on-host-0","layout":"shared-component-layout",
            "epoch":"7","generation":"13","slot":"9007199254740993","bytes":"4096","state":"ready"});
        let item=json!({"row":row,"token":"0123456789abcdef0123456789abcdef","staging":"fedcba9876543210fedcba9876543210"});
        let group=json!({"keys":[2,3,4,5],"pages":[[item.clone(),item.clone()]]});
        let input=json!({"op":"commit","old":null,"new":"exact opaque CAS bytes","blocks":[],
            "acquire":[group.clone()],"release":[group.clone()]});
        let mut invalid=input.clone();invalid["acquire"][0]["pages"][0][0]["row"]["id"]=json!(1);
        assert!(encode(invalid,None).is_err(),"native numeric input must not be mistaken for an interned reference");
        let wire=encode(input.clone(),None).unwrap();
        assert!(wire.len()<serde_json::to_string(&input).unwrap().len()/2);
        let raw:String=redis::cmd("EVAL").arg(script()).arg(1).arg("sentinel").arg(wire).query(&mut connection).unwrap();
        let restored:serde_json::Value=serde_json::from_str(&raw).unwrap();
        for field in ["acquire","release"] {assert_eq!(restored[field],input[field]);}
        assert_eq!(restored["new"],input["new"]);
        for bad in [json!(0),json!(-1),json!(1.5),json!(2)] {
            let header=json!({"old":null,"new":null,"blocks":[],"symbols":["one-symbol"],
                "acquire":[{"keys":[2,3,4,5],"pages":[[{"row":{"id":bad}}]]}]});
            let raw=header.to_string();let wire=format!("J2{}:{raw}",raw.len());
            redis::cmd("SET").arg("sentinel").arg("unchanged").query::<()>(&mut connection).unwrap();
            assert!(redis::cmd("EVAL").arg(script()).arg(1).arg("sentinel").arg(wire).query::<String>(&mut connection).is_err());
            assert_eq!(redis::cmd("GET").arg("sentinel").query::<String>(&mut connection).unwrap(),"unchanged");
        }
    }
    #[test]
    fn large_reader_proofs_reduce_bytes_without_changing_exact_slots() {
        let server=redis_fixture::Server::new();let mut connection=server.raw();
        let id="0123456789abcdef".repeat(40);
        let groups=(0..17).map(|group|json!({"keys":[2,3,4,5],"pages":[(0..256).map(|slot|json!({
            "row":{"id":id,"provider":"worker-endpoint-on-host-0","layout":"shared-component-layout",
                "epoch":"7","generation":"13","slot":(9007199254740993u64+group*256+slot).to_string(),
                "bytes":"4096","state":"ready"},
            "token":"0123456789abcdef0123456789abcdef","staging":"fedcba9876543210fedcba9876543210"
        })).collect::<Vec<_>>()]})).collect::<Vec<_>>();
        let input=json!({"op":"commit","old":null,"new":null,"blocks":[],"release":[],"acquire":groups});
        let mut expanded=input.clone();expanded["symbols"]=json!([]);
        let header=expanded.to_string();let expanded_wire=format!("J2{}:{header}",header.len());
        let wire=encode(input,None).unwrap();
        assert!(wire.len()*2<expanded_wire.len());
        let script=format!("{}\nlocal input=decode_joint_wire(ARGV[1]); local count=0; for _,g in ipairs(input.acquire) do for _,p in ipairs(g.pages) do for _,item in ipairs(p) do assert(type(item.row.slot)=='string' and #item.row.slot==16); assert(#item.row.id==640); count=count+1 end end end; return count",include_str!("wire.lua"));
        for payload in [&expanded_wire,&wire] {
            assert_eq!(redis::cmd("EVAL").arg(&script).arg(0).arg(payload).query::<usize>(&mut connection).unwrap(),4352);
        }
        eprintln!("4352 reader rows: proof wire bytes {} -> {}; exact slots stay strings; no production latency claim",expanded_wire.len(),wire.len());
    }
    #[test]
    fn malformed_frames_never_reach_mutation() {
        let server=redis_fixture::Server::new();let mut connection=server.raw();
        let wire=encode(json!({"old":null,"new":"中文","blocks":[{"key":"b","old":"prior","new":"new"}]}),None).unwrap();
        redis::cmd("SET").arg("sentinel").arg("unchanged").query::<()>(&mut connection).unwrap();
        let script=script();
        let mut invalid=(0..wire.len()).map(|end|wire.as_bytes()[..end].to_vec()).collect::<Vec<_>>();
        invalid.extend([b"J201:{}".to_vec(),b"J2-1:x".to_vec(),b"J2999999999:x".to_vec(),b"J2x:x".to_vec(),format!("{wire}x").into_bytes()]);
        for marker in [json!(false),json!(1),json!("raw")] {
            let header=json!({"old":marker,"new":null,"blocks":[]}).to_string();
            invalid.push(format!("J2{}:{header}",header.len()).into_bytes());
        }
        for payload in invalid {
            assert!(redis::cmd("EVAL").arg(&script).arg(1).arg("sentinel").arg(payload).query::<String>(&mut connection).is_err());
            assert_eq!(redis::cmd("GET").arg("sentinel").query::<String>(&mut connection).unwrap(),"unchanged");
        }
        assert!(encode(json!({"old":false,"new":null,"blocks":[]}),None).is_err());
    }
}
