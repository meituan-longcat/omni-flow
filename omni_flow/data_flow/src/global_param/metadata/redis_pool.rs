//! Fair bounded Redis sockets with owned native IO and exact reply accounting.
use crate::types::{DataFlowError,Result};
#[cfg(test)]
use omni_native_runtime::io;
#[cfg(test)]
use parking_lot::Mutex;
use std::{sync::{Arc,OnceLock},time::{Duration,Instant}};
use super::MAX_PIPELINE_BYTES;
pub(super) fn strict_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::descriptor_codec::strict()))
}
pub(super) fn directory_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::descriptor_codec::directory()))
}
pub(super) fn directory_query_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::descriptor_codec::query()))
}
pub(super) fn directory_query_legacy_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::descriptor_codec::query_legacy()))
}
pub(super) fn group_directory_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::descriptor_codec::group_directory()))
}
pub(super) fn group_directory_query_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::descriptor_codec::group_query()))
}
pub(super) fn group_cleanup_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::descriptor_codec::group_cleanup()))
}
pub(super) fn registry_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(include_str!("registry.lua")))
}
pub(super) fn domain_heartbeat_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| {
        let source = format!(
            "local function strict(KEYS,ARGV)\n{}\nend\nlocal function registry(KEYS,ARGV)\n{}\nend\n{}",
            super::descriptor_codec::strict(),
            include_str!("registry.lua"),
            r#"
local input=cjson.decode(ARGV[1])
input.mm.validate_only=true;registry({KEYS[1]},{'heartbeat',cjson.encode(input.mm)})
input.heartbeat.validate_only=true
for i=2,#KEYS,2 do strict({KEYS[i],KEYS[i+1]},{'heartbeat',cjson.encode(input.heartbeat)}) end
input.mm.validate_only=false;registry({KEYS[1]},{'heartbeat',cjson.encode(input.mm)})
input.heartbeat.validate_only=false
for i=2,#KEYS,2 do strict({KEYS[i],KEYS[i+1]},{'heartbeat',cjson.encode(input.heartbeat)}) end
return 'ok'
"#
        );
        redis::Script::new(&source)
    })
}
pub(super) fn typed_layouts_register_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(super::typed_layouts::REGISTER))
}
pub(super) fn session_replica_read_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(
        "local r=redis.call('GET',KEYS[1]) or '0'; if r==ARGV[1] then return {r,false} end; return {r,redis.call('HGETALL',KEYS[2])}"
    ))
}
pub(super) fn session_replicate_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(include_str!("session_publication/replicate.lua")))
}
pub(super) fn session_announce_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(include_str!("session_publication/announce.lua")))
}
pub(super) fn session_read_state_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(include_str!("session_publication/read_state.lua")))
}
pub(super) fn session_read_document_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(
        "if redis.call('PTTL',KEYS[1])>=0 then error('expiring session metadata') end return redis.call('GET',KEYS[1])"
    ))
}
pub(super) fn checkpoint_prune_retired_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(r#"
local raw = redis.call('GET', KEYS[1])
if not raw then return 0 end
local ok, doc = pcall(cjson.decode, raw)
if not ok or type(doc) ~= 'table' or doc.retired ~= true then return 0 end
redis.call('DEL', KEYS[1], KEYS[2], KEYS[3], KEYS[4], KEYS[5], KEYS[6], KEYS[7])
return 1
"#))
}
pub(super) fn joint_session_script_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let source = super::descriptor_codec::strict();
        let marker = "local joint_prevalidated = false";
        let keys_marker = "local joint_keys_prevalidated = false";
        let input_marker = "local input = decode(ARGV[2])";
        let config_marker = "local configuration_cache = nil";
        let ledger_marker = "local reader_preflight_ledgers = nil";
        let provider_marker = "local provider_records = {}";
        let shapes_marker = "local lease_shapes = {entries={}, size=0}";
        let gpage_marker = "local gpage_hash_cache = {}";
        let rgroup_marker = "local rgroup_spec_cache = {}";
        let page_id_marker = "local page_identity_cache = {}";
        let short_id_marker = "local replica_short_id_cache = {}";
        let decoded_id_marker = "local decoded_replica_ids, decoded_replica_id_count = {}, 0";
        assert_eq!(source.matches(shapes_marker).count(), 1, "joint lease spelling cache marker");
        assert_eq!(source.matches(provider_marker).count(), 1, "joint provider record marker");
        assert_eq!(source.matches(ledger_marker).count(), 1, "joint read-only ledger marker");
        assert_eq!(source.matches(config_marker).count(), 1, "joint configuration cache marker");
        assert_eq!(source.matches(gpage_marker).count(), 1, "joint gpage cache marker");
        assert_eq!(source.matches(rgroup_marker).count(), 1, "joint rgroup cache marker");
        assert_eq!(source.matches(page_id_marker).count(), 1, "joint page identity cache marker");
        assert_eq!(source.matches(short_id_marker).count(), 1, "joint replica short id cache marker");
        assert_eq!(source.matches(decoded_id_marker).count(), 1, "joint decoded replica id cache marker");
        assert_eq!(source.matches(marker).count(), 1, "joint validator trust marker");
        assert_eq!(source.matches(keys_marker).count(), 1, "joint key validator trust marker");
        assert_eq!(source.matches(input_marker).count(), 1, "joint decoded input marker");
        let nested = source
            .replacen(marker, "local joint_prevalidated = apply_validated", 1)
            .replacen(keys_marker, "local joint_keys_prevalidated = keys_validated", 1)
            .replacen(input_marker, "local input = decoded_input or decode(ARGV[2])", 1)
            .replacen(config_marker, "local configuration_cache = validated_configurations", 1)
            .replacen(ledger_marker, "local reader_preflight_ledgers = read_only_ledgers", 1)
            .replacen(provider_marker, "local provider_records = validated_providers", 1)
            .replacen(shapes_marker, "local lease_shapes = shared_lease_shapes", 1)
            .replacen(gpage_marker, "local gpage_hash_cache = shared_gpage_hashes", 1)
            .replacen(rgroup_marker, "local rgroup_spec_cache = shared_rgroup_specs", 1)
            .replacen(page_id_marker, "local page_identity_cache = shared_page_identities", 1)
            .replacen(short_id_marker, "local replica_short_id_cache = shared_replica_short_ids", 1)
            .replacen(decoded_id_marker, "local decoded_replica_ids, decoded_replica_id_count = shared_decoded_replica_ids, 0", 1);
        format!(
            "local validated_configurations = {{}}\nlocal validated_providers = {{}}\nlocal shared_lease_shapes = {{entries={{}},size=0}}\nlocal shared_gpage_hashes = {{}}\nlocal shared_rgroup_specs = {{}}\nlocal shared_page_identities = {{}}\nlocal shared_replica_short_ids = {{}}\nlocal shared_decoded_replica_ids = {{}}\nlocal function strict(KEYS, ARGV, apply_validated, keys_validated, decoded_input, read_only_ledgers)\n{nested}\nend\n{}\n{}",
            include_str!("session_publication/wire.lua"),
            include_str!("session_publication/command.lua")
        )
    })
}
pub(super) fn joint_session_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| redis::Script::new(joint_session_script_source()))
}
pub(super) fn joint_session_chunked_script() -> &'static redis::Script {
    static SCRIPT: OnceLock<redis::Script> = OnceLock::new();
    SCRIPT.get_or_init(|| {
        let fragment_bytes = crate::global_param::limits::METADATA_FRAGMENT_BYTES;
        let max_fragments = super::MAX_ATOMIC_COMMAND_BYTES / fragment_bytes;
        let wrapped = format!(
            r#"
local count=tonumber(ARGV[2])
if not count or count<1 or count>{max_fragments} then error('joint ingress count') end
local fragments={{}}
for i=#KEYS-count+1,#KEYS do
    local value=redis.call('GET',KEYS[i])
    if not value or #value>{fragment_bytes} then error('joint ingress missing fragment') end
    fragments[#fragments+1]=value
end
for i=1,count do redis.call('DEL',KEYS[#KEYS]); table.remove(KEYS) end
ARGV[2]=table.concat(fragments)
{}
"#,
            joint_session_script_source()
        );
        redis::Script::new(&wrapped)
    })
}

async fn load_cached_scripts<C: redis::aio::ConnectionLike>(connection: &mut C) -> redis::RedisResult<()> {
    for script in [
        strict_script(),
        directory_script(),
        directory_query_script(),
        directory_query_legacy_script(),
        group_directory_script(),
        group_directory_query_script(),
        group_cleanup_script(),
        registry_script(),
        domain_heartbeat_script(),
        typed_layouts_register_script(),
        session_announce_script(),
        session_read_state_script(),
        session_read_document_script(),
        session_replica_read_script(),
        session_replicate_script(),
        checkpoint_prune_retired_script(),
        joint_session_script(),
        joint_session_chunked_script(),
    ] {
        script.prepare_invoke().load_async(connection).await?;
    }
    Ok(())
}

fn is_noscript(value: &redis::Value) -> bool {
    matches!(value, redis::Value::ServerError(error) if error.code() == "NOSCRIPT")
}

// Batched Lua acknowledgements keep errors inside the row array. Connection
// role changes must still invalidate the socket without replaying mutations.
fn role_changed(value:&redis::Value)->bool {
    match value {
        redis::Value::ServerError(error)=>matches!(error.code(),"READONLY"|"MASTERDOWN"),
        redis::Value::Array(rows)=>rows.iter().any(role_changed),
        _=>false,
    }
}

/// Exact RESP2 request bytes without materializing and discarding each payload.
/// Cursor-bearing iterator commands are uncommon here; use redis's encoder for
/// their opaque cursor value rather than guessing its representation.
pub(super) fn command_bytes(command:&redis::Cmd)->usize {
    omni_redis_connection::packed_command_len(command)
}
pub(super) fn command_batch_counts(commands:&[redis::Cmd],max_bytes:usize,max_single_bytes:usize)->Result<Vec<usize>> {
    if commands.is_empty() || commands.len()>256 {return Err(DataFlowError::Invalid("metadata command count".into()));}
    if max_single_bytes<max_bytes {return Err(DataFlowError::Invalid("metadata command byte budget".into()));}
    let mut batches=Vec::new();let mut bytes=0;let mut count=0;
    for command in commands {
        let size=command_bytes(command);
        if size>max_single_bytes {return Err(DataFlowError::Invalid(format!("metadata command byte budget: packed={size} limit={max_single_bytes}")));}
        if size>max_bytes {if count!=0 {batches.push(count);bytes=0;count=0;}batches.push(1);continue;}
        if size>max_bytes-bytes {batches.push(count);bytes=0;count=0;}
        bytes+=size;count+=1;
    }
    if count!=0 {batches.push(count);}Ok(batches)
}
pub(super) struct ConnectionPool { sdk:Arc<omni_redis_connection::Pool> }
impl ConnectionPool {
    pub(super) fn new(url:&str,connections:usize,timeout:Duration)->Result<Arc<Self>> {
        if connections==0 || connections>64 || timeout.is_zero() {return Err(DataFlowError::Invalid("invalid Redis pool/timeout".into()));}
        Ok(Arc::new(Self {sdk:omni_redis_connection::Pool::new(url,connections,timeout)
            .map_err(|e|DataFlowError::Metadata(e.to_string()))?}))
    }
    pub(super) async fn run(self:&Arc<Self>, commands: Vec<redis::Cmd>, max_single_bytes: usize) -> Result<Vec<redis::Value>> {
        // Validate all commands before admitting any mutation. Each command is
        // atomic; transport uncertainty must never replay a partially run batch.
        let batches = command_batch_counts(&commands, MAX_PIPELINE_BYTES, max_single_bytes)?;
        let count = commands.len();
        let mut command_iter = commands.into_iter();
        let pipelines = batches.into_iter().map(|count| {
            let mut pipeline = redis::pipe();
            for command in command_iter.by_ref().take(count) { pipeline.add_command(command); }
            (pipeline, count)
        }).collect::<Vec<_>>();
        let sdk=self.sdk.clone();
        let started=Instant::now();
        self.sdk.execute(move |connection,fresh| Box::pin(async move {
                if fresh {
                    let policy: Vec<String> = redis::cmd("CONFIG").arg("GET").arg("maxmemory-policy").query_async(connection).await?;
                    if policy.as_slice() != ["maxmemory-policy", "noeviction"] {
                        return Err(redis::RedisError::from((redis::ErrorKind::InvalidClientConfig,
                            "strict metadata requires maxmemory-policy=noeviction")));
                    }
                    load_cached_scripts(connection).await?;
                }
                let mut responses = Vec::with_capacity(count);
                for (pipeline, count) in pipelines {
                    // Unlike query_async, this primitive retains each ServerError.
                    let mut batch = connection.send_packed_commands(&pipeline, 0, count).await?;
                    if batch.len() != count { return Err(redis::RedisError::from((redis::ErrorKind::TypeError,"metadata reply coverage"))); }
                    if batch.iter().all(is_noscript) {
                        load_cached_scripts(connection).await?;
                        batch = connection.send_packed_commands(&pipeline, 0, count).await?;
                        if batch.len() != count { return Err(redis::RedisError::from((redis::ErrorKind::TypeError,"metadata retry reply coverage"))); }
                    }
                    // Packed replies retain server errors; role changes must also retire the pool.
                    if batch.iter().any(role_changed) {
                        sdk.invalidate();
                    }
                    responses.extend(batch);
                }
                Ok::<_,redis::RedisError>(responses)
        })).await.map_err(|error|match error {
            omni_redis_connection::PoolError::Admission(message)=>DataFlowError::Busy(message.into()),
            omni_redis_connection::PoolError::Redis(error)=>DataFlowError::Metadata(format!("Redis operation failed after {} ms ({count} commands): {error}",started.elapsed().as_millis())),
        })
    }
}

#[cfg(test)]
#[path="../../../tests/support/redis.rs"]
pub(super) mod redis_fixture;
#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::task::block_on;
    use std::{future::Future,task::{Context,Waker},sync::mpsc};
    fn ping()->redis::Cmd {redis::cmd("PING")}
    struct Held(Option<omni_native_runtime::promise::Resolver<()>>);
    impl Drop for Held {fn drop(&mut self) {self.0.take().unwrap().resolve(());}}
    fn acquire(pool:&Arc<ConnectionPool>)->Held {
        let (release,wait)=omni_native_runtime::promise::promise();let (entered,entry)=mpsc::channel();
        let sdk=pool.sdk.clone();
        io::submit(async move {sdk.execute(move |_,_|Box::pin(async move {entered.send(()).unwrap();wait.await;Ok(())})).await.unwrap();}).unwrap();
        entry.recv_timeout(Duration::from_secs(2)).unwrap();Held(Some(release))
    }
    fn drained(pool:&Arc<ConnectionPool>,expected:usize) {
        let end=Instant::now()+Duration::from_secs(2);
        while pool.sdk.available_permits()!=expected {assert!(Instant::now()<end);std::thread::yield_now();}
    }
    #[test]
    fn command_byte_accounting_matches_encoder_and_batch_limits() {
        for length in [0,1,9,10,99,100,999,1000,9999,10000] {
            let mut command=redis::cmd("SET");command.arg("key").arg(vec![b'x';length]);
            assert_eq!(command_bytes(&command),command.get_packed_command().len());
        }
        let commands=vec![ping(),ping(),ping()];let size=command_bytes(&commands[0]);
        assert_eq!(command_batch_counts(&commands,size*2,size*2).unwrap(),vec![2,1]);
        let mut large=redis::cmd("SET");large.arg("k").arg(vec![0u8;100]);
        assert_eq!(command_batch_counts(&[ping(),large.clone(),ping()],40,200).unwrap(),vec![1,1,1]);
        assert!(command_batch_counts(&[ping(),large],40,40).is_err());
        assert!(command_batch_counts(&[],40,40).is_err());
        assert!(command_batch_counts(&vec![ping();257],1024,1024).is_err());
    }
    #[test]
    fn oversized_later_command_rejects_before_any_mutation() {
        let server=redis_fixture::Server::new();
        let pool=ConnectionPool::new(&server.url,1,Duration::from_secs(1)).unwrap();
        let mut mutation=redis::cmd("INCR");mutation.arg("must-remain-absent");
        let mut oversized=redis::cmd("SET");oversized.arg("too-large").arg(vec![b'x';MAX_PIPELINE_BYTES]);
        assert!(block_on(pool.run(vec![mutation,oversized],MAX_PIPELINE_BYTES)).is_err());
        assert_eq!(redis::cmd("EXISTS").arg("must-remain-absent").query::<i64>(&mut server.raw()).unwrap(),0);

    }
    #[test]
    fn idle_slot_is_reused_while_an_unrelated_connection_is_held() {
        let server=redis_fixture::Server::new();let pool=ConnectionPool::new(&server.url,2,Duration::from_secs(1)).unwrap();
        let held=acquire(&pool);
        let start=Instant::now();
        for _ in 0..16 {assert_eq!(block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap(),vec![redis::Value::SimpleString("PONG".into())]);}
        assert_eq!(pool.sdk.available_permits(),1);
        eprintln!("idle reuse 16 Redis PINGs with other slot held: {:?}",start.elapsed());
        drop(held);drained(&pool,2);
    }
    #[test]
    fn nested_role_error_invalidates_connection_without_replaying_mutation() {
        let server=redis_fixture::Server::new();let pool=ConnectionPool::new(&server.url,1,Duration::from_secs(1)).unwrap();
        block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
        let before=pool.sdk.generation();
        let mut command=redis::cmd("EVAL");
        command.arg("redis.call('INCR',KEYS[1]); return {'ok',redis.error_reply('READONLY injected role change')}").arg(1).arg("count");
        let replies=block_on(pool.run(vec![command],MAX_PIPELINE_BYTES)).unwrap();
        assert!(role_changed(&replies[0]));assert_ne!(pool.sdk.generation(),before);
        assert!(matches!(&replies[0],redis::Value::Array(rows) if rows[0]==redis::Value::SimpleString("ok".into()) || rows[0]==redis::Value::BulkString(b"ok".to_vec())));
        assert_eq!(redis::cmd("GET").arg("count").query::<i64>(&mut server.raw()).unwrap(),1);
        block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
        assert_eq!(redis::cmd("GET").arg("count").query::<i64>(&mut server.raw()).unwrap(),1);
    }
    #[test]
    fn server_errors_remain_per_command_and_mixed_noscript_never_replays_mutation() {
        let server=redis_fixture::Server::new();let pool=ConnectionPool::new(&server.url,1,Duration::from_secs(1)).unwrap();
        block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
        let mut missing=redis::cmd("EVALSHA");missing.arg("0000000000000000000000000000000000000000").arg(0);
        let mut increment=redis::cmd("INCR");increment.arg("count");
        let values=block_on(pool.run(vec![increment,missing,ping()],MAX_PIPELINE_BYTES)).unwrap();
        assert_eq!(values[0],redis::Value::Int(1));assert!(is_noscript(&values[1]));assert_eq!(values[2],redis::Value::SimpleString("PONG".into()));
        let count:i64=redis::cmd("GET").arg("count").query(&mut server.raw()).unwrap();assert_eq!(count,1);
        // All NOSCRIPT safely reloads the exact script. Invalid operation then
        // returns its real per-command error, proving a second execution.
        redis::cmd("SCRIPT").arg("FLUSH").query::<()>(&mut server.raw()).unwrap();
        let mut strict=redis::cmd("EVALSHA");strict.arg(strict_script().get_hash()).arg(0).arg("unknown").arg("{}");
        let values=block_on(pool.run(vec![strict],MAX_PIPELINE_BYTES)).unwrap();
        assert!(matches!(&values[0],redis::Value::ServerError(_)));assert!(!is_noscript(&values[0]));
    }
    #[test]
    fn dropping_observer_keeps_real_io_and_connection_admission_owned() {
        let server=redis_fixture::Server::new();let pool=ConnectionPool::new(&server.url,1,Duration::from_secs(2)).unwrap();
        block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
        let mut blocked=redis::cmd("BLPOP");blocked.arg("never-produced").arg(0.2);
        let commands=vec![blocked];let mut observer=Box::pin(pool.run(commands,MAX_PIPELINE_BYTES));
        assert!(observer.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
        let deadline=Instant::now()+Duration::from_secs(1);
        while pool.sdk.available_permits()!=0 {assert!(Instant::now()<deadline);std::thread::yield_now();}
        drop(observer);
        let started=Instant::now();block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
        assert!(started.elapsed()>=Duration::from_millis(100));assert_eq!(pool.sdk.available_permits(),1);
    }
    #[test]
    fn command_timeout_discards_connection_without_retrying_ambiguous_mutation() {
        let server=redis_fixture::Server::new();let pool=ConnectionPool::new(&server.url,1,Duration::from_millis(50)).unwrap();
        block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
        let mut command=redis::cmd("EVAL");command.arg("redis.call('INCR',KEYS[1]); local t=redis.call('TIME'); local now=t[1]*1000000+t[2]; repeat t=redis.call('TIME') until t[1]*1000000+t[2]-now>180000; return 1").arg(1).arg("ambiguous");
        assert!(block_on(pool.run(vec![command],MAX_PIPELINE_BYTES)).is_err());

        let value:i64=redis::cmd("GET").arg("ambiguous").query(&mut server.raw()).unwrap();assert_eq!(value,1);
        block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
    }
    #[test]
    #[ignore = "reproducible local benchmark; run explicitly with --ignored --nocapture"]
    fn benchmark_idle_admission_and_payload_preparation() {
        use std::hint::black_box;
        let server=redis_fixture::Server::new();
        let pool=ConnectionPool::new(&server.url,2,Duration::from_secs(1)).unwrap();
        block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap();
        let baseline=Arc::new(Mutex::new(server.raw()));
        let mut old=Vec::new();let mut new=Vec::new();
        for round in 0..12 {
            // Controlled head-of-line workload: round-robin chooses a busy
            // connection although another connection is idle. Same 40 ms hold.
            for candidate in if round%2==0 {[false,true]} else {[true,false]} {
                let (tx,rx)=mpsc::channel();
                if candidate {
                    let held=acquire(&pool);
                    let owner=std::thread::spawn(move || {tx.send(()).unwrap();std::thread::sleep(Duration::from_millis(40));drop(held);});
                    rx.recv().unwrap();let start=Instant::now();
                    black_box(block_on(pool.run(vec![ping()],MAX_PIPELINE_BYTES)).unwrap());new.push(start.elapsed().as_secs_f64()*1000.0);owner.join().unwrap();
                } else {
                    let connection=baseline.clone();
                    let owner=std::thread::spawn(move || {let held=connection.lock();tx.send(()).unwrap();std::thread::sleep(Duration::from_millis(40));drop(held);});
                    rx.recv().unwrap();let start=Instant::now();
                    black_box(redis::cmd("PING").query::<String>(&mut *baseline.lock()).unwrap());old.push(start.elapsed().as_secs_f64()*1000.0);owner.join().unwrap();
                }
            }
        }
        let commands=(0..64).map(|i| {let mut c=redis::cmd("SET");c.arg(format!("payload:{i}")).arg(vec![b'x';64*1024]);c}).collect::<Vec<_>>();
        let mut old_pack=Vec::new();let mut new_pack=Vec::new();
        for round in 0..40 {
            for candidate in if round%2==0 {[false,true]} else {[true,false]} {
                // Both paths receive an already-built owned command vector.
                let commands=commands.clone();
                let start=Instant::now();
                if candidate {
                    let counts=command_batch_counts(&commands,MAX_PIPELINE_BYTES,MAX_PIPELINE_BYTES).unwrap();let mut iter=commands.into_iter();
                    for count in counts {let mut p=redis::pipe();for c in iter.by_ref().take(count) {p.add_command(c);}black_box(p.get_packed_pipeline());}
                    new_pack.push(start.elapsed().as_secs_f64()*1000.0);
                } else {
                    let mut packed=Vec::new();for c in &commands {packed.extend_from_slice(&c.get_packed_command());}black_box(packed);
                    old_pack.push(start.elapsed().as_secs_f64()*1000.0);
                }
            }
        }
        fn median(values:&mut [f64])->f64 {values.sort_by(f64::total_cmp);values[values.len()/2]}
        eprintln!("controlled 40ms busy-slot PING n=12 AB/BA: old_roundrobin_median_ms={:.6} native_idle_median_ms={:.6}",median(&mut old),median(&mut new));
        eprintln!("4MiB 64-command full preparation n=40 AB/BA: old_pack_median_ms={:.6} native_size_move_pack_median_ms={:.6}",median(&mut old_pack),median(&mut new_pack));
    }
}
