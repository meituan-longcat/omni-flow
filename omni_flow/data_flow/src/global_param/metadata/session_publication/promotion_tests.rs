//! Real Redis regressions through the production joint command builder.
use super::*;
#[path="../../../../tests/support/redis.rs"]
mod redis_fixture;
const TOKEN:&str="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const OTHER:&str="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const OLD:&str="cccccccccccccccccccccccccccccccc";
struct Fixture {server:redis_fixture::Server,meta:RedisMetadata,group:LeaseGroup}
impl Fixture {
    fn new()->Self {
        let server=redis_fixture::Server::new();
        let meta=RedisMetadata::new(&server.url,"promotion",1,Duration::from_millis(500)).unwrap();
        meta.enable_strict_for_testing();
        let mut c=server.raw();
        redis::cmd("SET").arg("config").arg(json!({"layouts":["full"],"groups":[["full"]]}).to_string()).query::<()>(&mut c).unwrap();
        redis::cmd("HSET").arg("live").arg("provider").arg(json!({"epoch":"1","expires":9007199254740991u64}).to_string()).query::<()>(&mut c).unwrap();
        let mut group=LeaseGroup {keys:vec!["config".into(),"live".into()],pages:vec![]};
        for i in 0..3 {
            let (page,lock)=(format!("page{i}"),format!("lock{i}"));
            group.keys.extend([page.clone(),lock.clone()]);let mut rows=vec![];
            for rank in 0..2 {
                let id=format!("{:032x}",i*2+rank+1);
                let row=json!({"id":id,"provider":"provider","layout":"full","epoch":"1","generation":"1","bytes":"128","state":"ready","slot":(i*2+rank).to_string()});
                redis::cmd("HSET").arg(&page).arg("__ledger").arg("1").arg(&id).arg(serde_json::from_value::<PublishedReplica>(row.clone()).unwrap().encode_stored().unwrap()).query::<()>(&mut c).unwrap();
                redis::cmd("HSET").arg(&lock).arg("__schema").arg("1").arg(format!("staging:{id}")).arg(TOKEN).query::<()>(&mut c).unwrap();
                rows.push(json!({"row":row,"token":TOKEN,"staging":TOKEN}));
            }
            group.pages.push(rows);
        }
        Self {server,meta,group}
    }
    fn group(&self,token:&str)->LeaseGroup {
        LeaseGroup {keys:self.group.keys.clone(),pages:self.group.pages.iter().map(|rows|rows.iter().map(|r| {let mut r=r.clone();r["token"]=json!(token);r}).collect()).collect()}
    }
    fn independent_groups(&self,count:usize)->Vec<LeaseGroup> {
        let mut connection=self.server.raw();
        (0..count).map(|index| {
            let mut group=self.group(TOKEN);
            for key in group.keys.iter_mut().skip(2) {
                let raw:Vec<u8>=redis::cmd("DUMP").arg(key.as_str()).query(&mut connection).unwrap();
                *key=format!("batch{index}:{key}");
                redis::cmd("RESTORE").arg(key.as_str()).arg(0).arg(raw).arg("REPLACE")
                    .query::<()>(&mut connection).unwrap();
            }
            group
        }).collect()
    }
    fn held(&self,token:&str) {
        for (i,rows) in self.group.pages.iter().enumerate() {for row in rows {
            redis::cmd("HSET").arg(format!("lock{i}")).arg(format!("{}@{token}",row["row"]["id"].as_str().unwrap())).arg("held").query::<()>(&mut self.server.raw()).unwrap();
        }}
    }
    fn state(&self)->BTreeMap<String,Vec<u8>> {
        let mut c=self.server.raw();let keys:Vec<String>=redis::cmd("KEYS").arg("*").query(&mut c).unwrap();
        keys.into_iter().map(|k|{let bytes=redis::cmd("DUMP").arg(&k).query(&mut c).unwrap();(k,bytes)}).collect()
    }
    async fn commit(&self,acquire:&[LeaseGroup],release:&[LeaseGroup],promoted:&[LeaseGroup])->Result<String> {
        self.meta.publish_ready_pages(promoted).await?;
        self.meta.session_command("session","commit",None,Some("{}"),SessionEffects {acquire,release,..Default::default()}).await
    }
    fn assert_locks(&self,tokens:&[&str]) {
        for (i,rows) in self.group.pages.iter().enumerate() {
            let actual:BTreeMap<String,String>=redis::cmd("HGETALL").arg(format!("lock{i}")).query(&mut self.server.raw()).unwrap();
            let mut expected=BTreeMap::from([("__schema".into(),"1".into())]);
            for token in tokens {for row in rows {expected.insert(format!("{}@{token}",row["row"]["id"].as_str().unwrap()),"held".into());}}
            assert_eq!(actual,expected);
        }
    }
}
#[test]
fn promotion_preserves_regular_readers_and_releases_old_readers() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();f.held(OLD);
    f.commit(&[f.group(OTHER)],&[f.group(OLD)],&[f.group(TOKEN)]).await.unwrap();
    f.assert_locks(&[OTHER]);
    let before=f.state();assert!(f.commit(&[],&[],&[f.group(TOKEN)]).await.is_err());assert_eq!(f.state(),before,"lost reply retry must not mutate a changed CAS");
}) }
#[test]
fn preparation_does_not_consume_a_later_reader_token() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    f.commit(&[f.group(TOKEN),f.group(OTHER)],&[],&[f.group(TOKEN)]).await.unwrap();
    f.assert_locks(&[TOKEN,OTHER]);
}) }
#[test]
fn duplicate_promoted_groups_do_not_create_reader_ownership() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();f.held(OTHER);
    f.commit(&[],&[],&[f.group(TOKEN),f.group(TOKEN)]).await.unwrap();f.assert_locks(&[OTHER]);
}) }
#[test]
fn failures_preserve_session_visibility_and_existing_readers() { omni_native_runtime::task::block_on(async {
    for fault in ["ledger","schema_missing","schema_invalid","ledger_missing","ledger_type","missing","nonce","missing_proof","row","generation","provider","provider_epoch","expiring","partial_release"] {
        let f=Fixture::new();let mut c=f.server.raw();let mut promoted=f.group(TOKEN);let mut release=vec![];
        let id=promoted.pages[2][1]["row"]["id"].as_str().unwrap().to_owned();
        match fault {
            "schema_missing"=>{redis::cmd("HDEL").arg("lock2").arg("__schema").query::<()>(&mut c).unwrap();},
            "schema_invalid"=>{redis::cmd("HSET").arg("lock2").arg("__schema").arg("2").query::<()>(&mut c).unwrap();},
            "ledger_missing"=>{redis::cmd("DEL").arg("lock2").query::<()>(&mut c).unwrap();},
            "ledger_type"=>{redis::cmd("SET").arg("lock2").arg("invalid").query::<()>(&mut c).unwrap();},
            "ledger"=>{redis::cmd("HSET").arg("lock2").arg("corrupt").arg("held").query::<()>(&mut c).unwrap();},
            "missing"=>{redis::cmd("HDEL").arg("page2").arg(&id).query::<()>(&mut c).unwrap();},
            "missing_proof"=>{promoted.pages[2][1].as_object_mut().unwrap().remove("staging");},
            "nonce"=>{promoted.pages[2][1]["staging"]=json!(OTHER);},
            "row"=>{promoted.pages[2][1]["row"]["extra"]=json!(1);},
            "generation"=>{promoted.pages[2][1]["row"]["generation"]=json!("2");},
            "provider"=>{redis::cmd("HSET").arg("live").arg("provider").arg(r#"{"epoch":"1","expires":0}"#).query::<()>(&mut c).unwrap();},
            "provider_epoch"=>{redis::cmd("HSET").arg("live").arg("provider").arg(r#"{"epoch":"2","expires":9007199254740991}"#).query::<()>(&mut c).unwrap();},
            "expiring"=>{redis::cmd("PEXPIRE").arg("lock2").arg(60000).query::<()>(&mut c).unwrap();},
            "partial_release"=>{redis::cmd("HSET").arg("lock2").arg(format!("{id}@{OLD}")).arg("held").query::<()>(&mut c).unwrap();release.push(f.group(OLD));},
            _=>unreachable!()}
        let before=f.state();assert!(f.commit(&[f.group(OTHER)],&release,&[promoted]).await.is_err(),"{fault}");if fault=="partial_release" {
            assert!(f.meta.read_session_document("session").await.unwrap().is_none());
            for i in 0..3 {
                let keys:Vec<String>=redis::cmd("HKEYS").arg(format!("lock{i}")).query(&mut c).unwrap();
                assert!(!keys.iter().any(|key|key.ends_with(OTHER)),"failed commit cannot acquire new session leases");
                assert_eq!(keys.iter().filter(|key|key.ends_with(OLD)).count(),usize::from(i==2));
            }
        } else {assert_eq!(f.state(),before,"{fault}");}
    }
}) }

#[test]
fn provider_records_are_isolated_by_liveness_key_and_provider() { omni_native_runtime::task::block_on(async {
    for fault in ["key_expired","key_corrupt","other_provider","epoch"] {
        let f=Fixture::new();let mut later=f.group(TOKEN);let mut c=f.server.raw();
        match fault {
            "key_expired"|"key_corrupt"=> {
                later.keys[1]="other-live".into();
                let raw=if fault=="key_corrupt" {"invalid"} else {r#"{"epoch":"1","expires":0}"#};
                redis::cmd("HSET").arg("other-live").arg("provider").arg(raw).query::<()>(&mut c).unwrap();
            },
            "other_provider"|"epoch"=> {
                // Prime the common record with earlier rows, then encounter a
                // different provider or expected epoch on the final descriptor.
                let row=&mut later.pages[2][1]["row"];
                if fault=="other_provider" {
                    row["provider"]=json!("other");
                    redis::cmd("HSET").arg("live").arg("other").arg(r#"{"epoch":"1","expires":0}"#).query::<()>(&mut c).unwrap();
                } else {row["epoch"]=json!("2");}
                redis::cmd("HSET").arg("page2").arg(row["id"].as_str().unwrap()).arg(serde_json::from_value::<PublishedReplica>(row.clone()).unwrap().encode_stored().unwrap()).query::<()>(&mut c).unwrap();
            },
            _=>unreachable!()}
        let groups=if fault.starts_with("key_") {vec![f.group(TOKEN),later]} else {vec![later]};
        let before=f.state();assert!(f.commit(&[],&[],&groups).await.is_err(),"{fault}");
        assert!(f.meta.read_session_document("session").await.unwrap().is_none());
        if fault.starts_with("key_") {f.assert_locks(&[]);} else {assert_eq!(f.state(),before,"{fault}");}
    }
}) }
#[test]
fn provider_records_never_survive_the_atomic_command() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();f.commit(&[],&[],&[f.group(TOKEN)]).await.unwrap();
    let mut c=f.server.raw();redis::cmd("DEL").arg("session").query::<()>(&mut c).unwrap();
    for (i,rows) in f.group.pages.iter().enumerate() {for row in rows {
        redis::cmd("HSET").arg(format!("lock{i}")).arg(format!("staging:{}",row["row"]["id"].as_str().unwrap())).arg(TOKEN).query::<()>(&mut c).unwrap();
    }}
    redis::cmd("HSET").arg("live").arg("provider").arg(r#"{"epoch":"1","expires":0}"#).query::<()>(&mut c).unwrap();
    let before=f.state();assert!(f.commit(&[],&[],&[f.group(TOKEN)]).await.is_err());assert_eq!(f.state(),before);
}) }

#[test]
fn current_state_uses_deltas_without_checkpoint_documents() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    let changes=vec![SessionChange::new(&("block"),None,Some(&("first")))];
    f.meta.session_command("session","commit",None,Some("one"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    let first=f.meta.read_session_state("session").await.unwrap();
    assert_eq!(first.header.as_deref(),Some("one"));assert_eq!(&*first.objects["block"],"first");
    let changes=vec![SessionChange::new(&("tail"),None,Some(&("second")))];
    f.meta.session_command("session","commit",Some("one"),Some("two"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    let second=f.meta.read_session_state("session").await.unwrap();
    assert!(Arc::ptr_eq(&first.objects["block"],&second.objects["block"]),"unchanged immutable bytes are shared");
    assert_eq!(&*second.objects["tail"],"second");
    let changes=vec![SessionChange::new(&("block"),Some(&("first")),None)];
    f.meta.session_command("session","commit",Some("two"),Some("three"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    let third=f.meta.read_session_state("session").await.unwrap();assert!(!third.objects.contains_key("block"));
    assert_eq!(&*first.objects["block"],"first","borrowed revision remains readable");
    let same=f.meta.read_session_state("session").await.unwrap();assert!(Arc::ptr_eq(&third,&same));
}) }
#[test]
fn lost_reply_and_invalid_delta_do_not_change_current_state_or_readers() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    f.meta.session_command("session","commit",None,Some("one"),SessionEffects::default()).await.unwrap();
    for changes in [vec![SessionChange::new(&("missing"),Some(&("wrong")),Some(&("value")))],
        vec![SessionChange::new(&("dup"),None,Some(&("a"))),SessionChange::new(&("dup"),None,Some(&("b")))]] {
        let before=f.state();
        assert!(f.meta.session_command("session","commit",Some("one"),Some("two"),SessionEffects {acquire:&[f.group(OTHER)],changes:&changes,..Default::default()}).await.is_err());
        assert_eq!(f.state(),before);
    }
    let before=f.state();assert!(f.meta.session_command("session","commit",None,Some("one"),SessionEffects::default()).await.is_err());assert_eq!(f.state(),before);
    assert_eq!(f.meta.read_session_document("session").await.unwrap().as_deref(),Some("one"));
}) }
#[test]
fn journal_gap_resynchronizes_current_table_and_empty_changes_are_valid() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    f.meta.session_command("session","commit",None,Some("0"),SessionEffects::default()).await.unwrap();
    let old=f.meta.read_session_state("session").await.unwrap();
    for i in 1..70 {
        let changes=vec![SessionChange::new(&(format!("row-{i}")),None,Some(&(i.to_string())))];
        f.meta.session_command("session","commit",Some(&(i-1).to_string()),Some(&i.to_string()),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    }
    let current=f.meta.read_session_state("session").await.unwrap();assert_eq!(current.objects.len(),69);assert!(old.objects.is_empty());
    assert_eq!(redis::cmd("LLEN").arg("events:session").query::<usize>(&mut f.server.raw()).unwrap(),64);
    f.meta.session_command("session","retire",Some("69"),Some("done"),SessionEffects::default()).await.unwrap();
    assert_eq!(f.meta.read_session_document("session").await.unwrap().as_deref(),Some("done"));
    let fresh=RedisMetadata::new(&f.server.url,"promotion",1,Duration::from_millis(500)).unwrap();
    assert_eq!(fresh.read_session_state("session").await.unwrap().objects,current.objects);
}) }
#[test]
fn state_key_type_errors_fail_before_leases_change() { omni_native_runtime::task::block_on(async {
    for key in ["state:session","events:session"] {
        let f=Fixture::new();redis::cmd("SET").arg(key).arg("wrong-type").query::<()>(&mut f.server.raw()).unwrap();
        let before=f.state();assert!(f.meta.session_command("session","commit",None,Some("one"),SessionEffects {acquire:&[f.group(OTHER)],..Default::default()}).await.is_err());assert_eq!(before,f.state());
    }
}) }

#[test]
fn published_source_is_readable_before_local_commit_and_keeps_physical_pin() { omni_native_runtime::task::block_on(async {
    use crate::global_param::{local_transport::LocalTransport,replicas::{ReplicaStore,ReplicaKey,Location,StorageMedium}};
    use crate::transport::Transport;
    let server=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&server.url,"stage-source",2,Duration::from_secs(1)).unwrap());
    metadata.enable_strict_for_testing();
    let transport=Arc::new(LocalTransport::default());
    let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
    transport.register_location(key.location.clone(),4,8).unwrap();
    let store=ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone()));
    let page=PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:7};
    metadata.configure(&page,vec!["rows".into()],vec![vec!["rows".into()]]).await.unwrap();
    metadata.heartbeat(&page,"local",1,60_000).await.unwrap();
    let allocation=transport.allocate_replica(&key.location,8).unwrap();
    assert!(matches!(transport.write_replica(&allocation,&[7;8]),crate::memory::Completion::Complete));
    let scope=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
    let rows=vec![(page.clone(),key.clone(),allocation.clone())];
    let held=store.adopt_staged_dedup(&rows,TOKEN,Arc::downgrade(&scope),|indices|assert_eq!(indices,&[0])).await.unwrap();
    let descriptor=PublishedReplica::from_allocation(&key,&allocation).unwrap();
    assert!(store.acquire_published_exact(&page,&key,&descriptor,&metadata).await.is_err(),"unpublished staging must not be exposed");
    let group=LeaseGroup {keys:metadata.page_keys(&page).unwrap(),pages:vec![vec![json!({"row":descriptor,"token":TOKEN,"staging":TOKEN})]]};
    metadata.publish_ready_pages(&[group]).await.unwrap();
    let reader=store.acquire_published_exact(&page,&key,&descriptor,&metadata).await.unwrap();
    assert_eq!(reader.read().unwrap(),vec![7;8]);
    assert!(store.acquire(&page,&key).is_err(),"preparation does not forge the local commit callback");
    drop(held);
    assert!(store.retire_staged(&rows,TOKEN).await.is_err(),"real IO reader survives producer cleanup");
    drop(reader);store.retire_staged(&rows,TOKEN).await.unwrap();
    assert_eq!(store.acquire(&page,&key).unwrap().read().unwrap(),vec![7;8]);
}) }

#[test]
fn preparation_and_session_ownership_are_disjoint() {
    omni_native_runtime::task::block_on(async {
        let f = Fixture::new();
        f.meta.publish_ready_pages(&[f.group(TOKEN)]).await.unwrap();
        f.assert_locks(&[]);
        assert!(f.meta.read_session_document("session").await.unwrap().is_none());
    });
}

#[test]
fn independent_ready_batches_preserve_readers_across_command_boundaries() {
    omni_native_runtime::task::block_on(async {
        let f=Fixture::new();f.held(OLD);
        let groups=f.independent_groups(260);
        f.meta.publish_ready_pages(&[]).await.unwrap();
        f.meta.publish_ready_pages(&groups).await.unwrap();
        f.meta.publish_ready_pages(&groups).await.unwrap(); // Exact ready replay.
        for group in &groups {for key in group.keys.iter().skip(3).step_by(2) {
            let locks:BTreeMap<String,String>=redis::cmd("HGETALL").arg(key).query(&mut f.server.raw()).unwrap();
            assert_eq!(locks.len(),3); // Schema and both original readers only.
            assert!(!locks.keys().any(|key|key.starts_with("staging:")));
            assert_eq!(locks.values().filter(|value|*value=="held").count(),2);
        }}
        assert!(f.meta.read_session_document("session").await.unwrap().is_none());
    });
}

#[test]
fn failed_ready_batch_drains_replies_without_committing_session() {
    omni_native_runtime::task::block_on(async {
        let f=Fixture::new();let mut groups=f.independent_groups(3);
        groups[1].pages[0][0]["staging"]=json!(OTHER);
        assert!(f.commit(&[],&[],&groups).await.is_err());
        assert!(f.meta.read_session_document("session").await.unwrap().is_none());
        // A later pipelined group may have completed despite an earlier error.
        // Its reply must be drained; the original staging owner stays for the
        // rejected group and no session/reader ownership is manufactured.
        let locks:BTreeMap<String,String>=redis::cmd("HGETALL").arg(&groups[2].keys[3])
            .query(&mut f.server.raw()).unwrap();
        assert_eq!(locks,BTreeMap::from([("__schema".into(),"1".into())]));
        groups[1].pages[0][0]["staging"]=json!(TOKEN);
        f.commit(&[],&[],&groups).await.unwrap();
    });
}

#[test]
#[ignore = "local Redis ABBA timing, run without other workloads"]
fn ready_publication_abba() {
    omni_native_runtime::task::block_on(async {
        let f=Fixture::new();
        f.meta.publish_ready_pages(&[f.group(TOKEN)]).await.unwrap();
        // Recreate staging markers before each measured pass. Setup is outside
        // timing; exact ready metadata and reader ledgers are checked afterward.
        for round in 0..3 {for batched in [false,true,true,false] {
            let mut elapsed=0.0;
            for _ in 0..8 {
                for (index,rows) in f.group.pages.iter().enumerate() {for row in rows {
                    redis::cmd("HSET").arg(format!("lock{index}"))
                        .arg(format!("staging:{}",row["row"]["id"].as_str().unwrap())).arg(TOKEN)
                        .query::<()>(&mut f.server.raw()).unwrap();
                }}
                let groups=f.independent_groups(64);
                let start=Instant::now();
                if batched {f.meta.publish_ready_pages(&groups).await.unwrap();}
                else {for group in &groups {
                    assert_eq!(f.meta.run("publish_ready",&group.keys,json!({"pages":group.pages})).await.unwrap(),"ok");
                }}
                elapsed+=start.elapsed().as_secs_f64()*1000.0;
                for group in &groups {for key in group.keys.iter().skip(3).step_by(2) {
                    let locks:BTreeMap<String,String>=redis::cmd("HGETALL").arg(key).query(&mut f.server.raw()).unwrap();
                    assert_eq!(locks,BTreeMap::from([("__schema".into(),"1".into())]));
                }}
            }
            eprintln!("ready-publication round={round} batched={batched} groups=64 rows=384 mean_ms={:.3}",elapsed/8.0);
        }}
    });
}

#[test]
fn decoded_metadata_is_typed_bounded_and_never_a_visibility_proof() {
    use std::sync::atomic::{AtomicUsize,Ordering};
    let f=Fixture::new();let count=AtomicUsize::new(0);
    let decode=|raw:&str|{count.fetch_add(1,Ordering::Relaxed);Ok(raw.to_owned())};
    let first=f.meta.decode_session_value("one",decode,String::capacity).unwrap();
    let second=f.meta.decode_session_value("one",decode,String::capacity).unwrap();
    assert!(Arc::ptr_eq(&first,&second));assert_eq!(count.load(Ordering::Relaxed),1);
    let changed=f.meta.decode_session_value("two",decode,String::capacity).unwrap();assert_eq!(&*changed,"two");
    let other=f.meta.decode_session_value("one",|_|Ok(123usize),|_|8).unwrap();assert_eq!(*other,123);
    for _ in 0..2 {f.meta.decode_session_value("oversize",decode,|_|65*1024*1024).unwrap();}
    assert_eq!(count.load(Ordering::Relaxed),4,"oversized values are not retained");
    assert!(omni_native_runtime::task::block_on(f.meta.read_session_document("session")).unwrap().is_none());
}

#[test]
fn head_visibility_does_not_eagerly_synchronize_object_table() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    let changes=vec![SessionChange::new(&("block"),None,Some(&("first")))];
    f.meta.session_command("session","commit",None,Some("one"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    assert_eq!(f.meta.read_session_document("session").await.unwrap().as_deref(),Some("one"));
    let first=f.meta.session_objects("session",&["block".into()]).await.unwrap();
    assert_eq!(&*first.objects["block"],"first");
    let changes=vec![SessionChange::new(&("tail"),None,Some(&("second")))];
    f.meta.session_command("session","commit",Some("one"),Some("two"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    assert_eq!(f.meta.read_session_document("session").await.unwrap().as_deref(),Some("two"));
    let reused=f.meta.session_objects("session",&["block".into()]).await.unwrap();
    assert!(Arc::ptr_eq(&first,&reused),"head reads do not replace cached immutable objects");
    let updated=f.meta.session_objects("session",&["tail".into()]).await.unwrap();
    assert_eq!(&*updated.objects["tail"],"second");
    assert!(Arc::ptr_eq(&first.objects["block"],&updated.objects["block"]));
}) }

#[test]
#[ignore = "isolated session head/object synchronization ABBA"]
fn session_head_read_abba() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    let payload="x".repeat(32768);
    let changes=(0..64).map(|i|SessionChange::new(&(format!("block-{i}")),None,Some(&(payload)))).collect::<Vec<_>>();
    f.meta.session_command("dfv2:{promotion}:session:head-bench","commit",None,Some("0"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    f.meta.read_session_state("dfv2:{promotion}:session:head-bench").await.unwrap();
    let mut revision=0;
    let mut previous=payload;
    for round in 0..3 {
        let mut means=[0.0;4];
        for (phase,eager) in [true,false,false,true].into_iter().enumerate() {
            for _ in 0..32 {
                let value=format!("{}{}","x".repeat(32768),revision);
                let changes=vec![SessionChange::new(&("block-0"),Some(&(previous)),Some(&(value)))];
                f.meta.session_command("dfv2:{promotion}:session:head-bench","commit",Some(&revision.to_string()),Some(&(revision+1).to_string()),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
                revision+=1;previous=value;
                let started=std::time::Instant::now();
                let head=if eager {f.meta.read_session_state("dfv2:{promotion}:session:head-bench").await.unwrap().header.clone()}
                    else {f.meta.read_session_document("dfv2:{promotion}:session:head-bench").await.unwrap()};
                means[phase]+=started.elapsed().as_secs_f64()*1000.0/32.0;
                assert_eq!(head.as_deref(),Some(revision.to_string().as_str()));
                // Bring each variant to the same cache revision outside the
                // measured head window. This is synchronization, not visibility.
                f.meta.read_session_state("dfv2:{promotion}:session:head-bench").await.unwrap();
            }
        }
        eprintln!("session_head_read_abba round={round} eager_ms={:.6} head_ms={:.6}",(means[0]+means[3])/2.0,(means[1]+means[2])/2.0);
    }
}) }

#[test]
fn journal_preserves_opaque_objects_and_checks_local_revision_chain() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    let key="opaque:中\n";
    let first="\"quoted\"\0😀:payload";
    let changes=vec![SessionChange::new(&(key),None,Some(&(first)))];
    f.meta.session_command("session","commit",None,Some("one"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    let state=f.meta.read_session_state("session").await.unwrap();assert_eq!(state.objects[key].as_ref(),first);
    let changes=vec![SessionChange::new(&(key),Some(&(first)),Some(&("")))];
    f.meta.session_command("session","commit",Some("one"),Some("two"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    let state=f.meta.read_session_state("session").await.unwrap();assert_eq!(state.objects[key].as_ref(),"");
    let changes=vec![SessionChange::new(&(key),Some(&("")),None)];
    f.meta.session_command("session","commit",Some("two"),Some("three"),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
    assert!(!f.meta.read_session_state("session").await.unwrap().objects.contains_key(key));
}) }

#[test]
#[ignore = "production session transport local benchmark; run explicitly without model load"]
fn session_journal_commit_and_read_benchmark() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();let session="dfv2:{promotion}:session:journal-bench";
    let value=json!({"provider":"local-provider","layout":"tensor-layout","rows":(0..48).map(|i|json!({"id":i.to_string(),"shape":[64,3584],"note":"中文"})).collect::<Vec<_>>()}).to_string();
    let mut previous=value.clone();
    let initial=(0..256).map(|i|SessionChange::new(&(format!("block-{i}")),None,Some(&(previous)))).collect::<Vec<_>>();
    f.meta.session_command(session,"commit",None,Some("0"),SessionEffects {changes:&initial,..Default::default()}).await.unwrap();
    f.meta.read_session_state(session).await.unwrap();
    let mut commits=Vec::new();let mut reads=Vec::new();
    for revision in 0..16 {
        let value=format!("{value}{revision}");
        let changes=(0..256).map(|i|SessionChange::new(&(format!("block-{i}")),Some(&(previous)),Some(&(value)))).collect::<Vec<_>>();
        let start=Instant::now();
        f.meta.session_command(session,"commit",Some(&revision.to_string()),Some(&(revision+1).to_string()),SessionEffects {changes:&changes,..Default::default()}).await.unwrap();
        commits.push(start.elapsed().as_secs_f64()*1000.0);
        let start=Instant::now();let state=f.meta.read_session_state(session).await.unwrap();
        reads.push(start.elapsed().as_secs_f64()*1000.0);
        assert_eq!(state.objects["block-0"].as_ref(),value);assert_eq!(state.objects.len(),256);
        previous=value;
    }
    eprintln!("journal production commit_ms={:.6} read_ms={:.6}",commits.iter().sum::<f64>()/commits.len() as f64,reads.iter().sum::<f64>()/reads.len() as f64);
}) }


#[test]
fn independent_completed_pages_keep_session_and_io_protection_without_redis() { omni_native_runtime::task::block_on(async {
    use crate::global_param::{local_transport::LocalTransport,replicas::{ReplicaStore,ReplicaKey,Location,StorageMedium}};
    use crate::transport::Transport;
    for recomputable in [false,true] {
        let mut server=redis_fixture::Server::new();
        let metadata=Arc::new(RedisMetadata::new(&server.url,"independent-pages",2,Duration::from_millis(100)).unwrap());
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),4,8).unwrap();
        let store=ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone()));
        let page=PageIdentity {parameter:"content".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:7};
        metadata.configure(&page,vec!["rows".into()],vec![vec!["rows".into()]]).await.unwrap();
        metadata.heartbeat(&page,"local",1,60_000).await.unwrap();
        let allocation=transport.allocate_replica(&key.location,8).unwrap();
        assert!(matches!(transport.write_replica(&allocation,&[7;8]),crate::memory::Completion::Complete));
        let scope=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let rows=vec![(page.clone(),key.clone(),allocation.clone())];
        // Protection can precede residency, and two sessions share one page.
        let host_a=store.protect_session_page("a",&page).unwrap();
        let host_b=store.protect_session_page("b",&page).unwrap();
        server.stop();
        let producer=store.adopt_staged_dedup(&rows,TOKEN,Arc::downgrade(&scope),|indices|assert_eq!(indices,&[0])).await.unwrap();
        let descriptor=PublishedReplica::from_allocation(&key,&allocation).unwrap();
        let reader=store.acquire_published_exact(&page,&key,&descriptor,&metadata).await.unwrap();
        assert_eq!(reader.read().unwrap(),vec![7;8]);
        assert!(metadata.sync_directory().await.is_err(),"failed discovery sync does not erase locally owned content");
        drop(producer);drop(scope);drop(host_a);
        assert!(store.evict(&page,&key).await.is_err(),"another session still protects the page");
        drop(host_b);
        assert!(store.evict(&page,&key).await.is_err(),"IO reader outlives session protection");
        drop(reader);store.evict(&page,&key).await.unwrap();
        assert!(store.acquire_published_exact(&page,&key,&descriptor,&metadata).await.is_err(),"stale directory identity cannot authorize freed data");
    }
}) }


#[test]
fn content_retention_follows_replicas_and_releases_only_at_the_owner_cas() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();
    f.meta.publish_ready_pages(&[f.group(TOKEN)]).await.unwrap();
    let retained=ContentLeaseGroup {keys:f.group.keys.clone(),pages:vec![TOKEN.into();3]};
    f.meta.session_command("content-owner","commit",None,Some("v1"),SessionEffects {retain:std::slice::from_ref(&retained),..Default::default()}).await.unwrap();
    let first=f.group.pages.iter().map(|rows|vec![rows[0]["row"].clone()]).collect::<Vec<_>>();
    let second=f.group.pages.iter().map(|rows|vec![rows[1]["row"].clone()]).collect::<Vec<_>>();
    // A retained content object permits moving from one physical copy/tier to
    // another. It does not pin the first descriptor used by the manifest.
    f.meta.run("withdraw",&f.group.keys,json!({"pages":first})).await.unwrap();
    assert!(f.meta.run("withdraw",&f.group.keys,json!({"pages":second})).await.is_err());
    let before=f.state();
    assert!(f.meta.session_command("content-owner","commit",Some("wrong"),Some("v2"),SessionEffects {release_content:std::slice::from_ref(&retained),..Default::default()}).await.is_err());
    assert_eq!(before,f.state(),"failed CAS must retain the last replica");
    f.meta.session_command("content-owner","commit",Some("v1"),Some("v2"),SessionEffects {release_content:std::slice::from_ref(&retained),..Default::default()}).await.unwrap();
    f.meta.run("withdraw",&f.group.keys,json!({"pages":second})).await.unwrap();
}) }

#[test]
fn independent_content_owners_and_exact_readers_release_separately() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();f.meta.publish_ready_pages(&[f.group(TOKEN)]).await.unwrap();
    let content=|token:&str|ContentLeaseGroup {keys:f.group.keys.clone(),pages:vec![token.into();3]};
    let first=content(TOKEN);let other=content(OTHER);
    for (key,group) in [("owner-a",&first),("owner-b",&other)] {
        f.meta.session_command(key,"commit",None,Some("v1"),SessionEffects {retain:std::slice::from_ref(group),..Default::default()}).await.unwrap();
    }
    let all=f.group.pages.iter().map(|rows|rows.iter().map(|row|row["row"].clone()).collect::<Vec<_>>()).collect::<Vec<_>>();
    f.meta.session_command("owner-a","commit",Some("v1"),Some("v2"),SessionEffects {release_content:std::slice::from_ref(&first),..Default::default()}).await.unwrap();
    assert!(f.meta.run("withdraw",&f.group.keys,json!({"pages":all})).await.is_err());
    f.held(OLD);
    f.meta.session_command("owner-b","commit",Some("v1"),Some("v2"),SessionEffects {release_content:std::slice::from_ref(&other),..Default::default()}).await.unwrap();
    assert!(f.meta.run("withdraw",&f.group.keys,json!({"pages":all})).await.is_err(),"content release cannot release physical reader leases");
}) }

#[test]
fn repeated_lease_spelling_never_reuses_ledger_values_or_cross_command_state() { omni_native_runtime::task::block_on(async {
    for (field,valid,invalid) in [
        (format!("content:{TOKEN}"),"held", "corrupt"),
        (format!("{}@{TOKEN}","de".repeat(320)),"held", "corrupt"),
        (format!("staging:{}","de".repeat(320)),TOKEN,"invalid-token"),
    ] {
        let f=Fixture::new();let mut c=f.server.raw();
        for i in 0..3 {redis::cmd("HSET").arg(format!("lock{i}")).arg(&field).arg(valid).query::<()>(&mut c).unwrap();}
        redis::cmd("HSET").arg("lock2").arg(&field).arg(invalid).query::<()>(&mut c).unwrap();
        let groups=[f.group(OTHER)];let before=f.state();
        assert!(f.meta.session_command("session","commit",None,Some("{}"),SessionEffects {acquire:&groups,..Default::default()}).await.is_err());
        assert_eq!(f.state(),before,"later same-spelling ledger must be checked before any writes");
        redis::cmd("HSET").arg("lock2").arg(&field).arg(valid).query::<()>(&mut c).unwrap();
        f.meta.session_command("session","commit",None,Some("{}"),SessionEffects {acquire:&groups,..Default::default()}).await.unwrap();
        redis::cmd("HSET").arg("lock2").arg(&field).arg(invalid).query::<()>(&mut c).unwrap();
        let before=f.state();
        assert!(f.meta.session_command("session","release",None,None,SessionEffects {release:&groups,..Default::default()}).await.is_err());
        assert_eq!(f.state(),before,"failed release must preserve every acquired reader");
    }
}) }

#[test]
fn staged_withdrawal_replays_absence_but_rejects_new_generation_and_orphan_readers() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();let row=f.group.pages[0][0]["row"].clone();
    let keys=&f.group.keys[..4];let payload=json!({"rows":[row],"staging":TOKEN});
    let first=f.meta.run("withdraw_staged",keys,payload.clone()).await.unwrap();
    assert_eq!(first,"[true]");
    assert_eq!(f.meta.run("withdraw_staged",keys,payload.clone()).await.unwrap(),first,"lost reply replay");
    let mut c=f.server.raw();let id=row["id"].as_str().unwrap();
    redis::cmd("HSET").arg("lock0").arg(format!("{id}@{OTHER}")).arg("held").query::<()>(&mut c).unwrap();
    let before=f.state();assert!(f.meta.run("withdraw_staged",keys,payload.clone()).await.is_err());assert_eq!(before,f.state());
    redis::cmd("HDEL").arg("lock0").arg(format!("{id}@{OTHER}")).query::<()>(&mut c).unwrap();
    let mut next=row.clone();next["generation"]=json!("2");
    redis::cmd("HSET").arg("page0").arg(id).arg(serde_json::from_value::<PublishedReplica>(next.clone()).unwrap().encode_stored().unwrap()).query::<()>(&mut c).unwrap();
    redis::cmd("HSET").arg("lock0").arg(format!("staging:{id}")).arg(OTHER).query::<()>(&mut c).unwrap();
    let before=f.state();assert!(f.meta.run("withdraw_staged",keys,payload).await.is_err());assert_eq!(before,f.state());
}) }

#[test]
fn aligned_staged_reaper_retries_partial_metadata_withdrawal_as_one_physical_owner() { omni_native_runtime::task::block_on(async {
    use crate::global_param::{local_transport::LocalTransport,replicas::{ReplicaStore,ReplicaKey,Location,StorageMedium},metadata::ReplicaMetadata};
    use crate::transport::Transport;
    let server=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&server.url,"staged-recovery",2,Duration::from_secs(1)).unwrap());
    metadata.enable_strict_for_testing();
    let transport=Arc::new(LocalTransport::default());
    let keys:Vec<_>=["left","right"].into_iter().map(|pool|ReplicaKey {layout:"rows".into(),location:Location {
        endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
    for key in &keys {transport.register_location(key.location.clone(),1,8).unwrap();}
    transport.bind_aligned_group(&keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
    let store=ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone()));
    let page=PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:7};
    metadata.configure(&page,vec!["rows".into()],vec![vec!["rows".into()]]).await.unwrap();
    metadata.heartbeat(&page,"local",1,60_000).await.unwrap();
    let demands=keys.iter().map(|key|(key.location.clone(),8,1)).collect::<Vec<_>>();
    let allocations=transport.allocate_aligned_group(&demands).unwrap().into_iter().flatten().collect::<Vec<_>>();
    let rows=keys.iter().zip(&allocations).map(|(key,allocation)|(page.clone(),key.clone(),allocation.clone())).collect::<Vec<_>>();
    for allocation in &allocations {assert!(matches!(transport.write_replica(allocation,&[7;8]),crate::memory::Completion::Complete));}
    let scope=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,
        Arc::new(std::sync::atomic::AtomicBool::new(false))));
    drop(store.adopt_staged_dedup(&rows,TOKEN,Arc::downgrade(&scope),|indices|assert_eq!(indices,&[0,1])).await.unwrap());
    // One metadata wave committed; its reply/remaining waves may have failed.
    // The two physical slices still share one allocation and cannot free apart.
    metadata.withdraw_staged_batch(&rows[..1],TOKEN).await.unwrap();
    assert!(transport.allocate_aligned_group(&demands).is_err());
    drop(scope);
    assert_eq!(store.reap_publications().await.unwrap(),1);
    assert!(store.acquire(&page,&keys[0]).is_err());assert!(store.acquire(&page,&keys[1]).is_err());
    let next=transport.allocate_aligned_group(&demands).unwrap().into_iter().flatten().collect::<Vec<_>>();
    assert!(next.iter().zip(&allocations).all(|(new,old)|new.generation>old.generation));
    transport.free_group(&next).unwrap();
}) }

#[test]
fn failed_publication_discard_fences_late_publish_and_preserves_readers_and_new_generations() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();let row=f.group.pages[0][0]["row"].clone();let keys=&f.group.keys[..4];
    let id=row["id"].as_str().unwrap();let mut c=f.server.raw();
    // A failed independent publication must not steal another staged owner.
    let discard=json!({"rows":[row]});let before=f.state();
    assert!(f.meta.run("discard_failed",keys,discard.clone()).await.is_err());assert_eq!(before,f.state());
    redis::cmd("HDEL").arg("lock0").arg(format!("staging:{id}")).query::<()>(&mut c).unwrap();
    redis::cmd("HSET").arg("lock0").arg(format!("{id}@{OTHER}")).arg("held").query::<()>(&mut c).unwrap();
    let before=f.state();assert!(f.meta.run("discard_failed",keys,discard.clone()).await.is_err());assert_eq!(before,f.state());
    redis::cmd("HDEL").arg("lock0").arg(format!("{id}@{OTHER}")).query::<()>(&mut c).unwrap();
    assert_eq!(f.meta.run("discard_failed",keys,discard.clone()).await.unwrap(),"[true]");
    assert_eq!(f.meta.run("discard_failed",keys,discard.clone()).await.unwrap(),"[true]");
    // A late original command cannot re-advertise freed storage, even before
    // a replacement exists. The floor is per slot, not a guessed global age.
    for operation in ["publish","publish_staged"] {
        let payload=json!({"rows":[row],"staging":TOKEN});
        let before=f.state();assert!(f.meta.run(operation,keys,payload).await.is_err());assert_eq!(before,f.state());
    }
    let mut next=row.clone();next["generation"]=json!("2");
    f.meta.run("publish",keys,json!({"rows":[next]})).await.unwrap();
    let before=f.state();assert!(f.meta.run("discard_failed",keys,discard).await.is_err());assert_eq!(before,f.state());
}) }

#[test]
fn independent_failed_reply_uses_real_directory_revocation_before_aligned_reuse() { omni_native_runtime::task::block_on(async {
    use crate::{global_param::{local_transport::LocalTransport,replicas::{ReplicaStore,ReplicaKey,Location,StorageMedium},metadata::{ReplicaMetadata,Publication}},transport::Transport};
    struct FailAfterPublish {inner:Arc<RedisMetadata>,once:std::sync::atomic::AtomicBool}
    #[async_trait::async_trait]
    impl ReplicaMetadata for FailAfterPublish {
        fn independent_publication(&self)->bool {true}
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&crate::memory::Allocation)->Result<()> {unreachable!()}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&crate::memory::Allocation)->Result<()> {unreachable!()}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,crate::memory::Allocation)])->Result<()> {unreachable!()}
        async fn publish_requests(&self,requests:&[Publication])->Result<Vec<Result<()>>> {
            let result=ReplicaMetadata::publish_requests(self.inner.as_ref(),requests).await?;
            if self.once.swap(false,std::sync::atomic::Ordering::AcqRel) {
                while self.inner.sync_directory_updates().await? {}
                return Err(DataFlowError::Metadata("fault: committed directory reply lost".into()));
            }
            Ok(result)
        }
        async fn discard_failed_publication(&self,rows:&[(PageIdentity,ReplicaKey,crate::memory::Allocation)])->Result<()> {
            ReplicaMetadata::discard_failed_publication(self.inner.as_ref(),rows).await
        }
    }
    let server=redis_fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&server.url,"failed-native-owner",2,Duration::from_secs(1)).unwrap());
    metadata.set_matching(crate::global_param::policy::MatchingConfig::default()).unwrap();
    let backend=Arc::new(LocalTransport::default());
    let keys:Vec<_>=["left","right"].into_iter().map(|pool|ReplicaKey {layout:"rows".into(),location:Location {
        endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
    for key in &keys {backend.register_location(key.location.clone(),1,8).unwrap();}
    backend.bind_aligned_group(&keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
    let store=ReplicaStore::with_metadata(backend.clone(),
        Some(Arc::new(FailAfterPublish {inner:metadata.clone(),once:true.into()})));
    let page=PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:7};
    let demands=keys.iter().map(|key|(key.location.clone(),8,1)).collect::<Vec<_>>();
    let allocations=backend.allocate_aligned_group(&demands).unwrap().into_iter().flatten().collect::<Vec<_>>();
    let rows=keys.iter().zip(&allocations).map(|(key,a)|(page.clone(),key.clone(),a.clone())).collect::<Vec<_>>();
    for allocation in &allocations {assert!(matches!(backend.write_replica(allocation,&[7;8]),crate::memory::Completion::Complete));}
    let retained=backend.retain_allocations(&allocations,&[0]).unwrap();
    assert!(store.adopt_completed_dedup(&rows,|indices|assert_eq!(indices,&[0,1])).await.is_err());
    assert_eq!(metadata.query_directory_uncached(&[page.clone()]).await.unwrap()[0].len(),2);
    assert!(store.acquire(&page,&keys[0]).is_err());
    assert_eq!(store.reap_publications().await.unwrap(),0,"physical retention still owns the bytes");
    assert!(metadata.query_directory_uncached(&[page.clone()]).await.unwrap()[0].is_empty());
    assert!(backend.allocate_aligned_group(&demands).is_err());
    drop(retained);assert_eq!(store.reap_publications().await.unwrap(),1);
    let next=backend.allocate_aligned_group(&demands).unwrap().into_iter().flatten().collect::<Vec<_>>();
    let next_rows=keys.iter().zip(&next).map(|(key,a)|(page.clone(),key.clone(),a.clone())).collect::<Vec<_>>();
    for allocation in &next {assert!(matches!(backend.write_replica(allocation,&[9;8]),crate::memory::Completion::Complete));}
    let ready=store.adopt_completed(&next_rows,||{}).await.unwrap();
    while metadata.sync_directory_updates().await.unwrap() {}
    assert_eq!(metadata.query_directory_uncached(&[page]).await.unwrap()[0].len(),2);
    for lease in ready {assert_eq!(lease.read().unwrap(),vec![9;8]);}
}) }


#[test]
fn ready_promotion_at_full_ledger_preserves_readers_without_acquiring_leases() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new();let mut c=f.server.raw();
    let id=f.group.pages[0][0]["row"]["id"].as_str().unwrap();
    // Schema + two staging marks + 4093 real reader fields reaches the bound.
    let mut command=redis::cmd("HSET");command.arg("lock0");
    for token in 0..4092u64 {command.arg(format!("{id}@{token:032x}")).arg("held");}
    command.arg(format!("{id}@{TOKEN}")).arg("held").query::<()>(&mut c).unwrap();
    assert_eq!(redis::cmd("HLEN").arg("lock0").query::<usize>(&mut c).unwrap(),4096);
    let group=f.group(OTHER);let before=f.state();
    let error=f.meta.run("acquire",&group.keys,json!({"pages":group.pages})).await.unwrap_err();
    assert!(error.to_string().contains("lease capacity"),"{error}");
    assert_eq!(f.state(),before,"ordinary acquire still rejects atomically");
    f.meta.publish_ready_pages(&[f.group(TOKEN)]).await.unwrap();
    assert_eq!(redis::cmd("HLEN").arg("lock0").query::<usize>(&mut c).unwrap(),4094);
    assert_eq!(redis::cmd("HGET").arg("lock0").arg(format!("{id}@{TOKEN}")).query::<String>(&mut c).unwrap(),"held");
    let before=f.state();
    f.meta.publish_ready_pages(&[f.group(TOKEN)]).await.unwrap();
    assert_eq!(f.state(),before,"exact ready replay does not steal same-token readers");
    let group=f.group(TOKEN);
    let error=f.meta.run("acquire",&group.keys,json!({"pages":group.pages})).await.unwrap_err();
    assert!(error.to_string().contains("duplicate lease token"),"{error}");
    assert_eq!(f.state(),before,"ordinary duplicate acquire still rejects atomically");
}) }
