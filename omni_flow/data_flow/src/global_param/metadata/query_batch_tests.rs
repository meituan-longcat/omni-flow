use super::*;
fn page(id:u64,resource:&str)->PageIdentity {
    PageIdentity {parameter:resource.into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id}
}
fn replica(id:usize)->PublishedReplica {
    PublishedReplica {id:format!("{id:032x}").into(),provider:"local".into(),epoch:"1".into(),layout:"k".into(),
        generation:"1".into(),slot:id.to_string(),bytes:"8".into(),state:"ready".into()}
}
fn evals(server:&fixture::Server)->u64 {
    let stats:String=redis::cmd("INFO").arg("commandstats").query(&mut server.raw()).unwrap();
    stats.lines().filter_map(|line| {
        line.strip_prefix("cmdstat_eval:calls=")
            .or_else(|| line.strip_prefix("cmdstat_evalsha:calls="))
            ?.split(',').next()?.parse::<u64>().ok()
    }).sum()
}
#[test]
fn cold_directory_wave_uses_one_real_redis_command() {omni_native_runtime::task::block_on(async {
    let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"cold-query-batch",1,Duration::from_secs(2)).unwrap();
    let pages=(0..256).map(|id|page(id,"p")).collect::<Vec<_>>();let before=evals(&server);
    let original=metadata.query_directory_per_page(&pages).await.unwrap();
    assert_eq!(evals(&server)-before,256);
    let before=evals(&server);let rows=metadata.query_directory_uncached(&pages).await.unwrap();
    assert_eq!(rows,original);
    assert_eq!(rows.len(),pages.len());assert!(rows.iter().all(Vec::is_empty));
    assert_eq!(evals(&server)-before,1,"batch API must not issue one EVAL per cold page");
});}
#[test]
fn directory_batch_preserves_resource_order_duplicates_staging_and_hot_cache() {omni_native_runtime::task::block_on(async {
    let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"mixed-query-batch",1,Duration::from_secs(2)).unwrap();
    metadata.set_matching(MatchingConfig::default()).unwrap();
    let a=page(0,"a");let b=page(1,"b");let c=page(2,"a");let first=replica(1);let second=replica(2);
    for p in [&a,&b,&c] {
        let keys=metadata.page_keys(p).unwrap();
        redis::cmd("HSET").arg(&keys[2]).arg("__ledger").arg("0").arg(&*first.id).arg(first.encode_stored().unwrap())
            .arg(&*second.id).arg(second.encode_stored().unwrap()).query::<()>(&mut server.raw()).unwrap();
    }
    redis::cmd("HSET").arg(&metadata.page_keys(&a).unwrap()[3]).arg("__schema").arg("1").arg(format!("staging:{}",second.id)).arg("a".repeat(32)).query::<()>(&mut server.raw()).unwrap();
    redis::cmd("HSET").arg(&metadata.page_keys(&a).unwrap()[2]).arg("__ledger").arg("1").query::<()>(&mut server.raw()).unwrap();
    let mut writing=replica(3);writing.state="writing".into();
    redis::cmd("HSET").arg(&metadata.page_keys(&b).unwrap()[2]).arg(&*writing.id).arg(writing.encode_stored().unwrap()).query::<()>(&mut server.raw()).unwrap();
    let pages=vec![a.clone(),b.clone(),a.clone(),c.clone(),page(99,"a")];
    let expected=vec![vec![first.clone()],vec![first.clone(),second.clone()],vec![first.clone()],vec![first.clone(),second.clone()],vec![]];
    assert_eq!(metadata.query_directory_uncached(&pages).await.unwrap(),expected);
    metadata.read_directory(&[a.clone(),c.clone()]).await.unwrap();let before=evals(&server);
    assert_eq!(metadata.query_directory(&[a,c]).await.unwrap(),vec![vec![first.clone()],vec![first,second]]);
    assert_eq!(evals(&server),before,"hot cached rows must remain local");
});}
#[test]
fn dense_directory_batch_reuses_legacy_pipeline_and_preserves_replica_bound() {omni_native_runtime::task::block_on(async {
    let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"dense-query-batch",1,Duration::from_secs(2)).unwrap();
    let pages=vec![page(0,"p"),page(1,"p")];
    for p in &pages {
        let mut command=redis::cmd("HSET");command.arg(&metadata.page_keys(p).unwrap()[2]).arg("__ledger").arg("0");
        for id in 0..2050 {let row=replica(id);command.arg(&*row.id).arg(row.encode_stored().unwrap());}
        command.query::<()>(&mut server.raw()).unwrap();
    }
    let before=evals(&server);let rows=metadata.query_directory_uncached(&pages).await.unwrap();
    assert_eq!(rows,vec![(0..2050).map(replica).collect::<Vec<_>>();2]);
    assert_eq!(evals(&server)-before,3,"one bounded probe plus the original two-page pipeline");
    let oversized=page(2,"p");let mut command=redis::cmd("HSET");command.arg(&metadata.page_keys(&oversized).unwrap()[2]).arg("__ledger").arg("0");
    for id in 0..4097 {let row=replica(id);command.arg(&*row.id).arg(row.encode_stored().unwrap());}
    command.query::<()>(&mut server.raw()).unwrap();
    assert!(metadata.query_directory_uncached(&[pages[0].clone(),oversized]).await.is_err());
    assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&pages[0]).unwrap()[2]).query::<usize>(&mut server.raw()).unwrap(),2051);
});}
#[test]
fn long_directory_keys_split_with_original_packed_byte_bound() {omni_native_runtime::task::block_on(async {
    let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,&"n".repeat(120),1,Duration::from_secs(2)).unwrap();
    let pages=(0..256).map(|page_id|PageIdentity {parameter:"p".repeat(6000).into(),revision:"r".repeat(6000).into(),schema:"s".repeat(6000).into(),component:"k".repeat(3000).into(),page_id}).collect::<Vec<_>>();
    let before=evals(&server);let rows=metadata.query_directory_uncached(&pages).await.unwrap();
    assert_eq!(rows.len(),pages.len());assert!(rows.iter().all(Vec::is_empty));
    let commands=evals(&server)-before;assert!(commands>1 && commands<256,"oversized key waves must split before sending: {commands}");
});}

#[test]
#[ignore="explicit real-Redis directory A/B; no model performance claim"]
fn directory_query_batch_latency_probe() {omni_native_runtime::task::block_on(async {
    for ready in [false,true] {
        let server=fixture::Server::new();let metadata=RedisMetadata::new(&server.url,"query-latency-probe",1,Duration::from_secs(2)).unwrap();
        let pages=(0..256).map(|id|page(id,"p")).collect::<Vec<_>>();
        if ready {
            for p in &pages {let row=replica(p.page_id as usize);redis::cmd("HSET").arg(&metadata.page_keys(p).unwrap()[2]).arg("__ledger").arg("0")
                .arg(&*row.id).arg(row.encode_stored().unwrap()).query::<()>(&mut server.raw()).unwrap();}
        }
        for sample in 0..20 {
            let mut elapsed=[0.0;2];
            for variant in [sample%2,1-sample%2] {
                let started=Instant::now();
                for _ in 0..5 {
                    let rows=if variant==0 {metadata.query_directory_per_page(&pages).await.unwrap()}
                        else {metadata.query_directory_uncached(&pages).await.unwrap()};
                    assert_eq!(rows.len(),256);
                    for (index,rows) in rows.iter().enumerate() {
                        assert_eq!(rows.len(),usize::from(ready));if ready {assert_eq!(rows[0],replica(index));}
                    }
                }
                elapsed[variant]=started.elapsed().as_secs_f64()*1_000_000.0/5.;
            }
            println!("directory_query_ab ready={ready} sample={sample} legacy_us={:.3} batch_us={:.3}",elapsed[0],elapsed[1]);
        }
    }
});}
