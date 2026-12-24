//! Opt-in local diagnostic of the production router and Redis transport.
use super::*;
use std::{net::{TcpListener,TcpStream}, num::NonZeroUsize, process::{Child,Command,Stdio}, time::Instant};

struct RedisServer { process:Child, url:String, _directory:tempfile::TempDir }
impl RedisServer {
    fn start()->Self {
        let directory=tempfile::tempdir().unwrap();
        let reservation=TcpListener::bind("127.0.0.1:0").unwrap();
        let port=reservation.local_addr().unwrap().port();
        let binary=std::env::var("OMNI_FLOW_REDIS_SERVER").unwrap_or_else(|_|"redis-server".into());
        drop(reservation);
        let process=Command::new(binary).args(["--bind","127.0.0.1","--port",&port.to_string(),"--save","","--appendonly","no","--dir",directory.path().to_str().unwrap()])
            .stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let mut server=Self {process,url:format!("redis://127.0.0.1:{port}/"),_directory:directory};
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if TcpStream::connect(("127.0.0.1",port)).is_ok() && redis::Client::open(server.url.as_str()).unwrap().get_connection().is_ok() {break;}
            assert!(server.process.try_wait().unwrap().is_none(),"Redis exited during startup");
            assert!(Instant::now()<deadline,"Redis startup timeout");
            std::thread::sleep(Duration::from_millis(10));
        }
        server
    }
    fn raw(&self)->redis::Connection {redis::Client::open(self.url.as_str()).unwrap().get_connection().unwrap()}
    fn command_counts(&self)->std::collections::BTreeMap<String,u64> {
        let text:String=redis::cmd("INFO").arg("commandstats").query(&mut self.raw()).unwrap();
        text.lines().filter_map(|line| {
            let (name,stats)=line.strip_prefix("cmdstat_")?.split_once(":calls=")?;
            Some((name.into(),stats.split(',').next()?.parse().unwrap()))
        }).collect()
    }
}
impl Drop for RedisServer {fn drop(&mut self) {let _=self.process.kill();let _=self.process.wait();}}

struct Fixture {server:RedisServer,worker:ServiceRegistry,source:ServiceRegistry,mode:&'static str,query:RouteRequests}
impl Fixture {
    fn new(policy:bool)->Self {
        let server=RedisServer::start();
        let mut config=RegistryConfig::new("worker","127.0.0.1",31001,1,&server.url);
        config.boot_id="routing-contention-boot".into();config.ipc_path=Some("/tmp/routing-contention-diagnostic.ipc".into());
        let worker=ServiceRegistry::new(config).unwrap();
        worker.set_load_policy(policy.then(||"load_balance.requests_kv.v1".into())).unwrap();
        worker.heartbeat().unwrap();
        let mut config=RegistryConfig::new("source","127.0.0.1",31002,1,&server.url);
        config.query_interval=1000.0;
        let source=ServiceRegistry::new(config).unwrap();source.refresh_role_cache().unwrap();
        let query=IndexMap::from([("worker".into(),IndexMap::from([("run".into(),(LoadBalanceSpec::session(),1))]))]);
        Self {server,worker,source,mode:if policy {"requests_kv_policy"}else{"no_load_policy"},query}
    }
    fn run(&self,round:usize,concurrency:usize,count:usize)->Value {
        // Refresh health outside the measurement; topology identity is unchanged.
        self.worker.heartbeat().unwrap();self.source.refresh_role_cache().unwrap();
        let topology=role_replicas_hash(&self.source.inner.cache.read().unwrap()["worker"]);
        // Build the role/strategy cache and perform its topology update before timing.
        let warm=format!("{}-round{round}-c{concurrency}-warm",self.mode);
        omni_native_runtime::task::block_on(self.source.select_routes_with_values_async(&warm,&self.query,false,None,None,false,None)).unwrap();
        let before=self.server.command_counts();let batch=Instant::now();
        let outcomes=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded((0..count).map(|index|async move {
            let session=format!("{}-round{round}-c{concurrency}-request{index}",self.mode);
            let start=Instant::now();
            let (paths,candidates)=self.source.select_routes_with_values_async(&session,&self.query,false,None,None,false,None).await.unwrap();
            let elapsed_ms=start.elapsed().as_secs_f64()*1000.0;
            assert_eq!(paths.len(),1);assert_eq!(paths["worker"].len(),1);
            assert_eq!(paths["worker"]["run"],vec![("127.0.0.1".into(),31001,0,Some("/tmp/routing-contention-diagnostic.ipc".into()))]);
            assert_eq!(candidates.len(),1);assert_eq!(candidates["worker"].len(),1);
            assert_eq!(candidates["worker"]["run"],vec![RoleRouteCandidate {role:"worker".into(),instance_id:"127.0.0.1:31001".into(),boot_id:"routing-contention-boot".into(),ip:"127.0.0.1".into(),port:31001,dp_idx:0,ipc_path:Some("/tmp/routing-contention-diagnostic.ipc".into())}]);
            json!({"index":index,"session":session,"wall_ms":elapsed_ms,"completed_ms":batch.elapsed().as_secs_f64()*1000.0})
        }),NonZeroUsize::new(concurrency).unwrap()));
        let batch_ms=batch.elapsed().as_secs_f64()*1000.0;let after=self.server.command_counts();
        assert_eq!(outcomes.len(),count);assert_eq!(topology,role_replicas_hash(&self.source.inner.cache.read().unwrap()["worker"]));
        let mut times:Vec<_>=outcomes.iter().map(|r|r["wall_ms"].as_f64().unwrap()).collect();times.sort_by(f64::total_cmp);
        let delta:std::collections::BTreeMap<_,_>=after.iter().map(|(name,n)|(name.clone(),n-before.get(name).unwrap_or(&0))).filter(|(_,n)|*n>0).collect();
        json!({"mode":self.mode,"round":round,"concurrency":concurrency,"requests":count,"successful_routes":outcomes.len(),"batch_wall_ms":batch_ms,"request_avg_ms":times.iter().sum::<f64>()/count as f64,"request_p95_ms":times[(count*95).div_ceil(100)-1],"request_max_ms":times[count-1],"redis_command_delta":delta,"requests_detail":outcomes})
    }
}

#[test]
#[ignore="local real Redis routing contention diagnostic"]
fn routing_contention_real_redis_diagnostic() {
    let none=Fixture::new(false);let policy=Fixture::new(true);let mut results=Vec::new();
    for round in 0..2 {
        let modes=if round==0 {[&none,&policy]}else{[&policy,&none]};
        let concurrencies=if round==0 {[1,128]}else{[128,1]};
        for concurrency in concurrencies {for fixture in modes {
            let result=fixture.run(round,concurrency,128);
            println!("ROUTING_CONTENTION_SAMPLE {}",serde_json::to_string(&result).unwrap());results.push(result);
        }}
    }
    let report=json!({"diagnostic":"production select_routes_with_values_async; independent TCP Redis per mode; direct shared Redis SDK commands; one healthy instance/DP; session-keyed routing; no background heartbeat/cache workers","source_revision":std::env::var("ROUTING_DIAGNOSTIC_SOURCE_REV").unwrap_or_else(|_|"unrecorded".into()),"limitations":["Local route selection wall only; no measured end-to-end TTFT benefit.","Independent unique sessions; one prewarm before each batch excludes topology initialization.","Lua INFO counts include Redis subcommands; command counts do not directly expose wire-batch sizes."],"results":results});
    let output=std::env::var("ROUTING_CONTENTION_OUTPUT").unwrap_or_else(|_|"/tmp/r33-routing-contention.json".into());
    std::fs::write(&output,serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!("ROUTING_CONTENTION_OUTPUT {output}");
}

#[test]
fn dropped_route_observer_retains_topology_until_assignment_finishes() {
    use std::{future::Future, sync::mpsc, task::{Context,Poll,Wake,Waker}};
    static PAUSE: Mutex<Option<(String,mpsc::Sender<()>)>> = Mutex::new(None);
    fn choose(meta:&super::super::policy::LoadBalanceMeta)->Result<super::super::policy::LoadBalanceDecision> {
        if meta.session_id=="owned-assignment" {
            let (url,entered)=PAUSE.lock().unwrap().as_ref().unwrap().clone();
            let mut connection=redis::Client::open(url).unwrap().get_connection().unwrap();
            redis::cmd("CLIENT").arg("PAUSE").arg(10_000).arg("WRITE").query::<()>(&mut connection).unwrap();
            entered.send(()).unwrap();
        }
        Ok(super::super::policy::LoadBalanceDecision {target:meta.candidates[0].target.clone()})
    }
    crate::extensions::linked_registry().register("test.routing.owned-assignment",Arc::new(|_|
        Ok(crate::extensions::Implementation::LoadBalance(choose)))).unwrap();
    let fixture=Fixture::new(true);
    fixture.worker.set_load_policy(Some("test.routing.owned-assignment".into())).unwrap();
    fixture.worker.heartbeat().unwrap();fixture.source.refresh_role_cache().unwrap();
    omni_native_runtime::task::block_on(fixture.source.select_routes_with_values_async("warm-owner",&fixture.query,false,None,None,false,None)).unwrap();
    let (entered,wait)=mpsc::channel();
    *PAUSE.lock().unwrap()=Some((fixture.server.url.clone(),entered));
    struct Noop;
    impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    let waker=Waker::from(Arc::new(Noop));
    let mut observer=Box::pin(fixture.source.select_routes_with_values_async("owned-assignment",&fixture.query,false,None,None,false,None));
    assert!(matches!(observer.as_mut().poll(&mut Context::from_waker(&waker)),Poll::Pending));
    wait.recv_timeout(Duration::from_secs(3)).unwrap();
    // Wait for the actual prediction, not a guessed sleep or command latency.
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {
        let pending=fixture.source.inner.dispatch_load.lock().unwrap().pending("127.0.0.1:31001","routing-contention-boot",0,0);
        if pending==2 {break;} // one completed warm route plus the in-flight assignment
        assert!(Instant::now()<deadline,"assignment did not reserve its dispatch");
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(observer);
    let coordination=fixture.source.inner.selection.lock().unwrap()["worker"].clone();
    assert!(coordination.topology.try_write().is_err(),"observer drop released topology before Redis finished");
    redis::cmd("CLIENT").arg("UNPAUSE").query::<()>(&mut fixture.server.raw()).unwrap();
    let fence=omni_native_runtime::io::submit(async move {
        omni_native_runtime::io::timeout(Duration::from_secs(3),coordination.topology.write()).await.map(|_|())
    }).unwrap();
    omni_native_runtime::task::block_on(fence).unwrap().unwrap();
    let binding:String=redis::cmd("HGET").arg("omni:lb:sess:worker::owned-assignment").arg("dest_boot_id")
        .query(&mut fixture.server.raw()).unwrap();
    assert_eq!(binding,"routing-contention-boot");
    let mut estimates=fixture.source.inner.dispatch_load.lock().unwrap();
    assert_eq!(estimates.pending("127.0.0.1:31001","routing-contention-boot",0,0),2);
    assert_eq!(estimates.pending("127.0.0.1:31001","routing-contention-boot",0,1),0,"completed owner left an in-flight prediction");
    *PAUSE.lock().unwrap()=None;
}

#[test]
#[ignore="local real Redis cancellation registration lane A/B"]
fn registration_lane_real_redis_diagnostic() {
    use omni_native_runtime::io::ordered::{OrderedLane,KeyedOrderedLanes};
    let server=RedisServer::start();
    let registry=ServiceRegistry::new(RegistryConfig::new("source","127.0.0.1",31003,1,&server.url)).unwrap();
    let serial=OrderedLane::new(4096).unwrap();
    let keyed=KeyedOrderedLanes::new(4096).unwrap();
    for round in 0..3 {
        for concurrency in [1,128] {
            for parallel in if round%2==0 {[false,true]}else{[true,false]} {
                // Both arms use the identical production EVAL and shared pool.
                // Only lane selection differs; there is no batching or fake IO.
                let start=Instant::now();
                let rows=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded((0..512).map(|index| {
                    let registry=&registry;let serial=&serial;let keyed=&keyed;
                    async move {
                        let session=format!("lane-{round}-{concurrency}-{parallel}-{index}");
                        let ks = registry.key_space();
                        let mut command=redis::cmd("EVAL");command.arg(REGISTER_GRAPH).arg(3)
                            .arg(ks.cancel_mark(&session,"gc")).arg(ks.cancel_gc(&session,"gc")).arg(ks.cancel_session(&session))
                            .arg(json!({"session_id":session,"gc_id":"gc"}).to_string()).arg("gc").arg(30);
                        let pool=registry.inner.pool.clone();
                        let operation=async move {pool.query_command::<()>(command).await};
                        let begin=Instant::now();
                        let reply=if parallel {keyed.submit(&session,operation)}else{serial.submit(operation)}.unwrap();
                        reply.await.unwrap().unwrap();
                        (session,begin.elapsed().as_secs_f64()*1000.)
                    }
                }),NonZeroUsize::new(concurrency).unwrap()));
                let batch_ms=start.elapsed().as_secs_f64()*1000.;
                let mut times=rows.iter().map(|r|r.1).collect::<Vec<_>>();times.sort_by(f64::total_cmp);
                println!("REGISTRATION_LANE_SAMPLE {}",json!({"round":round,"concurrency":concurrency,"parallel":parallel,"count":rows.len(),"batch_ms":batch_ms,"avg_ms":times.iter().sum::<f64>()/times.len() as f64,"p95_ms":times[(times.len()*95).div_ceil(100)-1]}));
                for (session,_) in rows {
                    assert_eq!(registry.get_cancel_graph_calls(&session,None).unwrap(),vec!["gc"]);
                    assert!(!registry.is_cancelled_graph_call(&session,"gc").unwrap());
                }
            }
        }
    }
}

#[test]
#[ignore="real Redis cancellation-check timer versus independent session submissions; run without compilation"]
fn cancel_admission_real_redis_diagnostic() {
    use omni_native_runtime::{io::{batch::TimedBatch,ordered::KeyedOrderedLanes},promise::{promise,Resolver}};
    type Row=(RequestKey,Option<String>,Resolver<super::super::Result<bool>>);
    let server=RedisServer::start();
    let registry=ServiceRegistry::new(RegistryConfig::new("source","127.0.0.1",31004,1,&server.url)).unwrap();
    let backend=registry.clone();
    let timed=TimedBatch::new_dedicated(4096,Duration::from_millis(2),"cancel-ab",Arc::new(move |batch:Vec<Row>| {
        let backend=backend.clone();Box::pin(async move {
            let rows=batch.iter().map(|(r,i,_)|(r.clone(),i.clone())).collect::<Vec<_>>();
            let values=backend.cancel_checks_async(&rows).await.unwrap();
            assert_eq!(values.len(),batch.len());
            for ((_,_,ready),value) in batch.into_iter().zip(values) {ready.resolve(Ok(value));}
        })
    }));
    let direct=KeyedOrderedLanes::new(4096).unwrap();
    for round in 0..3 { for concurrency in [1,128] { for parallel in if round%2==0 {[false,true]}else{[true,false]} {
        let start=Instant::now();
        let rows=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded((0..128).map(|index| {
            let registry=&registry;let timed=&timed;let direct=&direct;
            async move {
                let session=format!("check-{round}-{concurrency}-{parallel}-{index}");
                let request=RequestKey::new(&session,"gc").unwrap();
                let begin=Instant::now();
                let pending=if parallel {
                    let backend=registry.clone();let request=request.clone();
                    direct.submit(&session,async move {
                        let values=backend.cancel_checks_async(&[(request,Some("run".into()))]).await?;
                        assert_eq!(values.len(),1);Ok(values[0])
                    }).unwrap()
                } else {
                    let (ready,pending)=promise();
                    assert!(timed.submit((request,Some("run".into()),ready)).is_ok());pending
                };
                assert!(!pending.await.unwrap().unwrap());
                (session,begin.elapsed().as_secs_f64()*1000.)
            }
        }),NonZeroUsize::new(concurrency).unwrap()));
        let batch_ms=start.elapsed().as_secs_f64()*1000.;
        let mut times=rows.iter().map(|r|r.1).collect::<Vec<_>>();times.sort_by(f64::total_cmp);
        println!("CANCEL_ADMISSION_SAMPLE {}",json!({"round":round,"concurrency":concurrency,"parallel":parallel,"count":rows.len(),"batch_ms":batch_ms,"avg_ms":times.iter().sum::<f64>()/times.len() as f64,"p95_ms":times[(times.len()*95).div_ceil(100)-1]}));
        for (session,_) in rows {
            let endpoints=registry.get_cancel_interfaces(&session,Some("gc")).unwrap();
            assert_eq!(endpoints.len(),1);assert_eq!(endpoints[0]["interface"],"run");
            assert!(!registry.is_cancelled_graph_call(&session,"gc").unwrap());
        }
    }}}
}
