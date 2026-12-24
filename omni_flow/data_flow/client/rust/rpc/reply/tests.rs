use super::*;
use serde_json::json;

// Exact former production decoder, retained only as a protocol oracle.
#[derive(Deserialize)]
#[serde(tag="status", rename_all="snake_case", deny_unknown_fields)]
enum BufferedReply { Ok {data: Value}, Error {kind: String, message: String} }
impl From<BufferedReply> for Reply {
    fn from(value: BufferedReply) -> Self {
        match value {BufferedReply::Ok {data} => Self::Ok {data}, BufferedReply::Error {kind,message} => Self::Error {kind,message}}
    }
}

fn compare(wire: &str) {
    let old = serde_json::from_str::<BufferedReply>(wire).map(Reply::from);
    let new = serde_json::from_str::<Reply>(wire);
    assert_eq!(old.is_ok(), new.is_ok(), "acceptance differs: {wire}: old={old:?} new={new:?}");
    if let (Ok(old), Ok(new)) = (old, new) {assert_eq!(old,new,"payload differs: {wire}");}
}

#[test]
fn direct_reply_preserves_buffered_envelope_contract() {
    let values = ["null", "true", "0", "18446744073709551615", "-9223372036854775808",
        "123456789012345678901234567890", "1.0", "1e+12", "-0.0", "\"中\\n文\"",
        "[]", "{}", "{\"same\":1,\"same\":2,\"v\":[{},[],null,3]}"];
    for value in values {
        compare(&format!(r#"{{"status":"ok","data":{value}}}"#));
        compare(&format!(r#"{{"data":{value},"status":"ok"}}"#));
        compare(&format!(r#"["ok",{value}]"#));
        for field in ["data", "kind", "message", "other"] {
            compare(&format!(r#"{{"status":"ok","data":{value},"{field}":{value}}}"#));
            compare(&format!(r#"{{"{field}":{value},"status":"error","kind":"busy","message":"wait"}}"#));
        }
    }
    for fields in [
        r#""status":"error","kind":"busy","message":"wait""#,
        r#""kind":"busy","status":"error","message":"wait""#,
        r#""message":"wait","kind":"busy","status":"error""#,
        r#""message":"wait","status":"error","kind":"busy""#,
        r#""status":"error","message":"wait","kind":"busy""#,
        r#""kind":"busy","message":"wait","status":"error""#,
    ] {compare(&format!("{{{fields}}}"));}
    for wire in ["null", "true", "0", "[]", "{}", r#"{"status":"ok"}"#,
        r#"{"data":null}"#, r#"{"status":"error"}"#, r#"{"status":"unknown","data":{}}"#,
        r#"{"status":null,"data":{}}"#, r#"{"status":{"ok":null},"data":{}}"#,
        r#"{"status":{"error":null},"kind":"busy","message":"wait"}"#,
        r#"{"status":["ok"],"data":{}}"#, r#"{"status":0,"data":{}}"#,
        r#"{"status":"ok","status":"ok","data":{}}"#,
        r#"{"status":"ok","data":null,"data":null}"#, r#"{"status":"error","kind":null,"message":"x"}"#,
        r#"{"status":"error","kind":"x","message":2}"#, r#"{"status":"ok","data":{},"unknown":1}"#,
        r#"{"sta\u0074us":"ok","d\u0061ta":null}"#, r#"{"status":"ok","data":{},"kind":null}"#,
        r#"["ok"]"#, r#"["ok",null]"#, r#"["ok",null,1]"#, r#"["error","busy","wait"]"#,
        r#"["error","busy"]"#, r#"["error","busy","wait",false]"#,
        r#"{"status":"ok","data":[}"#, r#"{"status":"ok","data":null} true"#,
    ] {compare(wire);}
}

#[test]
fn direct_reply_cold_and_repeated_nested_payloads_match() {
    for count in [0,1,27,256] {
        let payload = json!({"operations":(0..count).map(|id| json!({"operation":id,
            "status":{"state":"native_read","cancel_requested":false},
            "metadata":{"shape":[64,576],"dtype":"bfloat16","nested":[{},null,1]}})).collect::<Vec<_>>()});
        let wire = serde_json::to_string(&json!({"status":"ok","data":payload})).unwrap();
        for _ in 0..3 {compare(&wire);}
    }
}

// Allocation hooks are enabled only by this explicit, single-test local
// experiment. Thread-local counters exclude unrelated executor activity and
// never allocate from an allocator callback. Production has no hook/counter.
#[derive(Clone,Copy,Default,Debug)]
struct Counts {allocations:u64,bytes:u64,frees:u64}
thread_local! {
    static COUNT: std::cell::Cell<Option<Counts>> = const {std::cell::Cell::new(None)};
}
unsafe extern "C" fn allocated(_: *const std::ffi::c_void, bytes: usize) {
    let _ = COUNT.try_with(|slot| {if let Some(mut c)=slot.get() {c.allocations+=1;c.bytes+=bytes as u64;slot.set(Some(c));}});
}
unsafe extern "C" fn deleted(_: *const std::ffi::c_void) {
    let _ = COUNT.try_with(|slot| {if let Some(mut c)=slot.get() {c.frees+=1;slot.set(Some(c));}});
}
extern "C" {
    fn MallocHook_AddNewHook(h: unsafe extern "C" fn(*const std::ffi::c_void,usize))->i32;
    fn MallocHook_RemoveNewHook(h: unsafe extern "C" fn(*const std::ffi::c_void,usize))->i32;
    fn MallocHook_AddDeleteHook(h: unsafe extern "C" fn(*const std::ffi::c_void))->i32;
    fn MallocHook_RemoveDeleteHook(h: unsafe extern "C" fn(*const std::ffi::c_void))->i32;
}
struct Hooks;
impl Drop for Hooks {
    fn drop(&mut self) {unsafe {MallocHook_RemoveNewHook(allocated);MallocHook_RemoveDeleteHook(deleted);}}
}
fn cpu_ns()->u64 {
    let mut t=libc::timespec {tv_sec:0,tv_nsec:0};
    assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t)},0);
    t.tv_sec as u64*1_000_000_000+t.tv_nsec as u64
}
fn measure(wire:&[u8], direct:bool, repeats:usize)->(Counts,u64,u64) {
    let start=std::time::Instant::now();let cpu=cpu_ns();
    COUNT.with(|slot|slot.set(Some(Counts::default())));
    for _ in 0..repeats {
        if direct {drop(std::hint::black_box(serde_json::from_slice::<Reply>(std::hint::black_box(wire)).unwrap()));}
        else {drop(std::hint::black_box(serde_json::from_slice::<BufferedReply>(std::hint::black_box(wire)).unwrap()));}
    }
    let counts=COUNT.with(|slot|slot.replace(None).unwrap());
    (counts,cpu_ns()-cpu,start.elapsed().as_nanos() as u64)
}

#[test]
#[ignore = "local allocation/timing A/B; run alone, not during end-to-end traffic"]
fn reply_decoder_allocation_local_cost() {
    assert_eq!(unsafe {MallocHook_AddNewHook(allocated)},1);
    assert_eq!(unsafe {MallocHook_AddDeleteHook(deleted)},1);let _hooks=Hooks;
    let concurrency=std::env::var("OMNI_REPLY_BENCH_CONCURRENCY").map(|s|s.parse::<usize>().unwrap()).unwrap_or(1);
    assert!((1..=128).contains(&concurrency));
    for count in [1,27,256] {
        let wire=std::sync::Arc::new(serde_json::to_vec(&json!({"status":"ok","data":{"operations":(0..count)
            .map(|id|json!({"operation":id,"status":{"state":"native_read","cancel_requested":false}}))
            .collect::<Vec<_>>()}})).unwrap());
        compare(std::str::from_utf8(&wire).unwrap());
        for pair in 0..6 {for direct in if pair%2==0 {[false,true]} else {[true,false]} {
            let start=std::time::Instant::now();
            let jobs=(0..concurrency).map(|_| {let wire=wire.clone();
                omni_native_runtime::task::submit_cpu(move ||measure(&wire,direct,32)).unwrap()
            }).collect::<Vec<_>>();
            let rows=jobs.into_iter().map(|job|omni_native_runtime::task::block_on(job).unwrap()).collect::<Vec<_>>();
            let allocations=rows.iter().map(|r|r.0.allocations).sum::<u64>();
            let bytes=rows.iter().map(|r|r.0.bytes).sum::<u64>();
            let frees=rows.iter().map(|r|r.0.frees).sum::<u64>();
            let cpu=rows.iter().map(|r|r.1).sum::<u64>();
            let wall=rows.iter().map(|r|r.2).sum::<u64>();
            eprintln!("reply_ab count={count} c={concurrency} pair={pair} direct={direct} frame_bytes={} calls={} allocations={allocations} bytes={bytes} frees={frees} cpu_ns={cpu} worker_wall_ns={wall} total_wall_ns={}",
                wire.len(),32*concurrency,start.elapsed().as_nanos());
        }}
    }
}
