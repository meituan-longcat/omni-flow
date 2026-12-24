//! Whole-parser A/B using the original controls projection, not a second parser.
use super::*;

fn original_projection(ids: Value, step: i64, max: u64, sampling: &Value, extra: &Value) -> Map<String, Value> {
    let Value::Object(fields) = json!({"full_text_ids":ids,"modality_count":0,"image_count":0,
        "video_count":0,"audio_count":0,"request_step":step,"max_new_tokens":max,
        "sampling_params":sampling.to_string(),"input_extra_infos":extra.to_string()})
    else { unreachable!("request projection is an object") };
    fields
}

fn token_fixture(repeated: bool) -> Value {
    let mut state = 0x65_536_u64;
    Value::Array((0..65536).map(|_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        Value::from(if repeated { 640 } else { (state >> 32) as u32 % 100_000 })
    }).collect())
}

fn input(ids: Value) -> Map<String, Value> {
    let mut request = json!({"messages":[],"step":61440,
        "sampling_params":{"max_new_tokens":256,"temperature":0.0,"ignore_eos":true},
        "input_extra_infos":{"opaque_hash":u128::MAX,"nested":{"label":"中文🙂"}},
        "diffusion_params":{"seed":7}}).as_object().unwrap().clone();
    request.insert("input_ids".into(), ids);
    Map::from_iter([("input_request".into(), Value::Object(request))])
}

fn assert_prepared_same(left: &Prepared, right: &Prepared) {
    // Serialized equality additionally checks preserve_order and Number text.
    assert_eq!(serde_json::to_vec(&left.fields).unwrap(), serde_json::to_vec(&right.fields).unwrap());
    assert_eq!(serde_json::to_vec(&left.request).unwrap(), serde_json::to_vec(&right.request).unwrap());
    assert_eq!(left.media, right.media);
}

#[test]
fn parser_projection_matches_original_and_retains_64k_owned_storage() {
    let parser = super::tests::parser("{{missing_template_value}}");
    for repeated in [false, true] {
        let ids = token_fixture(repeated);
        let array = ids.as_array().unwrap().as_ptr();
        let first = ids[0].as_number().unwrap().as_str().as_ptr();
        let last = ids[65535].as_number().unwrap().as_str().as_ptr();
        let request = input(ids);
        let original = parser.prepare_with_projection(request.clone(), false, original_projection, None).unwrap();
        let prepared = parser.prepare(request, false).unwrap();
        assert_prepared_same(&prepared, &original);
        assert_eq!(prepared.fields["full_text_ids"].as_array().unwrap().as_ptr(), array);
        assert_eq!(prepared.fields["full_text_ids"][0].as_number().unwrap().as_str().as_ptr(), first);
        assert_eq!(prepared.fields["full_text_ids"][65535].as_number().unwrap().as_str().as_ptr(), last);
        assert!(!prepared.request.contains_key("input_ids"));
        let parsed = parser.parse(input(token_fixture(repeated))).unwrap();
        assert_eq!(serde_json::to_vec(&parsed).unwrap(), serde_json::to_vec(&original.fields).unwrap());
    }
}

#[test]
fn parser_projection_keeps_string_extra_body_rendering_and_error_semantics() {
    let parser = super::tests::parser("{{messages[0].content}}");
    let cases = [
        json!({"input_request":{"extra_body":{"input_ids":[0,1,2147483647]},"max_tokens":0}}),
        json!({"input_request":"{\"input_ids\":[1,2],\"max_tokens\":1,\"step\":0}"}),
        json!({"input_request":{"messages":[{"role":"user","content":"hello"}],"max_tokens":1}}),
        json!({}),
        json!({"input_request":null}),
        json!({"input_request":"{"}),
        json!({"input_request":{"input_ids":[],"max_tokens":1}}),
        json!({"input_request":{"input_ids":[1.0],"max_tokens":1}}),
        json!({"input_request":{"input_ids":[2147483648u64],"max_tokens":1}}),
        json!({"input_request":{"input_ids":[1],"max_tokens":1,"step":"7"}}),
        json!({"input_request":{"input_ids":[1],"max_tokens":-1}}),
        json!({"input_request":{"input_ids":[1],"max_tokens":1,"raw_text":true}}),
    ];
    for case in cases { for allow_media in [false, true] {
        let request = case.as_object().unwrap().clone();
        let original = parser.prepare_with_projection(request.clone(), allow_media, original_projection, None);
        let current = parser.prepare(request, allow_media);
        match (original, current) {
            (Ok(original), Ok(current)) => assert_prepared_same(&current, &original),
            (Err(original), Err(current)) => assert_eq!(current.to_string(), original.to_string()),
            _ => panic!("projection changed parser success/error semantics: {case}"),
        }
    }}
}

// Same explicit TCMallocHook scheme as the shared RPC reply tests. Counters
// remain thread-local and allocation-free inside allocator callbacks.
#[derive(Clone, Copy, Default)]
struct Counts { allocations: u64, bytes: u64, frees: u64 }
thread_local! {
    static COUNT: std::cell::Cell<Option<Counts>> = const { std::cell::Cell::new(None) };
}
unsafe extern "C" fn allocated(_: *const std::ffi::c_void, bytes: usize) {
    let _ = COUNT.try_with(|slot| { if let Some(mut count) = slot.get() {
        count.allocations += 1; count.bytes += bytes as u64; slot.set(Some(count));
    }});
}
unsafe extern "C" fn deleted(_: *const std::ffi::c_void) {
    let _ = COUNT.try_with(|slot| { if let Some(mut count) = slot.get() {
        count.frees += 1; slot.set(Some(count));
    }});
}
extern "C" {
    fn MallocHook_AddNewHook(hook: unsafe extern "C" fn(*const std::ffi::c_void, usize)) -> i32;
    fn MallocHook_RemoveNewHook(hook: unsafe extern "C" fn(*const std::ffi::c_void, usize)) -> i32;
    fn MallocHook_AddDeleteHook(hook: unsafe extern "C" fn(*const std::ffi::c_void)) -> i32;
    fn MallocHook_RemoveDeleteHook(hook: unsafe extern "C" fn(*const std::ffi::c_void)) -> i32;
}
struct Hooks;
impl Drop for Hooks {
    fn drop(&mut self) { unsafe {
        MallocHook_RemoveNewHook(allocated); MallocHook_RemoveDeleteHook(deleted);
    }}
}
fn cpu_ns() -> u64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}
fn measure(parser: &Parser, requests: Vec<Map<String, Value>>, prepare: bool, direct: bool) -> (Counts, u64, u64) {
    // Fixture ownership is ready before queue submission; neither clone nor
    // tokenizer construction is charged to either parser implementation.
    let start = std::time::Instant::now();
    let cpu = cpu_ns();
    COUNT.with(|slot| slot.set(Some(Counts::default())));
    for request in requests {
        if prepare {
            let output = if direct { parser.prepare(request, false) }
                else { parser.prepare_with_projection(request, false, original_projection, None) }.unwrap();
            drop(std::hint::black_box(output));
        } else {
            let output = if direct { parser.parse(request) }
                else { parser.prepare_with_projection(request, false, original_projection, None).map(|output| output.fields) }.unwrap();
            drop(std::hint::black_box(output));
        }
    }
    let counts = COUNT.with(|slot| slot.replace(None).unwrap());
    (counts, cpu_ns() - cpu, start.elapsed().as_nanos() as u64)
}

#[test]
#[ignore = "whole-parser 64K allocation/timing A/B; run alone after end-to-end traffic drains"]
fn parser_projection_allocation_local_cost() {
    use std::sync::Arc;
    let concurrency = std::env::var("OMNI_ENTRY_PARSER_BENCH_CONCURRENCY")
        .map(|value| value.parse::<usize>().unwrap()).unwrap_or(1);
    assert!([1, 128].contains(&concurrency));
    let repeats = std::env::var("OMNI_ENTRY_PARSER_BENCH_REPEATS")
        .map(|value| value.parse::<usize>().unwrap()).unwrap_or(1);
    assert!((1..=8).contains(&repeats));
    // Initialize the real shared CPU executor and codec before measurement.
    omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(|| ()).unwrap()).unwrap();
    let parser = Arc::new(super::tests::parser("{{missing_template_value}}"));
    assert_eq!(unsafe { MallocHook_AddNewHook(allocated) }, 1);
    assert_eq!(unsafe { MallocHook_AddDeleteHook(deleted) }, 1);
    let _hooks = Hooks;
    for repeated in [false, true] { for prepare in [false, true] {
        let fixture = input(token_fixture(repeated));
        let reference = parser.prepare_with_projection(fixture.clone(), false, original_projection, None).unwrap();
        assert_prepared_same(&parser.prepare(fixture.clone(), false).unwrap(), &reference);
        for pair in 0..6 { for direct in if pair % 2 == 0 { [false, true] } else { [true, false] } {
            let inputs = (0..concurrency).map(|_| (0..repeats).map(|_| fixture.clone()).collect::<Vec<_>>()).collect::<Vec<_>>();
            let start = std::time::Instant::now();
            let jobs = inputs.into_iter().map(|requests| {
                let parser = parser.clone();
                omni_native_runtime::task::submit_cpu(move || measure(&parser, requests, prepare, direct)).unwrap()
            }).collect::<Vec<_>>();
            let rows = jobs.into_iter().map(|job| omni_native_runtime::task::block_on(job).unwrap()).collect::<Vec<_>>();
            eprintln!("entry_parser_ab rows=65536 repeated={repeated} api={} c={concurrency} pair={pair} direct={direct} calls={} allocations={} bytes={} frees={} cpu_ns={} worker_wall_ns={} total_wall_ns={}",
                if prepare { "prepare" } else { "parse" }, concurrency * repeats,
                rows.iter().map(|row| row.0.allocations).sum::<u64>(), rows.iter().map(|row| row.0.bytes).sum::<u64>(),
                rows.iter().map(|row| row.0.frees).sum::<u64>(), rows.iter().map(|row| row.1).sum::<u64>(),
                rows.iter().map(|row| row.2).sum::<u64>(), start.elapsed().as_nanos());
        }}
    }}
}
