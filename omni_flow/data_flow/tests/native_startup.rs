//! Real SDK initialization, concurrency and C-ABI failure regression.
#![cfg(feature = "native-transfer-tests")]
use omni_flow_data_flow_v2::{transfer_engine::{NativeEngine, Protocol, ReadSpan}, memory::Completion};
use std::{path::PathBuf, process::Command, sync::{Arc, Barrier}, thread};
#[path = "support/disposable_child.rs"] mod disposable_child;
fn library() -> PathBuf { std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required").into() }
fn host() -> String { std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into()) }

#[test]
fn concurrent_tcp_engine_startup_retains_unique_live_endpoints() {
    let barrier = Arc::new(Barrier::new(8));
    let threads: Vec<_> = (0..8).map(|_| {
        let barrier = barrier.clone();
        thread::spawn(move || {
            barrier.wait();
            (0..4).map(|_| NativeEngine::new(&library(), &host(), 0, Protocol::Tcp).unwrap()).collect::<Vec<_>>()
        })
    }).collect();
    let engines: Vec<_> = threads.into_iter().flat_map(|t| t.join().unwrap()).collect();
    let endpoints: std::collections::HashSet<_> = engines.iter().map(|e| e.endpoint()).collect();
    assert_eq!(endpoints.len(), 32);
    let source = engines[0].allocate_host(16).unwrap(); source.write(0, &[7;16]).unwrap();
    let export = source.export_read().unwrap();
    for engine in engines.iter().skip(1) {
        let buffer = engine.allocate_host(16).unwrap();
        // Source export and all engine owners remain live through completion.
        let result = unsafe { engine.read_batch(&buffer, export.endpoint(),
            &[ReadSpan { local_offset: 0, remote_address: export.address(), bytes: 16 }],
            std::time::Duration::from_secs(10)) };
        assert!(matches!(result, Completion::Complete), "{result:?}");
        assert_eq!(buffer.read().unwrap(), vec![7;16]);
    }
    drop(export); drop(source);
    // Also exercise independent teardown concurrently; upstream RPC joins can
    // each wait for their accept timeout, which is not a transfer deadline.
    let cleanup: Vec<_> = engines.into_iter().map(|engine| thread::spawn(move || drop(engine))).collect();
    for thread in cleanup { thread.join().unwrap(); }
}

#[test]
fn tcp_listen_exception_returns_error_releases_fds_and_allows_new_engine() {
    let dir = tempfile::tempdir().unwrap(); let fault = dir.path().join("listen_fault.so");
    let compiled = Command::new("cc").args(["-shared", "-fPIC", "-std=c11"])
        .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/support/listen_fault.c"))
        .args(["-ldl", "-o"]).arg(&fault).output().unwrap();
    assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
    let child = disposable_child::spawn(Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "listen_failure_child", "--nocapture"])
        .env("OMNI_DFV2_LISTEN_FAULT", "1").env("LD_PRELOAD", fault)
        .stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped())).unwrap();
    // Keep the owner guard; wait_with_output would move out of its Drop wrapper.
    let mut child = child; let status = child.0.wait().unwrap();
    let mut stderr = String::new();
    std::io::Read::read_to_string(&mut child.0.stderr.take().unwrap(), &mut stderr).unwrap();
    assert!(status.success(), "{status}: {stderr}");
    assert!(stderr.contains("injected TCP listen failure"), "{stderr}");
    assert!(stderr.contains("exception in installTransport"), "{stderr}");
}

#[test]
fn listen_failure_child() {
    if std::env::var_os("OMNI_DFV2_LISTEN_FAULT").is_none() { return; }
    let library = library();
    // Hold the SDK loaded while comparing descriptors, excluding dlopen lifetime.
    let path = std::ffi::CString::new(library.to_str().unwrap()).unwrap();
    let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    assert!(!handle.is_null());
    let count = || std::fs::read_dir("/proc/self/fd").unwrap().count();
    let before = count();
    let failure = NativeEngine::new(&library, &host(), 0, Protocol::Tcp);
    assert!(failure.is_err());
    assert_eq!(count(), before, "failed install leaked descriptors");
    let engine = NativeEngine::new(&library, &host(), 0, Protocol::Tcp).unwrap();
    let buffer = engine.allocate_host(16).unwrap(); buffer.write(0, &[9;16]).unwrap();
    assert_eq!(buffer.read().unwrap(), vec![9;16]); drop(buffer); drop(engine);
    assert_eq!(count(), before);
    unsafe { libc::dlclose(handle); }
}
