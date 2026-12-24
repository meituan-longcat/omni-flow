//! Real file I/O contracts. Set OMNI_FLOW_V2_FILE_TEST_DIR to a filesystem on
//! the target SSD for device runs. Default temp-file tests make no SSD claim.
use omni_native_runtime::task::block_on;
use omni_flow_data_flow_v2::Transport;
use omni_flow_data_flow_v2::global_param::{FileDurability, local_transport::LocalTransport, replicas::*};
use std::{fs::{self, OpenOptions}, sync::Arc, thread};

fn dir() -> tempfile::TempDir {
    if let Some(path) = std::env::var_os("OMNI_FLOW_V2_FILE_TEST_DIR") {
        tempfile::tempdir_in(path).unwrap()
    } else { tempfile::tempdir().unwrap() }
}
fn id(page_id: u64) -> PageIdentity {
    PageIdentity { parameter: "global".into(), revision: "v1".into(), schema: "bytes".into(),
        component: "data".into(), page_id }
}
fn key(pool: &str, file: bool) -> ReplicaKey {
    ReplicaKey { location: Location { endpoint: "local".into(), epoch: 1, pool: pool.into(),
        storage: if file { StorageMedium::File { volume: "test-volume".into() } }
            else { StorageMedium::Host { numa: None, pinned: false } } }, layout: "contiguous".into() }
}
fn store(transport: Arc<LocalTransport>) -> Arc<ReplicaStore> {
    let store = Arc::new(ReplicaStore::new(transport));store
}

#[test]
fn anonymous_file_pools_are_isolated_and_leave_no_directory_entries() {
    let dir = dir(); let existing = dir.path().join("pages.bin");
    fs::write(&existing, b"user-data").unwrap();
    let transport = Arc::new(LocalTransport::default());
    let host = key("host", false); let disk = key("disk", true); let other = key("other", true);
    transport.register_location(host.location.clone(), 2, 8).unwrap();
    for pool in [&disk, &other] {
        transport.register_temporary_file_location(pool.location.clone(), dir.path(), 2, 8,
            FileDurability::SyncData).unwrap();
    }
    let store = store(transport);
    let first = block_on(store.initialize(&id(1), &disk, &[1; 8])).unwrap();
    let second = block_on(store.initialize(&id(2), &other, &[2; 8])).unwrap();
    assert_eq!(first.read().unwrap(), vec![1; 8]); assert_eq!(second.read().unwrap(), vec![2; 8]);
    assert_eq!(block_on(store.copy(&id(1), &disk, &host)).unwrap().read().unwrap(), vec![1; 8]);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    drop(first); drop(second); drop(store);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    assert_eq!(fs::read(&existing).unwrap(), b"user-data");
    let fresh = Arc::new(LocalTransport::default());
    fresh.register_temporary_file_location(disk.location.clone(), dir.path(), 2, 8,
        FileDurability::Buffered).unwrap();
    let fresh = self::store(fresh);
    assert!(fresh.acquire(&id(1), &disk).is_err());
    assert_eq!(block_on(fresh.initialize(&id(1), &disk, &[3; 8])).unwrap().read().unwrap(), vec![3; 8]);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn host_file_file_host_roundtrip_crosses_multiple_staging_chunks() {
    let dir = dir(); let size = 2 * 1024 * 1024 + 17;
    let transport = Arc::new(LocalTransport::default());
    let host = key("host", false); let disk = key("disk", true); let disk2 = key("disk2", true);
    let path = dir.path().join("pages.bin"); let path2 = dir.path().join("pages2.bin");
    transport.register_location(host.location.clone(), 2, size).unwrap();
    transport.register_file_location(disk.location.clone(), &path, 2, size, FileDurability::SyncData).unwrap();
    transport.register_file_location(disk2.location.clone(), &path2, 2, size, FileDurability::Buffered).unwrap();
    let store = store(transport);
    let bytes: Vec<_> = (0..size).map(|n| (n % 251) as u8).collect();
    drop(block_on(store.initialize(&id(1), &host, &bytes)).unwrap());
    let on_disk = block_on(store.copy(&id(1), &host, &disk)).unwrap();
    let offset = on_disk.allocation().slot as usize * size;
    assert_eq!(&fs::read(&path).unwrap()[offset..offset + size], bytes.as_slice());
    drop(block_on(store.copy(&id(1), &disk, &disk2)).unwrap());
    drop(on_disk);
    block_on(store.evict(&id(1), &host)).unwrap(); block_on(store.evict(&id(1), &disk)).unwrap();
    assert_eq!(block_on(store.copy(&id(1), &disk2, &host)).unwrap().read().unwrap(), bytes);
}

#[test]
fn file_can_be_the_initial_tier_and_generation_protects_reuse() {
    let dir = dir(); let path = dir.path().join("pool.bin"); let disk = key("disk", true);
    let transport = Arc::new(LocalTransport::default());
    transport.register_file_location(disk.location.clone(), &path, 1, 8, FileDurability::SyncData).unwrap();
    let store = store(transport.clone());
    let lease = block_on(store.initialize(&id(1), &disk, &[1; 8])).unwrap();
    let old = lease.allocation().clone();
    assert!(block_on(store.evict(&id(1), &disk)).is_err()); drop(lease);
    block_on(store.evict(&id(1), &disk)).unwrap();
    let next = block_on(store.initialize(&id(2), &disk, &[2; 8])).unwrap();
    assert_ne!(old.generation, next.allocation().generation);
    assert!(transport.read_replica(&old).is_err()); assert!(transport.free_replica(&old).is_err());
    assert_eq!(next.read().unwrap(), vec![2; 8]);
}

#[test]
fn registration_never_overwrites_existing_file() {
    let dir = dir(); let path = dir.path().join("existing.bin");
    fs::write(&path, b"existing-user-data").unwrap();
    let transport = LocalTransport::default();
    assert!(transport.register_file_location(key("disk", true).location, &path, 8, 8,
        FileDurability::Buffered).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"existing-user-data");
}

#[test]
fn file_read_failure_never_publishes_partial_target() {
    let dir = dir(); let path = dir.path().join("source.bin"); let disk = key("disk", true);
    let host = key("host", false); let transport = Arc::new(LocalTransport::default());
    transport.register_location(host.location.clone(), 1, 8).unwrap();
    transport.register_file_location(disk.location.clone(), &path, 1, 8, FileDurability::Buffered).unwrap();
    let store = store(transport);
    drop(block_on(store.initialize(&id(1), &disk, &[1; 8])).unwrap());
    // Fault injection against a file exclusively owned by this test.
    OpenOptions::new().write(true).open(&path).unwrap().set_len(0).unwrap();
    assert!(block_on(store.copy(&id(1), &disk, &host)).is_err());
    assert!(store.acquire(&id(1), &host).is_err());
    assert_eq!(store.snapshot(&id(1)).unwrap().len(), 1);
    // Failed target allocation has been returned to the one-slot host pool.
    assert_eq!(block_on(store.initialize(&id(2), &host, &[2; 8])).unwrap().read().unwrap(), vec![2; 8]);
}

#[test]
fn distinct_file_slots_support_concurrent_bidirectional_churn() {
    let dir = dir(); let transport = Arc::new(LocalTransport::default());
    let host = key("host", false); let disk = key("disk", true);
    transport.register_location(host.location.clone(), 16, 4096).unwrap();
    transport.register_file_location(disk.location.clone(), &dir.path().join("pool.bin"),
        16, 4096, FileDurability::Buffered).unwrap();
    let store = store(transport);
    let joins: Vec<_> = (0..8).map(|worker| {
        let store = store.clone(); let host = host.clone(); let disk = disk.clone();
        thread::spawn(move || {
            let (source, target) = if worker % 2 == 0 { (host, disk) } else { (disk, host) };
            for n in 0..25 {
                let id = id(worker * 25 + n); let bytes = vec![worker as u8; 4096];
                let a = block_on(store.initialize(&id, &source, &bytes)).unwrap();
                let b = block_on(store.copy(&id, &source, &target)).unwrap();
                assert_eq!(b.read().unwrap(), bytes);
                drop(a); drop(b);
                block_on(store.evict(&id, &source)).unwrap(); block_on(store.evict(&id, &target)).unwrap();
            }
        })
    }).collect();
    for join in joins { join.join().unwrap(); }
    assert_eq!(store.collect_empty(), 200);
}
