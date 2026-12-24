use omni_flow_data_flow_v2::{Transport, global_param::local_transport::LocalTransport,
    memory::{Location, StorageMedium, FileDurability}, global_param::replicas::Completion};

fn location(name: &str, file: bool) -> Location {
    Location { endpoint: "local".into(), epoch: 1, pool: name.into(), storage: if file {
        StorageMedium::File { volume: "test".into() }
    } else { StorageMedium::Host { numa: None, pinned: false } } }
}

#[test]
fn every_host_file_route_supports_batched_fanout_and_same_pool_copy() {
    for source_file in [false, true] { for target_file in [false, true] {
        let dir = tempfile::tempdir().unwrap(); let t = std::sync::Arc::new(LocalTransport::default());
        let size = 1024 * 1024 + 11;
        let source = location("source", source_file); let target = location("target", target_file);
        for (loc, file) in [(&source, source_file), (&target, target_file)] {
            if file { t.register_file_location(loc.clone(), &dir.path().join(&loc.pool), 3, size, FileDurability::SyncData).unwrap(); }
            else { t.register_location(loc.clone(), 3, size).unwrap(); }
        }
        let src = t.allocate_replicas(&source, size, 3).unwrap();
        let dst = t.allocate_replicas(&target, size, 3).unwrap();
        let bytes: Vec<_> = (0..size).map(|n| (n % 251) as u8).collect();
        assert!(matches!(t.write_replica(&src[0], &bytes), Completion::Complete));
        let copies = vec![(src[0].clone(), src[1].clone()), (src[0].clone(), dst[0].clone()), (src[0].clone(), dst[1].clone())];
        assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async((&copies).to_vec())), Completion::Complete));
        for (_, target) in &copies { assert_eq!(t.read_replica(target).unwrap(), bytes); }
        t.free_replicas(&src).unwrap(); t.free_replicas(&dst).unwrap();
    } }
}

#[test]
fn invalid_tail_and_aliases_fail_before_any_batch_bytes_change() {
    let t = std::sync::Arc::new(LocalTransport::default()); let loc = location("pool", false);
    t.register_location(loc.clone(), 4, 64).unwrap();
    let a = t.allocate_replicas(&loc, 64, 4).unwrap();
    for (i, allocation) in a.iter().enumerate() {
        assert!(matches!(t.write_replica(allocation, &[i as u8; 64]), Completion::Complete));
    }
    let mut forged = a[3].clone(); forged.generation += 1;
    for copies in [
        vec![(a[0].clone(), a[1].clone()), (a[2].clone(), forged)],
        vec![(a[0].clone(), a[1].clone()), (a[2].clone(), a[1].clone())],
        vec![(a[0].clone(), a[1].clone()), (a[1].clone(), a[2].clone())],
    ] {
        assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async((&copies).to_vec())), Completion::FailedSafe(_)));
        for (i, allocation) in a.iter().enumerate() { assert_eq!(t.read_replica(allocation).unwrap(), vec![i as u8; 64]); }
    }
    t.free_replicas(&a).unwrap();
}

#[test]
fn concurrent_host_file_batch_roundtrip_preserves_all_pages() {
    let dir = tempfile::tempdir().unwrap();
    let t = std::sync::Arc::new(LocalTransport::default());
    let host = location("host-batch", false);
    let file = location("file-batch", true);
    let count = 64usize;
    let size = 64 * 1024usize;
    t.register_location(host.clone(), count * 2, size).unwrap();
    t.register_file_location(file.clone(), &dir.path().join("batch.bin"), count, size, FileDurability::Buffered).unwrap();
    let src = t.allocate_replicas(&host, size, count).unwrap();
    let disk = t.allocate_replicas(&file, size, count).unwrap();
    let dst = t.allocate_replicas(&host, size, count).unwrap();
    for (index, allocation) in src.iter().enumerate() {
        let pattern = vec![(index % 251) as u8; size];
        assert!(matches!(t.write_replica(allocation, &pattern), Completion::Complete));
    }
    let offload: Vec<_> = src.iter().cloned().zip(disk.iter().cloned()).collect();
    assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async(offload)), Completion::Complete));
    let reload: Vec<_> = disk.iter().cloned().zip(dst.iter().cloned()).collect();
    assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async(reload)), Completion::Complete));
    for (index, allocation) in dst.iter().enumerate() {
        let actual = t.read_replica(allocation).unwrap();
        assert_eq!(actual.len(), size);
        assert!(actual.iter().all(|&b| b == (index % 251) as u8), "page {index} mismatch");
    }
    t.free_replicas(&src).unwrap();
    t.free_replicas(&disk).unwrap();
    t.free_replicas(&dst).unwrap();
}
