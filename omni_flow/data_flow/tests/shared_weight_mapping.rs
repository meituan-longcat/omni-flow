//! Native CPU file mapping contract; CUDA IPC is a separate pending migration.
use omni_flow_data_flow_v2::weight_share::mapped::MappedWeight;
use std::{io::Write, sync::Arc, thread};

#[test]
fn independent_mappings_read_same_weight_artifact_without_copy() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    let bytes: Vec<_> = (0..8192).map(|i| (i % 251) as u8).collect();
    file.write_all(&bytes).unwrap(); file.flush().unwrap();
    // The fixture is fully written before mapping and remains immutable.
    let a = Arc::new(unsafe { MappedWeight::open_immutable(file.path()) }.unwrap());
    let b = unsafe { MappedWeight::open_immutable(file.path()) }.unwrap();
    assert_eq!(a.bytes(), b.bytes());
    let mut readers = Vec::new();
    for _ in 0..8 {
        let lease = a.clone();
        readers.push(thread::spawn(move || lease.bytes().iter().map(|v| *v as u64).sum::<u64>()));
    }
    drop(a);
    for reader in readers { assert_eq!(reader.join().unwrap(), bytes.iter().map(|v| *v as u64).sum::<u64>()); }
}

#[test]
fn empty_weight_file_is_rejected() {
    let file = tempfile::NamedTempFile::new().unwrap();
    assert!(unsafe { MappedWeight::open_immutable(file.path()) }.is_err());
}

#[test]
fn sealed_mapping_cannot_be_modified_or_truncated() {
    let mapping = MappedWeight::from_bytes(&[1,2,3,4]).unwrap();
    let path = mapping.sealed_process_path();
    let mut writable = std::fs::OpenOptions::new().read(true).write(true).open(&path).unwrap();
    assert!(writable.write_all(&[9]).is_err()); assert!(writable.set_len(1).is_err());
    assert!(writable.set_len(8).is_err());
    let second = MappedWeight::open_sealed(&path).unwrap();
    drop(mapping); assert_eq!(second.bytes(),&[1,2,3,4]);
    let file = tempfile::NamedTempFile::new().unwrap();
    assert!(MappedWeight::open_sealed(file.path()).is_err());
}

#[test]
fn child_process_imports_kernel_sealed_weight() {
    const KEY: &str = "OMNI_V2_TEST_SEALED_WEIGHT";
    if let Some(path) = std::env::var_os(KEY) {
        let mapping = MappedWeight::open_sealed(std::path::Path::new(&path)).unwrap();
        assert_eq!(mapping.bytes(), &[4,3,2,1]); return;
    }
    let mapping = MappedWeight::from_bytes(&[4,3,2,1]).unwrap();
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_process_imports_kernel_sealed_weight"])
        .env(KEY,mapping.sealed_process_path()).status().unwrap();
    assert!(status.success()); assert_eq!(mapping.bytes(),&[4,3,2,1]);
}

#[test]
fn child_process_maps_same_immutable_weight_file() {
    const KEY: &str = "OMNI_V2_TEST_IMMUTABLE_WEIGHT";
    if let Some(path) = std::env::var_os(KEY) {
        // Parent created the immutable fixture and keeps it alive until exit.
        let mapping = unsafe { MappedWeight::open_immutable(std::path::Path::new(&path)) }.unwrap();
        assert_eq!(mapping.bytes(), &[9,8,7,6]);
        return;
    }
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&[9,8,7,6]).unwrap(); file.flush().unwrap();
    let parent = unsafe { MappedWeight::open_immutable(file.path()) }.unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_process_maps_same_immutable_weight_file"])
        .env(KEY, file.path()).spawn().unwrap();
    assert_eq!(parent.bytes(), &[9,8,7,6]);
    assert!(child.wait().unwrap().success());
}
