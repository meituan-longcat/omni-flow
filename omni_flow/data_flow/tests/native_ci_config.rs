use std::{path::PathBuf, process::Command};

fn gate() -> (tempfile::TempDir, PathBuf, Command) {
    let dir = tempfile::tempdir().unwrap(); let artifact = dir.path().join("not-started");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut command = Command::new("bash");
    command.arg(root.join("scripts/ci_native_transfer.sh")).arg(&artifact)
        // Existing file used only to get past argument validation. Every case
        // must reject configuration BEFORE loading/checking any SDK or running CI.
        .env("OMNI_FLOW_V2_TRANSFER_LIBRARY", root.join("Cargo.toml"))
        .env_remove("OMNI_FLOW_V2_TRANSFER_PROTOCOL").env_remove("OMNI_FLOW_V2_TRANSFER_HOST")
        .env_remove("MC_FORCE_TCP").env_remove("OMNI_FLOW_V2_NATIVE_DEVICE_TESTS").env_remove("OMNI_FLOW_V2_CUDA_DEVICE");
    (dir, artifact, command)
}

#[test]
fn native_ci_never_silently_defaults_or_falls_back_to_tcp() {
    for protocol in [None, Some("invalid")] {
        let (_dir, artifact, mut command) = gate();
        if let Some(protocol) = protocol { command.env("OMNI_FLOW_V2_TRANSFER_PROTOCOL", protocol); }
        let output = command.output().unwrap();
        assert!(!output.status.success()); assert!(!artifact.exists());
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains("Explicitly select") || message.contains("Protocol must be"));
    }
}

#[test]
fn native_rdma_ci_requires_data_ip_and_rejects_force_tcp_even_when_zero() {
    for force in [false, true] {
        let (_dir, artifact, mut command) = gate();
        command.env("OMNI_FLOW_V2_TRANSFER_PROTOCOL", "rdma");
        if force { command.env("OMNI_FLOW_V2_TRANSFER_HOST", "127.0.0.1").env("MC_FORCE_TCP", "0"); }
        let output = command.output().unwrap();
        assert!(!output.status.success()); assert!(!artifact.exists());
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains(if force { "conflicts with MC_FORCE_TCP" } else { "explicit local data IP" }));
    }
}

#[test]
fn combined_native_ci_requires_explicit_valid_device_selection() {
    for ordinal in [None, Some("-1"), Some("all")] {
        let (_dir, artifact, mut command) = gate();
        command.env("OMNI_FLOW_V2_TRANSFER_PROTOCOL", "tcp").env("OMNI_FLOW_V2_NATIVE_DEVICE_TESTS", "1");
        if let Some(ordinal) = ordinal { command.env("OMNI_FLOW_V2_CUDA_DEVICE", ordinal); }
        let output = command.output().unwrap();
        assert!(!output.status.success()); assert!(!artifact.exists());
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains("Explicit CUDA device") || message.contains("Invalid CUDA ordinal"));
    }
}

#[test]
fn provider_gate_rejects_invalid_mode_profile_and_missing_full_transport_before_build() {
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for (mode,profile,message) in [
        ("invalid","debug","Expected cpu, cuda or full"),
        ("cpu","invalid","Expected debug, release or fast profile"),
        ("full","debug","Full gate requires an explicit TransferEngine library"),
    ] {
        let dir=tempfile::tempdir().unwrap();let artifact=dir.path().join("not-started");
        let output=Command::new("bash").arg(root.join("scripts/ci_native_sdk.sh"))
            .arg(&artifact).arg(mode).env("OMNI_FLOW_V2_BUILD_PROFILE",profile)
            .env_remove("OMNI_FLOW_V2_TRANSFER_LIBRARY").output().unwrap();
        assert!(!output.status.success());assert!(!artifact.exists());
        assert!(String::from_utf8_lossy(&output.stderr).contains(message),"{:?}",output);
    }
}

#[test]
fn provider_gate_cannot_overwrite_an_existing_artifact_directory() {
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR"));let artifact=tempfile::tempdir().unwrap();
    let marker=artifact.path().join("keep");std::fs::write(&marker,b"previous evidence").unwrap();
    let output=Command::new("bash").arg(root.join("scripts/ci_native_sdk.sh"))
        .arg(artifact.path()).arg("cpu").output().unwrap();
    assert!(!output.status.success());assert_eq!(std::fs::read(marker).unwrap(),b"previous evidence");
    assert!(String::from_utf8_lossy(&output.stderr).contains("absolute and new"));
}
