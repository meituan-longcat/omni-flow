//! Native timeline, bounded traces, aggregation and process profiling state.
/// Opt-in, bounded diagnostics shared by statically linked native adapters.
pub mod first_output;
pub mod aggregate;
pub mod analyze;
pub mod collector;
pub mod http;
pub mod compute;
pub mod config;
pub mod event;
pub(crate) mod float;
pub mod probes;
pub mod profiler;
pub mod profiler_coordinator;
pub mod recorder;
pub mod report;
pub mod resources;
pub mod stats;
pub mod trace;
pub use aggregate::{Aggregator, StatSnapshot};
pub use event::{Event, Span, SpanKey};
pub use recorder::TimelineRecorder;

pub fn monotonic_now() -> f64 {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct Timespec {
            seconds: std::os::raw::c_long,
            nanos: std::os::raw::c_long,
        }
        unsafe extern "C" {
            fn clock_gettime(
                clock: std::os::raw::c_int,
                time: *mut Timespec,
            ) -> std::os::raw::c_int;
        }
        let mut time = Timespec {
            seconds: 0,
            nanos: 0,
        };
        // CLOCK_MONOTONIC is also the domain used by Python's time.monotonic.
        if unsafe { clock_gettime(1, &mut time) } == 0 {
            return time.seconds as f64 + time.nanos as f64 * 1e-9;
        }
    }
    use std::sync::OnceLock;
    use std::time::Instant;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}
pub fn wall_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
pub fn unique_hex() -> String {
    use std::io::Read;
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    };
    fn splitmix64(mut state: u64) -> u64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        state ^ (state >> 31)
    }
    static SEED: OnceLock<(u64, u64)> = OnceLock::new();
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let (seed_lo, seed_hi) = *SEED.get_or_init(|| {
        let mut bytes = [0u8; 16];
        if std::fs::File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(&mut bytes))
            .is_err()
        {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            bytes = stamp.to_be_bytes();
            let pid = u64::from(std::process::id()).to_be_bytes();
            for (index, byte) in pid.iter().enumerate() {
                bytes[index + 8] ^= byte;
            }
        }
        (
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        )
    });
    let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
    let high = splitmix64(seed_lo ^ sequence);
    let low = splitmix64(seed_hi ^ sequence.rotate_left(32));
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&high.to_be_bytes());
    bytes[8..].copy_from_slice(&low.to_be_bytes());
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}
pub fn runtime_diagnostics_enabled() -> bool {
    std::env::var("OMNI_FLOW_RUNTIME_DIAGNOSTICS")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}
pub fn bounded_items<T: ToString>(items: impl IntoIterator<Item = T>, limit: usize) -> Vec<String> {
    let mut items = items.into_iter();
    let mut out: Vec<_> = items.by_ref().take(limit).map(|v| v.to_string()).collect();
    if items.next().is_some() {
        out.push("...+more".into());
    }
    out
}

fn allowed_export_roots(primary_env: &str, default_subdir: &str) -> Vec<std::path::PathBuf> {
    let mut roots = Vec::new();
    for env_key in [
        primary_env,
        "OMNI_FLOW_OBSERVABILITY_EXPORT_DIR",
        "OMNI_WEBUI_TIMELINE_PROFILE_DIR",
        "OMNI_FLOW_PROFILER_DIR",
    ] {
        if let Ok(raw) = std::env::var(env_key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let path = std::path::PathBuf::from(trimmed);
                if !roots.contains(&path) {
                    roots.push(path);
                }
            }
        }
    }
    let tmp_root = std::env::temp_dir();
    roots.push(tmp_root.join(default_subdir));
    roots.push(tmp_root);
    roots
}

fn canonicalize_with_existing_ancestor(
    path: &std::path::Path,
) -> std::result::Result<std::path::PathBuf, String> {
    let mut existing = path.to_path_buf();
    let mut tail = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Err(format!("invalid export path: {}", path.display()));
        };
        tail.push(name.to_os_string());
        if !existing.pop() {
            return Err(format!(
                "export path has no existing ancestor: {}",
                path.display()
            ));
        }
    }
    let mut resolved = std::fs::canonicalize(&existing).map_err(|err| {
        format!(
            "unable to canonicalize export ancestor '{}': {err}",
            existing.display()
        )
    })?;
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

pub(crate) fn validate_export_target(
    raw: &str,
    primary_env: &str,
    default_subdir: &str,
    allowed_extensions: Option<&[&str]>,
) -> std::result::Result<std::path::PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("export path must be a non-empty string without NUL bytes".into());
    }
    let candidate_raw = std::path::PathBuf::from(raw);
    for component in candidate_raw.components() {
        if matches!(component, std::path::Component::ParentDir) {
            return Err("export path must not contain '..'".into());
        }
    }
    if let Some(exts) = allowed_extensions {
        let ext_ok = candidate_raw
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|ext| exts.iter().any(|allowed| ext.eq_ignore_ascii_case(allowed)));
        if !ext_ok {
            return Err(format!("export path must end with one of {:?}", exts));
        }
    }
    let roots = allowed_export_roots(primary_env, default_subdir);
    let candidate = if candidate_raw.is_absolute() {
        candidate_raw
    } else {
        roots
            .first()
            .cloned()
            .unwrap_or_else(|| std::env::temp_dir().join(default_subdir))
            .join(candidate_raw)
    };
    let resolved = canonicalize_with_existing_ancestor(&candidate)?;
    for root in &roots {
        if let Ok(canonical_root) = canonicalize_with_existing_ancestor(root) {
            if resolved.starts_with(&canonical_root) {
                return Ok(resolved);
            }
        }
    }
    Err(format!(
        "export path '{}' is outside allowed observability export directories",
        raw
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn unique_hex_generates_distinct_lowercase_uuid_v4_hex_ids() {
        let mut seen = HashSet::with_capacity(2048);
        for _ in 0..2048 {
            let id = unique_hex();
            assert_eq!(id.len(), 32);
            assert!(id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
            assert_eq!(id.as_bytes()[12], b'4');
            assert!(seen.insert(id));
        }
    }
}
