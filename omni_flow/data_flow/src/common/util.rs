//! Shared zero-allocation JSON digesting and process-cached diagnostic flags.
use crate::types::{DataFlowError, Result};
use serde::Serialize;
use std::sync::OnceLock;

struct BoundedHasher {
    hasher: blake3::Hasher,
    written: usize,
    limit: usize,
    overflow: bool,
}

impl std::io::Write for BoundedHasher {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self.written.checked_add(buf.len()) {
            Some(next) if next <= self.limit => {
                self.written = next;
                self.hasher.update(buf);
                Ok(buf.len())
            }
            _ => {
                self.overflow = true;
                Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "payload bound exceeded"))
            }
        }
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

/// Stream canonical JSON directly into blake3 without intermediate Vec<u8> allocation.
pub(crate) fn hash_json_bounded<T: Serialize + ?Sized>(value: &T, limit: usize) -> Result<([u8; 32], usize)> {
    let mut sink = BoundedHasher {
        hasher: blake3::Hasher::new(),
        written: 0,
        limit,
        overflow: false,
    };
    if let Err(error) = serde_json::to_writer(&mut sink, value) {
        if sink.overflow {
            return Err(DataFlowError::Invalid("request payload bounds".into()));
        }
        return Err(error.into());
    }
    Ok((*sink.hasher.finalize().as_bytes(), sink.written))
}

/// Stream canonical JSON directly into blake3 without a byte cap.
pub(crate) fn hash_json<T: Serialize + ?Sized>(value: &T) -> Result<[u8; 32]> {
    let mut hasher = blake3::Hasher::new();
    serde_json::to_writer(&mut hasher, value)?;
    Ok(*hasher.finalize().as_bytes())
}

pub(crate) fn ttft_diagnostics_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref() == Some(std::ffi::OsStr::new("1")))
}

pub(crate) fn transfer_diagnostics_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| matches!(std::env::var("OMNI_FLOW_TRANSFER_DIAGNOSTICS").as_deref(), Ok("1" | "true" | "yes" | "on")))
}

pub(crate) fn trace_reclaim_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OMNI_FLOW_V2_TRACE_RECLAIM").is_some())
}

fn clock_ns(id: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // Linux clocks used by Python monotonic_ns/time_ns, not Instant's opaque origin.
    assert_eq!(unsafe { libc::clock_gettime(id, &mut ts) }, 0);
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// Host monotonic clock shared across data_flow layers without upward service imports.
pub fn monotonic_ns() -> u64 { clock_ns(libc::CLOCK_MONOTONIC) }

/// Thread CPU clock for synchronous-phase micro-diagnostics.
pub fn thread_cpu_ns() -> u64 { clock_ns(libc::CLOCK_THREAD_CPUTIME_ID) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streaming_json_hash_matches_buffered_blake3_and_enforces_limit() {
        let sample = ("kind", vec![1u64, 2, 3, 4], "payload");
        let expected_bytes = serde_json::to_vec(&sample).unwrap();
        let expected_hash = *blake3::hash(&expected_bytes).as_bytes();
        assert_eq!(hash_json(&sample).unwrap(), expected_hash);
        let (digest, len) = hash_json_bounded(&sample, expected_bytes.len()).unwrap();
        assert_eq!(digest, expected_hash);
        assert_eq!(len, expected_bytes.len());
        assert!(matches!(hash_json_bounded(&sample, expected_bytes.len() - 1), Err(DataFlowError::Invalid(_))));
    }
}
pub(crate) fn next_entropy16() -> [u8; 16] {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEED: OnceLock<[u8; 32]> = OnceLock::new();
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seed = SEED.get_or_init(|| {
        let mut bytes = [0u8; 32];
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let _ = std::io::Read::read_exact(&mut f, &mut bytes);
        }
        bytes
    });
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = blake3::Hasher::new_keyed(seed);
    hasher.update(&seq.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    out
}
