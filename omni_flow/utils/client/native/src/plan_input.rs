//! Public audit plans contain redacted header values. Credentials arrive on an
//! inherited anonymous descriptor, never through persistent files or argv.
use crate::Error;
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::Value;
use std::{collections::HashSet, io::Read, os::fd::FromRawFd, path::Path};

const FD_ENV: &str = "OMNI_BENCHMARK_PRIVATE_HEADERS_FD";
const REDACTED: &str = "[REDACTED]";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Credentials {
    version: u32,
    values: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bindings {
    version: u32,
    bindings: Vec<Binding>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    pointer: String,
    slot: usize,
}
fn take_credentials() -> Result<Option<Credentials>, Error> {
    let Some(value) = std::env::var_os(FD_ENV) else {
        return Ok(None);
    };
    std::env::remove_var(FD_ENV);
    let descriptor: i32 = value
        .to_str()
        .and_then(|v| v.parse().ok())
        .filter(|fd| *fd >= 3)
        .ok_or("invalid private header descriptor")?;
    if unsafe { libc::fcntl(descriptor, libc::F_GETFD) } < 0 {
        return Err("private header descriptor is not open".into());
    }
    // Ownership transfers from exec to this reader. Closing on every path also
    // handles malformed plans and deserialization failures before any network IO.
    let file = unsafe { std::fs::File::from_raw_fd(descriptor) };
    let mut input = Vec::new();
    file.take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut input)
        .map_err(|_| "cannot read private header descriptor")?;
    if input.len() > 16 * 1024 * 1024 {
        return Err("private header envelope is too large".into());
    }
    let credentials: Credentials =
        serde_json::from_slice(&input).map_err(|_| "invalid private header envelope")?;
    if credentials.version != 1 {
        return Err("unsupported private header envelope".into());
    }
    Ok(Some(credentials))
}

pub(crate) fn read<T: DeserializeOwned>(path: &Path) -> Result<T, Error> {
    let credentials = take_credentials()?;
    let mut plan: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let object = plan
        .as_object_mut()
        .ok_or("native plan must be an object")?;
    let references = object.remove("_private_headers");
    let private = references.is_some();
    match (references, credentials) {
        (None, None) => {}
        (Some(references), Some(credentials)) => {
            let references: Bindings = serde_json::from_value(references)
                .map_err(|_| "invalid private header bindings")?;
            if references.version != 1 || references.bindings.is_empty() {
                return Err("invalid private header bindings".into());
            }
            let mut seen = HashSet::new();
            let mut used = HashSet::new();
            for reference in references.bindings {
                let Some((parent, field)) = reference.pointer.rsplit_once('/') else {
                    return Err("invalid private header binding target".into());
                };
                if !parent.ends_with("/headers")
                    || field.is_empty()
                    || !seen.insert(reference.pointer.clone())
                {
                    return Err("invalid/duplicate private header binding target".into());
                }
                let value = credentials
                    .values
                    .get(reference.slot)
                    .ok_or("private header binding slot is missing")?;
                let target = plan
                    .pointer_mut(&reference.pointer)
                    .ok_or("private header binding target is missing")?;
                if target.as_str() != Some(REDACTED) {
                    return Err("private header audit placeholder is invalid".into());
                }
                *target = Value::String(value.clone());
                used.insert(reference.slot);
            }
            if used.len() != credentials.values.len() {
                return Err("private header envelope contains unused values".into());
            }
        }
        (Some(_), None) => {
            return Err("private request headers require an inherited credential channel".into())
        }
        (None, Some(_)) => return Err("credential channel has no private header bindings".into()),
    }
    // Keep credential-bearing serde diagnostics out of process stderr. Detailed
    // public plan/schema diagnostics remain available when there are no secrets.
    serde_json::from_value(plan).map_err(|error| {
        if private {
            "invalid native plan schema after private header resolution".into()
        } else {
            error.into()
        }
    })
}

/// Only audit metadata is redacted; wire headers and response payloads retain
/// their protocol semantics. Never persist authentication/cookie material.
pub(crate) fn audit_response_header(name: &str, value: &str) -> String {
    let lowered = name.to_ascii_lowercase();
    let protected = lowered
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|part| {
            matches!(
                part,
                "auth"
                    | "authorization"
                    | "authentication"
                    | "authenticate"
                    | "cookie"
                    | "token"
                    | "secret"
                    | "credential"
                    | "key"
                    | "apikey"
                    | "signature"
            )
        })
        || lowered.contains("api-key")
        || lowered.contains("api_key");
    if protected {
        REDACTED.to_owned()
    } else {
        value.to_owned()
    }
}
