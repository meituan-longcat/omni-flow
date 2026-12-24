//! Existing-process-group collectives. This module never creates/destroys a
//! group. A startup-bound provider owns the original native reference; dropped
//! observers cannot cancel its accepted Work or authorize resource retirement.
use crate::service_abi::{ExecutionContract, NativeService};
use std::sync::Arc;
const MAGIC: &[u8; 5] = b"OFTC\x01";
const LIMIT: usize = crate::DEFAULT_MAX_FRAME_BYTES;
const GATHER: u8 = 1;
const MAX: u8 = 2;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub unconfirmed: bool,
    pub message: String,
}
impl Error {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            unconfirmed: false,
            message: message.into(),
        }
    }
    fn unknown(message: impl Into<String>) -> Self {
        Self {
            unconfirmed: true,
            message: message.into(),
        }
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Error {}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    pub rank: usize,
    pub members: Vec<i64>,
}
impl Identity {
    pub fn validate(&self) -> Result<(), Error> {
        if self.members.is_empty()
            || self.rank >= self.members.len()
            || self
                .members
                .len()
                .checked_mul(8)
                .and_then(|n| n.checked_add(48))
                .and_then(|width| width.checked_mul(self.members.len()))
                .is_none_or(|n| n > LIMIT)
            || self.members.iter().any(|rank| *rank < 0)
            || self
                .members
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != self.members.len()
        {
            return Err(Error::invalid(
                "invalid original process-group members/rank",
            ));
        }
        Ok(())
    }
    fn encode(&self) -> Vec<u8> {
        let mut value = Vec::new();
        put(&mut value, self.rank as u64);
        put(&mut value, self.members.len() as u64);
        for member in &self.members {
            value.extend_from_slice(&member.to_le_bytes());
        }
        value
    }
    fn decode(mut bytes: &[u8]) -> Result<Self, Error> {
        let rank = number(&mut bytes)?;
        let count = number(&mut bytes)?;
        if count > LIMIT / 64
            || bytes.len()
                != count
                    .checked_mul(8)
                    .ok_or_else(|| Error::unknown("group size overflow"))?
        {
            return Err(Error::unknown("invalid group identity reply"));
        }
        let members = bytes
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let value = Self { rank, members };
        value
            .validate()
            .map_err(|error| Error::unknown(error.message))?;
        Ok(value)
    }
}
fn put(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}
fn number(bytes: &mut &[u8]) -> Result<usize, Error> {
    let head = bytes
        .get(..8)
        .ok_or_else(|| Error::unknown("truncated collective frame"))?;
    let value = u64::from_le_bytes(head.try_into().unwrap());
    *bytes = &bytes[8..];
    usize::try_from(value).map_err(|_| Error::unknown("collective index overflow"))
}
fn reply(result: Result<Vec<u8>, Error>) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    match result {
        Ok(value) => {
            bytes.push(0);
            bytes.extend(value);
        }
        Err(error) => {
            bytes.push(if error.unconfirmed { 2 } else { 1 });
            bytes.extend(error.message.as_bytes());
        }
    }
    bytes
}
fn response(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    if bytes.get(..5) != Some(MAGIC.as_slice()) {
        return Err(Error::unknown("collective reply protocol mismatch"));
    }
    match bytes.get(5) {
        Some(0) => Ok(bytes[6..].to_vec()),
        Some(status @ (1 | 2)) => Err(Error {
            unconfirmed: *status == 2,
            message: String::from_utf8_lossy(&bytes[6..]).into_owned(),
        }),
        _ => Err(Error::unknown("collective reply status invalid")),
    }
}
/// Byte-only consumer across the existing versioned service ABI. No Rust
/// object, ProcessGroup pointer or new lifetime authority crosses extensions.
/// The original scheduler owner must serialize calls and await each receipt
/// before its next operation on this group, including direct SGLang collectives.
/// Concurrent service calls have no caller-order guarantee. Framing does not
/// establish cohort request identity; the consumer must validate full original
/// request identities and their order in the gathered payload.
#[derive(Clone)]
pub struct CollectiveClient {
    service: Arc<NativeService>,
    pub identity: Identity,
}
impl CollectiveClient {
    pub async fn bind(service: Arc<NativeService>) -> Result<Self, Error> {
        let service = service
            .native_only("native CPU collective", false)
            .map_err(Error::invalid)?;
        let mut frame = MAGIC.to_vec();
        frame.push(0);
        let value = service
            .call(&frame)
            .await
            .ok_or_else(|| Error::unknown("collective describe absent"))?
            .map_err(Error::unknown)?;
        let identity = Identity::decode(&response(&value)?)?;
        Ok(Self { service, identity })
    }
    fn call_frame(&self, kind: u8, sequence: u64, payload: &[u8]) -> Result<Vec<u8>, Error> {
        if payload.len() > LIMIT - 14 {
            return Err(Error::unknown(
                "collective service frame exceeds declared bound",
            ));
        }
        let mut frame = Vec::with_capacity(MAGIC.len() + 1 + 8 + payload.len());
        frame.extend_from_slice(MAGIC);
        frame.push(kind);
        put(&mut frame, sequence);
        frame.extend_from_slice(payload);
        Ok(frame)
    }
    async fn call(&self, kind: u8, sequence: u64, payload: &[u8]) -> Result<Vec<u8>, Error> {
        let frame = self.call_frame(kind, sequence, payload)?;
        let value = self
            .service
            .call(&frame)
            .await
            .ok_or_else(|| Error::unknown("collective reply absent"))?
            .map_err(Error::unknown)?;
        response(&value)
    }
    fn decode_gathered(&self, value: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let mut bytes = value;
        let mut rows = Vec::with_capacity(self.identity.members.len());
        for _ in &self.identity.members {
            let len = number(&mut bytes)?;
            let row = bytes
                .get(..len)
                .ok_or_else(|| Error::unknown("truncated gathered rank"))?;
            rows.push(row.to_vec());
            bytes = &bytes[len..];
        }
        if !bytes.is_empty() {
            return Err(Error::unknown("trailing gathered rank data"));
        }
        Ok(rows)
    }
    /// Rank order is the existing group order, not global-rank sorting. The
    /// consumer must validate actual cohort identity/order inside these rows;
    /// sequence/kind/length headers cannot detect equal-sized request swaps.
    pub async fn all_gather_bytes(
        &self,
        sequence: u64,
        payload: &[u8],
    ) -> Result<Vec<Vec<u8>>, Error> {
        let value = self.call(GATHER, sequence, payload).await?;
        self.decode_gathered(&value)
    }
    /// Synchronous observation on the original compute host without spawning a
    /// continuation worker task.
    pub fn observe_all_gather_bytes(
        &self,
        host: &crate::task::ComputeHostToken,
        sequence: u64,
        payload: &[u8],
    ) -> Result<Vec<Vec<u8>>, Error> {
        let frame = self.call_frame(GATHER, sequence, payload)?;
        let pending = self.service.call(&frame);
        let value = host
            .observe(pending)
            .map_err(Error::unknown)?
            .ok_or_else(|| Error::unknown("collective reply absent"))?
            .map_err(Error::unknown)?;
        let decoded = response(&value)?;
        self.decode_gathered(&decoded)
    }
    /// Only use after establishing that all ranks refer to the same original
    /// cohort and numeric positions. A MAX reduction cannot establish identity.
    pub async fn all_reduce_max_i64(
        &self,
        sequence: u64,
        values: &[i64],
    ) -> Result<Vec<i64>, Error> {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let result = self.call(MAX, sequence, &bytes).await?;
        if result.len() != bytes.len() {
            return Err(Error::unknown("native MAX result shape differs"));
        }
        Ok(result
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }
}

#[cfg(feature = "torch-collective")]
#[path = "torch_collective/provider.rs"]
mod provider;
#[cfg(feature = "torch-collective")]
pub use provider::Group;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identity_preserves_group_order_and_rejects_duplicates() {
        let value = Identity {
            rank: 1,
            members: vec![9, 2, 17],
        };
        assert_eq!(Identity::decode(&value.encode()).unwrap(), value);
        assert!(Identity {
            rank: 0,
            members: vec![2, 2]
        }
        .validate()
        .is_err());
        assert!(Identity {
            rank: 1,
            members: vec![2]
        }
        .validate()
        .is_err());
    }
    #[test]
    fn reply_keeps_unknown_separate_from_preflight_rejection() {
        for error in [
            Error::unknown("fence absent"),
            Error::invalid("invalid topology"),
        ] {
            assert_eq!(response(&reply(Err(error.clone()))), Err(error));
        }
        assert!(response(b"OFTC\x02\0").unwrap_err().unconfirmed);
        assert!(Identity::decode(&[0; 7]).is_err());
    }
}
