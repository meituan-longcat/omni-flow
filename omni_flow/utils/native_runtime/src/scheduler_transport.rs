//! Address-free sender protocol over the shared retained ServiceV2 ABI.
//! It proves transport acceptance only, never model/MM physical completion.
use crate::{
    io::scheduler_transport::{Frames, Handle, Kind},
    promise::Promise,
    service_abi::{ExecutionContract, ExportedService, NativeService, Service, ServiceFuture},
};
use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};
const MAGIC: &[u8; 4] = b"OMST";
pub const VERSION: u32 = 1;
#[derive(Clone, Debug)]
pub struct Failure {
    pub unknown: bool,
    pub message: String,
}
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Failure {}
impl Failure {
    fn invalid(message: impl ToString) -> Self {
        Self {
            unknown: false,
            message: message.to_string(),
        }
    }
    pub fn unknown(message: impl ToString) -> Self {
        Self {
            unknown: true,
            message: message.to_string(),
        }
    }
}
pub type Result<T> = std::result::Result<T, Failure>;
pub enum Command {
    Describe,
    Send(Frames),
    Close,
}
pub enum Reply {
    Capabilities(Kind),
    Accepted,
    Closed,
    Failed(Failure),
}
fn header(tag: u8) -> Vec<u8> {
    let mut value = MAGIC.to_vec();
    value.extend_from_slice(&VERSION.to_le_bytes());
    value.push(tag);
    value
}
fn block(out: &mut Vec<u8>, data: &[u8]) -> Result<()> {
    let size = out
        .len()
        .checked_add(8)
        .and_then(|s| s.checked_add(data.len()))
        .filter(|s| *s <= crate::DEFAULT_MAX_FRAME_BYTES)
        .ok_or_else(|| Failure::invalid("scheduler service frame bound"))?;
    out.reserve(size - out.len());
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
    Ok(())
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (value, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| Failure::invalid("truncated scheduler service frame"))?;
        self.0 = rest;
        Ok(value)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn block(&mut self) -> Result<&'a [u8]> {
        let size = u64::from_le_bytes(self.take(8)?.try_into().map_err(Failure::invalid)?);
        self.take(usize::try_from(size).map_err(Failure::invalid)?)
    }
    fn end(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(Failure::invalid("trailing scheduler service frame"))
        }
    }
}
fn read(frame: &[u8]) -> Result<(u8, Reader<'_>)> {
    if frame.len() > crate::DEFAULT_MAX_FRAME_BYTES {
        return Err(Failure::invalid("scheduler service frame bound"));
    }
    let mut value = Reader(frame);
    if value.take(4)? != MAGIC || value.take(4)? != VERSION.to_le_bytes() {
        return Err(Failure::invalid(
            "scheduler sender protocol/version differs",
        ));
    }
    Ok((value.byte()?, value))
}
impl Command {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = header(match self {
            Self::Describe => 0,
            Self::Send(_) => 1,
            Self::Close => 2,
        });
        if let Self::Send(frames) = self {
            if frames.is_empty() || frames.len() > 2 {
                return Err(Failure::invalid("scheduler frame count"));
            }
            out.push(frames.len() as u8);
            for frame in frames {
                block(&mut out, frame)?
            }
        }
        Ok(out)
    }
    pub fn decode(frame: &[u8]) -> Result<Self> {
        let (tag, mut input) = read(frame)?;
        let value = match tag {
            0 => Self::Describe,
            1 => {
                let count = input.byte()?;
                if !(1..=2).contains(&count) {
                    return Err(Failure::invalid("scheduler frame count"));
                }
                let mut frames = vec![];
                for _ in 0..count {
                    frames.push(input.block()?.to_vec())
                }
                Self::Send(frames)
            }
            2 => Self::Close,
            _ => return Err(Failure::invalid("scheduler command tag")),
        };
        input.end()?;
        Ok(value)
    }
}
impl Reply {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = header(match self {
            Self::Capabilities(_) => 10,
            Self::Accepted => 11,
            Self::Closed => 12,
            Self::Failed(_) => 13,
        });
        match self {
            Self::Capabilities(kind) => out.push(kind.wire()),
            Self::Failed(error) => {
                out.push(u8::from(error.unknown));
                block(&mut out, error.message.as_bytes())?
            }
            _ => {}
        }
        Ok(out)
    }
    pub fn decode(frame: &[u8]) -> Result<Self> {
        let (tag, mut input) = read(frame)?;
        let value = match tag {
            10 => Self::Capabilities(match input.byte()? {
                1 => Kind::Dealer,
                2 => Kind::Push,
                3 => Kind::Ring,
                4 => Kind::GenerationRing,
                _ => return Err(Failure::invalid("scheduler sender kind")),
            }),
            11 => Self::Accepted,
            12 => Self::Closed,
            13 => {
                let unknown = match input.byte()? {
                    0 => false,
                    1 => true,
                    _ => return Err(Failure::invalid("scheduler error flag")),
                };
                Self::Failed(Failure {
                    unknown,
                    message: String::from_utf8(input.block()?.to_vec())
                        .map_err(Failure::invalid)?,
                })
            }
            _ => return Err(Failure::invalid("scheduler reply tag")),
        };
        input.end()?;
        Ok(value)
    }
}
struct SocketSender(Handle);
impl Service for SocketSender {
    fn execution_contract(&self) -> ExecutionContract {
        ExecutionContract::NATIVE
    }
    fn call(&self, frame: Vec<u8>) -> ServiceFuture {
        let handle = self.0.clone();
        Box::pin(async move {
            let result = match Command::decode(&frame) {
                Ok(Command::Describe) => Reply::Capabilities(handle.kind()),
                Ok(Command::Send(frames)) => match handle.send(frames).await {
                    Ok(()) => Reply::Accepted,
                    Err(error) => Reply::Failed(Failure::unknown(error)),
                },
                Ok(Command::Close) => match handle.close_owned().await {
                    Ok(()) => Reply::Closed,
                    Err(error) => Reply::Failed(Failure::unknown(error)),
                },
                Err(error) => Reply::Failed(error),
            };
            result.encode().unwrap_or_default()
        })
    }
}
pub fn export_socket(handle: Handle) -> ExportedService {
    ExportedService::new(Arc::new(SocketSender(handle)))
}
#[derive(Clone)]
pub struct Client {
    service: Arc<NativeService>,
    pub kind: Kind,
}
impl Client {
    pub async fn bind(service: Arc<NativeService>) -> Result<Self> {
        let service = service
            .native_only("scheduler response sender", false)
            .map_err(Failure::invalid)?;
        let reply = service
            .call(&Command::Describe.encode()?)
            .await
            .ok_or_else(|| Failure::unknown("scheduler sender description absent"))?
            .map_err(Failure::unknown)?;
        match Reply::decode(&reply)? {
            Reply::Capabilities(kind) => Ok(Self { service, kind }),
            Reply::Failed(error) => Err(error),
            _ => Err(Failure::invalid("scheduler sender description differs")),
        }
    }
    pub fn submit(&self, frames: Frames) -> Result<Receipt> {
        let bytes = Command::Send(frames).encode()?;
        Ok(Receipt {
            completion: self.service.call(&bytes),
            observed: None,
        })
    }
    pub async fn close(&self) -> Result<()> {
        let reply = self
            .service
            .call(&Command::Close.encode()?)
            .await
            .ok_or_else(|| Failure::unknown("scheduler sender close absent"))?
            .map_err(Failure::unknown)?;
        match Reply::decode(&reply)? {
            Reply::Closed => Ok(()),
            Reply::Failed(error) => Err(error),
            _ => Err(Failure::unknown("scheduler sender close reply differs")),
        }
    }
}
/// Original service-owned completion observation, stored on the existing RPC
/// entry. It neither cancels sending on Drop nor creates another receipt owner.
pub struct Receipt {
    completion: Promise<std::result::Result<Vec<u8>, String>>,
    observed: Option<Result<()>>,
}
impl Receipt {
    pub fn observe(&mut self) -> Option<Result<()>> {
        self.observe_with_waker(Waker::noop())
    }
    pub fn observe_with_waker(&mut self, waker: &Waker) -> Option<Result<()>> {
        if let Some(result) = &self.observed {
            return Some(result.clone());
        }
        let mut context = Context::from_waker(waker);
        let result = match Pin::new(&mut self.completion).poll(&mut context) {
            Poll::Pending => return None,
            Poll::Ready(None) => Err(Failure::unknown("scheduler send acceptance absent")),
            Poll::Ready(Some(Err(error))) => Err(Failure::unknown(error)),
            Poll::Ready(Some(Ok(reply))) => match Reply::decode(&reply) {
                Ok(Reply::Accepted) => Ok(()),
                Ok(Reply::Failed(error)) => Err(error),
                Ok(_) => Err(Failure::unknown("scheduler send acceptance differs")),
                Err(error) => Err(Failure::unknown(error.message)),
            },
        };
        self.observed = Some(result.clone());
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sender_protocol_preserves_multipart_empty_data_and_rejects_corruption() {
        for frames in [vec![vec![]], vec![vec![1; 8], vec![0, 255, 2, 3]]] {
            let bytes = Command::Send(frames.clone()).encode().unwrap();
            match Command::decode(&bytes).unwrap() {
                Command::Send(value) => assert_eq!(value, frames),
                _ => panic!("wrong sender command"),
            }
            assert!(Command::decode(&bytes[..bytes.len() - 1]).is_err());
            let mut trailing = bytes.clone();
            trailing.push(0);
            assert!(Command::decode(&trailing).is_err());
            let mut version = bytes;
            version[4] = 99;
            assert!(Command::decode(&version).is_err());
        }
        assert!(Command::Send(vec![]).encode().is_err());
        assert!(Command::Send(vec![vec![], vec![], vec![]])
            .encode()
            .is_err());
    }
    #[test]
    fn pending_sender_receipt_is_not_an_acceptance_and_error_is_sticky() {
        let (resolve, completion) = crate::promise::promise();
        let mut receipt = Receipt {
            completion,
            observed: None,
        };
        assert!(receipt.observe().is_none());
        resolve.resolve(Ok(Reply::Failed(Failure::unknown(
            "original ring shut down",
        ))
        .encode()
        .unwrap()));
        for _ in 0..2 {
            let error = receipt.observe().unwrap().unwrap_err();
            assert!(error.unknown);
            assert_eq!(error.message, "original ring shut down");
        }
        let (resolve, completion) = crate::promise::promise();
        let mut receipt = Receipt {
            completion,
            observed: None,
        };
        drop(resolve);
        assert!(receipt.observe().unwrap().unwrap_err().unknown);
    }
    #[test]
    fn only_exact_accepted_reply_authorizes_delivery() {
        for reply in [Reply::Capabilities(Kind::Push), Reply::Closed] {
            let (resolve, completion) = crate::promise::promise();
            let mut receipt = Receipt {
                completion,
                observed: None,
            };
            resolve.resolve(Ok(reply.encode().unwrap()));
            assert!(receipt.observe().unwrap().is_err());
        }
        let (resolve, completion) = crate::promise::promise();
        let mut receipt = Receipt {
            completion,
            observed: None,
        };
        resolve.resolve(Ok(Reply::Accepted.encode().unwrap()));
        assert!(receipt.observe().unwrap().is_ok());
        assert!(receipt.observe().unwrap().is_ok());
    }
}

#[cfg(test)]
mod generation_sender_kind_tests {
    use super::*;
    #[test]
    fn generation_ring_is_versioned_and_never_aliases_control_ring() {
        for kind in [Kind::Dealer, Kind::Push, Kind::Ring, Kind::GenerationRing] {
            let encoded = Reply::Capabilities(kind).encode().unwrap();
            assert!(
                matches!(Reply::decode(&encoded).unwrap(),Reply::Capabilities(actual) if actual==kind)
            );
        }
        let mut encoded = Reply::Capabilities(Kind::GenerationRing).encode().unwrap();
        *encoded.last_mut().unwrap() = 5;
        assert!(Reply::decode(&encoded).is_err());
        let mut encoded = Reply::Capabilities(Kind::GenerationRing).encode().unwrap();
        encoded[4] = 2;
        assert!(Reply::decode(&encoded).is_err());
    }
}
