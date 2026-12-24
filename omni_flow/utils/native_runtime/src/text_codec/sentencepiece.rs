//! Immutable, full SentencePiece models. The upstream C++ processor consumes
//! the original protobuf, including its normalizer, scores and piece types.
//! There is no conversion to an approximate vocabulary or mutable HF object.
use sentencepiece::SentencePieceProcessor;
use sha2::{Digest, Sha256};
use std::{io, path::Path, sync::Arc};
use crate::{io::submit_blocking, promise::Promise};

/// One process-local immutable model. Native callers share an Arc; each owned
/// CPU operation retains that Arc through physical completion, even if its
/// observer is dropped. No cache, per-request file IO, Python or new executor.
pub struct SentencePieceAsset {
    processor: SentencePieceProcessor,
    sha256: String,
    pid: u32,
}
fn invalid(error: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error.to_string())
}
impl SentencePieceAsset {
    pub fn from_model(model: &[u8], expected_sha256: Option<&str>) -> io::Result<Arc<Self>> {
        let sha256 = format!("{:x}", Sha256::digest(model));
        if expected_sha256.is_some_and(|expected| expected != sha256) {
            return Err(invalid("SentencePiece model digest mismatch"));
        }
        let processor = SentencePieceProcessor::from_serialized_proto(model).map_err(invalid)?;
        if processor.is_empty() { return Err(invalid("SentencePiece model has no vocabulary")); }
        Ok(Arc::new(Self { processor, sha256, pid: std::process::id() }))
    }

    /// Startup operation only. Production request callers retain the returned
    /// owner, rather than reopening a model path during tokenization.
    pub fn from_file(path: impl AsRef<Path>, expected_sha256: Option<&str>) -> io::Result<Arc<Self>> {
        Self::from_model(&std::fs::read(path)?, expected_sha256)
    }

    pub fn sha256(&self) -> &str { &self.sha256 }
    pub fn vocabulary_size(&self) -> usize { self.processor.len() }

    /// Exact deterministic SentencePiece.encode: no sampling, implicit BOS,
    /// EOS, padding, cleanup or model-specific text transformation.
    /// Synchronous callers must already be on their CPU computation boundary.
    pub fn encode(&self, text: &str) -> io::Result<Vec<u32>> {
        if self.pid != std::process::id() {
            return Err(io::Error::other("SentencePiece asset inherited across fork"));
        }
        Ok(self.processor.encode(text).map_err(invalid)?.into_iter().map(|piece| piece.id).collect())
    }

    /// Native async compute uses the shared runtime's existing blocking lane.
    /// The promise owns CPU work independently of its observing Future; the
    /// processor cannot be destroyed while a native call still uses it.
    pub fn encode_owned(self: &Arc<Self>, text: String) -> io::Result<Promise<io::Result<Vec<u32>>>> {
        if self.pid != std::process::id() {
            return Err(io::Error::other("SentencePiece asset inherited across fork"));
        }
        let asset = self.clone();
        submit_blocking(move || asset.encode(&text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BPE: &[u8] = include_bytes!("../../tests/text_codec_data/tiny-bpe.model");
    const UNIGRAM: &[u8] = include_bytes!("../../tests/text_codec_data/tiny-unigram.model");

    #[test]
    fn complete_models_and_declared_digest_are_required() {
        for model in [BPE, UNIGRAM] {
            let asset = SentencePieceAsset::from_model(model, None).unwrap();
            assert!(!asset.encode("hello 中文🙂").unwrap().is_empty());
            assert!(asset.encode("").unwrap().is_empty());
            assert!(SentencePieceAsset::from_model(model, Some(asset.sha256())).is_ok());
            assert!(SentencePieceAsset::from_model(model, Some(&"0".repeat(64))).is_err());
        }
        assert!(SentencePieceAsset::from_model(b"", None).is_err());
        assert!(SentencePieceAsset::from_model(b"not a model", None).is_err());
    }

    #[test]
    fn encoding_retains_loaded_model_after_source_is_removed_and_is_reentrant() {
        let path = std::env::temp_dir().join(format!("omni-sentencepiece-{}.model", std::process::id()));
        std::fs::write(&path, BPE).unwrap();
        let asset = SentencePieceAsset::from_file(&path, None).unwrap();
        std::fs::remove_file(path).unwrap();
        let text = "<system> hello 中文🙂 <system>";
        let expected = asset.encode(text).unwrap();
        let workers: Vec<_> = (0..16).map(|_| {
            let asset = asset.clone(); let expected = expected.clone();
            std::thread::spawn(move || for _ in 0..16 { assert_eq!(asset.encode(text).unwrap(), expected); })
        }).collect();
        for worker in workers { worker.join().unwrap(); }
        let pending = asset.encode_owned(text.into()).unwrap();
        drop(asset);
        assert_eq!(pending.blocking_wait().unwrap().unwrap(), expected);
    }

    #[test]
    fn inherited_owner_is_rejected_before_native_processor_use() {
        let owner = SentencePieceAsset::from_model(UNIGRAM, None).unwrap();
        let mut asset = Arc::try_unwrap(owner).ok().unwrap();
        asset.pid = std::process::id().wrapping_add(1);
        assert!(asset.encode("hello").unwrap_err().to_string().contains("fork"));
        assert!(Arc::new(asset).encode_owned("hello".into()).is_err());
    }
}
