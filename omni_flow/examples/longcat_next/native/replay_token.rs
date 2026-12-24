//! LongCat-Next stateless replay-token codec for multi-turn continuation
//! without persisted server-side `history_info` tensors.
//!
//! A replay token encodes the exact generated discrete tokens (`token_ids`),
//! 8-codebook discrete visual/audio IDs (`codebook_rows`), and per-step
//! embedding controls (`control_rows = [mode, ext_ids]`), plus any prefix
//! marker tokens emitted immediately before generation (for example
//! `<longcat_img_token_size>{w} {h}</longcat_img_token_size><longcat_img_start>`
//! or `<longcat_audiogen_start>`).
use serde::{Deserialize, Serialize};

pub const REPLAY_TOKEN_PREFIX: &str = "omni_replay_v1:";
pub const REPLAY_TOKEN_VERSION: u32 = 1;
pub const MAX_REPLAY_ROWS: usize = 16_384;
pub const MAX_REPLAY_CODEBOOK_WIDTH: usize = 32;
pub const MAX_REPLAY_CONTROL_WIDTH: usize = 8;
pub const MAX_REPLAY_TOKEN_BYTES: usize = 4 * 1024 * 1024;
const HASH_MODULUS: i64 = 2_147_483_647;
const HASH_MULTIPLIER: i64 = 1_000_003;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplaySegment {
    pub version: u32,
    pub modality: String,
    /// Optional prefix tokens emitted immediately before generated rows
    /// (for example size or modality-start markers).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefix_token_ids: Vec<i64>,
    /// Generated model token IDs per step.
    pub token_ids: Vec<i64>,
    /// Optional discrete multi-codebook matrix: `[rows][codebook_width]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub codebook_rows: Vec<Vec<i64>>,
    /// Optional per-row deterministic reconstruction controls: `[rows][control_width]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub control_rows: Vec<Vec<i64>>,
}

impl ReplaySegment {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != REPLAY_TOKEN_VERSION {
            return Err(format!("unsupported replay_token version: {}", self.version));
        }
        if self.modality.is_empty() || self.modality.len() > 64 {
            return Err("replay_token modality must be 1..=64 bytes".into());
        }
        if self.prefix_token_ids.len() > MAX_REPLAY_ROWS {
            return Err("replay_token prefix_token_ids exceeds limit".into());
        }
        if self.token_ids.is_empty() || self.token_ids.len() > MAX_REPLAY_ROWS {
            return Err("replay_token token_ids must be non-empty and bounded".into());
        }
        for &id in self.prefix_token_ids.iter().chain(&self.token_ids) {
            if id < 0 || id > i64::from(i32::MAX) {
                return Err("replay_token token_ids must be non-negative int32".into());
            }
        }
        let rows = self.token_ids.len();
        if !self.codebook_rows.is_empty() {
            if self.codebook_rows.len() != rows {
                return Err("replay_token codebook_rows length differs from token_ids".into());
            }
            let width = self.codebook_rows[0].len();
            if width == 0 || width > MAX_REPLAY_CODEBOOK_WIDTH {
                return Err("replay_token codebook width is invalid".into());
            }
            if self.codebook_rows.iter().any(|row| row.len() != width) {
                return Err("replay_token codebook_rows must be rectangular".into());
            }
        }
        if !self.control_rows.is_empty() {
            if self.control_rows.len() != rows {
                return Err("replay_token control_rows length differs from token_ids".into());
            }
            let width = self.control_rows[0].len();
            if width == 0 || width > MAX_REPLAY_CONTROL_WIDTH {
                return Err("replay_token control width is invalid".into());
            }
            if self.control_rows.iter().any(|row| row.len() != width) {
                return Err("replay_token control_rows must be rectangular".into());
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<String, String> {
        self.validate()?;
        let payload = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        if payload.len() > MAX_REPLAY_TOKEN_BYTES {
            return Err("replay_token payload exceeds byte limit".into());
        }
        Ok(format!(
            "{REPLAY_TOKEN_PREFIX}{}",
            base64::encode_config(&payload, base64::URL_SAFE_NO_PAD)
        ))
    }

    pub fn decode(raw: &str) -> Result<Self, String> {
        let encoded = raw
            .strip_prefix(REPLAY_TOKEN_PREFIX)
            .ok_or_else(|| "replay_token must start with 'omni_replay_v1:'".to_owned())?;
        if encoded.is_empty() || encoded.len() > MAX_REPLAY_TOKEN_BYTES * 2 {
            return Err("replay_token length out of bounds".into());
        }
        let bytes = base64::decode_config(encoded, base64::URL_SAFE_NO_PAD)
            .map_err(|e| format!("invalid replay_token base64: {e}"))?;
        if bytes.len() > MAX_REPLAY_TOKEN_BYTES {
            return Err("decoded replay_token exceeds byte limit".into());
        }
        let segment: Self =
            serde_json::from_slice(&bytes).map_err(|e| format!("invalid replay_token payload: {e}"))?;
        segment.validate()?;
        Ok(segment)
    }

    pub fn all_token_ids(&self) -> Vec<u32> {
        self.prefix_token_ids
            .iter()
            .chain(&self.token_ids)
            .map(|&id| id as u32)
            .collect()
    }

    /// Deterministic per-row content hashes aligned with `all_token_ids()`.
    ///
    /// Matches `omni_flow.compute_flow.llm.tts.modeling.hash_audio_code_rows`
    /// so KV prefix matching between live generation and stateless replay is exact.
    pub fn content_hash_ids(&self) -> Vec<i64> {
        let mut hashes = Vec::with_capacity(self.prefix_token_ids.len() + self.token_ids.len());
        hashes.extend(self.prefix_token_ids.iter().copied());
        let has_codes = !self.codebook_rows.is_empty();
        let has_controls = !self.control_rows.is_empty();
        for (index, &token) in self.token_ids.iter().enumerate() {
            if !has_codes && !has_controls {
                hashes.push(token);
                continue;
            }
            let mut value = (token + 2).rem_euclid(HASH_MODULUS);
            if has_codes {
                for &code in &self.codebook_rows[index] {
                    value = (value * HASH_MULTIPLIER + code + 2).rem_euclid(HASH_MODULUS);
                }
            }
            if has_controls {
                for &control in &self.control_rows[index] {
                    value = (value * HASH_MULTIPLIER + control + 2).rem_euclid(HASH_MODULUS);
                }
            }
            hashes.push(value);
        }
        hashes
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositionedReplaySegment {
    pub offset: usize,
    pub length: usize,
    pub segment: ReplaySegment,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_segment_round_trip_and_hash_parity() {
        let seg = ReplaySegment {
            version: REPLAY_TOKEN_VERSION,
            modality: "image".into(),
            prefix_token_ids: vec![131090, 18, 18, 131091, 131106],
            token_ids: vec![131108, 131109],
            codebook_rows: vec![vec![1, 2, 3, 4, 5, 6, 7, 8], vec![-999997; 8]],
            control_rows: vec![vec![1, 0], vec![1, 0]],
        };
        let encoded = seg.encode().unwrap();
        assert!(encoded.starts_with(REPLAY_TOKEN_PREFIX));
        let decoded = ReplaySegment::decode(&encoded).unwrap();
        assert_eq!(decoded, seg);
        assert_eq!(
            decoded.all_token_ids(),
            vec![131090, 18, 18, 131091, 131106, 131108, 131109]
        );
        let hashes = decoded.content_hash_ids();
        assert_eq!(hashes.len(), 7);
        assert_eq!(&hashes[..5], &[131090, 18, 18, 131091, 131106]);
        assert!(hashes[5] >= 0 && hashes[5] < HASH_MODULUS);
        assert!(hashes[6] >= 0 && hashes[6] < HASH_MODULUS);
        assert_ne!(hashes[5], hashes[6]);
    }

    #[test]
    fn replay_segment_rejects_malformed_inputs() {
        assert!(ReplaySegment::decode("bad-prefix").is_err());
        let bad = ReplaySegment {
            version: 2,
            modality: "image".into(),
            prefix_token_ids: vec![],
            token_ids: vec![1],
            codebook_rows: vec![],
            control_rows: vec![],
        };
        assert!(bad.encode().is_err());
        let mismatched = ReplaySegment {
            version: 1,
            modality: "audio".into(),
            prefix_token_ids: vec![],
            token_ids: vec![1, 2],
            codebook_rows: vec![vec![1; 8]],
            control_rows: vec![],
        };
        assert!(mismatched.encode().is_err());
    }
}
