//! Generic, model-agnostic multimodal header geometry and content identity
//! computation shared across Rust Entry (`entry.cache_route`) and Python SDK /
//! Encoders.
//!
//! Never branches on model or role names: callers declare one of the generic
//! mathematical layout families (`MediaLayoutSpec`) derived from model/processor
//! config parameters.

use crate::{Error, Result};
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "family", rename_all = "snake_case")]
pub enum MediaLayoutSpec {
    /// Fixed token count per media item (e.g. fixed-resolution CLIP/SigLIP ViTs).
    FixedTokens {
        tokens_per_item: usize,
        #[serde(default)]
        processor_signature: String,
    },
    /// Dynamic smart-resize aligned to `patch_size * spatial_merge_size` with
    /// `[min_pixels, max_pixels]` budget and spatial token merging.
    GridPatchMerge {
        patch_size: usize,
        spatial_merge_size: usize,
        min_pixels: u64,
        max_pixels: u64,
        #[serde(default = "default_max_aspect_ratio")]
        max_aspect_ratio: f64,
        #[serde(default)]
        extra_tokens: usize,
        #[serde(default)]
        apply_exif_orientation: bool,
        #[serde(default)]
        processor_signature: String,
    },
    /// Aspect-preserving patch grid with downsample ratio, max token budget,
    /// optional aspect clamp, per-row separator tokens, and boundary tokens.
    AspectGridWithNewlines {
        patch_size: usize,
        downsample_ratio: usize,
        min_pixels: u64,
        max_n_token: usize,
        #[serde(default)]
        max_wh_ratio: Option<f64>,
        #[serde(default = "default_row_sep_tokens")]
        row_sep_tokens: usize,
        #[serde(default = "default_boundary_tokens")]
        boundary_tokens: usize,
        #[serde(default)]
        apply_exif_orientation: bool,
        #[serde(default)]
        processor_signature: String,
    },
    /// Dynamic aspect-ratio tiling with optional global thumbnail tile.
    TileGrid {
        tile_size: usize,
        tokens_per_tile: usize,
        min_tiles: usize,
        max_tiles: usize,
        #[serde(default = "default_true")]
        use_thumbnail: bool,
        #[serde(default)]
        extra_tokens: usize,
        #[serde(default)]
        apply_exif_orientation: bool,
        #[serde(default)]
        processor_signature: String,
    },
}

fn default_max_aspect_ratio() -> f64 {
    200.0
}

fn default_row_sep_tokens() -> usize {
    1
}

fn default_boundary_tokens() -> usize {
    2
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct RawMediaLayoutSpec {
    family: String,
    #[serde(default)]
    tokens_per_item: Option<usize>,
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    spatial_merge_size: Option<usize>,
    #[serde(default)]
    downsample_ratio: Option<usize>,
    #[serde(default)]
    min_pixels: Option<u64>,
    #[serde(default)]
    max_pixels: Option<u64>,
    #[serde(default)]
    max_aspect_ratio: Option<f64>,
    #[serde(default)]
    max_n_token: Option<usize>,
    #[serde(default)]
    max_wh_ratio: Option<f64>,
    #[serde(default)]
    row_sep_tokens: Option<usize>,
    #[serde(default)]
    boundary_tokens: Option<usize>,
    #[serde(default)]
    tile_size: Option<usize>,
    #[serde(default)]
    tokens_per_tile: Option<usize>,
    #[serde(default)]
    min_tiles: Option<usize>,
    #[serde(default)]
    max_tiles: Option<usize>,
    #[serde(default)]
    use_thumbnail: Option<bool>,
    #[serde(default)]
    extra_tokens: Option<usize>,
    #[serde(default)]
    apply_exif_orientation: Option<bool>,
    #[serde(default)]
    processor_signature: String,
}

impl<'de> Deserialize<'de> for MediaLayoutSpec {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error as _;
        let raw = RawMediaLayoutSpec::deserialize(deserializer)?;
        match raw.family.as_str() {
            "fixed_tokens" => Ok(Self::FixedTokens {
                tokens_per_item: raw
                    .tokens_per_item
                    .ok_or_else(|| D::Error::missing_field("tokens_per_item"))?,
                processor_signature: raw.processor_signature,
            }),
            "grid_patch_merge" => Ok(Self::GridPatchMerge {
                patch_size: raw
                    .patch_size
                    .ok_or_else(|| D::Error::missing_field("patch_size"))?,
                spatial_merge_size: raw
                    .spatial_merge_size
                    .ok_or_else(|| D::Error::missing_field("spatial_merge_size"))?,
                min_pixels: raw
                    .min_pixels
                    .ok_or_else(|| D::Error::missing_field("min_pixels"))?,
                max_pixels: raw
                    .max_pixels
                    .ok_or_else(|| D::Error::missing_field("max_pixels"))?,
                max_aspect_ratio: raw.max_aspect_ratio.unwrap_or_else(default_max_aspect_ratio),
                extra_tokens: raw.extra_tokens.unwrap_or(0),
                apply_exif_orientation: raw.apply_exif_orientation.unwrap_or(false),
                processor_signature: raw.processor_signature,
            }),
            "aspect_grid_with_newlines" => Ok(Self::AspectGridWithNewlines {
                patch_size: raw
                    .patch_size
                    .ok_or_else(|| D::Error::missing_field("patch_size"))?,
                downsample_ratio: raw
                    .downsample_ratio
                    .ok_or_else(|| D::Error::missing_field("downsample_ratio"))?,
                min_pixels: raw
                    .min_pixels
                    .ok_or_else(|| D::Error::missing_field("min_pixels"))?,
                max_n_token: raw
                    .max_n_token
                    .ok_or_else(|| D::Error::missing_field("max_n_token"))?,
                max_wh_ratio: raw.max_wh_ratio,
                row_sep_tokens: raw.row_sep_tokens.unwrap_or_else(default_row_sep_tokens),
                boundary_tokens: raw.boundary_tokens.unwrap_or_else(default_boundary_tokens),
                apply_exif_orientation: raw.apply_exif_orientation.unwrap_or(false),
                processor_signature: raw.processor_signature,
            }),
            "tile_grid" => Ok(Self::TileGrid {
                tile_size: raw
                    .tile_size
                    .ok_or_else(|| D::Error::missing_field("tile_size"))?,
                tokens_per_tile: raw
                    .tokens_per_tile
                    .ok_or_else(|| D::Error::missing_field("tokens_per_tile"))?,
                min_tiles: raw
                    .min_tiles
                    .ok_or_else(|| D::Error::missing_field("min_tiles"))?,
                max_tiles: raw
                    .max_tiles
                    .ok_or_else(|| D::Error::missing_field("max_tiles"))?,
                use_thumbnail: raw.use_thumbnail.unwrap_or_else(default_true),
                extra_tokens: raw.extra_tokens.unwrap_or(0),
                apply_exif_orientation: raw.apply_exif_orientation.unwrap_or(false),
                processor_signature: raw.processor_signature,
            }),
            other => Err(D::Error::custom(format!("unknown media layout family '{other}'"))),
        }
    }
}

impl MediaLayoutSpec {
    pub fn processor_signature(&self) -> &str {
        match self {
            Self::FixedTokens { processor_signature, .. }
            | Self::GridPatchMerge { processor_signature, .. }
            | Self::AspectGridWithNewlines { processor_signature, .. }
            | Self::TileGrid { processor_signature, .. } => processor_signature.as_str(),
        }
    }

    pub fn apply_exif_orientation(&self) -> bool {
        match self {
            Self::FixedTokens { .. } => false,
            Self::GridPatchMerge { apply_exif_orientation, .. }
            | Self::AspectGridWithNewlines { apply_exif_orientation, .. }
            | Self::TileGrid { apply_exif_orientation, .. } => *apply_exif_orientation,
        }
    }

    pub fn needs_image_dimensions(&self) -> bool {
        !matches!(self, Self::FixedTokens { .. })
    }

    pub fn compute_token_len(&self, height: u32, width: u32) -> Result<usize> {
        match self {
            Self::FixedTokens { tokens_per_item, .. } => Ok(*tokens_per_item),
            Self::GridPatchMerge {
                patch_size,
                spatial_merge_size,
                min_pixels,
                max_pixels,
                max_aspect_ratio,
                extra_tokens,
                ..
            } => {
                if height == 0 || width == 0 {
                    return Err(Error::Protocol("image dimensions must be positive".into()));
                }
                if *patch_size == 0 || *spatial_merge_size == 0 {
                    return Err(Error::Protocol(
                        "patch_size and spatial_merge_size must be positive".into(),
                    ));
                }
                let factor = patch_size
                    .checked_mul(*spatial_merge_size)
                    .ok_or_else(|| Error::Protocol("grid factor overflow".into()))?;
                let h_f = height as f64;
                let w_f = width as f64;
                let aspect = h_f.max(w_f) / h_f.min(w_f);
                if max_aspect_ratio.is_finite() && *max_aspect_ratio > 0.0 && aspect > *max_aspect_ratio {
                    return Err(Error::Protocol(format!(
                        "aspect ratio {aspect:.2} exceeds max_aspect_ratio {max_aspect_ratio}"
                    )));
                }
                let factor_f = factor as f64;
                let mut h_bar = ((h_f / factor_f).round_ties_even() as i64).max(1) as u64 * (factor as u64);
                let mut w_bar = ((w_f / factor_f).round_ties_even() as i64).max(1) as u64 * (factor as u64);
                let prod = h_bar.saturating_mul(w_bar);
                if *max_pixels > 0 && prod > *max_pixels {
                    let beta = ((h_f * w_f) / (*max_pixels as f64)).sqrt();
                    h_bar = ((h_f / beta / factor_f).floor() as i64).max(1) as u64 * (factor as u64);
                    w_bar = ((w_f / beta / factor_f).floor() as i64).max(1) as u64 * (factor as u64);
                } else if *min_pixels > 0 && prod < *min_pixels {
                    let beta = ((*min_pixels as f64) / (h_f * w_f)).sqrt();
                    h_bar = ((h_f * beta / factor_f).ceil() as i64).max(1) as u64 * (factor as u64);
                    w_bar = ((w_f * beta / factor_f).ceil() as i64).max(1) as u64 * (factor as u64);
                }
                let grid_h = h_bar / (*patch_size as u64);
                let grid_w = w_bar / (*patch_size as u64);
                let merge_sq = (*spatial_merge_size as u64) * (*spatial_merge_size as u64);
                let merged = (grid_h.saturating_mul(grid_w)) / merge_sq;
                Ok((merged as usize).saturating_add(*extra_tokens))
            }
            Self::AspectGridWithNewlines {
                patch_size,
                downsample_ratio,
                min_pixels,
                max_n_token,
                max_wh_ratio,
                row_sep_tokens,
                boundary_tokens,
                ..
            } => {
                if height == 0 || width == 0 {
                    return Err(Error::Protocol("image dimensions must be positive".into()));
                }
                if *patch_size == 0 || *downsample_ratio == 0 {
                    return Err(Error::Protocol(
                        "patch_size and downsample_ratio must be positive".into(),
                    ));
                }
                let patch = *patch_size as f64;
                let ds = *downsample_ratio as u64;
                let mut w_f = width as f64;
                let mut h_f = height as f64;
                if let Some(max_wh) = *max_wh_ratio {
                    if max_wh.is_finite() && max_wh > 0.0 && w_f > h_f * max_wh {
                        w_f = h_f * max_wh;
                    }
                }
                if *min_pixels > 0 && w_f * h_f > 0.0 && (w_f * h_f) < (*min_pixels as f64) {
                    let scale = ((*min_pixels as f64) / (w_f * h_f)).sqrt();
                    w_f = (w_f * scale).trunc();
                    h_f = (h_f * scale).trunc();
                }
                let mut best_w = (w_f / patch).ceil().max(1.0) as u64 * (*patch_size as u64);
                let mut best_h = (h_f / patch).ceil().max(1.0) as u64 * (*patch_size as u64);
                let llm_grid = |bh: u64, bw: u64| -> (u64, u64) {
                    let vh = bh / (*patch_size as u64);
                    let vw = bw / (*patch_size as u64);
                    (vh.div_ceil(ds), vw.div_ceil(ds))
                };
                let count_tokens = |nh: u64, nw: u64| -> usize {
                    (nh.saturating_mul(nw.saturating_add(*row_sep_tokens as u64))
                        .saturating_add(*boundary_tokens as u64)) as usize
                };
                let (mut n_h, mut n_w) = llm_grid(best_h, best_w);
                if *max_n_token > 0 && count_tokens(n_h, n_w) > *max_n_token {
                    let ratio = h_f / w_f;
                    let avail = max_n_token.saturating_sub(*boundary_tokens) as f64;
                    let max_w_float = (avail / ratio + 0.25).sqrt() - 0.5;
                    let max_h_float = max_w_float * ratio;
                    let cell = (*patch_size as u64).saturating_mul(ds);
                    let (res_h, res_w) = if max_w_float < 1.0 {
                        let rows = (max_n_token.saturating_sub(*boundary_tokens) / 2).max(1) as u64;
                        (rows.saturating_mul(cell), cell)
                    } else if max_h_float < 1.0 {
                        let cols = max_n_token
                            .saturating_sub(boundary_tokens.saturating_add(*row_sep_tokens))
                            .max(1) as u64;
                        (cell, cols.saturating_mul(cell))
                    } else {
                        let beta = (max_w_float.floor() * (cell as f64) / w_f)
                            .min(max_h_float.floor() * (cell as f64) / h_f);
                        (
                            ((h_f * beta / patch).floor().max(1.0) as u64) * (*patch_size as u64),
                            ((w_f * beta / patch).floor().max(1.0) as u64) * (*patch_size as u64),
                        )
                    };
                    best_h = res_h;
                    best_w = res_w;
                    let grid = llm_grid(best_h, best_w);
                    n_h = grid.0;
                    n_w = grid.1;
                }
                Ok(count_tokens(n_h, n_w))
            }
            Self::TileGrid {
                tile_size,
                tokens_per_tile,
                min_tiles,
                max_tiles,
                use_thumbnail,
                extra_tokens,
                ..
            } => {
                if height == 0 || width == 0 || *tile_size == 0 || *max_tiles == 0 {
                    return Err(Error::Protocol("invalid tile_grid parameters".into()));
                }
                let orig_ratio = (width as f64) / (height as f64);
                let min_t = (*min_tiles).max(1);
                let max_t = (*max_tiles).max(min_t);
                let mut best_diff = f64::INFINITY;
                let mut best_blocks = min_t;
                let area = (width as f64) * (height as f64);
                let tile_area = (*tile_size as f64) * (*tile_size as f64);
                for tiles in min_t..=max_t {
                    for cols in 1..=tiles {
                        if tiles % cols != 0 {
                            continue;
                        }
                        let rows = tiles / cols;
                        let target_ratio = (cols as f64) / (rows as f64);
                        let diff = (orig_ratio - target_ratio).abs();
                        if diff < best_diff
                            || ((diff - best_diff).abs() <= 1e-12
                                && area > 0.5 * tile_area * (tiles as f64))
                        {
                            best_diff = diff;
                            best_blocks = tiles;
                        }
                    }
                }
                let total_tiles = if *use_thumbnail && best_blocks > 1 {
                    best_blocks.saturating_add(1)
                } else {
                    best_blocks
                };
                Ok(total_tiles
                    .saturating_mul(*tokens_per_tile)
                    .saturating_add(*extra_tokens))
            }
        }
    }
}

/// Inspect JPEG APP1 EXIF Orientation tag (`0x0112`) without decoding pixels.
/// Returns `true` when Orientation is 5, 6, 7, or 8 (90°/270° rotation swapping width/height).
pub fn jpeg_exif_swaps_dimensions(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return false;
    }
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        let marker = bytes[pos + 1];
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        if seg_len < 2 || pos + 2 + seg_len > bytes.len() {
            break;
        }
        if marker == 0xE1 && seg_len >= 16 {
            let seg = &bytes[pos + 4..pos + 2 + seg_len];
            if seg.starts_with(b"Exif\0\0") && seg.len() >= 14 {
                let tiff = &seg[6..];
                let little_endian = match &tiff[0..2] {
                    b"II" => true,
                    b"MM" => false,
                    _ => return false,
                };
                let read_u16 = |off: usize| -> Option<u16> {
                    let slice: [u8; 2] = tiff.get(off..off + 2)?.try_into().ok()?;
                    Some(if little_endian {
                        u16::from_le_bytes(slice)
                    } else {
                        u16::from_be_bytes(slice)
                    })
                };
                let read_u32 = |off: usize| -> Option<u32> {
                    let slice: [u8; 4] = tiff.get(off..off + 4)?.try_into().ok()?;
                    Some(if little_endian {
                        u32::from_le_bytes(slice)
                    } else {
                        u32::from_be_bytes(slice)
                    })
                };
                let Some(ifd0) = read_u32(4).map(|v| v as usize) else {
                    return false;
                };
                let Some(entries) = read_u16(ifd0).map(|v| v as usize) else {
                    return false;
                };
                for idx in 0..entries {
                    let entry_off = ifd0 + 2 + idx * 12;
                    let Some(tag) = read_u16(entry_off) else {
                        break;
                    };
                    if tag == 0x0112 {
                        if let Some(orientation) = read_u16(entry_off + 8) {
                            return matches!(orientation, 5 | 6 | 7 | 8);
                        }
                    }
                }
            }
        }
        pos += 2 + seg_len;
    }
    false
}

/// Parse `(height, width)` from image file header bytes (zero pixel decoding).
pub fn image_dimensions_from_bytes(
    bytes: &[u8],
    apply_exif_orientation: bool,
) -> Option<(u32, u32)> {
    let size = imagesize::blob_size(bytes).ok()?;
    let mut height = u32::try_from(size.height).ok()?;
    let mut width = u32::try_from(size.width).ok()?;
    if apply_exif_orientation && jpeg_exif_swaps_dimensions(bytes) {
        std::mem::swap(&mut height, &mut width);
    }
    Some((height, width))
}

/// Normalize an image URL or payload source into the same canonical L1 seed
/// format used by `BatchedVisionEncoderRole._resolve_l1_key` (`url:<url>` or
/// `payload:<src>`) so `local_rust` and `encoder_inspect` emit identical hashes.
pub fn canonical_modality_seed(image_url: Option<&str>, fallback_source: &str) -> String {
    if let Some(url) = image_url.map(str::trim).filter(|s| !s.is_empty()) {
        if url.starts_with("url:")
            || url.starts_with("hash:")
            || url.starts_with("key:")
            || url.starts_with("payload:")
        {
            return url.to_owned();
        }
        return format!("url:{url}");
    }
    let trimmed = fallback_source.trim();
    if trimmed.starts_with("url:")
        || trimmed.starts_with("hash:")
        || trimmed.starts_with("key:")
        || trimmed.starts_with("payload:")
    {
        return trimmed.to_owned();
    }
    format!("payload:{trimmed}")
}

/// Canonical content hash ID (`u32`, masked to 31 bits) shared by Entry and
/// Encoder so `local_rust` and `encoder_inspect` modes emit identical KV page hashes.
pub fn compute_modality_hash_id(seed: &str, processor_signature: &str) -> u32 {
    let mut hasher = Blake2bVar::new(8).expect("blake2b 8-byte output");
    hasher.update(seed.as_bytes());
    if !processor_signature.is_empty() {
        hasher.update(b"\x1f");
        hasher.update(processor_signature.as_bytes());
    }
    let mut out = [0u8; 8];
    hasher.finalize_variable(&mut out).expect("blake2b finalize");
    (u64::from_le_bytes(out) & 0x7FFF_FFFF) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_patch_merge_matches_smart_resize_and_bankers_rounding() {
        let spec = MediaLayoutSpec::GridPatchMerge {
            patch_size: 16,
            spatial_merge_size: 2,
            min_pixels: 4 * 32 * 32,
            max_pixels: 16384 * 32 * 32,
            max_aspect_ratio: 200.0,
            extra_tokens: 0,
            apply_exif_orientation: false,
            processor_signature: String::new(),
        };
        // 1024x1024 -> (1024/16)*(1024/16)/4 = 64*64/4 = 1024
        assert_eq!(spec.compute_token_len(1024, 1024).unwrap(), 1024);
        // 48x48 with factor=32: 48/32 = 1.5 -> round_ties_even = 2 -> 64x64 -> (4*4)/4 = 4
        assert_eq!(spec.compute_token_len(48, 48).unwrap(), 4);
        // 80x80 with factor=32: 80/32 = 2.5 -> round_ties_even = 2 -> 64x64 -> 4
        assert_eq!(spec.compute_token_len(80, 80).unwrap(), 4);
    }

    #[test]
    fn aspect_grid_with_newlines_matches_deepseek_v41_formula() {
        let spec = MediaLayoutSpec::AspectGridWithNewlines {
            patch_size: 14,
            downsample_ratio: 2,
            min_pixels: 256 * 256,
            max_n_token: 1024,
            max_wh_ratio: Some(2.0),
            row_sep_tokens: 1,
            boundary_tokens: 2,
            apply_exif_orientation: false,
            processor_signature: String::new(),
        };
        // 560x560 -> best=560, vit=40, llm=20x20 -> 20*(20+1)+2 = 422
        assert_eq!(spec.compute_token_len(560, 560).unwrap(), 422);
        // 4096x4096 capped under max_n_token=1024
        let capped = spec.compute_token_len(4096, 4096).unwrap();
        assert!(capped > 0 && capped <= 1024, "capped={capped}");
    }

    #[test]
    fn fixed_tokens_and_tile_grid_and_hash_id_work() {
        let fixed = MediaLayoutSpec::FixedTokens {
            tokens_per_item: 576,
            processor_signature: String::new(),
        };
        assert_eq!(fixed.compute_token_len(100, 200).unwrap(), 576);

        let tiles = MediaLayoutSpec::TileGrid {
            tile_size: 448,
            tokens_per_tile: 256,
            min_tiles: 1,
            max_tiles: 12,
            use_thumbnail: true,
            extra_tokens: 0,
            apply_exif_orientation: false,
            processor_signature: String::new(),
        };
        // 896x448 -> 2:1 -> 2 tiles + 1 thumbnail = 3 * 256 = 768
        assert_eq!(tiles.compute_token_len(448, 896).unwrap(), 768);

        let h1 = compute_modality_hash_id("image-seed-1", "");
        let h2 = compute_modality_hash_id("image-seed-1", "");
        let h3 = compute_modality_hash_id("image-seed-1", "sig-v2");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert!(h1 <= 0x7FFF_FFFF);
        assert_eq!(
            canonical_modality_seed(Some("https://img/a.png"), "fallback"),
            "url:https://img/a.png"
        );
        assert_eq!(
            canonical_modality_seed(Some("url:https://img/a.png"), "fallback"),
            "url:https://img/a.png"
        );
        assert_eq!(
            canonical_modality_seed(None, "data:image/png;base64,abc"),
            "payload:data:image/png;base64,abc"
        );
    }

    #[test]
    fn jpeg_exif_orientation_detects_90_degree_rotation() {
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x22];
        jpeg.extend_from_slice(b"Exif\0\0");
        jpeg.extend_from_slice(b"II");
        jpeg.extend_from_slice(&42u16.to_le_bytes());
        jpeg.extend_from_slice(&8u32.to_le_bytes());
        jpeg.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD entry
        jpeg.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
        jpeg.extend_from_slice(&3u16.to_le_bytes()); // SHORT
        jpeg.extend_from_slice(&1u32.to_le_bytes()); // count=1
        jpeg.extend_from_slice(&6u16.to_le_bytes()); // Orientation=6 (90° CW)
        jpeg.extend_from_slice(&0u16.to_le_bytes());
        jpeg.extend_from_slice(&0u32.to_le_bytes());
        assert!(jpeg_exif_swaps_dimensions(&jpeg));
    }
}
