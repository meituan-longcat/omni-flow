//! Bounded realtime frame ownership and turn selection; image features are inputs.
use crate::{Error, Result};
use std::collections::VecDeque;
struct Frame {
    timestamp: i64,
    jpeg: Vec<u8>,
}
pub struct Sampler {
    interval: f64,
    pre_roll: i64,
    capacity: usize,
    per_turn: usize,
    threshold: f64,
    frames: VecDeque<Frame>,
    last_timestamp: Option<i64>,
    signature: Option<Vec<f32>>,
}
impl Sampler {
    pub fn new(
        fps: f64,
        capacity: usize,
        per_turn: usize,
        pre_roll: i64,
        threshold: f64,
    ) -> Result<Self> {
        let interval = 1000.0 / fps;
        if !fps.is_finite()
            || fps <= 0.0
            || !interval.is_finite()
            || interval.ceil() >= i64::MAX as f64
            || capacity == 0
            || per_turn == 0
            || !threshold.is_finite()
        {
            return Err(Error::Protocol(
                "video sampling rate and frame limits must be positive and finite".into(),
            ));
        }
        Ok(Self {
            interval,
            pre_roll: pre_roll.max(interval.ceil() as i64),
            capacity,
            per_turn,
            threshold,
            frames: VecDeque::new(),
            last_timestamp: None,
            signature: None,
        })
    }
    pub fn accepts(&self, timestamp: i64) -> bool {
        self.last_timestamp.map_or(true, |last| {
            (timestamp as i128 - last as i128) as f64 >= self.interval
        })
    }
    pub fn push(
        &mut self,
        jpeg: &[u8],
        timestamp: i64,
        signature: Option<Vec<f32>>,
    ) -> Result<bool> {
        if !self.accepts(timestamp) {
            return Ok(false);
        }
        if let Some(s) = &signature {
            if s.len() != 32 * 18 || s.iter().any(|x| !x.is_finite()) {
                return Err(Error::Protocol(
                    "video signature must contain 576 finite values".into(),
                ));
            }
        }
        let similar = match (&signature, &self.signature) {
            (Some(a), Some(b)) => {
                ((a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / (a.len() as f32))
                    as f64)
                    < self.threshold
            }
            _ => false,
        };
        let frame = Frame {
            timestamp,
            jpeg: jpeg.to_vec(),
        };
        if similar {
            if let Some(last) = self.frames.back_mut() {
                *last = frame;
            }
        } else {
            if self.frames.len() == self.capacity {
                self.frames.pop_front();
            }
            self.frames.push_back(frame);
        }
        self.last_timestamp = Some(timestamp);
        self.signature = signature;
        Ok(!similar)
    }
    /// Same temporal/per-turn selection cardinality, without cloning JPEGs.
    pub fn selected_count(&self, start: i64, stop: i64) -> usize {
        let start = start as i128 - self.pre_roll as i128;
        self.frames.iter().filter(|frame| frame.timestamp as i128 >= start && frame.timestamp <= stop)
            .count().min(self.per_turn)
    }
    pub fn take(&self, start: i64, stop: i64) -> Vec<Vec<u8>> {
        let start = start as i128 - self.pre_roll as i128;
        let frames: Vec<_> = self
            .frames
            .iter()
            .filter(|f| f.timestamp as i128 >= start && f.timestamp <= stop)
            .collect();
        if frames.len() <= self.per_turn {
            return frames.iter().map(|f| f.jpeg.clone()).collect();
        }
        if self.per_turn == 1 {
            return vec![frames[0].jpeg.clone()];
        }
        // Match numpy.linspace(..., dtype=int64): floor each evenly spaced position.
        let step = (frames.len() - 1) as f64 / (self.per_turn - 1) as f64;
        (0..self.per_turn)
            .map(|i| {
                frames[if i + 1 == self.per_turn {
                    frames.len() - 1
                } else {
                    (i as f64 * step) as usize
                }]
                .jpeg
                .clone()
            })
            .collect()
    }
    pub fn reset(&mut self) {
        self.frames.clear();
        self.last_timestamp = None;
        self.signature = None;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refresh_and_reset() {
        let mut s = Sampler::new(1.0, 3, 2, 500, 3.0).unwrap();
        assert!(s.push(b"old", 0, Some(vec![0.0; 576])).unwrap());
        assert!(!s.push(b"current", 1000, Some(vec![0.0; 576])).unwrap());
        assert_eq!(s.take(1500, 1800), vec![b"current".to_vec()]);
        assert!(!s.accepts(999));
        s.reset();
        assert!(s.accepts(0));
        assert!(s.take(0, 2000).is_empty());
    }
    #[test]
    fn bounded_and_invalid() {
        let mut s = Sampler::new(10.0, 3, 2, 0, 3.0).unwrap();
        for i in 0..5 {
            s.push(&[i as u8], i * 100, None).unwrap();
        }
        assert_eq!(s.take(0, 500), vec![vec![2], vec![4]]);
        assert!(s.push(b"invalid", 600, Some(vec![f32::NAN; 576])).is_err());
        assert!(s.accepts(600));
        assert!(Sampler::new(f64::NAN, 3, 2, 0, 3.0).is_err());
    }
    #[test]
    fn jpeg_padding_requires_the_exact_final_quantum() {
        for extra in 0..9 {
            let mut jpeg=vec![0xff,0xd8];
            jpeg.extend(std::iter::repeat_n(b'x',extra));
            jpeg.extend([0xff,0xd9]);
            let encoded=base64::encode(&jpeg);
            assert_eq!(decode_jpeg(&encoded,jpeg.len()).unwrap(),jpeg);
            for suffix in ["=","==","===","\n"] {
                assert!(decode_jpeg(&format!("{encoded}{suffix}"),jpeg.len()).is_err());
            }
            if encoded.ends_with('=') {
                assert!(decode_jpeg(encoded.trim_end_matches('='),jpeg.len()).is_err());
            }
            assert!(decode_jpeg(&encoded,jpeg.len()-1).is_err());
        }
        // Python's strict decoder validates padding, not unused trailing bits.
        assert_eq!(decode_jpeg("/9j/2R==",4).unwrap(),[0xff,0xd8,0xff,0xd9]);
        for invalid in ["=","====","/9j/2Q==AA","%%%%"] {
            assert!(decode_jpeg(invalid,1024).is_err());
        }
    }
}

/// Decode a transport frame before image computation. Match strict base64
/// padding and bound allocation by the configured decoded limit.
pub fn decode_jpeg(encoded: &str, max_bytes: usize) -> Result<Vec<u8>> {
    let too_large = || {
        Error::Protocol(format!(
            "realtime video frame exceeds {} MiB",
            max_bytes / (1024 * 1024)
        ))
    };
    let body = encoded.trim_end_matches('=');
    if body.len() / 4 > max_bytes / 3 + 1 {
        return Err(too_large());
    }
    let invalid = || Error::Protocol("realtime video frame is not valid base64".into());
    let padding = encoded.len() - body.len();
    let valid_padding = match body.len() % 4 {
        0 => padding == 0,
        2 => padding == 2,
        3 => padding == 1,
        _ => false,
    };
    if !valid_padding {
        return Err(invalid());
    }
    let data = base64::decode_config(body, base64::STANDARD.decode_allow_trailing_bits(true))
        .map_err(|_| invalid())?;
    if !data.starts_with(&[0xff, 0xd8]) || !data.ends_with(&[0xff, 0xd9]) {
        return Err(Error::Protocol("realtime video frame must be JPEG".into()));
    }
    if data.len() > max_bytes {
        return Err(too_large());
    }
    Ok(data)
}
