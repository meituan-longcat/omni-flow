//! Bounded PCM framing shared by native realtime business protocols.
use crate::{Error, Result};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format { S16le, F32le }
impl Format {
    pub fn width(self) -> usize { match self { Self::S16le => 2, Self::F32le => 4 } }
    pub fn validate(self, raw: &[u8]) -> Result<()> {
        if raw.len() % self.width() != 0 { return Err(Error::Protocol("PCM packet ends in a partial sample".into())); }
        if self == Self::F32le && raw.chunks_exact(4).any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite()) {
            return Err(Error::Protocol("pcm_f32le samples must be finite".into()));
        }
        Ok(())
    }
    pub fn decode(self, value: &str) -> Result<Vec<u8>> {
        let raw = base64::decode(value).map_err(|_| Error::Protocol("audio is not valid base64".into()))?;
        self.validate(&raw)?; Ok(raw)
    }
}
#[derive(Debug)]
pub struct Frame { pub sequence: u64, pub data: Vec<u8>, pub valid_samples: usize, pub padded_samples: usize }
pub struct Buffer { format: Format, frame_samples: usize, frame_bytes: usize, maximum_bytes: usize, tail: Vec<u8>, next: u64 }
impl Buffer {
    pub fn new(format: Format, frame_samples: usize, max_buffered_frames: usize) -> Result<Self> {
        let frame_bytes = frame_samples.checked_mul(format.width()).filter(|v| *v > 0).ok_or_else(|| Error::Protocol("invalid PCM frame size".into()))?;
        let maximum_bytes = frame_bytes.checked_mul(max_buffered_frames).filter(|v| *v > 0).ok_or_else(|| Error::Protocol("invalid PCM buffer bound".into()))?;
        Ok(Self { format, frame_samples, frame_bytes, maximum_bytes, tail: Vec::new(), next: 0 })
    }
    fn frame(&mut self, data: Vec<u8>, valid_samples: usize) -> Result<Frame> {
        let sequence = self.next;
        self.next = self.next.checked_add(1).ok_or_else(|| Error::Protocol("PCM sequence exhausted".into()))?;
        Ok(Frame { sequence, data, valid_samples, padded_samples: self.frame_samples - valid_samples })
    }
    pub fn append(&mut self, raw: &[u8]) -> Result<Vec<Frame>> {
        self.format.validate(raw)?;
        let total = self.tail.len().checked_add(raw.len()).filter(|v| *v <= self.maximum_bytes)
            .ok_or_else(|| Error::Protocol("realtime PCM buffer limit exceeded".into()))?;
        let frames = total / self.frame_bytes;
        self.next.checked_add(frames as u64).ok_or_else(|| Error::Protocol("PCM sequence exhausted".into()))?;
        self.tail.extend_from_slice(raw);
        let trailing = self.tail.split_off(frames * self.frame_bytes);
        let complete = std::mem::replace(&mut self.tail, trailing);
        complete.chunks_exact(self.frame_bytes).map(|data| self.frame(data.to_vec(), self.frame_samples)).collect()
    }
    pub fn flush(&mut self, pad: bool) -> Result<Vec<Frame>> {
        if self.tail.is_empty() { return Ok(vec![]); }
        if !pad { self.tail.clear(); return Ok(vec![]); }
        self.next.checked_add(1).ok_or_else(|| Error::Protocol("PCM sequence exhausted".into()))?;
        let valid = self.tail.len() / self.format.width();
        let mut data = std::mem::take(&mut self.tail); data.resize(self.frame_bytes, 0);
        Ok(vec![self.frame(data, valid)?])
    }
    pub fn buffered_samples(&self)->usize {self.tail.len()/self.format.width()}
    pub fn next_sequence_no(&self)->u64 {self.next}
    pub fn reset(&mut self, reset_sequence: bool) { self.tail.clear(); if reset_sequence { self.next = 0; } }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packet_boundaries_preserve_samples_and_only_flush_pads() {
        let mut buffer = Buffer::new(Format::S16le, 3, 2).unwrap();
        assert!(buffer.append(&[1, 2]).unwrap().is_empty());
        let frames = buffer.append(&[3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(frames[0].data, [1, 2, 3, 4, 5, 6]);
        let tail = buffer.flush(true).unwrap();
        assert_eq!(tail[0].sequence, 1); assert_eq!(tail[0].valid_samples, 1);
        assert_eq!(tail[0].padded_samples, 2); assert_eq!(tail[0].data, [7, 8, 0, 0, 0, 0]);
        assert!(buffer.flush(true).unwrap().is_empty());
    }
    #[test]
    fn rejected_input_does_not_consume_existing_tail() {
        let mut buffer = Buffer::new(Format::F32le, 2, 1).unwrap();
        buffer.append(&1f32.to_le_bytes()).unwrap();
        assert!(buffer.append(&f32::NAN.to_le_bytes()).is_err());
        assert!(buffer.append(&[0; 8]).is_err());
        assert!(buffer.append(&[0]).is_err());
        let frames = buffer.append(&2f32.to_le_bytes()).unwrap();
        assert_eq!(frames[0].data, [1f32.to_le_bytes(), 2f32.to_le_bytes()].concat());
        buffer.reset(true); assert_eq!(buffer.append(&[0; 8]).unwrap()[0].sequence, 0);
    }
}
