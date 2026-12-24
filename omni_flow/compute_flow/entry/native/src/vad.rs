//! Provider-independent streaming speech segmentation. Probability inference is
//! supplied by the Compute adapter; this is the sole audio/state owner.
use crate::{Error, Result};
use std::collections::VecDeque;
fn invalid(s: &str) -> Error {
    Error::Protocol(s.into())
}
#[derive(Clone)]
pub struct Options {
    pub sample_rate: usize,
    pub frame_samples: usize,
    pub threshold: f64,
    pub negative: f64,
    pub min_speech: f64,
    pub min_silence: f64,
    pub pre_roll: f64,
    pub max_segment: f64,
}
pub struct Event {
    pub started: bool,
    pub probability: f64,
    pub audio: Option<Vec<u8>>,
}
pub struct Segmenter {
    options: Options,
    pending: Vec<u8>,
    pre_roll: VecDeque<Vec<u8>>,
    utterance: Vec<u8>,
    speaking: bool,
    candidate: f64,
    silence: f64,
}
impl Segmenter {
    pub fn new(options: Options) -> Result<Self> {
        if options.sample_rate == 0
            || options.frame_samples == 0
            || options.frame_samples.checked_mul(2).is_none()
            || [
                options.threshold,
                options.negative,
                options.min_speech,
                options.min_silence,
                options.pre_roll,
                options.max_segment,
            ]
            .iter()
            .any(|v| !v.is_finite())
            || options.negative < 0.
            || options.threshold > 1.
            || options.negative > options.threshold
            || options.min_speech <= 0.
            || options.min_silence <= 0.
            || options.max_segment <= 0.
        {
            return Err(invalid("invalid VAD segmentation options"));
        }
        Ok(Self {
            options,
            pending: vec![],
            pre_roll: VecDeque::new(),
            utterance: vec![],
            speaking: false,
            candidate: 0.,
            silence: 0.,
        })
    }
    fn frame_ms(&self) -> f64 {
        self.options.frame_samples as f64 * 1000. / self.options.sample_rate as f64
    }
    pub fn append(&mut self, raw: &[u8]) -> Result<()> {
        if raw.len() % 2 != 0 {
            return Err(invalid(
                "pcm_s16le payload must contain complete int16 samples",
            ));
        }
        self.pending.extend_from_slice(raw);
        Ok(())
    }
    pub fn next_frame(&mut self) -> Option<Vec<u8>> {
        let width = self.options.frame_samples * 2;
        if self.pending.len() < width {
            return None;
        }
        Some(self.pending.drain(..width).collect())
    }
    pub fn flush_frame(&mut self) -> Option<Vec<u8>> {
        if self.pending.is_empty() {
            return None;
        }
        let mut frame = std::mem::take(&mut self.pending);
        frame.resize(self.options.frame_samples * 2, 0);
        Some(frame)
    }
    pub fn feed(&mut self, frame: &[u8], probability: f64) -> Result<Vec<Event>> {
        if frame.len() != self.options.frame_samples * 2
            || !probability.is_finite()
            || !(0.0..=1.0).contains(&probability)
        {
            return Err(invalid("invalid VAD frame or probability"));
        }
        let ms = self.frame_ms();
        if !self.speaking {
            let limit = (self.options.pre_roll / ms).ceil().max(1.) as usize;
            if self.pre_roll.len() >= limit {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(frame.to_vec());
            if probability >= self.options.threshold {
                self.candidate += ms;
                if self.candidate >= self.options.min_speech {
                    self.speaking = true;
                    for frame in self.pre_roll.drain(..) {
                        self.utterance.extend(frame)
                    }
                    return Ok(vec![Event {
                        started: true,
                        probability,
                        audio: None,
                    }]);
                }
            } else {
                self.candidate = 0.
            }
            return Ok(vec![]);
        }
        self.utterance.extend_from_slice(frame);
        self.silence = if probability < self.options.negative {
            self.silence + ms
        } else {
            0.
        };
        let duration = self.utterance.len() as f64 / 2. * 1000. / self.options.sample_rate as f64;
        if self.silence >= self.options.min_silence || duration >= self.options.max_segment {
            return Ok(vec![self.finish(probability)]);
        }
        Ok(vec![])
    }
    fn finish(&mut self, probability: f64) -> Event {
        let audio = std::mem::take(&mut self.utterance);
        self.pre_roll.clear();
        self.speaking = false;
        self.candidate = 0.;
        self.silence = 0.;
        Event {
            started: false,
            probability,
            audio: Some(audio),
        }
    }
    pub fn flush(&mut self) -> Vec<Event> {
        if self.speaking && !self.utterance.is_empty() {
            vec![self.finish(0.)]
        } else {
            vec![]
        }
    }
    /// Pure local size query; preprocessing can check graph admission before copying PCM.
    pub fn current_audio_len(&self) -> usize {
        if self.speaking { self.utterance.len() + self.pending.len() } else { 0 }
    }
    pub fn current_audio(&self) -> Vec<u8> {
        if !self.speaking {
            return vec![];
        }
        let mut out = self.utterance.clone();
        out.extend_from_slice(&self.pending);
        out
    }
    pub fn reset(&mut self) {
        self.pending.clear();
        self.pre_roll.clear();
        self.utterance.clear();
        self.speaking = false;
        self.candidate = 0.;
        self.silence = 0.;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn segmenter() -> Segmenter {
        Segmenter::new(Options {
            sample_rate: 16000,
            frame_samples: 512,
            threshold: 0.5,
            negative: 0.35,
            min_speech: 64.,
            min_silence: 64.,
            pre_roll: 96.,
            max_segment: 20000.,
        })
        .unwrap()
    }
    #[test]
    fn segmentation_hysteresis_partial_input_and_flush() {
        let mut s = segmenter();
        s.append(&[0; 512]).unwrap();
        assert!(s.next_frame().is_none());
        s.append(&[0; 512]).unwrap();
        assert_eq!(s.next_frame().unwrap().len(), 1024);
        assert!(s.feed(&[1; 1024], 0.8).unwrap().is_empty());
        assert!(s.feed(&[2; 1024], 0.8).unwrap()[0].started);
        assert!(s.feed(&[3; 1024], 0.1).unwrap().is_empty());
        let event = s.feed(&[4; 1024], 0.1).unwrap().remove(0);
        assert!(!event.started);
        assert_eq!(event.audio.unwrap().len(), 4096);
        assert!(s.current_audio().is_empty());
        assert!(s.flush().is_empty());
        assert!(s.append(&[1]).is_err());
    }
    #[test]
    fn invalid_probability_does_not_mutate_speech_state() {
        let mut s = segmenter();
        assert!(s.feed(&[0; 1024], f64::NAN).is_err());
        assert!(s.feed(&[0; 1024], 0.8).unwrap().is_empty());
        assert!(s.feed(&[0; 1024], 0.8).unwrap()[0].started);
        s.reset();
        assert!(s.current_audio().is_empty());
    }
}
