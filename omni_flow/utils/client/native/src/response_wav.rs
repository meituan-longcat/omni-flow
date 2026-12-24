//! Bounded RIFF/WAVE PCM response validation before admitting a causal successor.
use crate::Error;

pub(crate) fn nonempty_pcm(bytes: &[u8]) -> Result<(), Error> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("response audio is not RIFF/WAVE".into());
    }
    let end = 8usize.checked_add(u32::from_le_bytes(bytes[4..8].try_into()?) as usize)
        .ok_or("WAV container size overflow")?;
    if end > bytes.len() || end < 12 {
        return Err("truncated WAV container".into());
    }
    let mut offset = 12usize;
    let mut frame_bytes = None;
    while offset.checked_add(8).is_some_and(|value| value <= end) {
        let kind = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into()?) as usize;
        let start = offset + 8;
        let limit = start.checked_add(size).filter(|value| *value <= end)
            .ok_or("truncated WAV chunk")?;
        let chunk = &bytes[start..limit];
        if kind == b"fmt " {
            if chunk.len() < 16 { return Err("truncated WAV format".into()); }
            let format = u16::from_le_bytes(chunk[..2].try_into()?);
            if format == 0xfffe {
                // WAVE_FORMAT_EXTENSIBLE with the PCM subformat supported by
                // the original Python wave reader. No float/compressed codecs.
                const PCM_GUID: [u8; 16] = [1,0,0,0,0,0,16,0,128,0,0,170,0,56,155,113];
                if chunk.len() < 40 || u16::from_le_bytes(chunk[16..18].try_into()?) < 22
                    || chunk[24..40] != PCM_GUID {
                    return Err("unsupported extensible WAV format".into());
                }
            } else if format != 1 { return Err("unsupported WAV format".into()); }
            let channels = u16::from_le_bytes(chunk[2..4].try_into()?) as usize;
            let rate = u32::from_le_bytes(chunk[4..8].try_into()?);
            let bits = u16::from_le_bytes(chunk[14..16].try_into()?) as usize;
            if channels == 0 || rate == 0 || bits == 0 {
                return Err("invalid WAV channels/rate/sample width".into());
            }
            frame_bytes = Some(channels.checked_mul(bits.div_ceil(8)).ok_or("WAV frame size overflow")?);
        } else if kind == b"data" {
            let frame_bytes = frame_bytes.ok_or("WAV data precedes format")?;
            if size < frame_bytes || size % frame_bytes != 0 {
                return Err("empty or incomplete WAV sample frames".into());
            }
            return Ok(());
        }
        offset = limit.checked_add(size % 2).ok_or("WAV chunk offset overflow")?;
    }
    Err("WAV lacks format/data chunks".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wav(channels: u16, bits: u16, extensible: bool, data: &[u8]) -> Vec<u8> {
        let mut format = Vec::new();
        format.extend((if extensible {0xfffeu16} else {1u16}).to_le_bytes());
        format.extend(channels.to_le_bytes());format.extend(16000u32.to_le_bytes());
        let width = channels * bits.div_ceil(8);
        format.extend((16000 * width as u32).to_le_bytes());format.extend(width.to_le_bytes());format.extend(bits.to_le_bytes());
        if extensible {format.extend(22u16.to_le_bytes());format.extend(bits.to_le_bytes());format.extend(0u32.to_le_bytes());format.extend([1,0,0,0,0,0,16,0,128,0,0,170,0,56,155,113]);}
        let mut result = b"RIFF".to_vec();result.extend((20 + format.len() as u32 + data.len() as u32).to_le_bytes());result.extend(b"WAVEfmt ");
        result.extend((format.len() as u32).to_le_bytes());result.extend(format);result.extend(b"data");result.extend((data.len() as u32).to_le_bytes());result.extend(data);result
    }
    #[test]
    fn positive_pcm_layouts_and_extensible_share_the_same_response_contract() {
        for channels in [1u16,2] {for bits in [8u16,16,24,32] {for extensible in [false,true] {
            let data = vec![0; channels as usize * bits.div_ceil(8) as usize * 2];
            nonempty_pcm(&wav(channels,bits,extensible,&data)).unwrap();
        }}}
    }
    #[test]
    fn malformed_empty_and_truncated_wav_never_validate() {
        assert!(nonempty_pcm(b"not WAV").is_err());
        assert!(nonempty_pcm(&wav(1,16,false,&[])).is_err());
        assert!(nonempty_pcm(&wav(1,16,false,&[0])).is_err());
        assert!(nonempty_pcm(&wav(0,16,false,&[0,0])).is_err());
        let good = wav(1,16,false,&[0,0]);
        for length in 0..good.len() {assert!(nonempty_pcm(&good[..length]).is_err());}
    }
}
