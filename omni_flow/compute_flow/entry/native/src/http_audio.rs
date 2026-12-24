//! Transport-neutral PCM16 framing shared by any audio-producing graph.
use crate::{Error, Result};
use serde_json::{json, Value};

fn invalid(message: &str) -> Error { Error::Protocol(message.into()) }

pub fn pcm_part(pcm: &[u8], sample_rate: u32, channels: u16) -> Result<Value> {
    validate(pcm.len(), sample_rate, channels)?;
    Ok(json!({"data":base64::encode(pcm),"mime_type":"audio/pcm","format":"pcm_s16le",
        "sample_rate":sample_rate,"channels":channels,"bit_depth":16}))
}
/// Shared PCM16 WAV encoding for incoming turns and outgoing graph responses.
pub fn wav_bytes(pcm:&[u8],rate:u32,channels:u16)->Result<Vec<u8>> {
    validate(pcm.len(),rate,channels)?;
    let length=u32::try_from(pcm.len()).ok().filter(|n|*n<=u32::MAX-36)
        .ok_or_else(||invalid("audio exceeds WAV size limit"))?;
    let mut wav=Vec::with_capacity(pcm.len()+44);
    wav.extend(b"RIFF");wav.extend((length+36).to_le_bytes());wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());wav.extend(1u16.to_le_bytes());wav.extend(channels.to_le_bytes());
    wav.extend(rate.to_le_bytes());wav.extend((rate*u32::from(channels)*2).to_le_bytes());
    wav.extend((channels*2).to_le_bytes());wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");wav.extend(length.to_le_bytes());wav.extend(pcm);
    Ok(wav)
}
/// Encode one captured turn. Model policy determines the eventual modality order.
pub fn realtime_media(pcm:&[u8],rate:u32,images:&[&[u8]])->Result<Value>{
    let wav=wav_bytes(pcm,rate,1)?;
    let images:Vec<_>=images.iter().map(|image|json!({"type":"image_url","image_url":{
        "url":format!("data:image/jpeg;base64,{}",base64::encode(image))}})).collect();
    Ok(json!({"audio":{"type":"audio_url","audio_url":{"url":format!("data:audio/wav;base64,{}",base64::encode(wav))}},"images":images}))
}
/// Declarative terminal conversion shared by audio-producing graphs.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PcmOutput {
    pub input: String,
    output: String,
    sample_rate_field: String,
    default_sample_rate: u32,
}
impl PcmOutput {
    pub fn parse(value: &Value) -> Result<Self> {
        let config: Self = serde_json::from_value(value.clone())
            .map_err(|error| Error::Protocol(error.to_string()))?;
        if config.input.is_empty() || config.output.is_empty() || config.sample_rate_field.is_empty()
            || config.input == config.output || config.input == config.sample_rate_field
            || config.output == config.sample_rate_field {
            return Err(invalid("PCM output fields must be nonempty and distinct"));
        }
        validate(0, config.default_sample_rate, 1)?;
        Ok(config)
    }
}
pub fn materialize_pcm(value: Value, config: &Value) -> Result<Value> {
    let config = PcmOutput::parse(config)?;
    materialize_pcm_bytes(value,&config,None)
}
pub fn materialize_pcm_bytes(mut value:Value,config:&PcmOutput,pcm:Option<Vec<u8>>)->Result<Value> {
    let fields = value.as_object_mut().ok_or_else(|| invalid("PCM output requires object fields"))?;
    let samples=fields.remove(&config.input).unwrap_or(Value::Null);
    if samples.is_null() && pcm.is_none() {return Ok(value);}
    let mut rate = fields.get(&config.sample_rate_field);
    while let Some(Value::Array(values)) = rate {
        if values.len() != 1 { return Err(invalid("PCM sample rate must be scalar")); }
        rate = values.first();
    }
    let rate = match rate {
        None => config.default_sample_rate,
        Some(value) => value.as_u64().and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| invalid("invalid PCM sample rate"))?,
    };
    if pcm.is_none() {
        let mut inline = &samples;
        while let Value::Array(items) = inline {
            if items.len() == 1 { inline = &items[0]; } else { break; }
        }
        if let Some(b64) = inline.as_object().and_then(|obj| {
            if obj.len() == 1 {
                obj.get("__omni_pcm16_b64__").and_then(Value::as_str)
            } else {
                None
            }
        }) {
            let decoded_len = validated_base64_decoded_len(b64)
                .ok_or_else(|| invalid("invalid inline base64 PCM16"))?;
            validate(decoded_len, rate, 1)?;
            fields.insert(config.output.clone(), json!({"data":b64,"mime_type":"audio/pcm","format":"pcm_s16le",
                "sample_rate":rate,"channels":1,"bit_depth":16}));
            return Ok(value);
        }
    }
    let bytes=if let Some(bytes)=pcm {bytes}else{pcm16_bytes(&samples)?};
    fields.insert(config.output.clone(), pcm_part(&bytes, rate, 1)?);
    Ok(value)
}
/// Encode numeric model samples once for HTTP and realtime consumers.
pub fn pcm16_bytes(value:&Value)->Result<Vec<u8>> {
    fn append(value: &Value, bytes: &mut Vec<u8>) -> Result<()> {
        match value {
            Value::Array(values) => for value in values { append(value, bytes)?; },
            Value::Object(obj) if obj.len() == 1 && obj.contains_key("__omni_pcm16_b64__") => {
                let b64 = obj["__omni_pcm16_b64__"].as_str()
                    .ok_or_else(|| invalid("inline PCM16 must be base64 string"))?;
                let decoded = base64::decode(b64)
                    .map_err(|_| invalid("invalid inline base64 PCM16"))?;
                if decoded.len() % 2 != 0 {
                    return Err(invalid("inline PCM16 byte alignment"));
                }
                bytes.extend_from_slice(&decoded);
            }
            Value::Number(number) => {
                let sample = number.as_f64().ok_or_else(|| invalid("invalid PCM sample"))? as f32;
                // Match the float32 business contract: clip, scale, truncate.
                let sample = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            _ => return Err(invalid("PCM samples must be numeric arrays")),
        }
        Ok(())
    }
    let mut bytes=Vec::new();append(value,&mut bytes)?;Ok(bytes)
}
/// Validate standard padded base64 (RFC 4648) and return its exact decoded byte
/// length in O(N) without allocating a decoded Vec<u8> buffer.
fn validated_base64_decoded_len(encoded: &str) -> Option<usize> {
    let bytes = encoded.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return Some(0);
    }
    if len % 4 != 0 {
        return None;
    }
    let is_b64_digit = |byte: u8| {
        byte.is_ascii_uppercase()
            || byte.is_ascii_lowercase()
            || byte.is_ascii_digit()
            || byte == b'+'
            || byte == b'/'
    };
    let pad = if bytes[len - 1] == b'=' {
        if bytes[len - 2] == b'=' { 2 } else { 1 }
    } else {
        0
    };
    let data_len = len - pad;
    if !bytes[..data_len].iter().all(|&byte| is_b64_digit(byte)) {
        return None;
    }
    let val = |byte: u8| -> u8 {
        match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    if pad == 1 && (val(bytes[len - 2]) & 0x03) != 0 {
        return None;
    }
    if pad == 2 && (val(bytes[len - 3]) & 0x0f) != 0 {
        return None;
    }
    Some((len / 4) * 3 - pad)
}
fn validate(bytes: usize, rate: u32, channels: u16) -> Result<()> {
    if rate == 0 || channels == 0 || channels.checked_mul(2).is_none()
        || rate.checked_mul(u32::from(channels) * 2).is_none()
        || bytes % (usize::from(channels) * 2) != 0 {
        return Err(invalid("invalid PCM16 rate, channels or frame alignment"));
    }
    Ok(())
}
#[derive(Default)]
pub struct AudioState { format: Option<(u32, u16)>, pcm: Vec<u8> }
impl AudioState {
    pub fn append(&mut self, part: &Value, retain: bool) -> Result<()> {
        if part["format"] != "pcm_s16le" || part["bit_depth"] != 16 {
            return Err(invalid("audio output must be PCM16"));
        }
        let rate = part["sample_rate"].as_u64().and_then(|v|u32::try_from(v).ok())
            .ok_or_else(||invalid("invalid audio sample rate"))?;
        let channels = part["channels"].as_u64().and_then(|v|u16::try_from(v).ok())
            .ok_or_else(||invalid("invalid audio channels"))?;
        let b64 = part["data"].as_str().ok_or_else(||invalid("audio data must be base64"))?;
        if retain {
            let pcm = base64::decode(b64).map_err(|_|invalid("invalid base64 audio"))?;
            validate(pcm.len(), rate, channels)?;
            if self.format.is_some_and(|format|format != (rate, channels)) {
                return Err(invalid("audio format changed within a response"));
            }
            let length = self.pcm.len().checked_add(pcm.len()).filter(|length|*length <= (u32::MAX - 36) as usize)
                .ok_or_else(||invalid("audio exceeds WAV size limit"))?;
            self.pcm.reserve(length-self.pcm.len());
            self.pcm.extend(pcm);
        } else {
            let decoded_len = validated_base64_decoded_len(b64)
                .ok_or_else(||invalid("invalid base64 audio"))?;
            validate(decoded_len, rate, channels)?;
            if self.format.is_some_and(|format|format != (rate, channels)) {
                return Err(invalid("audio format changed within a response"));
            }
        }
        self.format = Some((rate, channels));
        Ok(())
    }
    pub fn finish(&mut self) -> Option<Value> {
        let (rate, channels) = self.format.take()?;
        let pcm = std::mem::take(&mut self.pcm);
        // append() validates rate, frame alignment and the cumulative RIFF bound.
        let wav = wav_bytes(&pcm, rate, channels).expect("validated PCM state");
        Some(json!({"data":base64::encode(wav),"mime_type":"audio/wav","format":"wav",
            "sample_rate":rate,"channels":channels,"bit_depth":16}))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminal_pcm_preserves_float32_samples_and_fields() {
        let config = json!({"input":"samples","output":"audio","sample_rate_field":"rate","default_sample_rate":24000});
        let result = materialize_pcm(json!({"samples":[[0.0,0.25,-0.25],[-2.0,2.0]],"rate":[16000],"text":"hello"}), &config).unwrap();
        assert_eq!(result["text"], "hello");
        assert!(result.get("samples").is_none());
        assert_eq!(result["audio"]["sample_rate"], 16000);
        let expected: Vec<u8> = [0i16,8191,-8191,-32767,32767].into_iter().flat_map(i16::to_le_bytes).collect();
        assert_eq!(base64::decode(result["audio"]["data"].as_str().unwrap()).unwrap(), expected);
        assert_eq!(materialize_pcm(json!({"samples":null,"text":"x"}), &config).unwrap(), json!({"text":"x"}));
        assert_eq!(materialize_pcm(json!({"samples":[]}), &config).unwrap()["audio"]["data"], "");
        assert!(materialize_pcm(json!({"samples":[true]}), &config).is_err());
        assert!(materialize_pcm(json!({"samples":[],"rate":[1,2]}), &config).is_err());
        assert!(PcmOutput::parse(&json!({"input":"x","output":"x","sample_rate_field":"r","default_sample_rate":24000})).is_err());
    }
    #[test]
    fn chunks_preserve_samples_and_reject_format_changes() {
        let mut state=AudioState::default();
        state.append(&pcm_part(&[1,2],24000,1).unwrap(),true).unwrap();
        assert!(state.append(&pcm_part(&[3,4],16000,1).unwrap(),true).is_err());
        state.append(&pcm_part(&[3,4],24000,1).unwrap(),true).unwrap();
        let part=state.finish().unwrap();let bytes=base64::decode(part["data"].as_str().unwrap()).unwrap();
        assert_eq!(&bytes[..4],b"RIFF");assert_eq!(&bytes[44..],&[1,2,3,4]);assert!(state.finish().is_none());
    }
    #[test]
    fn streaming_retains_no_audio_and_malformed_pcm_fails() {
        let mut state=AudioState::default();
        for _ in 0..100 {state.append(&pcm_part(&[1,2],48000,1).unwrap(),false).unwrap();}
        assert!(state.pcm.is_empty());
        assert!(pcm_part(&[1],24000,1).is_err());assert!(pcm_part(&[],0,1).is_err());
        assert!(pcm_part(&[],u32::MAX,u16::MAX).is_err());
        assert!(state.append(&json!({"data":"not!b64","format":"pcm_s16le","bit_depth":16,"sample_rate":48000,"channels":1}), false).is_err());
        assert!(state.append(&json!({"data":base64::encode(&[1u8]),"format":"pcm_s16le","bit_depth":16,"sample_rate":48000,"channels":1}), false).is_err());
    }
    #[test]
    fn inline_pcm16_b64_validates_without_reencoding_and_rejects_bad_input() {
        let config = json!({"input":"samples","output":"audio","sample_rate_field":"rate","default_sample_rate":24000});
        let raw = [0u8, 1, 2, 3, 4, 5];
        let b64 = base64::encode(&raw);
        let result = materialize_pcm(json!({"samples":[{"__omni_pcm16_b64__":b64}],"rate":[24000]}), &config).unwrap();
        assert_eq!(result["audio"]["data"], b64);
        assert_eq!(result["audio"]["sample_rate"], 24000);
        assert!(materialize_pcm(json!({"samples":{"__omni_pcm16_b64__":"bad!"}}), &config).is_err());
        assert!(materialize_pcm(json!({"samples":{"__omni_pcm16_b64__":base64::encode(&[7u8])}}), &config).is_err());
    }
}
