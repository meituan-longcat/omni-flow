//! Shared token decoding and literal text termination. No scheduler or resource
//! ownership lives here; callers keep every real sampled token through drain.
#[cfg(feature = "sentencepiece")]
pub mod sentencepiece;
use serde_json::{Map, Value};
use std::{collections::{HashMap, HashSet}, io, sync::Arc};
use tokenizers::Tokenizer;
fn invalid(message: impl ToString) -> io::Error { io::Error::new(io::ErrorKind::InvalidInput, message.to_string()) }

pub fn stops(sampling: &Map<String, Value>) -> io::Result<Vec<String>> {
    let mut result = vec![];
    for key in ["stop", "stop_strs"] {
        match sampling.get(key) {
            None | Some(Value::Null) => (),
            Some(Value::String(value)) => result.push(value.clone()),
            Some(Value::Array(values)) => for value in values {
                result.push(value.as_str().ok_or_else(|| invalid(format!("{key} must contain strings")))?.to_owned());
            },
            _ => return Err(invalid(format!("{key} must be a string or array of strings"))),
        }
    }
    if result.iter().any(String::is_empty) { return Err(invalid("stop strings must not be empty")); }
    Ok(result)
}

/// One token-to-text policy shared by the stopping owner and Entry. Token
/// termination still belongs to the scheduler; exclusion changes displayed text
/// only, including when a normal (non-special) token ID is a stop token.
pub struct TokenPolicy {
    pub skip_special_tokens: bool,
    pub no_stop_trim: bool,
    excluded: HashSet<u32>,
}
impl TokenPolicy {
    pub fn new(sampling:&Map<String,Value>,eos:&[u32],default_skip:bool,preserve:bool)->io::Result<Self> {
        let boolean=|key:&str,default:bool|match sampling.get(key) {
            None|Some(Value::Null)=>Ok(default),Some(Value::Bool(value))=>Ok(*value),
            _=>Err(invalid(format!("{key} must be boolean"))),
        };
        let skip_special_tokens=boolean("skip_special_tokens",default_skip)? && !preserve;
        let no_stop_trim=boolean("no_stop_trim",false)?;
        let ignore_eos=boolean("ignore_eos",false)?;
        let mut excluded=HashSet::new();
        if !no_stop_trim && !ignore_eos {excluded.extend(eos.iter().copied());}
        if let Some(ids)=sampling.get("stop_token_ids").filter(|v|!v.is_null()) {
            for id in ids.as_array().ok_or_else(||invalid("stop_token_ids must be an array"))? {
                let id=id.as_u64().and_then(|v|u32::try_from(v).ok())
                    .ok_or_else(||invalid("stop_token_ids must contain uint32 integers"))?;
                // SGLang's token-finish guard disables both EOS and explicit
                // stop_token_ids under ignore_eos. Inactive token stops remain
                // text and must still participate in literal matching.
                if !no_stop_trim && !ignore_eos {excluded.insert(id);}
            }
        }
        Ok(Self {skip_special_tokens,no_stop_trim,excluded})
    }
    pub fn excludes(&self,id:u32)->bool {self.excluded.contains(&id)}
}

/// Withhold only a suffix that could still become a stop. Match the earliest
/// byte position; ties follow declaration order. UTF-8 boundaries are retained.
#[derive(Default)]
pub struct Stops { patterns: Vec<String>, pending: String, emitted: usize, matched: bool, no_trim: bool }
impl Stops {
    pub fn new(patterns: Vec<String>, no_trim: bool) -> Self { Self { patterns, no_trim, ..Self::default() } }
    pub fn matched(&self) -> bool { self.matched }
    pub fn append(&mut self, delta: &str, terminal: bool) -> String {
        if self.matched { return String::new(); }
        self.pending.push_str(delta);
        if let Some((start, _)) = self.patterns.iter().filter_map(|s| self.pending.find(s).map(|i| (i,s))).min_by_key(|(i,_)| *i) {
            self.matched = true;
            let text = if self.no_trim { self.pending[self.emitted..].to_owned() } else { self.pending[..start].to_owned() };
            self.pending.clear();
            return text;
        }
        let hold = if terminal { 0 } else {
            self.pending.char_indices().map(|(i,_)| &self.pending[i..])
                .filter(|suffix| self.patterns.iter().any(|p| p.starts_with(suffix)))
                .map(str::len).max().unwrap_or(0)
        };
        let emit = self.pending.len() - hold;
        let text = if self.no_trim { self.pending[self.emitted..].to_owned() } else { self.pending[..emit].to_owned() };
        self.pending = self.pending[emit..].to_owned();
        self.emitted = if self.no_trim { self.pending.len() } else { 0 };
        text
    }
}

/// Immutable precomputed lookup table for `ByteLevel` tokenizers, shared across
/// all streaming `Decoder` instances created from the same `Codec`.
/// Maps every token ID directly to its decoded raw UTF-8 bytes and special flag,
/// enabling O(1) per-token streaming UTF-8 assembly without calling
/// `Tokenizer::decode` twice per token.
pub struct FastByteDecoderTable {
    /// Dense table indexed by token ID: `(raw_bytes, is_special)`.
    /// `None` entry means unknown ID (ignored, matching `Tokenizer::decode`).
    entries: Vec<Option<(Box<[u8]>, bool)>>,
}

impl FastByteDecoderTable {
    pub fn try_from_tokenizer(tokenizer: &Tokenizer) -> Option<Arc<Self>> {
        if !matches!(
            tokenizer.get_decoder(),
            Some(tokenizers::DecoderWrapper::ByteLevel(_))
        ) {
            return None;
        }
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        bs.extend(b'!'..=b'~');
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut char_to_byte: HashMap<char, u8> = HashMap::with_capacity(256);
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            char_to_byte.insert(char::from_u32(c).unwrap(), b);
        }

        let vocab = tokenizer.get_vocab(true);
        let added = tokenizer.get_added_tokens_decoder();
        let max_id = vocab
            .values()
            .copied()
            .chain(added.keys().copied())
            .max()
            .unwrap_or(0) as usize;
        if max_id > 4_000_000 {
            return None;
        }
        let mut entries: Vec<Option<(Box<[u8]>, bool)>> = vec![None; max_id + 1];
        for (token, id) in vocab {
            let idx = id as usize;
            if added.contains_key(&id) {
                continue;
            }
            let raw = decode_byte_level_token(&token, &char_to_byte);
            entries[idx] = Some((raw.into_boxed_slice(), false));
        }
        for (id, added_tok) in added {
            let idx = id as usize;
            // Added tokens are emitted verbatim by ByteLevel decoder if they
            // contain characters outside CHAR_BYTES, or decoded via CHAR_BYTES
            // if every char is in CHAR_BYTES—exact match to ByteLevel::decode_chain.
            let raw = decode_byte_level_token(&added_tok.content, &char_to_byte);
            entries[idx] = Some((raw.into_boxed_slice(), added_tok.special));
        }
        Some(Arc::new(Self { entries }))
    }

    #[inline]
    fn get(&self, id: u32) -> Option<(&[u8], bool)> {
        self.entries
            .get(id as usize)
            .and_then(|opt| opt.as_ref())
            .map(|(b, s)| (b.as_ref(), *s))
    }
}

fn decode_byte_level_token(token: &str, char_to_byte: &HashMap<char, u8>) -> Vec<u8> {
    let mut acc = Vec::with_capacity(token.len());
    for ch in token.chars() {
        if let Some(&b) = char_to_byte.get(&ch) {
            acc.push(b);
        } else {
            return token.as_bytes().to_vec();
        }
    }
    acc
}

/// Same incremental decoder as Entry. Step per token so transport grouping
/// cannot change byte fallback, stop detection, or special-token semantics.
pub struct Decoder {
    tokenizer: Arc<Tokenizer>,
    fast: Option<Arc<FastByteDecoderTable>>,
    pending_bytes: Vec<u8>,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    skip: bool,
    finished: bool,
}
impl Decoder {
    pub fn new(tokenizer: Arc<Tokenizer>, skip: bool) -> Self {
        Self {
            tokenizer,
            fast: None,
            pending_bytes: Vec::new(),
            ids: vec![],
            prefix: String::new(),
            prefix_index: 0,
            skip,
            finished: false,
        }
    }
    pub fn with_fast_table(
        tokenizer: Arc<Tokenizer>,
        fast: Option<Arc<FastByteDecoderTable>>,
        skip: bool,
    ) -> Self {
        Self {
            tokenizer,
            fast,
            pending_bytes: Vec::with_capacity(16),
            ids: vec![],
            prefix: String::new(),
            prefix_index: 0,
            skip,
            finished: false,
        }
    }
    pub fn append(&mut self, id: u32) -> io::Result<String> {
        if self.finished { return Err(invalid("decoder already finished")); }
        if let Some(table) = &self.fast {
            let Some((bytes, is_special)) = table.get(id) else {
                return Ok(String::new());
            };
            if self.skip && is_special {
                return Ok(String::new());
            }
            // Fast path: empty pending buffer and incoming bytes are already
            // valid UTF-8 (covers 95%+ of ASCII/complete-UTF8 tokens with a
            // single allocation and zero temporary Vec copies).
            if self.pending_bytes.is_empty() {
                if let Ok(s) = std::str::from_utf8(bytes) {
                    return Ok(s.to_owned());
                }
            }
            self.pending_bytes.extend_from_slice(bytes);
            return Ok(drain_valid_utf8_prefix(&mut self.pending_bytes));
        }
        tokenizers::tokenizer::step_decode_stream(&self.tokenizer, vec![id], self.skip, &mut self.ids, &mut self.prefix, &mut self.prefix_index)
            .map(|delta| delta.unwrap_or_default()).map_err(invalid)
    }
    pub fn finish(&mut self) -> io::Result<String> {
        if self.finished { return Ok(String::new()); }
        self.finished = true;
        if self.fast.is_some() {
            if self.pending_bytes.is_empty() {
                return Ok(String::new());
            }
            let tail = String::from_utf8_lossy(&self.pending_bytes).into_owned();
            self.pending_bytes.clear();
            return Ok(tail);
        }
        let text = self.tokenizer.decode(&self.ids, self.skip).map_err(invalid)?;
        text.strip_prefix(&self.prefix).map(str::to_owned).ok_or_else(|| invalid("detokenizer final prefix changed"))
    }
}

/// Drain the longest complete UTF-8 prefix (including any definitively invalid
/// interior byte sequences converted to U+FFFD), retaining only a trailing
/// incomplete UTF-8 sequence (1..=3 bytes) that may complete on the next token.
fn drain_valid_utf8_prefix(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    let mut consumed = 0usize;
    while consumed < buf.len() {
        match std::str::from_utf8(&buf[consumed..]) {
            Ok(valid) => {
                out.push_str(valid);
                consumed = buf.len();
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    let valid = unsafe {
                        std::str::from_utf8_unchecked(&buf[consumed..consumed + valid_len])
                    };
                    out.push_str(valid);
                    consumed += valid_len;
                }
                match err.error_len() {
                    Some(invalid_len) => {
                        // Definitively invalid byte sequence (not an incomplete
                        // trailing sequence): emit U+FFFD immediately just like
                        // String::from_utf8_lossy.
                        out.push('\u{FFFD}');
                        consumed += invalid_len;
                    }
                    None => {
                        // Trailing incomplete UTF-8 sequence: withhold until
                        // next token or finish().
                        break;
                    }
                }
            }
        }
    }
    if consumed > 0 {
        buf.drain(..consumed);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test] fn literal_policy_validation() {
        for input in [json!({"stop":"END"}),json!({"stop":["END"]}),json!({"stop_strs":["END"]})] { assert_eq!(stops(input.as_object().unwrap()).unwrap(), ["END"]); }
        for input in [json!({"stop":null}),json!({"stop":[]})] { assert!(stops(input.as_object().unwrap()).unwrap().is_empty()); }
        for input in [json!({"stop":""}),json!({"stop":[1]}),json!({"stop":1})] { assert!(stops(input.as_object().unwrap()).is_err()); }
    }
    #[test] fn cross_chunk_unicode_earliest_and_terminal_flush() {
        let mut stops=Stops::new(vec!["你🙂".into(),"END".into()],false);
        assert_eq!(stops.append("hello你",false),"hello");
        assert_eq!(stops.append("🙂tailEND",false),"");
        assert!(stops.matched()); assert_eq!(stops.append("ignored",true),"");
        let mut stops=Stops::new(vec!["END".into()],false);
        assert_eq!(stops.append("xE",false),"x");
        assert_eq!(stops.append("N",false),"");
        assert_eq!(stops.append("",true),"EN"); assert!(!stops.matched());
    }
    #[test] fn no_trim_emits_prefixes_and_match_token_suffix() {
        let mut stops=Stops::new(vec!["END".into()],true);
        assert_eq!(stops.append("xEN",false),"xEN");
        // Detection needs the withheld overlap even when output is untrimmed.
        assert_eq!(stops.append("Dtail",false),"Dtail");
        assert!(stops.matched());
    }

    #[test]
    fn fast_byte_decoder_matches_upstream_across_multibyte_and_incomplete_utf8() {
        use tokenizers::{models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel, AddedToken};
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        bs.extend(b'!'..=b'~');
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut vocab: tokenizers::models::bpe::Vocab = bs
            .iter()
            .zip(cs.iter())
            .enumerate()
            .map(|(i, (_, &c))| (char::from_u32(c).unwrap().to_string(), i as u32))
            .collect();
        let byte_to_id: HashMap<u8, u32> = bs
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        vocab.insert("Ġhello".into(), 256);
        let mut tok = Tokenizer::new(BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap());
        tok.with_decoder(Some(ByteLevel::new(false, false, false)));
        tok.add_special_tokens([AddedToken::from("<|eos|>", true)]).unwrap();
        let tok = Arc::new(tok);
        let table = FastByteDecoderTable::try_from_tokenizer(&tok).expect("fast decoder active");

        // Build a sequence containing ASCII, split UTF-8 Chinese/emoji, special token, and incomplete tail byte.
        let mut seq: Vec<u32> = vec![256];
        for &b in " 你好🙂".as_bytes() {
            seq.push(byte_to_id[&b]);
        }
        seq.push(tok.token_to_id("<|eos|>").unwrap());
        seq.push(byte_to_id[&0xE4]); // incomplete trailing UTF-8 lead byte

        for skip in [false, true] {
            let mut slow = Decoder::new(tok.clone(), skip);
            let mut fast = Decoder::with_fast_table(tok.clone(), Some(table.clone()), skip);
            let mut slow_out = String::new();
            let mut fast_out = String::new();
            for &id in &seq {
                let s = slow.append(id).unwrap();
                let f = fast.append(id).unwrap();
                assert_eq!(f, s, "step mismatch at id={id} skip={skip}");
                slow_out.push_str(&s);
                fast_out.push_str(&f);
            }
            assert_eq!(fast.finish().unwrap(), slow.finish().unwrap());
            assert_eq!(fast_out, slow_out);
        }
    }
}
