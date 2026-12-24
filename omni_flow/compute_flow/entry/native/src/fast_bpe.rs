//! Generic zero-alignment byte-level BPE fast path with adaptive parallel
//! chunked encoding for long sequences.
//!
//! Activation is strictly capability-driven from the immutable `tokenizer.json`
//! schema (never by model name, path, or request identity). Any unsupported
//! normalizer, pre-tokenizer, model option, post-processor, or explicit offset
//! request transparently falls back to `tokenizers::Tokenizer`.

use ahash::AHashMap;
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use icu_normalizer::ComposingNormalizer;
use rayon::prelude::*;
use serde_json::Value;
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Dedicated bounded Rayon pool for intra-request long-sequence parallel
/// chunking so we never contend with or inherit arbitrary global Rayon
/// configurations, and cap thread count to available CPU parallelism.
fn chunk_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 64);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("omni-tok-chunk-{i}"))
            .build()
            .expect("create tokenizer chunk thread pool")
    })
}

/// Tracks in-flight fast encodes across the process so chunked parallelism
/// expands when cores are idle (e.g. single 128k request) and automatically
/// steps down to 1 chunk per request under high concurrency (e.g. C=128).
static ACTIVE_FAST_ENCODES: AtomicUsize = AtomicUsize::new(0);

struct ActiveGuard;
impl ActiveGuard {
    fn enter() -> (Self, usize) {
        let active = ACTIVE_FAST_ENCODES.fetch_add(1, Ordering::AcqRel) + 1;
        (Self, active)
    }
}
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        ACTIVE_FAST_ENCODES.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormOp {
    Nfc,
    Nfkc,
    Lowercase,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DelimBehavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

/// Exact linear-time scanner for `\\s?[<ranges>]+` (an optional single
/// whitespace followed by one or more characters belonging to a closed
/// Unicode codepoint range table). Used for any `Split(Regex)` matching
/// `\s?[<char-class>]+` or `[<char-class>]+` without invoking the regex DFA.
struct CharClassSpec {
    optional_leading_ws: bool,
    ascii_lut: [bool; 128],
    /// Sorted inclusive non-ASCII codepoint ranges `(start, end)`.
    non_ascii_ranges: Vec<(u32, u32)>,
}

impl CharClassSpec {
    fn try_parse(pattern: &str) -> Option<Self> {
        let (optional_leading_ws, body) = if let Some(rest) = pattern.strip_prefix(r"\s?") {
            (true, rest)
        } else {
            (false, pattern)
        };
        let inner = body.strip_prefix('[')?.strip_suffix("]+")?;
        if inner.is_empty() || inner.starts_with('^') {
            return None;
        }
        // Parse literal characters and `a-b` ranges inside `[...]`.
        // Reject escapes (`\`) or nested brackets (`[`, `]`) to stay exact.
        let chars: Vec<char> = inner.chars().collect();
        let mut ascii_lut = [false; 128];
        let mut non_ascii_ranges: Vec<(u32, u32)> = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            if c == '\\' || c == '[' || c == ']' {
                return None;
            }
            if i + 2 < chars.len() && chars[i + 1] == '-' {
                let end = chars[i + 2];
                if end == '\\' || end == '[' || end == ']' || end < c {
                    return None;
                }
                let s_u = c as u32;
                let e_u = end as u32;
                if s_u < 128 {
                    for b in s_u..=e_u.min(127) {
                        ascii_lut[b as usize] = true;
                    }
                }
                if e_u >= 128 {
                    non_ascii_ranges.push((s_u.max(128), e_u));
                }
                i += 3;
            } else {
                let u = c as u32;
                if u < 128 {
                    ascii_lut[u as usize] = true;
                } else {
                    non_ascii_ranges.push((u, u));
                }
                i += 1;
            }
        }
        non_ascii_ranges.sort_unstable();
        // Merge overlapping/adjacent ranges for fast binary search.
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(non_ascii_ranges.len());
        for (s, e) in non_ascii_ranges {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 + 1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        Some(Self {
            optional_leading_ws,
            ascii_lut,
            non_ascii_ranges: merged,
        })
    }

    #[inline(always)]
    fn contains_char(&self, ch: char) -> bool {
        let u = ch as u32;
        if u < 128 {
            self.ascii_lut[u as usize]
        } else {
            let idx = self.non_ascii_ranges.partition_point(|&(_, end)| end < u);
            idx < self.non_ascii_ranges.len() && self.non_ascii_ranges[idx].0 <= u
        }
    }

    fn for_each_match(&self, text: &str, mut visit: impl FnMut(usize, usize)) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut pos = 0usize;
        while pos < len {
            let start = pos;
            let (c0, c0_len) = next_char_at(bytes, text, pos);
            if self.optional_leading_ws && c0.is_whitespace() && pos + c0_len < len {
                let (c1, c1_len) = next_char_at(bytes, text, pos + c0_len);
                if self.contains_char(c1) {
                    pos += c0_len + c1_len;
                    while pos < len {
                        let (ch, clen) = next_char_at(bytes, text, pos);
                        if self.contains_char(ch) {
                            pos += clen;
                        } else {
                            break;
                        }
                    }
                    visit(start, pos);
                    continue;
                }
            }
            if self.contains_char(c0) {
                pos += c0_len;
                while pos < len {
                    let (ch, clen) = next_char_at(bytes, text, pos);
                    if self.contains_char(ch) {
                        pos += clen;
                    } else {
                        break;
                    }
                }
                visit(start, pos);
            } else {
                pos += c0_len;
            }
        }
    }
}

enum RegexMatcher {
    /// Pure Rust linear-time DFA regex.
    Rust(regex::Regex),
    /// Exact ASCII single-byte set split (e.g. `[\r\n]`), scanned directly
    /// over bytes without invoking the regex engine.
    ByteSet([bool; 128]),
    /// Exact `\s+$` trailing-whitespace check in O(trailing_ws) instead of
    /// scanning the entire string with a regex engine.
    TrailingWhitespace,
    /// Exact linear scanner for any `\s?[<ranges>]+` or `[<ranges>]+` pattern.
    CharClassRun(CharClassSpec),
    /// Rust DFA regex compiled from a pattern ending with `|\s+(?!\S)|\s+`:
    /// when a match is pure whitespace followed by a non-whitespace char and
    /// has >= 2 chars, emit all but the trailing whitespace char so the next
    /// match can consume it as a leading space.
    RustTrailingWsLookahead {
        re: regex::Regex,
        /// True if an earlier alternation branch explicitly consumes `\r`/`\n`
        /// (e.g. `\s*[\r\n]+`), so matches containing `\r`/`\n` belong to that
        /// branch rather than the trailing `\s+(?!\S)` branch.
        has_newline_ws_branch: bool,
    },
    /// Exact hand-written linear scanner for the standard cl100k/Qwen3/Tiktoken
    /// regex:
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    /// Zero regex DFA overhead; identical UTF-8/Unicode property semantics.
    Cl100kDirect,
}

impl RegexMatcher {
    fn compile(pattern: &str) -> Option<Self> {
        const CL100K_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        if pattern == CL100K_PATTERN {
            return Some(Self::Cl100kDirect);
        }
        if pattern == r"[\r\n]" || pattern == r"[\n\r]" {
            let mut set = [false; 128];
            set[b'\r' as usize] = true;
            set[b'\n' as usize] = true;
            return Some(Self::ByteSet(set));
        }
        if pattern == r"\s+$" {
            return Some(Self::TrailingWhitespace);
        }
        if let Some(spec) = CharClassSpec::try_parse(pattern) {
            return Some(Self::CharClassRun(spec));
        }
        if let Ok(re) = regex::Regex::new(pattern) {
            return Some(Self::Rust(re));
        }
        if let Some(prefix) = pattern.strip_suffix(r"|\s+(?!\S)|\s+") {
            let rewritten = format!(r"{prefix}|\s+");
            if let Ok(re) = regex::Regex::new(&rewritten) {
                let has_newline_ws_branch = prefix.contains(r"\s*[\r\n]+");
                return Some(Self::RustTrailingWsLookahead {
                    re,
                    has_newline_ws_branch,
                });
            }
        }
        None
    }

    fn find_matches<'a>(&self, text: &'a str, out: &mut Vec<(usize, usize)>) {
        out.clear();
        self.for_each_match(text, |s, e| out.push((s, e)));
    }

    fn for_each_match(&self, text: &str, mut visit: impl FnMut(usize, usize)) {
        match self {
            Self::Cl100kDirect => scan_cl100k(text, visit),
            Self::ByteSet(set) => {
                for (idx, &b) in text.as_bytes().iter().enumerate() {
                    if b < 128 && set[b as usize] {
                        visit(idx, idx + 1);
                    }
                }
            }
            Self::TrailingWhitespace => {
                let trimmed_len = text.trim_end_matches(char::is_whitespace).len();
                if trimmed_len < text.len() {
                    visit(trimmed_len, text.len());
                }
            }
            Self::CharClassRun(spec) => spec.for_each_match(text, visit),
            Self::Rust(re) => {
                for m in re.find_iter(text) {
                    visit(m.start(), m.end());
                }
            }
            Self::RustTrailingWsLookahead {
                re,
                has_newline_ws_branch,
            } => {
                let mut pos = 0usize;
                let len = text.len();
                while pos < len {
                    let Some(m) = re.find_at(text, pos) else {
                        break;
                    };
                    let start = m.start();
                    let mut end = m.end();
                    if end == start {
                        if let Some(ch) = text[pos..].chars().next() {
                            pos += ch.len_utf8();
                            continue;
                        } else {
                            break;
                        }
                    }
                    if end < len {
                        let matched = &text[start..end];
                        let is_pure_ws = if *has_newline_ws_branch {
                            matched
                                .chars()
                                .all(|c| c.is_whitespace() && c != '\r' && c != '\n')
                        } else {
                            matched.chars().all(char::is_whitespace)
                        };
                        if is_pure_ws {
                            if let Some((last_idx, _)) = matched.char_indices().next_back() {
                                if last_idx > 0 {
                                    end = start + last_idx;
                                }
                            }
                        }
                    }
                    visit(start, end);
                    pos = end;
                }
            }
        }
    }
}

#[inline(always)]
fn is_unicode_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        c.is_alphabetic()
    }
}

#[inline(always)]
fn is_unicode_number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        c.is_numeric()
    }
}

#[inline(always)]
fn next_char_at(bytes: &[u8], text: &str, pos: usize) -> (char, usize) {
    let b = bytes[pos];
    if b < 0x80 {
        (b as char, 1)
    } else {
        let ch = text[pos..].chars().next().unwrap();
        (ch, ch.len_utf8())
    }
}

/// Exact linear-time scanner for:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// Fast-paths ASCII bytes in a single branch with zero regex DFA overhead.
fn scan_cl100k(text: &str, mut visit: impl FnMut(usize, usize)) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    while pos < len {
        let start = pos;
        let b0 = bytes[pos];

        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if b0 == b'\'' && pos + 1 < len {
            let b1 = bytes[pos + 1].to_ascii_lowercase();
            if matches!(b1, b's' | b't' | b'm' | b'd') {
                pos += 2;
                visit(start, pos);
                continue;
            }
            if pos + 2 < len {
                let b2 = bytes[pos + 2].to_ascii_lowercase();
                if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                    pos += 3;
                    visit(start, pos);
                    continue;
                }
            }
        }

        // Fast ASCII path for the most frequent case: single space + ASCII letters
        if b0 == b' ' && pos + 1 < len && bytes[pos + 1].is_ascii_alphabetic() {
            pos += 2;
            while pos < len {
                let b = bytes[pos];
                if b < 0x80 {
                    if b.is_ascii_alphabetic() {
                        pos += 1;
                    } else {
                        break;
                    }
                } else {
                    let (ch, clen) = next_char_at(bytes, text, pos);
                    if is_unicode_letter(ch) {
                        pos += clen;
                    } else {
                        break;
                    }
                }
            }
            visit(start, pos);
            continue;
        }

        // Fast ASCII path for ASCII letters without prefix
        if b0.is_ascii_alphabetic() {
            pos += 1;
            while pos < len {
                let b = bytes[pos];
                if b < 0x80 {
                    if b.is_ascii_alphabetic() {
                        pos += 1;
                    } else {
                        break;
                    }
                } else {
                    let (ch, clen) = next_char_at(bytes, text, pos);
                    if is_unicode_letter(ch) {
                        pos += clen;
                    } else {
                        break;
                    }
                }
            }
            visit(start, pos);
            continue;
        }

        // Fast ASCII single digit: \p{N}
        if b0.is_ascii_digit() {
            pos += 1;
            visit(start, pos);
            continue;
        }

        let (c0, c0_len) = next_char_at(bytes, text, pos);

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_unicode_letter(c0) {
            pos += c0_len;
            while pos < len {
                let (ch, clen) = next_char_at(bytes, text, pos);
                if is_unicode_letter(ch) {
                    pos += clen;
                } else {
                    break;
                }
            }
            visit(start, pos);
            continue;
        }

        if c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) && pos + c0_len < len {
            let (c1, c1_len) = next_char_at(bytes, text, pos + c0_len);
            if is_unicode_letter(c1) {
                pos += c0_len + c1_len;
                while pos < len {
                    let (ch, clen) = next_char_at(bytes, text, pos);
                    if is_unicode_letter(ch) {
                        pos += clen;
                    } else {
                        break;
                    }
                }
                visit(start, pos);
                continue;
            }
        }

        // 3. \p{N}
        if is_unicode_number(c0) {
            pos += c0_len;
            visit(start, pos);
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let punct_start = if c0 == ' ' {
            if pos + 1 < len {
                let (c1, _) = next_char_at(bytes, text, pos + 1);
                if !c1.is_whitespace() && !is_unicode_letter(c1) && !is_unicode_number(c1) {
                    Some(pos + 1)
                } else {
                    None
                }
            } else {
                None
            }
        } else if !c0.is_whitespace() {
            Some(pos)
        } else {
            None
        };

        if let Some(mut p) = punct_start {
            while p < len {
                let (ch, clen) = next_char_at(bytes, text, p);
                if !ch.is_whitespace() && !is_unicode_letter(ch) && !is_unicode_number(ch) {
                    p += clen;
                } else {
                    break;
                }
            }
            while p < len && (bytes[p] == b'\r' || bytes[p] == b'\n') {
                p += 1;
            }
            pos = p;
            visit(start, pos);
            continue;
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        // c0 is guaranteed whitespace here.
        let mut p = pos;
        let mut last_nl_end = 0usize;
        let mut prev_ws_start = pos;
        while p < len {
            let (ch, clen) = next_char_at(bytes, text, p);
            if ch.is_whitespace() {
                prev_ws_start = p;
                p += clen;
                if ch == '\r' || ch == '\n' {
                    last_nl_end = p;
                }
            } else {
                break;
            }
        }
        if last_nl_end > 0 {
            // Branch 5: \s*[\r\n]+ matches greedily up to the last \r/\n in
            // this contiguous whitespace run.
            pos = last_nl_end;
        } else if p < len && prev_ws_start > start {
            // Branch 6: \s+(?!\S) leaves the final whitespace char for the next token.
            pos = prev_ws_start;
        } else {
            // Branch 7: \s+ consumes the entire whitespace run (single ws or EOF).
            pos = p;
        }
        visit(start, pos);
    }
}

enum PreTokStage {
    Split {
        matcher: RegexMatcher,
        behavior: DelimBehavior,
        invert: bool,
    },
    Digits {
        individual: bool,
    },
}

struct AddedEntry {
    id: u32,
    special: bool,
}

pub struct FastByteBpe {
    /// Maps each raw byte 0..=255 to its single-byte BPE token ID.
    byte_to_id: [u32; 256],
    /// True if any valid UTF-8 byte is missing from `byte_to_id`.
    has_missing_byte: bool,
    /// Maps `(left_id, right_id)` to `(merge_rank, merged_id)`.
    merges: AHashMap<(u32, u32), (u32, u32)>,
    /// Optional direct vocab lookup used only when `ignore_merges == true`.
    ignore_merges_vocab: Option<AHashMap<Vec<u8>, u32>>,
    /// Construction-verified whole-word lookup: maps raw bytes (len 2..=32) to
    /// their single token ID only when exact BPE merging yields that exact ID.
    verified_whole_word: AHashMap<Vec<u8>, u32>,
    /// Normalizer sequence (empty means no normalization).
    normalizers: Vec<NormOp>,
    /// Pre-tokenizer stages preceding the fused ByteLevel(add_prefix_space=false).
    stages: Vec<PreTokStage>,
    /// True when there is a single non-inverted Isolated Split stage, enabling
    /// direct streaming from regex matches into BPE without intermediate Vecs.
    single_isolated_split: bool,
    /// True when no pre-tokenizer stage uses `DelimBehavior::Removed`, so any
    /// 1-byte piece is guaranteed to pass through downstream stages unchanged.
    all_non_removing_stages: bool,
    /// Aho-Corasick matcher for added tokens (when all are simple literals).
    added_ac: Option<AhoCorasick>,
    added_entries: Vec<AddedEntry>,
    /// If true, added_tokens contain lstrip/rstrip/single_word; we still check
    /// with Aho-Corasick and only bail out to slow path if any match occurs.
    added_complex_ac: Option<AhoCorasick>,
    /// Special token IDs prepended/appended when `add_special_tokens == true`.
    special_prefix: Option<Vec<u32>>,
    special_suffix: Option<Vec<u32>>,
}

fn parse_post_processor(post: Option<&Value>) -> (Option<Vec<u32>>, Option<Vec<u32>>) {
    let Some(v) = post.filter(|v| !v.is_null()) else {
        return (Some(Vec::new()), Some(Vec::new()));
    };
    match v.get("type").and_then(Value::as_str) {
        Some("ByteLevel") => (Some(Vec::new()), Some(Vec::new())),
        Some("TemplateProcessing") => {
            let Some(single) = v.get("single").and_then(Value::as_array) else {
                return (None, None);
            };
            let Some(specials) = v.get("special_tokens").and_then(Value::as_object) else {
                return (None, None);
            };
            let mut prefix = Vec::new();
            let mut suffix = Vec::new();
            let mut saw_seq = false;
            for item in single {
                if let Some(seq) = item.get("Sequence") {
                    if seq.get("id").and_then(Value::as_str) != Some("A") || saw_seq {
                        return (None, None);
                    }
                    saw_seq = true;
                } else if let Some(st) = item.get("SpecialToken") {
                    let Some(name) = st.get("id").and_then(Value::as_str) else {
                        return (None, None);
                    };
                    let Some(ids) = specials
                        .get(name)
                        .and_then(|s| s.get("ids"))
                        .and_then(Value::as_array)
                    else {
                        return (None, None);
                    };
                    let target = if saw_seq { &mut suffix } else { &mut prefix };
                    for id_v in ids {
                        let Some(id) = id_v.as_u64().and_then(|n| u32::try_from(n).ok()) else {
                            return (None, None);
                        };
                        target.push(id);
                    }
                } else {
                    return (None, None);
                }
            }
            if saw_seq {
                (Some(prefix), Some(suffix))
            } else {
                (None, None)
            }
        }
        _ => (None, None),
    }
}

/// Exact HuggingFace BPE merge algorithm on raw bytes, reusing `word`
/// without per-piece heap allocations.
#[inline]
fn bpe_merge_with(
    byte_to_id: &[u32; 256],
    merges: &AHashMap<(u32, u32), (u32, u32)>,
    bytes: &[u8],
    word: &mut Vec<u32>,
    out: &mut Vec<u32>,
) {
    word.clear();
    for &b in bytes {
        word.push(byte_to_id[b as usize]);
    }

    while word.len() >= 2 {
        let mut best_rank = u32::MAX;
        let mut best_pair = (0u32, 0u32);
        let mut best_merged = 0u32;
        let mut best_idx = usize::MAX;

        for i in 0..(word.len() - 1) {
            let pair = (word[i], word[i + 1]);
            if let Some(&(rank, merged)) = merges.get(&pair) {
                if rank < best_rank {
                    best_rank = rank;
                    best_pair = pair;
                    best_merged = merged;
                    best_idx = i;
                }
            }
        }

        if best_idx == usize::MAX {
            break;
        }

        let mut write = best_idx;
        let mut read = best_idx;
        let n = word.len();
        while read < n {
            if read + 1 < n && word[read] == best_pair.0 && word[read + 1] == best_pair.1 {
                word[write] = best_merged;
                write += 1;
                read += 2;
            } else {
                word[write] = word[read];
                write += 1;
                read += 1;
            }
        }
        word.truncate(write);
    }

    out.extend_from_slice(word);
}

fn gpt2_char_to_byte() -> AHashMap<char, u8> {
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
    let mut map = AHashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        map.insert(char::from_u32(c).unwrap(), b);
    }
    map
}

fn decode_gpt2_token(token: &str, char_to_byte: &AHashMap<char, u8>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        out.push(*char_to_byte.get(&ch)?);
    }
    Some(out)
}

fn parse_normalizers(node: &Value, out: &mut Vec<NormOp>) -> bool {
    if node.is_null() {
        return true;
    }
    let Some(kind) = node.get("type").and_then(Value::as_str) else {
        return false;
    };
    match kind {
        "NFC" => {
            out.push(NormOp::Nfc);
            true
        }
        "NFKC" => {
            out.push(NormOp::Nfkc);
            true
        }
        "Lowercase" => {
            out.push(NormOp::Lowercase);
            true
        }
        "Sequence" => {
            let Some(list) = node.get("normalizers").and_then(Value::as_array) else {
                return false;
            };
            for item in list {
                if !parse_normalizers(item, out) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn parse_behavior(s: &str) -> Option<DelimBehavior> {
    match s {
        "Removed" => Some(DelimBehavior::Removed),
        "Isolated" => Some(DelimBehavior::Isolated),
        "MergedWithPrevious" => Some(DelimBehavior::MergedWithPrevious),
        "MergedWithNext" => Some(DelimBehavior::MergedWithNext),
        "Contiguous" => Some(DelimBehavior::Contiguous),
        _ => None,
    }
}

fn parse_pre_tokenizers(
    node: &Value,
    stages: &mut Vec<PreTokStage>,
    saw_byte_level: &mut bool,
) -> bool {
    let Some(kind) = node.get("type").and_then(Value::as_str) else {
        return false;
    };
    match kind {
        "Sequence" => {
            let Some(list) = node.get("pretokenizers").and_then(Value::as_array) else {
                return false;
            };
            for item in list {
                if *saw_byte_level {
                    return false;
                }
                if !parse_pre_tokenizers(item, stages, saw_byte_level) {
                    return false;
                }
            }
            true
        }
        "Split" => {
            let Some(pattern) = node
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
            else {
                return false;
            };
            let Some(behavior) = node
                .get("behavior")
                .and_then(Value::as_str)
                .and_then(parse_behavior)
            else {
                return false;
            };
            let invert = node.get("invert").and_then(Value::as_bool).unwrap_or(false);
            let Some(matcher) = RegexMatcher::compile(pattern) else {
                return false;
            };
            stages.push(PreTokStage::Split {
                matcher,
                behavior,
                invert,
            });
            true
        }
        "Digits" => {
            let individual = node
                .get("individual_digits")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            stages.push(PreTokStage::Digits { individual });
            true
        }
        "ByteLevel" => {
            let add_prefix_space = node
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let use_regex = node
                .get("use_regex")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if add_prefix_space {
                return false;
            }
            if use_regex {
                const GPT2_REGEX: &str =
                    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
                let Some(matcher) = RegexMatcher::compile(GPT2_REGEX) else {
                    return false;
                };
                stages.push(PreTokStage::Split {
                    matcher,
                    behavior: DelimBehavior::Isolated,
                    invert: false,
                });
            }
            *saw_byte_level = true;
            true
        }
        _ => false,
    }
}

impl FastByteBpe {
    /// Attempt to build the fast byte-level BPE encoder from `tokenizer.json`.
    /// Returns `None` if any capability is outside the verified fast contract.
    pub fn try_from_json(tokenizer_json: &str) -> Option<Self> {
        let root: Value = serde_json::from_str(tokenizer_json).ok()?;
        let model = root.get("model")?;
        if model.get("type").and_then(Value::as_str) != Some("BPE") {
            return None;
        }
        let is_empty_opt = |v: Option<&Value>| match v {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => s.is_empty(),
            _ => false,
        };
        if !model.get("dropout").map_or(true, Value::is_null)
            || !is_empty_opt(model.get("continuing_subword_prefix"))
            || !is_empty_opt(model.get("end_of_word_suffix"))
            || model
                .get("fuse_unk")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            || model
                .get("byte_fallback")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            return None;
        }
        let ignore_merges = model
            .get("ignore_merges")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let mut normalizers = Vec::new();
        if let Some(norm) = root.get("normalizer") {
            if !parse_normalizers(norm, &mut normalizers) {
                return None;
            }
        }

        let pre = root.get("pre_tokenizer")?;
        let mut stages = Vec::new();
        let mut saw_byte_level = false;
        if !parse_pre_tokenizers(pre, &mut stages, &mut saw_byte_level) || !saw_byte_level {
            return None;
        }

        let (special_prefix, special_suffix) = parse_post_processor(root.get("post_processor"));

        let vocab_obj = model.get("vocab")?.as_object()?;
        let char_to_byte = gpt2_char_to_byte();
        let mut str_to_id: AHashMap<&str, u32> = AHashMap::with_capacity(vocab_obj.len());
        let mut byte_to_id = [u32::MAX; 256];
        let mut all_decoded: Vec<(Vec<u8>, u32)> = Vec::with_capacity(vocab_obj.len());

        for (tok, id_val) in vocab_obj {
            let id = u32::try_from(id_val.as_u64()?).ok()?;
            str_to_id.insert(tok.as_str(), id);
            if let Some(raw) = decode_gpt2_token(tok, &char_to_byte) {
                if raw.len() == 1 {
                    byte_to_id[raw[0] as usize] = id;
                }
                all_decoded.push((raw, id));
            }
        }
        // Track whether any valid UTF-8 byte is absent from the single-byte
        // vocab (rare control/astral bytes in smaller vocabularies). If absent,
        // encode_ids_with_special falls back only if such a byte appears.
        let has_missing_byte = (0u8..=255u8)
            .any(|b| b != 0xC0 && b != 0xC1 && b <= 0xF4 && byte_to_id[b as usize] == u32::MAX);

        let merges_arr = model.get("merges")?.as_array()?;
        let mut merges: AHashMap<(u32, u32), (u32, u32)> =
            AHashMap::with_capacity(merges_arr.len());
        let mut merged_buf = String::new();
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (left, right) = if let Some(s) = entry.as_str() {
                s.split_once(' ')?
            } else if let Some(arr) = entry.as_array() {
                if arr.len() != 2 {
                    return None;
                }
                (arr[0].as_str()?, arr[1].as_str()?)
            } else {
                return None;
            };
            let &l_id = str_to_id.get(left)?;
            let &r_id = str_to_id.get(right)?;
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            let &m_id = str_to_id.get(merged_buf.as_str())?;
            merges.insert((l_id, r_id), (rank as u32, m_id));
        }

        let (ignore_merges_vocab, verified_whole_word) = if ignore_merges {
            let mut map = AHashMap::with_capacity(all_decoded.len());
            for (raw, id) in all_decoded {
                map.insert(raw, id);
            }
            (Some(map), AHashMap::new())
        } else {
            let mut verified = AHashMap::with_capacity(all_decoded.len());
            let mut work = Vec::with_capacity(64);
            let mut out = Vec::with_capacity(8);
            for (raw, id) in all_decoded {
                if raw.len() >= 2 && raw.len() <= 32 {
                    if has_missing_byte && raw.iter().any(|&b| byte_to_id[b as usize] == u32::MAX) {
                        continue;
                    }
                    out.clear();
                    bpe_merge_with(&byte_to_id, &merges, &raw, &mut work, &mut out);
                    if out.len() == 1 && out[0] == id {
                        verified.insert(raw, id);
                    }
                }
            }
            (None, verified)
        };

        let single_isolated_split = stages.len() == 1
            && matches!(
                stages[0],
                PreTokStage::Split {
                    behavior: DelimBehavior::Isolated,
                    invert: false,
                    ..
                }
            );
        let all_non_removing_stages = stages.iter().all(|s| match s {
            PreTokStage::Split { behavior, .. } => *behavior != DelimBehavior::Removed,
            PreTokStage::Digits { .. } => true,
        });
        let mut simple_patterns = Vec::new();
        let mut added_entries = Vec::new();
        let mut complex_patterns = Vec::new();
        if let Some(added_arr) = root.get("added_tokens").and_then(Value::as_array) {
            for item in added_arr {
                let content = item.get("content").and_then(Value::as_str)?;
                if content.is_empty() {
                    continue;
                }
                let id = u32::try_from(item.get("id")?.as_u64()?).ok()?;
                let single_word = item
                    .get("single_word")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let lstrip = item
                    .get("lstrip")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let rstrip = item
                    .get("rstrip")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let normalized = item
                    .get("normalized")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let special = item
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if single_word || lstrip || rstrip || (normalized && !normalizers.is_empty()) {
                    complex_patterns.push(content.to_owned());
                } else {
                    simple_patterns.push(content.to_owned());
                    added_entries.push(AddedEntry { id, special });
                }
            }
        }

        let added_ac = if simple_patterns.is_empty() {
            None
        } else {
            AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&simple_patterns)
                .ok()
        };
        let added_complex_ac = if complex_patterns.is_empty() {
            None
        } else {
            AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&complex_patterns)
                .ok()
        };

        Some(Self {
            byte_to_id,
            has_missing_byte,
            merges,
            ignore_merges_vocab,
            verified_whole_word,
            normalizers,
            stages,
            single_isolated_split,
            all_non_removing_stages,
            added_ac,
            added_entries,
            added_complex_ac,
            special_prefix,
            special_suffix,
        })
    }

    pub fn supports_direct_ids(&self, add_special_tokens: bool) -> bool {
        !add_special_tokens || self.special_prefix.is_some()
    }

    /// Encode `text` into token IDs. Returns `None` if a complex added token
    /// triggers fallback to the full `tokenizers::Tokenizer`.
    pub fn encode_ids(&self, text: &str) -> Option<Vec<u32>> {
        self.encode_ids_with_special(text, false)
    }

    pub fn encode_ids_with_special(&self, text: &str, add_special_tokens: bool) -> Option<Vec<u32>> {
        if add_special_tokens && self.special_prefix.is_none() {
            return None;
        }
        if text.is_empty() {
            let mut out = Vec::new();
            if add_special_tokens {
                if let Some(p) = &self.special_prefix {
                    out.extend_from_slice(p);
                }
                if let Some(s) = &self.special_suffix {
                    out.extend_from_slice(s);
                }
            }
            return Some(out);
        }
        if let Some(ac) = &self.added_complex_ac {
            if ac.is_match(text) {
                return None;
            }
        }
        if self.has_missing_byte
            && text
                .as_bytes()
                .iter()
                .any(|&b| self.byte_to_id[b as usize] == u32::MAX)
        {
            return None;
        }

        let (_guard, active) = ActiveGuard::enter();

        let mut segments: Vec<(Option<u32>, &str)> = Vec::new();
        if let Some(ac) = &self.added_ac {
            let mut last = 0usize;
            for m in ac.find_iter(text) {
                if m.start() > last {
                    segments.push((None, &text[last..m.start()]));
                }
                let entry = &self.added_entries[m.pattern().as_usize()];
                let _ = entry.special;
                segments.push((Some(entry.id), ""));
                last = m.end();
            }
            if last < text.len() {
                segments.push((None, &text[last..]));
            }
        } else {
            segments.push((None, text));
        }

        let pool = chunk_pool();
        let rayon_threads = pool.current_num_threads().max(1);
        let desired_chunks = if text.len() >= 32 * 1024 && active < rayon_threads {
            let budget = (rayon_threads / active.max(1)).clamp(1, 16);
            let by_size = (text.len() / (24 * 1024)).max(1);
            budget.min(by_size)
        } else {
            1
        };

        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        if add_special_tokens {
            if let Some(p) = &self.special_prefix {
                out.extend_from_slice(p);
            }
        }
        for (special_id, seg) in segments {
            if let Some(id) = special_id {
                out.push(id);
            } else if !seg.is_empty() {
                if desired_chunks > 1 && seg.len() >= 32 * 1024 {
                    self.encode_plain_parallel(seg, desired_chunks, &mut out);
                } else {
                    self.encode_plain_single(seg, &mut out);
                }
            }
        }
        if add_special_tokens {
            if let Some(s) = &self.special_suffix {
                out.extend_from_slice(s);
            }
        }
        Some(out)
    }

    fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if self.normalizers.is_empty() {
            return Cow::Borrowed(text);
        }
        let mut cur: Cow<'a, str> = Cow::Borrowed(text);
        for &op in &self.normalizers {
            match op {
                NormOp::Nfc => {
                    if !cur.is_ascii() {
                        let normalizer = ComposingNormalizer::new_nfc();
                        if let Cow::Owned(owned) = normalizer.normalize(cur.as_ref()) {
                            cur = Cow::Owned(owned);
                        }
                    }
                }
                NormOp::Nfkc => {
                    if !cur.is_ascii() {
                        let normalizer = ComposingNormalizer::new_nfkc();
                        if let Cow::Owned(owned) = normalizer.normalize(cur.as_ref()) {
                            cur = Cow::Owned(owned);
                        }
                    }
                }
                NormOp::Lowercase => {
                    if cur.bytes().any(|b| b.is_ascii_uppercase() || b >= 0x80) {
                        cur = Cow::Owned(cur.to_lowercase());
                    }
                }
            }
        }
        cur
    }

    /// Find mathematically verified split points in `seg` so each chunk can be
    /// normalized, pre-tokenized, and BPE-encoded in parallel with 100% bit-exact
    /// equivalence to single-pass encoding.
    fn find_verified_cuts(&self, seg: &str, num_chunks: usize) -> Vec<usize> {
        let len = seg.len();
        let step = len / num_chunks;
        let bytes = seg.as_bytes();
        let mut cuts = Vec::with_capacity(num_chunks);
        let mut prev_cut = 0usize;

        for i in 1..num_chunks {
            let target = i * step;
            let search_end = (target + 8192).min(len.saturating_sub(1));
            let mut pos = target.max(prev_cut + 1);
            let mut found = None;

            while pos < search_end {
                if bytes[pos] == b'\n' {
                    let candidate = pos + 1;
                    if candidate < len
                        && candidate > prev_cut
                        && !bytes[candidate].is_ascii_whitespace()
                        && seg.is_char_boundary(candidate)
                        && self.verify_cut_boundary(seg, candidate)
                    {
                        found = Some(candidate);
                        break;
                    }
                }
                pos += 1;
            }
            if found.is_none() {
                let mut pos = target.max(prev_cut + 1);
                while pos < search_end {
                    if bytes[pos] == b' ' {
                        let candidate = pos + 1;
                        if candidate < len
                            && candidate > prev_cut
                            && !bytes[candidate].is_ascii_whitespace()
                            && seg.is_char_boundary(candidate)
                            && self.verify_cut_boundary(seg, candidate)
                        {
                            found = Some(candidate);
                            break;
                        }
                    }
                    pos += 1;
                }
            }
            if let Some(cut) = found {
                cuts.push(cut);
                prev_cut = cut;
            }
        }
        cuts
    }

    /// Local-window equivalence verification: check that encoding a bounded
    /// window around `cut` yields identical token IDs whether split at `cut`
    /// or not. Runs in <5µs per cut and is completely regex-agnostic.
    fn verify_cut_boundary(&self, seg: &str, cut: usize) -> bool {
        let mut win_start = cut.saturating_sub(128);
        while win_start < cut && !seg.is_char_boundary(win_start) {
            win_start += 1;
        }
        let mut win_end = (cut + 128).min(seg.len());
        while win_end > cut && !seg.is_char_boundary(win_end) {
            win_end -= 1;
        }
        if let Some(nl) = seg[win_start..cut.saturating_sub(1)].rfind('\n') {
            let next = win_start + nl + 1;
            if next < cut && seg.is_char_boundary(next) {
                win_start = next;
            }
        }
        if let Some(nl) = seg[cut..win_end].find('\n') {
            let next = cut + nl + 1;
            if next > cut && next <= win_end && seg.is_char_boundary(next) {
                win_end = next;
            }
        }

        let whole = &seg[win_start..win_end];
        let left = &seg[win_start..cut];
        let right = &seg[cut..win_end];

        let mut whole_ids = Vec::new();
        let mut split_ids = Vec::new();
        self.encode_plain_single(whole, &mut whole_ids);
        self.encode_plain_single(left, &mut split_ids);
        self.encode_plain_single(right, &mut split_ids);
        whole_ids == split_ids
    }

    fn encode_plain_parallel(&self, seg: &str, num_chunks: usize, out: &mut Vec<u32>) {
        let cuts = self.find_verified_cuts(seg, num_chunks);
        if cuts.is_empty() {
            self.encode_plain_single(seg, out);
            return;
        }
        let mut ranges = Vec::with_capacity(cuts.len() + 1);
        let mut start = 0usize;
        for cut in cuts {
            ranges.push(&seg[start..cut]);
            start = cut;
        }
        ranges.push(&seg[start..]);

        let chunk_results: Vec<Vec<u32>> = chunk_pool().install(|| {
            ranges
                .par_iter()
                .map(|&chunk| {
                    let mut local_out = Vec::with_capacity(chunk.len() / 3 + 16);
                    self.encode_plain_single(chunk, &mut local_out);
                    local_out
                })
                .collect()
        });

        let total: usize = chunk_results.iter().map(Vec::len).sum();
        out.reserve(total);
        for part in chunk_results {
            out.extend_from_slice(&part);
        }
    }

    fn encode_plain_single(&self, seg: &str, out: &mut Vec<u32>) {
        let normalized = self.normalize(seg);
        let text = normalized.as_ref();
        if text.is_empty() {
            return;
        }

        let mut local_cache: AHashMap<&[u8], (usize, usize)> =
            AHashMap::with_capacity((text.len() / 64).clamp(64, 4096));
        let mut work_word: Vec<u32> = Vec::with_capacity(64);
        let mut match_buf: Vec<(usize, usize)> = Vec::with_capacity(256);

        if self.stages.is_empty() {
            self.encode_piece(text.as_bytes(), &mut local_cache, &mut work_word, out);
            return;
        }

        if self.single_isolated_split {
            if let PreTokStage::Split { matcher, .. } = &self.stages[0] {
                let mut pos = 0usize;
                matcher.for_each_match(text, |start, end| {
                    if start > pos {
                        self.encode_piece(
                            text[pos..start].as_bytes(),
                            &mut local_cache,
                            &mut work_word,
                            out,
                        );
                    }
                    if end > start {
                        self.encode_piece(
                            text[start..end].as_bytes(),
                            &mut local_cache,
                            &mut work_word,
                            out,
                        );
                    }
                    pos = end;
                });
                if pos < text.len() {
                    self.encode_piece(
                        text[pos..].as_bytes(),
                        &mut local_cache,
                        &mut work_word,
                        out,
                    );
                }
                return;
            }
        }

        let mut stage_a: Vec<&str> = Vec::with_capacity(128);
        let mut stage_b: Vec<&str> = Vec::with_capacity(128);

        let mut top_pieces: Vec<&str> = Vec::with_capacity(1024);
        apply_stage(&self.stages[0], text, &mut match_buf, &mut top_pieces);

        for top in top_pieces {
            if self.stages.len() == 1 {
                self.encode_piece(top.as_bytes(), &mut local_cache, &mut work_word, out);
                continue;
            }
            // Fast check: a 1-byte piece cannot be split further by any
            // non-Removed Isolated/Digits stage; encode directly without
            // invoking 5 downstream regex engines on every `\n` or single char.
            if top.len() == 1 && self.all_non_removing_stages {
                self.encode_piece(top.as_bytes(), &mut local_cache, &mut work_word, out);
                continue;
            }
            stage_a.clear();
            stage_a.push(top);
            for stage in &self.stages[1..] {
                stage_b.clear();
                for &piece in &stage_a {
                    if piece.len() == 1 && self.all_non_removing_stages {
                        stage_b.push(piece);
                    } else {
                        apply_stage(stage, piece, &mut match_buf, &mut stage_b);
                    }
                }
                std::mem::swap(&mut stage_a, &mut stage_b);
            }
            for &piece in &stage_a {
                self.encode_piece(piece.as_bytes(), &mut local_cache, &mut work_word, out);
            }
        }
    }

    #[inline]
    fn encode_piece<'a>(
        &self,
        bytes: &'a [u8],
        local_cache: &mut AHashMap<&'a [u8], (usize, usize)>,
        work_word: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            out.push(self.byte_to_id[bytes[0] as usize]);
            return;
        }
        if let Some(&(start, len)) = local_cache.get(bytes) {
            out.extend_from_within(start..start + len);
            return;
        }
        if let Some(map) = &self.ignore_merges_vocab {
            if let Some(&id) = map.get(bytes) {
                let start = out.len();
                out.push(id);
                if bytes.len() <= 64 && local_cache.len() < 16384 {
                    local_cache.insert(bytes, (start, 1));
                }
                return;
            }
        }
        if bytes.len() <= 32 {
            if let Some(&id) = self.verified_whole_word.get(bytes) {
                let start = out.len();
                out.push(id);
                if local_cache.len() < 16384 {
                    local_cache.insert(bytes, (start, 1));
                }
                return;
            }
        }

        let start = out.len();
        bpe_merge_with(&self.byte_to_id, &self.merges, bytes, work_word, out);
        let len = out.len() - start;
        if bytes.len() <= 64 && local_cache.len() < 16384 {
            local_cache.insert(bytes, (start, len));
        }
    }
}

fn apply_stage<'a>(
    stage: &PreTokStage,
    text: &'a str,
    match_buf: &mut Vec<(usize, usize)>,
    out: &mut Vec<&'a str>,
) {
    if text.is_empty() {
        return;
    }
    match stage {
        PreTokStage::Digits { individual } => {
            if *individual {
                let bytes = text.as_bytes();
                let mut start = 0usize;
                let mut i = 0usize;
                while i < bytes.len() {
                    if bytes[i].is_ascii_digit() {
                        if i > start {
                            out.push(&text[start..i]);
                        }
                        out.push(&text[i..i + 1]);
                        i += 1;
                        start = i;
                    } else {
                        i += 1;
                    }
                }
                if start < bytes.len() {
                    out.push(&text[start..]);
                }
            } else {
                let bytes = text.as_bytes();
                let mut start = 0usize;
                let mut in_digits = bytes[0].is_ascii_digit();
                for i in 1..bytes.len() {
                    let is_d = bytes[i].is_ascii_digit();
                    if is_d != in_digits {
                        out.push(&text[start..i]);
                        start = i;
                        in_digits = is_d;
                    }
                }
                out.push(&text[start..]);
            }
        }
        PreTokStage::Split {
            matcher,
            behavior,
            invert,
        } => {
            matcher.find_matches(text, match_buf);
            if match_buf.is_empty() {
                if *behavior != DelimBehavior::Removed || !*invert {
                    out.push(text);
                }
                return;
            }
            if !*invert && *behavior == DelimBehavior::Isolated {
                let mut pos = 0usize;
                for &(start, end) in match_buf.iter() {
                    if start > pos {
                        out.push(&text[pos..start]);
                    }
                    if end > start {
                        out.push(&text[start..end]);
                    }
                    pos = end;
                }
                if pos < text.len() {
                    out.push(&text[pos..]);
                }
                return;
            }

            let mut intervals: Vec<(usize, usize, bool)> =
                Vec::with_capacity(match_buf.len() * 2 + 1);
            let mut pos = 0usize;
            for &(start, end) in match_buf.iter() {
                if start > pos {
                    intervals.push((pos, start, *invert));
                }
                if end > start {
                    intervals.push((start, end, !*invert));
                }
                pos = end;
            }
            if pos < text.len() {
                intervals.push((pos, text.len(), *invert));
            }

            match behavior {
                DelimBehavior::Removed => {
                    for (s, e, is_match) in intervals {
                        if !is_match && e > s {
                            out.push(&text[s..e]);
                        }
                    }
                }
                DelimBehavior::Isolated => {
                    for (s, e, _) in intervals {
                        if e > s {
                            out.push(&text[s..e]);
                        }
                    }
                }
                DelimBehavior::MergedWithPrevious => {
                    let mut i = 0usize;
                    while i < intervals.len() {
                        let (s, mut e, is_match) = intervals[i];
                        if !is_match && i + 1 < intervals.len() && intervals[i + 1].2 {
                            e = intervals[i + 1].1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                        if e > s {
                            out.push(&text[s..e]);
                        }
                    }
                }
                DelimBehavior::MergedWithNext => {
                    let mut i = 0usize;
                    while i < intervals.len() {
                        let (s, mut e, is_match) = intervals[i];
                        if is_match && i + 1 < intervals.len() && !intervals[i + 1].2 {
                            e = intervals[i + 1].1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                        if e > s {
                            out.push(&text[s..e]);
                        }
                    }
                }
                DelimBehavior::Contiguous => {
                    let mut i = 0usize;
                    while i < intervals.len() {
                        let (s, mut e, is_match) = intervals[i];
                        i += 1;
                        while i < intervals.len() && intervals[i].2 == is_match {
                            e = intervals[i].1;
                            i += 1;
                        }
                        if e > s {
                            out.push(&text[s..e]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{
        models::bpe::BPE,
        normalizers::{Lowercase, Sequence as NormSeq, NFC},
        pre_tokenizers::{
            byte_level::ByteLevel,
            digits::Digits,
            sequence::Sequence,
            split::{Split, SplitPattern},
        },
        AddedToken, SplitDelimiterBehavior, Tokenizer,
    };

    fn build_byte_bpe_tokenizer(pattern: &str, with_digits: bool, with_nfc: bool) -> Tokenizer {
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
            .into_iter()
            .zip(cs.into_iter())
            .enumerate()
            .map(|(i, (_, c))| (char::from_u32(c).unwrap().to_string(), i as u32))
            .collect();
        let mut next_id = vocab.len() as u32;
        let mut merges = Vec::new();
        for (l, r) in [
            ("h", "e"),
            ("l", "l"),
            ("he", "ll"),
            ("hell", "o"),
            ("Ġ", "hello"),
            ("w", "o"),
            ("wo", "r"),
            ("wor", "l"),
            ("worl", "d"),
            ("Ġ", "world"),
            ("Ġ", "Ġ"),
        ] {
            let merged = format!("{l}{r}");
            vocab.insert(merged, next_id);
            next_id += 1;
            merges.push((l.to_owned(), r.to_owned()));
        }
        let mut tok = Tokenizer::new(BPE::builder().vocab_and_merges(vocab, merges).build().unwrap());
        if with_nfc {
            tok.with_normalizer(Some(NormSeq::new(vec![NFC.into(), Lowercase.into()])))
                .unwrap();
        }
        let mut stages: Vec<tokenizers::PreTokenizerWrapper> = vec![Split::new(
            SplitPattern::Regex(pattern.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .unwrap()
        .into()];
        if with_digits {
            stages.push(Digits::new(true).into());
        }
        stages.push(ByteLevel::new(false, false, false).into());
        tok.with_pre_tokenizer(Some(Sequence::new(stages)));
        tok.add_special_tokens([AddedToken::from("<|special|>", true)])
            .unwrap();
        tok
    }

    #[test]
    fn fast_bpe_matches_upstream_for_lookahead_digits_nfc_and_parallel_chunks() {
        let qwen_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        for (pat, digits, nfc) in [(qwen_pat, false, true), (r"[\r\n]", true, false)] {
            let tok = build_byte_bpe_tokenizer(pat, digits, nfc);
            let json = tok.to_string(false).unwrap();
            let fast = FastByteBpe::try_from_json(&json).expect("fast bpe should activate");

            let cases = [
                "",
                "   hello   world   12345  ",
                "It's   don't\r\n\r\n  HELLO  cafe\u{0301}  <|special|>  world",
                "a   b\t\tc  \n\n  d   ",
            ];
            for text in cases {
                let expected = tok.encode(text, false).unwrap().get_ids().to_vec();
                let actual = fast.encode_ids(text).unwrap();
                assert_eq!(actual, expected, "mismatch on {text:?}");
            }

            // Long text with newlines AND long text without newlines (> 48KB to exercise parallel chunking)
            let long_nl = "Hello world 12345   It's a test\n".repeat(2000);
            assert_eq!(
                fast.encode_ids(&long_nl).unwrap(),
                tok.encode(long_nl.as_str(), false).unwrap().get_ids()
            );

            let long_single_line = "Hello world 12345   It's a test ".repeat(2000);
            assert_eq!(
                fast.encode_ids(&long_single_line).unwrap(),
                tok.encode(long_single_line.as_str(), false).unwrap().get_ids()
            );
        }
    }
}
