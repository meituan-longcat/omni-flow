//! Whole-span decoding on the same bounded, GIL-free codec workers as encoding.
use serde_json::{json, Value};
use std::time::Instant;
use tokenizers::Tokenizer;

pub fn process(tokenizer: &Tokenizer, job: &Value) -> Result<Value, String> {
    if job.get("text").is_some() || job.get("context").is_some() {
        return Err("provide decode_ids OR text/context".into());
    }
    let ids: Vec<u32> = job["decode_ids"]
        .as_array()
        .ok_or("decode_ids must be an array")?
        .iter()
        .map(|id| {
            id.as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| "decode_ids must contain uint32 integers".to_owned())
        })
        .collect::<Result<_, _>>()?;
    let boolean = |key| match job.get(key) {
        None => Ok(false),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| format!("{key} must be boolean")),
    };
    let skip = boolean("skip_special_tokens")?;
    let cleanup = boolean("clean_up_tokenization_spaces")?;
    let started = Instant::now();
    let mut text = tokenizer
        .decode(&ids, skip)
        .map_err(|error| error.to_string())?;
    let cleanup_for_bpe = match job.get("cleanup_for_bpe") {
        None => true,
        Some(value) => value.as_bool().ok_or("cleanup_for_bpe must be boolean")?,
    };
    if cleanup
        && (cleanup_for_bpe
            || !matches!(
                tokenizer.get_model(),
                tokenizers::models::ModelWrapper::BPE(_)
            ))
    {
        // PreTrainedTokenizerBase.clean_up_tokenization's ordered replacements.
        for (before, after) in [
            (" .", "."),
            (" ?", "?"),
            (" !", "!"),
            (" ,", ","),
            (" ' ", "'"),
            (" n't", "n't"),
            (" 'm", "'m"),
            (" 's", "'s"),
            (" 've", "'ve"),
            (" 're", "'re"),
        ] {
            text = text.replace(before, after);
        }
    }
    Ok(json!({"text": text, "decode_ns": started.elapsed().as_nanos() as u64}))
}
