//! CPU differential-test driver. The model is loaded once; each JSON line is
//! an independent whole-span encode through the production immutable owner.
use omni_native_runtime::text_codec::sentencepiece::SentencePieceAsset;
use std::io::{self, BufRead, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("model path is required")?;
    let asset = SentencePieceAsset::from_file(path, None)?;
    println!("{}", serde_json::json!({"sha256":asset.sha256(),"vocabulary_size":asset.vocabulary_size()}));
    io::stdout().flush()?;
    for line in io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line?)?;
        let result = asset.encode_owned(text)?.blocking_wait().ok_or("CPU owner stopped")??;
        println!("{}", serde_json::to_string(&result)?);
        io::stdout().flush()?;
    }
    Ok(())
}
